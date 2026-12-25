# SPDX-License-Identifier: AGPL-3.0-or-later
"""Claude for the coding models: the last resort when no local upstream answers,
and the cloud routes the evaluation harness measures.

:class:`CloudCoder` takes the OpenAI-shaped body both doors already produce,
sends it to the Messages API with its tools, and answers in the OpenAI shape
again (:class:`CloudReply` has the surface of ``passthrough.Reply``), so tool
calls, tool results and streaming work the same through either door.

Whether a request may leave the machine at all (header, privacy, configuration)
is decided in :mod:`.passthrough`. What is decided here is money: without a
``budget`` block, without a listed price, or without a daily cap for its purpose
a call is refused; its highest possible cost is reserved first and the real one
recorded after. When the API did not say what a call used (a cut stream, a
client that left), the highest possible cost is recorded, because hidden
thinking is billed too and can't be counted here.

The API is always read as a stream, also for a non-streamed answer, so a long
answer does not run into a request timeout. Not carried over: sampling fields
(current Claude models reject them), the local model's reasoning, and Claude's
own thinking blocks. A forced ``tool_choice``, a trailing assistant message or
content other than text is refused rather than changed.
"""

from __future__ import annotations

import json
import logging
import math
import os
import re
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from llm_gate import env
from llm_gate.limits import count
from llm_gate.routing.cloud_budget import DEFAULT_PRICES, CloudBudget, not_billed

log = logging.getLogger("llm_gate.gateway")

CLOUD_HEADER = "X-LLM-Gate-Cloud"
COST_HEADER = "X-LLM-Gate-Cost-USD"
MAX_HEADER = "X-LLM-Gate-Max-USD"
UPSTREAM_PREFIX = "cloud:"
PURPOSE_CODE = "code"
PURPOSE_EVAL = "eval"
FINISH = {
    "end_turn": "stop",
    "stop_sequence": "stop",
    "max_tokens": "length",
    "model_context_window_exceeded": "length",
    "tool_use": "tool_calls",
    "refusal": "content_filter",
}
# What the API adds to the input when a request has tools (its own instructions).
TOOLS_OVERHEAD_TOKENS = 1000
_TOOL_NAME = re.compile(r"[a-zA-Z0-9_-]{1,128}\Z")
_USAGE_KEYS = (
    "input_tokens",
    "output_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
)


class CloudRefused(Exception):
    """Claude was not asked, or gave nothing usable before the first byte.
    ``cost_usd``: what the ledger has for the attempt."""

    cost_usd = 0.0


class CloudBroken(OSError):
    """The answer broke off after it had started (the relays catch ``OSError``)."""


def header_allows(headers: Any) -> bool:
    """Did the caller say this request may leave the machine? Only one header
    with the exact word ``allow`` counts; none, a second one, or anything else
    means never."""
    return bool(headers.get_all(CLOUD_HEADER) == ["allow"])


def max_usd(headers: Any) -> float | None:
    """The most the caller lets this call cost (``X-LLM-Gate-Max-USD``); one
    that can't be read allows nothing."""
    given = headers.get_all(MAX_HEADER)
    if not given:
        return None
    try:
        usd = float(given[0])
    except ValueError:
        return 0.0
    return usd if len(given) == 1 and math.isfinite(usd) else 0.0


@dataclass(frozen=True)
class CloudRoute:
    """How one kind of call is made. ``model`` empty = the Claude backend's default."""

    model: str = ""
    max_tokens: int = 16000
    effort: str = "medium"
    purpose: str = PURPOSE_CODE

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None, *, purpose: str) -> CloudRoute:
        c = dict(cfg or {})
        return cls(
            model=str(c.get("model") or ""),
            max_tokens=count(c.get("max_tokens") or cls.max_tokens, "max_tokens"),
            effort=str(c.get("effort") or cls.effort),
            purpose=purpose,
        )

    def model_id(self) -> str:
        from llm_gate.llm.anthropic_llm import DEFAULT_MODEL

        return self.model or env.get("CLAUDE_MODEL") or DEFAULT_MODEL


# -- request: OpenAI → Messages API -----------------------------------------------------------


def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        out = []
        for p in content:
            if not isinstance(p, dict) or p.get("type") not in ("text", "input_text"):
                raise CloudRefused("the request holds content that is not text")
            out.append(str(p.get("text", "")))
        return "\n\n".join(out)
    raise CloudRefused("a message has unreadable content")


def _input(arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, dict):
        return arguments
    try:
        val = json.loads(arguments or "{}")
    except (TypeError, ValueError):
        return {"_raw": str(arguments)}
    return val if isinstance(val, dict) else {"_value": val}


def _name(raw: Any) -> str:
    name = str(raw or "")
    if not _TOOL_NAME.match(name):
        raise CloudRefused(f"tool name {name[:40]!r} is not accepted by the Messages API")
    return name


def _claude_messages(messages: Any) -> tuple[str, list[dict[str, Any]]]:
    """(system prompt, messages). Tool-call ids are renumbered in order: local
    servers may repeat them, the Messages API wants them unique."""
    if not isinstance(messages, list) or not messages:
        raise CloudRefused("no messages")
    system: list[str] = []
    out: list[dict[str, Any]] = []
    pending: dict[str, str] = {}
    calls = 0

    def user(block: dict[str, Any]) -> None:
        if out and out[-1]["role"] == "user":
            out[-1]["content"].append(block)
        else:
            out.append({"role": "user", "content": [block]})

    for m in messages:
        if not isinstance(m, dict):
            raise CloudRefused("a message is not an object")
        role = m.get("role")
        if role == "tool":
            tid = pending.pop(str(m.get("tool_call_id", "")), None)
            if tid is None:
                raise CloudRefused("a tool result without its tool call")
            user({"type": "tool_result", "tool_use_id": tid, "content": _text(m.get("content"))})
            continue
        if pending:
            raise CloudRefused("a tool call without its result")
        text = _text(m.get("content"))
        if role in ("system", "developer"):
            if out:
                user({"type": "text", "text": f"<system>\n{text}\n</system>"})
            elif text.strip():
                system.append(text)
        elif role == "user":
            if text.strip():
                user({"type": "text", "text": text})
        elif role == "assistant":
            blocks: list[dict[str, Any]] = []
            if text.strip():
                blocks.append({"type": "text", "text": text})
            for c in m.get("tool_calls") or []:
                fn = (c.get("function") if isinstance(c, dict) else None) or {}
                calls += 1
                tid = f"toolu_gate_{calls}"
                key = str(c.get("id", ""))
                if key in pending:
                    raise CloudRefused("two tool calls of one turn share an id")
                pending[key] = tid
                args = _input(fn.get("arguments"))
                blocks.append(
                    {"type": "tool_use", "id": tid, "name": _name(fn.get("name")), "input": args}
                )
            if blocks:
                out.append({"role": "assistant", "content": blocks})
        else:
            raise CloudRefused(f"unsupported role {role!r}")
    if pending:
        raise CloudRefused("a tool call without its result")
    if not out or out[0]["role"] != "user" or out[-1]["role"] != "user":
        raise CloudRefused("the conversation must start and end with a user turn")
    return "\n\n".join(system), out


def _claude_tools(tools: Any) -> list[dict[str, Any]]:
    out = []
    for t in tools or []:
        fn = t.get("function") if isinstance(t, dict) else None
        if not isinstance(fn, dict):
            raise CloudRefused("a tool that is not a function")
        tool: dict[str, Any] = {
            "name": _name(fn.get("name")),
            "input_schema": {"type": "object", **(fn.get("parameters") or {})},
        }
        if fn.get("description"):
            tool["description"] = str(fn["description"])
        out.append(tool)
    return out


def to_claude(
    body: Mapping[str, Any], *, model: str, max_tokens: int, effort: str
) -> dict[str, Any]:
    """An OpenAI chat-completions body → Messages API arguments.
    :class:`CloudRefused` when it can't be carried over faithfully."""
    system, messages = _claude_messages(body.get("messages"))
    asked = body.get("max_tokens") or body.get("max_completion_tokens")
    limit = min(asked, max_tokens) if isinstance(asked, int) and asked > 0 else max_tokens
    out: dict[str, Any] = {
        "model": model,
        "max_tokens": limit,
        "messages": messages,
        # the last block is a cache breakpoint: an agent resends its whole prefix
        "cache_control": {"type": "ephemeral"},
        "output_config": {"effort": effort},
    }
    if system:
        out["system"] = system
    choice = body.get("tool_choice")
    if choice not in (None, "auto", "none"):
        raise CloudRefused("a forced tool_choice is not supported by the cloud model")
    if tools := _claude_tools(body.get("tools")):
        out["tools"] = tools
        if choice == "none":
            out["tool_choice"] = {"type": "none"}
        elif body.get("parallel_tool_calls") is False:
            out["tool_choice"] = {"type": "auto", "disable_parallel_tool_use": True}
    stop = body.get("stop")
    stops = [stop] if isinstance(stop, str) else stop if isinstance(stop, list) else []
    if stops := [str(s) for s in stops if str(s).strip()]:
        out["stop_sequences"] = stops
    fmt = body.get("response_format")
    if isinstance(fmt, dict) and fmt.get("type") not in (None, "text"):
        schema = (fmt.get("json_schema") or {}).get("schema")
        if fmt.get("type") != "json_schema" or not schema:
            raise CloudRefused("this response_format is not supported by the cloud model")
        out["output_config"]["format"] = {"type": "json_schema", "schema": schema}
    return out


# -- answer: Messages API events → OpenAI ------------------------------------------------------


def _get(obj: Any, key: str) -> Any:
    return obj.get(key) if isinstance(obj, Mapping) else getattr(obj, key, None)


@dataclass
class _Call:
    """One API call: its event stream, what it used, and its reservation."""

    budget: CloudBudget
    purpose: str
    model: str
    hold: str
    max_tokens: int
    input_estimate: int
    stream: Any = None
    usage: dict[str, int] = field(default_factory=dict)
    final: bool = False  # the API gave the final usage
    cost_usd: float | None = None
    stop_reason: str = ""
    message_id: str = ""

    def deltas(self) -> Iterator[dict[str, Any]]:
        """The visible answer as OpenAI deltas (text and tool calls)."""
        index, bare = -1, False  # bare: a tool call without arguments so far
        for ev in self.stream:
            kind = _get(ev, "type")
            if kind == "message_start":
                msg = _get(ev, "message")
                self.message_id = str(_get(msg, "id") or "")
                self._use(_get(msg, "usage"))
            elif kind == "content_block_start":
                block = _get(ev, "content_block")
                if _get(block, "type") == "tool_use":
                    index, bare = index + 1, True
                    call = {
                        "index": index,
                        "id": str(_get(block, "id")),
                        "type": "function",
                        "function": {"name": str(_get(block, "name")), "arguments": ""},
                    }
                    yield {"tool_calls": [call]}
            elif kind == "content_block_delta":
                delta = _get(ev, "delta")
                if _get(delta, "type") == "text_delta" and _get(delta, "text"):
                    yield {"content": str(_get(delta, "text"))}
                elif _get(delta, "type") == "input_json_delta" and _get(delta, "partial_json"):
                    bare = False
                    part = {"arguments": str(_get(delta, "partial_json"))}
                    yield {"tool_calls": [{"index": index, "function": part}]}
            elif kind == "content_block_stop" and bare:
                bare = False
                yield {"tool_calls": [{"index": index, "function": {"arguments": "{}"}}]}
            elif kind == "message_delta":
                self.stop_reason = str(_get(_get(ev, "delta"), "stop_reason") or "")
                self._use(_get(ev, "usage"))
                self.final = _get(_get(ev, "usage"), "output_tokens") is not None
            elif kind == "message_stop":
                return
        raise CloudBroken("the stream ended before the answer was complete")

    def _use(self, usage: Any) -> None:
        for k in _USAGE_KEYS:  # counts are cumulative: the latest one holds
            if (v := _get(usage, k)) is not None:
                self.usage[k] = int(v)

    def settle(self) -> None:
        """Record the call, once: what the API reported, else the most it can be."""
        if self.cost_usd is not None:
            return
        usage = dict(self.usage)
        who = self.purpose
        if not self.final:
            usage["output_tokens"] = self.max_tokens
            if "input_tokens" not in usage:
                usage["cache_creation_input_tokens"] = self.input_estimate
            who += " (upper bound)"
        self.cost_usd = self.budget.cost(self.model, usage)
        try:
            self.budget.record(self.purpose, self.model, usage, who=who)
        except OSError as exc:
            # The reservation stays, and is written down when it expires.
            log.error("gateway: $%.4f not written to the ledger (%s)", self.cost_usd, exc)
            return
        self.budget.release(self.hold)

    def release(self) -> None:
        """Nothing was spent."""
        if self.cost_usd is None:
            self.cost_usd = 0.0
            self.budget.release(self.hold)

    def close(self) -> None:
        self.settle()
        close = getattr(self.stream, "close", None)
        if callable(close):
            try:
                close()
            except Exception as exc:  # noqa: BLE001 — the answer is over either way
                log.debug("gateway: closing the cloud stream: %s", type(exc).__name__)

    def openai_usage(self) -> dict[str, Any]:
        u = {k: self.usage.get(k, 0) for k in _USAGE_KEYS}
        cached = u["cache_read_input_tokens"]
        prompt = u["input_tokens"] + cached + u["cache_creation_input_tokens"]
        return {
            "prompt_tokens": prompt,
            "completion_tokens": u["output_tokens"],
            "total_tokens": prompt + u["output_tokens"],
            "prompt_tokens_details": {"cached_tokens": cached},
        }

    def finish_reason(self) -> str:
        if self.stop_reason not in FINISH:
            raise CloudBroken(f"the answer stopped with {self.stop_reason or 'no reason'!r}")
        return FINISH[self.stop_reason]


@dataclass(frozen=True)
class CloudUpstream:
    name: str
    gate: bool = False  # as passthrough.Upstream


@dataclass
class CloudReply:
    """Claude's answer with the surface of ``passthrough.Reply``."""

    upstream: CloudUpstream
    call: _Call
    deltas: Iterator[dict[str, Any]] = field(default_factory=lambda: iter(()))
    first: dict[str, Any] = field(default_factory=dict)
    body: bytes = b""
    content_type: str = "application/json"
    tried: list[str] = field(default_factory=list)
    url: str = "anthropic-api"
    status: int = 200
    record: Callable[[Sequence[bytes]], None] | None = None  # gets the whole answer

    def recorded(self, record: Callable[[Sequence[bytes]], None] | None) -> CloudReply:
        """This reply; ``record`` gets the raw answer before the client has all of it."""
        self.record = record
        if self.body and record is not None:
            record([self.body])
        return self

    @property
    def cost_usd(self) -> float:
        return self.call.cost_usd or 0.0

    def _chunk(self, delta: dict[str, Any], finish: str | None = None, **extra: Any) -> bytes:
        data = {
            "id": f"chatcmpl-{self.call.message_id}",
            "object": "chat.completion.chunk",
            "created": int(time.time()),
            "model": self.call.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            **extra,
        }
        return f"data: {json.dumps(data, ensure_ascii=False)}\n\n".encode()

    def lines(self) -> Iterator[bytes]:
        sent: list[bytes] = []
        for line in self._lines():
            if self.record is not None:
                sent.append(line)
                if line.strip() == b"data: [DONE]":
                    self.record(sent)
            yield line

    def _lines(self) -> Iterator[bytes]:
        try:
            yield self._chunk({"role": "assistant", **self.first})
            for delta in self.deltas:
                yield self._chunk(delta)
            finish = self.call.finish_reason()
        except CloudBroken:
            raise
        except Exception as exc:
            raise CloudBroken(type(exc).__name__) from exc
        self.call.settle()
        yield self._chunk({}, finish, usage=self.call.openai_usage())
        yield b"data: [DONE]\n\n"

    def close(self) -> None:
        self.call.close()


def _completion(call: _Call, deltas: list[dict[str, Any]]) -> bytes:
    text: list[str] = []
    calls: list[dict[str, Any]] = []
    for d in deltas:
        text.append(d.get("content") or "")
        for tc in d.get("tool_calls") or []:
            if "id" in tc:
                calls.append({k: v for k, v in tc.items() if k != "index"})
            else:
                calls[tc["index"]]["function"]["arguments"] += tc["function"]["arguments"]
    for c in calls:
        c["function"]["arguments"] = c["function"]["arguments"] or "{}"
    msg: dict[str, Any] = {"role": "assistant", "content": "".join(text) or None}
    if calls:
        msg["tool_calls"] = calls
    data = {
        "id": f"chatcmpl-{call.message_id}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": call.model,
        "choices": [{"index": 0, "message": msg, "finish_reason": call.finish_reason()}],
        "usage": call.openai_usage(),
    }
    return json.dumps(data, ensure_ascii=False).encode("utf-8")


# -- the backend -------------------------------------------------------------------------------


class CloudCoder:
    """Claude behind the coding models. ``budget`` is the spend ledger, ``None``
    when ``llm.yaml`` has no ``budget`` block (then every call is refused)."""

    def __init__(
        self,
        budget: CloudBudget | None,
        route: CloudRoute | None = None,
        *,
        client: Any = None,
        api_key: str | None = None,
        timeout_s: float = 600.0,
        notify: Callable[[str], None] | None = None,
    ) -> None:
        self.budget = budget
        self.route = route or CloudRoute()
        self.api_key = os.environ.get("ANTHROPIC_API_KEY", "") if api_key is None else api_key
        self.timeout_s = timeout_s
        self._client = client  # injected in tests; built lazily otherwise
        self._notify = notify or _budget_notice
        self._noticed: dict[str, date] = {}
        self._lock = threading.Lock()

    def _sdk(self) -> Any:
        with self._lock:
            if self._client is None:
                if not self.api_key:
                    raise CloudRefused("ANTHROPIC_API_KEY is not set")
                try:
                    import anthropic
                except ImportError as exc:
                    raise CloudRefused("anthropic SDK not installed (cloud extra)") from exc
                # No SDK retries: a call that timed out may have been billed, and
                # each one must be recorded.
                self._client = anthropic.Anthropic(
                    api_key=self.api_key, timeout=self.timeout_s, max_retries=0
                )
            return self._client

    def _budget_reached(self, b: CloudBudget, purpose: str) -> None:
        """Tell the owner, once a day per purpose (not when its cap is 0 = off)."""
        today = b.clock().date()
        with self._lock:
            if b.daily_caps[purpose] <= 0 or self._noticed.get(purpose) == today:
                return
            self._noticed[purpose] = today
        try:
            self._notify(purpose)
        except Exception as exc:  # noqa: BLE001 — a notice never breaks a request
            log.warning("gateway: budget notice failed (%s)", type(exc).__name__)

    def _reserve(
        self, model: str, kwargs: dict[str, Any], purpose: str, limit: float | None
    ) -> _Call:
        b = self.budget
        if b is None:
            raise CloudRefused("no budget block in llm.yaml: cloud calls are off")
        if purpose not in b.daily_caps:
            raise CloudRefused(f"no daily cap for purpose {purpose!r}")
        if model not in DEFAULT_PRICES and model not in (b.prices or {}):
            raise CloudRefused(f"no price for {model}")
        # A token is at least one byte: an upper bound for any text.
        tokens = sum(
            len(json.dumps(kwargs.get(k), ensure_ascii=False).encode("utf-8", "replace"))
            for k in ("system", "messages", "tools", "output_config")
        )
        tokens += TOOLS_OVERHEAD_TOKENS if kwargs.get("tools") else 0
        # As a cache write, the dearest way an input token can be billed.
        most = {"cache_creation_input_tokens": tokens, "output_tokens": kwargs["max_tokens"]}
        usd = b.cost(model, most)
        if limit is not None and usd > limit:
            raise CloudRefused(f"the call may cost ${usd:.2f}, over the caller's ${limit:.2f}")
        hold = b.reserve(purpose, usd, book=model)
        if hold is None:
            self._budget_reached(b, purpose)
            raise CloudRefused(f"the {purpose} allowance does not cover the call (≤ ${usd:.2f})")
        return _Call(b, purpose, model, hold, kwargs["max_tokens"], tokens)

    def open(
        self,
        body: Mapping[str, Any],
        *,
        stream: bool,
        route: CloudRoute | None = None,
        limit_usd: float | None = None,
    ) -> CloudReply:
        """Ask Claude; returns once the first visible piece (streaming) or the
        whole answer is there. :class:`CloudRefused` before that, also when the
        call could cost more than ``limit_usd``."""
        r = route or self.route
        model = r.model_id()
        kwargs = to_claude(body, model=model, max_tokens=r.max_tokens, effort=r.effort)
        client = self._sdk()
        call = self._reserve(model, kwargs, r.purpose, limit_usd)
        reply = CloudReply(CloudUpstream(UPSTREAM_PREFIX + model), call)
        try:
            call.stream = client.messages.create(**kwargs, stream=True)
            reply.deltas = call.deltas()
            if stream:
                reply.first = next(reply.deltas, {})
                reply.content_type = "text/event-stream"
            else:
                reply.body = _completion(call, list(reply.deltas))
                call.close()
            return reply
        except BaseException as exc:
            if not call.usage and not_billed(exc):
                call.release()
            call.close()
            if not isinstance(exc, Exception):
                raise
            # The API's error text may quote the request: keep its kind only.
            code = getattr(exc, "status_code", None)
            why = f"{type(exc).__name__}{f' {code}' if code else ''}"
            refused = CloudRefused(f"the cloud call failed: {why}")
            refused.cost_usd = call.cost_usd or 0.0
            raise refused from exc


def _budget_notice(purpose: str) -> None:
    from llm_gate.owner.notify import notify

    notify(key="proxy.budget_reached", params={"purpose": purpose}, kind="budget")


__all__ = [
    "CLOUD_HEADER",
    "COST_HEADER",
    "MAX_HEADER",
    "PURPOSE_CODE",
    "PURPOSE_EVAL",
    "UPSTREAM_PREFIX",
    "CloudBroken",
    "CloudCoder",
    "CloudRefused",
    "CloudReply",
    "CloudRoute",
    "header_allows",
    "max_usd",
    "to_claude",
]

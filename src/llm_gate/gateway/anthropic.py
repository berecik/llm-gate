# SPDX-License-Identifier: AGPL-3.0-or-later
"""The Anthropic Messages protocol on the gateway, for local coding models.

Claude Code and other Anthropic-protocol clients (``ANTHROPIC_BASE_URL`` =
the gateway) reach the coding models of :mod:`.passthrough` through
``POST /v1/messages`` and ``POST /v1/messages/count_tokens``. A request is
translated to OpenAI chat-completions, sent down the same pass-through path
(upstreams in order, failover only before the first byte, opt-in RAG) and the
answer is translated back — a stream event by event.

* **Local models.** A requested Claude name is looked up in ``llm.yaml
  gateway.anthropic.models`` (name or glob → a served *code model*). A code
  model only has local upstreams (``cloud: true`` mesh resources are refused
  in ``code_models_from_config``). Claude answers only as the fallback of a code
  model with ``cloud_fallback: true``, for a request sent with
  ``X-LLM-Gate-Cloud: allow`` that holds nothing private (:mod:`.cloud_code`).
  An unmapped name is a 404 naming what is served.
* Wire format from the official docs (platform.claude.com, Messages API,
  streaming, errors), checked against what Claude Code 2.1.357 sends:
  ``system`` as string or blocks, ``system`` messages mid-conversation, text /
  image / document / ``tool_use`` / ``tool_result`` / ``thinking`` blocks,
  ``tools`` with ``input_schema``, ``tool_choice``, ``stop_sequences``,
  ``max_tokens``, ``output_config.format``. ``cache_control``, ``metadata``,
  ``context_management``, ``thinking`` options, effort, server tools and
  deferred tools are dropped (the upstream can't honour them).
* The upstream's ``reasoning_content`` becomes a ``thinking`` block. When the
  client asked for ``display: omitted`` (Claude Code does) the text is not
  shown, but it rides along in the block's opaque ``signature`` so the next
  turn hands the model its own reasoning back as ``reasoning_content``. The
  signature is ``llm-gate:`` + base64; the prefix of the earlier embedded
  version (``blazen-local:``) is still accepted on input.
* Images and binary documents become a short text note: the local models
  are text-only.
* ``count_tokens`` is an estimate (characters / 4) — no upstream call.
"""

from __future__ import annotations

import base64
import binascii
import fnmatch
import http.client
import json
import logging
import math
import secrets
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler
from typing import Any

from llm_gate.gateway.cloud_code import COST_HEADER, CloudReply, max_usd
from llm_gate.gateway.logtext import MESSAGE_CHARS, shown
from llm_gate.gateway.passthrough import (
    PRIVATE_WEIGHTS_HEADER,
    NoUpstream,
    Passthrough,
    Settle,
    Spent,
    _host,
    told_guest,
    usage_of,
)
from llm_gate.gateway.usage_log import ToolCalls

log = logging.getLogger("llm_gate.gateway")

MESSAGES_PATH = "/v1/messages"
COUNT_PATH = "/v1/messages/count_tokens"
SIGNATURE_PREFIX = "llm-gate:"
#: signature prefixes still decoded on input (the earlier embedded version's)
LEGACY_SIGNATURE_PREFIXES = ("blazen-local:",)
IMAGE_NOTE = "[image omitted: the local model cannot see images]"
DOCUMENT_NOTE = "[document omitted: the local model reads text only]"
STOP_REASONS = {
    "stop": "end_turn",
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "content_filter": "refusal",
}
ERROR_TYPES = {
    400: "invalid_request_error",
    401: "authentication_error",
    403: "permission_error",
    404: "not_found_error",
    413: "request_too_large",
    429: "rate_limit_error",
    500: "api_error",
    502: "api_error",
    503: "overloaded_error",
    504: "timeout_error",
    529: "overloaded_error",
}


class AnthropicError(Exception):
    """A request answered with an Anthropic-shaped error."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


class EmptyMessages(AnthropicError):
    """``messages: []`` in an otherwise valid request: what Claude Code's probes
    send. Still a 400, as the protocol says, but not worth an entry in the log."""

    def __init__(self) -> None:
        super().__init__(400, "messages: must be a non-empty list")


def error_body(status: int, message: str, request_id: str = "") -> dict[str, Any]:
    out: dict[str, Any] = {
        "type": "error",
        "error": {
            "type": ERROR_TYPES.get(
                status, "api_error" if status >= 500 else "invalid_request_error"
            ),
            "message": message,
        },
    }
    if request_id:
        out["request_id"] = request_id
    return out


def new_request_id() -> str:
    return "req_" + secrets.token_hex(12)


# -- config --------------------------------------------------------------------------------


@dataclass(frozen=True)
class AnthropicConfig:
    """``gateway.anthropic``: requested name (exact or glob) → served code model."""

    models: tuple[tuple[str, str], ...] = ()
    max_tokens_cap: int = 32768

    @classmethod
    def from_config(
        cls, cfg: Mapping[str, Any] | None, served: Callable[[str], bool]
    ) -> AnthropicConfig:
        c = dict(cfg or {})
        pairs: list[tuple[str, str]] = []
        for pattern, target in dict(c.get("models") or {}).items():
            if not served(str(target)):
                log.warning(
                    "gateway: anthropic model %r → %r: not a served code model — skipped",
                    pattern,
                    target,
                )
                continue
            pairs.append((str(pattern), str(target)))
        return cls(tuple(pairs), int(c.get("max_tokens_cap", cls.max_tokens_cap)))

    def target(self, requested: str, served: Callable[[str], bool]) -> str | None:
        """The code model for ``requested``: an exact mapping, then the first glob
        that matches, then a code model's own name (``gate-code``, ``gate-code+rag``)."""
        for pattern, target in self.models:
            if requested == pattern:
                return target
        for pattern, target in self.models:
            if fnmatch.fnmatchcase(requested, pattern):
                return target
        return requested if served(requested) else None


# -- request: Anthropic → OpenAI -------------------------------------------------------------


def _obj(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _text_of_blocks(blocks: Any, where: str) -> str:
    if isinstance(blocks, str):
        return blocks
    if not isinstance(blocks, list):
        raise AnthropicError(400, f"{where}: must be a string or a list of blocks")
    parts = []
    for b in blocks:
        if not isinstance(b, dict):
            raise AnthropicError(400, f"{where}: each block must be an object")
        if b.get("type") == "text":
            parts.append(str(b.get("text", "")))
    return "\n\n".join(parts)


def _document_text(b: Mapping[str, Any]) -> str:
    src = b.get("source") or {}
    if isinstance(src, dict) and src.get("type") == "text":
        return str(src.get("data", ""))
    if isinstance(src, dict) and src.get("type") == "content":
        return _text_of_blocks(src.get("content") or [], "document")
    return DOCUMENT_NOTE


def _part(b: Mapping[str, Any]) -> str | None:
    """A user-side block as text for the upstream (None = nothing to send)."""
    kind = b.get("type")
    if kind == "text":
        return str(b.get("text", ""))
    if kind == "image":
        return IMAGE_NOTE
    if kind == "document":
        title = b.get("title")
        body = _document_text(b)
        return f"{title}\n{body}" if title else body
    if kind == "search_result":
        return "\n".join(
            filter(
                None,
                [
                    str(b.get("title") or ""),
                    str(b.get("source") or ""),
                    _text_of_blocks(b.get("content") or [], "search_result"),
                ],
            )
        )
    return None  # server-tool blocks, container uploads, ...: not the model's to see


def _tool_result_text(b: Mapping[str, Any]) -> str:
    content = b.get("content")
    if content is None:
        text = ""
    elif isinstance(content, str):
        text = content
    elif isinstance(content, list):
        text = "\n".join(p for p in (_part(c) for c in content if isinstance(c, dict)) if p)
    else:
        raise AnthropicError(400, "tool_result content must be a string or a list")
    if b.get("is_error") or b.get("status") == "failed":
        return f"[tool error]\n{text}"
    return text


def _reasoning_of(b: Mapping[str, Any]) -> str:
    """A thinking block's reasoning: its text, or what we packed into its signature."""
    text = str(b.get("thinking") or "")
    if text:
        return text
    sig = str(b.get("signature") or "")
    for prefix in (SIGNATURE_PREFIX, *LEGACY_SIGNATURE_PREFIXES):
        if sig.startswith(prefix):
            try:
                return base64.b64decode(sig[len(prefix) :]).decode("utf-8")
            except (binascii.Error, UnicodeDecodeError):
                return ""
    return ""


def _messages(body: Mapping[str, Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    system = body.get("system")
    if system:
        out.append({"role": "system", "content": _text_of_blocks(system, "system")})
    msgs = body.get("messages")
    if msgs == []:
        raise EmptyMessages
    if not isinstance(msgs, list):
        raise AnthropicError(400, "messages: must be a non-empty list")
    for i, m in enumerate(msgs):
        if not isinstance(m, dict):
            raise AnthropicError(400, f"messages.{i}: must be an object")
        role, content = m.get("role"), m.get("content")
        if isinstance(content, str):
            content = [{"type": "text", "text": content}]
        if not isinstance(content, list):
            raise AnthropicError(400, f"messages.{i}.content: must be a string or a list")
        blocks = [b for b in content if isinstance(b, dict)]
        if role == "system":
            # A system message mid-conversation (Claude Code's environment block):
            # some chat templates allow a system turn only first, so it goes in as
            # user text, wrapped — the same bytes every turn, so the cache holds.
            sys_text = _text_of_blocks(blocks, f"messages.{i}")
            out.append({"role": "user", "content": f"<system>\n{sys_text}\n</system>"})
        elif role == "user":
            for b in blocks:  # tool results first: they answer the previous turn
                if b.get("type") == "tool_result":
                    out.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(b.get("tool_use_id", "")),
                            "content": _tool_result_text(b),
                        }
                    )
            parts = [
                p
                for p in (_part(b) for b in blocks if b.get("type") != "tool_result")
                if p is not None
            ]
            if parts:
                out.append(
                    {"role": "user", "content": "\n\n".join(parts) if len(parts) > 1 else parts[0]}
                )
        elif role == "assistant":
            text: list[str] = []
            reasoning: list[str] = []
            calls: list[dict[str, Any]] = []
            for b in blocks:
                kind = b.get("type")
                if kind == "text":
                    text.append(str(b.get("text", "")))
                elif kind == "thinking":
                    reasoning.append(_reasoning_of(b))
                elif kind == "tool_use":
                    calls.append(
                        {
                            "id": str(b.get("id", "")),
                            "type": "function",
                            "function": {
                                "name": str(b.get("name", "")),
                                "arguments": json.dumps(b.get("input") or {}, ensure_ascii=False),
                            },
                        }
                    )
            msg: dict[str, Any] = {"role": "assistant", "content": "".join(text)}
            if any(reasoning):
                msg["reasoning_content"] = "\n\n".join(r for r in reasoning if r)
            if calls:
                msg["tool_calls"] = calls
            out.append(msg)
        else:
            raise AnthropicError(400, f"messages.{i}.role: unsupported role {role!r}")
    return out


def _tools(tools: Any) -> list[dict[str, Any]]:
    out = []
    dropped = 0
    for t in tools or []:
        if (
            not isinstance(t, dict)
            or t.get("type") not in (None, "custom")
            or t.get("defer_loading")
            or "input_schema" not in t
        ):
            dropped += 1  # server tools / deferred tools: nothing local can run them
            continue
        fn: dict[str, Any] = {
            "name": str(t.get("name", "")),
            "parameters": t.get("input_schema") or {"type": "object"},
        }
        if t.get("description"):
            fn["description"] = str(t["description"])
        out.append({"type": "function", "function": fn})
    if dropped:
        log.debug("gateway: anthropic: %d tool(s) the upstream can't run dropped", dropped)
    return out


def to_openai(body: Mapping[str, Any], *, model: str, max_tokens_cap: int) -> dict[str, Any]:
    """An Anthropic Messages body → an OpenAI chat-completions body for ``model``."""
    if not isinstance(body.get("max_tokens"), int) or body["max_tokens"] < 1:
        raise AnthropicError(400, "max_tokens: a positive integer is required")
    out: dict[str, Any] = {
        "model": model,
        "messages": _messages(body),
        "max_tokens": min(int(body["max_tokens"]), max_tokens_cap),
    }
    stream = body.get("stream")
    if stream is not None and not isinstance(stream, bool):
        raise AnthropicError(400, "stream: must be true or false")
    if stream:
        out["stream"] = True
        out["stream_options"] = {"include_usage": True}
    for k in ("temperature", "top_p", "top_k"):
        if isinstance(body.get(k), (int, float)) and not isinstance(body.get(k), bool):
            out[k] = body[k]
    stops = body.get("stop_sequences")
    if isinstance(stops, list) and stops:
        out["stop"] = [str(s) for s in stops]
    tools = _tools(body.get("tools"))
    choice = _obj(body.get("tool_choice"))
    kind = choice.get("type")
    if tools and kind != "none":
        out["tools"] = tools
        if kind == "any":
            out["tool_choice"] = "required"
        elif kind == "tool":
            out["tool_choice"] = {"type": "function", "function": {"name": str(choice.get("name"))}}
        if choice.get("disable_parallel_tool_use"):
            out["parallel_tool_calls"] = False
    thinking = _obj(body.get("thinking"))
    if thinking.get("type") == "disabled":
        out["chat_template_kwargs"] = {"enable_thinking": False}
    fmt = _obj(body.get("output_config")).get("format")
    if isinstance(fmt, dict) and fmt.get("type") == "json_schema" and fmt.get("schema"):
        out["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "output", "schema": fmt["schema"]},
        }
    if "x_rag" in body:
        out["x_rag"] = body["x_rag"]
    return out


def count_tokens(body: Mapping[str, Any]) -> dict[str, int]:
    """An estimate: characters of what the upstream would see / 4."""
    probe = {**body, "max_tokens": 1}
    msgs = _messages(probe)
    chars = sum(len(json.dumps(m, ensure_ascii=False)) for m in msgs)
    chars += sum(len(json.dumps(t, ensure_ascii=False)) for t in _tools(body.get("tools")))
    return {"input_tokens": max(1, math.ceil(chars / 4))}


# -- answer: OpenAI → Anthropic -------------------------------------------------------------


def _signature(reasoning: str, shown: bool) -> str:
    if shown:
        return SIGNATURE_PREFIX
    return SIGNATURE_PREFIX + base64.b64encode(reasoning.encode("utf-8")).decode("ascii")


def _usage(u: Mapping[str, Any]) -> dict[str, int]:
    cached = int(u.get("cached", 0) or 0)
    prompt = int(u.get("prompt_tokens", 0) or 0)
    return {
        "input_tokens": max(0, prompt - cached),
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": cached,
        "output_tokens": int(u.get("completion_tokens", 0) or 0),
    }


def _msg_id(upstream_id: Any) -> str:
    s = str(upstream_id or "")
    return "msg_" + (s.removeprefix("chatcmpl-") or secrets.token_hex(12))


def _tool_input(arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, dict):
        return arguments
    try:
        val = json.loads(arguments or "{}")
    except (TypeError, ValueError):
        log.info("gateway: anthropic: tool arguments are not JSON — passed as _raw")
        return {"_raw": str(arguments)}
    return val if isinstance(val, dict) else {"_value": val}


def from_openai(data: Mapping[str, Any], *, model: str, show_thinking: bool) -> dict[str, Any]:
    """A non-streamed OpenAI answer → an Anthropic Message."""
    choices = data.get("choices") or [{}]
    ch = choices[0] if isinstance(choices[0], dict) else {}
    msg = ch.get("message") or {}
    content: list[dict[str, Any]] = []
    reasoning = str(msg.get("reasoning_content") or "")
    if reasoning:
        content.append(
            {
                "type": "thinking",
                "thinking": reasoning if show_thinking else "",
                "signature": _signature(reasoning, show_thinking),
            }
        )
    text = msg.get("content")
    if isinstance(text, str) and text.strip():
        content.append({"type": "text", "text": text})
    calls = msg.get("tool_calls") or []
    for c in calls:
        fn = c.get("function") or {}
        content.append(
            {
                "type": "tool_use",
                "id": str(c.get("id") or _tool_id()),
                "name": str(fn.get("name", "")),
                "input": _tool_input(fn.get("arguments")),
            }
        )
    stop = STOP_REASONS.get(str(ch.get("finish_reason") or "stop"), "end_turn")
    if calls and stop == "end_turn":
        stop = "tool_use"
    return {
        "id": _msg_id(data.get("id")),
        "type": "message",
        "role": "assistant",
        "model": model,
        "content": content,
        "stop_reason": stop,
        "stop_sequence": None,
        "usage": _usage(usage_of(dict(data))),
    }


def _tool_id() -> str:
    return "toolu_" + secrets.token_hex(12)


def sse(event: str, data: Mapping[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n".encode()


@dataclass
class StreamTranslator:
    """OpenAI SSE lines in, Anthropic SSE events out (one content block open at a
    time, in the order the upstream produced them)."""

    model: str
    show_thinking: bool = True
    message_id: str = ""
    _started: bool = False
    _open: str = ""  # "", text, thinking, tool
    _index: int = -1
    _tool_index: int | None = None
    _pending_ws: str = ""  # whitespace before any text: held, maybe dropped
    _reasoning: list[str] = field(default_factory=list)
    _finish: str = ""
    _saw_tool: bool = False
    usage: dict[str, Any] = field(default_factory=dict)
    done: bool = False

    def _start(self, upstream_id: Any) -> Iterator[bytes]:
        if self._started:
            return
        self._started = True
        self.message_id = self.message_id or _msg_id(upstream_id)
        yield sse(
            "message_start",
            {
                "type": "message_start",
                "message": {
                    "id": self.message_id,
                    "type": "message",
                    "role": "assistant",
                    "content": [],
                    "model": self.model,
                    "stop_reason": None,
                    "stop_sequence": None,
                    "usage": {"input_tokens": 0, "output_tokens": 0},
                },
            },
        )

    def _close(self) -> Iterator[bytes]:
        if not self._open:
            return
        if self._open == "thinking":
            yield sse(
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": self._index,
                    "delta": {
                        "type": "signature_delta",
                        "signature": _signature("".join(self._reasoning), self.show_thinking),
                    },
                },
            )
            self._reasoning = []
        yield sse("content_block_stop", {"type": "content_block_stop", "index": self._index})
        self._open, self._tool_index = "", None

    def _begin(self, kind: str, block: dict[str, Any]) -> Iterator[bytes]:
        yield from self._close()
        self._index += 1
        self._open = kind
        yield sse(
            "content_block_start",
            {"type": "content_block_start", "index": self._index, "content_block": block},
        )

    def feed(self, line: bytes) -> Iterator[bytes]:
        """One upstream SSE line → zero or more Anthropic events."""
        s = line.strip()
        if not s.startswith(b"data:"):
            return
        payload = s[len(b"data:") :].strip()
        if payload == b"[DONE]":
            self.done = True
            return
        try:
            data = json.loads(payload)
        except (ValueError, RecursionError):
            return
        if not isinstance(data, dict):
            return
        if "error" in data and not data.get("choices"):
            raise AnthropicError(
                502,
                str(
                    (data.get("error") or {}).get("message")
                    if isinstance(data.get("error"), dict)
                    else data.get("error")
                ),
            )
        yield from self._start(data.get("id"))
        self.usage.update(usage_of(data))
        for ch in data.get("choices") or []:
            if not isinstance(ch, dict):
                continue
            delta = ch.get("delta") or {}
            yield from self._delta(delta)
            if ch.get("finish_reason"):
                self._finish = str(ch["finish_reason"])

    def _delta(self, delta: Mapping[str, Any]) -> Iterator[bytes]:
        reasoning = delta.get("reasoning_content")
        if isinstance(reasoning, str) and reasoning:
            if self._open != "thinking":
                yield from self._begin(
                    "thinking", {"type": "thinking", "thinking": "", "signature": ""}
                )
            self._reasoning.append(reasoning)
            if self.show_thinking or len(self._reasoning) == 1:  # omitted: one empty delta
                yield sse(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": self._index,
                        "delta": {
                            "type": "thinking_delta",
                            "thinking": reasoning if self.show_thinking else "",
                        },
                    },
                )
        text = delta.get("content")
        if isinstance(text, str) and text:
            if self._open != "text":
                if not text.strip():
                    self._pending_ws += text
                    text = ""
                else:
                    yield from self._begin("text", {"type": "text", "text": ""})
                    text, self._pending_ws = self._pending_ws + text, ""
            if text:
                yield sse(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": self._index,
                        "delta": {"type": "text_delta", "text": text},
                    },
                )
        for call in delta.get("tool_calls") or []:
            if not isinstance(call, dict):
                continue
            idx = call.get("index", 0)
            fn = call.get("function") or {}
            if self._open != "tool" or idx != self._tool_index:
                self._saw_tool = True
                self._pending_ws = ""
                yield from self._begin(
                    "tool",
                    {
                        "type": "tool_use",
                        "id": str(call.get("id") or _tool_id()),
                        "name": str(fn.get("name", "")),
                        "input": {},
                    },
                )
                self._tool_index = idx
            args = fn.get("arguments")
            if isinstance(args, str) and args:
                yield sse(
                    "content_block_delta",
                    {
                        "type": "content_block_delta",
                        "index": self._index,
                        "delta": {"type": "input_json_delta", "partial_json": args},
                    },
                )

    def finish(self) -> Iterator[bytes]:
        """Close the message (after [DONE] or the end of the upstream stream)."""
        yield from self._start(None)
        yield from self._close()
        stop = STOP_REASONS.get(self._finish or "stop", "end_turn")
        if self._saw_tool and stop == "end_turn":
            stop = "tool_use"
        yield sse(
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop, "stop_sequence": None},
                "usage": _usage(self.usage),
            },
        )
        yield sse("message_stop", {"type": "message_stop"})

    def error(self, message: str, status: int = 502) -> bytes:
        return sse("error", error_body(status, message))


# -- HTTP ---------------------------------------------------------------------------------------


def _chunk(wfile: Any, data: bytes) -> None:
    wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
    wfile.flush()


def send_error(
    h: BaseHTTPRequestHandler,
    status: int,
    message: str,
    request_id: str = "",
    headers: Mapping[str, str] | None = None,
) -> None:
    rid = request_id or new_request_id()
    data = json.dumps(error_body(status, message, rid), ensure_ascii=False).encode()
    h.close_connection = True
    h.send_response(status)
    h.send_header("Content-Type", "application/json")
    h.send_header("request-id", rid)
    for k, v in (headers or {}).items():
        h.send_header(k, v)
    h.send_header("Content-Length", str(len(data)))
    h.end_headers()
    h.wfile.write(data)


def _upstream_message(raw: bytes) -> str:
    try:
        d = json.loads(raw)
    except (ValueError, RecursionError):
        return raw[:300].decode("utf-8", "replace")
    err = d.get("error") if isinstance(d, dict) else None
    if isinstance(err, dict):
        return str(err.get("message") or err)
    return str(err or d)[:300]


def serve(
    h: BaseHTTPRequestHandler,
    pt: Passthrough,
    cfg: AnthropicConfig,
    route: str,
    body: Any,
    *,
    client: str,
    trusted: bool,
    query_of: Callable[[Any], str],
    guest: str = "",
    knowledge: bool = True,
    spent: Spent | None = None,
    forwarded: bool = False,
    abroad: bool = True,
) -> None:
    """Answer ``POST /v1/messages`` or ``/v1/messages/count_tokens`` on ``h``.
    ``guest``, ``knowledge``, ``spent``, ``forwarded``, ``abroad``: as for
    :func:`.passthrough.relay`."""
    rid = new_request_id()
    started = time.monotonic()
    try:
        if not isinstance(body, dict):
            raise AnthropicError(400, "body must be an object")
        if route == COUNT_PATH:
            result = count_tokens(body)
            data = json.dumps(result).encode()
            h.send_response(200)
            h.send_header("Content-Type", "application/json")
            h.send_header("request-id", rid)
            h.send_header("Content-Length", str(len(data)))
            h.end_headers()
            h.wfile.write(data)
            return
        requested = str(body.get("model") or "")
        target = cfg.target(requested, lambda n: pt.resolve(n) is not None)
        found = pt.resolve(target) if target else None
        if found is None:
            names = [p for p, _ in cfg.models] + pt.names()
            raise AnthropicError(
                404,
                f"model {requested!r} is not served here (local models "
                f"only); valid: {', '.join(names) or 'none configured'}",
            )
        model, suffix = found
        show = _obj(body.get("thinking")).get("display") != "omitted"
        oai = to_openai(body, model=model.name, max_tokens_cap=cfg.max_tokens_cap)
    except AnthropicError as exc:
        if isinstance(exc, EmptyMessages):
            log.debug("gateway %s anthropic %s → 400 (probe: empty messages)", client, route)
        else:
            why = shown(exc, MESSAGE_CHARS)
            log.info("gateway %s anthropic %s → %d (%s)", client, route, exc.status, why)
        send_error(h, exc.status, str(exc), rid)
        return
    stream = bool(oai.get("stream"))
    rag = knowledge and pt.wants_rag(model, suffix, oai)
    fwd, passages, private = pt.prepare(
        oai, model, rag=rag, trusted=trusted, query_of=query_of, guest=guest
    )
    try:
        leave = pt.may_leave(h.headers, oai, private)
        reply = pt.open(
            model,
            fwd,
            stream=stream,
            cloud_ok=leave and not guest and pt.cloud is not None,
            may_leave=leave and abroad,
            forwarded=forwarded,
            private=private,
            limit_usd=max_usd(h.headers),
            asked=oai.get("messages"),
        )
    except NoUpstream as exc:
        log.info("gateway %s anthropic %s → 503 (%s)", client, model.name, exc.logged)
        pt.count("anthropic", model, 503, time.monotonic() - started)
        send_error(h, 503, told_guest(exc) if guest else str(exc), rid)
        return
    ttfb = time.monotonic() - started
    outcome = "ok"
    usage: dict[str, Any] = {}
    calls = ToolCalls()
    sse = stream and reply.content_type.lower().startswith("text/event-stream")
    settle = Settle(spent, sse=sse, foreign=reply.upstream.gate)
    try:
        if not 200 <= reply.status < 300:
            msg = _upstream_message(reply.body)
            outcome = f"upstream {reply.status}"
            send_error(
                h,
                reply.status if reply.status in ERROR_TYPES else 400 if reply.status < 500 else 502,
                f"{model.name}: {msg}",
                rid,
            )
            return
        if not stream:
            try:
                data = json.loads(reply.body)
            except (ValueError, RecursionError):
                outcome = "upstream sent no JSON"
                settle.feed(reply.body)
                settle(reply.status, usage)
                send_error(h, 502, f"{model.name}: the upstream answer is not JSON", rid)
                return
            msg_out = from_openai(data, model=requested, show_thinking=show)
            usage = usage_of(data)
            calls.feed(reply.body)
            settle.feed(reply.body)
            settle(reply.status, usage)
            payload = json.dumps(msg_out, ensure_ascii=False).encode("utf-8")
            h.send_response(200)
            h.send_header("Content-Type", "application/json")
            h.send_header("request-id", rid)
            if not guest:
                h.send_header("X-LLM-Gate-Upstream", reply.upstream.name)
            h.send_header("X-LLM-Gate-Passages", str(passages))
            if model.private_weights:
                h.send_header(PRIVATE_WEIGHTS_HEADER, "true")
            if isinstance(reply, CloudReply):
                h.send_header(COST_HEADER, f"{reply.cost_usd:.6f}")
            h.send_header("Content-Length", str(len(payload)))
            h.end_headers()
            h.wfile.write(payload)
            return
        h.send_response(200)
        h.send_header("Content-Type", "text/event-stream")
        h.send_header("Cache-Control", "no-cache")
        h.send_header("request-id", rid)
        if not guest:
            h.send_header("X-LLM-Gate-Upstream", reply.upstream.name)
        h.send_header("X-LLM-Gate-Passages", str(passages))
        if model.private_weights:
            h.send_header(PRIVATE_WEIGHTS_HEADER, "true")
        h.send_header("Transfer-Encoding", "chunked")
        h.end_headers()
        tr = StreamTranslator(requested, show_thinking=show)
        usage = tr.usage  # filled while it reads; also there when the client leaves
        broke = ""
        lines = reply.lines()
        while not tr.done:
            try:
                line = next(lines)
            except StopIteration:
                broke = "closed before [DONE]"
                break
            except (OSError, http.client.HTTPException) as exc:
                broke = type(exc).__name__
                break
            calls.feed(line)
            settle.feed(line)
            try:
                for ev in tr.feed(line):
                    _chunk(h.wfile, ev)
            except AnthropicError as exc:
                broke = f"upstream error: {exc}"
                break
        settle(reply.status, usage)
        if broke:
            outcome = f"upstream broke off ({broke})"
            server = "the model server" if guest else f"upstream {reply.upstream.name}"
            why = "" if guest else f" ({broke})"
            _chunk(h.wfile, tr.error(f"{model.name}: {server} broke off{why}"))
        else:
            for ev in tr.finish():
                _chunk(h.wfile, ev)
        h.wfile.write(b"0\r\n\r\n")
        h.wfile.flush()
    except (BrokenPipeError, ConnectionResetError):
        outcome = "client went away — upstream cancelled"
        h.close_connection = True
    finally:
        reply.close()  # a streaming server stops generating when its socket closes
        ok = outcome == "ok" or outcome.startswith("upstream ") and reply.status >= 400
        status = reply.status if ok else 499 if outcome.startswith("client") else 502
        pt.count("anthropic", model, status, time.monotonic() - started, ttfb, usage, calls.n)
        settle(reply.status, usage)
        log.info(
            "gateway %s anthropic %s → %s via %s@%s %d%s ttfb %.1f s, %.1f s, "
            "passages %d, tokens %s%s, %s",
            client,
            shown(requested),
            model.name,
            reply.upstream.name,
            _host(reply.url),
            reply.status,
            " (stream)" if stream else "",
            ttfb,
            time.monotonic() - started,
            passages,
            {k: usage[k] for k in sorted(usage)} or "-",
            f", failovers {len(reply.tried)}" if reply.tried else "",
            shown(outcome, MESSAGE_CHARS),
        )


__all__ = [
    "COUNT_PATH",
    "LEGACY_SIGNATURE_PREFIXES",
    "MESSAGES_PATH",
    "SIGNATURE_PREFIX",
    "AnthropicConfig",
    "AnthropicError",
    "StreamTranslator",
    "count_tokens",
    "error_body",
    "from_openai",
    "send_error",
    "serve",
    "sse",
    "to_openai",
]

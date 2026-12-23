# SPDX-License-Identifier: AGPL-3.0-or-later
"""The gate's OpenAI door, from the agent's side: one streamed
chat-completions request with tools, read chunk by chunk.

* Tool-call deltas are put together by their ``index`` (an id and a name come
  first, the arguments in pieces).
* A stream that stops before ``[DONE]`` without a finish reason, or carries
  an ``error`` event (the gate reports a broken upstream that way), raises
  :class:`StreamBroken` — what was already printed stays printed; the caller
  may ask again.
* An HTTP error, a refused connection or a timeout before the first byte
  raises :class:`GateError`; ``failover`` says whether the next model may be
  tried (unknown model, no upstream, busy, broken).
* A server that ignores ``stream`` and answers with one JSON body is read too.
"""

from __future__ import annotations

import http.client
import json
import os
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from llm_gate.slots import LEASE_ENV, PRIORITY_HEADER

FAILOVER_STATUS = frozenset({404, 408, 429, 500, 502, 503, 504})
CHAT_PATH = "/v1/chat/completions"
CLOUD_HEADER = "X-LLM-Gate-Cloud"  # may the gate fall back to Claude? allow | never


class GateError(Exception):
    def __init__(self, message: str, *, status: int = 0, failover: bool = False) -> None:
        super().__init__(message)
        self.status = status
        self.failover = failover


class StreamBroken(Exception):
    """The answer broke off after it had started."""


@dataclass(slots=True)
class ToolCall:
    id: str
    name: str
    arguments: str

    def as_message(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": "function",
            "function": {"name": self.name, "arguments": self.arguments},
        }


@dataclass(slots=True)
class Completion:
    content: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = ""
    usage: dict[str, int] = field(default_factory=dict)
    model: str = ""
    seconds: float = 0.0
    upstream: str = ""  # the server that answered; "cloud:<model>" = Claude, paid

    def message(self) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": self.content or None}
        if self.tool_calls:
            msg["tool_calls"] = [t.as_message() for t in self.tool_calls]
        if msg["content"] is None and not self.tool_calls:
            msg["content"] = ""
        return msg


TextSink = Callable[[str], None]


class ChatClient:
    """One gate (base URL + token). ``post`` is overridable for tests."""

    def __init__(
        self,
        base_url: str,
        token: str,
        *,
        connect_s: float = 5.0,
        first_byte_s: float = 600.0,
        idle_s: float = 300.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.connect_s = connect_s
        self.first_byte_s = first_byte_s
        self.idle_s = idle_s
        # A job that holds a GPU slot, not a person who needs the GPU.
        self.batch = bool(os.environ.get(LEASE_ENV))

    # -- transport ---------------------------------------------------------------------
    def _connect(self, timeout: float) -> tuple[http.client.HTTPConnection, str]:
        u = urlsplit(self.base_url)
        if u.scheme not in ("http", "https") or not u.hostname:
            raise GateError(f"bad gate URL {self.base_url!r}")
        cls = http.client.HTTPSConnection if u.scheme == "https" else http.client.HTTPConnection
        conn = cls(u.hostname, u.port, timeout=timeout)
        return conn, u.path.rstrip("/")

    def headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json", "User-Agent": "llm-gate-code"}
        if self.token:
            h["Authorization"] = f"Bearer {self.token}"
        if self.batch:
            h[PRIORITY_HEADER] = "batch"
        return h

    def post_json(self, path: str, body: dict[str, Any], *, timeout: float = 30.0) -> Any:
        """A small non-streamed request (the knowledge search)."""
        conn, prefix = self._connect(timeout)
        try:
            conn.request("POST", prefix + path, json.dumps(body).encode(), self.headers())
            resp = conn.getresponse()
            data = resp.read()
        except (OSError, http.client.HTTPException) as exc:
            raise GateError(f"gate at {self.base_url} did not answer ({exc})") from exc
        finally:
            conn.close()
        if resp.status >= 400:
            raise GateError(_error_text(resp.status, data), status=resp.status)
        try:
            return json.loads(data)
        except ValueError as exc:
            raise GateError(f"gate answered with something that is not JSON ({exc})") from exc

    def chat(
        self,
        body: dict[str, Any],
        *,
        on_text: TextSink | None = None,
        on_reasoning: TextSink | None = None,
        cloud: bool = False,
    ) -> Completion:
        """One streamed request. ``cloud``: the gate may fall back to Claude for
        it (it is told "never" otherwise). Raises :class:`GateError` / :class:`StreamBroken`."""
        started = time.monotonic()
        body = {**body, "stream": True, "stream_options": {"include_usage": True}}
        conn, prefix = self._connect(self.connect_s)
        try:
            try:
                conn.connect()
                if conn.sock is not None:
                    conn.sock.settimeout(self.first_byte_s)
                headers = {**self.headers(), CLOUD_HEADER: "allow" if cloud else "never"}
                conn.request("POST", prefix + CHAT_PATH, json.dumps(body).encode(), headers)
                resp = conn.getresponse()
            except (OSError, http.client.HTTPException) as exc:
                raise GateError(
                    f"gate at {self.base_url} did not answer ({type(exc).__name__}: {exc})",
                    failover=True,
                ) from exc
            if resp.status >= 400:
                data = resp.read()
                raise GateError(
                    _error_text(resp.status, data),
                    status=resp.status,
                    failover=resp.status in FAILOVER_STATUS,
                )
            if conn.sock is not None:
                conn.sock.settimeout(self.idle_s)
            ctype = resp.getheader("Content-Type", "") or ""
            if "text/event-stream" not in ctype:
                try:
                    data = resp.read()
                    out = parse_json_completion(json.loads(data))
                except (OSError, ValueError, http.client.HTTPException) as exc:
                    raise StreamBroken(f"unreadable answer ({exc})") from exc
                if on_text and out.content:
                    on_text(out.content)
            else:
                out = read_stream(_lines(resp), on_text=on_text, on_reasoning=on_reasoning)
        finally:
            conn.close()
        out.seconds = time.monotonic() - started
        out.upstream = resp.getheader("X-LLM-Gate-Upstream") or ""
        return out


def _lines(resp: http.client.HTTPResponse) -> Iterator[bytes]:
    while True:
        try:
            line = resp.readline()
        except TimeoutError as exc:
            raise StreamBroken("the stream went quiet for too long") from exc
        except (OSError, http.client.HTTPException) as exc:
            raise StreamBroken(f"the stream broke off ({type(exc).__name__})") from exc
        if not line:
            return
        yield line


def _error_text(status: int, data: bytes) -> str:
    try:
        err = json.loads(data).get("error")
        msg = err.get("message") if isinstance(err, dict) else err
    except (ValueError, AttributeError):
        msg = None
    text = str(msg or data[:300].decode("utf-8", "replace")).strip()
    return f"gate answered {status}: {text}"


def read_stream(
    lines: Iterator[bytes],
    *,
    on_text: TextSink | None = None,
    on_reasoning: TextSink | None = None,
) -> Completion:
    """Assemble a completion from OpenAI SSE lines."""
    out = Completion()
    calls: dict[int, dict[str, str]] = {}
    order: list[int] = []
    done = False
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith(b":"):
            continue
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            done = True
            break
        try:
            chunk = json.loads(payload)
        except ValueError:
            continue  # a stray non-JSON line is skipped, not fatal
        if not isinstance(chunk, dict):
            continue
        if "error" in chunk:
            err = chunk["error"]
            msg = err.get("message") if isinstance(err, dict) else err
            raise StreamBroken(str(msg or "error event in the stream"))
        out.model = str(chunk.get("model") or out.model)
        if isinstance(chunk.get("usage"), dict):
            out.usage = _usage(chunk["usage"])
        for choice in chunk.get("choices") or []:
            if not isinstance(choice, dict):
                continue
            delta = choice.get("delta") or choice.get("message") or {}
            if not isinstance(delta, dict):
                continue
            if piece := delta.get("content"):
                out.content += str(piece)
                if on_text:
                    on_text(str(piece))
            if piece := delta.get("reasoning_content") or delta.get("reasoning"):
                out.reasoning += str(piece)
                if on_reasoning:
                    on_reasoning(str(piece))
            for n, tc in enumerate(delta.get("tool_calls") or []):
                if not isinstance(tc, dict):
                    continue
                idx = tc.get("index")
                if not isinstance(idx, int):
                    # No index: a new id starts a new call, else it continues the last.
                    if tc.get("id") and not any(c.get("id") == tc["id"] for c in calls.values()):
                        idx = len(calls) + n
                    else:
                        idx = order[-1] if order else 0
                slot = calls.get(idx)
                if slot is None:
                    slot = calls[idx] = {"id": "", "name": "", "arguments": ""}
                    order.append(idx)
                if tc.get("id"):
                    slot["id"] = str(tc["id"])
                fn = tc.get("function") or {}
                if isinstance(fn, dict):
                    if fn.get("name"):
                        slot["name"] += str(fn["name"]) if not slot["name"] else ""
                    args = fn.get("arguments")
                    if isinstance(args, str):
                        slot["arguments"] += args
                    elif isinstance(args, dict):
                        slot["arguments"] += json.dumps(args)
            if choice.get("finish_reason"):
                out.finish_reason = str(choice["finish_reason"])
    if not done and not out.finish_reason:
        raise StreamBroken("the stream ended before the answer was complete")
    out.tool_calls = [
        ToolCall(calls[i]["id"] or f"call_{k}", calls[i]["name"], calls[i]["arguments"])
        for k, i in enumerate(order)
    ]
    return out


def parse_json_completion(data: Any) -> Completion:
    """A non-streamed chat-completions body."""
    out = Completion()
    if not isinstance(data, dict):
        raise ValueError("not an object")  # noqa: TRY004 — the caller catches ValueError
    if "error" in data and not data.get("choices"):
        err = data["error"]
        raise ValueError(str(err.get("message") if isinstance(err, dict) else err))
    out.model = str(data.get("model") or "")
    if isinstance(data.get("usage"), dict):
        out.usage = _usage(data["usage"])
    choices = data.get("choices") or []
    if not choices:
        raise ValueError("no choices")
    msg = choices[0].get("message") or {}
    out.content = str(msg.get("content") or "")
    out.reasoning = str(msg.get("reasoning_content") or "")
    out.finish_reason = str(choices[0].get("finish_reason") or "stop")
    for k, tc in enumerate(msg.get("tool_calls") or []):
        fn = tc.get("function") or {}
        args = fn.get("arguments")
        out.tool_calls.append(
            ToolCall(
                str(tc.get("id") or f"call_{k}"),
                str(fn.get("name") or ""),
                args if isinstance(args, str) else json.dumps(args or {}),
            )
        )
    return out


def _usage(u: dict[str, Any]) -> dict[str, int]:
    out: dict[str, int] = {}
    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
        v = u.get(k)
        if isinstance(v, int):
            out[k] = v
    cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens")
    if isinstance(cached, int):
        out["cached_tokens"] = cached
    return out


__all__ = [
    "CHAT_PATH",
    "CLOUD_HEADER",
    "ChatClient",
    "Completion",
    "GateError",
    "StreamBroken",
    "ToolCall",
    "parse_json_completion",
    "read_stream",
]

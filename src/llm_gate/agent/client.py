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
* With ``gate_wait_s`` a gate that is not there (:mod:`.gate` says exactly
  when) is waited for and the request sent again, to the first of ``urls`` that
  answers; :class:`GateAway` when none does in time. Only a request without an
  answer is sent again here, and one that Claude may answer for money only when
  the gate cannot have seen it.
* A server that ignores ``stream`` and answers with one JSON body is read too.
"""

from __future__ import annotations

import http.client
import json
import math
import os
import socket
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from llm_gate.agent.gate import (
    PROBE_TIMEOUT_S,
    RESENDS,
    GateAway,
    GateError,
    away_kind,
    find,
    pause_before,
    probe,
    proxy_away,
    wait_for,
)
from llm_gate.slots import LEASE_ENV, PRIORITY_HEADER

FAILOVER_STATUS = frozenset({404, 408, 429, 500, 502, 503, 504})
CHAT_PATH = "/v1/chat/completions"
CLOUD_HEADER = "X-LLM-Gate-Cloud"  # may the gate fall back to Claude? allow | never


class StreamBroken(Exception):
    """The answer broke off after it had started."""


class ClientStopped(Exception):
    """:meth:`ChatClient.stop` ended the request; the message says why."""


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
        gate_wait_s: float = 0.0,
        probe_s: float = PROBE_TIMEOUT_S,
        urls: Sequence[str] = (),
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.urls = list(dict.fromkeys([self.base_url, *(u.rstrip("/") for u in urls)]))
        self.gate_wait_s = gate_wait_s
        self.probe_s = probe_s
        self.waited_s = 0.0  # in all, for the gate to come back
        self.wait_until = math.inf  # monotonic time after which nothing is waited for
        self._stopped = ""
        self._sock: socket.socket | None = None  # the open request's
        self.token = token
        self.connect_s = connect_s
        self.first_byte_s = first_byte_s
        self.idle_s = idle_s
        # A job that holds a GPU slot, not a person who needs the GPU.
        self.batch = bool(os.environ.get(LEASE_ENV))
        # A model tuned on private material has answered.
        self.private_weights = False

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

    def check_time(self) -> None:
        """Called while waiting for the gate; raises when there is no time left."""

    def stop(self, why: str) -> None:
        """End the open request, from another thread, and refuse every further
        one with :class:`ClientStopped`, until :meth:`start`."""
        self._stopped = why
        sock = self._sock
        if sock is not None:
            try:
                socket.socket.shutdown(sock, socket.SHUT_RDWR)
            except OSError:  # it has just ended
                pass

    def start(self, wait_until: float = math.inf) -> None:
        """A new job for this client, with its own end for waiting."""
        self._stopped, self.wait_until = "", wait_until

    @contextmanager
    def ends_in(self, seconds: float, why: str) -> Iterator[None]:
        """What is asked inside ends after ``seconds``, also in the middle of an answer: the
        timeouts of a request only look at its silence. Then :class:`ClientStopped` with ``why``."""
        timer = threading.Timer(max(0.0, seconds), self.stop, (why,))
        timer.daemon = True
        timer.start()
        try:
            yield
        finally:
            timer.cancel()
            timer.join()
            if self._stopped == why:
                self._stopped = ""

    def _check_stop(self) -> None:
        self.check_time()
        if self._stopped:
            raise ClientStopped(self._stopped)

    def _riding[T](self, send: Callable[[], T], *, model: str = "", paid: bool = False) -> T:
        """``send()``, again when the gate was away and has come back."""
        for n in range(RESENDS + 1):
            if self._stopped:
                raise ClientStopped(self._stopped)
            try:
                return send()
            except (GateError, StreamBroken) as exc:
                if self._stopped:
                    raise ClientStopped(self._stopped) from exc
                if isinstance(exc, StreamBroken):
                    raise
                again = exc.away == "unsent" or (exc.away == "cut" and not paid)
                wait_s = min(self.gate_wait_s, self.wait_until - time.monotonic())
                if not again or self.gate_wait_s <= 0 or n == RESENDS:
                    raise
                if wait_s <= 0:
                    raise GateAway(
                        f"no time left to wait for the gate ({exc})", away=exc.away
                    ) from exc
                began = time.monotonic()
                try:
                    self.base_url = wait_for(
                        lambda: self._look(model),
                        wait_s,
                        why=str(exc),
                        pause=pause_before(n),
                        check=self._check_stop,
                    )
                finally:
                    self.waited_s += time.monotonic() - began
        raise AssertionError("unreachable")

    def _look(self, model: str) -> str | None:
        """The address to go on with: this one as soon as anything answers there,
        else another that lists the model."""
        if not probe(self.base_url, self.token, self.probe_s).away:
            return self.base_url
        others = [u for u in self.urls if u != self.base_url]
        best = find(others, self.token, self.probe_s, [model] if model else []).best
        return best.url if best and (best.names is not None or not model) else None

    def context_length(self, model: str) -> int:
        """How many tokens the model takes, by the gate's list of models; 0 = the list does
        not say, or cannot be read. Never waits for a gate that is away."""
        return probe(self.base_url, self.token, self.probe_s).windows.get(model, 0)

    def post_json(self, path: str, body: dict[str, Any], *, timeout: float = 30.0) -> Any:
        """A small non-streamed request (the knowledge search)."""
        return self._riding(lambda: self._post_json(path, body, timeout))

    def _post_json(self, path: str, body: dict[str, Any], timeout: float) -> Any:
        conn, prefix = self._connect(timeout)
        try:
            conn.request("POST", prefix + path, json.dumps(body).encode(), self.headers())
            resp = conn.getresponse()
            data = resp.read()
        except (OSError, http.client.HTTPException) as exc:
            raise GateError(
                f"gate at {self.base_url} did not answer ({exc})", away=away_kind(exc)
            ) from exc
        finally:
            conn.close()
        if resp.status >= 300:  # a redirect is not followed: the token is for this address
            raise GateError(
                _error_text(resp.status, data), status=resp.status, away=_proxy(resp, data)
            )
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
        return self._riding(
            lambda: self._chat(body, on_text=on_text, on_reasoning=on_reasoning, cloud=cloud),
            model=str(body.get("model") or ""),
            paid=cloud,
        )

    def _chat(
        self,
        body: dict[str, Any],
        *,
        on_text: TextSink | None,
        on_reasoning: TextSink | None,
        cloud: bool,
    ) -> Completion:
        started = time.monotonic()
        body = {**body, "stream": True, "stream_options": {"include_usage": True}}
        conn, prefix = self._connect(self.connect_s)
        connected = False
        try:
            try:
                conn.connect()
                connected = True
                self._sock = conn.sock
                if self._stopped:  # it came before there was a connection to end
                    raise ClientStopped(self._stopped)
                if conn.sock is not None:
                    conn.sock.settimeout(self.first_byte_s)
                headers = {**self.headers(), CLOUD_HEADER: "allow" if cloud else "never"}
                conn.request("POST", prefix + CHAT_PATH, json.dumps(body).encode(), headers)
                resp = conn.getresponse()
            except (OSError, http.client.HTTPException) as exc:
                raise GateError(
                    f"gate at {self.base_url} did not answer ({type(exc).__name__}: {exc})",
                    failover=True,
                    # No answer to the connection attempt: nobody is there. Later
                    # on, a timeout is a slow model.
                    away="unsent"
                    if not connected and isinstance(exc, TimeoutError)
                    else away_kind(exc),
                ) from exc
            if resp.getheader("X-LLM-Gate-Private-Weights"):
                self.private_weights = True
            if resp.status >= 300:
                try:
                    data = resp.read()
                except (OSError, http.client.HTTPException) as exc:
                    raise GateError(
                        f"gate answered {resp.status} and broke off ({type(exc).__name__})",
                        status=resp.status,
                        failover=resp.status in FAILOVER_STATUS,
                        away=away_kind(exc),
                    ) from exc
                raise GateError(
                    _error_text(resp.status, data),
                    status=resp.status,
                    failover=resp.status in FAILOVER_STATUS,
                    away=_proxy(resp, data),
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
            self._sock = None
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


def _proxy(resp: http.client.HTTPResponse, data: bytes) -> str:
    return "cut" if proxy_away(resp.status, dict(resp.getheaders()), data) else ""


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
    "ClientStopped",
    "Completion",
    "GateAway",
    "GateError",
    "StreamBroken",
    "ToolCall",
    "parse_json_completion",
    "read_stream",
]

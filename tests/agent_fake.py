# SPDX-License-Identifier: AGPL-3.0-or-later
"""A fake OpenAI-compatible model server for the agent's tests.

Each request to ``/v1/chat/completions`` takes the next reply from a script.
A reply is a :class:`Reply`: text, tool calls (arguments sent in pieces, as
real servers stream them), an HTTP error, a stream cut mid-way, an ``error``
event, or raw SSE lines. ``/v1/rag/search`` answers with fixed passages.
Every request body is kept in :attr:`FakeModel.bodies`.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Self


@dataclass
class Reply:
    text: str = ""
    calls: list[tuple[str, Any]] = field(default_factory=list)  # (name, args dict or raw str)
    status: int = 200
    cut: bool = False  # stop the stream before [DONE] and without a finish reason
    error_event: bool = False
    raw: list[str] | None = None  # SSE data payloads sent as they are
    no_index: bool = False  # tool-call deltas without "index"
    json_body: bool = False  # answer with one JSON body, not a stream
    usage: dict[str, int] | None = None
    model: str | None = None  # only answer for this model (else 404)
    message: str = ""  # the error message of a status reply
    finish: str = ""  # the finish reason, else by what the reply holds


def text(t: str, **kw: Any) -> Reply:
    return Reply(text=t, **kw)


def tools(*calls: tuple[str, Any], text: str = "", **kw: Any) -> Reply:
    return Reply(text=text, calls=list(calls), **kw)


class FakeModel:
    def __init__(self, script: list[Reply] | Callable[[dict[str, Any], int], Reply]) -> None:
        self.script = script
        self.bodies: list[dict[str, Any]] = []
        self.headers: list[dict[str, str]] = []
        self.rag_bodies: list[dict[str, Any]] = []
        self.rag_status = 200
        self.rag_scope: list[str] | None = ["demo"]  # None = a gate that does not know scopes
        self.rag_peers: list[dict[str, Any]] = []  # how other nodes answered
        self.rag_hits: list[dict[str, Any]] = [
            {
                "project": "demo",
                "relpath": "src/calc.py",
                "lines": [1, 3],
                "symbol": "add",
                "text": "def add(a, b):\n    return a + b",
            }
        ]
        self.notices: list[tuple[dict[str, Any], dict[str, str]]] = []  # (body, headers)
        # The answer of POST /v1/notify; as from a gate with notices off, until it is set.
        self.notify_reply: tuple[int, Any] = (
            404,
            {"error": {"message": "owner notices are off on this host (notify.yaml)"}},
        )
        self.lock = threading.Lock()
        self.served: list[str] | None = None  # GET /v1/models lists these (None = 404)
        self.private_weights: set[str] = set()  # models marked so, in the list and in answers
        self.windows: dict[str, int] = {}  # context sizes in that list; these are in it too
        self.listed = 0  # how often the list was asked for
        state = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a: Any) -> None:
                return

            def do_GET(self) -> None:
                state.listed += self.path == "/v1/models"
                if self.path == "/v1/models" and (state.served is not None or state.windows):
                    mark = {"private_weights": True}
                    listed = [
                        {
                            "id": m,
                            **(mark if m in state.private_weights else {}),
                            **({"context_length": n} if (n := state.windows.get(m)) else {}),
                        }
                        for m in dict.fromkeys([*(state.served or []), *state.windows])
                    ]
                    self._send(200, {"object": "list", "data": listed})
                else:
                    self._send(404, {"error": {"message": "not found"}})

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                if self.path == "/v1/rag/search":
                    state.rag_bodies.append(body)
                    if state.rag_status != 200:
                        self._send(state.rag_status, {"error": {"message": "off"}})
                    else:
                        told = {"scope": state.rag_scope} if "project_path" in body else {}
                        if state.rag_scope is None:
                            told = {}
                        if state.rag_peers:
                            told["peers"] = state.rag_peers
                        self._send(200, {"object": "list", "data": state.rag_hits, **told})
                    return
                if self.path == "/v1/notify":
                    state.notices.append((body, dict(self.headers)))
                    self._send(*state.notify_reply)
                    return
                with state.lock:
                    state.bodies.append(body)
                    state.headers.append(dict(self.headers))
                    idx = len(state.bodies) - 1
                    if callable(state.script):
                        reply = state.script(body, idx)
                    elif state.script:
                        reply = state.script.pop(0)
                    else:
                        reply = Reply(text="(script exhausted)")
                if reply.model is not None and body.get("model") != reply.model:
                    with state.lock:
                        if isinstance(state.script, list):
                            state.script.insert(0, reply)
                    self._send(404, {"error": {"message": f"unknown model {body.get('model')}"}})
                    return
                if reply.status != 200:
                    msg = reply.message or f"status {reply.status}"
                    self._send(reply.status, {"error": {"message": msg}})
                    return
                if reply.json_body:
                    self._send(200, _json_completion(reply))
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                if body.get("model") in state.private_weights:
                    self.send_header("X-LLM-Gate-Private-Weights", "true")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                for line in _sse(reply):
                    self.wfile.write(line)
                    self.wfile.flush()

            def _send(self, status: int, payload: Any) -> None:
                data = json.dumps(payload).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        ).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *a: object) -> None:
        self.close()


def _data(obj: Any) -> bytes:
    return f"data: {json.dumps(obj) if not isinstance(obj, str) else obj}\n\n".encode()


def _sse(r: Reply) -> list[bytes]:
    if r.raw is not None:
        return [f"data: {p}\n\n".encode() for p in r.raw]
    out: list[bytes] = []
    base = {"id": "c1", "object": "chat.completion.chunk", "model": "fake"}
    if r.text:
        half = len(r.text) // 2 or len(r.text)
        for piece in (r.text[:half], r.text[half:]):
            if piece:
                out.append(_data({**base, "choices": [{"index": 0, "delta": {"content": piece}}]}))
    for i, (name, args) in enumerate(r.calls):
        raw = args if isinstance(args, str) else json.dumps(args)
        cut = len(raw) // 2
        first: dict[str, Any] = {
            "id": f"call_{i}",
            "type": "function",
            "function": {"name": name, "arguments": raw[:cut]},
        }
        second: dict[str, Any] = {"function": {"arguments": raw[cut:]}}
        if not r.no_index:
            first["index"] = i
            second["index"] = i
        for tc in (first, second):
            out.append(_data({**base, "choices": [{"index": 0, "delta": {"tool_calls": [tc]}}]}))
    if r.error_event:
        out.append(_data({"error": {"message": "upstream broke off", "code": 502}}))
        return out
    if r.cut:
        return out
    finish = r.finish or ("tool_calls" if r.calls else "stop")
    out.append(_data({**base, "choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}))
    usage = r.usage or {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}
    out.append(_data({**base, "choices": [], "usage": usage}))
    out.append(b"data: [DONE]\n\n")
    return out


def _json_completion(r: Reply) -> dict[str, Any]:
    msg: dict[str, Any] = {"role": "assistant", "content": r.text}
    if r.calls:
        msg["tool_calls"] = [
            {
                "id": f"call_{i}",
                "type": "function",
                "function": {
                    "name": n,
                    "arguments": a if isinstance(a, str) else json.dumps(a),
                },
            }
            for i, (n, a) in enumerate(r.calls)
        ]
    return {
        "model": "fake",
        "choices": [{"index": 0, "message": msg, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 50, "completion_tokens": 5, "total_tokens": 55},
    }

# SPDX-License-Identifier: AGPL-3.0-or-later
"""Coding models through the gateway: requests forwarded
untouched, true SSE streaming, failover only before the first byte, opt-in RAG
that keeps the upstream's prompt cache, privacy and lock scope.

The upstream is a fake OpenAI-compatible server (streaming + tool calls)."""

from __future__ import annotations

import http.client
import io
import json
import socket
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
import yaml

from llm_gate.config import PACKAGE_DEFAULTS
from llm_gate.gateway import passthrough
from llm_gate.gateway.passthrough import (
    CodeModel,
    NoUpstream,
    Passthrough,
    Timeouts,
    Upstream,
    _refusal,
    code_models_from_config,
    sse_usage,
)
from llm_gate.gateway.server import (
    Gateway,
    GatewayServer,
    make_handler,
)
from llm_gate.routing.model_router import ModelRouter

CONFIGS = PACKAGE_DEFAULTS

TOKEN = "s3cret"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    }
]


# -- fake upstream ------------------------------------------------------------------------


class Upstream_:
    """A fake llama-server. ``mode``: ok | 503 | 404 | 400 | empty | break | slow."""

    def __init__(
        self, mode: str = "ok", chunks: int = 3, delay: float = 0.0, alias: str = "fake"
    ) -> None:
        self.mode, self.chunks, self.delay, self.alias = mode, chunks, delay, alias
        self.bodies: list[dict[str, Any]] = []
        self.headers: list[dict[str, str]] = []
        self.cancelled = threading.Event()
        self.sent: list[bytes] = []
        state = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a: Any) -> None:
                return

            def do_GET(self) -> None:
                self._json(200, {"object": "list", "data": [{"id": state.alias}]})

            def _json(self, status: int, obj: Any) -> None:
                data = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self) -> None:
                raw = self.rfile.read(int(self.headers["Content-Length"]))
                state.bodies.append(json.loads(raw))
                state.headers.append(dict(self.headers.items()))
                body = state.bodies[-1]
                if state.mode in ("503", "404", "400"):
                    self._json(int(state.mode), {"error": {"message": state.mode}})
                    return
                if not body.get("stream"):
                    self._json(200, completion(state.alias))
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                if state.mode == "empty":
                    self.wfile.write(b"0\r\n\r\n")
                    return
                try:
                    for i, line in enumerate(sse_lines(state.alias, state.chunks)):
                        if state.mode == "break" and i == 1:
                            self.wfile.flush()
                            self.connection.shutdown(socket.SHUT_RDWR)
                            return
                        self.wfile.write(f"{len(line):X}\r\n".encode() + line + b"\r\n")
                        self.wfile.flush()
                        state.sent.append(line)
                        if state.delay:
                            time.sleep(state.delay)
                    self.wfile.write(b"0\r\n\r\n")
                except (BrokenPipeError, ConnectionResetError):
                    state.cancelled.set()

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.srv.daemon_threads = True
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


def completion(alias: str) -> dict[str, Any]:
    return {
        "id": "c1",
        "object": "chat.completion",
        "model": alias,
        "choices": [
            {
                "index": 0,
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": None,
                    "reasoning_content": "think",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '{"path": "a.py"}'},
                        }
                    ],
                },
            }
        ],
        "usage": {"prompt_tokens": 100, "completion_tokens": 9},
        "timings": {"cache_n": 80, "prompt_n": 20},
    }


def sse_lines(alias: str, n: int) -> list[bytes]:
    def ev(obj: Any) -> bytes:
        return b"data: " + json.dumps(obj).encode() + b"\n\n"

    out = [
        ev(
            {
                "object": "chat.completion.chunk",
                "model": alias,
                "choices": [
                    {"index": 0, "delta": {"role": "assistant", "reasoning_content": "hm"}}
                ],
            }
        )
    ]
    out += [
        ev(
            {
                "object": "chat.completion.chunk",
                "model": alias,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"tool_calls": [{"index": 0, "function": {"arguments": f"p{i}"}}]},
                    }
                ],
            }
        )
        for i in range(n)
    ]
    out.append(
        ev(
            {
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                "usage": {"prompt_tokens": 50, "completion_tokens": n},
                "timings": {"cache_n": 40},
            }
        )
    )
    out.append(b"data: [DONE]\n\n")
    return out


def free_url() -> str:
    """A URL nobody listens on (connection refused)."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return f"http://127.0.0.1:{port}"


@pytest.fixture
def ups() -> Any:
    made: list[Upstream_] = []

    def make(*a: Any, **kw: Any) -> Upstream_:
        u = Upstream_(*a, **kw)
        made.append(u)
        return u

    yield make
    for u in made:
        u.close()


# -- gateway helpers ------------------------------------------------------------------------


class _Ctx:
    """Knowledge stand-in: a block per call, private only when asked."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, bool]] = []

    def __call__(self, query: str, include_private: bool) -> tuple[str, int]:
        self.calls.append((query, include_private))
        n = len(self.calls)
        return (f"\n\nPASSAGES#{n}" + (" PRIVATE" if include_private else ""), 2)


def _pt(
    models: dict[str, list[Upstream]],
    *,
    rag: str = "off",
    rag_private: bool = False,
    ctx: Any = None,
    **t: float,
) -> Passthrough:
    return Passthrough(
        {n: CodeModel(n, tuple(u), rag=rag, rag_private=rag_private) for n, u in models.items()},
        timeouts=Timeouts(**{"connect_s": 1.0, "first_byte_s": 5.0, "idle_s": 5.0, **t}),
        context=ctx,
    )


class _Slow:
    """A router backend that holds the conversation path's lock until released."""

    available = True

    def __init__(self) -> None:
        self.entered, self.release = threading.Event(), threading.Event()

    def chat(self, user: str, *, system: str | None = None, history: Any = None) -> str:
        self.entered.set()
        self.release.wait(10)
        return "Assistant"


class _Quick:
    available = True

    def chat(self, user: str, *, system: str | None = None, history: Any = None) -> str:
        return "Assistant"


def _gw(pt: Passthrough | None, backend: Any = None) -> Gateway:
    router = ModelRouter(
        {"routing": {"tasks": {"open_qa": ["local-s"]}}}, backends={"local-s": backend or _Quick()}
    )
    return Gateway(router, None, code=pt)


def _serve(gw: Gateway, private_from: list[str] | None = None) -> tuple[GatewayServer, str]:
    h = make_handler(
        gw, TOKEN, private_from=private_from if private_from is not None else ["127.0.0.1"]
    )
    srv = GatewayServer(("127.0.0.1", 0), h)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, f"http://127.0.0.1:{srv.server_address[1]}"


def _post(url: str, body: Any) -> tuple[int, dict[str, str], bytes]:
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {TOKEN}"},
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, dict(r.headers.items()), r.read()
    except urllib.error.HTTPError as e:
        return e.code, dict(e.headers.items()), e.read()


def _agent_body(**kw: Any) -> dict[str, Any]:
    return {
        "model": "gate-code",
        "messages": [
            {"role": "system", "content": "You are a coding agent."},
            {"role": "user", "content": "Fix the bug in a.py"},
        ],
        "tools": TOOLS,
        "tool_choice": "auto",
        "temperature": 0.2,
        "top_p": 0.95,
        "max_tokens": 512,
        "parallel_tool_calls": False,
        "seed": 7,
        **kw,
    }


# -- pass-through ---------------------------------------------------------------------------


def test_request_fields_cross_untouched_and_the_answer_comes_back_verbatim(ups, monkeypatch):
    up = ups(alias="coder-big")
    pt = _pt({"gate-code": [Upstream("coder-big", (up.url,), model="coder-big", token="up-token")]})
    srv, url = _serve(_gw(pt))
    try:
        body = _agent_body(
            messages=[
                {"role": "system", "content": "S"},
                {"role": "user", "content": [{"type": "text", "text": "Fix a.py"}]},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": "call_0",
                            "type": "function",
                            "function": {"name": "read_file", "arguments": '{"path":"a.py"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_0", "content": "print(1)"},
            ],
            x_rag=False,
            response_format={"type": "text"},
            stop=["\n\n\n"],
        )
        status, headers, raw = _post(url, body)
        assert status == 200 and headers["X-LLM-Gate-Upstream"] == "coder-big"
        assert json.loads(raw) == completion("coder-big")  # tool_calls, reasoning, usage
        sent = up.bodies[0]
        expected = {k: v for k, v in body.items() if k != "x_rag"} | {"model": "coder-big"}
        assert sent == expected
        # The gateway's token never leaves; the upstream's own token is used.
        assert up.headers[0]["Authorization"] == "Bearer up-token"
    finally:
        srv.shutdown()


def test_stream_is_relayed_line_by_line(ups):
    up = ups(chunks=4)
    srv, url = _serve(_gw(_pt({"gate-code": [Upstream("u", (up.url,))]})))
    try:
        status, headers, raw = _post(
            url, _agent_body(stream=True, stream_options={"include_usage": True})
        )
        assert status == 200 and headers["Content-Type"] == "text/event-stream"
        assert raw == b"".join(sse_lines("fake", 4))  # byte-identical SSE
        assert up.bodies[0]["stream_options"] == {"include_usage": True}
    finally:
        srv.shutdown()


def test_stream_chunks_reach_the_client_as_they_are_made(ups):
    up = ups(chunks=5, delay=0.3)
    srv, url = _serve(_gw(_pt({"gate-code": [Upstream("u", (up.url,))]})))
    try:
        host, port = url.split("//")[1].split(":")
        conn = http.client.HTTPConnection(host, int(port), timeout=10)
        conn.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(_agent_body(stream=True)),
            {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"},
        )
        started = time.monotonic()
        resp = conn.getresponse()
        first = resp.readline()
        assert first.startswith(b"data: ") and time.monotonic() - started < 1.0
        assert len(up.sent) < 5  # the upstream is still generating
        resp.read()
        conn.close()
    finally:
        srv.shutdown()


@pytest.mark.parametrize("mode", ["503", "404", "empty"])
def test_failover_before_the_first_byte(ups, mode):
    bad, good = ups(mode=mode), ups(alias="coder-fast")
    srv, url = _serve(
        _gw(
            _pt(
                {
                    "gate-code": [
                        Upstream("coder-big", (bad.url,)),
                        Upstream("coder-fast", (good.url,)),
                    ]
                }
            )
        )
    )
    try:
        status, headers, raw = _post(url, _agent_body(stream=True))
        assert status == 200 and headers["X-LLM-Gate-Upstream"] == "coder-fast"
        assert raw == b"".join(sse_lines("coder-fast", 3))
        assert len(bad.bodies) == 1 and len(good.bodies) == 1
    finally:
        srv.shutdown()


def test_refused_url_falls_back_to_the_next_url_and_is_skipped_for_a_while(ups):
    clock = [100.0]
    good = ups()
    dead = free_url()
    pt = Passthrough(
        {"gate-code": CodeModel("gate-code", (Upstream("coder-big", (dead, good.url)),))},
        timeouts=Timeouts(connect_s=1.0, down_ttl_s=30),
        clock=lambda: clock[0],
    )
    r = pt.open(pt.models["gate-code"], _agent_body(), stream=False)
    assert r.url == good.url and "connect" in r.tried[0]
    r.close()
    r = pt.open(pt.models["gate-code"], _agent_body(), stream=False)
    assert r.tried == [f"coder-big@{dead.split('//')[1]}: down"]  # no second timeout
    r.close()
    clock[0] += 31
    r = pt.open(pt.models["gate-code"], _agent_body(), stream=False)
    assert "connect" in r.tried[0]  # tried again after down_ttl_s
    r.close()


def test_client_errors_are_passed_on_not_failed_over(ups):
    bad, good = ups(mode="400"), ups()
    srv, url = _serve(
        _gw(_pt({"gate-code": [Upstream("a", (bad.url,)), Upstream("b", (good.url,))]}))
    )
    try:
        status, _h, raw = _post(url, _agent_body(stream=True))
        assert status == 400 and json.loads(raw)["error"]["message"] == "400"
        assert good.bodies == []
    finally:
        srv.shutdown()


def test_no_failover_after_the_first_byte(ups):
    broken, spare = ups(mode="break"), ups()
    srv, url = _serve(
        _gw(_pt({"gate-code": [Upstream("a", (broken.url,)), Upstream("b", (spare.url,))]}))
    )
    try:
        status, _h, raw = _post(url, _agent_body(stream=True))
        events = [e for e in raw.decode().split("\n\n") if e]
        assert status == 200 and events[0] == sse_lines("fake", 3)[0].decode().strip()
        assert json.loads(events[-1][len("data: ") :])["error"]["code"] == 502
        assert spare.bodies == []  # never re-asked elsewhere
    finally:
        srv.shutdown()


def test_no_upstream_is_a_503(ups):
    srv, url = _serve(_gw(_pt({"gate-code": [Upstream("a", (free_url(),))]})))
    try:
        status, _h, raw = _post(url, _agent_body())
        assert status == 503 and "no upstream answered for gate-code" in raw.decode()
    finally:
        srv.shutdown()


def test_a_503_says_what_each_server_answered(ups):
    bad = ups(mode="503")
    srv, url = _serve(_gw(_pt({"gate-code": [Upstream("a", (bad.url,))]})))
    try:
        status, _h, raw = _post(url, _agent_body())
        assert status == 503 and "HTTP 503)" in raw.decode()
    finally:
        srv.shutdown()


class _Said(io.BytesIO):
    """The error answer of a model server."""

    def __init__(self, message: str, status: int = 500) -> None:
        super().__init__(json.dumps({"error": {"message": message}}).encode())
        self.status = status

    def getheader(self, _name, default=None):
        return default


@pytest.mark.parametrize(
    ("said", "want"),
    [
        ("Failed to parse JSON: missing quote; last read: '\"own text'", "Failed to parse JSON"),
        ("Failed to parse input at pos 12: the patient has", "Failed to parse input"),
        (
            "request (9000 tokens) exceeds the available context size (8192 tokens), own text",
            "exceeds the available context size (8192 tokens)",
        ),
        (
            "Failed to parse tool call arguments as JSON: own",
            "Failed to parse tool call arguments as JSON",
        ),
        ("connect http://user:secret@server/ failed", ""),
    ],
)
def test_a_refusal_is_quoted_in_known_words_only(said, want):
    assert _refusal(_Said(said)) == ("HTTP 500: " + want if want else "HTTP 500")


def test_a_limit_per_minute_is_not_quoted_as_a_full_context():
    assert _refusal(_Said("too many tokens per minute: request is too long", 429)) == "HTTP 429"


def test_the_log_has_no_word_of_a_server(ups, caplog, monkeypatch):
    caplog.set_level("DEBUG", logger="llm_gate.gateway")
    said = "Failed to parse input at pos 3: own text"
    monkeypatch.setattr(passthrough, "_refusal", lambda _resp: f"HTTP 503: {said}")
    srv, url = _serve(_gw(_pt({"gate-code": [Upstream("a", (ups(mode="503").url,))]})))
    try:
        _status, _h, raw = _post(url, _agent_body())
        assert said in raw.decode()  # the client's part is tested above
    finally:
        srv.shutdown()
    lines = "\n".join(r.getMessage() for r in caplog.records)
    assert "HTTP 503" in lines and "parse input" not in lines and "own text" not in lines


def test_a_client_that_goes_away_stops_the_upstream(ups):
    up = ups(chunks=400, delay=0.01)
    srv, url = _serve(_gw(_pt({"gate-code": [Upstream("u", (up.url,))]})))
    try:
        host, port = url.split("//")[1].split(":")
        conn = http.client.HTTPConnection(host, int(port), timeout=10)
        conn.request(
            "POST",
            "/v1/chat/completions",
            json.dumps(_agent_body(stream=True)),
            {"Authorization": f"Bearer {TOKEN}", "Content-Type": "application/json"},
        )
        conn.getresponse().readline()
        conn.sock.shutdown(socket.SHUT_RDWR)  # type: ignore[union-attr]
        conn.close()
        assert up.cancelled.wait(5), "upstream kept generating"
        assert len(up.sent) < 400
    finally:
        srv.shutdown()


# -- RAG ------------------------------------------------------------------------------------


def _turns(model: str, **kw: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    first = _agent_body(model=model, **kw)
    second = dict(first)
    second["messages"] = [
        *first["messages"],
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": "c",
                    "type": "function",
                    "function": {"name": "read_file", "arguments": "{}"},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "c", "content": "x = 1"},
        {"role": "user", "content": "now run the tests"},
    ]
    return first, second


def test_rag_suffix_adds_passages_to_the_first_message_the_same_on_every_turn(ups):
    up, ctx = ups(), _Ctx()
    gw = _gw(_pt({"gate-code": [Upstream("u", (up.url,))]}, ctx=ctx))
    assert "gate-code+rag" in [m["id"] for m in gw.models()["data"]]
    srv, url = _serve(gw)
    try:
        t1, t2 = _turns("gate-code+rag")
        _s, h1, _r = _post(url, t1)
        _post(url, t2)
        a, b = up.bodies
        assert h1["X-LLM-Gate-Passages"] == "2"
        assert a["messages"][1]["content"] == "Fix the bug in a.py\n\nPASSAGES#1"
        # Turn 2: the same bytes in the same place → the prompt cache keeps its prefix.
        assert b["messages"][:2] == a["messages"][:2]
        assert b["messages"][2:] == t2["messages"][2:]  # later turns untouched
        assert len(ctx.calls) == 1 and ctx.calls[0][0] == "Fix the bug in a.py"
        assert a["model"] == "gate-code+rag"  # no alias configured: name kept
    finally:
        srv.shutdown()


def test_rag_is_off_by_default_and_x_rag_switches_it_either_way(ups):
    up, ctx = ups(), _Ctx()
    srv, url = _serve(_gw(_pt({"gate-code": [Upstream("u", (up.url,), model="m")]}, ctx=ctx)))
    try:
        _post(url, _agent_body())
        assert ctx.calls == [] and up.bodies[-1]["messages"][1]["content"] == (
            "Fix the bug in a.py"
        )
        _post(url, _agent_body(x_rag=True))
        assert "PASSAGES" in up.bodies[-1]["messages"][1]["content"]
        assert "x_rag" not in up.bodies[-1]
    finally:
        srv.shutdown()
    pt = _pt({"gate-code": [Upstream("u", (up.url,))]}, rag="first", ctx=ctx)
    srv, url = _serve(_gw(pt))
    try:
        _post(url, _agent_body(x_rag=False))
        assert up.bodies[-1]["messages"][1]["content"] == "Fix the bug in a.py"
        _post(
            url,
            _agent_body(
                messages=[{"role": "user", "content": [{"type": "text", "text": "Fix a.py"}]}]
            ),
        )
        parts = up.bodies[-1]["messages"][0]["content"]
        assert parts[0] == {"type": "text", "text": "Fix a.py"}
        assert parts[1]["text"].startswith("\n\nPASSAGES")
    finally:
        srv.shutdown()


@pytest.mark.parametrize(
    ("rag_private", "private_from", "expected"),
    [
        (False, ["127.0.0.1"], False),  # the default: never private
        (True, ["127.0.0.1"], True),  # opted in + trusted caller
        (True, [], False),  # opted in, caller not in private_from
    ],
)
def test_private_passages_only_for_trusted_callers_of_an_opted_in_model(
    ups, rag_private, private_from, expected
):
    up, ctx = ups(), _Ctx()
    pt = _pt(
        {"gate-code": [Upstream("u", (up.url,))]}, rag="first", rag_private=rag_private, ctx=ctx
    )
    srv, url = _serve(_gw(pt), private_from=private_from)
    try:
        _post(url, _agent_body())
        assert ctx.calls[0][1] is expected
        assert ("PRIVATE" in up.bodies[0]["messages"][1]["content"]) is expected
    finally:
        srv.shutdown()


# -- config ---------------------------------------------------------------------------------


class _Res:
    def __init__(self, kind: str, url: str | None, **attrs: Any) -> None:
        self.kind, self.url, self.attrs = kind, url, attrs


class _Mesh:
    def __init__(self, res: dict[str, _Res]) -> None:
        self.res = res

    def resource(self, category: str, name: str) -> _Res | None:
        return self.res.get(name) if category == "llm" else None


def test_code_models_come_from_config_and_the_mesh():
    mesh = _Mesh(
        {
            "coder-big": _Res(
                "openai",
                "http://198.51.100.2:12000/",
                fallback_urls=["http://192.0.2.21:12000"],
                model="coder-big",
                token_env="LAPTOP_TOKEN",
            ),
            "coder-fast": _Res("openai", "http://127.0.0.1:12000", model="coder-fast"),
            "claude-x": _Res("openai", "https://api.example", cloud=True),
            "whisper": _Res("faster-whisper", "http://x"),
        }
    )
    models = code_models_from_config(
        {
            "gate-code": {
                "upstreams": ["coder-big", "coder-fast", "claude-x", "nope"],
                "rag": "always",
            },
            "gate-code-fast": {"upstreams": ["coder-fast", "coder-big"], "rag_private": True},
            "only-cloud": {"upstreams": ["claude-x", "whisper"]},
            "gate-chat": {"upstreams": ["coder-fast"]},
            "x+rag": {"upstreams": ["coder-fast"]},
        },
        mesh,
        reserved=["gate-chat"],
        env={"LAPTOP_TOKEN": "tok"},
    )
    assert sorted(models) == ["gate-code", "gate-code-fast"]
    big = models["gate-code"].upstreams[0]
    assert big.urls == ("http://198.51.100.2:12000", "http://192.0.2.21:12000")
    assert big.token == "tok" and "tok" not in repr(big)
    assert [u.name for u in models["gate-code"].upstreams] == ["coder-big", "coder-fast"]
    assert models["gate-code"].rag == "off"  # unknown mode → off
    assert models["gate-code-fast"].rag_private is True


def test_the_shipped_default_serves_no_coding_models():
    cfg = yaml.safe_load((CONFIGS / "llm.yaml").read_text())
    gw = cfg["gateway"]
    assert gw["code_models"] == {} and gw["private_from"] == ["127.0.0.1", "::1"]
    assert Timeouts.from_config(gw["passthrough"]) == Timeouts()


def test_sse_usage_reads_tokens_and_cache_counts():
    line = sse_lines("x", 2)[-2]
    assert sse_usage(line) == {"prompt_tokens": 50, "completion_tokens": 2, "cached": 40}
    assert sse_usage(b"data: [DONE]\n") == {}


# -- locks and concurrency --------------------------------------------------------------


def test_a_coding_request_and_a_conversation_turn_do_not_wait_for_each_other(ups):
    slow = _Slow()
    up = ups(chunks=20, delay=0.05)  # a ~1 s coding stream
    gw = _gw(_pt({"gate-code": [Upstream("u", (up.url,))]}), backend=slow)
    srv, url = _serve(gw)
    try:
        # A local conversation turn holds the conversation path's lock...
        t = threading.Thread(
            target=lambda: gw.complete(
                {"model": "gate-chat", "messages": [{"role": "user", "content": "hej"}]}
            )
        )
        t.start()
        assert slow.entered.wait(5)
        started = time.monotonic()
        status, _h, _raw = _post(url, _agent_body())  # ...and the coding request runs
        assert status == 200 and time.monotonic() - started < 2
        slow.release.set()
        t.join(5)
        # A long coding stream in flight doesn't hold up a conversation turn.
        slow.entered.clear()
        streaming = threading.Thread(target=lambda: _post(url, _agent_body(stream=True)))
        streaming.start()
        time.sleep(0.2)
        started = time.monotonic()
        engine, _resp = gw.complete(
            {"model": "gate-chat", "messages": [{"role": "user", "content": "hej"}]}
        )
        assert engine == "local-s" and time.monotonic() - started < 0.5
        assert streaming.is_alive()  # the stream was still running meanwhile
        streaming.join(5)
    finally:
        slow.release.set()
        srv.shutdown()


def test_parallel_streams_run_side_by_side(ups):
    up = ups(chunks=10, delay=0.05)  # ~0.5 s per stream
    srv, url = _serve(_gw(_pt({"gate-code": [Upstream("u", (up.url,))]})))
    try:
        results: list[int] = []
        threads = [
            threading.Thread(target=lambda: results.append(_post(url, _agent_body(stream=True))[0]))
            for _ in range(8)
        ]
        started = time.monotonic()
        for th in threads:
            th.start()
        for th in threads:
            th.join(10)
        assert results == [200] * 8 and time.monotonic() - started < 2.0
    finally:
        srv.shutdown()


def test_unknown_models_still_take_the_conversation_path(ups):
    srv, url = _serve(_gw(_pt({"gate-code": [Upstream("u", (ups().url,))]})))
    try:
        status, _h, raw = _post(
            url, {"model": "gate-chat", "messages": [{"role": "user", "content": "hej"}]}
        )
        assert status == 200 and json.loads(raw)["x_engine"] == "local-s"
        status, _h, _raw = _post(
            url, {"model": "nope", "messages": [{"role": "user", "content": "x"}]}
        )
        assert status == 404
    finally:
        srv.shutdown()


def test_open_raises_no_upstream_with_what_was_tried():
    pt = _pt({"gate-code": [Upstream("a", (free_url(),))]})
    with pytest.raises(NoUpstream, match="a@127.0.0.1"):
        pt.open(pt.models["gate-code"], {"messages": []}, stream=False)

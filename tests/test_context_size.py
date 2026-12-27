# SPDX-License-Identifier: AGPL-3.0-or-later
"""The context size of a model: what the gate learns from a model server and lists,
and the budget that the agent makes of it."""

from __future__ import annotations

import contextlib
import json
import socket
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, Reply, text, tools
from test_agent_loop import Recorder, make_agent, tool_msgs
from test_gateway_code import _gw, _Mesh, _Res, completion, free_url

from llm_gate.agent import loop
from llm_gate.agent.gate import probe
from llm_gate.agent.settings import GateConfigError, Limits, _limits
from llm_gate.gateway import context_size
from llm_gate.gateway.passthrough import (
    CodeModel,
    Passthrough,
    Timeouts,
    Upstream,
    code_models_from_config,
)
from llm_gate.gateway.server import GatewayServer, make_handler

# -- the gate ------------------------------------------------------------------------------


class Server:
    """A model server that answers ``GET`` from a dict and every ``POST`` with a completion."""

    def __init__(self, **pages: Any) -> None:
        self.pages = {"/" + k.replace("__", "/"): v for k, v in pages.items()}
        self.asked: list[tuple[str, str]] = []
        self.status = 200
        state = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                return

            def _send(self, status: int, data: bytes) -> None:
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                state.asked.append((self.path, self.headers.get("Authorization") or ""))
                page = state.pages.get(self.path)
                raw = page if isinstance(page, bytes) else json.dumps(page).encode()
                self._send(404 if page is None else 200, raw)

            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["Content-Length"]))
                self._send(state.status, json.dumps(completion("m")).encode())

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.srv.daemon_threads = True
        threading.Thread(target=self.srv.serve_forever, args=(0.02,), daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


@pytest.fixture
def servers() -> Iterator[Callable[..., Server]]:
    made: list[Server] = []

    def make(**pages: Any) -> Server:
        made.append(Server(**pages))
        return made[-1]

    yield make
    for s in made:
        s.close()


def props(n: Any) -> dict[str, Any]:
    return {"default_generation_settings": {"n_ctx": n}}


def listed(*rows: dict[str, Any]) -> dict[str, Any]:
    return {"object": "list", "data": list(rows)}


def answer(pt: Passthrough, name: str = "gate-code") -> None:
    pt.open(pt.models[name], {"model": name, "messages": []}, stream=False).close()


def told(pt: Passthrough, *, wait: bool = True) -> dict[str, Any]:
    """What the list of models says of each; ``wait``: until it says something."""
    end = time.monotonic() + 5
    while True:
        rows = _gw(pt).models()["data"]
        out = {r["id"]: r["context_length"] for r in rows if "context_length" in r}
        if out or not wait or time.monotonic() > end:
            return out
        time.sleep(0.01)


def one(*ups: Upstream, **kw: Any) -> Passthrough:
    return Passthrough(
        {"gate-code": CodeModel("gate-code", ups)}, timeouts=Timeouts(connect_s=1), **kw
    )


@pytest.mark.parametrize(
    ("pages", "size"),
    [
        ({"props": props(131072)}, 131072),
        ({"v1__models": listed({"id": "m", "max_model_len": 40960})}, 40960),
        ({"v1__models": listed({"id": "x", "max_model_len": 1}, {"id": "m"})}, 0),
        ({"props": props(1)}, 0),
        ({"props": props(10**400)}, 0),
        ({"props": props(0)}, 0),  # llama-server as a router of several models
        ({"props": props(True)}, 0),
        ({"props": props("131072")}, 0),
        ({"props": [1]}, 0),
        ({"props": b"<html>"}, 0),
        ({"props": b"[" * 100_000}, 0),
        ({}, 0),
    ],
)
def test_what_a_server_says(servers: Any, pages: dict[str, Any], size: int) -> None:
    s = servers(**pages)
    assert context_size.ask(s.url, "m", "tok") == size
    assert {auth for _, auth in s.asked} == {"Bearer tok"}


def test_a_server_that_is_away_says_nothing() -> None:
    assert context_size.ask(free_url()) == 0


def test_a_server_is_asked_after_an_answer_and_never_for_a_list(servers: Any) -> None:
    s = servers(props=props(131072))
    now = [1000.0]
    pt = one(Upstream("big", (s.url,), model="m"), clock=lambda: now[0])
    assert told(pt, wait=False) == {} and s.asked == []
    answer(pt)
    assert told(pt) == {"gate-code": 131072}
    for _ in range(3):
        answer(pt)
    assert len(s.asked) == 1
    s.pages["/props"] = props(65536)  # started anew
    now[0] += context_size.AGAIN_S + 1
    answer(pt)
    end = time.monotonic() + 5
    while told(pt)["gate-code"] != 65536 and time.monotonic() < end:
        time.sleep(0.01)
    assert told(pt) == {"gate-code": 65536}


def test_the_size_is_that_of_the_server_that_answered_last(servers: Any) -> None:
    big, small = servers(props=props(131072)), servers()
    pt = one(
        Upstream("big", (big.url,), context_size=100_000),
        Upstream("small", (small.url,), context_size=16384),
    )
    assert told(pt) == {"gate-code": 100_000}  # said in mesh.yaml, so before any answer
    answer(pt)
    assert told(pt) == {"gate-code": 100_000} and big.asked == []
    big.status = 503
    answer(pt)
    assert told(pt) == {"gate-code": 16384}


def test_a_size_that_is_no_longer_said_is_dropped(servers: Any) -> None:
    s = servers(props=props(131072))
    now = [1000.0]
    pt = one(Upstream("big", (s.url,)), clock=lambda: now[0])
    answer(pt)
    assert told(pt) == {"gate-code": 131072}
    s.pages.clear()  # another program runs there now
    now[0] += context_size.AGAIN_S + 1
    answer(pt)
    end = time.monotonic() + 5
    while told(pt, wait=False) and time.monotonic() < end:
        time.sleep(0.01)
    assert told(pt, wait=False) == {}


@pytest.mark.parametrize("head", [b"", b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\n"])
def test_a_server_that_drips_holds_one_thread_and_not_for_ever(
    monkeypatch: pytest.MonkeyPatch, head: bytes
) -> None:
    monkeypatch.setattr(context_size, "LOOKUP_S", 0.6)
    asked: list[int] = []
    over = threading.Event()

    def drip(conn: socket.socket) -> None:
        with conn, contextlib.suppress(OSError):
            conn.recv(9999)
            conn.sendall(head)
            while not over.wait(0.02):
                conn.sendall(b"H")

    def accept() -> None:
        with contextlib.suppress(OSError):
            while True:
                conn = srv.accept()[0]
                asked.append(1)
                threading.Thread(target=drip, args=(conn,), daemon=True).start()

    now = [0.0]
    sizes = context_size.ContextSizes(lambda: now[0])
    with socket.create_server(("127.0.0.1", 0)) as srv:
        threading.Thread(target=accept, daemon=True).start()
        url = f"http://127.0.0.1:{srv.getsockname()[1]}"
        up = Upstream("slow", (url,), model="m")
        model = CodeModel("gate-code", (up,))
        for _ in range(8):
            sizes.answered(model, up, url)
            now[0] += context_size.AGAIN_FAILED_S + 1
        assert len(sizes._asking) == 1
        end = time.monotonic() + 5
        while sizes._asking and time.monotonic() < end:
            time.sleep(0.01)
        over.set()
    assert not sizes._asking and len(asked) == 1 and sizes.of(model) == 0


def test_a_gate_is_not_asked(servers: Any) -> None:
    s = servers(props=props(131072))
    pt = one(Upstream("other", (s.url,), gate=True, private=True))
    answer(pt)
    time.sleep(0.1)
    assert told(pt, wait=False) == {} and s.asked == []


def test_mesh_says_the_size(caplog: pytest.LogCaptureFixture) -> None:
    mesh = _Mesh(
        {
            "a": _Res("openai", "http://127.0.0.1:1", context_tokens=65536),
            "b": _Res("openai", "http://127.0.0.1:2", context_tokens="many"),
            "c": _Res("openai", "http://127.0.0.1:3", context_tokens=1),
        }
    )
    models = code_models_from_config({"gate-code": {"upstreams": ["a", "b", "c"]}}, mesh, env={})
    assert [u.context_size for u in models["gate-code"].upstreams] == [65536, 0, 0]
    assert "context_tokens: 'many'" in caplog.text


def test_the_agent_reads_the_list_of_a_real_gate(servers: Any) -> None:
    s = servers(props=props(131072))
    pt = one(Upstream("big", (s.url,)), context=lambda q, p: ("", 0))
    answer(pt)
    told(pt)
    srv = GatewayServer(("127.0.0.1", 0), make_handler(_gw(pt), "tok"), allow_from=["127.0.0.1"])
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        got = probe(f"http://127.0.0.1:{srv.server_address[1]}", "tok", 5)
    finally:
        srv.shutdown()
        srv.server_close()
    assert got.windows == {"gate-code": 131072, "gate-code+rag": 131072}


# -- the agent -----------------------------------------------------------------------------


@pytest.fixture
def root(tmp_path: Path) -> Path:
    r = tmp_path / "proj"
    r.mkdir()
    (r / "big.txt").write_text("line\n" * 3000)
    return r


def reads(n: int, seen: Callable[[int], None] = lambda _k: None) -> Any:
    def respond(body: dict[str, Any], k: int) -> Reply:
        seen(k)
        return tools(("read", {"path": "big.txt"})) if k < n else text("done")

    return respond


LIMITS: dict[str, Any] = {"context_tokens": 12000, "keep_tool_results": 1}


def run(fake: FakeModel, root: Path, **limits: Any) -> tuple[Any, Any, list[str]]:
    ev = Recorder()
    agent = make_agent(fake, root, events=ev, **{**LIMITS, **limits})
    return agent, agent.run("go"), ev.notices


def compacted(agent: Any) -> int:
    return sum(c.startswith("[compacted") for c in tool_msgs(agent))


def test_the_window_that_the_gate_names_is_used(root: Path) -> None:
    with FakeModel(reads(5)) as fake:
        fake.windows = {"gate-code-fast": 131072}
        agent, r, _ = run(fake, root)
        assert r.stop_reason == "done" and compacted(agent) == 0
        assert agent.budget() == 131072 - agent.settings.limits.max_output_tokens
        assert fake.listed == 1
    with FakeModel(reads(5)) as fake:  # a gate that does not say
        agent, r, _ = run(fake, root)
        assert r.stop_reason == "done" and compacted(agent) > 0 and agent.budget() == 12000


def test_the_setting_wins_and_nobody_is_asked(root: Path) -> None:
    with FakeModel(reads(5)) as fake:
        fake.windows = {"gate-code-fast": 131072}
        own = {"gate-code-fast": 20192}
        agent, r, _ = run(fake, root, model_context=own)
        assert r.stop_reason == "done" and agent.budget() == 12000 and fake.listed == 0
        agent.set_model("gate-code")
        assert agent.budget() == 12000  # not known for this one


def test_a_gate_that_learns_the_size_late_is_asked_again(
    root: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(loop, "WINDOW_AGAIN_S", 0.0)
    with FakeModel([]) as fake:

        def learned(k: int) -> None:
            if k == 0:
                fake.windows = {"gate-code-fast": 131072}

        fake.script = reads(5, learned)
        agent, r, _ = run(fake, root)
        assert r.stop_reason == "done" and compacted(agent) == 0
        assert fake.listed == 2  # at the start, and before something would be shortened


def test_a_lookup_that_fails_changes_nothing(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def broken(model: str) -> int:
        raise RuntimeError("no")

    with FakeModel(reads(1)) as fake:
        agent = make_agent(fake, root)
        monkeypatch.setattr(agent.client, "context_length", broken)
        assert agent.run("go").stop_reason == "done" and agent.budget() == 32768


def test_a_refusal_for_length_forgets_the_size(root: Path) -> None:
    full = Reply(status=400, message="the request exceeds the available context size")

    def respond(body: dict[str, Any], k: int) -> Reply:
        if k == 3:
            fake.windows = {"gate-code-fast": 24576}  # a smaller server has answered
            return full
        return tools(("read", {"path": "big.txt"})) if k < 5 else text("done")

    with FakeModel(respond) as fake:
        fake.windows = {"gate-code-fast": 131072}
        agent, r, _ = run(fake, root)
        assert r.stop_reason == "done" and agent.window() == 24576
        assert agent.budget() <= 24576 - 8192


def test_the_room_for_the_answer_is_kept() -> None:
    limits = Limits()
    assert limits.budget(0) == 32768
    assert limits.budget(131072) == 131072 - 8192
    assert limits.budget(8192) == 4096  # never all of it


@pytest.mark.parametrize("window", [1, -5, 10**400, True, "131072", 1.5])
def test_a_size_that_is_none_is_not_known(root: Path, window: Any) -> None:
    with FakeModel([text("done")]) as fake:
        fake.windows = {"gate-code-fast": window}
        agent, r, _ = run(fake, root)
        assert r.stop_reason == "done" and (agent.window(), agent.budget()) == (0, 12000)


def test_a_small_window_shortens_the_answer_not_the_run(root: Path) -> None:
    def ask(window: int, tokens: int) -> tuple[Any, list[dict[str, Any]]]:
        with FakeModel([text("done")]) as fake:
            fake.windows = {"gate-code-fast": window}
            agent = make_agent(fake, root)
            missing = tokens - agent.estimate_tokens()
            assert missing > 0
            return agent.run("x" * int(missing * loop.CHARS_PER_TOKEN)), fake.bodies

    r, bodies = ask(8192, 6000)  # over the budget of 4096
    assert r.stop_reason == "done" and 2000 < bodies[0]["max_tokens"] < 2250
    r, bodies = ask(8192, 7900)
    assert r.stop_reason == "done" and bodies[0]["max_tokens"] == loop.MIN_ANSWER
    r, bodies = ask(8192, 8300)
    assert r.stop_reason == "context_full" and bodies == []
    r, bodies = ask(131072, 6000)
    assert r.stop_reason == "done" and bodies[0]["max_tokens"] == 8192


def test_the_same_wrong_size_is_not_believed_again(root: Path) -> None:
    refused = []

    def respond(body: dict[str, Any], k: int) -> Reply:
        if len(json.dumps(body)) / loop.CHARS_PER_TOKEN > 20_000:
            refused.append(k)
            return Reply(status=400, message="the request exceeds the available context size")
        return tools(("read", {"path": "big.txt"})) if k < 40 else text("done")

    with FakeModel(respond) as fake:
        fake.windows = {"gate-code-fast": 131072}
        agent, r, _ = run(fake, root)
        assert r.stop_reason == "done" and agent.window() == 131072
        assert len(refused) <= 2 and agent.budget() < 30_000
        agent.set_model("gate-code")
        assert agent.budget() == 12000  # only the one that refused


def test_a_smaller_fallback_model_gets_a_fitted_conversation(root: Path) -> None:
    sizes: list[float] = []

    def respond(body: dict[str, Any], k: int) -> Reply:
        if body["model"] == "gate-code-fast":
            if k < 10:
                return tools(("read", {"path": "big.txt"}))
            return Reply(status=503, message="gone")
        sizes.append(len(json.dumps(body)) / loop.CHARS_PER_TOKEN)
        return text("done")

    with FakeModel(respond) as fake:
        fake.windows = {"gate-code-fast": 131072, "gate-code": 32768}
        agent = make_agent(fake, root)
        agent.models = ["gate-code-fast", "gate-code"]
        assert agent.run("go").stop_reason == "done"
        assert len(sizes) == 1 and sizes[0] < 32768 - 8192 and compacted(agent) > 0


def test_model_context_is_read_with_care() -> None:
    assert _limits({"model_context": {"gate-code": 65536}}).model_context == {"gate-code": 65536}
    assert _limits({"model_context": None}).model_context == {}
    for bad in (
        [1],
        {"gate-code": "all"},
        {"gate-code": -1},
        {"gate-code": 5},
        {"gate-code": 10**400},
    ):
        with pytest.raises(GateConfigError, match="model_context"):
            _limits({"model_context": bad})

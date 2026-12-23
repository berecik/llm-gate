# SPDX-License-Identifier: AGPL-3.0-or-later
"""Claude as the last resort of a coding model (gateway/cloud_code.py): what may
never leave the machine, what a call may cost, and that tools and streams
survive both doors. The Anthropic SDK is a scripted fake; nothing is sent."""

from __future__ import annotations

import http.client
import json
import socket
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from llm_gate.gateway import anthropic as an
from llm_gate.gateway.__main__ import _code_models
from llm_gate.gateway.cloud_code import (
    CloudCoder,
    CloudRefused,
    CloudRoute,
    to_claude,
)
from llm_gate.gateway.passthrough import (
    CodeModel,
    Passthrough,
    Timeouts,
    Upstream,
    cloud_models_from_config,
)
from llm_gate.gateway.server import Gateway, GatewayServer, make_handler
from llm_gate.routing.cloud_budget import CloudBudget
from llm_gate.routing.model_router import ModelRouter

TOKEN = "t0ken"
MODEL = "claude-opus-5-5"
ALLOW = {"X-LLM-Gate-Cloud": "allow"}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
        },
    }
]


# -- fakes ------------------------------------------------------------------------------------


def events(*blocks: Any, stop: str = "end_turn", cut: bool = False) -> list[Any]:
    """Messages API events: a string is a text block, a tuple a tool call."""
    out: list[Any] = [
        {
            "type": "message_start",
            "message": {"id": "m1", "usage": {"input_tokens": 1000, "output_tokens": 1}},
        },
        {"type": "ping"},
    ]
    for i, b in enumerate(blocks):
        if isinstance(b, str):
            out.append(
                {"type": "content_block_start", "index": i, "content_block": {"type": "text"}}
            )
            deltas = [{"type": "text_delta", "text": p} for p in (b[:2], b[2:]) if p]
        else:
            block = {"type": "tool_use", "id": f"toolu_{i}", "name": b[0], "input": {}}
            out.append({"type": "content_block_start", "index": i, "content_block": block})
            raw = json.dumps(b[1])
            deltas = [{"type": "input_json_delta", "partial_json": p} for p in (raw[:4], raw[4:])]
        out += [{"type": "content_block_delta", "index": i, "delta": d} for d in deltas]
        out.append({"type": "content_block_stop", "index": i})
    if not cut:
        usage = {"output_tokens": 100}
        out += [
            {"type": "message_delta", "delta": {"stop_reason": stop}, "usage": usage},
            {"type": "message_stop"},
        ]
    return out


class Claude:
    """``client.messages.create``: each call takes the next script (a list of
    events, one of which may be an exception, or an exception to raise)."""

    def __init__(self, *scripts: Any) -> None:
        self.scripts = list(scripts)
        self.calls: list[dict[str, Any]] = []
        self.messages = self

    def create(self, **kw: Any) -> Any:
        self.calls.append(kw)
        script = self.scripts.pop(0) if self.scripts else events("fine")
        if isinstance(script, Exception):
            raise script

        def run() -> Any:
            for ev in script:
                if isinstance(ev, Exception):
                    raise ev
                yield ev

        return run()


class ApiError(Exception):
    status_code = 529


def dead_url() -> str:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{s.getsockname()[1]}"


def ledger(tmp_path: Path, **kw: Any) -> CloudBudget:
    kw.setdefault("daily_caps", {"code": 1.0, "eval": 1.0})
    return CloudBudget(tmp_path / "spend.jsonl", clock=lambda: datetime(2026, 3, 20, 12), **kw)


def rows(b: CloudBudget) -> list[dict[str, Any]]:
    return b._rows()


def settled(s: Site, n: int) -> None:
    """``n`` calls recorded and nothing reserved, within a few seconds."""
    for _ in range(100):
        if len(rows(s.budget)) == n and s.budget.held() == 0:
            return
        time.sleep(0.05)
    raise AssertionError(f"{rows(s.budget)}, held {s.budget.held()}")


class Site:
    """A running gate whose only local upstream is dead."""

    def __init__(self, budget: CloudBudget | None, claude: Claude, **kw: Any) -> None:
        self.claude, self.budget = claude, budget
        self.notices: list[str] = []
        self.coder = CloudCoder(budget, client=claude, notify=self.notices.append)
        spec = {"cloud_fallback": True, "rag_private": True, **kw.pop("model", {})}
        ups = (Upstream("coder", (kw.pop("url", None) or dead_url(),)),)
        self.pt = Passthrough(
            {"gate-code": CodeModel("gate-code", ups, **spec)},
            timeouts=Timeouts(connect_s=1, first_byte_s=5, idle_s=5),
            context=kw.pop("context", None),
            cloud=self.coder,
            cloud_models=cloud_models_from_config({"gate-claude": {"model": MODEL}}),
        )
        self.gw = Gateway(ModelRouter({"routing": {"tasks": {}}}, backends={}), code=self.pt)
        h = make_handler(
            self.gw,
            TOKEN,
            private_from=["127.0.0.1"],
            anthropic_cfg=an.AnthropicConfig(models=(("claude-*", "gate-code"),)),
        )
        self.srv = GatewayServer(("127.0.0.1", 0), h)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.port = self.srv.server_address[1]

    def post(
        self, body: Any, headers: dict[str, str] | None = None, *, door: str = "openai"
    ) -> tuple[int, dict[str, str], bytes]:
        path = "/v1/chat/completions" if door == "openai" else "/v1/messages"
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {TOKEN}", **(headers or {})},
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, {k.lower(): v for k, v in r.headers.items()}, r.read()
        except urllib.error.HTTPError as e:
            return e.code, {k.lower(): v for k, v in e.headers.items()}, e.read()


@pytest.fixture
def site(tmp_path: Path) -> Any:
    made: list[Site] = []

    def make(*scripts: Any, budget: Any = "default", **kw: Any) -> Site:
        b = ledger(tmp_path) if budget == "default" else budget
        made.append(Site(b, Claude(*scripts), **kw))
        return made[-1]

    yield make
    for s in made:
        s.srv.shutdown()
        s.srv.server_close()


def ask(text: str = "Fix the bug in a.py", *, door: str = "openai", **kw: Any) -> dict[str, Any]:
    model = "gate-code" if door == "openai" else "claude-x"
    return {
        "model": model,
        "max_tokens": 500,
        "messages": [{"role": "user", "content": text}],
        **kw,
    }


def later(text: str = "Fix the bug in a.py", **kw: Any) -> dict[str, Any]:
    turns = [
        {"role": "user", "content": text},
        {"role": "assistant", "content": "Looking."},
        {"role": "user", "content": "go on"},
    ]
    return ask(**{"messages": turns, **kw})


DOORS = [(d, s) for d in ("openai", "anthropic") for s in (False, True)]


# -- privacy ----------------------------------------------------------------------------------


@pytest.mark.parametrize(("door", "stream"), DOORS)
def test_private_passage_never_falls_back(site: Any, door: str, stream: bool) -> None:
    s = site(model={"rag": "first"}, context=lambda q, p: ("\n\nPASSAGE", 1, True))
    status, _, _ = s.post(ask(door=door, stream=stream), ALLOW, door=door)
    assert status == 503 and s.claude.calls == []
    # Later turns of the same conversation neither, also with RAG switched off.
    off = {"x_rag": False} if door == "openai" else {}
    status, _, _ = s.post(later(door=door, stream=stream, **off), ALLOW, door=door)
    assert status == 503 and s.claude.calls == [] and rows(s.budget) == []


def test_shareable_passages_go_along(site: Any) -> None:
    s = site(model={"rag": "first"}, context=lambda q, p: ("\n\nPASSAGE", 1, False))
    assert s.post(ask(), ALLOW)[0] == 200
    assert "PASSAGE" in json.dumps(s.claude.calls[0]["messages"])


def test_a_context_that_does_not_say_counts_as_private(site: Any) -> None:
    s = site(model={"rag": "first"}, context=lambda q, p: ("\n\nPASSAGE", 1))
    assert s.post(ask(), ALLOW)[0] == 503 and s.claude.calls == []


def test_private_unknown_after_restart_never_falls_back(site: Any) -> None:
    s = site(context=lambda q, p: ("", 0, False))
    assert s.post(later(), ALLOW)[0] == 503 and s.claude.calls == []
    assert s.post(ask("something new"), ALLOW)[0] == 200  # a fresh one is known


def test_quoting_an_answer_made_from_private_passages_never_falls_back(site: Any) -> None:
    said = "The warehouse robot counts every blue crate twice at night."

    class Up(threading.Thread):
        """One local answer, then nothing listens any more."""

        def __init__(self) -> None:
            super().__init__(daemon=True)
            self.sock = socket.create_server(("127.0.0.1", 0))
            self.url = f"http://127.0.0.1:{self.sock.getsockname()[1]}"

        def run(self) -> None:
            c, _ = self.sock.accept()
            c.recv(65536)
            msg = {"choices": [{"message": {"role": "assistant", "content": said}}]}
            data = json.dumps(msg).encode()
            c.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n" % len(data) + data)
            c.close()
            self.sock.close()

    up = Up()
    up.start()
    s = site(url=up.url, model={"rag": "first"}, context=lambda q, p: ("P", 1, "secret" in q))
    assert s.post(ask("the secret robot"), ALLOW)[0] == 200
    up.join(5)
    assert s.claude.calls == []
    # A client starts a new conversation from a summary (compaction, a sub-agent).
    assert s.post(ask(f"Summary so far. {said} Now continue."), ALLOW)[0] == 503
    assert s.claude.calls == []
    assert s.post(ask("an unrelated question"), ALLOW)[0] == 200


@pytest.mark.parametrize("door", ["openai", "anthropic"])
@pytest.mark.parametrize(
    "headers",
    [{}, *({"X-LLM-Gate-Cloud": v} for v in ("never", "1", "ALLOW", "allow, never", "allowed"))],
)
def test_only_an_allow_header_falls_back(site: Any, door: str, headers: dict[str, str]) -> None:
    s = site()
    status, _, raw = s.post(ask(door=door), headers, door=door)
    assert status == 503 and b"no upstream answered" in raw
    assert s.claude.calls == []


def test_off_by_default_and_config_wiring(monkeypatch: pytest.MonkeyPatch, site: Any) -> None:
    from llm_gate.config import load
    from llm_gate.gateway import __main__ as m
    from llm_gate.mesh import Mesh

    gw_cfg = load("llm").get("gateway")
    assert gw_cfg["cloud_models"] == {} and gw_cfg["cloud_fallback"]["model"] == ""
    s = site(model={"cloud_fallback": False})
    assert s.post(ask(), ALLOW)[0] == 503 and s.claude.calls == []

    class Res:
        kind, url, attrs = "openai", "http://127.0.0.1:1", {}

    class FakeMesh:
        def resource(self, *_a: str) -> Any:
            return Res()

    monkeypatch.setattr(Mesh, "load", classmethod(lambda cls: FakeMesh()))
    spec = {"code_models": {"gate-code": {"upstreams": ["x"]}}}
    pt = _code_models(spec, None, reserved=[])
    assert pt is not None and pt.cloud is None
    spec["code_models"]["gate-code"]["cloud_fallback"] = True
    monkeypatch.setattr(m, "load", lambda _n: {})
    pt = _code_models(spec, None, reserved=[])
    assert pt is not None and pt.cloud is not None and pt.cloud.budget is None


def test_cloud_routes_are_hidden_and_need_the_header(site: Any) -> None:
    s = site()
    assert "gate-claude" not in json.dumps(s.gw.models())
    body = ask(model="gate-claude")
    assert s.post(body)[0] == 503 and s.claude.calls == []
    status, h, _ = s.post(body, ALLOW)
    assert status == 200 and h["x-llm-gate-upstream"] == f"cloud:{MODEL}"
    assert [r["purpose"] for r in rows(s.budget)] == ["eval"]
    # The Anthropic door has no way to it.
    assert s.post({**body, "model": "gate-claude"}, ALLOW, door="anthropic")[0] == 404


def test_a_second_header_is_not_an_allow(site: Any) -> None:
    s = site()
    data = json.dumps(ask()).encode()
    for second, want in (("never", 503), ("allow", 503), (None, 200)):
        c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=10)
        c.putrequest("POST", "/v1/chat/completions")
        c.putheader("Authorization", f"Bearer {TOKEN}")
        c.putheader("Content-Length", str(len(data)))
        c.putheader("X-LLM-Gate-Cloud", "allow")
        if second:
            c.putheader("x-llm-gate-cloud", second)
        c.endheaders(data)
        assert c.getresponse().status == want
        c.close()
    assert len(s.claude.calls) == 1


SAID = "The warehouse robot counts every blue crate twice at night."


def carrying(door: str, where: str, text: str, first: str) -> dict[str, Any]:
    """A clean conversation whose tool result, or tool-call argument, is ``text``."""
    result, prompt = (text, "look") if where == "result" else ("ok", text)
    if door == "openai":
        fn = {"name": "read_file", "arguments": json.dumps({"path": [{"p": prompt}]})}
        turns: list[Any] = [
            {"role": "assistant", "content": None, "tool_calls": [{"id": "t", "function": fn}]},
            {"role": "tool", "tool_call_id": "t", "content": result},
        ]
    else:
        use = {"type": "tool_use", "id": "t", "name": "read_file", "input": {"path": prompt}}
        back = {"type": "tool_result", "tool_use_id": "t", "content": result}
        turns = [{"role": "assistant", "content": [use]}, {"role": "user", "content": [back]}]
    return ask(door=door, messages=[{"role": "user", "content": first}, *turns])


@pytest.mark.parametrize("door", ["openai", "anthropic"])
@pytest.mark.parametrize("where", ["result", "argument"])
def test_a_private_answer_in_a_tool_call_never_falls_back(site: Any, door: str, where: str) -> None:
    s = site(context=lambda q, p: ("", 0, False))
    assert s.pt.remember is not None
    s.pt.remember(f"It works so. {SAID}")
    assert s.post(ask("a task", door=door), ALLOW, door=door)[0] == 200  # known and clean
    for text in (f"Found it. {SAID} Done.", json.dumps({"out": f"Found:\n{SAID}\nDone."})):
        assert s.post(carrying(door, where, text, "a task"), ALLOW, door=door)[0] == 503
    assert len(s.claude.calls) == 1
    assert s.post(carrying(door, where, "Nothing found.", "a task"), ALLOW, door=door)[0] == 200


def test_an_answer_is_remembered_before_the_client_has_all_of_it() -> None:
    from llm_gate.gateway.passthrough import Reply

    class Resp:
        def __init__(self) -> None:
            part = b'data: {"choices":[{"delta":{"content":"secret"}}]}\n'
            self.left = [part, b"data: [DONE]\n"]

        def readline(self) -> bytes:
            return self.left.pop(0) if self.left else b""

    got: list[str] = []
    r = Reply(Upstream("u", ()), "", None, Resp(), remember=got.append)  # type: ignore[arg-type]
    for line in r.lines():
        assert bool(got) == (b"[DONE]" in line)
    assert got == ["secret"]


def prepared(pt: Passthrough, body: dict[str, Any], *, rag: bool, trusted: bool = True) -> bool:
    kw: dict[str, Any] = {"rag": rag, "trusted": trusted, "query_of": str}
    return pt.prepare(body, pt.models["gate-code"], **kw)[2]


def rag_site(context: Any, **spec: Any) -> Passthrough:
    m = CodeModel("gate-code", (), **{"rag_private": True, **spec})
    return Passthrough({"gate-code": m}, context=context)


def test_the_cached_passage_keeps_its_private_mark() -> None:
    pt = rag_site(lambda q, p: ("P", 1, "secret" in q))
    assert prepared(pt, ask("the secret"), rag=True)
    for i in range(4100):  # pushes the conversation out of the memory
        prepared(pt, ask(f"q{i}"), rag=False)
    assert prepared(pt, later("the secret"), rag=False)  # not remembered: private
    pt._private_seen = type(pt._private_seen)()
    assert prepared(pt, ask("the secret"), rag=True)  # the passage comes from the cache


def test_a_parallel_request_cannot_clear_the_private_mark() -> None:
    pt = rag_site(lambda q, p: ("P", 1, True))
    inside, go_on = threading.Event(), threading.Event()

    class Slow(type(pt._private_seen._d)):  # type: ignore[misc]
        """Stops the first request between reading the mark and writing it."""

        def get(self, key: str, default: Any = None) -> Any:
            hit = super().get(key, default)
            if threading.current_thread().name == "plain":
                inside.set()
                go_on.wait(1)
            return hit

    pt._private_seen._d = Slow()
    plain = threading.Thread(
        target=lambda: prepared(pt, ask("same"), rag=False), name="plain", daemon=True
    )
    plain.start()
    assert inside.wait(5)
    rag = threading.Thread(target=lambda: prepared(pt, ask("same"), rag=True), daemon=True)
    rag.start()
    rag.join(0.2)
    go_on.set()
    plain.join(5)
    rag.join(5)
    assert prepared(pt, later("same"), rag=False)


@pytest.mark.parametrize("context", [None, lambda q, p: ("", 0, False)])
def test_an_unknown_conversation_under_way_is_private_whatever_the_models(context: Any) -> None:
    pt = rag_site(context, rag_private=False)
    two = ask(messages=[{"role": "user", "content": "a"}, {"role": "user", "content": "b"}])
    assert prepared(pt, later("x"), rag=False) and prepared(pt, two, rag=False)
    assert not prepared(pt, later("y"), rag=False, trusted=False)  # never gets private ones
    system = ask(messages=[{"role": "system", "content": "s"}, {"role": "user", "content": "z"}])
    assert not prepared(pt, system, rag=False)
    assert not prepared(pt, later("z"), rag=False)  # known from its first turn


# -- money ------------------------------------------------------------------------------------


def test_the_call_is_recorded_and_the_answer_says_who_and_how_much(site: Any) -> None:
    s = site()
    status, h, _ = s.post(ask(), ALLOW)
    assert status == 200 and h["x-llm-gate-upstream"] == f"cloud:{MODEL}"
    (row,) = rows(s.budget)
    assert (row["purpose"], row["model"]) == ("code", MODEL)
    assert (row["input_tokens"], row["output_tokens"]) == (1000, 100)
    assert float(h["x-llm-gate-cost-usd"]) == row["usd"] == pytest.approx(0.006)
    assert s.budget.held() == 0


def test_refused_without_budget_price_or_cap(tmp_path: Path) -> None:
    body = ask()
    c = Claude()
    with pytest.raises(CloudRefused, match="no budget block"):
        CloudCoder(None, client=c).open(body, stream=False)
    with pytest.raises(CloudRefused, match="no price"):
        CloudCoder(ledger(tmp_path), CloudRoute(model="claude-new"), client=c).open(
            body, stream=False
        )
    with pytest.raises(CloudRefused, match="no daily cap"):
        CloudCoder(ledger(tmp_path, daily_caps={}), client=c).open(body, stream=False)
    assert c.calls == []


def test_caps_refuse_like_no_model_and_tell_the_owner_once(site: Any, tmp_path: Path) -> None:
    b = ledger(tmp_path, daily_caps={"code": 0.01})
    s = site(budget=b)
    for _ in range(3):
        status, _, raw = s.post(ask(max_tokens=16000), ALLOW)
        assert status == 503 and b"no upstream answered" in raw
    assert s.claude.calls == [] and s.notices == ["code"]
    over = ledger(tmp_path / "x", daily_avg_usd=0.0, headroom_usd=0.0)
    assert over.reserve("code", 0.001) is None  # the overall allowance counts too


def test_cap_defaults_come_with_the_budget_block(tmp_path: Path) -> None:
    b = CloudBudget.from_config({"budget": {"monthly_usd": 10}}, path=tmp_path / "l")
    assert b.daily_caps == {"code": 1.0, "eval": 0.0}
    b = CloudBudget.from_config({"budget": {"daily_caps": {"eval": 3}}}, path=tmp_path / "l")
    assert b.daily_caps == {"code": 1.0, "eval": 3.0} and b.ide_daily_usd == 1.0


def test_running_calls_count_against_the_cap(tmp_path: Path) -> None:
    b = ledger(tmp_path, daily_caps={"code": 0.5})
    coder = CloudCoder(b, client=Claude())
    first = coder.open(ask(max_tokens=16000), stream=True)  # holds ≈ $0.32
    with pytest.raises(CloudRefused, match="allowance"):
        coder.open(ask(max_tokens=16000), stream=True)
    list(first.lines())
    first.close()
    assert b.held() == 0 and b.today_spent("code") == pytest.approx(0.006)
    coder.open(ask(max_tokens=16000), stream=True).close()


def test_an_abandoned_stream_is_recorded_at_its_upper_bound(tmp_path: Path) -> None:
    b = ledger(tmp_path)
    r = CloudCoder(b, client=Claude()).open(ask(max_tokens=2000), stream=True)
    next(r.lines())
    r.close()
    r.close()
    (row,) = rows(b)
    assert row["input_tokens"] == 1000 and row["output_tokens"] == 2000
    assert "upper bound" in row["who"] and b.held() == 0


def test_a_client_that_leaves_is_recorded(site: Any) -> None:
    many = events("x" * 10)
    many[3:3] = [
        {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "y" * 5000}}
    ] * 3000
    s = site(many)
    c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=10)
    c.request(
        "POST",
        "/v1/chat/completions",
        json.dumps(ask(stream=True)),
        {"Authorization": f"Bearer {TOKEN}", **ALLOW},
    )
    c.getresponse().read(100)
    c.sock.close() if c.sock else None
    c.close()
    settled(s, 1)


def test_an_error_answer_costs_nothing_an_unclear_one_counts(tmp_path: Path) -> None:
    b = ledger(tmp_path)
    with pytest.raises(CloudRefused, match="ApiError 529"):
        CloudCoder(b, client=Claude(ApiError("text"))).open(ask(), stream=False)
    assert rows(b) == [] and b.held() == 0
    with pytest.raises(CloudRefused, match="TimeoutError"):
        CloudCoder(b, client=Claude(TimeoutError())).open(ask(), stream=False)
    assert len(rows(b)) == 1 and rows(b)[0]["output_tokens"] == 500 and b.held() == 0


def test_a_ledger_that_fails_keeps_the_money_reserved(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    b = ledger(tmp_path)

    def broken(*_a: Any, **_k: Any) -> float:
        raise OSError("disk full")

    monkeypatch.setattr(b, "record", broken)
    CloudCoder(b, client=Claude()).open(ask(), stream=False).close()
    assert b.held("code") > 0.006


@pytest.mark.parametrize("bad", ["read-only", "unreadable", "not text"])
def test_no_call_without_a_ledger_that_can_be_read_and_written(tmp_path: Path, bad: str) -> None:
    b = ledger(tmp_path)
    b.path.write_text("")
    if bad == "not text":
        b.path.write_bytes(b"\xff\xfe\n")
    else:
        b.path.chmod(0o400 if bad == "read-only" else 0o200)
    c = Claude()
    with pytest.raises(CloudRefused):
        CloudCoder(b, client=c).open(ask(), stream=False)
    assert c.calls == []


def test_a_call_cut_off_by_a_stop_is_written_down_when_its_hold_expires(tmp_path: Path) -> None:
    b = ledger(tmp_path)
    CloudCoder(b, client=Claude()).open(ask(), stream=True)  # the gate dies here
    held = b.held("code")
    assert held > 0 and rows(b) == []
    after = ledger(tmp_path)  # the next process
    after.hold_ttl_s = 0.0
    b.path.touch()
    b.path.chmod(0o400)
    assert after.held("code") == held and rows(b) == []  # can't be written: stays reserved
    b.path.chmod(0o600)
    assert after.held() == 0 and after.held() == 0
    (row,) = rows(b)
    assert row["usd"] == held and row["unsettled"] is True
    assert (row["purpose"], row["model"]) == ("code", MODEL) and row["ts"].startswith("2026-03-20")
    assert after.today_spent("code") == held


def test_dense_text_is_reserved_at_its_upper_bound(tmp_path: Path) -> None:
    b = ledger(tmp_path)
    text = "\u6f22" * 10_000  # one character may be up to three tokens
    CloudCoder(b, client=Claude()).open(ask(text), stream=True)
    assert b.held("code") >= 30_000 * 5e-6 + 500 * 20e-6


def test_a_price_that_sets_only_some_rates_keeps_the_others(tmp_path: Path) -> None:
    b = ledger(tmp_path, prices={MODEL: {"input": 6.0, "output": 30.0}, "new": {"input": 1.0}})
    usage = {"input_tokens": 10**6, "cache_read_input_tokens": 10**6}
    assert b.cost(MODEL, usage) == pytest.approx(6.2)
    assert b.price("new")["cache_read"] == 1.0 and b.price("new")["input"] == 1.0
    CloudCoder(b, client=Claude()).open(ask(), stream=False)


@pytest.mark.parametrize("door", ["openai", "anthropic"])
@pytest.mark.parametrize("limit", ["0.001", "nonsense", "nan"])
def test_the_caller_can_cap_one_call(site: Any, door: str, limit: str) -> None:
    s = site()
    status, _, _ = s.post(ask(door=door), {**ALLOW, "X-LLM-Gate-Max-USD": limit}, door=door)
    assert status == 503 and s.claude.calls == [] and s.budget.held() == 0
    assert s.post(ask(door=door), {**ALLOW, "X-LLM-Gate-Max-USD": "0.5"}, door=door)[0] == 200


def test_a_failed_call_says_what_it_was_booked_at(site: Any) -> None:
    s = site(TimeoutError(), ApiError())
    body = ask(model="gate-claude")
    status, h, _ = s.post(body, ALLOW)
    (row,) = rows(s.budget)
    assert status == 503 and float(h["x-llm-gate-cost-usd"]) == row["usd"] > 0
    assert float(s.post(body, ALLOW)[1]["x-llm-gate-cost-usd"]) == 0


# -- protocol ---------------------------------------------------------------------------------


@pytest.mark.parametrize("stream", [False, True])
def test_tool_calls_through_the_openai_door(site: Any, stream: bool) -> None:
    s = site(
        events(
            "On it.", ("read_file", {"path": "a"}), ("read_file", {"path": "b"}), stop="tool_use"
        )
    )
    status, _, raw = s.post(ask(tools=TOOLS, temperature=0.2, stream=stream), ALLOW)
    assert status == 200
    if stream:
        from llm_gate.agent.client import read_stream

        got = read_stream(iter(raw.splitlines(keepends=True)))
        assert raw.rstrip().endswith(b"data: [DONE]")
        calls = [(c.id, c.name, json.loads(c.arguments)) for c in got.tool_calls]
        content, finish, usage = got.content, got.finish_reason, got.usage
    else:
        d = json.loads(raw)
        m = d["choices"][0]["message"]
        calls = [
            (c["id"], c["function"]["name"], json.loads(c["function"]["arguments"]))
            for c in m["tool_calls"]
        ]
        content, finish, usage = m["content"], d["choices"][0]["finish_reason"], d["usage"]
    assert calls == [
        ("toolu_1", "read_file", {"path": "a"}),
        ("toolu_2", "read_file", {"path": "b"}),
    ]
    assert content == "On it." and finish == "tool_calls"
    assert usage["prompt_tokens"] == 1000 and usage["completion_tokens"] == 100
    sent = s.claude.calls[0]
    assert sent["tools"][0]["input_schema"]["properties"] == {"path": {"type": "string"}}
    assert "temperature" not in sent and sent["stream"] is True and sent["max_tokens"] == 500


def test_a_streamed_tool_call_without_arguments_is_an_empty_object(site: Any) -> None:
    script = events(("list_all", {}), ("read_file", {"path": "a"}), stop="tool_use")
    bare = [e for e in script if '"{}"' not in json.dumps(e)]
    assert len(bare) == len(script) - 1 or len(bare) == len(script) - 2
    s = site(bare)
    raw = s.post(ask(tools=TOOLS, stream=True), ALLOW)[2]
    from llm_gate.agent.client import read_stream

    got = read_stream(iter(raw.splitlines(keepends=True)))
    assert [c.arguments for c in got.tool_calls] == ["{}", '{"path": "a"}']


@pytest.mark.parametrize("stream", [False, True])
def test_a_tool_round_through_the_anthropic_door(site: Any, stream: bool) -> None:
    s = site(events("Hi."), events(("read_file", {"path": "b"}), stop="tool_use"))
    # The gate has to know the conversation from its first turn.
    s.post(ask("read a, then b", door="anthropic"), ALLOW, door="anthropic")
    body = {
        "model": "claude-x",
        "max_tokens": 500,
        "stream": stream,
        "tools": [{"name": "read_file", "input_schema": {"type": "object", "properties": {}}}],
        "messages": [
            {"role": "user", "content": "read a, then b"},
            {
                "role": "assistant",
                "content": [
                    {"type": "tool_use", "id": "t1", "name": "read_file", "input": {"path": "a"}}
                ],
            },
            {
                "role": "user",
                "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "AAA"}],
            },
        ],
    }
    status, h, raw = s.post(body, ALLOW, door="anthropic")
    assert status == 200 and h["x-llm-gate-upstream"] == f"cloud:{MODEL}"
    sent = s.claude.calls[1]["messages"]
    assert [m["role"] for m in sent] == ["user", "assistant", "user"]
    use, result = sent[1]["content"][0], sent[2]["content"][0]
    assert use["input"] == {"path": "a"} and result["tool_use_id"] == use["id"]
    assert result["content"] == "AAA"
    if stream:
        text = raw.decode()
        assert "event: message_stop" in text and '"stop_reason": "tool_use"' in text.replace(
            '":"', '": "'
        )
        assert "input_json_delta" in text
    else:
        d = json.loads(raw)
        assert d["stop_reason"] == "tool_use" and d["content"][0]["input"] == {"path": "b"}
        assert float(h["x-llm-gate-cost-usd"]) > 0


def test_parallel_results_share_one_turn_and_repeated_ids_are_renumbered() -> None:
    def call(i: str) -> dict[str, Any]:
        return {"id": i, "function": {"name": "read_file", "arguments": "{}"}}

    msgs = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": None, "tool_calls": [call("a"), call("b")]},
        {"role": "tool", "tool_call_id": "b", "content": "2"},
        {"role": "tool", "tool_call_id": "a", "content": "1"},
        {"role": "assistant", "reasoning_content": "hm", "tool_calls": [call("a")]},
        {"role": "tool", "tool_call_id": "a", "content": "3"},
    ]
    out = to_claude({"messages": msgs}, model=MODEL, max_tokens=9, effort="low")
    assert out["system"] == "S" and [m["role"] for m in out["messages"]] == [
        *("user", "assistant") * 2,
        "user",
    ]
    first = out["messages"][1]["content"]
    assert [r["tool_use_id"] for r in out["messages"][2]["content"]] == [
        first[1]["id"],
        first[0]["id"],
    ]
    assert out["messages"][3]["content"][0]["id"] not in {c["id"] for c in first}
    assert "hm" not in json.dumps(out)


@pytest.mark.parametrize(
    "extra",
    [
        {"tool_choice": "required"},
        {"messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]},
        {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]}]},
        {"response_format": {"type": "json_object"}},
    ],
)
def test_what_cannot_be_carried_over_is_refused(site: Any, extra: dict[str, Any]) -> None:
    s = site()
    assert s.post(ask(**extra), ALLOW)[0] == 503
    assert s.claude.calls == [] and rows(s.budget) == []


def test_failure_before_the_first_byte_is_503_and_after_it_in_stream(site: Any) -> None:
    broken = [*events("Hello", cut=True), RuntimeError("private words")]
    s = site(ApiError("private words"), broken, events("Hello", cut=True))
    status, _, raw = s.post(ask(stream=True), ALLOW)
    assert status == 503 and b"private words" not in raw
    for _ in range(2):
        status, _, raw = s.post(ask(stream=True), ALLOW)
        assert status == 200 and b'"error"' in raw and b"[DONE]" not in raw
        assert b"private words" not in raw
    settled(s, 2)  # recorded just after the stream's end is written


def test_a_refusal_is_passed_on_and_recorded(site: Any) -> None:
    s = site(events(stop="refusal"))
    status, _, raw = s.post(ask(), ALLOW)
    assert status == 200
    assert json.loads(raw)["choices"][0]["finish_reason"] == "content_filter"
    assert len(rows(s.budget)) == 1

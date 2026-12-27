# SPDX-License-Identifier: AGPL-3.0-or-later
"""Named clients of the gateway: what each token opens, every refusal with its status,
the daily limits, the ledger, `llm-gate clients`, and that no token is ever shown."""

from __future__ import annotations

import http.client
import io
import json
import logging
import os
import socket
import stat
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Iterator
from datetime import date, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import yaml
from test_gateway_code import Upstream_, free_url, sse_lines
from test_gateway_ide import _K, _Fake

from llm_gate.config import PACKAGE_DEFAULTS
from llm_gate.gateway import __main__ as gate_main
from llm_gate.gateway import clients as cl
from llm_gate.gateway import clients_cli, owner_doors
from llm_gate.gateway.anthropic import AnthropicConfig
from llm_gate.gateway.cloud_code import CloudRefused
from llm_gate.gateway.logtext import shown
from llm_gate.gateway.passthrough import CodeModel, Passthrough, Timeouts, Upstream
from llm_gate.gateway.server import Gateway, GatewayServer, make_handler
from llm_gate.health import FAIL, OFF, OK, WARN, Health
from llm_gate.mesh import Mesh
from llm_gate.owner import notify as owner_notify
from llm_gate.routing.model_router import ModelRouter

OWNER, SHARED = "owner-token", "shared-token"
TOKEN = "tablet-token"
NOON = datetime(2026, 12, 25, 12, 0)


class Clock:
    def __init__(self, at: datetime = NOON) -> None:
        self.at = at

    def __call__(self) -> datetime:
        return self.at


@pytest.fixture
def site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A configuration directory of its own over the defaults, and a state directory."""
    d = tmp_path / "site"
    d.mkdir()
    monkeypatch.setenv("LLM_GATE_CONFIG_ROOT", f"{PACKAGE_DEFAULTS}{os.pathsep}{d}")
    monkeypatch.setenv("LLM_GATE_STATE_DIR", str(tmp_path / "state"))
    return d


def write(site: Path, **clients: dict[str, Any]) -> None:
    f = site / "clients.yaml"
    f.write_text(yaml.safe_dump({"clients": clients}))
    f.chmod(0o600)


def entry(token: str = TOKEN, **kw: Any) -> dict[str, Any]:
    return {"token_sha256": cl.token_digest(token), "models": ["*"], **kw}


class Gate:
    """A gateway with a conversation model (a paid backend first), a coding model and a
    knowledge base whose best passage is private."""

    def __init__(self, up: str) -> None:
        self.paid, self.local = _Fake("paid"), _Fake("local")
        self.k = _K(private_top=True)
        self.context: list[tuple[str, bool]] = []
        self.clock = Clock()
        router = ModelRouter(
            {
                "routing": {
                    "tasks": {"open_qa": ["claude", "local-s"], "code": ["claude", "local-s"]}
                }
            },
            backends={"claude": self.paid, "local-s": self.local},
        )

        def context(query: str, private: bool) -> tuple[str, int]:
            self.context.append((query, private))
            return "\n\nPASSAGES", 1

        self.pt = Passthrough(
            {
                n: CodeModel(n, (Upstream("box", (up,)),), rag_private=True)
                for n in ("gate-code", "gate-code-fast", "other")
            },
            timeouts=Timeouts(connect_s=1.0, first_byte_s=5.0, idle_s=5.0),
            context=context,
        )
        self.usage = cl.ClientUsage(now=self.clock)
        self.gw = Gateway(router, self.k, code=self.pt)
        a_cfg = AnthropicConfig((("claude-*", "gate-code"), ("big-*", "other")))
        handler = make_handler(
            self.gw,
            OWNER,
            shareable_token=SHARED,
            anthropic_cfg=a_cfg,
            clients=cl.Clients(self.usage),
        )
        self.srv = GatewayServer(("127.0.0.1", 0), handler)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"

    def ask(
        self, path: str, body: Any = None, token: str = TOKEN, **headers: str
    ) -> tuple[int, dict[str, str], Any]:
        req = urllib.request.Request(
            self.url + path,
            data=None if body is None else json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {token}", **headers},
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                status, got, raw = r.status, dict(r.headers.items()), r.read()
        except urllib.error.HTTPError as e:
            status, got, raw = e.code, dict(e.headers.items()), e.read()
        try:
            return status, got, json.loads(raw)
        except ValueError:
            return status, got, raw

    def chat(self, model: str = "gate-chat", token: str = TOKEN, **kw: Any) -> Any:
        body = {"model": model, "messages": [{"role": "user", "content": "Cześć"}], **kw}
        return self.ask("/v1/chat/completions", body, token)

    def ask_raw(self, model: str, token: str) -> bytes:
        body = {"model": model, "messages": [{"role": "user", "content": "x"}]}
        req = urllib.request.Request(
            self.url + "/v1/chat/completions",
            data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {token}"},
        )
        with urllib.request.urlopen(req, timeout=10) as r:
            return bytes(r.read())

    def message(self, model: str = "claude-x", token: str = TOKEN, **kw: Any) -> Any:
        body = {"model": model, "max_tokens": 9, "messages": [{"role": "user", "content": "hi"}]}
        return self.ask("/v1/messages?beta=true", {**body, **kw}, token)

    def mcp(self, method: str, token: str = TOKEN, **params: Any) -> Any:
        msg = {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        return self.ask("/mcp", msg, token)

    def row(self, name: str = "tablet") -> dict[str, Any]:
        return self.usage.day(self.clock().date()).get(name, {})


@pytest.fixture
def upstream() -> Iterator[Upstream_]:
    up = Upstream_()
    yield up
    up.close()


@pytest.fixture
def gate(site: Path, upstream: Upstream_) -> Iterator[Gate]:
    g = Gate(upstream.url)
    yield g
    g.srv.shutdown()
    g.srv.server_close()


def said(answer: Any) -> str:
    return str(answer[2]["error"]["message"])


# -- the owner's tokens ----------------------------------------------------------------------


def test_the_two_tokens_of_the_owner_work_as_before(site, gate):
    write(site, tablet=entry(models=[], doors=[], daily_requests=1))
    search = {"query": "furtka", "include_private": True}
    for token, private in ((OWNER, True), (SHARED, False)):
        assert gate.ask("/v1/models", token=token)[2] == gate.gw.models()
        hits = gate.ask("/v1/rag/search", search, token)[2]["data"]
        assert any(h["private"] for h in hits) is private
        assert gate.chat("other", token)[0] == 200
        assert gate.message("big-1", token)[0] == 200
        tools = gate.mcp("tools/list", token)[2]["result"]["tools"]
        assert [t["name"] for t in tools] == ["search_knowledge", "knowledge_status"]
    # A paid backend is still first for them; the private top hit keeps the full token local.
    assert gate.chat("gate-chat", SHARED)[2]["x_engine"] == "claude"
    assert gate.chat("gate-chat", OWNER)[2]["x_engine"] == "local-s"
    assert gate.chat(token="wrong")[0] == 401 and gate.ask("/v1/models", token="")[0] == 401
    assert gate.usage.day(NOON.date()) == {}  # nothing of theirs is in the clients' ledger


def test_the_owner_s_stream_keeps_its_bytes(gate, upstream):
    _s, _h, raw = gate.chat("gate-code", OWNER, stream=True)
    assert raw == b"".join(sse_lines("fake", 3))
    assert "stream_options" not in upstream.bodies[-1]


# -- refusals --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kw", "status", "word", "reason"),
    [
        ({"disabled": True}, 401, "disabled", "disabled"),
        ({"expires": date(2026, 12, 24)}, 401, "expired", "expired"),
        ({"from": ["192.0.2.0/24"]}, 403, "address", "from"),
        ({"doors": ["rag"]}, 403, "door 'chat'", "door"),
        ({"models": ["gate-code*"]}, 403, "it may use: gate-code, gate-code-fast", "model"),
        ({"models": []}, 403, "it may use: none", "model"),
    ],
)
def test_each_refusal_has_its_status_and_is_counted(site, gate, kw, status, word, reason):
    write(site, tablet=entry(**kw))
    got = gate.chat()
    assert got[0] == status and word in said(got) and "Retry-After" not in got[1]
    assert gate.row() == {"refused": {reason: 1}}
    assert not gate.paid.calls and not gate.local.calls


def test_the_last_day_and_the_right_address_are_served(site, gate):
    write(site, tablet=entry(expires=NOON.date(), **{"from": ["192.0.2.1", "127.0.0.0/8"]}))
    assert gate.chat()[0] == 200
    gate.clock.at = NOON + timedelta(days=1)
    assert gate.chat()[0] == 401


def test_a_refusal_at_the_anthropic_door_has_its_shape(site, gate):
    write(site, tablet=entry(doors=["chat"]))
    status, _h, body = gate.message()
    assert status == 403 and body["error"]["type"] == "permission_error"
    write(site, tablet=entry(daily_requests=1))
    assert gate.message()[0] == 200
    status, headers, body = gate.message()
    assert status == 429 and body["error"]["type"] == "rate_limit_error"
    assert headers["Retry-After"] == str(12 * 3600)


def test_the_token_works_as_an_x_api_key_too(site, gate):
    write(site, tablet=entry())
    req = urllib.request.Request(gate.url + "/v1/models", headers={"x-api-key": TOKEN})
    with urllib.request.urlopen(req, timeout=5) as r:
        assert r.status == 200


# -- models ----------------------------------------------------------------------------------


def test_a_client_sees_and_uses_only_its_models(site, gate, upstream):
    write(site, tablet=entry(models=["gate-code*", "gate-chat"]))
    names = [m["id"] for m in gate.ask("/v1/models")[2]["data"]]
    assert names == ["gate-chat", "gate-code", "gate-code-fast"]  # no +rag without that door
    assert gate.chat("gate-code-fast")[0] == 200 and gate.chat("gate-code:latest")[0] == 200
    n = len(upstream.bodies)
    for name in ("other", "gate-rag", "gate-code+rag", "no-such", ""):
        assert gate.chat(name)[0] == 403
    assert gate.message("claude-x")[0] == 200
    got = gate.message("big-1")  # mapped to a model it may not use
    assert got[0] == 403 and said(got).endswith("it may use: gate-code, gate-code-fast")
    assert "other" not in said(got)
    assert len(upstream.bodies) == n + 1


def test_a_bad_body_is_an_error_of_the_request_not_of_the_gate(site, gate):
    write(site, tablet=entry())
    assert gate.ask("/v1/chat/completions", ["x"])[0] == 400
    assert gate.ask("/v1/nothing", {})[0] == 404
    assert gate.ask("/v1/embeddings", {})[0] == 404  # the gateway has no such door


# -- the knowledge base, paid models and tools -----------------------------------------------


def test_private_passages_never_reach_a_client(site, gate):
    write(site, tablet=entry(doors=["chat", "messages", "rag", "mcp"]))
    got = gate.ask("/v1/rag/search", {"query": "furtka", "include_private": True})
    assert got[0] == 200 and [h["private"] for h in got[2]["data"]] == [False]
    status, _h, body = gate.chat("gate-chat")
    assert status == 200 and all(not c.get("include_private", True) for c in gate.k.asked)
    assert "furtki" not in str(gate.local.calls) and body["x_sources"]
    for model in ("gate-code+rag", "gate-code"):  # loopback, and rag_private: still none
        assert gate.chat(model, x_rag=True)[1]["X-LLM-Gate-Passages"] == "1"
    assert gate.message(x_rag=True)[1]["X-LLM-Gate-Passages"] == "1"
    assert gate.context and not any(private for _q, private in gate.context)
    found = gate.mcp("tools/call", name="search_knowledge", arguments={"query": "furtka"})
    assert "furtki" not in json.dumps(found[2]) and "/dev/gw.md" in json.dumps(found[2])


def test_without_the_rag_door_there_is_no_passage_at_all(site, gate):
    write(site, tablet=entry(doors=["chat", "messages", "mcp"]))
    assert gate.ask("/v1/rag/search", {"query": "x"})[0] == 403
    assert "x_sources" not in gate.chat("gate-chat")[2]
    assert gate.chat("gate-code", x_rag=True)[1]["X-LLM-Gate-Passages"] == "0"
    assert gate.message(x_rag=True)[1]["X-LLM-Gate-Passages"] == "0"
    assert gate.k.asked == [] and gate.context == []
    got = gate.mcp("tools/call", name="search_knowledge", arguments={"query": "x"})
    assert got[2]["result"]["isError"] and gate.row()["refused"] == {"door": 1, "tool": 1}


def test_a_paid_model_is_never_called_for_a_client(site, gate, monkeypatch):
    write(site, tablet=entry())
    for stream in (False, True):
        assert gate.chat("gate-chat", stream=stream)[0] == 200
    assert not gate.paid.calls and len(gate.local.calls) == 2
    # The coding models: no fallback, whatever the header says, and no direct route.
    asked: list[bool] = []

    class Cloud:
        def open(self, *_a: Any, **_kw: Any) -> Any:
            asked.append(True)
            raise AssertionError("called")

    gate.pt.cloud = Cloud()  # type: ignore[assignment]
    gate.pt.cloud_models = {"gate-claude": CodeModel("gate-claude", ())}
    down = CodeModel("gate-code", (Upstream("box", (free_url(),)),), cloud_fallback=True)
    gate.pt.models["gate-code"] = down
    allow = {"X-LLM-Gate-Cloud": "allow"}
    body = {"model": "gate-code", "messages": [{"role": "user", "content": "x"}]}
    assert gate.ask("/v1/chat/completions", body, **allow)[0] == 503
    body = {**body, "model": "claude-x", "max_tokens": 5}
    assert gate.ask("/v1/messages", body, **allow)[0] == 503
    body = {**body, "model": "gate-claude"}
    assert gate.ask("/v1/chat/completions", body, **allow)[0] == 403
    assert asked == []


def test_mcp_offers_the_tools_of_the_doors_and_never_the_workers(site, gate, monkeypatch):
    from llm_gate.gateway import local_tools

    monkeypatch.setattr(local_tools, "advertised_tools", lambda: local_tools.MCP_TOOLS)
    monkeypatch.setattr(owner_doors, "advertised_tools", lambda: owner_doors.MCP_TOOLS)
    monkeypatch.setattr(local_tools, "mcp_tool", lambda *_a, **_kw: 1 // 0)

    def tools() -> list[str]:
        return [t["name"] for t in gate.mcp("tools/list")[2]["result"]["tools"]]

    write(site, tablet=entry(doors=["mcp"]))
    assert tools() == []
    write(site, tablet=entry(doors=["mcp", "ask"]))
    assert tools() == ["ask_owner", "owner_answer"]
    write(site, tablet=entry(doors=list(cl.DOORS)))
    assert set(tools()) == set(cl.TOOL_DOORS)
    for name in local_tools.MCP_TOOL_NAMES:
        got = gate.mcp("tools/call", name=name, arguments={"repo": "/", "spec": "x"})
        assert got[2]["result"]["isError"] and "may not use the tool" in json.dumps(got[2])


def test_every_tool_of_the_gateway_is_a_door_s_or_refused():
    from llm_gate.gateway import local_tools
    from llm_gate.gateway.server import MCP_TOOLS

    offered = {t["name"] for t in MCP_TOOLS} | owner_doors.MCP_TOOL_NAMES
    assert offered == set(cl.TOOL_DOORS)
    assert not local_tools.MCP_TOOL_NAMES & set(cl.TOOL_DOORS)


def test_a_client_reads_the_answers_to_its_own_questions_only(site, gate):
    (site / "notify.yaml").write_text("enabled: true\n")
    write(site, tablet=entry(doors=["ask", "mcp"]), other=entry("other-token", doors=["ask"]))
    status, _h, q = gate.ask("/v1/ask", {"text": "Go on?"})
    assert status == 200 and gate.ask(f"/v1/ask/{q['id']}")[0] == 200
    assert gate.ask(f"/v1/ask/{q['id']}", token="other-token")[0] == 404
    assert gate.ask(f"/v1/ask/{q['id']}", token=OWNER)[0] == 200
    mine = gate.ask("/v1/ask", {"text": "And this?"}, OWNER)[2]["id"]
    assert gate.ask(f"/v1/ask/{mine}")[0] == 404
    got = gate.mcp("tools/call", name="owner_answer", arguments={"id": mine})
    assert got[2]["result"]["isError"]
    assert gate.ask("/v1/notify", {"text": "x"})[0] == 403


# -- limits and the ledger -------------------------------------------------------------------


def test_the_daily_requests_end_and_come_back_at_midnight(site, gate):
    write(site, tablet=entry(daily_requests=2), other=entry("other-token"))
    gate.clock.at = datetime(2026, 12, 25, 23, 59, 30)
    assert [gate.chat()[0] for _ in range(3)] == [200, 200, 429]
    got = gate.chat()
    assert got[1]["Retry-After"] == "30" and "2 requests" in said(got)
    assert gate.chat(token="other-token")[0] == 200
    assert gate.row()["requests"] == 2 and gate.row()["refused"] == {"limit": 2}
    assert gate.ask("/v1/models")[0] == 200  # looking is free
    gate.clock.at = datetime(2026, 12, 26, 0, 0, 0)
    assert gate.chat()[0] == 200 and gate.row()["requests"] == 1


def test_tokens_are_counted_and_limited(site, gate):
    write(site, tablet=entry(daily_tokens=160))
    assert gate.chat("gate-code")[0] == 200  # 100 + 9
    assert gate.message(stream=True)[0] == 200  # 50 + 3: over the limit now
    row = gate.row()
    assert (row["prompt_tokens"], row["completion_tokens"]) == (150, 12)
    assert row["requests"] == 2 and row["last"] == "2026-12-25T12:00:00"
    got = gate.chat("gate-code")
    assert got[0] == 429 and "160 tokens" in said(got)


def test_a_stream_is_counted_at_its_end_also_when_the_client_did_not_ask(site, gate, upstream):
    write(site, tablet=entry())
    _s, _h, raw = gate.chat("gate-code", stream=True)
    assert upstream.bodies[-1]["stream_options"] == {"include_usage": True}
    assert raw == b"".join(sse_lines("fake", 3))
    assert (gate.row()["prompt_tokens"], gate.row()["completion_tokens"]) == (50, 3)


def test_the_usage_chunk_goes_only_to_a_client_that_asked(site, gate, upstream, monkeypatch):
    import test_gateway_code as tgc

    usage = {"choices": [], "usage": {"prompt_tokens": 7, "completion_tokens": 2}}
    extra = b"data: " + json.dumps(usage).encode() + b"\n\n"
    real = sse_lines("fake", 1)
    lines = [*real[:-2], extra, real[-1]]
    monkeypatch.setattr(tgc, "sse_lines", lambda *_a: lines)
    write(site, tablet=entry())
    assert gate.chat("gate-code", stream=True)[2] == b"".join([*real[:-2], real[-1]])
    asked = {"include_usage": True}
    assert gate.chat("gate-code", stream=True, stream_options=asked)[2] == b"".join(lines)
    assert (gate.row()["prompt_tokens"], gate.row()["completion_tokens"]) == (14, 4)


def test_an_answer_without_numbers_is_estimated_and_says_so(site, gate):
    write(site, tablet=entry())
    assert gate.chat("gate-chat")[0] == gate.chat("gate-chat", stream=True)[0] == 200
    row = gate.row()
    assert (row["requests"], row["estimated"]) == (2, 2)
    assert row["prompt_tokens"] > 20 and row["completion_tokens"] == 2 * 2  # "local"


def test_a_client_that_leaves_a_stream_is_still_counted(site, gate, upstream):
    write(site, tablet=entry())
    upstream.chunks, upstream.delay = 50, 0.05
    done = threading.Event()
    real = gate.usage.spent
    gate.usage.spent = lambda *a, **kw: (real(*a, **kw), done.set())  # type: ignore[assignment, func-returns-value]
    conn = http.client.HTTPConnection(*gate.srv.server_address, timeout=5)
    body = {"model": "gate-code", "stream": True, "messages": [{"role": "user", "content": "x"}]}
    conn.request(
        "POST", "/v1/chat/completions", json.dumps(body), {"Authorization": f"Bearer {TOKEN}"}
    )
    resp = conn.getresponse()
    resp.readline()
    resp.close()
    conn.close()
    assert done.wait(10)
    row = gate.row()
    assert row["requests"] == row["estimated"] == 1
    assert row["prompt_tokens"] > 20 and 1 <= row["completion_tokens"] < 50


def test_parallel_requests_cannot_pass_a_limit_and_no_count_is_lost(tmp_path):
    c = cl.Client("a", "0" * 64, daily_requests=30)
    free = cl.Client("b", "1" * 64)
    # An object each, as in several processes: only the lock on disk is shared.
    ledgers = [cl.ClientUsage(tmp_path / "u", now=Clock()) for _ in range(8)]
    let_in: list[bool] = []

    def work(u: cl.ClientUsage) -> None:
        for _ in range(10):
            let_in.append(u.admit(c)[1] is None)
            day, _no = u.admit(free)
            u.spent("b", day, {"prompt_tokens": 3, "completion_tokens": 1})
            u.refused("b", "model")

    threads = [threading.Thread(target=work, args=(u,)) for u in ledgers]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    rows = ledgers[0].day(NOON.date())
    assert let_in.count(True) == 30 == rows["a"]["requests"]
    assert rows["a"]["refused"] == {"limit": 50}
    assert rows["b"]["requests"] == 80 and rows["b"]["refused"] == {"model": 80}
    assert (rows["b"]["prompt_tokens"], rows["b"]["completion_tokens"]) == (240, 80)


def test_the_ledger_is_the_owner_s_alone_and_old_days_go(tmp_path):
    d = tmp_path / "u"
    d.mkdir()
    (d / "2020-01-01.json").write_text("{}")
    (d / "2026-12-24.json").write_text("{}")
    cl.ClientUsage(d, now=Clock()).refused("a", "door")
    assert sorted(p.name for p in d.glob("*.json")) == ["2026-12-24.json", "2026-12-25.json"]
    for name in ("2026-12-25.json", ".lock"):
        assert stat.S_IMODE((d / name).stat().st_mode) == 0o600


def test_a_ledger_that_cannot_be_used_closes_the_limited_clients(site, gate):
    write(site, tablet=entry(daily_requests=5), other=entry("other-token"))
    assert gate.chat()[0] == 200
    f = gate.usage.dir / "2026-12-25.json"
    f.write_text("{half")
    got = gate.chat()
    assert got[0] == 503 and "cannot be checked" in said(got)
    assert gate.chat(token="other-token")[0] == 200
    assert f.read_text() == "{half"  # what is there is not written over


@pytest.mark.parametrize("day", [date(2026, 3, 28), date(2026, 10, 24)])
def test_the_next_midnight_is_at_least_a_second_away(day):
    late = datetime.combine(day, datetime.max.time())
    assert cl.until_midnight(late) == 1
    assert 22 * 3600 < cl.until_midnight(datetime(day.year, day.month, day.day)) < 26 * 3600


# -- the file --------------------------------------------------------------------------------


def test_a_change_counts_at_the_next_request(site, gate, caplog):
    assert gate.chat()[0] == 401
    write(site, tablet=entry())
    assert gate.chat()[0] == 200
    write(site, tablet=entry(disabled=True))
    assert gate.chat()[0] == 401
    # A file that cannot be used lets no client in, and the owner is not locked out.
    (site / "clients.yaml").write_text("clients: {tablet: {wrong: 1}}\n")
    assert gate.chat()[0] == gate.chat()[0] == 401 and gate.chat("other", OWNER)[0] == 200
    told = [r for r in caplog.records if "no client token is accepted" in r.getMessage()]
    assert len(told) == 1
    write(site, tablet=entry())
    assert gate.chat()[0] == 200
    (site / "clients.yaml").unlink()
    assert gate.chat()[0] == 401


def test_a_later_directory_wins_key_by_key(tmp_path, monkeypatch):
    low, high = tmp_path / "low", tmp_path / "high"
    for d in (low, high):
        d.mkdir()
    monkeypatch.setenv("LLM_GATE_CONFIG_ROOT", f"{low}{os.pathsep}{high}")
    write(low, tablet=entry(daily_requests=5))
    (high / "clients.yaml").write_text("clients: {tablet: {disabled: true}}\n")
    (c,) = cl.load_clients()
    assert c.disabled and c.daily_requests == 5


@pytest.mark.parametrize(
    ("change", "word"),
    [
        ({"model": ["x"]}, "unknown key 'model'"),
        ({"cloud": True}, "unknown key 'cloud'"),
        ({"token_sha256": "my-secret-token"}, "64 hex digits"),
        ({"kind": "friend"}, "kind"),
        ({"doors": ["embeddings"]}, "no door 'embeddings'"),
        ({"doors": "chat"}, "doors must be a list"),
        ({"models": None}, "models must be a list"),
        ({"from": ["10.0.0.0/99"]}, "from"),
        ({"daily_requests": -1}, "daily_requests"),
        ({"daily_tokens": float("nan")}, "daily_tokens"),
        ({"expires": "soon"}, "expires"),
        ({"disabled": "yes"}, "disabled must be true or false"),
        ({"peers": "yes"}, "peers must be true or false"),
    ],
)
def test_a_wrong_entry_is_an_error_that_names_the_key(change, word):
    with pytest.raises(cl.ClientsError, match="clients.tablet") as e:
        cl.parse_clients({"clients": {"tablet": {**entry(), **change}}})
    assert word in str(e.value) and "secret" not in str(e.value)


def test_names_and_the_whole_file_are_checked(site):
    for name in ("Tablet", "a_b", "-a", "", "a" * 33, False, "a\n"):
        with pytest.raises(cl.ClientsError):
            cl.parse_clients({"clients": {name: entry()}})
    with pytest.raises(cl.ClientsError, match="unknown key 'client'"):
        cl.parse_clients({"client": {}})
    with pytest.raises(cl.ClientsError, match="the same token as clients.a"):
        cl.parse_clients({"clients": {"a": entry(), "b": entry()}})
    (site / "clients.yaml").write_text("clients:\n  a: {token_sha256: my-secret-token: x}\n")
    with pytest.raises(cl.ClientsError, match="line 2") as e:
        cl.load_clients()
    assert "secret" not in str(e.value)


def test_the_gateway_does_not_start_with_a_wrong_file(site, monkeypatch, caplog):
    monkeypatch.setenv("LLM_GATE_TOKEN", "x")
    (site / "clients.yaml").write_text("clients: {a: {token_sha256: my-secret-token}}\n")
    assert gate_main.main([]) == 2
    assert "64 hex digits" in caplog.text and "secret" not in caplog.text


# -- the commands ----------------------------------------------------------------------------


def run(*argv: str, now: Clock | None = None) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = clients_cli.main(list(argv), out=out, err=err, now=now or Clock())
    return code, out.getvalue(), err.getvalue()


def test_add_shows_the_token_once_and_keeps_only_its_hash(site, gate):
    code, out, err = run(
        *("add", "tablet", "--models", "gate-chat", "gate-code*", "--doors", "chat,rag"),
        *("--daily-requests", "3", "--from", "127.0.0.0/8", "--expires", "2027-01-31"),
    )
    token, told, *rest = out.splitlines()
    assert code == 0 and rest == [] and "Store this token now" in told and token not in err
    f = site / "clients.yaml"
    assert stat.S_IMODE(f.stat().st_mode) == 0o600
    assert token not in f.read_text() and cl.token_digest(token) in f.read_text()
    (c,) = cl.load_clients()
    assert (c.models, c.doors) == (("gate-chat", "gate-code*"), ("chat", "rag"))
    assert (c.daily_requests, c.allow, c.expires) == (3, ("127.0.0.0/8",), date(2027, 1, 31))
    assert gate.chat(token=token)[0] == 200
    for got in (run("list"), run("list", "--json"), run()):
        assert token not in got[1] and c.token_sha256 not in got[1] and "tablet" in got[1]
    code, out, err = run("add", "tablet")
    assert code == 2 and out == "" and "already" in err


def test_a_client_may_use_other_gateways_only_when_that_is_said(site):
    assert run("add", "tablet")[0] == run("add", "phone", "--peers")[0] == 0
    assert {c.name: c.peers for c in cl.load_clients()} == {"tablet": False, "phone": True}
    assert "phone   client (peers)" in run("list")[1]
    assert [c["peers"] for c in json.loads(run("list", "--json")[1])] == [False, True]
    code, _out, err = run("add", "node-b", "--kind", "peer", "--peers")
    assert code == 2 and "never sent on" in err and len(cl.load_clients()) == 2


def test_add_through_the_dispatcher(site, capsys):
    assert gate_main.main(["clients", "add", "no", "--kind", "peer"]) == 0
    got = capsys.readouterr()
    assert got.out.startswith("lgc_") and "may use no model yet" in got.err
    (c,) = cl.load_clients()  # YAML would read a bare `no` as false
    assert (c.name, c.kind, c.doors, c.models) == ("no", "peer", ("chat", "messages"), ())


@pytest.mark.parametrize(
    "argv",
    [
        ("Bad_Name",),
        ("a", "--doors", "embeddings"),
        ("a", "--from", "nowhere"),
        ("a", "--daily-requests", "-1"),
        ("a", "--expires", "2026-12-24"),
    ],
)
def test_add_writes_nothing_when_something_is_wrong(site, argv):
    code, out, err = run("add", *argv)
    assert code == 2 and out == "" and err.startswith("llm-gate clients: ")
    assert not (site / "clients.yaml").exists()


def test_revoke_keeps_the_record_and_remove_does_not(site, gate):
    token = run("add", "tablet", "--models", "*")[1].split()[0]
    run("add", "other")
    assert gate.chat(token=token)[0] == 200
    assert run("revoke", "tablet")[0] == 0
    got = gate.chat(token=token)
    assert got[0] == 401 and "disabled" in said(got)
    assert [c["state"] for c in json.loads(run("list", "--json")[1])] == ["disabled", "ok"]
    assert run("remove", "tablet")[0] == 0
    assert [c.name for c in cl.load_clients()] == ["other"]
    assert "wrong bearer token" in said(gate.chat(token=token))
    assert run("revoke", "tablet")[0] == run("remove", "tablet")[0] == 2
    assert "tablet" in run("usage", "tablet")[1]  # what it used is still known


def test_a_client_of_a_lower_directory_is_revoked_but_not_brought_back(tmp_path, monkeypatch):
    low, high = tmp_path / "low", tmp_path / "high"
    low.mkdir()
    monkeypatch.setenv("LLM_GATE_CONFIG_ROOT", f"{low}{os.pathsep}{high}")
    write(low, tablet=entry())
    before = (low / "clients.yaml").read_bytes()
    assert run("revoke", "tablet")[0] == 0 and cl.load_clients()[0].disabled
    code, _out, err = run("remove", "tablet")
    assert code == 2 and str(low) in err and cl.load_clients()[0].disabled
    assert (low / "clients.yaml").read_bytes() == before


def test_the_package_defaults_are_never_written(monkeypatch):
    monkeypatch.setenv("LLM_GATE_CONFIG_ROOT", str(PACKAGE_DEFAULTS))
    code, _out, err = run("add", "tablet")
    assert code == 2 and "no configuration directory" in err


def test_parallel_adds_lose_nobody(site):
    threads = [threading.Thread(target=run, args=("add", f"c{i}")) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert {c.name for c in cl.load_clients()} == {f"c{i}" for i in range(12)}


def test_usage_by_day_and_name(site):
    clock = Clock(NOON - timedelta(days=1))
    ledger = cl.ClientUsage(now=clock)
    c = cl.Client("tablet", "0" * 64)
    ledger.spent("tablet", ledger.admit(c)[0], {"prompt_tokens": 5, "completion_tokens": 2})
    clock.at = NOON
    ledger.spent("tablet", ledger.admit(c, 7)[0], {"prompt_tokens": 1}, estimated=True)
    ledger.refused("other", "model")
    rows = json.loads(run("usage", "--json")[1])
    assert [(r["day"], r["client"], r["requests"]) for r in rows] == [
        ("2026-12-25", "other", 0),
        ("2026-12-25", "tablet", 1),
        ("2026-12-24", "tablet", 1),
    ]
    assert rows[2]["prompt_tokens"] == 5 and rows[0]["refused"] == {"model": 1}
    assert len(json.loads(run("usage", "tablet", "--days", "1", "--json")[1])) == 1
    text = run("usage")[1]
    assert "model 1" in text and "1 answer(s) came without token counts" in text
    assert "7 more tokens are set aside" in text
    assert run("usage", "nobody")[0] == 2 and run("usage", "--days", "0")[0] == 2


# -- health and the log ----------------------------------------------------------------------


def health(tmp_path: Path) -> Any:
    h = Health(llm={}, rag={}, agent={}, mesh=Mesh({}), state=tmp_path, now=Clock(), environ={})
    return h.clients()


def test_health_counts_the_clients_and_looks_at_the_mode(site, tmp_path):
    assert (health(tmp_path).status, health(tmp_path).text) == (OFF, "none")
    write(
        site,
        a=entry("1"),
        b=entry("2", disabled=True),
        c=entry("3", expires=date(2026, 12, 24)),
    )
    got = health(tmp_path)
    assert (got.status, got.text) == (OK, "3 client(s), 1 disabled, 1 expired")
    (site / "clients.yaml").chmod(0o644)
    got = health(tmp_path)
    assert got.status == WARN and "mode 644 (chmod 600)" in got.text
    (site / "clients.yaml").write_text("clients: [")
    assert health(tmp_path).status == FAIL


def test_no_token_and_no_hash_in_the_log_or_in_an_answer(site, gate, caplog):
    caplog.set_level(logging.DEBUG)
    write(site, tablet=entry(models=["gate-c*"], daily_requests=6), other=entry("other-token"))
    answers = [
        gate.chat(),
        gate.chat("gate-code", stream=True),
        gate.message(),
        gate.message("big-1"),
        gate.chat("other"),
        gate.ask("/v1/rag/search", {"query": "x"}),
        gate.ask("/v1/models"),
        *(gate.chat() for _ in range(4)),
    ]
    write(site, tablet=entry(disabled=True), other=entry("other-token"))
    answers.append(gate.chat())
    assert {a[0] for a in answers} == {200, 401, 403, 429}
    seen = caplog.text + repr(answers) + repr(cl.load_clients())
    for secret in (TOKEN, "other-token", OWNER):
        assert secret not in seen and cl.token_digest(secret) not in seen
    assert "(tablet)" in caplog.text  # the log names the client
    assert not any("tablet" in repr(a) for a in answers)


# -- what cannot be got around ------------------------------------------------------------------


class Raw:
    """A model server that answers every request with the same bytes, then hangs up."""

    def __init__(self, body: bytes, ctype: str = "application/json") -> None:
        class H(BaseHTTPRequestHandler):
            def log_message(self, *_a: Any) -> None:
                return

            def do_POST(self) -> None:
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.send_header("Content-Type", ctype)
                self.end_headers()
                self.wfile.write(body)

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.srv.daemon_threads = True
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}"


@pytest.fixture
def raw() -> Iterator[Any]:
    made: list[Raw] = []

    def make(gate: Gate, body: bytes, ctype: str = "application/json") -> None:
        made.append(Raw(body, ctype))
        up = Upstream("secret-box", (made[-1].url,))
        gate.pt.models["gate-code"] = CodeModel("gate-code", (up,))

    yield make
    for r in made:
        r.srv.shutdown()
        r.srv.server_close()


@pytest.mark.parametrize("stream", ["x", 1, 0, [1], {}, ""])
def test_stream_is_true_or_false_for_everybody(site, gate, upstream, stream):
    write(site, tablet=entry(daily_tokens=1000))
    for token in (OWNER, SHARED, TOKEN):
        for model in ("gate-code", "gate-chat"):
            assert gate.chat(model, token, stream=stream)[0] == 400
        assert gate.message("claude-x", token, stream=stream)[0] == 400
    assert upstream.bodies == [] and "reserved" not in gate.row()
    # What the protocol allows goes on as it is.
    assert gate.chat("gate-code", OWNER, stream=None)[0] == 200
    assert upstream.bodies[-1]["stream"] is None


def test_a_streamed_request_answered_with_plain_json_is_counted(site, gate, raw):
    write(site, tablet=entry(daily_tokens=1000))
    said = {"choices": [], "usage": {"prompt_tokens": 70, "completion_tokens": 30}}
    raw(gate, json.dumps(said).encode())
    gate.chat("gate-code", stream=True)
    gate.message(stream=True)
    row = gate.row()
    assert (row["prompt_tokens"], row["completion_tokens"]) == (140, 60)
    assert "estimated" not in row and "reserved" not in row


@pytest.mark.parametrize("door", ["chat", "message"])
def test_a_stream_that_breaks_off_is_estimated(site, gate, raw, door):
    write(site, tablet=entry(daily_tokens=100_000))
    chunk = {"choices": [{"index": 0, "delta": {"content": "x" * 300}}]}
    raw(gate, b"data: " + json.dumps(chunk).encode() + b"\n\n", "text/event-stream")
    got = gate.chat("gate-code", stream=True) if door == "chat" else gate.message(stream=True)
    assert got[0] == 200 and b"the model server broke off" in got[2]
    row = gate.row()
    assert row["estimated"] == 1 and row["completion_tokens"] == 100 and row["prompt_tokens"] > 20


def test_models_without_numbers_are_limited_by_tokens_too(site, gate):
    write(site, tablet=entry(daily_tokens=100))
    body = {"messages": [{"role": "user", "content": "word " * 100}]}
    assert gate.chat("gate-chat", **body)[0] == 200
    assert gate.chat("gate-rag", **body)[0] == 429
    assert len(gate.local.calls) == 1


def test_the_prompt_counts_before_the_model_is_called(site, gate, upstream):
    """Requests at the same time: the second meets what the first is about to use."""
    write(site, tablet=entry(daily_tokens=100))
    upstream.delay = 0.3
    big = [{"role": "user", "content": "word " * 100}]
    codes: list[int] = []
    first = threading.Thread(
        target=lambda: codes.append(gate.chat("gate-code", stream=True, messages=big)[0])
    )
    first.start()
    until = time.monotonic() + 5
    while not upstream.bodies and time.monotonic() < until:
        time.sleep(0.01)
    assert gate.row()["reserved"] > 100 and "prompt_tokens" not in gate.row()
    assert gate.chat("gate-code")[0] == 429
    first.join()
    assert codes == [200] and len(upstream.bodies) == 1
    row = gate.row()  # the real number is in its place
    assert (row["prompt_tokens"], row["completion_tokens"]) == (50, 3) and "reserved" not in row


def test_an_answer_that_is_no_json_is_still_counted(site, gate, raw):
    write(site, tablet=entry(daily_tokens=1000))
    raw(gate, b"x" * 300)
    assert gate.message()[0] == 502
    assert gate.row()["completion_tokens"] == 100 and "reserved" not in gate.row()


def test_what_was_set_aside_comes_back_when_there_is_no_answer(site, gate, upstream):
    write(site, tablet=entry(daily_tokens=1000))
    upstream.mode = "400"
    assert gate.chat("gate-code")[0] == 400
    assert gate.message(messages=[{"role": "user", "content": 5}])[0] == 400
    gate.pt.models["gate-code"] = CodeModel("gate-code", (Upstream("box", (free_url(),)),))
    assert gate.chat("gate-code")[0] == gate.message()[0] == 503
    row = gate.row()
    assert row["requests"] == 4 and not {"reserved", "prompt_tokens", "estimated"} & set(row)


def test_add_says_that_some_tokens_are_estimates(site):
    assert "estimates" in run("add", "a", "--daily-tokens", "5")[2]
    assert "estimates" not in run("add", "b", "--daily-tokens", "5", "--daily-requests", "5")[2]


# -- marks of private conversations


class Paid:
    """The cloud, as far as this test goes: it notes that it was asked."""

    def __init__(self) -> None:
        self.asked = 0

    def open(self, *_a: Any, **_kw: Any) -> Any:
        self.asked += 1
        raise CloudRefused("fake")


ALLOW = {"X-LLM-Gate-Cloud": "allow"}


def turns(first: str) -> list[dict[str, str]]:
    return [
        {"role": "user", "content": first},
        {"role": "assistant", "content": "Well."},
        {"role": "user", "content": "go on"},
    ]


@pytest.fixture
def paid(gate: Gate) -> Paid:
    cloud = Paid()
    gate.pt.cloud = cloud  # type: ignore[assignment]
    down = CodeModel("gate-code", (Upstream("box", (free_url(),)),), cloud_fallback=True)
    gate.pt.models["gate-code"] = down
    return cloud


@pytest.mark.parametrize("token", [TOKEN, SHARED])
@pytest.mark.parametrize("path", ["/v1/chat/completions", "/v1/messages"])
def test_nobody_else_can_vouch_for_a_conversation_of_the_owner(site, gate, paid, token, path):
    write(site, tablet=entry())
    body = {"model": "gate-code", "max_tokens": 5, "messages": turns("the plan")}
    # After a restart the gate does not know this conversation: it stays here.
    assert gate.ask(path, body, OWNER, **ALLOW)[0] == 503 and paid.asked == 0
    gate.pt._private_seen = type(gate.pt._private_seen)()
    plant = {**body, "messages": turns("the plan")[:1]}
    gate.ask(path, plant, token, **ALLOW)
    asked = paid.asked
    gate.ask(path, body, OWNER, **ALLOW)
    assert paid.asked == asked
    # One that the owner began here is known, as before.
    fresh = {**body, "messages": turns("a new plan")[:1]}
    gate.ask(path, fresh, OWNER, **ALLOW)
    gate.ask(path, {**body, "messages": turns("a new plan")}, OWNER, **ALLOW)
    assert paid.asked == asked + 2


def test_a_flood_of_first_messages_leaves_the_marks_of_others():
    pt = Passthrough({"m": CodeModel("m", (), rag_private=True)}, context=lambda _q, p: ("P", 1, p))

    def private(text: str, *, later: bool = False, rag: bool = False, **who: Any) -> bool:
        body = {"messages": turns(text) if later else turns(text)[:1]}
        return pt.prepare(body, pt.models["m"], rag=rag, query_of=str, **who)[2]

    owner: dict[str, Any] = {"trusted": True}
    a, b = ({"trusted": False, "guest": g} for g in "ab")
    shared: dict[str, Any] = {"trusted": False}
    assert private("secret", rag=True, **owner) and not private("clean", **owner)
    for i in range(4200):
        private(f"q{i}", **a)
    assert not private("clean", later=True, **owner)  # still remembered, so still clean
    assert private("secret", later=True, **owner)
    # What the owner made private is private for whoever goes on with it, and stays so.
    for who in (a, b, shared):
        assert private("secret", **who) and private("secret", later=True, **who)
    assert private("secret", later=True, **owner)
    assert len(pt._private_seen._d) == 2


# -- the log


def test_a_client_cannot_write_into_the_log(site, gate, caplog):
    caplog.set_level(logging.DEBUG)
    write(site, tablet=entry(doors=list(cl.DOORS)))
    pasted = "lgc_" + "Ab3" * 14
    bad = f"claude-{pasted}\n2026 INFO forged \x1b[2J" + "z" * 5000
    gate.message(bad)
    gate.mcp(bad)
    gate.mcp("tools/call", name=bad, arguments={})
    gate.ask("/mcp", {"jsonrpc": "2.0", "id": 1, "method": [bad]})
    gate.chat("gate-code", messages=[{"role": bad, "content": "x"}])
    gate.chat("gate-chat", messages=[{"role": bad, "content": "x"}])
    gate.chat(bad)
    gate.message(messages=[{"role": bad, "content": "x"}])
    with socket.create_connection(gate.srv.server_address, timeout=5) as s:
        s.sendall(f"GET /v1/{pasted}/\x1b[2J HTTP/1.0\r\nx-api-key: {TOKEN}\r\n\r\n".encode())
        assert s.recv(100).startswith(b"HTTP/1.1 404")
    gate.ask(f"/v1/{pasted}", token="wrong")
    lines = [r.getMessage() for r in caplog.records]
    assert any("claude-lgc_…" in x for x in lines) and any("mcp ? in" in x for x in lines)
    for x in lines:
        assert x.isprintable() and len(x) < 700 and pasted not in x, x


def test_shown_is_one_short_printable_line():
    assert shown("zażółć gate-code") == "zażółć gate-code"
    assert shown("a\nb\r\x1b\u2028\u202e") == "a?b????"
    assert len(shown("x" * 10**6)) == 80 and shown(None) == "None"
    assert shown("a lgc_abc-_9 b") == "a lgc_… b"


# -- the owner's ear


@pytest.fixture
def ear(site: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """What was put on the spool."""
    quiet = "quiet_hours: {start: '00:00', end: '00:00'}\n"
    (site / "notify.yaml").write_text("enabled: true\n" + quiet)
    monkeypatch.setenv("LLM_GATE_RUNTIME_DIR", str(tmp_path / "run"))
    (tmp_path / "run").mkdir()

    def spoken() -> list[dict[str, Any]]:
        files = sorted((tmp_path / "run" / "announce").glob("*.json"))
        return [json.loads(f.read_text()) for f in files]

    return spoken


def test_a_notice_of_a_client_says_whose_it_is_and_is_never_urgent(site, gate, ear, tmp_path):
    write(site, tablet=entry(doors=["notify", "mcp"]))
    assert gate.ask("/v1/notify", {"text": "Done", "priority": "high"})[2]["status"] == "queued"
    (tmp_path / "run" / "language").write_text("en")
    args = {"text": "Broken", "kind": "failed"}
    gate.mcp("tools/call", name="notify_owner", arguments=args)
    assert {(s["text"], s["priority"], s["source"]) for s in ear()} == {
        ("Klient tablet: Done", "normal", "client:tablet"),
        ("Client tablet: Broken", "normal", "client:tablet"),
    }
    owner_notify.set_quiet(True)
    got = gate.ask("/v1/notify", {"text": "At night", "priority": "high"})
    assert got[2] == {"status": "held"} and len(ear()) == 2


def test_the_notices_of_a_client_have_a_number_of_their_own(site, gate, ear):
    write(
        site,
        tablet=entry(doors=["notify", "ask"], notices_per_hour=3),
        other=entry("other-token", doors=["notify"]),
    )
    got = [gate.ask("/v1/notify", {"text": f"n{i}"})[2] for i in range(250)]
    assert [g["status"] for g in got].count("queued") == 3 and got[-1]["reason"] == "rate"
    assert gate.ask("/v1/ask", {"text": "Now?"})[0] == 429
    assert gate.ask("/v1/notify", {"text": "hi"}, "other-token")[2]["status"] == "queued"
    # The owner's twelve are all there, and end as before.
    mine = [gate.ask("/v1/notify", {"text": f"m{i}"}, OWNER)[2]["status"] for i in range(13)]
    assert mine == ["queued"] * 12 + ["dropped"]


def test_notices_at_the_same_time_cannot_pass_the_number_together(site, gate, ear):
    write(site, tablet=entry(doors=["notify"]))
    threads = [
        threading.Thread(target=gate.ask, args=("/v1/notify", {"text": f"n{i}"})) for i in range(12)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(ear()) == cl.NOTICES_PER_HOUR


def test_a_question_of_a_client_waits_behind_the_owner_s(site, gate, ear):
    write(site, tablet=entry(doors=["ask"]))
    q = gate.ask("/v1/ask", {"text": "Buy it?", "timeout_s": 86400})[2]
    assert q["expires"] - q["asked"] <= 300
    (said,) = ear()
    assert said["text"].startswith("Pytanie od klienta tablet. Buy it?")
    assert said["priority"] == "normal"
    again = gate.ask("/v1/ask", {"text": "And this?"})
    assert again[0] == 429 and "open already" in str(again[2])
    assert owner_notify.pending_question()["id"] == q["id"]
    mine = gate.ask("/v1/ask", {"text": "Deploy?", "timeout_s": 600}, OWNER)[2]
    assert mine["expires"] - mine["asked"] == 600
    assert owner_notify.pending_question()["id"] == mine["id"]
    assert owner_notify.answer(q["id"], "no", via="cli")["ok"]
    assert gate.ask("/v1/ask", {"text": "And this?"})[0] == 200


def test_a_question_of_a_client_does_not_break_the_quiet(site, gate, ear):
    write(site, tablet=entry(doors=["ask"]))
    owner_notify.set_quiet(True)
    q = gate.ask("/v1/ask", {"text": "Buy it?"})[2]
    # Nobody hears it, so it is over at once: no answer, and it blocks no other question.
    assert (q["status"], q["reason"], q["answer"]) == ("dropped", "quiet", None) and ear() == []
    assert gate.ask("/v1/ask", {"text": "And that?"})[0] == 200
    owner_notify.set_quiet(False)
    assert owner_notify.release_held() == 0  # over by the morning


def test_the_morning_summary_reads_the_owner_s_own_last(site, gate, ear):
    write(site, tablet=entry(doors=["notify"]))
    owner_notify.set_quiet(True)
    gate.ask("/v1/notify", {"text": "mine", "priority": "low"}, OWNER)
    for i in range(3):
        gate.ask("/v1/notify", {"text": f"theirs {i}"})
    owner_notify.set_quiet(False)
    assert owner_notify.release_held() == 4
    assert ear()[-1]["text"].endswith("mine")


# -- bodies and files that are nested too deep, and the rest


def test_an_answer_that_cannot_be_read_is_delivered_as_it_is(site, gate, raw):
    write(site, tablet=entry(daily_tokens=100_000))
    deep = b'{"usage": {}, "tool_calls": ' + b"[" * 200_000 + b"]" * 200_000 + b"}"
    raw(gate, deep)
    for token in (OWNER, SHARED, TOKEN):
        assert gate.ask_raw("gate-code", token) == deep
    assert gate.row()["estimated"] == 1 and gate.row()["completion_tokens"] == -(-len(deep) // 3)


@pytest.mark.parametrize(
    "text",
    [
        "clients: {a: {expires: !!timestamp x}}\n",
        "clients: " + "[" * 5000 + "]" * 5000 + "\n",
        "clients: {a: {expires: 2026-02-31}}\n",
        "clients: {a: {daily_tokens: !!int lgc_secret}}\n",
    ],
    ids=["timestamp", "deep", "no-such-day", "int"],
)
def test_a_file_that_breaks_the_reader_lets_no_client_in(site, gate, monkeypatch, caplog, text):
    (site / "clients.yaml").write_text(text)
    with pytest.raises(cl.ClientsError) as e:
        cl.load_clients()
    assert "secret" not in str(e.value)
    assert gate.chat()[0] == gate.chat()[0] == 401 and gate.chat("other", OWNER)[0] == 200
    told = [r for r in caplog.records if "no client token is accepted" in r.getMessage()]
    assert len(told) == 1
    monkeypatch.setenv("LLM_GATE_TOKEN", "x")
    assert gate_main.main([]) == 2
    assert run("list")[0] == 2


def test_an_error_about_the_file_never_quotes_what_may_be_a_token():
    pasted = "lgc_" + "x" * 43
    for data in (
        {"clients": {pasted: entry()}},
        {"clients": {"y" * 40: entry()}},
        {pasted: {}},
        *(
            {"clients": {"a": {**entry(), **change}}}
            for change in (
                {pasted: 1},
                {"doors": [pasted]},
                {"from": [pasted]},
                {"daily_requests": pasted},
                {"daily_tokens": pasted},
                {"notices_per_hour": pasted},
            )
        ),
    ):
        with pytest.raises(cl.ClientsError) as e:
            cl.parse_clients(data)
        assert "xxx" not in str(e.value) and "yyy" not in str(e.value)
    assert "xxx" not in run("revoke", pasted)[2] + run("usage", pasted)[2]
    with pytest.raises(cl.ClientsError, match="at most 60"):
        cl.parse_clients({"clients": {"a": entry(notices_per_hour=61)}})


def test_a_client_does_not_learn_which_server_answers(site, gate, raw):
    write(site, tablet=entry())
    for got in (gate.chat("gate-code"), gate.message(), gate.message(stream=True)):
        assert got[0] == 200 and "X-LLM-Gate-Upstream" not in got[1]
    assert "x_engine" not in gate.chat("gate-chat")[2]
    assert gate.chat("gate-code", SHARED)[1]["X-LLM-Gate-Upstream"] == "box"
    gone = CodeModel("gate-code", (Upstream("secret-box", (free_url(),)),))
    gate.pt.models["gate-code"] = gone
    for got in (gate.chat("gate-code"), gate.message()):
        assert got[0] == 503 and said(got) == "no model server answered"
    assert "secret-box@127.0.0.1" in said(gate.chat("gate-code", SHARED))


def test_a_mapping_with_passages_serves_a_client_without_them(site, gate):
    models = (("claude-*", "gate-code+rag"),)
    handler = make_handler(
        gate.gw, OWNER, anthropic_cfg=AnthropicConfig(models), clients=cl.Clients(gate.usage)
    )
    gate.srv.RequestHandlerClass = handler
    write(site, tablet=entry(models=["gate-code"]))
    got = gate.message()
    assert got[0] == 200 and got[1]["X-LLM-Gate-Passages"] == "0" and gate.context == []
    write(site, tablet=entry(models=["gate-code"], doors=["messages", "rag"]))
    assert gate.message()[1]["X-LLM-Gate-Passages"] == "1"
    write(site, tablet=entry(models=["other"]))
    assert gate.message()[0] == 403


def test_a_route_without_a_door_is_closed(site, gate):
    write(site, tablet=entry(doors=list(cl.DOORS)))
    (c,) = cl.load_clients()
    no = cl.Clients(gate.usage).check(c, "127.0.0.1", cl.door_of("/v1/new"))
    assert no is not None and no.status == 404
    assert gate.ask("/v1/new")[0] == gate.ask("/v1/new", {})[0] == 404
    assert gate.row() == {"refused": {"door": 2}}
    assert gate.ask("/v1/models")[0] == 200


def test_usage_looks_back_as_far_as_the_ledger_is_kept(site):
    code, _out, err = run("usage", "--days", "9999999")
    assert code == 2 and "at most 400" in err
    assert run("usage", "--days", "400")[0] == 0


@pytest.mark.parametrize("own", [OWNER, SHARED])
def test_a_client_cannot_have_a_token_of_the_gateway(site, gate, monkeypatch, caplog, own):
    write(site, laptop=entry(own), tablet=entry())
    assert gate.chat()[0] == 401 and gate.chat("other", own)[0] == 200
    assert "clients.laptop has the same token as the gateway" in caplog.text
    monkeypatch.setenv("LLM_GATE_TOKEN", OWNER)
    monkeypatch.setenv("LLM_GATE_TOKEN_SHAREABLE", SHARED)
    caplog.clear()
    assert gate_main.main([]) == 2
    assert "clients.laptop" in caplog.text and cl.token_digest(own) not in caplog.text


def test_the_port_without_tokens_is_named_where_clients_are(site, tmp_path):
    assert "Ollama" not in run("add", "a")[2] + run("list")[2]
    (site / "llm.yaml").write_text("gateway: {ollama: {enabled: true}}\n")
    assert "WARN: the Ollama port is on" in run("add", "b")[2]
    assert "WARN: the Ollama port is on" in run("list")[2]
    llm = {"gateway": {"ollama": {"enabled": True}}}

    def look() -> Any:
        h = Health(llm=llm, rag={}, agent={}, mesh=Mesh({}), state=tmp_path, now=Clock())
        return h.clients()

    assert look().status == WARN and "Ollama port" in look().text
    (site / "clients.yaml").unlink()
    assert look().status == OFF

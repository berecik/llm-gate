# SPDX-License-Identifier: AGPL-3.0-or-later
"""A coding model tuned on private material (``private_weights``): nothing it took
part in reaches Claude, whatever else says it may. And the usage file, which holds
numbers only. Fakes only."""

from __future__ import annotations

import json
import socket
import threading
import time
import urllib.request
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from agent_fake import FakeModel, text, tools
from test_cascade import CHECK, FIX, FakeSup, _env, cascade, make_repo, settings_for
from test_cloud_fallback import (
    ALLOW,
    DOORS,
    SAID,
    ask,
    dead_url,
    events,
    later,
    prepared,
    rows,
    site,
)
from test_ladder import ladder, split, sup, task

from llm_gate.agent import trace
from llm_gate.agent.cascade import CascadeConfig, LocalWorker
from llm_gate.agent.supervisor import Verdict
from llm_gate.gateway import local_tools, usage_log
from llm_gate.gateway.passthrough import (
    CodeModel,
    Passthrough,
    Upstream,
    code_models_from_config,
)
from llm_gate.gateway.server import GatewayServer, make_ollama_handler

__all__ = ["_env", "site"]  # fixtures
TUNED = {"private_weights": True}


# -- the gate -----------------------------------------------------------------------------------


@pytest.mark.parametrize(("door", "stream"), DOORS)
def test_it_wins_over_the_allow_header_and_in_later_turns(
    site: Any, door: str, stream: bool
) -> None:
    s = site(model=TUNED)
    for body in (ask(door=door, stream=stream), later(door=door, stream=stream)):
        assert s.post(body, ALLOW, door=door)[0] == 503
    assert s.claude.calls == [] and rows(s.budget) == []


def test_it_wins_over_shareable_passages_and_what_was_decided_before(site: Any) -> None:
    s = site(model={"rag": "first"}, context=lambda q, p: ("\n\nPASSAGE", 1, False))
    assert s.post(ask(), ALLOW)[0] == 200  # known as not private, its passage is cached
    s.pt.models["gate-code"] = CodeModel(
        "gate-code",
        s.pt.models["gate-code"].upstreams,
        rag="first",
        cloud_fallback=True,
        private_weights=True,
    )
    for body in (ask(), later()):
        assert s.post(body, ALLOW)[0] == 503
    assert len(s.claude.calls) == 1


def test_the_conversation_stays_private_with_every_other_model(site: Any) -> None:
    s = site(model=TUNED)
    s.pt.models["stock"] = CodeModel(
        "stock", s.pt.models["gate-code"].upstreams, cloud_fallback=True
    )
    assert s.post(ask("one"), ALLOW)[0] == 503
    assert s.post(later("one", model="stock"), ALLOW)[0] == 503
    assert s.post(later("one", model="gate-claude"), ALLOW)[0] == 503
    # Under way and not remembered: a tuned model may have had a part in it.
    assert s.post(later("two", model="stock"), ALLOW)[0] == 503
    assert s.claude.calls == []
    assert s.post(ask("three", model="stock"), ALLOW)[0] == 200  # a new one with another model


def test_unknown_conversations_are_private_for_every_caller() -> None:
    def gate(**kw: Any) -> Passthrough:
        return Passthrough({"gate-code": CodeModel("gate-code", ()), "t": CodeModel("t", (), **kw)})

    nobody = {"model": "gate-code", "messages": [{"role": "system", "content": "s"}]}
    for body in (later("x"), nobody):
        assert not prepared(gate(), body, rag=False, trusted=False)
        assert prepared(gate(**TUNED), body, rag=False, trusted=False)


def test_the_setting_and_the_other_names_of_the_same_server() -> None:
    class Mesh:
        def resource(self, _category: str, name: str) -> Any:
            port = {"box": 1, "laptop": 2}[name]
            return SimpleNamespace(kind="openai", url=f"http://127.0.0.1:{port}", attrs={})

    def marked(value: Any) -> list[str]:
        spec: dict[str, Any] = {
            "tuned": {"upstreams": ["box"], "private_weights": value},
            "fallback": {"upstreams": ["laptop", "box"]},
            "stock": {"upstreams": ["laptop"]},
        }
        found = code_models_from_config(spec, Mesh())
        return [n for n, m in found.items() if m.private_weights]

    assert marked(None) == marked(False) == []
    # A typo is no way to the cloud.
    assert marked(True) == marked("yes") == marked("false") == ["tuned", "fallback"]


# One conversation, whatever door and model it goes on with. ``SAID`` is a sentence of the
# tuned model.


class Router:
    """The conversation models: Claude first, then a local backend."""

    def __init__(self, local: str = "house", url: str = "") -> None:
        self.asked: list[Any] = []
        self.local, self.said, self.url = local, "A local word.", url
        self.down = False  # Claude is

    def is_cloud(self, name: str) -> bool:
        return name == "claude"

    def route(self, _task: Any, local_only: bool = False) -> Iterator[tuple[str, Any]]:
        def claude(user: str, **kw: Any) -> str:
            self.asked.append((user, kw))
            return "" if self.down else "A word from Claude."

        def stream(user: str, **kw: Any) -> Iterator[str]:
            yield from (claude(user, **kw), "")

        if not local_only:
            yield "claude", SimpleNamespace(chat=claude, stream_text=stream)
        yield self.local, SimpleNamespace(chat=lambda *_a, **_kw: self.said, url=self.url)


CHAT_DOORS = [(d, s) for d in ("openai", "ollama") for s in (False, True)]


def chat(s: Any, turns: list[Any], *, door: str = "openai", stream: bool = False) -> str:
    """Ask the conversation model; its words."""
    body = {"model": "gate-chat", "messages": turns, "stream": stream}
    if door == "openai":
        status, _, raw = s.post(body)
        assert status == 200
    else:
        srv = GatewayServer(("127.0.0.1", 0), make_ollama_handler(s.gw))
        threading.Thread(target=srv.serve_forever, args=(0.01,), daemon=True).start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}/api/chat"
            with urllib.request.urlopen(url, json.dumps(body).encode(), timeout=10) as r:
                raw = r.read()
        finally:
            srv.shutdown()
            srv.server_close()
    out = ""
    for line in raw.decode().splitlines():
        line = line.removeprefix("data: ").strip()
        if line and line != "[DONE]":
            d = json.loads(line)
            c = (d.get("choices") or [{}])[0]
            out += (c.get("message") or c.get("delta") or d.get("message") or {}).get("content", "")
    return out


def turns(*said: str) -> list[dict[str, str]]:
    return [
        {"role": "assistant" if i % 2 else "user", "content": text} for i, text in enumerate(said)
    ]


@pytest.mark.parametrize(("door", "stream"), DOORS)
@pytest.mark.parametrize("cloud", [True, False])
def test_its_answer_stays_local_when_a_conversation_model_goes_on(
    site: Any, door: str, stream: bool, cloud: bool
) -> None:
    with FakeModel([text(SAID, json_body=not stream)]) as fake:
        s = site(model=TUNED, url=fake.url)
        if not cloud:  # the coding models have no cloud: it is remembered all the same
            s.pt.cloud = None
        s.gw.router = r = Router()
        assert s.post(ask("hello", door=door, stream=stream), door=door)[0] == 200
    for to, streamed in CHAT_DOORS:
        kw: dict[str, Any] = {"door": to, "stream": streamed}
        assert chat(s, turns("hello", SAID, "go on"), **kw) == r.said
        # In a new conversation, told by the person; and an answer it never saw.
        assert chat(s, turns(f"It said:\n{SAID} And now?"), **kw) == r.said
        assert chat(s, turns("hello", "Something else.", "go on"), **kw) == r.said
    assert r.asked == []


@pytest.mark.parametrize(("door", "stream"), CHAT_DOORS)
def test_a_clean_conversation_still_reaches_claude(site: Any, door: str, stream: bool) -> None:
    s = site(model=TUNED)
    s.gw.router = r = Router()
    s.gw.work.weights.add("Yes.")
    kw: dict[str, Any] = {"door": door, "stream": stream}
    first = chat(s, turns("yes"), **kw)  # a person's "yes" is no quotation
    assert first == "A word from Claude."
    second = chat(s, turns("yes", first, "go on"), **kw)
    chat(s, turns("yes", first, "go on", second, "more"), **kw)
    assert len(r.asked) == 3
    # The same history, one answer from elsewhere.
    assert chat(s, turns("yes", first, "go on", "Other.", "more"), **kw) == r.said


def test_a_conversation_backend_on_its_server_is_the_same_model(site: Any) -> None:
    for name, at in (("coder", ""), ("other", "same")):
        s = site(model=TUNED)
        url = s.pt.models["gate-code"].upstreams[0].urls[0] if at else ""
        s.gw.router = r = Router(name, url.replace("127.0.0.1", "LOCALHOST"))
        r.down, r.said = True, SAID
        assert chat(s, turns("hello")) == SAID
        r.down = False
        r.asked.clear()
        assert chat(s, turns("hello", SAID, "go on")) == SAID
        assert chat(s, turns(f"{SAID} Is it so?")) == SAID
        assert r.asked == []


def stock(s: Any) -> None:
    ups = s.pt.models["gate-code"].upstreams
    s.pt.models["stock"] = CodeModel("stock", ups, cloud_fallback=True)


@pytest.mark.parametrize(("door", "stream"), DOORS)
def test_a_clean_conversation_with_another_model_goes_on(
    site: Any, door: str, stream: bool
) -> None:
    """With tool calls, and the answer as each door gives it to its client."""
    call = ("read_file", {"path": "a.py", "deep": {"b": 1, "a": "x  y"}})
    s = site(events("Reading it.", call), events("Done."), model=TUNED)
    stock(s)

    def post(**kw: Any) -> int:
        body = ask("Fix it", door=door, stream=stream, **kw) | {"model": "stock"}
        return int(s.post(body, ALLOW, door=door)[0])

    def history(said: str) -> list[Any]:
        first = {"role": "user", "content": "Fix it"}
        path = {"deep": {"a": "x  y", "b": 1}, "path": "a.py"}  # in another order
        if door == "openai":
            fn = {"name": "read_file", "arguments": json.dumps(path, indent=1)}
            return [
                first,
                {"role": "assistant", "content": said, "tool_calls": [{"id": "1", "function": fn}]},
                {"role": "tool", "tool_call_id": "1", "content": "x = 1"},
            ]
        use = {"type": "tool_use", "id": "1", "name": "read_file", "input": path}
        back = {"type": "tool_result", "tool_use_id": "1", "content": "x = 1"}
        return [
            first,
            {"role": "assistant", "content": [{"type": "text", "text": said}, use]},
            {"role": "user", "content": [back]},
        ]

    assert post() == 200
    assert post(messages=history("Reading it. ")) == 200
    assert post(messages=history("Reading that.")) == 503
    assert len(s.claude.calls) == 2


def test_a_restart_and_a_repeated_first_message_do_not_clear_it(site: Any) -> None:
    s = site(model=TUNED)
    stock(s)
    # The gate has just restarted; somebody begins another session with the same words.
    assert s.post(ask("continue", model="stock"), ALLOW)[0] == 200
    assert s.post(later("continue", model="stock"), ALLOW)[0] == 503
    assert len(s.claude.calls) == 1


def test_a_new_session_with_the_same_first_words_is_another_one(site: Any) -> None:
    with FakeModel([text(SAID, json_body=True)]) as fake:
        s = site(events("Looking."), model=TUNED, url=fake.url)
        assert s.post(ask("continue"), ALLOW)[0] == 200
    stock(s)
    assert s.post(ask("continue", model="stock"), ALLOW)[0] == 200
    assert s.post(later("continue", model="stock"), ALLOW)[0] == 200
    old = later("continue", model="stock")
    old["messages"][1]["content"] = SAID
    assert s.post(old, ALLOW)[0] == 503


def test_the_same_answer_in_a_private_and_a_clean_session_is_private(site: Any) -> None:
    s = site(events("Looking."), model=TUNED)
    stock(s)
    assert s.post(ask("continue", model="stock"), ALLOW)[0] == 200
    s.pt.work.saw(turns("continue"), {"content": "Looking."}, True)
    s.pt.work.saw(turns("continue"), {"content": "Looking."}, False)
    assert s.post(later("continue", model="stock"), ALLOW)[0] == 503


def test_one_server_however_it_is_written(monkeypatch: pytest.MonkeyPatch) -> None:
    names = {"gpu-box": ["192.0.2.7"], "gpu-box.lan": ["192.0.2.7", "2001:db8::7"]}
    names |= {"laptop": ["192.0.2.8"], "me": ["192.0.2.1"]}
    real = socket.getaddrinfo

    def lookup(host: str, *a: Any, **kw: Any) -> Any:
        if host in names:
            return [(0, 0, 0, "", (ip, 0)) for ip in names[host]]
        if any(c.isalpha() for c in host) and ":" not in host:
            raise socket.gaierror("no such name")
        return real(host, *a, **kw)

    from llm_gate.gateway import passthrough

    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    monkeypatch.setattr(
        passthrough, "own_address", lambda a: a in ("127.0.0.1", "::1", "0.0.0.0", "192.0.2.1")
    )

    def same(a: str, b: str, *nodes: str) -> bool:
        x, y = nodes or ("", "")
        one, two = Upstream("a", (dead_url(), a), node=x), Upstream("b", (b,), node=y)
        assert passthrough.same_server(one, two) == passthrough.same_server(two, one)
        return passthrough.same_server(one, two)

    here = "http://127.0.0.1:12000"
    for other in (
        "http://localhost:12000",
        "HTTP://LocalHost:12000/",
        "http://[::1]:12000",
        "http://[::ffff:127.0.0.1]:12000",
        "http://0.0.0.0:12000",
        "http://me:12000",
        "http://127.0.0.1:12000/v1/..",
        "http://nobody-knows:12000",  # cannot be told
        "http://127.0.0.1:port",
    ):
        assert same(here, other), other
    assert same("http://gpu-box", "http://GPU-BOX.lan.:80/") and same("https://me", "http://me:443")
    assert same("http://gpu-box:1", "http://198.51.100.7:1", "gpu", "gpu")  # one mesh node
    assert not same(here, "http://127.0.0.1:12001")
    assert not same(here, "http://gpu-box:12000")
    assert not same("http://gpu-box:1", "http://laptop:1", "gpu", "laptop")


def test_the_gate_tells_its_clients(site: Any) -> None:
    with FakeModel([text("hello", json_body=True)] * 2) as fake:
        s = site(model=TUNED, url=fake.url)
        listed = {m["id"]: m.get("private_weights") for m in s.gw.models()["data"]}
        assert listed["gate-code"] is True and listed["gate-chat"] is None
        for door in ("openai", "anthropic"):
            status, headers, _ = s.post(ask(door=door), door=door)
            assert status == 200 and headers["x-llm-gate-private-weights"] == "true"


# -- the cascade, the ladder, the worker tools ---------------------------------------------------


@pytest.mark.parametrize("listed", [True, False])
def test_claude_never_sees_its_work_in_a_shareable_project(tmp_path: Path, listed: bool) -> None:
    repo = make_repo(tmp_path / "proj")
    fix, top = FakeSup([Verdict("approve")] * 3), FakeSup([Verdict("approve")] * 3)
    with FakeModel([text("no idea")] * 9) as fake:
        fake.private_weights = {"gate-code"}  # only the deep model
        fake.served = ["gate-code", "gate-code-fast"] if listed else None
        res = (
            cascade(
                fake,
                repo,
                tmp_path,
                sups={"2": [fix], "3": [top]},
                privacy_projects={str(repo): "shareable"},
                privacy_allow_cloud=["shareable"],
                escalate_after=1,
            )
            .run("fix add")
            .data
        )
    assert fix.calls == top.calls == [] and res["supervisor_calls"] == 0
    cut = res["chain_end"]["cut"]
    assert cut["kind"] == "privacy" and "private_weights" in cut["why"]
    assert res["privacy"]["private_weights"] and not res["privacy"]["cloud_allowed"]


def test_a_wanted_review_ends_unreviewed(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")
    top = FakeSup([Verdict("approve")] * 3)
    with FakeModel([tools(FIX), text("Fixed.")]) as fake:
        fake.private_weights = {"gate-code-fast"}
        c = cascade(fake, repo, tmp_path, sups={"3": [top]}, review_lines=1)
        res = c.run("fix add").data
    assert res["status"] == "unreviewed" and top.calls == []


@pytest.mark.parametrize("listed", [True, False])
def test_a_ladder_passes_it_on(tmp_path: Path, listed: bool) -> None:
    repo = make_repo(tmp_path / "proj")
    with FakeModel([tools(FIX), text("Fixed.")] + [text("no")] * 9) as fake:
        fake.private_weights = {"gate-code-fast"}
        fake.served = ["gate-code-fast"] if listed else None
        lad = ladder(
            fake,
            repo,
            tmp_path,
            top=[split(task("a"), task("b", depends_on=["a"], risk="high"))] * 5,
            fix=[Verdict("approve")] * 5,
            cascade={"privacy_projects": {str(repo): "shareable"}},
        )
        res = lad.run("job").data
    # The split comes before any work: known from the list, it is not asked either.
    assert [c.mode for c in sup(lad, "3").calls] == ([] if listed else ["split"])
    assert sup(lad, "2").calls == []
    assert res["privacy"]["private_weights"] and not res["privacy"]["cloud_allowed"]
    routes = [
        h["route"]
        for p in trace.traces()
        for h in trace.read(p)
        if h["type"] == "hop" and h["role"] != "split"
    ]
    assert set(routes) <= {"local"}


def test_the_worker_tools_do_not_answer_a_cloud_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = make_repo(tmp_path / "allowed" / "app")
    cfg = CascadeConfig(mcp_roots=[str(tmp_path)], checks_baseline=False, deep_model="")

    def call(tool: str, **args: Any) -> str:
        with FakeModel([tools(FIX), text("the private words")]) as fake:
            fake.private_weights = {"gate-code-fast"}

            def worker(**kw: Any) -> LocalWorker:
                return LocalWorker(
                    settings_factory=lambda: settings_for(fake.url),
                    session_dir=tmp_path / "s",
                    **kw,
                )

            def make(repo: Path, cfg: CascadeConfig, **kw: Any) -> Any:
                c = cascade(fake, repo, tmp_path)
                c.cfg, c.local_only, c.extra_checks = cfg, True, kw["extra_checks"]
                return c

            with pytest.raises(local_tools.LocalToolError) as exc:
                local_tools.mcp_tool(
                    tool,
                    {"repo": str(repo), **args},
                    cfg=cfg,
                    cascade_factory=make,
                    worker_factory=worker,
                )
            assert exc.value.status == 403 and "the private words" not in str(exc.value)
            return str(len(fake.bodies))

    assert call("local_fix", failure="x", check=CHECK) != "0"  # known from the answer
    assert call("local_prepare", question="x") != "0"
    spec = {"gateway": {"code_models": {"gate-code-fast": TUNED}}}
    monkeypatch.setattr(local_tools, "load", lambda _name: spec)
    assert call("local_fix", failure="x") == "0"  # known before


# -- numbers about use --------------------------------------------------------------------------


@pytest.mark.parametrize(("door", "stream"), DOORS)
def test_the_usage_file_has_numbers_only(
    site: Any, tmp_path: Path, door: str, stream: bool
) -> None:
    call = ("read_file", {"path": "/home/someone/acme/secret.py"})
    s = site(events("Reading for Acme.", call, call))
    s.post(ask("Fix Acme"), door=door)
    assert not (tmp_path / "usage").exists()  # off
    s.pt.usage_log = usage_log.UsageLog(tmp_path / "usage", keep_days=2)
    old, other = tmp_path / "usage" / "2020-01-01.jsonl", tmp_path / "usage" / "notes.jsonl"
    old.parent.mkdir()
    old.write_text("")
    other.write_text("")
    s.post(ask("Fix Acme", door=door, stream=stream), ALLOW, door=door)

    def written(n: int) -> list[str]:  # after the client has its answer
        for _ in range(100):
            files = {*(tmp_path / "usage").glob("20*.jsonl")} - {old}
            lines = [x for p in files for x in p.read_text().splitlines()]
            if len(lines) == n:
                return lines
            time.sleep(0.02)
        raise AssertionError("not written")

    written(1)
    s.post(ask("Fix Acme", door=door), door=door)  # no model answers
    lines = written(2)
    files = sorted((tmp_path / "usage").glob("20*.jsonl"))
    assert len(files) == 1 and not old.exists() and other.exists()
    first, second = (json.loads(x) for x in lines)
    assert set(first) <= {
        *("at", "door", "model", "status", "seconds", "ttfb_s", "tool_calls"),
        *usage_log.TOKENS,
    }
    assert (first["door"], first["model"], first["status"]) == (door, "gate-code", 200)
    assert first["tool_calls"] == 2 and first["completion_tokens"] == 100
    assert second["status"] == 503 and second["tool_calls"] == 0
    assert "acme" not in files[0].read_text().lower()
    assert files[0].stat().st_mode & 0o077 == 0


def test_the_usage_file_is_off_by_default_and_never_fails_a_request(tmp_path: Path) -> None:
    from llm_gate.config import load

    assert usage_log.from_config(load("llm").get("gateway")) is None
    assert usage_log.from_config({"usage_log": {"enabled": "false"}}) is None
    on = usage_log.from_config({"usage_log": {"enabled": True, "keep_days": 5}})
    assert on is not None and on.keep_days == 5 and on.dir == usage_log.usage_dir()
    (tmp_path / "file").write_text("")
    broken = usage_log.UsageLog(tmp_path / "file" / "x", now=lambda: datetime(2026, 1, 1))
    broken.add("openai", "m", 200, 1.0, 0.1, {}, 0)

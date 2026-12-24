# SPDX-License-Identifier: AGPL-3.0-or-later
"""A coding model tuned on private material (``private_weights``): nothing it took
part in reaches Claude, whatever else says it may. And the usage file, which holds
numbers only. Fakes only."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from agent_fake import FakeModel, text, tools
from test_cascade import CHECK, FIX, FakeSup, _env, cascade, make_repo, settings_for
from test_cloud_fallback import ALLOW, DOORS, ask, events, later, prepared, rows, site
from test_ladder import ladder, split, sup, task

from llm_gate.agent import trace
from llm_gate.agent.cascade import CascadeConfig, LocalWorker
from llm_gate.agent.supervisor import Verdict
from llm_gate.gateway import local_tools, usage_log
from llm_gate.gateway.passthrough import (
    CodeModel,
    Passthrough,
    code_models_from_config,
)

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
            return SimpleNamespace(kind="openai", url=f"http://127.0.0.1:1/{name}", attrs={})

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
    s.post(ask("Fix Acme", door=door), door=door)  # no model answers
    files = sorted((tmp_path / "usage").glob("20*.jsonl"))
    assert len(files) == 1 and not old.exists() and other.exists()
    for _ in range(100):  # written after the client has its answer
        lines = files[0].read_text().splitlines()
        if len(lines) == 2:
            break
        import time

        time.sleep(0.02)
    # Each line is written after its client has the answer: the order is not fixed.
    first, second = sorted((json.loads(x) for x in lines), key=lambda r: r["status"])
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

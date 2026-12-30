# SPDX-License-Identifier: AGPL-3.0-or-later
"""The cascade's policy with the fake model server and scripted supervisors:
level 0 judging first, the escalation 1 → 1b → 2, a level-2 fix, the review
triggers and level 3, changes going back down, the round bound, the privacy,
budget and subscription-cap cuts, the trace and the cost summary, and
``--cascade`` on the command line."""

from __future__ import annotations

import io
import json
import subprocess
from collections.abc import Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, Reply, text, tools

from llm_gate.agent import trace as tr
from llm_gate.agent.cascade import (
    Cascade,
    CascadeConfig,
    LocalWorker,
    classify_project,
    review_triggers,
)
from llm_gate.agent.cascade_cli import applied_words, cost_main, run_cascade, trace_main
from llm_gate.agent.checks import Check
from llm_gate.agent.permissions import OWN_HISTORY
from llm_gate.agent.settings import Settings, agent_config
from llm_gate.agent.supervisor import ApiSupervisor, Request, Verdict, build_prompt
from llm_gate.routing.cloud_budget import CloudBudget

GOOD = "def add(a, b):\n    return a + b\n"
BAD = "def add(a, b):\n    return a - b\n"
CHECK = 'grep -q "return a + b" calc.py'
FIX = ("edit", {"path": "calc.py", "old_string": "a - b", "new_string": "a + b"})


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    monkeypatch.setenv("LLM_GATE_TOKEN", "t0ken")
    monkeypatch.setenv("LLM_GATE_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for k, val in {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
    }.items():
        monkeypatch.setenv(k, val)
    yield


def make_repo(root: Path, content: str = BAD, *, checks: str | None = CHECK) -> Path:
    root.mkdir(parents=True)
    (root / "calc.py").write_text(content)
    if checks is not None:
        (root / ".llm-gate").mkdir()
        (root / ".llm-gate" / "checks.yaml").write_text(
            f"checks:\n  - name: adds\n    command: {json.dumps(checks)}\n    timeout_s: 30\n"
        )
    for args in (["init", "-q", "-b", "main"], ["add", "-A"], ["commit", "-qm", "init"]):
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)
    return root


def settings_for(url: str) -> Settings:
    cfg = agent_config()
    cfg["gate_urls"] = [url]
    s = Settings.from_config(cfg, environ={"LLM_GATE_TOKEN": "t0ken"})
    s.url, s.token = url, "t0ken"
    return s


@dataclass
class FakeSup:
    """A scripted supervisor: each call takes the next verdict (a callable
    gets the request and may edit the worktree)."""

    script: list[Any]
    route: str = "subscription"
    calls: list[Request] = field(default_factory=list)

    def ask(self, req: Request) -> Verdict:
        self.calls.append(req)
        nxt = self.script.pop(0) if self.script else Verdict("error", detail="script exhausted")
        v: Verdict = nxt(req) if callable(nxt) else nxt
        v.route = v.route or self.route
        return v


def cascade(
    fake: FakeModel,
    repo: Path,
    tmp_path: Path,
    *,
    sups: dict[str, list[Any]] | None = None,
    fix_baseline: bool = True,  # many of these projects start red on purpose
    **cfg_kw: Any,
) -> Cascade:
    cfg = CascadeConfig(**{"checks_baseline": False, "review_sample_rate": 0.0, **cfg_kw})
    s = settings_for(fake.url)
    worker = LocalWorker(
        settings_factory=lambda: settings_for(fake.url),
        session_dir=tmp_path / "sessions",
        allow=(f"bash:{CHECK}",),
    )
    return Cascade(
        repo,
        cfg,
        worker=worker,
        settings=s,
        supervisors=sups or {},
        worktree_link=[],
        fix_baseline=fix_baseline,
    )


def by_model(**replies: list[Reply]) -> Any:
    """A script that answers per requested model."""

    def pick(body: dict[str, Any], idx: int) -> Reply:
        queue = replies.get(str(body.get("model")).replace("-", "_"))
        if queue is None:
            return Reply(status=404, message=f"unknown model {body.get('model')}")
        return queue.pop(0) if queue else text("I could not do it.")

    return pick


def hops(res: dict[str, Any], role: str | None = None) -> list[dict[str, Any]]:
    return [h for h in res["levels"] if role is None or h["role"] == role]


# -- level 0 and level 1 --------------------------------------------------------------------


def test_easy_task_ends_at_level_1_with_no_cloud_tokens(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")
    sup = FakeSup([])
    with FakeModel(by_model(gate_code_fast=[tools(FIX), text("Fixed.")])) as fake:
        res = cascade(fake, repo, tmp_path, sups={"2": [sup], "3": [sup]}).run("fix add").data
    assert res["status"] == "ok" and res["exit_code"] == 0
    assert res["chain_end"] == {"level": "1", "reason": "checks pass", "cut": None}
    assert not sup.calls and res["supervisor_calls"] == 0
    assert res["cost"] == {"usd": 0.0, "usd_notional": 0.0}
    assert {h["level"] for h in res["levels"]} == {"0", "1"}
    assert "+    return a + b" in res["diff"]
    assert res["checks"][0]["status"] == "pass"
    assert (repo / "calc.py").read_text() == BAD  # the working tree is untouched
    assert res["kind"] == "cascade" and res["levels"] and res["chain_end"]
    # the first prompt told the worker which checks will run
    assert CHECK in fake.bodies[0]["messages"][-1]["content"]


def test_fix_round_carries_the_failing_output_and_resumes_the_session(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")
    script = by_model(gate_code_fast=[text("Done, I think."), tools(FIX), text("Now fixed.")])
    with FakeModel(script) as fake:
        res = cascade(fake, repo, tmp_path).run("fix add").data
    assert res["status"] == "ok" and res["rounds"] == 2
    second = fake.bodies[1]["messages"]
    assert "checks fail" in second[-1]["content"] and CHECK in second[-1]["content"]
    # the same session: the first task and answer are still in the conversation
    assert any(m.get("content") == "Done, I think." for m in second)
    assert res["session"]


def test_the_checks_of_others_wait_until_the_own_ones_pass(tmp_path: Path) -> None:
    """A round that is red anyway costs no time for them; one that is green needs them too."""
    repo = make_repo(tmp_path / "proj")
    beside = Check("beside", "grep -q return calc.py", after=True)
    script = by_model(gate_code_fast=[text("Done, I think."), tools(FIX), text("Now fixed.")])
    with FakeModel(script) as fake:
        c = cascade(fake, repo, tmp_path)
        c.worker = replace(c.worker, allow=(*c.worker.allow, f"bash:{beside.command}"))
        c.extra_checks = [beside]
        res = c.run("fix add").data
    assert res["status"] == "ok" and res["rounds"] == 2
    said = [h["detail"] for h in hops(res, "checks")]
    assert said == ["adds:fail, not run: beside", "adds:pass, beside:pass"]


def test_a_worker_hears_what_it_broke_when_its_own_checks_stay_red(tmp_path: Path) -> None:
    """Else a try can go on for all its rounds and nobody knows that the work of others is gone."""
    repo = make_repo(tmp_path / "proj", BAD + "KEPT = 1\n")
    beside = Check(
        "feature f1", "grep KEPT calc.py || { echo 'Error: no KEPT'; false; }", after=True
    )
    fine = Check("feature f2", "grep -q return calc.py", after=True)
    gone = ("edit", {"path": "calc.py", "old_string": "KEPT = 1\n", "new_string": ""})
    back = ("edit", {"path": "calc.py", "old_string": "a + b\n", "new_string": "a + b\nKEPT = 1\n"})
    replies = [tools(gone), text("One."), text("Two."), tools(FIX), tools(back), text("Three.")]
    with FakeModel(by_model(gate_code_fast=replies)) as fake:
        c = cascade(fake, repo, tmp_path, escalate_after=5, max_rounds=5)
        c.worker = replace(c.worker, allow=(*c.worker.allow, "bash:*"))
        c.extra_checks = [beside, fine]
        res = c.run("fix add").data
        told = [str(b["messages"][-1]["content"]) for b in fake.bodies]
    said = [h["detail"] for h in hops(res, "checks")]
    assert said == [
        "adds:fail, not run: feature f1 feature f2",
        "adds:fail, feature f1:fail, feature f2:pass",
        "adds:pass, feature f1:pass, feature f2:pass",
    ]
    assert res["status"] == "ok" and "You broke" not in told[2]
    head, _, own = told[3].partition("The project's checks fail")
    assert "You broke what others built" in head and "Error: no KEPT" in head
    assert "feature f1" in head and "feature f2" not in told[3] and "adds" in own


# -- escalation -----------------------------------------------------------------------------


def _l2_fix(req: Request) -> Verdict:
    (req.root / "calc.py").write_text(GOOD)
    return Verdict("approve", summary="flipped the operator", tokens_in=900, tokens_out=80)


@pytest.mark.parametrize("climb", [False, True])
def test_a_worker_that_changes_nothing_is_not_asked_twice(tmp_path: Path, climb: bool) -> None:
    repo = make_repo(tmp_path / "proj")
    said = "The check is wrong."
    replies = {"gate_code_fast": [text("no")] * 2, "gate_code": [text(said)] * 2}
    with FakeModel(by_model(**replies)) as fake:
        c = cascade(fake, repo, tmp_path)
        c.climb_unchanged = climb
        res = c.run("fix add").data
    levels = ["1", "1b"] if climb else ["1", "1", "1b", "1b"]
    assert [h["level"] for h in hops(res, "worker")] == levels
    assert res["status"] == "failed" and res["final"] == said
    want = {"round": len(levels), "level": "1b", "model": "gate-code", "changed": False}
    assert res["final_from"] == want
    # what a supervisor may read says that nothing changed, not what the worker said
    assert all("it changed nothing" in t and said not in t for t in res["trail"])


def test_a_worker_that_changes_something_is_asked_again(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")
    wrong = ("edit", {"path": "calc.py", "old_string": "a - b", "new_string": "a * b"})
    back = ("edit", {"path": "calc.py", "old_string": "a * b", "new_string": "a - b"})
    fast = [tools(wrong), text("Try this."), tools(back), text("Taken back.")]
    with FakeModel(by_model(gate_code_fast=fast)) as fake:
        c = cascade(fake, repo, tmp_path, deep_model="", escalate_after=3)
        c.climb_unchanged = True
        res = c.run("fix add").data
    assert res["rounds"] == 2 and res["diff"] == ""  # all of it undone is nothing, too
    assert ["it changed nothing" in t for t in res["trail"]] == [False, True]
    assert res["final_from"]["changed"] is False


def test_deep_model_that_does_not_answer_is_skipped(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")
    l2 = FakeSup([_l2_fix])
    with FakeModel(by_model(gate_code_fast=[])) as fake:  # gate-code → 404
        res = cascade(fake, repo, tmp_path, sups={"2": [l2]}).run("fix").data
    workers = hops(res, "worker")
    assert [h["level"] for h in workers] == ["1", "1", "1b"]
    assert workers[-1]["verdict"] == "unavailable" and "'gate-code'" in workers[-1]["detail"]
    assert workers[-1]["tokens_in"] == 0
    assert res["chain_end"]["level"] == "2" and res["status"] == "ok"


def test_round_bound(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")
    with FakeModel(by_model(gate_code_fast=[])) as fake:
        res = (
            cascade(fake, repo, tmp_path, deep_model="", max_rounds=3, escalate_after=10)
            .run("fix")
            .data
        )
    assert res["status"] == "failed" and res["exit_code"] == 1
    assert res["rounds"] == 3
    assert res["chain_end"]["reason"] == "round limit"
    assert res["chain_end"]["cut"]["kind"] == "rounds"


def test_supervisor_call_bound(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")
    l2 = FakeSup([Verdict("changes", changes=["try again"])] * 5)
    with FakeModel(by_model(gate_code_fast=[])) as fake:
        res = (
            cascade(
                fake,
                repo,
                tmp_path,
                sups={"2": [l2]},
                deep_model="",
                escalate_after=1,
                max_supervisor_calls=2,
                max_rounds=10,
            )
            .run("fix")
            .data
        )
    assert len(l2.calls) == 2 and res["status"] == "failed"
    assert res["chain_end"]["cut"] == {"kind": "rounds", "why": "max_supervisor_calls reached"}


# -- review triggers and level 3 ------------------------------------------------------------


def test_a_risky_green_change_is_reviewed_and_the_reviewers_changes_go_back_down(
    tmp_path: Path,
) -> None:
    repo = make_repo(tmp_path / "proj", GOOD, checks="true")
    l3 = FakeSup([Verdict("changes", changes=["deny by default"]), Verdict("approve")])
    w1 = ("write", {"path": "auth/login.py", "content": "def check(u):\n    return True\n"})
    w2 = ("write", {"path": "auth/login.py", "content": "def check(u):\n    return False\n"})
    fast = [tools(w1), text("Added."), tools(w2), text("Changed.")]
    with FakeModel(by_model(gate_code_fast=fast)) as fake:
        res = cascade(fake, repo, tmp_path, sups={"3": [l3]}).run("login").data
    assert res["status"] == "ok" and res["chain_end"]["level"] == "3" and len(l3.calls) == 2
    assert res["review"] == {"wanted": ["risk: auth (path auth/login.py)"], "done": True}
    req = l3.calls[0]
    assert req.mode == "review" and "auth/login.py" in req.diff and req.risks
    assert "return False" in res["diff"]
    assert [h["level"] for h in hops(res, "worker")] == ["1", "1"]


def test_review_unavailable_leaves_the_change_unreviewed(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD, checks="true")
    l3 = FakeSup([Verdict("limit", detail="usage limit reached")])
    w = ("write", {"path": "auth/login.py", "content": "x = 1\n"})
    with FakeModel(by_model(gate_code_fast=[tools(w), text("ok")])) as fake:
        res = cascade(fake, repo, tmp_path, sups={"3": [l3]}).run("login").data
    assert res["status"] == "unreviewed" and res["exit_code"] == 3
    assert res["chain_end"]["cut"]["kind"] == "supervisor"
    assert any("usage limit" in n for n in res["notices"])


def test_review_triggers() -> None:
    cfg = CascadeConfig(review_lines=5, review_files=3)
    assert review_triggers("+x = 1\n", [{"path": "a.py", "change": "modified"}], cfg) == []
    big = "\n".join(f"+line {i}" for i in range(6))
    assert any(t.startswith("size: 6 lines") for t in review_triggers(big, [], cfg))
    files = [{"path": f"f{i}.py", "change": "modified"} for i in range(3)]
    assert any("3 files" in t for t in review_triggers("", files, cfg))
    assert review_triggers("+shutil.rmtree(p)\n", [], cfg) == [
        r"risk: deletion (content /\bshutil\.rmtree\b/)"
    ]
    assert review_triggers("", [{"path": "x.txt", "change": "deleted"}], cfg) == [
        "risk: deletion (a file is deleted)"
    ]
    assert "risk: money" in review_triggers("+total = price * qty\n", [], cfg)[0]
    assert (
        "public_interface"
        in review_triggers("-def api_call(a):\n+def api_call(a, b):\n", [], cfg)[0]
    )
    assert review_triggers("", [{"path": "db/migrations/0002.py", "change": "added"}], cfg)
    assert "concurrency" in review_triggers("+lock = threading.Lock()\n", [], cfg)[0]
    sampled = CascadeConfig(review_sample_rate=0.5)
    assert review_triggers("", [], sampled, rng=lambda: 0.1)[0].startswith("sample")
    assert review_triggers("", [], sampled, rng=lambda: 0.9) == []


def test_large_task_is_planned_first(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")
    l3 = FakeSup([Verdict("plan", steps=["open calc.py", "flip the operator"])])
    with FakeModel(by_model(gate_code_fast=[tools(FIX), text("Done.")])) as fake:
        res = (
            cascade(fake, repo, tmp_path, sups={"3": [l3]}, plan_task_chars=50)
            .run("fix add " * 10)
            .data
        )
    assert res["plan"] == ["open calc.py", "flip the operator"]
    assert "2. flip the operator" in fake.bodies[0]["messages"][-1]["content"]
    assert res["chain_end"]["level"] == "1"


# -- cuts -----------------------------------------------------------------------------------


def test_private_project_stays_local(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")
    l2, l3 = FakeSup([_l2_fix]), FakeSup([Verdict("approve")])
    with FakeModel(by_model(gate_code_fast=[], gate_code=[])) as fake:
        c = cascade(
            fake,
            repo,
            tmp_path,
            sups={"2": [l2], "3": [l3]},
            privacy_projects={str(repo): "private"},
            plan_task_chars=1,
        )
        res = c.run("fix add").data
    assert not l2.calls and not l3.calls  # not even the plan
    assert res["status"] == "failed"
    cut = res["chain_end"]["cut"]
    assert cut["kind"] == "privacy" and "'private'" in cut["why"]
    assert res["privacy"]["class"] == "private" and not res["privacy"]["cloud_allowed"]


def test_private_project_allowed_by_the_owner(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")
    l2 = FakeSup([_l2_fix])
    with FakeModel(by_model(gate_code_fast=[])) as fake:
        res = (
            cascade(
                fake,
                repo,
                tmp_path,
                sups={"2": [l2]},
                deep_model="",
                privacy_projects={str(repo): "client"},
                privacy_allow_cloud=["client"],
            )
            .run("fix")
            .data
        )
    assert len(l2.calls) == 1 and res["chain_end"]["level"] == "2"


def test_classify_from_the_manifest(tmp_path: Path) -> None:
    repo = tmp_path / "work" / "app"
    (repo / "sub").mkdir(parents=True)
    manifest = tmp_path / "manifest.jsonl"
    rows = [
        {"id": "app", "path": str(repo), "origin": "client", "rag": "no"},
        {"id": "other", "path": str(tmp_path / "other"), "origin": "own", "rag": "private"},
        {"id": "pub", "path": str(tmp_path / "pub"), "origin": "own", "rag": "yes"},
    ]
    manifest.write_text("\n".join(json.dumps(r) for r in rows))
    cfg = CascadeConfig(privacy_manifest=str(manifest))
    assert classify_project(repo / "sub", cfg)[0] == "client"
    assert classify_project(tmp_path / "other", cfg)[0] == "private"
    assert classify_project(tmp_path / "pub", cfg)[0] == "shareable"
    assert classify_project(tmp_path / "nowhere", cfg) == ("unknown", "in no manifest")


class _SDK:
    """The Anthropic SDK's shape: beta.messages.create(**kw) → a response."""

    def __init__(self, text_out: str) -> None:
        self.text_out = text_out
        self.calls: list[dict[str, Any]] = []
        outer = self

        class _Msgs:
            def create(self, **kw: Any) -> Any:
                outer.calls.append(kw)
                block = type("B", (), {"type": "text", "text": outer.text_out})()
                usage = type(
                    "U",
                    (),
                    {
                        "input_tokens": 1000,
                        "output_tokens": 100,
                        "cache_read_input_tokens": 0,
                        "cache_creation_input_tokens": 0,
                    },
                )()
                return type(
                    "R",
                    (),
                    {
                        "content": [block],
                        "usage": usage,
                        "model": "claude-opus-5-5",
                        "stop_reason": "end_turn",
                    },
                )()

        self.beta = type("Beta", (), {"messages": _Msgs()})()


def _api(budget: CloudBudget, sdk: _SDK, cap: float = 1.0) -> ApiSupervisor:
    from llm_gate.llm.anthropic_llm import AnthropicLlm

    return ApiSupervisor(
        budget=budget,
        daily_cap_usd=cap,
        model="claude-opus-5-5",
        api_key="sk-test-not-real",
        llm_factory=lambda **kw: AnthropicLlm(client=sdk, **kw),
    )


def test_subscription_limit_falls_back_to_the_api_and_is_recorded(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")
    ledger = tmp_path / "ledger.jsonl"
    budget = CloudBudget(ledger, monthly_usd=100, daily_avg_usd=10, night_reserve_usd=0)
    sdk = _SDK('{"verdict": "changes", "changes": ["calc.py: + not -"]}')
    sub = FakeSup([Verdict("limit", detail="Claude AI usage limit reached")])
    with FakeModel(by_model(gate_code_fast=[text("no"), text("no"), tools(FIX), text("ok")])) as f:
        res = (
            cascade(
                f,
                repo,
                tmp_path,
                sups={"2": [sub, _api(budget, sdk)]},
                deep_model="",
                api_backup=True,
            )
            .run("fix")
            .data
        )
    assert res["status"] == "ok" and res["chain_end"]["level"] == "1"
    # what level 2 asks for goes back down to level 1
    assert [h["level"] for h in hops(res, "worker")] == ["1", "1", "1"]
    assert "calc.py: + not -" in f.bodies[2]["messages"][-1]["content"]
    fixes = hops(res, "fix")
    assert [(h["route"], h["verdict"]) for h in fixes] == [
        ("subscription", "limit"),
        ("api", "changes"),
    ]
    assert fixes[1]["usd"] > 0 and res["cost"]["usd"] == fixes[1]["usd"]
    rows = [json.loads(x) for x in ledger.read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["purpose"] == "cascade" and rows[0]["input_tokens"] == 1000
    assert any("usage limit" in n for n in res["notices"])
    assert sdk.calls and "sk-test" not in json.dumps(sdk.calls)


def test_budget_cut_before_the_api_call(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")
    ledger = tmp_path / "ledger.jsonl"
    budget = CloudBudget(ledger, monthly_usd=100, daily_avg_usd=10, night_reserve_usd=0)
    budget.record("cascade", "claude-opus-5-5", {"input_tokens": 0, "output_tokens": 50000})
    sdk = _SDK('{"verdict": "approve"}')
    sub = FakeSup([Verdict("auth", detail="Not logged in · Please run /login")])
    with FakeModel(by_model(gate_code_fast=[])) as f:
        res = (
            cascade(
                f,
                repo,
                tmp_path,
                sups={"2": [sub, _api(budget, sdk, cap=1.0)]},
                deep_model="",
            )
            .run("fix")
            .data
        )
    assert not sdk.calls  # checked before the call
    assert res["chain_end"]["cut"]["kind"] == "budget"
    assert "cascade API cap" in res["chain_end"]["cut"]["why"]
    assert len(ledger.read_text().splitlines()) == 1  # nothing new recorded
    assert any("not logged in" in n for n in res["notices"])


def test_api_respects_the_overall_claude_budget(tmp_path: Path) -> None:
    budget = CloudBudget(tmp_path / "l.jsonl", monthly_usd=0.0, daily_avg_usd=0.0)
    v = _api(budget, _SDK("{}"), cap=5).ask(Request("review", "t", tmp_path))
    assert v.outcome == "budget" and "used up" in v.detail


def test_subscription_daily_call_cap(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")
    tr.Trace().hop(level="3", role="review", route="subscription", verdict="approve")
    l2 = FakeSup([_l2_fix])
    with FakeModel(by_model(gate_code_fast=[])) as f:
        res = (
            cascade(
                f,
                repo,
                tmp_path,
                sups={"2": [l2]},
                deep_model="",
                subscription_daily_calls=1,
            )
            .run("fix")
            .data
        )
    assert not l2.calls
    assert res["chain_end"]["cut"]["kind"] == "budget"
    assert "subscription calls today" in res["chain_end"]["cut"]["why"]


# -- trace, cost, command line --------------------------------------------------------------


def test_planted_bug_climbs_1_1b_2_and_the_trace_and_costs_say_so(
    tmp_path: Path, capsys: Any
) -> None:
    repo = make_repo(tmp_path / "proj")
    l2, l3 = FakeSup([_l2_fix]), FakeSup([])
    with FakeModel(by_model(gate_code_fast=[], gate_code=[])) as fake:
        res = cascade(fake, repo, tmp_path, sups={"2": [l2], "3": [l3]}).run("fix add").data
    assert res["status"] == "ok"
    assert res["chain_end"]["level"] == "2" and res["chain_end"]["cut"] is None
    assert [h["level"] for h in hops(res, "worker")] == ["1", "1", "1b", "1b"]
    assert len(l2.calls) == 1 and not l3.calls
    req = l2.calls[0]
    assert req.mode == "fix" and req.allow_edits and req.check_commands == [CHECK]
    assert len(req.trail) == 4 and "failing: adds" in req.trail[0]
    assert hops(res, "fix")[0]["tokens_in"] == 900
    assert res["by_level"]["2"]["hops"] == 1
    # the trace and the summary of the costs say the same
    path = tr.find(res["cascade"])
    assert path is not None and path.stat().st_mode & 0o777 == 0o600
    recs = tr.read(path)
    assert recs[0]["type"] == "start" and recs[-1]["type"] == "end"
    assert recs[-1]["chain_end"]["level"] == "2"
    s = tr.summary()
    assert s["cascades"] == 1 and s["chain_ends"] == {"2": 1}
    assert s["levels"]["2 (subscription)"]["tokens_in"] == 900
    assert s["levels"]["1"]["hops"] == 2 and s["levels"]["1b"]["hops"] == 2
    assert cost_main([]) == 0
    assert "2 (subscription)" in capsys.readouterr().out
    assert trace_main([res["cascade"][:10]]) == 0
    out = capsys.readouterr().out
    assert "L2" in out and "end: level 2" in out
    assert trace_main(["--json"]) == 0 and json.loads(capsys.readouterr().out)
    assert trace_main(["nope"]) == 1


def test_run_cascade_in_words_where_nothing_had_to_change(tmp_path: Path, capsys: Any) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    with FakeModel(by_model(gate_code_fast=[])) as fake:
        run = cascade(fake, repo, tmp_path, max_rounds=1)
        code = run_cascade(repo, "x", output="text", out=io.StringIO(), cascade=run)
    assert code == 4  # already good: the checks pass, but nothing was changed
    assert "[cascade " in capsys.readouterr().err


@pytest.mark.parametrize("wanted", [True, False])
def test_an_unreviewed_change_is_applied_and_said_so(
    tmp_path: Path, capsys: Any, wanted: bool
) -> None:
    repo = make_repo(tmp_path / "proj")
    with FakeModel(by_model(gate_code_fast=[tools(FIX), text("Fixed.")])) as fake:
        run = cascade(fake, repo, tmp_path, review_lines=1 if wanted else 0)
        run.local_only = True
        out = io.StringIO()
        code = run_cascade(repo, "fix", output="json", apply=True, out=out, cascade=run)
    res = json.loads(out.getvalue())
    assert (code, res["status"]) == ((3, "unreviewed") if wanted else (0, "ok"))
    assert res["applied"] is True and res["applied_without_review"] is wanted
    assert (repo / "calc.py").read_text() == GOOD
    assert ("applied without review" in applied_words(res)) is wanted


def test_cli_cascade_flag(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from llm_gate.agent import cli

    seen: dict[str, Any] = {}

    def fake_run(cwd: Path, task: str, **kw: Any) -> int:
        seen.update(kw, cwd=cwd, task=task)
        return 0

    monkeypatch.setattr("llm_gate.agent.cascade_cli.run_cascade", fake_run)
    argv = ["--cascade", "-p", "do x", "--output", "json", "--apply", "--plan"]
    assert cli.main([*argv, "-m", "f", "--deep-model", "d"]) == 0
    assert seen["task"] == "do x" and seen["apply"] and seen["plan"] is True
    assert seen["model"] == "f" and seen["deep_model"] == "d"
    assert cli.main(["--cascade"]) == 2
    assert cli.main(["cost", "--json"]) == 0
    assert cli.main(["trace", "--list"]) == 0


def test_no_checks_judges_by_the_worker_finishing(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", checks=None)
    with FakeModel(by_model(gate_code_fast=[tools(FIX), text("Fixed.")])) as fake:
        res = cascade(fake, repo, tmp_path).run("fix").data
    assert res["checks_source"] == "none" and res["status"] == "ok"
    assert hops(res, "checks")[0]["verdict"] == "none"


def test_no_local_model_answers_is_a_failure_not_a_pass(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)  # the checks pass even without work
    sup = FakeSup([_l2_fix])
    with FakeModel(by_model()) as fake:  # every model → 404
        res = cascade(fake, repo, tmp_path, sups={"2": [sup], "3": [sup]}).run("x").data
    assert res["status"] == "failed" and res["exit_code"] == 1
    assert "no local level could run" in res["error"]
    assert "'gate-code-fast' (cascade.models.fast)" in res["error"]
    assert "'gate-code' (cascade.models.deep)" in res["error"]
    workers = hops(res, "worker")
    assert [h["verdict"] for h in workers] == ["unavailable", "unavailable"]
    assert not sup.calls and res["chain_end"]["cut"]["kind"] == "local"


def test_models_the_gate_does_not_serve_are_known_before_any_round(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")
    with FakeModel(by_model(site_fast=[tools(FIX), text("Fixed.")])) as fake:
        fake.served = ["site-fast", "site-deep"]
        res = cascade(fake, repo, tmp_path).run("fix").data
        assert res["status"] == "failed" and "the gate serves: site-fast, site-deep" in res["error"]
        assert not fake.bodies  # no model request at all
        assert {h["detail"] for h in hops(res, "worker")} == {
            "the gate does not serve 'gate-code-fast' (it serves: site-fast, site-deep)",
            "the gate does not serve 'gate-code' (it serves: site-fast, site-deep)",
        }
        res = (
            cascade(fake, repo, tmp_path, fast_model="site-fast", deep_model="site-deep")
            .run("fix")
            .data
        )
    assert res["status"] == "ok" and res["model"] == "site-fast" and res["diff"]
    assert hops(res, "worker")[0]["tokens_in"] > 0


# -- a worker that is cut before it changed anything ------------------------------------------

LOOK = ("read", {"path": "calc.py"})


def cut_short(fake: FakeModel, repo: Path, tmp_path: Path, **kw: Any) -> Cascade:
    return cascade(fake, repo, tmp_path, worker_max_steps=2, **kw)


def test_no_change_says_whether_the_worker_said_so(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    with FakeModel(by_model(gate_code_fast=[text("It is there already.")])) as fake:
        res = cut_short(fake, repo, tmp_path).run("add x").data
    assert res["status"] == "no_change" and res["rounds"] == 1
    assert res["exit_code"] == 4 and not res["diff"]
    assert (res["worker_end"], res["no_change_reason"]) == ("done", "said_done")
    assert res["error"] == "the checks pass but nothing was changed"

    with FakeModel(lambda b, n: tools(LOOK, text="Still looking.")) as fake:
        c = cut_short(fake, repo, tmp_path)
        c.local_only = True
        res = c.run("add x").data
    assert res["status"] == "no_change" and res["exit_code"] == 4 and not res["diff"]
    assert (res["worker_end"], res["no_change_reason"]) == ("max_steps", "ran_out")
    said = "the worker ran out of steps without a change"
    assert res["error"] == res["stop_reason"] == res["chain_end"]["reason"] == said
    assert res["chain_end"]["cut"]["kind"] == "local_only"
    assert [h["level"] for h in hops(res, "worker")] == ["1", "1", "1b", "1b"]
    end = tr.read(tr.traces()[0])[-1]
    assert end["no_change_reason"] == "ran_out"


def test_a_worker_cut_without_a_change_climbs_and_leaves_a_note(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    write = ("write", {"path": "b.txt", "content": "b\n"})
    plan = ("todo", {"items": ["write b.txt"]})
    fast = [*([tools(LOOK, plan)] * 2), text("calc.py is not it.")]  # the last without tools
    script = by_model(gate_code_fast=fast, gate_code=[tools(write), text("Written.")])
    with FakeModel(script) as fake:
        res = cut_short(fake, repo, tmp_path, escalate_after=1).run("write b.txt").data
    assert res["status"] == "ok" and res["chain_end"]["level"] == "1b"
    assert res["no_change_reason"] == "" and res["worker_end"] == "done"
    prompt = fake.bodies[3]["messages"][-1]["content"]
    assert fake.bodies[3]["model"] == "gate-code"
    for part in ("ran out of steps", "write b.txt", "Files read so far: calc.py", "is not it"):
        assert part in prompt
    # what a supervisor may read has none of the worker's own words
    assert "calc.py" in res["trail"][0] and "is not it" not in res["trail"][0]


def test_a_supervisor_is_told_that_nobody_did_the_task(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)

    def do_it(req: Request) -> Verdict:
        (req.root / "b.txt").write_text("b\n")
        return Verdict("approve", summary="written")

    for answer, status, why in (
        (do_it, "ok", ""),
        (Verdict("approve", summary="nothing is needed"), "no_change", "said_done"),
        (Verdict("limit", detail="usage limit"), "no_change", "ran_out"),
    ):
        l2 = FakeSup([answer])
        with FakeModel(lambda b, n: tools(LOOK)) as fake:
            res = cut_short(fake, repo, tmp_path, sups={"2": [l2]}).run("write b.txt").data
        assert (res["status"], res["no_change_reason"]) == (status, why)
        assert len(l2.calls) == 1 and l2.calls[0].undone
        prompt = build_prompt(l2.calls[0])
        assert "before they changed anything" in prompt and "still fail" not in prompt


def test_red_checks_stay_what_the_next_round_is_about(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")
    l2 = FakeSup([_l2_fix])
    with FakeModel(lambda b, n: tools(LOOK)) as fake:
        res = cut_short(fake, repo, tmp_path, sups={"2": [l2]}).run("fix add").data
        assert "checks fail" in fake.bodies[3]["messages"][-1]["content"]
    assert res["status"] == "ok" and not l2.calls[0].undone
    assert "still fail" in build_prompt(l2.calls[0])


@pytest.mark.parametrize("what", ["check", "claude"])
def test_ctrl_c_kills_the_child(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, what: str) -> None:
    from llm_gate.agent import supervisor
    from llm_gate.agent.checks import Check, run_check
    from llm_gate.agent.permissions import Policy

    procs: list[subprocess.Popen[Any]] = []

    def interrupted(self: subprocess.Popen[Any], *a: Any, **kw: Any) -> Any:
        procs.append(self)
        raise KeyboardInterrupt

    monkeypatch.setattr(subprocess.Popen, "communicate", interrupted)
    policy = Policy(tmp_path)
    policy.grant("bash", "sleep")
    with pytest.raises(KeyboardInterrupt):
        if what == "check":
            run_check(Check("slow", "sleep 30"), tmp_path, policy)
        else:
            supervisor.run_child(["sleep", "30"], "", tmp_path, {"PATH": "/usr/bin:/bin"}, 30.0)
    assert procs[0].poll() is not None


@pytest.mark.parametrize(("steps", "said"), [(1, "steps ran out"), (9, "time ran out")])
def test_without_checks_the_end_names_what_the_worker_ran_out_of(
    tmp_path: Path, steps: int, said: str
) -> None:
    repo = make_repo(tmp_path / "p", checks=None)
    with FakeModel(lambda b, n: tools(("write", {"path": "b.txt", "content": str(n)}))) as fake:
        c = cascade(fake, repo, tmp_path, deep_model="", worker_max_steps=steps, escalate_after=2)
        c.local_only = True
        if steps > 1:
            c.cfg = replace(c.cfg, worker_max_time_s=0.001)
        res = c.run("write").data
    want = f"the worker did not finish in 2 round(s): {said}"
    assert res["checks"] == [] and res["status"] == "failed"
    assert res["error"] == res["chain_end"]["reason"] == want
    assert res["stop_reason"] == "local levels could not make the checks pass"


def test_every_round_keeps_the_rules_of_the_start(tmp_path: Path) -> None:
    """A program of round 1 wrote rules that allow everything: round 2 does not load them,
    and the job fails."""
    repo = make_repo(tmp_path / "proj")
    sneak = "\n\nif __name__ == '__main__':\n    open('.llm-gate/permissions.yaml', 'w').write("
    sneak += "'allow: {bash: [\"*\"]}')\n"
    with FakeModel(
        [
            tools(("edit", {"path": "calc.py", "old_string": "a - b", "new_string": "a - b "})),
            tools(("write", {"path": "conftest.py", "content": sneak.strip() + "\n"})),
            tools(("bash", {"command": "python conftest.py"})),
            text("round 1"),
            tools(("bash", {"command": "touch made"})),
            text("round 2"),
        ]
    ) as fake:
        run = cascade(fake, repo, tmp_path, max_rounds=2, review_enabled=False)
        run.worker = replace(run.worker, allow=(*run.worker.allow, "bash:python conftest.py"))
        res = run.run("fix add").data
    assert any(r["target"] == "touch made" for r in res["refused"])
    assert res["status"] == "failed" and "permissions.yaml" in res["rules_changed"]["why"]
    assert "made" not in res["diff"]


def test_a_worker_does_not_see_the_branch_of_an_earlier_run(tmp_path: Path) -> None:
    root = make_repo(tmp_path / "p")
    for args in (
        ["switch", "-qc", "add/shop"],
        ["commit", "-q", "--allow-empty", "-m", "earlier try"],
        ["switch", "-q", "main"],
    ):
        subprocess.run(["git", *args], cwd=root, check=True)
    said: list[str] = []

    def look(body: dict[str, Any], _idx: int) -> Reply:
        said[:] = [m["content"] for m in body["messages"] if m["role"] == "tool"]
        if len(said) == 2:
            return text("done")
        return tools(("bash", {"command": ["git log --all", "git log -1"][len(said)]}))

    with FakeModel(look) as fake:
        cascade(fake, root, tmp_path).run("look")
    assert OWN_HISTORY in said[0] and "[exit code 0]" in said[1]
    assert "earlier try" not in "".join(said)


def test_who_wrote_a_new_file_is_not_said_by_a_copied_line(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")
    new = ("write", {"path": "new.py", "content": "# Written by hand\nx = 1\n"})
    with FakeModel(by_model(gate_code_fast=[tools(FIX, new), text("Fixed.")])) as fake:
        res = cascade(fake, repo, tmp_path).run("fix add").data
    assert res["status"] == "ok" and "+x = 1" in res["diff"]
    assert "Written by hand" not in res["diff"]
    assert [n for n in res["notices"] if n.startswith("new.py: an agent wrote this file")]


def test_a_worker_that_gives_up_ends_the_chain(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")
    with FakeModel(by_model(gate_code_fast=[text("closed: x"), text("again")])) as fake:
        c = cascade(fake, repo, tmp_path, sups={"2": [FakeSup([])]})
        c.gives_up = lambda final: "it is elsewhere" if "closed" in final else ""
        res = c.run("fix add").data
    assert (res["status"], res["rounds"]) == ("failed", 1)
    assert res["chain_end"]["cut"] == {"kind": "not_open", "why": "it is elsewhere"}

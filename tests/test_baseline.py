# SPDX-License-Identifier: AGPL-3.0-or-later
"""Checks that fail before any work: the ladder and the cascade stop there
without a model or a supervisor, unless the work is to mend them. And what the
results say about refused tool calls, by rule."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, text, tools
from test_cascade import (  # noqa: F401 — _env is an autouse fixture
    CHECK,
    FIX,
    GOOD,
    FakeSup,
    _env,
    by_model,
    cascade,
    hops,
    make_repo,
)
from test_ladder import ladder, rules, split, statuses, sup, task, worktrees, write
from test_ladder_night import go

from llm_gate.agent import cli
from llm_gate.agent.cascade import CascadeConfig
from llm_gate.agent.checks import CheckResult, baseline_report
from llm_gate.gateway import local_tools

WHY = "these checks do not pass before any work: adds"


def stopped(res: dict[str, Any], status: str = "fail") -> dict[str, str]:
    """Asserts a run that ended at its red baseline; the baseline's row."""
    assert (res["status"], res["stop_reason"], res["exit_code"]) == ("failed", "baseline_failed", 1)
    cut = res["chain_end"]["cut"]
    assert res["chain_end"]["level"] == "0" and cut["kind"] == "baseline_failed"
    assert f"{WHY} ({status})" in cut["why"] and "--fix-baseline" in cut["why"]
    assert cut["why"] in res["error"]
    assert res["supervisor_calls"] == 0 and res["rounds"] == 0 and res["steps"] == 0
    assert [h["role"] for h in res["levels"]] == ["baseline"]
    assert res["diff"] == "" and res["checks"][0]["status"] == status
    (row,) = res["baseline"]
    assert set(row) == {"name", "status", "output_tail"}
    assert (row["name"], row["status"]) == ("adds", status)
    return row


@pytest.mark.parametrize("own", [False, True])
def test_a_ladder_stops_at_a_red_baseline(tmp_path: Path, own: bool) -> None:
    repo = make_repo(tmp_path / "proj")
    with FakeModel(rules(("DO-a", tools(FIX)))) as fake:
        lad = ladder(fake, repo, tmp_path, top=[split(task("a"))], fix_baseline=False)
        res = go(lad, tmp_path, [task("a"), task("b")], branch="n") if own else lad.run("job").data
        assert not fake.bodies
    stopped(res)
    assert res["tasks"] == [] and not sup(lad, "3").calls and not sup(lad, "2").calls
    assert worktrees(repo) == 1
    if own:
        assert res["branch"]["written"] is False and res["applied"] is False


#: Green in the ladder's own worktree, red in one of a task.
ONLY_THERE = f"{Path(sys.executable).name} -c 'import os; assert \"cascade-\" not in os.getcwd()'"


def test_checks_that_fail_only_in_the_worktree_of_a_task_stop_the_ladder(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD, checks=ONLY_THERE)
    with FakeModel(rules(("DO-a", write("a.txt", "a\n")))) as fake:
        lad = ladder(fake, repo, tmp_path, fix_baseline=False, allow=("bash:*",))
        res = go(lad, tmp_path, [task("a"), task("b")])
        assert not fake.bodies
    assert (res["status"], res["stop_reason"], res["exit_code"]) == ("failed", "baseline_failed", 1)
    cut = res["chain_end"]["cut"]
    assert cut["kind"] == "baseline_failed" and "--fix-baseline" not in cut["why"]
    assert (
        "pass in the run's worktree and fail in the worktree of a task: adds (fail)" in cut["why"]
    )
    assert cut["why"] in res["error"] and "AssertionError" in res["error"]
    (row,) = res["baseline"]
    assert row["status"] == "fail" and "AssertionError" in row["output_tail"]
    assert res["tasks"] == [] and not sup(lad, "2").calls and worktrees(repo) == 1


def test_the_checks_are_tried_there_once_for_a_run(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    with FakeModel(rules(("DO-a", write("a.txt", "a\n")), ("DO-b", write("b.txt", "b\n")))) as fake:
        lad = ladder(fake, repo, tmp_path, fix_baseline=False)
        res = go(lad, tmp_path, [task("a"), task("b", depends_on=["a"])])
    assert res["status"] in ("ok", "unreviewed")
    first, there = hops(res, "baseline")
    assert "in a task's worktree" not in first["detail"]
    assert there["detail"] == "in a task's worktree: adds:pass"


def test_a_cascade_stops_at_a_red_baseline(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")
    top = FakeSup([])
    with FakeModel([]) as fake:
        run = cascade(
            fake, repo, tmp_path, sups={"3": [top]}, checks_baseline=True, fix_baseline=False
        )
        run.plan = True
        res = run.run("fix add").data
        assert not fake.bodies and not top.calls
    stopped(res)


def test_the_opt_out_works_on_it_and_a_green_baseline_is_reported(tmp_path: Path) -> None:
    for name, content, status in (("red", None, "fail"), ("green", GOOD, "pass")):
        repo = make_repo(tmp_path / name, *([content] if content else []))
        work = tools(FIX) if name == "red" else write("a.txt", "a\n")
        with FakeModel(by_model(gate_code_fast=[work, text("Done.")])) as fake:
            fix = name == "red"
            res = cascade(fake, repo, tmp_path, checks_baseline=True, fix_baseline=fix).run("x")
        assert res.status == "ok" and res.data["baseline"][0]["status"] == status
        assert res.data["checks_before"][0]["status"] == status
        assert hops(res.data, "baseline")[0]["verdict"] == status


def test_a_check_that_may_not_run_stops_the_ladder_and_names_the_option(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD, checks="cd . && ./judge 'a b' [x]")
    with FakeModel([]) as fake:
        res = ladder(fake, repo, tmp_path, fix_baseline=False).run("job").data
        assert not fake.bodies
    said = stopped(res, "refused")["output_tail"]
    assert """--allow 'bash:./judge '"'"'a b'"'"' [[]x]'""" in said, said


def test_a_check_that_takes_too_long_stops_the_run(tmp_path: Path) -> None:
    slow = f"{Path(sys.executable).name} -c 'import time; print(1, flush=True); time.sleep(30)'"
    repo = make_repo(tmp_path / "proj", GOOD, checks=slow)
    f = repo / ".llm-gate" / "checks.yaml"
    f.write_text(f.read_text().replace("timeout_s: 30", "timeout_s: 1"))
    with FakeModel([]) as fake:
        lad = ladder(fake, repo, tmp_path, fix_baseline=False, allow=("bash:*",))
        run = cascade(fake, repo, tmp_path, checks_baseline=True, fix_baseline=False)
        run.worker.allow = ("bash:*",)
        for res in (lad.run("job").data, run.run("job").data):
            assert "stopped after" in stopped(res, "timeout")["output_tail"]
        assert not fake.bodies


def test_the_time_limit_is_not_taken_for_a_red_baseline(tmp_path: Path) -> None:
    slow = f"{Path(sys.executable).name} -c 'import time; time.sleep(30)'"
    repo = make_repo(tmp_path / "proj", GOOD, checks=slow)
    f = repo / ".llm-gate" / "checks.yaml"  # the ladder's last word is bound by this alone
    f.write_text(f.read_text().replace("timeout_s: 30", "timeout_s: 3"))
    with FakeModel([]) as fake:
        lad = ladder(
            fake,
            repo,
            tmp_path,
            fix_baseline=False,
            allow=("bash:*",),
            max_time_s=0.5,
            deadline_grace_s=0,
        )
        res = go(lad, tmp_path, [task("a")])
        run = cascade(
            fake, repo, tmp_path, checks_baseline=True, fix_baseline=False, max_time_s=0.5
        )
        run.worker.allow = ("bash:*",)
        one = run.run("job").data
    assert res["chain_end"]["cut"]["kind"] == "time" and statuses(res) == {"a": "skipped"}
    assert one["chain_end"]["cut"]["kind"] == "time" and one["status"] == "failed"


def test_the_tail_of_the_output_is_capped() -> None:
    long = CheckResult("a", "a", "fail", 1, output="x" * 5000 + "the end")
    (row,) = baseline_report([long])
    assert len(row["output_tail"]) == 2000 and row["output_tail"].endswith("the end")


def test_the_command_line_has_the_option(monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    seen: list[bool] = []

    def fake_run(cwd: Path, job: str, **kw: Any) -> int:
        seen.append(kw["fix_baseline"])
        return 0

    monkeypatch.setattr("llm_gate.agent.ladder_cli.run_ladder", fake_run)
    monkeypatch.setattr("llm_gate.agent.cascade_cli.run_cascade", fake_run)
    for how in ("--ladder", "--cascade"):
        assert cli.main([how, "-p", "x"]) == 0
        assert cli.main([how, "-p", "x", "--fix-baseline"]) == 0
    assert seen == [False, True, False, True]
    assert cli.main(["-p", "x", "--fix-baseline"]) == 2
    assert "--fix-baseline need" in capsys.readouterr().err


def test_the_worker_tools_work_on_red_checks(tmp_path: Path) -> None:
    assert local_tools._default_cascade(tmp_path, CascadeConfig()).fix_baseline


# -- refused calls, by rule ------------------------------------------------------------------------


def test_the_results_count_refusals_by_rule(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    asks = tools(
        ("bash", {"command": "awk 1 x"}),
        ("bash", {"command": "awk 2 x && make deploy"}),
        ("bash", {"command": "env | grep X"}),
        ("bash", {"command": "cat <<E\nx\nE"}),
        ("read", {"path": ".env"}),
        ("bash", {"command": "git push"}),
        ("write", {"path": "a.txt", "content": "a\n"}),
    )
    with FakeModel(rules(("DO-a", asks))) as fake:
        res = go(ladder(fake, repo, tmp_path), tmp_path, [task("a")])
        said = [m["content"] for m in fake.bodies[-1]["messages"] if m["role"] == "tool"]
    assert res["status"] == "ok"
    by = {r["rule"]: r for r in res["refused_by_rule"]}
    assert res["refused_by_rule"][0] == {
        "rule": "no allow rule for awk",
        "count": 2,
        "example": "awk 1 x",
        "allow": ["bash:awk 1 x", "bash:awk 2 x"],
    }
    assert by["no allow rule for make"]["allow"] == ["bash:make deploy"]
    assert by["no allow rule for env"]["allow"] == []  # it prints the environment
    assert by["a command that cannot be checked"]["allow"] == []
    assert by["a read of a secret file"]["allow"] == []
    assert by["base deny rule 'git push'"]["count"] == 1 and len(by) == 6
    assert "--allow 'bash:awk 2 x' --allow 'bash:make deploy'" in said[1]
    assert f"`{CHECK}`" in said[0] or "Commands you may run here" in said[0]
    assert "--allow" not in said[2] and "--allow" not in said[4] and "--allow" not in said[5]
    assert res["refused"][0]["needs"] == [
        {"rule": "no allow rule for awk", "allow": "bash:awk 1 x"}
    ]
    assert json.dumps(res["refused_by_rule"])


def test_a_linked_virtual_environment_in_a_cascade(tmp_path: Path) -> None:
    """The worker reads it and runs its programs; nothing is written through it."""
    repo = make_repo(tmp_path / ".cache" / "proj", GOOD)
    real = tmp_path / ".cache" / "env"
    (real / "bin").mkdir(parents=True)
    (real / "bin" / "python").symlink_to(sys.executable)
    (real / "lib.py").write_text("LIB = 1\n")
    (repo / ".gitignore").write_text(".venv/\n")
    (repo / ".venv").symlink_to(real)
    (repo / "sub").mkdir()
    (repo / "sub" / "x.txt").write_text("x\n")
    calls = tools(
        ("read", {"path": ".venv/lib.py"}),
        ("bash", {"command": "cd sub && ../.venv/bin/python -m pytest --version"}),
        ("bash", {"command": "sed -n '1,2p' calc.py"}),
        ("write", {"path": ".venv/lib.py", "content": "LIB = 2\n"}),
        ("write", {"path": "a.txt", "content": "a\n"}),
    )
    with FakeModel(by_model(gate_code_fast=[calls, text("Done.")])) as fake:
        run = cascade(fake, repo, tmp_path)
        run.worktree_link = [".venv"]
        res = run.run("x").data
        said = [m["content"] for m in fake.bodies[-1]["messages"] if m["role"] == "tool"]
    assert res["status"] == "ok" and len(hops(res, "worker")) == 1
    assert "LIB = 1" in said[0] and "def add" in said[2]
    assert [c["command"][:6] for c in res["commands"]] == ["cd sub", "sed -n"]
    assert [r["tool"] for r in res["refused"]] == ["write"]
    assert res["refused_by_rule"][0]["rule"] == "a write outside the project"
    assert (real / "lib.py").read_text() == "LIB = 1\n"

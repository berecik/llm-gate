# SPDX-License-Identifier: AGPL-3.0-or-later
"""A worker that only reads is reminded once and then stopped, and the next level goes on
with what it read; a run that has to change nothing is left alone."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, Reply, text, tools
from test_agent_loop import make_agent
from test_cascade import (  # noqa: F401 — _env is an autouse fixture
    CHECK,
    FIX,
    FakeSup,
    _env,
    by_model,
    cascade,
    hops,
    make_repo,
)

from llm_gate.agent.cascade import CascadeConfig
from llm_gate.agent.idle import Repeats, acts, failure_of, repeat_limit
from llm_gate.agent.supervisor import Verdict

LOOK = ("read", {"path": "calc.py"})


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("ls -la src | head -5", False),
        ("cd src && git log --oneline -3", False),
        ("grep -rn add . 2>/dev/null", False),
        ("sed -n '1,40p' calc.py", False),
        ("find . -name '*.py'", False),
        ("sed -i s/a/b/ calc.py", True),
        ("sed -ni s/a/b/p calc.py", True),
        ("find . -name '*.pyc' -delete", True),
        ("echo x > a.txt", True),
        ("git add calc.py", True),
        ("python -m pytest -q", True),
        ("for f in *; do cat $f; done", True),  # not read, so not judged
    ],
)
def test_what_a_command_counts_as(command: str, expected: bool) -> None:
    assert acts("bash", {"command": command}) is expected


def test_what_a_tool_counts_as() -> None:
    assert all(acts(t, {}) for t in ("write", "edit", "delete", "move"))
    assert not any(acts(t, {}) for t in ("read", "grep", "glob", "search_knowledge", "todo"))


def users(body: dict[str, Any]) -> list[str]:
    return [m["content"] for m in body["messages"] if m["role"] == "user"]


def test_one_reminder_and_then_the_end(tmp_path: Path) -> None:
    (tmp_path / "calc.py").write_text("x = 1\n")
    with FakeModel(lambda _b, _n: tools(LOOK)) as fake:
        agent = make_agent(fake, tmp_path)
        agent.idle_steps = 3
        r = agent.run("go")
    assert (r.stop_reason, r.steps) == ("no_progress", 6)
    assert len(users(fake.bodies[2])) == 1 and "3 times" in users(fake.bodies[3])[1]
    assert len(users(fake.bodies[-1])) == 2


def test_a_change_starts_the_count_again_and_a_refusal_does_not(tmp_path: Path) -> None:
    write = tools(("write", {"path": "a.txt", "content": "a\n"}))
    refused = tools(("bash", {"command": "curl -s https://example.invalid"}))
    script: list[Reply] = [tools(LOOK), tools(LOOK), write, tools(LOOK), refused, text("Done.")]
    (tmp_path / "calc.py").write_text("x = 1\n")
    with FakeModel(script) as fake:
        agent = make_agent(fake, tmp_path)
        agent.idle_steps = 2
        r = agent.run("go")
    assert r.stop_reason == "done" and len(users(fake.bodies[-1])) == 3


def test_an_agent_of_its_own_may_read_as_long_as_it_likes(tmp_path: Path) -> None:
    (tmp_path / "calc.py").write_text("x = 1\n")
    script = [*(tools(LOOK) for _ in range(30)), text("It adds.")]
    with FakeModel(script) as fake:
        r = make_agent(fake, tmp_path).run("what does calc.py do?")
    assert r.stop_reason == "done" and r.steps == 31


def test_the_next_level_goes_on_with_what_was_read(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")
    looks = [tools(LOOK) for _ in range(20)]
    script = by_model(gate_code_fast=looks, gate_code=[tools(FIX), text("Fixed.")])
    with FakeModel(script) as fake:
        res = cascade(fake, repo, tmp_path, worker_idle_steps=2).run("fix add").data
    assert res["status"] == "ok" and res["steps"] == 4 + 2
    assert [(h["level"], h["verdict"]) for h in hops(res, "worker")] == [
        ("1", "no_progress"),
        ("1b", "done"),
    ]
    told = users(fake.bodies[4])[-1]
    assert "Files read so far: calc.py" in told and "fix add" in told and CHECK in told


def test_the_last_local_level_tries_again_or_asks_the_supervisor(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")
    kw: dict[str, Any] = {"worker_idle_steps": 1, "deep_model": ""}
    with FakeModel(lambda _b, _n: tools(LOOK)) as fake:
        run = cascade(fake, repo, tmp_path, **kw)
        run.local_only = True
        res = run.run("fix add").data
    assert res["status"] == "failed" and res["worker_end"] == "no_progress"
    assert len(hops(res, "worker")) == 2  # escalate_after
    sup = FakeSup([Verdict("limit", detail="usage limit")])
    with FakeModel(lambda _b, _n: tools(LOOK)) as fake:
        res = cascade(fake, repo, tmp_path, sups={"2": [sup]}, **kw).run("fix add").data
    assert len(hops(res, "worker")) == 1 and len(sup.calls) == 1


def test_a_run_that_may_not_write_is_a_question(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", checks=None)
    script = [*(tools(LOOK) for _ in range(8)), text("It subtracts.")]
    with FakeModel(by_model(gate_code_fast=script)) as fake:
        run = cascade(fake, repo, tmp_path, worker_idle_steps=2)
        run.worker = replace(run.worker, deny=("write:**",))
        res = run.run("what does add do?").data
    assert res["worker_end"] == "done" and res["final"] == "It subtracts."


def test_the_setting() -> None:
    assert CascadeConfig.from_config({}).worker_idle_steps == 10
    assert CascadeConfig.from_config({"worker": {"idle_steps": 0}}).worker_idle_steps == 0


# -- the same failure, again and again ---------------------------------------------------------


def outcome(n: int = 1, *, value: int = 4, seconds: str = "0.12") -> str:
    return f"calc.py:{n}: assert {value} == 5\nE  line {n}\n1 failed in {seconds}s\n"


def test_the_same_failure_is_said_once_and_then_ends_the_run() -> None:
    r = Repeats(3)
    # Places in a file and times differ; the failure does not.
    said = [r.ran("make test", outcome(n, seconds=f"0.{n}"), 1) for n in range(1, 7)]
    assert [bool(s) for s in said] == [False, False, True, False, False, False]
    assert "failed 3 times in the same way" in said[2]
    assert r.stuck == "the same command failed in the same way 6 times"
    assert r.ran("ls", "", 0) == "" and r.stuck


def test_another_result_starts_the_count_again() -> None:
    r = Repeats(2)
    assert not r.ran("make test", outcome(), 1)
    assert not r.ran("make test", outcome(value=3), 1)  # another failure: progress
    assert not r.ran("make lint", outcome(value=3), 1)  # another command
    assert r.ran("make  test 2>&1 | tail -20", outcome(value=3), 0)  # the same one, cut
    assert not r.ran("make test", "2 passed", 0)
    assert not r.ran("make test", outcome(value=3), 1)
    assert not any(Repeats(0).ran("make test", outcome(), 1) for _ in range(9))


@pytest.mark.parametrize(
    ("command", "output", "code", "failed"),
    [
        ("make test", "1 failed", 0, False),
        ("make test | tail -5", "3 passed, 0 failed", 0, False),
        ("make test | tail -5", "2 failed, 3 passed", 0, True),
        ("tsc | head -n 3", "a.ts(1,2): error TS2322: x", 0, True),
        ("make | tail", "make: *** [Makefile:3: test] Error 1", 0, True),
        ("node --test | tail", "\u2139 fail 2", 0, True),
        ("grep x y", "", 1, True),
    ],
)
def test_what_a_failure_is(command: str, output: str, code: int, failed: bool) -> None:
    assert (failure_of(command, output, code) is not None) is failed


def test_a_worker_reads_it_in_the_result_of_the_command(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")
    runs = [tools(("bash", {"command": CHECK})) for _ in range(5)]
    with FakeModel(by_model(gate_code_fast=[*runs, tools(FIX), text("Fixed.")])) as fake:
        res = cascade(fake, repo, tmp_path).run("fix add").data
    assert res["status"] == "ok"
    results = [m["content"] for m in fake.bodies[-1]["messages"] if m["role"] == "tool"]
    assert ["in the same way" in r for r in results] == [False] * 3 + [True] + [False] * 2


def test_the_setting_of_repeats() -> None:
    assert repeat_limit({}) == 4
    assert repeat_limit({"cascade": {"worker": {"same_failure_runs": 0}}}) == 0
    with pytest.raises(ValueError, match="same_failure_runs"):
        repeat_limit({"cascade": {"worker": {"same_failure_runs": "x"}}})

# SPDX-License-Identifier: AGPL-3.0-or-later
"""A task of a ladder that changed nothing: why, as a class in the JSON (one case for each way
to get there), and the second look of the next level; through the door that a caller with its own task file uses."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, Reply, text, tools
from test_cascade import (  # noqa: F401 — _env is an autouse fixture
    _SDK,
    GOOD,
    FakeSup,
    _api,
    _env,
    by_model,
    make_repo,
)
from test_ladder import ladder, rules, statuses, task, write
from test_ladder_night import AB, RULES, go, protect

from llm_gate.agent.allowance import RunSpend
from llm_gate.agent.cascade import NO_CHANGE_CLASS
from llm_gate.agent.checks import Check
from llm_gate.agent.ladder import LadderConfig, Task
from llm_gate.agent.ladder_cli import run_ladder
from llm_gate.agent.supervisor import Verdict
from llm_gate.routing.cloud_budget import CloudBudget

LOOK = tools(("read", {"path": "calc.py"}))
SPOIL = tools(("edit", {"path": "calc.py", "old_string": "a + b", "new_string": "a * b"}))
MEND = tools(("edit", {"path": "calc.py", "old_string": "a * b", "new_string": "a + b"}))
NEW, GONE = write("b.txt", "b\n"), tools(("delete", {"path": "b.txt"}))
DONE = text("Nothing has to change.")

#: The way, what the worker does, what the task then says: status, class, reason.
PATHS: dict[str, tuple[list[Reply], tuple[str, str, str]]] = {
    "a: it says done": ([LOOK, DONE], ("no_change", "no_edit", "said_done")),
    "a: it did not find the place": (
        [LOOK, text("I could not find where this is.")],
        ("no_change", "no_edit", "said_done"),
    ),
    "b: taken back in the round": ([NEW, GONE, DONE], ("no_change", "reverted", "said_done")),
    "c: red, then taken back": (
        [SPOIL, text("Changed."), MEND, text("Taken back.")],
        ("no_change", "tests_red", "said_done"),
    ),
    "d: cut, then it says done": (
        [LOOK, LOOK, LOOK, text("Still looking."), DONE],
        ("no_change", "no_edit", "said_done"),
    ),
    "f: cut each time": ([LOOK] * 20, ("failed", "out_of_steps", "ran_out")),
}


@pytest.mark.parametrize("way", PATHS)
def test_each_way_to_change_nothing_has_its_class(tmp_path: Path, way: str) -> None:
    script, want = PATHS[way]
    repo = make_repo(tmp_path / "proj", GOOD)
    cascade = {"worker_max_steps": 3, "escalate_after": 2}
    with FakeModel(list(script)) as fake:
        lad = ladder(fake, repo, tmp_path, cascade=cascade, local_only=True)
        res = go(lad, tmp_path, [task("a")])
    (t,) = res["tasks"]
    assert (t["status"], t["no_change_class"], t["no_change_reason"]) == want
    assert res["status"] == want[0] and not res["diff"]


def test_a_supervisor_that_approves_without_an_edit_is_other(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    with FakeModel([LOOK] * 9) as fake:
        fix = [Verdict("approve", summary="nothing is needed")]
        lad = ladder(fake, repo, tmp_path, fix=fix, cascade={"worker_max_steps": 2})
        (t,) = go(lad, tmp_path, [task("a")])["tasks"]
    assert (t["status"], t["no_change_class"]) == ("no_change", "other")


def test_a_change_that_a_rule_kept_out_is_not_called_no_edit(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    (repo / "do.sh").write_text("echo x >> frozen.txt\n")
    protect(repo, RULES)
    with FakeModel([tools(("bash", {"command": "sh do.sh"})), text("Written."), DONE]) as fake:
        lad = ladder(fake, repo, tmp_path, allow=("bash:sh",))
        (t,) = go(lad, tmp_path, [task("a")])["tasks"]
    assert (t["status"], t["attempts"], t["no_change_class"]) == ("no_change", 2, "other")


def test_a_change_that_is_red_beside_the_others_is_tests_red(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD, checks="test ! -e a.txt || test ! -e b.txt")
    script = rules(("does not fit any more", DONE), *AB)
    with FakeModel(script) as fake:
        lad = ladder(fake, repo, tmp_path, parallel=2, allow=("bash:test",))
        two = [task("a", files=["a.txt"]), task("b", files=["b.txt"])]
        _, b = go(lad, tmp_path, two)["tasks"]
    assert (b["status"], b["attempts"], b["no_change_class"]) == ("no_change", 2, "tests_red")


def test_a_task_that_changed_something_has_no_class(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    script = [SPOIL, text("Changed."), MEND, NEW, text("Now it is right.")]
    with FakeModel(script) as fake:
        lad = ladder(fake, repo, tmp_path, cascade={"escalate_after": 2})
        res = go(lad, tmp_path, [task("a")])
    assert statuses(res) == {"a": "ok"} and res["tasks"][0]["no_change_class"] == ""


def test_the_summary_says_why_in_words(tmp_path: Path, capsys: Any) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    f = tmp_path / "t.json"
    f.write_text(json.dumps([task("a")]))
    with FakeModel([NEW, GONE, DONE]) as fake:
        lad = ladder(fake, repo, tmp_path)
        assert run_ladder(repo, "", out=io.StringIO(), ladder=lad, tasks=f) == 4
    said = capsys.readouterr().err
    assert f"nothing changed (reverted): {NO_CHANGE_CLASS['reverted']}" in said


# -- the next level looks once -------------------------------------------------------------------

BOTH = {"deep_model": "gate-code", "escalate_after": 2, "worker_max_steps": 3}


def models(res: dict[str, Any], fake: FakeModel) -> list[str]:
    """Which model each round asked, and no supervisor in any of them."""
    routes = res["cost_by_route"]
    assert res["supervisor_calls"] == 0 and res["cost"]["usd"] == 0
    assert [routes[r]["calls"] for r in ("subscription", "api")] == [0, 0]
    return list(dict.fromkeys(str(b["model"]) for b in fake.bodies))


@pytest.mark.parametrize("local_only", [True, False])
def test_the_deep_model_makes_the_change(tmp_path: Path, local_only: bool) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    script = by_model(gate_code_fast=[LOOK, DONE], gate_code=[NEW, text("Written.")])
    with FakeModel(script) as fake:
        lad = ladder(fake, repo, tmp_path, cascade=BOTH, local_only=local_only)
        res = go(lad, tmp_path, [task("a")])
        assert models(res, fake) == ["gate-code-fast", "gate-code"]
        asked = fake.bodies[2]["messages"][-1]["content"]
    (t,) = res["tasks"]
    assert res["status"] == t["status"] == "ok" and "+b" in res["diff"]
    assert (t["levels_tried"], t["no_change_class"]) == (["1", "1b"], "")
    assert (t["started_at_level"], t["chain_end"]["level"]) == ("1", "1b")
    assert "DO-a" in asked and "ended without a change" in asked


@pytest.mark.parametrize(
    ("fast", "deep", "why"),
    [
        ([DONE], [DONE], "no_edit"),
        ([NEW, GONE, DONE], [DONE], "reverted"),
        ([SPOIL, text("Changed."), MEND, text("Taken back.")], [DONE], "tests_red"),
        ([LOOK] * 3 + [text("Still looking."), DONE], [DONE], "no_edit"),
        # Cut, once: no second round, no supervisor, and the task is not failed for it.
        ([DONE], [LOOK] * 3 + [text("Still looking."), NEW], "out_of_steps"),
    ],
)
def test_two_levels_that_change_nothing_are_no_change(
    tmp_path: Path, fast: list[Reply], deep: list[Reply], why: str
) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    script = by_model(gate_code_fast=list(fast), gate_code=list(deep))
    with FakeModel(script) as fake:
        res = go(ladder(fake, repo, tmp_path, cascade=BOTH), tmp_path, [task("a")])
        assert models(res, fake) == ["gate-code-fast", "gate-code"]
    (t,) = res["tasks"]
    assert res["status"] == t["status"] == "no_change" and res["exit_code"] == 4
    assert (t["no_change_class"], t["levels_tried"]) == (why, ["1", "1b"])
    assert t["no_change_reason"] == "said_done" and t["chain_end"]["cut"] is None


@pytest.mark.parametrize("listed", [True, False])
def test_no_deep_model_no_second_look(tmp_path: Path, listed: bool) -> None:
    """Not in the gate's list, or it does not answer: the fast model's word stands."""
    repo = make_repo(tmp_path / "proj", GOOD)
    with FakeModel(by_model(gate_code_fast=[DONE])) as fake:
        fake.served = ["gate-code-fast"] if listed else None
        lad = ladder(fake, repo, tmp_path, cascade=BOTH, local_only=listed)
        res = go(lad, tmp_path, [task("a")])
        assert ("gate-code" in models(res, fake)) is not listed
    (t,) = res["tasks"]
    assert (t["status"], t["no_change_class"]) == ("no_change", "no_edit")
    assert t["levels_tried"] == ["1"] and t["chain_end"]["level"] == "1"


def test_a_red_second_look_of_a_local_run_asks_nobody(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    script = by_model(gate_code_fast=[DONE], gate_code=[SPOIL, text("Changed."), text("Hm.")])
    with FakeModel(script) as fake:
        fix = [Verdict("approve")]
        lad = ladder(fake, repo, tmp_path, fix=fix, cascade=BOTH, local_only=True)
        res = go(lad, tmp_path, [task("a")])
        assert models(res, fake) == ["gate-code-fast", "gate-code"]
    (t,) = res["tasks"]
    assert (t["status"], t["levels_tried"], t["no_change_class"]) == ("failed", ["1", "1b"], "")
    assert t["chain_end"]["cut"]["kind"] == "local_only"


def test_a_run_without_dollars_makes_no_paid_call(tmp_path: Path) -> None:
    """`--max-usd 0`, the plan's limit reached: a red second look climbs as every red task
    does, and the API refuses before it sends anything."""
    repo = make_repo(tmp_path / "proj", GOOD)
    sdk = _SDK('{"verdict": "approve"}')
    budget = CloudBudget(tmp_path / "l.jsonl", monthly_usd=9, daily_avg_usd=9, night_reserve_usd=0)
    script = by_model(gate_code_fast=[DONE], gate_code=[SPOIL, text("Changed."), text("Hm.")])
    with FakeModel(script) as fake:
        lad = ladder(fake, repo, tmp_path, cascade={**BOTH, "api_max_usd": 0.0})
        api = _api(budget, sdk)
        api.run = RunSpend(0.0)
        lad.supervisors = {"2": [FakeSup([Verdict("limit")]), api], "3": []}
        res = go(lad, tmp_path, [task("a")])
    assert statuses(res) == {"a": "failed"} and not sdk.calls
    assert res["cost"]["usd"] == 0 and res["cost_by_route"]["api"]["calls"] == 0


def test_switched_off_the_first_word_is_the_last(tmp_path: Path) -> None:
    assert LadderConfig.from_config({}).climb_no_change
    off = LadderConfig.from_config({"climb_no_change": False}).climb_no_change
    repo = make_repo(tmp_path / "proj", GOOD)
    with FakeModel(by_model(gate_code_fast=[DONE], gate_code=[NEW])) as fake:
        lad = ladder(fake, repo, tmp_path, cascade=BOTH, climb_no_change=off)
        res = go(lad, tmp_path, [task("a")])
        assert models(res, fake) == ["gate-code-fast"]
    (t,) = res["tasks"]
    assert (t["status"], t["levels_tried"], t["rounds"]) == ("no_change", ["1"], 1)


@pytest.mark.parametrize("why", ["own check", "large", "rounds"])
def test_when_there_is_no_second_look(tmp_path: Path, why: str) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    with FakeModel(by_model(gate_code_fast=[DONE], gate_code=[DONE])) as fake:
        cascade = {**BOTH, "max_rounds": 1} if why == "rounds" else BOTH
        lad = ladder(fake, repo, tmp_path, cascade=cascade, allow=("bash:test",))
        own = [Check("own", "test -e calc.py")] if why == "own check" else []
        lad.tasks = [Task("a", "a", "DO-a", size="large" if why == "large" else "", checks=own)]
        res = lad.run("").data
    (t,) = res["tasks"]
    assert (t["status"], t["rounds"]) == ("no_change", 1)
    assert t["levels_tried"] == (["1b"] if why == "large" else ["1"])


def test_a_project_without_checks_keeps_the_first_word(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD, checks=None)
    with FakeModel(by_model(gate_code_fast=[DONE], gate_code=[LOOK] * 9)) as fake:
        res = go(ladder(fake, repo, tmp_path, cascade=BOTH), tmp_path, [task("a")])
    (t,) = res["tasks"]
    assert (t["status"], t["no_change_class"]) == ("no_change", "out_of_steps")
    assert t["levels_tried"] == ["1", "1b"]

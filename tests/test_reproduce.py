# SPDX-License-Identifier: AGPL-3.0-or-later
"""A ladder that takes a repair only with a new test that fails on the old code (``reproduce``,
docs/LADDER.md §3)."""

from __future__ import annotations

import json
import shlex
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, Reply, text, tools
from test_cascade import BAD, FIX, GOOD, _env, make_repo  # noqa: F401 — _env is an autouse fixture
from test_ladder import ladder, rules, statuses, task, worktrees, write
from test_ladder_night import git, go

from llm_gate.agent import cli, ladder_cli
from llm_gate.agent import ladder as ladder_module
from llm_gate.agent.cascade import NO_CHANGE_CLASS
from llm_gate.agent.ladder import LadderConfig, Task, _Run, read_tasks

PYTEST = f"{shlex.quote(sys.executable)} -m pytest -q -p no:cacheprovider"
OLD_TEST = "from calc import add\n\n\ndef test_zero():\n    assert add(0, 0) == 0\n"
CATCHES = "from calc import add\n\n\ndef test_sum():\n    assert add(1, 2) == 3\n"
MISSES = "from calc import add\n\n\ndef test_none():\n    assert add(2, 0) == 2\n"
NEEDS_NEW = "from fresh import two\n\n\ndef test_two():\n    assert two() == 2\n"
NEW = "tests/test_new.py"
AGAIN = "the change was not taken"
DONE = text("Nothing is wrong.")


def adds(content: str, *more: tuple[str, dict[str, str]], name: str = NEW) -> Reply:
    return tools(("write", {"path": name, "content": content}), *more)


FRESH = ("write", {"path": "fresh.py", "content": "def two():\n    return 2\n"})
RIGHT = adds(CATCHES, FIX)
BLIND = adds(MISSES, FIX)
ONLY_TEST = adds(MISSES)


def run(
    tmp_path: Path,
    first: Reply,
    second: Reply | None = None,
    *,
    old: str = OLD_TEST,
    field: bool | None = True,
    **kw: Any,
) -> tuple[dict[str, Any], list[str], Path]:
    """One task on a project whose add() is wrong: the result, each prompt, the project."""
    repo = make_repo(tmp_path / "proj", BAD, checks=PYTEST)
    (repo / "tests").mkdir()
    (repo / "tests" / "test_old.py").write_text(old)
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "tests")
    script = rules(*([(AGAIN, second)] if second else []), ("DO-a", first))
    given = {} if field is None else {"reproduce": field}
    with FakeModel(script) as fake:
        lad = ladder(fake, repo, tmp_path, allow=("bash:*",), **kw)
        res = go(lad, tmp_path, [task("a", **given)], branch="night")
        asked = [b["messages"][-1] for b in fake.bodies]
    assert worktrees(repo) == 1
    return res, [m["content"] for m in asked if m["role"] == "user"], repo


def test_a_test_that_fails_on_the_old_code_proves_the_change(tmp_path: Path) -> None:
    res, prompts, _ = run(tmp_path, RIGHT)
    (t,) = res["tasks"]
    assert (res["status"], t["status"], t["attempts"], t["no_change_class"]) == ("ok", "ok", 1, "")
    seconds = t["proof"].pop("seconds")
    assert seconds > 0 and t["proof"] == {
        "status": "proved",
        "new_tests": [NEW],
        "red_before": True,
        "tests": [f"{NEW}::test_sum"],
        "error": "",
    }
    assert res["branch"]["tasks"] == ["a"] and "in a new test file" in prompts[0]
    assert [h["verdict"] for h in res["levels"] if h["role"] == "proof"] == ["proved"]


@pytest.mark.parametrize(
    ("change", "status", "note"),
    [
        pytest.param(BLIND, "not_red", f"your new test ({NEW}) passes on the code", id="blind"),
        pytest.param(tools(FIX), "no_new_tests", "adds no new file with a test", id="no test"),
        pytest.param(adds(NEEDS_NEW, FRESH), "cannot_run", "cannot run on the code", id="import"),
        pytest.param(
            adds(
                "def test_nothing():\n    assert True\n",
                (
                    "write",
                    {"path": "tests/conftest.py", "content": "import calc\n\ncalc.add = max\n"},
                ),
                ("write", {"path": "tests/test_old.py", "content": "import calc\n"}),
            ),
            "red_elsewhere",
            "something else fails",
            id="old test",
        ),
    ],
)
def test_a_change_that_is_not_proved_is_done_once_more_then_failed(
    tmp_path: Path, change: Reply, status: str, note: str
) -> None:
    old = OLD_TEST.replace("add(0, 0) == 0", "add(0, 0) == 0 and add(5, 0) - add(0, 5) == 10")
    res, prompts, repo = run(
        tmp_path, change, change, old=old if status == "red_elsewhere" else OLD_TEST
    )
    (t,) = res["tasks"]
    assert (res["status"], res["exit_code"]) == ("failed", 1)
    assert (t["status"], t["attempts"], t["proof"]["status"]) == ("failed", 2, status)
    assert t["error"] == f"the change is not proved: {status}"
    assert t["no_change_class"] == "not_reproduced" and t["diff"]
    assert len(prompts) == 2 and AGAIN not in prompts[0] and note in prompts[1]
    assert "change nothing and say so" in prompts[1]
    assert not res["diff"] and res["branch"]["written"] is False
    assert not git(repo, "branch", "--list", "night")


@pytest.mark.parametrize("where", [NEW, "tests/test_old.py"])
def test_an_untrue_complaint_ends_as_not_reproduced(tmp_path: Path, where: str) -> None:
    only = adds(OLD_TEST + MISSES, name=where)
    res, prompts, _ = run(tmp_path, only, only)
    (t,) = res["tasks"]
    assert (res["status"], res["exit_code"], res["diff"]) == ("no_change", 4, "")
    assert (t["status"], t["no_change_class"], t["attempts"]) == ("no_change", "not_reproduced", 2)
    assert t["files_changed"] == [] and "nothing was reproduced" in t["error"]
    assert len(prompts) == 2 and res["branch"]["written"] is False


def test_a_worker_that_then_changes_nothing_did_not_reproduce_it(tmp_path: Path) -> None:
    res, _, _ = run(tmp_path, BLIND, DONE)
    (t,) = res["tasks"]
    assert (t["status"], t["no_change_class"], t["attempts"]) == ("no_change", "not_reproduced", 2)
    assert t["proof"]["status"] == "not_red" and res["exit_code"] == 4


def test_a_task_that_changes_nothing_at_once_has_no_proof(tmp_path: Path) -> None:
    res, _, _ = run(tmp_path, DONE)
    (t,) = res["tasks"]
    assert (t["status"], t["no_change_class"]) == ("no_change", "no_edit") and "proof" not in t


def test_the_second_attempt_can_prove_it(tmp_path: Path) -> None:
    res, _, _ = run(tmp_path, BLIND, RIGHT)
    (t,) = res["tasks"]
    assert (res["status"], t["status"], t["attempts"]) == ("ok", "ok", 2)
    assert t["proof"]["status"] == "proved" and "test_sum" in res["diff"]


@pytest.mark.parametrize(
    ("switch", "field", "looked"),
    [(False, None, False), (True, None, True), (True, False, False), (False, True, True)],
)
def test_the_word_of_the_task_counts_before_that_of_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, switch: bool, field: bool | None, looked: bool
) -> None:
    if not looked:
        monkeypatch.setattr(ladder_module, "prove", None)  # a call would raise
    res, prompts, _ = run(tmp_path, RIGHT, field=field, reproduce=switch)
    (t,) = res["tasks"]
    assert t["status"] == "ok" and ("proof" in t) is looked and "reproduce" not in t
    assert ("in a new test file" in prompts[0]) is looked


@pytest.mark.parametrize("why", ["red before", "no time"])
def test_a_proof_that_cannot_be_run_does_not_fail_the_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, why: str
) -> None:
    old, change = OLD_TEST, BLIND
    if why == "red before":
        old = OLD_TEST.replace("add(0, 0) == 0", "add(1, 1) == 2")  # red until add() is mended
    else:
        kept = _Run.broken_rules

        def late(self: _Run, *a: Any) -> str:
            self.meter.stop_at = time.monotonic()
            return kept(self, *a)

        monkeypatch.setattr(_Run, "broken_rules", late)
    res, _, _ = run(tmp_path, change, old=old)
    (t,) = res["tasks"]
    said = "red before any change" if why == "red before" else "no time was left"
    assert (t["status"], t["proof"]["status"], t["attempts"]) == ("ok", "error", 1)
    assert said in t["proof"]["error"] and "test_none" in res["diff"]
    assert any("task a" in n and said in n for n in res["notices"])


def test_what_llm_gate_adds_itself_needs_no_proof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The checks fail on the whole change: the extra task mends that, no fault."""
    repo = make_repo(tmp_path / "proj", GOOD, checks="test ! -e a.txt || test -e b.txt")
    conclude = _Run.conclude

    def spoiled(self: _Run) -> Any:
        (self.wt.path / "a.txt").write_text("a\n")
        return conclude(self)

    monkeypatch.setattr(_Run, "conclude", spoiled)
    with FakeModel(rules(("fail", write("b.txt", "b\n")))) as fake:
        lad = ladder(fake, repo, tmp_path, allow=("bash:test",), reproduce=True)
        lad.tasks = [Task("a", "a", "DO-a", reproduce=False)]
        res = lad.run("").data
    assert statuses(res) == {"a": "no_change", "replan-1": "ok"}
    assert "proof" not in res["tasks"][1]


# -- the switches ----------------------------------------------------------------------------------


def test_the_setting_is_off_by_default() -> None:
    assert not LadderConfig.from_config({}).reproduce
    assert LadderConfig.from_config({"reproduce": True}).reproduce


def test_the_option_switches_it_on(monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    seen: list[bool] = []

    def fake_run(cwd: Path, job: str, **kw: Any) -> int:
        seen.append(kw["reproduce"])
        return 0

    monkeypatch.setattr(ladder_cli, "run_ladder", fake_run)
    assert (
        cli.main(["--ladder", "-p", "x"]) == cli.main(["--ladder", "-p", "x", "--reproduce"]) == 0
    )
    assert seen == [False, True]
    for wrong in (["--cascade"], [], ["--ladder", "--background"]):
        assert cli.main([*wrong, "-p", "x", "--reproduce"]) == 2
        assert "--reproduce" in capsys.readouterr().err


@pytest.mark.parametrize("given", [False, True])
def test_the_option_reaches_the_ladder(tmp_path: Path, given: bool) -> None:
    assert ladder_cli.ladder_for(tmp_path, reproduce=given).cfg.reproduce is given


def test_the_field_of_a_task_file() -> None:
    a, b, c = (
        {"id": i, "instruction": "x", **more}
        for i, more in (("a", {}), ("b", {"reproduce": True}), ("c", {"reproduce": False}))
    )
    assert [t.reproduce for t in read_tasks([a, b, c], 5)] == [None, True, False]
    with pytest.raises(ValueError, match="reproduce must be true or false"):
        read_tasks([{**a, "reproduce": "yes"}], 5)


def test_the_end_has_words_and_stands_in_the_docs() -> None:
    assert "not_reproduced" in NO_CHANGE_CLASS and json.dumps(NO_CHANGE_CLASS)
    doc = Path(__file__).parents[1] / "docs" / "LADDER.md"
    assert "| `not_reproduced` |" in doc.read_text(encoding="utf-8")

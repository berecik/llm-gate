# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a task that a review asked for may do to ``append_only`` files: alter what its own ladder
added, and no line that was there before (docs/LADDER.md §10)."""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, Reply, text, tools
from test_cascade import BAD, FIX, GOOD, _env, make_repo  # noqa: F401 — _env is an autouse fixture
from test_ladder import ladder, statuses, sup, task, worktrees
from test_ladder_night import git, go

from llm_gate.agent.cascade import NO_CHANGE_CLASS
from llm_gate.agent.ladder import _Run
from llm_gate.agent.supervisor import Verdict

PYTEST = f"{shlex.quote(sys.executable)} -m pytest -q -p no:cacheprovider"
OLD, NEW = "tests/test_old.py", "tests/test_new.py"
HEAD = "from calc import add\n\n\n"
OLD_TEST = f"{HEAD}def test_zero():\n    assert add(0, 0) == 0\n"
MORE = "\n\ndef test_more():\n    assert add(1, 1) == 2\n"
NEW_TEST = f"{HEAD}def test_sum():\n    assert add(1, 2) == 3\n"
BETTER = NEW_TEST.replace("add(1, 2) == 3", "add(2, 2) == 4")
ASKED = "tests/test_new.py: test 2 and 2"
CHANGES = Verdict("changes", changes=[ASKED])


def write(name: str, content: str) -> tuple[str, dict[str, str]]:
    return ("write", {"path": name, "content": content})


def sh(command: str) -> Reply:
    return tools(("bash", {"command": command}))


ADDS = tools(write(NEW, NEW_TEST), write(OLD, OLD_TEST + MORE))


def run(
    tmp_path: Path,
    *rows: tuple[str, Reply],
    tasks: list[dict[str, Any]] | None = None,
    content: str = GOOD,
    final: str = "Done.",
    **kw: Any,
) -> tuple[dict[str, Any], list[str], Any]:
    """Task ``a`` adds tests beside an old one and is reviewed by Claude. ``rows``: what a worker
    does by the words of its newest prompt. The result, each prompt, the ladder."""
    repo = make_repo(tmp_path / "proj", content, checks=PYTEST)
    (repo / "tests").mkdir()
    (repo / OLD).write_text(OLD_TEST)
    (repo / ".llm-gate" / "protected.yaml").write_text('append_only: ["tests/**"]\n')
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "tests")

    def script(body: dict[str, Any], idx: int) -> Reply:
        last = body["messages"][-1]
        if last["role"] != "user":
            return text(final)
        return next((r for key, r in rows if key in last["content"]), text("Nothing to do."))

    with FakeModel(script) as fake:
        lad = ladder(fake, repo, tmp_path, allow=("bash:*",), **kw)
        res = go(lad, tmp_path, tasks or [task("a", risk="high")], branch="night")
        said = [b["messages"][-1] for b in fake.bodies]
    assert worktrees(repo) == 1
    return res, [m["content"] for m in said if m["role"] == "user"], lad


def test_a_correction_may_alter_what_this_run_added(tmp_path: Path) -> None:
    mended = tools(write(NEW, BETTER), write(OLD, OLD_TEST + MORE.replace("1, 1", "0, 2")))
    res, prompts, lad = run(
        tmp_path, (ASKED, mended), ("DO-a", ADDS), top=[CHANGES, Verdict("approve")]
    )
    a, r = res["tasks"]
    assert (res["status"], res["exit_code"]) == ("ok", 0), res["error"]
    assert (r["from_review"], sorted(r["own_lines_changed"])) == ("cloud", [NEW, OLD])
    assert "from_review" not in a and "own_lines_changed" not in a
    assert f"{NEW} (the whole file)" in prompts[1]
    assert f"{OLD} (only the lines that it added)" in prompts[1]
    # The next reviewer sees all of it against the start, and is told of it.
    _, again = sup(lad, "3").calls
    assert again.diff == res["diff"] and "add(2, 2) == 4" in again.diff
    assert "test_more" in again.diff and "test_zero():\n-" not in again.diff
    assert any(NEW in t and "this run itself had added" in t for t in again.trail)


@pytest.mark.parametrize(
    "command",
    [
        f"sed -i 's/add(0, 0) == 0/True/' {OLD}",
        f"rm {OLD}",
        f"mv {OLD} tests/test_moved.py",
        f"printf 'def test_a():\\n    pass\\n' > {OLD}",
    ],
)
def test_it_may_not_alter_a_line_from_before_the_run(tmp_path: Path, command: str) -> None:
    res, _, _ = run(tmp_path, (ASKED, sh(command)), ("DO-a", ADDS), top=[CHANGES])
    r = res["tasks"][1]
    assert statuses(res) == {"a": "ok", "replan-1": "failed"} and res["exit_code"] == 1
    assert r["no_change_class"] == "old_lines_kept" and "old_lines_kept" in NO_CHANGE_CLASS
    assert OLD in r["error"] and "own_lines_changed" not in r
    assert res["stop_reason"] == "the review's changes would alter older lines: replan-1"
    assert "-    assert add(0, 0) == 0" not in res["diff"] and "test_sum" in res["diff"]
    assert res["branch"]["tasks"] == ["a"]  # what was done is there as it was


@pytest.mark.parametrize("who", ["a later task", "red checks"])
def test_no_other_task_may_alter_what_an_earlier_one_added(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, who: str
) -> None:
    tasks, key = [task("a"), task("b")], "DO-b"
    if who == "red checks":
        tasks, key = [task("a")], "The project's checks fail after"
        real, seen = _Run.run_checks, []

        def once_red(self: _Run, role: str, **kw: Any) -> Any:
            out = real(self, role, **kw)
            if kw.get("timed") is False and not seen:
                seen.append(1)
                out[0].status = "fail"
            return out

        monkeypatch.setattr(_Run, "run_checks", once_red)
    res, _, _ = run(tmp_path, ("DO-a", ADDS), (key, tools(write(NEW, BETTER))), tasks=tasks)
    b = res["tasks"][1]
    assert b["id"] == ("replan-1" if who == "red checks" else "b"), res["error"]
    assert b["status"] == "failed" and "may only add" in b["error"] and "from_review" not in b
    assert "add(1, 2) == 3" in res["diff"] and b["no_change_class"] != "old_lines_kept"


def test_a_correction_must_keep_the_proof_of_the_fault(tmp_path: Path) -> None:
    blind = NEW_TEST.replace("add(1, 2) == 3", "add(1, 0) == 1")
    res, _, _ = run(
        tmp_path,
        (ASKED, tools(write(NEW, blind))),
        ("DO-a", tools(write(NEW, NEW_TEST), FIX)),
        content=BAD,
        tasks=[task("a", risk="high", reproduce=True)],
        top=[CHANGES],
    )
    assert statuses(res) == {"a": "ok", "replan-1": "failed"}
    assert res["tasks"][1]["proof"]["status"] == "not_red" and "add(1, 2) == 3" in res["diff"]


def test_a_test_of_this_run_does_not_block_its_correction(tmp_path: Path) -> None:
    """The worker calls the new test in the old file wrong, and then mends it."""
    wrong = MORE.replace("== 2", "== 3")
    res, _, _ = run(
        tmp_path,
        ("checks fail after", tools(write(OLD, OLD_TEST + MORE.replace("1, 1", "0, 2")))),
        (ASKED, tools(write(OLD, OLD_TEST + wrong))),
        ("DO-a", ADDS),
        cascade={"escalate_after": 3},
        final=f"Done.\nWRONG TEST: {OLD}::test_more — it counts wrong",
        top=[CHANGES, Verdict("approve")],
    )
    assert statuses(res) == {"a": "ok", "replan-1": "ok"}, res["error"]


def test_old_lines_altered_with_leave_do_not_stop_a_correction(tmp_path: Path) -> None:
    altered = OLD_TEST.replace("add(0, 0) == 0", "add(0, 3) == 3")
    row = {"sentence": "DO-a", "done": "no"}
    objects = json.dumps({"sentences": [row], "verdict": "object", "objections": [ASKED]})
    res, prompts, _ = run(
        tmp_path,
        ("Review a change to a program.", text(objects)),
        (ASKED, tools(write(OLD, altered + MORE), write(NEW, BETTER))),
        ("DO-a", tools(write(OLD, altered), write(NEW, NEW_TEST))),
        tasks=[task("a", risk="high", may_change_tests=True)],
        local_only=True,
    )
    assert statuses(res) == {"a": "ok", "replan-1": "ok"} and "test_more" in res["diff"]
    assert res["tasks"][1]["own_lines_changed"] == [NEW]
    assert f"{NEW} (added; altered after an earlier review)" in prompts[-1]

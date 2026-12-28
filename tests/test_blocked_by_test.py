# SPDX-License-Identifier: AGPL-3.0-or-later
"""A task that an existing, protected test stands in the way of ends early and says so; the caller
may allow a change of the tests (docs/LADDER.md §3)."""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, Reply, text, tools
from test_cascade import GOOD, _env, make_repo  # noqa: F401 — _env is an autouse fixture
from test_ladder import ladder, task, worktrees
from test_ladder_night import git, go

from llm_gate.agent.blocked import GUARDED, MAY_CHANGE, _seen
from llm_gate.agent.cascade import NO_CHANGE_CLASS
from llm_gate.agent.checks import CheckResult
from llm_gate.agent.ladder import parse_tasks, read_tasks
from llm_gate.agent.stubs import cut_mark
from llm_gate.agent.testguard import wrong_test_rows

PYTEST = f"{shlex.quote(sys.executable)} -m pytest -q -p no:cacheprovider"
WIDE = "tests/test_page.py"
#: It counts every line with the word: any button of that name makes it fail.
WIDE_TEST = (
    "from pathlib import Path\n\n\n"
    "def test_one_overdue():\n"
    "    assert Path('page.txt').read_text().count('Overdue') == 1\n\n\n"
    "def test_title():\n"
    "    assert Path('page.txt').read_text().startswith('Tasks')\n"
)
NARROW_TEST = WIDE_TEST.replace("count('Overdue') == 1", "count('Overdue') >= 1")
APPEND_ONLY = 'append_only: ["tests/**"]\n'
NEVER = 'never: ["tests/**"]\n'
WHY = "the name of the button is counted too"
ROW = {"file": WIDE, "test": "test_one_overdue", "why": WHY, "seen_failing": True}
BUTTON = ("write", {"path": "page.txt", "content": "Tasks\nOverdue: 3\n[Overdue]\n"})


TWO_LEVELS = {"deep_model": "deep", "escalate_after": 2, "max_rounds": 3}


def claim(where: str = f"{WIDE}::test_one_overdue") -> str:
    return f"It cannot be done.\nWRONG TEST: {where} — {WHY}"


def writes(name: str, content: str) -> tuple[str, dict[str, str]]:
    return ("write", {"path": name, "content": content})


def run(
    tmp_path: Path,
    change: Reply,
    final: str,
    *,
    protected: str = APPEND_ONLY,
    checks: str = PYTEST,
    cascade: dict[str, Any] | None = None,
    closed: tuple[str, ...] = (),
    **fields: Any,
) -> tuple[dict[str, Any], dict[str, Any], FakeModel, Path]:
    """One task, whose worker makes ``change`` in each try and ends each round with ``final``."""
    repo = make_repo(tmp_path / "proj", GOOD, checks=checks)
    (repo / "tests").mkdir()
    (repo / WIDE).write_text(WIDE_TEST)
    (repo / "page.txt").write_text("Tasks\nOverdue: 3\n")
    (repo / "narrow.sh").write_text(f"sed -i 's/ == 1/ >= 1/' {WIDE}\n")
    if protected:
        (repo / ".llm-gate" / "protected.yaml").write_text(protected)
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "a page")

    def script(body: dict[str, Any], idx: int) -> Reply:
        last = body["messages"][-1]
        return change if last["role"] == "user" and "DO-a" in last["content"] else text(final)

    with FakeModel(script) as fake:
        lad = ladder(fake, repo, tmp_path, allow=("bash:*",), cascade=cascade)
        lad.protected = closed
        res = go(lad, tmp_path, [task("a", **fields)], branch="night")
    assert worktrees(repo) == 1
    return res, res["tasks"][0], fake, repo


def first_prompt(fake: FakeModel) -> str:
    return str(fake.bodies[0]["messages"][-1]["content"])


# -- the ladder listens ------------------------------------------------------------------------


@pytest.mark.parametrize("protected", [APPEND_ONLY, NEVER])
@pytest.mark.parametrize("reproduce", [False, True])
def test_a_protected_test_in_the_way_ends_the_task_after_that_round(
    tmp_path: Path, protected: str, reproduce: bool
) -> None:
    res, t, fake, repo = run(
        tmp_path,
        tools(BUTTON),
        claim(),
        protected=protected,
        cascade=TWO_LEVELS,
        reproduce=reproduce,
    )
    assert (res["status"], res["exit_code"], t["status"]) == ("failed", 1, "failed")
    assert (t["rounds"], t["attempts"], len(fake.bodies)) == (1, 1, 2)
    assert t["levels_tried"] == ["1"] and "deep" not in [b["model"] for b in fake.bodies]
    assert (t["no_change_class"], t["blocked_by"]) == ("blocked_by_test", [ROW])
    assert t["error"] == f"the task needs existing tests changed: {WIDE}::test_one_overdue"
    assert t["chain_end"]["cut"]["kind"] == "blocked_by_test" and "proof" not in t
    assert "[Overdue]" in t["diff"] and not res["diff"]
    assert not res["branch"]["written"] and not git(repo, "branch", "--list", "night")


def test_a_runner_that_names_no_test_leaves_open_whether_it_failed(tmp_path: Path) -> None:
    quiet = f"{PYTEST} --no-summary --tb=no"
    _, t, _, _ = run(tmp_path, tools(BUTTON), claim(), checks=quiet)
    assert t["rounds"] == 1 and t["blocked_by"] == [{**ROW, "seen_failing": None}]


NEW_TEST = writes("tests/test_new.py", "def test_new():\n    assert False\n")


@pytest.mark.parametrize(
    ("change", "said", "protected"),
    [
        pytest.param(tools(BUTTON), claim(), "", id="not protected"),
        pytest.param(tools(NEW_TEST), claim("tests/test_new.py::test_new"), APPEND_ONLY, id="new"),
        pytest.param(tools(BUTTON), claim(f"{WIDE}::test_title"), APPEND_ONLY, id="not failing"),
    ],
)
def test_a_claim_that_does_not_hold_changes_nothing(
    tmp_path: Path, change: Reply, said: str, protected: str
) -> None:
    rounds = []
    for name, final in (("with", said), ("without", "I could not do it.")):
        (tmp_path / name).mkdir()
        _, t, _, _ = run(tmp_path / name, change, final, protected=protected, cascade=TWO_LEVELS)
        assert t["status"] == "failed" and "blocked_by" not in t
        assert t["no_change_class"] != "blocked_by_test"
        assert bool(t["wrong_tests"]) is (name == "with")  # there for the reader
        rounds.append(t["rounds"])
    assert rounds == [3, 3]


def test_a_ladder_of_new_or_add_leaves_the_claim_to_its_judge(tmp_path: Path) -> None:
    _, t, fake, _ = run(tmp_path, tools(BUTTON), claim(), closed=("contracts/**",))
    assert t["wrong_tests"] and "blocked_by" not in t and GUARDED not in first_prompt(fake)


def test_a_green_round_is_taken_whatever_it_says_of_a_test(tmp_path: Path) -> None:
    res, t, _, _ = run(tmp_path, tools(writes("a.txt", "a\n")), claim())
    assert (res["status"], t["status"], t["rounds"]) == ("ok", "ok", 1)
    assert "blocked_by" not in t and "a.txt" in res["diff"]


@pytest.mark.parametrize("said", [True, False])
def test_a_refused_change_of_a_test_ends_the_task_when_the_worker_names_it(
    tmp_path: Path, said: bool
) -> None:
    change = tools(BUTTON, writes(WIDE, NARROW_TEST))
    res, t, _, _ = run(tmp_path, change, claim() if said else "Done.")
    assert not res["diff"]
    if said:  # the checks ran on the altered test, so nobody saw it fail
        assert (t["status"], t["attempts"], t["no_change_class"]) == (
            "failed",
            1,
            "blocked_by_test",
        )
        assert t["blocked_by"] == [{**ROW, "seen_failing": None}]
    else:  # done again, as for every rule that is broken
        assert t["attempts"] == 2 and "blocked_by" not in t


@pytest.mark.parametrize(
    ("said", "file"),
    [
        ("tests/a_test.py::t", ""),  # never there
        ("test_page.py::test_one_overdue", WIDE),  # as a runner in that folder names it
        ("page.txt::test_one_overdue", ""),  # no test file
    ],
)
def test_the_file_of_a_claim_is_one_that_was_there(tmp_path: Path, said: str, file: str) -> None:
    _, t, _, _ = run(tmp_path, tools(BUTTON), claim(said), protected='append_only: ["**"]\n')
    assert [b["file"] for b in t.get("blocked_by", [])] == ([file] if file else [])


@pytest.mark.parametrize(
    ("command", "output", "seen"),
    [
        ("vitest run", " FAIL  src/a.test.ts > list > shows one 12ms", True),
        ("vitest run", " FAIL  src/a.test.ts > list > shows two", False),
        ("vitest run", f" FAIL  src/a.test.ts > list > shows two\n{cut_mark(9)}\n", None),
        ("vitest run", "something failed", None),
        ("eslint .", "1 problem", False),
    ],
)
def test_what_a_red_check_says_of_a_test(command: str, output: str, seen: bool | None) -> None:
    texts = {"web/src/a.test.ts": "it('shows one', () => {});\nit('shows two', () => {});\n"}
    r = CheckResult("web", command, "fail", output=output)
    assert _seen("web/src/a.test.ts", "list > shows one", r, texts) is seen


# -- the worker is told ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("protected", "told"),
    [(APPEND_ONLY, True), (NEVER, True), ('never: ["page.txt"]\n', False), ("", False)],
)
def test_the_worker_hears_of_protected_tests_only_where_there_are_some(
    tmp_path: Path, protected: str, told: bool
) -> None:
    _, _, fake, _ = run(tmp_path, text("Nothing."), "Nothing.", protected=protected)
    assert (GUARDED in first_prompt(fake)) is told


def test_the_form_that_the_worker_is_given_is_the_one_that_is_read() -> None:
    assert wrong_test_rows(GUARDED) == [("<file>", "<name of the test>", "<why>")]


# -- the caller may allow it -------------------------------------------------------------------


def test_with_leave_an_append_only_test_may_be_changed(tmp_path: Path) -> None:
    change = tools(BUTTON, writes(WIDE, NARROW_TEST), writes("tests/test_more.py", "X = 1\n"))
    res, t, fake, _ = run(tmp_path, change, "Done.", may_change_tests=True)
    assert (res["status"], t["status"], t["attempts"]) == ("ok", "ok", 1)
    assert t["tests_changed"] == [WIDE] and WIDE in res["diff"]  # not the new file
    prompt = first_prompt(fake)
    assert MAY_CHANGE in prompt and GUARDED not in prompt and "may_change_tests" not in t


@pytest.mark.parametrize(
    ("change", "protected", "name"),
    [
        pytest.param(tools(("bash", {"command": "sh narrow.sh"})), NEVER, WIDE, id="never"),
        pytest.param(
            tools(writes("page.txt", "Tasks\nOverdue: 4\n")),
            'append_only: ["*.txt"]\n',
            "page.txt",
            id="no test",
        ),
    ],
)
def test_the_leave_is_for_append_only_tests_and_nothing_else(
    tmp_path: Path, change: Reply, protected: str, name: str
) -> None:
    res, t, _, _ = run(tmp_path, change, "Done.", protected=protected, may_change_tests=True)
    assert t["status"] == "failed" and name in t["error"] and "protected.yaml" in t["error"]
    assert not res["diff"]


def test_only_a_caller_can_give_the_leave() -> None:
    raw = [{"id": "a", "instruction": "x", "may_change_tests": True}]
    assert read_tasks(raw, 5)[0].may_change_tests
    assert not parse_tasks(raw, 5)[0].may_change_tests  # a planner's list
    assert not read_tasks([{"id": "a", "instruction": "x"}], 5)[0].may_change_tests
    with pytest.raises(ValueError, match="may_change_tests must be true or false"):
        read_tasks([{**raw[0], "may_change_tests": "yes"}], 5)


def test_the_end_has_words_and_stands_in_the_docs() -> None:
    assert "blocked_by_test" in NO_CHANGE_CLASS and json.dumps(NO_CHANGE_CLASS)
    doc = (Path(__file__).parents[1] / "docs" / "LADDER.md").read_text(encoding="utf-8")
    assert "| `blocked_by_test` |" in doc and "| `may_change_tests` |" in doc

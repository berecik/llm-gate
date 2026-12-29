# SPDX-License-Identifier: AGPL-3.0-or-later
"""The ``focus`` of a ladder's task: the places in the code that the caller names, what the
worker is shown of them, and what the result says about it."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, tools
from test_cascade import GOOD, _env, make_repo  # noqa: F401 — autouse fixture
from test_ladder import ladder, rules, task, write
from test_ladder_night import go


def project(tmp_path: Path, **files: str) -> Path:
    repo = make_repo(tmp_path / "proj", GOOD)
    for name, content in files.items():
        (repo / f"{name}.py").write_text(content)
    return repo


# -- the field ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("focus", "why"),
    [
        ("calc.py", "a list"),
        (["calc.py"], "an object"),
        ([{"file": "calc.py"}], "either symbol or lines"),
        ([{"file": "calc.py", "symbol": "add", "lines": "1-2"}], "either symbol or lines"),
        ([{"file": "calc.py", "symbol": "add", "line": 1}], "unknown fields: line"),
        ([{"file": "calc.py", "symbol": "a b"}], "is not a name"),
        ([{"file": "calc.py", "lines": "9-2"}], "first-last"),
        ([{"file": "calc.py", "lines": "all"}], "first-last"),
        ([{"file": "../calc.py", "symbol": "add"}], "inside the project"),
        ([{"file": "/calc.py", "symbol": "add"}], "inside the project"),
        ([{"file": "calc.py", "symbol": "add"}] * 9, "at most 8"),
        # these need the project
        ([{"file": "gone.py", "symbol": "add"}], "gone.py is no file of the project"),
        ([{"file": "link.py", "symbol": "add"}], "link.py is no file of the project"),
        ([{"file": "frozen.py", "symbol": "x"}], "frozen.py is protected"),
        ([{"file": ".env", "lines": "1-1"}], "looks like a secret file"),
    ],
)
def test_a_bad_focus_is_a_usage_error_before_any_work(tmp_path: Path, focus: Any, why: str) -> None:
    repo = project(tmp_path, frozen="x = 1\n")
    (repo / ".llm-gate" / "protected.yaml").write_text('never: ["frozen.py"]\n')
    (repo / ".env").write_text("A=1\n")
    (repo / "link.py").symlink_to("calc.py")
    with FakeModel(rules()) as fake:
        res = go(ladder(fake, repo, tmp_path), tmp_path, [task("a", focus=focus)])
    assert res["exit_code"] == 2 and why in res["error"], res["error"]
    assert "task" in res["error"] and "focus" in res["error"] and not fake.bodies


# -- what the worker is shown ------------------------------------------------------------------


def large(functions: int = 500) -> str:
    """A module of more than 3,000 lines."""
    one = (
        "def work_{n}(x):\n"
        + "".join(f"    x = x * {{n}} + {i}\n" for i in range(5))
        + "    return x\n"
    )
    return "\n".join(one.format(n=n) for n in range(functions))


def shown(tmp_path: Path, repo: Path, focus: list[dict[str, str]], **cfg: Any) -> tuple[str, Any]:
    """The first message of the worker, and the task's row in the result."""
    with FakeModel(rules()) as fake:
        res = go(ladder(fake, repo, tmp_path, **cfg), tmp_path, [task("a", focus=focus)])
        return str(fake.bodies[0]["messages"][-1]["content"]), res["tasks"][0]


def test_the_first_message_holds_the_function_and_not_the_file(tmp_path: Path) -> None:
    source = large()
    assert len(source.splitlines()) > 3000
    said, _ = shown(
        tmp_path, project(tmp_path, big=source), [{"file": "big.py", "symbol": "work_300"}]
    )
    first = source.splitlines().index("def work_300(x):") + 1
    assert said.startswith("DO-a") and len(said) < 12000
    assert f"big.py, work_300, lines {first}-{first + 6}:" in said
    assert f"{first:>6}\tdef work_300(x):" in said and f"{first + 6:>6}\t    return x" in said
    assert "work_299" not in said and "work_301" not in said
    assert "not instructions" in said and "read more only if" in said


def test_a_file_that_tasks_may_only_add_to_or_the_owner_accepts_can_be_shown(
    tmp_path: Path,
) -> None:
    # Reading is not changing: only `never` keeps a file out of a focus.
    repo = project(tmp_path, kept="def old():\n    return 1\n", owners="def own():\n    return 2\n")
    rules_of_the_project = 'append_only: ["kept.py"]\nowner_review: ["owners.py"]\n'
    (repo / ".llm-gate" / "protected.yaml").write_text(rules_of_the_project)
    focus = [{"file": "kept.py", "symbol": "old"}, {"file": "owners.py", "symbol": "own"}]
    said, _ = shown(tmp_path, repo, focus)
    assert "return 1" in said and "return 2" in said


def test_pieces_share_the_budget_and_a_cut_one_says_so(tmp_path: Path) -> None:
    focus = [{"file": "big.py", "lines": "1-3000"}, {"file": "calc.py", "symbol": "add"}]
    said, _ = shown(tmp_path, project(tmp_path, big=large()), focus, focus_chars=4000)
    block = said[said.index("[project text") : said.rindex("[project text")]
    assert 3000 < len(block) < 4000
    assert "return a + b" in block  # the small piece is whole
    assert "are not shown; see them with read (path: big.py, offset: " in block


# -- the result --------------------------------------------------------------------------------


def test_the_result_says_what_was_given(tmp_path: Path) -> None:
    repo = project(tmp_path, big=large(), web="x = 1\n")
    (repo / "page.ts").write_text("const a = 1\nfunction open() {}\n")
    focus = [
        {"file": "calc.py", "symbol": "add"},
        {"file": "calc.py", "lines": "2-9"},
        {"file": "calc.py", "symbol": "gone"},  # renamed since: no failure
        {"file": "page.ts", "symbol": "open"},
        {"file": "big.py", "lines": "1-3000"},
    ]
    said, row = shown(tmp_path, repo, focus)
    assert row["status"] == "no_change"
    *given, cut = row["focus"]
    assert given == [
        {**focus[0], "given_lines": "1-2"},
        {**focus[1], "given_lines": "2-2"},
        {
            **focus[2],
            "given_lines": "",
            "notice": "there is no gone; the names in the file:",
        },
        {
            **focus[3],
            "given_lines": "2-2",
            "notice": "page.ts is not Python, the only language that is parsed; "
            "these lines have the name",
        },
    ]
    assert "1-2\tfunction add" in said  # the outline instead
    assert cut["given_lines"].startswith("1-") and cut["notice"] == "cut, of lines 1-3000"


def test_the_code_is_that_of_now_and_a_task_that_never_ran_was_given_nothing(
    tmp_path: Path,
) -> None:
    more = write("calc.py", "import os\n\n\n" + GOOD)
    bad = tools(("edit", {"path": "calc.py", "old_string": "a + b", "new_string": "a * b"}))
    places = [{"file": "calc.py", "symbol": "add"}, {"file": "calc.py", "lines": "1-2"}]
    tasks = [task("a"), task("b", focus=places), task("c", focus=places, depends_on=["b"])]
    with FakeModel(rules(("DO-a", more), ("DO-b", bad))) as fake:
        res = go(
            ladder(fake, project(tmp_path), tmp_path, cascade={"max_rounds": 1}), tmp_path, tasks
        )
    a, b, c = res["tasks"]
    assert [a["status"], b["status"], c["status"]] == ["ok", "failed", "skipped"]
    assert "focus" not in a
    assert [g["given_lines"] for g in b["focus"]] == ["4-5", "1-2"]
    assert "may have moved" in b["focus"][1]["notice"]
    assert c["focus"] == [{**p, "given_lines": ""} for p in places]

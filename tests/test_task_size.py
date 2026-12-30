# SPDX-License-Identifier: AGPL-3.0-or-later
"""How large the change of a ladder's task is (``stat``), and the limits for it
(docs/LADDER.md §3)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, text, tools
from test_cascade import GOOD, _env, make_repo  # noqa: F401 — autouse fixture
from test_ladder import ladder, rules, statuses, sup, task, write
from test_ladder_night import go

from llm_gate.agent import cli, ladder_cli
from llm_gate.agent.ladder import LadderConfig
from llm_gate.agent.supervisor import Verdict

AGAIN = "the change was not taken"
LARGE = tools(
    ("write", {"path": "a.txt", "content": "1\n2\n3\n"}),
    ("write", {"path": "b.txt", "content": "1\n"}),
)
SMALL = write("a.txt", "1\n")


def test_each_task_says_how_much_it_changed(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    # A line that begins with dashes or pluses is a line like others.
    (repo / "old.sql").write_text("-- old\nselect 1;\n")
    change = tools(
        ("write", {"path": "old.sql", "content": "++ new\nselect 1;\nselect 2;\n"}),
        ("write", {"path": "é.txt", "content": "x"}),
    )
    script = rules(("DO-a", change), ("DO-red", write("calc.py", "x\n")))
    with FakeModel(script) as fake:
        lad = ladder(fake, repo, tmp_path, cascade={"max_rounds": 1})
        tasks = [task("a"), task("none"), task("red"), task("skipped", depends_on=["red"])]
        res = go(lad, tmp_path, tasks)
    nothing = {"files": 0, "added": 0, "removed": 0}
    assert {t["id"]: t["stat"] for t in res["tasks"]} == {
        "a": {"files": 2, "added": 3, "removed": 1},
        "none": nothing,
        "red": {"files": 1, "added": 1, "removed": 2},  # of the change that was not taken
        "skipped": nothing,
    }


@pytest.mark.parametrize(
    ("limit", "why"),
    [
        ({"max_task_files": 1}, "2 files, at most 1"),
        ({"max_task_lines": 3}, "4 lines, at most 3"),
    ],
)
@pytest.mark.parametrize("second", ["small", "large", "nothing"])
def test_a_change_over_the_limit_goes_back_once(
    tmp_path: Path, limit: dict[str, int], why: str, second: str
) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    again = {"small": SMALL, "large": LARGE, "nothing": text("It cannot be smaller.")}[second]
    with FakeModel(rules((AGAIN, again), ("DO-a", LARGE))) as fake:
        lad = ladder(fake, repo, tmp_path, max_repairs=3, **limit)
        res = go(lad, tmp_path, [task("a")])
        said = [b["messages"][-1] for b in fake.bodies]
    (t,) = res["tasks"]
    prompts = [m["content"] for m in said if m["role"] == "user"]
    assert len(prompts) == t["attempts"] == 2  # once, whatever max_repairs says
    assert "at most" in prompts[0] and why in prompts[1] and "smaller" in prompts[1]
    if second == "small":
        assert (t["status"], t["no_change_class"], t["stat"]["files"]) == ("ok", "", 1)
        return
    assert (res["status"], t["status"], t["no_change_class"]) == ("failed", "failed", "too_big")
    assert "too big" in t["error"] and not res["diff"]
    assert t["stat"]["files"] == (2 if second == "large" else 0)


def test_a_change_at_the_limit_is_taken(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    with FakeModel(rules(("DO-a", LARGE))) as fake:
        lad = ladder(fake, repo, tmp_path, max_task_files=2, max_task_lines=4)
        assert statuses(go(lad, tmp_path, [task("a")])) == {"a": "ok"}


@pytest.mark.parametrize("where", [".gitattributes", "lib/.gitattributes"])
def test_no_rule_for_git_hides_the_lines_of_a_change(tmp_path: Path, where: str) -> None:
    """Not from the limit, and not from the reviewer."""
    repo = make_repo(tmp_path / "proj", GOOD)
    long = "".join(f"x{i} = {i}\n" for i in range(500))
    rule = "*.py -diff\n" if where == ".gitattributes" else "*.py binary\n"
    change = tools(
        ("write", {"path": where, "content": rule}),
        ("write", {"path": "lib/long.py", "content": long}),
    )
    with FakeModel(rules(("DO-a", change))) as fake:
        lad = ladder(fake, repo, tmp_path, max_repairs=0, max_task_lines=5)
        (t,) = go(lad, tmp_path, [task("a")])["tasks"]
        assert (t["status"], t["no_change_class"], t["stat"]["added"]) == ("failed", "too_big", 501)
        lad = ladder(fake, repo, tmp_path, top=[Verdict("approve")])
        res = go(lad, tmp_path, [task("a", risk="high")], branch="n")
    assert res["status"] == "ok" and "+x499 = 499\n" in sup(lad, "3").calls[0].diff


@pytest.mark.parametrize(
    ("rule", "content"),
    [
        ("ident", "# $Id: what the checks see $\n"),
        ("working-tree-encoding=UTF-7", "x = '+AGE-'\n"),
    ],
)
def test_a_rule_by_which_git_keeps_other_content_goes_back(
    tmp_path: Path, rule: str, content: str
) -> None:
    """The checks would see one text, the reviewer and the branch another."""
    repo = make_repo(tmp_path / "proj", GOOD)
    # A rule that leaves what was written as it is may stay.
    fine = "*.py text=auto ident linguist-generated merge=union export-ignore\n"
    mend = tools(
        ("write", {"path": ".gitattributes", "content": fine}),
        ("write", {"path": "new.py", "content": "x = 1\n"}),
    )
    change = tools(
        ("write", {"path": ".gitattributes", "content": f"*.py {rule}\n"}),
        ("write", {"path": "new.py", "content": content}),
    )
    with FakeModel(rules((".gitattributes says", mend), ("DO-a", change))) as fake:
        lad = ladder(fake, repo, tmp_path, cascade={"escalate_after": 2})
        res = go(lad, tmp_path, [task("a")])
    assert statuses(res) == {"a": "ok"} and res["tasks"][0]["stat"]["added"] == 2
    assert "merge=union" in res["diff"] and "+x = 1\n" in res["diff"]


def test_the_settings_and_the_options(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    plain = LadderConfig.from_config({})
    assert plain.max_task_files is plain.max_task_lines is None
    assert LadderConfig.from_config({"max_task_lines": 9}).max_task_lines == 9
    with pytest.raises(ValueError, match=r"ladder\.max_task_files"):
        LadderConfig.from_config({"max_task_files": 0})
    assert ladder_cli.ladder_for(tmp_path, max_task_files=4).cfg.max_task_files == 4

    seen: list[Any] = []
    monkeypatch.setattr(ladder_cli, "run_ladder", lambda *_a, **kw: seen.append(kw) or 0)
    given = ["--max-task-files", "3", "--max-task-lines", "80"]
    assert cli.main(["--ladder", "-p", "x", *given]) == 0
    assert (seen[0]["max_task_files"], seen[0]["max_task_lines"]) == (3, 80)
    for wrong in (["--cascade", *given], ["--ladder", "--background", *given]):
        assert cli.main([*wrong, "-p", "x"]) == 2
        assert "--max-task-files" in capsys.readouterr().err
    with pytest.raises(ValueError, match="--max-task-lines"):
        ladder_cli.ladder_for(tmp_path, max_task_lines=0)

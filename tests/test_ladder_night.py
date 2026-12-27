# SPDX-License-Identifier: AGPL-3.0-or-later
"""A ladder run by another program: the caller's own tasks, the result as a
branch, the deadline, and the files a project protects."""

from __future__ import annotations

import io
import json
import os
import subprocess
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, Reply, text, tools
from test_cascade import (  # noqa: F401 — _env is an autouse fixture
    FIX,
    GOOD,
    _env,
    make_repo,
)
from test_ladder import RISKY, ladder, rules, split, statuses, sup, task, worktrees, write

from llm_gate.agent import cli
from llm_gate.agent.headless import SetupError
from llm_gate.agent.ladder import Ladder, Task, _only_adds, _plain, _Run, read_tasks
from llm_gate.agent.ladder_cli import parse_deadline, run_ladder
from llm_gate.agent.supervisor import ClaudeCli, Verdict


def git(repo: Path, *args: str) -> str:
    r = subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)
    return r.stdout.strip()


def go(lad: Ladder, tmp_path: Path, tasks: Any, job: str = "", **kw: Any) -> dict[str, Any]:
    """Through the command line's door, with a task file."""
    f = tmp_path / "tasks.json"
    f.write_text(tasks if isinstance(tasks, str) else json.dumps(tasks))
    out = io.StringIO()
    code = run_ladder(lad.project, job, output="json", out=out, ladder=lad, tasks=f, **kw)
    res: dict[str, Any] = json.loads(out.getvalue())
    assert res["exit_code"] == code and res["schema"] == 1
    return res


AB: tuple[tuple[str, Callable[[], Reply] | Reply], ...] = (
    ("DO-a", write("a.txt", "a\n")),
    ("DO-b", write("b.txt", "b\n")),
)


# -- the caller's tasks ------------------------------------------------------------------------


def test_the_callers_tasks_skip_the_split(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    with FakeModel(rules(*AB)) as fake:
        lad = ladder(fake, repo, tmp_path, top=[Verdict("approve")])
        res = go(lad, tmp_path, [task("b", depends_on=["a"], risk="high"), task("a")], "THE INTENT")
    assert res["status"] == "ok" and list(statuses(res)) == ["a", "b"]
    assert res["planned_by"] == {"level": "caller", "model": "", "route": "", "why": ""}
    (review,) = sup(lad, "3").calls  # no split, one review
    assert review.mode == "review" and "THE INTENT" in review.task and "DO-b" in review.task
    assert res["branch"] is None


def test_one_task_of_the_caller_keeps_its_own_words(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    with FakeModel(rules(*AB)) as fake:
        res = go(ladder(fake, repo, tmp_path), tmp_path, [task("a")], "INTENT")
    assert res["status"] == "ok" and res["tasks"][0]["id"] == "a"
    assert str(fake.bodies[0]["messages"][-1]["content"]).startswith("DO-a")


@pytest.mark.parametrize("green", [False, True])
@pytest.mark.parametrize("parallel", [1, 2])
def test_a_failed_task_does_not_skip_an_independent_one(
    tmp_path: Path, green: bool, parallel: int
) -> None:
    """Both name no dependency and no files, whatever the checks said before."""
    repo = make_repo(tmp_path / "proj", *([GOOD] if green else []))
    bad = tools(("edit", {"path": "calc.py", "old_string": "return a", "new_string": "return 0*a"}))
    good = write("b.txt", "b\n") if green else tools(FIX)
    with FakeModel(rules(("DO-p1", bad), ("DO-p2", good))) as fake:
        lad = ladder(fake, repo, tmp_path, cascade={"max_rounds": 1}, parallel=parallel)
        tasks = [task(t, depends_on=[], files=[]) for t in ("p1", "p2")]
        res = go(lad, tmp_path, tasks, branch="n")
    assert statuses(res) == {"p1": "failed", "p2": "ok"}
    assert [t["depends_on"] for t in res["tasks"]] == [[], []]
    assert res["status"] == "failed" and res["checks"][0]["status"] == "pass"
    assert res["branch"]["tasks"] == ["p2"]


@pytest.mark.parametrize("named", [True, False])
def test_only_tasks_that_name_their_files_run_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, named: bool
) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    waves: list[list[str]] = []
    plain = _Run.next_wave

    def seen(self: _Run, pending: list[Task]) -> list[Task]:
        wave = plain(self, pending)
        waves.append([t.id for t in wave])
        return wave

    monkeypatch.setattr(_Run, "next_wave", seen)
    with FakeModel(rules(*AB)) as fake:
        lad = ladder(fake, repo, tmp_path, parallel=2)
        files = {"files": ["a.txt"]} if named else {}
        res = go(lad, tmp_path, [task("a", **files), task("b", files=["b.txt"])])
    assert res["status"] == "ok" and waves == ([["a", "b"]] if named else [["a"], ["b"]])


@pytest.mark.parametrize(
    ("raw", "why"),
    [
        ([], "no tasks"),
        ({"tasks": []}, "JSON list"),
        ("{nope", "tasks.json"),
        (["x"], "not an object"),
        ([task("a", depends_on=["b"]), task("b", depends_on=["a"])], "cycle"),
        ([task("a", depends_on=["x"])], "unknown tasks: x"),
        ([task("a", depends_on="b"), task("b")], "list of strings"),
        ([task("a", dependsOn=[])], "unknown fields: dependsOn"),
        ([task("a", risk="huge")], "risk must be one of"),
        ([task("replan-1")], "replan-"),
        ([task(f"t{i}") for i in range(9)], "ladder.max_tasks"),
    ],
)
def test_a_bad_task_file_is_a_usage_error_before_any_work(
    tmp_path: Path, raw: Any, why: str
) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    with FakeModel(rules()) as fake:
        res = go(ladder(fake, repo, tmp_path), tmp_path, raw)
    assert res["exit_code"] == 2 and why in res["error"]
    assert not fake.bodies and not (tmp_path / "state" / "agent" / "cascade").exists()


def test_read_tasks_accepts_the_minimum() -> None:
    (t,) = read_tasks([{"instruction": "do it\nnow"}], 8)
    assert (t.id, t.title, t.size, t.risk) == ("t1", "do it", "medium", "low")


# -- the branch --------------------------------------------------------------------------------


def test_the_result_as_a_branch(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    git(repo, "config", "user.name", "Dev One")
    git(repo, "config", "user.email", "dev@example.invalid")
    (repo / "calc.py").write_text(GOOD + "# staged\n")
    git(repo, "stash")
    before = [git(repo, *a) for a in (["status", "--porcelain"], ["rev-parse", "HEAD"])]
    index = (repo / ".git" / "index").read_bytes()
    with FakeModel(rules(*AB)) as fake:
        lad = ladder(fake, repo, tmp_path)
        res = go(lad, tmp_path, [task("a"), task("b"), task("c")], branch="night/one")
    b = res["branch"]
    assert b["written"] and b["tasks"] == ["a", "b"] and b["checks"] == "pass", b
    assert b["base"] == before[1] and not b["includes_uncommitted"]
    assert git(repo, "rev-parse", "night/one") == b["commit"] == b["commits"][-1]["commit"]
    log = git(repo, "log", "--format=%s|%an|%ce", "main..night/one").splitlines()
    assert log == [f"title {x}|Dev One|dev@example.invalid" for x in "ba"]
    body = git(repo, "log", "-1", "--format=%b", "night/one")
    assert "Task: b" in body and "Status: ok" in body and "Level: 1" in body
    assert git(repo, "show", "--name-only", "--format=", "night/one") == "b.txt"
    assert git(repo, "diff", "main", "night/one") == res["diff"].strip()
    assert [git(repo, *a) for a in (["status", "--porcelain"], ["rev-parse", "HEAD"])] == before
    assert (repo / ".git" / "index").read_bytes() == index
    assert git(repo, "symbolic-ref", "HEAD") == "refs/heads/main"
    assert len(git(repo, "stash", "list").splitlines()) == 1 and worktrees(repo) == 1


def test_uncommitted_work_is_a_commit_of_its_own(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    (repo / "mine.txt").write_text("mine\n")
    with FakeModel(rules(*AB)) as fake:
        lad = ladder(fake, repo, tmp_path)
        res = go(lad, tmp_path, [task("a")], branch="n", apply=True)
    assert res["branch"]["includes_uncommitted"] and res["applied"]
    log = git(repo, "log", "--format=%s|%an", "main..n").splitlines()
    assert log == [
        "title a|llm-gate ladder",
        "Uncommitted changes the ladder started from|llm-gate ladder",
    ]
    assert git(repo, "status", "--porcelain").splitlines() == ["?? a.txt", "?? mine.txt"]


def test_a_failed_ladder_leaves_what_was_integrated(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    bad = tools(("edit", {"path": "calc.py", "old_string": "a + b", "new_string": "a * b"}))
    with FakeModel(rules(("DO-a", write("a.txt", "a\n")), ("DO-b", bad))) as fake:
        lad = ladder(fake, repo, tmp_path, cascade={"max_rounds": 1})
        res = go(lad, tmp_path, [task("a"), task("b")], branch="n")
        assert res["status"] == "failed" and res["branch"]["tasks"] == ["a"]
        assert git(repo, "diff", "--name-only", "main", "n") == "a.txt"
        lad = ladder(fake, repo, tmp_path, cascade={"max_rounds": 1})
        res = go(lad, tmp_path, [task("b")], branch="none")
    assert res["status"] == "failed" and res["branch"]["written"] is False
    assert git(repo, "branch", "--format=%(refname:short)").splitlines() == ["main", "n"]


def test_a_final_repair_is_one_more_commit(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    changes = Verdict("changes", changes=["deny by default"])
    with FakeModel(rules(*RISKY)) as fake:
        lad = ladder(fake, repo, tmp_path, top=[changes, Verdict("approve")])
        res = go(lad, tmp_path, [task("a"), task("b")], branch="n")
    assert res["status"] == "ok" and res["branch"]["tasks"] == ["a", "b", "replan-1"]
    assert git(repo, "log", "-1", "--format=%s", "n") == "The reviewer's changes"


def test_branches_that_cannot_be_written_are_refused_first(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    git(repo, "branch", "old/one")
    with FakeModel(rules(*AB)) as fake:
        for name, force, why in (
            ("old/one", False, "--branch-force"),
            ("main", True, "checked out"),
            ("old", True, "beside"),
            ("old/one/x", False, "beside"),
            ("a..b", False, "not a branch name"),
            ("@{-1}", False, "not a branch name"),
        ):
            lad = ladder(fake, repo, tmp_path)
            res = go(lad, tmp_path, [task("a")], branch=name, branch_force=force)
            assert res["exit_code"] == 2 and why in res["error"], name
        assert not fake.bodies
        lad = ladder(fake, repo, tmp_path)
        res = go(lad, tmp_path, [task("a")], branch="old/one", branch_force=True)
    assert res["branch"]["written"] and git(repo, "rev-parse", "old/one") == res["branch"]["commit"]


def test_a_branch_made_in_the_meantime_is_not_overwritten(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)

    def race() -> Reply:
        git(repo, "branch", "n")
        return write("a.txt", "a\n")

    with FakeModel(rules(("DO-a", race))) as fake:
        res = go(ladder(fake, repo, tmp_path), tmp_path, [task("a")], branch="n")
    assert res["status"] == "ok" and not res["branch"]["written"] and res["branch"]["error"]
    assert git(repo, "rev-parse", "n") == git(repo, "rev-parse", "main")
    assert any("was not written" in n for n in res["notices"])


def test_a_ladder_that_moved_another_branch_fails(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)

    def moves() -> Reply:
        git(repo, "branch", "other")
        return write("a.txt", "a\n")

    with FakeModel(rules(("DO-a", moves))) as fake:
        res = go(ladder(fake, repo, tmp_path), tmp_path, [task("a")], branch="n")
    assert res["status"] == "failed" and "refs/heads/other" in res["error"]
    assert "refs/heads/n" not in res["error"] and "+a" in res["diff"]


@pytest.mark.parametrize("if_good", [False, True])
def test_changed_rules_leave_no_branch_and_no_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, if_good: bool
) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    plain = _Run.conclude

    def conclude(self: _Run) -> Any:
        said = plain(self)
        (self.wt.path / ".llm-gate").mkdir(exist_ok=True)
        (self.wt.path / ".llm-gate" / "permissions.yaml").write_text("allow: {bash: ['*']}\n")
        return said

    monkeypatch.setattr(_Run, "conclude", conclude)
    with FakeModel(rules(*AB)) as fake:
        lad = ladder(fake, repo, tmp_path)
        lad.branch_if_good = if_good
        res = go(lad, tmp_path, [task("a")], branch="n")
    b = res["branch"]
    assert res["status"] == "failed" and "permissions.yaml" in res["error"]
    assert not b["written"] and not b["commit"] and "permissions.yaml" in b["error"], b
    assert git(repo, "branch", "--list", "n") == ""


def test_a_secret_looking_file_is_applied_but_not_shown(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    with FakeModel(rules(("DO-a", write(".env.example", "KEY=changeme\n")))) as fake:
        lad = ladder(fake, repo, tmp_path)
        res = go(lad, tmp_path, [task("a")], branch="n", apply=True)
    assert res["status"] == "ok" and res["applied"], res["error"]
    assert "changeme" not in json.dumps(res) and "'.env.example'" in res["diff"]
    assert (repo / ".env.example").read_text() == "KEY=changeme\n"
    assert git(repo, "show", "n:.env.example") == "KEY=changeme"


def test_no_branch_where_a_filter_rewrites_files(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    (repo / ".gitattributes").write_text("*.bin filter=crypt\n")
    (repo / "x.bin").write_text("plain\n")
    git(repo, "add", ".")
    git(repo, "commit", "-qm", "as the owner did")
    git(repo, "config", "filter.crypt.clean", "tr a-z n-za-m")
    with FakeModel(rules(*AB)) as fake:
        res = go(ladder(fake, repo, tmp_path), tmp_path, [task("a")], branch="n", apply=True)
    assert res["status"] == "ok" and res["applied"]
    assert not res["branch"]["written"] and "x.bin" in res["branch"]["error"]


def test_a_branch_in_a_repository_without_commits(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    git(repo, "update-ref", "-d", "HEAD")
    with FakeModel(rules(*AB)) as fake:
        res = go(ladder(fake, repo, tmp_path), tmp_path, [task("a")], branch="n")
    assert res["branch"]["written"] and res["branch"]["base"] == ""
    assert len(git(repo, "log", "--format=%s", "n").splitlines()) == 2


# -- the deadline ------------------------------------------------------------------------------


def test_parse_deadline_is_the_next_such_time() -> None:
    now = datetime(2030, 5, 1, 23, 30)
    assert parse_deadline("06:00", now) == datetime(2030, 5, 2, 6, 0).timestamp()
    assert parse_deadline("23:45", now) == datetime(2030, 5, 1, 23, 45).timestamp()
    assert parse_deadline("23:30", now) == datetime(2030, 5, 2, 23, 30).timestamp()
    for bad in ("24:00", "6", "06:60", "06:00:00", ""):
        with pytest.raises(ValueError, match="HH:MM"):
            parse_deadline(bad, now)


def gone(pidfile: Path) -> bool:
    """The process has ended (or waits only to be collected)."""
    try:
        stat = Path(f"/proc/{int(pidfile.read_text())}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return True
    return stat.rsplit(")", 1)[1].split()[0] == "Z"


@pytest.mark.skipif(not os.path.isdir("/proc/self"), reason="reads /proc")
@pytest.mark.parametrize("where", ["model", "check", "bash", "claude"])
def test_a_running_task_is_stopped_and_dropped(tmp_path: Path, where: str) -> None:
    """``a`` is done; ``b`` hangs in a model call, a check, a command or
    ``claude``; ``c`` never starts. The result and the branch hold ``a``."""
    pid = tmp_path / "pid"
    hang = f"sh -c 'echo $$ > {pid}; sleep 60 & wait'"
    check = f"if test -e hang; then {hang}; fi; test ! -e bad"
    repo = make_repo(tmp_path / "proj", GOOD, checks="sh check.sh")
    (repo / "check.sh").write_text(check + "\n")
    (repo / "hang.sh").write_text(hang + "\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "scripts")
    claude = tmp_path / "claude"
    claude.write_text(f"#!/bin/sh\ncat > /dev/null\n{hang}\n")
    claude.chmod(0o755)

    def slow() -> Reply:
        time.sleep(20)
        return text("late")

    move: dict[str, Callable[[], Reply] | Reply] = {
        "model": slow,
        "check": write("hang", "x\n"),
        "bash": tools(("bash", {"command": "sh hang.sh"})),
        "claude": write("bad", "x\n"),
    }
    started = time.monotonic()
    with FakeModel(rules(("DO-a", write("a.txt", "a\n")), ("DO-b", move[where]))) as fake:
        lad = ladder(fake, repo, tmp_path, allow=("bash:sh",), deadline_grace_s=1.0)
        if where == "claude":
            assert lad.supervisors is not None
            lad.supervisors["2"] = [ClaudeCli(command=str(claude))]
        res = go(lad, tmp_path, [task("a"), task("b"), task("c")], branch="n", max_time=4.0)
        took = time.monotonic() - started
    assert statuses(res) == {"a": "ok", "b": "dropped", "c": "skipped"}, res["tasks"]
    cut = res["chain_end"]["cut"]
    assert cut["kind"] == "time" and "max_time_s 4" in cut["why"]
    assert cut["dropped"] == ["b"] and cut["not_started"] == ["c"]
    assert res["status"] == "failed" and res["checks"][0]["status"] == "pass"
    assert [f["path"] for f in res["files_changed"]] == ["a.txt"]
    assert res["branch"]["written"] and res["branch"]["tasks"] == ["a"]
    # Far below the 60 s of the command that hangs; a busy machine needs the room.
    assert took < 30 and worktrees(repo) == 1
    assert where == "model" or gone(pid)


def test_a_round_that_ends_within_the_grace_counts(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)

    def late(reply: Reply) -> Callable[[], Reply]:
        def f() -> Reply:
            time.sleep(2.5)
            return reply

        return f

    bad = tools(("edit", {"path": "calc.py", "old_string": "a + b", "new_string": "a * b"}))
    for reply, status in ((write("a.txt", "a\n"), "ok"), (bad, "dropped")):
        with FakeModel(rules(("DO-a", late(reply)), ("checks fail", text("no")))) as fake:
            lad = ladder(fake, repo, tmp_path, deadline_grace_s=30.0, cascade={"escalate_after": 3})
            res = go(lad, tmp_path, [task("a", risk="high")], max_time=2.0)
            asked = [b["messages"][-1] for b in fake.bodies]
        assert statuses(res) == {"a": status}
        assert not any("checks fail" in str(m["content"]) for m in asked)  # no new round
        assert not sup(lad, "3").calls and not sup(lad, "2").calls
        if status == "ok":  # everything done, but nobody reviews after the deadline
            assert res["status"] == "unreviewed" and res["chain_end"]["cut"]["kind"] == "time"
            assert res["review"]["wanted"]


def test_the_earlier_limit_counts(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    with FakeModel(rules(*AB)) as fake:
        lad = ladder(fake, repo, tmp_path)
        lad.deadline = time.time() - 1
        res = lad.run("job").data  # not even a split
        assert not fake.bodies and not sup(lad, "3").calls
    assert "the deadline" in res["chain_end"]["cut"]["why"]
    assert res["chain_end"]["cut"]["not_started"] == ["t1"]


# -- files a project protects ------------------------------------------------------------------


def protect(repo: Path, content: str) -> None:
    (repo / ".llm-gate" / "protected.yaml").write_text(content)
    (repo / "cases").mkdir()
    (repo / "cases" / "one.txt").write_text("first\nsecond\n")
    (repo / "frozen.txt").write_text("frozen\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "rules")


RULES = 'never: ["frozen.txt", "ł*.txt"]\nappend_only: ["cases/**"]\n'


@pytest.mark.parametrize(
    ("command", "rule"),
    [
        ("echo x >> frozen.txt", 'never: "frozen.txt"'),
        ("rm frozen.txt", 'never: "frozen.txt"'),
        ("echo x > łza.txt", 'never: "ł*.txt"'),  # git quotes such a name
        ("rm cases/one.txt", 'append_only: "cases/**"'),
        ("echo first > cases/one.txt", 'append_only: "cases/**"'),
        ("mv cases/one.txt cases/two.txt", 'append_only: "cases/**"'),
        ("ln -sf ../calc.py cases/one.txt", 'append_only: "cases/**"'),
        ("printf 'second\\nfirst\\n' > cases/one.txt", 'append_only: "cases/**"'),
        ("echo third >> cases/one.txt; echo new > cases/two.txt", ""),
        ("printf 'first\\nbetween\\nsecond' > cases/one.txt", ""),
    ],
)
def test_the_projects_rules_hold_against_the_shell(tmp_path: Path, command: str, rule: str) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    (repo / "do.sh").write_text(command + "\n")
    protect(repo, RULES)
    sneak = tools(("bash", {"command": "sh do.sh"}))
    with FakeModel(rules(("DO-a", sneak))) as fake:
        lad = ladder(fake, repo, tmp_path, allow=("bash:sh",))
        res = go(lad, tmp_path, [task("a")])
        asked = [str(b["messages"][-1]["content"]) for b in fake.bodies]
    again = [a for a in asked if "but the change was not taken" in a]
    if rule:
        assert res["status"] == "failed" and not res["diff"]
        assert rule in res["tasks"][0]["error"] and res["tasks"][0]["attempts"] == 2
        assert len(again) == 1 and rule in again[0]
    else:
        assert res["status"] == "ok" and not again, res["error"]
    assert "you may only add" in asked[0] and "frozen.txt" in asked[0]


def test_the_rules_come_from_the_start_and_cannot_be_edited(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    (repo / "do.sh").write_text(
        "echo 'never: []' > .llm-gate/protected.yaml; echo x > frozen.txt\n"
    )
    protect(repo, RULES)
    with FakeModel(rules(("DO-a", tools(("bash", {"command": "sh do.sh"}))))) as fake:
        res = go(ladder(fake, repo, tmp_path, allow=("bash:sh",)), tmp_path, [task("a")])
    assert res["status"] == "failed" and ".llm-gate/" in res["error"] and not res["diff"]


def test_the_projects_rules_add_to_the_callers(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    protect(repo, RULES)
    with FakeModel(rules(("job", write("a.txt", "a\n")))) as fake:
        lad = ladder(fake, repo, tmp_path, top=[split(task("a"))])
        lad.protected = ("other/**",)
        assert lad.run("job").status == "ok"
    first = str(fake.bodies[0]["messages"][-1]["content"])
    assert "other/**, frozen.txt" in first


@pytest.mark.parametrize(
    "content",
    ["- a\n", "never: x\n", "nevr: [a]\n", "never: [1]\n", "never: [/etc]\n", "a: [\n"]
    + ["append_only: [../x]\n"],
)
def test_a_malformed_rule_file_is_a_usage_error(tmp_path: Path, content: str) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    protect(repo, content)
    with FakeModel(rules()) as fake:
        res = go(ladder(fake, repo, tmp_path), tmp_path, [task("a")])
    assert res["exit_code"] == 2 and "protected.yaml" in res["error"]
    assert not fake.bodies and worktrees(repo) == 1


def test_an_ignored_rule_file_is_not_passed_over(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    (repo / ".gitignore").write_text("protected.yaml\n")
    (repo / ".llm-gate" / "protected.yaml").write_text(RULES)
    with FakeModel(rules()) as fake, pytest.raises(SetupError, match="ignored by git"):
        ladder(fake, repo, tmp_path).run("job")


def test_only_adds_and_plain_names() -> None:
    assert _only_adds(b"", b"x") and _only_adds(b"a", b"a\nb\n") and _only_adds(b"a\nb\n", b"a\nb")
    assert not _only_adds(b"a\na\n", b"a\n") and not _only_adds(b"a\r\n", b"a\n")
    assert not _only_adds(b"\0a\n", b"\0a\nb\n")
    assert _plain('"\\305\\202 \\"x\\".txt"') == 'ł "x".txt' and _plain("a b") == "a b"


# -- the command line --------------------------------------------------------------------------


def test_cli_passes_the_options_on(monkeypatch: pytest.MonkeyPatch, capsys: Any) -> None:
    seen: dict[str, Any] = {}

    def fake_run(cwd: Path, job: str, **kw: Any) -> int:
        seen.update(kw, job=job)
        return 0

    monkeypatch.setattr("llm_gate.agent.ladder_cli.run_ladder", fake_run)
    argv = ["--ladder", "--tasks", "t.json", "--branch", "n", "--branch-force"]
    assert cli.main([*argv, "--deadline", "06:00", "--max-time", "60"]) == 0
    assert (seen["job"], seen["tasks"], seen["branch"]) == ("", Path("t.json"), "n")
    assert seen["branch_force"] and seen["deadline"] == "06:00" and seen["max_time"] == 60
    for bad in (
        ["--ladder", "-p", "x", "--branch-force"],
        ["--ladder", "-p", "x", "--branch", ""],
        ["--ladder", "-p", "x", "--max-time", "-1"],
        ["--cascade", "-p", "x", "--tasks", "t.json"],
        ["-p", "x", "--deadline", "06:00"],
    ):
        assert cli.main(bad) == 2, bad
    assert "needs --ladder" in capsys.readouterr().err


def test_the_text_summary_names_the_branch_and_the_cut(tmp_path: Path, capsys: Any) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    f = tmp_path / "t.json"
    f.write_text(json.dumps([task("a")]))
    with FakeModel(rules(*AB)) as fake:
        lad = ladder(fake, repo, tmp_path)
        assert run_ladder(repo, "", out=io.StringIO(), ladder=lad, tasks=f, branch="n") == 0
        err = capsys.readouterr().err
        assert (
            "planned by: caller" in err and "branch n: " in err and "tasks a; checks: pass" in err
        )
        lad = ladder(fake, repo, tmp_path, max_time_s=0.0)
        assert run_ladder(repo, "", out=io.StringIO(), ladder=lad, tasks=f, branch="m") == 1
    err = capsys.readouterr().err
    assert "not started: a" in err and "no task was integrated" in err


def test_the_last_tasks_wait_for_one_that_failed(tmp_path: Path) -> None:
    """Nothing is left to start then; what the others did is in the result."""
    repo = make_repo(tmp_path / "proj", GOOD)
    spoil = tools(("edit", {"path": "calc.py", "old_string": "a + b", "new_string": "a * b"}))
    with FakeModel(rules(("DO-a", write("a.txt", "a\n")), ("DO-b", spoil))) as fake:
        lad = ladder(fake, repo, tmp_path, cascade={"max_rounds": 1})
        res = go(lad, tmp_path, [task("a"), task("b"), task("c", depends_on=["b"])])
    assert statuses(res) == {"a": "ok", "b": "failed", "c": "skipped"}
    assert [f["path"] for f in res["files_changed"]] == ["a.txt"]

# SPDX-License-Identifier: AGPL-3.0-or-later
"""A task of a ladder with a command of the caller's own as its judge (``check``,
docs/LADDER.md §8): red before the work and green after it, or nothing to do."""

from __future__ import annotations

import shlex
import sys
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, Reply, tools
from test_cascade import BAD, CHECK, FIX, GOOD, _env, make_repo  # noqa: F401 — autouse fixture
from test_ladder import ladder, rules, statuses, task, worktrees, write
from test_ladder_night import git, go, protect
from test_reproduce import BLIND, NEW, OLD_TEST, RIGHT

from llm_gate.agent.cascade import NO_CHANGE_CLASS
from llm_gate.agent.checks import Check, the_projects

PROBE = "sh probe.sh"
ALLOW = (f"bash:{PROBE}", "bash:test")
IT = {"check": {"command": PROBE, "timeout_s": 20}}
A, B = write("a.txt", "a\n"), write("b.txt", "b\n")
PYTEST = f"{shlex.quote(sys.executable)} -m pytest -q -p no:cacheprovider"


def project(tmp_path: Path, content: str = GOOD, **kw: Any) -> Path:
    repo = make_repo(tmp_path / "proj", content, **kw)
    (repo / "probe.sh").write_text("test -e a.txt && exit 0\necho a.txt is MISSING\nexit 1\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "probe")
    return repo


def test_a_red_check_goes_into_the_prompt_and_holds_to_the_end(tmp_path: Path) -> None:
    repo = project(tmp_path)
    spoil = tools(("delete", {"path": "a.txt"}))
    with FakeModel(rules(("DO-a", A), ("DO-b", spoil))) as fake:
        lad = ladder(fake, repo, tmp_path, allow=ALLOW, cascade={"max_rounds": 1})
        res = go(lad, tmp_path, [task("a", **IT), task("b")])
        first = str(fake.bodies[0]["messages"][-1]["content"])
    a, b = res["tasks"]
    assert "a.txt is MISSING" in first and f"$ {PROBE}" in first
    assert (a["status"], a["check"]) == (
        "ok",
        {"command": PROBE, "before": "red", "after": "green"},
    )
    assert b["status"] == "failed" and "check" not in b  # it broke what a had mended
    assert {c["name"]: c["status"] for c in res["checks"]} == {"adds": "pass", "check of a": "pass"}
    assert [h["verdict"] for h in res["levels"] if h["role"] == "check"] == ["fail"]
    assert worktrees(repo) == 1


def test_a_green_check_means_that_nothing_is_done(tmp_path: Path) -> None:
    repo = project(tmp_path)
    (repo / "a.txt").write_text("a\n")
    (repo / "probe.sh").write_text("test -e a.txt || exit 1\necho nothing to see\n")
    with FakeModel(rules(("DO-b", B))) as fake:
        lad = ladder(fake, repo, tmp_path, allow=ALLOW)
        res = go(lad, tmp_path, [task("a", **IT)])
        assert not fake.bodies
        both = go(lad, tmp_path, [task("a", **IT), task("b", depends_on=["a"])])
    (t,) = res["tasks"]
    assert (res["status"], t["status"], t["no_change_class"]) == ("no_change",) * 2 + (
        "already_green",
    )
    assert t["check"] == {"command": PROBE, "before": "green", "after": "green"}
    assert (t["attempts"], t["error"], t["levels_tried"]) == (0, "", [])
    # A tool that does not run and exits 0 looks the same: only its output tells.
    (said,) = [n for n in res["notices"] if "task a" in n]
    assert "does not really run here" in said and "nothing to see" in said
    # The command says that nothing is to do: no review is wanted for that, as for a worker's word.
    assert both["status"] == "ok" and statuses(both) == {"a": "no_change", "b": "ok"}


def test_a_check_that_stays_red_fails_the_task(tmp_path: Path) -> None:
    repo = project(tmp_path)
    with FakeModel(rules(("DO-a", B))) as fake:
        lad = ladder(fake, repo, tmp_path, allow=ALLOW, cascade={"max_rounds": 1})
        res = go(lad, tmp_path, [task("a", **IT), task("b", depends_on=["a"], **IT)])
    a, b = res["tasks"]
    assert (res["status"], a["status"], b["status"]) == ("failed", "failed", "skipped")
    assert a["check"] == {"command": PROBE, "before": "red", "after": "red"}
    assert b["check"] == {"command": PROBE, "before": "", "after": ""} and not res["diff"]


@pytest.mark.parametrize(
    ("check", "why"),
    [
        ("make x", "an object"),
        ({}, "needs a command"),
        ({"command": " "}, "needs a command"),
        ({"command": "true", "name": "x"}, "unknown fields: name"),
        ({"command": "true", "cwd": "../x"}, "cwd must be a folder of the project"),
        ({"command": "true", "timeout_s": 0}, "timeout_s"),
        # these need the project and its rules
        ({"command": "true", "cwd": "gone"}, "gone is no folder of the project"),
        ({"command": "sh other.sh"}, "--allow"),
        ({"command": "sudo true"}, "denied"),
    ],
)
def test_a_bad_check_is_a_usage_error_before_any_work(tmp_path: Path, check: Any, why: str) -> None:
    with FakeModel(rules()) as fake:
        lad = ladder(fake, project(tmp_path), tmp_path, allow=ALLOW)
        res = go(lad, tmp_path, [task("a", check=check)])
    assert res["exit_code"] == 2 and why in res["error"] and "check" in res["error"], res["error"]
    assert not fake.bodies


@pytest.mark.parametrize(
    ("own", "projects", "more", "same"),
    [
        ("make test", "make -f Makefile test", "", True),
        ("make  --file=Makefile test X=1", "make test X=1", "", True),
        ("sh  a.sh -q", "sh a.sh -q", "", True),
        ("make test", "make -f Makefile test", "GNUmakefile", False),  # make takes that one
        ("make test", "make -f Other test", "", False),
        ("make -C sub -f Makefile test", "make -C sub test", "", False),
        ("make test", "make test lint", "", False),
        ("./x", "x", "", False),
        ("sh 'a  b'", "sh 'a b'", "", False),
    ],
)
def test_two_spellings_of_one_command(
    tmp_path: Path, own: str, projects: str, more: str, same: bool
) -> None:
    for name in filter(None, ("Makefile", more)):
        (tmp_path / name).touch()
    check = Check("tests", projects)
    assert the_projects(Check("own", own), [check], tmp_path) == (check if same else None)


def test_the_projects_check_in_another_spelling_may_be_red_too(tmp_path: Path) -> None:
    repo = project(tmp_path, BAD)
    (repo / "Makefile").write_text(f"adds:\n\t{CHECK}\n")
    (repo / ".llm-gate/checks.yaml").write_text("checks: {adds: make -f Makefile adds}\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "make")
    allow = ("bash:make adds", "bash:make -f Makefile adds")
    with FakeModel(rules(("DO-a", tools(FIX)))) as fake:
        lad = ladder(fake, repo, tmp_path, fix_baseline=False, allow=allow)
        res = go(lad, tmp_path, [task("a", check={"command": "make adds"})])
    assert (res["status"], statuses(res)) == ("ok", {"a": "ok"}), res["error"]
    assert [(c["name"], c["status"]) for c in res["checks"]] == [("adds", "pass")]
    assert res["tasks"][0]["check"] == {"command": "make adds", "before": "red", "after": "green"}


@pytest.mark.parametrize("mended", [True, False])
def test_the_projects_check_may_be_red_when_it_is_that_of_a_task(
    tmp_path: Path, mended: bool
) -> None:
    repo = project(tmp_path, BAD)
    script = rules(("DO-b", B), ("DO-a", tools(FIX) if mended else A))
    with FakeModel(script) as fake:
        lad = ladder(fake, repo, tmp_path, fix_baseline=False, cascade={"max_rounds": 1})
        res = go(lad, tmp_path, [task("b"), task("a", check={"command": CHECK})])
        first = str(fake.bodies[0]["messages"][-1]["content"])
    assert statuses(res) == {"b": "ok", "a": "ok" if mended else "failed"}
    assert res["status"] == ("ok" if mended else "failed")
    assert res["baseline"][0]["status"] == "fail" and "fail before any work" not in first
    # One row: it is the project's own check, and the last word on it is said.
    assert [(c["name"], c["status"]) for c in res["checks"]] == [
        ("adds", "pass" if mended else "fail")
    ]


def test_a_mend_that_waits_for_the_owner_leaves_the_check_red(tmp_path: Path) -> None:
    repo = project(tmp_path, BAD)
    protect(repo, 'owner_review: ["calc.py"]\n')
    with FakeModel(rules(("DO-a", tools(FIX)), ("DO-b", B))) as fake:
        lad = ladder(fake, repo, tmp_path, fix_baseline=False)
        res = go(lad, tmp_path, [task("a", check={"command": CHECK}), task("b")], branch="n")
    assert statuses(res) == {"a": "owner_review", "b": "ok"}  # and no task to mend it again
    assert (res["status"], res["owner_review"]["rest"]) == ("owner_review", "ok")
    assert res["checks"][0]["status"] == "fail" and res["branch"]["checks"] == "fail"


def test_the_check_runs_with_the_other_changes_of_the_wave_too(tmp_path: Path) -> None:
    repo = project(tmp_path)
    alone = {"check": {"command": "test -e b.txt -a ! -e a.txt"}}
    with FakeModel(rules(("DO-a", A), ("DO-b", B))) as fake:
        lad = ladder(fake, repo, tmp_path, allow=ALLOW, parallel=2, cascade={"max_rounds": 1})
        two = [task("a", files=["a.txt"]), task("b", files=["b.txt"], **alone)]
        res = go(lad, tmp_path, two)
    assert statuses(res) == {"a": "ok", "b": "failed"} and res["tasks"][1]["attempts"] == 2


@pytest.mark.parametrize("own", [CHECK, PYTEST], ids=["a command", "the project's tests"])
@pytest.mark.parametrize(
    ("change", "proof", "status"), [(RIGHT, "proved", "ok"), (BLIND, "not_red", "failed")]
)
def test_the_check_does_not_replace_the_proof(
    tmp_path: Path, own: str, change: Reply, proof: str, status: str
) -> None:
    """The check is red on the old code anyhow: that proves nothing about the new test."""
    repo = project(tmp_path, BAD, checks=PYTEST)
    (repo / "tests").mkdir()
    old = OLD_TEST.replace("add(0, 0) == 0", "add(1, 1) == 2") if own == PYTEST else OLD_TEST
    (repo / "tests" / "test_old.py").write_text(old)
    with FakeModel(rules(("DO-a", change))) as fake:
        lad = ladder(fake, repo, tmp_path, allow=("bash:*",), fix_baseline=False, reproduce=True)
        (t,) = go(lad, tmp_path, [task("a", check={"command": own})])["tasks"]
    assert (t["status"], t["proof"]["status"], t["check"]["after"]) == (status, proof, "green")
    assert t["proof"]["tests"] == ([f"{NEW}::test_sum"] if proof == "proved" else [])


def test_the_class_has_words_and_stands_in_the_docs() -> None:
    doc = (Path(__file__).parents[1] / "docs" / "LADDER.md").read_text(encoding="utf-8")
    assert all(f"| `{c}` |" in doc for c in NO_CHANGE_CLASS)

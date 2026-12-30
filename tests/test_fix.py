# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate fix "…"``: the words of a person → one task for the ladder, shown and run
(docs/CODING-AGENT.md §12)."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, Reply, text, tools
from test_cascade import BAD, FIX, _env, make_repo  # noqa: F401 — autouse fixture
from test_ladder import rules, worktrees
from test_ladder_night import git
from test_preflight import everything
from test_reproduce import BLIND, NEW, OLD_TEST, PYTEST, RIGHT

from llm_gate.agent.preflight import NOT_READY
from llm_gate.config import PACKAGE_DEFAULTS
from llm_gate.gateway.__main__ import main

WORDS = "adding 1 and 2 gives -1"
RED, GREEN = "sh red.sh", "sh green.sh"


class Site:
    """A project whose add() is wrong, and whose old tests do not see it."""

    def __init__(self, repo: Path, fake: FakeModel, capsys: Any) -> None:
        self.repo, self.fake, self.capsys = repo, fake, capsys

    def fix(self, *argv: str, reply: Reply | None = None) -> tuple[int, str]:
        self.fake.script = rules(("complaint", reply or tools(FIX)))
        code = main(["fix", *argv])
        return code, self.capsys.readouterr().out

    def plan(self, *argv: str) -> dict[str, Any]:
        code, out = self.fix(*argv, "--plan-only", "--output", "json")
        got = json.loads(out)
        assert (code, got["status"], got["exit_code"]) == (0, "planned", 0)
        assert self.fake.bodies == [] and worktrees(self.repo) == 1
        fix: dict[str, Any] = got["fix"]
        return fix


@pytest.fixture
def site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> Iterator[Site]:
    repo = make_repo(tmp_path / "proj", BAD, checks=PYTEST)
    allow = {"allow": {"bash": [PYTEST, "sh red.sh", "sh green.sh"]}}
    (repo / ".llm-gate" / "permissions.yaml").write_text(json.dumps(allow))
    (repo / "tests").mkdir()
    (repo / "tests" / "test_old.py").write_text(OLD_TEST)
    ran = f"echo $0 >> {tmp_path}/ran\n"
    (repo / "red.sh").write_text(f"{ran}grep -q 'a + b' calc.py\n")
    (repo / "green.sh").write_text(ran)
    (repo / "closed.sh").write_text(f"{ran}exit 1\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "tests")
    conf = tmp_path / "site"
    conf.mkdir()
    cascade = {
        "privacy": {"projects": {str(repo): "private"}},
        "models": {"fast": "fast", "deep": ""},
        "max_rounds": 1,
    }
    (conf / "agent.yaml").write_text(json.dumps({"cascade": cascade}))
    monkeypatch.setenv("LLM_GATE_CONFIG_ROOT", f"{PACKAGE_DEFAULTS}:{conf}")
    monkeypatch.setattr(
        "llm_gate.agent.supervisor.run_child", lambda *_a, **_k: pytest.fail("Claude was called")
    )
    monkeypatch.chdir(repo)
    with FakeModel(rules()) as fake:
        fake.served = ["fast"]
        monkeypatch.setenv("LLM_GATE_URL", fake.url)
        yield Site(repo, fake, capsys)


def test_the_words_become_one_task_that_has_to_show_the_fault(site: Site) -> None:
    fix = site.plan(*WORDS.split())
    task = fix["task"]
    assert task["reproduce"] is True and WORDS in task["instruction"]
    assert "complaint" in task["instruction"] and "check" not in task
    assert fix["check_tried"] == []

    more = ("--no-reproduce", "--may-change-tests", "--check", RED)
    places = ("--file", "calc.py:add", "--file", "calc.py:1-2", "--file", "red.sh")
    fix = site.plan(WORDS, *more, *places)
    task = fix["task"]
    assert (task["reproduce"], task["may_change_tests"]) == (False, True)
    assert task["check"] == {"command": RED}
    assert task["focus"] == [
        {"file": "calc.py", "symbol": "add"},
        {"file": "calc.py", "lines": "1-2"},
    ]
    assert task["files"] == ["calc.py", "red.sh"]
    assert [(c["command"], c["status"], c["used"]) for c in fix["check_tried"]] == [
        (RED, "red", True)
    ]


def test_a_quoted_command_is_the_check_only_when_it_is_red(site: Site, tmp_path: Path) -> None:
    fix = site.plan(f"`{GREEN}` is fine, `add`, `sort order` and `add()` are not, `{RED}` fails")
    assert fix["task"]["check"] == {"command": RED}
    assert [(c["command"], c["status"], c["used"]) for c in fix["check_tried"]] == [
        (GREEN, "green", False),
        (RED, "red", True),
    ]
    assert (tmp_path / "ran").read_text().split() == ["green.sh", "red.sh"]

    code, out = site.fix(f"`{GREEN}` fails", "--plan-only")
    assert code == 0 and f"`{GREEN}` passes now; the fix will be judged by a new test" in out

    (tmp_path / "ran").unlink()
    fix = site.plan("`sh closed.sh` fails")  # no rule allows it
    assert "check" not in fix["task"] and not (tmp_path / "ran").exists()
    assert [c["status"] for c in fix["check_tried"]] == ["refused"]


def test_plan_only_shows_the_task_and_leaves_all_as_it_was(site: Site) -> None:
    before = everything(site.repo / "calc.py", site.repo / "tests", site.repo / ".llm-gate")
    state = (git(site.repo, "status", "--porcelain"), git(site.repo, "for-each-ref"))
    code, out = site.fix(WORDS, "--check", RED, "--plan-only")
    assert code == 0 and site.fake.bodies == []
    assert WORDS in out and f"`{RED}`, red now" in out and "fix/adding-1-and-2-gives-1-" in out
    assert everything(site.repo / "calc.py", site.repo / "tests", site.repo / ".llm-gate") == before
    assert (git(site.repo, "status", "--porcelain"), git(site.repo, "for-each-ref")) == state
    assert worktrees(site.repo) == 1


@pytest.mark.parametrize("dirty", [False, True])
def test_a_right_fix_ends_with_its_proof_and_how_to_take_it(site: Site, dirty: bool) -> None:
    if dirty:  # the branch then begins with this change, which no merge would take
        (site.repo / "tests" / "test_old.py").write_text(OLD_TEST + "\n# mine\n")
    code, out = site.fix(WORDS, "--check", RED, "--branch", "mend", reply=RIGHT)
    assert code == 0, out
    assert "Mended" in out and f"{NEW}::test_sum" in out and "fails on the old code" in out
    assert f"`{RED}` was red and is green" in out
    assert "2 files (+6 -1): calc.py, tests/test_new.py" in out
    assert (site.repo / "calc.py").read_text() == BAD  # nothing without --apply
    look, take = (
        next(x.split(":", 1)[1] for x in out.splitlines() if x.strip().startswith(f"{k}:"))
        for k in ("look", "take")
    )
    assert "test_old" not in sh(site.repo, look) and "test_sum" in sh(site.repo, look)
    sh(site.repo, take)
    assert "a + b" in (site.repo / "calc.py").read_text() and (site.repo / NEW).exists()


def sh(repo: Path, line: str) -> str:
    r = subprocess.run(["sh", "-c", line], cwd=repo, capture_output=True, text=True, check=False)
    assert r.returncode == 0, r.stderr
    return r.stdout


def test_apply_puts_a_good_change_into_the_checkout(site: Site) -> None:
    code, out = site.fix(WORDS, "--apply", reply=RIGHT)
    assert code == 0 and "working tree" in out and "take:" not in out
    assert "a + b" in (site.repo / "calc.py").read_text()


def test_a_fix_that_shows_no_fault_is_not_taken(site: Site) -> None:
    code, out = site.fix(WORDS, reply=BLIND)
    assert code == 1 and "Not mended" in out
    assert "it wrote no test that fails on the old code" in out and "--file" in out
    assert "take:" not in out


def test_a_test_in_the_way_is_named_with_the_switch(site: Site) -> None:
    (site.repo / "tests" / "test_old.py").write_text(
        OLD_TEST.replace("add(0, 0) == 0", "add(3, 1) == 2")
    )
    (site.repo / ".llm-gate" / "protected.yaml").write_text('append_only: ["tests/**"]\n')
    final = "WRONG TEST: tests/test_old.py::test_zero — it asks for the fault"
    site.fake.script = lambda body, _: (
        tools(FIX) if body["messages"][-1]["role"] == "user" else text(final)
    )
    code = main(["fix", WORDS])
    out = site.capsys.readouterr().out
    assert code == 1 and "tests/test_old.py::test_zero" in out and "--may-change-tests" in out


def test_json_is_the_result_of_the_ladder_and_the_task(site: Site) -> None:
    code, out = site.fix(f"`{RED}` fails", "--output", "json", reply=RIGHT)
    got = json.loads(out)
    assert code == 0 and (got["kind"], got["schema"], got["status"]) == ("ladder", 1, "ok")
    assert got["tasks"][0]["check"]["after"] == "green" and got["branch"]["written"]
    assert set(got["fix"]) == {"task", "check_tried"}
    assert got["fix"]["task"]["check"] == {"command": RED}


def test_what_would_stop_the_run_stops_it_before_any_model(site: Site) -> None:
    code, out = site.fix(WORDS, "--check", "sh closed.sh")
    assert code == NOT_READY and "FAIL    check of fix: sh closed.sh" in out
    assert "permissions.yaml" in out  # there is no --allow here
    code, out = site.fix(WORDS, "--file", "gone.py:f", "--output", "json")
    got = json.loads(out)
    assert (code, got["kind"], got["status"]) == (NOT_READY, "preflight", "not_ready")
    assert got["fix"]["task"]["focus"] and site.fake.bodies == []


@pytest.mark.parametrize("wrong", [[" "], [WORDS, "--file", "gone.py"], [WORDS, "--max-usd", "-1"]])
def test_a_line_that_cannot_be_meant_is_a_usage_error(site: Site, wrong: list[str]) -> None:
    code, out = site.fix(*wrong, "--output", "json")
    assert code == 2 and json.loads(out)["stop_reason"] == "usage"


def test_link_reaches_the_ladder(site: Site) -> None:
    code, out = site.fix(WORDS, "--link", "no/such/folder", "--output", "json")
    assert code != 0 and "no/such/folder" in out and site.fake.bodies == []


def test_the_help_lists_the_command(capsys: Any) -> None:
    assert main(["--help"]) == 0 and "llm-gate fix" in capsys.readouterr().out

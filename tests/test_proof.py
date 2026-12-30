# SPDX-License-Identifier: AGPL-3.0-or-later
"""A new test proves a repair only when it fails on the code before it."""

from __future__ import annotations

import json
import shlex
import sys
import time
from pathlib import Path
from typing import Any

import pytest
from test_cascade import BAD, GOOD, _env, make_repo  # noqa: F401 — _env is an autouse fixture
from test_ladder import worktrees

from llm_gate import paths
from llm_gate.agent import proof
from llm_gate.agent.checks import Check, run_checks
from llm_gate.agent.permissions import Policy
from llm_gate.agent.proof import Proof, prove
from llm_gate.agent.workspace import Worktree, snapshot

PYTEST = Check("tests", f"{shlex.quote(sys.executable)} -m pytest -q -p no:cacheprovider", 60)
OLD_TEST = "from calc import add\n\n\ndef test_zero():\n    assert add(0, 0) == 0\n"
CATCHES = "from calc import add\n\n\ndef test_sum():\n    assert add(1, 2) == 3\n"
MISSES = "from calc import add\n\n\ndef test_none():\n    assert add(2, 0) == 2\n"
NEEDS_NEW = "from fresh import two\n\n\ndef test_two():\n    assert two() == 2\n"
NEEDS_NEW_INSIDE = "def test_two():\n    from fresh import two\n\n    assert two() == 2\n"
NEEDS_FIXTURE = "def test_two(no_such_fixture):\n    assert no_such_fixture\n"
NEW = "tests/test_new.py"
OLD = "tests/test_old.py"
FRESH = "def two():\n    return 2\n"


def write(root: Path, files: dict[str, str]) -> str:
    for name, content in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(content)
    return snapshot(root)


def proved(
    tmp_path: Path,
    change: dict[str, str],
    *checks: Check,
    old: dict[str, str] | None = None,
    timeout_s: float | None = None,
    **kw: Any,
) -> Proof:
    """The proof of ``change`` to a project whose add() is wrong."""
    repo = make_repo(tmp_path / "proj", BAD, checks=None)
    before = write(repo, {OLD: OLD_TEST, **(old or {})})
    after = write(repo, change)
    policy = Policy(repo)
    policy.grant("bash", "*")
    policy.forbid("bash", "forbidden")
    out = prove(
        repo, before, after, checks or (PYTEST,), policy, links=[], timeout_s=timeout_s, **kw
    )
    assert worktrees(repo) == 1 and not list((paths.state_root() / "agent/worktrees").iterdir())
    assert snapshot(repo) == after
    return out


@pytest.mark.parametrize(
    ("change", "status", "tests"),
    [
        pytest.param({NEW: CATCHES}, "proved", [f"{NEW}::test_sum"], id="it catches the fault"),
        pytest.param({NEW: MISSES}, "not_red", [], id="it passes with the fault"),
        pytest.param({NEW: NEEDS_NEW, "fresh.py": FRESH}, "cannot_run", [], id="new module"),
        pytest.param(
            {NEW: NEEDS_NEW_INSIDE, "fresh.py": FRESH}, "cannot_run", [], id="new module inside"
        ),
        pytest.param({NEW: NEEDS_FIXTURE}, "cannot_run", [], id="no fixture"),
        pytest.param(
            {NEW: MISSES, "tests/conftest.py": "import calc\n\ncalc.add = lambda a, b: 9\n"},
            "red_elsewhere",
            [],
            id="a new helper breaks an old test",
        ),
        pytest.param(
            {
                NEW: "from helper import WANT\n" + CATCHES.replace("3", "WANT"),
                "tests/helper.py": "WANT = 3\n",
            },
            "proved",
            [f"{NEW}::test_sum"],
            id="it uses a new helper",
        ),
    ],
)
def test_what_a_new_test_file_proves(
    tmp_path: Path, change: dict[str, str], status: str, tests: list[str]
) -> None:
    if status == "red_elsewhere":  # the new test itself passes with that helper
        change = {**change, NEW: "def test_nothing():\n    assert True\n"}
    got = proved(tmp_path, {"calc.py": GOOD, **change})
    assert (got.status, got.tests, got.error) == (status, tests, "")
    assert got.new_tests == [NEW] and got.red_before is (status != "not_red")


def test_a_generated_test_is_no_new_test(tmp_path: Path) -> None:
    (tmp_path / "state/agent/worktrees").mkdir(parents=True)
    got = proved(tmp_path, {"calc.py": GOOD, NEW: CATCHES}, generated=lambda n: n == NEW)
    assert (got.status, got.new_tests) == ("no_new_tests", [])


def test_the_old_code_is_generated_again(tmp_path: Path) -> None:
    """Before the checks, on the old code with the new tests, and not on the old code alone."""
    seen: list[tuple[str, bool]] = []

    def prepare(wt: Worktree, _deadline: float) -> None:
        seen.append(((wt.path / "calc.py").read_text(), (wt.path / NEW).exists()))
        (wt.path / "calc.py").write_text(GOOD)

    change = {"calc.py": GOOD, NEW: CATCHES}
    assert proved(tmp_path, change, prepare=prepare).status == "not_red"
    assert seen == [(BAD, True)]


@pytest.mark.parametrize(
    "change",
    [
        pytest.param({}, id="only the code"),
        pytest.param({OLD: OLD_TEST + CATCHES}, id="an old test file is changed"),
        pytest.param({"tests/helper.py": "WANT = 3\n"}, id="a helper without tests"),
        pytest.param({"tests/test_data.py": "WANT = 3\n"}, id="a test file without tests"),
    ],
)
def test_without_a_new_test_nothing_is_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, change: dict[str, str]
) -> None:
    (tmp_path / "state/agent/worktrees").mkdir(parents=True)

    def never(*_: object, **__: object) -> None:
        raise AssertionError("a check was run")

    monkeypatch.setattr(proof, "run_checks", never)
    got = proved(tmp_path, {"calc.py": GOOD, **change})
    assert (got.status, got.new_tests, got.red_before) == ("no_new_tests", [], False)


RED_ALREADY = {"tests/test_red.py": "def test_red():\n    assert False\n"}


@pytest.mark.parametrize(
    ("new", "status"), [(CATCHES, "proved"), (MISSES, "error"), (NEEDS_NEW, "error")]
)
def test_checks_that_were_red_already_count_only_with_a_failing_new_test(
    tmp_path: Path, new: str, status: str
) -> None:
    got = proved(tmp_path, {NEW: new}, old=RED_ALREADY)
    assert got.status == status and got.red_before
    assert ("red before any change: tests (fail)" in got.error) is (status == "error")


@pytest.mark.parametrize(
    ("name", "says", "status"),
    [
        ("acceptance", "wrong sum", "proved"),
        ("lint", "wrong sum", "red_elsewhere"),
        ("all", "Found 1 error in 1 file (checked 3 source files)", "red_elsewhere"),
        ("all", "FAIL example/calc [build failed]", "cannot_run"),
    ],
)
def test_a_red_check_that_names_no_test(tmp_path: Path, name: str, says: str, status: str) -> None:
    script = {"check.sh": f"test ! -e {NEW} && exit\necho '{says}'\nexit 1\n"}
    got = proved(tmp_path, {NEW: CATCHES}, Check(name, "sh check.sh", 30), old=script)
    assert (got.status, got.tests, got.red_before) == (status, [], True)


def test_the_old_code_is_run_alone_only_when_the_new_test_is_not_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen: list[int] = []

    def counted(checks: list[Check], *a: object, **kw: object) -> object:
        seen.append(len(checks))
        return run_checks(checks, *a, **kw)  # type: ignore[arg-type]

    monkeypatch.setattr(proof, "run_checks", counted)
    proved(tmp_path / "a", {NEW: CATCHES}, PYTEST, Check("fine", "true", 30))
    assert seen == [2]
    proved(tmp_path / "b", {NEW: NEEDS_NEW}, PYTEST, Check("fine", "true", 30))
    assert seen == [2, 2, 1]


@pytest.mark.parametrize("own", [True, False])
def test_a_check_that_takes_too_long_is_an_error_and_leaves_nothing(
    tmp_path: Path, own: bool
) -> None:
    left = tmp_path / "left"
    script = {"slow.sh": f"(sleep 3; touch {left}) &\nsleep 30\n"}
    slow = Check("slow", "sh slow.sh", 1 if own else 60)
    started = time.monotonic()
    got = proved(tmp_path, {NEW: CATCHES}, slow, old=script, timeout_s=None if own else 1)
    assert got.status == "error" and "slow (timeout)" in got.error
    assert got.seconds < 20 and not got.red_before
    time.sleep(max(0.0, started + 5 - time.monotonic()))
    assert not left.exists()


def test_a_check_that_the_rules_refuse_is_an_error(tmp_path: Path) -> None:
    got = proved(tmp_path, {NEW: CATCHES}, Check("publish", "forbidden now", 30))
    assert got.status == "error" and "publish (refused)" in got.error


def test_the_worktree_is_gone_after_an_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken(*_: object, **__: object) -> None:
        raise OSError("no more room")

    monkeypatch.setattr(proof, "run_checks", broken)
    got = proved(tmp_path, {NEW: CATCHES})  # looks for worktrees itself
    assert (got.status, got.error) == ("error", "no more room")


def test_installed_folders_are_linked(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", BAD, checks=None)
    before = write(repo, {".gitignore": ".venv/\n", "look.sh": "test -e .venv/lib.txt\n"})
    (repo / ".venv").mkdir()
    (repo / ".venv" / "lib.txt").write_text("x\n")
    after = write(repo, {NEW: CATCHES})
    policy = Policy(repo)
    policy.grant("bash", "*")
    check = Check("linked", "sh look.sh", 30)
    got = prove(repo, before, after, [check], policy, links=[".venv"])
    assert (got.status, got.error) == ("not_red", "")
    assert (repo / ".venv" / "lib.txt").exists()


def test_the_result_as_a_dictionary() -> None:
    got = Proof("proved", [NEW], True, [f"{NEW}::test_sum"], seconds=1.5).to_dict()
    assert json.loads(json.dumps(got)) == {
        "status": "proved",
        "new_tests": [NEW],
        "red_before": True,
        "tests": [f"{NEW}::test_sum"],
        "error": "",
        "seconds": 1.5,
    }

# SPDX-License-Identifier: AGPL-3.0-or-later
"""A task that cannot be done because an existing test stands in its way (docs/LADDER.md §3).

A worker may not change the tests that a project protects. When one of them is written so that
every right change breaks it, more rounds are of no use. The worker says so with a line
``WRONG TEST: file::name — why``; here is told whether that may be believed. Whether the test is
really wrong is not judged: the caller of the ladder decides that.
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

from llm_gate.agent import plainfile
from llm_gate.agent.checks import CheckResult
from llm_gate.agent.proof import is_test_file, no_test_ran
from llm_gate.agent.testguard import WRONG_TEST_LINE, failing_tests, readable, wrong_test_rows
from llm_gate.agent.workspace import file_at, git

#: What the worker of a task is told when existing tests are protected.
GUARDED = (
    "Existing tests are protected in this project. If this task cannot be done without changing "
    "one, do not work around it (no hiding of text from the tests, no aria-hidden tricks, no "
    "special cases for a test): stop, leave your change in the files so that the checks show it, "
    "and end your final answer with one line for each such test, exactly in this form:\n"
    f"{WRONG_TEST_LINE}"
)
#: The same for a task with ``may_change_tests``.
MAY_CHANGE = (
    "You may change existing tests where the task needs it; change as little as possible and say "
    "which and why."
)
#: Between the head and the tail of an output that was too long (:func:`.stubs.cut_mark`).
_CUT = re.compile(r"^… \[\d+ characters cut\] …$", re.MULTILINE)


def files_now(root: Path) -> list[str]:
    """The files of a working tree, new ones too, without the ignored ones."""
    names = git(root, "ls-files", "-co", "--exclude-standard", "-z").stdout.split("\0")
    return [n for n in dict.fromkeys(names) if n]


def files_at(root: Path, tree: str) -> set[str]:
    names = git(root, "ls-tree", "-r", "-z", "--name-only", tree).stdout.split("\0")
    return {n for n in names if n}


def _existing(said: str, before: Collection[str], new: Collection[str]) -> str:
    """The file that a worker means, as it was there before the task; ``""`` = there was none.
    A runner that works in a folder of the project names its files from there."""
    name = posixpath.normpath(said)
    if name in before:
        return name
    if name in new:
        return ""
    ends = [n for n in (*before, *new) if n.endswith(f"/{name}")]
    return ends[0] if len(ends) == 1 and ends[0] in before else ""


def claims(
    final: str, before: Collection[str], new: Collection[str], closed: Callable[[str], bool]
) -> list[dict[str, Any]]:
    """The tests that a worker's last reply calls wrong and that it could not change: in a test
    file that was there ``before`` the task (``new``: the files that the task added) and that is
    ``closed`` to it."""
    out = []
    for said, test, why in wrong_test_rows(final):
        file = _existing(said, before, new)
        if file and is_test_file(file) and closed(file):
            out.append({"file": file, "test": test, "why": why, "seen_failing": None})
    return out


def _seen(file: str, test: str, r: CheckResult, *texts: Mapping[str, str]) -> bool | None:
    """Does a red check name the test as failing? ``None`` = its output does not tell."""
    named = {k for t in texts for k in failing_tests(r.output, t)}
    bare = test.rpartition(" > ")[2]
    if not named.isdisjoint((file, n) for n in (bare, bare.partition("[")[0].rpartition("::")[2])):
        return True
    if (named and not _CUT.search(r.output)) or (not named and no_test_ran(r)):
        return False
    return None


def blocked_by(
    root: Path, tree: str, final: str, results: Sequence[CheckResult], closed: Callable[[str], bool]
) -> list[dict[str, Any]]:
    """The :func:`claims` after a round with red checks, without the tests that are seen not to
    fail. ``root``: the worktree of the task; ``tree``: its state before the task."""
    red = [r for r in results if r.status == "fail"]
    if not red or not wrong_test_rows(final):
        return []
    before = files_at(root, tree)
    now = files_now(root)
    if not (found := claims(final, before, set(now) - before, closed)):
        return []
    texts = {n: plainfile.text(root, n) for n in now if readable(n) and is_test_file(n)}
    old = {
        c["file"]: (file_at(root, tree, c["file"]) or b"").decode("utf-8", "replace") for c in found
    }
    out = []
    for c in found:
        seen = [_seen(c["file"], c["test"], r, texts, old) for r in red]
        if True in seen or None in seen:
            out.append({**c, "seen_failing": True if True in seen else None})
    return out


def in_words(found: Sequence[Mapping[str, Any]]) -> str:
    """The error of a task that such tests stopped."""
    listed = ", ".join(dict.fromkeys(f"{c['file']}::{c['test']}" for c in found))
    return f"the task needs existing tests changed: {listed}"


__all__ = [
    "GUARDED",
    "MAY_CHANGE",
    "blocked_by",
    "claims",
    "files_at",
    "files_now",
    "in_words",
]

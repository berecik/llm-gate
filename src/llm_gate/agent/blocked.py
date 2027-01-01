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
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from llm_gate.agent import plainfile
from llm_gate.agent.checks import CheckResult
from llm_gate.agent.proof import is_test_file, no_test_ran
from llm_gate.agent.testguard import (
    WRONG_TEST_LINE,
    failing_tests,
    read_tests,
    readable,
    wrong_test_rows,
)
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
    """The file that a worker or a runner means, as it was there before the task; ``""`` = there
    was none. A runner that works in a folder of the project names its files from there."""
    name = re.sub(r"^(?:\.\./)+", "", posixpath.normpath(said))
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


def _tests_of(root: Path, names: Iterable[str]) -> dict[str, str]:
    return {n: plainfile.text(root, n) for n in names if readable(n) and is_test_file(n)}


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
    texts = _tests_of(root, now)
    old = {
        c["file"]: (file_at(root, tree, c["file"]) or b"").decode("utf-8", "replace") for c in found
    }
    out = []
    for c in found:
        seen = [_seen(c["file"], c["test"], r, texts, old) for r in red]
        if True in seen or None in seen:
            out.append({**c, "seen_failing": True if True in seen else None})
    return out


#: `test.each(…)("adds %i")`, `` test(`shows ${name}`) ``.
_MAKES_NAMES = re.compile(
    r"\.(?:each|for)\b\s*[(`<]|\b(?:test|it)(?:\.\w+)*\s*\(\s*(?:`[^`]*\$\{|\w)"
)


def _has(text: str, file: str, test: str) -> bool:
    """Is there such a test in the file? One that nobody can read may have it, and so may one
    that makes names while it runs."""
    try:
        names = set(read_tests(file, text).tests)
    except (ValueError, RecursionError):
        return True
    if not names or _MAKES_NAMES.search(text):
        return True
    bare = test.rpartition(" > ")[2]
    return not names.isdisjoint((test, bare, bare.partition("[")[0].rpartition("::")[2]))


def had(root: Path, tree: str, file: str, test: str) -> bool:
    """Was there such a test in this state of the project, as far as can be told?"""
    old = file_at(root, tree, file)
    return old is not None and _has(old.decode("utf-8", "replace"), file, test)


def claims_now(
    root: Path, final: str, results: Sequence[CheckResult]
) -> list[tuple[str, str, bool | None]]:
    """The tests that a worker's last reply calls wrong, as it names them, and whether each fails
    now; ``None`` = the output does not tell. The red checks that name a test's file in their
    command are asked, or all of them when none does; a check of that file alone that is green
    answers for its tests. A test that is not there does not fail, however little of the output
    is left."""
    if not (rows := wrong_test_rows(final)):
        return []
    now = files_now(root)
    texts = _tests_of(root, now)
    out: list[tuple[str, str, bool | None]] = []
    for said, test, _ in rows:
        file = _existing(said, now, ())
        own = [r for r in results if file and file in re.split(r"[\s=]+", r.command)]
        red = [r for r in own or results if not r.ok]
        there = file and _has(texts.get(file) or plainfile.text(root, file), file, test)
        seen = [_seen(file, test, r, texts) for r in red] if there else []
        out.append((said, test, True if True in seen else None if None in seen else False))
    return out


def told_back(root: Path, passing: Collection[str], results: Sequence[CheckResult]) -> str:
    """What a worker hears that calls tests wrong which do not fail."""
    red = [r for r in results if not r.ok]
    texts = _tests_of(root, files_now(root))
    named = dict.fromkeys(f"{f}::{n}" for r in red for f, n in failing_tests(r.output, texts))
    failing = ", ".join([*named][:10]) or ", ".join(r.name for r in red) or "none"
    return (
        f"You call these tests wrong, but they do not fail now: {', '.join(passing)}. "
        f"The failing ones are: {failing}. So go on with the task and mend what does fail."
    )


def in_words(found: Sequence[Mapping[str, Any]]) -> str:
    """The error of a task that such tests stopped."""
    listed = ", ".join(dict.fromkeys(f"{c['file']}::{c['test']}" for c in found))
    return f"the task needs existing tests changed: {listed}"


__all__ = [
    "GUARDED",
    "MAY_CHANGE",
    "blocked_by",
    "claims",
    "claims_now",
    "files_at",
    "files_now",
    "had",
    "in_words",
    "told_back",
]

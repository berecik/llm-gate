# SPDX-License-Identifier: AGPL-3.0-or-later
"""A builder's change of a unit test that an earlier piece brought (docs/NEW-PROJECT.md §4).

Such a test may have to change: its query was wide, and the new feature adds a second control
that it finds. It may not become less. So the change is kept only with a proof: the test failed
with the new work, the changed one holds as much (:func:`.testguard.weakened`), and it is green on
the code before that work too. That it is green after it is what the checks of the piece say.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping

from llm_gate.agent.checks import CheckResult
from llm_gate.agent.ladder import _only_adds
from llm_gate.agent.proof import _NOT_RUN
from llm_gate.agent.testguard import failing_tests, read_tests, readable, weakened

#: Runs the unit tests with these files in place of its own.
Run = Callable[[Mapping[str, str]], CheckResult]

_IMPORT = re.compile(
    r"^import\b[^;'\"]*(?:from\s*)?[\"'][^\"'\n]*[\"'];?[ \t]*\n"
    r"|^(?:from\s+\S+\s+)?import\s+(?:\([^)]*\)|[^\n]*)\n",
    re.MULTILINE,
)
ADVICE = (
    "A unit test that is there may change only when it fails because its query finds the new work "
    "too, and then only that query, narrowed to its form or row. Put the old tests back as they "
    "were, and new tests into a new file"
)


def holds_tests(name: str, text: str) -> bool:
    if not readable(name):
        return False
    try:
        return bool(read_tests(name, text).tests)
    except (ValueError, RecursionError):
        return False


def touches(name: str, before: str, after: str) -> bool:
    """Does the change alter a test that is there, or what it uses in its file? New tests and
    other imports do not."""
    try:
        old, new = read_tests(name, before).tests, read_tests(name, after).tests
    except (ValueError, RecursionError):
        return True
    if any(t not in new or new[t].said != case.said for t, case in old.items()):
        return True
    kept, now = (_IMPORT.sub("", x).encode() for x in (before, after))
    return not _only_adds(kept, now)


def _failing(r: CheckResult, files: Mapping[str, str]) -> set[tuple[str, str]] | None:
    """The tests of ``files`` that fail; ``None`` = the run does not tell."""
    if r.ok:
        return set()
    found = set(failing_tests(r.output, files))
    return None if r.status != "fail" or not found or _NOT_RUN.search(r.output) else found


def unproved(
    before: Mapping[str, str],
    after: Mapping[str, str],
    new: Run,
    old: Run,
    otherwise: list[str] | None = None,
) -> str:
    """Why a change of these files (as they were, and as they are; gone = not in ``after``) is not
    kept; ``""`` = it is. ``new`` runs the tests on the code with the piece, ``old`` on the code
    before it. ``otherwise``: the piece mends what was built wrong, so a test may say something
    else now; those that do are put there."""
    out = [f"{n}: it is gone, with its tests" for n in before if n not in after]
    was = {n: x for n, x in before.items() if n in after and touches(n, x, after[n])}
    if was and not out:
        now = {n: after[n] for n in was}
        red = _failing(ran := new(was), was)
        if red is None and ran.status != "fail":
            return f"nobody could see whether the old tests failed ({ran.status}). {ADVICE}"
        for n, text in was.items():
            # A file that cannot even be loaded with the new work fails with all its tests.
            failed = (
                set(read_tests(n, text).tests) if red is None else {t for f, t in red if f == n}
            )
            out += weakened(n, text, now[n], failed, grows=True).problems
        if not out:
            bad = _failing(old(now), now)
            if bad is None:
                out.append(
                    f"{', '.join(now)}: the changed tests cannot be run on the code before this work"
                )
            there = {(n, t) for n, text in was.items() for t in read_tests(n, text).tests}
            others = sorted((bad or set()) & there)
            if otherwise is not None:
                otherwise += [f"{n}::{t}" for n, t in others]
                others = []
            out += [
                f"{n}: {t} is red on the code before this work, so it was not only narrowed"
                for n, t in others
            ]
    return f"{'; '.join(out[:5])}. {ADVICE}" if out else ""


__all__ = ["ADVICE", "holds_tests", "touches", "unproved"]

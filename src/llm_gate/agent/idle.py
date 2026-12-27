# SPDX-License-Identifier: AGPL-3.0-or-later
"""Does a step of the agent do more than look?

A worker that was sent to change something can read until its steps run out. The cascade
therefore lets :mod:`.loop` count the steps in a row that only looked. Everything whose
effect is not known (a test run, a script, a line that cannot be read) counts as more than
looking: this stops a worker that is stuck, it is no permission check.

The other way to be stuck is to run the same command again and again with the same failure
(:class:`Repeats`). What was edited in between does not matter: it changed nothing.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from llm_gate.agent.permissions import LINK_READERS
from llm_gate.agent.shellparse import ParseError, SimpleCommand, parse
from llm_gate.limits import count

#: Tools that change files.
_CHANGES = frozenset({"edit", "write", "move", "copy", "mkdir", "delete", "download"})
_READERS = LINK_READERS | {
    *("sort", "uniq", "tr", "nl", "file", "less", "more", "echo", "printf", "pwd", "true"),
    *("sed", "which", "type"),
}
_GIT_READERS = frozenset(
    {"status", "diff", "log", "show", "ls-files", "ls-tree", "blame", "grep", "rev-parse"}
)
#: Options with which one of the readers changes files or starts another program.
_WRITING = {
    "find": ("-delete", "-exec", "-ok", "-fprint", "-fls"),
    "sort": ("-o", "--output"),
}


def _reads(c: SimpleCommand) -> bool:
    if any(r.writes and r.target.value != "/dev/null" for r in c.redirects):
        return False
    argv = c.argv
    if not argv:
        return True
    if argv[0] == "git":
        return len(argv) > 1 and argv[1] in _GIT_READERS
    if argv[0] == "sed" and any(re.match(r"-[a-zA-Z]*i|--in-place", a) for a in argv[1:]):
        return False
    return argv[0] in _READERS and not any(a.startswith(_WRITING.get(argv[0], ())) for a in argv)


def acts(tool: str, args: dict[str, object]) -> bool:
    """May this call, which was allowed, have done more than read?"""
    if tool != "bash":
        return tool in _CHANGES
    try:
        return not all(_reads(c) for c in parse(str(args.get("command") or "")))
    except ParseError:
        return True


def nudge(steps: int) -> str:
    return (
        f"You have looked {steps} times in a row without changing anything. Make the change now "
        "with what you know. If something blocks you, or nothing has to change, say so in your "
        "final reply."
    )


# -- the same failure, again and again -------------------------------------------------------

#: What cuts the output of a command, and hides its exit code: not part of the command.
_CUT = re.compile(r"\s*(?:2>&1\s*)?\|\s*(?:tail|head)(?:\s+-(?:n\s*)?\d+|\s+-n\s+\d+)?\s*$")
#: Behind such a pipe: how the usual runners and compilers say that something failed.
_FAILED = re.compile(
    r"^(?:\W*(?:FAIL|FAILED|ERROR)\b|make(?:\[\d+\])?: \*\*\* |error(?:\[\w+\])?: )"
    r"|\b[1-9]\d* (?:failed|failures?|errors?)\b|\b(?:failures|errors)=[1-9]|error TS\d+: "
    r"|^[\Wℹ]*fail [1-9]\d*$",
    re.MULTILINE,
)
#: What differs between two runs with the same result: (pattern, what stands for it).
_VARIES = (
    (re.compile(r"\x1b\[[0-9;]*[A-Za-z]"), ""),
    (re.compile(r"\b\d{4}-\d\d-\d\d\b"), "<date>"),
    (re.compile(r"\b\d\d?:\d\d:\d\d(?:[.,]\d+)?\b"), "<time>"),
    (re.compile(r"\b\d+(?:\.\d+)?\s?(?:ms|s|sec|secs|seconds?|minutes?)\b"), "<time>"),
    (re.compile(r"^(\W*duration_ms) [\d.]+$", re.MULTILINE), r"\1 <time>"),
    (re.compile(r"0x[0-9a-fA-F]+"), "<address>"),
    (re.compile(r"/tmp/[^\s'\":,)]+"), "<tmp>"),
    (re.compile(r"\b(127\.0\.0\.1|localhost):\d+"), r"\1:<port>"),
    # An edit moves lines; the failure is the same.
    (re.compile(r"(\.\w{1,6}):\d+(?::\d+)?"), r"\1:<line>"),
    (re.compile(r"(\.\w{1,6})\(\d+,\d+\)"), r"\1(<line>)"),
    (re.compile(r"\bline \d+"), "line <n>"),
)
_TAIL = 30  # lines at the end of the output that are compared


def failure_of(command: str, output: str, exit_code: int | None) -> tuple[str, str] | None:
    """(the command, its failure), so that two runs can be compared; ``None`` = it did not
    fail. The numbers of a failure count (``3 failed``, ``assert 4 == 5``), but for times,
    addresses and places in a file."""
    plain = _CUT.sub("", " ".join(command.split()))
    if exit_code == 0 and not (_CUT.search(command) and _FAILED.search(output)):
        return None
    for pattern, stands in _VARIES:
        output = pattern.sub(stands, output)
    lines = [" ".join(x.split()) for x in output.splitlines() if x.strip()]
    return plain.removesuffix(" 2>&1"), "\n".join(lines[-_TAIL:])


def repeat_limit(raw: Mapping[str, Any]) -> int:
    """``cascade.worker.same_failure_runs`` of ``agent.yaml``; 0 = off."""
    worker = (raw.get("cascade") or {}).get("worker") or {}
    return count(worker.get("same_failure_runs", 4), "cascade.worker.same_failure_runs")


@dataclass
class Repeats:
    """Counts the runs of one command that end in the same failure. Another failure of that
    command, or a run that passes, starts its count again; other commands do not matter."""

    limit: int
    seen: dict[str, tuple[str, int]] = field(default_factory=dict)
    #: Why the run should end now; ``""`` = it may go on. It stays, so that another command of
    #: the same step does not hide it. For :meth:`.loop.Agent.run`.
    stuck: str = ""

    def ran(self, command: str, output: str, exit_code: int | None) -> str:
        """What to tell the model behind this result; ``""`` = nothing."""
        found = failure_of(command, output, exit_code)
        if found is None:
            self.seen.pop(_CUT.sub("", " ".join(command.split())).removesuffix(" 2>&1"), None)
            return ""
        name, failure = found
        before, n = self.seen.get(name, ("", 0))
        n = n + 1 if before == failure else 1
        self.seen[name] = (failure, n)
        if self.limit and n >= 2 * self.limit:
            self.stuck = f"the same command failed in the same way {n} times"
        return same_failure(n) if self.limit and n == self.limit else ""


def same_failure(runs: int) -> str:
    return (
        f"[This command has now failed {runs} times in the same way. Running it again will not "
        "help. Read the failure message above word for word, then the code that it is about, and "
        "change what causes it. If it is meant to fail now, or you cannot mend it, stop running it "
        "and say so in your final reply.]"
    )


__all__ = ["Repeats", "acts", "failure_of", "nudge", "repeat_limit", "same_failure"]

# SPDX-License-Identifier: AGPL-3.0-or-later
"""Does a step of the agent do more than look?

A worker that was sent to change something can read until its steps run out. The cascade
therefore lets :mod:`.loop` count the steps in a row that only looked. Everything whose
effect is not known (a test run, a script, a line that cannot be read) counts as more than
looking: this stops a worker that is stuck, it is no permission check.
"""

from __future__ import annotations

import re

from llm_gate.agent.permissions import LINK_READERS
from llm_gate.agent.shellparse import ParseError, SimpleCommand, parse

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


__all__ = ["acts", "nudge"]

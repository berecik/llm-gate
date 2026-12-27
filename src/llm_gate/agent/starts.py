# SPDX-License-Identifier: AGPL-3.0-or-later
"""The one form that the command of a generator may have (docs/NEW-PROJECT.md §9):

    INTERPRETER FILE [ARG…]     or     ./FILE [ARG…]

FILE is a script of the person, named from the root of the project. Everything else is refused:
no list of the ways to start other code (options, wrappers, task runners, package names) is
ever complete. What the script does is the person's business; llm-gate does not look inside.
"""

from __future__ import annotations

import posixpath
import re
import shlex
from dataclasses import dataclass
from pathlib import Path

from llm_gate.agent import shellparse

INTERPRETERS = ("sh", "bash", "python", "python3", "node")
#: Letters that no shell reads as something else, and no option.
_NAME = re.compile(r"[\w.@%+,][\w.@%+,/-]*")
#: The value of a variable is data; any other expansion may be more.
_VARIABLE = re.compile(r"\$(?:[A-Za-z_]\w*|\{[A-Za-z_]\w*\})", re.ASCII)


class NoScript(ValueError):
    """The line does not have the form; the text says why."""


@dataclass(frozen=True)
class Script:
    program: str  # "" = the file is started itself
    file: str  # relative to the project, normalised
    rest: str  # the arguments, as they were written

    def line(self, root: Path) -> str:
        """What is started: the copy of the file in ``root``, from whatever folder."""
        words = [self.program, shlex.quote(str(root.resolve() / self.file)), self.rest]
        return " ".join(w for w in words if w)


def read(command: str) -> Script:
    if not command.isprintable():
        raise NoScript("it has a control character")
    first, _, rest = command.strip().partition(" ")
    program = first if first in INTERPRETERS else ""
    if program:
        first, _, rest = rest.strip().partition(" ")
        if not first:
            raise NoScript(f"{program} is given no file")
        if first.startswith("-"):
            raise NoScript(f"{first} stands before the file")
    elif "/" not in first:
        raise NoScript(f"{first} is none of {', '.join(INTERPRETERS)}")
    if first.startswith(("/", "~")):
        raise NoScript(f"{first} is no path in the project")
    if not _NAME.fullmatch(first):
        raise NoScript(f"{first} is no plain path")
    file = posixpath.normpath(first)
    if file == "." or file.split("/")[0] == "..":
        raise NoScript(f"{first} leaves the project; the file is named from its root")
    try:
        parts = shellparse.parse(command)
    except shellparse.ParseError as exc:
        raise NoScript(str(exc)) from exc
    if len(parts) != 1 or parts[0].redirects or parts[0].after or parts[0].assigns:
        raise NoScript("it is more than one command")
    if any(w.dynamic and re.search(r"[$`<>]", _VARIABLE.sub("", w.value)) for w in parts[0].words):
        raise NoScript("an argument is made by the shell")
    return Script(program, file, rest.strip())


__all__ = ["INTERPRETERS", "NoScript", "Script", "read"]

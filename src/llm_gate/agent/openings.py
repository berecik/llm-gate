# SPDX-License-Identifier: AGPL-3.0-or-later
"""When the cause of a red check lies where a run may not write (``llm-gate add``,
docs/NEW-PROJECT.md §9, *When the cause is elsewhere*): which files the output of a check
blames, what a worker says about a file that is not open, and the entry of a specification
that would open it.

The output is read with care: a file counts only when a compiler or a test runner names it with
its line, or as a failed test file. When one of them cannot be found in the project, nothing is
said at all, and the agents are asked as before.
"""

from __future__ import annotations

import os
import posixpath
import re
from collections.abc import Iterable, Sequence
from pathlib import Path, PurePosixPath

import yaml

from llm_gate.agent.webtext import one_line

_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_NAME = r"[^\s:()'\"<>|`]+\.[A-Za-z]\w{0,9}"
#: rustc: the kind of a message, and the first place below it.
_LEVEL = re.compile(r"\s*(error|warning|note|help)(?:\[\w+\])?:")
_ARROW = re.compile(rf"\s*-->\s+({_NAME}):\d+:\d+\s*$")
#: `file:line:` of compilers, type checkers and pytest; `file(line,column): error` of tsc.
_LINE = re.compile(rf"\s*({_NAME}):\d+(?::\d+)?:\s*(\S.*)$")
_TSC = re.compile(rf"\s*({_NAME})\(\d+,\d+\): error\b")
_FRAME = re.compile(rf'\s*File "({_NAME}|[^"\n]+\.py)", line \d+')
#: vitest and pytest: a place, and a file with a failed test.
_VITEST = re.compile(rf"\s*❯\s+({_NAME}):\d+:\d+\s*$")
_FAILED = re.compile(rf"\s*(?:FAIL|FAILED|ERROR)\s+({_NAME})(?:::|\s+[>\[-]|\s*$)")
_INSTALLED = frozenset(
    {"node_modules", ".venv", "venv", "site-packages", "dist-packages", ".cargo", ".pub-cache"}
)
_DASH = r"\s+(?:—|–|--?)\s+"
_NOT_OPEN = re.compile(rf"^\W*NOT OPEN:\s*`?([^\s`]+)`?(?:{_DASH}(.+))?\s*$", re.MULTILINE)
#: What a worker is asked to say; :func:`not_open` reads it.
NOT_OPEN_FORM = "NOT OPEN: <file> — <what has to change in it, and why>"


def named_places(output: str) -> list[str]:
    """The files that the output of a check names as the places of its errors, as it writes
    them."""
    out: list[str] = []
    level = ""
    for line in _ANSI.sub("", output).splitlines():
        if m := _LEVEL.match(line):
            level = m[1]
        elif m := _ARROW.match(line):
            if level == "error":
                out.append(m[1])
            level = ""
        elif m := _LINE.match(line):
            if not re.match(r"\W*(?:\w*warning|note|info|hint)\b", m[2], re.IGNORECASE):
                out.append(m[1])
        else:
            seen = (p.match(line) for p in (_TSC, _FRAME, _VITEST, _FAILED))
            out += [m[1] for m in seen if m]
    return list(dict.fromkeys(out))


def _found(said: str, cwd: str, root: Path, names: Sequence[str]) -> str | None:
    """The file of the project that ``said`` means; ``""`` = it is none of the project's own,
    ``None`` = it cannot be told."""
    if _INSTALLED.intersection(PurePosixPath(said).parts):
        return ""
    if posixpath.isabs(said):
        real = os.path.relpath(os.path.realpath(said), os.path.realpath(root))
        return "" if real.startswith("..") else real
    for base in (cwd or ".", "."):
        at = posixpath.normpath(posixpath.join(base, said))
        if not at.startswith("..") and (root / at).is_file():
            return at
    # A workspace, or `make -C`: relative to a folder that the output does not name.
    tail = posixpath.normpath(said).lstrip("./")
    near = [n for n in names if n.endswith(f"/{tail}") and (not cwd or n.startswith(f"{cwd}/"))]
    return near[0] if len(near) == 1 else None


def blamed(output: str, cwd: str, root: Path, names: Sequence[str]) -> list[str]:
    """The project's files that a check, run in ``cwd``, blames; ``[]`` = it cannot be told.
    ``names``: the files of the project."""
    found = [_found(p, cwd, root, names) for p in named_places(output)]
    if None in found:
        return []
    return list(dict.fromkeys(f for f in found if f))


def not_open(final: str) -> list[tuple[str, str]]:
    """(file, why) of each line ``NOT OPEN: file — why`` in a worker's last reply."""
    return [
        (posixpath.normpath(f), one_line(why or "", 300)) for f, why in _NOT_OPEN.findall(final)
    ]


def patch_entry(
    ids: Iterable[str], files: Sequence[str], service: str, change: str, reason: str
) -> tuple[str, str]:
    """(id, text) of a patch that opens ``files``, as it stands under ``patches``."""
    taken = set(ids)
    pid = next(p for n in range(1, len(taken) + 2) if (p := f"p{n}") not in taken)
    row = {
        "id": pid,
        "service": service,
        "files": list(files),
        "change": change,
        "reason": reason,
        "without": "the module cannot be finished",
    }
    return pid, yaml.safe_dump([row], sort_keys=False, allow_unicode=True, width=100).rstrip()


__all__ = ["NOT_OPEN_FORM", "blamed", "named_places", "not_open", "patch_entry"]

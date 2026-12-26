# SPDX-License-Identifier: AGPL-3.0-or-later
"""What compaction leaves in place of an old text, and what stands for the middle of a long
output, and how to know both again.

A model may take such a placeholder for the text itself and write it into a file. So
:mod:`.loop` and :mod:`.tools` make every placeholder here, and what writes files asks
:func:`new_stub` first. A placeholder is known by its beginning with a real number in
it: source code or a page that only speaks of placeholders is no placeholder.
"""

from __future__ import annotations

import re

_STUB = re.compile(
    r"\[compacted: (?:an earlier result of \d+ characters|\d+ characters of an earlier (?:call|reply))"
    r"|… \[\d+ characters cut"
)
_LONG_PATH = 200  # characters; a longer one is not named

REFUSED = (
    "holds a placeholder that stands for an earlier text ({stub}…]), not the text itself; "
    "nothing was done. "
)


def result_stub(text: str) -> str:
    first = text.strip().splitlines()[0][:120] if text.strip() else ""
    return f"[compacted: an earlier result of {len(text)} characters; began: {first}]"


def call_stub(text: str, path: str = "") -> str:
    """``path``: the file that the call was about. Its text is then not quoted, which
    would look like the content of the file, and the call may have failed."""
    head = f"[compacted: {len(text)} characters of an earlier call"
    if not path:
        return f"{head}; began: {text[:80]}]"
    name = path if len(path) <= _LONG_PATH else "the file"
    return f"{head}, left out here; read {name} to see what it holds now]"


def reply_stub(left_out: str) -> str:
    return f"[compacted: {len(left_out)} characters of an earlier reply, left out here]"


def cut_mark(n: int) -> str:
    """Between the head and the tail of a text that was too long to show."""
    return f"… [{n} characters cut] …"


def new_stub(text: str, before: str = "") -> str:
    """The beginning of a placeholder in ``text`` that ``before`` (what is replaced) does
    not have; ``""`` = there is none."""
    known = set(_STUB.findall(before))
    return next((s for s in _STUB.findall(text) if s not in known), "")


def is_stub(text: str) -> bool:
    """Is it a placeholder from its first character on?"""
    return _STUB.match(text.lstrip()) is not None


def stub_added(diff: str) -> str:
    """The file to which a unified diff adds a placeholder; ``""`` = none."""
    name = ""
    added: dict[str, list[str]] = {}
    removed = []
    for line in diff.split("\n"):
        if line.startswith("+++ "):
            name = line[4:].removeprefix("b/")
        elif line.startswith("+"):
            added.setdefault(name, []).append(line)
        elif line.startswith("-"):
            removed.append(line)
    gone = "\n".join(removed)  # a file that was moved, or a line that was changed
    return next((n for n, lines in added.items() if new_stub("\n".join(lines), gone)), "")


__all__ = [
    "REFUSED",
    "call_stub",
    "cut_mark",
    "is_stub",
    "new_stub",
    "reply_stub",
    "result_stub",
    "stub_added",
]

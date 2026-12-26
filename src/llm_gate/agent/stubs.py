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
from collections.abc import Callable
from pathlib import PurePath

from llm_gate.knowledge.secrets import REDACTED, value_of_secret

_STUB = re.compile(
    r"\[compacted: (?:an earlier result of \d+ characters|\d+ characters of an earlier (?:call|reply))"
    r"|… \[\d+ characters cut"
)
_LONG_PATH = 200  # characters; a longer one is not named

REFUSED = (
    "holds a placeholder that stands for an earlier text ({stub}…]), not the text itself; "
    "nothing was done. "
)

REDACTION = (
    f"holds {REDACTED}, which stands for something that was taken out of what you were shown, not "
    "the text itself; nothing was done. "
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


# After these an unquoted mark stands where code has a value.
_TAKES_VALUE = re.compile(r"(?:^|[=(\[{,:<>+&|!]|\breturn)\s*\Z")
_IN_ADDRESS = re.compile(r"://[^\s/@]*:\Z")  # the password of one
_PROSE = frozenset({".md", ".markdown", ".rst", ".adoc", ".txt", ""})


def redaction_added(text: str, before: str, name: str = "") -> bool:
    """Does ``text`` (of the file ``name``) have the mark of a redaction in the place of
    something else, where ``before`` has no mark at all? In that place it is as the value of
    a name that says secret, or without quotes in code. ``MASK = "[REDACTED]"`` and
    a page that speaks of the mark are none of this."""
    if REDACTED not in text or REDACTED in before:
        return False
    code = PurePath(name).suffix.lower() not in _PROSE
    for line in text.splitlines():
        at = line.find(REDACTED)
        while at >= 0:
            head, after = line[:at], line[at + len(REDACTED) :][:1]
            if value_of_secret(head) or (after == "@" and _IN_ADDRESS.search(head[-200:])):
                return True
            quoted = any(head.count(q) % 2 for q in "'\"`")
            if code and not quoted and _TAKES_VALUE.search(head):
                return True
            at = line.find(REDACTED, at + 1)
    return False


def is_stub(text: str) -> bool:
    """Is it a placeholder from its first character on?"""
    return _STUB.match(text.lstrip()) is not None


def stub_added(diff: str, content: Callable[[str], str] = lambda _name: "") -> str:
    """The file to which a unified diff adds a placeholder, or the mark of a redaction as
    :func:`redaction_added` has it; ``""`` = none. ``content``: what is in a file now."""
    name = old = ""
    was: dict[str, str] = {}  # the name before a move
    added: dict[str, list[str]] = {}
    removed = []
    shown: dict[str, list[str]] = {}
    for line in diff.split("\n"):
        if line.startswith("--- "):
            old = line[4:].removeprefix("a/").rstrip("\t")
        elif line.startswith("+++ "):
            name = line[4:].removeprefix("b/").rstrip("\t")
            was[name] = old
        elif line.startswith("+"):
            added.setdefault(name, []).append(line[1:])
        elif line.startswith("-"):
            removed.append(line)
        else:
            shown.setdefault(name, []).append(line)
    gone = "\n".join(removed)  # a file that was moved, or a line that was changed

    def wrong(n: str, new: str) -> bool:
        if new_stub(new, gone):
            return True
        if REDACTED not in new:
            return False
        there = "\n".join([gone, *shown.get(n, []), content(n), content(was.get(n, n))])
        return redaction_added(new, there, n)

    return next((n for n, lines in added.items() if wrong(n, "\n".join(lines))), "")


__all__ = [
    "REDACTION",
    "REFUSED",
    "call_stub",
    "cut_mark",
    "is_stub",
    "new_stub",
    "redaction_added",
    "reply_stub",
    "result_stub",
    "stub_added",
]

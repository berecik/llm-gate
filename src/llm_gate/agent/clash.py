# SPDX-License-Identifier: AGPL-3.0-or-later
"""A query of a test that finds several elements where it wants one (docs/NEW-PROJECT.md §4).

A test that looks for `/add/i` on the whole page is green until another feature adds a second
button. More rounds do not help then, and the output is long: the runner prints every element
with all that is in it. Here is read from it which query of which file it was.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from llm_gate.agent.testguard import _ANSI
from llm_gate.agent.webtext import one_line

#: For each runner or library: the line that says it, and one element in the list behind it.
_MANY: tuple[tuple[re.Pattern[str], re.Pattern[str]], ...] = (
    (  # Testing Library, in vitest and jest
        re.compile(r"^\s*(?:\w*Error: )?(Found multiple elements with .+?)\s*$"),
        re.compile(r"^\s*Ignored nodes:[^\n]*\n\s*(<\w[^>]*>)", re.MULTILINE),
    ),
)
_SHORT = "The matching elements: "
_ELEMENTS, _ELEMENT_CHARS = 6, 160
#: Where a failure is: ` ❯ add tests/a.test.tsx:7:3` (vitest), `at add (tests/a.test.tsx:7:3)`.
_FRAME = re.compile(r"^\s*(?:❯|at)\s(?:.*[\s(])?([^\s()]+):(\d+):\d+\)?\s*$")
#: Which test it is: ` FAIL  tests/a.test.tsx > name`.
_HEAD = re.compile(r"^\s*FAIL\s+(\S+) > (.+?)\s*$")
_CUT = re.compile(r"^… \[\d+ characters cut\] …$")
_RULE = re.compile(r"^⎯+")


@dataclass
class Clash:
    says: str  # what the runner says of the query
    elements: str = ""  # those it found, in short
    tests: list[tuple[str, str]] = field(default_factory=list)  # file, test, as the runner has them
    frames: list[tuple[str, int]] = field(default_factory=list)  # file, line; the query first

    def line_in(self, file: str) -> int:
        return next((n for f, n in self.frames if f == file), 0)


def _says(line: str) -> int:
    """Which row of the table ``line`` belongs to; -1 = none."""
    return next((i for i, (says, _) in enumerate(_MANY) if says.match(line)), -1)


def shortened(output: str) -> str:
    """``output`` with one line for the elements that such a query found, in place of the
    elements and the whole page. So the places of the queries are not cut away."""
    if not any(_says(x) >= 0 for x in _ANSI.sub("", output).split("\n")):
        return output
    raw = output.split("\n")
    lines = [_ANSI.sub("", x).rstrip("\r") for x in raw]
    out, i = list[str](), 0
    while i < len(lines):
        out.append(raw[i])
        row, i = _says(lines[i]), i + 1
        if row < 0:
            continue
        end = i
        while end < len(lines) and not any(
            rx.match(lines[end]) for rx in (_FRAME, _HEAD, _CUT, _RULE)
        ):
            if _says(lines[end]) >= 0:
                break
            end += 1
        found = _MANY[row][1].findall("\n".join(lines[i:end]))
        if found:
            named = list(
                dict.fromkeys(one_line(x, _ELEMENT_CHARS).replace(" >", ">") for x in found)
            )
            if len(named) > 1 and named[-1].startswith("<body"):  # the page, shown behind them
                named.pop()
            more = f" and {len(named) - _ELEMENTS} more" if len(named) > _ELEMENTS else ""
            out.append(f"{_SHORT}{', '.join(named[:_ELEMENTS])}{more}")
            i = end
    return "\n".join(out)


def clashes(output: str) -> list[Clash]:
    """Every such failure in what a check printed, in its order."""
    out: list[Clash] = []
    heads: list[tuple[str, str]] = []
    now: Clash | None = None
    for line in _ANSI.sub("", shortened(output)).split("\n"):
        if m := _HEAD.match(line):
            heads, now = [*([] if now or not heads else heads), (m[1], m[2])], None
        elif (row := _says(line)) >= 0:
            said = _MANY[row][0].match(line)
            now = Clash(one_line(said[1] if said else line, 300), tests=heads)
            out.append(now)
            heads = []
        elif _CUT.match(line) or _RULE.match(line):
            now, heads = None, []
        elif now and line.startswith(_SHORT):
            now.elements = line.removeprefix(_SHORT)
        elif now and (m := _FRAME.match(line)) and "node_modules/" not in m[1]:
            now.frames.append((m[1], int(m[2])))
        elif line.strip() and not now:
            heads = []  # another failure
    return out


def main_lines(output: str, most: int = 6, chars: int = 600) -> str:
    """The lines of a red check that say what failed, else its last ones."""
    lines = [x.strip() for x in _ANSI.sub("", shortened(output)).split("\n") if x.strip()]
    said = [x for x in lines if _TELLS.search(x)]
    picked: Iterable[str] = dict.fromkeys(said[:most] or lines[-most:])
    return "\n".join(one_line(x, 200) for x in picked)[:chars]


_TELLS = re.compile(r"^(?:FAIL(?:ED)?\b|not ok\b|--- FAIL|E  |✖ )|\b\w*Error: |" + _SHORT)


__all__ = ["Clash", "clashes", "main_lines", "shortened"]

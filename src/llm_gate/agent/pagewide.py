# SPDX-License-Identifier: AGPL-3.0-or-later
"""Queries of a page test that want one element of the whole page (docs/NEW-PROJECT.md §4, §9).

`screen.getByText("Ada")` throws as soon as a second element has that text, and another feature
may bring it: a picker with the same names, a second button to add. :func:`wide_queries` finds
such queries when a test is written, and those that want a common word nowhere on the page.
:func:`at_least_one` mends one in a test that is there, and
only where the test asks for no more than that the thing is on the page.

Read by the text, as :mod:`.testguard` reads JavaScript.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass

from llm_gate.agent.copyacts import _pieces
from llm_gate.agent.testguard import _JS_TEST, _LEX, _blank, _end
from llm_gate.agent.webtext import one_line

_ONE = re.compile(r"\bscreen\s*\.\s*(?P<verb>find|get|query)By(?P<what>\w+)\s*(?:<[^<>()]*>\s*)?\(")
_ALL = re.compile(r"\bscreen\s*\.\s*queryAllBy(?P<what>\w+)\s*(?:<[^<>()]*>\s*)?\(")
#: The same without the library; what it looks for is a selector.
_EVERY = re.compile(r"\bdocument\s*(?:\.\s*body\s*)?\.\s*querySelectorAll\s*(?:<[^<>()]*>\s*)?\(")
#: Behind a query for all of them: there may be none.
_NONE = re.compile(
    r"(?:\s*\.\s*length)?\s*(?:\)\s*\.\s*(?:toBe|toEqual|toStrictEqual|toHaveLength)\s*\(\s*0\s*\)"
    r"|(?:>\s*0\s*)?\)\s*\{?\s*throw\b)"
)
#: Every query, also one of a part of the page: what stands in it is looked for, not made.
_LOOKS = re.compile(r"\b(?:find|get|query)(?:All)?By\w+\s*(?:<[^<>()]*>\s*)?\(")
_NAME = re.compile(r"\bname\s*:\s*(/(?:\\.|[^/\\\n])+/\w*|\"[^\"\n]*\"|'[^'\n]*'|`[^`]*`|[^,}]+)")
_TEXT = re.compile(r"\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'|`(?:\\.|[^`\\])*`")
_REGEXP = re.compile(r"/((?:\\.|[^/\\\n])+)/\w*")
#: A page has one of these, whatever is built.
_ONLY_ONE = frozenset({"main", "banner", "contentinfo", "dialog", "alertdialog"})
#: Parts of a page: one exact word is a good name for them.
_PARTS = frozenset({"heading", "region", "form", "navigation", "list", "table"})
_SHOWN = 4
_COMMON = '"{}" is a common word'


@dataclass(frozen=True)
class Wide:
    line: int
    query: str
    why: str


def _said(raw: str) -> tuple[str, bool] | None:
    """What a query looks for, and whether a part of the text is enough; ``None`` = the test
    does not say it at this place."""
    raw = raw.strip()
    if _TEXT.fullmatch(raw) and "${" not in raw:
        return raw[1:-1], False
    if not (m := _REGEXP.fullmatch(raw)):
        return None
    source = m[1]
    part = not (source.startswith("^") and source.endswith("$"))
    return re.sub(r"\\(.)", r"\1", source.removeprefix("^").removesuffix("$")), part


def _data(text: str, code: str) -> list[str]:
    """The texts in a test that are neither looked for nor the name of a test."""
    apart = [(m.start(), _end(code, m.end() - 1, len(code), "()")) for m in _LOOKS.finditer(code)]
    apart += [m.span() for m in _JS_TEST.finditer(text)]
    return [
        m[0][1:-1]
        for m in _LEX.finditer(text)
        if m[0][0] in "\"'`" and not any(a <= m.start() < b for a, b in apart)
    ]


def _why(what: str, args: list[str], data: list[str]) -> str:
    """Why the work of another feature can be found by this query too; ``""`` = hardly."""
    raw, exact_word_is_wide = args[0] if args else "", True
    if what == "TestId":
        return ""
    if what == "Role":
        role = _said(raw)
        if role and role[0] in _ONLY_ONE:
            return ""
        named = _NAME.search(args[1]) if len(args) > 1 else None
        if role and not named:
            return f'any "{role[0]}" fits'
        raw = named[1] if named else ""
        exact_word_is_wide = not (role and role[0] in _PARTS)
    if not (said := _said(raw)):
        return "what it looks for comes from a variable, so it is data"
    text, part = said
    if re.fullmatch(r"\w+", text) and part:
        return _COMMON.format(text)
    if any(text.lower() in d.lower() if part else text == d for d in data):
        return f'"{text}" is data of this test'
    return _COMMON.format(text) if re.fullmatch(r"\w+", text) and exact_word_is_wide else ""


def wide_queries(text: str) -> list[Wide]:
    """The queries of the whole page that the work of another feature can break: for exactly one
    element, and for a common word or a kind of control that is to be nowhere."""
    code = _LEX.sub(_blank, text)  # as long as the text
    data, out = _data(text, code), []
    found = [m for rx in (_ONE, _ALL, _EVERY) for m in rx.finditer(code)]
    for m in sorted(found, key=lambda m: m.start()):
        end = _end(code, m.end() - 1, len(code), "()")
        inner = code[m.end() : end - 1]
        args = [text[m.end() + at : m.end() + at + len(p)].strip() for p, at in _pieces(inner)]
        if m.re is _EVERY:
            why = "any that fits may be nowhere" if _NONE.match(code, end) else ""
        else:
            why = _why(m["what"], [a for a in args if a], data)
        if m.re is _ALL:
            nowhere = _NONE.match(code, end) and why.endswith(_COMMON.format("")[2:])
            why = f"{why}, and it may be nowhere" if nowhere else ""
        if why:
            line = code.count("\n", 0, m.start()) + 1
            out.append(Wide(line, one_line(text[m.start() : end], 80), why))
    return out


def too_wide_words(found: Iterable[Wide], names_file: str = "") -> str:
    """The queries of :func:`wide_queries` for whoever writes the test. ``names_file``: where
    the parts of the page have their names."""
    rows = list(found)
    listed = "; ".join(f"line {w.line}: `{w.query}` ({w.why})" for w in rows[:_SHOWN])
    more = f"; and {len(rows) - _SHOWN} more" if len(rows) > _SHOWN else ""
    named = f" ({names_file} has the names of the parts)" if names_file else ""
    return (
        f"it asks the whole page: {listed}{more}. Another feature may show the same, and a query "
        "for one element throws when it finds two. Look inside the form, row or part it belongs to"
        f"{named}: `within(part).findBy…`. Where it is enough that it is on the page: "
        "`expect((await screen.findAllBy…(…)).length).toBeGreaterThan(0)`"
    )


_DRAWS = re.compile(r"\bcontent\s*:\s*attr\(\s*([\w-]+)")
#: Something that a person reads or presses, with nothing in it: `<button … />`, `<b …></b>`.
_EMPTY = re.compile(
    r"<(button|a|label|summary|option|h[1-6]|p|li|legend)\b([^<]*?)(?:/>|>\s*</\1\s*>)"
)


def drawn_words(diff: str) -> str:
    """What to say to a builder whose change has the stylesheet draw the word of an element that
    is empty itself (`content: attr(data-name)`); ``""`` = it has none. It is a way past a test
    that looks for the word: a person sees it, but it is no text of the page. What stands beside
    a text (the label of a table cell on a phone) is nothing of the kind."""
    lines = (x[1:] for x in diff.splitlines() if x[:1] == "+" and x[:3] != "+++")
    added = "\n".join(lines)
    for name in dict.fromkeys(_DRAWS.findall(added)):
        for m in _EMPTY.finditer(added):
            if re.search(rf"(?<![\w-]){re.escape(name)}\s*=", m[2]):
                return (
                    f"the word on a `<{m[1]}>` is drawn by the stylesheet (`content: attr({name})`) "
                    "and the element itself is empty. So it is no text of the page: who searches "
                    "the page, copies from it or has it translated does not get it. Put the word "
                    "into the element as text, and take that rule out of the stylesheet"
                )
    return ""


_EXPECT = re.compile(r"\bexpect\s*\(\s*$")
#: What an assertion says behind the query when it asks only whether the element is there.
_IS_THERE = re.compile(
    r"\s*,?\s*\)\s*\.\s*(?:(?:toBeTruthy|toBeInTheDocument)|not\s*\.\s*toBeNull)\s*\(\s*\)"
)
_BEGINS = re.compile(r"(?:^|[;{}]|\)[ \t]*\n)\s*$")
_ENDS = re.compile(r"[ \t]*(?:;|\n|$)")


def at_least_one(text: str, line: int) -> str:
    """``text`` with the queries for one element on ``line`` as queries for at least one:
    they still fail when nothing is found. ``""`` = there is none that only asks whether the
    element is there: one whose element is used (clicked, kept, read) stays as it is."""
    code, out = _LEX.sub(_blank, text), text
    for m in reversed(list(_ONE.finditer(code))):
        if code.count("\n", 0, m.start()) + 1 != line:
            continue
        end = _end(code, m.end() - 1, len(code), "()")
        waits = re.search(r"\bawait\s+$", code[: m.start()])
        if (m["verb"] == "find") != bool(waits):
            continue
        at = waits.start() if waits else m.start()
        look = f"{text[at : m.start()]}screen.{m['verb']}AllBy{text[m.start('what') : end]}"
        before, after = code[:at], code[end:]
        if (e := _EXPECT.search(before)) and (there := _IS_THERE.match(after)):
            look = f"({look})" if waits else look
            said = f"expect({look}.length).toBeGreaterThan(0)"
            out = out[: e.start()] + said + out[end + there.end() :]
        elif m["verb"] != "query" and _BEGINS.search(before) and _ENDS.match(after):
            out = out[:at] + look + out[end:]
    return out if out != text else ""


__all__ = ["Wide", "at_least_one", "drawn_words", "too_wide_words", "wide_queries"]

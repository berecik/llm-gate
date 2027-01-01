# SPDX-License-Identifier: AGPL-3.0-or-later
"""A page test that finds things only through the test kit of its page (docs/NEW-PROJECT.md §4): what
its writer is told of the kit, and what llm-gate looks for in the test (:func:`kit_faults`).

A name in ``names.json`` is one thing in one place, so what a later feature adds is never found by
mistake. That holds only while a test looks for nothing in another way. Read by the text, as
:mod:`.testguard` reads JavaScript: where a name comes from is followed through a ``const``, no
further.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from llm_gate.agent.copyacts import _pieces
from llm_gate.agent.pagenames import NAMELESS, PageNames, Placed, Region
from llm_gate.agent.testguard import _LEX, _blank, _end
from llm_gate.agent.webtext import one_line

#: What a test may take from ``kit/page``, as the last lines of page.tsx have it.
HELPERS = (
    *("open", "reload", "region", "control", "row", "rows", "gone", "fill", "press", "choose"),
    *("chosen", "checked", "eventually", "day", "api"),
)
_ERRORS = ("KitError", "PageError")
#: Of the names on the page, for the writer of one test.
_NAMES_CHARS = 7000
_SHOWN = 12
_THERE = 8

# -- what the writer is told -----------------------------------------------------------------------

START = (
    "through the test kit of the page, `./kit/page`, which is there already: `await open()` opens "
    "the page, and the service behind it is a stand-in that remembers what it was sent"
)
IMPORTS = (
    "Only `./kit/page`, and `expect` and `test` from vitest. No other package is imported, also "
    "when it is installed. The import from `./kit/page` names every helper that the test calls."
)
NOTES = """\
Everything on the page is found with the kit, by the names listed above and in no other way: no \
`screen`, no `document`, no `fetch`, no `vi`, and no function of yours that searches the page. What \
the kit has:
  - `api.seed("/items", { title: "Milk" })`, or a list of rows: what the service holds. Call it before \
`await open()`. The path is the whole one, letter by letter. The fields are those of the contract, ids \
count from 1, and what you leave out gets a default. A field like `list_name` beside `list_id` is looked up: seed that list first, and give the id.
  - The stand-in keeps to the contract by itself: it stores, filters and refuses. Only for what the \
contract does not tell (a certain refusal, a failure): `api.answer("POST", "/items", 422, { detail: \
"…" })`. No list of names has what the service says; the page shows it as an `alert`: \
`expect(control("Add an item", "alert").textContent).toContain("…")`.
  - `api.sent("POST", "/items")` is the list of the bodies that the page has sent, `api.sent("PATCH", \
"/items/{id}")` that for any id; what it reads is not counted.
  - `region(NAME)`, `control(WHERE, KIND, NAME)`, `row(WHERE, KEY)` and `rows(WHERE)` find things. WHERE \
is the name of a region, or a row that `row` gave. All but `rows` throw when the thing is not there: \
that it is found is the proof, and it is never null. Names stand in the call as plain text, letter by \
letter, `"{title}"` too with its brackets: `control(row("Items", "Milk"), "button", "{title}")`.
  - A `text` is found by its words: `control(WHERE, "text", "Late")` is the word "Late", never a value \
beside it. A value that a row shows: `expect(row("Items", "Milk").textContent).toContain("2 L")`.
  - `fill(ELEMENT, "text")`, `press(ELEMENT)` and `choose(ELEMENT, "text of the option")` act at once, \
without `await`.
  - `chosen(ELEMENT)` is the text of the option that is chosen, `checked(ELEMENT)` says whether a \
checkbox, radio or switch is on.
  - `await open()` ends when the page shows what it loads first. What it changes or loads after that \
comes later: `await eventually(() => row("Items", "Milk"))` waits \
for it and returns it. After a change find a thing again; do not keep the old one.
  - That something is NOT there: `expect(gone(() => row("Items", "Milk"))).toBe(true)`, inside \
`await eventually(() => …)` when it goes away later. First wait for something that is there, else \
nothing is there only because nothing is loaded.
  - `await reload()` opens the page again with the same service and storage. `day(0)` is today as \
YYYY-MM-DD, `day(-1)` yesterday."""

#: Right for the list of names in :data:`.pagejobs.EXAMPLE_NAMES`.
EXAMPLE = """\
// feature hello: adds an item to the list
import { expect, test } from "vitest";
import { api, checked, control, eventually, fill, gone, open, press, row, rows } from "./kit/page";

test("hello a new item is sent and shown, and can be ticked", async () => {
  api.seed("/items", { title: "Milk" });
  await open();
  await eventually(() => row("Items", "Milk"));
  expect(gone(() => control("Items", "text", "Nothing to buy"))).toBe(true);
  fill(control("Add an item", "textbox", "Title"), "Bread");
  press(control("Add an item", "button", "Add"));
  const bread = await eventually(() => row("Items", "Bread"));
  expect(rows("Items")).toHaveLength(2);
  expect(api.sent("POST", "/items")).toMatchObject([{ title: "Bread" }]);
  press(control(bread, "checkbox", "Done"));
  await eventually(() => expect(checked(control(row("Items", "Bread"), "checkbox", "Done"))).toBe(true));
  expect(checked(control(row("Items", "Milk"), "checkbox", "Done"))).toBe(false);
});

test("hello shows what the service says when it refuses", async () => {
  api.answer("POST", "/items", 422, { detail: "The list is full" });
  await open();
  press(control("Add an item", "button", "Add"));
  const said = await eventually(() => control("Add an item", "alert"));
  expect(said.textContent).toContain("The list is full");
  expect(rows("Items")).toHaveLength(0);
});
"""


def _js(text: str) -> str:
    return json.dumps(text, ensure_ascii=False)


def _key(r: Region) -> str:
    return re.sub(r"\W+", "_", r.row.key).upper() if r.row else ""


def _call(p: Placed) -> str:
    """How a test finds this control."""
    c, where = p.control, _js(p.region.name)
    if p.in_row:
        where = f"row({where}, {_key(p.region)})"
    return f"control({where}, {_js(c.kind)}" + (f", {_js(c.name)})" if c.name else ")")


def calls_text(
    names: PageNames,
    feature: str,
    later: Collection[str],
    file: str,
    collections: Sequence[str] = (),
) -> str:
    """The names for the writer of the test of ``feature``, as calls of the kit: its own, and those
    that are built before it. ``later``: the features whose names it may not use; ``file``: where
    all names are; ``collections``: the paths that ``api.seed`` takes."""
    when = {"start": "", "later": ", comes later"}
    out = []
    for r in sorted(names.regions, key=lambda r: not r.of(feature)):
        if r.owner in later:
            continue
        by = "this feature builds it" if r.owner == feature else f"built by {r.owner}"
        out.append(f"  - `region({_js(r.name)})`, a {r.role}{when[r.shown]}: {by}")
        if r.row:
            key = f"{_key(r)} is the {r.row.key} of one of {r.row.collection}"
            out.append(f"    - `row({_js(r.name)}, {_key(r)})`, `rows({_js(r.name)})`: {key}")
        for p in r.placed():
            c = p.control
            if c.owner in later:
                continue
            own = ", built by this feature" if c.owner == feature != r.owner else ""
            called = ", whose name is what the row is called" if p.is_key else ""
            out.append(f"    - `{_call(p)}`{called}{when[c.shown]}{own}")
    kept, size = 0, 0
    for line in out:
        size += len(line) + 1
        if size > _NAMES_CHARS:
            break
        kept += 1
    if kept < len(out):
        out[kept:] = [f"  - … and {len(out) - kept} more: read {file}"]
    owners = {r.owner for r in names.regions} | {p.control.owner for p in names.placed()}
    rest = sorted(owners & set(later))
    if rest:
        out.append(
            f"  - {', '.join(rest)} come later and add more to the page. This test must stay green then: "
            "ask for nothing of theirs, and never that the page has nothing else"
        )
    if collections:
        paths = ", ".join(f"`{c}`" for c in collections)
        out.append(f"- what `api.seed` and `api.rows` take as the path: {paths}")
    return "\n".join([f"- the names on the page ({file}), as a test finds them:", *out])


# -- what is looked for in a test ------------------------------------------------------------------


@dataclass(frozen=True)
class Fault:
    line: int
    code: str
    why: str  # and what to write instead
    never: bool = False  # no page can pass this test, or not before a later feature is built
    #: Places in the text, each with what belongs there, where only one thing can be meant.
    mend: tuple[tuple[int, int, str], ...] = ()

    @property
    def said(self) -> str:
        return f"line {self.line}: `{self.code}`: {self.why}"


_IMPORT = re.compile(r"\bimport\s+(?P<what>[^;\"'`()]*?)\s*\bfrom\s*(?P<at>[\"'`])")
_BARE_IMPORT = re.compile(r"\b(?:import\s*\(?|require\s*\()\s*(?P<at>[\"'`])")
_FINDER = re.compile(r"(?<![\w$.])(?P<what>region|control|rows|row)\s*\(")
_CALL = re.compile(
    rf"(?<![\w$.])(?P<what>{'|'.join(HELPERS[:-1])})\s*\(|(?<![\w$.])(?P<api>api)\s*\."
)
_OWN = re.compile(r"\b(?:function\s*\*?|const|let|var|class)\s+(\w+)")
_OTHER_WAYS = (
    (
        re.compile(r"(?<![\w$.])(?:screen|within|render|fireEvent|userEvent|waitFor)\s*[.(]"),
        ("it goes past the kit. Find things with `control(…)` and `row(…)`, act with `press`, `fill` and "
        "`choose`, wait with `eventually`"),
    ),
    (
        re.compile(r"(?<![\w$.])(?:document|window|globalThis|container)\s*[.\[?!]"),
        "it looks at the whole page. Find the thing with `control(…)` or `row(…)`, in its region",
    ),
    (
        re.compile(
            r"\??\.\s*(?:querySelector(?:All)?|getElements?By\w+|closest|children|childNodes"
            r"|parent(?:Element|Node)|(?:first|last)(?:Element)?Child|(?:next|previous)(?:Element)?Sibling)\b"
        ),
        "it guesses how the page is made. Find the thing by its name: `control(WHERE, KIND, NAME)`",
    ),
    (
        re.compile(r"(?<![\w$.])vi\s*\.|(?<![\w$.])(?:fetch\s*[(=]|XMLHttpRequest\b)"),
        ("the kit is the service already. Give it rows with `api.seed`, a certain answer with "
        "`api.answer`, and look at what was sent with `api.sent`"),
    ),
    (
        re.compile(r"\bcatch\b"),
        "it hides what is wrong. Whether something is there: `gone(() => row(…))`",
    ),
    (
        re.compile(r"\.\s*toThrow\w*\s*\("),
        ("a finder also throws when the test names a wrong thing. That something is not there: "
        "`expect(gone(() => row(…))).toBe(true)`"),
    ),
    (
        re.compile(r"\b(?:textContent|innerText)\b[^;\n]*\)\s*\.\s*not\s*\.\s*to(?:Contain|Match)\s*\("),
        ("a later feature may show that word there. That a thing is not there: "
        "`expect(gone(() => control(…, NAME))).toBe(true)`"),
    ),
)  # fmt: skip
_LISTS = ("combobox", "listbox")
_READS = re.compile(
    r"\s*(?:as\s+\w+\s*)?\)?\s*[?!]?\.\s*(textContent|innerText|value)\b(?!\s*=[^=])"
)
_NULL = re.compile(r"\s*\)\s*\.\s*(?:toBeNull|toBeUndefined|toBeFalsy|toBeNil)\s*\(")
#: `expect(CALL.textContent).toBe(`, what comes after the call.
_IS_TEXT = re.compile(
    r"\s*!?\s*\.\s*textContent\s*\)\s*\.\s*to(?:Be|Equal|StrictEqual)\s*(?P<at>\()"
)
_EXPECT = re.compile(r"\bexpect\s*\(\s*$")
_IN_GONE = re.compile(r"\bgone\s*\(\s*\(\s*\)\s*=>\s*$")
_API = re.compile(r"(?<![\w$.])api\s*\.\s*(?P<what>seed|rows|answer|sent)\s*(?P<at>\()")
_BEFORE_PATHS = re.compile(r"api|v\d+")
#: One test, also `test.each(…)(` up to its table: that holds no call of the kit.
_BLOCK = re.compile(r"(?<![\w$.])(?:test|it)\s*(?:\.\s*\w+\s*)?\(")
_IDLE = re.compile(r"(?:^|[;{}]|(?<![=!<>])=)\s*$")
_ID = re.compile(r"[A-Za-z_$][\w$]*")


def _plain(raw: str) -> str | None:
    """The text that a string stands for; None = it is no plain text."""
    raw = raw.strip()
    m = _LEX.fullmatch(raw)
    if not m or raw[0] not in "\"'`" or (raw[0] == "`" and "${" in raw):
        return None
    return re.sub(r"\\(.)", r"\1", raw[1:-1])


@dataclass(frozen=True)
class _Where:
    """A region by the name that the test has for it, or one of its rows."""

    region: str
    in_row: bool = False


def _segments(path: str) -> list[str]:
    return [x for x in path.split("?")[0].split("/") if x]


def _fits(given: list[str], real: list[str]) -> bool:
    """Is that the path of the contract, with any value where it has a name in brackets?"""
    return len(given) == len(real) and all(
        g == r or r.startswith("{") for g, r in zip(given, real, strict=True)
    )


def _whole(given: str, real: str) -> str:
    """The path of the contract that is meant by one without its beginning (``/items`` for
    ``/api/items``), or with an ``/api`` too much; "" = it is not this one."""
    g, r = _segments(given), _segments(real)
    n = min(len(g), len(r))
    before, extra = r[: len(r) - n], g[: len(g) - n]
    if (
        not n
        or not _fits(g[-n:], r[-n:])
        or not set(g[-n:]) & set(r[-n:])
        or any(x.startswith("{") for x in before)
        or not all(_BEFORE_PATHS.fullmatch(x) for x in extra)
    ):
        return ""
    _, mark, query = given.partition("?")
    return "/" + "/".join([*before, *g[-n:]]) + mark + query


class _Test:
    def __init__(
        self,
        text: str,
        names: PageNames,
        feature: str,
        later: Collection[str],
        routes: Mapping[str, Any],
    ) -> None:
        self.text, self.code = text, _LEX.sub(_blank, text)  # both of one length
        self.names, self.feature, self.later = names, feature, later
        self.of = {r.name: r for r in names.regions}
        self.routes = routes
        self.imported: set[str] = set()
        self.brackets: list[int] = []  # where the names begin in each import from the kit
        self.own = {m[1] for m in _OWN.finditer(self.code)}

    def fault(
        self,
        at: int,
        end: int,
        why: str,
        never: bool = False,
        mend: tuple[tuple[int, int, str], ...] = (),
    ) -> Fault:
        line = self.code.count("\n", 0, at) + 1
        return Fault(line, one_line(self.text[at:end].strip(), 90), why, never, mend)

    def raw(self, at: tuple[int, int]) -> str:
        return self.text[slice(*at)].strip()

    def inside(self, at: tuple[int, int]) -> tuple[int, int]:
        """The same place without the blanks around it."""
        a, b = at
        piece = self.text[a:b]
        return a + len(piece) - len(piece.lstrip()), b - len(piece) + len(piece.rstrip())

    def args(self, bracket: int) -> tuple[list[tuple[int, int]], int]:
        """The arguments of a call as places in the text, and where the call ends."""
        end = _end(self.code, bracket, len(self.code), "()")
        start = bracket + 1
        found = [(start + at, start + at + len(p)) for p, at in _pieces(self.code[start : end - 1])]
        return [(a, b) for a, b in found if self.text[a:b].strip()], end

    def value(self, name: str, before: int) -> tuple[int, int] | None:
        """What the last ``const name = …`` before this place says."""
        rx = re.compile(rf"\b(?:const|let|var)\s+{re.escape(name)}\s*(?::[^=;]+)?=(?![=>])")
        if not (found := [m for m in rx.finditer(self.code) if m.end() < before]):
            return None
        start, depth = found[-1].end(), 0
        for i in range(start, len(self.code)):
            depth += (self.code[i] in "([{") - (self.code[i] in ")]}")
            if depth < 0 or (not depth and self.code[i] == ";"):
                return start, i
        return start, len(self.code)

    def where(self, a: int, b: int, deep: int = 0) -> _Where | None:
        """The place that an expression stands for; None = the text does not say it."""
        if (name := _plain(self.text[a:b])) is not None:
            return _Where(name)
        if (m := _FINDER.search(self.code, a, b)) and m["what"] != "control":
            args, _ = self.args(m.end() - 1)
            inner = self.where(*args[0], deep) if args else None
            return inner and _Where(inner.region, m["what"] != "region")
        if deep < 3 and _ID.fullmatch(word := self.text[a:b].strip().removesuffix("!")):
            return self.where(*found, deep + 1) if (found := self.value(word, a)) else None
        return None

    # -- the imports
    def imports(self) -> Iterator[Fault]:
        for rx in (_IMPORT, _BARE_IMPORT):
            for m in rx.finditer(self.code):
                if not (lex := _LEX.match(self.text, m.start("at"))):
                    continue
                source, end = lex[0][1:-1], lex.end()
                kit = re.sub(r"\.tsx?$", "", source) == "./kit/page"
                if source != "vitest" and not kit:
                    yield self.fault(
                        m.start(),
                        end,
                        "a test of the page imports from `./kit/page` and `vitest` only",
                    )
                elif rx is _IMPORT:
                    yield from self.taken(m, end, kit)
                elif kit:
                    yield self.fault(
                        m.start(), end, "import from the kit by name at the top of the file"
                    )

    def taken(self, m: re.Match[str], end: int, kit: bool) -> Iterator[Fault]:
        what = m["what"].strip()
        if what.startswith("type "):
            return
        if not (what.startswith("{") and what.endswith("}")) or re.search(r"\bas\b", what):
            if kit:
                yield self.fault(
                    m.start(), end, "import the helpers of the kit under their own names"
                )
            return
        if kit:
            self.brackets.append(m.start("what") + m["what"].index("{") + 1)
        for name in filter(None, (x.strip() for x in what[1:-1].split(","))):
            if kit and name not in (*HELPERS, *_ERRORS) and not name.startswith("type "):
                has = f"the kit has no `{name}`; it has {', '.join(HELPERS)}"
                yield self.fault(m.start(), end, has, never=True)
            elif not kit and name == "vi":
                yield self.fault(m.start(), end, "leave `vi` out: the kit is the service already")
            self.imported |= {name} if kit else set()

    # -- the names
    def find(self, m: re.Match[str]) -> Iterator[Fault]:
        what, (args, end) = m["what"], self.args(m.end() - 1)
        if not args:
            return
        if _NULL.match(self.code, end):
            why = (
                f"`{what}` never gives null: it throws when nothing is there. That it is not there: "
                f"`expect(gone(() => {one_line(self.text[m.start() : end], 60)})).toBe(true)`"
            )
            if what != "rows":
                yield self.fault(m.start(), end, why, never=True)
        at = self.where(*args[0])
        r = self.of.get(at.region) if at else None
        if at and r is None:
            if _plain(self.text[slice(*args[0])]) is not None:  # else it is told where it stands
                has = self.listed(self.open(self.names.regions))
                why = f"the page has no region {_js(at.region)}. Its regions: {has}"
                yield self.fault(m.start(), end, why, never=True)
            return
        if r and r.owner in self.later:
            yield self.fault(m.start(), end, self.too_early(f"region {_js(r.name)}", r.owner), True)
            return
        if at is None and what != "control" and not self.is_element(*args[0]):
            yield self.fault(m.start(), end, self.not_text("region"))
        if what in ("row", "rows") and r and not r.row:
            why = f"the region {_js(r.name)} has no rows. Use `control({_js(r.name)}, KIND, NAME)`"
            yield self.fault(m.start(), end, why, never=True)
        if what == "control" and len(args) > 1:
            yield from self.control(m.start(), end, args, at, r)

    def control(
        self, start: int, end: int, args: list[tuple[int, int]], at: _Where | None, r: Region | None
    ) -> Iterator[Fault]:
        kind = _plain(self.text[slice(*args[1])])
        name = _plain(self.text[slice(*args[2])]) if len(args) > 2 else ""
        near = list(r.placed() if r else self.names.placed())
        mend = self.called(args, [p for p in near if p.is_key and p.control.kind == kind])
        if kind is None or name is None:
            why = self.not_text("kind and the name of a control")
            yield self.fault(start, end, why, mend=mend)
            return
        if kind in _LISTS and (read := _READS.match(self.code, end)):
            yield self.fault(start, read.end(1), self.all_options(self.text[start:end]))
        fits = [p for p in near if (p.control.kind, p.control.name) == (kind, name)]
        placed = [p for p in fits if not (r and at) or p.in_row == at.in_row]
        if placed:
            if all(p.control.owner in self.later for p in placed):
                p = placed[0]
                yield self.fault(start, end, self.too_early(p.control.told, p.control.owner), True)
            elif kind == "text" and not any(p.is_key for p in placed):
                yield from self.value_read(start, end, args, name, r if at and at.in_row else None)
            return
        told = f"{kind} {_js(name)}" if name or kind not in NAMELESS else kind
        if fits:
            why = f"write `{_call(fits[0])}`: that is its place"
            in_a_row = r and at and not at.in_row and all(p.in_row for p in fits)
            mend = self.the_row(start, args[0], r) if r and in_a_row else ()
            yield self.fault(start, end, why, never=True, mend=mend)
            return
        where = f"{'a row of ' if at and at.in_row else ''}{_js(r.name)}" if r else "the page"
        here = [p for p in near if not (r and at) or p.in_row == at.in_row]
        more = [p for p in self.names.placed() if (p.control.kind, p.control.name) == (kind, name)]
        has = self.listed(self.usable(more or here))
        lead = "It is elsewhere" if more else "What is there"
        why = f"{where} has no {told}. {lead}: {has}"
        if more and r and _IN_GONE.search(self.code[:start]):
            why = f"{where} never has {told}: the list of the names says it already. Leave this line out"
        elif kind == "text" and r and not (at and at.in_row) and name in self.answers():
            alert = any(p.control.kind == "alert" and not p.in_row for p in self.open_in(r))
            shown = f'control({_js(r.name)}, "alert")' if alert else f"region({_js(r.name)})"
            why = (
                "that is what the service says, and no list of names has it. Write "
                f"`expect({shown}.textContent).toContain({_js(name)})`"
            )
        elif any(p.is_key and p.control.kind == kind for p in here):
            why += ". The name in brackets is written as it stands: it is what the row is called"
        yield self.fault(start, end, why, never=True, mend=mend)

    def the_row(
        self, start: int, where: tuple[int, int], r: Region
    ) -> tuple[tuple[int, int, str], ...]:
        """`control("Items", "checkbox", "Done")` where each row has one: the row is meant that the
        test looks for, when the service holds this one alone and the test adds none."""
        found = [(m.start(), self.args(m.end() - 1)[1]) for m in _BLOCK.finditer(self.code)]
        block = next(((a, b) for a, b in found if a < start < b), None)
        if (
            block is None
            or not r.row
            or re.search(r"(?<![\w$.])fill\s*\(", self.code[slice(*block)])
        ):
            return ()
        rows: list[str | None] = []
        for m in _API.finditer(self.code):
            args, _ = self.args(m.start("at"))
            if m["what"] != "seed" or any(a <= m.start() < b for a, b in found if a != block[0]):
                continue  # of another test
            path, home = _plain(self.raw(args[0])) if args else None, r.row.collection
            if path is None or _whole(path, home) == home:
                held = args[1] if len(args) > 1 else (0, 0)
                key = re.search(rf"\b{re.escape(r.row.key)}\s*:\s*", self.code[slice(*held)])
                said = _LEX.match(self.text, held[0] + key.end()) if key else None
                one = self.code.count("{", *held) == 1 and "..." not in self.code[slice(*held)]
                rows.append(
                    _plain(said[0]) if said and one and block[0] < m.start() < block[1] else None
                )
        keys = set[str | None]()
        for m in _FINDER.finditer(self.code, *block):
            args, _ = self.args(m.end() - 1)
            if m["what"] == "row" and args:
                at = self.where(*args[0])
                if at is None or at.region == r.name:
                    keys.add(_plain(self.raw(args[1])) if at and len(args) > 1 else None)
        if len(rows) != 1 or rows[0] is None or keys != {rows[0]}:
            return ()
        right = (*self.inside(where), f"row({_js(r.name)}, {_js(rows[0])})")
        if "row" in self.imported:
            return (right,)
        top = self.brackets
        return ((top[0], top[0], " row,"), right) if len(top) == 1 else ()

    def open_in(self, r: Region) -> list[Placed]:
        return [p for p in r.placed() if p.control.owner not in self.later]

    def answers(self) -> set[str]:
        """The texts in what the test lets the service answer."""
        found = [
            self.args(m.start("at")) for m in _API.finditer(self.code) if m["what"] == "answer"
        ]
        texts = (_LEX.finditer(self.text, args[-1][0], end) for args, end in found if args)
        return {said for each in texts for x in each if (said := _plain(x[0]))}

    def key(self, a: int, b: int, deep: int = 0) -> str:
        """By what the row was found that an expression stands for, as it is written there."""
        found = [m for m in _FINDER.finditer(self.code, a, b) if m["what"] == "row"]
        if len(found) == 1:
            args, _ = self.args(found[0].end() - 1)
            return self.raw(args[1]) if len(args) > 1 else ""
        if not found and deep < 3 and _ID.fullmatch(word := self.raw((a, b)).removesuffix("!")):
            return self.key(*at, deep + 1) if (at := self.value(word, a)) else ""
        return ""

    def called(
        self, args: list[tuple[int, int]], keyed: list[Placed]
    ) -> tuple[tuple[int, int, str], ...]:
        """`control(row("Items", "Milk"), "button", "Milk")`: its name is `"{title}"`."""
        if len(args) < 3 or len(keyed) != 1 or not (key := self.key(*args[0])):
            return ()
        name = self.raw(args[2])
        same = name == key if _ID.fullmatch(name) else _plain(name) == _plain(key) is not None
        return ((*self.inside(args[2]), _js(keyed[0].control.name)),) if same else ()

    def value_read(
        self, start: int, end: int, args: list[tuple[int, int]], name: str, r: Region | None
    ) -> Iterator[Fault]:
        """A text that is found by its words, and then is to be another one."""
        head, tail = _EXPECT.search(self.code[:start]), _IS_TEXT.match(self.code, end)
        if not head or not tail:
            return
        wanted, close = self.args(tail.start("at"))
        said = self.raw(wanted[0]) if wanted else ""
        text = _plain(said)
        if name in text if text is not None else not re.match(r"day\s*\(", said):
            return
        why = f"a text is found by its words, so this is {_js(name)} itself and never `{said}`. "
        where, better = self.raw(args[0]), ""
        same = [
            p.control for p in (self.open_in(r) if r else ()) if p.in_row and p.control.name == name
        ]
        choice = next((c.kind for c in same if c.kind in _LISTS), "")
        if text == "":
            why += "That it is not there: `expect(gone(() => control(…))).toBe(true)`"
        elif choice:  # the text of the row has all its options
            is_chosen = f"chosen(control({where}, {_js(choice)}, {_js(name)}))"
            better = f"expect({is_chosen}).toBe({said})"
        else:
            better = f"expect({where}.textContent).toContain({said})"
        why += f"What is shown there: `{better}`" if better else ""
        simple = _ID.fullmatch(where) or re.match(r"row\s*\(", where)
        sure = better and r and simple and len(same) == 1 + bool(choice)
        mend = ((head.start(), close, better),) if sure else ()
        yield self.fault(head.start(), close, why, never=True, mend=mend)

    # -- the service
    def paths(self) -> Iterator[Fault]:
        """The paths that the stand-in does not know: it throws there, before the page counts."""
        homes = list(self.routes.get("collections", ()))
        for m in _API.finditer(self.code):
            what, (args, end) = m["what"], self.args(m.start("at"))
            place = args[0 if what in ("seed", "rows") else 1 :][:1]
            if (
                not self.routes
                or not place
                or (path := _plain(self.text[slice(*place[0])])) is None
            ):
                continue
            real, told = homes, "the collections are"
            if what in ("answer", "sent"):
                method = _plain(self.text[slice(*args[0])])
                if method is None:
                    continue
                if what == "sent" and method == "GET":
                    why = "`api.sent` is for what the page writes, and a GET sends nothing. Leave it out"
                    yield self.fault(m.start(), end, why, never=True)
                    continue
                operations = self.routes.get("operations", ())
                real = [o["path"] for o in operations if o["method"] == method]
                told = f"for {method} there are"
                right = any(_fits(_segments(path), _segments(x)) for x in real) and path[:1] == "/"
            else:
                right = path in homes
            if right:
                continue
            meant = {x for r in real if (x := _whole(path, r))}
            has = f"{told}: {self.listed([f'`{x}`' for x in dict.fromkeys(real)])}"
            mend = ((*self.inside(place[0]), _js(*meant)),) if len(meant) == 1 else ()
            has = f"write `{next(iter(meant))}`" if mend else has
            why = f"the contract has no `{path}` for `api.{what}`; {has}"
            yield self.fault(m.start(), end, why, never=True, mend=mend)

    def usable(self, found: Iterable[Placed]) -> list[str]:
        return [
            f"`{_call(p)}`"
            for p in found
            if p.control.owner not in self.later and p.region.owner not in self.later
        ]

    def open(self, found: Iterable[Region]) -> list[str]:
        return [_js(r.name) for r in found if r.owner not in self.later]

    @staticmethod
    def listed(what: list[str]) -> str:
        more = f" and {len(what) - _THERE} more" if len(what) > _THERE else ""
        return (", ".join(what[:_THERE]) or "nothing that is built by then") + more

    def too_early(self, what: str, owner: str) -> str:
        return (
            f"{what} is built by {owner}, after {self.feature}: the test would be red until then. Show "
            "this feature without it"
        )

    @staticmethod
    def not_text(what: str) -> str:
        return (
            f"the {what} must stand in the call as plain text, else nobody can look it up in the "
            "names of the page. Write each call out; only the key of a row may be a variable"
        )

    @staticmethod
    def all_options(found: str) -> str:
        return (
            "that is no word of what is chosen: a select has the text of all its options. Write "
            f"`chosen({one_line(found, 70)})`"
        )

    def is_element(self, a: int, b: int) -> bool:
        """A row in a callback (`rows("Items").map((r) => control(r, …))`): its place is not told."""
        return bool(_ID.fullmatch(word := self.text[a:b].strip())) and not self.value(word, a)

    # -- the calls
    def calls(self) -> Iterator[Fault]:
        missing: dict[str, tuple[int, int]] = {}
        for m in _CALL.finditer(self.code):
            what = m["what"] or m["api"]
            if what not in self.imported and what not in self.own:
                missing.setdefault(what, m.span())
                continue
            if what in ("open", "reload", "eventually") and _IDLE.search(self.code[: m.start()]):
                yield self.fault(*m.span(), f"write `await {what}(…)`: else the test does not wait")
            if what == "gone":
                yield from self.gone(m)
        for name, (a, b) in missing.items():
            why = f"`{name}` is not imported: add it to the import from `./kit/page`"
            at = self.brackets
            mend = ((at[0], at[0], f" {name},"),) if len(at) == 1 else ()
            yield self.fault(a, b, why, never=True, mend=mend)
        for m in _OWN.finditer(self.code):
            if m[1] in HELPERS and (m[1] in self.imported or "function" in m[0]):
                why = f"`{m[1]}` is a helper of the kit: import it, and write no other one"
                yield self.fault(m.start(), m.end(), why)
        for m in re.finditer(r"(?<![\w$.])([A-Za-z_$][\w$]*)", self.code):
            read = _READS.match(self.code, m.end())
            if read and self.is_list(m[1], m.start()):
                yield self.fault(m.start(), read.end(1), self.all_options(m[1]))

    def is_list(self, name: str, at: int) -> bool:
        found = self.value(name, at)
        call = found and _FINDER.search(self.code, *found)
        if not call or call["what"] != "control":
            return False
        args, _ = self.args(call.end() - 1)
        return len(args) > 1 and _plain(self.text[slice(*args[1])]) in _LISTS

    def gone(self, m: re.Match[str]) -> Iterator[Fault]:
        args, end = self.args(m.end() - 1)
        inside = self.text[slice(*args[0])].strip() if args else ""
        if (
            args
            and not re.search(r"=>|\bfunction\b", inside)
            and not (_ID.fullmatch(inside) and inside in self.own)
        ):
            why = f"`gone` takes a function: `gone(() => {one_line(inside, 60)})`"
            yield self.fault(m.start(), end, why, never=True)
        elif not re.search(r"\bexpect\s*\(\s*$", self.code[: m.start()]):
            why = "`gone` only answers, it does not fail. Write `expect(gone(() => …)).toBe(true)`"
            yield self.fault(m.start(), end, why)


def kit_faults(
    text: str,
    names: PageNames,
    feature: str,
    later: Collection[str],
    routes: Mapping[str, Any] | None = None,
) -> list[Fault]:
    """What is wrong with a test that is to use the kit alone, in the order of its lines. ``later``:
    the features that are built after ``feature``; ``routes``: the data of ``routes.json``."""
    t = _Test(text, names, feature, later, routes or {})
    out = list(t.imports())
    for m in _FINDER.finditer(t.code):
        if m["what"] in t.imported or m["what"] not in t.own:
            out += t.find(m)
    out += t.calls()
    out += t.paths()
    for rx, why in _OTHER_WAYS:
        # Once for each: the same is wrong with the others.
        if found := [m for m in rx.finditer(t.code) if not _in_import(t.code, m.start())]:
            m = found[0]
            line_end = t.code.find("\n", m.start())
            more = f" (and {len(found) - 1} more of the kind)" if len(found) > 1 else ""
            out.append(t.fault(m.start(), line_end if line_end > 0 else len(text), f"{why}{more}"))
    return sorted(dict.fromkeys(out), key=lambda f: f.line)


def _in_import(code: str, at: int) -> bool:
    return code[code.rfind("\n", 0, at) + 1 : at].lstrip().startswith("import ")


def mended(text: str, look: Callable[[str], list[Fault]]) -> tuple[str, list[str]]:
    """The test with all mended that can only mean one thing, and what was done. ``look`` tells
    what is wrong with a text: a change is kept only when less is wrong after it."""
    found, done = look(text), list[str]()
    while True:
        for f in found:
            new = text
            for a, b, right in sorted(f.mend, reverse=True):
                new = new[:a] + right + new[b:]
            if f.mend and len(left := look(new)) < len(found):
                rights = " ".join(right.strip(" ,") for _, _, right in f.mend)
                done.append(f"line {f.line}: `{f.code}`: `{rights}`")
                text, found = new, left
                break
        else:
            return text, done


def faults_text(found: Iterable[Fault]) -> str:
    """The lines for the writer of the test, joined as those of a list are."""
    rows = list(dict.fromkeys(f.said for f in found))
    more = [f"… and {len(rows) - _SHOWN} more"] if len(rows) > _SHOWN else []
    return "\n- ".join([*rows[:_SHOWN], *more])


__all__ = [
    "EXAMPLE",
    "HELPERS",
    "IMPORTS",
    "NOTES",
    "START",
    "Fault",
    "calls_text",
    "faults_text",
    "kit_faults",
    "mended",
]

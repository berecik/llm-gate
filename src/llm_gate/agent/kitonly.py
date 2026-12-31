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
from collections.abc import Collection, Iterable, Iterator
from dataclasses import dataclass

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
    "when it is installed."
)
NOTES = """\
Everything on the page is found with the kit, by the names listed above and in no other way: no \
`screen`, no `document`, no `fetch`, no `vi`, and no function of yours that searches the page. What \
the kit has:
  - `api.seed("/items", { title: "Milk" })`, or a list of rows: what the service holds. Call it before \
`await open()`. The fields are those of the contract, ids count from 1, and what you leave out gets a \
default. A field like `list_name` beside `list_id` is looked up: seed that list first, and give the id.
  - The stand-in keeps to the contract by itself: it stores, filters and refuses. Only for what the \
contract does not tell (a certain refusal, a failure): `api.answer("POST", "/items", 422, { detail: \
"…" })`. `api.sent("POST", "/items")` is the list of the bodies that the page has sent; what it reads \
is not counted.
  - `region(NAME)`, `control(WHERE, KIND, NAME)`, `row(WHERE, KEY)` and `rows(WHERE)` find things. WHERE \
is the name of a region, or a row that `row` gave. All but `rows` throw when the thing is not there: \
that it is found is the proof, and it is never null. Names stand in the call as plain text, letter by \
letter. What a row shows: `row("Items", "Milk").textContent`.
  - `fill(ELEMENT, "text")`, `press(ELEMENT)` and `choose(ELEMENT, "text of the option")` act at once, \
without `await`.
  - `chosen(ELEMENT)` is the text of the option that is chosen, `checked(ELEMENT)` says whether a \
checkbox, radio or switch is on.
  - What the page loads or changes comes later: `await eventually(() => row("Items", "Milk"))` waits \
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

test("hello says that the title is missing", async () => {
  api.answer("POST", "/items", 422, { detail: "A title is required" });
  await open();
  press(control("Add an item", "button", "Add"));
  await eventually(() => control("Add an item", "text", "A title is required"));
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


def calls_text(names: PageNames, feature: str, later: Collection[str], file: str) -> str:
    """The names for the writer of the test of ``feature``, as calls of the kit: its own, and those
    that are built before it. ``later``: the features whose names it may not use; ``file``: where
    all names are."""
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
    return "\n".join([f"- the names on the page ({file}), as a test finds them:", *out])


# -- what is looked for in a test ------------------------------------------------------------------


@dataclass(frozen=True)
class Fault:
    line: int
    code: str
    why: str  # and what to write instead
    never: bool = False  # no page can pass this test, or not before a later feature is built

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


class _Test:
    def __init__(self, text: str, names: PageNames, feature: str, later: Collection[str]) -> None:
        self.text, self.code = text, _LEX.sub(_blank, text)  # both of one length
        self.names, self.feature, self.later = names, feature, later
        self.of = {r.name: r for r in names.regions}
        self.imported: set[str] = set()
        self.own = {m[1] for m in _OWN.finditer(self.code)}

    def fault(self, at: int, end: int, why: str, never: bool = False) -> Fault:
        line = self.code.count("\n", 0, at) + 1
        return Fault(line, one_line(self.text[at:end].strip(), 90), why, never)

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
        if kind is None or name is None:
            yield self.fault(start, end, self.not_text("kind and the name of a control"))
            return
        if kind in _LISTS and (read := _READS.match(self.code, end)):
            yield self.fault(start, read.end(1), self.all_options(self.text[start:end]))
        near = list(r.placed() if r else self.names.placed())
        fits = [p for p in near if (p.control.kind, p.control.name) == (kind, name)]
        placed = [p for p in fits if not (r and at) or p.in_row == at.in_row]
        if placed:
            if all(p.control.owner in self.later for p in placed):
                p = placed[0]
                yield self.fault(start, end, self.too_early(p.control.told, p.control.owner), True)
            return
        told = f"{kind} {_js(name)}" if name or kind not in NAMELESS else kind
        if fits:
            yield self.fault(start, end, f"write `{_call(fits[0])}`: that is its place", never=True)
            return
        where = f"{'a row of ' if at and at.in_row else ''}{_js(r.name)}" if r else "the page"
        here = [p for p in near if not (r and at) or p.in_row == at.in_row]
        more = [p for p in self.names.placed() if (p.control.kind, p.control.name) == (kind, name)]
        has = self.listed(self.usable(more or here))
        lead = "It is elsewhere" if more else "What is there"
        yield self.fault(start, end, f"{where} has no {told}. {lead}: {has}", never=True)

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
            yield self.fault(a, b, why, never=True)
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


def kit_faults(text: str, names: PageNames, feature: str, later: Collection[str]) -> list[Fault]:
    """What is wrong with a test that is to use the kit alone, in the order of its lines. ``later``:
    the features that are built after ``feature``."""
    t = _Test(text, names, feature, later)
    out = list(t.imports())
    for m in _FINDER.finditer(t.code):
        if m["what"] in t.imported or m["what"] not in t.own:
            out += t.find(m)
    out += t.calls()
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


def faults_text(found: Iterable[Fault]) -> str:
    """The lines for the writer of the test, joined as those of a list are."""
    rows = [f.said for f in found]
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
]

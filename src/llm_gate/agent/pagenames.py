# SPDX-License-Identifier: AGPL-3.0-or-later
"""The names on a page of a new project (``names.json``), fixed before anything is built: its
regions, the controls in each and in each row of a list, the feature that builds each of them,
and what every quoted word of the acceptance lines is. The tests of the page and its builders
read the same list, so that neither has to guess a name.

A model writes the list. :func:`read_names` tells what is wrong with its shape, in lines that
go back to that model; :mod:`.pagechecks` tells whether what it says is right."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

from llm_gate.agent.webtext import one_line

NAMES_FILE = "names.json"
NAMES_VERSION = 1

REGION_ROLES = ("region", "form", "navigation", "dialog")
ROW_ROLES = ("listitem", "row")
#: ``start``: there when the page opens and every collection has one row.
SHOWN = ("start", "later")
SAID_AS = ("region", "control", "text", "data")
#: Found by role and name.
BY_ROLE = (
    *("button", "link", "textbox", "searchbox", "spinbutton", "checkbox", "radio", "switch"),
    *("combobox", "listbox", "tab", "heading", "list", "table"),
)
#: Found by label and input type: some of them have no role.
BY_LABEL = ("date", "time", "datetime-local", "color", "password", "file")
#: Found by role alone, so there is at most one of each in a region.
NAMELESS = ("alert", "status")
KINDS = (*BY_ROLE, *BY_LABEL, "text", *NAMELESS)


@dataclass(frozen=True)
class Control:
    kind: str
    name: str
    owner: str  # the feature that builds it
    shown: str

    @property
    def told(self) -> str:
        if self.kind in NAMELESS and not self.name:
            return self.kind
        return f"{one_line(self.kind, 40)} {quote(self.name)}"


@dataclass(frozen=True)
class Row:
    """What each row of the list in a region has."""

    role: str
    collection: str  # a path of the contract
    key: str  # the field whose value is shown in the row and tells it from the others
    controls: tuple[Control, ...]


@dataclass(frozen=True)
class Region:
    role: str
    name: str
    owner: str
    users: tuple[str, ...]  # features that add to it or read it
    shown: str
    controls: tuple[Control, ...]
    row: Row | None = None

    @property
    def told(self) -> str:
        return f"region {quote(self.name)}"

    def of(self, feature: str) -> bool:
        return feature == self.owner or feature in self.users

    def placed(self) -> Iterator[Placed]:
        yield from (Placed(self, c) for c in self.controls)
        yield from (Placed(self, c, True) for c in (self.row.controls if self.row else ()))


@dataclass(frozen=True)
class Placed:
    """A control and where it is."""

    region: Region
    control: Control
    in_row: bool = False

    @property
    def is_key(self) -> bool:
        """Is its name what the row is called? The list has it as ``{title}``, with the key of the
        rows in the brackets: the name itself is data."""
        key = self.region.row.key if self.region.row else ""
        return self.in_row and self.control.name == f"{{{key}}}"

    @property
    def told(self) -> str:
        where = "a row of " if self.in_row else ""
        return f"{self.control.told} in {where}{self.region.told}"


@dataclass(frozen=True)
class Said:
    """What a quoted word of a feature's acceptance lines is."""

    feature: str
    word: str
    what: str  # "as" in the file


@dataclass(frozen=True)
class PageNames:
    page: str  # the id of its service
    regions: tuple[Region, ...]
    said: tuple[Said, ...]

    def placed(self) -> list[Placed]:
        return [p for r in self.regions for p in r.placed()]


def quote(text: str) -> str:
    """A name in a line for the writer of the list."""
    return f'"{one_line(text, 200)}"'


def plain(text: str) -> str:
    """With single blanks, as a test of a page reads a text."""
    return " ".join(text.split())


# -- reading ---------------------------------------------------------------------------------


#: Stands for what is no object: that is one fault, not one more for each key.
_NO_ENTRY: Mapping[str, Any] = {}


class _Reader:
    """Takes the list apart and notes each fault of its shape. What has one is read as empty."""

    def __init__(self) -> None:
        self.faults: list[str] = []

    def entry(self, v: Any, where: str, keys: tuple[str, ...]) -> Mapping[str, Any]:
        if not isinstance(v, dict):
            self.faults.append(f"{where} must be an object with {', '.join(keys)}")
            return _NO_ENTRY
        self.faults += [f"{where}: unknown key {quote(k)}" for k in v if k not in keys]
        return v

    def text(self, d: Mapping[str, Any], key: str, where: str, *, empty: bool = False) -> str:
        v = d.get(key)
        # Half of a surrogate pair is legal in JSON and can be written to no file.
        if isinstance(v, str) and (v or empty) and not re.search("[\ud800-\udfff]", v):
            return v
        if d is not _NO_ENTRY:
            self.faults.append(f'{where}: "{key}" is missing or no text')
        return ""

    def rows(self, d: Mapping[str, Any], key: str, where: str) -> list[tuple[Any, str]]:
        v = d.get(key)
        if isinstance(v, list):
            at = f"{where}.{key}" if where else key
            return [(x, f"{at}[{n}]") for n, x in enumerate(v)]
        if d is not _NO_ENTRY:
            self.faults.append(f'{where}: "{key}" is missing or no list')
        return []

    def controls(self, d: Mapping[str, Any], where: str) -> tuple[Control, ...]:
        out = []
        for v, at in self.rows(d, "controls", where):
            c = self.entry(v, at, ("kind", "name", "owner", "shown"))
            name = self.text(c, "name", at, empty=True)
            rest = (self.text(c, k, at) for k in ("kind", "owner", "shown"))
            kind, owner, shown = rest
            out.append(Control(kind, name, owner, shown))
        return tuple(out)

    def row(self, v: Any, where: str) -> Row:
        d = self.entry(v, where, ("role", "collection", "key", "controls"))
        role, collection, key = (self.text(d, k, where) for k in ("role", "collection", "key"))
        return Row(role, collection, key, self.controls(d, where))

    def region(self, v: Any, where: str) -> Region:
        keys = ("role", "name", "owner", "users", "shown", "controls", "row")
        d = self.entry(v, where, keys)
        name = self.text(d, "name", where, empty=True)
        role, owner, shown = (self.text(d, k, where) for k in ("role", "owner", "shown"))
        users = [x for x, _ in self.rows(d, "users", where)]
        if not all(isinstance(x, str) for x in users):
            self.faults.append(f'{where}: "users" must be a list of the ids of features')
            users = []
        row = self.row(d["row"], f"{where}.row") if d.get("row") is not None else None
        return Region(role, name, owner, tuple(users), shown, self.controls(d, where), row)

    def said(self, v: Any, where: str) -> Said:
        d = self.entry(v, where, ("feature", "word", "as"))
        feature, word, what = (self.text(d, k, where) for k in ("feature", "word", "as"))
        return Said(feature, plain(word), what)


def read_names(text: str) -> tuple[PageNames | None, list[str]]:
    """The list in the text of ``names.json``, or None and what is wrong with its shape.
    Whether what it says is right is told by :func:`problems`."""
    try:
        data = json.loads(text)
    except (ValueError, RecursionError) as exc:
        return None, [f"{NAMES_FILE} is no JSON: {one_line(str(exc), 200)}"]
    if (
        not isinstance(data, dict)
        or type(data.get("version")) is not int
        or data["version"] != NAMES_VERSION
        or not isinstance(data.get("regions"), list)
        or not data["regions"]
        or not isinstance(data.get("said"), list)
    ):
        fault = (
            f'{NAMES_FILE} must be an object with version {NAMES_VERSION}, "regions" and "said";'
            ' "regions" and "said" are lists, and there is at least one region'
        )
        return None, [fault]
    r = _Reader()
    r.entry(data, NAMES_FILE, ("version", "page", "regions", "said"))
    names = PageNames(
        r.text(data, "page", NAMES_FILE),
        tuple(r.region(v, at) for v, at in r.rows(data, "regions", "")),
        tuple(r.said(v, at) for v, at in r.rows(data, "said", "")),
    )
    return (None, r.faults) if r.faults else (names, [])


# -- for those who use the list --------------------------------------------------------------


def after(names: PageNames) -> dict[str, set[str]]:
    """Feature → the owners of the regions it uses: they are built before it."""
    out: dict[str, set[str]] = {}
    for r in names.regions:
        for user in r.users:
            if user != r.owner:
                out.setdefault(user, set()).add(r.owner)
    return out


def controls_of(names: PageNames, feature: str) -> list[Placed]:
    """The controls that the feature builds."""
    return [p for p in names.placed() if p.control.owner == feature]


def start_of(names: PageNames, feature: str) -> tuple[list[Region], list[Placed]]:
    """The regions and the controls of the feature that are there when the page opens. Those in
    a row need a row to be seen."""
    regions = [r for r in names.regions if r.owner == feature and r.shown == "start"]
    return regions, [p for p in controls_of(names, feature) if p.control.shown == "start"]


def part_of(names: PageNames, feature: str) -> str:
    """The feature's part of the list as text for its builder; "" = it has none."""
    when = {"start": "there when the page opens", "later": "comes later"}
    out = []
    for r in names.regions:
        if not r.of(feature):
            continue
        whose = "you build it" if r.owner == feature else f"{r.owner} builds it, you add to it"
        out.append(f"- {r.told} (role {r.role}, {when[r.shown]}): {whose}")
        if r.row:
            out.append(
                f"  - each row has the role {r.row.role}, stands for one of {r.row.collection}"
                f" and shows its {r.row.key}"
            )
        for p in r.placed():
            if p.control.owner == feature:
                place = "in each row: " if p.in_row else ""
                called = f" (its name is the {r.row.key} itself)" if r.row and p.is_key else ""
                out.append(f"  - {place}{p.control.told}{called}, {when[p.control.shown]}")
        others = [
            f"{p.control.told}{' in each row' if p.in_row else ''} ({p.control.owner})"
            for p in r.placed()
            if p.control.owner != feature
        ]
        if others:
            out.append(f"  - built by others, not by you: {', '.join(others)}")
    return "\n".join(out)


__all__ = [
    "KINDS",
    "NAMES_FILE",
    "NAMES_VERSION",
    "REGION_ROLES",
    "ROW_ROLES",
    "SAID_AS",
    "SHOWN",
    "Control",
    "PageNames",
    "Placed",
    "Region",
    "Row",
    "Said",
    "after",
    "controls_of",
    "part_of",
    "plain",
    "quote",
    "read_names",
    "start_of",
]

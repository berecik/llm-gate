# SPDX-License-Identifier: AGPL-3.0-or-later
"""What llm-gate mends itself in a list of the names on a page (:mod:`.pagenames`), so that no
capital letter costs a try of its writer: the spelling of what the specification quotes, a feature
that is missing in the "users" of a region, and a control of each row that stands beside the rows.
The quoted word decides, also for the name of a region or a control: tests and builders find a thing by the name in the list, letter by letter."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Sequence
from dataclasses import asdict
from typing import Any

from llm_gate.agent.pagechecks import WORDS, for_each_row
from llm_gate.agent.pagenames import Control, PageNames, Region, plain, read_names
from llm_gate.agent.spec import Feature

_Path = tuple[str | int, ...]
#: Places in the data of the list, each with its new value.
_Change = list[tuple[_Path, Any]]


def into_rows(text: str, features: Sequence[Feature]) -> str:
    """The text of the list with the controls that are one for each row in the row."""
    while (names := read_names(text)[0]) and (change := next(_rows(names, features), None)):
        text = _with(text, change)
    return text


def mended(
    text: str,
    words: Sequence[tuple[str, str]],
    check: Callable[[str], list[str]],
    features: Sequence[Feature] = (),
) -> str:
    """The text of the list with all mended that has one right answer; the same text when there
    is no such thing. ``words``: the quoted ones, (feature, word), of ``features``. ``check`` tells
    what is wrong with a text: a change is kept only when less is wrong after it."""
    wrong = check(text)
    while wrong and (names := read_names(text)[0]):
        for change in (*_rows(names, features), *_changes(names, words)):
            new = _with(text, change)
            left = check(new)
            # A user more may close a circle of features that wait for each other.
            adds_user = change[0][0][-1] == "users"
            if len(left) < len(wrong) and (not adds_user or set(left) < set(wrong)):
                text, wrong = new, left
                break
        else:
            break
    return text


def _with(text: str, change: _Change) -> str:
    data = json.loads(text)
    for (*way, last), value in change:
        at = data
        for step in way:
            at = at[step]
        at[last] = value
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def _rows(names: PageNames, features: Sequence[Feature]) -> Iterator[_Change]:
    for p, _ in for_each_row(names, features):
        n, row = names.regions.index(p.region), p.region.row
        assert row is not None
        if all(c.name != p.control.name for c in row.controls):
            yield [
                (("regions", n, "controls"), _plain(p.region.controls, p.control)),
                (("regions", n, "row", "controls"), [*_plain(row.controls), asdict(p.control)]),
            ]


def _plain(controls: Sequence[Control], but: Control | None = None) -> list[dict[str, str]]:
    return [asdict(c) for c in controls if c != but]


def _near(a: str, b: str) -> bool:
    """The same but for capitals, blanks around it and a full stop at its end."""
    x, y = (plain(plain(s).casefold().removesuffix(".")) for s in (a, b))
    return x == y != ""


def _changes(names: PageNames, words: Sequence[tuple[str, str]]) -> Iterator[_Change]:
    told = {(s.feature, s.word) for s in names.said}
    for n, s in enumerate(names.said):
        if (s.feature, s.word) not in words:
            near = [w for f, w in words if f == s.feature and _near(w, s.word)]
            if len(near) == 1 and (s.feature, near[0]) not in told:
                yield [(("said", n, "word"), near[0])]
        elif s.what in ("region", "control", "text"):
            yield from _name(names, s.feature, s.word, s.what)
    for n, r in enumerate(names.regions):
        for p in r.placed():
            if not r.of(p.control.owner):
                yield _user(n, r, p.control.owner)


def _user(n: int, r: Region, feature: str) -> _Change:
    return [(("regions", n, "users"), [*r.users, feature])]


def _name(names: PageNames, feature: str, word: str, what: str) -> Iterator[_Change]:
    """The region or control that is said gets the name that is quoted."""
    own = [
        (path, name)
        for n, r in enumerate(names.regions)
        if r.of(feature)
        for path, name in _names_in(n, r, what)
    ]
    if any(name == word for _, name in own):
        return
    near = [(path, name) for path, name in own if _near(name, word)]
    there = next((n for n, r in enumerate(names.regions) if r.name == word), None)
    if not near and what == "region" and there is not None:
        # The names of regions are unique, so this one is meant.
        yield _user(there, names.regions[there], feature)
    if len(near) != 1:
        return
    ((path, old),) = near
    n = int(path[1])
    r = names.regions[n]
    paths = [path]
    if what == "region" or (what == "text" and r.name == old):
        # A region is often named by its heading: the two stay the same.
        if there is not None:
            return
        headings = [
            ("regions", n, "controls", i, "name")
            for i, c in enumerate(r.controls)
            if c.kind == "heading" and c.name == old
        ]
        paths = list(dict.fromkeys([path, ("regions", n, "name"), *headings]))
    yield [(p, word) for p in paths]


def _names_in(n: int, r: Region, what: str) -> Iterator[tuple[_Path, str]]:
    """Each name in the region ``n`` that is one of ``what``, and its place."""
    if what == "region":
        yield ("regions", n, "name"), r.name
        return
    for way, controls in (
        (("controls",), r.controls),
        (("row", "controls"), r.row and r.row.controls),
    ):
        for i, c in enumerate(controls or ()):
            if (c.kind in WORDS) == (what == "text"):
                yield ("regions", n, *way, i, "name"), c.name


__all__ = ["into_rows", "mended"]

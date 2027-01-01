# SPDX-License-Identifier: AGPL-3.0-or-later
"""Whether the list of the names on a page (:mod:`.pagenames`) can be used: its parts agree with
each other, with the specification and with the contract. Each problem is one line for the model
that wrote the list. Code cannot know whether "Milk" is data or a button: it only sees that the
model decided."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Collection, Iterable, Iterator, Mapping

from llm_gate.agent.pagenames import (
    KINDS,
    NAMELESS,
    REGION_ROLES,
    ROW_ROLES,
    SAID_AS,
    SHOWN,
    PageNames,
    Placed,
    Region,
    after,
    plain,
    quote,
)
from llm_gate.agent.spec import Feature, ProjectSpec, needs_all

WORDS = ("text", "heading")  # what a page says; a person operates the others
_NOT_OPERATED = (*WORDS, "list", "table", *NAMELESS)
_LONGEST = 80
_QUOTED = re.compile(r'"([^"]+)"|“([^“”]+)”')


def quoted(features: Iterable[Feature]) -> list[tuple[str, str]]:
    """(feature, word) for each text in double quotes in the acceptance lines, once. Single
    quotes are apostrophes too. A path, JSON or a text of several lines is no word of a page."""
    out: dict[tuple[str, str], None] = {}
    for f in features:
        for line in f.acceptance:
            for m in _QUOTED.finditer(line):
                word = m[1] or m[2]
                if not re.search(r"[/{\n]", word) and plain(word):
                    out[f.id, plain(word)] = None
    return list(out)


def problems(
    names: PageNames,
    spec: ProjectSpec,
    features: Collection[str] | None = None,
    collections: Mapping[str, Collection[str]] | None = None,
) -> list[str]:
    """All that is wrong with the list, one line each; ``[]`` = it can be used.

    ``features``: the ids of those that this page shows; None = those that the specification
    gives to the page or to no service. ``collections``: path → fields of an answer, from the
    contract; None = the rows are not held against it."""
    if features is None:
        features = [f.id for f in spec.features if f.service in ("", names.page)]
    mine = [f for f in spec.features if f.id in features]
    ids = [f.id for f in mine]
    out = []
    if names.page not in (services := [s.id for s in spec.services]):
        out.append(
            f'"page" is {quote(names.page)}; use the id of its service: {", ".join(services)}'
        )
    out += _words_known(names)
    out += _unique(names)
    out += _owners(names, ids)
    out += [
        f"{p.told} is shown at the start, but its region is not"
        for p in names.placed()
        if p.control.shown == "start" and p.region.shown == "later"
    ]
    out += [
        f"{p.told}: {p.control.owner} says {quote(words)}, so there is one for each row. List it in "
        'the "controls" of the "row"'
        for p, words in for_each_row(names, mine)
    ]
    out += _said(names, mine)
    out += _circles(names, ids, needs_all(spec.features))
    if collections is not None:
        out += _rows(names, collections)
    return out


def _words_known(names: PageNames) -> Iterator[str]:
    """Roles, kinds and the like are known ones, and a name can be found on a page."""

    def one_of(where: str, key: str, value: str, known: tuple[str, ...]) -> Iterator[str]:
        if value not in known:
            yield f'{where}: "{key}" is {quote(value)}; use one of: {", ".join(known)}'

    def name(where: str, value: str, longest: int = _LONGEST) -> Iterator[str]:
        if not value or value != plain(value) or (longest and len(value) > longest):
            size = f"1 to {longest} characters" if longest else "text"
            yield (
                f"{where}: the name must be one line of {size} without blanks at its ends"
                " or two in a row"
            )

    for r in names.regions:
        yield from one_of(r.told, "role", r.role, REGION_ROLES)
        yield from one_of(r.told, "shown", r.shown, SHOWN)
        yield from name(r.told, r.name)
        if r.row:
            yield from one_of(f"the row of {r.told}", "role", r.row.role, ROW_ROLES)
    for p in names.placed():
        c = p.control
        yield from one_of(p.told, "kind", c.kind, KINDS)
        yield from one_of(p.told, "shown", c.shown, SHOWN)
        if c.kind not in NAMELESS:
            # A sentence that the specification quotes has the length that it has.
            yield from name(p.told, c.name, 0 if c.kind == "text" else _LONGEST)
            if "{" in c.name and not p.is_key:
                key = f"{{{p.region.row.key}}}" if p.region.row else "{title}"
                yield (
                    f"{p.told}: a name in brackets is that of the key of a row, and only there: "
                    f"{quote(key)}"
                )
        elif c.name:
            yield f'{c.kind} in {p.region.told}: its name must be "", it is found by its role'
    for s in names.said:
        yield from one_of(f"said: {s.feature}, {quote(s.word)}", "as", s.what, SAID_AS)


def _unique(names: PageNames) -> Iterator[str]:
    for name, n in Counter(r.name for r in names.regions).items():
        if n > 1:
            count = "two" if n == 2 else str(n)
            yield f"{count} regions are named {quote(name)}; every region needs a name of its own"
    for r in names.regions:
        same: dict[tuple[bool, str, str], list[Placed]] = {}
        kinds: dict[tuple[bool, str], dict[str, Placed]] = {}
        for p in r.placed():
            c = p.control
            same.setdefault((p.in_row, c.kind, c.name), []).append(p)
            if c.kind not in _NOT_OPERATED:
                kinds.setdefault((p.in_row, c.name), {})[c.kind] = p
        for ps in same.values():
            owners = list(dict.fromkeys(p.control.owner for p in ps))
            if len(owners) > 1:
                yield (
                    f"{ps[0].told} is there twice ({' and '.join(owners)}); one feature owns it,"
                    " the other is a user of the region"
                )
            elif len(ps) > 1:
                yield f"{ps[0].told} is there twice; list it once"
        for (in_row, kind, name), ps in same.items():
            if in_row and (False, kind, name) in same:
                what = ps[0].control.told
                mend = "rename one of them" if name else "leave one of them out"
                yield f"{what} is in {r.told} and in its row; {mend}"
        for (in_row, name), by_kind in kinds.items():
            if len(by_kind) > 1:
                where = f"a row of {r.told}" if in_row else r.told
                yield (
                    f"{quote(name)} is a {' and a '.join(by_kind)} in {where}; one name, one control"
                )


def _owners(names: PageNames, ids: list[str]) -> Iterator[str]:
    """Who builds what: features of this page, and each of them something."""
    known = f"is no feature of this page ({', '.join(ids)})"
    for r in names.regions:
        if r.owner not in ids:
            yield f"{r.told}: the owner {quote(r.owner)} {known}"
        for user, n in Counter(r.users).items():
            if user not in ids:
                yield f"{r.told}: the user {quote(user)} {known}"
            elif user == r.owner:
                yield f'{r.told}: "users" names {user}, its owner'
            elif n > 1:
                yield f'{r.told}: "users" names {user} {"twice" if n == 2 else f"{n} times"}'
    for p in names.placed():
        if (owner := p.control.owner) not in ids:
            yield f"{p.told}: the owner {quote(owner)} {known}"
        elif not p.region.of(owner):
            yield (f'{p.told} belongs to {owner}, but {owner} is not in "users" of {p.region.told}')
    busy = {f for r in names.regions for f in (r.owner, *r.users)}
    busy |= {p.control.owner for p in names.placed()}
    yield from (f"the feature {f} has no region and no control" for f in ids if f not in busy)


def for_each_row(names: PageNames, features: Iterable[Feature]) -> list[tuple[Placed, str]]:
    """The controls that stand beside the rows of a region, although the words of the feature that
    builds them give one to each row ("a task's member", "the member of a task", "each task has a
    member"), with these words. No test could find such a control: a page has one for each row, and
    none beside them. Left out are a form in the region ("the title of a task" that is added
    there), a filter, and what a page only says."""
    texts = {f.id: [f.text, *f.acceptance] for f in features}
    out = []
    for r in names.regions:
        beside = [c for c in r.controls if c.kind not in _NOT_OPERATED]
        for c in beside if r.row else ():
            pressed = {x.kind in ("button", "link") for x in beside if x.owner == c.owner}
            if len(pressed) == 2 or not (row := r.row):
                continue
            rx = _of_a_row(row.collection, c.name)
            lines = (x for x in texts.get(c.owner, ()) if not re.search("filter", x, re.IGNORECASE))
            if found := next((m for x in lines if (m := rx.search(x))), None):
                out.append((Placed(r, c), found[0]))
    return out


def _of_a_row(collection: str, name: str) -> re.Pattern[str]:
    """What says that each of the rows has something so named: ``/api/tasks`` holds tasks."""
    last = re.split(r"[/_-]", collection.rstrip("/"))[-1]
    one = re.sub(r"ies$", "y", last) if last.endswith("ies") else last.removesuffix("s")
    also = one.removesuffix("e")  # a box of boxes
    noun = rf"(?:(?!new\b|added\b)\w+\s+)?(?:{re.escape(one)}|{re.escape(also)})"
    word = rf"\b{re.escape(name)}\b"
    a, each = r"\b(?:an?|each|every|one|any)\s+", r"\b(?:each|every)\s+"
    return re.compile(
        rf"{a}{noun}['’]s\s+(?:\w+\s+)?{word}"
        rf"|{word}\s+(?:\w+\s+)?of\s+{a}{noun}\b(?!\s+(?:list|form)\b)"
        rf"|{each}{noun}\s+(?:has|shows|gets|offers)\s+(?:an?\s+)?(?:\w+\s+)?[\"“]?{word}",
        re.IGNORECASE,
    )


def _said(names: PageNames, features: list[Feature]) -> Iterator[str]:
    """Each quoted word is classified once, nothing else is, and what is on the page is there."""
    words = quoted(features)
    told = Counter((s.feature, s.word) for s in names.said)
    for f, word in words:
        if n := told[f, word]:
            if n > 1:
                yield f'{f} says {quote(word)}: "said" tells it twice'
        else:
            yield f'{f} says {quote(word)}: "said" does not tell what it is'
    for f, word in told:
        if (f, word) not in words:
            near = _spelling(word, (w for g, w in words if g == f))
            yield f"said: {f} does not say {quote(word)}{near}"
    for s in dict.fromkeys(names.said):
        if (s.feature, s.word) not in words or s.what not in ("region", "control", "text"):
            continue
        there = [(r, n) for r in names.regions for n in _names_as(r, s.what)]
        own = [n for r, n in there if r.of(s.feature)]
        if s.word in own:
            continue
        near = _spelling(s.word, own)
        if other := next((r for r, n in there if n == s.word), None):
            near = f'; {other.told} has it: add {s.feature} to its "users"'
        if s.what == "region":
            yield f"{s.feature} says the region {quote(s.word)}, and owns or uses none so named{near}"
        else:
            yield (
                f"{s.feature} says the {s.what} {quote(s.word)}, and no region of {s.feature}"
                f" has it{near}"
            )


def _names_as(r: Region, what: str) -> list[str]:
    if what == "region":
        return [r.name]
    return [p.control.name for p in r.placed() if (p.control.kind in WORDS) == (what == "text")]


def _spelling(word: str, there: Iterable[str]) -> str:
    near = next((w for w in there if w.casefold() == word.casefold()), "")
    return f"; the spelling there is {quote(near)}" if near else ""


def _circles(names: PageNames, ids: list[str], needs: Mapping[str, set[str]]) -> Iterator[str]:
    """Features that wait for each other, by the regions they use or by ``needs``. The writer of
    the list cannot change ``needs``, so the line says which regions have the wrong owner."""
    uses = after(names)
    waits = {f: (uses.get(f, set()) | needs[f]) & set(ids) for f in ids}
    for via in ids:
        for f in ids:
            if via in waits[f]:
                waits[f] = waits[f] | waits[via]
    done: set[str] = set()
    for f in ids:
        ring = [g for g in ids if g in waits[f] and f in waits[g]]
        if len(ring) < 2 or f in done:
            continue
        done |= set(ring)
        why = [
            f"{u} uses {r.told} of {r.owner}"
            for r in names.regions
            for u in dict.fromkeys(r.users)
            if u != r.owner and {u, r.owner} <= set(ring)
        ]
        why += [f"{g} needs {n}" for g in ring for n in ring if n in needs[g]]
        yield (
            f"{' and '.join(ring)} wait for each other: {', '.join(why)};"
            " the feature that is built first must own the region"
        )


def _rows(names: PageNames, collections: Mapping[str, Collection[str]]) -> Iterator[str]:
    for r in names.regions:
        if not (row := r.row):
            continue
        if row.collection not in collections:
            there = ", ".join(collections) or "it has none"
            yield (
                f"the row of {r.told}: {quote(row.collection)} is no collection of the contract"
                f" ({there})"
            )
        elif row.key not in (fields := collections[row.collection]):
            yield (
                f"the row of {r.told}: {quote(row.collection)} has no field {quote(row.key)}"
                f" ({', '.join(fields)})"
            )


__all__ = ["WORDS", "for_each_row", "problems", "quoted"]

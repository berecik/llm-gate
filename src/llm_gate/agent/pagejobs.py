# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a model writes for the test kit of a page (``new.page_kit``), before any test of it: the
list of its names (:mod:`.pagenames`) and, where the contract has filters that it tells only in
words, what these mean (:mod:`.pagerules`). Here are the two requests and what is looked at in the
answers; :class:`.NewGenerator` asks, and writes the rest of the kit without a model.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from llm_gate.agent.pagechecks import problems, quoted
from llm_gate.agent.pagekit import _ORDER, routes_of
from llm_gate.agent.pagemend import mended
from llm_gate.agent.pagenames import (
    BY_LABEL,
    BY_ROLE,
    NAMELESS,
    NAMES_FILE,
    REGION_ROLES,
    ROW_ROLES,
    quote,
    read_names,
)
from llm_gate.agent.pageplace import kit_folder
from llm_gate.agent.pagerules import _open, _values, rules_problems
from llm_gate.agent.pageschema import types_of
from llm_gate.agent.spec import Feature, ProjectSpec, Service
from llm_gate.agent.webtext import one_line

RULES_FILE = "rules.json"
#: So often a file is asked for in all; then the stage stops.
TRIES = 3
#: Problems that are shown, to the model and to the person.
_SHOWN = 40


@dataclass(frozen=True)
class PageKit:
    """A page that gets a kit, and what its files are made from."""

    page: Service
    features: list[Feature]  # those that its tests show
    at: str  # the path of the contract
    contract: dict[str, Any]


@dataclass(frozen=True)
class FileJob:
    """One file that a model writes, and what is wrong with it."""

    name: str
    file: str
    body: str
    problems: Callable[[str], list[str]]
    #: The text with what llm-gate can mend without its writer.
    mend: Callable[[str], str] = str

    def text(self, wrong: list[str]) -> str:
        said = ""
        if wrong:
            said = f"\nIt was tried already, and this is wrong:\n{listed(wrong)}\n"
            said += "Read the file if it is there, mend all of these and keep the rest.\n"
        return f"""\
Write ONE file, {self.file}: {self.name} of a new project. Change no other file and build \
nothing. All that you need is below; no command has to be run.
{said}
{self.body}

When the file is written, stop."""


def listed(wrong: list[str]) -> str:
    rows = [f"- {x}" for x in wrong[:_SHOWN]]
    return "\n".join([*rows, *([f"- … and {n} more"] if (n := len(wrong) - _SHOWN) > 0 else [])])


def _asked(features: Iterable[Feature]) -> str:
    out = []
    for f in features:
        needs = f" (it needs {', '.join(f.needs)}, built before it)" if f.needs else ""
        out.append("\n".join([f"{f.id}{needs}: {f.text}", *(f"- {a}" for a in f.acceptance)]))
    return "\n\n".join(out)


def _fields(collection: Mapping[str, Any]) -> str:
    """The fields of an answer, each with what it can be."""
    out = []
    for name, field in collection["fields"].items():
        schema = field["schema"]
        kind = " or ".join(sorted(types_of(schema))) or "of an unknown type"
        kind += f", {schema['format']}" if "format" in schema else ""
        if "enum" in schema:
            kind += f": {', '.join(json.dumps(v, ensure_ascii=False) for v in schema['enum'])}"
        out.append(f"{name} ({kind})")
    return ", ".join(out)


# -- the names -------------------------------------------------------------------------------

#: What the example is for: ``EXAMPLE_NAMES`` is right for these two features.
EXAMPLE_FEATURES = (
    Feature("w1", "the list", ['"Milk" is shown under "Items"; without items: "Nothing to buy"']),
    Feature(
        "w2",
        "adds one",
        ['"Add" with an empty title says "A title is required"', "a refusal is shown"],
        ["w1"],
    ),
)
EXAMPLE_NAMES = """\
{"version": 1, "page": "shop", "regions": [
  {"role": "region", "name": "Items", "owner": "w1", "users": [], "shown": "start",
   "controls": [{"kind": "text", "name": "Nothing to buy", "owner": "w1", "shown": "later"}],
   "row": {"role": "listitem", "collection": "/items", "key": "title",
           "controls": [{"kind": "checkbox", "name": "Done", "owner": "w1", "shown": "start"}]}},
  {"role": "form", "name": "Add an item", "owner": "w2", "users": [], "shown": "start",
   "controls": [{"kind": "textbox", "name": "Title", "owner": "w2", "shown": "start"},
                {"kind": "button", "name": "Add", "owner": "w2", "shown": "start"},
                {"kind": "alert", "name": "", "owner": "w2", "shown": "later"},
                {"kind": "text", "name": "A title is required", "owner": "w2", "shown": "later"}]}],
 "said": [{"feature": "w1", "word": "Milk", "as": "data"},
          {"feature": "w1", "word": "Items", "as": "region"},
          {"feature": "w1", "word": "Nothing to buy", "as": "text"},
          {"feature": "w2", "word": "Add", "as": "control"},
          {"feature": "w2", "word": "A title is required", "as": "text"}]}
"""


def names_job(kit: PageKit, spec: ProjectSpec) -> FileJob:
    page, collections = kit.page, routes_of(kit.contract)["collections"]
    fields = {path: list(c["fields"]) for path, c in collections.items()}
    ids = [f.id for f in kit.features]

    def wrong(text: str) -> list[str]:
        names, faults = read_names(text)
        if names is None:
            return faults
        if names.page != page.id:
            faults = [f'"page" is {quote(names.page)}; it must be {quote(page.id)}']
        return faults + problems(replace(names, page=page.id), spec, ids, fields)

    rows = [f"- {path}: {_fields(c)}" for path, c in collections.items()]
    said = quoted(kit.features)
    words = [f"- {fid}: {quote(word)}" for fid, word in said]
    body = f"""\
The list fixes what is on the page before anything is built: its regions, the controls in each \
of them and in each row of a list, and the feature that builds each. The tests of the page and its \
builders read it, so that nobody guesses a name.

The page is {page.id} ({page.stack}): {one_line(page.role, 500)}
{chr(10).join(f"- {c}" for c in spec.constraints)}

Its features:

{_asked(kit.features)}

The collections of {kit.at} and the fields of their rows:
{chr(10).join(rows) or "- none, so no region has a row"}

The quoted words of the features, each of which is in "said" once:
{chr(10).join(words) or '- none, so "said" is []'}

The form. This is the whole file for another page, `shop`, with the features
{_asked(EXAMPLE_FEATURES)}
```json
{EXAMPLE_NAMES}```

Rules, which llm-gate checks:
1. "page" is {quote(page.id)}, and owners and users are of {", ".join(ids)}. "users" and "controls" \
are always there, even when they are empty; "row" may be left out. There are no other keys than those \
of the form.
2. The role of a region is one of {", ".join(REGION_ROLES)}; that of a row {" or ".join(ROW_ROLES)}. \
A control is one of {", ".join((*BY_ROLE, *BY_LABEL, "text", *NAMELESS))}.
3. In "said" a word is `region`, `control` (a person operates it), `text` (the page shows it) or \
`data`. The options of a combobox or listbox, words inside quoted JSON and sample values are `data`; so is \
what one row is called, also when a person presses it.
4. A text that the page shows, a message or a heading, is `text`. It is also listed as a control \
of the kind text or heading, in a region that the feature owns or uses. A region or control that is \
said is listed there too. The spelling is the same, letter by letter.
5. A region belongs to the feature that is built first, its "owner". A feature that only reads or \
fills it, or adds a control to it, is in its "users". A control belongs to the owner or to a user \
of its region. No two features wait for each other, and each owns or uses something.
6. Region names are unique on the page. In a region a kind and a name are there once: not twice, \
and not both in the region and in its row. No name stands for two kinds of controls in one region.
   Rows that stand in groups under headings of their own ("Open" and "Done"): each group is a region \
of its own with a "row", for only so a test can tell in which group a row is.
7. `alert` and `status` have the name "", and a region has at most one of each, its row included. A \
form whose entry the service can refuse has an `alert`: what the service says is no name of the page.
8. "shown" is `start` for what is there when the page opens and every collection has one row, and \
`later` for all else. Nothing is `start` in a region that is `later`.
9. In a "row", "collection" is one of the paths above and "key" one of its fields, whose value tells \
the rows apart. What each row has for itself (a task's checkbox, its member selector) is in the \
"controls" of the row, never beside the rows. The names in it are plain ("Done", not "Done Milk"), \
and never a sample value ("Milk", a date). A button or link that shows what its row is called: such a control has the name "{{title}}", with \
the "key" of the row in the brackets. A value that the row shows (its note, its date) is not listed as \
a `text`: that is found by its words, as "Late" is.
10. A name is one line, as a person reads it, with at most 80 characters (a text may be longer). \
List what the features need and no more; where they give no name, choose a short one."""
    return FileJob(
        f"the names on the page {page.id}",
        f"{kit_folder(page.id)}/{NAMES_FILE}",
        body,
        wrong,
        lambda text: mended(text, said, wrong, kit.features),
    )


# -- the rules -------------------------------------------------------------------------------

EXAMPLE_RULES = """\
{"version": 1, "rules": {"GET /items": {
  "overdue": {"true": "due_date < today and done = false",
              "false": "not (due_date < today and done = false)"},
  "status": {"open": "done = false", "done": "done = true", "any": "all"},
  "from": {"*": "due_date >= value"},
  "q": {"*": "title contains value"}}}}
"""


def needs_rules(contract: Mapping[str, Any]) -> bool:
    """Has the contract a filter that must be told? Order and paging may stay open."""
    return bool(rules_problems({"version": 1, "rules": {}}, routes_of(contract)))


def read_rules(text: str) -> Any:
    """The data of ``rules.json``; a ValueError when it is none that can be written again."""
    try:
        data = json.loads(text)
        json.dumps(data, ensure_ascii=False).encode("utf-8")  # half a character is legal in JSON
    except RecursionError as exc:
        raise ValueError("it is nested too deep") from exc
    return data


def rules_job(kit: PageKit, spec: ProjectSpec) -> FileJob:
    routes = routes_of(kit.contract)

    def wrong(text: str) -> list[str]:
        try:
            data = read_rules(text)
        except ValueError as exc:
            return [f"{RULES_FILE} is no JSON: {one_line(str(exc), 200)}"]
        return rules_problems(data, routes)

    holes, used = [], dict[str, None]()
    homes = {f"{o['method']} {o['path']}": o["collection"] for o in routes["operations"]}
    for at, params in _open(routes).items():
        used[homes[at]] = None
        for name, query in params.items():
            values = _values(query["schema"])
            free = f"any value ({' or '.join(sorted(types_of(query['schema']))) or 'any type'})"
            can = free if values == ["*"] else f"one of {', '.join(values)}"
            may = "; it may be left out, for it orders or pages" if _ORDER.fullmatch(name) else ""
            holes.append(f"- {at}: {name}, {can}{may}")
    fields = [f"- {path}: {_fields(routes['collections'][path])}" for path in used]
    body = f"""\
The tests of the page {kit.page.id} have a stand-in for the service, made from {kit.at}. The contract \
does not say which rows these filters keep:
{chr(10).join(holes)}

The fields of the rows:
{chr(10).join(fields)}

What the specification says; {kit.at} may describe the parameters too:
{chr(10).join(f"- {c}" for c in spec.constraints)}

{_asked(spec.features)}

The form, operation → parameter → value of the parameter → the rows that are kept. A whole file for \
another contract:
```json
{EXAMPLE_RULES}```

Rules, which llm-gate checks:
1. Each filter above has an entry, and no other parameter has one.
2. A filter with fixed values has a rule for each of them and for no other. One that can have any \
value has the one rule "*", in which `value` is what was sent.
3. A rule is `all`, or terms joined by ` and `, or `not (…)` around all of the terms. There is no \
`or` and nothing else in brackets.
4. A term is FIELD OP OPERAND. OP is one of = != < <= > >= contains. OPERAND is today, value, true, \
false, null, a number or a 'text' in single quotes.
5. FIELD is a field of the rows above, and the operand is of its type.
6. `today` is the date of today. With null on a side <, <=, > and >= are false. `contains` is a part \
of a text, in capitals or not.
7. What only orders or pages keeps every row: {{"*": "all"}}."""
    return FileJob(
        f"the rules of the filters for the page {kit.page.id}",
        f"{kit_folder(kit.page.id)}/{RULES_FILE}",
        body,
        wrong,
    )


__all__ = [
    "RULES_FILE",
    "TRIES",
    "FileJob",
    "PageKit",
    "listed",
    "names_job",
    "needs_rules",
    "read_rules",
    "rules_job",
]

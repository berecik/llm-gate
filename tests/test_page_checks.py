# SPDX-License-Identifier: AGPL-3.0-or-later
"""What is wrong with a list of the names on a page: one bad list for each check, made by one
change to a good one."""

from __future__ import annotations

import json
from collections.abc import Callable
from copy import deepcopy
from typing import Any

import pytest

from llm_gate.agent.pagechecks import problems, quoted
from llm_gate.agent.pagenames import read_names
from llm_gate.agent.spec import Feature, ProjectSpec, parse_spec

COLLECTIONS = {"/items": ["id", "title", "done"], "/lists": ["id", "name"]}


def control(kind: str, name: str, owner: str, shown: str = "start") -> dict[str, str]:
    return {"kind": kind, "name": name, "owner": owner, "shown": shown}


def said(feature: str, word: str, what: str) -> dict[str, str]:
    return {"feature": feature, "word": word, "as": what}


LIST: dict[str, Any] = {
    "version": 1,
    "page": "web",
    "regions": [
        {
            "role": "region",
            "name": "Items",
            "owner": "w1",
            "users": ["w2", "w3"],
            "shown": "start",
            "controls": [control("text", "Nothing to buy", "w1", "later")],
            "row": {
                "role": "listitem",
                "collection": "/items",
                "key": "title",
                "controls": [control("checkbox", "Done", "w3")],
            },
        },
        {
            "role": "form",
            "name": "Add an item",
            "owner": "w2",
            "users": [],
            "shown": "start",
            "controls": [
                control("textbox", "Title", "w2"),
                control("date", "Due", "w2"),
                control("button", "Add", "w2"),
                control("alert", "", "w2", "later"),
                control("text", "A title is required", "w2", "later"),
            ],
        },
    ],
    "said": [
        said("w1", "Milk", "data"),
        said("w1", "Items", "region"),
        said("w1", "Nothing to buy", "text"),
        said("w2", "Bread", "data"),
        said("w2", "Items", "region"),
        said("w2", "A title is required", "text"),
        said("w3", "Done", "control"),
        said("w3", "Milk", "data"),
    ],
}


def spec_of(*more: dict[str, Any], needs: tuple[str, ...] = ("w1",)) -> ProjectSpec:
    features = [
        {
            "id": "w1",
            "text": "The items are shown.",
            "acceptance": [
                '"Milk" is shown under "Items"',
                'Without items the page says "Nothing to buy"',
            ],
        },
        {
            "id": "w2",
            "text": "An item is added.",
            "needs": list(needs),
            "acceptance": [
                'Adding "Bread" shows it under “Items”',
                'An empty title says "A title is required"',
            ],
        },
        {
            "id": "w3",
            "text": "An item is done.",
            "acceptance": ['Ticking "Done" in the row of "Milk" marks it as done'],
        },
    ]
    services = [
        {"id": "api", "path": "api", "stack": "Python", "role": "the items"},
        {"id": "web", "path": "web", "stack": "React", "role": "the page"},
    ]
    return parse_spec({"name": "shop", "services": services, "features": [*features, *more]})


def faults(data: dict[str, Any], spec: ProjectSpec | None = None, **more: Any) -> list[str]:
    names, shape = read_names(json.dumps(data))
    assert names is not None, shape
    return problems(names, spec or spec_of(), **{"collections": COLLECTIONS, **more})


Change = Callable[[dict[str, Any]], Any]


def changed(change: Change) -> dict[str, Any]:
    data = deepcopy(LIST)
    change(data)
    return data


def items(d: dict[str, Any]) -> Any:
    return d["regions"][0]


def form(d: dict[str, Any]) -> Any:
    return d["regions"][1]


def done(d: dict[str, Any]) -> Any:
    return items(d)["row"]["controls"][0]


def without_w3(d: dict[str, Any]) -> None:
    """w3 has nothing on the page: its words are data and w1 has its checkbox."""
    items(d)["users"].remove("w3")
    done(d)["owner"] = "w1"
    d["said"][6]["as"] = "data"


DONE = 'checkbox "Done" in a row of region "Items"'


@pytest.mark.parametrize(
    ("change", "fault"),
    [
        (lambda d: d.update(page="shop"), '"page" is "shop"; use the id of its service: api, web'),
        # 4: known words
        (lambda d: items(d).update(role="main"), 'region "Items": "role" is "main"; use one of: '),
        (lambda d: form(d).update(shown="soon"), '"shown" is "soon"; use one of: start, later'),
        (lambda d: items(d)["row"].update(role="li"), 'the row of region "Items": "role" is "li"'),
        (
            lambda d: form(d)["controls"][1].update(kind="calendar"),
            'calendar "Due" in region "Add an item": "kind" is "calendar"; use one of: button, ',
        ),
        (lambda d: done(d).update(shown="now"), f'{DONE}: "shown" is "now"; use one of: '),
        (lambda d: d["said"][0].update({"as": "row"}), 'said: w1, "Milk": "as" is "row"; use one'),
        # 5: names that can be found
        (
            lambda d: form(d)["controls"][0].update(name=""),
            'textbox "" in region "Add an item": the name must be one line of 1 to 80 characters',
        ),
        (lambda d: form(d).update(name="Add an item "), "without blanks at its ends"),
        (lambda d: form(d).update(name="Add an\nitem"), "the name must be one line"),
        (lambda d: form(d)["controls"][0].update(name="x" * 81), "the name must be one line"),
        (
            lambda d: items(d)["row"]["controls"].append(control("button", "{titel}", "w1")),
            'button "{titel}" in a row of region "Items": a name in brackets is that of the key',
        ),
        (lambda d: form(d)["controls"][2].update(name="{title}"), 'of a row, and only there: "{'),
        # 6
        (
            lambda d: form(d)["controls"][3].update(name="Fault"),
            'alert in region "Add an item": its name must be "", it is found by its role',
        ),
        # 7
        (
            lambda d: d["regions"].append({**form(d), "name": "Items", "controls": []}),
            'two regions are named "Items"; every region needs a name of its own',
        ),
        # 8: once in a region, once in a row, and not in both
        (
            lambda d: items(d)["row"]["controls"].append(control("checkbox", "Done", "w1")),
            f"{DONE} is there twice (w3 and w1); one feature owns it",
        ),
        (
            lambda d: form(d)["controls"].append(control("alert", "", "w2", "later")),
            'alert in region "Add an item" is there twice; list it once',
        ),
        (
            lambda d: items(d)["controls"].append(control("checkbox", "Done", "w3")),
            'checkbox "Done" is in region "Items" and in its row; rename one of them',
        ),
        # 9
        (
            lambda d: form(d)["controls"].append(control("link", "Add", "w2")),
            '"Add" is a button and a link in region "Add an item"; one name, one control',
        ),
        # 10
        (
            lambda d: form(d)["controls"][0].update(owner="w9"),
            'the owner "w9" is no feature of this page (w1, w2, w3)',
        ),
        (lambda d: items(d)["users"].append("w9"), 'region "Items": the user "w9" is no feature'),
        # 11
        (
            lambda d: form(d)["controls"][0].update(owner="w3"),
            'belongs to w3, but w3 is not in "users" of region "Add an item"',
        ),
        # 12
        (lambda d: items(d)["users"].append("w1"), '"users" names w1, its owner'),
        (lambda d: items(d)["users"].append("w2"), '"users" names w2 twice'),
        # 14
        (
            lambda d: items(d).update(shown="later"),
            f"{DONE} is shown at the start, but its region is not",
        ),
        # 15 and 16
        (lambda d: d["said"].pop(0), 'w1 says "Milk": "said" does not tell what it is'),
        (lambda d: d["said"].append(d["said"][0]), 'w1 says "Milk": "said" tells it twice'),
        (
            lambda d: d["said"].append(said("w1", "Butter", "data")),
            'said: w1 does not say "Butter"',
        ),
        # 17
        (
            lambda d: items(d)["controls"].clear(),
            'w1 says the text "Nothing to buy", and no region of w1 has it',
        ),
        (
            lambda d: items(d)["controls"][0].update(name="Nothing To Buy"),
            'has it; the spelling there is "Nothing To Buy"',
        ),
        (
            lambda d: d["said"][0].update({"as": "region"}),
            'w1 says the region "Milk", and owns or uses none so named',
        ),
        (
            lambda d: d["said"][2].update({"as": "control"}),
            'w1 says the control "Nothing to buy", and no region of w1 has it',
        ),
        (
            lambda d: items(d)["users"].remove("w2"),
            'region "Items" has it: add w2 to its "users"',
        ),
        # 19 and 20
        (
            lambda d: items(d)["row"].update(collection="/item"),
            'the row of region "Items": "/item" is no collection of the contract (/items, /lists)',
        ),
        (
            lambda d: items(d)["row"].update(key="titel"),
            'the row of region "Items": "/items" has no field "titel" (id, title, done)',
        ),
    ],
)
def test_a_bad_list(change: Change, fault: str) -> None:
    found = faults(changed(change))
    assert [f for f in found if fault in f], found
    assert not [f for f in found if "\n" in f]


SENTENCE = "The shop is closed today. " * 5 + "Come back tomorrow."


def closed(d: dict[str, Any]) -> None:
    items(d)["users"].append("w4")
    items(d)["controls"].append(control("text", SENTENCE, "w4", "later"))
    d["said"].append(said("w4", SENTENCE, "text"))


def two_alerts(d: dict[str, Any]) -> None:
    items(d)["controls"].append(control("alert", "", "w1", "later"))
    items(d)["row"]["controls"].append(control("alert", "", "w3", "later"))


def same_names(d: dict[str, Any]) -> None:
    form(d)["controls"] += [control("heading", "Add", "w2"), control("text", "Add", "w2")]


@pytest.mark.parametrize(
    ("change", "more", "lines"),
    [
        pytest.param(lambda d: None, {}, [], id="a good list"),
        pytest.param(
            lambda d: items(d)["row"].update(collection="/item"), {"collections": None}, [],
            id="without a contract the rows are not held against one",
        ),
        pytest.param(same_names, {}, [], id="a text or a heading may have the name of a control"),
        pytest.param(
            closed,
            {"spec": spec_of({"id": "w4", "text": "x", "acceptance": [f'It says "{SENTENCE}"']})},
            [], id="a quoted sentence may be longer than a name",
        ),
        pytest.param(
            without_w3, {}, ["the feature w3 has no region and no control"],
            id="a feature with nothing on the page",  # 13, and it is the only problem
        ),
        pytest.param(
            two_alerts, {},
            ['alert is in region "Items" and in its row; leave one of them out'],
            id="an alert cannot be renamed",
        ),
        pytest.param(
            lambda d: form(d)["users"].append("w1"), {"spec": spec_of(needs=())},
            [('w1 and w2 wait for each other: w2 uses region "Items" of w1,'
              ' w1 uses region "Add an item" of w2; the feature that is built first must own the region')],
            id="two features that use a region of each other",
        ),
    ],
)  # fmt: skip
def test_exactly_this_is_said(change: Change, more: dict[str, Any], lines: list[str]) -> None:
    assert faults(changed(change), **more) == lines


def test_the_features_of_another_service() -> None:
    # w1 needs a feature of the service, which needs w3; and w3 uses the region of w1.
    spec = spec_of(
        {"id": "a1", "text": "x", "acceptance": ["GET /items"], "service": "api", "needs": ["w3"]}
    )
    spec.features[0].needs = ["a1"]
    line = (
        'w1 and w3 wait for each other: w3 uses region "Items" of w1, w1 needs w3;'
        " the feature that is built first must own the region"
    )
    assert faults(LIST, spec) == [line]
    # They are not asked for on the page.
    other = {"id": "a1", "text": "x", "acceptance": ['It answers "ok"']}
    assert faults(LIST, spec_of({**other, "service": "api"})) == []
    # No service is named: the caller says whose it is, else it is taken for one of the page.
    assert faults(LIST, spec_of(other), features=["w1", "w2", "w3"]) == []
    assert faults(LIST, spec_of(other)) == [
        "the feature a1 has no region and no control",
        'a1 says "ok": "said" does not tell what it is',
    ]


# -- the quoted words ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("line", "words"),
    [
        ('"Milk" and “Bread”, then "Milk" again', ["Milk", "Bread"]),
        ("the item's name isn't 'Milk'", []),
        ('GET "/items" answers "{}"', []),
        ('two "lines\nof text" and "Milk"', ["Milk"]),
        ('"  " is refused, " Milk  and\u00a0bread " is not', ["Milk and bread"]),
        # The words inside JSON count too: the writer of the list has to call them data.
        ('POST {"title": "Milk"} adds it', ["title", "Milk"]),
    ],
)
def test_the_quoted_words(line: str, words: list[str]) -> None:
    assert quoted([Feature("w1", "x", [line])]) == [("w1", w) for w in words]


def test_a_control_with_the_name_of_its_row() -> None:
    change = control("button", "{title}", "w1")
    assert faults(changed(lambda d: items(d)["row"]["controls"].append(change))) == []

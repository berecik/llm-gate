# SPDX-License-Identifier: AGPL-3.0-or-later
"""The list of the names on a page: reading what a model wrote, and what is taken from it."""

from __future__ import annotations

import json
from copy import deepcopy
from typing import Any

import pytest

from llm_gate.agent.pagenames import (
    PageNames,
    after,
    controls_of,
    part_of,
    read_names,
    start_of,
)


def control(kind: str, name: str, owner: str, shown: str = "start") -> dict[str, str]:
    return {"kind": kind, "name": name, "owner": owner, "shown": shown}


LIST: dict[str, Any] = {
    "version": 1,
    "page": "web",
    "regions": [
        {
            "role": "region",
            "name": "Books",
            "owner": "b1",
            "users": ["b2", "b3"],
            "shown": "start",
            "controls": [control("text", "No books yet", "b1", "later")],
            "row": {
                "role": "listitem",
                "collection": "/books",
                "key": "title",
                "controls": [control("checkbox", "Read", "b3")],
            },
        },
        {
            "role": "form",
            "name": "Add a book",
            "owner": "b2",
            "users": [],
            "shown": "start",
            "controls": [
                control("textbox", "Title", "b2"),
                control("alert", "", "b2", "later"),
            ],
        },
        {
            "role": "dialog",
            "name": "Details",
            "owner": "b2",
            "users": [],
            "shown": "later",
            "controls": [],
        },
    ],
    "said": [{"feature": "b1", "word": "Dune", "as": "data"}],
}


def changed(path: tuple[str | int, ...], value: Any = ...) -> str:
    """The text of the good list with one change; without a value the entry is taken out."""
    data = deepcopy(LIST)
    at: Any = data
    for key in path[:-1]:
        at = at[key]
    if value is ...:
        del at[path[-1]]
    else:
        at[path[-1]] = value
    return json.dumps(data)


def good() -> PageNames:
    names, faults = read_names(json.dumps(LIST))
    assert names is not None and faults == []
    return names


def test_a_good_list_is_read() -> None:
    names = good()
    assert names.page == "web" and [r.name for r in names.regions] == [
        "Books",
        "Add a book",
        "Details",
    ]
    books = names.regions[0]
    assert books.users == ("b2", "b3") and books.row and books.row.key == "title"
    assert names.regions[1].row is None
    assert (names.said[0].word, names.said[0].what) == ("Dune", "data")
    assert [p.told for p in names.placed()] == [
        'text "No books yet" in region "Books"',
        'checkbox "Read" in a row of region "Books"',
        'textbox "Title" in region "Add a book"',
        'alert in region "Add a book"',
    ]


def test_a_row_that_is_null_is_no_row() -> None:
    names, faults = read_names(changed(("regions", 1, "row"), None))
    assert names == good() and not faults


@pytest.mark.parametrize("text", ["", "{", "names: none", "[" * 200_000, "1" * 10_000])
def test_what_is_no_json_is_told(text: str) -> None:
    names, faults = read_names(text)
    assert names is None and len(faults) == 1
    assert faults[0].startswith("names.json is no JSON: ") and len(faults[0]) < 300


@pytest.mark.parametrize(
    "text",
    [
        "null",
        "[]",
        '"text"',
        "{}",
        changed(("version",), 2),
        changed(("version",), True),
        changed(("version",), "1"),
        changed(("regions",)),
        changed(("regions",), {}),
        changed(("regions",), []),
        changed(("said",), None),
    ],
)
def test_the_outer_shape(text: str) -> None:
    names, faults = read_names(text)
    assert names is None and len(faults) == 1
    assert faults[0].startswith('names.json must be an object with version 1, "regions" and "said"')


@pytest.mark.parametrize(
    ("path", "value", "fault"),
    [
        (("page",), ..., 'names.json: "page" is missing or no text'),
        (("regions", 0), 7, "regions[0] must be an object with role, name, "),
        (("regions", 0, "owner"), "", 'regions[0]: "owner" is missing or no text'),
        (("regions", 0, "name"), None, 'regions[0]: "name" is missing or no text'),
        (("regions", 0, "name"), "\ud800", 'regions[0]: "name" is missing or no text'),
        (("regions", 0, "users"), "b2", 'regions[0]: "users" is missing or no list'),
        (("regions", 0, "users"), [["b2"]], 'regions[0]: "users" must be a list of the ids'),
        (("regions", 0, "row"), [], "regions[0].row must be an object with role, collection, "),
        (("regions", 0, "row", "key"), ..., 'regions[0].row: "key" is missing or no text'),
        (
            ("regions", 0, "row", "controls", 0, "kind"),
            {},
            'regions[0].row.controls[0]: "kind" is missing or no text',
        ),
        (("regions", 1, "controls"), {}, 'regions[1]: "controls" is missing or no list'),
        (
            ("regions", 1, "controls", 1, "owner"),
            ...,
            'regions[1].controls[1]: "owner" is missing or no text',
        ),
        (("regions", 0, "colour"), "red", 'regions[0]: unknown key "colour"'),
        (("notes",), [], 'names.json: unknown key "notes"'),
        (("said", 0), "Dune", "said[0] must be an object with feature, word, as"),
        (("said", 0, "as"), 1, 'said[0]: "as" is missing or no text'),
    ],
)
def test_a_fault_of_one_entry_is_one_line(
    path: tuple[str | int, ...], value: Any, fault: str
) -> None:
    names, faults = read_names(changed(path, value))
    assert names is None and len(faults) == 1 and faults[0].startswith(fault)


def test_all_faults_are_told_at_once() -> None:
    _, faults = read_names(changed(("regions", 2), {}))
    assert len(faults) == 6 and all(f.startswith("regions[2]: ") for f in faults)


def test_who_is_built_before_whom() -> None:
    assert after(good()) == {"b2": {"b1"}, "b3": {"b1"}}


def test_the_controls_of_a_feature() -> None:
    assert [p.control.name for p in controls_of(good(), "b2")] == ["Title", ""]
    assert [(p.control.name, p.in_row) for p in controls_of(good(), "b3")] == [("Read", True)]
    assert controls_of(good(), "b9") == []


def test_what_is_there_at_the_start() -> None:
    regions, controls = start_of(good(), "b2")
    assert [r.name for r in regions] == ["Add a book"]
    assert [p.control.name for p in controls] == ["Title"]
    regions, controls = start_of(good(), "b1")
    assert [r.name for r in regions] == ["Books"] and controls == []


def test_the_part_of_a_feature_as_text() -> None:
    assert part_of(good(), "b3").splitlines() == [
        '- region "Books" (role region, there when the page opens): b1 builds it, you add to it',
        "  - each row has the role listitem, stands for one of /books and shows its title",
        '  - in each row: checkbox "Read", there when the page opens',
        '  - built by others, not by you: text "No books yet" (b1)',
    ]
    own = part_of(good(), "b2")
    assert '- region "Add a book" (role form, there when the page opens): you build it' in own
    assert "  - alert, comes later" in own
    assert 'checkbox "Read" in each row (b3)' in own
    assert part_of(good(), "b9") == ""

# SPDX-License-Identifier: AGPL-3.0-or-later
"""What llm-gate mends itself in a list of the names on a page, and what it leaves to its writer."""

from __future__ import annotations

import json
from typing import Any

import pytest
from test_page_checks import LIST, Change, changed, control, faults, form, items, said, spec_of

from llm_gate.agent.pagechecks import quoted
from llm_gate.agent.pagemend import mended


def mend(data: dict[str, Any], *more: dict[str, Any], needs: tuple[str, ...] = ("w1",)) -> Any:
    spec = spec_of(*more, needs=needs)
    text = json.dumps(data)
    out = mended(text, quoted(spec.features), lambda t: faults(json.loads(t), spec), spec.features)
    assert (out == text) == (json.loads(out) == data)  # what is not mended is not written again
    return json.loads(out)


def capitals(d: dict[str, Any]) -> None:
    """The word, the region and its heading, as a person would write them."""
    items(d)["name"] = "ITEMS"
    items(d)["controls"].append(control("heading", "ITEMS", "w1"))
    d["said"][1]["word"] = d["said"][4]["word"] = "ITEMS"


def its_heading(d: dict[str, Any]) -> None:
    items(d)["controls"].append(control("heading", "Items", "w1"))


@pytest.mark.parametrize(
    ("change", "good"),
    [
        pytest.param(lambda d: d["said"][0].update(word=" milk. "), None, id="a said word"),
        pytest.param(capitals, its_heading, id="a region, with its heading"),
        pytest.param(
            lambda d: items(d)["controls"][0].update(name="Nothing To Buy."), None, id="a text"
        ),
        pytest.param(
            lambda d: items(d)["row"]["controls"][0].update(name="done"), None, id="in a row"
        ),
        pytest.param(lambda d: items(d)["users"].remove("w3"), None, id="the user has a control"),
        pytest.param(lambda d: items(d)["users"].remove("w2"), None, id="the user says the region"),
    ],
)
def test_what_is_mechanical_is_mended(change: Change, good: Change | None) -> None:
    bad, want = changed(change), changed(good or (lambda d: None))
    assert faults(bad) and not faults(want)
    got = mend(bad)
    for d in (got, want):
        items(d)["users"].sort()
    assert got == want


EACH = [
    ("Assign or change the owner of an item.", True),
    ('Choosing "Milk" in an open item\'s owner selector shows it', True),
    ("Each item has an owner", True),
    # In a form for a new one, and in a filter, it stands beside the rows.
    ("The owner of a new item is chosen", False),
    ("The owner of an item list is chosen", False),
    ("The filter by the owner of an item keeps its items", False),
]


@pytest.mark.parametrize(("words", "each"), EACH)
def test_a_control_of_each_row_goes_into_the_row(words: str, each: bool) -> None:
    more = {"id": "w4", "text": words, "acceptance": []}

    def beside(d: dict[str, Any]) -> None:
        items(d)["users"].append("w4")
        items(d)["controls"].append(control("combobox", "Owner", "w4"))

    def in_row(d: dict[str, Any]) -> None:
        items(d)["users"].append("w4")
        items(d)["row"]["controls"].append(control("combobox", "Owner", "w4"))

    bad = changed(beside)
    if "Milk" in words:
        more = {"id": "w4", "text": "x", "acceptance": [words]}
        bad["said"].append(said("w4", "Milk", "data"))
    found = faults(bad, spec_of(more))
    assert [x for x in found if "there is one for each row" in x] == (found if each else [])
    want = changed(in_row)
    want["said"] = bad["said"]
    assert mend(bad, more) == (want if each else bad)
    items(bad)["controls"].append(control("button", "Add", "w4"))  # a form of its own in there
    assert mend(bad, more) == bad


def two_near(d: dict[str, Any]) -> None:
    form(d)["controls"][4]["name"] = "a title is required"
    form(d)["controls"].append(control("text", "A Title is required", "w2", "later"))


def circle(d: dict[str, Any]) -> None:
    form(d)["controls"] += [control("button", "Undo", "w1"), control("button", "Redo", "w1")]


@pytest.mark.parametrize(
    "change",
    [
        pytest.param(lambda d: d["said"][0].update(word="Milks"), id="another word"),
        pytest.param(lambda d: d["said"].append(said("w1", "milk", "data")), id="told already"),
        pytest.param(two_near, id="two names are near"),
        pytest.param(circle, id="a user more would make a circle"),
        # The feature may have forgotten a control of its own that has the same name.
        pytest.param(
            lambda d: d["said"][3].update({"as": "control"}) or items(d)["controls"].append(
                control("button", "Bread", "w1")) or items(d)["users"].remove("w2")
            or d["said"][4].update({"as": "data"}),
            id="only another feature has the control",
        ),
        pytest.param(lambda d: d.update(regions=[]), id="no list at all"),
    ],
)  # fmt: skip
def test_what_is_not_sure_is_left(change: Change) -> None:
    bad = changed(change)
    if bad["regions"]:
        assert faults(bad)
        assert mend(bad) == bad
    else:
        assert mended(json.dumps(bad), [], lambda t: ["no list"]) == json.dumps(bad)


def test_two_quoted_words_that_are_near() -> None:
    more = {"id": "w4", "text": "x", "acceptance": ['"Open" is above "open"']}
    bad = changed(lambda d: items(d)["users"].append("w4"))
    bad["said"] += [said("w4", "OPEN", "data"), said("w4", "open", "data")]
    assert mend(bad, more) == bad
    assert mend(LIST) == LIST

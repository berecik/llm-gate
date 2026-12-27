# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the sentences of a specification are about: make targets, the project as a whole, layout."""

from __future__ import annotations

from typing import Any

import pytest

from llm_gate.agent.fixedtests import ports_said
from llm_gate.agent.newjudge import _texts, wanted_targets
from llm_gate.agent.spec import ProjectSpec, parse_spec
from llm_gate.agent.specwords import for_a_test, make_names, misplaced, routed

API = {"id": "api", "path": "api", "stack": "Python, FastAPI", "role": "the notes"}
WEB = {"id": "web", "path": "web", "stack": "React, Vite", "role": "the page"}


def spec_of(*features: tuple[str, list[str]], services: Any = (API, WEB)) -> ProjectSpec:
    rows = [{"id": f"f{n}", "text": t, "acceptance": a} for n, (t, a) in enumerate(features, 1)]
    return parse_spec(
        {"name": "n", "summary": "Notes.", "services": list(services), "features": rows}
    )


@pytest.mark.parametrize(
    ("text", "names"),
    [
        ("`make run` and `make seed PORT=1`", ["run", "seed"]),
        ("'make run' starts it, \"make seed\" fills it", ["run", "seed"]),
        ("After make run the page is there; make test runs all tests.", ["run", "test"]),
        ("make run, make stop", ["run", "stop"]),
        ("make sure it works, make it fast, make a list", []),
        ("'make sure' and 'make it' are words", []),
        ("make test data, make seed, remake run, make run-time", []),
    ],
)
def test_the_names_of_make_targets(text: str, names: list[str]) -> None:
    assert make_names(text) == names


@pytest.mark.parametrize(
    "line",
    [
        "After `make run`, GET http://localhost:8000/ serves the page",
        "From a fresh clone, `make run` installs what is missing",
        "README lists the programs needed",
        "The programs needed are listed in the README",
        "The page and the API share one port",
        "The page has no horizontal scrolling at 360 px",
        "At 360 px nothing is cut off",
        "After 'make stop' nothing listens on port 8000",
    ],
)
def test_what_no_test_of_a_feature_can_show(line: str) -> None:
    spec, notes = routed(spec_of(("Add a note.", ["POST /notes answers 201"]), ("Other.", [line])))
    assert [f.id for f in spec.features] == ["f1"] and spec.constraints == [f"Other: {line}"]
    assert len(notes) == 1 and notes[0].startswith("f2 is a constraint now")
    assert not for_a_test(spec.constraints[0])
    assert routed(spec) == (spec, [])


@pytest.mark.parametrize(
    "line",
    [
        "After `make run`, GET http://localhost:8000/notes answers 200",
        "After `make run` the page shows an empty list",
        "GET /notes?width=360 answers 200",
        "POST /images makes one that is 100 px wide",
        "The page shows the readme of a note",
        "make sure that a click on Save keeps the note",
    ],
)
def test_what_stays_a_feature(line: str) -> None:
    spec = spec_of(("x", [line]))
    assert routed(spec) == (spec, []) and misplaced(spec) == [] and for_a_test(line)


def test_a_part_of_a_feature_and_what_needs_it() -> None:
    spec = spec_of(
        ("Start.", ["`make run` starts both"]),
        ("The list.", ["the page shows the notes", "it fits a screen 360 px wide"]),
    )
    spec.features[1].needs = ["f1"]
    assert [m.partition(":")[0] for m in misplaced(spec)] == ["features f1", "features f2"]
    new, notes = routed(spec)
    (left,) = new.features
    assert (left.id, left.acceptance, left.needs) == ("f2", ["the page shows the notes"], [])
    assert len(notes) == 2 and "Look at it yourself" in notes[1] and "a part of f2" in notes[1]
    assert parse_spec(new.as_dict()) == new


def test_a_project_of_such_features_alone_stays_as_it_is() -> None:
    spec = spec_of(("Start.", ["`make run` starts both"]))
    same, notes = routed(spec)
    assert same is spec and "no feature is left" in notes[0]


def test_one_service_with_a_page_of_its_own_keeps_it() -> None:
    spec = spec_of(("Page.", ["GET / serves the page"]), services=[API])
    assert routed(spec)[0].features == spec.features


def test_a_constraint_still_reaches_who_reads_it() -> None:
    new, _ = routed(
        spec_of(
            ("Add.", ["POST /notes answers 201"]),
            ("Start.", ["After 'make run', GET http://localhost:8000/ serves the page"]),
        )
    )
    assert wanted_targets(new) == ["run"]
    assert ports_said(new, new.services[0], _texts(new)) == "one"

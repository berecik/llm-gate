# SPDX-License-Identifier: AGPL-3.0-or-later
"""``rules.json``: what is refused, each problem in one line, and what goes into the routes."""

from __future__ import annotations

import copy
import json
from typing import Any

import pytest
from test_page_kit_routes import FLAG, INT, ITEMS, TEXT, param

from llm_gate.agent.pagekit import routes_of
from llm_gate.agent.pagerules import rules_problems, with_rules

STATUS = {"type": "string", "enum": ["open", "done", "any"]}


def contract() -> dict[str, Any]:
    data = copy.deepcopy(ITEMS)
    data["paths"]["/items"]["get"]["parameters"] = [
        param("list_id", INT), param("overdue", FLAG), param("status", STATUS),
        param("q", TEXT), param("sort", TEXT),
    ]  # fmt: skip
    state = {"type": "string", "enum": ["new", "old"]}
    data["components"]["schemas"]["Item"]["properties"]["state"] = state
    return data


ROUTES = routes_of(contract())
GOOD: dict[str, Any] = {
    "overdue": {
        "true": "due_date < today and done = false",
        "false": "not (due_date < today and done = false)",
    },
    "status": {"open": "done = false", "done": "done = true", "any": "all"},
    "q": {"*": "title contains value"},
}


def rules(**changed: Any) -> dict[str, Any]:
    """GOOD with other parameters; None takes one out."""
    said = {k: v for k, v in {**GOOD, **changed}.items() if v is not None}
    return {"version": 1, "rules": {"GET /items": said}}


def test_good_rules_are_put_into_the_routes() -> None:
    before = copy.deepcopy(ROUTES)
    assert rules_problems(rules(), ROUTES) == []
    out = with_rules(ROUTES, rules())
    assert before == ROUTES
    query = {q["name"]: q["filter"] for q in out["operations"][2]["query"]}
    terms = [["due_date", "<", {"is": "today"}], ["done", "=", {"literal": False}]]
    assert query["list_id"] == {"field": "list_id"}
    assert query["overdue"] == {
        "rule": {"true": {"not": False, "terms": terms}, "false": {"not": True, "terms": terms}}
    }
    assert query["status"]["rule"]["any"] == {"not": False, "terms": []}
    assert query["q"] == {
        "rule": {"*": {"not": False, "terms": [["title", "contains", {"is": "value"}]]}}
    }
    # Order and paging may stay open; the stand-in then says that it left them out.
    assert [h["name"] for h in out["holes"] if h["kind"] == "filter"] == ["sort"]
    assert rules_problems(rules(sort={"*": "all"}), ROUTES) == []
    json.dumps(out, allow_nan=False)


@pytest.mark.parametrize(
    ("rule", "terms"),
    [
        ("done=true", [["done", "=", {"literal": True}]]),
        ("title = 'salt and (a) pepper' and done != false",
         [["title", "=", {"literal": "salt and (a) pepper"}], ["done", "!=", {"literal": False}]]),
        ("list_id >= 2 and list_id<= -1.5",
         [["list_id", ">=", {"literal": 2}], ["list_id", "<=", {"literal": -1.5}]]),
        ("  due_date = null ", [["due_date", "=", {"literal": None}]]),
        ("state != 'new'", [["state", "!=", {"literal": "new"}]]),
    ],
)  # fmt: skip
def test_a_rule_is_read(rule: str, terms: list[Any]) -> None:
    out = with_rules(ROUTES, rules(q={"*": rule}))
    query = next(q for q in out["operations"][2]["query"] if q["name"] == "q")
    assert query["filter"]["rule"]["*"] == {"not": False, "terms": terms}


@pytest.mark.parametrize(
    "rule",
    ["", "due_date before today", "done", "done = open", "done = true or done = false",
     "done = true and", "done == true", 'title = "a"', "not done = true", "(done = true)",
     "not (done = true) and done = true", "all and done = true", 5, None],
)  # fmt: skip
def test_what_cannot_be_read_is_told_with_the_form(rule: Any) -> None:
    (told,) = rules_problems(rules(q={"*": rule}), ROUTES)
    assert told.startswith("GET /items, q=*: cannot read ") and "FIELD OP OPERAND" in told


SHAPE = 'rules.json must be an object with "version": 1 and "rules"'


@pytest.mark.parametrize(
    ("data", "told"),
    [
        (None, SHAPE),
        ([], SHAPE),
        ({"version": 2, "rules": {}}, SHAPE),
        ({"version": 1, "rules": []}, SHAPE),
        (rules(overdue=None), 'GET /items: "overdue" has no rule'),
        (rules(overdu={}), 'GET /items: "overdu" is no open parameter (overdue, status, q, sort)'),
        (rules(list_id={"*": "all"}),
         'GET /items: "list_id" is no open parameter (overdue, status, q, sort)'),
        (rules(q="all"), 'GET /items: "q" must be an object, value → rule'),
        (rules(q={"milk": "all"}),
         'GET /items: "q" can have any value, so it needs the one rule "*"'),
        (rules(status={"open": "all", "any": "all"}), 'GET /items: "status" has no rule for "done"'),
        (rules(overdue={"true": "all"}), 'GET /items: "overdue" has no rule for "false"'),
        (rules(status={**GOOD["status"], "closed": "all"}),
         'GET /items: "status" can never be "closed" (open, done, any)'),
        (rules(q={"*": "due = today"}),
         ('GET /items, q=*: "/items" has no field "due"'
          " (id, title, list_id, list_name, due_date, done, state)")),
        (rules(q={"*": "done = 'yes'"}), 'GET /items, q=*: "done" is a boolean, never a string'),
        (rules(q={"*": "done < today"}), 'GET /items, q=*: "done" is a boolean, never a string'),
        (rules(q={"*": "state = 'lost'"}),
         "GET /items, q=*: \"state\" can never be 'lost' (new, old)"),
        (rules(q={"*": "done contains value"}),
         'GET /items, q=*: "done" is no text, so it cannot be used with contains'),
    ],
)  # fmt: skip
def test_every_problem_is_one_line(data: Any, told: str) -> None:
    assert rules_problems(data, ROUTES) == [told]
    with pytest.raises(ValueError, match="GET /items|rules.json"):
        with_rules(ROUTES, data)


def test_a_wrong_operation_and_all_problems_at_once() -> None:
    found = rules_problems({"version": 1, "rules": {"GET /item": GOOD}}, ROUTES)
    assert found == [
        '"GET /item" is no operation with an open parameter (GET /items)',
        *(f'GET /items: "{name}" has no rule' for name in GOOD),
    ]
    odd = {"version": 1, "rules": {"GET /items": []}}
    assert rules_problems(odd, ROUTES)[0].startswith("GET /items: must be an object")


def test_a_contract_without_open_filters_needs_no_rules() -> None:
    data = contract()
    data["paths"]["/items"]["get"]["parameters"] = [param("list_id", INT)]
    assert rules_problems({"version": 1, "rules": {}}, routes_of(data)) == []

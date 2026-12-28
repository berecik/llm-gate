# SPDX-License-Identifier: AGPL-3.0-or-later
"""A contract as the data of ``routes.json``: what is derived, what is a hole, and that no
contract is too broken for it."""

from __future__ import annotations

import copy
import json
from collections.abc import Iterator
from datetime import date
from typing import Any

import pytest
from tiny_service import CONTRACT

from llm_gate.agent.pagekit import routes_of

INT, TEXT = {"type": "integer"}, {"type": "string"}
FLAG = {"type": "boolean"}
UUID = {"type": "string", "format": "uuid"}


def ref(name: str) -> dict[str, Any]:
    return {"$ref": f"#/components/schemas/{name}"}


def listed(schema: Any) -> dict[str, Any]:
    return {"type": "array", "items": schema}


def says(schema: Any) -> dict[str, Any]:
    return {"description": "x", "content": {"application/json": {"schema": schema}}}


def takes(schema: Any) -> dict[str, Any]:
    return {"required": True, "content": {"application/json": {"schema": schema}}}


def record(required: str, **fields: Any) -> dict[str, Any]:
    return {"type": "object", "required": required.split(), "properties": fields}


def param(name: str, schema: Any, place: str = "query") -> dict[str, Any]:
    return {"name": name, "in": place, "required": place == "path", "schema": schema}


def holes(data: Any) -> dict[tuple[str, str, str], str]:
    return {(h["kind"], h["at"], h["name"]): h["why"] for h in routes_of(data)["holes"]}


def does(data: Any) -> dict[str, str]:
    return {f"{o['method']} {o['path']}": o["does"] for o in routes_of(data)["operations"]}


NO = {"422": says(ref("Problem"))}
TITLE = {"type": "string", "minLength": 1}
DUE = {"anyOf": [{"type": "string", "format": "date"}, {"type": "null"}]}
ITEMS: dict[str, Any] = {
    "paths": {
        "/lists": {
            "get": {"responses": {"200": says(listed(ref("List")))}},
            "post": {
                "requestBody": takes(record("name", name=TITLE)),
                "responses": {"201": says(ref("List")), **NO},
            },
        },
        "/items": {
            "get": {
                "parameters": [param("list_id", INT), param("overdue", FLAG)],
                "responses": {"200": says(listed(ref("Item"))), **NO},
            },
            "post": {
                "requestBody": takes(ref("NewItem")),
                "responses": {"201": says(ref("Item")), **NO},
            },
        },
        "/items/{id}": {
            "parameters": [param("id", INT, "path")],
            "patch": {
                "requestBody": takes(
                    {"type": "object", "properties": {"title": TITLE, "done": FLAG}}
                ),
                "responses": {"200": says(ref("Item")), **NO},
            },
        },
        "/items/{id}/archive": {
            "parameters": [param("id", INT, "path")],
            "post": {"responses": {"200": says(ref("Item"))}},
        },
    },
    "components": {
        "schemas": {
            "Problem": record("detail", detail=TEXT),
            "List": record("id name", id=INT, name=TEXT),
            "NewItem": record("title list_id", title=TITLE, list_id=INT, due_date=DUE),
            "Item": record(
                "id title list_id list_name due_date done",
                id=INT, title=TEXT, list_id=INT, list_name=TEXT, due_date=DUE, done=FLAG,
            ),
        }
    },
}  # fmt: skip

_INT, _TEXT, _FLAG = {"type": ["integer"]}, {"type": ["string"]}, {"type": ["boolean"]}
_TITLE = {"type": ["string"], "minLength": 1}
_DUE = {"type": ["string", "null"], "format": "date"}
_ID = {"id": _INT}


def operation(method: str, path: str, what: str, status: int = 200, **more: Any) -> dict[str, Any]:
    at = None if what == "unknown" else "/" + path.split("/")[1]
    out = {"method": method, "path": path, "does": what, "collection": at, "status": status}
    out |= {"refuses": 422, "error": "detail", "params": {}, "query": [], "body": None}
    return {**out, **more}


def test_two_collections_and_a_foreign_id() -> None:
    list_id = {"name": "list_id", "required": False, "schema": _INT, "filter": {"field": "list_id"}}
    overdue = {"name": "overdue", "required": False, "schema": _FLAG, "filter": None}
    name = {"from": "join", "through": "list_id", "collection": "/lists", "field": "name"}
    want = {
        "version": 1,
        "collections": {
            "/lists": {
                "id": "id",
                "fields": {
                    "id": {"from": "id", "schema": _INT},
                    "name": {"from": "body", "default": "text", "schema": _TEXT},
                },
            },
            "/items": {
                "id": "id",
                "fields": {
                    "id": {"from": "id", "schema": _INT},
                    "title": {"from": "body", "default": "text", "schema": _TEXT},
                    "list_id": {"from": "body", "default": 1, "schema": _INT},
                    "list_name": {**name, "default": "text", "schema": _TEXT},
                    "due_date": {"from": "body", "default": None, "schema": _DUE},
                    "done": {"from": "body", "default": False, "schema": _FLAG},
                },
            },
        },
        "operations": [
            operation("GET", "/lists", "list", refuses=None),
            operation("POST", "/lists", "create", 201, body={
                "type": ["object"], "required": ["name"], "properties": {"name": _TITLE},
            }),
            operation("GET", "/items", "list", query=[list_id, overdue]),
            operation("POST", "/items", "create", 201, body={
                "type": ["object"], "required": ["title", "list_id"],
                "properties": {"title": _TITLE, "list_id": _INT, "due_date": _DUE},
            }),
            operation("PATCH", "/items/{id}", "merge", params=_ID, body={
                "type": ["object"], "properties": {"title": _TITLE, "done": _FLAG},
            }),
            operation("POST", "/items/{id}/archive", "unknown", refuses=None, params=_ID, sample={
                "id": 1, "title": "text", "list_id": 1, "list_name": "text",
                "due_date": None, "done": False,
            }),
        ],
        "holes": [
            {"kind": "filter", "at": "GET /items", "name": "overdue",
             "why": "no field of the answer has this name"},
            {"kind": "operation", "at": "POST /items/{id}/archive", "name": "",
             "why": "an action on one item: what it changes is not in the contract"},
        ],
    }  # fmt: skip
    assert json.dumps(routes_of(ITEMS), indent=1) == json.dumps(want, indent=1)  # order too
    before = copy.deepcopy(ITEMS)
    routes_of(ITEMS)
    assert before == ITEMS


def with_defaults(**verbs: Any) -> dict[str, Any]:
    """ITEMS with this ``done`` in the body of a verb; a PUT is added to the contract."""
    data = copy.deepcopy(ITEMS)
    data["components"]["schemas"]["NewItem"]["properties"]["done"] = verbs.get("post", FLAG)
    one = data["paths"]["/items/{id}"]
    one["patch"]["requestBody"] = takes(record("", title=TITLE, done=verbs.get("patch", FLAG)))
    if "put" in verbs:
        body = takes(record("title", title=TITLE, done=verbs["put"]))
        one["put"] = {"requestBody": body, "responses": {"200": says(ref("Item")), **NO}}
    data["components"]["schemas"]["Item"]["properties"]["done"] = verbs.get("answer", FLAG)
    return data


def test_a_default_that_only_the_request_names() -> None:
    yes, no = {**FLAG, "default": True}, {**FLAG, "default": False}
    want = routes_of(with_defaults())
    assert want["collections"]["/items"]["fields"]["done"]["default"] is False
    want["collections"]["/items"]["fields"]["done"]["default"] = True
    assert routes_of(with_defaults(post=yes)) == want  # and nothing else changes

    def start(**verbs: Any) -> Any:
        return routes_of(with_defaults(**verbs))["collections"]["/items"]["fields"]["done"]

    assert start(post=yes, answer=no)["default"] is True  # the request wins
    assert start(post=yes, put=no)["default"] is True  # the POST before the PUT
    assert start(put=yes, answer=no)["default"] is True
    assert start(patch=yes)["default"] is False  # left out of a PATCH means unchanged
    assert start(answer=yes)["default"] is True


ORDER = record(
    "uuid state dishId dishName total_count placed_at",
    uuid={**UUID, "readOnly": True},
    state={"enum": ["open", "sent"]},
    dishId=UUID, dishName=TEXT, note={"type": "string", "nullable": True},
    total_count={"type": "integer", "minimum": 0}, placed_at={"type": "string", "format": "date"},
    secret={"type": "string", "writeOnly": True},
)  # fmt: skip
LINE = record(
    "id amount", id=INT, amount={"type": "integer", "minimum": 0, "exclusiveMinimum": True}
)
NEW = {k: ORDER["properties"][k] for k in ("uuid", "dishId", "note")}
ONE = [param("uuid", UUID, "path")]
ORDERS: dict[str, Any] = {
    "servers": [{"url": "https://example.org/api/"}],
    "paths": {
        "/dishes": {"get": {"responses": {200: says(listed(record("id name", id=UUID, name=TEXT)))}}},
        "/orders": {
            "get": {
                "parameters": [
                    param("state", {"type": "string", "enum": ["open", "sent", "any"]}),
                    param("placed_at", {"type": "string", "format": "date"}),
                    param("total_count", TEXT),
                    param("sort", TEXT),
                ],
                "responses": {"200": says(listed(ref("Order")))},
            },
            "post": {
                "requestBody": takes(ref("NewOrder")),
                "responses": {"201": says(ref("Order")), "400": says(record("why", why=TEXT))},
            },
        },
        "/orders/late": {"get": {"responses": {"200": says(listed(ref("Order")))}}},
        "/orders/{uuid}": {
            "parameters": ONE,
            "get": {
                "responses": {
                    "200": says({"allOf": [ref("Order"), record("lines", lines=listed(ref("Line")))]})
                }
            },
            "put": {
                "requestBody": takes(record("state", state=TEXT)),
                "responses": {"200": says(ref("Order"))},
            },
            "delete": {"responses": {"200": says(record("ok", ok=FLAG))}},
        },
        "/orders/{uuid}/lines": {
            "parameters": ONE,
            "get": {"responses": {"200": says(listed(ref("Line")))}},
        },
        "/orders/{uuid}/send": {"parameters": ONE, "post": {"responses": {"204": {}}}},
        "/changes": {"get": {"responses": {"200": {"content": {"text/event-stream": {}}}}}},
    },
    "components": {"schemas": {"Order": ORDER, "NewOrder": record("uuid dishId", **NEW), "Line": LINE}},
}  # fmt: skip


def test_an_action_a_computed_filter_and_a_nested_list_are_holes() -> None:
    out = routes_of(ORDERS)
    assert does(ORDERS) == {
        "GET /api/dishes": "list",
        "GET /api/orders": "list",
        "POST /api/orders": "create",
        "GET /api/orders/late": "unknown",
        "GET /api/orders/{uuid}": "read",
        "PUT /api/orders/{uuid}": "replace",
        "DELETE /api/orders/{uuid}": "delete",
        "GET /api/orders/{uuid}/lines": "unknown",
        "POST /api/orders/{uuid}/send": "unknown",
        "GET /api/changes": "unknown",
    }
    orders = out["collections"]["/api/orders"]
    assert orders["id"] == "uuid" and "secret" not in orders["fields"]
    assert {k: (f["from"], f.get("default")) for k, f in orders["fields"].items()} == {
        "uuid": ("id", None),
        "state": ("body", "open"),
        "dishId": ("body", "00000000-0000-4000-8000-000000000000"),
        "dishName": ("join", "text"),
        "note": ("body", None),
        "total_count": ("default", 0),
        "placed_at": ("default", "2030-01-02"),
        "lines": ("default", []),
    }
    assert orders["fields"]["dishName"]["collection"] == "/api/dishes"
    ops = {f"{o['method']} {o['path']}": o for o in out["operations"]}
    post = ops["POST /api/orders"]
    assert (post["refuses"], post["error"]) == (400, "why")
    assert list(post["body"]["properties"]) == ["dishId", "note"]  # the id is read only
    assert post["body"]["required"] == ["dishId"]
    assert post["body"]["properties"]["note"] == {"type": ["string", "null"]}
    assert [q["filter"] for q in ops["GET /api/orders"]["query"]] == [
        None, {"field": "placed_at"}, None, None,
    ]  # fmt: skip
    assert ops["DELETE /api/orders/{uuid}"]["sample"] == {"ok": False}
    assert ops["GET /api/orders/{uuid}/lines"]["sample"] == []
    assert ops["POST /api/orders/{uuid}/send"]["sample"] is None
    a_list = "a list that is no collection: which rows it has is not in the contract"
    order = "no field of the answer has this name; by its name it is for order or paging"
    action = "an action on one item: what it changes is not in the contract"
    unset = "no request gives it and it has no default"
    assert holes(ORDERS) == {
        ("filter", "GET /api/orders", "state"): "it has values that the field of this name never has",
        ("filter", "GET /api/orders", "total_count"): "the field of this name has another type",
        ("filter", "GET /api/orders", "sort"): order,
        ("operation", "GET /api/orders/late", ""): a_list,
        ("operation", "GET /api/orders/{uuid}/lines", ""): a_list,
        ("operation", "POST /api/orders/{uuid}/send", ""): action,
        ("operation", "GET /api/changes", ""): "it answers with a stream of events",
        ("field", "/api/dishes", "name"): unset,
        ("field", "/api/orders", "total_count"): unset,
        ("field", "/api/orders", "placed_at"): unset,
        ("field", "/api/orders", "lines"): unset,
    }  # fmt: skip


def test_the_contract_of_the_tiny_service() -> None:
    out = routes_of(CONTRACT)
    assert list(out["collections"]) == ["/racks", "/books"]
    name = out["collections"]["/books"]["fields"]["rack_name"]
    assert (name["from"], name["through"], name["collection"]) == ("join", "rack_id", "/racks")
    books = next(o for o in out["operations"] if (o["method"], o["path"]) == ("GET", "/books"))
    assert {q["name"]: q["filter"] for q in books["query"]} == {
        "rack_id": {"field": "rack_id"},
        "returned": {"field": "returned"},
        "overdue": None,
    }
    assert [(h["kind"], h["name"]) for h in out["holes"]] == [("filter", "overdue")]


@pytest.mark.parametrize(
    ("many", "one"),
    [("shelves", "shelf"), ("knives", "knife"), ("dishes", "dish"), ("categories", "category"),
     ("people", "person"), ("price-lists", "price_list"), ("statuses", "status")],
)  # fmt: skip
def test_a_foreign_id_finds_its_collection(many: str, one: str) -> None:
    row = record("id", id=INT, **{f"{one}_id": INT, f"{one}_name": TEXT})
    there = record("id name", id=INT, name=TEXT)
    data = {
        "paths": {
            f"/{many}": {"get": {"responses": {"200": says(listed(there))}}},
            "/things": {"get": {"responses": {"200": says(listed(row))}}},
        }
    }
    found = routes_of(data)["collections"]["/things"]["fields"][f"{one}_name"]
    assert (found["from"], found.get("collection")) == ("join", f"/{many}")


SELF = {"s": record("s", s={"$ref": "#/s"})}
NOT_SAID = "the contract does not describe its good answer"
NO_TYPE = "the contract does not say its type"


def get(schema: Any, **more: Any) -> dict[str, Any]:
    return {"paths": {"/a": {"get": {"responses": {"200": says(schema)}, **more}}}}


@pytest.mark.parametrize(
    ("data", "kind", "at", "name", "why"),
    [
        (None, "contract", "", "", "the contract has no paths"),
        ({}, "contract", "", "", "the contract has no paths"),
        ({"paths": ["/a"]}, "contract", "", "", "the contract has no paths"),
        ({"paths": {"/a": None}}, "contract", "/a", "", "left out: no path"),
        ({"paths": {"a": {"get": {}}}}, "contract", "a", "", "left out: no path"),
        ({"paths": {"/a": {"get": 5}}}, "contract", "GET /a", "", "left out: the operation"),
        ({"paths": {"/a": {"get": {"responses": []}}}}, "contract", "GET /a", "", NOT_SAID),
        (get({"$ref": "#/no/where"}), "contract", "GET /a", "", "the reference '#/no/where'"),
        (get({"type": "text"}), "contract", "GET /a", "", "'text' is no type"),
        (get({"allOf": [{"$ref": "#/x"}]}), "contract", "GET /a", "", "the reference '#/x'"),
        (get(listed(record("", id=INT, b={}))), "contract", "/a", "b", NO_TYPE),
        (get(TEXT, parameters=[{"name": "q", "in": "query"}]), "contract", "GET /a", "q", NO_TYPE),
        (get(TEXT, parameters=[None]), "contract", "GET /a", "", "left out: a parameter"),
        ({**get({"$ref": "#/s"}), **SELF}, "operation", "GET /a", "", "its path is no collection"),
        ({"paths": {"/a": {"post": {"requestBody": {"$ref": "#/no"}}}}, "servers": [None]},
         "contract", "POST /a", "", "the reference '#/no'"),
    ],
)  # fmt: skip
def test_a_damaged_contract_is_told(data: Any, kind: str, at: str, name: str, why: str) -> None:
    out = routes_of(data)
    assert any(
        (h["kind"], h["at"], h["name"]) == (kind, at, name) and h["why"].startswith(why)
        for h in out["holes"]
    )
    json.dumps(out, allow_nan=False)


def places(x: Any, at: tuple[Any, ...] = ()) -> Iterator[tuple[Any, ...]]:
    for k, v in x.items() if isinstance(x, dict) else enumerate(x) if isinstance(x, list) else ():
        yield (*at, k)
        yield from places(v, (*at, k))


@pytest.mark.parametrize("data", [ITEMS, ORDERS])
def test_whatever_is_broken_nothing_stops(data: dict[str, Any]) -> None:
    """Every part of the contract is replaced in turn by things that do not belong there."""
    odd = (None, float("nan"), "x", True, [None], [[]], {}, {"$ref": 5}, date(2030, 1, 2))
    broken = json.loads(json.dumps(data))  # a copy that shares no part with itself
    for *way, last in list(places(broken)):
        inner = broken
        for k in way:
            inner = inner[k]
        kept = inner[last]
        for thing in odd:
            inner[last] = thing
            out = routes_of(broken)
            json.dumps(out, allow_nan=False)
            assert list(out) == ["version", "collections", "operations", "holes"]
        inner[last] = kept


def test_the_usual_refusal_of_fastapi_is_taken_for_a_text() -> None:
    """Today's limit: ``detail`` is a list of objects there, ``routes.json`` names only the
    field, and no hole tells it."""
    data = copy.deepcopy(ITEMS)
    data["components"]["schemas"] |= {
        "Problem": {"type": "object", "properties": {"detail": listed(ref("ValidationError"))}},
        "ValidationError": record("loc msg type", loc=listed(TEXT), msg=TEXT, type=TEXT),
    }
    assert routes_of(data) == routes_of(ITEMS)


def test_a_list_inside_an_object_is_no_collection() -> None:
    """Today's limit: the GET has a sample without rows, and the POST is not understood."""
    data = copy.deepcopy(ITEMS)
    wrapped = record("items total", items=listed(ref("Item")), total=INT)
    data["paths"]["/items"]["get"]["responses"]["200"] = says(wrapped)
    out = routes_of(data)
    assert list(out["collections"]) == ["/lists"]
    ops = {f"{o['method']} {o['path']}": o for o in out["operations"]}
    assert ops["GET /items"]["sample"] == {"items": [], "total": 0}
    assert [q["filter"] for q in ops["GET /items"]["query"]] == [None, None]
    why = "its path is no collection of the contract and no item of one"
    assert holes(data) == {
        ("operation", f"{method} {path}", ""): why
        for method, path in (
            ("GET", "/items"),
            ("POST", "/items"),
            ("PATCH", "/items/{id}"),
            ("POST", "/items/{id}/archive"),
        )
    }

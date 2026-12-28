# SPDX-License-Identifier: AGPL-3.0-or-later
"""The reference service (:mod:`tiny_service`) keeps to its request list and its contract."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
from datetime import date
from typing import Any

import pytest
from tiny_service import CONTRACT, REQUESTS, TinyService, problem, send, serve

from llm_gate.agent.fixedtests import _Contract


@pytest.fixture
def service() -> Iterator[TinyService]:
    with serve(TinyService(today=lambda: date(2030, 1, 2))) as tiny:
        yield tiny


def ask(tiny: TinyService, method: str, path: str, body: Any = None) -> tuple[int, Any]:
    status, text = send(tiny.url, {"method": method, "path": path, "sends": json.dumps(body)})
    return status, json.loads(text) if text else None


def fits(x: Any, schema: dict[str, Any]) -> bool:
    """Only what the schemas of CONTRACT use for answers."""
    s = _Contract(CONTRACT).seen(schema)
    kinds = s["type"] if isinstance(s["type"], list) else [s["type"]]
    names = {dict: "object", list: "array", str: "string", int: "integer", bool: "boolean"}
    if names.get(type(x), "null") not in kinds or ("enum" in s and x not in s["enum"]):
        return False
    if isinstance(x, dict):
        fields = s["properties"]
        return set(x) == set(s["required"]) and all(fits(v, fields[k]) for k, v in x.items())
    return all(fits(v, s["items"]) for v in x) if isinstance(x, list) else True


def test_the_list_holds_on_the_service() -> None:
    with serve() as tiny:  # with the real date: the days of the list are far from any today
        found = [problem(row, *send(tiny.url, row)) for row in REQUESTS]
    assert [x for x in found if x] == []


def test_the_list_is_plain_data_and_keeps_to_the_contract(service: TinyService) -> None:
    assert json.loads(json.dumps(REQUESTS)) == REQUESTS
    asked = set()
    for row in REQUESTS:
        path = re.sub(r"/\d+$", "/{id}", row["path"].partition("?")[0])
        asked.add((path, row["method"].lower()))
        answers = CONTRACT["paths"][path][row["method"].lower()]["responses"]
        said = answers[str(row["status"])]
        text = send(service.url, row)[1]
        if row["status"] == 204:
            assert "content" not in said and text == ""
        else:
            assert fits(json.loads(text), said["content"]["application/json"]["schema"]), row
    verbs = {(p, m) for p, item in CONTRACT["paths"].items() for m in item if m != "parameters"}
    assert asked == verbs  # every operation is asked at least once


def test_llm_gate_reads_the_contract_and_finds_the_rack_of_a_book() -> None:
    ops = {(o.method, o.path): o for o in _Contract(CONTRACT).operations()}
    assert len(ops) == 9
    assert ops["POST", "/books"].references["rack_id"][1] is True


def test_the_comparison_sees_what_differs() -> None:
    row = next(r for r in REQUESTS if r["path"] == "/books/1")
    good = row["answer"]
    assert problem(row, 200, json.dumps(good)) == ""
    assert "status 201" in problem(row, 201, json.dumps(good))
    assert "not {" in problem(row, 200, json.dumps({**good, "returned": 1}))
    assert "no JSON" in problem(row, 200, "")
    gone = REQUESTS[-1]
    assert "no text in detail" in problem(gone, 404, '{"error": "gone"}')


def test_overdue_is_before_today_and_not_returned(service: TinyService) -> None:
    ask(service, "POST", "/racks", {"name": "Hall"})
    for due in ("2030-01-01", "2030-01-02", None):
        ask(service, "POST", "/books", {"title": "Atlas", "rack_id": 1, "due_date": due})
    assert [b["id"] for b in ask(service, "GET", "/books?overdue=true")[1]] == [1]
    assert [b["id"] for b in ask(service, "GET", "/books?overdue=false")[1]] == [2, 3]
    ask(service, "PATCH", "/books/1", {"returned": True})
    assert ask(service, "GET", "/books?overdue=true") == (200, [])


def test_a_book_needs_a_rack_that_is_there(service: TinyService) -> None:
    status, answer = ask(service, "POST", "/books", {"title": "Atlas", "rack_id": 7})
    assert (status, answer) == (422, {"detail": "rack_id: there is no rack 7"})
    assert ask(service, "GET", "/books") == (200, [])


def test_an_id_is_not_given_twice_and_a_change_keeps_the_rest(service: TinyService) -> None:
    ask(service, "POST", "/racks", {"name": "Hall", "colour": "red"})
    book = {"title": "Atlas", "rack_id": 1, "due_date": "2030-05-06"}
    ask(service, "POST", "/books", book)
    ask(service, "DELETE", "/books/1")
    assert ask(service, "POST", "/books", book)[1]["id"] == 2
    changed = ask(service, "PATCH", "/books/2", {"due_date": None, "unknown": 1})[1]
    assert changed == {**book, "id": 2, "rack_name": "Hall", "due_date": None, "returned": False}
    assert ask(service, "PUT", "/racks/1", {"name": "Attic"})[1]["colour"] is None


@pytest.mark.parametrize(
    ("method", "path", "body", "status"),
    [
        ("POST", "/racks", {"name": "x" * 41}, 422),
        ("POST", "/racks", [], 422),
        ("POST", "/books", {"title": "Atlas", "rack_id": True}, 422),
        ("POST", "/books", {"title": "Atlas", "rack_id": 1, "due_date": "2030-02-30"}, 422),
        ("GET", "/books?overdue=yes", None, 422),
        ("GET", "/racks/abc", None, 422),
        ("DELETE", "/books/1", None, 404),
        ("GET", "/nowhere", None, 404),
        ("DELETE", "/racks/1", None, 405),
    ],
)
def test_what_is_refused(
    service: TinyService, method: str, path: str, body: Any, status: int
) -> None:
    ask(service, "POST", "/racks", {"name": "Hall"})
    got, answer = ask(service, method, path, body)
    assert got == status and set(answer) == {"detail"}


def test_the_service_is_stopped_when_a_test_fails() -> None:
    with pytest.raises(RuntimeError), serve() as tiny:
        raise RuntimeError
    with pytest.raises(ConnectionRefusedError):
        send(tiny.url, REQUESTS[0])

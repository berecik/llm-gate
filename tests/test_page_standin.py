# SPDX-License-Identifier: AGPL-3.0-or-later
"""The stand-in for the service of a page (``agent/kit/standin.mjs``), run by Node: it answers
the requests of the tiny service as the service itself does."""

from __future__ import annotations

import copy
import fnmatch
import json
import shutil
import subprocess
import tomllib
from pathlib import Path
from typing import Any

import pytest
from test_page_kit_routes import FLAG, INT, ITEMS, ORDERS, TEXT, listed, param, record, says, takes
from tiny_service import CONTRACT, REQUESTS, problem

from llm_gate.agent.pagekit import routes_of, standin_text

needs_node = pytest.mark.skipif(not shutil.which("node"), reason="node is not installed")

#: Every step is a request ([method, path, body or null]) or a call of the stand-in ({"call"}).
DRIVER = """\
import { readFileSync } from "node:fs";
import { createStandin } from "./standin.mjs";
const { routes, steps } = JSON.parse(readFileSync(process.argv[2], "utf8"));
const api = createStandin(routes);
const out = [];
for (const step of steps) {
  try {
    if (step.call) out.push(api[step.call](...step.args) ?? null);
    else {
      const [method, path, body] = step;
      const got = await api.fetch(path, { method, body });
      out.push([got.status, await got.text()]);
    }
  } catch (e) {
    out.push(`${e.constructor.name}: ${e.message}`);
  }
}
console.log(JSON.stringify(out));
"""


def node(folder: Path, script: str, data: Any) -> Any:
    folder.mkdir(exist_ok=True)
    (folder / "standin.mjs").write_text(standin_text(), encoding="utf-8")
    (folder / "driver.mjs").write_text(script, encoding="utf-8")
    (folder / "data.json").write_text(json.dumps(data), encoding="utf-8")
    ran = subprocess.run(
        ["node", "driver.mjs", "data.json"],
        cwd=folder, capture_output=True, text=True, timeout=60, check=False,
    )  # fmt: skip
    assert ran.returncode == 0, ran.stderr
    return json.loads(ran.stdout)


def replay(folder: Path, contract: Any, *steps: Any) -> list[Any]:
    """What one new stand-in says to each step; the answers of requests as (status, data)."""
    out = node(folder, DRIVER, {"routes": routes_of(contract), "steps": steps})
    return [
        (x[0], json.loads(x[1]) if x[1] else None)
        if isinstance(step, tuple) and isinstance(x, list)
        else x
        for step, x in zip(steps, out, strict=True)
    ]


def ask(method: str, path: str, body: Any = None) -> tuple[str, str, str | None]:
    return method, path, None if body is None else json.dumps(body)


def call(name: str, *args: Any) -> dict[str, Any]:
    return {"call": name, "args": args}


def statuses(answers: list[Any]) -> list[int]:
    return [a[0] for a in answers]


def test_the_file_is_in_the_package() -> None:
    told = tomllib.loads((Path(__file__).parents[1] / "pyproject.toml").read_text())
    globs = told["tool"]["setuptools"]["package-data"]["llm_gate"]
    assert any(fnmatch.fnmatch("agent/kit/standin.mjs", g) for g in globs)
    assert "export function createStandin(" in standin_text()
    assert "import " not in standin_text()  # it needs nothing but the language


@needs_node
def test_it_answers_as_the_tiny_service(tmp_path: Path) -> None:
    rows = [r for r in REQUESTS if not r["rules"]]
    assert len(rows) == 27
    steps = [[r["method"], r["path"], r["sends"]] for r in rows]
    data = {"routes": routes_of(CONTRACT), "steps": steps}
    got = node(tmp_path / "one", DRIVER, data)
    found = [problem(row, *pair) for row, pair in zip(rows, got, strict=True)]
    assert [x for x in found if x] == []
    assert node(tmp_path / "two", DRIVER, data) == got  # and the same again


@needs_node
def test_what_is_refused_and_in_which_order(tmp_path: Path) -> None:
    rack, book = {"name": "Hall"}, {"title": "Atlas", "rack_id": 1}
    cases: list[tuple[Any, int]] = [
        (ask("POST", "/racks", rack), 201),
        (ask("GET", "/nowhere"), 404),
        (ask("GET", "/racks/"), 404),
        (ask("DELETE", "/racks/1"), 405),
        (ask("patch", "/books/1", {}), 405),  # fetch makes only the older methods large
        (ask("post", "/racks", rack), 201),
        (("POST", "/racks", "no JSON"), 422),
        (("POST", "/racks", None), 422),
        (ask("POST", "/racks", []), 422),
        (ask("POST", "/racks", {"name": "x" * 41}), 422),
        (ask("POST", "/racks", {"name": "\N{GRINNING FACE}" * 40}), 201),
        (ask("POST", "/books", {**book, "rack_id": True}), 422),
        (ask("POST", "/books", {**book, "due_date": "2030-02-30"}), 422),
        (ask("GET", "/racks/abc"), 422),
        (ask("GET", "/books?returned=yes"), 422),
        (ask("PATCH", "/books/99", {"title": ""}), 422),  # the body before the id
        (ask("PATCH", "/books/99", {"title": "Birds"}), 404),
        (ask("DELETE", "/books/99"), 404),
    ]
    got = replay(tmp_path, CONTRACT, *(step for step, _ in cases))
    assert statuses(got) == [status for _, status in cases]
    for _, answer in (a for a in got if a[0] >= 400):
        assert list(answer) == ["detail"] and answer["detail"]


@needs_node
def test_rows_ids_and_a_change_over_there(tmp_path: Path) -> None:
    book = {"title": "Atlas", "rack_id": 1, "returned": True, "unknown": 1}
    got = replay(
        tmp_path,
        CONTRACT,
        ask("POST", "/racks", {"name": "Hall", "colour": "red"}),
        ask("POST", "/books", book),
        ask("DELETE", "/books/1"),
        ask("POST", "/books", book),
        ask("PATCH", "/books/2", {"due_date": "2030-05-06"}),
        ask("PUT", "/racks/1", {"name": "Attic"}),
        call("rows", "/books"),
        call("rows", "/racks"),
        call("rows", "/nowhere"),
    )
    want = {"id": 2, "title": "Atlas", "rack_id": 1, "rack_name": "Hall"}
    # POST takes no `returned`, so what was sent is dropped.
    assert got[3] == (201, {**want, "due_date": None, "returned": False})
    after = {**want, "rack_name": "Attic", "due_date": "2030-05-06", "returned": False}
    assert got[6] == [after]
    assert got[7] == [{"id": 1, "name": "Attic", "colour": None}]
    assert got[8].startswith("StandinError: rows: /nowhere")


@needs_node
def test_what_was_sent_and_no_network(tmp_path: Path) -> None:
    rack = {"name": "Hall"}
    got = replay(
        tmp_path,
        CONTRACT,
        ask("POST", "/racks", rack),
        ask("PUT", "/racks/1", {}),
        ask("PUT", "/racks/2", rack),
        ("POST", "/racks", "{"),
        call("offline"),
        ask("POST", "/racks", rack),
        call("offline", False),
        ask("GET", "/racks"),
        call("sent", "POST", "/racks"),
        call("sent", "PUT", "/racks/{id}"),
        call("sent", "PUT", "/racks/2"),
        call("sent", "GET", "/racks"),
        call("sent", "DELETE", "/racks/1"),
    )
    assert got[5] == "TypeError: Failed to fetch"
    assert got[7] == (200, [{"id": 1, "name": "Hall", "colour": None}])
    assert got[8:11] == [[rack, "{", rack], [{}, rack], [rack]]
    assert all(x.startswith("StandinError: sent: ") for x in got[11:])


@needs_node
def test_what_the_contract_does_not_tell_is_a_guess(tmp_path: Path) -> None:
    got = replay(
        tmp_path,
        ITEMS,
        ask("POST", "/items", {"title": "Milk", "list_id": 7}),
        ask("GET", "/items?overdue=true"),
        ask("GET", "/items?list_id=1&list_id=7"),  # the last one counts
        ask("POST", "/items/1/archive"),
        call("unsure"),
    )
    assert got[0][1]["list_name"] == "text"
    assert statuses(got[:4]) == [201, 200, 200, 501]
    assert len(got[1][1]) == len(got[2][1]) == 1
    assert "POST /items/1/archive" in got[3][1]["detail"]
    assert got[4] == [
        "/items: list_id 7 points to nothing in /lists",
        'GET /items: the parameter "overdue" was left out',
        "POST /items/1/archive: no answer (501)",
    ]


@needs_node
def test_uuids_samples_and_a_contract_that_names_no_refusal(tmp_path: Path) -> None:
    dish = "11111111-1111-4111-8111-111111111111"
    first = "00000000-0000-4000-8000-000000000001"
    got = replay(
        tmp_path,
        ORDERS,
        ask("POST", "/api/orders", {"note": "no dish"}),
        ask("POST", "/api/orders", {"dishId": dish}),
        ask("PUT", f"/api/orders/{first}", {"state": 5}),
        ask("GET", f"/api/orders/{first}/lines"),
        ask("GET", "/api/orders/late"),
        ask("DELETE", f"/api/orders/{first}"),
        ask("GET", f"/api/orders/{first}"),
        call("unsure"),
    )
    assert got[0][0] == 400 and got[0][1]["why"].startswith("dishId: ")
    assert (got[1][0], got[1][1]["uuid"]) == (201, first)
    # PUT takes only `state`: what it cannot send stays as it is.
    assert (got[2][0], got[2][1]["state"], got[2][1]["dishId"]) == (200, 5, dish)
    assert got[3] == (200, []) and got[4] == (200, [])
    assert got[5] == (200, {"ok": False})
    assert got[6][0] == 404
    assert any("the contract names no refusal" in x for x in got[7])


LIMITS = {
    "code": {"type": "string", "pattern": "^[A-Z]+$"},
    "odd": {"type": "string", "pattern": r"\A(?P<x>a)\Z"},  # Python's: not checked
    "count": {"type": "integer", "minimum": 1, "maximum": 5},
    "price": {"type": "number", "exclusiveMinimum": 0},
    "at": {"type": "string", "format": "date-time"},
    "tags": {**listed(TEXT), "maxItems": 1},
    "size": {"anyOf": [INT, FLAG]},
    "place": {**record("row", row=INT), "additionalProperties": False},
}


@needs_node
def test_every_keyword_of_a_schema(tmp_path: Path) -> None:
    contract = copy.deepcopy(ITEMS)
    contract["paths"]["/lists"]["post"]["requestBody"] = takes(record("", **LIMITS))
    good: list[dict[str, Any]] = [
        {"code": "AB", "odd": "b", "count": 5, "price": 0.5, "at": "2030-01-02T10:00"},
        {"tags": ["a"], "size": True, "place": {"row": 1}},
    ]
    bad: list[dict[str, Any]] = [
        {"code": "ab"}, {"count": 0}, {"count": 6}, {"count": 1.5}, {"price": 0},
        {"at": "2030-01-02"}, {"at": "2030-02-30T10:00"}, {"tags": ["a", "b"]}, {"tags": [1]},
        {"size": "big"}, {"place": {}}, {"place": {"row": 1, "x": 1}}, {"code": None},
    ]  # fmt: skip
    got = replay(tmp_path, contract, *(ask("POST", "/lists", b) for b in good + bad))
    assert statuses(got) == [201] * len(good) + [422] * len(bad)
    assert got[-3][1]["detail"] == "place.row: is required"


@needs_node
def test_a_real_segment_wins_over_a_parameter(tmp_path: Path) -> None:
    contract = copy.deepcopy(ITEMS)
    one = {"get": {"responses": {"200": says(TEXT)}}, "parameters": [param("id", INT, "path")]}
    contract["paths"]["/items/{id}"] |= one
    contract["paths"]["/items/new"] = {"get": {"responses": {"200": says(FLAG)}}}
    got = replay(tmp_path, contract, ask("GET", "/items/new"), ask("PATCH", "/items/new", {}))
    assert got[0] == (200, False)
    assert got[1][0] == 422  # `new` is no id, but PATCH is known only there


USES_OF_FETCH = """\
import { readFileSync } from "node:fs";
import { createStandin } from "./standin.mjs";
const routes = JSON.parse(readFileSync(process.argv[2], "utf8"));
const [one, two] = [createStandin(routes), createStandin(routes)];
const { fetch } = one; // as a global, without its object
const failed = (promise) => promise.then(() => "", (e) => e.name);
const init = { method: "POST", body: '{"name": "Hall"}' };
const made = await fetch(new Request("http://localhost:3000/racks", init));
await fetch(new URL("http://localhost:3000/racks"), { ...init, body: new Blob([init.body]) });
one.rows("/racks")[0].name = "changed";
const stop = new AbortController();
const late = failed(fetch("/racks", { signal: stop.signal }));
stop.abort();
console.log(JSON.stringify({
  type: made.headers.get("content-type"),
  one: one.rows("/racks").map((x) => x.name),
  two: two.rows("/racks"),
  late: await late,
  early: await failed(fetch("/racks", { signal: stop.signal })),
  body: await failed(fetch("/racks", { body: "{}" })),
  version: (() => { try { createStandin({}); } catch (e) { return e.constructor.name; } })(),
}));
"""


@needs_node
def test_it_is_called_as_fetch_and_shares_no_memory(tmp_path: Path) -> None:
    assert node(tmp_path, USES_OF_FETCH, routes_of(CONTRACT)) == {
        "type": "application/json",
        "one": ["Hall", "Hall"],
        "two": [],
        "late": "AbortError",
        "early": "AbortError",
        "body": "TypeError",
        "version": "StandinError",
    }

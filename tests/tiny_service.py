# SPDX-License-Identifier: AGPL-3.0-or-later
"""A small service with memory, its contract, and a list of requests with their answers.

It is the reference for a stand-in made from :data:`CONTRACT`: both must answer
:data:`REQUESTS` alike. The service is written by hand and shares no code with llm-gate.
Racks hold books; a book is overdue when its ``due_date`` is past and it is not returned.
"""

from __future__ import annotations

import http.client
import json
import re
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import date
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any
from urllib.parse import parse_qsl, urlsplit

# -- the contract -----------------------------------------------------------------------------------


def _ref(name: str) -> dict[str, Any]:
    return {"$ref": f"#/components/schemas/{name}"}


def _json(schema: dict[str, Any], what: str = "OK") -> dict[str, Any]:
    return {"description": what, "content": {"application/json": {"schema": schema}}}


def _body(name: str) -> dict[str, Any]:
    return {"required": True, "content": {"application/json": {"schema": _ref(name)}}}


def _query(name: str, kind: str, what: str) -> dict[str, Any]:
    return {"name": name, "in": "query", "description": what, "schema": {"type": kind}}


_ID = {"name": "id", "in": "path", "required": True, "schema": {"type": "integer"}}
_WRONG = {"422": _json(_ref("Problem"), "Refused")}
_WRONG_OR_GONE = {**_WRONG, "404": _json(_ref("Problem"), "Not found")}
_NAME = {"type": "string", "minLength": 1, "maxLength": 40}
_COLOUR = {"type": ["string", "null"], "enum": ["red", "green", None]}
_TITLE = {"type": "string", "minLength": 1}
_DUE = {"type": ["string", "null"], "format": "date"}

CONTRACT: dict[str, Any] = {
    "openapi": "3.1.0",
    "info": {"title": "Racks and books", "version": "1.0.0"},
    "paths": {
        "/racks": {
            "get": {"responses": {"200": _json({"type": "array", "items": _ref("Rack")})}},
            "post": {
                "requestBody": _body("NewRack"),
                "responses": {"201": _json(_ref("Rack"), "Created"), **_WRONG},
            },
        },
        "/racks/{id}": {
            "parameters": [_ID],
            "get": {"responses": {"200": _json(_ref("Rack")), **_WRONG_OR_GONE}},
            "put": {
                "requestBody": _body("NewRack"),
                "responses": {"200": _json(_ref("Rack")), **_WRONG_OR_GONE},
            },
        },
        "/books": {
            "get": {
                "parameters": [
                    _query("rack_id", "integer", "Only the books of this rack"),
                    _query("returned", "boolean", "Only books that are returned, or are not"),
                    _query("overdue", "boolean", "Due before today and not returned, or the rest"),
                ],
                "responses": {"200": _json({"type": "array", "items": _ref("Book")}), **_WRONG},
            },
            "post": {
                "description": "A rack_id that is not there is refused with 422.",
                "requestBody": _body("NewBook"),
                "responses": {"201": _json(_ref("Book"), "Created"), **_WRONG},
            },
        },
        "/books/{id}": {
            "parameters": [_ID],
            "get": {"responses": {"200": _json(_ref("Book")), **_WRONG_OR_GONE}},
            "patch": {
                "requestBody": _body("BookChange"),
                "responses": {"200": _json(_ref("Book")), **_WRONG_OR_GONE},
            },
            "delete": {"responses": {"204": {"description": "Deleted"}, **_WRONG_OR_GONE}},
        },
    },
    "components": {
        "schemas": {
            "Rack": {
                "type": "object",
                "required": ["id", "name", "colour"],
                "properties": {"id": {"type": "integer"}, "name": _NAME, "colour": _COLOUR},
            },
            "NewRack": {
                "type": "object",
                "required": ["name"],
                "properties": {"name": _NAME, "colour": _COLOUR},
            },
            "Book": {
                "type": "object",
                "required": ["id", "title", "rack_id", "rack_name", "due_date", "returned"],
                "properties": {
                    "id": {"type": "integer"},
                    "title": _TITLE,
                    "rack_id": {"type": "integer"},
                    "rack_name": {"type": "string"},
                    "due_date": _DUE,
                    "returned": {"type": "boolean"},
                },
            },
            "NewBook": {
                "type": "object",
                "required": ["title", "rack_id"],
                "properties": {"title": _TITLE, "rack_id": {"type": "integer"}, "due_date": _DUE},
            },
            "BookChange": {
                "type": "object",
                "properties": {"title": _TITLE, "due_date": _DUE, "returned": {"type": "boolean"}},
            },
            "Problem": {
                "type": "object",
                "required": ["detail"],
                "properties": {"detail": {"type": "string"}},
            },
        }
    },
}

# -- the service ------------------------------------------------------------------------------------


class Refused(Exception):
    def __init__(self, status: int, detail: str) -> None:
        super().__init__(detail)
        self.status = status


def _is_day(x: Any) -> bool:
    try:
        return bool(re.fullmatch(r"\d{4}-\d\d-\d\d", x, re.ASCII) and date.fromisoformat(x))
    except (TypeError, ValueError):
        return False


Rule = tuple[Callable[[Any], bool], str]
RULES: dict[str, Rule] = {
    "name": (lambda x: isinstance(x, str) and 1 <= len(x) <= 40, "must be 1 to 40 characters"),
    "colour": (lambda x: x in ("red", "green", None), "must be red, green or null"),
    "title": (lambda x: isinstance(x, str) and x != "", "must be a text that is not empty"),
    "rack_id": (lambda x: type(x) is int, "must be a whole number"),
    "due_date": (lambda x: x is None or _is_day(x), "must be a day (YYYY-MM-DD) or null"),
    "returned": (lambda x: type(x) is bool, "must be true or false"),
}


def _fields(sent: str, takes: tuple[str, ...], needs: tuple[str, ...] = ()) -> dict[str, Any]:
    """The known fields of a JSON body; others are dropped."""
    try:
        data = json.loads(sent)
    except ValueError:
        raise Refused(422, "body: must be JSON") from None
    if not isinstance(data, dict):
        raise Refused(422, "body: must be an object")
    for name in takes:
        if name in needs and name not in data:
            raise Refused(422, f"{name}: is required")
        if name in data and not RULES[name][0](data[name]):
            raise Refused(422, f"{name}: {RULES[name][1]}")
    return {k: data[k] for k in takes if k in data}


def _whole(name: str, text: str) -> int:
    if not re.fullmatch(r"-?\d+", text, re.ASCII):
        raise Refused(422, f"{name}: must be a whole number")
    return int(text)


def _flag(name: str, text: str) -> bool:
    if text not in ("true", "false"):
        raise Refused(422, f"{name}: must be true or false")
    return text == "true"


class TinyService:
    """The rules, without HTTP: :meth:`answer` takes a request and returns status and body."""

    def __init__(self, today: Callable[[], date] = date.today) -> None:
        self.today = today
        self.url = ""  # set by :func:`serve`
        self.rows: dict[str, dict[int, dict[str, Any]]] = {"racks": {}, "books": {}}
        self.last = {"racks": 0, "books": 0}  # an id is never given twice
        self.lock = threading.Lock()

    def answer(self, method: str, target: str, sent: str = "") -> tuple[int, Any]:
        url = urlsplit(target)
        m = re.fullmatch(r"/(racks|books)(?:/([^/]+))?", url.path)
        try:
            if m is None:
                raise Refused(404, "path: there is nothing here")
            does = getattr(self, f"{method.lower()}_{m[1] if m[2] is None else m[1][:-1]}", None)
            if does is None:
                raise Refused(405, "method: not allowed here")
            with self.lock:
                if m[2] is None:
                    return does(dict(parse_qsl(url.query, keep_blank_values=True)), sent)
                return does(_whole("id", m[2]), sent)
        except Refused as e:
            return e.status, {"detail": str(e)}

    def _add(self, kind: str, row: dict[str, Any]) -> dict[str, Any]:
        self.last[kind] += 1
        self.rows[kind][self.last[kind]] = {"id": self.last[kind], **row}
        return self.rows[kind][self.last[kind]]

    def _find(self, kind: str, id: int) -> dict[str, Any]:
        if id not in self.rows[kind]:
            raise Refused(404, f"id: there is no {kind[:-1]} {id}")
        return self.rows[kind][id]

    def _book(self, row: dict[str, Any]) -> dict[str, Any]:
        return {**row, "rack_name": self.rows["racks"][row["rack_id"]]["name"]}

    def _overdue(self, row: dict[str, Any]) -> bool:
        due = row["due_date"]
        return due is not None and due < self.today().isoformat() and not row["returned"]

    def get_racks(self, query: dict[str, str], sent: str) -> tuple[int, Any]:
        return 200, list(self.rows["racks"].values())

    def post_racks(self, query: dict[str, str], sent: str) -> tuple[int, Any]:
        return 201, self._add(
            "racks", {"colour": None, **_fields(sent, ("name", "colour"), ("name",))}
        )

    def get_rack(self, id: int, sent: str) -> tuple[int, Any]:
        return 200, self._find("racks", id)

    def put_rack(self, id: int, sent: str) -> tuple[int, Any]:
        new = {"colour": None, **_fields(sent, ("name", "colour"), ("name",))}
        self._find("racks", id).update(new)
        return 200, self._find("racks", id)

    def get_books(self, query: dict[str, str], sent: str) -> tuple[int, Any]:
        rows = list(self.rows["books"].values())
        if "rack_id" in query:
            rack = _whole("rack_id", query["rack_id"])
            rows = [r for r in rows if r["rack_id"] == rack]
        if "returned" in query:
            returned = _flag("returned", query["returned"])
            rows = [r for r in rows if r["returned"] == returned]
        if "overdue" in query:
            overdue = _flag("overdue", query["overdue"])
            rows = [r for r in rows if self._overdue(r) == overdue]
        return 200, [self._book(r) for r in rows]

    def post_books(self, query: dict[str, str], sent: str) -> tuple[int, Any]:
        new = _fields(sent, ("title", "rack_id", "due_date"), ("title", "rack_id"))
        if new["rack_id"] not in self.rows["racks"]:
            raise Refused(422, f"rack_id: there is no rack {new['rack_id']}")
        return 201, self._book(self._add("books", {"due_date": None, "returned": False, **new}))

    def get_book(self, id: int, sent: str) -> tuple[int, Any]:
        return 200, self._book(self._find("books", id))

    def patch_book(self, id: int, sent: str) -> tuple[int, Any]:
        new = _fields(sent, ("title", "due_date", "returned"))
        self._find("books", id).update(new)
        return 200, self._book(self._find("books", id))

    def delete_book(self, id: int, sent: str) -> tuple[int, Any]:
        self._find("books", id)
        del self.rows["books"][id]
        return 204, None


@contextmanager
def serve(service: TinyService | None = None) -> Iterator[TinyService]:
    """The service on a free port of 127.0.0.1, stopped at the end whatever happens."""
    tiny = service or TinyService()

    class Handler(BaseHTTPRequestHandler):
        def _do(self) -> None:
            sent = self.rfile.read(int(self.headers.get("Content-Length") or 0))
            status, body = tiny.answer(self.command, self.path, sent.decode("utf-8", "replace"))
            data = b"" if status == 204 else json.dumps(body).encode()
            self.send_response(status)
            if data:
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = _do

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.daemon_threads = True
    thread = threading.Thread(target=server.serve_forever, args=(0.01,), daemon=True)
    thread.start()
    try:
        tiny.url = f"http://127.0.0.1:{server.server_address[1]}"
        yield tiny
    finally:
        server.shutdown()
        server.server_close()
        thread.join(5)


# -- the requests -----------------------------------------------------------------------------------


def _row(
    method: str, path: str, status: int, answer: Any = None, *, body: Any = None, raw: str = ""
) -> dict[str, Any]:
    sends = raw or (None if body is None else json.dumps(body))
    rules = "overdue=" in path
    return {
        "method": method,
        "path": path,
        "sends": sends,
        "status": status,
        "answer": answer,
        "rules": rules,
    }


def _rack(id: int, name: str, colour: str | None = None) -> dict[str, Any]:
    return {"id": id, "name": name, "colour": colour}


def _a_book(id: int, title: str, rack: dict[str, Any], due: str | None = None) -> dict[str, Any]:
    more = {"rack_id": rack["id"], "rack_name": rack["name"], "due_date": due, "returned": False}
    return {"id": id, "title": title, **more}


_HALL, _ATTIC, _LOFT = _rack(1, "Hall", "red"), _rack(2, "Attic"), _rack(2, "Loft")
_ATLAS = _a_book(1, "Atlas", _HALL, "2000-01-01")
_BIRDS = _a_book(2, "Birds", _ATTIC, "2999-12-31")
_CHESS = _a_book(3, "Chess", _HALL)
_ATLAS_BACK = {**_ATLAS, "returned": True}

#: One journey, in this order, from an empty store. Plain JSON data, so ``json.dumps(REQUESTS)``
#: carries it to another language. ``sends`` is the text of the request's body, or None.
#: ``answer`` is the whole body of a 2xx; None for a 204 and for a refusal, where the contract
#: promises only a ``detail``. ``rules``: the row needs the meaning of ``overdue``, which the
#: contract tells only in words. :func:`problem` compares.
REQUESTS: list[dict[str, Any]] = [
    _row("GET", "/racks", 200, []),
    _row("POST", "/racks", 201, _HALL, body={"name": "Hall", "colour": "red"}),
    _row("POST", "/racks", 201, _ATTIC, body={"name": "Attic"}),
    _row("POST", "/racks", 422, body={"name": ""}),
    _row("POST", "/racks", 422, body={}),
    _row("POST", "/racks", 422, body={"name": 5}),
    _row("POST", "/racks", 422, body={"name": "Shed", "colour": "pink"}),
    _row("POST", "/racks", 422, raw='{"name": '),
    _row("GET", "/racks", 200, [_HALL, _ATTIC]),
    _row("GET", "/racks/99", 404),
    _row(
        "POST",
        "/books",
        201,
        _ATLAS,
        body={"title": "Atlas", "rack_id": 1, "due_date": "2000-01-01"},
    ),
    _row(
        "POST",
        "/books",
        201,
        _BIRDS,
        body={"title": "Birds", "rack_id": 2, "due_date": "2999-12-31"},
    ),
    _row("POST", "/books", 201, _CHESS, body={"title": "Chess", "rack_id": 1}),
    _row("POST", "/books", 422, body={"title": None, "rack_id": 1}),
    _row("POST", "/books", 422, body={"title": "Dogs", "rack_id": 1, "due_date": "tomorrow"}),
    _row("GET", "/books", 200, [_ATLAS, _BIRDS, _CHESS]),
    _row("GET", "/books?rack_id=1", 200, [_ATLAS, _CHESS]),
    _row("GET", "/books?rack_id=abc", 422),
    _row("GET", "/books?overdue=true", 200, [_ATLAS]),
    _row("GET", "/books?overdue=false", 200, [_BIRDS, _CHESS]),
    _row("PATCH", "/books/1", 200, _ATLAS_BACK, body={"returned": True}),
    _row("GET", "/books?returned=true", 200, [_ATLAS_BACK]),
    _row("GET", "/books?rack_id=1&returned=false", 200, [_CHESS]),
    _row("GET", "/books?overdue=true", 200, []),
    _row("PATCH", "/books/99", 404, body={"returned": True}),
    _row("PATCH", "/books/3", 422, body={"title": ""}),
    _row("PUT", "/racks/2", 200, _LOFT, body={"name": "Loft"}),
    _row("GET", "/books/2", 200, {**_BIRDS, "rack_name": "Loft"}),
    _row("DELETE", "/books/3", 204),
    _row("GET", "/books/3", 404),
]


def send(url: str, row: dict[str, Any]) -> tuple[int, str]:
    """One row of the list over HTTP: the status and the text of the answer."""
    link = http.client.HTTPConnection(urlsplit(url).netloc, timeout=10)
    try:
        headers = {"Content-Type": "application/json"} if row["sends"] is not None else {}
        link.request(row["method"], row["path"], row["sends"], headers)
        got = link.getresponse()
        return got.status, got.read().decode()
    finally:
        link.close()


def problem(row: dict[str, Any], status: int, text: str) -> str:
    """What is wrong with an answer to ``row``; "" = nothing."""
    at = f"{row['method']} {row['path']} {row['sends'] or ''}".strip()
    if status != row["status"]:
        return f"{at}: status {status}, not {row['status']}: {text}"
    if status == 204:
        return f"{at}: a 204 with a body: {text}" if text else ""
    try:
        got = json.loads(text)
    except ValueError:
        return f"{at}: no JSON: {text}"
    if status >= 400:
        good = isinstance(got, dict) and isinstance(got.get("detail"), str)
        return "" if good else f"{at}: no text in detail: {text}"
    # As text, because 1 == True in Python.
    want, have = (json.dumps(x, sort_keys=True) for x in (row["answer"], got))
    return "" if want == have else f"{at}: {have}, not {want}"

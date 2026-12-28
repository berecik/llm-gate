# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the tests of a page know of the service behind it: its contract as the data of
``routes.json``, for a stand-in that remembers what it was sent.

Only what the contract says is derived. The rest (a computed filter, an action, a list inside
an item) is written down as a hole. A model wrote the contract, so anything may be missing or
of another type: that makes a hole too, never an error.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from importlib import resources
from typing import Any
from urllib.parse import urlsplit

from llm_gate.agent.fixedtests import _METHODS, _bare
from llm_gate.agent.pageschema import (
    IS_ID,
    Schemas,
    as_dict,
    as_list,
    fields_of,
    nullable,
    told,
    types_of,
)

_TIMES = ("date", "date-time", "time")
_ORDER = re.compile(
    r"((sort|order)(_?(by|dir|direction))?|limit|offset|skip|page(_?(size|no|number))?"
    r"|per_?page|cursor)",
    re.IGNORECASE,
)
_ACTION = "an action on one item: what it changes is not in the contract"


@dataclass
class _Route:
    """One operation of the contract."""

    method: str
    path: str
    params: dict[str, Any] = field(default_factory=dict)
    query: list[dict[str, Any]] = field(default_factory=list)
    sends: bool = False  # it takes a body, of whatever kind
    body: dict[str, Any] | None = None  # its schema when it is JSON
    status: int = 200
    answer: dict[str, Any] = field(default_factory=dict)  # empty = no JSON, or not described
    refuses: int | None = None
    error: str = "detail"
    stream: bool = False
    does: str = "unknown"
    collection: str | None = None


class _Reader(Schemas):
    """The operations of a contract."""

    def routes(self) -> list[_Route]:
        servers = as_list(self.data.get("servers"))
        url = str(as_dict(servers[0]).get("url") or "") if servers else ""
        try:
            prefix = urlsplit(url).path.rstrip("/") if "{" not in url else ""
        except ValueError:
            prefix = ""
        if not self.paths:
            self.hole("contract", "the contract has no paths")
        out = []
        for path, raw in self.paths.items():
            self.at = path
            item = self.follow(raw)
            found = [m for m in _METHODS if m in item] if path.startswith("/") else []
            if not found:
                self.hole("contract", "left out: no path that begins with / and has an operation")
            for method in found:
                self.at = f"{method.upper()} {prefix}{path}"
                if isinstance(item[method], dict):
                    out.append(self.route(method.upper(), prefix + path, item, item[method]))
                else:
                    self.hole("contract", "left out: the operation is no object")
        return out

    def route(
        self, method: str, path: str, item: Mapping[str, Any], said: Mapping[str, Any]
    ) -> _Route:
        r = _Route(method, path)
        listed: dict[tuple[str, str], Any] = {
            ("path", name): {} for name in re.findall(r"\{([^{}]*)\}", path)
        }
        inside = set(listed)
        for raw in (*as_list(item.get("parameters")), *as_list(said.get("parameters"))):
            p = self.follow(raw)
            if isinstance(p.get("name"), str) and p["name"]:
                listed[str(p.get("in")), p["name"]] = p
            else:
                self.hole("contract", "left out: a parameter without a name")
        for (place, name), p in listed.items():
            if place != "query" and (place, name) not in inside:
                continue
            schema = told(self.clean(p.get("schema")))
            if not schema:
                self.hole("contract", "the contract does not say its type", name)
            if place == "path":
                r.params[name] = schema
            else:
                needed = p.get("required") is True
                r.query.append({"name": name, "required": needed, "schema": schema, "filter": None})
        if method in ("POST", "PUT", "PATCH") and "requestBody" in said:
            r.sends = True
            r.body = self.content(self.follow(said["requestBody"]), "readOnly")
        self.answers(r, as_dict(said.get("responses")))
        return r

    def answers(self, r: _Route, said: Mapping[str, Any]) -> None:
        named = min((k for k in said if re.fullmatch(r"2[0-9][0-9]", k)), default="")
        r.status = int(named or 200)
        good = self.follow(said.get(named or "2XX"))
        kinds = as_dict(good.get("content"))
        r.stream = any("event-stream" in k for k in kinds)
        schema = self.content(good, "writeOnly")
        r.answer = schema or {}
        known = bool(schema) or bool(kinds) and schema is None  # it may be no JSON
        if not known and r.status != 204 and r.method != "DELETE":
            self.hole("contract", "the contract does not describe its good answer")
        refusal = next((k for k in ("422", "400", "4XX") if k in said), "")
        if refusal:
            r.refuses = 400 if refusal == "4XX" else int(refusal)
        for key in (refusal, "404"):  # an unknown id is refused in the same shape
            if problem := self.content(self.follow(said.get(key)), "writeOnly"):
                texts = [k for k, v in fields_of(problem).items() if "string" in types_of(v)]
                usual = [k for k in ("detail", "message", "error") if k in texts]
                needed = [k for k in problem.get("required", ()) if k in texts]
                r.error = next(iter((*usual, *needed)), "detail")
                return


# -- what the operations do --------------------------------------------------------------------


def _collections(routes: Iterable[_Route]) -> dict[str, str]:
    """The paths that answer with a list of objects → the field with their id."""
    routes, out = list(routes), dict[str, str]()
    posts = {r.path for r in routes if r.method == "POST"}
    for r in routes:
        if r.method != "GET" or "{" in r.path or "array" not in types_of(r.answer):
            continue
        inside = re.compile(re.escape(r.path.rstrip("/")) + r"/\{([^{}]*)\}/?")
        names = ["id", *(m[1] for x in routes if (m := inside.fullmatch(x.path)))]
        fields = fields_of(r.answer.get("items"))
        for name in names:
            if types_of(fields.get(name, {})) & {"string", "integer", "number"}:
                out[r.path] = name
                break
    # `/items/late` beside `/items` shows rows of `/items`; it has none of its own.
    return {
        p: name
        for p, name in out.items()
        if p in posts or not any(q != "/" and p.startswith(q.rstrip("/") + "/") for q in out)
    }


def _understand(r: _Route, collections: dict[str, str]) -> str:
    """Sets what ``r`` does; the answer is why that is not known, or nothing."""
    if r.stream:
        return "it answers with a stream of events"
    home = {p.rstrip("/"): p for p in reversed(collections)}
    m = re.fullmatch(r"(.*)/\{[^{}]*\}/?", r.path)
    if r.path in collections:
        at, does = r.path, {"GET": "list", "POST": "create"}.get(r.method, "")
        if not does:
            return "it changes a whole collection: how is not in the contract"
    elif m and m[1] in home:
        verbs = {"GET": "read", "PATCH": "merge", "PUT": "replace", "DELETE": "delete"}
        at, does = home[m[1]], verbs.get(r.method, "")
        if not does:
            return _ACTION
    elif r.method == "GET" and "array" in types_of(r.answer):
        return "a list that is no collection: which rows it has is not in the contract"
    elif any(re.match(re.escape(p) + r"/\{[^{}]*\}/", r.path) for p in home):
        return _ACTION
    else:
        return "its path is no collection of the contract and no item of one"
    if does in ("create", "merge", "replace"):
        if r.sends and r.body is None:
            return "its body is no JSON"
        if (r.sends or does != "create") and not fields_of(r.body):
            return "the contract does not say what is in its body"
    if does not in ("list", "delete") and r.answer and collections[at] not in fields_of(r.answer):
        return "its answer is no object of the collection"
    r.does, r.collection = does, at
    return ""


def _singulars(word: str) -> set[str]:
    """``shelves`` → also ``shelf``, ``dishes`` → also ``dish``: more than ``_bare`` finds."""
    word = re.sub(r"[-_]", "", word.lower())
    out = {word, _bare(word)}
    if word.endswith("es"):
        out.add(word[:-2])
    if word.endswith("ves"):
        out |= {word[:-3] + "f", word[:-3] + "fe"}
    for many, one in (("people", "person"), ("children", "child"), ("men", "man")):
        if word.endswith(many):
            out.add(word[: -len(many)] + one)
    return out


def _join(name: str, rows: Mapping[str, Mapping[str, Any]], path: str) -> dict[str, Any] | None:
    """``list_name`` or ``listName`` beside ``list_id``: the ``name`` of that list."""
    for through in rows[path]:
        m = IS_ID.fullmatch(through)
        if not m or not m[1] or name == through:
            continue
        for there, fields in rows.items():
            if _singulars(there.rstrip("/").rsplit("/", 1)[-1]) & _singulars(m[1]):
                for f in fields:
                    if name in (f"{m[1]}_{f}", m[1] + f[:1].upper() + f[1:]):
                        return {"from": "join", "through": through, "collection": there, "field": f}
    return None


def _no_filter(name: str, asked: Mapping[str, Any], fields: Mapping[str, Any]) -> str:
    """Why a parameter does not mean "the field of this name has this value"; or nothing."""
    if name not in fields:
        order = "; by its name it is for order or paging" if _ORDER.fullmatch(name) else ""
        return "no field of the answer has this name" + order
    have = fields[name]
    if not types_of(have) or types_of(have) & {"array", "object"}:
        return "the field of this name is no single value"
    ours, theirs = ({"number" if t == "integer" else t for t in types_of(s)} for s in (asked, have))
    form = asked.get("format")
    if "anyOf" in asked or ours and not ours & theirs:
        return "the field of this name has another type"
    if form in _TIMES and form != have.get("format"):
        return "the field of this name has another format"
    if "enum" in have and set(map(str, asked.get("enum", ()))) - set(map(str, have["enum"])):
        return "it has values that the field of this name never has"
    return ""


def _kit_texts(*ends: str) -> dict[str, str]:
    folder = resources.files("llm_gate.agent").joinpath("kit")
    found = sorted((f.name, f) for f in folder.iterdir() if f.name.endswith(ends))
    return {name: f.read_text("utf-8") for name, f in found}


def kit_files() -> dict[str, str]:
    """The JavaScript of the kit, name → text; the files import each other by these names.
    ``standin.mjs`` is the service of a page in the memory of one test, made from
    ``routes.json``."""
    return _kit_texts(".mjs")


def page_kit(
    names: Mapping[str, Any],
    routes: Mapping[str, Any],
    app: str = "../../src/App",
    export: str = "default",
) -> dict[str, str]:
    """All files of the kit of one page, name → text, for one folder. Its tests import
    ``page.tsx``; ``setup.ts`` belongs into the ``setupFiles`` of vitest.

    ``names`` is the data of ``names.json`` and ``routes`` that of ``routes.json`` (with its
    rules: ``pagerules.with_rules``). ``app`` is the module with the root component of the page,
    as an import in the folder of the kit names it, and ``export`` the name it has there."""
    if not re.fullmatch(r"[A-Za-z_$][\w$]*", export, re.ASCII):
        raise ValueError(f"no name of an export: {export!r}")
    entry = (
        "// Written by llm-gate: the root component of the page.\n"
        f"export {{ {export} as App }} from {json.dumps(app)};\n"
    )
    data = {"names.json": names, "routes.json": routes}
    texts = {k: json.dumps(v, indent=2, ensure_ascii=False) + "\n" for k, v in data.items()}
    return {**_kit_texts(".mjs", ".mts", ".ts", ".tsx"), "entry.ts": entry, **texts}


def routes_of(data: Any) -> dict[str, Any]:
    """The data of ``routes.json`` for a parsed OpenAPI contract. It never raises: what it
    could not derive or read is in ``holes``, each with a reason."""
    reader = _Reader(data if isinstance(data, dict) else {})
    routes = reader.routes()
    ids = _collections(routes)
    why = [_understand(r, ids) for r in routes]
    rows: dict[str, dict[str, Any]] = {p: {} for p in ids}
    needed, given = set(), set()
    for r in sorted(routes, key=lambda r: r.does != "list"):  # one item alone may have more
        answer = r.answer.get("items", {}) if r.does == "list" else r.answer
        if r.collection is not None and r.does != "delete":
            for name, s in fields_of(answer).items():
                if name not in rows[r.collection]:
                    rows[r.collection][name] = s
                    if name in answer.get("required", ()):
                        needed.add((r.collection, name))
            given |= {(r.collection, name) for name in fields_of(r.body)}
    # What a field is when a request leaves it out is said by the schema of the request, first by
    # that of the POST. In a PATCH a default means "unchanged", so it is not read.
    unsent = {
        (r.collection, name): s["default"]
        for does in ("replace", "create")
        for r in routes
        if r.does == does
        for name, s in fields_of(r.body).items()
        if "default" in s
    }

    operations = []
    for r, reason in zip(routes, why, strict=True):
        reader.at = f"{r.method} {r.path}"
        if reason:
            reader.hole("operation", reason)
        for q in r.query if r.does == "list" and r.collection else ():
            if no := _no_filter(q["name"], q["schema"], rows[r.collection or ""]):
                reader.hole("filter", no, q["name"])
            else:
                q["filter"] = {"field": q["name"]}
        operation = {
            "method": r.method, "path": r.path, "does": r.does, "collection": r.collection,
            "status": r.status, "refuses": r.refuses, "error": r.error, "params": r.params,
            "query": r.query, "body": None if r.body is None else told(r.body),
        }  # fmt: skip
        if r.does == "unknown" or r.does == "delete" and r.answer:
            operation["sample"] = reader.start("", r.answer) if r.answer else None
        operations.append(operation)

    collections = {}
    for path, fields in rows.items():
        reader.at, out = path, dict[str, Any]()
        for name, s in fields.items():
            schema = told(s)
            if not schema:
                reader.hole("contract", "the contract does not say its type", name)
            if name == ids[path]:
                out[name] = {"from": "id", "schema": schema}
                continue
            source = {"from": "body"} if (path, name) in given else _join(name, rows, path)
            known = "default" in s or nullable(s) or (path, name) not in needed
            if source is None and not known:
                reader.hole("field", "no request gives it and it has no default", name)
            source = source or {"from": "default"}
            start = unsent[path, name] if (path, name) in unsent else reader.start(name, s)
            out[name] = {**source, "default": start, "schema": schema}
        collections[path] = {"id": ids[path], "fields": out}
    return {
        "version": 1, "collections": collections, "operations": operations, "holes": reader.holes,
    }  # fmt: skip

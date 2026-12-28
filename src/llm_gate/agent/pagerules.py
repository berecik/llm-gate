# SPDX-License-Identifier: AGPL-3.0-or-later
"""The meaning of the filters that a contract tells only in words (``overdue=true``), written
once in ``rules.json`` in a tiny language, checked here and put into ``routes.json``.

::

    rule    = "all" | terms | "not (" terms ")"
    terms   = term { " and " term }
    term    = FIELD ("=" | "!=" | "<" | "<=" | ">" | ">=" | "contains") operand
    operand = "today" | "value" | "true" | "false" | "null" | number | "'" text "'"

Only Python reads the language: ``routes.json`` holds the terms, and the stand-in
(``kit/filters.mjs``) says what they mean. Each problem is one line for the model that wrote
the rules.
"""

from __future__ import annotations

import copy
import json
import re
from collections.abc import Iterator, Mapping
from typing import Any

from llm_gate.agent.pagekit import _ORDER
from llm_gate.agent.pageschema import as_dict, types_of

_TERM = re.compile(r"\s*([^\s=!<>'()]+)\s*(!=|<=|>=|=|<|>|contains\b)\s*('[^']*'|[^\s=!<>'()]+)\s*")
_NOT = re.compile(r"not\s*\((.*)\)", re.DOTALL)
_NUMBER = re.compile(r"-?\d+(\.\d+)?", re.ASCII)
_WORDS = {"true": True, "false": False, "null": None}
_KIND = {str: "string", bool: "boolean", int: "number", float: "number"}
_HOW = (
    "a term is FIELD OP OPERAND, terms are joined by and (there is no or), "
    "and an operand is today, value, true, false, null, a number or 'a text'"
)


def _parse(rule: Any) -> dict[str, Any] | None:
    """A rule as ``routes.json`` has it; None = it cannot be read."""
    if not isinstance(rule, str) or not rule.strip():
        return None
    text = rule.strip()
    if text == "all":
        return {"not": False, "terms": []}
    negated = _NOT.fullmatch(text)
    text = negated[1] if negated else text
    terms, at = [], 0
    while m := _TERM.match(text, at):
        field, op, said = m.groups()
        operand: dict[str, Any]
        if said in ("today", "value"):
            operand = {"is": said}
        elif said in _WORDS:
            operand = {"literal": _WORDS[said]}
        elif said.startswith("'"):
            operand = {"literal": said[1:-1]}
        elif _NUMBER.fullmatch(said):
            operand = {"literal": float(said) if "." in said else int(said)}
        else:
            return None
        terms.append([field, op, operand])
        if m.end() == len(text):
            return {"not": bool(negated), "terms": terms}
        if not (more := re.compile(r"and\s").match(text, m.end())):
            return None
        at = more.end()
    return None


def _term_problem(term: list[Any], path: str, fields: Mapping[str, Any]) -> str:
    """Why a term can never mean what its author wanted; "" = it can."""
    name, op, operand = term
    if name not in fields:
        return f'"{path}" has no field "{name}" ({", ".join(fields)})'
    schema = fields[name]["schema"]
    have = {"number" if t == "integer" else t for t in types_of(schema)}
    if op == "contains" and have and "string" not in have:
        return f'"{name}" is no text, so it cannot be used with contains'
    if operand.get("is") == "value" or operand.get("literal", "") is None:
        return ""
    literal = operand.get("literal", "")  # today is a text too
    if have and _KIND[type(literal)] not in have:
        return f'"{name}" is a {" or ".join(sorted(have))}, never a {_KIND[type(literal)]}'
    values = schema.get("enum")
    if values and "literal" in operand and op in ("=", "!=") and literal not in values:
        return f'"{name}" can never be {literal!r} ({", ".join(map(_key, values))})'
    return ""


def _key(value: Any) -> str:
    """A value as an address and a key of ``rules.json`` have it."""
    if isinstance(value, float) and value.is_integer():
        value = int(value)
    return value if isinstance(value, str) else json.dumps(value)


def _values(schema: Mapping[str, Any]) -> list[str]:
    """Every value a parameter can have; ``["*"]`` = they are free. A list is asked for by
    each of its values."""
    schema = schema.get("items", {}) if types_of(schema) == {"array"} else schema
    if "const" in schema:
        return [_key(schema["const"])]
    if "enum" in schema:
        return [_key(v) for v in schema["enum"] if v is not None]
    return ["true", "false"] if types_of(schema) == {"boolean"} else ["*"]


def _open(routes: Mapping[str, Any]) -> dict[str, dict[str, dict[str, Any]]]:
    """Operation → parameter → its entry in ``query``, for the filters without a meaning."""
    holes = {(h["at"], h["name"]) for h in routes["holes"] if h["kind"] == "filter"}
    out: dict[str, dict[str, dict[str, Any]]] = {}
    for o in routes["operations"]:
        at = f"{o['method']} {o['path']}"
        if found := {q["name"]: q for q in o["query"] if (at, q["name"]) in holes}:
            out[at] = found
    return out


def _problems(data: Any, routes: Mapping[str, Any]) -> Iterator[str]:
    said = data.get("rules") if isinstance(data, dict) else None
    if not isinstance(said, dict) or data.get("version") != 1:
        yield 'rules.json must be an object with "version": 1 and "rules"'
        return
    todo = _open(routes)
    homes = {f"{o['method']} {o['path']}": o["collection"] for o in routes["operations"]}
    for at, params in said.items():
        if at not in todo:
            names = ", ".join(todo) or "none has one"
            yield f'"{at}" is no operation with an open parameter ({names})'
        elif not isinstance(params, dict):
            yield f"{at}: must be an object, parameter → value → rule"
        else:
            for name in params:
                if name not in todo[at]:
                    yield f'{at}: "{name}" is no open parameter ({", ".join(todo[at])})'
    for at, params in todo.items():
        path = homes[at]
        fields = routes["collections"][path]["fields"]
        given = as_dict(said.get(at))
        for name, query in params.items():
            if name not in given:
                if not _ORDER.fullmatch(name):  # order and paging may stay open
                    yield f'{at}: "{name}" has no rule'
                continue
            rules, values = given[name], _values(query["schema"])
            if not isinstance(rules, dict):
                yield f'{at}: "{name}" must be an object, value → rule'
                continue
            if values == ["*"] and list(rules) != ["*"]:
                yield f'{at}: "{name}" can have any value, so it needs the one rule "*"'
                continue
            for value in values:
                if value not in rules:
                    yield f'{at}: "{name}" has no rule for "{value}"'
            for value, rule in rules.items():
                if value not in values:
                    yield f'{at}: "{name}" can never be "{value}" ({", ".join(values)})'
                    continue
                here = f"{at}, {name}={value}"
                if (parsed := _parse(rule)) is None:
                    yield f"{here}: cannot read {json.dumps(rule, ensure_ascii=False, default=str)}; {_HOW}"
                    continue
                for term in parsed["terms"]:
                    if why := _term_problem(term, path, fields):
                        yield f"{here}: {why}"


def rules_problems(data: Any, routes: Mapping[str, Any]) -> list[str]:
    """All that is wrong with the parsed ``rules.json``, one line each; ``[]`` = it can be
    used. ``routes`` is what ``routes_of`` gave."""
    return list(_problems(data, routes))


def with_rules(routes: Mapping[str, Any], data: Any) -> dict[str, Any]:
    """A copy of ``routes`` in which every filter that has a rule knows it and is no hole any
    more. Rules with problems are a ValueError."""
    if problems := rules_problems(data, routes):
        raise ValueError("\n".join(problems))
    out = copy.deepcopy(dict(routes))
    for at, params in _open(out).items():
        for name, rules in data["rules"].get(at, {}).items():
            params[name]["filter"] = {"rule": {value: _parse(r) for value, r in rules.items()}}
            out["holes"] = [
                h for h in out["holes"] if (h["kind"], h["at"], h["name"]) != ("filter", at, name)
            ]
    return out

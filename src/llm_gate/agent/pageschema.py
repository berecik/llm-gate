# SPDX-License-Identifier: AGPL-3.0-or-later
"""The schemas of a contract that a model wrote, made plain for ``routes.json``: references
resolved, only known keywords, each of its right type. What could not be read is told."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Mapping
from typing import Any

from llm_gate.agent.fixedtests import _DEPTH, _Contract

_TYPES = ("string", "integer", "number", "boolean", "array", "object")
_OF_VALUE = {str: "string", bool: "boolean", int: "integer", float: "number"}
_TEXTS = ("format", "pattern")
_SIZES = ("minLength", "maxLength", "minItems", "maxItems", "minProperties")
_LIMITS = ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum")
#: The keywords of a schema in ``routes.json``, in this order.
_KEPT = ("type", "enum", "const", *_TEXTS, *_SIZES, *_LIMITS) + (
    "required", "properties", "items", "anyOf", "additionalProperties",
)  # fmt: skip
IS_ID = re.compile(r"id|(\w+?)(?:_id|Id)")


def as_dict(x: Any) -> dict[str, Any]:
    return {str(k): v for k, v in x.items()} if isinstance(x, dict) else {}


def as_list(x: Any) -> list[Any]:
    return x if isinstance(x, list) else []


def types_of(s: Mapping[str, Any]) -> set[str]:
    return set(s.get("type", ())) - {"null"}


def nullable(s: Mapping[str, Any]) -> bool:
    options = s.get("anyOf", ())
    return "null" in s.get("type", ()) or None in s.get("enum", ()) or any(map(nullable, options))


def fields_of(s: Mapping[str, Any] | None) -> dict[str, Any]:
    return as_dict((s or {}).get("properties"))


def told(s: Mapping[str, Any]) -> dict[str, Any]:
    """A clean schema as ``routes.json`` has it: without examples and defaults."""
    out = {k: s[k] for k in _KEPT if k in s}
    if "properties" in s:
        out["properties"] = {k: told(v) for k, v in s["properties"].items()}
    if "items" in s:
        out["items"] = told(s["items"])
    if "anyOf" in s:
        out["anyOf"] = [told(c) for c in s["anyOf"]]
    return out


def _keywords(s: Mapping[str, Any]) -> dict[str, Any]:
    """The keywords of ``s`` that hold no schema, as far as they are of the right type."""
    out: dict[str, Any] = {k: s[k] for k in _TEXTS if isinstance(s.get(k), str)}
    out |= {k: s[k] for k in _SIZES if type(s.get(k)) is int and s[k] >= 0}
    for k in _LIMITS:
        if type(s.get(k)) is int or type(s.get(k)) is float and math.isfinite(s[k]):
            out[k] = s[k]
    for limit, name in (("minimum", "exclusiveMinimum"), ("maximum", "exclusiveMaximum")):
        if s.get(name) is True and limit in out:  # as OpenAPI 3.0 writes it
            out[name] = out.pop(limit)
    for k in ("const", "example", "default", "enum", "examples"):
        try:  # YAML reads dates, and what JSON cannot say
            value = json.loads(json.dumps(s.get(k), default=str, allow_nan=False))
        except (TypeError, ValueError, RecursionError):
            continue
        if value is not None and (k not in ("enum", "examples") or value and as_list(value)):
            out[k] = value
    if s.get("additionalProperties") is False:
        out["additionalProperties"] = False
    return out


class Schemas(_Contract):
    """The schemas of a contract; it writes down in ``holes`` what it could not read."""

    def __init__(self, data: Mapping[str, Any]) -> None:
        super().__init__(data)
        self.holes: list[dict[str, str]] = []
        self.at = ""  # what is read now

    def hole(self, kind: str, why: str, name: str = "") -> None:
        found = {"kind": kind, "at": self.at, "name": name, "why": why}
        if found not in self.holes:
            self.holes.append(found)

    def follow(self, x: Any) -> dict[str, Any]:
        """``seen``, with a word about a reference that leads nowhere."""
        s = self.seen(x)
        if isinstance(x, dict) and "$ref" in x and (not s or "$ref" in s):
            self.hole("contract", f"the reference {str(x['$ref'])[:200]!r} leads nowhere")
        return s

    def clean(self, x: Any, hide: str = "", depth: int = 0) -> dict[str, Any]:
        """A schema with everything resolved and only known keywords, each of its right type.
        ``hide``: fields with this mark (``readOnly``, ``writeOnly``) are left out."""
        if depth >= _DEPTH:
            return {}
        for part in as_list(self.follow(x).get("allOf")):
            self.follow(part)
        s = self.schema(x)
        out = _keywords(s)
        said = s["type"] if isinstance(s.get("type"), list) else [s.get("type")]
        types = [t for t in _TYPES if t in said]
        for t in said:
            if t not in (None, "null", *_TYPES):
                self.hole("contract", f"{str(t)[:200]!r} is no type of a schema")
        if isinstance(s.get("properties"), dict):
            out["properties"] = {
                k: self.clean(v, hide, depth + 1)
                for k, v in as_dict(s["properties"]).items()
                if self.schema(v).get(hide) is not True
            }
            names = [n for n in as_list(s.get("required")) if isinstance(n, str)]
            if names := [n for n in dict.fromkeys(names) if n in out["properties"]]:
                out["required"] = names
        if isinstance(s.get("items"), dict):
            out["items"] = self.clean(s["items"], hide, depth + 1)
        options = [
            self.clean(c, hide, depth + 1) for c in as_list(s.get("anyOf") or s.get("oneOf"))
        ]
        real = [c for c in options if c.get("type") != ["null"]]
        null = "null" in said or s.get("nullable") is True or len(real) < len(options)
        if len(real) == 1:
            out = {**real[0], **out}
            types = types or [t for t in _TYPES if t in types_of(real[0])]
            null = null or nullable(real[0])
        elif real:
            out["anyOf"] = real + ([{"type": ["null"]}] if null else [])
        if null and "const" in out:
            out["enum"] = [out.pop("const")]
        values = out.get("enum") or ([out["const"]] if "const" in out else [])
        null = null or None in values
        if not types and "anyOf" not in out:  # a model often leaves the type out
            found = {_OF_VALUE.get(type(v), "") for v in values if v is not None}
            types = [t for t in _TYPES if t in found] if "" not in found else []
            types = types or ["object"] * ("properties" in out) or ["array"] * ("items" in out)
        if null and (types or "null" in said or (options and not real)):
            types = [*types, "null"]
        if null and values and None not in values:
            out["enum"] = [*values, None]
        out.pop("type", None)
        return {"type": types, **out} if types else out

    def start(self, name: str, s: Mapping[str, Any]) -> Any:
        """What a value is when nobody gives it. ``s`` is a clean schema."""
        if "default" in s:
            return s["default"]
        if nullable(s):
            return None
        if s.get("anyOf"):
            return self.start(name, s["anyOf"][0])
        kind = next(iter(s.get("type", ())), "")
        if "enum" in s or "const" in s or kind in ("", "string"):
            return self.sample(s)
        if kind == "object":
            return {k: self.start(k, v) for k, v in fields_of(s).items()}
        if kind == "array":
            return [self.start("", s.get("items", {}))] if s.get("minItems") else []
        if kind == "boolean":
            return False
        least = s.get("minimum", s.get("exclusiveMinimum", -1) + 1)
        # The first id is 1, a counter begins at 0.
        return min(max(1 if IS_ID.fullmatch(name) else 0, least), s.get("maximum", math.inf))

    def content(self, x: Mapping[str, Any], hide: str) -> dict[str, Any] | None:
        """The schema of the JSON in a body or an answer; ``None`` = there is no JSON."""
        found = as_dict(x.get("content"))
        kind = next((k for k in found if "json" in k.lower()), None)
        return None if kind is None else self.clean(as_dict(found[kind]).get("schema"), hide)

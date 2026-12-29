# SPDX-License-Identifier: AGPL-3.0-or-later
"""Acceptance tests of a new project that belong to no feature and that no model writes
(docs/NEW-PROJECT.md §4, *Tests that llm-gate writes*).

*Requests*: a service over HTTP in Python or Node.js gets parallel reads and writes, and
requests that are wrong. Which ones is read from its contract, or from the acceptance lines
where it has none. *Together*: the real service is started with the real page.

The tests are the same for every project; what differs is in a JSON file beside them. Where
nothing true can be asked, there is no test and a line says why.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field, replace
from itertools import zip_longest
from pathlib import Path
from typing import Any
from urllib.parse import quote, urlencode, urlsplit

import yaml

from llm_gate.agent import plainfile
from llm_gate.agent.judgekit import Kit, slug
from llm_gate.agent.spec import ProjectSpec, Service

#: Names that no feature can have: the id of a feature begins with a letter.
REQUESTS, TOGETHER = "_kit_requests", "_kit_together"

_METHODS = ("get", "post", "put", "patch", "delete")
_UNKNOWN = {"integer": 987654321, "number": 987654321}
_UNKNOWN_UUID = "00000000-0000-4000-8000-000000000000"
_NO_VALUE = "llm-gate-no-value"
_BROKEN = '{"llm-gate": '
_ENDS_IT = re.compile(r"shutdown|exit|quit|kill|restart", re.IGNORECASE)
_NO_END = re.compile(r"events?|streams?|sse|ws", re.IGNORECASE)  # perhaps: read by its name
_BURST = 40
_DEPTH = 6
#: Values that a type allows and a store may not: a whole number above 64 bits, half a character.
_BIG, _HALF = 2**70, "\ud800"
_HARSH_EACH, _HARSH_ALL = 6, 40  # requests with one of them: for an operation, for a service


@dataclass(frozen=True)
class FixedTest:
    id: str  # of its task
    service: str
    file: str
    title: str
    told: str  # to the builders: what it asks for
    files: Mapping[str, str]


@dataclass
class Operation:
    """One request that a service answers, as far as its description says it."""

    method: str
    path: str  # with {names}
    ids: dict[str, Any] = field(default_factory=dict)  # name in the path → a value nobody has
    query: dict[str, Any] = field(default_factory=dict)  # what must be there
    wrong_query: list[str] = field(default_factory=list)  # names whose value has a form
    body: Any = None
    takes_json: bool = False
    never_null: list[str] = field(default_factory=list)
    references: dict[str, tuple[Any, bool]] = field(default_factory=dict)  # value, collection known
    statuses: set[str] = field(default_factory=set)
    json: bool = False  # its good answer is said to be JSON
    whole_ids: list[str] = field(default_factory=list)  # names whose value is a whole number
    whole_query: list[str] = field(default_factory=list)
    whole_fields: list[str] = field(default_factory=list)  # of the body, not of what is in it
    text_fields: list[str] = field(default_factory=list)

    def url(self, **query: Any) -> str:
        path = re.sub(r"\{([^}]*)\}", lambda m: quote(str(self.ids.get(m[1], 1)), ""), self.path)
        asked = {**self.query, **query}
        return path + (f"?{urlencode(asked)}" if asked else "")

    @property
    def refuses(self) -> bool:
        return any(s.startswith("4") for s in self.statuses)


# -- what a contract says --------------------------------------------------------------------


# Texts of the usual shapes, for a field whose ``pattern`` the plain sample does not fit.
_SHAPES = (
    "#336699", "336699", "abc", "ABC", "a", "A", "1", "12345", "ab12", "A1", "abc-def",
    "abc_def", "Abc Def", "2030-01", "12:30", "en", "EUR", "00-001", "+48123456789",
    "a@example.org", "example.org", "/a", "1.0.0",
)  # fmt: skip


def _fitting(s: Mapping[str, Any], text: str) -> str:
    """``text``, or a text of a usual shape when the field's pattern refuses it. A pattern
    that none of them fits keeps ``text``: the service then says what it thinks of it."""
    pattern = s.get("pattern")
    if not isinstance(pattern, str) or not 0 < len(pattern) <= 200:
        return text
    least, most = s.get("minLength"), s.get("maxLength")
    try:
        for t in (text, *_SHAPES):
            if isinstance(least, int) and len(t) < least or isinstance(most, int) and len(t) > most:
                continue
            if re.search(pattern, t):
                return t
    except (re.error, RecursionError):
        pass
    return text


class _Contract:
    """An OpenAPI document that a model wrote: anything may be missing or of another type."""

    def __init__(self, data: Mapping[str, Any]) -> None:
        self.data = data
        paths = data.get("paths")
        self.paths = {str(k): v for k, v in paths.items()} if isinstance(paths, dict) else {}
        parts = {p for x in self.paths for p in x.lower().split("/") if p and "{" not in p}
        self.collections = {_bare(p) for p in parts}

    def seen(self, x: Any) -> dict[str, Any]:
        """``x``, or what its ``$ref`` in this document leads to."""
        for _ in range(_DEPTH):
            ref = x.get("$ref") if isinstance(x, dict) else None
            if not isinstance(ref, str):
                break
            if not ref.startswith("#/"):
                return {}
            x = self.data
            for part in ref[2:].split("/"):
                x = x.get(part.replace("~1", "/").replace("~0", "~")) if isinstance(x, dict) else {}
        return x if isinstance(x, dict) else {}

    def schema(self, x: Any, depth: int = 0) -> dict[str, Any]:
        """A schema with its ``allOf`` put together."""
        s = self.seen(x)
        if depth >= _DEPTH or not isinstance(s.get("allOf"), list):
            return s
        parts = [self.schema(p, depth + 1) for p in s["allOf"]]
        out = {k: v for p in (*parts, s) for k, v in p.items() if k != "allOf"}
        for key, kind in (("properties", dict), ("required", list)):
            found = [p[key] for p in (*parts, s) if isinstance(p.get(key), kind)]
            if key == "properties":
                out[key] = {k: v for p in found for k, v in p.items()}
            else:
                out[key] = [x for p in found for x in p]
        return out

    def choices(self, s: Mapping[str, Any]) -> list[dict[str, Any]]:
        found = s.get("anyOf") or s.get("oneOf")
        return [self.schema(x) for x in found] if isinstance(found, list) else []

    def kinds(self, s: Mapping[str, Any], depth: int = 0) -> set[str]:
        """The JSON types a value may have; none = the schema does not say."""
        said, enum = s.get("type"), s.get("enum")
        out = {x for x in (said if isinstance(said, list) else [said]) if isinstance(x, str) and x}
        if isinstance(said, list) and None in said:  # `[string, null]` without quotes in YAML
            out.add("null")
        for c in self.choices(s) if depth < _DEPTH else ():  # a choice can lead back to itself
            out |= self.kinds(c, depth + 1) or {"null"}  # one that says nothing takes anything
        if s.get("nullable") is True or isinstance(enum, list) and None in enum:
            out.add("null")
        return out

    def sample(self, x: Any, depth: int = 0) -> Any:
        """A value that fits the schema, as far as that can be told."""
        s = self.schema(x)
        for key in ("example", "default", "const"):
            if s.get(key) is not None:
                return s[key]
        for key in ("examples", "enum"):
            if isinstance(s.get(key), list) and s[key]:
                return s[key][0]
        for c in self.choices(s):
            if self.kinds(c) != {"null"}:
                return self.sample(c, depth + 1) if depth < _DEPTH else None
        kind = next(iter(sorted(self.kinds(s) - {"null"})), "")
        if kind == "object" and depth < _DEPTH:
            fields = self.fields(s)
            return {k: self.sample(fields[k], depth + 1) for k in self.required(s)}
        if kind == "array" and depth < _DEPTH:
            return [self.sample(s.get("items"), depth + 1)] if s.get("minItems") else []
        if kind in ("integer", "number"):
            low = s.get("minimum")
            return low if isinstance(low, (int, float)) and low > 1 else 1
        if kind == "boolean":
            return False
        forms = {
            "date": "2030-01-02",
            "date-time": "2030-01-02T03:04:05Z",
            "time": "03:04:05",
            "email": "ada@example.org",
            "uuid": _UNKNOWN_UUID,
            "uri": "https://example.org/",
        }
        least = s.get("minLength")
        text = "text" * (1 + (least // 4 if isinstance(least, int) and least < 1000 else 0))
        most = s.get("maxLength")
        text = text[:most] if isinstance(most, int) and most > 0 else text
        return _fitting(s, forms.get(str(s.get("format")), text))

    def fields(self, s: Mapping[str, Any]) -> dict[str, Any]:
        found = s.get("properties")
        return {str(k): v for k, v in found.items()} if isinstance(found, dict) else {}

    def required(self, s: Mapping[str, Any]) -> list[str]:
        """The fields that a request must have; one that only answers have is none."""
        found, fields = s.get("required"), self.fields(s)
        names = [str(n) for n in found] if isinstance(found, list) else []
        return [n for n in dict.fromkeys(names) if n in fields and not self._answered(fields[n])]

    def _answered(self, x: Any) -> bool:
        return self.schema(x).get("readOnly") is True

    def has_form(self, x: Any) -> bool:
        """Can a text be told not to be such a value?"""
        s = self.schema(x)
        kinds = self.kinds(s) - {"null"}
        if not kinds and not s.get("enum"):
            return False
        formed = bool(s.get("enum")) or s.get("format") in ("date", "date-time", "uuid")
        return kinds <= {"integer", "number", "boolean"} if kinds != {"string"} else formed

    def unknown(self, x: Any) -> Any:
        """The id of something that is not there; ``None`` = this is no id."""
        s = self.schema(x)
        kinds = self.kinds(s) - {"null"}
        for kind, value in _UNKNOWN.items():
            if kind in kinds:
                return value
        return (_UNKNOWN_UUID if s.get("format") == "uuid" else _NO_VALUE) if kinds else None

    def operations(self) -> Iterator[Operation]:
        servers = self.data.get("servers")
        first = servers[0] if isinstance(servers, list) and servers else None
        at = str(first.get("url") or "") if isinstance(first, dict) else ""
        prefix = urlsplit(at).path.rstrip("/") if "{" not in at else ""
        for path, raw in self.paths.items():
            item = self.seen(raw)
            for method in _METHODS:
                if isinstance(item.get(method), dict) and path.startswith("/"):
                    op = self.operation(method.upper(), prefix + path, item, item[method])
                    if op is not None:
                        yield op

    def operation(
        self, method: str, path: str, item: Mapping[str, Any], said: Mapping[str, Any]
    ) -> Operation | None:
        op = Operation(method, path)
        for owner in (item, said):
            listed = owner.get("parameters")
            for p in map(self.seen, listed if isinstance(listed, list) else []):
                name, schema = str(p.get("name") or ""), p.get("schema")
                whole = "integer" in self.kinds(self.schema(schema))
                if p.get("in") == "path":
                    op.ids[name] = self.unknown(schema) or 1
                    if whole and f"{{{name}}}" in path and name not in op.whole_ids:
                        op.whole_ids.append(name)
                elif p.get("in") == "query" and name:
                    if p.get("required") is True:
                        op.query[name] = self.sample(schema)
                    if self.has_form(schema):
                        op.wrong_query.append(name)
                    if whole and name not in op.whole_query:
                        op.whole_query.append(name)
        answers = said.get("responses")
        for status, answer in answers.items() if isinstance(answers, dict) else ():
            op.statuses.add(str(status))
            content = self.seen(answer).get("content")
            kinds = [str(k) for k in content] if isinstance(content, dict) else []
            if any("event-stream" in k for k in kinds):
                return None
            op.json |= str(status).startswith("2") and any("json" in k for k in kinds)
        request = self.seen(said.get("requestBody"))
        content = request.get("content")
        content = content if isinstance(content, dict) else {}
        kind = next((k for k in content if "json" in str(k)), None)
        if kind is None or method not in ("POST", "PUT", "PATCH"):
            return op
        media = content[kind] if isinstance(content[kind], dict) else {}
        schema = self.schema(media.get("schema"))
        needed = request.get("required") is True or bool(self.required(schema))
        op.takes_json = len(content) == 1 and needed
        op.body = media.get("example", self.sample(schema))
        if isinstance(op.body, dict):
            fields = self.fields(schema)
            for name in self.required(schema):
                values = self.kinds(self.schema(fields[name]))
                if values and "null" not in values and op.takes_json:
                    op.never_null.append(name)
            for name, x in fields.items():
                kinds_of_it = set() if self._answered(x) else self.kinds(self.schema(x))
                if "integer" in kinds_of_it:
                    op.whole_fields.append(name)
                if "string" in kinds_of_it:
                    op.text_fields.append(name)
                m = re.fullmatch(r"(\w+?)(?:_id|Id)", name)
                value = self.unknown(x) if m and not self._answered(x) else None
                if m and value is not None:
                    op.references[name] = (value, _bare(m[1]) in self.collections)
        return op


def _bare(word: str) -> str:
    """``categories``, ``Category`` → ``category``; good enough to find one by the other."""
    word = re.sub(r"[-_]", "", word.lower())
    for end, new in (("ies", "y"), ("sses", "ss"), ("xes", "x"), ("ches", "ch"), ("s", "")):
        if word.endswith(end) and not word.endswith("ss"):
            return word[: -len(end)] + new
    return word


class _Loader(yaml.SafeLoader):
    """A date without quotes stays the text that it is in JSON, where all of this is sent."""


_Loader.yaml_implicit_resolvers = {
    first: [(tag, rx) for tag, rx in rows if tag != "tag:yaml.org,2002:timestamp"]
    for first, rows in yaml.SafeLoader.yaml_implicit_resolvers.items()
}


def _read(root: Path, name: str | Path) -> dict[str, Any]:
    try:
        text = plainfile.read_text(root, name)
        data = json.loads(text) if Path(name).suffix == ".json" else yaml.load(text, _Loader)
    except (OSError, ValueError, yaml.YAMLError, RecursionError):
        return {}
    return data if isinstance(data, dict) else {}


_LINE = re.compile(r"\b(GET|POST|PUT|PATCH|DELETE)\s+(/[^\s,;`'\"]*)")
_ANSWERED = re.compile(r"\b(?:answers?|returns?|responds?|gives?|status)\b", re.IGNORECASE)


def from_lines(lines: Iterable[str]) -> list[Operation]:
    """The requests that acceptance lines name, with the JSON that stands behind them."""
    out: dict[tuple[str, str], Operation] = {}
    for line in lines:
        found = list(_LINE.finditer(line))
        for n, m in enumerate(found):
            rest = line[m.end() : found[n + 1].start() if n + 1 < len(found) else len(line)]
            path, _, asked = m[2].rstrip(".:)").partition("?")
            path = re.sub(r"/\d+(?=/|$)", "/{id}", path)
            names = re.findall(r"\{([^}]*)\}", path)
            op = out.setdefault(
                (m[1], path), Operation(m[1], path, dict.fromkeys(names, 987654321))
            )
            op.query = op.query or dict(x.split("=", 1) for x in asked.split("&") if "=" in x)
            before, brace, more = rest.partition("{")
            if brace and m[1] in ("POST", "PUT", "PATCH") and not _ANSWERED.search(before):
                try:
                    op.body = json.JSONDecoder().raw_decode(brace + more)[0]
                    op.takes_json = True
                except ValueError:
                    pass
    return list(out.values())


def operations(
    root: Path, spec: ProjectSpec, s: Service, lines: Iterable[str]
) -> tuple[list[Operation], str]:
    """The requests that ``s`` answers, and where that is written."""
    for c in spec.contracts:
        if c.provider == s.id and (ops := list(_Contract(_read(root, c.path)).operations())):
            return ops, c.path
    return from_lines(lines), "the acceptance lines of the specification"


# -- the requests ------------------------------------------------------------------------------


def request_groups(ops: list[Operation], may: Iterable[int] = ()) -> list[dict[str, Any]]:
    """What is sent, in groups with a test each. ``want``: ``4xx``, or only no 5xx where the
    description does not say that such a request is refused. ``may``: statuses of a service
    that cannot reach another one."""
    ops = [o for o in ops if not any(_ENDS_IT.fullmatch(p) for p in re.split(r"[/_-]", o.path))]

    def row(op: Operation, what: str, want: str, **more: Any) -> dict[str, Any]:
        named = {int(s) for s in op.statuses if re.fullmatch(r"5\d\d", s)}
        said = f"{op.method} {op.path}" + (f" with {what}" if what else "")
        return {
            "what": said,
            "method": op.method,
            "path": op.url(),
            "want": want,
            "may": sorted({*named, *may} - {500}),
            **more,
        }

    many = [
        row(o, "", "no 5xx", body=o.body)
        for o in ops
        if o.method == "GET" or (o.method == "POST" and "{" not in o.path)
    ]
    wrong = [row(o, "JSON that is cut off", "4xx", raw=_BROKEN) for o in ops if o.takes_json]
    null = [
        row(o, f"{n}: null", "4xx", body={**o.body, n: None}) for o in ops for n in o.never_null
    ]
    unknown = [
        row(o, f"{n}: {v}, which is not there", "4xx" if known and o.refuses else "no 5xx",
            body={**o.body, n: v})
        for o in ops
        for n, (v, known) in o.references.items()
    ]  # fmt: skip
    unknown += [
        row(o, "an id that is not there", "4xx" if "404" in o.statuses else "no 5xx", body=o.body)
        for o in ops
        if "{" in o.path
    ]
    query = [
        row(o, f"{n}={_NO_VALUE}", "4xx", path=o.url(**{n: _NO_VALUE}), body=o.body)
        for o in ops
        for n in o.wrong_query
    ]

    def harsh(op: Operation, names: list[str], value: Any) -> list[dict[str, Any]]:
        # ``raw``: ASCII with escapes, which the test sends as it is. In Node.js a number above
        # 64 bits would lose digits, and half a character can be in no file. The first of a
        # kind is asked for by its id, as what is not there may be refused before the body is read.
        at = replace(op, ids={**op.ids, **dict.fromkeys(op.whole_ids, 1)}).url()
        return [
            row(op, f"{n}: {json.dumps(value)}", "no 5xx", path=at,
                raw=json.dumps({**op.body, n: value}))
            for n in names
        ]  # fmt: skip

    def capped(found: Iterable[list[dict[str, Any]]]) -> list[dict[str, Any]]:
        # One of each operation in turn, so that the last operations are not left out.
        turns = zip_longest(*(rows[:_HARSH_EACH] for rows in found))
        out = [r for turn in turns for r in turn if r][:_HARSH_ALL]
        if not any(r["method"] in ("PUT", "PATCH") for r in out):
            return out
        return [
            *(row(o, "", "no 5xx", body=o.body) for o in ops
              if o.method == "POST" and "{" not in o.path and o.body is not None),
            *out,
        ]  # fmt: skip

    big = capped(
        [
            *(row(o, f"{n}: {_BIG} in the path", "no 5xx", body=o.body,
                  path=replace(o, ids={**o.ids, n: _BIG}).url()) for n in o.whole_ids),
            *(row(o, f"{n}={_BIG}", "no 5xx", body=o.body, path=o.url(**{n: _BIG}))
              for n in o.whole_query),
            *harsh(o, o.whole_fields, _BIG),
        ]
        for o in ops
    )  # fmt: skip
    half = capped(harsh(o, o.text_fields, _HALF) for o in ops)
    if many:  # each more than once at the same time
        many = (many * _BURST)[: max(_BURST, 2 * len(many))]
    groups = (
        ("reads and writes at the same time", many, 8),
        ("a body that is no JSON", wrong, 1),
        ("null in a field that must have a value", null, 1),
        ("the id of something that is not there", unknown, 1),
        ("a query value of the wrong kind", query, 1),
        ("a whole number above 64 bits", big, 1),
        ("a text with half a character", half, 1),
    )
    return [{"name": n, "parallel": p, "rows": rows} for n, rows, p in groups if rows]


_PY_REQUESTS = """\
# Written by llm-gate, for no single feature: what this service must stand. The requests are in
# _kit_requests.json; an answer with a status that is not wanted is a fault of the service.
import concurrent.futures
import http.client
import json
import pathlib
import urllib.error
import urllib.request

import pytest

HERE = pathlib.Path(__file__).parent
GROUPS = json.loads((HERE / "_kit_requests.json").read_text(encoding="utf-8"))


def send(url, row):
    data = row.get("raw")
    if data is None and row.get("body") is not None:
        data = json.dumps(row["body"])
    headers = {} if data is None else {"Content-Type": "application/json"}
    data = None if data is None else data.encode()
    request = urllib.request.Request(url + row["path"], data, headers, method=row["method"])
    try:
        with urllib.request.urlopen(request, timeout=30) as answer:
            return answer.status
    except urllib.error.HTTPError as e:
        with e:
            return e.code
    except (OSError, http.client.HTTPException) as e:
        return f"no answer ({e})"


def good(row, status):
    if not isinstance(status, int):
        return False
    if status >= 500:
        return status in row["may"]
    return row["want"] != "4xx" or status >= 400


@pytest.mark.parametrize("group", GROUPS, ids=[g["name"].replace(" ", "_") for g in GROUPS])
def test__kit_requests(service, group):
    service.start()
    rows = group["rows"]
    with concurrent.futures.ThreadPoolExecutor(group["parallel"]) as pool:
        got = list(pool.map(lambda row: send(service.url, row), rows))
    bad = [
        f"{row['what']}: {status}, wanted is {row['want']}"
        for row, status in zip(rows, got)
        if not good(row, status)
    ]
    said = service.said.read_text(encoding="utf-8", errors="replace")[-1500:]
    assert not bad, "\\n".join([group["name"], *dict.fromkeys(bad), "The service wrote:", said])
"""
_JS_REQUESTS = """\
// Written by llm-gate, for no single feature: what this service must stand. The requests are in
// _kit_requests.json; an answer with a status that is not wanted is a fault of the service.
@TEST@
import { readFileSync } from "node:fs";
import { withService } from "./service.mjs";

const groups = JSON.parse(readFileSync(new URL("./_kit_requests.json", import.meta.url), "utf8"));

const send = async (url, row) => {
  const data = row.raw ?? (row.body == null ? undefined : JSON.stringify(row.body));
  try {
    const answer = await fetch(url + row.path, {
      method: row.method,
      headers: data === undefined ? {} : { "Content-Type": "application/json" },
      body: row.method === "GET" ? undefined : data,
      signal: AbortSignal.timeout(20000),
    });
    await answer.body?.cancel();
    return answer.status;
  } catch (e) {
    return `no answer (${e.cause ?? e})`;
  }
};
const good = (row, status) => {
  if (typeof status !== "number") return false;
  if (status >= 500) return row.may.includes(status);
  return row.want !== "4xx" || status >= 400;
};

for (const group of groups) {
  test(`_kit_requests: ${group.name}`, () =>
    withService(async (service) => {
      await service.start();
      const bad = [];
      const left = [...group.rows];
      const work = async () => {
        for (let row = left.shift(); row; row = left.shift()) {
          const status = await send(service.url, row);
          if (!good(row, status)) bad.push(`${row.what}: ${status}, wanted is ${row.want}`);
        }
      };
      await Promise.all(Array.from({ length: group.parallel }, work));
      if (bad.length) throw new Error([group.name, ...new Set(bad)].join("\\n"));
    }));
}
"""

# -- the page and the service -------------------------------------------------------------------

_ONE_PORT = re.compile(
    r"\b(?:one|a single|single|(?:the )?same) (?:port|origin|address)\b", re.IGNORECASE
)
_TWO_PORTS = re.compile(r"\b(?:two|separate|different|own) (?:ports?|origins?)\b", re.IGNORECASE)
_SERVES = r"\bserves? (?:the |a )?(?:built |static |compiled |finished )*(?:page|frontend|front end|ui|web app)\b"
#: The page asked for at the root of an address.
_PAGE_AT = re.compile(
    r"\bGET\s+[`'\"]?(?:https?://(?:localhost|127\.0\.0\.1)(?::(?P<port>\d+))?)?/(?![\w-])"
    r"(?![^.\n]*\bnot\b)[^.\n]*\b(?:page|html|front ?-?end|web app)\b",
    re.IGNORECASE,
)
_PORTS = re.compile(r"(?:localhost|127\.0\.0\.1):(\d+)")
#: Where the page's own server listens, unless it is told otherwise.
_PAGE_PORTS = frozenset({"3000", "4173", "5173"})


def _page_at_service(text: str) -> bool:
    """Is the page to be had from the service? Yes for ``GET /`` alone, and for an address
    when it is the only one that the specification names."""
    for m in _PAGE_AT.finditer(text):
        if m["port"] is None:
            return True
        if set(_PORTS.findall(text)) == {m["port"]} and m["port"] not in _PAGE_PORTS:
            return True
    return False


def ports_said(spec: ProjectSpec, s: Service, text: str) -> str:
    """``one``: the service gives the page out too; ``two``; ``any``: it is not said."""
    by_it = re.compile(rf"(?<![\w-]){re.escape(s.id)}(?![\w-])[^.\n]*{_SERVES}", re.IGNORECASE)
    one = _ONE_PORT.search(text) or by_it.search(text) or re.search(_SERVES, s.role, re.IGNORECASE)
    is_one, two = bool(one) or _page_at_service(text), bool(_TWO_PORTS.search(text))
    return "any" if is_one == two else "one" if is_one else "two"


def page_key(text: str, service: str) -> str:
    """The setting that tells the page's own server where the service is."""
    names = re.findall(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*_URL\b", text)
    own = slug(service).upper()
    fits = (n for n in names if re.search(rf"(?:^|_)(?:API|BACKEND|SERVER|{re.escape(own)})_", n))
    return next(fits, f"{own}_URL")


_PY_TOGETHER = '''\
# Written by llm-gate, for no single feature: the real page and the real service fit together.
# What is asked for is in _kit_together.json.
import contextlib
import http.client
import importlib.util
import json
import os
import pathlib
import re
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from urllib.parse import urljoin

import pytest

# It builds the page, which may take longer than the limit for other tests.
LIMITS = importlib.util.find_spec("pytest_timeout") is not None
pytestmark = [pytest.mark.timeout(110)] if LIMITS else []
SAID = json.loads(pathlib.Path(__file__).with_name("_kit_together.json").read_text("utf-8"))
PAGE = pathlib.Path(SAID["page"])


def get(url, **headers):
    """(status, kind, text, headers); the status is 0 when nothing answers."""
    try:
        try:
            answer = urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=20)
        except urllib.error.HTTPError as e:
            answer = e
        with answer:
            text = answer.read().decode("utf-8", "replace")
            return answer.status, answer.headers.get("Content-Type") or "", text, answer.headers
    except (OSError, http.client.HTTPException) as e:
        return 0, "", str(e), {}


def one_port(service):
    """What is wrong when the service is to give the page out too."""
    command = ["npm", "run", "--silent", "build"]
    built = subprocess.run(command, cwd=PAGE, capture_output=True, text=True, timeout=100)
    if built.returncode:
        return [f"`npm run build` fails in {PAGE}/: {(built.stdout + built.stderr)[-1500:]}"]
    # As the owner starts it, after the build: it may look for the page once, when it starts.
    service.stop()
    service.start()
    url = service.url
    status, kind, text, _ = get(url + "/")
    if status != 200 or "html" not in kind:
        return [f"GET / of the service gives {status} {kind!r}, not the page that was built"]
    out = []
    for tag in re.findall(r"<(?:script|link)\\b[^>]*>", text):
        name = re.search(r"\\b(?:src|href)=[\\"']?([^\\"'\\s>]+)", tag)
        if not name or re.match(r"(?:https?:)?//|data:", name[1]):
            continue
        if tag.startswith("<link") and "stylesheet" not in tag:
            continue
        status, kind, _, _ = get(urljoin(url + "/", name[1]))
        if status != 200 or "html" in kind:
            out.append(f"the page needs {name[1]}, and the service gives {status} {kind!r}")
    for route in SAID["routes"]:
        status, kind, _, _ = get(url + route["path"])
        if not 0 < status < 500 or "html" in kind or (route["json"] and "json" not in kind):
            out.append(f"GET {route['path']} gives {status} {kind!r} beside the page, not JSON")
    return out


@contextlib.contextmanager
def dev_server(url):
    vite = str((PAGE / "node_modules/.bin/vite").absolute())
    env = {**os.environ, SAID["key"]: url}
    quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    for left in (2, 1, 0):  # another program can take the port before the server does
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        command = [vite, "--host", "127.0.0.1", "--port", str(port), "--strictPort"]
        p = subprocess.Popen(command, cwd=PAGE, env=env, start_new_session=True, **quiet)
        try:
            until, up = time.monotonic() + 40, False
            while not up and time.monotonic() < until and p.poll() is None:
                with socket.socket() as s:
                    up = s.connect_ex(("127.0.0.1", port)) == 0
                time.sleep(0.3 if up else 0.1)
            # Another program answered when the server has ended by now.
            if p.poll() is None or not left:
                yield f"http://127.0.0.1:{port}"
                return
        finally:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(p.pid, signal.SIGKILL)
            p.wait()


def two_ports(service):
    """What is wrong when the page has a server of its own."""
    url = service.url
    config = "".join(p.read_text("utf-8", "replace") for p in sorted(PAGE.glob("vite.config.*")))
    port = (re.findall(r"\\bport\\s*:\\s*(\\d+)", config) or ["5173"])[0]
    out = []
    with dev_server(url) as page:
        status, kind, text, _ = get(page + "/")
        if status != 200 or "html" not in kind:
            return [f"the page's own server (vite) gives {status} {kind!r} for /: {text[:300]}"]
        for path in (r["path"] for r in SAID["routes"]):
            want, _, _, _ = get(url + path)
            for before in ("", "/api", "/" + SAID["service"]):
                status, kind, _, _ = get(page + before + path)
                if want and status == want and "html" not in kind:
                    break
            else:
                for host in ("localhost", "127.0.0.1"):
                    origin = f"http://{host}:{port}"
                    allowed = get(url + path, Origin=origin)[3].get("Access-Control-Allow-Origin")
                    if allowed in ("*", origin):
                        break
                else:
                    out.append(
                        f"the page cannot reach GET {path}: its server (vite) does not pass it on "
                        f"to the address in {SAID['key']}, and the service does not allow the "
                        f"page's origin http://localhost:{port} (CORS)"
                    )
    return out


def test__kit_together(service):
    service.start()
    ways = {"one": [one_port], "two": [two_ports], "any": [two_ports, one_port]}[SAID["ports"]]
    bad = []
    for way in ways:
        found = way(service)
        if not found:
            return
        bad += found
    pytest.fail("\\n".join(bad), pytrace=False)
'''
_JS_TOGETHER = """\
// Written by llm-gate, for no single feature: the real page and the real service fit together.
// What is asked for is in _kit_together.json.
@TEST@
import { spawn, spawnSync } from "node:child_process";
import { readFileSync, readdirSync } from "node:fs";
import { createServer } from "node:net";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { withService } from "./service.mjs";

const said = JSON.parse(readFileSync(new URL("./_kit_together.json", import.meta.url), "utf8"));
const folder = fileURLToPath(new URL(`../../${said.page}/`, import.meta.url));
const sleep = (ms) => new Promise((done) => setTimeout(done, ms));
const freePort = () =>
  new Promise((done) => {
    const s = createServer();
    s.listen(0, "127.0.0.1", () => {
      const { port } = s.address();
      s.close(() => done(port));
    });
  });

/** The status is 0 when nothing answers. */
const get = async (url, headers = {}) => {
  try {
    const r = await fetch(url, { headers, signal: AbortSignal.timeout(10000) });
    const allowed = r.headers.get("access-control-allow-origin");
    return { status: r.status, kind: r.headers.get("content-type") ?? "", text: await r.text(), allowed };
  } catch (e) {
    return { status: 0, kind: "", text: String(e.cause ?? e), allowed: null };
  }
};

/** What is wrong when the service is to give the page out too. */
const onePort = async (service) => {
  const command = ["run", "--silent", "build"];
  const built = spawnSync("npm", command, { cwd: folder, encoding: "utf8", timeout: 100000 });
  if (built.status !== 0) {
    return [`\\`npm run build\\` fails in ${said.page}/: ${`${built.stdout}${built.stderr}`.slice(-1500)}`];
  }
  // As the owner starts it, after the build: it may look for the page once, when it starts.
  await service.stop();
  await service.start();
  const { url } = service;
  const page = await get(`${url}/`);
  if (page.status !== 200 || !page.kind.includes("html")) {
    return [`GET / of the service gives ${page.status} "${page.kind}", not the page that was built`];
  }
  const out = [];
  for (const [tag] of page.text.matchAll(/<(?:script|link)\\b[^>]*>/g)) {
    const name = /\\b(?:src|href)=["']?([^"'\\s>]+)/.exec(tag)?.[1];
    if (!name || /^(?:https?:)?\\/\\/|^data:/.test(name)) continue;
    if (tag.startsWith("<link") && !tag.includes("stylesheet")) continue;
    const r = await get(new URL(name, `${url}/`).href);
    if (r.status !== 200 || r.kind.includes("html")) {
      out.push(`the page needs ${name}, and the service gives ${r.status} "${r.kind}"`);
    }
  }
  for (const { path, json } of said.routes) {
    const r = await get(url + path);
    const bad = !r.status || r.status >= 500 || r.kind.includes("html");
    if (bad || (json && !r.kind.includes("json"))) {
      out.push(`GET ${path} gives ${r.status} "${r.kind}" beside the page, not JSON`);
    }
  }
  return out;
};

/** What is wrong when the page has a server of its own. */
const twoPorts = async ({ url }) => {
  const configs = readdirSync(folder).filter((n) => n.startsWith("vite.config."));
  const config = configs.map((n) => readFileSync(join(folder, n), "utf8")).join("");
  const own = /\\bport\\s*:\\s*(\\d+)/.exec(config)?.[1] ?? "5173";
  const env = { ...process.env, [said.key]: url };
  const vite = join(folder, "node_modules/.bin/vite");
  let child, page, first;
  const ended = () => child.exitCode !== null || child.signalCode !== null;
  try {
    // Another program can take the port before the server does: then once more, on a new one.
    for (let n = 0; n < 3 && (!child || ended()); n++) {
      const port = await freePort();
      page = `http://127.0.0.1:${port}`;
      const args = ["--host", "127.0.0.1", "--port", String(port), "--strictPort"];
      child = spawn(vite, args, { cwd: folder, env, detached: true, stdio: "ignore" });
      child.on("error", () => {});
      first = await get(`${page}/`);
      for (let i = 0; i < 200 && !first.status && !ended(); i++) {
        await sleep(100);
        first = await get(`${page}/`);
      }
      if (first.status) await sleep(300); // it was another program when the server ends now
    }
    if (first.status !== 200 || !first.kind.includes("html")) {
      return [`the page's own server (vite) gives ${first.status} "${first.kind}" for /`];
    }
    const out = [];
    for (const { path } of said.routes) {
      const want = await get(url + path);
      let reached = false;
      for (const before of ["", "/api", `/${said.service}`]) {
        const r = await get(page + before + path);
        reached ||= want.status > 0 && r.status === want.status && !r.kind.includes("html");
      }
      for (const host of ["localhost", "127.0.0.1"]) {
        const Origin = `http://${host}:${own}`;
        reached ||= ["*", Origin].includes((await get(url + path, { Origin })).allowed);
      }
      if (!reached) {
        out.push(
          `the page cannot reach GET ${path}: its server (vite) does not pass it on to the ` +
            `address in ${said.key}, and the service does not allow the page's origin ` +
            `http://localhost:${own} (CORS)`,
        );
      }
    }
    return out;
  } finally {
    try {
      process.kill(-child.pid, "SIGKILL");
    } catch {
      // it has ended
    }
  }
};

test("_kit_together", @LIMIT@() =>
  withService(async (service) => {
    await service.start();
    const bad = [];
    for (const way of { one: [onePort], two: [twoPorts], any: [twoPorts, onePort] }[said.ports]) {
      const found = await way(service);
      if (!found.length) return;
      bad.push(...found);
    }
    throw new Error(bad.join("\\n"));
  }));
"""


# -- which of them a project gets ---------------------------------------------------------------


def helper_of(kit: Kit | None) -> str:
    """``python`` or ``node`` when the kit can start the real service in a test, else ``""``."""
    if kit is None:
        return ""
    if any(n.endswith("/service.mjs") for n in kit.files):
        return "node"
    texts = (t for n, t in kit.files.items() if n.endswith("/conftest.py"))
    return "python" if any("\ndef service(" in t for t in texts) else ""


def _made(kit: Kit, name: str, python: str, node: str, data: Any) -> tuple[str, dict[str, str]]:
    """The test file, and all that is written for it."""
    file = kit.test_file(name)
    text = python
    if helper_of(kit) == "node":
        own = (
            'import { test } from "vitest";'
            if kit.name == "vitest"
            else 'import test from "node:test";'
        )
        limit = "{ timeout: 110000 }, "
        text = node.replace("@TEST@", own).replace("@LIMIT@", limit)
    beside = f"{file.rpartition('/')[0]}/{name}.json"
    return file, {file: text, beside: json.dumps(data, indent=1, ensure_ascii=False) + "\n"}


def requests_test(
    root: Path, spec: ProjectSpec, s: Service, kit: Kit | None, lines: Iterable[str]
) -> FixedTest | str:
    """The test of ``s``, or why there is none."""
    none = f"llm-gate has no test of {s.id} for parallel and for wrong requests"
    if kit is None or not helper_of(kit):
        return f"{none}: it has one for services in Python and Node.js that its templates can start"
    ops, source = operations(root, spec, s, lines)
    groups = request_groups(ops, (502, 503, 504) if s.depends_on else ())
    if not groups:
        return f"{none}: neither a contract nor the specification names a request that it answers"
    file, files = _made(kit, REQUESTS, _PY_REQUESTS, _JS_REQUESTS, groups)
    told = (
        f"{file} sends {s.id} requests from {source}: many at the same time, a body that is no JSON, "
        "null in a required field, the id of something that is not there, a query value of the "
        f"wrong kind, a whole number above 64 bits ({_BIG}) in the path, the query and the body, a "
        f"text with a lone surrogate ({json.dumps(_HALF)}). No answer may be a 5xx, and a request that is wrong gets a 4xx"
    )
    return FixedTest(
        f"kit.requests.{s.id}", s.id, file, f"{s.id} stands wrong requests", told, files
    )


def together_test(
    root: Path,
    spec: ProjectSpec,
    page: Service,
    s: Service,
    kit: Kit | None,
    lines: Iterable[str],
    text: str,
) -> FixedTest | str:
    """The test that ``page`` and the service ``s`` fit together, or why there is none.
    ``text``: all that the specification says."""
    none = f"no test shows that {page.id} and {s.id} fit together"
    if kit is None or not helper_of(kit):
        return f"{none}: llm-gate can start {s.id} in no test of its own"
    folder, ports = root / page.path, ports_said(spec, s, text)
    ops, _ = operations(root, spec, s, lines)
    asked = [o for o in ops if o.method == "GET" and "{" not in o.path]
    if ports != "two" and any(o.path == "/" for o in asked):
        return f"{none}: `GET /` is a request to {s.id} itself, so where the page is is not known"
    asked = [o for o in asked if o.json or not any(map(_NO_END.fullmatch, o.path.split("/")))]
    routes = [{"path": o.url(), "json": o.json} for o in asked][:5]
    scripts = _read(root, folder / "package.json").get("scripts")
    builds = isinstance(scripts, dict) and "build" in scripts
    vite = (folder / "node_modules/.bin/vite").exists()
    if ports == "one" and not builds:
        return f"{none}: {page.path}/package.json has no script `build`"
    if ports != "one" and not (vite and routes):
        why = "names no plain GET request" if vite else "is not built with vite"
        return f"{none}: {s.id if vite else page.id} {why}, and they do not share one port"
    if ports == "any" and not builds:
        ports = "two"
    key = page_key(text, s.id)
    data = {"page": page.path, "service": s.id, "ports": ports, "key": key, "routes": routes}
    file, files = _made(kit, TOGETHER, _PY_TOGETHER, _JS_TOGETHER, data)
    one = (
        f"`npm run build` in {page.path}/ is run, then {s.id} is started and itself answers `GET /` with that page "
        "and gives out its scripts and styles, and its own routes still answer JSON on the same port"
    )
    two = (
        f"the page is started with vite, with the address of {s.id} in the setting {key}. Its server "
        f"passes the requests to {s.id} on to that address (`server.proxy`; without the setting, to "
        f"the usual port), or {s.id} allows the origin of the page (CORS)"
    )
    told = f"{file} starts the real {s.id} and the real page: " + (
        one if ports == "one" else two if ports == "two" else f"either {two}; or {one}"
    )
    return FixedTest(
        f"kit.together.{page.id}", s.id, file, f"{page.id} and {s.id} fit together", told, files
    )


__all__ = [
    "FixedTest",
    "from_lines",
    "helper_of",
    "operations",
    "ports_said",
    "request_groups",
    "requests_test",
    "together_test",
]

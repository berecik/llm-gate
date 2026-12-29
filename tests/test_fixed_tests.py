# SPDX-License-Identifier: AGPL-3.0-or-later
"""The acceptance tests that llm-gate writes for no single feature
(:mod:`llm_gate.agent.fixedtests`): what they ask is read from a contract or the
specification, and they are run here against services that keep to it and that do not."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml
from test_judge_kit import venv
from test_new_kit import API, SPEC, make
from test_node_kit import package, tool

from llm_gate.agent.fixedtests import (
    REQUESTS,
    TOGETHER,
    FixedTest,
    _Contract,
    from_lines,
    operations,
    ports_said,
    request_groups,
    requests_test,
    together_test,
)
from llm_gate.agent.judgekit import Kit, kit_for
from llm_gate.agent.spec import ProjectSpec, Service, parse_spec

needs_node = pytest.mark.skipif(
    not (shutil.which("node") and shutil.which("npm")), reason="node and npm are not installed"
)

CONTRACT: dict[str, Any] = {
    "openapi": "3.1.0",
    "servers": [{"url": "http://localhost:8000/v1"}],
    "paths": {
        "/lists": {"get": {"responses": {"200": {"content": {"application/json": {}}}}}},
        "/items": {
            "get": {
                "parameters": [
                    {"name": "limit", "in": "query", "schema": {"type": "integer"}},
                    {"name": "text", "in": "query", "schema": {"type": "string"}},
                ],
                "responses": {"200": {"content": {"application/json": {}}}},
            },
            "post": {
                "requestBody": {
                    "required": True,
                    "content": {
                        "application/json": {"schema": {"$ref": "#/components/schemas/NewItem"}}
                    },
                },
                "responses": {"201": {}, "404": {}, "422": {}},
            },
        },
        "/items/{id}": {
            "parameters": [{"name": "id", "in": "path", "schema": {"type": "integer"}}],
            "get": {"responses": {"200": {}, "404": {}}},
            "delete": {"responses": {"204": {}}},
        },
        "/events": {"get": {"responses": {"200": {"content": {"text/event-stream": {}}}}}},
        "/shutdown": {"post": {"responses": {"204": {}}}},
    },
    "components": {
        "schemas": {
            "NewItem": {
                "allOf": [{"$ref": "#/components/schemas/Text"}],
                "type": "object",
                "required": ["title", "note"],
                "properties": {
                    "note": {"type": ["string", "null"]},
                    "list_id": {"anyOf": [{"type": "integer"}, {"type": "null"}]},
                    "external_id": {"type": "string"},
                },
            },
            "Text": {"type": "object", "properties": {"title": {"type": "string"}}},
        }
    },
}


def spec_with(**kw: Any) -> ProjectSpec:
    return parse_spec({**SPEC, **kw})


def contract(root: Path, data: Any = CONTRACT) -> None:
    (root / "contracts").mkdir(exist_ok=True)
    (root / "contracts/api.yaml").write_text(yaml.safe_dump(data))


# -- what is asked ----------------------------------------------------------------------------------


def test_the_requests_come_from_the_contract(tmp_path: Path) -> None:
    contract(tmp_path)
    spec = parse_spec(SPEC)
    ops, source = operations(tmp_path, spec, spec.services[1], [])
    groups = {g["name"]: g["rows"] for g in request_groups(ops)}
    assert source == "contracts/api.yaml"
    many, wrong, null, unknown, query, big, half = groups.values()
    assert {(r["method"], r["path"]) for r in many} == {
        ("GET", "/v1/lists"),
        ("GET", "/v1/items"),
        ("POST", "/v1/items"),
        ("GET", "/v1/items/987654321"),
    }
    assert len(many) == 40
    assert next(r["body"] for r in many if r["method"] == "POST") == {
        "title": "text",
        "note": "text",
    }
    assert [r["what"] for r in wrong] == ["POST /v1/items with JSON that is cut off"]
    assert [r["body"] for r in null] == [{"title": None, "note": "text"}]  # `note` may be null
    # Only what the contract knows as a collection, or says 404 for, must be refused.
    assert {r["what"]: r["want"] for r in unknown} == {
        "POST /v1/items with list_id: 987654321, which is not there": "4xx",
        "POST /v1/items with external_id: llm-gate-no-value, which is not there": "no 5xx",
        "GET /v1/items/{id} with an id that is not there": "4xx",
        "DELETE /v1/items/{id} with an id that is not there": "no 5xx",
    }
    assert [r["path"] for r in query] == ["/v1/items?limit=llm-gate-no-value"]
    assert {(r["method"], r["path"], r.get("raw")) for r in big} == {
        ("GET", f"/v1/items?limit={2**70}", None),
        ("POST", "/v1/items", f'{{"title": "text", "note": "text", "list_id": {2**70}}}'),
        ("GET", f"/v1/items/{2**70}", None),
        ("DELETE", f"/v1/items/{2**70}", None),
    }
    assert {r["raw"] for r in half} == {
        '{"title": "\\ud800", "note": "text"}',
        '{"title": "text", "note": "\\ud800"}',
        '{"title": "text", "note": "text", "external_id": "\\ud800"}',
    }
    assert {r["want"] for r in big + half} == {"no 5xx"}


def harsh(paths: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    groups = request_groups(list(_Contract({"paths": paths}).operations()))
    names = ("a whole number above 64 bits", "a text with half a character")
    return {g["name"]: g["rows"] for g in groups if g["name"] in names}


def takes(**fields: Any) -> dict[str, Any]:
    schema = {"type": "object", "properties": fields}
    return {"requestBody": {"content": {"application/json": {"schema": schema}}}}


def test_values_that_no_store_takes_are_sent_where_the_type_fits() -> None:
    name = {"in": "path", "name": "name", "schema": {"type": "string"}}
    assert harsh({"/a/{name}": {"parameters": [name], "get": {}}, "/b": {"post": takes()}}) == {}
    number = {"in": "path", "name": "id", "schema": {"type": "integer"}}
    answered = {"type": "integer", "readOnly": True}
    done = {"type": "boolean"}
    put = takes(title={"type": "string"}, rank={"type": "integer"}, id=answered, done=done)
    big, half = harsh(
        {"/a/{id}": {"parameters": [number], "put": put}, "/a": {"post": takes(done=done)}}
    ).values()
    # Something is made first, so that the body for it is looked at.
    assert [(r["method"], r["path"], r.get("raw")) for r in big] == [
        ("POST", "/a", None),
        ("PUT", f"/a/{2**70}", None),
        ("PUT", "/a/1", f'{{"rank": {2**70}}}'),
    ]
    assert [(r["path"], r.get("raw")) for r in half] == [
        ("/a", None),
        ("/a/1", '{"title": "\\ud800"}'),
    ]


def test_there_are_not_too_many_of_them() -> None:
    fields = {f"n{i}": {"type": ["integer", "string"]} for i in range(9)}
    for rows in harsh({"/a": {"post": takes(**fields)}}).values():
        assert len(rows) == 6
    for rows in harsh({f"/a{i}": {"post": takes(**fields)} for i in range(30)}).values():
        assert len(rows) == 40 and len({r["path"] for r in rows}) == 30


@pytest.mark.parametrize(
    "data",
    [
        {"paths": None},
        {"paths": {"/a": None, "/b": {"get": {"parameters": "x", "responses": []}}}},
        {"paths": {"/a": {"post": {"requestBody": {"$ref": "#/nowhere/at/all"}}}}},
        {
            "paths": {"/a": {"post": {"requestBody": {"content": {"application/json": None}}}}},
            "servers": [None],
        },
        {
            "paths": {
                "/a": {
                    "put": {
                        "requestBody": {
                            "content": {"application/json": {"schema": {"$ref": "#/components/s"}}}
                        }
                    }
                }
            },
            "components": {
                "s": {
                    "type": "object",
                    "required": ["s"],
                    "properties": {"s": {"$ref": "#/components/s"}},
                }
            },
        },
    ],
)
def test_a_contract_with_holes_stops_nothing(tmp_path: Path, data: Any) -> None:
    contract(tmp_path, data)
    spec = parse_spec(SPEC)
    json.dumps(request_groups(operations(tmp_path, spec, spec.services[1], [])[0]))


@pytest.mark.parametrize("value", ["2026-01-31", "2026-01-31T10:20:30Z"])
def test_an_unquoted_date_in_a_contract_is_sent_as_it_is_written(
    tmp_path: Path, value: str
) -> None:
    contract(
        tmp_path, {"paths": {"/a": {"post": takes(due={"type": "string"}, n={"type": "integer"})}}}
    )
    file = tmp_path / "contracts/api.yaml"
    media = "application/json:\n"
    text = file.read_text()
    indent = " " * (text.split(media)[1].index("schema"))
    file.write_text(text.replace(media, f"{media}{indent}example: {{due: {value}}}\n"))
    spec = parse_spec(SPEC)
    groups = request_groups(operations(tmp_path, spec, spec.services[1], [])[0])
    sent = json.loads(json.dumps(groups))
    assert sent[0]["rows"][0]["body"] == {"due": value}


@pytest.mark.parametrize(
    ("schema", "want"),
    [
        ({"type": ["string", "null"]}, {"string", "null"}),
        ({}, set()),
        ({"properties": "x"}, set()),
        ({"$ref": "#/nowhere"}, set()),
        ({"$ref": 5}, set()),
        (True, set()),
        (False, set()),
        ({"type": {"a": 1}}, set()),
        ({"type": 5}, set()),
        ({"type": ["string", {"a": 1}, None]}, {"string", "null"}),
        ({"type": "string", "enum": 5}, {"string"}),
        ({"type": "string", "enum": "abc"}, {"string"}),
        ({"type": "string", "enum": ["a", None]}, {"string", "null"}),
        ({"anyOf": "x"}, set()),
        ({"anyOf": [True, {"type": "integer"}]}, {"null", "integer"}),
        ({"$ref": "#/loop"}, {"string", "null"}),
    ],
    ids=str,
)
def test_the_kinds_of_an_odd_schema(schema: Any, want: set[str]) -> None:
    c = _Contract({"loop": {"anyOf": [{"type": "string"}, {"$ref": "#/loop"}]}})
    assert c.kinds(c.schema(schema)) == want


def test_the_requests_come_from_the_acceptance_lines() -> None:
    ops = from_lines(
        [
            'POST /todos with {"title": "milk"} answers 201 with {"id": 1}',
            'After that GET /todos/3?full=1 answers 200 with {"id": 3}. PUT /todos answers {"a": 1}',
        ]
    )
    assert [(o.method, o.path, o.body) for o in ops] == [
        ("POST", "/todos", {"title": "milk"}),
        ("GET", "/todos/{id}", None),
        ("PUT", "/todos", None),
    ]
    assert ops[1].url() == "/todos/987654321?full=1"
    names = [g["name"] for g in request_groups(ops)]
    assert "a body that is no JSON" in names and "a query value of the wrong kind" not in names
    # A service that uses another may say that it cannot reach it.
    (group,) = request_groups(from_lines(["GET /weather answers 200"]), (502, 503))
    assert group["rows"][0]["may"] == [502, 503]


def test_where_the_page_is_by_the_words_of_the_specification() -> None:
    spec, api = parse_spec(SPEC), Service("api", "api", "FastAPI", "the notes")
    for text, said in (
        ("The page and the API share one port.", "one"),
        ("api serves the built page as well.", "one"),
        ("They run on two ports.", "two"),
        ("Keeps notes.", "any"),
        ("nginx serves the page", "any"),
        ("One port for the page, and separate ports in development", "any"),
        ("After `make run`, GET http://localhost:8000/ serves the page.", "one"),
        ("GET / answers 200 with the page", "one"),
        ("GET http://localhost:5173/ serves the page.", "any"),  # vite's own port
        ("GET http://localhost:8080/ is the page, the API is http://localhost:8000/", "any"),
        ("GET /page answers 200", "any"),
        ("GET / does not serve the page", "any"),
    ):
        assert ports_said(spec, api, text) == said, text
    assert ports_said(spec, Service("api", role="serves the page too"), "x") == "one"


def test_nothing_is_asked_where_nothing_is_known(tmp_path: Path) -> None:
    spec = spec_with(contracts=[], features=[{"id": "f1", "text": "x", "acceptance": ["it works"]}])
    web, api = spec.services
    assert "has one for services in Python" in str(requests_test(tmp_path, spec, api, None, []))
    kit = python_kit(tmp_path)
    assert "names a request" in str(requests_test(tmp_path, spec, api, kit, ["it works"]))
    said = together_test(tmp_path, spec, web, api, kit, [], "one port")
    assert "has no script `build`" in str(said)
    said = together_test(tmp_path, spec, web, api, kit, ["GET /notes answers 200"], "")
    assert "is not built with vite" in str(said)
    said = together_test(tmp_path, spec, web, api, kit, ["GET / answers 200"], "one port")
    assert "`GET /` is a request to api itself" in str(said)


# -- they are run ----------------------------------------------------------------------------------


def write(root: Path, kit: Kit) -> Kit:
    for n, t in {"acceptance/api.mk": kit.makefile, **kit.files, **kit.skeleton}.items():
        (root / n).parent.mkdir(parents=True, exist_ok=True)
        (root / n).write_text(t)
    return kit


def python_kit(root: Path) -> Kit:
    (root / "api").mkdir()
    venv(root / "api", "pytest 9.0.0")
    settings = {"PORT": "port", "HOST": "host"}
    kit = kit_for(root, "api", "api", "cli", stack=API["stack"], role="http", settings=settings)
    assert kit is not None
    return write(root, kit)


def node_kit(root: Path) -> Kit:
    (root / "api").mkdir()
    (root / "api/package.json").write_text('{"name": "api", "type": "module"}')
    settings = {"PORT": "port", "HOST": "host"}
    kit = kit_for(root, "api", "api", "cli", stack="Express", role="http", settings=settings)
    assert kit is not None
    return write(root, kit)


#: A service that keeps to the contract; with BAD it falls over what is wrong, as many do.
PY_SERVICE = """\
import http.server
import json
import os
import pathlib
import urllib.parse

BAD = @BAD@
DIST = pathlib.Path("web/dist")


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def answer(self, code, data=None, kind="application/json"):
        body = data if isinstance(data, bytes) else json.dumps(data).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        @CORS@
        self.end_headers()
        self.wfile.write(body)

    def handle_one(self):
        url = urllib.parse.urlsplit(self.path)
        if url.path.startswith("/v1/items/"):
            if int(url.path.rpartition("/")[2]) >= 2**63:
                raise ValueError("id")
            return self.answer(404)
        if self.command == "GET":
            limit = urllib.parse.parse_qs(url.query).get("limit", ["1"])[0]
            if not limit.isdigit() or int(limit) >= 2**63:
                raise ValueError(limit)
            if url.path in ("/v1/items", "/v1/lists"):
                return self.answer(200, [])
            file = DIST / (url.path.strip("/") or "index.html")
            if file.is_file():
                kind = "text/html" if file.suffix == ".html" else "text/javascript"
                return self.answer(200, file.read_bytes(), kind)
            return self.answer(404)
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if not isinstance(body["title"], str) or body.get("list_id"):
            raise ValueError(body)
        body["title"].encode()
        self.answer(201, {})

    def do_GET(self):
        try:
            self.handle_one()
        except (ValueError, KeyError) as e:
            self.answer(500 if BAD else 422, str(e))

    do_POST = do_DELETE = do_GET


http.server.ThreadingHTTPServer((os.environ["HOST"], int(os.environ["PORT"])), H).serve_forever()
"""
JS_SERVICE = """\
import http from "node:http";
const bad = @BAD@;
http.createServer((q, r) => {
  let text = "";
  q.on("data", (d) => (text += d));
  q.on("end", () => {
    const url = new URL(q.url, "http://x");
    const answer = (code, data, kind = "application/json") => {
      r.writeHead(code, { "content-type": kind });
      r.end(typeof data === "string" ? data : JSON.stringify(data));
    };
    try {
      if (url.pathname === "/") return answer(200, "<html></html>", "text/html");
      if (/[0-9]{20}/.test(q.url)) throw new Error("big");
      if (url.pathname.startsWith("/v1/items/")) return answer(404, {});
      if (q.method === "GET") {
        if (/[a-z]/.test(url.searchParams.get("limit") ?? "")) throw new Error("limit");
        return answer(200, []);
      }
      const body = JSON.parse(text);
      if (typeof body.title !== "string" || body.list_id) throw new Error("body");
      if (/[\\ud800-\\udfff]/.test(body.title)) throw new Error("title");
      answer(201, {});
    } catch (e) {
      answer(bad ? 500 : 422, String(e));
    }
  });
}).listen(process.env.PORT, "127.0.0.1");
"""


def py_service(bad: bool = False, cors: str = "") -> str:
    header = f'self.send_header("Access-Control-Allow-Origin", "{cors}")' if cors else "pass"
    return PY_SERVICE.replace("@BAD@", str(bad)).replace("@CORS@", header)


def run(root: Path, t: FixedTest) -> tuple[int, str]:
    return make(root, "-f", "acceptance/api.mk", "acceptance", f"ONLY={t.file}")


@pytest.mark.parametrize("language", ["python", pytest.param("node", marks=needs_node)])
def test_a_service_that_falls_over_wrong_requests_is_red(tmp_path: Path, language: str) -> None:
    contract(tmp_path)
    kit = python_kit(tmp_path) if language == "python" else node_kit(tmp_path)
    spec = parse_spec(SPEC)
    t = requests_test(tmp_path, spec, spec.services[1], kit, [])
    assert isinstance(t, FixedTest) and t.file == kit.test_file(REQUESTS)
    for n, x in t.files.items():
        (tmp_path / n).write_text(x)
    main = tmp_path / ("api/api_app/__main__.py" if language == "python" else "api/main.mjs")
    main = main if main.exists() else next((tmp_path / "api").glob("*/__main__.py"))
    code, out = run(tmp_path, t)
    assert code != 0 and "api is not up" in out  # red before anything is built
    good = py_service() if language == "python" else JS_SERVICE.replace("@BAD@", "false")
    main.write_text(good)
    code, out = run(tmp_path, t)
    assert code == 0, out
    main.write_text(
        py_service(bad=True) if language == "python" else JS_SERVICE.replace("@BAD@", "true")
    )
    code, out = run(tmp_path, t)
    assert code != 0
    for said in (
        "POST /v1/items with JSON that is cut off: 500, wanted is 4xx",
        "POST /v1/items with title: null: 500, wanted is 4xx",
        "POST /v1/items with list_id: 987654321, which is not there: 500, wanted is 4xx",
        "GET /v1/items with limit=llm-gate-no-value: 500, wanted is 4xx",
        f"GET /v1/items/{{id}} with id: {2**70} in the path: 500, wanted is no 5xx",
        f"GET /v1/items with limit={2**70}: 500, wanted is no 5xx",
        f"POST /v1/items with list_id: {2**70}: 500, wanted is no 5xx",
        'POST /v1/items with title: "\\ud800": 500, wanted is no 5xx',
    ):
        assert said in out, out
    assert "GET /v1/lists: " not in out  # what is right stays right


def page(root: Path, build: str = "") -> None:
    (root / "web").mkdir()
    (root / "web/package.json").write_text(
        json.dumps({"scripts": {"build": build or "node b.mjs"}})
    )
    (root / "web/b.mjs").write_text(
        'import { mkdirSync, writeFileSync } from "node:fs";\n'
        'mkdirSync("dist/assets", { recursive: true });\n'
        'writeFileSync("dist/index.html", \'<script src="/assets/a.js"></script>\');\n'
        'writeFileSync("dist/assets/a.js", "1");\n'
    )


#: Stands for the page's own server: PASSES says whether it hands requests on.
VITE = """\
exec node -e '
const http = require("node:http");
const port = process.argv[process.argv.indexOf("--port") + 1];
http.createServer(async (q, r) => {
  if (@PASSES@ && q.url.startsWith("/api/")) {
    const a = await fetch(process.env.API_URL + q.url.slice(4));
    r.writeHead(a.status, { "content-type": a.headers.get("content-type") });
    return r.end(await a.text());
  }
  r.writeHead(200, { "content-type": "text/html" });
  r.end("<html></html>");
}).listen(port, "127.0.0.1");
' -- "$@"
"""


@needs_node
@pytest.mark.parametrize("language", ["python", "node"])
def test_the_page_and_the_service_on_one_port(tmp_path: Path, language: str) -> None:
    contract(tmp_path)
    page(tmp_path)
    kit = python_kit(tmp_path) if language == "python" else node_kit(tmp_path)
    spec = parse_spec(SPEC)
    web, api = spec.services
    t = together_test(tmp_path, spec, web, api, kit, [], "All of it is on one port.")
    assert isinstance(t, FixedTest) and t.file == kit.test_file(TOGETHER)
    for n, x in t.files.items():
        (tmp_path / n).write_text(x)
    code, out = run(tmp_path, t)
    assert code != 0 and "api is not up" in out
    if language == "node":
        good = JS_SERVICE.replace("@BAD@", "false")
        # As a server with static files does, it looks for the page once, when it starts.
        once = good.replace("const bad", 'const built = existsSync("../web/dist");\nconst bad')
        once = 'import { existsSync } from "node:fs";\n' + once
        once = once.replace('url.pathname === "/"', 'url.pathname === "/" && built')
        (tmp_path / "api/main.mjs").write_text(once)
        code, out = run(tmp_path, t)
        assert code == 0, out
        lost = JS_SERVICE.replace("@BAD@", "false").replace('"text/html"', '"text/plain"')
        (tmp_path / "api/main.mjs").write_text(lost)
        code, out = run(tmp_path, t)
        assert code != 0 and "not the page that was built" in out, out
        return
    main = next((tmp_path / "api").glob("*/__main__.py"))
    # As a framework that mounts a folder does, it looks for the page once, when it starts.
    once = 'DIST = pathlib.Path("web/dist" if os.path.isdir("web/dist") else "not-built")'
    main.write_text(py_service().replace('DIST = pathlib.Path("web/dist")', once))
    code, out = run(tmp_path, t)
    assert code == 0, out
    main.write_text(py_service().replace('"web/dist"', '"dist"'))  # it does not find the page
    code, out = run(tmp_path, t)
    assert code != 0 and "GET / of the service gives 404" in out, out
    main.write_text(py_service().replace('"text/javascript"', '"text/html"'))
    code, out = run(tmp_path, t)
    assert code != 0 and "the page needs /assets/a.js" in out, out


@needs_node
@pytest.mark.parametrize("language", ["python", "node"])
def test_the_page_with_a_server_of_its_own(tmp_path: Path, language: str) -> None:
    contract(tmp_path)
    page(tmp_path)
    package(tmp_path / "web", "vite")
    tool(tmp_path / "web", "vite", VITE.replace("@PASSES@", "false"))
    kit = python_kit(tmp_path) if language == "python" else node_kit(tmp_path)
    spec = parse_spec(SPEC)
    web, api = spec.services
    t = together_test(tmp_path, spec, web, api, kit, [], "The two run on separate ports.")
    assert isinstance(t, FixedTest) and "in the setting API_URL" in t.told
    for n, x in t.files.items():
        (tmp_path / n).write_text(x)
    if language == "python":
        main = next((tmp_path / "api").glob("*/__main__.py"))
        main.write_text(py_service())
    else:
        main = tmp_path / "api/main.mjs"
        main.write_text(JS_SERVICE.replace("@BAD@", "false"))
    code, out = run(tmp_path, t)
    assert code != 0 and "the page cannot reach GET /v1/lists" in out and "(CORS)" in out, out
    if language == "python":
        main.write_text(py_service(cors="http://localhost:5173"))
        code, out = run(tmp_path, t)
        assert code == 0, out
        main.write_text(py_service())
    tool(tmp_path / "web", "vite", VITE.replace("@PASSES@", "true"))
    code, out = run(tmp_path, t)
    assert code == 0, out


@pytest.mark.parametrize(
    ("schema", "want"),
    [
        ({"type": "string", "pattern": "^#[0-9a-fA-F]{6}$"}, "#336699"),
        ({"type": "string", "pattern": "^[a-z]+$"}, "text"),  # the plain sample fits
        ({"type": "string", "pattern": "^[A-Z]{3}$", "maxLength": 3}, "ABC"),
        ({"type": "string", "pattern": "^\\d+$", "minLength": 2}, "336699"),
        ({"type": "string", "pattern": "^zzz[", "maxLength": 9}, "text"),  # no pattern at all
        ({"type": "string", "pattern": "^qqqq$"}, "text"),  # none fits: the service decides
        ({"type": "string", "pattern": 7}, "text"),
    ],
)
def test_a_sample_text_fits_the_pattern_of_its_field(schema: dict[str, Any], want: str) -> None:
    assert _Contract({}).sample(schema) == want

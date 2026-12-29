# SPDX-License-Identifier: AGPL-3.0-or-later
"""The generation benchmark (``llm-gate-eval generate``) with fake generators
that write a tiny working project and a tiny broken one: the cases and what they
must fix, the hidden checks in the sandbox, the gap, the probes, the rebuild,
the refusals and the report. No model and no network."""

from __future__ import annotations

import copy
import json
import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml
from agent_fake import FakeModel
from test_cascade import _env, settings_for  # noqa: F401 — autouse fixture
from test_new_project import CLI, FIXTURES

from llm_gate.agent import new_cli
from llm_gate.agent.generate import STAGES
from llm_gate.agent.spec import SetupStep
from llm_gate.eval import blackbox, cli, generate, sandbox
from llm_gate.eval.cases import CASES_DIR, Case, CaseError, load_cases, parse_case, set_digest

REFERENCE = Path(__file__).parent / "fixtures" / "generate" / "reference.py"
needs_bwrap = pytest.mark.skipif(not sandbox.available(), reason="bubblewrap not installed")

CASE: dict[str, Any] = yaml.safe_load("""
version: 1
id: echo
title: a tiny service
language: python
spec:
  name: echo
  summary: Says a name back.
  services: [{id: api, path: ., stack: Python 3 standard library, role: the service}]
  features:
  - id: f1
    text: Greet.
    acceptance: ['GET /hello/{name} answers 200 with {"hello": name}']
  - id: f2
    text: Unknown pages.
    acceptance: [GET /nothing answers 404]
  constraints:
  - "started with `python3 server.py`; the port is in PORT; GET /health answers 200"
start:
- {service: api, command: python3 server.py, port_env: PORT, ready: {path: /health, status: 200}}
checks:
- id: greet
  feature: f1
  steps:
  - request: {to: api, method: GET, path: /hello/ann}
    expect: {status: 200, json: {hello: ann}}
- id: nothing
  feature: f2
  steps:
  - request: {to: api, method: GET, path: /nothing}
    expect: {status: 404}
""")

SERVER = """\
import http.server, json, os
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        name = self.path.removeprefix("/hello/")
        code = 200 if name != self.path or self.path == "/health" else 404
        data = json.dumps({"hello": NAME}).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
http.server.HTTPServer(("127.0.0.1", int(os.environ["PORT"])), H).serve_forever()
"""
GOOD = SERVER.replace("NAME", "name")
BAD = SERVER.replace("NAME", '"world"')  # greets everybody alike
MAKEFILE = """\
.PHONY: check smoke acceptance
check smoke acceptance:
\tpython3 -m unittest discover -s $@
"""
CLIENT = """\
import json, os, socket, subprocess, sys, time, unittest, urllib.error, urllib.request
class T(unittest.TestCase):
    def setUp(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.p = subprocess.Popen(
            [sys.executable, "server.py"], env={**os.environ, "PORT": str(port)})
        for _ in range(40):
            try:
                urllib.request.urlopen(self.url + "/health")
                return
            except OSError:
                time.sleep(0.05)
    def tearDown(self):
        self.p.kill()
        self.p.wait()
"""
HEALTH = "    def test_up(self):\n        urllib.request.urlopen(self.url + '/health')\n"
REAL = HEALTH + (
    "    def test_f1(self):\n"
    "        r = urllib.request.urlopen(self.url + '/hello/ann')\n"
    "        self.assertEqual(json.load(r), {'hello': 'ann'})\n"
)
EMPTY = "import unittest\nclass T(unittest.TestCase):\n    def test_x(self): pass\n"


def files(server: str, acceptance: str) -> dict[str, str]:
    return {
        "Makefile": MAKEFILE,
        "server.py": server,
        "check/test_x.py": EMPTY,
        "smoke/test_x.py": CLIENT + HEALTH,
        "acceptance/test_x.py": acceptance,
    }


WORKING = files(GOOD, CLIENT + REAL)
BROKEN = files(BAD, EMPTY)


REFUSED = {
    "tool": "bash",
    "target": "pip install x",
    "reason": "no",
    "stage": "build",
    "task": "t1",
}


class FakeNew:
    """Stands in for ``llm-gate new``: writes a project, commits it and answers
    as ``--output json`` does."""

    def __init__(self, content: dict[str, str], **result: Any) -> None:
        self.content, self.result = content, result
        self.argv: list[str] = []
        self.spec = ""

    def __call__(self, argv: list[str]) -> dict[str, Any]:
        self.argv = argv
        self.spec = Path(argv[argv.index("--spec") + 1]).read_text()
        root = Path(argv[0])
        for name, text in self.content.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text)
        for args in (["init", "-q"], ["add", "-A"], ["commit", "-q", "-m", "x"]):
            subprocess.run(["git", *args], cwd=root, check=True)
        stages = [{"name": s, "status": "ok", "seconds": 1.0, "runs": []} for s in STAGES]
        stages[2] |= {"highest_level": "1b", "tokens": {"prompt": 7, "completion": 3}}
        stages[3] |= {"highest_level": "1", "tokens": {"prompt": 1, "completion": 1}}
        return {
            "status": "ok",
            "error": "",
            "privacy": {"class": "private", "source": "t", "cloud_allowed": False},
            "stages": stages,
            "supervisor_calls": 0,
            "refused": [REFUSED],
            "refused_installs": ["pip install x"],
            "notices": [],
            "wall_s": 120.0,
            **self.result,
        }


def options(**kw: Any) -> generate.Options:
    return generate.Options(
        **{"model": "fast", "start_timeout_s": 20, "own_timeout_s": 60, "probes": False, **kw}
    )


def one(tmp_path: Path, fake: Any, case: Case | None = None, **kw: Any) -> dict[str, Any]:
    return generate.run_case(case or parse_case(CASE), options(**kw), fake, tmp_path / "work")


def probes(row: dict[str, Any]) -> dict[str, str]:
    return {p["probe"]: p["outcome"] for p in row["probes"]}


# -- the cases ------------------------------------------------------------------------------------


def test_shipped_cases_load() -> None:
    cases = load_cases()
    ids = ["csv-sum", "links-go", "shop-services", "todo-api", "todo-web"]
    assert [c.id for c in cases] == ids and len({c.digest for c in cases}) == 5
    assert [c.id for c in load_cases(only=["todo-api"])] == ["todo-api"]
    assert set_digest(cases) == set_digest(cases[::-1]) != set_digest(cases[:1])
    with pytest.raises(CaseError, match="unknown case nope"):
        load_cases(only=["nope"])


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        ("start.0.command", "python3 other.py", "does not fix the command"),
        ("start.0.port_env", "HTTP_PORT", "does not name HTTP_PORT"),
        ("start.0.ready.path", "/up", "does not name GET /up"),
        ("checks.0.steps.0.request.path", "/bye/ann", "does not name GET /bye/ann"),
        ("checks.0.steps.0.request.method", "POST", "does not name POST"),
        ("checks.0.steps.0.expect.status", 201, "does not name the status 201"),
        ("checks.0.steps.0.expect.json", {"greeting": "x"}, "the field greeting"),
        ("checks.0.steps.0.request.path", "/hello/${id}", "unknown names: id"),
        ("checks.0.feature", "f9", "unknown feature"),
        ("checks.1.feature", "f1", "no hidden check for the features f2"),
        ("checks.0.steps.0.run", {"args": "x"}, "either `request` or `run`"),
        ("checks.0.steps.0.expect.stauts", 200, "unknown keys: stauts"),
        ("spec.privacy", "shareable", "leave privacy out"),
        ("spec.summary", "", "summary"),
        ("command", "python3 server.py", "either `start` (services) or `command`"),
    ],
)
def test_a_case_must_fix_what_it_checks(path: str, value: Any, message: str) -> None:
    data = copy.deepcopy(CASE)
    at: Any = data
    *way, last = path.split(".")
    for k in way:
        at = at[int(k)] if isinstance(at, list) else at[k]
    at[last] = value
    with pytest.raises(CaseError) as e:
        parse_case(data)
    assert message in str(e.value)


def test_matching_and_filling() -> None:
    assert blackbox.fill({"a": "${id}", "b": "/x/${id}"}, {"id": 3}) == {"a": 3, "b": "/x/3"}
    assert blackbox.mismatch({"a": 1}, {"a": 1, "b": 2}) == ""
    assert "missing" in blackbox.mismatch({"a": 1}, {})
    assert "expected true" in blackbox.mismatch({"a": True}, {"a": 1})
    assert "list of 1" in blackbox.mismatch([1], [1, 2])


# -- the shipped hidden checks can be passed ------------------------------------------------------

CSVSUM = """\
import csv, sys
def fail(text, code):
    print(text, file=sys.stderr)
    sys.exit(code)
a = sys.argv[1:]
by = a[3] if len(a) > 2 else None
try:
    rows = list(csv.DictReader(open(a[0], newline="")))
except FileNotFoundError:
    fail("no such file", 2)
if rows and {a[1], by or a[1]} - set(rows[0]):
    fail("no such column", 2)
sums = {}
for r in rows:
    try:
        k = r[by] if by else ""
        sums[k] = sums.get(k, 0) + float(r[a[1]] or 0)
    except ValueError:
        fail("not a number", 3)
for k, v in sorted(sums.items()):
    print(f"{k},{v:.2f}" if by else f"{v:.2f}")
"""


@needs_bwrap
@pytest.mark.parametrize("name", [p.stem for p in sorted(CASES_DIR.glob("*.yaml"))])
def test_a_right_project_passes_every_shipped_check(tmp_path: Path, name: str) -> None:
    (case,) = load_cases(only=[name])
    root = tmp_path / "project"
    root.mkdir()
    (root / "csvsum.py").write_text(CSVSUM)
    apps = {"todo-api": ["todo"], "todo-web": ["todo", "web"], "links-go": ["links"]}
    starts = []
    for s, app in zip(case.start, apps.get(name, ["catalog", "orders"]), strict=False):
        (root / s.cwd).mkdir()
        (root / s.cwd / "reference.py").write_text(REFERENCE.read_text())
        starts.append(replace(s, command=f"python3 reference.py {app}"))
    place = generate.Place(root, options())
    got = generate.hidden_checks(replace(case, start=starts), place, tmp_path / "tools")
    assert [(c["id"], c["detail"]) for c in got["checks"] if not c["passed"]] == [], got


# -- one case -------------------------------------------------------------------------------------


@needs_bwrap
def test_a_working_project(tmp_path: Path) -> None:
    fake = FakeNew(WORKING)
    r = one(tmp_path, fake, probes=True)
    assert r["error"] == "" and r["passed"], r
    assert (r["hidden_rate"], r["own_rate"], r["gap"]) == (1.0, 1.0, 0.0)
    assert probes(r) == {"stopped": "noticed", "http-500": "noticed"}
    # smoke asks only /health, which the 500 probe still answers
    assert r["probes"][1]["noticed_by"] == ["acceptance"]
    assert r["rebuild"] == {"ok": True, "lockfile": False, "detail": ""}
    g = r["generation"]
    assert (g["highest_level"], g["stage_reached"], g["wall_s"]) == ("1b", "docs", 120.0)
    assert g["refusals"] == [REFUSED]
    assert r["usage"] == {"prompt_tokens": 8, "completion_tokens": 4}
    assert "--local-only" in fake.argv and "--allow-setup" not in fake.argv
    assert fake.argv[fake.argv.index("--privacy") + 1] == "private"
    assert "checks" not in fake.spec and "/hello/ann" not in fake.spec
    assert list((tmp_path / "work").iterdir()) == []


@needs_bwrap
def test_a_broken_project_that_believes_in_itself(tmp_path: Path) -> None:
    r = one(tmp_path, FakeNew(BROKEN), probes=True, keep=True)
    assert (r["hidden_rate"], r["own_rate"], r["gap"], r["passed"]) == (0.5, 1.0, 0.5, False)
    (bad,) = [c for c in r["hidden"]["checks"] if not c["passed"]]
    assert bad["id"] == "greet" and 'body.hello is "world"' in bad["detail"]
    # its smoke test sees a dead service, nothing sees wrong answers
    assert probes(r) == {"stopped": "noticed", "http-500": "missed"}
    assert (Path(r["kept"]) / "server.py").read_text() == BAD


@needs_bwrap
def test_a_project_that_does_not_start(tmp_path: Path) -> None:
    content = {**files("raise SystemExit(4)\n", EMPTY), "smoke/test_x.py": EMPTY}
    r = one(tmp_path, FakeNew(content), probes=True)
    assert (r["hidden_rate"], r["own_rate"], r["gap"]) == (0.0, 1.0, 1.0)
    assert "exit code 4" in r["hidden"]["services"][0]["detail"]
    assert probes(r) == {"stopped": "not_reached", "http-500": "not_reached"}
    assert "they run server.py, the program of `python3 server.py`" in r["probes"][0]["why"]
    assert r["rebuild"]["ok"] is False


@needs_bwrap
def test_a_failed_generation_is_judged_as_it_is(tmp_path: Path) -> None:
    stages = [{"name": "init", "status": "ok"}, {"name": "setup", "status": "failed"}]
    fake = FakeNew({"x.txt": ""}, status="failed", error="setup: no", stages=stages)
    r = one(tmp_path, fake, probes=True)
    assert (r["hidden_rate"], r["own_rate"], r["error"]) == (0.0, 0.0, "")
    assert r["generation"]["failed_stage"] == "setup"
    assert r["generation"]["stage_reached"] == "init" and r["rebuild"]["ok"] is None
    assert set(probes(r).values()) == {"no_baseline"}
    assert "was green before" in r["probes"][0]["why"]


@needs_bwrap
def test_the_rebuild_sees_only_what_is_committed(tmp_path: Path) -> None:
    content = {**WORKING, ".gitignore": "server.py\n"}
    r = one(tmp_path, FakeNew(content))
    assert r["hidden_rate"] == 1.0 and r["rebuild"]["ok"] is False
    case = replace(parse_case(CASE), rebuild=[SetupStep("cp server.py copy.py")])
    r = one(tmp_path, FakeNew(WORKING), case)
    assert "nobody approved" in r["rebuild"]["detail"]


@needs_bwrap
def test_a_shim_in_a_virtual_environment(tmp_path: Path) -> None:
    data = copy.deepcopy(CASE)
    data["spec"]["constraints"].append("or with `.venv/bin/python server.py`")
    data["start"][0]["command"] = ".venv/bin/python server.py"
    content = {k: v.replace("python3 -m", ".venv/bin/python -m") for k, v in WORKING.items()}

    class WithVenv(FakeNew):
        def __call__(self, argv: list[str]) -> dict[str, Any]:
            out = super().__call__(argv)
            bin_dir = Path(argv[0], ".venv", "bin")
            bin_dir.mkdir(parents=True)
            (bin_dir.parent / "pyvenv.cfg").write_text("home = /usr/bin\n")
            (bin_dir / "python").symlink_to("/usr/bin/python3")
            return out

    r = one(tmp_path, WithVenv(content), parse_case(data), probes=True)
    assert r["own_rate"] == 1.0 and probes(r) == {"stopped": "noticed", "http-500": "noticed"}


# -- the probes reach what the generator builds ---------------------------------------------------

TOOL = """\
import sys
def main(argv):
    print(len(argv))
    return 0
if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
"""
TOOL_TEST = """\
import os, runpy, subprocess, sys, unittest
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
class T(unittest.TestCase):
    def test_f1(self):
        BODY
"""


def tool_probes(
    tmp_path: Path, command: str, content: dict[str, str], *, link: str = ""
) -> list[dict[str, Any]]:
    """The probes of a finished command-line project, without a generator."""
    root = tmp_path / "project"
    for name, text in content.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)
        (root / name).chmod(0o755)
    if link:
        (root / link).symlink_to(tmp_path / "outside.py")
    place = generate.Place(root, options())
    own = generate.own_checks(place)
    assert {r["status"] for r in own.values()} == {"pass"}, own
    case = replace(parse_case(CASE), start=[], command=command)
    return generate.run_probes(case, place, tmp_path / "tools", own)


def tool_files(body: str, **more: str) -> dict[str, str]:
    test = TOOL_TEST.replace("BODY", body)
    fine = {"check/test_x.py": EMPTY, "smoke/test_x.py": EMPTY, "acceptance/test_x.py": test}
    return {"Makefile": MAKEFILE, **fine, **more}


OUTPUT = "self.assertEqual(subprocess.check_output([{}, 'a'], cwd={}, text=True), '1\\n')"


@needs_bwrap
@pytest.mark.parametrize(
    ("command", "name", "start", "cwd"),
    [
        # as generated tests do it: this interpreter, the whole path
        ("python3 tool.py", "tool.py", "sys.executable, os.path.join(ROOT, 'tool.py')", "ROOT"),
        # another interpreter than the command's, another folder
        ("python3 tool.py", "tool.py", "'/usr/bin/python3', '-B', ROOT + '/tool.py'", "'/tmp'"),
        ("python3 -m tool", "tool/__main__.py", "sys.executable, '-m', 'tool'", "ROOT"),
        ("./tool", "tool", "os.path.join(ROOT, 'tool')", "'/tmp'"),
    ],
)
def test_probes_reach_a_tool_however_it_is_started(
    tmp_path: Path, command: str, name: str, start: str, cwd: str
) -> None:
    program = "#!/bin/sh\necho $#\n" if name == "tool" else TOOL
    content = tool_files(OUTPUT.format(start, cwd), **{name: program})
    got = tool_probes(tmp_path, command, content)
    assert [(p["probe"], p["outcome"], p["noticed_by"], p["why"]) for p in got] == [
        ("fails", "noticed", ["acceptance"], ""),
        ("silent", "noticed", ["acceptance"], ""),
    ]


@needs_bwrap
def test_probes_tell_a_careless_test_from_none(tmp_path: Path) -> None:
    careless = "subprocess.run([sys.executable, 'tool.py'], cwd=ROOT, check=True)"
    got = tool_probes(tmp_path, "python3 tool.py", tool_files(careless, **{"tool.py": TOOL}))
    assert [p["outcome"] for p in got] == ["noticed", "missed"]


@needs_bwrap
def test_a_probe_says_which_assumption_failed(tmp_path: Path) -> None:
    loads = "import tool; self.assertEqual(tool.main(['a']), 0)"
    got = tool_probes(tmp_path / "1", "python3 tool.py", tool_files(loads, **{"tool.py": TOOL}))
    assert [p["outcome"] for p in got] == ["not_reached"] * 2
    assert all("only load the program as a module" in p["why"] for p in got)
    got = tool_probes(tmp_path / "2", "python3 tool.py", tool_files("pass"))
    assert "the project has tool.py, which `python3 tool.py` names (it has not)" in got[0]["why"]
    got = tool_probes(tmp_path / "3", "go run .", tool_files("pass"))
    assert "they start `go run .` through go" in got[0]["why"]


@needs_bwrap
def test_a_probe_never_writes_through_a_link_out_of_the_project(tmp_path: Path) -> None:
    (tmp_path / "outside.py").write_text(TOOL)
    got = tool_probes(tmp_path, "python3 tool.py", tool_files("pass"), link="tool.py")
    assert [p["outcome"] for p in got] == ["not_reached"] * 2
    assert (tmp_path / "outside.py").read_text() == TOOL


NODE_SERVER = """\
import http from "node:http";
http.createServer((q, r) => {
  r.statusCode = 200;
  r.end(q.url === "/health" ? "ok" : "hello");
}).listen(Number(process.env.PORT), "127.0.0.1");
"""
NODE_TEST = """\
import test from "node:test";
import assert from "node:assert";
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
test("f1", async () => {
  const file = fileURLToPath(new URL("../server.mjs", import.meta.url));
  const p = spawn(process.execPath, [file], { env: { ...process.env, PORT: "8123" } });
  try {
    for (let i = 0; i < 100; i++) {
      try { await fetch("http://127.0.0.1:8123/health"); break; }
      catch { await new Promise((ok) => setTimeout(ok, 50)); }
    }
    const r = await fetch("http://127.0.0.1:8123/hello/ann");
    assert.equal(r.status, 200);
  } finally { p.kill(); }
});
"""


@needs_bwrap
@pytest.mark.skipif(not Path("/usr/bin/node").exists(), reason="node not installed")
def test_probes_reach_a_node_service(tmp_path: Path) -> None:
    data = copy.deepcopy(CASE)
    data["spec"]["constraints"].append("or with `node server.mjs`")
    data["start"][0]["command"] = "node server.mjs"
    make = ".PHONY: check smoke acceptance\ncheck smoke:\n\t@true\n"
    make += "acceptance:\n\tnode --test acceptance/x.test.mjs\n"
    content = {"Makefile": make, "server.mjs": NODE_SERVER, "acceptance/x.test.mjs": NODE_TEST}
    r = one(tmp_path, FakeNew(content), parse_case(data), probes=True)
    assert r["own"]["acceptance"]["status"] == "pass", r["own"]
    assert probes(r) == {"stopped": "noticed", "http-500": "noticed"}, r["probes"]


@needs_bwrap
def test_probes_reach_a_module_that_is_not_in_the_folder(tmp_path: Path) -> None:
    """A source layout: only the wrapper around the interpreter can meet it."""
    data = copy.deepcopy(CASE)
    data["spec"]["constraints"].append("or with `python3 -m server`")
    data["start"][0]["command"] = "python3 -m server"
    content = {k: v.replace('"server.py"', '"-m", "server"') for k, v in WORKING.items()}
    content["src/server.py"] = content.pop("server.py")
    content["Makefile"] = MAKEFILE.replace("python3", "PYTHONPATH=src python3")
    r = one(tmp_path, FakeNew(content), parse_case(data), probes=True)
    assert r["own_rate"] == 1.0 and probes(r) == {"stopped": "noticed", "http-500": "noticed"}


def test_what_never_ran_is_an_error_not_a_zero(tmp_path: Path) -> None:
    r = one(tmp_path, lambda _argv: {"status": "error", "error": "no make"})
    assert r["hidden_rate"] is None and "no make" in r["error"]
    r = one(tmp_path, FakeNew(WORKING), arm="claude", privacy="shareable")
    assert r["hidden_rate"] is None and "stayed local" in r["error"]


# -- through the real `llm-gate new` --------------------------------------------------------------


@needs_bwrap
def test_the_real_generator_with_a_fake_model(tmp_path: Path) -> None:
    case = parse_case(
        {
            "version": 1,
            "id": "words",
            "title": "t",
            "language": "python",
            "command": "python3 wordtool.py",
            "spec": yaml.safe_load((FIXTURES / "cli-tool.yaml").read_text()),
            "checks": [
                {
                    "id": "four",
                    "feature": "f1",
                    "steps": [
                        {
                            "run": {"args": "${tmp}/a.txt", "files": {"a.txt": "a b\nc d"}},
                            "expect": {"exit": 0, "stdout": "4"},
                        }
                    ],
                },
                {
                    "id": "missing",
                    "feature": "f2",
                    "steps": [
                        {
                            "run": {"args": "none.txt"},
                            "expect": {"exit": 2, "stderr_contains": ["no such file"]},
                        }
                    ],
                },
            ],
        }
    )
    with FakeModel(CLI) as fake:

        def settings() -> Any:
            s = settings_for(fake.url)
            s.knowledge = {**s.knowledge, "enabled": False}
            s.raw["cascade"] = {
                **s.raw["cascade"],
                "privacy": {"manifest": str(tmp_path / "none.jsonl")},
            }
            return s

        r = one(
            tmp_path,
            lambda argv: generate.run_new(argv, settings),
            case,
            model="gate-code-fast",
            probes=True,
        )
        assert not fake.rag_bodies  # the settings reach the local agents
    assert r["error"] == "" and r["passed"], r
    assert (r["own_rate"], r["gap"], r["rebuild"]["ok"]) == (1.0, 0.0, True)
    assert r["generation"]["stage_reached"] == "docs"
    assert r["generation"]["supervisor_calls"] == 0
    # the fake's smoke test only looks at the exit code, its acceptance tests at the output
    assert probes(r) == {"fails": "noticed", "silent": "noticed"}


# -- runs and the report --------------------------------------------------------------------------


def test_a_run_of_the_benchmark_gets_no_variable_of_the_shell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    s = settings_for("http://127.0.0.1:9")
    s.raw["new"] = {"setup": {"pass_env": ["PGUSER"], "timeout_s": 7}}
    seen: list[Any] = []

    def run(self: new_cli.NewCommand) -> None:
        seen.append(self.cfg.setup)
        raise new_cli.Usage("enough")

    monkeypatch.setattr(new_cli.NewCommand, "run", run)
    argv = [str(tmp_path / "p"), "--spec", "x.yaml", "--output", "json"]
    assert generate.run_new(argv, lambda: s)["error"] == "enough"
    assert seen[0].pass_env == [] and seen[0].timeout_s == 7
    assert s.raw["new"]["setup"]["pass_env"] == ["PGUSER"]  # the caller's stay as they are


def rows(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **kw: Any) -> list[dict[str, Any]]:
    made = {
        "hidden_rate": 0.5,
        "own_rate": 1.0,
        "gap": 0.5,
        "score": 0.5,
        "passed": False,
        "error": "",
        "generation": generate.of_generation({"stages": [{"name": "init", "status": "ok"}]}),
        "rebuild": {"ok": True},
        "probes": [
            {"probe": "fails", "outcome": "noticed", "why": ""},
            {"probe": "silent", "outcome": "not_reached", "why": "nobody ran it"},
        ],
    }
    monkeypatch.setattr(generate, "run_case", lambda *_a: dict(made))
    out = []
    for rep in (1, 2):
        made["hidden_rate"] = rep / 2
        p = generate.run_cases(
            [parse_case(CASE)],
            options(repeat=rep),
            lambda _a: {},
            work=tmp_path / "w",
            out_dir=tmp_path / "runs",
            **kw,
        )
        out.append(json.loads(p.read_text()))
        assert p.with_suffix(".md").read_text().startswith("# Generation benchmark")
    return out


def test_result_file_and_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    docs = rows(tmp_path, monkeypatch)
    d = docs[0]
    assert (d["set"], d["arm"], d["repeat"], d["complete"]) == ("generate", "fast+new-local", 1, 1)
    assert d["summary"]["all"]["n"] == 1 and "generate/hidden" in d["summary"]
    assert "lock_id" not in d
    paths = [str(p) for p in sorted((tmp_path / "runs").glob("*.json"))]
    assert cli.main(["report", *paths]) == 0
    text = capsys.readouterr().out
    assert "Code eval summary" not in text and "Not comparable" not in text
    (line,) = [x for x in text.splitlines() if x.startswith("| fast")]
    assert "| echo | 2 | 0.75 [0.50–1.00] | 1.00 | +0.50 |" in line
    assert line.endswith("| init | 2/2 | fails: noticed; silent: not_reached |")
    assert "echo, silent: not_reached; nobody ran it" in text
    docs[1]["results"][0]["probes"][0]["outcome"] = "missed"
    assert "| fails: missed ×1, noticed ×1; silent: not_reached |" in generate.report_md(docs)
    docs[1] |= {"taskset_sha": "other", "complete": False}
    docs[1]["results"][0] |= {"hidden_rate": None, "error": "harness: x"}
    text = generate.report_md(docs)
    assert "differ in cases" in text and "Incomplete runs" in text and "harness: x" in text
    assert "1 (+1 errors)" in text


def test_the_report_shows_failures_and_single_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    docs = rows(tmp_path, monkeypatch)
    names = {"init": "ok", "setup": "ok", "judge": "failed"}
    failed = generate.of_generation(
        {
            "error": "judge: not good enough\nmore",
            "stages": [{"name": n, "status": s} for n, s in names.items()],
        }
    )
    assert (failed["stage_reached"], failed["failed_stage"]) == ("setup", "judge")
    del failed["failed_stage"]  # a result file of before
    docs[0]["results"][0]["generation"] = failed
    docs[1]["results"][0]["passed"] = True
    text = generate.report_md(docs)
    (line,) = [x for x in text.splitlines() if x.startswith("| fast")]
    assert "| echo | 2 | 0.75 [0.50–1.00] | 1.00 | +0.50 | 1/2 |" in line
    assert "| init, judge failed |" in line.replace(" ×1", "") and "single run" not in text
    assert f"{docs[0]['run_id']} echo: judge: judge: not good enough" in text and "more" not in text
    text = generate.report_md(docs[:1])
    assert "| echo | 1 (single run) |" in text and "| 0/1 |" in text and "| judge failed |" in text
    assert "A single run says little" in text


def test_a_crash_and_a_stop_keep_the_finished_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def boom(_argv: list[str]) -> dict[str, Any]:
        raise RuntimeError("bang")

    kw: dict[str, Any] = {"work": tmp_path / "w", "out_dir": tmp_path / "runs"}
    cases = [parse_case(CASE), replace(parse_case(CASE), id="second")]
    d = json.loads(generate.run_cases(cases, options(), boom, **kw).read_text())
    assert (
        d["complete"] and [r["error"] for r in d["results"]] == ["harness: RuntimeError: bang"] * 2
    )
    answers = iter(["", "a game runs"])
    p = generate.run_cases(cases, options(), boom, should_stop=lambda: next(answers), **kw)
    d = json.loads(p.read_text())
    assert (d["complete"], d["stopped"], len(d["results"])) == (False, "a game runs", 1)

    def stop(_argv: list[str]) -> dict[str, Any]:
        raise generate.Interrupted

    with pytest.raises(KeyboardInterrupt):
        generate.run_cases(cases, options(repeat=2), stop, **kw)
    (p,) = (tmp_path / "runs").glob("*-r2.json")
    assert json.loads(p.read_text())["stopped"] == "interrupted"
    assert list((tmp_path / "w").iterdir()) == []


# -- the command line -----------------------------------------------------------------------------


@needs_bwrap
def test_refusals(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LLM_GATE_EVAL_DIR", str(tmp_path / "eval"))
    monkeypatch.setenv("LLM_GATE_URL", "http://127.0.0.1:9")
    monkeypatch.setattr(generate, "run_new", lambda *_a: pytest.fail("started"))
    monkeypatch.setattr(cli, "START_WAIT_S", 1.0)

    def refused(*argv: str) -> str:
        assert cli.main(["generate", *argv]) == 2
        return capsys.readouterr().out

    text = refused("--cases", "todo-api")
    assert "--allow-setup" in text and "uv add fastapi uvicorn" in text
    assert "uv sync --locked" in text
    tool = ("--cases", "csv-sum")
    assert "refused for the privacy class 'private'" in refused(*tool, "--arms", "claude")
    assert "eval.models" in refused(*tool, "-m", "claude-opus-5-5")
    assert "does not answer" in refused(*tool)
    assert "unknown case" in refused("--cases", "nope")
    (tmp_path / ".git").mkdir()
    assert "inside a git repository" in refused(*tool)
    assert not (tmp_path / "eval").exists()


@needs_bwrap
def test_command_line_runs_every_arm_and_repeat(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("LLM_GATE_EVAL_DIR", str(tmp_path / "eval"))
    folder = tmp_path / "cases"
    folder.mkdir()
    (folder / "echo.yaml").write_text(yaml.safe_dump(CASE))
    monkeypatch.setattr(
        "llm_gate.eval.settings.generate_config",
        lambda: {"cases_dir": str(folder), "start_timeout_s": 20.0},
    )
    monkeypatch.setattr(
        "llm_gate.agent.cascade.served_models", lambda _s: ["gate-code", "gate-code-fast"]
    )
    monkeypatch.setattr(cli.shutil, "which", lambda n, **_kw: f"/usr/bin/{n}")
    seen: list[tuple[list[str], bool]] = []

    def new(argv: list[str], settings: Any) -> dict[str, Any]:
        seen.append((argv, settings().knowledge["enabled"]))
        cloud = "--local-only" not in argv
        privacy = {"class": "shareable", "source": "t", "cloud_allowed": cloud}
        return FakeNew(WORKING, privacy=privacy)(argv)

    monkeypatch.setattr(generate, "run_new", new)
    argv = ["--arms", "local", "claude", "--privacy", "shareable", "--repeats", "2"]
    assert cli.main(["generate", *argv, "--no-probes"]) == 0
    assert "gate-code-fast+new-claude | echo | 2 | 1.00" in capsys.readouterr().out
    assert len(list((tmp_path / "eval" / "runs").glob("*.json"))) == 4
    assert ["--local-only" in a for a, _ in seen] == [True, False, True, False]
    assert not any(k for _, k in seen)
    assert all(a[a.index("--privacy") + 1] == "shareable" for a, _ in seen)
    assert not (tmp_path / "eval" / "heldout.lock.json").exists()


def test_shipped_defaults_are_the_code_defaults() -> None:
    from llm_gate.eval import settings

    conf = settings.generate_config()
    assert conf == settings.generate_config({}) and conf.pop("cases_dir") == ""
    assert generate.Options(**conf) == generate.Options()

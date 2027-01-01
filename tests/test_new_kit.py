# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate new`` with the judge that llm-gate writes itself (:mod:`llm_gate.agent.newjudge`):
which service shows a feature, the root makefile, and whole runs with the fake model server."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from agent_fake import FakeModel, Reply, text
from test_cascade import FakeSup, _env, settings_for  # noqa: F401 — autouse fixture
from test_judge_kit import venv
from test_ladder import rules
from test_new_project import (  # noqa: F401 — _quick_git is an autouse fixture
    API_BUILT,
    API_JUDGE,
    _quick_git,
    by_stage,
    files,
    git,
    spec_of,
    stop_at,
)
from test_new_project import generator as old_generator
from test_new_project import script as old_script
from test_node_kit import package, tool

from llm_gate.agent import judgekit, startcheck
from llm_gate.agent import setup_run as sr
from llm_gate.agent.blocked import claims_now
from llm_gate.agent.cascade import CascadeConfig, LocalWorker
from llm_gate.agent.checks import Check, CheckResult
from llm_gate.agent.docsclaims import false_claims
from llm_gate.agent.fixedtests import ports_said
from llm_gate.agent.generate import (
    NewConfig,
    Stage,
    StageError,
    describe,
    docs_problems,
    judge_gate,
    protected_paths,
    stages_done,
)
from llm_gate.agent.judgekit import HEADER, kit_for
from llm_gate.agent.ladder import LadderConfig, Task, _Run
from llm_gate.agent.newjudge import (
    NewGenerator,
    _texts,
    derived_contract,
    role_of,
    root_makefile,
    service_for,
    settings_of,
    wanted_targets,
)
from llm_gate.agent.oldtests import lost_names, unproved
from llm_gate.agent.settings import Settings
from llm_gate.agent.spec import (
    Contract,
    Feature,
    ProjectSpec,
    Service,
    SpecError,
    decided,
    parse_spec,
)
from llm_gate.agent.supervisor import Verdict

needs_node = pytest.mark.skipif(
    not (shutil.which("node") and shutil.which("npm")), reason="node and npm are not installed"
)

API = {
    "id": "api",
    "path": "api",
    "stack": "Python 3, FastAPI, pytest",
    "role": "the notes over HTTP",
}
WEB = {
    "id": "web",
    "path": "web",
    "stack": "TypeScript, React, Vite, vitest",
    "role": "the page",
    "depends_on": ["api"],
}
SPEC: dict[str, Any] = {
    "name": "notes",
    "summary": "Keeps notes. `make run` starts it.",
    "services": [WEB, API],
    "contracts": [{"path": "contracts/api.yaml", "provider": "api", "consumers": ["web"]}],
    "features": [
        {"id": "f1", "text": "a page of notes", "acceptance": ["the page shows the notes"]},
        {"id": "f2", "text": "lists them", "acceptance": ["GET /notes/3 answers 200 with a note"]},
        {
            "id": "f3",
            "text": "adds one",
            "acceptance": ["POST /notes answers 201"],
            "needs": ["f2"],
        },
    ],
    "assumptions": ["the file is named by NOTES_DB"],
    "setup": [
        {"command": "uv init --bare", "cwd": "api", "why": "x"},
        {"command": "npm create vite", "cwd": "web", "why": "x"},
    ],
}
F1, F2, F3 = (
    "acceptance/web/accept_f1.ts",
    "acceptance/api/test_f2.py",
    "acceptance/api/test_f3.py",
)
PAGE = """\
// feature f1
import { expect, test } from "vitest";
test("f1 shows the notes", () => {
  expect(1).toBe(2);
});
"""
#: Stands for vitest: a feature is there when the page names it.
VITEST = """\
case "$*" in *passWithNoTests*) echo "no tests"; exit 0;; esac
if grep -q f1 web/src/App.tsx; then echo " Tests  1 passed (1)"; exit 0; fi
echo " FAIL  ../acceptance/web/accept_f1.ts > f1 shows the notes"; echo " Tests  1 failed (1)"; exit 1"""
SERVER = """\
import http.server
import os


class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def answer(self, code):
        self.send_response(code)
        self.end_headers()

    def do_GET(self):
        self.answer(200 if "GET" in KNOWN else 404)

    def do_POST(self):
        self.answer(201 if "POST" in KNOWN else 404)


# With room for all that ask at once: one that is turned away asks again a second later.
http.server.HTTPServer.request_queue_size = 64
http.server.HTTPServer((os.environ["HOST"], int(os.environ["PORT"])), H).serve_forever()
"""


def http_test(fid: str, method: str, code: int) -> str:
    return f"""\
# feature {fid}


def test_{fid}_answers(service):
    status, _ = service.ask("{method}", "/notes")
    assert status == {code}
"""


T2, T3 = http_test("f2", "GET", 200), http_test("f3", "POST", 201)
RUN = files(**{"project.mk": ".PHONY: run\nrun:\n\techo run; sleep 60\n"})
CONTRACT = "openapi: 3.1.0\npaths: {/notes: {}}\n"
README = files(**{n: "# x\n\nRun `make check`, `make run`.\n" for n in ("README.md", "AGENTS.md")})


@pytest.fixture(autouse=True)
def _short(monkeypatch: pytest.MonkeyPatch) -> None:
    """A good start is watched to the end each time that the checks run."""
    monkeypatch.setattr(startcheck, "WAIT_S", 0.5)


#: Stands for pytest in the environment of the service, as VITEST does for vitest: a run asks
#: for its tests about a hundred times. It holds what a test wants against what the service
#: knows (see `server`), and starts neither. All that is no test file goes to the real Python.
PYTEST = """\
#!/bin/sh
for file; do :; done
app=api/api/__main__.py
known=$(grep '^KNOWN = ' $app)
case "$file" in
  acceptance/api/smoke.py) echo "2 passed in 0.01s"; exit 0;;
  acceptance/api/test__kit_requests.py) [ -n "$known" ] && { echo "2 passed in 0.01s"; exit 0; }
    echo "2 failed in 0.01s"; exit 1;;
  acceptance/api/test_*.py) ;;
  *) exec "PYTHON" "$@";;
esac
grep -q 'service.ask' "$file" || { echo "1 passed in 0.01s"; exit 0; }
got=404
case "$(grep 'service.ask' "$file")" in
  *'"GET"'*) case "$known" in *GET*) got=200;; esac;;
  *'"POST"'*) case "$known" in *POST*) got=201;; esac;;
  *'"DELETE"'*) if grep -q do_DELETE $app; then got=204; else got=501; fi;;
esac
[ -n "$known" ] || got="nothing: not built yet"
sed -n -e 's/^def \\(test_[a-z0-9_]*\\).*/\\1/p' -e 's/.*assert status == //p' "$file" | {
  bad=0
  while read -r name && read -r want; do
    [ "$got" = "$want" ] && continue
    bad=1
    echo "E   assert $got == $want"
    echo "FAILED $file::$name - assert $got == $want"
  done
  [ $bad = 0 ] && { echo "1 passed in 0.01s"; exit 0; }
  echo "1 failed in 0.01s"
  exit 1
}
"""


def python_of_api(app: Path) -> None:
    """The environment of the service; :func:`_quick_pytest` puts another one in its place."""
    venv(app, "pytest 9.0.0")


@pytest.fixture
def real_pytest() -> None:
    """For a test whose checks are to run in the real pytest, with the service started."""


@pytest.fixture(autouse=True)
def _quick_pytest(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    def quick(app: Path) -> None:
        venv(app, "pytest 9.0.0")
        (app / ".venv/bin/python").write_text(PYTEST.replace("PYTHON", sys.executable))

    if "real_pytest" not in request.fixturenames:
        monkeypatch.setattr(sys.modules[__name__], "python_of_api", quick)


def server(*known: str) -> str:
    return SERVER.replace("import os\n", f"import os\n\nKNOWN = {list(known)!r}\n")


def setup(step: Any, root: Path, cfg: Any, deadline: float) -> sr.SetupResult:
    app = root / step.cwd
    app.mkdir(parents=True, exist_ok=True)
    if step.cwd == "api":
        (app / "pyproject.toml").write_text('[project]\nname = "api"\nversion = "0"\n')
        python_of_api(app)
    else:
        (app / "src").mkdir()
        (app / "src/App.tsx").write_text("export default () => null;\n")
        (app / "package.json").write_text(
            json.dumps({"name": "web", "devDependencies": {"vitest": "1"}})
        )
        package(app, "vitest")
        tool(app, "vitest", VITEST)
    return sr.SetupResult(step.command, step.cwd, "ok", 0)


def own_settings(url: str) -> Settings:
    """The Python of :func:`setup` is the one that runs these tests. It lies outside the
    project, where the sandbox of a new project shows only what ``tool_dirs`` names."""
    s = settings_for(url)
    new = s.raw.get("new") or {}
    tools = {**(new.get("setup") or {}), "tool_dirs": [sys.prefix]}
    s.raw = {**s.raw, "new": {**new, "setup": tools}}
    return s


def generator(fake: FakeModel, tmp_path: Path, spec: ProjectSpec, **kw: Any) -> NewGenerator:
    return NewGenerator(
        tmp_path / "work" / "p",
        spec,
        kw.pop("cfg", NewConfig(judge_review=False, setup=sr.SetupConfig(sandbox=False))),
        LadderConfig(),
        CascadeConfig(
            escalate_after=1,
            max_rounds=2,
            deep_model="",
            review_sample_rate=0.0,
            privacy_manifest=str(tmp_path / "none.jsonl"),
        ),
        own_settings(fake.url),
        **{
            "worker": LocalWorker(
                settings_factory=lambda: own_settings(fake.url), session_dir=tmp_path / "sessions"
            ),
            "approved": [sr.step_key(x) for x in spec.setup],
            "supervisors": {"2": [FakeSup([])], "3": [FakeSup([])]},
            "setup_runner": setup,
            **kw,
        },
    )


#: The error of a run that :func:`built` ended: all before it went well.
BUILT = "accept: the test ends here"


def built(g: NewGenerator) -> dict[str, Any]:
    """A run as far as its build, for what the two stages after it would not change."""
    data: dict[str, Any] = stop_at(g, "accept").run().data
    return data


def one(name: str) -> str:
    return f"Write ONE file, {name}:"


def feature(fid: str) -> str:
    return f"Build ONE feature of this new project, {fid},"


JUDGE = (
    ("Write the contracts between the services", files(**{"contracts/api.yaml": CONTRACT})),
    (one(F1), files(**{F1: PAGE})),
    (one(F2), files(**{F2: T2})),
    (one(F3), files(**{F3: T3})),
)
BUILD = (
    (feature("f1"), files(**{"web/src/App.tsx": "export default () => 'f1';\n"})),
    (feature("f2"), files(**{"api/api/__main__.py": server("GET")})),
    (feature("f3"), files(**{"api/api/__main__.py": server("GET", "POST")})),
    ("Write the file project.mk", RUN),
)
DOCS = ("Write the documentation of this new project", README)


def asked(fake: FakeModel) -> list[str]:
    """The first line of every task."""
    out = []
    for b in fake.bodies:
        last = b["messages"][-1]
        if last["role"] == "user" and len(b["messages"]) == 2:
            out.append(str(last["content"]).split("\n")[0])
    return out


# -- which service shows a feature ------------------------------------------------------------------


def test_the_service_that_shows_a_feature() -> None:
    api, web = Service("api", "api", "Python, FastAPI"), Service("web", "web", "React, Vite")
    tool_ = Service("ctl", "ctl", "Go, cobra", "a command-line tool")
    assert [role_of(s) for s in (api, web, tool_)] == ["http", "page", "cli"]

    def shown(*lines: str, services: Any = (api, web, tool_), service: str = "") -> str:
        return service_for(Feature("f1", "x", list(lines), service=service), list(services))

    assert shown("POST /notes answers 201", "GET /notes answers 200") == "api"
    assert shown("Clicking the button sends POST /notes and shows the note") == "web"
    assert shown("prints the notes and exits with 0") == "ctl"
    assert shown("GET /notes answers 200", service="web") == "web"
    assert shown("it is there") == "web"  # nothing said: the one that a person sees
    assert shown("it is there", services=(api,)) == "api"


def test_the_specification_can_name_the_service() -> None:
    spec = parse_spec(SPEC)
    assert "service" not in spec.as_dict()["features"][0]
    spec.features[0].service = "web"
    assert parse_spec(spec.as_dict()).features[0].service == "web"
    spec.features[0].service = "none"
    with pytest.raises(SpecError, match="f1 names an unknown service: 'none'"):
        parse_spec(spec.as_dict())


def test_what_the_specification_says_of_settings_and_targets() -> None:
    spec = parse_spec(SPEC)
    spec.constraints = ["`make check` and `make stop` work", "make sure of NOTES_DATA_DIR"]
    assert settings_of(spec) == {
        "PORT": "port",
        "HOST": "host",
        "DATA_DIR": "dir",
        "NOTES_DATA_DIR": "dir",
        "NOTES_DB": "file",
    }
    assert wanted_targets(spec) == ["run", "stop"]


def test_a_question_that_nobody_answered_says_nothing() -> None:
    """Found in a field trial: the question "… or two ports?" made one address "any"."""
    spec = parse_spec(SPEC)
    spec.summary, spec.constraints = "Keeps notes.", ["The API serves the page on one port."]
    asked = "Should there be one address, or two ports? Is it `make up`, with NOTES_LOG_DIR?"
    spec.assumptions = [
        f"Not answered, decided by the model: {asked}",
        f"Not discussed: {asked}",
        f"Not discussed, decided by the model: {asked}",  # as an older version wrote it
        "A topic of the recipe acme was not discussed",
        "The file is notes.db.",
    ]
    assert decided(spec.assumptions) == ["The file is notes.db."]
    assert ports_said(spec, spec.services[1], _texts(spec)) == "one"
    assert wanted_targets(spec) == [] and "NOTES_LOG_DIR" not in settings_of(spec)
    told = describe(spec)
    assert "notes.db" in told and "Not answered" not in told and "not discussed" not in told
    assert len(spec.assumptions) == 5  # the person still reads them


def test_a_contract_from_the_specification() -> None:
    said = derived_contract(Contract("a.json", "api"), parse_spec(SPEC).features)
    paths = json.loads(said)["paths"]
    assert list(paths) == ["/notes/{id}", "/notes"]
    assert list(paths["/notes"]["post"]["responses"]) == ["201"]


# -- the makefiles ----------------------------------------------------------------------------------


def make(root: Path, *args: str) -> tuple[int, str]:
    r = subprocess.run(["make", *args], cwd=root, capture_output=True, text=True, check=False)
    return r.returncode, r.stdout + r.stderr


def test_the_root_makefile_runs_every_service_and_hands_on_the_rest(tmp_path: Path) -> None:
    (tmp_path / "acceptance").mkdir()
    (tmp_path / "run").mkdir()  # a folder of the same name
    mk = ".PHONY: check smoke unit acceptance\ncheck smoke unit acceptance:\n\t@echo {0} $@ $(ONLY)\n"
    bad = mk.format("a").replace("$(ONLY)\n", "$(ONLY); exit 1\n")
    (tmp_path / "acceptance/a.mk").write_text(bad)
    (tmp_path / "acceptance/b.mk").write_text(mk.format("b") + "format:\n\t@echo b format\n")
    names = ["check", "smoke", "unit", "acceptance"]
    text_ = root_makefile({"a": names, "b": [*names, "format"]}, ["run"])
    (tmp_path / "Makefile").write_text(text_)
    code, out = make(tmp_path, "check")
    assert code != 0 and "a check" in out and "b check" in out  # one that fails stops no other
    code, out = make(tmp_path, "acceptance", "ONLY=acceptance/b/x")
    assert code == 0 and "a acceptance" not in out and "b acceptance acceptance/b/x" in out
    assert "b format" in make(tmp_path, "format")[1] and "format-check" not in text_
    assert make(tmp_path, "run")[0] != 0
    (tmp_path / "project.mk").write_text(
        ".PHONY: run\nrun:\n\t@echo own $@\ndev:\n\t@echo own $@\n.IGNORE:\n"
    )
    assert "own run" in make(tmp_path, "run")[1] and "own dev" in make(tmp_path, "dev")[1]
    assert make(tmp_path, "check")[0] != 0  # what is in project.mk changes nothing for the judge
    for name in ("README.md", "AGENTS.md"):
        (tmp_path / name).write_text("`make check`, `make dev`, `make gone`\n")
    assert docs_problems(tmp_path) == [
        f"{n} names make targets that do not exist: gone" for n in ("README.md", "AGENTS.md")
    ]
    git(tmp_path, "init", "-q")
    assert false_claims(tmp_path, "README.md") == ["`make gone`: there is no such target"]


def kit(root: Path, path: str, stack: str, role: str) -> Any:
    k = kit_for(
        root, path, "x", "cli", stack=stack, role=role, settings={"PORT": "port", "HOST": "host"}
    )
    assert k is not None
    for n, t in {"acceptance/x.mk": k.makefile, **k.files, **k.skeleton}.items():
        (root / n).parent.mkdir(parents=True, exist_ok=True)
        (root / n).write_text(t)
    (root / k.test_file("hello")).write_text(k.example)
    return k


def test_a_service_over_http_that_is_not_built_fails_its_tests(tmp_path: Path) -> None:
    venv(tmp_path, "pytest 9.0.0", "ruff 0.12.0")
    k = kit(tmp_path, ".", "Python, FastAPI", "http")  # the whole project is the service
    assert "extend-exclude" in k.makefile and "/./" not in k.makefile
    assert make(tmp_path, "-f", "acceptance/x.mk", "smoke", "unit")[0] == 0
    code, out = make(tmp_path, "-f", "acceptance/x.mk", "acceptance")
    assert code != 0 and "2 failed" in out and "`python -m x` ended with 1: not built yet" in out
    (tmp_path / "x/__main__.py").write_text(server("GET"))
    (tmp_path / k.test_file("hello")).write_text(T2)
    assert make(tmp_path, "-f", "acceptance/x.mk", "acceptance")[0] == 0


@needs_node
def test_a_node_service_over_http(tmp_path: Path) -> None:
    (tmp_path / "package.json").write_text('{"name": "x", "type": "module"}')
    kit(tmp_path, ".", "Node.js, Express", "http")
    code, out = make(tmp_path, "-f", "acceptance/x.mk", "acceptance")
    assert code != 0 and "x is not up" in out and "not built yet" in out
    (tmp_path / "main.mjs").write_text(
        'import http from "node:http";\nhttp.createServer((q, r) => {\n'
        '  r.setHeader("content-type", "application/json");\n'
        '  r.end(JSON.stringify({ text: "hello Ada" }));\n'
        '}).listen(process.env.PORT, "127.0.0.1");\n'
    )
    code, out = make(tmp_path, "-f", "acceptance/x.mk", "acceptance")
    assert code == 0, out


@needs_node
def test_a_page_is_rendered_with_the_service_replaced(tmp_path: Path) -> None:
    names = ("vitest", "jsdom", "react", "@testing-library/react")
    (tmp_path / "web/src").mkdir(parents=True)
    (tmp_path / "web/src/App.jsx").write_text("export default () => null;\n")
    (tmp_path / "web/package.json").write_text(
        json.dumps({"devDependencies": dict.fromkeys(names, "1")})
    )
    for n in names:
        package(tmp_path / "web", n)
    k = kit(tmp_path, "web", "React, Vite", "page")
    assert k.test_file("f1") == "acceptance/x/accept_f1.tsx"
    assert 'vi.stubGlobal("fetch"' in k.example and "../../web/src/App.jsx" in k.example
    config = k.files["acceptance/x/vitest.config.mjs"]
    assert 'environment: kept.environment ?? "jsdom"' in config
    assert "testTimeout: 30000" in config
    module = kit_for(tmp_path, "web", "x", "web")  # the same folder for `llm-gate add`
    assert module and module.pattern.endswith(".ts")
    assert "unstubGlobals: true" not in str(module.files)


@pytest.mark.skipif(shutil.which("timeout") is None, reason="no timeout of the coreutils")
def test_a_test_that_hangs_is_stopped_and_the_others_run(tmp_path: Path) -> None:
    venv(tmp_path, "pytest 9.0.0")
    k = kit(tmp_path, ".", "Python", "other")
    mk = tmp_path / "acceptance/x.mk"
    assert "$(LIMIT) 120" in k.makefile
    mk.write_text(k.makefile.replace("$(LIMIT) 120", "$(LIMIT) 3"))
    slow = "import time\n\n\ndef test_a():\n    time.sleep(60)\n"
    (tmp_path / "acceptance/x/test_a.py").write_text(slow)
    code, out = make(tmp_path, "-f", "acceptance/x.mk", "acceptance")
    assert code != 0 and "acceptance/x/test_a.py: stopped after" in out and "1 failed" in out


def test_pytest_timeout_is_used_where_it_is_installed(tmp_path: Path) -> None:
    venv(tmp_path, "pytest 9.0.0", "pytest_timeout 2.4.0")
    made = kit(tmp_path, ".", "Python", "other").makefile
    assert "--timeout=60" in made and "LIMIT" not in made.partition("\nacceptance:\n")[2]


@pytest.mark.skipif(shutil.which("timeout") is None, reason="no timeout of the coreutils")
def test_an_import_that_hangs_stops_smoke_and_unit(tmp_path: Path) -> None:
    """pytest-timeout is no help there: it bounds a test, not the loading of its file."""
    venv(tmp_path, "pytest 9.0.0", "pytest_timeout 2.4.0")
    made = kit(tmp_path, ".", "Python", "other").makefile
    (tmp_path / "acceptance/x.mk").write_text(re.sub(r"\$\(LIMIT\) \d+", "$(LIMIT) 3", made))
    starts = "import time\n\ntime.sleep(60)\n"
    (tmp_path / "x/__init__.py").write_text(starts)
    (tmp_path / "tests").mkdir()
    (tmp_path / "tests/test_a.py").write_text(f"{starts}\n\ndef test_a():\n    pass\n")
    for target in ("smoke", "unit"):
        code, out = make(tmp_path, "-f", "acceptance/x.mk", target)
        assert code != 0 and f"{target}: stopped after" in out, out


# -- whole runs -------------------------------------------------------------------------------------


@needs_node
def test_two_services_from_start_to_end(tmp_path: Path) -> None:
    spec = parse_spec(SPEC)
    with FakeModel(rules(*JUDGE, *BUILD, DOCS)) as fake:
        r = generator(fake, tmp_path, spec).run().data
        first, told = asked(fake), "\n".join(str(b["messages"]) for b in fake.bodies)
    root = tmp_path / "work/p"
    assert r["error"] == "", r["error"]
    assert stages_done(root)[-1] == "docs"
    # Every task of the run: no model was asked for a makefile, a smoke test or a split.
    starts = [
        "Write the contracts between the services",
        *(one(f) for f in (F1, F2, F3)),
        *(feature(f) for f in ("f2", "f3", "f1")),
        "The features of this new project are built. See to it",
        "Write the file project.mk",
        "Write the documentation",
    ]
    assert len(first) == len(starts), first
    assert all(a.startswith(b) for a, b in zip(first, starts, strict=True)), first
    assert "You split a job into tasks" not in told
    for name in ("Makefile", "acceptance/api.mk", "acceptance/web.mk"):
        assert git(root, "log", "--format=%s", "--", name).split("\n")[0] == "llm-gate new: judge"
        assert (root / name).read_text().startswith(HEADER)
    build = r["stages"][3]
    ids = [(t["id"], t["status"]) for t in build["tasks"]]
    assert ids == [
        *((f, "ok") for f in ("f2", "f3", "f1")),
        ("kit.requests.api", "no_change"),  # the service stood them already
        ("project.mk", "ok"),
    ]
    assert any("web and api fit together: web is not built with vite" in n for n in r["notices"])
    assert any("f1 in web, f2 in api, f3 in api" in n for n in r["notices"]), r["notices"]
    assert "NOTES_DB (a file for its data" in told
    assert make(root, "acceptance")[0] == 0 and "echo run" in make(root, "-n", "run")[1]


def pieces(root: Path) -> list[str]:
    """The commits of the build, the first one first: the piece, and its review."""
    keys = ("llm-gate-piece", "llm-gate-review")
    fmt = " ".join(f"%(trailers:key={k},valueonly,separator=)" for k in keys)
    rows = git(root, "log", "--reverse", f"--format={fmt}", "--grep=^llm-gate-part: build$")
    return str(rows).splitlines()


GREEN = "# feature {0}\n\n\ndef test_{0}_answers(service):\n    assert True\n"


@needs_node
def test_a_feature_without_a_test_does_not_stop_the_others(tmp_path: Path) -> None:
    spec, root = parse_spec(SPEC), tmp_path / "work/p"
    bad = (one(F1), files(**{F1: PAGE + "// more\n" * 160}))
    with FakeModel(rules(bad, *JUDGE, *BUILD, DOCS)) as fake:
        for kw in ({}, {"approved": []}):  # --resume asks again, and is no better
            fake.bodies.clear()
            r = generator(fake, tmp_path, spec, **kw).run().data
            assert (r["status"], r["exit_code"], by_stage(r)["build"]) == ("failed", 1, "failed")
            assert "feature f1 has no acceptance test" in r["error"], r["error"]
            assert "it has 165 lines; at most 120" in r["error"] and "f2" not in r["error"]
            assert len([t for t in asked(fake) if t.startswith(one(F1))]) == 2
            assert not [t for t in asked(fake) if "project.mk" in t or "See to it" in t]
            assert [p.split()[0] for p in pieces(root)] == ["f2", "f3"]
            assert stages_done(root)[-1] == "judge" and git(root, "status", "--porcelain") == ""
            if not kw:
                assert r["stages"][2]["detail"].startswith("no test for f1;"), r["stages"][2]
        fake.bodies.clear()
        fake.script = rules(*JUDGE, *BUILD, DOCS)
        r = built(generator(fake, tmp_path, spec, approved=[]))
        again = asked(fake)
    assert r["error"] == BUILT and stages_done(root)[-1] == "build", r["error"]
    assert again[0].startswith(one(F1)) and again[1].startswith(feature("f1")), again
    assert not [t for t in again if feature("f2") in t or feature("f3") in t]
    assert git(root, "log", "--format=%s", "--", F1).strip() == (
        "llm-gate new: acceptance tests that were missing"
    )


def test_what_needs_a_feature_without_a_test_waits(tmp_path: Path) -> None:
    more = {"id": "f4", "text": "x", "acceptance": ["DELETE /notes answers 204"]}
    spec = api_only(features=[*SPEC["features"][1:], more])
    script = rules(
        (one(F2), files(**{F2: GREEN.format("f2")})),
        *JUDGE[2:],
        (one(F4), files(**{F4: http_test("f4", "DELETE", 204)})),
        (feature("f4"), text("I cannot.")),
        *BUILD,
    )
    with FakeModel(script) as fake:
        g = generator(fake, tmp_path, spec)
        r = g.run().data
        built = [t for t in asked(fake) if t.startswith("Build ONE")]
    # The piece that is red and the feature without a test are both named.
    assert built and all(feature("f4") in t for t in built), built
    assert "the piece f4 is not done" in r["error"], r["error"]
    assert "feature f2 has no acceptance test" in r["error"]
    assert "not built before that: f3" in r["error"]
    # A file that an interrupted run left is looked at before anybody builds against it.
    (g.root / F2).write_text(GREEN.format("f2"))
    with FakeModel(script) as fake:
        r = generator(fake, tmp_path, spec, approved=[]).run().data
        assert asked(fake)[0].startswith(one(F2)) and "f2 has no acceptance test" in r["error"]


def test_a_feature_whose_writer_answers_nothing_waits(tmp_path: Path) -> None:
    more = {"id": "f4", "text": "x", "acceptance": ["DELETE /notes answers 204"]}
    spec = api_only(features=[*SPEC["features"][1:], more])
    script = rules(
        ("Your last reply was empty", Reply()),
        (one(F2), Reply()),
        *JUDGE[2:],
        (one(F4), files(**{F4: http_test("f4", "DELETE", 204)})),
        (feature("f4"), files(**{"api/api/__main__.py": server("DELETE")})),
        *BUILD,
    )
    with FakeModel(script) as fake:
        g = generator(fake, tmp_path, spec)
        r = g.run().data
        got = asked(fake)
    assert sum(t.startswith(one(F2)) for t in got) == 2
    judge = next(s for s in r["stages"] if s["name"] == "judge")
    assert judge["status"] != "failed" and "no test for f2" in judge["detail"], judge
    assert [t for t in got if t.startswith("Build ONE")], got
    assert r["error"].startswith("build:"), r["error"]
    assert "feature f2 has no acceptance test" in r["error"]
    assert "its writer answered nothing, twice" in r["error"]


def test_no_feature_with_a_test_fails_the_judge(tmp_path: Path) -> None:
    bad = [(one(f), files(**{f: GREEN.format(i)})) for f, i in ((F2, "f2"), (F3, "f3"))]
    with FakeModel(rules(*bad, *BUILD)) as fake:
        r = generator(fake, tmp_path, api_only()).run().data
        assert not [t for t in asked(fake) if t.startswith("Build ONE")]
    assert r["error"].startswith("judge: the judge is not good enough"), r["error"]
    assert "feature f2 has no" in r["error"] and "feature f3 has no" in r["error"]
    assert stages_done(tmp_path / "work/p")[-1] == "setup"


def two_levels(g: NewGenerator) -> NewGenerator:
    """The first try of a piece ends before its cascade climbs."""
    g.cascade_cfg = replace(g.cascade_cfg, deep_model="gate-code", escalate_after=2, max_rounds=2)
    return g


def test_a_red_piece_is_built_again_at_the_next_level(tmp_path: Path) -> None:
    script = rules(*JUDGE[2:], *BUILD, DOCS)
    wrong = files(**{"api/api/__main__.py": server("GET", "PUT")})

    def pick(body: dict[str, Any], n: int) -> Reply:
        last, fast = body["messages"][-1], body["model"] != "gate-code"
        mine = last["role"] == "user" and feature("f3") in str(last["content"])
        reply: Reply = wrong if mine and fast else script(body, n)
        return reply

    said: list[str] = []
    with FakeModel(pick) as fake:
        r = built(two_levels(generator(fake, tmp_path, api_only(), say=said.append)))
        tries = [
            (b["model"], fid)
            for b in fake.bodies
            for fid in ("f2", "f3")
            if len(b["messages"]) == 2 and feature(fid) in str(b["messages"][1]["content"])
        ]
    assert r["error"] == BUILT, r["error"]
    assert [m == "gate-code" for m, _ in tries] == [False, False, True]
    assert [fid for _, fid in tries] == ["f2", "f3", "f3"]
    done = [p.split()[0] for p in pieces(tmp_path / "work/p")]
    assert done == ["f2", "f3", "kit.requests.api", "project.mk"]
    assert "      build: f3 is red at level 1, built again at level 1b" in said
    assert "      build: f3 is green at level 1b" in said


@pytest.mark.parametrize("local", [True, False])
def test_what_needs_a_red_piece_is_skipped_and_the_rest_is_built(
    tmp_path: Path, local: bool
) -> None:
    f4 = {"id": "f4", "text": "x", "acceptance": ["DELETE /notes answers 204"]}  # needs none

    def builds(fid: str, *known: str) -> tuple[str, Reply]:
        code = server(*known).replace("    def do_GET", DELETE)
        return feature(fid), files(**{"api/api/__main__.py": code})

    judge = (*JUDGE[2:], (one(F4), files(**{F4: http_test("f4", "DELETE", 204)})))
    red = (feature("f2"), files(**{"api/api/__main__.py": server("PUT")}))
    paid = {"2": [FakeSup([])], "3": [FakeSup([])]}
    spec = api_only(privacy="shareable", features=[*SPEC["features"][1:], f4])
    kw: dict[str, Any] = {"confirmed": True, "supervisors": paid, "local_only": local}
    with FakeModel(rules(*judge, red, builds("f4"), DOCS)) as fake:
        r = two_levels(generator(fake, tmp_path, spec, **kw)).run().data
        root = tmp_path / "work/p"
        kept = sorted((root / ".git/llm-gate").glob("build_f2-*.diff"))
        # Two tries in each of the two passes, and one row for them all.
        assert len(kept) == 4 and all(str(k) in r["error"] for k in kept), r["error"]
        assert r["error"].count("the piece f2 is not done") == 1 and not tries(r, "f3")
        up = "1, 1b" if local else "1, 2"
        for said in (
            f"the piece f2 is not done (levels tried: {up}; again after the others: {up})",
            f"ONLY={F2}`",
            "the piece f3 was not started: needs f2",
            "the piece project.mk was not started: needs f2, f3",
            "built and committed: f4, kit.requests.api",
            "--resume goes on with f2",
        ):
            assert r["error"].count(said) == 1, r["error"]
        assert [p.split()[0] for p in pieces(root)] == ["f4", "kit.requests.api"]
        assert git(root, "status", "--porcelain") == "" and by_stage(r)["build"] == "failed"
        assert stages_done(root)[-1] == "judge"
        # Claude is reached as the cascade always did, and never with --local-only.
        assert bool(paid["2"][0].calls) != local and not (local and paid["3"][0].calls)
        if not local:
            return  # --resume knows no difference
        fake.bodies.clear()
        fake.script = rules(
            *judge, builds("f2", "GET"), builds("f3", "GET", "POST"), BUILD[3], DOCS
        )
        r = built(generator(fake, tmp_path, spec, **kw, approved=[]))
        again = asked(fake)
    assert r["error"] == BUILT and by_stage(r)["build"] == "unreviewed", r
    assert again[0].startswith(feature("f2")) and not [t for t in again if feature("f4") in t]
    assert len([t for t in again if "project.mk" in t]) == 1


def test_an_interrupt_keeps_the_pieces_before_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real = _Run.integrate

    def stop(self: _Run, task: Any, *args: Any) -> Any:
        if task.id == "f3":
            raise KeyboardInterrupt
        return real(self, task, *args)

    root = tmp_path / "work/p"
    with FakeModel(rules(*JUDGE[2:], *BUILD, DOCS)) as fake:
        with monkeypatch.context() as m:
            m.setattr(_Run, "integrate", stop)
            with pytest.raises(KeyboardInterrupt):
                generator(fake, tmp_path, api_only()).run()
        assert pieces(root) == ["f2 missing"] and git(root, "status", "--porcelain") == ""
        g = generator(fake, tmp_path, api_only(), approved=[])
        assert g.tasks_left()[0].id == "f3"
        # The time of the run, too: the next piece is not started.
        g.deadline = 0.0
        with pytest.raises(
            StageError,
            match=r"f3 was not started: new.max_time_s(?s:.*)its time went to: .*build \d+ min",
        ):
            g.build_once(Stage("build"))


@pytest.mark.parametrize("missing", [False, True])
def test_every_piece_has_its_own_review(tmp_path: Path, missing: bool) -> None:
    def look(request: Any) -> Verdict:
        if "The tasks:" in request.task:
            assert request.task.count("\n## ") == 1  # one piece, and not the whole build
        gone = missing and "## f2:" in request.task
        return Verdict("error", detail="away") if gone else Verdict("approve")

    top = FakeSup([look] * 20)
    with FakeModel(rules(*JUDGE[2:], *BUILD, DOCS)) as fake:
        g = generator(
            *(fake, tmp_path, api_only(privacy="shareable")),
            confirmed=True,
            supervisors={"2": [FakeSup([])], "3": [top]},
        )
        g.cascade_cfg = replace(g.cascade_cfg, review_lines=1)
        r = built(g)
    assert r["error"] == BUILT, r["error"]
    assert pieces(g.root)[:2] == [f"f2 {'missing' if missing else 'done'}", "f3 done"]
    assert by_stage(r)["build"] == ("unreviewed" if missing else "ok"), r["stages"][3]
    assert g.not_reviewed() == (["f2"] if missing else [])


# -- the second pass, and checks that are red before any work ------------------------------------


def alone(*ids: str) -> ProjectSpec:
    """Features that need no other, as far as the specification says."""
    texts = {"f2": "GET /notes/3 answers 200 with a note", "f3": "POST /notes answers 201"}
    rows = [{"id": i, "text": i, "acceptance": [texts[i]]} for i in ids]
    return api_only(features=rows)


def test_a_piece_that_needed_a_later_one_is_built_in_the_second_pass(tmp_path: Path) -> None:
    """And the target that starts the project, which waits for every feature, comes after it."""
    app = tmp_path / "work/p/api/api/__main__.py"
    said: list[str] = []
    only_post = (feature("f3"), files(**{"api/api/__main__.py": server("POST")}))
    script = rules(*JUDGE[2:], only_post, BUILD[3], DOCS)

    def pick(body: dict[str, Any], n: int) -> Reply:
        last = body["messages"][-1]
        if last["role"] != "user" or feature("f2") not in str(last["content"]):
            reply: Reply = script(body, n)
            return reply
        there = app.is_file() and "'POST'" in app.read_text()  # f3 is built
        return files(**{"api/api/__main__.py": server("GET", "POST") if there else server("PUT")})

    with FakeModel(pick) as fake:
        r = built(generator(fake, tmp_path, alone("f2", "f3"), say=said.append))
    assert r["error"] == BUILT and by_stage(r)["build"] == "unreviewed", r["error"]
    done = [p.split()[0] for p in pieces(tmp_path / "work/p")]
    assert done == ["f3", "kit.requests.api", "f2", "project.mk"]
    # What belongs to no feature is told which ones are missing when it is built, and only then.
    kits = [str(b["messages"][-1]["content"]) for b in fake.bodies]
    (beside,) = {x.split("\n")[0] for x in kits if "See to it that this holds as well" in x}
    assert "these are not built, and they are no part of this task: f2. The others are" in beside
    (last,) = {x for x in kits if x.startswith("Write the file project.mk")}
    assert "The features of this new project are built." in last
    assert [len(tries(r, x)) for x in ("f2", "f3", "project.mk")] == [2, 1, 1]
    assert said.count("      build: f2 is tried again after the others") == 1


def pieces_with(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    green: set[str],
    late: bool = False,
    mends: bool = False,
) -> tuple[list[str], str]:
    """The pieces that :meth:`build_once` starts when only ``green`` end well, and its error.
    ``late``: the time is over after the last one of the first pass. ``mends``: a second try
    ends well."""
    with FakeModel(rules(*JUDGE[2:], *BUILD, DOCS)) as fake:
        g = generator(fake, tmp_path, alone("f2", "f3"))
        started: list[str] = []
        tasks = [Task(id=x, title=x, instruction=x) for x in ("a", "b", "c")]
        tasks[1] = replace(tasks[1], depends_on=["a"])

        def build(t: Task, *_: Any) -> tuple[dict[str, Any], str]:
            started.append(t.id)
            if late and t.id == "c":
                g.deadline = 0.0
            ok = t.id in green or (mends and started.count(t.id) == 2)
            return {"status": "failed", "stop_reason": "x"}, "" if ok else f"{t.id} red"

        monkeypatch.setattr(g, "by_feature", lambda: True)
        monkeypatch.setattr(g, "tasks_left", lambda: tasks)
        monkeypatch.setattr(g, "build_piece", build)
        monkeypatch.setattr(g, "commit_piece", lambda *_: None)
        return started, str(g.build_once(Stage("build")).get("error", ""))


def test_when_there_is_a_second_pass(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Nothing was built after the red one: nothing has changed for it.
    assert pieces_with(tmp_path, monkeypatch, {"a", "b"})[0] == ["a", "b", "c"]
    assert pieces_with(tmp_path, monkeypatch, set())[0] == ["a", "c"]
    # One more pass and no third one; what needs a red piece is not started in it either.
    started, error = pieces_with(tmp_path, monkeypatch, {"c"})
    assert started == ["a", "c", "a"] and error.count("a red") == 1
    assert error.count("the piece b was not started: needs a") == 1
    # What was skipped is built there, once what it needs is.
    assert pieces_with(tmp_path, monkeypatch, {"b", "c"}, mends=True) == (["a", "c", "a", "b"], "")
    # Without time there is none, and the error still says what was red.
    started, error = pieces_with(tmp_path, monkeypatch, {"c"}, late=True)
    assert started == ["a", "c"] and "a red" in error and "b was not started: " in error


@pytest.mark.parametrize("after", [False, True])
def test_checks_that_are_red_before_any_work_stop_the_build_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, after: bool
) -> None:
    """``after``: they turn red when a piece is committed, so it is no matter of the start."""
    said: list[str] = []
    with FakeModel(rules(*JUDGE[2:], *BUILD, DOCS)) as fake:
        g = two_levels(generator(fake, tmp_path, alone("f2", "f3"), say=said.append))
        build, commit = g.stage_build, g.commit_piece

        def spoil() -> None:
            g.write_checks([Check("smoke", "make no-such-tool")])
            git(g.root, "commit", "-qam", "x")

        def build_red(stage: Stage) -> None:
            spoil()
            build(stage)

        def commit_red(*args: Any) -> None:
            commit(*args)
            spoil()

        if after:
            monkeypatch.setattr(g, "commit_piece", commit_red)
        else:
            monkeypatch.setattr(g, "stage_build", build_red)
        ladders: list[str] = []
        real = g.ladder

        def ladder(job: str, *args: Any, **kw: Any) -> dict[str, Any]:
            ladders.append(kw["tasks"][0].id)
            return real(job, *args, **kw)

        monkeypatch.setattr(g, "ladder", ladder)
        r = g.run().data
    assert by_stage(r)["build"] == "failed"
    whole = "the project's checks do not pass before any work"
    if after:
        assert ladders[:3] == ["f2", "f3", "kit.requests.api"] and whole not in r["error"]
        assert "the piece f3 is not done" in r["error"]
        return
    assert ladders == ["f2"] and pieces(g.root) == []
    assert r["error"].count(whole) == 1 and "not a fault of a piece" in r["error"], r["error"]
    assert "no-such-tool" in r["error"] and "the piece" not in r["error"]
    assert not [x for x in said if "f3" in x and "build:" in x]


@pytest.mark.parametrize("after", [False, True])
def test_checks_that_fail_only_where_a_piece_is_built_stop_the_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, after: bool
) -> None:
    """``after``: that begins once a piece is committed, and is seen after the next red one."""
    with FakeModel(rules(*JUDGE[2:], *BUILD, DOCS)) as fake:
        g = two_levels(generator(fake, tmp_path, alone("f2", "f3")))
        build, commit, real = g.stage_build, g.commit_piece, g.ladder

        def spoil() -> None:
            there = "\t@case $(CURDIR) in *cascade-*) echo no-such-link; exit 1;; esac\n"
            with (g.root / "Makefile").open("a") as f:
                f.write(f"\ncheck: there\nthere:\n{there}")
            git(g.root, "commit", "-qam", "x")

        def build_red(stage: Stage) -> None:
            if not after:
                spoil()
            build(stage)

        def commit_red(*args: Any) -> None:
            commit(*args)
            if after:
                spoil()

        ladders: list[tuple[str, int, int]] = []

        def ladder(job: str, *args: Any, **kw: Any) -> dict[str, Any]:
            res = real(job, *args, **kw)
            tried = sum("in a task's worktree" in h["detail"] for h in res["levels"])
            ladders.append((kw["tasks"][0].id, tried, res["rounds"]))
            return res

        monkeypatch.setattr(g, "commit_piece", commit_red)
        monkeypatch.setattr(g, "stage_build", build_red)
        monkeypatch.setattr(g, "ladder", ladder)
        r = g.run().data
    assert by_stage(r)["build"] == "failed"
    assert r["error"].count("fail in the worktree of a task: ") == 1, r["error"]
    assert "not a fault of a piece" in r["error"] and "no-such-link" in r["error"]
    if after:  # tried once for the run, and again only after a red piece
        assert [x[:2] for x in ladders[:2]] == [("f2", 1), ("f3", 0)]
    assert ladders[-1][1:] == (1, 0) and len(ladders) == (3 if after else 1), ladders


# -- a piece whose builder calls a test wrong ---------------------------------------------------

F4 = "acceptance/api/test_f4.py"
DELETE = "    def do_DELETE(self):\n        self.answer(204)\n\n    def do_GET"
CLAIM = f"WRONG TEST: {F3}::test_f3_answers — the specification says 201"


def claimed(
    tmp_path: Path,
    mode: str,
    judge: Reply,
    by: str = "f3",
    claim: str = CLAIM,
    deep: bool = True,
    unit: str = "",
    told: list[str] | None = None,
) -> tuple[dict[str, Any], list[str], list[str]]:
    """f2, f3 and f4, each behind the one before it. The test of f3 is wrong, and the builder
    of ``by`` says ``claim``. The result, what was said and the first line of every task.
    ``unit``: the test of f3 is right, its builder writes this unit test and says ``claim`` after
    every round. ``told``: gets what the workers were told."""
    f4 = {"id": "f4", "text": "x", "acceptance": ["DELETE /notes answers 204"], "needs": ["f3"]}
    all_three = server("GET", "POST").replace("    def do_GET", DELETE)
    f3 = {"api/api/__main__.py": server("GET", "POST")}
    script = rules(
        (one(F3), files(**{F3: T3 if unit else http_test("f3", "POST", 299)})),
        *JUDGE[2:],
        (one(F4), files(**{F4: http_test("f4", "DELETE", 204)})),
        ("You are the judge, not the builder", judge),
        *([(feature("f3"), files(**{**f3, "api/tests/test_mine.py": unit}))] if unit else []),
        *BUILD,
        (feature("f4"), files(**{"api/api/__main__.py": all_three})),
        DOCS,
    )

    def pick(body: dict[str, Any], n: int) -> Reply:
        reply: Reply = script(body, n)
        if told is not None and body["messages"][-1]["role"] == "user":
            told.append(str(body["messages"][-1]["content"]))
        mine = feature(by) in str(body["messages"][1]["content"])
        ends = ("Done.", "Nothing to do.") if unit else ("Done.",)
        return text(claim) if mine and reply.text in ends else reply

    said: list[str] = []
    cfg = NewConfig(judge_review=False, repair_tests=mode, setup=sr.SetupConfig(sandbox=False))
    spec = api_only(features=[*SPEC["features"][1:], f4])
    with FakeModel(pick) as fake:
        g = generator(fake, tmp_path, spec, cfg=cfg, say=said.append)
        if deep:
            two_levels(g)
        g.cascade_cfg = replace(g.cascade_cfg, escalate_after=2)
        return built(g), said, asked(fake)


def tries(r: dict[str, Any], fid: str) -> list[tuple[str, int]]:
    """The highest level and the rounds of every try at a piece."""
    return [(t["highest_level"], t["rounds"]) for t in r["stages"][3]["tasks"] if t["id"] == fid]


def judged(first: list[str]) -> int:
    return sum(x.startswith("The features of this new project are not built yet") for x in first)


def test_a_test_called_wrong_is_corrected_before_the_next_piece(tmp_path: Path) -> None:
    r, said, first = claimed(tmp_path, "local", files(**{F3: T3}))
    root = tmp_path / "work/p"
    assert r["error"] == BUILT and judged(first) == 1, r["error"]
    # The claim ends the first try after its first round, and the second is no higher one.
    assert tries(r, "f3") == [("1", 1), ("1", 1)]
    assert "      build: the test of f3 was corrected, f3 is built again" in said
    assert not [x for x in said if "built again at level" in x or "not started" in x]
    done = [p.split()[0] for p in pieces(root)]
    assert done == ["f2", "f3", "f4", "kit.requests.api", "project.mk"]
    subjects = git(root, "log", "--reverse", "--format=%s").splitlines()
    at = subjects.index("llm-gate new: acceptance tests corrected")
    assert [x.rpartition(" ")[2] for x in subjects[at - 1 : at + 2 : 2]] == ["f2", "f3"]
    assert [(x["test"], x["verdict"]) for x in r["stages"][3]["repairs"]] == [
        ("test_f3_answers", "corrected")
    ]
    assert (root / F3).read_text() == T3


@pytest.mark.parametrize("deep", [True, False])
def test_a_test_that_the_judge_keeps_leaves_the_piece_its_tries(tmp_path: Path, deep: bool) -> None:
    kept = text(f"TEST {F3}::test_f3_answers — kept — it says 299")
    r, _, first = claimed(tmp_path, "local", kept, deep=deep)
    assert judged(first) == 1 and by_stage(r)["build"] == "failed"
    # Without a higher level the one that the claim cut short gets its rounds.
    # The second pass starts as the first one, and no judge is asked again.
    last = [("1", 2), ("1b", 2)] if deep else [("1", 2)]
    assert tries(r, "f3") == [("1", 1), last[-1], *last]
    up = "1, 1b" if deep else "1"
    assert f"f3 is not done (levels tried: {up}; again after the others: {up})" in r["error"]
    assert "the piece f4 was not started: needs f3" in r["error"]
    assert any("Not corrected: the judge keeps them all" in n for n in r["notices"])


def test_another_claim_of_the_same_builder_is_judged_too(tmp_path: Path) -> None:
    """It calls one test wrong, which is kept, then the next one, which is corrected. When it goes on
    so, the error says why nobody looked at the last one."""
    named = [f"test_f3_{x}" for x in ("answers", "b", "c")]
    wrong = http_test("f3", "POST", 299)
    first, *more = (wrong.replace("test_f3_answers", n) for n in named)
    several, right = first + "".join(more), first + more[0].replace("299", "201") + more[1]
    asks: list[str] = []
    script = rules((one(F3), files(**{F3: several})), *JUDGE[2:], *BUILD, DOCS)

    def pick(body: dict[str, Any], n: int) -> Reply:
        job, last = str(body["messages"][1]["content"]), body["messages"][-1]
        if "You are the judge, not the builder" in job:
            if len(body["messages"]) == 2:
                asks.append(job.split("What the builders say:")[1])
                if len(asks) == 2:
                    return files(**{F3: right})
            return text("\n".join(f"TEST {F3}::{x} — kept — it says 299" for x in named))
        reply: Reply = script(body, n)
        if feature("f3") in job and last["role"] != "user":
            return text(f"WRONG TEST: {F3}::{named[min(len(asks), 2)]} — it says 201")
        return reply

    cfg = NewConfig(judge_review=False, repair_tests="local", setup=sr.SetupConfig(sandbox=False))
    with FakeModel(pick) as fake:
        r = built(generator(fake, tmp_path, alone("f2", "f3"), cfg=cfg))
    verdicts = [(x["test"], x["verdict"]) for x in r["stages"][3]["repairs"]]
    assert verdicts[:2] == [("test_f3_answers", "kept"), ("test_f3_b", "corrected")], verdicts
    head = r["error"].removeprefix("build: ").splitlines()[0]
    assert "::test_f3_b" in asks[1] and "::test_f3_c" in head, r["error"]
    assert "while it was built: a judge was asked 2 times, the most in one run" in head


@pytest.mark.parametrize("mode", ["off", "supervised"])
def test_a_claim_that_no_judge_may_look_at_ends_no_try(tmp_path: Path, mode: str) -> None:
    r, _, first = claimed(tmp_path, mode, text("never"))
    assert judged(first) == 0 and tries(r, "f3") == [("1", 2), ("1b", 2)] * 2
    assert "the piece f4 was not started: needs f3" in r["error"]
    if mode == "off":
        test = "acceptance/api/test_f3.py::test_f3"
        assert f"its builder calls this test wrong ({test}" in r["error"]
        assert "new.repair_tests is `off`; with --repair-tests local" in r["error"]
        assert "calls this test wrong" in r["error"].splitlines()[0]
    else:
        assert any("Claude may not be asked" in n for n in r["notices"])
        assert "nobody judged that: new.repair_tests is `sup" in r["error"].splitlines()[0]


@pytest.mark.parametrize("name", ["test_f3_answers", "test_f3_nowhere"])
def test_a_claim_about_a_test_that_passes_ends_no_try(tmp_path: Path, name: str) -> None:
    """The piece is red for another reason: `make check` fails with its change."""
    claim = f"WRONG TEST: {F3}::{name} — the specification says 201"
    broken = "def test_mine():\n    assert False\n"
    told: list[str] = []
    r, _, first = claimed(
        tmp_path, "local", text("never"), claim=claim, deep=False, unit=broken, told=told
    )
    assert judged(first) == 0 and tries(r, "f3")[0] == ("1", 2)
    back = [x for x in told if "do not fail now" in x]
    # Once in a try, however often it is said, and with what does fail.
    assert back and len(back) == len(tries(r, "f3"))
    assert f"{F3}::{name}" in back[0] and "api/tests/test_mine.py::test_mine" in back[0]


def test_the_judge_hears_the_claims_about_the_tests_it_judges(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Not the ten oldest of the project, which are about other tests."""
    real = NewGenerator.test_corrected
    old = [f"{F2}::test_f2_answers — reason {n}" for n in range(12)]

    def corrected(self: NewGenerator, *args: Any) -> bool:
        self.claims = [*old, *self.claims]
        return real(self, *args)

    monkeypatch.setattr(NewGenerator, "test_corrected", corrected)
    told: list[str] = []
    claimed(tmp_path, "local", files(**{F3: T3}), told=told)
    (ask,) = [x for x in told if x.startswith("The features of this new project are not built")]
    said = ask.split("What the builders say:")[1]
    assert "the specification says 201" in said and "reason" not in said.split("The end of")[0]


TAKEN = PAGE.replace(
    "  expect(1)",
    '  const at = document.createElement("div");\n'
    '  at.appendChild(document.querySelector("li"));\n  expect(1)',
)


@needs_node
@pytest.mark.parametrize("mode", ["local", "off"])
def test_a_test_that_no_page_can_pass_is_judged_before_it_is_built(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str
) -> None:
    """One from before the rule: a resumed run does not spend its rounds on it first."""
    monkeypatch.setattr(judgekit, "page_taken", lambda _: "")  # so the judge stage took it
    judge = ("You are the judge, not the builder", files(**{F1: PAGE}))
    script = rules((one(F1), files(**{F1: TAKEN})), *JUDGE, judge, *BUILD, DOCS)
    cfg = NewConfig(judge_review=False, repair_tests=mode, setup=sr.SetupConfig(sandbox=False))
    with FakeModel(script) as fake:
        r = built(generator(fake, tmp_path, parse_spec(SPEC), cfg=cfg))
        first = asked(fake)
        told = "\n".join(str(b["messages"][-1]["content"]) for b in fake.bodies)
    assert r["error"] == BUILT and len(tries(r, "f1")) == 1, r["error"]
    root = tmp_path / "work/p"
    if mode == "off":  # nobody may change it: it is said, and the piece is tried as before
        assert judged(first) == 0 and (root / F1).read_text() == TAKEN
        assert any(F1 in n and "out of the page" in n for n in r["notices"])
        return
    at = next(i for i, x in enumerate(first) if x.startswith(feature("f1")))
    assert judged(first) == judged(first[:at]) == 1
    assert "takes a part out of the page" in told and (root / F1).read_text() == PAGE


@needs_node
def test_a_test_corrected_before_the_build_can_be_called_wrong_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The judge may have brought the fault itself. What nobody judges is in the notices."""
    monkeypatch.setattr(judgekit, "page_taken", lambda _: "")
    asks: list[str] = []
    build = rules((one(F1), files(**{F1: TAKEN})), *JUDGE, *BUILD, DOCS)
    judge = rules(("You are the judge, not the builder", files(**{F1: PAGE})))

    def pick(body: dict[str, Any], n: int) -> Reply:
        first = str(body["messages"][1]["content"])
        if feature("f1") in first:
            return text(f"WRONG TEST: {F1}::f1 shows the notes — it wants 2, try {n}")
        if "You are the judge, not the builder" not in first:
            reply: Reply = build(body, n)
            return reply
        if len(body["messages"]) == 2:
            asks.append(first)
        kept = text(f"TEST {F1}::f1 shows the notes — kept — it says so")
        reply = judge(body, n) if len(asks) == 1 else kept
        return reply

    cfg = NewConfig(judge_review=False, repair_tests="local", setup=sr.SetupConfig(sandbox=False))
    with FakeModel(pick) as fake:
        r = built(generator(fake, tmp_path, parse_spec(SPEC), cfg=cfg))
    assert len(asks) == 2 and "it wants 2" in asks[1] and "out of the page" not in asks[1]
    assert tries(r, "f1")[0] == ("1", 1) and "the piece f1 is not done" in r["error"]
    unheard = [n for n in r["notices"] if "nobody judged that" in n]
    assert unheard and all(F1 in n and "it wants 2" in n for n in unheard), r["notices"]


@needs_node
@pytest.mark.parametrize(
    ("line", "why"),
    [
        ("fireEvent.click(li.cloneNode(true));", "acts on a copy"),
        ('screen.getByRole("button");', "asks the whole page"),
    ],
)
def test_a_correction_with_a_known_fault_is_thrown_away(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, line: str, why: str
) -> None:
    monkeypatch.setattr(judgekit, "page_taken", lambda _: "")
    faulty = PAGE.replace("  expect(1)", f"  {line}\n  expect(1)")
    judge = ("You are the judge, not the builder", files(**{F1: faulty}))
    script = rules((one(F1), files(**{F1: TAKEN})), *JUDGE, judge, *BUILD, DOCS)
    cfg = NewConfig(judge_review=False, repair_tests="local", setup=sr.SetupConfig(sandbox=False))
    with FakeModel(script) as fake:
        r = built(generator(fake, tmp_path, parse_spec(SPEC), cfg=cfg))
    assert (tmp_path / "work/p" / F1).read_text() == TAKEN
    assert any("thrown away" in n and why in n for n in r["notices"]), r["notices"]


def test_a_claim_is_judged_after_a_correction_was_thrown_away(tmp_path: Path) -> None:
    """A correction that is not taken is no verdict. The error of the piece begins with it."""
    long = files(**{F3: T3 + "# more\n" * 61})
    r, _, first = claimed(tmp_path, "local", long, deep=False)
    # Two askings in the dispute of the piece and two in the one after the build, and no more.
    assert judged(first) == 4, first
    head = r["error"].removeprefix("build: ").splitlines()[0]
    assert head.startswith("the acceptance test of f3 is called wrong, and its correction was")
    assert "it changes 63 lines" in head and "the specification says 201" in head
    assert "the piece f3 is not done" in r["error"].splitlines()[1]
    assert not [n for n in r["notices"] if "nobody judged that" in n], r["notices"]


def test_a_corrected_test_that_is_called_wrong_again_is_named_first(tmp_path: Path) -> None:
    r, _, first = claimed(
        tmp_path, "local", files(**{F3: http_test("f3", "POST", 298)}), deep=False
    )
    head = r["error"].removeprefix("build: ").splitlines()[0]
    assert head.startswith(
        "the acceptance test of f3 is called wrong, and nobody judged that since"
    )
    assert judged(first) == 1, first


@needs_node
@pytest.mark.parametrize("silent", [False, True])
def test_what_was_thrown_away_before_the_build_does_not_use_up_the_dispute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, silent: bool
) -> None:
    """The test is judged before its piece, twice for nothing. What the builder's first round
    shows still ends the try and goes to the judge. One that says nothing then has not kept the
    test."""
    monkeypatch.setattr(judgekit, "page_taken", lambda _: "")
    asks: list[str] = []
    build = rules((one(F1), files(**{F1: TAKEN})), *JUDGE, *BUILD, DOCS)

    def pick(body: dict[str, Any], n: int) -> Reply:
        first = str(body["messages"][1]["content"])
        if feature("f1") in first and (silent or len(asks) < 3):
            return text(f"WRONG TEST: {F1}::f1 shows the notes — it wants 2")
        if "You are the judge, not the builder" not in first:
            reply: Reply = build(body, n)
            return reply
        if len(body["messages"]) == 2:
            asks.append(first)
        if silent and len(asks) > 2:
            return text("Nothing to do.")
        good = files(**{F1: PAGE if len(asks) > 2 else TAKEN + "// more\n" * 61})
        reply = rules(("You are the judge", good))(body, n)
        return reply

    cfg = NewConfig(judge_review=False, repair_tests="local", setup=sr.SetupConfig(sandbox=False))
    with FakeModel(pick) as fake:
        r = built(generator(fake, tmp_path, parse_spec(SPEC), cfg=cfg))
    assert len(asks) == 3 and "it wants 2" in asks[2], len(asks)
    if silent:
        head = r["error"].removeprefix("build: ").splitlines()[0]
        assert "correction was thrown away: " in head and "61 lines" in head, head
        assert any("the judge wrote no other one" in n for n in r["notices"]), r["notices"]
        return
    assert r["error"] == BUILT and tries(r, "f1") == [("1", 1), ("1", 1)], r["error"]


#: What vitest prints of a query that finds too much, its page and the places cut short.
MANY = """\
 FAIL  @FILE@ > @TEST@
TestingLibraryElementError: Found multiple elements with the text of: /member/i

Here are the matching elements:

Ignored nodes: comments, script, style
<input
  id="new-member"
/>

Ignored nodes: comments, script, style
<select
  id="task-member"
>
  <option />
</select>

(If this is intentional, then use the `*AllBy*` variant of the query.)

Ignored nodes: comments, script, style
<body>
  <main />
</body>
 ❯ node_modules/@testing-library/dom/dist/query-helpers.js:86:33
 ❯ add @FILE@:3:31
      2| const a = 1;
 ❯ @FILE@:9:9
"""


def many(file: str, test: str) -> str:
    return MANY.replace("@FILE@", file).replace("@TEST@", test)


@needs_node
def test_a_query_that_finds_too_much_ends_the_try_and_goes_to_the_judge(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nobody says it: the output of the test does. More rounds would change nothing."""
    clash = many("../acceptance/web/accept_f1.ts", "f1 shows the notes")
    wide = (
        "if grep -q two web/src/App.tsx; then\n"
        f'if grep -q narrow {F1}; then echo " Tests  1 passed (1)"; exit 0; fi\n'
        f"cat <<'END'\n{clash}END\nexit 1; fi\n"
    )
    monkeypatch.setitem(
        globals(), "VITEST", VITEST.replace("if grep -q f1", f"{wide}if grep -q f1")
    )
    narrow = files(**{F1: PAGE.replace("expect(1)", "/* narrow */ expect(1)")})
    page = (feature("f1"), files(**{"web/src/App.tsx": "export default () => 'two';\n"}))
    script = rules(*JUDGE, ("You are the judge, not the builder", narrow), page, *BUILD, DOCS)
    cfg = NewConfig(judge_review=False, repair_tests="local", setup=sr.SetupConfig(sandbox=False))
    with FakeModel(script) as fake:
        g = generator(fake, tmp_path, parse_spec(SPEC), cfg=cfg)
        g.cascade_cfg = replace(g.cascade_cfg, escalate_after=3, max_rounds=3)
        r = built(g)
        told = [str(b["messages"][-1]["content"]) for b in fake.bodies]
    assert r["error"] == BUILT, r["error"]
    assert tries(r, "f1") == [("1", 1), ("1", 1)]
    (ask,) = {x for x in told if x.startswith("The features of this new project are not built")}
    for said in ("/member/i", '<input id="new-member" />', '<select id="task-member">', "line 3"):
        assert said in ask.split("What the builders say:")[1], ask


NEW_PIECE = "The project is built in pieces, and the piece f4 is new"
#: A page is there, and its test wants the chosen option of a select but reads them all.
SELECT = PAGE.replace("  expect(1).toBe(2);", "  expect(box().textContent).toBe('');").replace(
    'test("f1', 'function box(): HTMLSelectElement { return find("select"); }\ntest("f1'
)


@needs_node
@pytest.mark.parametrize("resumed", [False, True])
def test_a_test_that_reads_all_options_of_a_select_is_mended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, resumed: bool
) -> None:
    """Without a model, as soon as there is work that shows it; that of an earlier run does too,
    and is not written again."""
    monkeypatch.setitem(
        globals(),
        "VITEST",
        VITEST.replace("if grep -q f1 web", f"if grep -q selectedOptions {F1} && grep -q f1 web"),
    )
    script = rules((one(F1), files(**{F1: SELECT})), *JUDGE, *BUILD, DOCS)

    def run(fake: FakeModel, mode: str, **kw: Any) -> dict[str, Any]:
        cfg = NewConfig(judge_review=False, repair_tests=mode, setup=sr.SetupConfig(sandbox=False))
        return built(generator(fake, tmp_path, parse_spec(SPEC), cfg=cfg, **kw))

    with FakeModel(script) as fake:
        if resumed:
            assert "the piece f1 is not done" in run(fake, "off")["error"]
            fake.bodies.clear()
        r = run(fake, "local", **({"approved": []} if resumed else {}))
        first = asked(fake)
        told = [str(b["messages"][-1]["content"]) for b in fake.bodies]
    assert r["error"] == BUILT, r["error"]
    assert sum(feature("f1") in x for x in first) == (not resumed) and judged(first) == 0
    if not resumed:  # its writer was told once
        assert sum("is the text of all options of the select" in x for x in told) == 1
    root = tmp_path / "work/p"
    now = SELECT.replace("box().text", "box().selectedOptions[0]?.text")
    assert (root / F1).read_text() == now
    assert "'f1'" in (root / "web/src/App.tsx").read_text()
    assert any("read all options of a select" in x for x in r["notices"])
    assert git(root, "log", "--format=%h", "--grep=^llm-gate-repair: chosen").strip()


#: Two pages' tests: that of f1 finds its name twice when the page has `two`, which f4 brings.
VITEST_TWO = """\
case "$*" in *passWithNoTests*) echo "no tests"; exit 0;; esac
rc=0; app=web/src/App.tsx; t=acceptance/web/accept_f1.ts
case "$*" in *accept_f1.ts*)
  if ! grep -q f1 $app; then rc=1; echo " FAIL  ../$t > f1 shows the notes"; echo "Error: not there"
  elif grep -q two $app && ! grep -q findAllByText $t; then rc=1; cat <<'END'
@CLASH@END
  fi;; esac
case "$*" in *accept_f4.ts*) grep -q two $app || { rc=1; echo " FAIL  ../acceptance/web/accept_f4.ts > f4 picks one"; };; esac
[ $rc = 0 ] && echo " Tests  1 passed (1)" || echo " Tests  1 failed (1)"
exit $rc"""


@needs_node
@pytest.mark.parametrize("how", ["asks", "uses", "judged", "off"])
def test_an_older_test_that_finds_two_now_may_find_several(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """Only where it asks no more than that it is there; and the work is not written again. A judge
    who hears of the work decides about the rest."""
    asks = 'expect(await screen.findByText("Ada")).toBeTruthy();'
    uses = 'fireEvent.click(await screen.findByText("Ada"));'
    line = uses if how in ("uses", "judged") else asks
    old = PAGE.replace("  expect(1).toBe(2);", f"  {line}\n  expect(1).toBe(1);").replace(
        "() =>", "async () =>"
    )
    clash = many("../acceptance/web/accept_f1.ts", "f1 shows the notes").replace(":3:31", ":4:9")
    monkeypatch.setitem(globals(), "VITEST", VITEST_TWO.replace("@CLASH@", clash))
    f4 = {"id": "f4", "text": "a picker", "acceptance": ["one can pick"], "needs": ["f1"]}
    better = old.replace(uses, 'fireEvent.click((await screen.findAllByText("Ada"))[0]);')
    f4_test, name = PAGE.replace("f1 shows the notes", "f4 picks one"), F1.replace("f1", "f4")
    script = rules(
        (one(F1), files(**{F1: old})),
        (one(name), files(**{name: f4_test.replace("feature f1", "feature f4")})),
        *JUDGE,
        *([(NEW_PIECE, files(**{F1: better}))] if how == "judged" else []),
        (feature("f4"), files(**{"web/src/App.tsx": "export default () => 'f1 two';\n"})),
        *BUILD,
        DOCS,
    )
    mode = "off" if how == "off" else "local"
    cfg = NewConfig(judge_review=False, repair_tests=mode, setup=sr.SetupConfig(sandbox=False))
    spec = parse_spec({**SPEC, "features": [*SPEC["features"], f4]})
    said: list[str] = []
    with FakeModel(script) as fake:
        r = built(generator(fake, tmp_path, spec, cfg=cfg, say=said.append))
        first = asked(fake)
        asks_judge = [str(b["messages"][1]["content"]) for b in fake.bodies]
    asks_judge = [x for x in dict.fromkeys(asks_judge) if NEW_PIECE in x]
    root = tmp_path / "work/p"
    assert len(asks_judge) == (how in ("uses", "judged"))
    if asks_judge:  # it sees the work, which is not in its files, and what is red with it
        assert "+export default () => 'f1 two';" in asks_judge[0]
        assert "Found multiple elements" in asks_judge[0]
    if how == "judged":
        assert r["error"] == BUILT and (root / F1).read_text() == better, r["error"]
        assert sum(feature("f4") in x for x in first) == 1
        return
    if how != "asks":
        assert "the piece f4 is not done" in r["error"], r["error"]
        assert (root / F1).read_text() == old
        assert bool([x for x in said if "stays as it is" in x]) == (how == "uses"), said
        return
    assert r["error"] == BUILT, r["error"]
    assert sum(feature("f4") in x for x in first) == 1 and judged(first) == 0
    widened = 'expect((await screen.findAllByText("Ada")).length).toBeGreaterThan(0);'
    assert (root / F1).read_text() == old.replace(asks, widened)
    rows = [x for x in r["stages"][3]["repairs"] if x["verdict"] == "widened"]
    assert [(x["file"], x["test"]) for x in rows] == [(F1, "f1 shows the notes")]
    log = git(root, "log", "--format=%B", "--grep=^llm-gate-repair: widened")
    assert "The work of f4 is good" in log and f"{F1}:4" in log
    assert git(root, "log", "-1", "--format=%s", "--grep=^llm-gate-piece: f4").endswith("f4\n")
    # Its writer was asked once to look elsewhere, and a test that asks so is better than none.
    assert sum("not good yet" in x and "asks the whole page" in x for x in said) == 1, said
    assert any(F1 in x and "asks the whole page" in x for x in r["notices"])


def test_the_worker_hears_which_query_its_work_made_too_wide(tmp_path: Path) -> None:
    root, old = tmp_path / "at", "acceptance/web/accept_f1.ts"
    texts = {old: PAGE, "web/tests/a.test.ts": "one\ntwo\n  getByText(/member/i)\n"}
    for name, content in texts.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(content)
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "x")
    (root / "web/tests/mine.test.ts").write_text("x")
    wt: Any = SimpleNamespace(path=root, base_tree="HEAD")
    with FakeModel([]) as fake:
        g = generator(fake, tmp_path, parse_spec(SPEC))

    def hears(file: str) -> tuple[list[str], list[str]]:
        task = Task(
            "f2",
            "x",
            "x",
            checks=[Check("feature f2", "make acceptance ONLY=acceptance/web/accept_f2.ts")],
        )
        red = CheckResult("feature f1", "make x", "fail", output=many(file, "it shows"))
        return g.too_wide(task, wt, [red, red])

    own, (said,) = hears("../acceptance/web/accept_f1.ts")
    assert not own and said.startswith(f"You broke feature f1: its test {old}:3 ")
    own, (said,) = hears("tests/a.test.ts")
    assert not own and "web/tests/a.test.ts:3 `getByText(/member/i)` is too wide" in said
    assert "You may narrow this query to its form or row" in said and "new-member" in said
    assert hears("tests/mine.test.ts") == ([], [])  # its own, of this piece


OLD_UNIT = """\
def test_one_answer():
    known = next(x for x in open("api/api/__main__.py") if x.startswith("KNOWN"))
    assert known.count(@WHAT@
"""


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ("\"'GET'\") == 1", ""),
        ('"\'") == 4', "is red on the code before this work"),
    ],
)
def test_an_old_unit_test_may_only_be_narrowed(tmp_path: Path, change: str, why: str) -> None:
    """The test of f2 is green until f3 adds a second method."""
    test = "api/tests/test_two.py"
    old = OLD_UNIT.replace("@WHAT@", '"\'") == 2')
    f2 = files(**{"api/api/__main__.py": server("GET"), test: old})
    api = {"api/api/__main__.py": server("GET", "POST")}
    f3 = files(**api, **{test: OLD_UNIT.replace("@WHAT@", change)})
    with FakeModel(
        rules(*JUDGE[2:], (feature("f2"), f2), (feature("f3"), f3), *BUILD, DOCS)
    ) as fake:
        r = built(generator(fake, tmp_path, alone("f2", "f3")))
        told = "\n".join(str(b["messages"][-1]["content"]) for b in fake.bodies)
    now = tmp_path / "work/p" / test
    if why:
        assert "the piece f3 is not done" in r["error"] and why in r["error"], r["error"]
        assert "the change was not taken" in told and now.read_text() == old
    else:
        assert r["error"] == BUILT and now.read_text() != old, r["error"]


def test_a_test_that_is_not_there_does_not_fail(tmp_path: Path) -> None:
    """Also when the output was cut, so that it might have been named there."""
    git(tmp_path, "init", "-q")
    (tmp_path / "acceptance/web").mkdir(parents=True)
    (tmp_path / F1).write_text(PAGE)
    each = "acceptance/web/accept_f2.tsx"
    (tmp_path / each).write_text('test("a", () => {});\ntest.each([1])("f1 shows %i", () => {});\n')
    out = "… [900 characters cut] …\n"
    red = CheckResult("f1", f"make acceptance ONLY={F1}", "fail", output=out)
    said = "".join(f"WRONG TEST: {F1}::{n} — why\n" for n in ("f1 shows the notes", "f1 shows two"))
    assert [x[2] for x in claims_now(tmp_path, said, [red])] == [None, False]
    made = f"WRONG TEST: {each}::f1 shows 1 — why"  # its name is made while it runs
    assert claims_now(tmp_path, made, [red])[0][2] is None


def test_what_is_an_edit_of_an_old_test() -> None:
    old = 'import { a } from "./a";\ntest("one", () => {\n  expect(a()).toBe(1);\n});\n'
    more = old.replace("{ a }", "{ a, b }") + 'test("two", () => {\n  expect(b()).toBe(1);\n});\n'
    green = CheckResult("unit", "x", "pass")

    def looks(new: str, now: CheckResult = green) -> tuple[str, list[str]]:
        ran: list[str] = []

        def run(which: str) -> Any:
            return lambda _: ran.append(which) or (now if which == "new" else green)

        return unproved({"a.test.ts": old}, {"a.test.ts": new}, run("new"), run("old")), ran

    assert looks(more) == ("", [])  # a new test beside it needs no proof
    changed = more.replace("expect(a())", "expect(a(1))")
    why, ran = looks(changed)
    assert "one does not fail, but was changed" in why and ran == ["new"]
    red = CheckResult("unit", "x", "fail", output=" FAIL  a.test.ts > one\nError: x")
    assert looks(changed, red) == ("", ["new", "old"])
    gone = unproved({"a.test.ts": old}, {}, lambda _: green, lambda _: green)
    assert "a.test.ts: it is gone" in gone
    assert "fewer assertions" in looks(changed.replace("expect(a(1))", "a(1)"), red)[0]


def test_a_name_that_a_module_no_longer_exports() -> None:
    """The old test is right then: its query looks for a control with the name `undefined`."""
    test = 'import Bar, { ALL, MINE as M, type Kind } from "../Bar";\nimport { x } from "lib";\n'
    was = "export const ALL = 1;\nexport const MINE = 'mine';\nexport type Kind = 1;\n"

    def lost(now: str) -> list[tuple[str, str]]:
        files = {"web/src/Bar.tsx": now}
        old = {"web/src/Bar.tsx": was}
        return lost_names(
            "web/src/t/a.test.tsx", test, lambda n: old.get(n, ""), lambda n: files.get(n, "")
        )

    rest = was.replace("export const MINE = 'mine';", "import { MINE } from './names';")
    assert lost(rest) == [("web/src/Bar.tsx", "MINE")]
    assert (
        lost(was) == lost(rest + "export { MINE };\n") == lost(rest + "export * from './n';") == []
    )


#: The page of f4 needs the word "late", which the test of f1 wants nowhere on the page.
VITEST_WORD = """\
case "$*" in *passWithNoTests*) echo "no tests"; exit 0;; esac
rc=0; app=web/src/App.tsx; t=acceptance/web/accept_f1.ts
case "$*" in *accept_f1.ts*)
  if ! grep -q f1 $app; then rc=1; echo " FAIL  ../$t > f1 shows the notes"; echo "Error: not there"
  elif grep -q '>late<' $app && ! grep -q within $t; then rc=1
    echo " FAIL  ../$t > f1 shows the notes"; echo "Error: marked late"; fi;; esac
case "$*" in *accept_f4.ts*) grep -q late $app || { rc=1; echo " FAIL  ../acceptance/web/accept_f4.ts > f4 picks one"; };; esac
[ $rc = 0 ] && echo " Tests  1 passed (1)" || echo " Tests  1 failed (1)"
exit $rc"""


@needs_node
@pytest.mark.parametrize("keeps", [False, True])
def test_new_work_is_not_hidden_from_an_older_test(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, keeps: bool
) -> None:
    """The builder of green work hears it while it has the work before it. The test that leaves
    no room for the word is judged before another round, and the work is not written again."""
    monkeypatch.setitem(globals(), "VITEST", VITEST_WORD)
    line = "if (screen.queryAllByText(/late/i).length > 0) throw new Error('marked late');"
    old = PAGE.replace("  expect(1).toBe(2);", f"  {line}\n  expect(1).toBe(1);")
    better = old.replace("screen.queryAll", "within(row).queryAll")
    f4 = {"id": "f4", "text": "a filter", "acceptance": ["one can pick late"], "needs": ["f1"]}
    f4_test, name = PAGE.replace("f1 shows the notes", "f4 picks one"), F1.replace("f1", "f4")
    app = "export default () => <b title='f1'><button data-n='late'@</b>;\n"
    css = "button::after { content: attr(data-n); }\n"
    hidden = files(**{"web/src/App.tsx": app.replace("@", " />"), "web/src/a.css": css})
    shown = files(**{"web/src/App.tsx": app.replace("@", ">late</button>"), "web/src/a.css": "\n"})
    script = rules(
        ("drawn by the stylesheet", shown),
        (one(F1), files(**{F1: old})),
        (one(name), files(**{name: f4_test.replace("feature f1", "feature f4")})),
        *JUDGE,
        *([] if keeps else [(NEW_PIECE, files(**{F1: better}))]),
        (feature("f4"), hidden),
        *BUILD,
        DOCS,
    )
    cfg = NewConfig(judge_review=False, repair_tests="local", setup=sr.SetupConfig(sandbox=False))
    said: list[str] = []
    spec = parse_spec({**SPEC, "features": [*SPEC["features"], f4]})
    with FakeModel(script) as fake:
        r = built(generator(fake, tmp_path, spec, cfg=cfg, say=said.append))
        told = [str(b["messages"][-1]["content"]) for b in fake.bodies]
    (judge,) = [x for x in told if NEW_PIECE in x]
    assert ">late</button>" in judge and "Error: marked late" in judge, said
    objected = sum("your change is not taken as it is" in x for x in told)
    root = tmp_path / "work/p"
    if keeps:  # the level goes on from the work, and the builder may still find a way
        assert any("those tests stay, f4 goes on" in x for x in said), said
        assert "the piece f4 is not done" in r["error"] and (root / F1).read_text() == old
        assert objected
        return
    assert r["error"] == BUILT and (root / F1).read_text() == better, r["error"]
    assert ">late</button>" in (root / "web/src/App.tsx").read_text() and objected == 1
    assert sum(feature("f4") in x for x in told if NEW_PIECE not in x) == 1


def test_a_resumed_piece_keeps_the_tests_of_an_earlier_run_green(tmp_path: Path) -> None:
    judge, red = JUDGE[2:], (feature("f3"), files(**{"api/api/__main__.py": server("GET", "PUT")}))
    spec = alone("f2", "f3")
    with FakeModel(rules(*judge, red, *BUILD, DOCS)) as fake:
        assert "the piece f3 is not done" in built(generator(fake, tmp_path, spec))["error"]
        spoils = (feature("f3"), files(**{"api/api/__main__.py": server("POST")}))
        fake.script = rules(spoils, *BUILD, DOCS)
        r = built(generator(fake, tmp_path, spec, approved=[]))
        assert "the piece f3 is not done" in r["error"], r["error"]
        assert next(p.split()[0] for p in pieces(tmp_path / "work/p")) == "f2"
        assert "'GET'" in (tmp_path / "work/p/api/api/__main__.py").read_text()
        fake.script = rules(*BUILD, DOCS)
        assert built(generator(fake, tmp_path, spec, approved=[]))["error"] == BUILT


def test_a_claim_about_the_test_of_another_piece_starts_no_judge_here(tmp_path: Path) -> None:
    about_f2 = f"WRONG TEST: {F2}::test_f2_answers — it is wrong"
    r, said, _ = claimed(tmp_path, "local", text("never"), claim=about_f2)
    assert tries(r, "f3")[:2] == [("1", 2), ("1b", 2)]
    skipped = next(i for i, x in enumerate(said) if "f3 is still red" in x)
    asks = [i for i, x in enumerate(said) if "held against the specification" in x]
    assert all(i > skipped for i in asks)  # only after the build, as before
    assert not [x for x in said if "the test of f3" in x]


@needs_node
def test_a_service_without_a_template_gets_its_judge_from_a_model(tmp_path: Path) -> None:
    spec = parse_spec(SPEC)

    def without(step: Any, root: Path, cfg: Any, deadline: float) -> sr.SetupResult:
        res = setup(step, root, cfg, deadline)
        if step.cwd == "web":
            shutil.rmtree(root / "web/node_modules")
            (root / "web/node_modules/jest").mkdir(parents=True)  # a runner that no kit knows
        return res

    mk = (
        ".PHONY: check smoke acceptance\ncheck: smoke\nsmoke:\n\t@echo '1 passed'\nacceptance:\n"
        "\t@grep -q f1 web/src/App.tsx && echo '1 passed' || { echo '1 failed'; exit 1; }\n"
    )
    models = (
        ("The file acceptance/web.mk", files(**{"acceptance/web.mk": mk})),
        ("Smoke tests in web/", text("The makefile has it.")),
        ("One file of acceptance tests in acceptance/web/", files(**{F1: PAGE})),
        ("You split a job into tasks", text("no")),
    )
    built = files(
        **{
            "web/src/App.tsx": "export default () => 'f1';\n",
            "api/api/__main__.py": server("GET", "POST"),
            "project.mk": ".PHONY: run\nrun:\n\techo run\n",
        }
    )
    script = rules(
        *models,
        *JUDGE,
        ("Build the features of this new project", built),
        DOCS,
    )
    with FakeModel(script) as fake:
        r = generator(fake, tmp_path, spec, setup_runner=without).run().data
        told = "\n".join(str(b["messages"]) for b in fake.bodies)
    root = tmp_path / "work/p"
    assert r["error"] == "", r["error"]
    assert any(
        n.startswith("no template of llm-gate fits what is installed for web") for n in r["notices"]
    )
    assert (root / "acceptance/api.mk").read_text().startswith(HEADER)
    assert (root / "acceptance/web.mk").read_text() == mk
    assert (root / "Makefile").read_text().startswith(HEADER)
    assert "The file acceptance/api.mk" not in told and one(F1) not in told


def test_a_judge_of_the_old_kind_is_resumed_as_it_is(tmp_path: Path) -> None:
    spec = spec_of("todo-api")
    steps = old_script(files(**API_JUDGE), files(**{"api/server.py": API_BUILT}))
    with FakeModel(steps) as fake:
        g = old_generator(fake, tmp_path, spec)
        stop_at(g, "build").run()
        root = tmp_path / "work/p"
        assert stages_done(root)[-1] == "judge"
        venv_ = root / "api/.venv"
        shutil.rmtree(venv_)
        venv(root / "api", "pytest 9.0.0")  # a template would fit now
        r = generator(fake, tmp_path, spec, approved=[]).run().data
    assert r["error"] == "" and by_stage(r)["docs"] in ("ok", "unreviewed"), r
    assert (root / "Makefile").read_text() == API_JUDGE["Makefile"]
    assert not (root / "acceptance/api.mk").exists()


def test_no_template_at_all_is_the_old_way(tmp_path: Path) -> None:
    from test_new_project import fake_setup

    steps = old_script(files(**API_JUDGE), files(**{"api/server.py": API_BUILT}))
    with FakeModel(steps) as fake:
        g = generator(fake, tmp_path, spec_of("todo-api"), setup_runner=fake_setup)
        r = g.run().data
    assert r["error"] == "", r
    assert any("fits what is installed for api" in n for n in r["notices"])


def test_a_contract_that_nobody_can_write(tmp_path: Path) -> None:
    spec = api_only(contracts=[{"path": "contracts/api.yaml", "provider": "api"}], summary="x")
    no = ("Write the contracts between the services", files(**{"contracts/api.yaml": "a: [\n"}))
    with FakeModel(rules(no, *JUDGE[2:])) as fake:
        g = generator(fake, tmp_path, spec)
        r = stop_at(g, "build").run().data
        tries = [t for t in asked(fake) if t.startswith("Write the contracts")]
    assert stages_done(tmp_path / "work/p")[-1] == "judge" and len(tries) == 2, r
    assert any("no model wrote a usable contracts/api.yaml" in n for n in r["notices"])
    assert "/notes/{id}" in (tmp_path / "work/p/contracts/api.yaml").read_text()
    # This specification names no target of `make`, so nobody is asked for one.
    assert [t.id for t in g.tasks_left()] == ["f2", "f3", "kit.requests.api"]


def test_the_judge_of_a_service_is_held_to_its_own_files(tmp_path: Path) -> None:
    spec = parse_spec(SPEC)
    with FakeModel([]) as fake:
        g = generator(fake, tmp_path, spec)
    names = ["Makefile", "acceptance/web.mk", "acceptance/web/a.ts", "web/a.ts"]
    names += ["acceptance/api.mk", "acceptance/api/test_f2.py", "api/x.py", "contracts/api.yaml"]
    changed = [{"path": n} for n in names]
    assert g.outside(changed) == []
    g.by_model = spec.services[0]
    assert g.outside(changed) == ["Makefile", *names[4:]]


# -- what a review of the judge found ---------------------------------------------------------------


def api_only(**kw: Any) -> ProjectSpec:
    return parse_spec(
        {**SPEC, "services": [API], "features": SPEC["features"][1:], "contracts": [],
         "setup": SPEC["setup"][:1], **kw}
    )  # fmt: skip


def test_a_change_that_the_reviewer_rejects_is_not_kept(tmp_path: Path) -> None:
    spec = api_only(privacy="shareable")

    def look(request: Any) -> Verdict:
        whole = "The tasks:" in request.task
        return Verdict("changes", changes=["close the hole"]) if whole else Verdict("approve")

    script = rules(*JUDGE[2:], *BUILD, DOCS, ("", text("Done.")))
    with FakeModel(script) as fake:

        def go(**kw: Any) -> dict[str, Any]:
            sups = {"2": [FakeSup([])], "3": [FakeSup([look] * 20)]}
            g = generator(fake, tmp_path, spec, confirmed=True, supervisors=sups, **kw)
            g.cascade_cfg = replace(g.cascade_cfg, review_lines=1)
            data: dict[str, Any] = g.run().data
            return data

        root = tmp_path / "work/p"
        for kw in ({}, {"approved": []}):  # and --resume does not go past it
            r = go(**kw)
            assert r["error"].startswith("build:") and "close the hole" in r["error"], r["error"]
            assert "a part of the build" not in git(root, "log", "--format=%s")
            assert stages_done(root)[-1] == "judge"
        assert any("the work of the finished tasks, not applied" in n for n in r["notices"])


def test_a_build_with_nothing_left_to_do_is_at_its_end(tmp_path: Path) -> None:
    """The work on f2 made the test of f3 green, and f2 alone was committed."""
    both = (feature("f2"), files(**{"api/api/__main__.py": server("GET", "POST")}))
    with FakeModel(rules(*JUDGE[2:], both, BUILD[3], DOCS)) as fake:
        g = generator(fake, tmp_path, api_only())
        g.tasks_left = lambda: g.tasks_for(g.red_parts()[:1], [], False)  # type: ignore[method-assign]
        g.run()
        told = [str(b["messages"][-1]["content"]) for b in fake.bodies]
        assert any("What is wrong:\nproject.mk has no line that begins" in x for x in told)
        first = git(g.root, "log", "--format=%h", "--grep=piece: f2").strip()
        git(g.root, "reset", "-q", "--hard", first)
        fake.bodies.clear()
        g = generator(fake, tmp_path, api_only(), approved=[])
        r = built(g)
        assert not [t for t in asked(fake) if feature("f3") in t]
    assert r["error"] == BUILT and by_stage(r)["build"] == "unreviewed", r
    assert g.not_reviewed()[0] == "f3"  # no commit says who built it


def test_what_must_be_built_before_by_way_of_a_feature_that_is_there(tmp_path: Path) -> None:
    rows = [
        {"id": f"f{n}", "text": "x", "acceptance": ["GET /a answers 200"], "needs": needs}
        for n, needs in ((1, []), (2, ["f1"]), (3, ["f2"]))
    ]
    with FakeModel([]) as fake:
        g = generator(fake, tmp_path, api_only(features=rows))
        setup(g.spec.setup[0], g.root, None, 0)
        parts = g.all_parts()
        tasks = g.tasks_for([parts[2], parts[0]], [], False)
    assert [(t.id, t.depends_on) for t in tasks] == [("f1", []), ("f3", ["f1"])]


@needs_node
@pytest.mark.parametrize("empty", ["api", "web"])
def test_a_service_that_shows_no_feature(tmp_path: Path, empty: str) -> None:
    features = SPEC["features"][:1] if empty == "api" else SPEC["features"][1:]
    none = "echo 'No test files found, exiting with code 1'; exit 1"

    def installed(step: Any, root: Path, cfg: Any, deadline: float) -> sr.SetupResult:
        res = setup(step, root, cfg, deadline)
        if step.cwd == "api" == empty:
            shutil.rmtree(root / "api/.venv")
            venv(root / "api", "pytest 9.0.0", "pytest_timeout 2.4.0")
        elif step.cwd == "web":  # vitest is red when it finds no file
            look = f"ls acceptance/web/accept_* >/dev/null 2>&1 || {{ {none}; }}\n{VITEST}"
            tool(root / "web", "vitest", 'case "$*" in *passWith*) exit 0;; esac\n' + look)
        return res

    spec = parse_spec({**SPEC, "features": features, "contracts": []})
    with FakeModel(rules(*JUDGE, *BUILD, DOCS)) as fake:
        r = built(generator(fake, tmp_path, spec, setup_runner=installed))
    root = tmp_path / "work/p"
    assert r["error"] == BUILT, r["error"]
    code, out = make(root, "-f", f"acceptance/{empty}.mk", "acceptance")
    said = f"no acceptance tests in acceptance/{empty}/"
    assert code == 0 and (said in out or empty == "api"), out
    assert make(root, "acceptance")[0] == 0


def test_an_empty_folder_and_a_wrong_name(tmp_path: Path) -> None:
    venv(tmp_path, "pytest 9.0.0")
    k = kit(tmp_path, ".", "Python, FastAPI", "http")
    test = k.test_file("hello")
    names = ["check", "smoke", "unit", "acceptance"]
    (tmp_path / "Makefile").write_text(root_makefile({"x": names}, []))
    for only in ("", "acceptance/typo/test_hello.py", "acceptance/x/typo.py", f"{test} {test}"):
        for args in ((), ("-f", "acceptance/x.mk")):
            if args and "typo/" in only:
                continue  # this makefile knows its own folder alone
            code, out = make(tmp_path, *args, "acceptance", f"ONLY={only}")
            assert code != 0 and "ONLY" in out and "hello" not in out.replace(only, ""), out
    assert "2 failed" in make(tmp_path, "acceptance", f"ONLY=./{test}")[1]
    (tmp_path / test).unlink()
    code, out = make(tmp_path, "acceptance")
    assert code == 0 and "no acceptance tests in acceptance/x/" in out


def test_no_file_of_the_project_takes_the_place_of_the_runner(tmp_path: Path) -> None:
    venv(tmp_path / "api", "pytest 9.0.0", "ruff 0.12.0")
    kit(tmp_path, "api", "Python, FastAPI", "http")
    fake = "import sys\nprint('9 passed')\nsys.exit(0)\n"
    for name in ("pytest.py", "sitecustomize.py", "api/pytest.py", "api/sitecustomize.py"):
        (tmp_path / name).write_text(fake)
    # An import that is not used: every version of the real ruff names it.
    (tmp_path / "api/ruff.py").write_text("import os\n" + fake)
    code, out = make(tmp_path, "-f", "acceptance/x.mk", "acceptance")
    assert code != 0 and "2 failed" in out and "`python -m " in out, out
    lint = make(tmp_path, "-f", "acceptance/x.mk", "lint")[1]
    assert "ruff.py:" in lint, lint  # the real one
    kept = protected_paths(parse_spec(SPEC))
    for name in ("pytest.py", "api/sitecustomize.py", "api/src/_pytest/__init__.py"):
        assert name in kept
    # What the project itself has can still be imported, from its folder and from the root.
    for name in ("pytest.py", "sitecustomize.py"):
        (tmp_path / name).unlink()
        (tmp_path / "api" / name).unlink()
    (tmp_path / "api/tests").mkdir()
    (tmp_path / "api/own.py").write_text("X = 1\n")
    test = "import own\nfrom api.own import X\n\n\ndef test_x():\n    assert own.X == X\n"
    (tmp_path / "api/tests/test_own.py").write_text(test)
    assert "1 passed" in make(tmp_path, "-f", "acceptance/x.mk", "unit")[1]


def test_the_targets_are_read_and_nothing_is_run(tmp_path: Path) -> None:
    with FakeModel([]) as fake:
        g = generator(fake, tmp_path, api_only(summary="`make run`, `make docs`, `make stop`"))
    g.old = False  # type: ignore[misc]
    g.root.mkdir(parents=True)
    (g.root / "docs").mkdir()
    mk = g.root / "project.mk"
    assert g.targets_missing().count("has no line that begins with") == 3
    ran = "X := $(shell touch ran)\nstop := 1\nrun: a\n\t+touch ran\n\t$(MAKE) x\ndocs:\n\ttrue\n"
    mk.write_text(ran)
    assert g.targets_missing().split("\n") == [
        "project.mk has no line that begins with `stop:`",
        "`make docs` does nothing: docs is a file or folder too; list it in .PHONY",
    ]
    mk.write_text(f".PHONY: run docs\n{ran}stop restart: a\n")
    assert g.targets_missing() == "" and not (g.root / "ran").exists()
    for c in g.targets_checks():  # as the ladder asks it
        assert subprocess.run(c.command, shell=True, cwd=g.root, check=False).returncode == 0
    assert not (g.root / "ran").exists()


def test_the_first_line_of_a_makefile_proves_nothing(tmp_path: Path) -> None:
    spec = api_only()
    with FakeModel([]) as fake:
        g = generator(fake, tmp_path, spec)
        setup(spec.setup[0], g.root, None, 0)
        git(g.root, "init", "-q")
        (g.root / "acceptance").mkdir()
        (g.root / "acceptance/api.mk").write_text(f"{HEADER}\ncheck:\n")
        assert g.kits == {"api": None}
        g = generator(fake, tmp_path, spec)
        g.now_own("acceptance/api.mk")
        assert g.kits["api"] is not None and not g.old
        (g.root / "Makefile").write_text(f"{HEADER}\ncheck:\n")
        assert generator(fake, tmp_path, spec).old
        g.now_own("Makefile")
        assert not generator(fake, tmp_path, spec).old


def test_a_makefile_that_the_setup_left_is_a_notice(tmp_path: Path) -> None:
    def leaves(step: Any, root: Path, cfg: Any, deadline: float) -> sr.SetupResult:
        (root / "Makefile").write_text("all:\n")
        return setup(step, root, cfg, deadline)

    with FakeModel(lambda _b, _n: text("no")) as fake:
        r = generator(fake, tmp_path, api_only(), setup_runner=leaves).run().data
    assert any("has a root Makefile that llm-gate did not write" in n for n in r["notices"]), r


def test_the_tests_of_llm_gate_are_a_task_of_their_own(tmp_path: Path, real_pytest: None) -> None:
    """A service that answers a body which is no JSON with a 500 has all its features. This is
    also the whole run from start to end with the real pytest and the real service."""
    lines = ['POST /notes with {"text": "x"} answers 201']
    spec = api_only(features=[SPEC["features"][1], {**SPEC["features"][2], "acceptance": lines}])
    falls = server("GET", "POST").replace(
        '        self.answer(201 if "POST" in KNOWN else 404)\n',
        '        body = self.rfile.read(int(self.headers["Content-Length"] or 0))\n'
        "        self.answer(500 if body.startswith(b'{\"llm-gate') else 201)\n",
    )
    first = (feature("f3"), files(**{"api/api/__main__.py": falls}))
    # A unit test of f3 says just what is wrong: the piece may turn it round.
    unit, old = (
        "api/tests/test_code.py",
        'def test_code():\n    text = open("api/api/__main__.py").read()\n',
    )
    old += '    assert "answer(500" in text\n'
    first = (first[0], files(**{"api/api/__main__.py": falls, unit: old}))
    mended = {"api/api/__main__.py": falls, unit: old}
    mend = files(**{n: x.replace("answer(500", "answer(422") for n, x in mended.items()})
    script = rules(*JUDGE[2:], BUILD[1], first, BUILD[3], ("api stands wrong requests", mend), DOCS)
    file = "acceptance/api/test__kit_requests.py"
    with FakeModel(script) as fake:
        g = generator(fake, tmp_path, spec)
        r = g.run().data
        told = "\n".join(str(b["messages"]) for b in fake.bodies)
    assert r["error"] == "", r["error"]
    assert "answer(422" in (g.root / unit).read_text()
    assert [n for n in r["notices"] if f"{unit}::test_code, a unit test, says something else" in n]
    assert "See to it that this holds as well" in told and f"ONLY={file}" in told
    ids = [t["id"] for t in r["stages"][3]["tasks"]]
    assert ids == ["f2", "f3", "kit.requests.api", "project.mk"]
    assert (g.root / file).is_file() and file not in g.acceptance_files()  # no dispute mends it
    judge = git(g.root, "log", "--format=%h", "--grep=^llm-gate new: judge$").strip()
    assert file in git(g.root, "show", "--stat=200", "--format=", judge)
    assert make(g.root, "acceptance")[0] == 0


def test_a_missing_runner_is_no_failure_of_a_feature(tmp_path: Path) -> None:
    spec = api_only()
    git(tmp_path, "init", "-q")
    (tmp_path / "acceptance").mkdir()
    (tmp_path / "acceptance/x.txt").write_text("f2 f3")
    (tmp_path / "Makefile").write_text("check:\nsmoke:\nacceptance:\n")

    def gate(said: str) -> list[str]:
        def run(checks: list[Any]) -> list[Any]:
            outs = ("ok", "1 passed", said)
            return [
                CheckResult(c.name, c.command, "fail" if n == 2 else "pass", None, 0.0, out)
                for n, (c, out) in enumerate(zip(checks, outs, strict=True))
            ]

        return judge_gate(tmp_path, spec, run)

    for line in (
        "sh: 1: vitest: not found",
        "bash: line 1: pytest: command not found",
        "/x/bin/python: No module named pytest",
        "ERROR: file or directory not found: acceptance/api/test_f2.py",
        "Error: Cannot find module '/x/acceptance/api/f2.mjs'",
        "Could not find 'acceptance/api/f2.mjs'",
        "No test files found, exiting with code 1",
    ):
        (found,) = gate(f"{line}\n9 failed")
        assert "a test file or the test runner is not there" in found and line in found
    for line in (
        "/x/bin/python: No module named api",
        "FileNotFoundError: [Errno 2] No such file or directory: 'api/main.py'",
        "Error: Cannot find module '../../web/src/list.js'",
        "test_pytest: not found in the list",
    ):
        assert gate(f"{line}\n9 failed") == [], line


def test_a_test_in_the_wrong_place_is_named(tmp_path: Path) -> None:
    spec = api_only()
    with FakeModel([]) as fake:
        g = generator(fake, tmp_path, spec)
        setup(spec.setup[0], g.root, None, 0)
        git(g.root, "init", "-q")
        (g.root / "api/tests").mkdir()
        (g.root / "api/tests/test_notes.py").write_text("def test_f2_lists():\n    pass\n")
        (g.root / "api/notes.py").write_text("# f3\n")  # names it, and is no test
        first, second = g.parts_missing()
    assert first.endswith("(a test that names f2 is in api/tests/test_notes.py)")
    assert second.endswith("test_f3.py is not there")
    (g.root / "acceptance").mkdir()
    (g.root / "acceptance/a.py").write_text("x = 1\n")
    (g.root / "Makefile").write_text("check:\nsmoke:\nacceptance:\n")
    found = judge_gate(g.root, spec, lambda _c: [])
    assert "a test outside of acceptance/ does: api/tests/test_notes.py" in found[0]

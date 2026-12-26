# SPDX-License-Identifier: AGPL-3.0-or-later
"""The part of a module's judge that needs no model (``llm-gate add``,
docs/NEW-PROJECT.md §9): the makefile, the settings of its test runner, a smoke test and the
smallest program that can be asked something, from what is installed in the module.

A :class:`Kit` is that for one test runner. :func:`kit_for` finds the one that fits by the
files that are there; no program is started for it. When none fits, a model writes the
makefile. :func:`file_problems` holds a test file that a model wrote against the limits, and
:func:`facts` is what each of these models is told, so that it need not look for it.
"""

from __future__ import annotations

import ast
import json
import keyword
import re
import shutil
import sys
import tomllib
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from llm_gate.agent.checks import _MAKE_TARGET
from llm_gate.agent.stubs import new_stub
from llm_gate.agent.testguard import _LEX, _blank, read_tests, readable
from llm_gate.agent.webtext import one_line
from llm_gate.agent.workspace import git

#: The first line of a makefile that is llm-gate's own.
HEADER = "# Written by llm-gate, not by a model. No agent changes this file."
#: What may stand in a makefile and a shell line as it is.
_PLAIN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_./-]*")
_SKIPPED = frozenset({".venv", "venv", "node_modules", "target", "dist", "build", ".git"})
_MAX_LISTED = 60


@dataclass(frozen=True)
class Kit:
    """What llm-gate writes for one test runner, and how a test for it looks."""

    name: str
    makefile: str
    files: Mapping[str, str]  # beside the makefile: path in the project → text
    skeleton: Mapping[str, str]  # the same, in the module's folder; {} = there is a program
    pattern: str  # of a test file, with {id}
    start: str  # how a test reaches the module
    example: str  # a test of a feature `hello`
    unit: str  # where the builders' unit tests go
    live: str = ""  # a test against a real service, see :func:`live_example`; "" = none is known
    notes: str = ""

    def test_file(self, fid: str) -> str:
        return self.pattern.format(id=fid)


def slug(fid: str) -> str:
    """The id of a feature as it can stand in the name of a test."""
    return fid.replace("-", "_")


# -- what is there ---------------------------------------------------------------------------


def _sources(folder: Path, suffixes: Iterable[str]) -> list[str]:
    """Files of these kinds below ``folder``, without installed and built ones."""
    ends, out = tuple(suffixes), []
    for p in sorted(folder.iterdir()) if folder.is_dir() else ():
        if p.is_symlink() or p.name in _SKIPPED:
            continue
        if p.is_dir():
            out += [f"{p.name}/{x}" for x in _sources(p, ends)]
        elif p.name.endswith(ends) and not p.name.endswith((".config.js", ".config.mjs")):
            out.append(p.name)
    return out


def _json(p: Path) -> dict[str, Any]:
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def site_packages(venv: Path) -> list[Path]:
    return sorted(p for p in venv.glob("lib/python*/site-packages") if p.is_dir())


def python_packages(venv: Path) -> dict[str, str]:
    """name → version of what is installed, by the names of the folders."""
    out = {}
    for site in site_packages(venv):
        for info in sorted(site.glob("*.dist-info")):
            name, _, version = info.name.removesuffix(".dist-info").partition("-")
            out[name.lower().replace("_", "-")] = version
    return out


def _python_version(venv: Path) -> str:
    try:
        text = (venv / "pyvenv.cfg").read_text(encoding="utf-8")
    except (OSError, ValueError):
        return ""
    m = re.search(r"^version(?:_info)?\s*=\s*(\d[\w.]*)", text, re.MULTILINE)
    return m[1] if m else ""


def _node_packages(folder: Path) -> dict[str, str]:
    data, out = _json(folder / "package.json"), {}
    for kind in ("dependencies", "devDependencies"):
        for name in data.get(kind) or {}:
            version = _json(folder / "node_modules" / name / "package.json").get("version")
            out[str(name)] = str(version or "not installed")
    return out


def _tops(folder: Path) -> set[str]:
    """What Python can import from ``folder``."""
    if not folder.is_dir():
        return set()
    return {
        p.name.split(".")[0]
        for p in folder.iterdir()
        if p.is_dir() or p.suffix in (".py", ".so", ".pyd")
    }


def python_home(root: Path, path: str) -> str:
    """The folder of the Python project in ``path``: that one, or the only folder below it
    that has a manifest (`uv init shopctl` makes one)."""
    here = root / path
    if (here / "pyproject.toml").exists() or (here / ".venv").exists() or not here.is_dir():
        return path
    below = [
        p.name
        for p in sorted(here.iterdir())
        if (p / "pyproject.toml").is_file() and not p.is_symlink()
    ]
    return f"{path}/{below[0]}" if len(below) == 1 and _PLAIN.fullmatch(below[0]) else path


@dataclass(frozen=True)
class Names:
    """What a Python test may import."""

    own: frozenset[str] = frozenset()  # the module's
    installed: frozenset[str] = frozenset()
    foreign: frozenset[str] = frozenset()  # code of other services: never

    def known(self) -> set[str]:
        return {*sys.stdlib_module_names, *self.own, *self.installed}

    def shown(self) -> str:
        have = sorted(n for n in self.installed if n.isidentifier() and not n.startswith("_"))
        more = f" and {len(have) - 25} more" if len(have) > 25 else ""
        parts = ["the standard library", ", ".join(have[:25]) + more, ", ".join(sorted(self.own))]
        return "; ".join(p for p in parts if p)


def importable(root: Path, path: str, others: Iterable[str] = ()) -> Names:
    """The names a test of the Python module in ``path`` may import. ``others``: the folders
    of other services."""
    home, installed = python_home(root, path), set()
    for venv in (root / home / ".venv", root / ".venv"):
        for site in site_packages(venv):
            installed |= _tops(site)
    skipped = {*_SKIPPED, "src", "tests"}
    own = {n for p in (home, f"{home}/src") for n in _tops(root / p) if n} - skipped
    foreign = {n for o in others for p in (o, f"{o}/src") for n in _tops(root / p) if n}
    known = {*sys.stdlib_module_names, *own, *installed}
    return Names(frozenset(own), frozenset(installed), frozenset(foreign - skipped - known))


# -- the makefile ----------------------------------------------------------------------------

_MAKE = """\
{header}
# `check` is what every change is held against, `acceptance` is what is to be built.
# One file of the acceptance tests: make -f {makefile} acceptance ONLY={one}
{head}
ONLY ?= {only}

.PHONY: {targets}

check: {needs}

smoke:
{smoke}

unit:
{unit}

acceptance:
{acceptance}
"""


def _makefile(tests: str, *, one: str, more: Mapping[str, str], **parts: str) -> str:
    """``more``: further targets; all but ``format`` belong to ``check``."""
    needs = ["smoke", "unit", *(t for t in more if t != "format")]
    text = _MAKE.format(
        header=HEADER,
        makefile=f"{tests}.mk",
        one=one,
        targets=" ".join(
            ["check", "acceptance", *needs, *(["format"] if "format" in more else [])]
        ),
        needs=" ".join(needs),
        **parts,
    )
    return text + "".join(f"\n{name}:\n{body}\n" for name, body in more.items())


# -- Python ----------------------------------------------------------------------------------

_PY_CONFTEST = """\
# Written by llm-gate. Only the module's own makefile collects these tests: they fail until
# the module is built, and the project's test run is not to fail with them.
import os

collect_ignore_glob = [] if os.environ.get("LLM_GATE_ACCEPTANCE") else ["test_*.py"]
"""
_PY_SMOKE = """\
# Written by llm-gate: the module can be read and loaded. What it does is asked elsewhere.
import importlib
import pathlib

FOLDER = pathlib.Path("{path}")


def test_every_file_compiles():
    for p in FOLDER.rglob("*.py"):
        if not {{".venv", "node_modules"}} & set(p.parts):
            compile(p.read_text(encoding="utf-8"), str(p), "exec")
"""
_PY_LOADS = """

def test_the_package_loads():
    importlib.import_module("{package}")
"""
_PY_MAIN = '''\
"""Starts the module."""

raise SystemExit("not built yet")
'''
_PY_RUN = """\
# feature hello: says hello
import subprocess
import sys


def run(*args):
    command = [sys.executable, "-m", "{package}", *args]
    return subprocess.run(command, capture_output=True, text=True, timeout=30)


def test_hello_greets_by_name():
    r = run("hello", "Ada")
    assert r.returncode == 0, r.stderr
    assert r.stdout == "hello Ada\\n"
"""
_PY_LIBRARY = """\
# feature hello: says hello
import {package}


def test_hello_greets_by_name():
    assert {package}.hello("Ada") == "hello Ada"
"""
_PY_API = """\
# feature hello: prints the greeting that the API gives
import http.server
import json
import os
import subprocess
import sys
import threading

import pytest


class Api(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = json.dumps({{"greeting": "hello Ada"}}).encode()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


@pytest.fixture
def url():
    server = http.server.HTTPServer(("127.0.0.1", 0), Api)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{{server.server_port}}"
    server.shutdown()


def test_hello_prints_the_greeting(url):
    command = [sys.executable, "-m", "{package}", "hello"]
    env = {{**os.environ, "{key}": url}}
    r = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    assert r.stdout == "hello Ada\\n"
"""


_PY_LIVE = """\
# feature hello: greets through the real service
import os
import signal
import socket
import subprocess
import sys
import time

import pytest@IMPORT@


@pytest.fixture
def url(tmp_path):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    # Settings that the service needs go in here, made up; its store goes into tmp_path.
    env = {**os.environ, "PORT": str(port)}
    env.pop("PYTHONPATH", None)
    command = @COMMAND@
    p = subprocess.Popen(command, cwd="@CWD@", env=env, start_new_session=True)
    try:
        for _ in range(250):
            assert p.poll() is None, "the service does not answer: it has ended"
            with socket.socket() as s:
                if s.connect_ex(("127.0.0.1", port)) == 0:
                    break
            time.sleep(0.1)
        else:
            pytest.fail("the service does not answer")
        yield f"http://127.0.0.1:{port}"
    finally:
        if p.poll() is None:
            os.killpg(p.pid, signal.SIGKILL)
        p.wait()


def test_hello_live_greets(url):
@USE@"""
_PY_LIVE_RUN = """\
    command = [sys.executable, "-m", "@PACKAGE@", "hello"]
    env = {**os.environ, "@KEY@": url}
    r = subprocess.run(command, env=env, capture_output=True, text=True, timeout=30)
    assert r.returncode == 0, r.stderr
    assert r.stdout == "hello Ada\\n"
"""
_PY_LIVE_LIBRARY = """\
    assert @PACKAGE@.hello(url) == "hello Ada"
"""


def _project_name(folder: Path) -> str:
    try:
        data = tomllib.loads((folder / "pyproject.toml").read_text(encoding="utf-8"))
        name = str((data.get("project") or {}).get("name") or "")
    except (OSError, ValueError, AttributeError):
        return ""
    return re.sub(r"[-.]+", "_", name.lower())


def package_name(root: Path, path: str, module: str) -> str:
    """A name for the module's package: what the setup called the project, else the id of
    the module. It hides nothing that is installed."""
    name = _project_name(root / path)
    name = name if name.isidentifier() and name.isascii() else slug(module)
    taken = set(sys.stdlib_module_names) | {"src", "tests", "acceptance", "coverage", *_SKIPPED}
    for venv in (root / path / ".venv", root / ".venv"):
        for site in site_packages(venv):
            taken |= _tops(site)
    return f"{name}_app" if name in taken or keyword.iskeyword(name) else name


def _packages(sources: Iterable[str]) -> list[str]:
    """The packages at the top of a project, or of its ``src``, by their files."""
    found = [s.removesuffix("/__init__.py") for s in sources if s.endswith("/__init__.py")]
    return [f for f in found if "/" not in f.removeprefix("src/") and not f.startswith("test")]


def _python(root: Path, path: str, module: str, kind: str, key: str) -> Kit | None:
    path = python_home(root, path)
    folder = root / path
    sources = _sources(folder, (".py",))
    marks = (".venv", "pyproject.toml", "setup.py", "requirements.txt")
    if not sources and not any((folder / n).exists() for n in marks):
        return None
    venv = next(
        (v for v in (folder / ".venv", root / ".venv") if "pytest" in python_packages(v)), None
    )
    if venv is None or not (venv / "bin" / "python").exists():
        return None
    have, tests = python_packages(venv), f"acceptance/{module}"
    name = package_name(root, path, module)
    there = _packages(sources)
    at_name = next((p for p in there if p.rpartition("/")[2] == name), "")
    made = at_name or (there[0] if len(there) == 1 else "")  # what the setup made counts
    skeleton: dict[str, str] = {}
    if not sources:
        made = name
        skeleton[f"{path}/{name}/__init__.py"] = ""
    package = made.rpartition("/")[2]
    if package and kind != "library" and f"{made}/__main__.py" not in sources:
        skeleton[f"{path}/{made}/__main__.py"] = _PY_MAIN
    script = "main" if not package and "main.py" in sources and kind != "library" else ""
    if kind == "library" and package:
        start = f"`import {package}`; the names in it are yours to decide"
    elif package or script:
        start = f'`[sys.executable, "-m", "{package or script}", …]`'
    else:
        start = f"its files are listed below; {path}/ and {path}/src/ can be imported from"
    shown = _PY_LIBRARY if kind == "library" else _PY_API if key else _PY_RUN
    own = folder / "pyproject.toml"
    config = f" -c {path}/pyproject.toml" if own.is_file() else f" --rootdir {path}"
    at = f"cd {path} && $(PY) -m"
    more: dict[str, str] = {}
    tool = next((t for t in ("ruff", "black") if t in have), "")
    if tool:
        command = "ruff format" if tool == "ruff" else "black"
        more["format-check"] = f"\t{at} {command} --check ."
        more["format"] = f"\t{at} {command} ."
    lint = [f"\t{at} ruff check ."] if "ruff" in have else []
    if "mypy" in have:
        lint.append(f"\t{at} mypy .")
    if lint:
        more["lint"] = "\n".join(lint)
    venv_path = venv.relative_to(root).as_posix()
    return Kit(
        name="pytest",
        makefile=_makefile(
            tests,
            one=f"{tests}/test_ID.py",
            only=tests,
            head=(
                f'PY := "$(CURDIR)/{venv_path}/bin/python"\n'
                f"export PYTHONPATH := $(CURDIR)/{path}/src:$(CURDIR)/{path}\n"
                "export PYTHONDONTWRITEBYTECODE := 1\n"
                "PYTEST := $(PY) -m pytest -q --tb=short -p no:cacheprovider"
            ),
            smoke=f"\t$(PYTEST) -c {tests}/pytest.ini {tests}/smoke.py",
            unit=(
                f"\t@if [ -d {path}/tests ]; then $(PYTEST){config} {path}/tests; "
                f'else echo "no unit tests in {path}/tests yet"; fi'
            ),
            acceptance=f"\tLLM_GATE_ACCEPTANCE=1 $(PYTEST) -c {tests}/pytest.ini $(ONLY)",
            more=more,
        ),
        files={
            f"{tests}/pytest.ini": "[pytest]\n",
            f"{tests}/conftest.py": _PY_CONFTEST,
            f"{tests}/smoke.py": _PY_SMOKE.format(path=path)
            + (_PY_LOADS.format(package=package) if package else ""),
        },
        skeleton=skeleton,
        pattern=f"{tests}/test_{{id}}.py",
        start=start,
        example=shown.format(package=package or script or name, key=key),
        live=_PY_LIVE.replace(
            "@USE@",
            (_PY_LIVE_LIBRARY if kind == "library" else _PY_LIVE_RUN)
            .replace("@PACKAGE@", package or script or name)
            .replace("@KEY@", key),
        ).replace("@IMPORT@", f"\nimport {package or name}" if kind == "library" else ""),
        unit=f"{path}/tests/test_*.py",
        notes="Take names that are not there yet inside a test (`table.show()`), not in an import at "
        "the top: a file that cannot be loaded now does not count.",
    )


# -- Node.js ---------------------------------------------------------------------------------

_JS_MAIN = 'console.error("not built yet");\nprocess.exit(1);\n'
_JS_SMOKE = """\
// Written by llm-gate: the module's manifest and scripts can be read. What it does is asked elsewhere.
import assert from "node:assert/strict";
import {{ spawnSync }} from "node:child_process";
import {{ globSync, readFileSync }} from "node:fs";
import {{ test }} from "node:test";

test("every script can be parsed", () => {{
  JSON.parse(readFileSync("{path}/package.json", "utf8"));
  const skipped = /(^|\\/)(node_modules|dist|build)\\//;
  for (const file of globSync("{path}/**/*.{{js,mjs,cjs}}", {{ exclude: (f) => f === "node_modules" }})) {{
    if (skipped.test(file)) continue;
    const r = spawnSync(process.execPath, ["--check", file], {{ encoding: "utf8" }});
    assert.equal(r.status, 0, r.stderr);
  }}
}});
"""
_JS_VITEST = """\
// Written by llm-gate: the module's own vitest, for the tests in this folder.
import {{ fileURLToPath }} from "node:url";

const project = fileURLToPath(new URL("../../", import.meta.url));

export default {{
  root: `${{project}}{path}`,
  test: {{ dir: `${{project}}{tests}`, include: ["**/accept_*.ts"], globals: true, watch: false }},
}};
"""
_JS_RUN = """\
// feature hello: says hello
{head}
import {{ spawnSync }} from "node:child_process";

const run = (...args) =>
  spawnSync(process.execPath, ["{main}", ...args], {{ encoding: "utf8", timeout: 30000 }});

test("hello greets by name", () => {{
  const r = run("hello", "Ada");
  {status}
  {stdout}
}});
"""

_JS_IMPORT = """\
// feature hello: says hello
{head}

test("hello greets by name", async () => {{
  const {{ hello }} = await import("../../{path}/src/hello.{suffix}");
  {equal}
}});
"""


_JS_LIVE = """\
// feature hello: greets through the real service
@HEAD@
import { spawn@SYNC@ } from "node:child_process";
import { connect, createServer } from "node:net";
import { setTimeout as sleep } from "node:timers/promises";

const freePort = () =>
  new Promise((done) => {
    const s = createServer();
    s.listen(0, "127.0.0.1", () => {
      const { port } = s.address();
      s.close(() => done(port));
    });
  });

const answers = (port) =>
  new Promise((done) => {
    const c = connect(port, "127.0.0.1");
    c.on("connect", () => {
      c.destroy();
      done(true);
    });
    c.on("error", () => done(false));
  });

test("hello_live greets", async () => {
  const port = await freePort();
  // Settings that the service needs go in here, made up.
  const env = { ...process.env, PORT: String(port) };
  const p = spawn(@PROGRAM@, @ARGS@, { cwd: "@CWD@", env, detached: true, stdio: "ignore" });
  try {
    let up = false;
    for (let i = 0; i < 250 && !up && p.exitCode === null; i++) {
      up = await answers(port);
      if (!up) await sleep(100);
    }
    if (!up) throw new Error("the service does not answer");
    const url = `http://127.0.0.1:${port}`;
@USE@
  } finally {
    if (p.exitCode === null) process.kill(-p.pid, "SIGKILL");
  }
}@TIMEOUT@);
"""


def _node(root: Path, path: str, module: str, key: str) -> Kit | None:
    folder = root / path
    if not (folder / "package.json").is_file() or shutil.which("node") is None:
        return None
    have, tests = _node_packages(folder), f"acceptance/{module}"
    here = {n for n, v in have.items() if v != "not installed"}
    if any((folder / "node_modules" / n).is_dir() for n in ("jest", "mocha", "@playwright/test")):
        return None  # its tests belong into the runner that is there, and we do not know that one
    vitest = "vitest" in here
    sources = _sources(folder, (".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".vue", ".svelte"))
    main = f"{path}/main.mjs"
    skeleton = {} if sources else {main: _JS_MAIN}
    starts = bool(skeleton) or "main.mjs" in sources
    if starts:
        start = f'`[process.execPath, ["{main}", …]]`, from the root of the project'
    else:
        start = f"its files are listed below; import them as `../../{path}/…`, inside the test"
    more: dict[str, str] = {}
    at = f"cd {path} && node_modules/.bin"
    if "prettier" in here:
        more["format-check"] = f"\t{at}/prettier --check ."
        more["format"] = f"\t{at}/prettier --write ."
    if "eslint" in here and any(folder.glob("eslint.config.*")):
        more["lint"] = f"\t{at}/eslint ."
    if vitest:
        head, status, stdout = (
            'import { expect, test } from "vitest";',
            "expect(r.status, r.stderr).toBe(0);",
            'expect(r.stdout).toBe("hello Ada\\n");',
        )
        unit = f"\t{at}/vitest run --passWithNoTests"
        accept = f"\t{path}/node_modules/.bin/vitest run --config {tests}/vitest.config.mjs $(ONLY)"
    else:
        head, status, stdout = (
            'import assert from "node:assert/strict";\nimport { test } from "node:test";',
            "assert.equal(r.status, 0, r.stderr);",
            'assert.equal(r.stdout, "hello Ada\\n");',
        )
        unit, accept = f"\tcd {path} && node --test", "\tnode --test $(ONLY)"
    suffix = "ts" if vitest else "mjs"
    if starts:
        use = (
            f'    const r = spawnSync(process.execPath, ["{main}", "hello"], '
            f'{{ encoding: "utf8", env: {{ ...process.env, {key}: url }} }});\n'
            f"    {status}\n    {stdout}"
        )
        example = _JS_RUN.format(head=head, main=main, status=status, stdout=stdout)
    else:
        same = 'expect(hello("Ada")).toBe("hello Ada");'
        equal = same if vitest else 'assert.equal(hello("Ada"), "hello Ada");'
        ending = "ts" if vitest else "js"
        use = f'    const {{ hello }} = await import("../../{path}/src/hello.{ending}");\n'
        use += "    " + equal.replace('hello("Ada")', "await hello(url)")
        example = _JS_IMPORT.format(head=head, path=path, suffix=ending, equal=equal)
    files = {f"{tests}/smoke.mjs": _JS_SMOKE.format(path=path)}
    if vitest:
        files[f"{tests}/vitest.config.mjs"] = _JS_VITEST.format(path=path, tests=tests)
    return Kit(
        name="vitest" if vitest else "node --test",
        makefile=_makefile(
            tests,
            one=f"{tests}/accept_ID.{suffix}",
            only=tests if vitest else f"$(wildcard {tests}/accept_*.mjs)",
            head="export CI := 1",
            smoke=f"\tnode --test {tests}/smoke.mjs",
            unit=unit,
            acceptance=accept,
            more=more,
        ),
        files=files,
        skeleton=skeleton,
        pattern=f"{tests}/accept_{{id}}.{suffix}",
        start=start,
        example=example,
        live=_JS_LIVE.replace("@HEAD@", head)
        .replace("@SYNC@", ", spawnSync" if starts else "")
        .replace("@USE@", use)
        .replace("@TIMEOUT@", ", 60000" if vitest else ""),
        unit=f"{path}/, named *.test.{'ts' if vitest else 'mjs'}",
        notes="A static import of a file that is not there yet stops the whole file: use `await "
        "import(…)` inside the test. Packages in node_modules cannot be imported from this folder.",
    )


# -- Go and Rust -----------------------------------------------------------------------------

_GO_MAIN = """\
package main

import (
	"fmt"
	"os"
)

func main() {
	fmt.Fprintln(os.Stderr, "not built yet")
	os.Exit(1)
}
"""
_GO_SMOKE = """\
// Written by llm-gate: the module can be built. What it does is asked elsewhere.
package smoke

import (
	"os/exec"
	"testing"
)

func TestBuilds(t *testing.T) {{
	cmd := exec.Command("go", "build", "-o", t.TempDir()+"/", "./...")
	cmd.Dir = "../../../{path}"
	if out, err := cmd.CombinedOutput(); err != nil {{
		t.Fatalf("%v\\n%s", err, out)
	}}
}}
"""
_GO_RUN = """\
// feature hello: says hello
package acceptance

import (
	"os/exec"
	"testing"
)

func Test_hello_greets_by_name(t *testing.T) {{
	cmd := exec.Command("go", "run", ".", "hello", "Ada")
	cmd.Dir = "../../{path}"
	out, err := cmd.Output()
	if err != nil || string(out) != "hello Ada\\n" {{
		t.Fatalf("got %q, %v", out, err)
	}}
}}
"""
#: Each file alone: one that does not compile stops no other.
_EACH = "\t@rc=0; for t in $(ONLY); do (cd {tests} && {command}) || rc=1; done; exit $$rc"


def _go(root: Path, path: str, module: str) -> Kit | None:
    try:
        manifest = (root / path / "go.mod").read_text(encoding="utf-8")
    except (OSError, ValueError):
        return None
    if shutil.which("go") is None:
        return None
    m, tests = re.search(r"^go (\d[\w.]*)", manifest, re.MULTILINE), f"acceptance/{module}"
    more = {"lint": f"\tcd {path} && go vet ./..."}
    if shutil.which("gofmt"):
        more["format-check"] = (
            f'\t@out=$$(gofmt -l {path}); if [ -n "$$out" ]; then '
            'echo "not formatted: $$out"; exit 1; fi'
        )
        more["format"] = f"\tgofmt -w {path}"
    return Kit(
        name="go test",
        makefile=_makefile(
            tests,
            one=f"{tests}/ID_test.go",
            only=f"$(wildcard {tests}/*_test.go)",
            head="export GOWORK := off",
            smoke=f"\tcd {tests}/smoke && go test -count=1 -v .",
            unit=f"\tcd {path} && go test ./...",
            acceptance=_EACH.format(
                tests=tests, command='go test -count=1 -v "$$(basename "$$t")"'
            ),
            more=more,
        ),
        files={
            f"{tests}/go.mod": f"module acceptance\n\ngo {m[1] if m else '1.22'}\n",
            f"{tests}/smoke/smoke_test.go": _GO_SMOKE.format(path=path),
        },
        skeleton={} if _sources(root / path, (".go",)) else {f"{path}/main.go": _GO_MAIN},
        pattern=f"{tests}/{{id}}_test.go",
        start=f"`go run . …` in ../../{path}, as in the example",
        example=_GO_RUN.format(path=path),
        unit=f"{path}/, named *_test.go",
        notes="The file is compiled alone, with the standard library only.",
    )


_RS_SMOKE = """\
// Written by llm-gate: the module can be built. What it does is asked elsewhere.
use std::process::Command;

#[test]
fn builds() {{
    let out = Command::new("cargo")
        .args(["build", "-q", "--manifest-path", "../../{path}/Cargo.toml"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{{out:?}}");
}}
"""
_RS_RUN = """\
// feature hello: says hello
use std::process::Command;

#[test]
fn hello_greets_by_name() {{
    let out = Command::new("cargo")
        .args(["run", "-q", "--manifest-path", "../../{path}/Cargo.toml", "--", "hello", "Ada"])
        .output()
        .unwrap();
    assert!(out.status.success(), "{{out:?}}");
    assert_eq!(String::from_utf8_lossy(&out.stdout), "hello Ada\\n");
}}
"""


def _rust(root: Path, path: str, module: str) -> Kit | None:
    if not (root / path / "Cargo.toml").is_file() or shutil.which("cargo") is None:
        return None
    tests, main = f"acceptance/{module}", f"{path}/src/main.rs"
    text = 'fn main() {\n    eprintln!("not built yet");\n    std::process::exit(1);\n}\n'
    test = "cargo test --target-dir target --test"
    return Kit(
        name="cargo test",
        makefile=_makefile(
            tests,
            one=f"{tests}/tests/test_ID.rs",
            only=f"$(wildcard {tests}/tests/test_*.rs)",
            head="export CARGO_TERM_COLOR := never",
            smoke=f"\tcd {tests} && {test} smoke",
            unit=f"\tcd {path} && cargo test",
            acceptance=_EACH.format(tests=tests, command=f'{test} "$$(basename "$$t" .rs)"'),
            more={},
        ),
        files={
            f"{tests}/Cargo.toml": (
                '[package]\nname = "acceptance"\nversion = "0.0.0"\nedition = "2021"\n\n'
                '[lib]\npath = "lib.rs"\n\n[workspace]\n'
            ),
            f"{tests}/lib.rs": "",
            f"{tests}/.gitignore": "target/\nCargo.lock\n",
            f"{tests}/tests/smoke.rs": _RS_SMOKE.format(path=path),
        },
        skeleton={} if _sources(root / path, (".rs",)) else {main: text},
        pattern=f"{tests}/tests/test_{{id}}.rs",
        start="`cargo run`, as in the example",
        example=_RS_RUN.format(path=path),
        unit=f"{path}/src/ or {path}/tests/",
        notes="The file is compiled alone, with the standard library only.",
    )


def kit_for(root: Path, path: str, module: str, kind: str, key: str = "") -> Kit | None:
    """The kit for the module in ``path``, by its manifest and what is installed in it;
    ``None`` when no known runner is there. ``key``: the setting that gives the module the
    address of a service it uses."""
    if not _PLAIN.fullmatch(path) or path == ".":
        return None
    kits = [_python(root, path, module, kind, key), _node(root, path, module, key)]
    if kind != "library":  # a package of another module could not be imported by the tests
        kits += [_go(root, path, module), _rust(root, path, module)]
    found = [k for k in kits if k is not None]
    return found[0] if len(found) == 1 else None  # two manifests: which one is it?


def live_example(kit: Kit, cwd: str, python: str, javascript: tuple[str, str]) -> str:
    """The kit's test against a real service, with the command that starts it as source."""
    text = kit.live.replace("@CWD@", cwd).replace("@COMMAND@", python)
    return text.replace("@PROGRAM@", javascript[0]).replace("@ARGS@", javascript[1])


# -- the limits of a test file ---------------------------------------------------------------


@dataclass(frozen=True)
class Limits:
    lines: int = 120
    tests: int = 6


_LEFT_OUT = re.compile(
    r"\b(?:test|it|describe|suite)(?:\.\w+)*\.(?:skip|only|todo|fails|failing|skipIf|runIf)\b"
    r"|\b(?:xit|xtest|xdescribe|fit|fdescribe)\s*\("
    r"|\b(?:test|it)\s*\(\s*[\"'`][^\"'`]*[\"'`]\s*,\s*\{[^{}]*\b(?:skip|only|todo)\s*:"
    r"|\b(?:t|ctx|context)\.(?:skip|todo)\s*\("
    r"|\.Skip(?:f|Now)?\s*\(|\btesting\.Short\b|#\[\s*(?:ignore|should_panic)\b"
)
_OWN_RUNNER = re.compile(
    r"\bprocess\.exit\s*\(|\bos\.Exit\s*\(|\bfunc TestMain\b|\bprocess::exit\b|\bfn main\s*\("
)
_SWALLOWED = re.compile(r"\bcatch\b|\brecover\s*\(")
_RUST_TEST = re.compile(r"#\[test\]\s*(?:#\[[^\]]*\]\s*)*fn\s+(\w+)")
_URL = re.compile(r"\b(?:https?|wss?|ftp)://(?:[^\s\"'`/@]*@)?(\[[^\]]*\]|[^\s\"'`/:?#\\)<>,;]+)")
_LOCAL = re.compile(
    r"localhost|127(?:\.\d+){3}|0\.0\.0\.0|\[::1?\]|[{$%].*"
    r"|(?:.*\.)?(?:example|invalid|test|localhost|example\.(?:com|org|net))",
    re.IGNORECASE,
)
#: Names of Python that leave a test out, or run the tests themselves.
_PY_LEFT_OUT = ("skip", "skipif", "skipIf", "skipUnless", "xfail", "importorskip", "SkipTest") + (
    "expectedFailure",
    "skipTest",
)
_PY_BASES = {"pytest", "unittest", "mark", "self", "case"}
_PY_RUNNERS = {
    *(("pytest", "main"), ("unittest", "main"), ("unittest", "TextTestRunner")),
    *(("sys", "exit"), ("os", "_exit")),
}
_BROAD = ("Exception", "BaseException", "AssertionError")


def _name_of(node: ast.expr) -> str:
    return (
        node.id
        if isinstance(node, ast.Name)
        else node.attr
        if isinstance(node, ast.Attribute)
        else ""
    )


def _python_problems(text: str, names: Names, own_path: bool) -> list[str]:
    tree, known, out = ast.parse(text), names.known(), []
    in_tests = {
        id(n)
        for f in ast.walk(tree)
        if isinstance(f, ast.FunctionDef | ast.AsyncFunctionDef) and f.name.startswith("test")
        for n in ast.walk(f)
    }
    for n in ast.walk(tree):
        line = getattr(n, "lineno", 0)
        if isinstance(n, ast.Import | ast.ImportFrom):
            if isinstance(n, ast.ImportFrom) and n.level:
                out.append(f"line {line}: it imports a file of its own; it must stand alone")
                continue
            asked = [a.name for a in n.names] if isinstance(n, ast.Import) else [n.module or ""]
            gone = [x for x in asked if x.split(".")[0] not in known]
            if theirs := [x for x in gone if x.split(".")[0] in names.foreign]:
                out.append(
                    f"line {line}: it imports {', '.join(theirs)}, the code of another service. An "
                    "acceptance test does not import that; it talks to the service over its interface"
                )
            elif gone:
                out.append(
                    f"line {line}: it imports {', '.join(gone)}, which is not installed. What can "
                    f"be imported: {names.shown()}"
                )
            left = [a.name for a in n.names if a.name in _PY_LEFT_OUT]
            if left:
                out.append(f"line {line}: `{left[0]}` leaves tests out")
        elif isinstance(n, ast.Attribute):
            base = _name_of(n.value)
            if n.attr in _PY_LEFT_OUT and base in _PY_BASES:
                out.append(f"line {line}: `{n.attr}` leaves a test out; every test must fail now")
            if (base, n.attr) == ("sys", "path") and not own_path:
                out.append(
                    f"line {line}: it uses `sys.path`. The module can be imported as it is, and "
                    "the code of another service is not imported: talk to it over its interface"
                )
            if (base, n.attr) in _PY_RUNNERS:
                out.append(f"line {line}: `{base}.{n.attr}` is a test runner of its own")
        elif isinstance(n, ast.ExceptHandler):
            kinds = n.type.elts if isinstance(n.type, ast.Tuple) else [n.type] if n.type else []
            if id(n) in in_tests:
                out.append(f"line {line}: a test catches an exception; let it fail the test")
            elif not kinds or any(_name_of(k) in _BROAD for k in kinds):
                out.append(f"line {line}: `except` catches every exception, a failed test too")
        elif isinstance(n, ast.Call) and _name_of(n.func) == "suppress" and id(n) in in_tests:
            out.append(f"line {line}: a test suppresses an exception; let it fail the test")
        elif isinstance(n, ast.Name) and n.id == "__name__":
            out.append(f"line {line}: `__name__`: the test runner starts the tests, not this file")
    return out


def file_problems(
    name: str,
    text: str,
    limits: Limits,
    *,
    names: Names = Names(),
    feature: str = "",
    own_path: bool = False,
) -> list[str]:
    """Why a test file that a model wrote is not taken. ``names``: what Python can import;
    ``own_path``: it may change ``sys.path``; ``feature``: the one it is for (``""`` = not known, and the file may be a helper)."""
    if new_stub(text):
        return ["it holds a placeholder of an earlier call, not the test: write the whole file"]
    out, lines = [], len(text.splitlines())
    if lines > limits.lines:
        out.append(f"it has {lines} lines; at most {limits.lines}")
    kind = PurePosixPath(name).suffix
    code = text if kind == ".py" else _LEX.sub(_blank, text)
    try:
        if kind == ".rs":
            tests, bodies = _RUST_TEST.findall(text), [code]
        elif readable(name):
            suite = read_tests(name, text)
            tests, bodies = list(suite.names.elements()), [c.said for c in suite.tests.values()]
        else:
            tests, bodies = [], []
        if kind == ".py":
            out += _python_problems(text, names, own_path)
    except (SyntaxError, ValueError, RecursionError) as exc:
        return [*out, f"it cannot be read: {exc}"]
    if len(tests) > limits.tests:
        out.append(f"it has {len(tests)} tests; at most {limits.tests}")
    if kind != ".py":
        # The title of a test is part of what one pattern looks for, so not blanked there.
        if m := _LEFT_OUT.search(code):
            out.append(f"`{m[0][:60]}` leaves a test out; every test must fail now")
        if m := _OWN_RUNNER.search(code):
            out.append(f"`{m[0]}`: the test runner starts and ends the tests, not this file")
        if any(_SWALLOWED.search(b) for b in bodies):
            out.append("a test catches an exception; let it fail the test")
    if hosts := sorted({h for h in _URL.findall(text) if not _LOCAL.fullmatch(h)}):
        out.append(f"it names {', '.join(hosts[:3])}: tests use no network but 127.0.0.1")
    if feature and not tests:
        out.append("the test runner finds no test in it")
    elif feature:
        word = re.compile(rf"(?<![A-Za-z0-9]){re.escape(slug(feature))}(?![A-Za-z0-9])")
        if bad := [t for t in tests if not word.search(t.replace("-", "_"))]:
            out.append(f"the name of the test {bad[0]!r} has no `{slug(feature)}` in it")
    return list(dict.fromkeys(out))


#: A failure that is the test's own mistake: no program that is built later mends it.
_OWN_MISTAKE = re.compile(
    r"^E\s+(?:NameError|UnboundLocalError|AttributeError: '(?:CompletedProcess|Popen|str|bytes|int"
    r"|float|list|dict|tuple|set)' object)\b.*",
    re.MULTILINE,
)
#: node --test counts a file that it cannot load as a failed test with the file's name.
_NOT_LOADED = re.compile(r"^\W*(\S*accept_\S+\.mjs)(?: \(.*\))?$", re.MULTILINE)


def run_problem(output: str, passed: int, failed: int) -> str:
    """What is wrong with one test file by its run, while nothing is built yet."""
    if "Error: the service does not answer" in output:  # as the live examples say it
        return "the service does not start as the test starts it"
    if m := _OWN_MISTAKE.search(output):
        return f"a test fails by a mistake of its own: {m[0][1:].strip()}"
    if not passed + failed or _NOT_LOADED.search(output):
        return "it cannot be loaded, or no test in it runs"
    return "" if failed else "all its tests pass although nothing is built, so they prove nothing"


# -- what a worker need not look for ---------------------------------------------------------


@dataclass
class Facts:
    root: Path
    folders: list[str] = field(default_factory=list)
    ran: list[str] = field(default_factory=list)  # "<folder>: <command>"

    def text(self) -> str:
        """Read from files alone; nothing is started."""
        make = self.root / "Makefile"
        text = make.read_text(encoding="utf-8", errors="replace") if make.is_file() else ""
        targets = [t for t in dict.fromkeys(_MAKE_TARGET.findall(text)) if t != ".PHONY"]
        rows = [
            f"targets of the root Makefile: {', '.join(targets[:40]) or 'none'}"
            if text
            else "the project has no root Makefile"
        ]
        for folder in dict.fromkeys(self.folders):
            at = ("ls-files", "-coz", "--exclude-standard", "--", folder)
            names = sorted({n for n in git(self.root, *at).stdout.split("\0") if n})
            more = f" and {len(names) - _MAX_LISTED} more" if len(names) > _MAX_LISTED else ""
            listed = ", ".join(one_line(n, 200) for n in names[:_MAX_LISTED])
            rows.append(f"all files in {folder}/: {listed or 'none'}{more}")
        if self.ran:
            commands = [r.partition(": ") for r in self.ran]
            listed = "; ".join(
                f"`{one_line(c, 300)}` in {one_line(w, 200)}/" for w, _, c in commands
            )
            rows.append(f"setup commands that ran: {listed}")
        homes = [python_home(self.root, f) for f in self.folders]
        for folder in dict.fromkeys(["", *(f for f in (*self.folders, *homes) if f != ".")]):
            rows += self.installed(folder)
        return "What is there (looked up for you, no command is needed):\n" + "\n".join(
            f"- {r}" for r in rows
        )

    def installed(self, folder: str) -> list[str]:
        here, where = self.root / folder, f"{folder}/" if folder else ""
        out = []
        if (here / ".venv").is_dir():
            have = python_packages(here / ".venv")
            listed = ", ".join(f"{n} {v}" for n, v in list(have.items())[:40]) or "no package"
            version = _python_version(here / ".venv")
            out.append(f"installed in {where}.venv (Python {version}): {listed}")
        if have := _node_packages(here):
            listed = ", ".join(f"{n} {v}" for n, v in list(have.items())[:40])
            out.append(f"packages of {where}package.json: {listed}")
        return out


__all__ = [
    "HEADER",
    "Facts",
    "Kit",
    "Limits",
    "Names",
    "file_problems",
    "importable",
    "kit_for",
    "live_example",
    "package_name",
    "python_home",
    "run_problem",
    "slug",
]

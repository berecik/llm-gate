# SPDX-License-Identifier: AGPL-3.0-or-later
"""The part of a judge that needs no model (``llm-gate add`` for its module, ``llm-gate new``
for each service; docs/NEW-PROJECT.md §4 and §9): the makefile, the settings of its test runner, a smoke test and the
smallest program that can be asked something, from what is installed for the module.

A :class:`Kit` is that for one test runner. :func:`kit_for` finds the one that fits by the
files that are there; no program is started for it. When none fits, a model writes the
makefile. :func:`file_problems` holds a test file that a model wrote against the limits, and
:func:`facts` is what each of these models is told, so that it need not look for it.
"""

from __future__ import annotations

import ast
import json
import keyword
import os
import posixpath
import re
import shutil
import sys
import tomllib
import warnings
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from itertools import pairwise
from pathlib import Path, PurePosixPath
from typing import Any

from llm_gate.agent import plainfile
from llm_gate.agent.checks import _MAKE_TARGET, ChecksError, discover, plain_words
from llm_gate.agent.copyacts import acts_on_copy
from llm_gate.agent.fetchstub import fetch_problem
from llm_gate.agent.stubs import new_stub
from llm_gate.agent.testguard import _ANSI, _LEX, _blank, read_tests, readable
from llm_gate.agent.webtext import one_line
from llm_gate.agent.workspace import git

#: The first line of a makefile that is llm-gate's own.
HEADER = "# Written by llm-gate, not by a model. No agent changes this file."
#: What may stand in a makefile and a shell line as it is.
_PLAIN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_./-]*")
_SKIPPED = frozenset({".venv", "venv", "node_modules", "target", "dist", "build", ".git"})
_MAX_LISTED = 60
#: Seconds for one file of acceptance tests, before it is stopped.
FILE_LIMIT_S = 120
#: … and for all of them where the runner takes them in one go.
_ALL_LIMIT_S = 600
#: … and for all unit tests of a service: they are small, and `check` runs after every round.
_UNIT_LIMIT_S = 300
#: Python with ``-I`` looks neither in the current folder nor in PYTHONPATH, so a file of the
#: project cannot stand in for the test runner. The project's folders are added once it is loaded.
_PY_START = """\
# The runner is loaded first, and only then the project's folders can be imported from: no
# pytest.py or sitecustomize.py of the project takes its place.
START := import os, sys; sys.dont_write_bytecode = True; import pytest; \\
  sys.path[:0] = os.environ["PYTHONPATH"].split(os.pathsep); sys.path.append(os.getcwd()); \\
  sys.exit(pytest.main())
"""
#: Before a runner that has no limit of its own; without coreutils there is none.
_LIMIT = (
    "# A test that hangs is stopped by `timeout` of the coreutils, where that is installed.\n"
    "LIMIT := $(shell command -v timeout >/dev/null 2>&1 && echo timeout -k 5)"
)
_HANGS = "a test in it hangs"
_IMPORT_HANGS = "a test hangs, or what is loaded for it (a file that starts a server on import)"


@dataclass(frozen=True)
class Kit:
    """What llm-gate writes for one test runner, and how a test for it looks."""

    name: str
    makefile: str
    files: Mapping[str, str]  # beside the makefile: path in the project → text
    skeleton: Mapping[str, str]  # the same, in the module's folder; {} = there is a program
    pattern: str  # of a test file, with {id} or {slug}
    start: str  # how a test reaches the module
    example: str  # a test of a feature `hello`
    unit: str  # where the builders' unit tests go
    live: str = ""  # a test against a real service, see :func:`live_example`; "" = none is known
    notes: str = ""
    #: What a test may import, in words.
    imports: str = "Only the standard library, the test runner and what is installed."
    package: str = ""  # what a Python test imports of the module
    django: str = ""  # the folder of the manage.py that runs the tests; "" = it is no Django app
    types: str = ""  # the target that holds the tests' own types against the module's; "" = none
    #: Targets of ``check`` that run the module's own scripts. What is red before anything is
    #: built is left out (:func:`without_target`): no agent could make it green.
    scripts: tuple[str, ...] = ()

    def test_file(self, fid: str) -> str:
        return self.pattern.format(id=fid, slug=slug(fid))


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


def _limited(command: str, seconds: int, *, cwd: str = "", hangs: str = _HANGS) -> str:
    """One shell line: ``command`` with a time limit; sets ``rc`` when it fails, and says so
    when the limit ended it. ``cwd``: from the root of the project."""
    line = f"$(if $(LIMIT),$(LIMIT) {seconds}) {command}"
    line = f"(cd {cwd} && {line})" if cwd else line
    return (
        f"{line}; c=$$?; [ $$c = 0 ] || rc=1; "
        f'case $$c in 124|137) echo "$$t: stopped after {seconds} s: {hangs}";; esac'
    )


def _whole(target: str, command: str, seconds: int, *, cwd: str = "") -> str:
    """The recipe of ``target``, which is this one command, with a time limit. An import that
    never ends is stopped as well: the limits of the test runners do not see that."""
    line = _limited(command, seconds, cwd=cwd, hangs=_IMPORT_HANGS)
    return f"\t@rc=0; t={target}; {line}; exit $$rc"


def _outside(sources: list[str], path: str) -> list[str]:
    """The files of a service that is the whole project, without those of the judge."""
    return [x for x in sources if path != "." or not x.startswith("acceptance/")]


def _json(root: Path, name: str | Path) -> dict[str, Any]:
    """``name`` is a path from ``root``, and none of its folders may be a link."""
    try:
        data = json.loads(plainfile.read_text(root, name))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


#: Files that would be loaded in place of a test runner, or before it.
_RUNNER_NAMES = (
    *("sitecustomize.py", "usercustomize.py"),
    *(
        f"{n}{end}"
        for n in ("pytest", "_pytest", "unittest", "django")
        for end in (".py", "/__init__.py")
    ),
)


def runner_names(folders: Iterable[str]) -> tuple[str, ...]:
    """Those names where Python looks when it runs the tests of these folders."""
    at = dict.fromkeys(p for f in folders for p in (f, f"{f}/src"))
    return tuple(posixpath.normpath(f"{p}/{n}") for p in at for n in _RUNNER_NAMES)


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


def venvs(root: Path, path: str) -> list[Path]:
    """The environments that count for the folder ``path``: its own ``.venv``, then those of
    the folders above it, up to the project's. A service or a whole project often has one for
    all that is in it."""
    here = PurePosixPath(path)
    return [v for f in (here, *here.parents) if (v := root / f / ".venv").is_dir()]


def venv_with(places: Iterable[Path], package: str) -> Path | None:
    """The first of these environments that has a Python and ``package``."""
    return next(
        (v for v in places if package in python_packages(v) and (v / "bin" / "python").exists()),
        None,
    )


def _python_version(venv: Path) -> str:
    try:
        text = plainfile.read_text(venv, "pyvenv.cfg")
    except (OSError, ValueError):
        return ""
    m = re.search(r"^version(?:_info)?\s*=\s*(\d[\w.]*)", text, re.MULTILINE)
    return m[1] if m else ""


def is_package_name(name: str) -> bool:
    """May ``name`` stand in a path below ``node_modules``?"""
    return bool(name) and not name.startswith("/") and not {"", ".", ".."} & {*name.split("/")}


def _node_packages(root: Path, path: str) -> dict[str, str]:
    data, out = _json(root, Path(path, "package.json")), dict[str, str]()
    for kind in ("dependencies", "devDependencies"):
        named = data.get(kind)
        for name in named if isinstance(named, dict) else ():
            if is_package_name(name):
                out[name] = _installed_version(root, path, name) or "not installed"
    return out


def _installed_version(root: Path, path: str, name: str) -> str:
    # `node_modules` may be linked into a worktree, and pnpm links each package.
    at = Path(os.path.realpath(root / path / "node_modules" / name))
    if "node_modules" not in at.parts and not at.is_relative_to(os.path.realpath(root)):
        return ""
    return one_line(str(_json(at, "package.json").get("version") or ""), 60)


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
    if len(below) != 1 or not _PLAIN.fullmatch(below[0]):
        return path
    return below[0] if path == "." else f"{path}/{below[0]}"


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


_NO_NAMES = Names()


def importable(
    root: Path, path: str, others: Iterable[str] = (), *, django: str = "", package: str = ""
) -> Names:
    """The names a test of the Python module in ``path`` may import. ``others``: the folders
    of other services. ``django``: the folder of the ``manage.py`` that runs the tests of the
    app ``package``. They run inside that project, so its other apps can be imported, and the
    files of the new app only through its package."""
    home, installed = django or python_home(root, path), set()
    for venv in venvs(root, home):
        for site in site_packages(venv):
            installed |= _tops(site)
    skipped = {*_SKIPPED, "src", "tests"}
    folders = [home] if django else [home, f"{home}/src"]
    own = {n for p in folders for n in _tops(root / p) if n} - skipped
    own |= {package.split(".")[0]} if package else set()
    foreign = {n for o in others for p in (o, f"{o}/src") for n in _tops(root / p) if n}
    known = {*sys.stdlib_module_names, *own, *installed}
    return Names(frozenset(own), frozenset(installed), frozenset(foreign - skipped - known))


# -- the makefile ----------------------------------------------------------------------------

_MAKE = """\
{header}
# `check` is what every change is held against, `acceptance` is what is to be built.
# One file of the acceptance tests: make -f {makefile} acceptance ONLY={one}
{limit}
{head}
ONLY ?= {only}
ifneq ($(origin ONLY),file)
$(if $(filter 1,$(words $(ONLY))),,$(error ONLY takes one file of {tests}/))
$(if $(wildcard $(ONLY)),,$(error $(ONLY) is not there: ONLY takes one file of {tests}/))
endif

.PHONY: {targets}

check: {needs}

smoke:
{smoke}

unit:
{unit}

acceptance:
ifeq ($(strip $(ONLY)),)
	@echo "no acceptance tests in {tests}/"
else
{acceptance}
endif
"""


def _makefile(tests: str, *, one: str, more: Mapping[str, str], **parts: str) -> str:
    """``more``: further targets; all but ``format`` belong to ``check``."""
    needs = ["smoke", "unit", *(t for t in more if t != "format")]
    text = _MAKE.format(
        tests=tests,
        header=HEADER,
        makefile=f"{tests}.mk",
        one=one,
        limit=_LIMIT,
        targets=" ".join(
            ["check", "acceptance", *needs, *(["format"] if "format" in more else [])]
        ),
        needs=" ".join(needs),
        **parts,
    )
    return text + "".join(f"\n{name}:\n{body}\n" for name, body in more.items())


def without_target(makefile: str, name: str) -> str:
    """A makefile of :func:`_makefile` without one of its targets."""
    text = re.sub(rf"\n{re.escape(name)}:\n(?:\t.*\n)+", "\n", makefile)
    word = re.compile(rf" {re.escape(name)}(?= |$)")
    rows = [word.sub("", r) if r.startswith((".PHONY:", "check:")) else r for r in text.split("\n")]
    return "\n".join(rows).rstrip("\n") + "\n"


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


def answers(p, port):
    for _ in range(250):
        if p.poll() is not None:
            return False
        with socket.socket() as s:
            up = s.connect_ex(("127.0.0.1", port)) == 0
        time.sleep(0.3 if up else 0.1)
        if up:  # by another program, when the service ends now: it could not have the port
            return p.poll() is None
    pytest.fail("the service does not answer")


@pytest.fixture
def url(tmp_path):
    for _ in range(3):  # another program can take the port before the service does
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        # Settings that the service needs go in here, made up; its store goes into tmp_path.
        env = {**os.environ, "PORT": str(port)}
        env.pop("PYTHONPATH", None)
        command = @COMMAND@
        p = subprocess.Popen(command, cwd="@CWD@", env=env, start_new_session=True)
        try:
            if answers(p, port):
                yield f"http://127.0.0.1:{port}"
                return
        finally:
            if p.poll() is None:
                os.killpg(p.pid, signal.SIGKILL)
            p.wait()
    raise AssertionError("the service does not answer: it has ended")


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


#: Added to the conftest of a service that answers over HTTP (``llm-gate new``). The service is
#: started inside the test, so one that is not built is a test that fails, not one that cannot run.
_PY_SERVICE = '''

import json  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import urllib.error  # noqa: E402
import urllib.request  # noqa: E402

import pytest  # noqa: E402

COMMAND = [sys.executable, "-m", "@PROGRAM@"]


class Service:
    """The real service, on a free port with an empty store of its own."""

    def __init__(self, folder):
        self.headers, self.process = {}, None
        self.said = folder / "service-output.txt"
        self.data = folder / "data"
        self.data.mkdir()
        self.env = dict(os.environ)
        self.move()

    def move(self):
        """To a free port. Another program can take it before the service does: see `start`."""
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{self.port}"
        port, data = str(self.port), str(self.data)
        self.env.update({@SETTINGS@})

    def listens(self):
        with socket.socket() as s:
            return s.connect_ex(("127.0.0.1", self.port)) == 0

    def start(self):
        if self.process is not None and self.process.poll() is None:
            return
        for mode in ("ab", "wb", "wb"):  # only the last of several starts is shown
            if self.listens():  # another program: the service is not started yet
                self.move()
            with self.said.open(mode) as out:
                self.process = subprocess.Popen(COMMAND, env=self.env, stdout=out, stderr=out)
            until = time.monotonic() + 15
            while time.monotonic() < until and self.process.poll() is None:
                up = self.listens()
                time.sleep(0.3 if up else 0.05)
                # Another program answered when the service ends now: it could not have the port.
                if up and self.process.poll() is None:
                    return
            if self.process.poll() is None:
                break
            self.move()
        ended = self.process.poll()
        state = "does not listen on its port" if ended is None else f"ended with {ended}"
        said = self.said.read_text(encoding="utf-8", errors="replace")[-1500:]
        self.stop()
        pytest.fail(f"@ID@ is not up: `python -m @PROGRAM@` {state}: {said}", pytrace=False)

    def stop(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()

    def ask(self, method, path, body=None, headers=None):
        """(status, body): the body as JSON when it is that, else as text."""
        self.start()
        data = None if body is None else json.dumps(body).encode()
        asked = {**({} if data is None else {"Content-Type": "application/json"}), **(headers or {})}
        request = urllib.request.Request(self.url + path, data, asked, method=method)
        try:
            answer = urllib.request.urlopen(request, timeout=10)
        except urllib.error.HTTPError as e:
            answer = e
        with answer:
            text = answer.read().decode("utf-8", "replace")
            self.headers = {k.lower(): v for k, v in answer.headers.items()}
        try:
            return answer.status, json.loads(text) if text else None
        except ValueError:
            return answer.status, text


@pytest.fixture
def service(tmp_path):
    s = Service(tmp_path)
    yield s
    s.stop()
'''
_PY_ASK = """\
# feature hello: greets by name


def test_hello_greets_by_name(service):
    status, body = service.ask("GET", "/hello?name=Ada")
    assert status == 200, body
    assert body == {{"text": "hello Ada"}}


def test_hello_needs_a_name(service):
    status, body = service.ask("GET", "/hello")
    assert status == 422, body
"""
_ASKED = (
    "with the fixture `service`, which conftest.py has already: `status, body = service.ask(METHOD, "
    "PATH, BODY)`, where BODY is what is sent as JSON or left out. The first call starts "
    "`python -m {program}` on a free port with an empty store, once for each test, and the "
    "fixture stops it. `service.headers` are those of the last answer, with lower-case names; "
    "`service.url` is its address. Do not start it yourself. It gets these settings: {settings}"
)


def _told(settings: Mapping[str, str]) -> str:
    return ", ".join(f"{k} ({SETTINGS[v]})" for k, v in settings.items())


_PY_VALUES = {"port": "port", "host": '"127.0.0.1"', "dir": "data"}
_JS_VALUES = {"port": "String(port)", "host": '"127.0.0.1"', "dir": "data"}
#: What a setting of a service holds in a test.
SETTINGS = {
    "port": "the port it listens on",
    "host": "127.0.0.1",
    "dir": "a folder for its data, empty at first",
    "file": "a file for its data, which is not there at first",
}


def _source(settings: Mapping[str, str], known: Mapping[str, str], file: str) -> str:
    """Name → value in the source of a language. ``file``: one in the folder of the data."""
    rows = (f'"{k}": {known.get(v) or file.replace("@", k.lower())}' for k, v in settings.items())
    return ", ".join(rows)


def _project_name(folder: Path) -> str:
    try:
        data = tomllib.loads(plainfile.read_text(folder, "pyproject.toml"))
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
    for venv in venvs(root, path):
        for site in site_packages(venv):
            taken |= _tops(site)
    return f"{name}_app" if name in taken or keyword.iskeyword(name) else name


def _packages(sources: Iterable[str]) -> list[str]:
    """The packages at the top of a project, or of its ``src``, by their files."""
    found = [s.removesuffix("/__init__.py") for s in sources if s.endswith("/__init__.py")]
    return [f for f in found if "/" not in f.removeprefix("src/") and not f.startswith("test")]


#: Words of a stack that say that the module is Python, where its folder does not yet.
_PYTHON_STACK = re.compile(r"\b(?:python|fastapi|flask|litestar|starlette|typer)\b", re.IGNORECASE)
_OTHER_MANIFESTS = ("package.json", "go.mod", "Cargo.toml", "pubspec.yaml")


def _other_language(folder: Path) -> bool:
    return any((folder / n).is_file() for n in _OTHER_MANIFESTS)


#: What keeps a tool that runs at the root of the project out of the judge's folder: nobody may
#: mend what it would find there.
_PY_APART = {
    "ruff": " --config 'extend-exclude=[\"acceptance\"]'",
    "black": " --extend-exclude '^/acceptance/'",
    "mypy": " --exclude '^acceptance/'",
}


def _python_tools(have: Mapping[str, str], path: str, *, types: bool = True) -> dict[str, str]:
    """The targets for the formatter and the linters that are installed."""
    at, more = f"cd {path} && $(PY) -I -m", {}
    tool = next((t for t in ("ruff", "black") if t in have), "")
    if tool:
        command = "ruff format" if tool == "ruff" else "black"
        apart = _PY_APART[tool] if path == "." else ""
        more["format-check"] = f"\t{at} {command}{apart} --check ."
        more["format"] = f"\t{at} {command}{apart} ."
    apart = _PY_APART["ruff"] if path == "." else ""
    lint = [f"\t{at} ruff check{apart} ."] if "ruff" in have else []
    if types and "mypy" in have:
        lint.append(f"\t{at} mypy{_PY_APART['mypy'] if path == '.' else ''} .")
    if lint:
        more["lint"] = "\n".join(lint)
    return more


def _python(
    root: Path,
    path: str,
    module: str,
    kind: str,
    key: str,
    stack: str,
    settings: Mapping[str, str] | None = None,
) -> Kit | None:
    path = python_home(root, path)
    folder = root / path
    sources = _outside(_sources(folder, (".py",)), path)
    marks = (".venv", "pyproject.toml", "setup.py", "requirements.txt")
    # Of an empty folder the stack says what it is, and the environment is one above it.
    said = bool(_PYTHON_STACK.search(stack)) and not _other_language(folder)
    if not sources and not said and not any((folder / n).exists() for n in marks):
        return None
    venv = venv_with(venvs(root, path), "pytest")
    if venv is None:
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
    venv_path = venv.relative_to(root).as_posix()
    limits = "pytest-timeout" in have
    run = f"$(PYTEST){' --timeout=60' if limits else ''} -c {tests}/pytest.ini"
    each = _limited(f"{run} $$t", FILE_LIMIT_S)
    unit = _whole("unit", f"$(PYTEST){config} {path}/tests", _UNIT_LIMIT_S).removeprefix("\t@")
    accept = (
        f"\tLLM_GATE_ACCEPTANCE=1 {run} $(ONLY)"
        if limits
        else f"\t@rc=0; for t in $(ONLY); do LLM_GATE_ACCEPTANCE=1 {each}; done; exit $$rc"
    )
    conftest, notes = _PY_CONFTEST, ""
    program = package or script
    if settings is not None and program and kind != "library":
        conftest += _PY_SERVICE.replace("@PROGRAM@", program).replace("@ID@", module)
        conftest = conftest.replace("@SETTINGS@", _source(settings, _PY_VALUES, 'f"{data}/@"'))
        shown, start = _PY_ASK, _ASKED.format(program=program, settings=_told(settings))
        notes = " To see that data survive: `service.stop()`, then `service.start()`."
    return Kit(
        name="pytest",
        makefile=_makefile(
            tests,
            one=f"{tests}/test_ID.py",
            only=f"$(sort $(wildcard {tests}/test_*.py))",
            head=(
                f'PY := "$(CURDIR)/{venv_path}/bin/python"\n'
                f"export PYTHONPATH := $(CURDIR)/{path}/src:$(CURDIR)/{path}\n"
                "export PYTHONDONTWRITEBYTECODE := 1\n"
                f"{_PY_START}PYTEST := $(PY) -I -c '$(START)' -q --tb=short -p no:cacheprovider"
                + (
                    "\n# An acceptance test that hangs is stopped by pytest-timeout: it is installed."
                    if limits
                    else ""
                )
            ),
            smoke=_whole(
                "smoke", f"$(PYTEST) -c {tests}/pytest.ini {tests}/smoke.py", FILE_LIMIT_S
            ),
            unit=f'\t@if [ ! -d {path}/tests ]; then echo "no unit tests in {path}/tests yet"; '
            f"exit 0; fi; {unit}",
            acceptance=accept,
            more=_python_tools(have, path),
        ),
        files={
            f"{tests}/pytest.ini": "[pytest]\n",
            f"{tests}/conftest.py": conftest,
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
        package=package or script,
        notes="Take names that are not there yet inside a test (`table.show()`), not in an import at "
        "the top: a file that cannot be loaded now does not count." + notes,
    )


# -- Django ----------------------------------------------------------------------------------

_DJ_SMOKE = """\
# Written by llm-gate: the project loads with this module in it, and the test database that
# Django makes answers. What the module does is asked elsewhere.
import pathlib

from django.db import connection
from django.test import SimpleTestCase, TestCase

FOLDER = pathlib.Path("@PATH@")
NO_DATABASE = connection.settings_dict["ENGINE"] == "django.db.backends.dummy"


class Loads(SimpleTestCase):
    def test_every_file_compiles(self):
        for p in FOLDER.rglob("*.py"):
            if not {".venv", "node_modules"} & set(p.parts):
                compile(p.read_text(encoding="utf-8"), str(p), "exec")
@LOADS@

class Database(SimpleTestCase if NO_DATABASE else TestCase):
    def test_the_test_database_answers(self):
        if not NO_DATABASE:
            connection.ensure_connection()
"""
#: Starts as the test runner of `manage.py test`, so the settings are those of the tests:
#: some projects choose others by that word. It makes no database and runs no test.
_DJ_NAMES = """\
# Written by llm-gate. Django deletes a test database that is there already, unasked
# (--noinput). So no test runs when that is one of the project's own databases.
import os

from django.db import connections

MEMORY = (":memory:", "mode=memory")


def name_of(value):
    text = str(value or "")
    return (os.path.realpath(text) if os.sep in text or os.path.exists(text) else text).casefold()


def problems():
    settings = {alias: connections[alias].settings_dict for alias in connections}
    own = {name_of(s["NAME"]): alias for alias, s in settings.items() if s.get("NAME")}
    for alias, s in settings.items():
        test = s.get("TEST") or {}
        if s["ENGINE"] == "django.db.backends.dummy" or test.get("MIRROR"):
            continue
        try:
            used = str(connections[alias].creation._get_test_db_name())
        except Exception:
            if test.get("NAME"):
                yield (
                    f"the name of the test database of {alias!r} is not known, and "
                    f"DATABASES[{alias!r}]['TEST']['NAME'] is set. Take that setting out"
                )
            continue
        if any(m in used for m in MEMORY):
            continue
        if name_of(used) in own:
            yield (
                f"the test database of {alias!r} would be {os.path.basename(used)!r}, which is "
                f"the real database of {own[name_of(used)]!r}. Give "
                f"DATABASES[{alias!r}]['TEST']['NAME'] a name that no database has"
            )


class Look:
    def __init__(self, **options):
        pass

    def run_tests(self, *labels, **options):
        found = list(problems())
        for text in found:
            print(f"llm-gate: no test was run: {text}", flush=True)
        return len(found)
"""
_DJ_LOADS = """
    def test_the_app_can_be_imported(self):
        import importlib

        importlib.import_module("@PACKAGE@")
"""
_DJ_APP = """\
from django.apps import AppConfig


class @CLASS@Config(AppConfig):
    name = "@PACKAGE@"
"""
_DJ_EXAMPLE = """\
# feature hello: greets by name
from django.test import TestCase


class HelloTests(TestCase):
@MODEL@    def test_hello_is_served(self):
        r = self.client.get("/hello/", {"name": "Ada"})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.json(), {"text": "hello Ada"})
"""
_DJ_MODEL = """\
    def test_hello_greets_by_name(self):
        from @PACKAGE@.models import Greeting

        greeting = Greeting.objects.create(name="Ada")
        self.assertEqual(greeting.text(), "hello Ada")

"""
#: Django as a part of the stack itself: not "reads the Django API", which any program may.
_DJANGO_STACK = re.compile(
    r"(?:^|[,;/+&(]|\b(?:with|and|on)\b)\s*django\b(?!['-]|\s+(?:api|service|backend|server|site|"
    r"project|app)\b)",
    re.IGNORECASE,
)


def says_django(stack: str) -> bool:
    return bool(_DJANGO_STACK.search(stack))


def django_home(root: Path, path: str, stack: str, *, inside: bool = False) -> str:
    """The folder of the ``manage.py`` that runs the tests of the module in ``path``: its own,
    or the nearest above it when the specification puts the module ``inside`` a service or
    its stack is Django. ``""`` = the module is no part of a Django project. A project that is
    elsewhere could not import it."""

    def there(folder: str) -> bool:
        return (root / folder / "manage.py").is_file()

    if there(path):
        return path
    if not inside and not says_django(stack):
        return ""
    if _other_language(root / path) and not _sources(root / path, (".py",)):
        return ""
    return next((f for f in map(str, PurePosixPath(path).parents) if there(f)), "")


def django_script(root: Path, home: str) -> str:
    """The script that runs the tests of the Django project in ``home``, from ``root``. A project
    may close its plain ``manage.py`` to agents and have a launcher of that name in another
    folder: the one that a check of the project calls with ``test``, else ``scripts/manage.py``
    when it is there, else ``manage.py``."""
    own = posixpath.normpath(f"{home}/manage.py")
    try:
        checks, _ = discover(root)
    except ChecksError:
        checks = []
    named = []
    for folder, words in filter(None, map(plain_words, checks)):
        for word, after in pairwise(words):
            if after == "test" and PurePosixPath(word).name == "manage.py":
                named.append(posixpath.normpath(f"{folder}/{word}"))

    def fits(script: str) -> bool:
        if not _PLAIN.fullmatch(script) or not plainfile.is_file(root, script):
            return False
        # One beside packages is the manage.py of another project.
        at = PurePosixPath(script).parent
        return script == own or (
            str(at.parent) == home and not any((root / at).glob("*/__init__.py"))
        )

    launcher = posixpath.normpath(f"{home}/scripts/manage.py")
    return next((s for s in [*named, launcher] if fits(s)), own)


def django_package(path: str, home: str) -> str:
    """The name by which the project in ``home`` imports the app in ``path``; ``""`` when that
    folder is the project itself. ``ValueError`` when it cannot have one."""
    here = PurePosixPath(path)
    if path == home:
        return ""
    parts = here.relative_to(home).parts if here.is_relative_to(home) else here.parts[-1:]
    if bad := [p for p in parts if not (p.isidentifier() and p.isascii()) or keyword.iskeyword(p)]:
        raise ValueError(
            f"{path}: a Django app is a Python package, and none can be called {bad[0]!r}. Give "
            f"module.path a name such as {re.sub(r'[^A-Za-z0-9_]', '_', bad[0])!r}"
        )
    return ".".join(parts)


def _django(root: Path, path: str, module: str, home: str) -> Kit | None:
    """Django's own test runner, through :func:`django_script`: it needs nothing beside
    Django, and it makes the test database from the project's settings."""
    venv = venv_with(venvs(root, home), "django")
    if venv is None or (home != "." and not _PLAIN.fullmatch(home)):
        return None
    package, tests = django_package(path, home), f"acceptance/{module}"
    skeleton: dict[str, str] = {}
    if package and not _sources(root / path, (".py",)):  # as `manage.py startapp` makes it
        name = "".join(w.capitalize() for w in package.rpartition(".")[2].split("_"))
        skeleton = {
            f"{path}/__init__.py": "",
            f"{path}/apps.py": _DJ_APP.replace("@CLASS@", name).replace("@PACKAGE@", package),
            f"{path}/migrations/__init__.py": "",
        }
    manage = "manage.py" if home == "." else f"{home}/manage.py"
    script = django_script(root, home)
    loads = _DJ_LOADS.replace("@PACKAGE@", package) if package else ""
    model = _DJ_MODEL.replace("@PACKAGE@", package) if package else ""
    how = f"import it inside the test (`from {package}.models import …`), or " if package else ""
    makefile = (
        _makefile(
            tests,
            one=f"{tests}/test_ID.py",
            only=f"$(wildcard {tests}/test_*.py)",
            head=(
                f'PY := "$(CURDIR)/{venv.relative_to(root).as_posix()}/bin/python"\n'
                "export PYTHONDONTWRITEBYTECODE := 1\n"
                "# --noinput: a test database that a stopped run left is made anew, unasked.\n"
                f"DJANGO := $(PY) {script} test --noinput\n"
                "# The test database may be none of the project's own: see the file named here.\n"
                f'NAMES := PYTHONPATH="$(CURDIR)/{tests}$${{PYTHONPATH:+:$$PYTHONPATH}}" '
                "$(DJANGO) --testrunner llm_gate_databases.Look\n"
                "PATTERN = $(if $(filter 1,$(words $(ONLY))),$(notdir $(ONLY)),test_*.py)"
            ),
            smoke=_whole("smoke", f"$(DJANGO) --pattern smoke.py {tests}", FILE_LIMIT_S),
            unit=_whole("unit", f"$(DJANGO) {package or path}", _UNIT_LIMIT_S),
            # Django takes a folder and a pattern, not the path of a file.
            acceptance="\t@rc=0; t='$(PATTERN)'; "
            + _limited(f'$(DJANGO) --pattern "$(PATTERN)" {tests}', _ALL_LIMIT_S)
            + "; exit $$rc",
            more=_python_tools(python_packages(venv), path, types=False),
        )
        + "\n.PHONY: databases\nsmoke unit acceptance: databases\ndatabases:\n\t@$(NAMES)\n"
    )
    return Kit(
        name=f"Django's own (`{posixpath.relpath(script, home)} test`)",
        makefile=makefile,
        files={
            f"{tests}/llm_gate_databases.py": _DJ_NAMES,
            f"{tests}/conftest.py": _PY_CONFTEST,  # for a project that runs pytest itself
            f"{tests}/smoke.py": _DJ_SMOKE.replace("@PATH@", path).replace("@LOADS@", loads),
        },
        skeleton=skeleton,
        pattern=f"{tests}/test_{{slug}}.py",
        start=f"{how}ask its addresses with `self.client` of `django.test.TestCase`. It runs inside "
        f"the Django project of {manage}, whose other apps can be imported too",
        example=_DJ_EXAMPLE.replace("@MODEL@", model),
        unit=f"{path}/tests/ (test_*.py and an empty __init__.py; not beside a tests.py)",
        package=package,
        django=home,
        notes="Import what is not built yet inside the test, not at the top and not in "
        "setUpTestData: then no test of the file runs, and it does not count. The database is "
        "the empty one that Django makes for the tests: create what a test needs in it. Write no "
        "settings and no conftest.",
    )


#: The errors of a database that does not answer, not those of a missing table.
_NO_DATABASE = re.compile(
    r"^(?:django\.db\.utils|psycopg2?(?:\.\w+)*|MySQLdb(?:\.\w+)*|pymysql(?:\.\w+)*|sqlite3)\."
    r"(?:OperationalError|InterfaceError|DatabaseError): .*(?:connect|refused|timeout "
    r"expired|authentication failed|[Aa]ccess denied|could not translate|does not exist|"
    r"unable to open).*$"
    r"|^Got an error (?:re)?creating the test database: (?!.*already exists).*$"
    r"|^django\.core\.exceptions\.ImproperlyConfigured: Error loading \w+.*\b(?:module|driver)\b.*$",
    re.MULTILINE,
)


_OWN_DATABASE = re.compile(r"^llm-gate: no test was run: .*$", re.MULTILINE)


def own_database(output: str) -> str:
    """What :data:`_DJ_NAMES` said: a test database is a real one; ``""`` = it is not."""
    return " ".join(m[0].removeprefix("llm-gate: ") for m in _OWN_DATABASE.finditer(output))


def database_problem(output: str) -> str:
    """The line in which Django says that it cannot have its test database; ``""`` = none."""
    m = _NO_DATABASE.search(output)
    return one_line(m[0], 300) if m else ""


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
// Written by llm-gate: the module's own vitest and its own settings, for the tests in this folder.
import {{ existsSync, realpathSync }} from "node:fs";
import {{ createRequire }} from "node:module";
import {{ dirname, relative, resolve }} from "node:path";
import {{ fileURLToPath, pathToFileURL }} from "node:url";

const project = fileURLToPath(new URL("../../", import.meta.url));
const root = resolve(project, "{path}");
const tests = `${{project}}{tests}`;

// The settings of the module as they are now. What is taken over of them: see below.
async function own() {{
  const kinds = ["ts", "mts", "cts", "js", "mjs", "cjs"];
  const files = ["vitest", "vite"].flatMap((name) => kinds.map((k) => `${{root}}/${{name}}.config.${{k}}`));
  const file = files.find((f) => existsSync(f));
  if (!file) return {{}};
  const vitest = createRequire(`${{root}}/package.json`).resolve("vitest/package.json");
  const vite = createRequire(realpathSync(vitest)).resolve("vite");
  const api = await import(pathToFileURL(vite).href);
  const load = api.loadConfigFromFile ?? api.default.loadConfigFromFile;
  const found = await load({{ command: "serve", mode: "test" }}, file, root);
  return found?.config ?? {{}};
}}

// A package that a test here names is the one that the module has installed.
const packages = {{
  name: "llm-gate-packages",
  enforce: "pre",
  resolveId(source, importer, options) {{
    if (!importer?.startsWith(tests) || /^([./\\0]|node:|[a-z]+:)/i.test(source)) return null;
    return this.resolve(source, `${{root}}/package.json`, {{ ...options, skipSelf: true }});
  }},
}};

// A file of the module that is not there yet fails when a test imports it, not when the file
// with the tests is read: so an `await import("…")` inside a test fails that test alone.
const NOT_BUILT = "\\0llm-gate-not-built:";
const absent = {{
  name: "llm-gate-not-built",
  enforce: "pre",
  async resolveId(source, importer, options) {{
    const from = importer?.split("?")[0];
    if (!from?.startsWith(`${{tests}}/`)) return null;
    const named = source.split("?")[0];
    const file = /^\\.{{1,2}}\\//.test(named) ? resolve(dirname(from), named) : named;
    if (!file.startsWith(`${{root}}/`) || /\\/(?:node_modules|acceptance)\\//.test(file.slice(project.length - 1))) return null;
    const found = await this.resolve(source, importer, {{ ...options, skipSelf: true }});
    // The colon at the end: no other plugin takes the name for a file of its own kind.
    return found ?? `${{NOT_BUILT}}${{relative(project, file)}}:`;
  }},
  load(id) {{
    if (!id.startsWith(NOT_BUILT)) return null;
    const said = `not built yet: ${{id.slice(NOT_BUILT.length, -1)}}`;
    return `throw new Error(${{JSON.stringify(said)}});\\nexport {{}};\\n`;
  }},
}};

// The tests see what a browser would see: no code of the module runs before them. So its setup
// files and all else that names such code are left out, and only what is listed here is kept.
const mine = await own();
const its = mine.test ?? {{}};
const pick = (from, names) =>
  Object.fromEntries(names.filter((n) => from?.[n] !== undefined).map((n) => [n, from[n]]));

// The folder of an installed package, or undefined; a folder of the module's own is none.
function installed(name) {{
  const parts = /^(@[\\w.-]+\\/)?\\w[\\w.-]*/.exec(name)?.[0];
  const places = parts ? createRequire(`${{root}}/package.json`).resolve.paths(parts) : [];
  const at = places?.map((p) => `${{p}}/${{parts}}`).find((p) => existsSync(`${{p}}/package.json`));
  return at && realpathSync(at).includes("/node_modules/") ? at : undefined;
}}

const BUILT_IN = ["node", "jsdom", "happy-dom", "edge-runtime"];
const kept = pick(its, ["css", "clearMocks", "mockReset", "restoreMocks", "unstubEnvs", "unstubGlobals"]);
const named = its.environment;
if (BUILT_IN.includes(named) || (/^\\w[\\w.-]*$/.test(named ?? "") && installed(`vitest-environment-${{named}}`)))
  kept.environment = named;
// Of the options of a DOM only its address: its HTML could hold a script.
const doms = ["jsdom", "happyDOM"].filter((d) => its.environmentOptions?.[d]?.url);
kept.environmentOptions = Object.fromEntries(doms.map((d) => [d, pick(its.environmentOptions[d], ["url"])]));
kept.env = Object.fromEntries(Object.entries(its.env ?? {{}}).filter(([k]) => !/^(NODE_OPTIONS$|VITEST|RTL_)/.test(k)));
if (its.server?.deps?.inline) kept.server = {{ deps: pick(its.server.deps, ["inline"]) }};
const matchers = `${{installed("@testing-library/jest-dom")}}/dist/vitest.mjs`;
const kit = `${{tests}}/kit/setup.ts`; // the stand-in for the service, where llm-gate wrote one
const FIXED = {{
  setupFiles: [kit, matchers].filter((f) => existsSync(f)).slice(0, 1),
  globalSetup: [],
  snapshotSerializers: [],
  execArgv: [],
  runner: undefined,
  diff: undefined,
}};

// An alias may lead to the module's files (`@/…`) or to another package, but what the tests
// themselves are made of is never a file of the module.
const TOOLS = [
  "vitest", "react", "react/jsx-runtime", "react/jsx-dev-runtime", "react-dom", "react-dom/client",
  ...["react", "dom", "user-event", "jest-dom", "vue", "svelte", "preact"].map((n) => `@testing-library/${{n}}`),
];
const caught = (find) =>
  TOOLS.some((t) =>
    typeof find === "string" ? `${{t}}/`.startsWith(`${{find}}/`) || find.startsWith(`${{t}}/`) : t.search(find) >= 0,
  );
function aliases(said) {{
  const all = Array.isArray(said) ? said : Object.entries(said ?? {{}}).map(([find, replacement]) => ({{ find, replacement }}));
  const packaged = (to) => (to.startsWith("/") ? resolve(to).includes("/node_modules/") : !to.includes("..") && installed(to));
  return all.filter((a) => !caught(a.find) || (!a.customResolver && packaged(String(a.replacement))));
}}
const resolving = {{ ...mine.resolve, alias: [...aliases(its.alias), ...aliases(mine.resolve?.alias)] }};

// Text that is put into every file, the tests too.
const compiler = (said) => {{
  if (!said) return said;
  const {{ jsxInject, inject, banner, footer, ...rest }} = said;
  return rest;
}};

// A plugin of the module may change the settings when they are read: these stay as they are here.
const settled = {{
  name: "llm-gate-settings",
  enforce: "post",
  config: {{
    order: "post",
    handler(config) {{
      Object.assign(config.test, FIXED);
    }},
  }},
}};

export default {{
  ...mine,
  ...("esbuild" in mine && {{ esbuild: compiler(mine.esbuild) }}),
  ...("oxc" in mine && {{ oxc: compiler(mine.oxc) }}),
  root,
  resolve: resolving,
  plugins: [...(mine.plugins ?? []), settled, absent, packages],
  server: {{ ...mine.server, fs: {{ ...mine.server?.fs, allow: [project] }} }},
  test: {{
    ...kept,
    ...FIXED,{page}
    testTimeout: 30000, // a test that waits for ever fails, and the others still run
    hookTimeout: 30000,
    dir: tests,
    include: ["**/accept_*.{{ts,tsx}}"],
    exclude: ["**/node_modules/**"],
    projects: undefined,
    globals: true,
    watch: false,
    passWithNoTests: false,
    coverage: {{ enabled: false }},
    reporters: ["default"],
  }},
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
  let p, port;
  let up = false;
  const ended = () => p.exitCode !== null || p.signalCode !== null;
  try {
    // Another program can take the port before the service does: then once more, on a new one.
    for (let n = 0; n < 3 && !up && (!p || ended()); n++) {
      port = await freePort();
      // Settings that the service needs go in here, made up.
      const env = { ...process.env, PORT: String(port) };
      p = spawn(@PROGRAM@, @ARGS@, { cwd: "@CWD@", env, detached: true, stdio: "ignore" });
      for (let i = 0; i < 250 && !up && !ended(); i++) {
        up = await answers(port);
        await sleep(up ? 300 : 100);
      }
      up &&= !ended(); // it was another program when the service ends now
    }
    if (!up) throw new Error("the service does not answer");
    const url = `http://127.0.0.1:${port}`;
@USE@
  } finally {
    if (p && !ended()) process.kill(-p.pid, "SIGKILL");
  }
}@TIMEOUT@);
"""


#: The settings for the types of the tests: those of the module, with its packages, which are
#: in no folder above the tests.
_TS_CONFIGS = ("tsconfig.app.json", "tsconfig.json")


def _ts_paths(folder: Path, name: str, up: str) -> dict[str, list[str]]:
    """The module's own aliases (``@/*``) as seen from the tests. Those of a file that its
    settings extend are not followed."""
    try:
        text = plainfile.read_text(folder, name)
        plain = _LEX.sub(lambda m: "" if m[0].startswith(("//", "/*")) else m[0], text)
        options = json.loads(re.sub(r",(\s*[}\]])", r"\1", plain)).get("compilerOptions") or {}
        base = f"{up}/{options.get('baseUrl') or '.'}"
        return {
            str(k): [posixpath.normpath(f"{base}/{x}") for x in v]
            for k, v in (options.get("paths") or {}).items()
        }
    except (OSError, ValueError, AttributeError, TypeError):
        return {}


def _ts_config(folder: Path, path: str) -> str:
    """``""`` when the module has no settings for TypeScript."""
    name = next((n for n in _TS_CONFIGS if (folder / n).is_file()), "")
    if not name:
        return ""
    up = f"../../{path}"
    packages = f"{up}/node_modules"
    options = {
        "noEmit": True,
        "composite": False,
        "incremental": False,
        "typeRoots": [f"{packages}/@types", packages],
        "paths": {
            **_ts_paths(folder, name, up),
            "*": [f"{packages}/@types/*", f"{packages}/*"],
        },
    }
    data = {
        "extends": f"{up}/{name}",
        "compilerOptions": options,
        "files": [],
        "include": ["./accept_*.ts", "./accept_*.tsx"],
    }
    return json.dumps(data, indent=2) + "\n"


#: Scripts of a package.json that belong to its check: our target → their names.
_NODE_SCRIPTS = {
    "lint": ("lint",),
    "typecheck": ("typecheck", "type-check", "check-types"),
    "build": ("build",),
}


def node_scripts(root: Path, path: str) -> list[str]:
    """The names of the scripts in the package.json of ``path``."""
    said = _json(root, Path(path, "package.json")).get("scripts")
    return [one_line(str(k), 60) for k in said][:40] if isinstance(said, dict) else []


def _node_scripts(root: Path, path: str) -> dict[str, str]:
    """Target → the script to run. Only one whose first program is installed: `npx` could
    fetch it; and none that rewrites files."""
    folder, said = root / path, _json(root, Path(path, "package.json")).get("scripts")
    said = said if isinstance(said, dict) else {}
    out = {}
    for target, names in _NODE_SCRIPTS.items():
        for name in names:
            command = said.get(name)
            if not isinstance(command, str) or re.search(r"--(?:fix|write)\b", command):
                continue
            words = [w for w in command.split() if not re.fullmatch(r"\w+=\S*", w)]
            tool = words[0] if words else ""
            if tool == "node" or (tool and (folder / "node_modules/.bin" / tool).exists()):
                out[target] = name
                break
    return out if shutil.which("npm") else {}


#: A project with one of these has its tests in a runner that we do not know.
OTHER_RUNNERS = ("jest", "mocha", "@playwright/test")
#: What a page is rendered in, and with what.
DOMS = ("jsdom", "happy-dom")
RENDERED_BY = frozenset({"react", "@testing-library/react"})
_JS_APART = " --ignore-pattern 'acceptance/**'"
#: A page (``llm-gate new``): its tests need a browser's names, and nothing a test put in the
#: place of `fetch` is there in the next one.
_JS_PAGE = """
    environment: kept.environment ?? "@DOM@",
    unstubGlobals: true,"""
_APPS = ("src/App.tsx", "src/App.jsx", "src/App.ts", "src/App.js")
#: The stand-in knows one request. The rest gets a 404 and no exception: a page that loads more
#: at its start, for features that come later, must neither crash nor show this answer twice.
_JS_SCREEN = """\
// feature hello: greets by the name that was typed
import { fireEvent, render, screen, within } from "@testing-library/react";
import { expect, test, vi } from "vitest";

test("hello greets the name that was typed", async () => {
  const asked: { method: string; path: string; body: unknown }[] = [];
  vi.stubGlobal("fetch", async (to: string | URL | Request, init?: RequestInit) => {
    const path = new URL(to instanceof Request ? to.url : String(to), "http://localhost").pathname;
    const method = init?.method ?? "GET";
    asked.push({ method, path, body: init?.body ? JSON.parse(String(init.body)) : undefined });
    if (method === "POST" && path === "/hello") return Response.json({ text: "hello Ada" }, { status: 201 });
    return Response.json({ error: "not found" }, { status: 404 });
  });
  const { default: App } = await import("@APP@");
  render(<App />);
  const [field] = await screen.findAllByLabelText(/name/i);
  const form = within(field!.closest("form")!); // other features add fields and buttons
  fireEvent.change(field!, { target: { value: "Ada" } });
  fireEvent.click(form.getByRole("button", { name: /greet/i }));
  expect((await screen.findAllByText("hello Ada")).length).toBeGreaterThan(0);
  expect(asked).toContainEqual({ method: "POST", path: "/hello", body: { name: "Ada" } });
});
"""
_JS_SERVICE = """\
// Written by llm-gate: starts the real service for one test, on a free port with an empty store.
import { spawn } from "node:child_process";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { connect, createServer } from "node:net";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { fileURLToPath } from "node:url";

const cwd = fileURLToPath(new URL("../../@PATH@/", import.meta.url));
const sleep = (ms) => new Promise((done) => setTimeout(done, ms));
const freePort = () =>
  new Promise((done) => {
    const s = createServer();
    s.listen(0, "127.0.0.1", () => {
      const { port } = s.address();
      s.close(() => done(port));
    });
  });
const listens = (port) =>
  new Promise((done) => {
    const c = connect(port, "127.0.0.1");
    c.on("connect", () => {
      c.destroy();
      done(true);
    });
    c.on("error", () => done(false));
  });

/** Runs `use(service)` against the service and stops it, also when the test fails. */
export async function withService(use) {
  const data = mkdtempSync(join(tmpdir(), "service-"));
  const own = JSON.parse(readFileSync(join(cwd, "package.json"), "utf8")).scripts?.start;
  const [program, args] =
    own || !existsSync(join(cwd, "main.mjs"))
      ? ["npm", ["start", "--silent"]]
      : [process.execPath, ["main.mjs"]];
  let child, port, env;
  let said = "";
  const ended = () => child.exitCode !== null || child.signalCode !== null;
  // To a free port. Another program can take it before the service does: see `start`.
  const move = async () => {
    port = await freePort();
    env = { ...process.env, @SETTINGS@ };
    service.url = `http://127.0.0.1:${port}`;
  };
  const service = {
    url: "",
    async start() {
      if (child && !ended()) return;
      for (let n = 0; n < 3; n++) {
        if (await listens(port)) await move(); // another program: the service is not started yet
        if (n) said = ""; // only the last of several starts is shown
        child = spawn(program, args, { cwd, env, detached: true });
        child.on("error", (e) => (said += e.message));
        child.stdout.on("data", (d) => (said += d));
        child.stderr.on("data", (d) => (said += d));
        for (let i = 0; i < 300 && !ended() && child.pid; i++) {
          const up = await listens(port);
          await sleep(up ? 300 : 50);
          // Another program answered when the service ends now: it could not have the port.
          if (up && !ended()) return;
        }
        if (!ended()) break;
        await move();
      }
      throw new Error(`@ID@ is not up: "${program} ${args.join(" ")}": ${said.slice(-1500)}`);
    },
    async stop() {
      if (!child?.pid || ended()) return;
      const gone = new Promise((done) => child.on("exit", done));
      process.kill(-child.pid, "SIGTERM");
      const late = setTimeout(() => process.kill(-child.pid, "SIGKILL"), 5000);
      await gone;
      clearTimeout(late);
    },
    async ask(method, path, body) {
      await service.start();
      const r = await fetch(service.url + path, {
        method,
        headers: body === undefined ? {} : { "Content-Type": "application/json" },
        body: body === undefined ? undefined : JSON.stringify(body),
        signal: AbortSignal.timeout(10000),
      });
      const text = await r.text();
      let read = text || null;
      if (/json/.test(r.headers.get("content-type") ?? "") && text) read = JSON.parse(text);
      return { status: r.status, body: read, headers: Object.fromEntries(r.headers) };
    },
  };
  try {
    await move();
    return await use(service);
  } finally {
    await service.stop();
    rmSync(data, { recursive: true, force: true });
  }
}
"""
_JS_ASK = """\
// feature hello: greets by name
{head}
import {{ withService }} from "./service.mjs";

test("hello greets by name", () =>
  withService(async (service) => {{
    const {{ status, body }} = await service.ask("GET", "/hello?name=Ada");
    {status}
    {body}
  }}));
"""
_JS_ASKED = (
    "with `withService` of ./service.mjs, which is there already: `service.ask(METHOD, PATH, BODY)` "
    "gives {{ status, body, headers }}; BODY is what is sent as JSON, or left out. It starts "
    "`npm start` in {path}/ (`node main.mjs` while package.json has no such script) on a free "
    "port with an empty store, and stops it. `await service.stop()`, then `await "
    "service.start()`, shows whether data survive. Do not start it yourself. It gets these "
    "settings: {settings}"
)


def _keeps_out(root: Path, path: str, target: str, script: str) -> bool:
    """Does a script of a service at the root of the project leave the judge's folder out?"""
    folder, package = root / path, _json(root, Path(path, "package.json"))
    command = str((package.get("scripts") or {}).get(script))
    if target == "lint":
        return bool(re.match(r"(?:eslint|oxlint)\b", command))
    named = [p for p in folder.glob("tsconfig*.json") if p.is_file()]
    texts = [plainfile.text(root, p) for p in named]
    return all(re.search(r'"(?:include|files|references)"\s*:', t) for t in texts)


def _node(
    root: Path,
    path: str,
    module: str,
    key: str,
    role: str = "",
    settings: Mapping[str, str] | None = None,
) -> Kit | None:
    folder, top = root / path, path == "."
    if not (folder / "package.json").is_file() or shutil.which("node") is None:
        return None
    have, tests = _node_packages(root, path), f"acceptance/{module}"
    here = {n for n, v in have.items() if v != "not installed"}
    if any((folder / "node_modules" / n).is_dir() for n in OTHER_RUNNERS):
        return None  # its tests belong into the runner that is there
    vitest = "vitest" in here
    kinds = (".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".vue", ".svelte")
    sources = _outside(_sources(folder, kinds), path)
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
        what = ". '!acceptance' '!contracts' '!.llm-gate' '!**/*.md'" if top else "."
        more["format-check"] = f"\t{at}/prettier --check {what}"
        more["format"] = f"\t{at}/prettier --write {what}"
    if "eslint" in here and any(folder.glob("eslint.config.*")):
        more["lint"] = f"\t{at}/eslint{_JS_APART if top else ''} ."
    scripts = _node_scripts(root, path)
    if top:  # one that reads the tests of the judge as well would be red for ever
        scripts = {t: x for t, x in scripts.items() if _keeps_out(root, path, t, x)}
    for target, script in scripts.items():
        apart = f" --{_JS_APART}" if top and target == "lint" else ""
        more[target] = f"\tcd {path} && npm run --silent {script}{apart}"
    if vitest:
        head, status, stdout = (
            'import { expect, test } from "vitest";',
            "expect(r.status, r.stderr).toBe(0);",
            'expect(r.stdout).toBe("hello Ada\\n");',
        )
        unit = "node_modules/.bin/vitest run --passWithNoTests"
        accept = f"\t{path}/node_modules/.bin/vitest run --config {tests}/vitest.config.mjs $(ONLY)"
    else:
        head, status, stdout = (
            'import assert from "node:assert/strict";\nimport { test } from "node:test";',
            "assert.equal(r.status, 0, r.stderr);",
            'assert.equal(r.stdout, "hello Ada\\n");',
        )
        unit = "node --test"
        accept = f"\tnode --test --test-timeout={FILE_LIMIT_S * 1000} $(ONLY)"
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
    dom = next((d for d in DOMS if d in here), "") if role == "page" else ""
    if vitest:
        page = _JS_PAGE.replace("@DOM@", dom) if dom else ""
        files[f"{tests}/vitest.config.mjs"] = _JS_VITEST.format(path=path, tests=tests, page=page)
    if dom and here >= RENDERED_BY and vitest:
        suffix, app = "tsx", next((a for a in _APPS if (folder / a).is_file()), _APPS[0])
        example = _JS_SCREEN.replace("@APP@", f"../../{path}/{app}")
        start = (
            "render it as the pattern below does and look at what a person sees. The service behind "
            "it is not there: put a `fetch` of the test in its place, which answers what the "
            "interface says, by method and path, and 404 for the rest, and remembers what it was "
            "asked. The page is not to know: no other module of it is replaced"
        )
    elif role == "http" and settings is not None:
        files[f"{tests}/service.mjs"] = (
            _JS_SERVICE.replace("@PATH@", path)
            .replace("@ID@", module)
            .replace("@SETTINGS@", _source(settings, _JS_VALUES, 'join(data, "@")'))
        )
        example = _JS_ASK.format(
            head=head,
            status="expect(status).toBe(200);" if vitest else "assert.equal(status, 200);",
            body='expect(body).toEqual({ text: "hello Ada" });'
            if vitest
            else 'assert.deepEqual(body, { text: "hello Ada" });',
        )
        start = _JS_ASKED.format(path=path, settings=_told(settings))
    types = ""
    if vitest and "typescript" in here and (config := _ts_config(folder, path)):
        files[f"{tests}/tsconfig.json"] = config
        types = (
            f"\n# Not part of `check`: it says what is wrong with the tests, not with the module.\n"
            f".PHONY: types\ntypes:\n\t{path}/node_modules/.bin/tsc --noEmit --pretty false "
            f"-p {tests}/tsconfig.json\n"
        )
    static = "A static import of a file that is not there yet stops the whole file: use `await "
    static += "import(…)` inside the test, with the path as plain text, as in the pattern below. "
    packages = "Packages in node_modules cannot be imported from this folder."
    if vitest:
        packages = "Packages that the module has installed can be imported by their names."
        if (folder / "node_modules/@testing-library").is_dir():
            packages += (
                " What a page loads is there later than the page: wait for it (`await "
                "screen.findAllBy…`, `await waitFor(…)`), never read it at once. A test only looks at "
                "the page: what it moves or removes there is gone for the page too. Read from a copy "
                "(`.cloneNode(true)`) if you must cut a part out; click and change only the live "
                "control, for the page never hears of an event on a copy. Look for a control inside "
                "its form or row (`within(form).getBy…`), never page-wide: other features add more "
                "controls with similar names, and show the same data again: `screen.getBy…` and "
                "`screen.findBy…` throw when they find two. An option of a select is known by its text alone: find "
                "the option with that text and set the select to its `value`, whatever that is. The "
                "`textContent` of a select is that of all its options: `selectedOptions[0]` is the chosen one."
            )
    return Kit(
        name="vitest" if vitest else "node --test",
        types="types" if types else "",
        scripts=tuple(scripts),
        makefile=_makefile(
            tests,
            one=f"{tests}/accept_ID.{suffix}",
            only=f"$(sort $(wildcard {tests}/accept_*.*))",
            head="export CI := 1",
            smoke=_whole("smoke", f"node --test {tests}/smoke.mjs", FILE_LIMIT_S),
            unit=_whole("unit", unit, _UNIT_LIMIT_S, cwd=path),
            acceptance=accept,
            more=more,
        )
        + types,
        files=files,
        skeleton=skeleton,
        pattern=f"{tests}/accept_{{id}}.{suffix}",
        start=start,
        example=example,
        live=_JS_LIVE.replace("@HEAD@", head)
        .replace("@SYNC@", ", spawnSync" if starts else "")
        .replace("@USE@", use)
        .replace("@TIMEOUT@", ", 60000" if vitest else ""),
        unit=f"{path}/, named *.test.{'ts' if vitest else 'mjs'}"
        + ("; the acceptance tests do not load the module's test setup files" if vitest else ""),
        notes=static + packages,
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
#: Go and Rust: the program is compiled in the same time.
_COMPILED_S = 300


def _go(root: Path, path: str, module: str) -> Kit | None:
    try:
        manifest = plainfile.read_text(root, Path(path, "go.mod"))
    except (OSError, ValueError):
        return None
    if shutil.which("go") is None:
        return None
    m, tests = re.search(r"^go (\d[\w.]*)", manifest, re.MULTILINE), f"acceptance/{module}"
    more = {"lint": f"\tcd {path} && go vet ./..."}
    if shutil.which("gofmt"):
        what = path
        if path == ".":
            what = "$$(find . -name '*.go' -not -path './acceptance/*')"
        more["format-check"] = (
            f'\t@out=$$(gofmt -l {what}); if [ -n "$$out" ]; then '
            'echo "not formatted: $$out"; exit 1; fi'
        )
        more["format"] = f"\tgofmt -w {what}"
    return Kit(
        name="go test",
        makefile=_makefile(
            tests,
            one=f"{tests}/ID_test.go",
            only=f"$(wildcard {tests}/*_test.go)",
            head="export GOWORK := off",
            smoke=_whole("smoke", "go test -count=1 -v .", _COMPILED_S, cwd=f"{tests}/smoke"),
            unit=_whole("unit", "go test ./...", _COMPILED_S, cwd=path),
            acceptance=_EACH.format(
                tests=tests,
                command=f'go test -count=1 -timeout {_COMPILED_S}s -v "$$(basename "$$t")"',
            ),
            more=more,
        ),
        files={
            f"{tests}/go.mod": f"module acceptance\n\ngo {m[1] if m else '1.22'}\n",
            f"{tests}/smoke/smoke_test.go": _GO_SMOKE.format(path=path),
        },
        skeleton={}
        if _outside(_sources(root / path, (".go",)), path)
        else {f"{path}/main.go": _GO_MAIN},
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
            smoke=_whole("smoke", f"{test} smoke", _COMPILED_S, cwd=tests),
            unit=_whole("unit", "cargo test", _COMPILED_S, cwd=path),
            acceptance="\t@rc=0; for t in $(ONLY); do "
            + _limited(f'{test} "$$(basename "$$t" .rs)"', _COMPILED_S, cwd=tests)
            + "; done; exit $$rc",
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
        skeleton={} if _outside(_sources(root / path, (".rs",)), path) else {main: text},
        pattern=f"{tests}/tests/test_{{id}}.rs",
        start="`cargo run`, as in the example",
        example=_RS_RUN.format(path=path),
        unit=f"{path}/src/ or {path}/tests/",
        notes="The file is compiled alone, with the standard library only.",
    )


def kit_for(
    root: Path,
    path: str,
    module: str,
    kind: str,
    key: str = "",
    *,
    stack: str = "",
    django: str = "",
    role: str = "",
    settings: Mapping[str, str] | None = None,
) -> Kit | None:
    """The kit for the module in ``path``, by its manifest and what is installed for it;
    ``None`` when no known runner is there. ``key``: the setting that gives the module the
    address of a service it uses. ``stack``: the words of the specification, which count
    where the folder is still empty. ``django``: see :func:`django_home`.

    A service of a new project has a ``role``, and only one with a role may be the whole
    project (``.``): ``http`` is asked over its address, a ``page`` is rendered with the service
    behind it replaced, ``other`` is what a module is. ``settings``: those that an ``http``
    service gets in a test → a key of :data:`SETTINGS`."""
    if not _PLAIN.fullmatch(path) and not (path == "." and role):
        return None
    if (root / path).exists() and not plainfile.is_folder(root, path):
        return None  # reached through a link
    if django:
        return _django(root, path, module, django)
    asked = settings if role == "http" else None
    kits = [
        _python(root, path, module, kind, key, stack, asked),
        _node(root, path, module, key, role, asked),
    ]
    if kind != "library":  # a package of another module could not be imported by the tests
        kits += [_go(root, path, module), _rust(root, path, module)]
    found = [k for k in kits if k is not None]
    if len(found) != 1:  # two manifests: which one is it?
        return None
    (kit,) = found
    if path == ".":
        kit = replace(
            kit,
            makefile=kit.makefile.replace("/./", "/"),
            skeleton={posixpath.normpath(k): v for k, v in kit.skeleton.items()},
            files={k: v.replace("/./", "/") for k, v in kit.files.items()},
            example=kit.example.replace("/./", "/"),
            start=kit.start.replace("/./", "/"),
            unit=kit.unit.removeprefix("./"),
        )
    return kit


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
_JS_KINDS = (".js", ".mjs", ".cjs", ".jsx", ".ts", ".mts", ".cts", ".tsx")
_SWALLOWED = re.compile(r"\bcatch\b|\brecover\s*\(")
_RUST_TEST = re.compile(r"#\[test\]\s*(?:#\[[^\]]*\]\s*)*fn\s+(\w+)")
_URL = re.compile(r"\b(?:https?|wss?|ftp)://(?:[^\s\"'`/@]*@)?(\[[^\]]*\]|[^\s\"'`/:?#\\)<>,;]+)")
_LOCAL = re.compile(
    r"localhost|127(?:\.\d+){3}|0\.0\.0\.0|\[::1?\]|[{$%].*"
    r"|testserver|(?:.*\.)?(?:example|invalid|test|localhost|example\.(?:com|org|net))",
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


def too_long(lines: int, most: int) -> str:
    return f"it has {lines} lines; at most {most}"


def file_problems(
    name: str,
    text: str,
    limits: Limits,
    *,
    names: Names = _NO_NAMES,
    feature: str = "",
    own_path: bool = False,
) -> list[str]:
    """Why a test file that a model wrote is not taken. ``names``: what Python can import;
    ``own_path``: it may change ``sys.path``; ``feature``: the one it is for (``""`` = not known, and the file may be a helper)."""
    if new_stub(text):
        return ["it holds a placeholder of an earlier call, not the test: write the whole file"]
    out, lines = [], len(text.splitlines())
    if lines > limits.lines:
        out.append(too_long(lines, limits.lines))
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
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                compile(text, name, "exec", dont_inherit=True)  # what no syntax tree shows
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
        if kind in _JS_KINDS and (said := fetch_problem(text)):
            out.append(said)
        if m := _DOM_LIST.search(code):
            out.append(
                f"`{one_line(m[0], 60)}`: a list of the DOM is no array and has no `{m['call'] or m['call2']}`; "
                "write `Array.from(…)` around it first"
            )
        if kind in _JS_KINDS:
            out += [said for said in (page_taken(text), acts_on_copy(text)) if said]
    if hosts := sorted({h for h in _URL.findall(text) if not _LOCAL.fullmatch(h)}):
        out.append(f"it names {', '.join(hosts[:3])}: tests use no network but 127.0.0.1")
    if feature and not tests:
        out.append("the test runner finds no test in it")
    elif feature:
        word = re.compile(rf"(?<![A-Za-z0-9]){re.escape(slug(feature))}(?![A-Za-z0-9])")
        if bad := [t for t in tests if not word.search(t.replace("-", "_"))]:
            out.append(f"the name of the test {bad[0]!r} has no `{slug(feature)}` in it")
    return list(dict.fromkeys(out))


#: A method of arrays called on a list of the DOM: the types of a test say so only where the
#: element has its exact type, and the test throws as soon as the list is there.
_DOM_CALL = (
    r"\s*\??\.\s*(?P<call>map|filter|some|every|find|findIndex|reduce|flatMap|includes|join)\s*\("
)
_DOM_NAME = r"\.(?:labels|childNodes|classList)"
_DOM_LIST = re.compile(
    rf"(?:{_DOM_NAME}|\b(?:querySelectorAll|getElementsBy\w+)\([^()]*\)){_DOM_CALL}"
    # `(x.labels ?? []).some(`, and not `Array.from(x.labels ?? []).some(`
    rf"|(?<![\w$])\(\s*[\w$.?]*{_DOM_NAME}\s*\?\?\s*\[\s*\]\s*\){_DOM_CALL.replace('call', 'call2')}"
)
#: Nodes that are the test's own: copies, and what it made.
_OWN_NODE = re.compile(
    r"\bcloneNode\s*\(|\bcreate(?:Element(?:NS)?|TextNode|DocumentFragment)\s*\(|\bDOMParser\b"
)
#: A name and what it stands for: a variable, one of a loop, the parameter of a `forEach`.
_NAMED = (
    re.compile(r"\b(?:const|let|var)\s+(?P<name>\w+)\s*(?::[^=;]+)?=(?!=)(?P<of>[^;]*)"),
    re.compile(r"\b(?:const|let|var)\s+(?P<name>\w+)\s+of\s+(?P<of>[^;{]*)"),
    re.compile(r"(?P<of>[^;{}]*)\.forEach\(\s*\(?\s*(?P<name>\w+)"),
)
#: `x.remove()`, and `x.appendChild(y)`, which takes `y` from where it was.
_TAKES = re.compile(
    r"(?P<of>[^;{}]*?)(?P<call>\b\w+(?:\?|!)?\.(?:remove\(\s*\)"
    r"|(?:appendChild|removeChild|append|prepend|replaceWith)\((?P<arg>[^;,\n]*)\)))"
)


def page_taken(text: str) -> str:
    """The place where a test takes a part of the page away to look at it; ``""`` = there is
    none. The page has lost that part too, so no program can pass what comes after it."""
    code, own = _LEX.sub(_blank, text), set[str]()

    def is_own(expression: str) -> bool:
        return bool(_OWN_NODE.search(expression) or own & set(re.findall(r"\w+", expression)))

    known = -1
    while known != len(own):
        known = len(own)
        own |= {m["name"] for rx in _NAMED for m in rx.finditer(code) if is_own(m["of"])}
    for m in _TAKES.finditer(code):
        # What is moved counts, and of what is removed the whole statement.
        if not is_own(m["of"] + m["call"] if m["arg"] is None else m["arg"]):
            line, at = code.count("\n", 0, m.start("call")) + 1, m.start("call")
            return (
                f"line {line}: `{one_line(text[at : m.end('call')], 60)}` takes a part out of the page, "
                "and the page has lost it then: a test only looks. Read from a copy "
                "(`.cloneNode(true)`) if you must cut a part out; click and change only the live control"
            )
    return ""


_TS_ERROR = re.compile(r"^(\S+?)\((\d+),\d+\): error TS(\d+): (.*)$", re.MULTILINE)
#: What the types say about a module that is not built yet, about packages whose types are not
#: installed, and about style: no mistake of the test.
_TS_NOT_YET = frozenset(
    {2305, 2306, 2307, 2339, 2503, 2551, 2580, 2582, 2591, 2614, 2688, 2724, 2875}
)
#: Of the lines that explain an error: so many of each, so long, and in all of one file.
_TS_MORE = 6
_TS_LINE = 300
_TS_MORE_CHARS = 4000
_TS_GLOBAL = re.compile(r"Cannot find name '(?:expect|test|it|vi|describe|(?:before|after)\w+)'")


def type_problems(output: str, name: str) -> list[str]:
    """What the compiler of TypeScript says is wrong in the test ``name`` itself, while
    nothing is built: broken syntax, and values that the types it knows do not take."""
    out, left = [], _TS_MORE_CHARS
    for m in _TS_ERROR.finditer(output):
        file, line, code, said = m.groups()
        n = int(code)
        counts = n < 1190 or (2000 <= n < 3000 and n not in _TS_NOT_YET)
        if posixpath.normpath(file) != name or not counts or _TS_GLOBAL.match(said):
            continue
        more = _ts_more(output[m.end() :])
        size = sum(map(len, more))
        if size > left:
            more = []
        else:
            left -= size
        out.append("\n".join([f"line {line}: {said} (TS{code})", *more]))
    return out


def _ts_more(rest: str) -> list[str]:
    """The indented lines behind an error: the reason. The first ones say which overload,
    the last ones what is wrong with it, so the middle is what is left out."""
    lines = []
    for line in rest.removeprefix("\r").removeprefix("\n").splitlines():
        if not line.strip() or not line[0].isspace():
            break
        lines.append(line.rstrip()[:_TS_LINE])
    if len(lines) > _TS_MORE:
        half = _TS_MORE // 2
        lines = [*lines[:half], "  …", *lines[-half:]]
    return lines


#: A failure that is the test's own mistake: no program that is built later mends it.
_MISTAKE = (
    r"((?:NameError|UnboundLocalError|AttributeError: '(?:CompletedProcess|Popen|str|bytes|int"
    r"|float|list|dict|tuple|set)' object)\b.*)"
)
_OWN_MISTAKE = re.compile(rf"^E\s+{_MISTAKE}", re.MULTILINE)  # as pytest prints it
_OWN_MISTAKE_BARE = re.compile(rf"^{_MISTAKE}", re.MULTILINE)  # … and unittest
_UNITTEST = re.compile(r"^Ran \d+ tests? in ", re.MULTILINE)
_CLASS_FAILS = re.compile(r"^ERROR: setUp(?:Class|Module) \(", re.MULTILINE)
#: How vitest prints a failure: a line for each test or file that has it, or a heading for an
#: error outside of them all, then the error, and its frames up to the next rule.
_JS_FAILURE = re.compile(
    r"^(?: FAIL  .*\n+)+(?P<test>(?:(?!⎯{3}).*(?:\n|\Z))+)"
    r"|^⎯+ (?:Uncaught Exception|Unhandled (?:Rejection|Error)) ⎯+\n+(?P<other>(?:(?!⎯{3}).*(?:\n|\Z))+)",
    re.MULTILINE,
)
_JS_ERROR = re.compile(r"(\w*Error): (.*)")
_JS_FRAME = re.compile(r"^ ❯ (?:.* )?(\S+?):\d+:\d+$", re.MULTILINE)
#: The file that vite could not read; the import that it did not find is told in the same way.
_JS_FILE = re.compile(r"^  File: (.+?)(?::\d+:\d+)?$", re.MULTILINE)
_JS_UNREAD = re.compile(r"Transform failed|Parse failure|\[PARSE_ERROR\]")
_JS_TEST = re.compile(r"(?:^|/)accept_[^/]*\.tsx?$")
#: No mistake, though the test's own line throws: what the program gave is no JSON, or the module
#: has not yet what is imported from it. Only a method that JavaScript itself has tells that
#: the value is the wrong one: `items.map` of a list of the DOM, and not `prices.total`.
_JS_NOT_YET = re.compile(r"\bJSON\b|does not provide an export named")
_JS_NO_CALL = re.compile(r"(.+) is not a (?:function|constructor)\b")
_JS_METHOD = re.compile(
    r"undefined|null|.*\.(?:at|concat|endsWith|entries|every|filter|find|findIndex|findLast|flat"
    r"|flatMap|forEach|includes|indexOf|join|keys|map|match|matchAll|pop|push|reduce|replace"
    r"|replaceAll|reverse|shift|slice|some|sort|splice|split|startsWith|toLowerCase|toSorted"
    r"|toUpperCase|trim|values)"
)
#: The stand-in for the service names the helper that was called wrongly (`kit/standin.mjs`).
_JS_STANDIN = re.compile(r"(?:seed|answer|sent|rows): ")
#: As the settings of vitest say it (:data:`_JS_VITEST`).
_JS_ABSENT = re.compile(r"^\W*(?:Error: )?not built yet: (\S+)$", re.MULTILINE)
_ABSENT = re.compile(
    r"No module named '([\w.]+)'|cannot import name '(\w+)' from '([\w.]+)'"
    r"|cannot import name '(\w+)' from partially initialized module '([\w.]+)'"
)
#: node --test counts a file that it cannot load as a failed test with the file's name.
_NOT_LOADED = re.compile(r"^\W*(\S*accept_\S+\.mjs)(?: \(.*\))?$", re.MULTILINE)


def not_built(output: str, package: str) -> str:
    """The part of the module's own ``package`` that an import did not find; ``""`` = none.
    Before the build that is how a right test fails; another missing package is not. For
    vitest: the file of the module."""
    if m := _JS_ABSENT.search(output):
        return m[1]
    for m in _ABSENT.finditer(output) if package else ():
        name = m[1] or f"{m[3] or m[5]}.{m[2] or m[4]}"
        if name == package or name.startswith(f"{package}."):
            return name
    return ""


def how_it_fails(output: str, package: str) -> str:
    """For the person: why the tests of a good file are red now."""
    part = not_built(output, package)
    return f"{part} is not built yet" if part else "what they ask for is not there"


def _js_mistake(output: str) -> str:
    """The first error in what vitest printed that is the test's own: its file cannot be read,
    its own line throws, or it uses the page kit wrongly. An assertion that fails, a `PageError`
    and an error that begins in the module's code are none."""
    for m in _JS_FAILURE.finditer(_ANSI.sub("", output)):
        text = m["test"] or m["other"]
        if not (error := _JS_ERROR.match(text)):
            continue
        (name, said), frame, file = error.groups(), _JS_FRAME.search(text), _JS_FILE.search(text)
        at = frame[1] if frame else ""
        if file and (name == "SyntaxError" or _JS_UNREAD.match(said)):
            own = bool(_JS_TEST.search(file[1]))
            why = re.search(r"^.*(?:\[PARSE_ERROR\]|ERROR:).*$", text, re.MULTILINE)
            said = f"{said} {why[0].strip()}" if why and why[0] not in error[0] else said
        elif name in ("TypeError", "ReferenceError", "SyntaxError"):
            call = _JS_NO_CALL.match(said)
            not_yet = _JS_NOT_YET.search(said) or (call and not _JS_METHOD.fullmatch(call[1]))
            own = bool(_JS_TEST.search(at)) and not not_yet
        else:
            wrong_use = at.endswith("/standin.mjs") and _JS_STANDIN.match(said)
            own = name == "KitError" or (name in ("Error", "StandinError") and bool(wrong_use))
        if own:
            return f"{name}: {said.strip()}"
    return ""


def run_problem(output: str, passed: int, failed: int, package: str = "") -> str:
    """What is wrong with one test file by its run, while nothing is built yet. An import of
    what is not built (:func:`not_built`) is a good failure inside a test. At the top of the
    file no test runs, so that is said, and it goes back."""
    mistake = _OWN_MISTAKE_BARE if _UNITTEST.search(output) else _OWN_MISTAKE
    if m := re.search(rf"stopped after \d+ s: {_HANGS}", output):
        return f"it was {m[0]}. Give every wait an end"
    if "Error: the service does not answer" in output:  # as the live examples say it
        return "the service does not start as the test starts it"
    if m := mistake.search(output):
        return f"a test fails by a mistake of its own: {m[1].strip()}"
    if said := _js_mistake(output):
        return f"a test fails by a mistake of its own: {said}"
    if not passed + failed and _CLASS_FAILS.search(output):
        part = not_built(output, package)
        what = f"needs {part}, which is not built yet" if part else "fails"
        return (
            f"no test in it runs: what prepares them all (setUpTestData, setUpClass) {what}. Do "
            "that inside each test, or in setUp"
        )
    if not passed + failed and (part := not_built(output, package)):
        return (
            f"it cannot be loaded: it imports {part}, which is not built yet, outside of its "
            "tests. Move that import into each test that needs it"
        )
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
        text = plainfile.text(self.root, "Makefile")
        targets = [t for t in dict.fromkeys(_MAKE_TARGET.findall(text)) if t != ".PHONY"]
        rows = [
            f"targets of the root Makefile: {', '.join(targets[:40]) or 'none'}"
            if text
            else "the project has no root Makefile"
        ]
        for folder in dict.fromkeys(self.folders):
            rows.append(self.files(folder))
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

    def files(self, folder: str) -> str:
        at = ("ls-files", "-coz", "--exclude-standard", "--", folder)
        names = sorted({n for n in git(self.root, *at).stdout.split("\0") if n})
        more = f" and {len(names) - _MAX_LISTED} more" if len(names) > _MAX_LISTED else ""
        listed = ", ".join(one_line(n, 200) for n in names[:_MAX_LISTED])
        return f"all files in {folder}/: {listed or 'none'}{more}"

    def folder(self, folder: str) -> list[str]:
        """The rows of one folder alone; the packages of the project's own are elsewhere."""
        return [self.files(folder), *(self.installed(folder) if folder != "." else [])]

    def installed(self, folder: str) -> list[str]:
        here, where = self.root / folder, f"{folder}/" if folder else ""
        out = []
        if (here / ".venv").is_dir():
            have = python_packages(here / ".venv")
            listed = ", ".join(f"{n} {v}" for n, v in list(have.items())[:40]) or "no package"
            version = _python_version(here / ".venv")
            out.append(f"installed in {where}.venv (Python {version}): {listed}")
        if have := _node_packages(self.root, folder):
            listed = ", ".join(f"{n} {v}" for n, v in list(have.items())[:40])
            out.append(f"packages of {where}package.json: {listed}")
        return out


__all__ = [
    "FILE_LIMIT_S",
    "HEADER",
    "SETTINGS",
    "Facts",
    "Kit",
    "Limits",
    "Names",
    "database_problem",
    "django_home",
    "django_package",
    "file_problems",
    "how_it_fails",
    "importable",
    "is_package_name",
    "kit_for",
    "live_example",
    "node_scripts",
    "not_built",
    "own_database",
    "package_name",
    "python_home",
    "run_problem",
    "says_django",
    "slug",
    "venvs",
]

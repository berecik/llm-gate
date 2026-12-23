# SPDX-License-Identifier: AGPL-3.0-or-later
"""What differs per language: one :class:`Language` entry each, one pipeline.

Mining, the sandbox, the tool loop and the scoring are the same for every
language. An entry says which files are tests, what must be there to run them,
which commands run them and how their output names the tests that ran. A new
language is a row in :data:`LANGUAGES` plus these functions.

Two rules hold for every entry:

* **No network, nothing fetched.** Dependencies come from the repository itself
  (vendored) or from read-only paths its ``repos.json`` entry names.
* **Nothing ran is never a success.** ``read`` returns only tests the output
  names; a missing toolchain, a build error or an empty test run gives no
  outcome, and a required test without an outcome has not passed.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import tomllib
import xml.etree.ElementTree as ET
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from llm_gate.eval.repos import RepoSpec, is_python_test, pytest_cwd

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"
JUNIT = ".codeeval-junit.xml"
#: Build cache inside the task copy (the sandbox's ``$HOME`` is empty per run).
CACHE_DIR = ".codeeval-cache"
SANDBOX_BIN = ("/usr/local/bin", "/usr/bin", "/bin")
SANDBOX_ROOTS = ("/usr", "/etc", "/opt")
_ANSI = re.compile(r"\x1b\[[0-9;?]*[A-Za-z]")


@dataclass(frozen=True)
class Command:
    """One sandboxed test command; ``cwd`` is repository-relative ("" = root)."""

    cwd: str
    argv: tuple[str, ...]
    env: Mapping[str, str] = field(default_factory=dict)
    report: str = ""  # result file the command writes, repository-relative


@dataclass(frozen=True)
class Plan:
    commands: tuple[Command, ...] = ()
    problem: str = ""  # why nothing can run, when known beforehand


@dataclass(frozen=True)
class Reading:
    outcomes: dict[str, str]  # test id → passed / failed / skipped
    text: str  # the output as a person would read it


@dataclass(frozen=True)
class Language:
    names: tuple[str, ...]  # as used in task sets and drop counts
    suffixes: tuple[str, ...]
    #: A file that belongs to the tests: hidden from the model, laid over its result.
    is_test: Callable[[str], bool]
    #: A test file that can be selected itself (not a helper, fixture or data file).
    runnable: Callable[[str], bool]
    #: Why this language's tests cannot run for a repo here ("" = they can).
    unavailable: Callable[[RepoSpec], str]
    #: The commands for selections ("file" or "file::test"; the files exist).
    plan: Callable[[Path, RepoSpec, Sequence[str]], Plan]
    #: Outcomes from (the command, its output, its report file's text).
    read: Callable[[Command, str, str], Reading]
    #: What the model is told ``run_tests`` does.
    run_tests_note: str
    #: (selector, source) of each test in a file; empty = select whole files.
    tests_in: Callable[[str, str], list[tuple[str, str]]] = lambda rel, text: []
    #: (code, tests) of a source file that may hold both; None = never does.
    split: Callable[[str], tuple[str, str]] | None = None
    #: Output that means a dependency is missing.
    deps_missing: re.Pattern[str] | None = None
    ruff: bool = False  # the style check applies


# -- toolchains -------------------------------------------------------------------
def find_tool(name: str, spec: RepoSpec) -> tuple[str, str]:
    """(path of ``name`` as the sandbox sees it, "") or ("", why there is none).

    Only the repo's ``ro_paths`` and the system directories are visible in the
    sandbox. A rustup proxy does not count: its toolchains live in ``$HOME``.
    """
    for p in spec.ro_paths:
        for cand in (Path(p) / "bin" / name, Path(p) / name):
            if cand.is_file() and os.access(cand, os.X_OK):
                return str(cand.absolute()), ""
    found = shutil.which(name, path=":".join(SANDBOX_BIN))
    if found:
        real = Path(found).resolve()
        if real.name != "rustup" and any(real.is_relative_to(r) for r in SANDBOX_ROOTS):
            return found, ""
    if found or shutil.which(name):
        return "", f"{name} is not visible in the sandbox (name its toolchain in ro_paths)"
    return "", f"{name} is not installed"


def _needs(*tools: str) -> Callable[[RepoSpec], str]:
    def check(spec: RepoSpec) -> str:
        return next((why for t in tools if (why := find_tool(t, spec)[1])), "")

    return check


def _tool_env(spec: RepoSpec, *tools: str) -> dict[str, str]:
    dirs = [str(Path(p).parent) for t in tools if (p := find_tool(t, spec)[0])]
    return {"PATH": ":".join(dict.fromkeys([*dirs, *SANDBOX_BIN]))}


def _nearest(
    root: Path, rel: str, name: str, ok: Callable[[Path], bool] = Path.is_file
) -> str | None:
    """The closest directory at or above ``rel``'s with an accepted ``name``
    (repository-relative, "" = root)."""
    for p in PurePosixPath(rel).parents:
        f = root / p / name
        if f.is_file() and ok(f):
            return "" if str(p) == "." else str(p)
    return None


def _inside(rel: str, base: str) -> str:
    return str(PurePosixPath(rel).relative_to(base)) if base else rel


# -- Python -----------------------------------------------------------------------
def parse_junit(text: str) -> dict[str, str]:
    """``classname::name`` → passed / failed / skipped."""
    out: dict[str, str] = {}
    try:
        root = ET.fromstring(text)
    except ET.ParseError:
        return out
    for tc in root.iter("testcase"):
        key = f"{tc.get('classname', '')}::{tc.get('name', '')}"
        tags = {child.tag for child in tc}
        if tags & {"failure", "error"}:
            out[key] = FAILED
        elif "skipped" in tags:
            out[key] = SKIPPED
        else:
            out[key] = PASSED
    return out


def _py_runnable(rel: str) -> bool:
    name = PurePosixPath(rel).name
    return name.startswith("test_") or name.endswith("_test.py")


def _py_unavailable(spec: RepoSpec) -> str:
    return "" if spec.python else "no Python test environment for this repo"


def _py_plan(root: Path, spec: RepoSpec, selections: Sequence[str]) -> Plan:
    groups: dict[str, list[str]] = {}
    for sel in selections:  # a file, or a pytest node id "file::Class::test"
        rel, sep, rest = sel.partition("::")
        cwd = pytest_cwd(root, rel)
        groups.setdefault(cwd, []).append(_inside(rel, cwd) + sep + rest)
    env = (
        {"PYTHONPATH": ":".join(str(root / p) for p in spec.pythonpath)} if spec.pythonpath else {}
    )
    head = (spec.python, "-m", "pytest", "-q", "-p", "no:cacheprovider", "-o", "addopts=")
    return Plan(
        tuple(
            Command(cwd, (*head, f"--junitxml={root / JUNIT}", *files), env, JUNIT)
            for cwd, files in sorted(groups.items())
        )
    )


def _py_read(cmd: Command, output: str, report: str) -> Reading:
    return Reading(parse_junit(report), output)


def _py_tests_in(rel: str, text: str) -> list[tuple[str, str]]:
    from llm_gate.eval.mine import py_functions  # mine imports this module

    return [
        (f.qualname.replace(".", "::"), f.source)
        for f in py_functions(rel, text)
        if f.name.startswith("test")
    ]


# -- Rust -------------------------------------------------------------------------
_RUST_MOD = re.compile(
    r"((?:#\[[^\]]*\]\s*|//[^\n]*\n\s*)+)(?:pub(?:\([^)]*\))?\s+)?mod\s+\w+\s*([{;])"
)
_RUST_CFG_TEST = re.compile(r"#\[\s*cfg\((?:test\b|all\(\s*test\b)")
_RUST_TOKEN = re.compile(
    r"""//[^\n]*
    |b?'(?:\\(?:u\{[^}]*\}|x[0-9a-fA-F]{2}|.)|[^\\'\n])'
    |[bc]?"(?:\\.|[^"\\])*"
    |(?:[bc]?r)(?P<hashes>\#*)"
    |\w+""",
    re.VERBOSE | re.DOTALL,
)


def _rust_skip(text: str, i: int) -> int:
    """The end of the comment, literal or word at ``i``, else ``i + 1``."""
    if text.startswith("/*", i):
        depth, j = 1, i + 2
        while depth and j < len(text):
            if text.startswith("/*", j):
                depth, j = depth + 1, j + 2
            elif text.startswith("*/", j):
                depth, j = depth - 1, j + 2
            else:
                j += 1
        return j
    m = _RUST_TOKEN.match(text, i)
    if m is None:
        return i + 1
    if m.group("hashes") is not None:  # raw string: ends at the same number of #
        close = '"' + m.group("hashes")
        end = text.find(close, m.end())
        return len(text) if end < 0 else end + len(close)
    return m.end()


def _rust_block_end(text: str, i: int) -> int:
    """The index after the brace that closes the one at ``i``."""
    depth = 0
    while i < len(text):
        depth += {"{": 1, "}": -1}.get(text[i], 0)
        i = _rust_skip(text, i)
        if depth == 0:
            break
    return i


def rust_split(text: str) -> tuple[str, str]:
    """(everything else, the top-level ``#[cfg(test)] mod`` items) of a file."""
    code: list[str] = []
    tests: list[str] = []
    i = start = 0
    while i < len(text):
        if text[i] in "#/":
            m = _RUST_MOD.match(text, i)
            if m and _RUST_CFG_TEST.search(m.group(1)):
                end = m.end() if m.group(2) == ";" else _rust_block_end(text, m.end() - 1)
                code.append(text[start:i])
                tests.append(text[i:end])
                i = start = end
                continue
        i = _rust_block_end(text, i) if text[i] == "{" else _rust_skip(text, i)
    code.append(text[start:])
    return "".join(code), "\n\n".join(tests)


def _rust_target(rel: str) -> tuple[bool, str]:
    """(in an integration-test directory, the target's default name or "")."""
    parts = PurePosixPath(rel).parts
    if "tests" not in parts[:-1] or "src" in parts[: parts.index("tests")]:
        return False, ""
    rest = parts[parts.index("tests") + 1 :]
    if len(rest) == 1 and rest[0].endswith(".rs"):
        return True, rest[0][:-3]
    return True, rest[0] if len(rest) == 2 and rest[1] == "main.rs" else ""


def _rust_is_test(rel: str) -> bool:
    p = PurePosixPath(rel)
    return "tests" in p.parts[:-1] or p.name == "tests.rs" or bool(re.search(r"_tests?\.rs$", rel))


def _rust_runnable(rel: str) -> bool:
    integration, target = _rust_target(rel)
    return rel.endswith(".rs") and (bool(target) or not integration)


def _toml(path: Path) -> dict[str, Any]:
    try:
        return tomllib.loads(path.read_text("utf-8", "replace"))
    except (OSError, ValueError):
        return {}


def _rust_plan(root: Path, spec: RepoSpec, selections: Sequence[str]) -> Plan:
    packages: dict[str, set[str]] = {}  # package directory → cargo target options
    for sel in selections:
        rel = sel.partition("::")[0]
        pkg = _nearest(root, rel, "Cargo.toml", lambda f: "package" in _toml(f))
        if pkg is None:
            continue
        opts = packages.setdefault(pkg, set())
        manifest = _toml(root / pkg / "Cargo.toml")
        integration, target = _rust_target(rel)
        if integration:
            named = manifest.get("test")
            for t in named if isinstance(named, list) else []:
                if isinstance(t, dict) and t.get("path") == _inside(rel, pkg) and t.get("name"):
                    target = str(t["name"])
            if target:
                opts.add(f"--test={target}")
            continue
        src = root / pkg / "src"
        if "lib" in manifest or (src / "lib.rs").is_file():
            opts.add("--lib")
        if "bin" in manifest or (src / "main.rs").is_file() or (src / "bin").is_dir():
            opts.add("--bins")
    if not packages:
        return Plan(problem="no Cargo package for the tests")
    cargo = find_tool("cargo", spec)[0]
    env = {**_tool_env(spec, "cargo"), "CARGO_TERM_COLOR": "never"}
    return Plan(
        tuple(
            Command(pkg, (cargo, "test", "--offline", "--no-fail-fast", *sorted(opts)), env)
            for pkg, opts in sorted(packages.items())
            if opts
        )
    )


_RUST_RUNNING = re.compile(r"^\s*Running (?:unittests )?(\S+)(?: \((\S+)\))?$")
_RUST_RESULT = re.compile(r"^test (.+?) \.\.\. (ok|FAILED|ignored)\b")
_RUST_STATE = {"ok": PASSED, "FAILED": FAILED, "ignored": SKIPPED}


def _rust_read(cmd: Command, output: str, report: str) -> Reading:
    """libtest lines, as ``<crate> <target file>::<test path>``."""
    out: dict[str, str] = {}
    where = ""
    for line in output.splitlines():
        if m := _RUST_RUNNING.match(line):
            crate = re.sub(r"-[0-9a-f]{16}$", "", PurePosixPath(m.group(2) or m.group(1)).name)
            where = f"{crate} {m.group(1)}" if m.group(2) else crate
        elif m := _RUST_RESULT.match(line):
            out[f"{where}::{m.group(1)}"] = _RUST_STATE[m.group(2)]
    return Reading(out, output)


# -- Go ---------------------------------------------------------------------------
_GO_TEST = re.compile(
    r"^func ((?:Test|Example|Fuzz)\w*)\((?:[^\n]*\}[ \t]*$|[^\n]*\n.*?^\})",
    re.MULTILINE | re.DOTALL,
)


def _go_is_test(rel: str) -> bool:
    return rel.endswith("_test.go") or "testdata" in PurePosixPath(rel).parts[:-1]


def _go_runnable(rel: str) -> bool:
    return rel.endswith("_test.go") and "testdata" not in PurePosixPath(rel).parts[:-1]


def _go_tests_in(rel: str, text: str) -> list[tuple[str, str]]:
    return [(m.group(1), m.group(0)) for m in _GO_TEST.finditer(text) if m.group(1) != "TestMain"]


def _go_plan(root: Path, spec: RepoSpec, selections: Sequence[str]) -> Plan:
    packages: dict[tuple[str, str], set[str]] = {}  # (module, package) → tests, "" = all
    for sel in selections:
        rel, _, test = sel.partition("::")
        mod = _nearest(root, rel, "go.mod")
        if mod is not None:
            pkg = str(PurePosixPath(_inside(rel, mod)).parent)
            packages.setdefault((mod, pkg), set()).add(test)
    if not packages:
        return Plan(problem="no Go module (go.mod) for the tests")
    go = find_tool("go", spec)[0]
    env = {
        **_tool_env(spec, "go"),
        "GOCACHE": str(root / CACHE_DIR / "go"),
        "GOPROXY": "off",
        "GOTOOLCHAIN": "local",
    }
    cmds = []
    for (mod, pkg), tests in sorted(packages.items()):
        only = () if "" in tests else (f"-run=^({'|'.join(sorted(tests))})$",)
        cmds.append(Command(mod, (go, "test", "-json", "-count=1", *only, f"./{pkg}"), env))
    return Plan(tuple(cmds))


def _go_read(cmd: Command, output: str, report: str) -> Reading:
    """``go test -json`` events, as ``<package>::<Test/subtest>``. A package that
    passes without naming a test (no test files) gives nothing."""
    states = {"pass": PASSED, "fail": FAILED, "skip": SKIPPED}
    out: dict[str, str] = {}
    text: list[str] = []
    for line in output.splitlines(keepends=True):
        try:
            ev = json.loads(line) if line.startswith("{") else None
        except ValueError:
            ev = None
        if not isinstance(ev, dict) or "Action" not in ev:
            text.append(line)
            continue
        text.append(str(ev.get("Output") or ""))
        if ev.get("Test") and ev["Action"] in states:
            out[f"{ev.get('Package', '')}::{ev['Test']}"] = states[ev["Action"]]
    return Reading(out, "".join(text))


# -- JavaScript / TypeScript ------------------------------------------------------
_JS_TEST_NAME = re.compile(r"\.(?:test|spec)\.[cm]?[jt]sx?$")
_JS_TEST_DIRS = frozenset({"__tests__", "__snapshots__", "__mocks__", "test", "tests"})
_JS_FILE = re.compile(r"^\S+\.[cm]?[jt]sx?$")
_JS_SUFFIXES = (".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".mts", ".cts")


def _js_is_test(rel: str) -> bool:
    p = PurePosixPath(rel)
    return bool(_JS_TEST_NAME.search(p.name)) or bool(_JS_TEST_DIRS & set(p.parts[:-1]))


def _js_runnable(rel: str) -> bool:
    return _js_is_test(rel) and rel.endswith(_JS_SUFFIXES)


def npm_test_script(package_json: Path) -> str:
    """The project's ``npm test`` script ("" = none, or npm init's placeholder)."""
    try:
        doc = json.loads(package_json.read_text("utf-8", "replace"))
        script = doc["scripts"]["test"]
    except (OSError, ValueError, KeyError, TypeError):
        return ""
    if not isinstance(script, str) or "no test specified" in script:
        return ""
    return script.strip()


def _js_plan(root: Path, spec: RepoSpec, selections: Sequence[str]) -> Plan:
    found = {
        _nearest(root, s.partition("::")[0], "package.json", lambda f: bool(npm_test_script(f)))
        for s in selections
    }
    dirs = sorted(d for d in found if d is not None)
    if not dirs:
        return Plan(problem="no npm test script in package.json")
    npm = find_tool("npm", spec)[0]
    env = {
        **_tool_env(spec, "npm", "node"),
        "CI": "1",  # no watch mode
        "NO_COLOR": "1",
        "npm_config_offline": "true",
        "npm_config_update_notifier": "false",
    }
    return Plan(tuple(Command(d, (npm, "test"), env) for d in dirs))


_JS_MARK = re.compile(r"^\s*(?:(?P<ok>[✔✓√])|(?P<bad>[✖✕✗✘×])|(?P<skip>[﹣○↓]))\s+(?P<name>\S.*)$")
_JS_TAP = re.compile(r"^\s*(?P<bad>not )?ok (?P<n>\d+)(?:\s+-)?(?:\s+(?P<name>\S.*))?$")
_JS_JEST_FILE = re.compile(r"^(?P<state>PASS|FAIL)\s+(?P<name>\S+\.[cm]?[jt]sx?)(?:\s+\(.*\))?$")
_JS_TIME = re.compile(r"\s+(?:\(\d+(?:\.\d+)?\s*m?s\)|\d+(?:\.\d+)?\s*m?s)$")
_JS_COUNT = re.compile(r"\s+\((\d+) tests?\b[^)]*\)$")  # vitest: one line per file
_JS_DIRECTIVE = re.compile(r"\s+# (SKIP|TODO)\b.*$", re.IGNORECASE)


def _js_line(line: str) -> tuple[str, str] | None:
    """(test name, outcome) of a reporter line, or None for any other line."""
    if m := _JS_JEST_FILE.match(line):
        return m.group("name"), PASSED if m.group("state") == "PASS" else FAILED
    if m := _JS_MARK.match(line):
        state = PASSED if m.group("ok") else FAILED if m.group("bad") else SKIPPED
        name = m.group("name")
    elif m := _JS_TAP.match(line):
        state = FAILED if m.group("bad") else PASSED
        name = m.group("name") or f"#{m.group('n')}"
    else:
        return None
    if _JS_DIRECTIVE.search(name):
        name, state = _JS_DIRECTIVE.sub("", name), SKIPPED
    name = _JS_TIME.sub("", name.rstrip())
    if count := _JS_COUNT.search(name):
        name = name[: count.start()]
        if int(count.group(1)) == 0:
            return None
    elif state == PASSED and _JS_FILE.match(name):
        return None  # node's runner: the file ran, but no test in it
    return name, state


def _js_read(cmd: Command, output: str, report: str) -> Reading:
    """The lines the usual reporters print per test: ``✔``/``✖`` marks (node, jest,
    mocha, vitest, ava), TAP, and jest's and vitest's one line per file. An exit
    code alone names no test, so it gives nothing."""
    seen: dict[str, list[str]] = {}
    text = _ANSI.sub("", output)
    for line in text.splitlines():
        if line.startswith("✖ failing tests:"):
            break  # node repeats the failures
        if hit := _js_line(line.rstrip()):
            seen.setdefault(hit[0], []).append(hit[1])
    out: dict[str, str] = {}
    order = (PASSED, SKIPPED, FAILED)
    for name, states in seen.items():
        key = f"{cmd.cwd}::{name}" if cmd.cwd else name
        # tests that share a name are numbered, passes first: the ids then say how
        # many of them pass, whatever order the files ran in
        for n, state in enumerate(sorted(states, key=order.index), 1):
            out[key if n == 1 else f"{key} #{n}"] = state
    return Reading(out, text)


# -- the table --------------------------------------------------------------------
PYTHON = Language(
    names=("python",),
    suffixes=(".py",),
    is_test=is_python_test,
    runnable=_py_runnable,
    unavailable=_py_unavailable,
    plan=_py_plan,
    read=_py_read,
    run_tests_note="Run pytest on the given test files (repository-relative paths); "
    "no network; returns the summary.",
    tests_in=_py_tests_in,
    ruff=True,
)
RUST = Language(
    names=("rust",),
    suffixes=(".rs",),
    is_test=_rust_is_test,
    runnable=_rust_runnable,
    unavailable=_needs("cargo", "rustc"),
    plan=_rust_plan,
    read=_rust_read,
    run_tests_note="Run `cargo test` for the targets of the given .rs files (repository-relative "
    "paths: a file in tests/, or a source file for the unit tests); no network; returns the "
    "summary.",
    split=rust_split,
    deps_missing=re.compile(
        r"no matching package named|failed to (?:get|download|load source)|--offline|offline mode"
    ),
)
GO = Language(
    names=("go",),
    suffixes=(".go",),
    is_test=_go_is_test,
    runnable=_go_runnable,
    unavailable=_needs("go"),
    plan=_go_plan,
    read=_go_read,
    run_tests_note="Run `go test` for the packages of the given .go files (repository-relative "
    "paths); no network; returns the summary.",
    tests_in=_go_tests_in,
    deps_missing=re.compile(r"GOPROXY=off|no required module provides|cannot find module"),
)
JAVASCRIPT = Language(
    names=("javascript", "typescript"),
    suffixes=_JS_SUFFIXES,
    is_test=_js_is_test,
    runnable=_js_runnable,
    unavailable=_needs("npm", "node"),
    plan=_js_plan,
    read=_js_read,
    run_tests_note="Run the project's `npm test` script (the whole suite) for the package of the "
    "given test files (repository-relative paths); no network; returns the output.",
    deps_missing=re.compile(r"Cannot find (?:module|package) '[^./]|: (?:command )?not found"),
)
LANGUAGES = (PYTHON, RUST, GO, JAVASCRIPT)
BY_NAME = {name: lang for lang in LANGUAGES for name in lang.names}
BY_SUFFIX = {suffix: lang for lang in LANGUAGES for suffix in lang.suffixes}


def for_path(rel: str) -> Language | None:
    return BY_SUFFIX.get(PurePosixPath(rel).suffix)


def splice_tests(lang: Language, target: str, source: str) -> str:
    """``target`` with its inline tests replaced by those of ``source``."""
    assert lang.split is not None
    code, tests = lang.split(target)[0].rstrip(), lang.split(source)[1]
    return f"{code}\n\n{tests}\n" if tests else f"{code}\n"

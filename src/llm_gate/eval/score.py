# SPDX-License-Identifier: AGPL-3.0-or-later
"""Scoring: pytest outcomes per test id, style (ruff), weak similarity.

Test-based scores are the real ones. ``similarity`` and ``compiles`` are
weaker proxies and every result says which kind of metric produced it.
"""

from __future__ import annotations

import ast
import difflib
import re
import shutil
import textwrap
import xml.etree.ElementTree as ET
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from llm_gate.eval import sandbox
from llm_gate.eval.repos import RepoSpec, pytest_cwd

PASSED = "passed"
FAILED = "failed"
SKIPPED = "skipped"
JUNIT = ".codeeval-junit.xml"


@dataclass(frozen=True)
class TestRun:
    outcomes: dict[str, str]
    seconds: float
    timed_out: bool
    tail: str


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


def run_pytest(
    workdir: Path, spec: RepoSpec, test_files: Sequence[str], *, timeout_s: float
) -> TestRun:
    """Run ``test_files`` (repo-relative) in the sandbox; merged outcomes."""
    groups: dict[str, list[str]] = {}
    for spec_id in test_files:  # a file, or a pytest node id "file::Class::test"
        rel, sep, rest = spec_id.partition("::")
        if not (workdir / rel).is_file():
            continue
        cwd = pytest_cwd(workdir, rel)
        inner = str(PurePosixPath(rel).relative_to(cwd)) if cwd else rel
        groups.setdefault(cwd, []).append(inner + sep + rest)
    outcomes: dict[str, str] = {}
    secs = 0.0
    timed_out = False
    tail = ""
    for cwd, files in sorted(groups.items()):
        junit = workdir / JUNIT
        junit.unlink(missing_ok=True)
        cmd = [
            spec.python,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-o",
            "addopts=",
            f"--junitxml={junit}",
            *files,
        ]
        env = (
            {"PYTHONPATH": ":".join(str(workdir / p) for p in spec.pythonpath)}
            if spec.pythonpath
            else None
        )
        res = sandbox.run(
            workdir,
            cmd,
            timeout_s=max(1.0, timeout_s - secs),
            ro=[Path(p) for p in spec.ro_paths],
            env=env,
            cwd=workdir / cwd if cwd else workdir,
        )
        secs += res.seconds
        timed_out = timed_out or res.timed_out
        tail = res.output[-3000:]
        if junit.exists():
            outcomes.update(parse_junit(junit.read_text("utf-8", "replace")))
            junit.unlink(missing_ok=True)
        if timed_out:
            break
    return TestRun(outcomes, round(secs, 2), timed_out, tail)


def fail_to_pass(before: Mapping[str, str], after: Mapping[str, str]) -> list[str]:
    return sorted(t for t, o in after.items() if o == PASSED and before.get(t) != PASSED)


def pass_to_pass(before: Mapping[str, str], after: Mapping[str, str]) -> list[str]:
    return sorted(t for t, o in after.items() if o == PASSED and before.get(t) == PASSED)


def verdict(
    outcomes: Mapping[str, str], f2p: Iterable[str], p2p: Iterable[str]
) -> tuple[bool, float]:
    """(all required tests pass, fraction of fail-to-pass tests that pass)."""
    f = list(f2p)
    p = list(p2p)
    ok_f = sum(1 for t in f if outcomes.get(t) == PASSED)
    ok_p = all(outcomes.get(t) == PASSED for t in p)
    frac = ok_f / len(f) if f else 0.0
    return (bool(f) and ok_f == len(f) and ok_p), round(frac, 3)


# -- style ---------------------------------------------------------------------
_RUFF_LINE = re.compile(r"^(?P<file>[^:\n]+):\d+:\d+: ")


def ruff_counts(root: Path, rels: Sequence[str], ruff: str | None = None) -> dict[str, int] | None:
    """Ruff findings per file under the repo's own config (None: no ruff)."""
    exe = ruff or shutil.which("ruff")
    if not exe or not rels:
        return None if not exe else {}
    import subprocess

    files = [r for r in rels if (root / r).is_file() and r.endswith(".py")]
    if not files:
        return {}
    proc = subprocess.run(
        [
            exe,
            "check",
            "--no-cache",
            "--output-format=concise",
            "--exit-zero",
            *files,
        ],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    counts = dict.fromkeys(files, 0)
    for line in proc.stdout.splitlines():
        m = _RUFF_LINE.match(line)
        if m and m.group("file") in counts:
            counts[m.group("file")] += 1
    return counts


def style_ok(before: Mapping[str, int] | None, after: Mapping[str, int] | None) -> bool | None:
    """No file got more ruff findings than it had before the model touched it."""
    if before is None or after is None:
        return None
    return all(n <= before.get(f, 0) for f, n in after.items())


# -- weak proxies --------------------------------------------------------------
def _normalise(code: str) -> str:
    try:
        return ast.unparse(ast.parse(textwrap.dedent(code)))
    except (SyntaxError, ValueError):
        return "\n".join(ln.strip() for ln in code.splitlines() if ln.strip())


def similarity(a: str, b: str) -> float:
    """Token-level similarity of two code snippets after AST normalisation."""
    ta = re.findall(r"\w+|[^\s\w]", _normalise(a))
    tb = re.findall(r"\w+|[^\s\w]", _normalise(b))
    return round(difflib.SequenceMatcher(None, ta, tb, autojunk=False).ratio(), 3)


def compiles(code: str) -> bool:
    """Parses as Python (a method's indented snippet counts: it is dedented first)."""
    try:
        ast.parse(textwrap.dedent(code))
    except (SyntaxError, ValueError):
        return False
    return True

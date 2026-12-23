# SPDX-License-Identifier: AGPL-3.0-or-later
"""Scoring: test outcomes per test id, style (ruff), weak similarity.

Test-based scores are the real ones. ``similarity`` and ``compiles`` are
weaker proxies and every result says which kind of metric produced it.
"""

from __future__ import annotations

import ast
import difflib
import re
import shutil
import textwrap
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from llm_gate.eval import languages, sandbox
from llm_gate.eval.repos import RepoSpec

PASSED = languages.PASSED
FAILED = languages.FAILED
SKIPPED = languages.SKIPPED
parse_junit = languages.parse_junit
#: Test names are read from the whole output (a suite can print a lot).
READ_LIMIT = 16_000_000


@dataclass(frozen=True)
class TestRun:
    outcomes: dict[str, str]
    seconds: float
    timed_out: bool
    tail: str
    problem: str = ""  # why none could pass (no toolchain, no test script, …)


def _link_node_modules(workdir: Path, spec: RepoSpec, cwd: str) -> Path | None:
    """Link the prepared ``extra.node_modules`` into the package; None = no link made."""
    prepared = spec.extra.get("node_modules")
    link = workdir / cwd / "node_modules"
    if not prepared or link.exists() or link.is_symlink():
        return None
    link.symlink_to(Path(str(prepared)).absolute(), target_is_directory=True)
    return link


def _run_language(
    lang: languages.Language,
    workdir: Path,
    spec: RepoSpec,
    selections: Sequence[str],
    timeout_s: float,
) -> TestRun:
    if why := lang.unavailable(spec):
        return TestRun({}, 0.0, False, why, why)
    plan = lang.plan(workdir, spec, selections)
    if plan.problem:
        return TestRun({}, 0.0, False, plan.problem, plan.problem)
    outcomes: dict[str, str] = {}
    secs = 0.0
    timed_out = False
    tail = problem = ""
    user_env = spec.extra.get("env") or {}
    for cmd in plan.commands:
        report = workdir / cmd.report if cmd.report else None
        if report:
            report.unlink(missing_ok=True)
        link = _link_node_modules(workdir, spec, cmd.cwd) if lang is languages.JAVASCRIPT else None
        try:
            res = sandbox.run(
                workdir,
                cmd.argv,
                timeout_s=max(1.0, timeout_s - secs),
                ro=[Path(p) for p in spec.ro_paths],
                env={**cmd.env, **{str(k): str(v) for k, v in user_env.items()}},
                cwd=workdir / cmd.cwd if cmd.cwd else workdir,
                output_limit=READ_LIMIT,
            )
        finally:
            if link:
                link.unlink(missing_ok=True)
        secs += res.seconds
        timed_out = timed_out or res.timed_out
        text = ""
        if report and report.exists():
            text = report.read_text("utf-8", "replace")
            report.unlink(missing_ok=True)
        reading = lang.read(cmd, res.output, text)
        tail = reading.text[-3000:]
        if timed_out:  # what an unfinished command printed is no result
            break
        outcomes.update(reading.outcomes)
        if lang.deps_missing and lang.deps_missing.search(reading.text):
            problem = "dependencies not available offline"
    if PASSED in outcomes.values():
        problem = ""
    return TestRun(outcomes, round(secs, 2), timed_out, tail, problem)


def run_tests(
    workdir: Path, spec: RepoSpec, selections: Sequence[str], *, timeout_s: float
) -> TestRun:
    """Run ``selections`` (repo-relative files, or ``file::test``) in the sandbox,
    each with its language's runner; merged outcomes."""
    groups: dict[tuple[str, ...], list[str]] = {}
    for sel in selections:
        rel = sel.partition("::")[0]
        lang = languages.for_path(rel)
        if lang and (workdir / rel).is_file():
            groups.setdefault(lang.names, []).append(sel)
    if not groups:
        # with a Python environment this stays the plain empty result it always was
        return TestRun({}, 0.0, False, "", "" if spec.python else "no test file among these paths")
    runs: list[TestRun] = []
    left = timeout_s
    for names, sels in groups.items():
        runs.append(_run_language(languages.BY_NAME[names[0]], workdir, spec, sels, left))
        left -= runs[-1].seconds
        if runs[-1].timed_out:
            break
    return TestRun(
        {k: v for r in runs for k, v in r.outcomes.items()},
        round(sum(r.seconds for r in runs), 2),
        any(r.timed_out for r in runs),
        "\n".join(r.tail for r in runs)[-3000:],
        next((r.problem for r in runs if r.problem), ""),
    )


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

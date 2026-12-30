# SPDX-License-Identifier: AGPL-3.0-or-later
"""Does the new test of a repair catch the fault? It has to fail on the old code.

Green checks after a change do not say that it mended anything: a test may pass with the
fault too. :func:`prove` lays the test files that a change adds on the code as it was
before, runs the checks there and says what came of it.
"""

from __future__ import annotations

import re
import secrets
import subprocess
import tempfile
import time
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from llm_gate.agent import plainfile
from llm_gate.agent.checks import Check, CheckResult, all_pass, run_checks
from llm_gate.agent.permissions import Policy
from llm_gate.agent.setup_run import worktree_links
from llm_gate.agent.testguard import failing_tests, read_tests
from llm_gate.agent.workspace import WorkspaceError, Worktree, file_at, git
from llm_gate.eval.languages import LANGUAGES, for_path

Status = Literal[
    "proved",  # a new test fails on the old code
    "not_red",  # the new tests pass there too: they prove nothing
    "no_new_tests",  # the change adds no file with tests
    "cannot_run",  # a new test does not get as far as its assertions there (an import, a fixture)
    "red_elsewhere",  # something else fails there: an old test, a linter
    "error",  # not to be told, see ``error``
]

#: Of the output; the names of the failing tests are at its end, which is always kept.
_OUTPUT_CHARS = 200_000
#: What a runner says when it could not load or build a test file.
_NOT_RUN = re.compile(
    r"^ERROR [^\s:]+\.py(?: - |$)|\bERROR collecting |\bunittest\.loader\._FailedTest\b"
    r"|\[(?:build|setup) failed\]|^error: could not compile "
    r"|\bTest suite failed to run\b|\bERR_MODULE_NOT_FOUND\b|\bCannot find module\b"
    r"|\bFailed to resolve import\b",
    re.MULTILINE,
)
#: A test of pytest that ends at an import in its body.
_NO_IMPORT = re.compile(r"^FAILED .* - (?:ModuleNotFoundError|ImportError)\b.*$", re.MULTILINE)
#: A check that runs no tests, by its name and command.
_NO_TESTS = re.compile(
    r"\b(?:mypy|pyright|ruff|flake8|pylint|black|isort|eslint|prettier|biome|tsc|clippy|fmt|vet"
    r"|shellcheck|lint\w*|format\w*|types?|type-?check\w*)\b",
    re.IGNORECASE,
)
#: How such a program ends, also below a ``make check``.
_DIAGNOSED = re.compile(r"^Found \d+ errors?\b|\berror TS\d+:", re.MULTILINE)


@dataclass(slots=True)
class Proof:
    status: Status
    new_tests: list[str] = field(default_factory=list)  # the files
    red_before: bool = False  # a check failed on the old code with the new tests
    tests: list[str] = field(default_factory=list)  # file::name, the new ones that failed there
    error: str = ""
    seconds: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def is_test_file(name: str) -> bool:
    """Does the file belong to the tests: with tests in it, a helper or data?"""
    return any(x.is_test(name) for x in LANGUAGES)


def _added(root: Path, before: str, after: str, generated: Callable[[str], bool]) -> dict[str, str]:
    """The plain files of the tests that ``after`` has and ``before`` has not, helpers and
    data too, for a new test may need them: name → its line for ``git update-index``. What is
    ``generated`` follows from the new code, and is no test of anybody."""
    # ":<mode> <mode> <sha> <sha> <status>" NUL path NUL, not quoted
    raw = git(root, "diff-tree", "-r", "-z", "--no-renames", before, after).stdout.split("\0")
    out = {}
    for meta, name in zip(raw[::2], raw[1::2], strict=False):
        _, mode, _, sha, status = meta.split()
        if status == "A" and mode.startswith("100") and is_test_file(name) and not generated(name):
            out[name] = f"{mode} {sha}\t{name}\0"
    return out


def _runnable(name: str) -> bool:
    language = for_path(name)
    return language is not None and language.is_test(name) and language.runnable(name)


def _holds_tests(root: Path, tree: str, name: str) -> bool:
    if not _runnable(name):
        return False
    try:
        suite = read_tests(name, (file_at(root, tree, name) or b"").decode("utf-8", "replace"))
    except (ValueError, RecursionError):
        return True  # it cannot be read: the name says so
    return bool(suite.tests or suite.asserts)


def _with_files(root: Path, before: str, lines: Mapping[str, str]) -> str:
    """The tree ``before`` with these files of :func:`_added`."""
    with tempfile.TemporaryDirectory(prefix="llm-gate-index-") as td:
        env = {"GIT_INDEX_FILE": str(Path(td) / "index")}
        git(root, "read-tree", before, env=env)
        stdin = "".join(lines.values()).encode("utf-8", "surrogateescape")
        git(root, "update-index", "--add", "-z", "--index-info", env=env, stdin=stdin)
        return git(root, "write-tree", env=env).stdout.strip()


@contextmanager
def _checked_out(root: Path, tree: str, links: list[str]) -> Iterator[Worktree]:
    wt = Worktree.create(root, f"proof-{secrets.token_hex(6)}", links)
    try:
        git(wt.path, "read-tree", "-u", "--reset", tree)
        yield wt
    finally:
        wt.remove()


def _run(wt: Worktree, checks: list[Check], policy: Policy, deadline: float) -> list[CheckResult]:
    rules = policy.for_run(wt.path, links=wt.targets, returns_diff=True)
    rules.session = policy.session  # what the person allowed for this run
    return run_checks(checks, wt.path, rules, output_chars=_OUTPUT_CHARS, deadline=deadline)


def _said(results: Sequence[CheckResult]) -> str:
    return ", ".join(f"{r.name} ({r.status})" for r in results)


def no_test_ran(r: CheckResult) -> bool:
    """Was a red check a linter or a type checker?"""
    return bool(_NO_TESTS.search(f"{r.name} {r.command}") or _DIAGNOSED.search(r.output))


def _undecided(results: Sequence[CheckResult]) -> str:
    """The checks that ended neither green nor red."""
    if not (odd := [r for r in results if r.status not in ("pass", "fail")]):
        return ""
    return f"{_said(odd)}: {odd[0].output[-300:]}"


def _judge(
    root: Path,
    before: str,
    after: str,
    checks: list[Check],
    policy: Policy,
    links: list[str] | None,
    deadline: float,
    proof: Proof,
    red_anyhow: Collection[tuple[str, str]],
    generated: Callable[[str], bool],
    prepare: Callable[[Worktree, float], None],
) -> Status:
    added = _added(root, before, after, generated)
    new = proof.new_tests = sorted(n for n in added if _holds_tests(root, after, n))
    if not new:
        return "no_new_tests"
    if not checks:
        raise WorkspaceError("the project has no checks to run the new tests with")
    linked, _ = worktree_links(root, links)
    with _checked_out(root, _with_files(root, before, added), linked) as wt:
        prepare(wt, deadline)
        results = _run(wt, checks, policy, deadline)
        if all_pass(results):
            return "not_red"
        names = git(wt.path, "ls-files", "-z").stdout.split("\0")
        texts = {n: plainfile.text(wt.path, n) for n in names if n and _runnable(n)}
    red = {i: r for i, r in enumerate(results) if r.status == "fail"}
    proof.red_before = bool(red)

    def failing(rs: Sequence[CheckResult]) -> dict[tuple[str, str], bool]:
        """The failing tests → did the test itself fail, and not at an import?"""
        text = "\n".join(r.output for r in rs)
        found = dict.fromkeys(failing_tests(text, texts), False)
        return found | failing_tests(_NO_IMPORT.sub("", text), texts)

    # A test of a new file that fails cannot have failed before: no need to look.
    named = failing(list(red.values()))
    if own := sorted(f"{f}::{t}" for (f, t), itself in named.items() if itself and f in new):
        proof.tests = own
        return "proved"
    if said := [r for c, r in zip(checks, results, strict=True) if c.key in red_anyhow]:
        # Red without the new tests too: only the names that they give say something.
        rest = {i: r for i, r in enumerate(results) if checks[i].key not in red_anyhow}
        red = {i: r for i, r in red.items() if i in rest}
        proof.red_before = bool(red)
        named = failing([r for r in said if r.status == "fail"])
        if any(f in new for f, _ in named):
            return "cannot_run"
        results = list(rest.values())
        if all_pass(results):
            if named or not all(map(no_test_ran, results)):
                return "not_red"
            raise WorkspaceError(
                f"only the task's own check could tell, and it was red anyhow: {_said(said)}"
            )
    if odd := _undecided(results):
        raise WorkspaceError(f"the checks could not judge the old code: {odd}")
    # Any other red may be as old as the code: what do these checks say without the new files?
    if time.monotonic() >= deadline:
        raise WorkspaceError("no time was left to run the checks on the old code alone")
    with _checked_out(root, before, linked) as wt:
        alone = _run(wt, [checks[i] for i in red], policy, deadline)
    if odd := _undecided(alone):
        raise WorkspaceError(f"the checks could not judge the old code alone: {odd}")
    ours = [r for r, was in zip(red.values(), alone, strict=True) if was.ok]
    if not ours:
        raise WorkspaceError(f"the checks are red before any change: {_said(alone)}")
    named = failing(ours)
    if any(f in new for f, _ in named) or any(_NOT_RUN.search(r.output) for r in ours):
        return "cannot_run"
    if named or all(map(no_test_ran, ours)):
        return "red_elsewhere"
    return "proved"  # by a runner that does not name its tests


def prove(
    root: Path,
    before: str,
    after: str,
    checks: Sequence[Check],
    policy: Policy,
    *,
    links: list[str] | None = None,
    timeout_s: float | None = None,
    red_anyhow: Collection[tuple[str, str]] = (),
    generated: Callable[[str], bool] = lambda _name: False,
    prepare: Callable[[Worktree, float], None] = lambda _wt, _deadline: None,
) -> Proof:
    """Run ``checks`` on the tree ``before`` with the test files that the tree ``after``
    adds. ``root``: a working tree of the repository; nothing in it changes. ``policy``: the
    rules of the run. ``links``: the installed folders to link, ``None`` = by the rule of
    :func:`.setup_run.worktree_links`. ``timeout_s``: for all of it, ``None`` = the sum of
    the checks' own. ``red_anyhow``: the keys of the checks that a task has to turn green, so that
    a red one proves nothing by itself. ``generated``: is this file written by a command of the
    project? ``prepare``: gets the old code with the new tests, and until when, before the checks run
    there; a :class:`.WorkspaceError` of it ends the proof. A proof that cannot be run is one with the status ``error``."""
    started = time.monotonic()
    limit = sum(c.timeout_s for c in checks) if timeout_s is None else timeout_s
    proof = Proof("error")
    try:
        proof.status = _judge(
            root,
            before,
            after,
            list(checks),
            policy,
            links,
            started + limit,
            proof,
            red_anyhow,
            generated,
            prepare,
        )
    except (WorkspaceError, OSError, ValueError, subprocess.SubprocessError) as exc:
        proof.error = str(exc) or type(exc).__name__
    proof.seconds = round(time.monotonic() - started, 2)
    return proof


__all__ = ["Proof", "Status", "is_test_file", "no_test_ran", "prove"]

# SPDX-License-Identifier: AGPL-3.0-or-later
"""Build the task set from held-out material only.

Three kinds of task, each from material the lock holds out (a held-out repo, or
a commit after the cut-off):

* ``commit`` — a real commit by the owner that changed code and tests, where the
  commit's tests fail on the parent and pass on the commit. The model gets the
  parent (without the new tests) and the commit message.
* ``function`` — a Python function whose body is masked. Scored by the tests
  that call it when masking makes them fail (test-based), otherwise by
  compile + similarity to the original (weaker, labelled so).
* ``question`` — "where is X defined" / "what calls X" for symbols that appeared
  after the cut-off; scored by exact facts from the AST.

Every candidate that is dropped is counted with its reason, per language.
"""

from __future__ import annotations

import ast
import hashlib
import logging
import random
import re
import shutil
import textwrap
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from llm_gate.eval import languages, score
from llm_gate.eval.lock import HeldOutLock
from llm_gate.eval.repos import (
    RepoSpec,
    export,
    git_text,
    is_python_test,
    show,
)

log = logging.getLogger("llm_gate.eval")

MAX_CODE_LINES = 600  # changed lines in non-test code; bigger = not one task
VERIFY_TIMEOUT_S = 150.0
VERIFY_RUNS = 2  # times the solved state is tested; it must give the same each time
UNSTABLE = "tests are not stable (same code, different outcomes)"
LANG_BY_SUFFIX = {
    ".py": "python",
    ".rs": "rust",
    ".dart": "dart",
    ".go": "go",
    ".js": "javascript",
    ".ts": "typescript",
    ".sh": "shell",
    ".swift": "swift",
    ".kt": "kotlin",
    ".java": "java",
    ".c": "c",
    ".cpp": "c++",
    ".h": "c/c++ header",
}
TRAILER = re.compile(
    r"^(Co-Authored-By|Signed-off-by|Reviewed-by):.*$", re.IGNORECASE | re.MULTILINE
)


@dataclass
class Drops:
    """Candidates seen and why they were dropped, per language."""

    seen: Counter[str] = field(default_factory=Counter)
    kept: Counter[str] = field(default_factory=Counter)
    reasons: dict[str, Counter[str]] = field(default_factory=dict)

    def drop(self, lang: str, reason: str) -> None:
        self.reasons.setdefault(lang, Counter())[reason] += 1

    def to_json(self) -> dict[str, Any]:
        return {
            "seen": dict(self.seen),
            "kept": dict(self.kept),
            "dropped": {k: dict(v) for k, v in self.reasons.items()},
        }


def task_id(kind: str, repo: str, key: str) -> str:
    return f"{kind}:{repo}:{key}"


def stable_fraction(key: str) -> float:
    """Deterministic 0..1 from a key (smoke-subset selection, shuffles)."""
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF


# -- commits ---------------------------------------------------------------------
@dataclass(frozen=True)
class Commit:
    sha: str
    parent: str
    time: datetime
    email: str
    message: str


def eval_commits(mirror_dir: Path, spec: RepoSpec, lock: HeldOutLock) -> Iterator[Commit]:
    """Non-merge commits by the owner that the lock holds out."""
    fmt = "%H%x1f%P%x1f%ct%x1f%ae%x1f%B%x1e"
    raw = git_text(mirror_dir, "log", "--no-merges", f"--format={fmt}", "HEAD")
    owners = {e.lower() for e in spec.owner_emails}
    for rec in raw.split("\x1e"):
        rec = rec.strip("\n")
        if not rec:
            continue
        sha, parents, ct, email, body = rec.split("\x1f", 4)
        if not parents.strip():
            continue  # root commit: no "before"
        t = datetime.fromtimestamp(int(ct), UTC)
        if owners and email.lower() not in owners:
            continue
        if not lock.is_eval_material(spec.id, t):
            continue
        yield Commit(sha, parents.split()[0], t, email, TRAILER.sub("", body).strip())


def changed(mirror_dir: Path, c: Commit) -> list[tuple[str, str, int]]:
    """(status, path, changed lines) of a commit vs its parent."""
    stat = git_text(mirror_dir, "diff", "--numstat", "--no-renames", c.parent, c.sha)
    status = git_text(mirror_dir, "diff", "--name-status", "--no-renames", c.parent, c.sha)
    lines: dict[str, int] = {}
    for ln in stat.splitlines():
        a, d, path = ln.split("\t", 2)
        lines[path] = (int(a) if a.isdigit() else 0) + (int(d) if d.isdigit() else 0)
    out = []
    for ln in status.splitlines():
        st, path = ln.split("\t", 1)
        out.append((st[0], path, lines.get(path, 0)))
    return out


#: Every suffix a runner knows, over the table above (.tsx, .mjs, …).
ALL_SUFFIXES = {
    s: ("typescript" if "ts" in s else "javascript") if lang is languages.JAVASCRIPT else name
    for name, lang in languages.BY_NAME.items()
    for s in lang.suffixes
} | LANG_BY_SUFFIX


def language_of(paths: Sequence[str], suffixes: Mapping[str, str] = LANG_BY_SUFFIX) -> str:
    c = Counter(suffixes.get(PurePosixPath(p).suffix, "") for p in paths)
    c.pop("", None)
    return c.most_common(1)[0][0] if c else "other"


def commit_language(paths: Sequence[str]) -> str:
    """The language most of a commit's code files are in."""
    rest = [p for p in paths if not is_python_test(p)]
    lang = language_of([p for p in rest if language_of([p]) != "other"] or paths)
    # a Python commit stays one whatever else it touches in the wider table
    return lang if lang == "python" else language_of(rest or paths, ALL_SUFFIXES)


def inline_test_changes(
    mirror_dir: Path, c: Commit, runner: languages.Language, paths: Sequence[str]
) -> tuple[list[str], set[str]]:
    """(source files whose inline tests ``c`` changed, those where nothing else did)."""
    changed_tests_in: list[str] = []
    only_tests: set[str] = set()
    if runner.split is None:
        return changed_tests_in, only_tests
    for rel in paths:
        if PurePosixPath(rel).suffix not in runner.suffixes:
            continue
        new = (show(mirror_dir, c.sha, rel) or b"").decode("utf-8", "replace")
        old = (show(mirror_dir, c.parent, rel) or b"").decode("utf-8", "replace")
        (new_code, new_tests), (old_code, old_tests) = runner.split(new), runner.split(old)
        if new_tests != old_tests:
            changed_tests_in.append(rel)
            if new_code.split() == old_code.split():
                only_tests.add(rel)
    return changed_tests_in, only_tests


def solved_state(
    mirror_dir: Path,
    rev: str,
    spec: RepoSpec,
    tests: Sequence[str],
    root: Path,
    *,
    runs: int = VERIFY_RUNS,
    timeout_s: float = VERIFY_TIMEOUT_S,
) -> tuple[score.TestRun, str]:
    """``tests`` on ``runs`` fresh copies of ``rev`` (in ``root``, removed again):
    the first outcome, and why it cannot be relied on ("" = it can)."""

    def once() -> score.TestRun:
        shutil.rmtree(root, ignore_errors=True)
        try:
            export(mirror_dir, rev, root)
            return score.run_tests(root, spec, tests, timeout_s=timeout_s)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    first = once()
    if first.timed_out:
        return first, "tests too slow"
    passed = score.pass_to_pass(first.outcomes, first.outcomes)
    if passed:
        for _ in range(runs - 1):
            again = once()
            if again.timed_out:
                return first, "tests too slow"
            if score.pass_to_pass(again.outcomes, again.outcomes) != passed:
                return first, UNSTABLE
    return first, ""


def _unsolved_outcomes(
    root: Path, spec: RepoSpec, tests: Sequence[str], wanted: Sequence[str], timeout_s: float
) -> score.TestRun:
    """``tests`` on the parent. pytest runs nothing at all when one file cannot be
    imported, so then each file runs alone: the others' tests may well pass."""
    whole = score.run_tests(root, spec, tests, timeout_s=timeout_s)
    files: dict[str, list[str]] = {}
    for sel in tests:
        files.setdefault(sel.partition("::")[0], []).append(sel)
    if (
        whole.timed_out
        or len(files) < 2
        or all(t in whole.outcomes for t in wanted)
        or any(languages.for_path(rel) is not languages.PYTHON for rel in files)
    ):
        return whole
    runs = [score.run_tests(root, spec, sels, timeout_s=timeout_s) for sels in files.values()]
    return replace(
        whole,
        outcomes={k: v for r in runs for k, v in r.outcomes.items()},
        timed_out=any(r.timed_out for r in runs),
    )


def verify_commit(
    mirror_dir: Path,
    spec: RepoSpec,
    c: Commit,
    test_files: Sequence[str],
    scratch: Path,
    *,
    overlay: Sequence[str],
    timeout_s: float = VERIFY_TIMEOUT_S,
    runs: int = VERIFY_RUNS,
) -> tuple[list[str], list[str], str]:
    """(fail-to-pass, pass-to-pass, drop reason or "") of the selections
    ``test_files``; the files ``overlay`` are laid over the parent first."""
    before_dir = scratch / "before"
    shutil.rmtree(scratch, ignore_errors=True)
    try:
        after, unusable = solved_state(
            mirror_dir, c.sha, spec, test_files, scratch / "after", runs=runs, timeout_s=timeout_s
        )
        if unusable:
            return [], [], unusable
        if not any(o == score.PASSED for o in after.outcomes.values()):
            why = "tests fail after the commit" if after.outcomes else ""
            return [], [], after.problem or why or "tests do not run here (deps/services)"
        export(mirror_dir, c.parent, before_dir)
        overlay_tests(mirror_dir, c.sha, before_dir, overlay)
        wanted = score.pass_to_pass(after.outcomes, after.outcomes)
        before = _unsolved_outcomes(before_dir, spec, test_files, wanted, timeout_s)
        if before.timed_out:
            return [], [], "tests too slow"
        f2p = score.fail_to_pass(before.outcomes, after.outcomes)
        p2p = score.pass_to_pass(before.outcomes, after.outcomes)
        if not f2p:
            return [], [], "no test fails before the commit"
        return f2p, p2p, ""
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def overlay_tests(mirror_dir: Path, rev: str, dest: Path, test_files: Sequence[str]) -> None:
    """Put ``rev``'s version of ``test_files`` into ``dest`` (delete where absent).
    Of a source file with inline tests only those are taken, never its code."""
    for rel in test_files:
        data = show(mirror_dir, rev, rel)
        target = dest / rel
        lang = languages.for_path(rel)
        if lang and lang.split and not lang.is_test(rel):
            if data is not None and target.is_file():
                text = target.read_text("utf-8", "replace")
                spliced = languages.splice_tests(lang, text, data.decode("utf-8", "replace"))
                target.write_text(spliced, "utf-8")
            continue
        if data is None:
            target.unlink(missing_ok=True)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)


def changed_tests(mirror_dir: Path, c: Commit, test_files: Sequence[str]) -> list[str]:
    """Selections (``file::test``) of the test functions a commit added or changed; a whole file
    when none can be told apart (fixtures, helpers, parametrisation only)."""
    out: list[str] = []
    for rel in test_files:
        new = (show(mirror_dir, c.sha, rel) or b"").decode("utf-8", "replace")
        old = (show(mirror_dir, c.parent, rel) or b"").decode("utf-8", "replace")
        lang = languages.for_path(rel)
        tests_in = lang.tests_in if lang else languages.PYTHON.tests_in
        before = dict(tests_in(rel, old))
        ids = [f"{rel}::{name}" for name, src in tests_in(rel, new) if before.get(name) != src]
        out += ids or [rel]
    return out


def mine_commits(
    mirror_dir: Path,
    spec: RepoSpec,
    lock: HeldOutLock,
    scratch: Path,
    drops: Drops,
    *,
    limit: int = 0,
    verify_timeout_s: float = VERIFY_TIMEOUT_S,
    verify_runs: int = VERIFY_RUNS,
    progress: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []
    for c in eval_commits(mirror_dir, spec, lock):
        files = changed(mirror_dir, c)
        paths = [p for _, p, _ in files]
        lang = commit_language(paths)
        runner = languages.BY_NAME.get(lang)
        tests = [p for p in paths if (runner.is_test if runner else is_python_test)(p)]
        rest = [p for p in paths if p not in tests]
        inline, only_tests = (
            inline_test_changes(mirror_dir, c, runner, rest) if runner else ([], set())
        )
        known = {*LANG_BY_SUFFIX, *(runner.suffixes if runner else ())}
        code = [p for p in rest if PurePosixPath(p).suffix in known and p not in only_tests]
        drops.seen[lang] += 1
        if not code:
            drops.drop(lang, "no code change")
            continue
        if runner is None:
            drops.drop(lang, "runner not implemented for this language")
            continue
        if not tests and not inline:
            drops.drop(lang, "no test change")
            continue
        if why := runner.unavailable(spec):
            drops.drop(lang, why)
            continue
        if any(spec.is_blocked(p) for p in paths):
            drops.drop(lang, "touches a file with a secret finding")
            continue
        n_code = sum(n for _, p, n in files if p in code)
        if n_code > MAX_CODE_LINES:
            drops.drop(lang, f"code change over {MAX_CODE_LINES} lines")
            continue
        if not c.message or len(c.message) < 20:
            drops.drop(lang, "commit message too short to be an instruction")
            continue
        if limit and len(tasks) >= limit:
            drops.drop(lang, "over the per-repo limit")
            continue
        runnable = [t for t in tests if runner.runnable(t)] + inline
        if not runnable:
            drops.drop(lang, "only test helpers changed")
            continue
        selected = changed_tests(mirror_dir, c, runnable)
        if progress:
            progress(
                f"verify {spec.name} {c.sha[:8]} ({len(runnable)} test files, "
                f"{len(selected)} selections)"
            )
        f2p, p2p, why = verify_commit(
            mirror_dir,
            spec,
            c,
            selected,
            scratch / c.sha[:12],
            overlay=tests + inline,
            timeout_s=verify_timeout_s,
            runs=verify_runs,
        )
        if why:
            drops.drop(lang, why)
            continue
        drops.kept[lang] += 1
        tasks.append(
            {
                "id": task_id("commit", spec.name, c.sha[:10]),
                "kind": "commit",
                "repo": spec.name,
                "language": lang,
                "commit": c.sha,
                "parent": c.parent,
                "time": c.time.isoformat(timespec="seconds"),
                "instruction": c.message,
                "test_files": tests,
                **({"inline_tests": inline} if inline else {}),
                "run_tests": selected,
                "code_files": code,
                "code_lines": n_code,
                "f2p": f2p,
                "p2p": p2p,
                "metric": "tests",
            }
        )
    return tasks


# -- Python symbols ------------------------------------------------------------------
@dataclass(frozen=True)
class PyFunc:
    path: str
    qualname: str
    name: str
    lineno: int  # first line of the def (decorators excluded)
    body_start: int  # first statement after the docstring
    end: int
    source: str  # the whole def as written
    has_doc: bool
    decorators: tuple[str, ...] = ()


def py_functions(rel: str, text: str) -> list[PyFunc]:
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return []
    lines = text.splitlines()
    out: list[PyFunc] = []

    def visit(node: ast.AST, prefix: str) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                q = f"{prefix}{child.name}"
                body = child.body
                head = body[0] if body else None
                has_doc = bool(
                    isinstance(head, ast.Expr)
                    and isinstance(head.value, ast.Constant)
                    and isinstance(head.value.value, str)
                )
                first = body[1] if has_doc and len(body) > 1 else body[0]
                end = child.end_lineno or child.lineno
                out.append(
                    PyFunc(
                        rel,
                        q,
                        child.name,
                        child.lineno,
                        first.lineno,
                        end,
                        "\n".join(lines[child.lineno - 1 : end]),
                        has_doc,
                        tuple(ast.unparse(d) for d in child.decorator_list),
                    )
                )
            elif isinstance(child, ast.ClassDef):
                visit(child, f"{prefix}{child.name}.")

    visit(tree, "")
    return out


def find_function(rel: str, text: str, task: Mapping[str, Any]) -> PyFunc | None:
    """The definition a function task masks. A name can be defined more than once (a
    property's getter and setter), so its line decides; None = not exactly one."""
    line = task.get("lineno")
    found = [
        f
        for f in py_functions(rel, text)
        if f.qualname == task["qualname"] and line in (None, f.lineno)
    ]
    return found[0] if len(found) == 1 else None


def mask_function(text: str, f: PyFunc) -> str:
    """``text`` with ``f``'s body (after its docstring) replaced by a marker."""
    lines = text.splitlines()
    body = lines[f.body_start - 1 : f.end]
    indent = re.match(r"\s*", body[0]).group(0) if body else "    "  # type: ignore[union-attr]
    marker = [f"{indent}# <MASKED: implement this body>", f"{indent}raise NotImplementedError"]
    return "\n".join(lines[: f.body_start - 1] + marker + lines[f.end :]) + "\n"


def replace_function(text: str, f: PyFunc, new_def: str) -> str:
    """``text`` with the def of ``f`` replaced by ``new_def`` (re-indented)."""
    lines = text.splitlines()
    indent = re.match(r"\s*", lines[f.lineno - 1]).group(0)  # type: ignore[union-attr]
    new_lines = _reindent(new_def, indent)
    return "\n".join(lines[: f.lineno - 1] + new_lines + lines[f.end :]) + "\n"


def _reindent(code: str, indent: str) -> list[str]:
    raw = code.strip("\n").splitlines()
    first = next((ln for ln in raw if ln.strip() and not ln.lstrip().startswith("@")), "")
    cur = re.match(r"\s*", first).group(0) if first else ""  # type: ignore[union-attr]
    out = []
    for ln in raw:
        if ln.lstrip().startswith("@"):
            continue  # keep the original's decorators
        out.append(indent + ln[len(cur) :] if ln.startswith(cur) else indent + ln.lstrip())
    return out


def _new_symbols(
    mirror_dir: Path, spec: RepoSpec, lock: HeldOutLock, head: str
) -> tuple[list[str], set[tuple[str, str]]]:
    """Python files at ``head`` and the (path, qualname) pairs that count as held out:
    all of them in a held-out repo, else those absent at the last pre-cut-off commit."""
    files = [
        p
        for p in git_text(mirror_dir, "ls-tree", "-r", "--name-only", head).splitlines()
        if p.endswith(".py") and not spec.is_blocked(p)
    ]
    if spec.held_out:
        return files, set()
    base = git_text(mirror_dir, "rev-list", "-1", f"--before={lock.cutoff}", head).strip()
    old: set[tuple[str, str]] = set()
    if base:
        for p in files:
            data = show(mirror_dir, base, p)
            if data is not None:
                old |= {(p, f.qualname) for f in py_functions(p, data.decode("utf-8", "replace"))}
    return files, old


def mine_functions(
    mirror_dir: Path,
    spec: RepoSpec,
    lock: HeldOutLock,
    head: str,
    scratch: Path,
    drops: Drops,
    *,
    limit: int = 30,
    test_backed_tries: int = 40,
    verify_timeout_s: float = VERIFY_TIMEOUT_S,
    verify_runs: int = VERIFY_RUNS,
    progress: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    files, old = _new_symbols(mirror_dir, spec, lock, head)
    tests = [p for p in files if is_python_test(p)]
    test_text = {p: (show(mirror_dir, head, p) or b"").decode("utf-8", "replace") for p in tests}
    cands: list[tuple[PyFunc, list[str]]] = []
    shared: set[tuple[str, str]] = set()  # (path, qualname) with more than one definition
    for p in files:
        if p in test_text or PurePosixPath(p).name in ("setup.py", "__init__.py"):
            continue
        text = (show(mirror_dir, head, p) or b"").decode("utf-8", "replace")
        funcs = py_functions(p, text)
        names = Counter(f.qualname for f in funcs)
        shared |= {(p, q) for q, n in names.items() if n > 1}
        alike = Counter((f.qualname, f.decorators) for f in funcs)
        for f in funcs:
            drops.seen["python"] += 1
            if not spec.held_out and (p, f.qualname) in old:
                drops.drop("python", "function existed before the cut-off")
                continue
            n = f.end - f.body_start + 1
            if f.name.startswith("__") or not 4 <= n <= 40:
                drops.drop("python", "body size out of 4-40 lines / dunder")
                continue
            if alike[f.qualname, f.decorators] > 1:
                drops.drop("python", "another definition has the same name and decorators")
                continue
            users = [t for t, s in test_text.items() if re.search(rf"\b{re.escape(f.name)}\b", s)]
            cands.append((f, users))
    rng = random.Random(f"{spec.name}:{head}")
    rng.shuffle(cands)
    cands.sort(key=lambda fu: 0 if fu[1] else 1)  # test-backed first
    tasks: list[dict[str, Any]] = []
    tried = 0
    for f, users in cands:
        if len(tasks) >= limit:
            drops.drop("python", "over the per-repo limit")
            continue
        metric = "similarity"
        f2p: list[str] = []
        p2p: list[str] = []
        runnable = tests_using(
            f.name,
            [
                t
                for t in users
                if PurePosixPath(t).name.startswith("test_")
                or PurePosixPath(t).name.endswith("_test.py")
            ],
            test_text,
        )
        if runnable and spec.python and tried < test_backed_tries:
            tried += 1
            if progress:
                progress(f"verify {spec.name} {f.path}:{f.qualname}")
            f2p, p2p, why = _verify_function(
                mirror_dir,
                spec,
                head,
                f,
                runnable,
                scratch / f"fn{tried}",
                verify_timeout_s,
                verify_runs,
            )
            if why:
                drops.drop("python", why)
                continue
            if f2p:
                metric = "tests"
        drops.kept["python"] += 1
        at = f"@L{f.lineno}" if (f.path, f.qualname) in shared else ""
        tasks.append(
            {
                "id": task_id("function", spec.name, f"{f.path}:{f.qualname}{at}"),
                "kind": "function",
                "repo": spec.name,
                "language": "python",
                "rev": head,
                "path": f.path,
                "qualname": f.qualname,
                "lineno": f.lineno,
                "original": f.source,
                "run_tests": runnable if metric == "tests" else [],
                "f2p": f2p,
                "p2p": p2p,
                "metric": metric,
            }
        )
    return tasks


def tests_using(name: str, files: Sequence[str], texts: Mapping[str, str]) -> list[str]:
    """Node ids of the test functions in ``files`` whose source mentions ``name``
    (a whole file when the name is only used at module level, e.g. in a fixture)."""
    out: list[str] = []
    rx = re.compile(rf"\b{re.escape(name)}\b")
    for rel in files:
        ids = [
            f"{rel}::{t.qualname.replace('.', '::')}"
            for t in py_functions(rel, texts.get(rel, ""))
            if t.name.startswith("test") and rx.search(t.source)
        ]
        out += ids or [rel]
    return out


def _verify_function(
    mirror_dir: Path,
    spec: RepoSpec,
    head: str,
    f: PyFunc,
    tests: Sequence[str],
    scratch: Path,
    timeout_s: float = VERIFY_TIMEOUT_S,
    runs: int = VERIFY_RUNS,
) -> tuple[list[str], list[str], str]:
    """(fail-to-pass, pass-to-pass, drop reason or ""); without fail-to-pass tests the
    task is scored by similarity."""
    orig, unusable = solved_state(
        mirror_dir, head, spec, tests, scratch, runs=runs, timeout_s=timeout_s
    )
    if unusable == UNSTABLE:
        return [], [], unusable
    if unusable or not orig.outcomes:
        return [], [], ""
    try:
        export(mirror_dir, head, scratch)
        target = scratch / f.path
        target.write_text(mask_function(target.read_text("utf-8"), f), "utf-8")
        masked = score.run_tests(scratch, spec, tests, timeout_s=timeout_s)
        if masked.timed_out:
            return [], [], ""
        f2p = score.fail_to_pass(masked.outcomes, orig.outcomes)
        return f2p, score.pass_to_pass(masked.outcomes, orig.outcomes), ""
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


# -- project questions -----------------------------------------------------------------
def mine_questions(
    mirror_dir: Path, spec: RepoSpec, lock: HeldOutLock, head: str, drops: Drops, *, limit: int = 30
) -> list[dict[str, Any]]:
    """Definition-site and caller questions for symbols new since the cut-off."""
    files, old = _new_symbols(mirror_dir, spec, lock, head)
    src = [p for p in files if not is_python_test(p)]
    defs: dict[str, list[PyFunc]] = {}
    calls: dict[str, set[str]] = {}
    for p in src:
        text = (show(mirror_dir, head, p) or b"").decode("utf-8", "replace")
        for f in py_functions(p, text):
            defs.setdefault(f.name, []).append(f)
            try:
                node = ast.parse(textwrap.dedent(f.source))
            except SyntaxError:
                continue
            for n in ast.walk(node):
                if isinstance(n, ast.Call):
                    name = (
                        n.func.id
                        if isinstance(n.func, ast.Name)
                        else n.func.attr
                        if isinstance(n.func, ast.Attribute)
                        else ""
                    )
                    if name and name != f.name:
                        calls.setdefault(name, set()).add(f.qualname)
    cands = []
    for name, fs in defs.items():
        if len(fs) != 1 or name.startswith("_") or len(name) < 6:
            continue
        f = fs[0]
        if not spec.held_out and (f.path, f.qualname) in old:
            continue
        cands.append(f)
    cands.sort(key=lambda f: stable_fraction(f"{spec.name}:{f.path}:{f.qualname}"))
    tasks: list[dict[str, Any]] = []
    for f in cands:
        if len(tasks) >= limit:
            break
        drops.seen["python"] += 1
        callers = sorted(calls.get(f.name, set()))
        if 1 <= len(callers) <= 4 and len(tasks) % 2 == 1:
            tasks.append(
                {
                    "id": task_id("question", spec.name, f"callers:{f.qualname}"),
                    "kind": "question",
                    "repo": spec.name,
                    "language": "python",
                    "rev": head,
                    "question": (
                        f"In the `{spec.name}` repository, which functions or methods "
                        f"call `{f.name}`? List their names."
                    ),
                    "answer": {"callers": [c.split(".")[-1] for c in callers]},
                    "metric": "facts",
                }
            )
        else:
            tasks.append(
                {
                    "id": task_id("question", spec.name, f"defined:{f.qualname}"),
                    "kind": "question",
                    "repo": spec.name,
                    "language": "python",
                    "rev": head,
                    "question": (
                        f"In the `{spec.name}` repository, in which file is the "
                        f"function `{f.qualname}` defined? Answer with the path "
                        f"relative to the repository root."
                    ),
                    "answer": {"path": f.path},
                    "metric": "facts",
                }
            )
        drops.kept["python"] += 1
    return tasks


def assign_smoke(tasks: list[dict[str, Any]], *, per_kind: Mapping[str, int]) -> None:
    """Mark a deterministic, kind-balanced smoke subset (``smoke: true``)."""
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for t in tasks:
        t["smoke"] = False
        by_kind.setdefault(str(t["kind"]), []).append(t)
    for kind, ts in by_kind.items():
        ts = sorted(
            ts,
            key=lambda t: (0 if t.get("metric") == "tests" else 1, stable_fraction(str(t["id"]))),
        )
        # spread over repos: round-robin
        repos: dict[str, list[dict[str, Any]]] = {}
        for t in ts:
            repos.setdefault(str(t["repo"]), []).append(t)
        picked = 0
        want = per_kind.get(kind, 0)
        while picked < want and any(repos.values()):
            for r in sorted(repos):
                if repos[r] and picked < want:
                    repos[r].pop(0)["smoke"] = True
                    picked += 1

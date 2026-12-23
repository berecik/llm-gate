# SPDX-License-Identifier: AGPL-3.0-or-later
"""An existing task set: where its repositories are now, and whether its tasks hold.

A task set is data and is never changed here. The repository specs in it record
what was mined; ``repos.json`` says where each repository (by id) and its test
environment are today. Nothing in this module calls a model.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from collections.abc import Collection, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from llm_gate.eval import languages, lock, mine, score
from llm_gate.eval.repos import RepoSpec, export, git_text, is_local, mirror, show

OK = "ok"
DEFECTIVE = "defective"
NOT_CHECKED = "not checked"  # this machine could not say; not the task's fault
#: Task ids named in an error before it says "and n more".
SHOWN = 10


class TaskSetError(Exception):
    """The task set cannot be used as asked; the text says why."""


# -- repos.json --------------------------------------------------------------------
def read_repos(path: Path) -> dict[str, dict[str, Any]]:
    """The entries of ``repos.json`` by repository id."""
    try:
        raw = json.loads(path.read_text("utf-8"))
    except OSError as e:
        raise TaskSetError(
            f"cannot read the repository list {path} ({e.strerror}): name it with --repos "
            f"or agent.yaml eval.repos"
        ) from None
    except ValueError as e:
        raise TaskSetError(f"{path} is not JSON: {e}") from None
    if not isinstance(raw, list) or not all(isinstance(r, dict) and r.get("id") for r in raw):
        raise TaskSetError(f"{path} is not a list of objects with an `id`")
    out: dict[str, dict[str, Any]] = {}
    for r in raw:
        if out.setdefault(str(r["id"]), r) is not r:
            raise TaskSetError(f"{path} names {r['id']} twice")
    return out


def places(entry: Mapping[str, Any], row: Mapping[str, Any]) -> dict[str, Any]:
    """The fields of a :class:`RepoSpec` that say where things are, from an entry of
    ``repos.json`` and the manifest's row (its ``path`` is the default source)."""
    return {
        "source": str(entry.get("source") or row.get("path") or ""),
        "python": str(entry.get("python") or ""),
        "ro_paths": tuple(str(p) for p in entry.get("ro_paths") or ()),
        "pythonpath": tuple(str(p) for p in entry.get("pythonpath") or ()),
        "extra": dict(entry.get("extra") or {}),
    }


def _recorded(taskset: Mapping[str, Any], name: str) -> list[RepoSpec]:
    return [RepoSpec.from_json(r) for r in taskset["repos"] if r["name"] == name]


def resolve(
    taskset: Mapping[str, Any],
    repos_file: Path,
    manifest: Path,
    names: Collection[str] | None = None,
) -> tuple[dict[str, RepoSpec], dict[str, str]]:
    """The repositories ``names`` (default: those of all tasks) as ``repos.json`` has
    them now, and the problems of the others, both by the name the tasks use.

    What was mined stays: name, held-out state, addresses. Files the task set
    blocks stay blocked, and what the manifest flags today is added."""
    names = {str(t["repo"]) for t in taskset["tasks"]} if names is None else names
    specs: dict[str, RepoSpec] = {}
    problems: dict[str, str] = {}
    if not names:
        return specs, problems
    entries = read_repos(repos_file)
    rows = {str(r.get("id")): r for r in lock.load_manifest(manifest)} if manifest.is_file() else {}
    for name in sorted(names):
        recorded = _recorded(taskset, name)
        ids = sorted({s.id for s in recorded})
        if len(ids) != 1:
            problems[name] = (
                f"two repositories are named {name!r}: {' and '.join(ids)}"
                if ids
                else f"the task set does not describe its repository {name!r}"
            )
            continue
        entry = entries.get(ids[0])
        if entry is None:
            problems[name] = f"{repos_file} has no entry with the id {ids[0]} ({name})"
            continue
        row = rows.get(ids[0], {})
        blocked = {b for s in recorded for b in s.blocked} | set(lock.secret_files(row))
        spec = replace(recorded[0], blocked=tuple(sorted(blocked)), **places(entry, row))
        if not spec.source:
            problems[name] = f"{name}: neither {repos_file} nor the manifest says where it is"
            continue
        specs[name] = spec
    return specs, problems


def missing_paths(spec: RepoSpec) -> list[str]:
    """What ``spec`` names on this machine and is not there."""
    named = [("repository", spec.source)] if is_local(spec.source) else []
    if "/" in spec.python:
        named.append(("Python interpreter", spec.python))
    named += [("ro_paths entry", p) for p in spec.ro_paths]
    if prepared := spec.extra.get("node_modules"):
        named.append(("node_modules folder", str(prepared)))
    return [f"{spec.name}: the {what} {p} does not exist" for what, p in named if not _there(p)]


def _there(path: str) -> bool:
    try:
        return Path(path).exists()
    except OSError:
        return False


# -- commits -------------------------------------------------------------------------
def lost_commits(
    spec: RepoSpec,
    tasks: Sequence[Mapping[str, Any]],
    taskset: Mapping[str, Any],
    mirrors: Path,
    *,
    strict: bool = False,
) -> dict[str, str]:
    """Task id → a commit it needs that the repository does not have (any more).

    Brings the mirror up to date first, also when the repository has moved. A
    failed fetch is an error for a local repository, and for any with ``strict``."""
    needed = {
        str(t["id"]): [str(t[k]) for k in ("commit", "parent", "rev") if t.get(k)] for t in tasks
    }
    if not any(needed.values()):
        return {}
    try:
        mdir = mirror(
            spec,
            mirrors,
            moved_from=[s.source for s in _recorded(taskset, spec.name)],
            strict=strict or is_local(spec.source),
        )
        # Reachable, not merely present: a mirror keeps objects its source has lost.
        have = set(git_text(mdir, "rev-list", "--all").split())
    except subprocess.CalledProcessError as e:
        err = (e.stderr or b"").decode("utf-8", "replace").strip()
        raise TaskSetError(f"{spec.name}: git cannot read {spec.source}: {err}") from None
    except ValueError as e:
        raise TaskSetError(f"{spec.name}: {e}") from None
    return {
        tid: gone[0]
        for tid, shas in needed.items()
        if (gone := [sha for sha in shas if sha not in have])
    }


def require(
    spec: RepoSpec,
    tasks: Sequence[Mapping[str, Any]],
    taskset: Mapping[str, Any],
    mirrors: Path,
) -> None:
    """:class:`TaskSetError` unless ``tasks`` can run: every path and commit is there."""
    if why := missing_paths(spec):
        raise TaskSetError("; ".join(why))
    lost = lost_commits(spec, tasks, taskset, mirrors)
    if lost:
        shown = [f"{tid} needs {sha}" for tid, sha in list(lost.items())[:SHOWN]]
        more = [f"and {len(lost) - SHOWN} more"] if len(lost) > SHOWN else []
        raise TaskSetError(
            f"{spec.source} does not have the commits of {len(lost)} tasks: "
            f"{', '.join(shown + more)} (`repoint` lists them all)"
        )


# -- tasks ---------------------------------------------------------------------------
def verify_task(
    task: Mapping[str, Any],
    spec: RepoSpec,
    mirror_dir: Path,
    scratch: Path,
    *,
    runs: int = mine.VERIFY_RUNS,
    timeout_s: float = mine.VERIFY_TIMEOUT_S,
) -> tuple[str, str]:
    """(status, why): the reference solution must pass, the same each time, and the
    unsolved state must not, both scored as a run scores them."""
    commit = task["kind"] == "commit"
    rel, text, func = "", "", None
    if not commit:
        rel = str(task["path"])
        text = (show(mirror_dir, str(task["rev"]), rel) or b"").decode("utf-8", "replace")
        func = mine.find_function(rel, text, task)
        if func is None:
            return DEFECTIVE, "the masked function is not found, or not uniquely"
        if task["metric"] != "tests":
            return OK, ""
    lang = languages.BY_NAME[str(task["language"])]
    if why := lang.unavailable(spec):
        return NOT_CHECKED, why
    tests = [str(t) for t in task["run_tests"]]
    root = scratch / "repo"
    try:
        solved = str(task["commit"] if commit else task["rev"])
        after, why = mine.solved_state(
            mirror_dir, solved, spec, tests, root, runs=runs, timeout_s=timeout_s
        )
        if why:
            return DEFECTIVE, why
        if not after.outcomes:
            return NOT_CHECKED, after.problem or "no test ran on the reference solution"
        if not score.verdict(after.outcomes, task["f2p"], task["p2p"])[0]:
            return DEFECTIVE, "the reference solution does not pass"
        export(mirror_dir, str(task["parent"]) if commit else solved, root)
        if func is None:
            hidden = [*task["test_files"], *task.get("inline_tests", [])]
            mine.overlay_tests(mirror_dir, solved, root, hidden)
        else:
            (root / rel).write_text(mine.mask_function(text, func), "utf-8")
        before = score.run_tests(root, spec, tests, timeout_s=timeout_s)
        if score.verdict(before.outcomes, task["f2p"], task["p2p"])[0]:
            return DEFECTIVE, "its tests pass with no change made"
        return OK, ""
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def read_skips(items: Sequence[str], taskset: Mapping[str, Any]) -> frozenset[str]:
    """Task ids from ``items``: ids, files with one id per line (``#`` comments), or
    files that ``verify`` wrote for this very task set."""
    known = {str(t["id"]) for t in taskset["tasks"]}
    ids: set[str] = set()
    for item in items:
        if item in known:
            ids.add(item)
            continue
        try:
            text = Path(item).read_text("utf-8")
        except OSError:
            raise TaskSetError(
                f"{item} is neither a task of this set nor a readable file"
            ) from None
        if not text.lstrip().startswith("{"):
            lines = (ln.strip() for ln in text.splitlines())
            ids |= {ln for ln in lines if ln and not ln.startswith("#")}
            continue
        try:
            doc = json.loads(text)
        except ValueError as e:
            raise TaskSetError(f"{item} is not JSON: {e}") from None
        if doc.get("taskset_sha") != taskset.get("sha256"):
            raise TaskSetError(f"{item} was written for another task set")
        if not doc.get("complete"):
            raise TaskSetError(f"{item} is from a `verify` that did not finish")
        ids |= set(doc.get("defective") or {})
    if unknown := sorted(ids - known):
        raise TaskSetError(f"not in this task set: {', '.join(unknown[:SHOWN])}")
    return frozenset(ids)

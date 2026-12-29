# SPDX-License-Identifier: AGPL-3.0-or-later
"""The result of a run as a new local branch of the project (docs/LADDER.md §8).

The commits are made from tree objects, so the project's working tree, index, stash and
current branch are not touched. Nothing is pushed, no hook runs, nothing is signed.
"""

from __future__ import annotations

import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llm_gate.agent.gitrun import filtered
from llm_gate.agent.headless import SetupError
from llm_gate.agent.workspace import WorkspaceError, Worktree, git

#: Why a good result is kept as commits only (:func:`write`, ``withheld``).
MOVED = (
    "not written: the project's branches, index or git settings changed during the run (see "
    "project_moved); the commit is there"
)


def check_branch(project: Path, name: str, force: bool) -> None:
    """:class:`SetupError` when a run could not write this branch at its end."""
    r = git(project, "check-ref-format", "--branch", name, check=False)
    if r.returncode != 0 or r.stdout.strip() != name:
        raise SetupError(f"--branch: {name!r} is not a branch name")
    held = git(project, "worktree", "list", "--porcelain").stdout.splitlines()
    if f"branch refs/heads/{name}" in held:
        raise SetupError(f"--branch: {name!r} is checked out in a working tree")
    names = git(project, "for-each-ref", "--format=%(refname)", "refs/heads").stdout.splitlines()
    for other in (n.removeprefix("refs/heads/") for n in names):
        if other == name and not force:
            raise SetupError(f"--branch: {name!r} exists (--branch-force replaces it)")
        if other.startswith(f"{name}/") or name.startswith(f"{other}/"):
            raise SetupError(f"--branch: {name!r} cannot exist beside the branch {other!r}")


def identity(project: Path, kind: str) -> dict[str, str]:
    """The project's git identity for the commits, else a name of llm-gate's own."""
    name, email = (
        git(project, "config", "--get", f"user.{k}", check=False).stdout.strip()
        for k in ("name", "email")
    )
    if not (name and email):
        name, email = f"llm-gate {kind}", f"llm-gate-{kind}@localhost"
    return {
        f"GIT_{who}_{k}": v
        for who in ("AUTHOR", "COMMITTER")
        for k, v in (("NAME", name), ("EMAIL", email))
    }


@dataclass(frozen=True)
class Step:
    """One commit: the state of the files, and what to say about it."""

    task: str
    tree: str
    title: str
    body: str


def report(name: str, tasks: Sequence[str] = (), checks: str = "") -> dict[str, Any]:
    """The ``branch`` of a result, before anything is written."""
    return {
        "name": name,
        "written": False,
        "commit": "",
        "base": "",
        "includes_uncommitted": False,
        "tasks": list(tasks),
        "commits": [],
        "checks": checks,
        "error": "",
    }


def write(
    wt: Worktree,
    start: str,
    steps: Sequence[Step],
    out: dict[str, Any],
    *,
    kind: str,
    run_id: str,
    force: bool = False,
    withheld: str = "",
    onto: str = "",
) -> None:
    """``steps`` as commits on top of the project's ``HEAD`` of the start, and the branch
    ``out["name"]`` on the last one. ``start``: the worktree's own first commit, a snapshot
    on top of that ``HEAD``. ``withheld``: why there are only the commits and no branch.
    ``onto``: a commit that an earlier call made; ``steps`` follow it.
    What goes wrong is in ``out["error"]``."""
    root, project = wt.path, wt.project
    try:
        if raw := filtered(project):
            # The snapshots hold them as they are on the disk, git-crypt's decrypted.
            raise WorkspaceError(
                f"a git filter rewrites {', '.join(raw[:3])} when they are committed, and "
                "llm-gate runs no filter; use --apply and commit yourself"
            )
        who = identity(project, kind)

        def commit(tree: str, parent: str, *message: str) -> str:
            args = [x for m in message for x in ("-m", m)] + (["-p", parent] if parent else [])
            return git(root, "commit-tree", "--no-gpg-sign", tree, *args, env=who).stdout.strip()

        tip = git(root, "rev-parse", "--verify", "-q", f"{start}^", check=False)
        head = out["base"] = tip.stdout.strip()
        if not head or git(root, "rev-parse", f"{head}^{{tree}}").stdout.strip() != wt.base_tree:
            out["includes_uncommitted"] = True
            if not onto:
                head = commit(
                    wt.base_tree,
                    head,
                    f"Uncommitted changes the {kind} started from",
                    f"Not made by the {kind} {run_id}: the project had them already.",
                )
        head = onto or head
        for s in steps:
            subject = "".join(c for c in " ".join(s.title.split()) if c.isprintable())
            head = commit(s.tree, head, subject or s.task, s.body)
            out["commits"].append({"task": s.task, "commit": head})
        out["commit"] = head
        if withheld:
            out["error"] = withheld
            return
        # `git branch` itself refuses one that exists or is checked out by now
        git(project, "branch", "--no-track", *(["-f"] if force else []), out["name"], head)
        out["written"] = True
    except (WorkspaceError, OSError, subprocess.SubprocessError) as exc:
        out["error"] = str(exc)[:400]


__all__ = ["MOVED", "Step", "check_branch", "report", "write"]

# SPDX-License-Identifier: AGPL-3.0-or-later
"""The project the agent works in: its root, what changed, and the
throw-away git worktree of ``--worktree``.

What changed is measured with git without touching the owner's index or
working tree: the whole working tree (tracked and untracked files, minus what
``.gitignore`` hides) is written into a temporary index and stored as a tree
object — once before the task and once after; the diff between the two trees
is the task's diff, and ``git apply`` takes it back to the working tree.
Outside a git repository the agent's own edits are diffed instead (changes
made by commands are then not seen).
"""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

from llm_gate import paths
from llm_gate.agent.tools import content_of, unified

_GIT_ID = {
    "GIT_AUTHOR_NAME": "llm-gate code",
    "GIT_AUTHOR_EMAIL": "llm-gate-code@localhost",
    "GIT_COMMITTER_NAME": "llm-gate code",
    "GIT_COMMITTER_EMAIL": "llm-gate-code@localhost",
}


# Caches that are never part of a change, even where .gitignore misses them.
CACHE_EXCLUDES = (
    ":(exclude,glob)**/__pycache__/**",
    ":(exclude,glob)**/*.pyc",
    ":(exclude,glob)**/.pytest_cache/**",
    ":(exclude,glob)**/.mypy_cache/**",
    ":(exclude,glob)**/.ruff_cache/**",
)


class WorkspaceError(Exception):
    pass


def git(
    root: Path, *args: str, env: dict[str, str] | None = None, check: bool = True
) -> subprocess.CompletedProcess[str]:
    r = subprocess.run(
        ["git", *args],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, **(env or {})},
        check=False,
    )
    if check and r.returncode != 0:
        raise WorkspaceError(f"git {' '.join(args)}: {r.stderr.strip() or r.returncode}")
    return r


def _git_exact(root: Path, *args: str) -> str:
    """Git's output with its line ends as they are: text mode would turn CRLF
    into LF, and a diff of a CRLF file would then no longer apply."""
    r = subprocess.run(["git", *args], cwd=root, capture_output=True, timeout=120, check=False)
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").strip()
        raise WorkspaceError(f"git {' '.join(args)}: {err or r.returncode}")
    return r.stdout.decode("utf-8")


def find_root(cwd: Path) -> Path:
    """The repository's top folder, or ``cwd`` outside a repository."""
    try:
        r = git(cwd, "rev-parse", "--show-toplevel", check=False)
    except (OSError, subprocess.SubprocessError):
        return Path(os.path.realpath(cwd))
    if r.returncode == 0 and r.stdout.strip():
        return Path(os.path.realpath(r.stdout.strip()))
    return Path(os.path.realpath(cwd))


def is_repo(root: Path) -> bool:
    try:
        return git(root, "rev-parse", "--git-dir", check=False).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def _ignored(root: Path, entry: str, env: dict[str, str]) -> bool:
    """Does an ignore rule already keep this untracked path out of ``git add``?"""
    return git(root, "check-ignore", "-q", "--", entry, env=env, check=False).returncode == 0


def snapshot(root: Path, *, exclude: list[str] | None = None, base: str = "") -> str:
    """A tree object of the working tree as it is now (see the module doc),
    without Python caches. An ignored file counts when git tracks it: in ``HEAD``, or
    in the tree ``base``, for a later snapshot that is compared with that one (a task
    may have committed or switched to another branch since)."""
    with tempfile.TemporaryDirectory(prefix="llm-gate-index-") as td:
        env = {"GIT_INDEX_FILE": str(Path(td) / "index")}
        head = ["rev-parse", "--verify", "-q", "HEAD"]
        if base or git(root, *head, check=False).returncode == 0:
            git(root, "read-tree", base or "HEAD", env=env)
        # Git refuses a path it already ignores, even one named only to leave it
        # out (``.venv`` in .gitignore covers a linked folder; ``.venv/`` does not).
        left = [e for e in exclude or [] if not _ignored(root, e, env)]
        spec = ["--", ".", *CACHE_EXCLUDES, *[f":(exclude){e}" for e in left]]
        git(root, "add", "-A", *spec, env=env)
        return git(root, "write-tree", env=env).stdout.strip()


def tree_diff(root: Path, before: str, after: str) -> tuple[str, list[dict[str, str]]]:
    """The unified diff between two trees and the files it touches."""
    if before == after:
        return "", []
    diff = _git_exact(root, "diff", "--binary", "--no-color", "--no-ext-diff", before, after)
    status = git(root, "diff", "--name-status", "--no-renames", before, after).stdout
    kinds = {"A": "added", "M": "modified", "D": "deleted", "T": "modified"}
    files = []
    for line in status.splitlines():
        code, _, name = line.partition("\t")
        if name:
            files.append({"path": name, "change": kinds.get(code[:1], code)})
    return diff, files


def edits_diff(root: Path, originals: dict[str, str | None]) -> tuple[str, list[dict[str, str]]]:
    """Outside git: the diff of the files the agent's own tools changed."""
    out, files = [], []
    for key in sorted(originals):
        p = Path(key)
        try:
            name = p.relative_to(root).as_posix()
        except ValueError:
            name = key
        before = originals[key]
        after = content_of(p)
        if before == after:
            continue
        change = "added" if before is None else "deleted" if after is None else "modified"
        files.append({"path": name, "change": change})
        out.append(unified(before or "", after or "", name))
    return "".join(out), files


@dataclass
class Tracker:
    """Measures what a task changed in ``root``."""

    root: Path
    exclude: list[str] = field(default_factory=list)
    before: str = ""
    git: bool = False

    def start(self) -> None:
        self.git = is_repo(self.root)
        if self.git:
            self.before = snapshot(self.root, exclude=self.exclude)

    def result(self, originals: dict[str, str | None]) -> tuple[str, list[dict[str, str]]]:
        if self.git and self.before:
            now = snapshot(self.root, exclude=self.exclude, base=self.before)
            return tree_diff(self.root, self.before, now)
        return edits_diff(self.root, originals)


@dataclass
class Worktree:
    """A detached worktree of the project's current state (uncommitted
    changes included), under ``<state>/agent/worktrees/``."""

    project: Path
    path: Path
    base_tree: str
    linked: list[str]

    @property
    def targets(self) -> dict[str, Path]:
        """The linked folders: name → where the project's own one really is."""
        return {e: Path(os.path.realpath(self.project / e)) for e in self.linked}

    @classmethod
    def create(cls, project: Path, name: str, link: list[str] | None = None) -> Worktree:
        if not is_repo(project):
            raise WorkspaceError(f"{project} is not a git repository; --worktree needs one")
        # A linked folder of a project that is itself a worktree is a symlink,
        # which an ignore rule such as ``.venv/`` does not cover.
        tree = snapshot(project, exclude=[e for e in link or [] if (project / e).is_symlink()])
        args = ["commit-tree", "--no-gpg-sign", tree, "-m", "llm-gate code: snapshot"]
        if git(project, "rev-parse", "--verify", "-q", "HEAD", check=False).returncode == 0:
            args += ["-p", "HEAD"]
        commit = git(project, *args, env=_GIT_ID).stdout.strip()
        base = paths.state_root() / "agent" / "worktrees"
        base.mkdir(parents=True, exist_ok=True)
        path = base / name
        git(project, "worktree", "add", "--detach", str(path), commit)
        linked = []
        for entry in link or []:
            src = project / entry
            dst = path / entry
            if src.exists() and not dst.exists() and ".." not in Path(entry).parts:
                dst.parent.mkdir(parents=True, exist_ok=True)
                dst.symlink_to(src, target_is_directory=src.is_dir())
                linked.append(entry)
        return cls(project, Path(os.path.realpath(path)), tree, linked)

    def tree(self) -> str:
        """The state now, as a tree object."""
        return snapshot(self.path, exclude=self.linked, base=self.base_tree)

    def diff(self) -> tuple[str, list[dict[str, str]]]:
        return tree_diff(self.path, self.base_tree, self.tree())

    def remove(self) -> None:
        r = git(self.project, "worktree", "remove", "--force", str(self.path), check=False)
        if r.returncode != 0 and self.path.exists():
            shutil.rmtree(self.path, ignore_errors=True)
            git(self.project, "worktree", "prune", check=False)


__all__ = [
    "Tracker",
    "WorkspaceError",
    "Worktree",
    "edits_diff",
    "find_root",
    "git",
    "is_repo",
    "snapshot",
    "tree_diff",
]

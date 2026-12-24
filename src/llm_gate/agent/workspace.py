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

import hashlib
import os
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePath
from typing import Self

from llm_gate import paths
from llm_gate.agent.gitrun import TIMEOUT_S, run_git
from llm_gate.agent.tools import content_of, unified
from llm_gate.knowledge.secrets import is_forbidden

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


class Diff(str):
    """A diff to show. What it says of a secret-looking file is one line without its
    content; ``patch`` is the whole change, for llm-gate itself to apply."""

    patch: str

    def __new__(cls, shown: str, patch: str) -> Self:
        out = super().__new__(cls, shown)
        out.patch = patch
        return out


#: Working trees of a run → their git folder, as it was before the run. git is told
#: both, so that a ``.git`` written during the run does not lead it somewhere else.
_PINNED: dict[str, str] = {}


def pin(root: Path) -> None:
    r = git(root, "rev-parse", "--absolute-git-dir")
    _PINNED[os.path.realpath(root)] = r.stdout.rstrip("\n")


def unpin(root: Path) -> None:
    _PINNED.pop(os.path.realpath(root), None)


def _git(
    root: Path, args: Sequence[str], env: Mapping[str, str] | None = None, stdin: bytes = b""
) -> subprocess.CompletedProcess[bytes]:
    here = os.path.realpath(root)
    at = {"GIT_DIR": _PINNED[here], "GIT_WORK_TREE": here} if here in _PINNED else {}
    try:
        return run_git(root, args, env={**at, **(env or {})}, stdin=stdin)
    except subprocess.TimeoutExpired as exc:
        raise WorkspaceError(f"git {args[0]} did not end in {TIMEOUT_S:g} s") from exc


def git(
    root: Path,
    *args: str,
    env: Mapping[str, str] | None = None,
    check: bool = True,
    stdin: bytes = b"",
) -> subprocess.CompletedProcess[str]:
    """git as :mod:`.gitrun` runs it: no filter, hook or other program of the repository."""
    r = _git(root, args, env, stdin)
    out = r.stdout.decode("utf-8", "surrogateescape").replace("\r\n", "\n")
    err = r.stderr.decode("utf-8", "replace")
    if check and r.returncode != 0:
        raise WorkspaceError(f"git {' '.join(args)}: {err.strip() or r.returncode}")
    return subprocess.CompletedProcess(r.args, r.returncode, out, err)


def _git_exact(root: Path, *args: str) -> str:
    """Git's output with its line ends as they are: text mode would turn CRLF
    into LF, and a diff of a CRLF file would then no longer apply."""
    r = _git(root, args)
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").strip()
        raise WorkspaceError(f"git {' '.join(args)}: {err or r.returncode}")
    return r.stdout.decode("utf-8")


def find_root(cwd: Path) -> Path:
    """The repository's top folder, or ``cwd`` outside a repository."""
    try:
        r = git(cwd, "rev-parse", "--show-toplevel", check=False)
    except (OSError, subprocess.SubprocessError, WorkspaceError):
        return Path(os.path.realpath(cwd))
    if r.returncode == 0 and r.stdout.strip():
        return Path(os.path.realpath(r.stdout.strip()))
    return Path(os.path.realpath(cwd))


def is_repo(root: Path) -> bool:
    try:
        return git(root, "rev-parse", "--git-dir", check=False).returncode == 0
    except (OSError, subprocess.SubprocessError, WorkspaceError):
        return False


def _ignored(root: Path, entries: Sequence[str], env: Mapping[str, str]) -> set[str]:
    """Those of these untracked paths that an ignore rule already keeps out of ``git add``."""
    if not entries:
        return set()
    said = git(
        root, "check-ignore", "-z", "--stdin", env=env, check=False, stdin=_lines(entries)
    ).stdout
    return {n for n in said.split("\0") if n}


def _lines(names: Sequence[str]) -> bytes:
    return b"".join(os.fsencode(n) + b"\0" for n in names)


def snapshot(
    root: Path, *, exclude: Sequence[str] | None = None, base: str = "", hidden: Sequence[str] = ()
) -> str:
    """A tree object of the working tree as it is now (see the module doc),
    without Python caches. An ignored file counts when git tracks it: in ``HEAD``, or
    in the tree ``base``, for a later snapshot that is compared with that one (a task
    may have committed or switched to another branch since). ``hidden``: what the ignore
    rules left out of that one (:func:`ignored_files`), whatever they say now."""
    with tempfile.TemporaryDirectory(prefix="llm-gate-index-") as td:
        env = {"GIT_INDEX_FILE": str(Path(td) / "index")}
        head = ["rev-parse", "--verify", "-q", "HEAD"]
        if base or git(root, *head, check=False).returncode == 0:
            git(root, "read-tree", base or "HEAD", env=env)
        # Git refuses a path it already ignores, even one named only to leave it
        # out (``.venv`` in .gitignore covers a linked folder; ``.venv/`` does not).
        out = [*(exclude or []), *hidden]
        gone = _ignored(root, out, env)
        left = [e for e in out if e not in gone]
        spec = [".", *CACHE_EXCLUDES, *(f":(exclude,literal){e}" for e in left)]
        args = ["add", "-A", "--pathspec-from-file=-", "--pathspec-file-nul"]
        git(root, *args, env=env, stdin=_lines(spec))
        return git(root, "write-tree", env=env).stdout.strip()


def ignored_files(root: Path) -> list[str]:
    """What the ignore rules hide now, a whole folder as ``name/``."""
    args = ["ls-files", "-o", "-i", "--exclude-standard", "--directory", "-z"]
    return [n for n in git(root, *args).stdout.split("\0") if n]


def nested_repositories(root: Path, base: str, exclude: Sequence[str] = ()) -> list[str]:
    """Folders below ``root`` with a ``.git`` that the tree ``base`` does not know as a
    submodule: git does not say what is in them. Ignored ones do not count."""
    found: list[str] = []
    for here, folders, names in os.walk(root):
        at = Path(here)
        if at != root and any(n.casefold() == ".git" for n in (*folders, *names)):
            found.append(at.relative_to(root).as_posix())
        folders[:] = [f for f in folders if f.casefold() != ".git"]
    if not found:
        return []
    rows = git(root, "ls-tree", "-r", "-z", base).stdout.split("\0")
    known = {r.partition("\t")[2] for r in rows if r.startswith("160000 ")}
    # An index without them: git does not look below a folder that is a submodule there.
    with tempfile.TemporaryDirectory(prefix="llm-gate-index-") as td:
        env = {"GIT_INDEX_FILE": str(Path(td) / "index")}
        gone = _ignored(root, found, env)
    return [f for f in found if f not in known | gone and f not in exclude]


def _hides_content(name: str) -> bool:
    return is_forbidden(PurePath(name))


def tree_diff(root: Path, before: str, after: str) -> tuple[str, list[dict[str, str]]]:
    """The unified diff between two trees (a :class:`Diff` where it leaves out the content
    of secret-looking files) and the files it touches."""
    if before == after:
        return "", []
    diff = _git_exact(root, "diff", "--binary", "--no-color", before, after)
    status = git(root, "diff", "--name-status", "--no-renames", before, after).stdout
    kinds = {"A": "added", "M": "modified", "D": "deleted", "T": "modified"}
    files = []
    for line in status.splitlines():
        code, _, name = line.partition("\t")
        if name:
            files.append({"path": name, "change": kinds.get(code[:1], code)})
    # ":<mode> <mode> <sha> <sha> <status>" NUL path NUL, not quoted
    raw = git(root, "diff-tree", "-r", "-z", "--no-renames", before, after).stdout.split("\0")
    rows = list(zip(raw[::2], raw[1::2], strict=False))
    secret = [(m, n) for m, n in rows if _hides_content(n)]
    if not secret:
        return diff, files

    def about(sha: str) -> str:
        if not sha.strip("0"):
            return "nothing"
        size = git(root, "cat-file", "-s", sha, check=False).stdout.strip() or "?"
        return f"{size} bytes, {sha[:12]}"

    shown = ""
    if len(secret) < len(rows):
        spec = [f":(exclude,top,literal){n}" for _, n in secret]
        args = ["diff", "--binary", "--no-color", before, after, "--", ".", *spec]
        shown = _git_exact(root, *args)
    for meta, name in secret:
        _, _, old, new, code = meta.split()
        shown += (
            f"# {name!r} looks like a secret file and was {kinds.get(code[:1], code)} "
            f"({about(old)} -> {about(new)}); its content is left out here\n"
        )
    return Diff(shown, diff), files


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
        after = content_of(p, root)
        if before == after:
            continue
        change = "added" if before is None else "deleted" if after is None else "modified"
        files.append({"path": name, "change": change})
        out.append(unified(before or "", after or "", name))
    return "".join(out), files


def shared_state(project: Path) -> dict[str, str]:
    """What a worktree shares with the repository it was made from, and the current
    branch and index of ``project``. Not the remote-tracking branches: an editor
    fetches in the background."""
    refs = git(project, "for-each-ref", "--format=%(refname) %(objectname)").stdout
    out = dict(line.split(" ", 1) for line in refs.splitlines())
    out = {k: v for k, v in out.items() if not k.startswith(("refs/remotes/", "refs/prefetch/"))}
    branch = git(project, "symbolic-ref", "-q", "HEAD", check=False).stdout.strip()
    commit = git(project, "rev-parse", "--verify", "-q", "HEAD", check=False).stdout.strip()
    out["HEAD"] = f"{branch} {commit}"
    index = _git(project, ["ls-files", "--stage", "-z"]).stdout
    out["the index"] = hashlib.sha256(index).hexdigest()
    return out


@dataclass
class Tracker:
    """Measures what a task changed in ``root``."""

    root: Path
    exclude: list[str] = field(default_factory=list)
    before: str = ""
    git: bool = False
    hidden: list[str] = field(default_factory=list)  # by the ignore rules at the start

    def start(self) -> None:
        self.git = is_repo(self.root)
        if self.git:
            pin(self.root)
            self.hidden = ignored_files(self.root)
            self.before = snapshot(self.root, exclude=self.exclude)

    def result(self, originals: dict[str, str | None]) -> tuple[str, list[dict[str, str]]]:
        if self.git and self.before:
            try:
                now = snapshot(
                    self.root, exclude=self.exclude, base=self.before, hidden=self.hidden
                )
                return tree_diff(self.root, self.before, now)
            finally:
                unpin(self.root)
        return edits_diff(self.root, originals)


@dataclass
class Worktree:
    """A detached worktree of the project's current state (uncommitted
    changes included), under ``<state>/agent/worktrees/``."""

    project: Path
    path: Path
    base_tree: str
    linked: list[str]
    #: :func:`shared_state` of the project when the worktree was made.
    shared: dict[str, str] = field(default_factory=dict)
    broken: str = ""  # why the state of its files could not be read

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
        path = Path(os.path.realpath(path))
        pin(path)
        return cls(project, path, tree, linked, shared_state(project))

    def tree(self) -> str:
        """The state now, as a tree object. :class:`WorkspaceError` (and ``broken``) when
        git cannot tell all of it: the files are then still there."""
        try:
            if found := nested_repositories(self.path, self.base_tree, self.linked):
                raise WorkspaceError(
                    f"{', '.join(found[:3])}: a git repository of its own appeared there during "
                    "the run, so git does not say what changed in it"
                )
            return snapshot(self.path, exclude=self.linked, base=self.base_tree)
        except (WorkspaceError, OSError, subprocess.SubprocessError) as exc:
            self.broken = str(exc)
            raise WorkspaceError(f"the changes in {self.path} cannot be read: {exc}") from exc

    def diff(self) -> tuple[str, list[dict[str, str]]]:
        tree = self.tree()
        try:
            return tree_diff(self.path, self.base_tree, tree)
        except (WorkspaceError, OSError, ValueError, subprocess.SubprocessError) as exc:
            self.broken = str(exc)
            raise WorkspaceError(f"the changes in {self.path} cannot be shown: {exc}") from exc

    def moved(self, but: str = "") -> str:
        """Which branches, tags or stashes of the owner's repository, or its index, are not
        what they were when the worktree was made; ``""`` = all are. No run may change
        them. ``but``: the branch that llm-gate wrote itself."""
        try:
            now = shared_state(self.project)
        except (WorkspaceError, OSError, ValueError, subprocess.SubprocessError) as exc:
            return f"cannot tell whether the project's branches are as they were: {exc}"
        own = f"refs/heads/{but}" if but else ""
        names = [
            n for n in sorted({*now, *self.shared}) if n != own and now.get(n) != self.shared.get(n)
        ]
        if not names:
            return ""
        more = f" and {len(names) - 5} more" if len(names) > 5 else ""
        return (
            f"{', '.join(names[:5])}{more} of {self.project} changed during the run, which must "
            "not touch them. Nothing was put back: if it was not you, look at `git reflog`"
        )

    def remove(self) -> None:
        unpin(self.path)
        r = git(self.project, "worktree", "remove", "--force", str(self.path), check=False)
        if r.returncode != 0 and self.path.exists():
            shutil.rmtree(self.path, ignore_errors=True)
            git(self.project, "worktree", "prune", check=False)


__all__ = [
    "Diff",
    "Tracker",
    "WorkspaceError",
    "Worktree",
    "edits_diff",
    "find_root",
    "git",
    "ignored_files",
    "is_repo",
    "pin",
    "shared_state",
    "snapshot",
    "tree_diff",
]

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
import re
import shutil
import subprocess
import tempfile
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePath
from typing import Self

from llm_gate import paths
from llm_gate.agent import plainfile
from llm_gate.agent.childenv import ignore_in
from llm_gate.agent.gitrun import TIMEOUT_S, add_and_write_tree, run_git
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


#: How the line begins that stands for the change of a secret-looking file.
MASKED = "# left out: "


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


def _pinned(root: Path) -> dict[str, str]:
    here = os.path.realpath(root)
    return {"GIT_DIR": _PINNED[here], "GIT_WORK_TREE": here} if here in _PINNED else {}


def _git(
    root: Path, args: Sequence[str], env: Mapping[str, str] | None = None, stdin: bytes = b""
) -> subprocess.CompletedProcess[bytes]:
    try:
        return run_git(root, args, env={**_pinned(root), **(env or {})}, stdin=stdin)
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


def _diff_exact(root: Path, *args: str) -> str:
    """``git diff`` of two trees with its line ends as they are: text mode would turn CRLF
    into LF, and a diff of a CRLF file would then no longer apply. And whatever an attribute
    says of a file: ``-diff`` or ``binary`` would hide its lines from a reviewer and from every
    count. git has no option against that, but it reads ``.gitattributes`` in the working tree
    only, so it gets an empty one."""
    args = ("diff", "--binary", "--no-color", *args)
    own = _pinned(root).get("GIT_DIR")
    own = own or git(root, "rev-parse", "--absolute-git-dir").stdout.rstrip("\n")
    with tempfile.TemporaryDirectory(prefix="llm-gate-diff-") as td:
        env = {"GIT_DIR": own, "GIT_WORK_TREE": os.path.realpath(td)}
        try:
            r = run_git(Path(td), args, env=env, settings={"core.attributesFile": os.devnull})
        except subprocess.TimeoutExpired as exc:
            raise WorkspaceError(f"git diff did not end in {TIMEOUT_S:g} s") from exc
    if r.returncode != 0:
        err = r.stderr.decode("utf-8", "replace").strip()
        raise WorkspaceError(f"git {' '.join(args)}: {err or r.returncode}")
    return r.stdout.decode("utf-8")


def file_at(root: Path, rev: str, name: str) -> bytes | None:
    """The file ``name`` as the commit or tree ``rev`` has it, byte for byte; ``None`` when
    there is no such file in it (also: a folder or a submodule)."""
    r = run_git(root, ["cat-file", "blob", f"{rev}:{name}"])
    return r.stdout if r.returncode == 0 else None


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
        try:
            r = add_and_write_tree(root, _lines(spec), env={**_pinned(root), **env})
        except subprocess.TimeoutExpired as exc:
            raise WorkspaceError(f"git add, write-tree did not end in {TIMEOUT_S:g} s") from exc
        if r.returncode != 0:
            err = r.stderr.decode("utf-8", "replace").strip()
            raise WorkspaceError(f"{' '.join(r.args)}: {err or r.returncode}")
        return r.stdout.decode().strip()


def other_attributes(
    root: Path, base: str, names: Iterable[str], attributes: Sequence[str]
) -> dict[str, str]:
    """Those of ``names`` for which ``.gitattributes`` says something else of ``attributes`` now
    than in the tree ``base``, and what it says."""
    stdin = _lines(list(names))

    def said(index: str, *how: str) -> dict[str, dict[str, str]]:
        args = ("check-attr", *how, "-z", "--stdin", *attributes)
        cells = git(root, *args, env={"GIT_INDEX_FILE": index}, stdin=stdin).stdout.split("\0")
        out: dict[str, dict[str, str]] = {}
        for name, key, value in zip(cells[::3], cells[1::3], cells[2::3], strict=False):
            out.setdefault(name, {})[key] = value
        return out

    with tempfile.TemporaryDirectory(prefix="llm-gate-index-") as td:
        index = str(Path(td) / "index")
        git(root, "read-tree", base, env={"GIT_INDEX_FILE": index})
        before = said(index, "--cached")
        now = said(str(Path(td) / "none"))  # else a file that is gone would still count
    out = {}
    for name, row in now.items():
        if other := [f"{k}: {v}" for k, v in row.items() if before[name][k] != v]:
            out[name] = ", ".join(other)
    return out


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
    diff = _diff_exact(root, before, after)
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
        # Not its hash: with that, a short secret can be found by trying.
        return f"{git(root, 'cat-file', '-s', sha, check=False).stdout.strip() or '?'} bytes"

    shown = ""
    if len(secret) < len(rows):
        spec = [f":(exclude,top,literal){n}" for _, n in secret]
        shown = _diff_exact(root, before, after, "--", ".", *spec)
    for meta, name in secret:
        _, _, old, new, code = meta.split()
        shown += (
            f"{MASKED}{name!r} looks like a secret file and was {kinds.get(code[:1], code)} "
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


#: Namespaces that git itself uses. Others belong to tools (``refs/jj/``, checkpoints of an
#: editor), which write them at any time.
_OWN_REFS = tuple(
    f"refs/{x}"
    for x in ("heads/", "tags/", "stash", "notes/", "replace/", "bisect/", "rewritten/")
    + ("worktree/", "remotes/")
)


def shared_state(project: Path) -> dict[str, str]:
    """What a worktree shares with the repository it was made from, and the current
    branch and index of ``project``: refs, the list of stashes, the configuration, hooks
    and ``info/``. Not where the remote-tracking branches are: an editor fetches in the
    background."""
    form = "--format=%(refname) %(objectname) %(symref)"
    out = {}
    for line in git(project, "for-each-ref", form).stdout.splitlines():
        name, value, symref = line.split(" ", 2)
        if not name.startswith(("refs/remotes/", "refs/prefetch/")):
            out[name] = value
        elif symref:  # origin/HEAD
            out[name] = symref
    branch = git(project, "symbolic-ref", "-q", "HEAD", check=False).stdout.strip()
    commit = git(project, "rev-parse", "--verify", "-q", "HEAD", check=False).stdout.strip()
    out["HEAD"] = f"{branch} {commit}"
    index = _git(project, ["ls-files", "--stage", "-z"]).stdout
    out[_INDEX] = hashlib.sha256(index).hexdigest()
    own = Path(git(project, "rev-parse", "--absolute-git-dir").stdout.rstrip("\n"))
    shared = git(project, "rev-parse", "--path-format=absolute", "--git-common-dir")
    common = Path(shared.stdout.rstrip("\n"))
    files = [(own / "config.worktree", "config.worktree"), (common / "config", "config")]
    files.append((common / "logs/refs/stash", _STASHES))
    for folder in ("hooks", "info"):
        found = sorted(p for p in (common / folder).rglob("*") if p.is_file() or p.is_symlink())
        # `git update-server-info` and `git gc` write info/refs.
        files += [(p, p.relative_to(common).as_posix()) for p in found if p.name != "refs"]
    for p, name in files:
        if mark := _mark(p):
            out[name if name == _STASHES else f".git/{name}"] = mark
    return out


#: Is the working tree as the last commit? The repository's own settings
#: (``status.showUntrackedFiles=no``, ``diff.ignoreSubmodules``) hide nothing here.
STATUS = ("status", "--porcelain", "--untracked-files=all", "--ignore-submodules=none")

#: The attributes by which git keeps other content of a file than stands in it.
_KEPT_OTHERWISE = ("ident", "working-tree-encoding")
_ENCODING = re.compile(r"\bworking-tree-encoding\s*=")
_INDEX = "the index (what is staged)"
_STASHES = "the list of stashes"


def _mark(p: Path) -> str:
    """What tells whether a file, its mode or a link changed; ``""`` = there is none."""
    try:
        if p.is_symlink():
            return f"link {os.readlink(p)}"
        if not p.is_file():
            return ""
        with p.open("rb") as f:
            return f"{p.stat().st_mode:o} {hashlib.file_digest(f, 'sha256').hexdigest()}"
    except OSError as exc:
        return f"unreadable: {exc.errno}"


def _changed(old: str | None, new: str | None) -> str:
    return "is new" if old is None else "is gone" if new is None else "is another one"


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


def _hide_links(project: Path, tree: Path, linked: Sequence[str]) -> None:
    """Keep the linked folders out of what git says in the worktree ``tree``. A project
    ignores them as ``.venv/``, which does not match a link, and ``info/exclude`` is one file
    for the repository and all its worktrees. So git gets the owner's own global rules and
    the links as a file in the worktree's git folder, which goes away with it. Not where the
    repository names a ``core.excludesFile`` of its own: that one counts."""
    args = ["config", "--show-scope", "--path", "--get", "core.excludesFile"]
    scope, _, name = git(project, *args, check=False).stdout.rstrip("\n").partition("\t")
    if scope in ("local", "worktree"):
        return
    base = os.environ.get("XDG_CONFIG_HOME") or os.path.expanduser("~/.config")
    own = Path(name) if name else Path(base) / "git" / "ignore"
    rules = Path(_PINNED[str(tree)]) / "llm-gate-ignore"
    try:
        text = own.read_text(encoding="utf-8", errors="surrogateescape") if own.is_file() else ""
        lines = [re.sub(r"([\\*?\[\] ])", r"\\\1", f"/{e}") for e in linked]
        text = "\n".join([text, *lines, ""])
        rules.write_text(text, encoding="utf-8", errors="surrogateescape")
    except OSError:
        return  # they are then shown, but never part of a change
    ignore_in(tree, rules)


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
    notices: list[str] = field(default_factory=list)  # what moved() saw that is no fault
    unlinked: list[str] = field(default_factory=list)  # installed, not linked, and why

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
        if linked:
            _hide_links(project, path, linked)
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
            self.broken = self._encoding() or str(exc)
            what = f"the changes in {self.path} cannot be read: {self.broken}"
            raise WorkspaceError(what) from exc

    def _encoding(self) -> str:
        """What the run did when it told git to read files in an encoding that they do not
        have: git then takes none of them. ``""`` = it did not."""
        try:
            r = run_git(self.path, ["ls-files", "-coz", "--", ":(glob)**/.gitattributes"])
            for name in sorted({n for n in os.fsdecode(r.stdout).split("\0") if n}):
                now = plainfile.text(self.path, name)
                old = file_at(self.path, self.base_tree, name)
                if _ENCODING.search(now) and now.encode() != old:
                    return (
                        f"the run wrote `working-tree-encoding` into {name}, and there are files "
                        "that do not have that encoding"
                    )
        except (OSError, subprocess.SubprocessError):
            pass
        return ""

    def diff(self) -> tuple[str, list[dict[str, str]]]:
        tree = self.tree()
        try:
            return tree_diff(self.path, self.base_tree, tree)
        except (WorkspaceError, OSError, ValueError, subprocess.SubprocessError) as exc:
            self.broken = str(exc)
            raise WorkspaceError(f"the changes in {self.path} cannot be shown: {exc}") from exc

    def kept_otherwise(self) -> str:
        """The first changed file of which git keeps other content than stands in it, by a rule
        that the run wrote into ``.gitattributes``, and that rule: the checks then see one text,
        and a reviewer and the branch get another. ``""`` = none. Line ends do not count, and
        filters do not run here (:mod:`.gitrun`)."""
        tree = self.tree()
        rows = git(self.path, "diff-tree", "-r", "-z", "--no-renames", self.base_tree, tree)
        cells = rows.stdout.split("\0")
        # ":<mode> <mode> <sha> <sha> <status>": not a link, a submodule or what is gone
        changed = zip(cells[::2], cells[1::2], strict=False)
        names = [n for meta, n in changed if meta.split()[1].startswith("100")]
        if not names:
            return ""
        ruled = other_attributes(self.path, self.base_tree, names, _KEPT_OTHERWISE)
        for name, now in ruled.items():
            kept, there = file_at(self.path, tree, name) or b"", (self.path / name).read_bytes()
            if kept.replace(b"\r\n", b"\n") != there.replace(b"\r\n", b"\n"):
                return f"{name} ({now})"
        return ""

    def moved(self, but: str | Collection[str] = "") -> str:
        """What the worktree shares with the owner's repository, or its index, and is not
        what it was when the worktree was made; ``""`` = all is. No run may change it.
        ``but``: the branches that llm-gate wrote itself. New tags, which a fetch brings, and
        the refs of other tools go into ``notices``."""
        try:
            now = shared_state(self.project)
        except (WorkspaceError, OSError, ValueError, subprocess.SubprocessError) as exc:
            return f"cannot tell whether the project's branches are as they were: {exc}"
        own = {f"refs/heads/{b}" for b in ([but] if isinstance(but, str) else but)}
        names = [
            n
            for n in sorted({*now, *self.shared})
            if n not in own and now.get(n) != self.shared.get(n)
        ]
        harmless = [
            n
            for n in names
            if (n.startswith("refs/") and not n.startswith(_OWN_REFS))
            or (n not in self.shared and n.startswith(("refs/tags/", "refs/remotes/")))
        ]

        def listed(some: list[str]) -> str:
            said = [f"{n} {_changed(self.shared.get(n), now.get(n))}" for n in some[:5]]
            return ", ".join(said) + (f" and {len(some) - 5} more" if len(some) > 5 else "")

        self.notices = (
            [f"in {self.project} meanwhile (not a fault of the run): {listed(harmless)}"]
            if harmless
            else []
        )
        if not (names := [n for n in names if n not in harmless]):
            return ""
        return (
            f"{listed(names)}: this of {self.project} changed during the run, which must "
            "not touch it. The run's own work is in `diff`. Nothing was put back: if it was "
            "not you (or your editor), look at `git reflog` and at the files named"
        )

    def remove(self) -> None:
        unpin(self.path)
        ignore_in(self.path, None)
        r = git(self.project, "worktree", "remove", "--force", str(self.path), check=False)
        if r.returncode != 0 and self.path.exists():
            shutil.rmtree(self.path, ignore_errors=True)
            git(self.project, "worktree", "prune", check=False)
        for beside in ("cache", "box"):  # of :mod:`.contained`
            shutil.rmtree(self.path.with_name(f"{self.path.name}.{beside}"), ignore_errors=True)


__all__ = [
    "MASKED",
    "STATUS",
    "Diff",
    "Tracker",
    "WorkspaceError",
    "Worktree",
    "edits_diff",
    "file_at",
    "find_root",
    "git",
    "ignored_files",
    "is_repo",
    "other_attributes",
    "pin",
    "shared_state",
    "snapshot",
    "tree_diff",
]

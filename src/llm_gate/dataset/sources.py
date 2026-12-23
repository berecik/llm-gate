# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which projects and revisions may be trained on, and read-only git access.

A project is taken only when the manifest marks it ``train: yes``, it is the
canonical copy, no copy of it belongs to a class in ``deny_classes`` (a client's
copy of your code is the client's question, not yours), and the held-out lock
allows it. Every commit and file then passes
:meth:`~llm_gate.eval.lock.HeldOutLock.allows_training` on its own.
"""

from __future__ import annotations

import os
import re
import subprocess
from collections import Counter
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from typing import Any

from llm_gate.dataset.settings import DatasetConfig
from llm_gate.eval.lock import HeldOutLock, secret_files
from llm_gate.knowledge.manifest import local_host, map_path, parse_entry

#: From this share of commits on, a repository counts as the owner's throughout.
SOLE_AUTHOR_SHARE = 0.97
#: ``dup_kind`` values that mean "the same content", not "a relative of it".
IDENTICAL_COPY = frozenset({"exact-tree", "same-head", "same-name-size"})


def utc(ts: float) -> datetime:
    return datetime.fromtimestamp(ts, UTC)


@dataclass(frozen=True)
class Commit:
    sha: str
    parent: str  # "" = root commit
    time: int
    email: str
    message: str


@dataclass(frozen=True)
class Change:
    status: str  # A M D T R …
    path: str
    old: str  # blob id ("" = none)
    new: str
    mode: str


class Repo:
    """Read-only access to one git repository (work tree or bare)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._cat: subprocess.Popen[bytes] | None = None

    def _cmd(self, *args: str) -> list[str]:
        # Archives keep their first owner's uid; reading them is still safe:
        # no hook or alias runs, and optional locks are off.
        return [
            "git",
            "--no-optional-locks",
            "-c",
            "safe.directory=*",
            "-c",
            "core.quotepath=off",
            "-C",
            str(self.path),
            *args,
        ]

    def run(self, *args: str) -> str:
        out = subprocess.run(self._cmd(*args), check=True, capture_output=True)
        return out.stdout.decode("utf-8", "replace")

    def try_run(self, *args: str) -> str:
        try:
            return self.run(*args)
        except subprocess.CalledProcessError:
            return ""

    def blob(self, oid: str) -> bytes:
        """Content of an object (or ``rev:path``); empty when there is none."""
        if self._cat is None:
            self._cat = subprocess.Popen(
                self._cmd("cat-file", "--batch"), stdin=subprocess.PIPE, stdout=subprocess.PIPE
            )
        assert self._cat.stdin and self._cat.stdout
        self._cat.stdin.write(oid.encode() + b"\n")
        self._cat.stdin.flush()
        head = self._cat.stdout.readline().split()
        if len(head) < 3 or not head[-1].isdigit():
            return b""
        data = self._cat.stdout.read(int(head[-1]))
        self._cat.stdout.read(1)
        return data if head[-2] == b"blob" else b""

    def close(self) -> None:
        if self._cat is not None:
            if self._cat.stdin:
                self._cat.stdin.close()
            self._cat.wait(timeout=30)
            if self._cat.stdout:
                self._cat.stdout.close()
            self._cat = None

    def commits(self, *revs: str) -> list[Commit]:
        """Non-merge commits, newest first."""
        fmt = "%H%x1f%P%x1f%ct%x1f%ae%x1f%B%x1e"
        out: list[Commit] = []
        for rec in self.try_run(
            "log", "--no-merges", f"--format={fmt}", *(revs or ("HEAD",)), "--"
        ).split("\x1e"):
            parts = rec.strip("\n").split("\x1f", 4)
            if len(parts) == 5:
                sha, parents, ct, email, body = parts
                parent = parents.split()[0] if parents.strip() else ""
                out.append(Commit(sha, parent, int(ct), email.lower(), body.strip()))
        return out

    def changes(self, c: Commit) -> list[Change]:
        raw = self.run("diff-tree", "-r", "-M", "--raw", "--no-abbrev", "-z", c.parent, c.sha)
        parts = raw.split("\0")
        out: list[Change] = []
        i = 0
        while i < len(parts) and parts[i].startswith(":"):
            _, mode, old, new, status = parts[i][1:].split()
            moved = status[0] in "RC"
            path = parts[i + 2] if moved else parts[i + 1]
            i += 3 if moved else 2
            out.append(Change(status[0], path, old if set(old) != {"0"} else "", new, mode))
        return out

    def tree(self, rev: str) -> dict[str, tuple[str, int]]:
        """``path → (blob id, size)`` of regular files at ``rev``."""
        out: dict[str, tuple[str, int]] = {}
        for rec in self.run("ls-tree", "-r", "-l", "-z", rev).split("\0"):
            meta, _, path = rec.partition("\t")
            f = meta.split()
            if len(f) == 4 and f[1] == "blob" and f[0] != "120000":
                out[path] = (f[2], int(f[3]) if f[3].isdigit() else 0)
        return out

    def blame(self, rev: str, path: str) -> list[str]:
        """Author address of every line of ``path`` at ``rev``."""
        out: list[str] = []
        email = ""
        for ln in self.try_run("blame", "--line-porcelain", rev, "--", path).splitlines():
            if ln.startswith("author-mail "):
                email = ln[12:].strip("<> ").lower()
            elif ln.startswith("\t"):
                out.append(email)
        return out


@dataclass
class Project:
    id: str
    name: str
    root: Path
    row: Mapping[str, Any]
    is_git: bool
    owners: frozenset[str]
    blocked: frozenset[str]
    nested: tuple[str, ...] = ()  # sub-paths that are projects of their own

    def is_blocked(self, rel: str) -> bool:
        p = PurePosixPath(rel)
        if any(rel == b or PurePosixPath(b) in p.parents for b in self.blocked):
            return True
        return any(rel == n or rel.startswith(n + "/") for n in self.nested)

    @property
    def sole_author(self) -> bool:
        share = (self.row.get("git") or {}).get("owner_share")
        return self.row.get("class") == "own" and float(share or 0) >= SOLE_AUTHOR_SHARE


@dataclass
class Selection:
    projects: list[Project] = field(default_factory=list)
    skipped: Counter[str] = field(default_factory=Counter)


def project_name(row: Mapping[str, Any]) -> str:
    return PurePosixPath(str(row.get("rel") or row.get("path"))).name


def _copies(rows: Sequence[Mapping[str, Any]], row: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    group = row.get("dup_group")
    return [
        r
        for r in rows
        if r.get("id") != row.get("id")
        and (r.get("dup_of") == row.get("id") or (group and r.get("dup_group") == group))
    ]


def locate(
    rows: Sequence[Mapping[str, Any]], row: Mapping[str, Any], cfg: DatasetConfig, here: str
) -> Path | None:
    """Where a project can be read on this machine: its own path, a copy the
    manifest records as identical, or a mirror named in ``host_roots``. A
    directory that merely has the same relative path is never taken for a copy.
    """
    if str(row.get("host") or here) == here:
        paths = [Path(str(row.get("path"))).expanduser()]
    else:
        paths = [
            Path(str(c.get("path"))).expanduser()
            for c in _copies(rows, row)
            if c.get("host") == here and c.get("dup_kind") in IDENTICAL_COPY
        ]
        entry = parse_entry(dict(row))
        mapped = map_path(entry, cfg.host_roots, here) if entry else None
        if mapped is not None:
            paths.append(mapped)
    return next((p for p in paths if p.exists()), None)


def _vendored(row: Mapping[str, Any]) -> list[str]:
    out = []
    for v in row.get("excluded_vendored") or ():
        path = v[0] if isinstance(v, (list, tuple)) and v else v
        if isinstance(path, str):
            out.append(path)
    return out


def select(rows: Sequence[Mapping[str, Any]], lock: HeldOutLock, cfg: DatasetConfig) -> Selection:
    """The projects a dataset may read, and why each other one is not read."""
    here = local_host()
    sel = Selection()
    for row in rows:
        pid = str(row.get("id"))
        included = row.get("class") in cfg.include_classes
        if row.get("train") not in ("yes", True) and not included:
            sel.skipped[f"train: no ({row.get('class')})"] += 1
            continue
        if row.get("canonical") is False or row.get("dup_of"):
            sel.skipped["a copy of another project"] += 1
            continue
        if not lock.allows_training(pid, None):
            sel.skipped["held out by the lock"] += 1
            continue
        if any(c.get("class") in cfg.deny_classes for c in _copies(rows, row)):
            sel.skipped["a copy of it belongs to a denied class"] += 1
            continue
        if pid in cfg.skip_projects:
            sel.skipped["skipped by configuration"] += 1
            continue
        root = locate(rows, row, cfg, here)
        if root is None:
            sel.skipped["not readable on this machine"] += 1
            continue
        base = str(row.get("path")).rstrip("/") + "/"
        nested = tuple(
            sorted(
                str(r.get("path"))[len(base) :]
                for r in rows
                if r.get("host") == row.get("host") and str(r.get("path")).startswith(base)
            )
        )
        git = row.get("git") or {}
        owners = {str(e).lower() for e in git.get("owner_emails") or ()} | set(cfg.owner_emails)
        sel.projects.append(
            Project(
                pid,
                project_name(row),
                root,
                row,
                is_git=bool(git) and (root / ".git").exists(),
                owners=frozenset(owners),
                blocked=frozenset(secret_files(row)) | frozenset(_vendored(row)),
                nested=nested,
            )
        )
    sel.projects.sort(key=lambda p: p.id)
    return sel


def walk_plain(project: Project, lock: HeldOutLock) -> Iterator[tuple[str, Path, float]]:
    """Files of a project without git: ``(relative path, file, mtime)``, each
    last written before the cut-off."""
    if project.root.is_file():
        yield project.root.name, project.root, project.root.stat().st_mtime
        return
    for dirpath, dirs, files in os.walk(project.root):
        rel_dir = os.path.relpath(dirpath, project.root)
        prefix = "" if rel_dir == "." else rel_dir + "/"
        dirs[:] = sorted(
            d
            for d in dirs
            if d not in (".git", "node_modules", ".venv", "venv", "target")
            and not project.is_blocked(prefix + d)
        )
        for fn in sorted(files):
            p = Path(dirpath) / fn
            if p.is_symlink() or not p.is_file():
                continue
            mtime = p.stat().st_mtime
            if lock.allows_training(project.id, utc(mtime)):
                yield prefix + fn, p, mtime


_TRAILER = re.compile(
    r"^(?:Co-Authored-By|Signed-off-by|Reviewed-by|Claude-Session|Generated-by|Change-Id):.*$|"
    r"^.*Generated with \[.*$",
    re.IGNORECASE | re.MULTILINE,
)
_COAUTHOR = re.compile(
    r"^(?:Co-Authored-By|Claude-Session|Generated-by):(.*)$", re.IGNORECASE | re.MULTILINE
)


def clean_message(message: str) -> str:
    """A commit message without trailers."""
    return re.sub(r"\n{3,}", "\n\n", _TRAILER.sub("", message)).strip()


def ai_coauthored(message: str, names: Sequence[str]) -> bool:
    """Whether the trailers name an AI assistant as co-author."""
    found = " ".join(_COAUTHOR.findall(message)).lower()
    return any(n.lower() in found for n in names) or "generated with [" in message.lower()


__all__ = [
    "Change",
    "Commit",
    "Project",
    "Repo",
    "Selection",
    "ai_coauthored",
    "clean_message",
    "project_name",
    "select",
    "utc",
    "walk_plain",
]

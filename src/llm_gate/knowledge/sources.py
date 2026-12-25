# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the RAG indexes — ``rag.yaml`` ``sources``.

Each source is a set of roots walked for indexable files, with its own privacy
flag: a ``private`` source (personal notes, home/NAS documents, transcripts) is
answered from by local models only — its passages never reach a
cloud backend. Excludes are name patterns (any path component) or ``/``-patterns
(relative path); the hard secret excludes of :mod:`.secrets` apply on top and
cannot be switched off.
"""

from __future__ import annotations

import fnmatch
import logging
import os
import time
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from llm_gate.knowledge.chunker import kind_of
from llm_gate.knowledge.manifest import (
    ProjectRoot,
    load_manifest,
    rag_flag,
    select_projects,
)
from llm_gate.knowledge.secrets import is_forbidden, root_forbidden

log = logging.getLogger("llm_gate.knowledge")

DEFAULT_EXCLUDES = (
    ".git",
    ".hg",
    ".svn",
    "target",
    "node_modules",
    ".venv*",
    "venv*",
    "__pycache__",
    "site-packages",
    "dist-packages",
    "*.dist-info",
    "*.egg-info",
    ".pio",
    ".pio-core",
    "third_party",
    "third-party",
    "CMakeFiles",
    "cmake-build-*",
    "_deps",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
    ".tox",
    "dist",
    "build",
    ".gradle",
    ".idea",
    ".next",
    ".dart_tool",
    "Pods",
    "DerivedData",
    "models",
    "vm-images",
    "*.min.js",
    "*.map",
    "*.lock",
    "package-lock.json",
    "pnpm-lock.yaml",
    "Cargo.lock",
)


@dataclass(frozen=True)
class Source:
    name: str
    roots: tuple[Path, ...]
    private: bool = False
    refresh: str = "nightly"  # hourly | nightly
    include: tuple[str, ...] = ()  # name globs; empty = every indexable kind
    exclude: tuple[str, ...] = DEFAULT_EXCLUDES
    max_bytes: int = 512 * 1024
    max_age_days: int = 0  # 0 = keep forever (e.g. transcripts: 30)
    collect: str = ""  # "system" → run the state collector first
    enabled: bool = True
    fmt: str = ""  # "transcripts" → <day>/transcripts.jsonl
    attrs: dict[str, Any] = field(default_factory=dict)
    # Code-aware indexing.
    code: bool = False  # cut code files on definitions
    project_from: str = ""  # children | root | manifest | "" (none)
    git_history: bool = False  # the owner's commits as `commit` chunks
    git_authors: tuple[str, ...] = ()  # owner identities ("" = git config)
    projects: dict[str, ProjectRoot] = field(default_factory=dict)  # root → manifest project

    def project_of(self, root: Path, rel: str) -> str:
        """Project id of a file (``rel`` relative to ``root``)."""
        if self.project_from == "manifest":
            pr = self.projects.get(str(root))
            return pr.id if pr else root.name
        if self.project_from == "children":
            first = rel.split("/", 1)[0]
            return first if "/" in rel else root.name
        if self.project_from == "root":
            return str(self.attrs.get("project") or root.name)
        return ""

    def project_relpath(self, root: Path, rel: str) -> str:
        if self.project_from == "children" and "/" in rel:
            return rel.split("/", 1)[1]
        return rel


def projects_containing(sources: Iterable[Source], path: str | Path) -> list[str]:
    """The projects that the folder ``path`` is, or lies in, by the sources' own
    folders: those whose top folder is the longest (two sources may give one folder
    two names). Links are followed on both sides."""
    at = Path(os.path.realpath(path))
    deepest, names = 0, list[str]()
    for src in sources:
        if not src.enabled or not src.project_from:
            continue
        for root in src.roots:
            top = Path(os.path.realpath(root))
            if top != at and top not in at.parents:
                continue
            if src.project_from == "children":
                if top == at:
                    continue  # the folder of all the projects is none of them
                top /= at.relative_to(top).parts[0]
                name = top.name
            else:
                name = src.project_of(root, "")
            depth = len(top.parts)
            if depth > deepest:
                deepest, names = depth, []
            if depth == deepest and name and name not in names:
                names.append(name)
    return names


def folders_of(sources: Iterable[Source], project: str) -> list[Path]:
    """The folders on this machine that the sources know as ``project``."""
    out: list[Path] = []
    for src in sources:
        if not src.enabled or not src.project_from:
            continue
        for root in src.roots:
            if src.project_from != "children":
                found = root if src.project_of(root, "") == project else None
            else:
                found = root / project if "/" not in project and project not in ("", "..") else None
            if found is not None and found.is_dir() and found not in out:
                out.append(found)
    return out


@dataclass
class SizeSkips:
    """Files of a source left out for size during one walk (reported once per
    walk, so a size limit never drops a whole source without a word)."""

    count: int = 0
    largest: int = 0
    largest_path: str = ""

    def add(self, path: Path, size: int) -> None:
        self.count += 1
        if size > self.largest:
            self.largest, self.largest_path = size, str(path)

    def warn(self, source: str, limit_kb: int) -> None:
        """One warning per walk (never one per file)."""
        if self.count:
            log.warning(
                "%s: %d file(s) over the size limit (%d KB) skipped; largest %s "
                "(%.1f MB) — raise sources.%s.max_kb to index them",
                source,
                self.count,
                limit_kb,
                self.largest_path,
                self.largest / 1e6,
                source,
            )


def _tuple(v: Any) -> tuple[str, ...]:
    if not v:
        return ()
    return tuple(str(x) for x in (v if isinstance(v, list) else [v]))


def load_sources(cfg: Any) -> list[Source]:
    """``rag.yaml`` → sources (``~`` and ``$VARS`` expanded; forbidden roots dropped)."""
    raw = (cfg.get("sources", {}) if hasattr(cfg, "get") else {}) or {}
    out: list[Source] = []
    for name, d in raw.items():
        if not isinstance(d, dict):
            continue
        roots = tuple(
            Path(os.path.expandvars(os.path.expanduser(str(p)))) for p in _tuple(d.get("paths"))
        )
        projects: dict[str, ProjectRoot] = {}
        if d.get("manifest"):
            mpath = Path(os.path.expandvars(os.path.expanduser(str(d["manifest"]))))
            sel = select_projects(
                load_manifest(mpath),
                want=rag_flag(d.get("select", "yes")),
                host_roots=d.get("host_roots") or {},
            )
            roots = tuple(p for p, _pr in sel.roots)
            projects = {str(p): pr for p, pr in sel.roots}
            if sel.skipped_unmapped:
                log.info(
                    "%s: %d manifest project(s) on another host without a local "
                    "copy (host_roots) skipped",
                    name,
                    sel.skipped_unmapped,
                )
        roots = tuple(r for r in roots if not root_forbidden(r))
        out.append(
            Source(
                name=str(name),
                roots=roots,
                private=bool(d.get("private", False)),
                refresh=str(d.get("refresh", "nightly")),
                include=_tuple(d.get("include")),
                exclude=DEFAULT_EXCLUDES + _tuple(d.get("exclude")),
                max_bytes=int(d.get("max_kb", 512)) * 1024,
                max_age_days=int(d.get("max_age_days", 0)),
                collect=str(d.get("collect", "") or ""),
                enabled=bool(d.get("enabled", True)),
                fmt=str(d.get("format", "") or ""),
                attrs=dict(d),
                code=bool(d.get("code", False)),
                project_from=str(
                    d.get("project_from", "manifest" if d.get("manifest") else "") or ""
                ),
                git_history=bool(d.get("git_history", False)),
                git_authors=_tuple(d.get("git_authors")),
                projects=projects,
            )
        )
    return out


# A directory holding one of these is an environment or a build cache whatever it is
# called (`.venv-tts`, `env311`, a custom cargo target): third-party code, not ours.
TOOL_DIR_MARKERS = ("pyvenv.cfg", "CACHEDIR.TAG")


def _tool_dir(d: Path) -> bool:
    return any((d / m).is_file() for m in TOOL_DIR_MARKERS)


def _excluded(rel_parts: tuple[str, ...], rel: str, patterns: tuple[str, ...]) -> bool:
    for pat in patterns:
        if "/" in pat:
            if fnmatch.fnmatch(rel, pat):
                return True
        elif any(fnmatch.fnmatch(part, pat) for part in rel_parts):
            return True
    return False


def iter_files(
    src: Source, *, now: float | None = None, skipped: SizeSkips | None = None
) -> Iterator[tuple[Path, Path]]:
    """Yield ``(root, file)`` for every indexable file of ``src``. Files over the
    size limit are counted in ``skipped`` (the caller warns once per walk)."""
    cutoff = ((now or time.time()) - src.max_age_days * 86400) if src.max_age_days else 0.0
    for root in src.roots:
        if not root.is_dir():
            continue
        pr = src.projects.get(str(root))
        never = pr.excludes if pr else frozenset()
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            d = Path(dirpath)
            rel_dir = d.relative_to(root)
            keep = []
            for dn in dirnames:
                rel = rel_dir / dn
                if is_forbidden(rel / "x") or _excluded(rel.parts, rel.as_posix(), src.exclude):
                    continue
                if _tool_dir(d / dn):
                    continue
                keep.append(dn)
            dirnames[:] = sorted(keep)
            for fn in sorted(filenames):
                rel = rel_dir / fn
                if is_forbidden(rel) or _excluded(rel.parts, rel.as_posix(), src.exclude):
                    continue
                if never and rel.as_posix() in never:
                    continue
                if src.include and not any(
                    fnmatch.fnmatch(fn.lower(), p.lower()) for p in src.include
                ):
                    continue
                path = d / fn
                if not kind_of(path):
                    continue
                try:
                    st = path.stat()
                except OSError:
                    continue
                if not path.is_file() or path.is_symlink():
                    continue
                limit = src.max_bytes * (8 if kind_of(path) != "text" else 1)
                if st.st_size == 0:
                    continue
                if st.st_size > limit:
                    if skipped is not None:
                        skipped.add(path, st.st_size)
                    continue
                if cutoff and st.st_mtime < cutoff:
                    continue
                yield root, path


__all__ = [
    "DEFAULT_EXCLUDES",
    "SizeSkips",
    "Source",
    "iter_files",
    "load_sources",
    "projects_containing",
]

# SPDX-License-Identifier: AGPL-3.0-or-later
"""Archive sources from a project manifest.

A manifest (JSON lines, e.g. ``<state>/corpus/manifest.jsonl``, written by your
own inventory of your machines) has one line per project found: where it is (``host``, ``path``), what it is (``origin``:
own, own-fork, client, learning, upstream, data, unknown), whether it is the
canonical copy, its secret findings and the proposed use flags
(``rag: yes | private | no``). A ``rag.yaml`` source with ``manifest:`` takes
its roots and privacy from that file instead of hand-listed paths:

* ``select: yes`` → projects with ``rag: yes`` (shareable source);
  ``select: private`` → ``rag: private`` (a ``private: true`` source).
* Only canonical copies; a duplicate (``canonical: false``, ``duplicate_of`` or
  ``canonical_id`` naming another id) is skipped.
* Files with a secret finding are never read (on top of the hard excludes).
* ``own-fork``: only the files the owner changed are indexed (the indexer asks
  git, see ``gitmeta.owner_touched_files``).
* A project on another host is indexed from a local mirror: ``host_roots``
  maps a remote prefix to a local one (a laptop's archive → a read-only copy
  on the indexing machine). Unmapped remote projects are skipped and counted.

The parser is tolerant of field names (``use.rag`` or ``rag``; ``secrets`` or
``secret_findings``; ``class`` or ``origin``). See docs/KNOWLEDGE.md.
"""

from __future__ import annotations

import json
import logging
import os
import socket
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from llm_gate import env

log = logging.getLogger("llm_gate.knowledge")

RAG_VALUES = ("yes", "private", "no")


@dataclass(frozen=True)
class ProjectRoot:
    """One manifest project as an index root."""

    id: str
    origin: str = "unknown"
    excludes: frozenset[str] = frozenset()  # relpaths never read (secret findings)
    size_bytes: int = 0
    host: str = ""
    remote_path: str = ""


@dataclass(frozen=True)
class ManifestEntry:
    id: str
    host: str
    path: str
    origin: str
    rag: str
    canonical: bool
    secret_files: tuple[str, ...]
    size_bytes: int


def _first(d: dict[str, Any], *keys: str) -> Any:
    for k in keys:
        cur: Any = d
        for part in k.split("."):
            cur = cur.get(part) if isinstance(cur, dict) else None
        if cur not in (None, ""):
            return cur
    return None


def rag_flag(v: Any) -> str:
    if v is True:
        return "yes"
    if v is False or v is None:
        return "no"
    s = str(v).strip().lower()
    return s if s in RAG_VALUES else "no"


def parse_entry(d: dict[str, Any]) -> ManifestEntry | None:
    pid = _first(d, "id")
    path = _first(d, "path")
    if not pid or not path:
        return None
    pid = str(pid)
    dup = _first(d, "duplicate_of", "canonical_id")
    canon_flag = d.get("canonical")
    canonical = not (
        (isinstance(canon_flag, bool) and not canon_flag) or (dup is not None and str(dup) != pid)
    )
    secrets_raw = _first(d, "secrets", "secret_findings", "secrets.findings") or []
    files: list[str] = []
    if isinstance(secrets_raw, list):
        for s in secrets_raw:
            f = s.get("file") if isinstance(s, dict) else s
            if isinstance(f, str) and f:
                files.append(f)
    size = _first(d, "size_bytes", "bytes", "size")
    return ManifestEntry(
        id=pid,
        host=str(_first(d, "host") or ""),
        path=str(path),
        origin=str(_first(d, "origin", "class", "origin_class") or "unknown"),
        rag=rag_flag(_first(d, "use.rag", "rag", "flags.rag")),
        canonical=canonical,
        secret_files=tuple(dict.fromkeys(files)),
        size_bytes=int(size) if isinstance(size, (int, float)) else 0,
    )


def load_manifest(path: Path) -> list[ManifestEntry]:
    """Every parseable line (bad lines are logged and skipped). Missing file → []."""
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError:
        return []
    out: list[ManifestEntry] = []
    bad = 0
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            d = json.loads(line)
        except ValueError:
            bad += 1
            continue
        e = parse_entry(d) if isinstance(d, dict) else None
        if e is None:
            bad += 1
            continue
        out.append(e)
    if bad:
        log.warning("manifest %s: %d unreadable line(s) skipped", path, bad)
    return out


def local_host() -> str:
    return env.get("HOST") or socket.gethostname().split(".")[0]


def map_path(
    entry: ManifestEntry, host_roots: dict[str, list[dict[str, str]]], here: str
) -> Path | None:
    """The project's path as readable on this host (``None`` = not reachable)."""
    if not entry.host or entry.host == here:
        return Path(os.path.expanduser(entry.path))
    for rule in host_roots.get(entry.host, []) or []:
        src = str(rule.get("from", "")).rstrip("/")
        dst = str(rule.get("to", ""))
        if src and dst and (entry.path == src or entry.path.startswith(src + "/")):
            rest = entry.path[len(src) :].lstrip("/")
            return Path(os.path.expanduser(os.path.expandvars(dst))) / rest
    return None


@dataclass
class Selection:
    roots: list[tuple[Path, ProjectRoot]]
    skipped_duplicates: int = 0
    skipped_unmapped: int = 0
    skipped_flag: int = 0


def select_projects(
    entries: list[ManifestEntry],
    *,
    want: str,
    host_roots: dict[str, list[dict[str, str]]] | None = None,
    here: str | None = None,
) -> Selection:
    """Canonical projects whose ``rag`` flag equals ``want`` (``yes``/``private``)."""
    here = here or local_host()
    sel = Selection([])
    seen: set[str] = set()
    for e in entries:
        if e.rag != want:
            sel.skipped_flag += 1
            continue
        if not e.canonical or e.id in seen:
            sel.skipped_duplicates += 1
            continue
        local = map_path(e, host_roots or {}, here)
        if local is None:
            sel.skipped_unmapped += 1
            continue
        seen.add(e.id)
        excludes = frozenset(PurePosixPath(f).as_posix().removeprefix("./") for f in e.secret_files)
        sel.roots.append(
            (local, ProjectRoot(e.id, e.origin, excludes, e.size_bytes, e.host, e.path))
        )
    return sel


def pull_plan(
    entries: list[ManifestEntry], *, host: str, want: tuple[str, ...] = ("yes", "private")
) -> list[tuple[ManifestEntry, int]]:
    """What a read-only pull from ``host`` would copy: canonical rag-allowed
    projects there, biggest first, with the manifest's size (bytes)."""
    rows = [(e, e.size_bytes) for e in entries if e.host == host and e.canonical and e.rag in want]
    return sorted(rows, key=lambda r: -r[1])


__all__ = [
    "ManifestEntry",
    "ProjectRoot",
    "Selection",
    "load_manifest",
    "local_host",
    "map_path",
    "parse_entry",
    "pull_plan",
    "rag_flag",
    "select_projects",
]

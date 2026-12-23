# SPDX-License-Identifier: AGPL-3.0-or-later
"""The held-out lock — what no model may be trained on, so it can be tested on.

A lock file (``<eval dir>/heldout.lock.json``) names

* ``held_out_repos`` — whole repos (manifest ids) never used for training, in
  any form: files, commits, questions about them;
* ``cutoff`` — for every other repo, everything committed **after** this moment
  is held out (commit time, UTC). Training may use a repo's state as of its last
  commit at or before the cut-off, and the commits up to it.

Only the owner's own projects with high or medium confidence in the project
manifest are eligible as eval material; client and employer code is never used.
The lock records the manifest's hash so a changed inventory is noticed.

The lock is append-only in spirit: re-locking with a later cut-off moves tasks
into the training side, which invalidates comparisons with earlier runs. Every
result file carries the lock's ``lock_id`` for that reason.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

LOCK_VERSION = 1
ELIGIBLE_CLASSES = frozenset({"own"})
ELIGIBLE_CONFIDENCE = frozenset({"high", "medium"})


def load_manifest(path: Path) -> list[dict[str, Any]]:
    """The project manifest, one JSON object per line."""
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def eligible(row: Mapping[str, Any]) -> bool:
    """The owner's own project, high/medium confidence, canonical copy only."""
    return (
        row.get("class") in ELIGIBLE_CLASSES
        and row.get("confidence") in ELIGIBLE_CONFIDENCE
        and row.get("canonical") is not False
        and not row.get("dup_of")
    )


def secret_files(row: Mapping[str, Any]) -> list[str]:
    """Repo-relative files the manifest's secret scan flagged — never put in a prompt."""
    out: set[str] = set()
    for f in row.get("secret_findings") or []:
        if isinstance(f, Mapping) and isinstance(f.get("file"), str):
            out.add(str(f["file"]))
    for f in row.get("sensitive_files") or []:
        if isinstance(f, str):
            out.add(f)
        elif isinstance(f, (list, tuple)) and f and isinstance(f[0], str):
            out.add(f[0])  # [path, size]
        elif isinstance(f, Mapping) and isinstance(f.get("file"), str):
            out.add(str(f["file"]))
    return sorted(out)


def _parse_time(value: str) -> datetime:
    t = datetime.fromisoformat(value)
    return t if t.tzinfo else t.replace(tzinfo=UTC)


@dataclass(frozen=True)
class HeldOutRepo:
    id: str
    path: str
    host: str
    reason: str
    copies: tuple[str, ...] = ()  # other manifest records of the same project


@dataclass(frozen=True)
class HeldOutLock:
    cutoff: str  # ISO-8601 with offset
    held_out_repos: tuple[HeldOutRepo, ...]
    created: str
    manifest_sha256: str
    note: str = ""
    version: int = LOCK_VERSION
    eligible_rule: str = (
        "class own, confidence high|medium, canonical copy; client/employer/learning/upstream never"
    )
    extra: Mapping[str, Any] = field(default_factory=dict)

    @property
    def lock_id(self) -> str:
        """Short stable id of the lock's content (cut-off + held-out set)."""
        key = json.dumps(
            {"cutoff": self.cutoff, "repos": sorted(r.id for r in self.held_out_repos)},
            sort_keys=True,
        )
        return hashlib.sha256(key.encode()).hexdigest()[:12]

    @property
    def cutoff_time(self) -> datetime:
        return _parse_time(self.cutoff)

    def repo_held_out(self, repo_id: str) -> bool:
        """The repo, or any recorded copy of it (other place, older clone), is held out."""
        return any(r.id == repo_id or repo_id in r.copies for r in self.held_out_repos)

    def allows_training(self, repo_id: str, commit_time: datetime | None) -> bool:
        """May material of ``repo_id`` committed at ``commit_time`` be trained on?

        ``commit_time`` None means "no commit date known" (a plain directory, an
        uncommitted file): allowed only for repos that are not held out and only
        if the caller has checked the file's mtime against the cut-off itself.
        A training-data builder must call this for every commit/file it takes.
        """
        if self.repo_held_out(repo_id):
            return False
        if commit_time is None:
            return True
        t = commit_time if commit_time.tzinfo else commit_time.replace(tzinfo=UTC)
        return t <= self.cutoff_time

    def is_eval_material(self, repo_id: str, commit_time: datetime | None) -> bool:
        """The converse: may this be used as a test task?"""
        if self.repo_held_out(repo_id):
            return True
        return commit_time is not None and not self.allows_training(repo_id, commit_time)

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["held_out_repos"] = [asdict(r) for r in self.held_out_repos]
        d["lock_id"] = self.lock_id
        d["extra"] = dict(self.extra)
        return d


def build_lock(
    manifest: Sequence[Mapping[str, Any]],
    manifest_bytes: bytes,
    *,
    cutoff: str,
    held_out: Mapping[str, str],
    note: str = "",
    now: datetime | None = None,
) -> HeldOutLock:
    """A lock over ``held_out`` (manifest id → reason) and ``cutoff``.

    Refuses ids that are missing from the manifest or not eligible: a client
    repo can never become eval material by being named here.
    """
    _parse_time(cutoff)  # validate
    by_id = {str(r.get("id")): r for r in manifest}
    repos: list[HeldOutRepo] = []
    for rid, reason in sorted(held_out.items()):
        row = by_id.get(rid)
        if row is None:
            raise ValueError(f"held-out repo {rid!r} is not in the manifest")
        if not eligible(row):
            raise ValueError(
                f"held-out repo {rid!r} is not the owner's own "
                f"high/medium-confidence canonical project"
            )
        group = row.get("dup_group")
        copies = sorted(
            str(r.get("id"))
            for r in manifest
            if str(r.get("id")) != rid
            and (r.get("dup_of") == rid or (group and r.get("dup_group") == group))
        )
        repos.append(
            HeldOutRepo(
                rid, str(row.get("path", "")), str(row.get("host", "")), reason, tuple(copies)
            )
        )
    return HeldOutLock(
        cutoff=cutoff,
        held_out_repos=tuple(repos),
        created=(now or datetime.now(UTC)).isoformat(timespec="seconds"),
        manifest_sha256=hashlib.sha256(manifest_bytes).hexdigest(),
        note=note,
    )


def lock_from_json(d: Mapping[str, Any]) -> HeldOutLock:
    if int(d.get("version", 0)) != LOCK_VERSION:
        raise ValueError(f"unsupported lock version {d.get('version')!r}")
    repos = tuple(
        HeldOutRepo(
            str(r["id"]),
            str(r.get("path", "")),
            str(r.get("host", "")),
            str(r.get("reason", "")),
            tuple(str(c) for c in r.get("copies", ())),
        )
        for r in d.get("held_out_repos", [])
    )
    lock = HeldOutLock(
        cutoff=str(d["cutoff"]),
        held_out_repos=repos,
        created=str(d.get("created", "")),
        manifest_sha256=str(d.get("manifest_sha256", "")),
        note=str(d.get("note", "")),
        extra=dict(d.get("extra") or {}),
    )
    if d.get("lock_id") and d["lock_id"] != lock.lock_id:
        raise ValueError("lock_id does not match the lock's content (edited by hand?)")
    return lock


def load_lock(path: Path) -> HeldOutLock:
    return lock_from_json(json.loads(path.read_text(encoding="utf-8")))


def write_lock(path: Path, lock: HeldOutLock, *, overwrite: bool = False) -> None:
    """Write the lock; an existing different lock is never replaced silently."""
    if path.exists() and not overwrite:
        old = load_lock(path)
        if old.lock_id != lock.lock_id:
            raise FileExistsError(
                f"{path} holds lock {old.lock_id}; pass overwrite to "
                f"replace it (invalidates comparisons with old runs)"
            )
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(lock.to_json(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    tmp.replace(path)


def eligible_ids(manifest: Iterable[Mapping[str, Any]]) -> list[str]:
    return [str(r["id"]) for r in manifest if eligible(r)]

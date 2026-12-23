# SPDX-License-Identifier: AGPL-3.0-or-later
"""The proof that no held-out material is in a dataset.

The selection already asks the lock about every commit and file. This module
does not trust it: it reads the held-out repositories and everything committed
after the cut-off, and looks for that material in the finished examples:

* **commit hashes** — full, or any abbreviation of seven or more digits;
* **content** — any run of ``WINDOW`` consecutive non-trivial lines that a
  held-out file has, wherever it turns up (a copy in another project counts).

For a repository that is only held out from the cut-off on, lines it already had
before are not held out.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from llm_gate.dataset import clean
from llm_gate.dataset.example import Example, message_texts
from llm_gate.dataset.sources import Project, Repo, utc
from llm_gate.eval.lock import HeldOutLock

WINDOW = 6
_NUMBERED = re.compile(r"^ *\d+  ")
_HEX = re.compile(r"(?<![0-9a-fA-F])[0-9a-f]{7,40}(?![0-9a-fA-F])")


def significant_lines(text: str) -> list[str]:
    """Lines with content, without indentation or the viewer's line numbers."""
    out = []
    for ln in text.splitlines():
        s = " ".join(_NUMBERED.sub("", ln).split())
        if sum(ch.isalnum() for ch in s) >= 4:
            out.append(s)
    return out


def windows(text: str) -> set[int]:
    lines = significant_lines(text)
    return {
        int.from_bytes(
            hashlib.blake2b("\n".join(lines[i : i + WINDOW]).encode(), digest_size=8).digest()
        )
        for i in range(len(lines) - WINDOW + 1)
    }


@dataclass
class HeldOutIndex:
    commits: set[str] = field(default_factory=set)
    content: set[int] = field(default_factory=set)
    files: int = 0
    repos: list[str] = field(default_factory=list)
    _short: set[str] = field(default_factory=set)

    def add_commits(self, shas: Iterable[str]) -> None:
        for s in shas:
            self.commits.add(s)
            self._short.add(s[:7])

    def hits(self, texts: Iterable[str]) -> list[str]:
        """``commit`` and / or ``content`` when held-out material is in ``texts``."""
        found = set()
        for t in texts:
            for m in _HEX.finditer(t):
                h = m.group(0)
                if h[:7] in self._short and any(c.startswith(h) for c in self.commits):
                    found.add("commit")
            if not self.content.isdisjoint(windows(t)):
                found.add("content")
        return sorted(found)

    def example_hits(self, ex: Example) -> list[str]:
        texts = [t for m in ex.messages for t in message_texts(m)]
        origin = [str(ex.origin.get(k, "")) for k in ("commit", "rev")]
        return self.hits([*texts, *origin])


def _blob_windows(repo: Repo, oids: Iterable[str]) -> set[int]:
    out: set[int] = set()
    for oid in oids:
        text = repo.blob(oid).decode("utf-8", "replace").replace("\r\n", "\n")
        if "\0" not in text and len(text) < 2_000_000:
            out |= windows(clean.scrub(text))
    return out


def _blobs(repo: Repo, *revs: str) -> set[str]:
    """Blob ids of source files reachable from ``revs``."""
    out = set()
    for ln in repo.try_run("rev-list", "--objects", *revs).splitlines():
        oid, _, path = ln.partition(" ")
        if path and clean.language(path):
            out.add(oid)
    return out


def build_index(
    lock: HeldOutLock, projects: Sequence[Project], sources: Mapping[str, str]
) -> HeldOutIndex:
    """Everything the lock holds out. Every held-out repository must be readable
    (``heldout_sources``: manifest id → a clone); an exclusion that cannot be
    checked is a failure, not a pass."""
    idx = HeldOutIndex()
    for r in lock.held_out_repos:
        path = Path(sources.get(r.id) or r.path).expanduser()
        repo = Repo(path)
        commits = [ln for ln in repo.try_run("rev-list", "--all").split() if ln]
        if not commits:
            raise FileNotFoundError(
                f"held-out repository {r.id} is not readable; name a clone of it in "
                f"dataset.heldout_sources"
            )
        blobs = _blobs(repo, "--all")
        idx.add_commits(commits)
        idx.content |= _blob_windows(repo, sorted(blobs))
        idx.files += len(blobs)
        idx.repos.append(r.id)
        repo.close()
    for p in projects:
        if not p.is_git:
            continue
        repo = Repo(p.root)
        late: list[str] = []
        early: list[str] = []
        for ln in repo.try_run("log", "--all", "--format=%H %ct").splitlines():
            sha, ct = ln.split()
            (early if lock.allows_training(p.id, utc(int(ct))) else late).append(sha)
        if late:
            idx.add_commits(late)
            before = _blobs(repo, *early) if early else set()
            new = _blobs(repo, "--all") - before
            idx.content |= _blob_windows(repo, sorted(new)) - _blob_windows(repo, sorted(before))
            idx.files += len(new)
        repo.close()
    return idx


__all__ = ["WINDOW", "HeldOutIndex", "build_index", "windows"]

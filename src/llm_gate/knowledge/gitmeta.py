# SPDX-License-Identifier: AGPL-3.0-or-later
"""Git facts for the RAG: last-commit dates per file, the owner's
commit history as chunks, and the files the owner touched in a fork.

Read-only ``git`` calls, one per repository per index run (cached by the
caller). Commit messages are redacted like any other text before storage; only
the owner's own commits become chunks (``git_authors`` in ``rag.yaml``, else
the global ``git config user.email``).
"""

from __future__ import annotations

import logging
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path

from llm_gate.knowledge.chunker import Chunk
from llm_gate.knowledge.secrets import redact

log = logging.getLogger("llm_gate.knowledge.git")

GIT_TIMEOUT_S = 60.0
MAX_FILES_LISTED = 40
HISTORY_KEY = ".git#history"  # pseudo file of a repo's commit chunks


def _git(repo: Path, *args: str) -> str | None:
    exe = shutil.which("git")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "-C", str(repo), *args], capture_output=True, timeout=GIT_TIMEOUT_S, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.decode("utf-8", errors="replace")


def is_repo(path: Path) -> bool:
    return (path / ".git").exists()


def default_authors() -> list[str]:
    exe = shutil.which("git")
    if not exe:
        return []
    try:
        out = subprocess.run(
            [exe, "config", "--global", "user.email"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return []
    return [out] if out else []


def _author_args(authors: list[str]) -> list[str]:
    # git ORs repeated --author patterns; fixed strings, no regex surprises.
    return ["--fixed-strings", *(f"--author={a}" for a in authors if a)]


def last_commit_dates(repo: Path) -> dict[str, str]:
    """``relpath → ISO date`` of the newest commit that touched each tracked file."""
    out = _git(repo, "log", "--no-renames", "--format=%x00%cI", "--name-only")
    dates: dict[str, str] = {}
    if not out:
        return dates
    cur = ""
    for line in out.splitlines():
        if line.startswith("\x00"):
            cur = line[1:].strip()
        elif line and line not in dates:
            dates[line] = cur
    return dates


@dataclass(frozen=True)
class Commit:
    sha: str
    date: str
    subject: str
    body: str
    files: tuple[str, ...]


def owner_commits(repo: Path, authors: list[str]) -> list[Commit]:
    """The owner's commits (no merges), newest first."""
    if not authors:
        return []
    out = _git(
        repo,
        "log",
        "--no-merges",
        "--no-renames",
        *_author_args(authors),
        "--format=%x1e%H%x1f%cI%x1f%s%x1f%b%x1f",
        "--name-only",
    )
    commits: list[Commit] = []
    for rec in (out or "").split("\x1e"):
        if not rec.strip():
            continue
        parts = rec.split("\x1f")
        if len(parts) < 5:
            continue
        sha, date, subject, body, rest = parts[0], parts[1], parts[2], parts[3], parts[4]
        files = tuple(f for f in rest.splitlines() if f.strip())
        commits.append(Commit(sha.strip(), date.strip(), subject.strip(), body.strip(), files))
    return commits


def owner_touched_files(repo: Path, authors: list[str]) -> set[str]:
    """Paths the owner changed (for ``own-fork`` projects: only his diff counts)."""
    return {f for c in owner_commits(repo, authors) for f in c.files}


def head_state(repo: Path) -> tuple[float, int] | None:
    """(time of HEAD's commit, number of commits) — the history's "mtime/size"."""
    out = _git(repo, "log", "-1", "--format=%ct")
    cnt = _git(repo, "rev-list", "--count", "HEAD")
    if not out or not cnt:
        return None
    try:
        return float(out.strip()), int(cnt.strip())
    except ValueError:
        return None


def history_chunks(
    repo: Path, commits: list[Commit], *, source: str, private: bool, project: str
) -> list[Chunk]:
    """One chunk per commit: "when and why did I change X"."""
    key = str(repo / HISTORY_KEY)
    out: list[Chunk] = []
    for c in commits:
        short = c.sha[:10]
        day = c.date[:10]
        files = list(c.files[:MAX_FILES_LISTED])
        more = len(c.files) - len(files)
        lines = [f"{project} commit {short} {day} — {c.subject}"]
        if c.body:
            lines += ["", c.body]
        if files:
            lines += ["", "Files: " + ", ".join(files) + (f" (+{more} more)" if more else "")]
        out.append(
            Chunk(
                source=source,
                path=key,
                start=0,
                end=0,
                title=f"{project} › commit {short} {day}",
                text=redact("\n".join(lines)),
                private=private,
                project=project,
                relpath="",
                lang="",
                symbol=short,
                kind="commit",
                commit_date=c.date,
            )
        )
    return out


__all__ = [
    "HISTORY_KEY",
    "Commit",
    "default_authors",
    "head_state",
    "history_chunks",
    "is_repo",
    "last_commit_dates",
    "owner_commits",
    "owner_touched_files",
]

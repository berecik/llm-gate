# SPDX-License-Identifier: AGPL-3.0-or-later
"""Files only their owner can read.

Datasets, their caches and samples hold private code and words. Every directory
this package makes is ``0700`` and every file ``0600``, whatever the umask;
what already exists with wider bits is narrowed, and the log says so.
"""

from __future__ import annotations

import logging
import os
import stat
from pathlib import Path
from typing import BinaryIO

log = logging.getLogger("llm_gate.dataset")

DIR = 0o700
FILE = 0o600


def tighten(path: Path) -> bool:
    """Take the group's and others' bits away; whether there were any."""
    mode = path.stat().st_mode
    if not mode & 0o077:
        return False
    os.chmod(path, stat.S_IMODE(mode) & (DIR if stat.S_ISDIR(mode) else FILE))
    return True


def make_dir(path: Path) -> None:
    """``path`` for the owner only. Missing parents are made the same way;
    existing parents are not ours and stay as they are."""
    missing = []
    p = path
    while not p.exists():
        missing.append(p)
        p = p.parent
    for d in reversed(missing):
        d.mkdir(mode=DIR, exist_ok=True)
    if tighten(path):
        log.warning("%s was open to other users; now it is not", path)


def open_file(path: Path) -> BinaryIO:
    """``path``, emptied, for writing."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, FILE)
    mode = os.fstat(fd).st_mode
    if stat.S_ISREG(mode) and mode & 0o077:
        os.fchmod(fd, FILE)
        log.warning("%s was open to other users; now it is not", path)
    return os.fdopen(fd, "wb")


def write_text(path: Path, text: str) -> None:
    with open_file(path) as f:
        f.write(text.encode("utf-8"))


def tighten_known(datasets: Path, cache: Path) -> int:
    """Narrow what earlier builds left: the two directories, the cache entries and
    the versions, and nothing else that may lie there. Returns how many were wide."""
    found = [datasets, cache, cache / "projects", cache / "answers"]
    found += cache.glob("projects/*.json.gz")
    found += cache.glob("answers/??")
    found += cache.glob("answers/??/*.json")
    for v in datasets.glob("*"):
        if (v / "version.json").is_file() or v.name.endswith(".building"):
            found += [v, *(p for p in v.glob("*") if p.is_file())]
    top = (datasets, cache)
    return sum(tighten(p) for p in found if p.exists() and (p in top or not p.is_symlink()))


__all__ = ["make_dir", "open_file", "tighten", "tighten_known", "write_text"]

# SPDX-License-Identifier: AGPL-3.0-or-later
"""Did a task write into the project's installed packages (docs/LADDER.md §3)?

A worktree has only links to them, so a program that installs, or patches a package, changes the
project's own ones, for every task and run after it. A mark holds, of every file, its inode,
size and time, never its content: ``npm`` gives all files the same old time, but a new file has
another inode. Names and times of the top entries alone would be cheaper and miss a patched
file, and a folder's own time changes when Python writes a ``__pycache__`` into it."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path

from llm_gate.agent.contained import _SPARE

#: What tools write there by themselves and can make again.
_CACHES = frozenset({*_SPARE, ".vitest", ".lock", "__pycache__", ".pytest_cache"})
#: Every build writes into ``.dart_tool``; these say what is installed.
_DART = frozenset({"package_config.json", "package_graph.json"})

#: The entries of one folder → a number for all that is in each; ``None`` = no such folder.
Mark = dict[str, int] | None


def marks(links: Mapping[str, Path]) -> dict[str, Mark]:
    """The state of the linked folders now: name → where it really is."""
    return {name: _mark(at) for name, at in links.items()}


def _mark(at: Path) -> Mark:
    try:
        entries = list(os.scandir(at))
    except OSError:
        return None
    names = {e.name for e in entries}
    if "CACHEDIR.TAG" in names and "pyvenv.cfg" not in names:
        return {}  # it says itself that all of it is a cache (the target/ of cargo)
    return {
        e.name: _sum(e)
        for e in entries
        if e.name not in _CACHES and (at.name != ".dart_tool" or e.name in _DART)
    }


def _sum(top: os.DirEntry[str]) -> int:
    total, left = 0, [top]
    while left:
        e = left.pop()
        try:
            if e.is_dir(follow_symlinks=False):
                with os.scandir(e.path) as inside:
                    left += [x for x in inside if x.name not in _CACHES]
            else:
                st = e.stat(follow_symlinks=False)
                total += hash((e.path, st.st_ino, st.st_size, st.st_mtime_ns))
        except OSError:  # gone in this moment, or closed to us
            total += 1
    return total


def changed(before: Mapping[str, Mark], after: Mapping[str, Mark]) -> list[str]:
    """The folders that are not as they were, each with the first entries that are not."""
    out = []
    for name, old in before.items():
        new = after.get(name)
        if old == new:
            continue
        if old is None or new is None:
            out.append(f"{name} (it is {'gone' if new is None else 'new'})")
            continue
        which = sorted(k for k in {*old, *new} if old.get(k) != new.get(k))
        more = f" and {len(which) - 3} more" if len(which) > 3 else ""
        out.append(f"{name} ({', '.join(which[:3])}{more})")
    return out


__all__ = ["Mark", "changed", "marks"]

# SPDX-License-Identifier: AGPL-3.0-or-later
"""The files git tracks, read from the index file of a repository.

git is not run and no file of the working tree is opened. Whatever is not fully
understood gives ``None`` (= not known), never a shorter list: another version, a
checksum that does not fit, a split or sparse index, a submodule (git may be set
up to look into it).
"""

from __future__ import annotations

import hashlib
import os
import struct
from pathlib import Path

MAX_BYTES = 32 * 1024 * 1024
#: Extensions that add no paths. git names the ones a reader may not pass over in
#: small letters: ``link`` (a split index), ``sdir`` (a sparse one).
_EXTENSIONS = frozenset({b"TREE", b"REUC", b"UNTR", b"FSMN", b"EOIE", b"IEOT"})
_FILES = frozenset({0o100000, 0o120000})  # and symbolic links; not folders, submodules


def tracked(top: Path) -> frozenset[str] | None:
    """The tracked paths of the repository whose working tree is ``top``, from
    there; ``None`` = not known."""
    try:
        git = top / ".git"
        if git.is_file():  # a linked worktree or a submodule
            with git.open("rb") as f:
                said = f.read(4097)
            if len(said) > 4096 or not said.startswith(b"gitdir: "):
                return None
            git = top / os.fsdecode(said[8:].rstrip(b"\r\n"))
        index = git / "index"
        if not index.is_file():
            return None
        with index.open("rb") as f:
            data = f.read(MAX_BYTES + 1)
        return None if len(data) > MAX_BYTES else _paths(data)
    except (OSError, ValueError, IndexError, struct.error):
        return None


def _paths(data: bytes) -> frozenset[str] | None:
    """The paths in an index; ``None``, or one of the errors above = not understood."""
    if hashlib.sha1(data[:-20], usedforsecurity=False).digest() == data[-20:]:
        size = 20
    elif hashlib.sha256(data[:-32]).digest() == data[-32:]:
        size = 32
    else:
        return None
    end = len(data) - size
    signature, version, count = struct.unpack_from(">4sII", data)
    if signature != b"DIRC" or version not in (2, 3, 4):
        return None
    out = set[str]()
    at, name = 12, b""
    for _ in range(count):
        start = at
        mode = struct.unpack_from(">I", data, start + 24)[0]
        flags = struct.unpack_from(">H", data, start + 40 + size)[0]
        at = start + 42 + size
        if flags & 0x4000:  # two bytes more of them
            if version == 2:
                return None
            at += 2
        if mode & 0o170000 not in _FILES:
            return None
        kept = b""
        if version == 4:  # how much of the name before does not stay, then the rest
            cut = data[at] & 127
            while data[at] & 128:
                at += 1
                cut = ((cut + 1) << 7) + (data[at] & 127)
            at += 1
            if cut > len(name):
                return None
            kept = name[: len(name) - cut]
        stop = data.index(b"\0", at, end)
        name = kept + data[at:stop]
        if not name or min(len(name), 0xFFF) != flags & 0xFFF:
            return None
        at = stop + 1 if version == 4 else start + ((stop - start) // 8 + 1) * 8
        out.add(os.fsdecode(name))
    while at < end:
        kind, length = struct.unpack_from(">4sI", data, at)
        if kind not in _EXTENSIONS:
            return None
        at += 8 + length
    return frozenset(out) if at == end else None


__all__ = ["MAX_BYTES", "tracked"]

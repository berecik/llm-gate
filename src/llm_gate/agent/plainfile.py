# SPDX-License-Identifier: AGPL-3.0-or-later
"""How llm-gate itself reads a file of a worktree in which a worker's commands ran.

Such a command, or a change that was taken from it, may leave a link where a file is expected: to a file of another project, whose
content would come into a prompt, a change or a log, or to a device that never ends. Nothing
here follows a link, neither the file nor a folder above it below the root; only regular files
are read, and none above a limit."""

from __future__ import annotations

import errno
import os
import stat
from pathlib import Path

from llm_gate.knowledge.secrets import is_forbidden

#: Bytes. Lock files, sources, tests and makefiles are far below it.
LIMIT = 16_000_000


def _open(root: Path, name: str | Path) -> int:
    p = Path(name)
    if p.is_absolute():
        p = p.relative_to(root) if p.is_relative_to(root) else Path()
    parts = p.parts
    if not parts or ".." in parts:
        raise OSError(errno.EINVAL, "not a file below the folder", str(name))
    at = os.open(root, os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC)
    try:
        for part in parts[:-1]:
            flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC
            below = os.open(part, flags, dir_fd=at)
            os.close(at)
            at = below
        # Not blocking: the open of a pipe would wait for its other end.
        flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK | os.O_CLOEXEC
        fd = os.open(parts[-1], flags, dir_fd=at)
    finally:
        os.close(at)
    if stat.S_ISREG(os.fstat(fd).st_mode):
        return fd
    os.close(fd)
    raise OSError(errno.EINVAL, "not a regular file", str(name))


def read_bytes(root: Path, name: str | Path, limit: int = LIMIT) -> bytes:
    """The content of ``name``, a path from ``root`` or below it. ``OSError``: it is not
    there, is no regular file, is reached through a link, or is larger than ``limit``."""
    with os.fdopen(_open(root, name), "rb") as f:
        data = f.read(limit + 1)
    if len(data) > limit:
        raise OSError(errno.EFBIG, f"more than {limit} bytes", str(name))
    return data


def read_text(root: Path, name: str | Path, *, errors: str = "strict", limit: int = LIMIT) -> str:
    """:func:`read_bytes` as text, with the ends of lines as ``Path.read_text`` gives them."""
    text = read_bytes(root, name, limit).decode("utf-8", errors)
    return text.replace("\r\n", "\n").replace("\r", "\n")


def text(root: Path, name: str | Path, *, limit: int = LIMIT) -> str:
    """:func:`read_text`, with ``""`` for what cannot be read so."""
    try:
        return read_text(root, name, errors="replace", limit=limit)
    except OSError:
        return ""


def within(root: Path, name: str | Path) -> Path:
    """``name`` without its links, for a file that may be one to another of the same folder
    (``CLAUDE.md`` to ``AGENTS.md``). ``OSError``: it leads out, or to a secret-looking file."""
    top = Path(os.path.realpath(root))
    real = Path(os.path.realpath(top / name))
    if not real.is_relative_to(top) or is_forbidden(real.relative_to(top)):
        raise OSError(errno.ELOOP, "a link that leads to what is not read", str(name))
    return real.relative_to(top)


def is_folder(root: Path, name: str | Path) -> bool:
    """Is it a folder, reached through no link? ``root`` itself is one."""
    parts = Path(name).relative_to(root).parts if Path(name).is_absolute() else Path(name).parts
    paths = [root.joinpath(*parts[:n]) for n in range(1, len(parts) + 1)]
    return (
        ".." not in parts
        and root.is_dir()
        and all(p.is_dir() and not p.is_symlink() for p in paths)
    )


def is_file(root: Path, name: str | Path) -> bool:
    """Is it a regular file, reached through no link?"""
    try:
        os.close(_open(root, name))
    except OSError:
        return False
    return True


__all__ = ["LIMIT", "is_file", "is_folder", "read_bytes", "read_text", "text", "within"]

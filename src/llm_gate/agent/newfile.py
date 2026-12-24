# SPDX-License-Identifier: AGPL-3.0-or-later
"""How the tools write a file: next to its place, and then renamed to it.

Nothing is written into a file that is there. Another name of the same file (a hard
link, perhaps outside the project) keeps its content, and a link that appears after
the check is replaced, not followed."""

from __future__ import annotations

import os
import secrets
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from pathlib import Path
from typing import IO


@contextmanager
def new_file(
    p: Path, mode: int = 0o644
) -> Iterator[tuple[IO[bytes], Callable[[Callable[[], None]], bool]]]:
    """A temporary file next to ``p``, and ``keep(before)``, which gives it the name
    ``p`` (``before`` is called just before that) unless the folder was moved or
    replaced meanwhile, or is now reached through a link. ``p`` is a resolved path. Nothing else stays: not the file, not a folder made for it. The
    folder is held open, so the file is found again wherever its folder went."""
    made = [d for d in p.parents if not d.exists()]
    kept = False
    folder = -1
    part = f".{p.name[:100]}.{secrets.token_hex(4)}.part"

    def keep(before: Callable[[], None]) -> bool:
        nonlocal kept
        f.flush()
        try:
            same = os.path.samestat(os.fstat(folder), os.stat(p.parent, follow_symlinks=False))
            same = same and os.path.realpath(p.parent) == str(p.parent)
        except OSError:
            same = False
        if same:
            before()
            os.replace(part, p.name, src_dir_fd=folder, dst_dir_fd=folder)
            kept = True
        return same

    try:
        p.parent.mkdir(parents=True, exist_ok=True)
        folder = os.open(p.parent, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        # A new file each time, so never an executable one.
        fd = os.open(
            part, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, mode, dir_fd=folder
        )
        with os.fdopen(fd, "wb") as f:
            yield f, keep
    finally:
        if folder >= 0:
            if not kept:
                with suppress(OSError):
                    os.unlink(part, dir_fd=folder)
            os.close(folder)
        for d in [] if kept else made:
            with suppress(OSError):  # not empty: somebody else's now
                d.rmdir()

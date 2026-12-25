# SPDX-License-Identifier: AGPL-3.0-or-later
"""Folders outside the project that setup commands may write
(``new.setup.writable_dirs``): which ones are refused, and which folder a command that
failed wanted. For tools that write into their own installation, as the Flutter SDK does.
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator, Sequence
from pathlib import Path, PurePath

from llm_gate import paths
from llm_gate.agent.permissions import KEPT
from llm_gate.agent.settings import user_permissions_file
from llm_gate.agent.webtext import printable
from llm_gate.config import PACKAGE_DEFAULTS, ConfigLoader, default_roots
from llm_gate.knowledge.secrets import root_forbidden

SETTING = "new.setup.writable_dirs"
_SHOWN = 200  # characters of a path in a message
#: The sandbox has its own of these, or they belong to every program: never proposed.
_COMMON = ("/tmp", "/proc", "/dev", "/run", "/private/tmp", "/private/var", "/var/folders")


def within(path: Path, top: Path) -> bool:
    """Is ``path`` the folder ``top``, or in it? Also by identity, for a file system that
    does not tell upper from lower case."""
    chain = (path, *path.parents)
    if top in chain:
        return True
    for p in chain:
        try:
            if os.path.samefile(p, top):
                return True
        except OSError:
            continue
    return False


def _names(folder: Path) -> list[str]:
    try:
        return os.listdir(folder)
    except OSError:
        return []


def _secret(path: PurePath) -> bool:
    return root_forbidden(path) or root_forbidden(PurePath(str(path).lower()))


def refused(path: Path, project: Path | None = None) -> str:
    """Why setup commands may not write in ``path`` (links followed); ``""`` = they may."""
    home = Path.home().resolve()
    if path == Path(path.anchor) or within(home, path):
        return "is the home folder or holds it"
    if KEPT.intersection(p.casefold() for p in path.parts):
        return "is inside a .git or .llm-gate folder"
    # A store in the home folder may be a link to somewhere else.
    stores = [(home / n).resolve() for n in _names(home) if _secret(PurePath(n))]
    if (
        _secret(path)
        or any(_secret(PurePath(n)) for n in _names(path))
        or any(within(path, s) or within(s, path) for s in stores)
    ):
        return "is, or holds, a place for settings and keys"
    config = (*ConfigLoader().roots, *default_roots(), PACKAGE_DEFAULTS.parent)
    own = [p.resolve() for p in (paths.state_root(), *config)]
    if any(within(path, p) or within(p, path) for p in own) or within(
        user_permissions_file().resolve(), path
    ):
        return "is, or holds, where llm-gate keeps its state or its configuration"
    if project is not None:
        root = project.resolve()
        if within(path, root) or within(root, path):
            return "is, or holds, the project or a part of it"
    return ""


def parse(value: object) -> list[str]:
    """The setting as it was written; :class:`ValueError` for a folder that is refused. One
    that is not there is kept: one configuration may serve two machines."""
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(x, str) for x in value):
        raise ValueError(f"{SETTING} must be a list of folders")
    for x in value:
        p = Path(os.path.expanduser(x))
        if not p.is_absolute():
            raise ValueError(f"{SETTING}: {x!r} must be an absolute path or begin with ~/")
        if why := refused(p.resolve()):
            raise ValueError(f"{SETTING}: {x!r} {why}")
    return list(value)


# -- what a failed command wanted -------------------------------------------------------------

_REFUSED = re.compile(
    r"operation not permitted|read-only file system|permission denied", re.IGNORECASE
)
# "…: '/a/b'" (Python) and ", open '/a/b'" (Node) name the path after the message.
_AFTER = re.compile(r"(?::\s+|,\s+\w+\s+)['\"‘](/[^'\"’]+)")
_QUOTED = re.compile(r"['\"‘](/[^'\"’]+)['\"’]")
_BARE = re.compile(r"(?:^|[\s=(])(/[^\s'\",;:()]+)")


def _wanted(output: str) -> Iterator[Path]:
    """The absolute paths that lines about a refused access name."""
    lines = [ln[:4000] for ln in output.splitlines() if _REFUSED.search(ln[:4000])]
    for line in lines[:200]:
        m = _REFUSED.search(line)
        assert m is not None
        before = line[: m.start()]
        last = before.rstrip(": ").split(": ")[-1]  # `x.sh: line 71: /a b/c: Operation …`
        if after := _AFTER.match(line, m.end()):
            yield Path(after[1])
        elif quoted := _QUOTED.findall(before):
            yield Path(quoted[-1])
        elif last.startswith("/"):
            yield Path(last)
        elif bare := _BARE.findall(before):
            yield Path(bare[-1])


def hint(output: str, root: Path, open_dirs: Sequence[Path]) -> str:
    """One line that names the folder a failed command could not write, when the setting
    would open it. ``open_dirs``: what it could write besides the project."""
    for path in _wanted(output):
        try:
            folder = path.resolve()
            while not folder.is_dir():
                folder = folder.parent
        except (OSError, ValueError, RuntimeError):
            continue
        if any(within(folder, d) for d in (root, *open_dirs)):
            continue
        # Not the user's to write either: the sandbox was not what refused it.
        if not os.access(folder, os.W_OK) or refused(folder, root):
            continue
        if any(within(folder, Path(c)) for c in _COMMON):
            continue
        return (
            f"the sandbox does not let setup write {shown(folder)}; if you trust that, add it to "
            f"{SETTING} (docs/NEW-PROJECT.md)"
        )
    return ""


def shown(path: Path) -> str:
    """A path for a person: one printable line; of a long one the end."""
    text = printable(str(path)).replace("\n", "\ufffd").replace("\t", "\ufffd")
    return text if len(text) <= _SHOWN else f"…{text[-_SHOWN:]}"


__all__ = ["SETTING", "hint", "parse", "refused", "shown", "within"]

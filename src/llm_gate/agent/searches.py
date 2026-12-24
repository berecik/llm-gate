# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which secret-looking files a command would print without naming them.

The permission check sees the paths a command names. Two kinds of command print
a file nobody named as one: a recursive ``grep`` or ``rg`` over the folder it
lies in, and git with a file of an older state (``git show HEAD:.env``). This
module finds those files; whether they may be read is the policy's word.

Nothing is run and no file is opened: a search walks the folders it names, at
most :data:`MAX_ENTRIES` entries. Where an option is not understood, the file
counts as searched.
"""

from __future__ import annotations

import os
import re
import shlex
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from pathlib import Path, PurePath

from llm_gate.knowledge.secrets import is_forbidden

MAX_ENTRIES = 50_000
#: Not looked into: git's own store, and installed packages, whose ``.pem`` and
#: ``.env`` files come from a public registry.
_SKIPPED = frozenset({".git", "node_modules", "site-packages"})
GREPS = frozenset({"grep", "egrep", "fgrep"})

_GREP_VALUES = frozenset(
    [
        "regexp",
        "file",
        "max-count",
        "label",
        "after-context",
        "before-context",
        "context",
        "binary-files",
        "directories",
        "devices",
        "exclude",
        "exclude-dir",
        "exclude-from",
        "include",
        "group-separator",
    ]
)
_GREP_LONGS = (*_GREP_VALUES, "recursive", "dereference-recursive")
_RG_VALUES = frozenset(
    [
        "after-context",
        "before-context",
        "context",
        "color",
        "colors",
        "context-separator",
        "dfa-size-limit",
        "encoding",
        "engine",
        "field-context-separator",
        "field-match-separator",
        "file",
        "generate",
        "glob",
        "hostname-bin",
        "iglob",
        "ignore-file",
        "max-columns",
        "max-count",
        "max-depth",
        "max-filesize",
        "path-separator",
        "pre",
        "pre-glob",
        "regex-size-limit",
        "regexp",
        "replace",
        "sort",
        "sortr",
        "threads",
        "type",
        "type-add",
        "type-clear",
        "type-not",
    ]
)


class TooMany(Exception):
    """More files than are worth looking at."""


@dataclass
class Search:
    """A recursive search, as its options say."""

    rg: bool
    paths: list[str] = field(default_factory=list)
    follow: bool = False
    hidden: bool = True
    #: (may it be searched?, pattern) in the order given; the last match wins.
    files: list[tuple[bool, str]] = field(default_factory=list)
    no_dirs: list[str] = field(default_factory=list)

    def takes(self, name: str, hidden: bool) -> bool:
        """Would a file of this name be searched? ``hidden``: it, or a folder on
        the way to it, begins with a dot."""
        said = None
        for keep, pattern in self.files:
            odd = "/" in pattern  # about more than the name: taken as "searched"
            if (keep and odd) or (not odd and fnmatchcase(name, pattern)):
                said = keep
        if said is None:
            only = any(k for k, _ in self.files) if self.rg else self.files[:1] and self.files[0][0]
            return not only and (self.hidden or not hidden)
        return said

    def without(self, path: PurePath, *, is_dir: bool = False) -> str:
        """The option that leaves this file (or linked folder) out."""
        folder = next((d for d in path.parts[:-1] if is_forbidden(PurePath(d, "x"))), "")
        folder = folder or (path.name if is_dir else "")
        name = re.sub(r"([*?\[\]])", r"[\1]", folder or path.name)
        if self.rg:
            return f"--glob {shlex.quote('!' + name)}"
        return shlex.quote(f"--exclude{'-dir' if folder else ''}={name}")


def _options(
    args: Sequence[str], values: frozenset[str], longs: Sequence[str], shorts: str
) -> Iterator[tuple[str, str]]:
    """(option, value) pairs; a plain argument comes as ``("", argument)``."""
    i = 0
    while i < len(args):
        a = args[i]
        i += 1
        if a == "--":
            yield from (("", x) for x in args[i:])
            return
        if a.startswith("--"):
            name, eq, value = a[2:].partition("=")
            near = [x for x in longs if x.startswith(name)]  # GNU programs take a prefix
            name = near[0] if len(near) == 1 else name
            if name in values and not eq and i < len(args):
                value, i = args[i], i + 1
            yield name, value
        elif a.startswith("-") and a != "-":
            for j, ch in enumerate(a[1:], 2):
                if ch in shorts:
                    value = a[j:]
                    if not value and i < len(args):
                        value, i = args[i], i + 1
                    yield ch, value
                    break
                yield ch, ""
        else:
            yield "", a


def read_search(argv: Sequence[str], *, piped: bool = False) -> Search | None:
    """The recursive search ``argv`` is; ``None`` = it is none."""
    prog = os.path.basename(argv[0])
    if prog in GREPS:
        return _read_grep(argv[1:])
    return _read_rg(argv[1:], piped) if prog == "rg" else None


def _read_grep(args: Sequence[str]) -> Search | None:
    s = Search(rg=False)
    recursive = given = False
    for name, value in _options(args, _GREP_VALUES, _GREP_LONGS, "efmABCdD"):
        if name in ("r", "recursive") or (name in ("d", "directories") and value[:1] == "r"):
            recursive = True
        elif name in ("R", "dereference-recursive"):
            recursive = s.follow = True
        elif name in ("e", "f", "regexp", "file"):
            given = True
        elif name in ("include", "exclude"):
            s.files.append((name == "include", value))
        elif name == "exclude-dir":
            s.no_dirs.append(value.rstrip("/"))
        elif not name:
            s.paths.append(value)
    if not given:
        s.paths = s.paths[1:]
    return s if recursive else None


def _read_rg(args: Sequence[str], piped: bool) -> Search | None:
    s = Search(rg=True, hidden=False)
    given, unrestricted = False, 0
    for name, value in _options(args, _RG_VALUES, (), "eEfgjmMrtTABCd"):
        if name in ("e", "f", "regexp", "file", "files"):
            given = True
        elif name in ("L", "follow"):
            s.follow = True
        elif name in (".", "hidden"):
            s.hidden = True
        elif name in ("u", "unrestricted"):
            unrestricted += 1
        elif name in ("g", "glob"):
            keep, pattern = not value.startswith("!"), value.removeprefix("!")
            pattern = pattern.removeprefix("**/")
            s.files.append((keep, pattern))
            folder = pattern.removesuffix("/**").rstrip("/")
            if not keep:
                s.no_dirs.append(folder)
            elif s.no_dirs:  # it may bring back what an earlier one left out
                s.no_dirs = []
        elif name == "iglob" and not value.startswith("!"):
            s.files.append((True, "*/"))
        elif not name:
            s.paths.append(value)
    s.hidden = s.hidden or unrestricted > 1
    if not given:
        if not s.paths:
            return None  # no pattern: only its usage
        s.paths = s.paths[1:]
    return None if piped and not s.paths else s  # else it reads what is piped into it


def files_searched(
    s: Search, folders: Sequence[Path], view: Callable[[Path], PurePath | None]
) -> list[Path]:
    """The files under ``folders`` that the search opens and that look secret, or
    that a followed link brings in from outside. ``view``: a real path as the
    project sees it, ``None`` = outside. :class:`TooMany` when there is no end."""
    found: list[Path] = []
    left = MAX_ENTRIES
    seen: set[str] = set()
    todo = [(os.path.realpath(f), False) for f in folders]
    while todo:
        folder, hidden = todo.pop()
        rel = view(Path(folder))
        if folder in seen or rel is None:
            continue
        seen.add(folder)
        try:
            entries = list(os.scandir(folder))
        except OSError:
            continue
        left -= len(entries)
        if left < 0:
            raise TooMany
        for e in entries:
            dotted = hidden or e.name.startswith(".")
            path = Path(folder, e.name)
            if e.is_symlink():
                if not s.follow:
                    continue
                path = Path(os.path.realpath(path))
            outside = view(path) is None
            if path.is_dir() if outside or e.is_symlink() else e.is_dir():
                if e.name in _SKIPPED or any(fnmatchcase(e.name, p) for p in s.no_dirs):
                    continue
                if outside:
                    found.append(Path(folder, e.name))
                elif s.hidden or not dotted or any(k for k, _ in s.files):
                    todo.append((str(path), dotted))
            elif (outside or is_forbidden(rel / e.name) or is_forbidden(view(path) or rel)) and (
                s.takes(e.name, dotted)
            ):
                found.append(path if not outside else Path(folder, e.name))
    return sorted(found)


_GIT_PRINTS = frozenset({"show", "diff", "log", "blame", "annotate", "cat-file"})


def git_files(argv: Sequence[str]) -> list[str]:
    """The secret-looking paths that a git command names, there now or not:
    ``REV:PATH`` and plain path arguments."""
    if argv[0] != "git" or len(argv) < 3 or argv[1] not in _GIT_PRINTS:
        return []
    out = []
    for a in argv[2:]:
        if a.startswith("-"):
            continue
        names = (a.partition(":")[2], a.rpartition(":")[2]) if ":" in a else (a,)
        out += [p for p in names if p and is_forbidden(PurePath(p))]
    return list(dict.fromkeys(out))


__all__ = ["GREPS", "Search", "TooMany", "files_searched", "git_files", "read_search"]

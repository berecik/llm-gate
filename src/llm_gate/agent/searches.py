# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which secret-looking files a command would print without naming them.

The permission check sees the paths a command names. Three kinds of command print
a file nobody named as one: a recursive ``grep`` or ``rg`` over the folder it
lies in, git with a file of an older state (``git show HEAD:.env``), and git with
a patch or a search of all it tracks (``git diff``, ``git log -p``, ``git grep``).
This module finds those files; whether they may be read is the policy's word.

Nothing is run and no file is opened: a search walks the folders it names, at
most :data:`MAX_ENTRIES` entries. Where an option is not understood, the file
counts as searched. What git prints is judged by the list of files it tracks (its
index, :mod:`llm_gate.agent.gitindex`), and by the working tree where that is not
known or not all that is printed. One that is only in the history is not seen
unless the command names it.
"""

from __future__ import annotations

import os
import re
import shlex
from collections.abc import Callable, Iterable, Iterator, Sequence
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


_DIFF_VALUES = frozenset(
    ["exclude", "exclude-from", "from-file", "to-file", "label", "starting-file", "unified"]
    + ["context", "width", "ifdef", "ignore-matching-lines", "show-function-line", "tabsize"]
    + ["horizon-lines", "color", "palette"]
)


class TooMany(Exception):
    """More files than are worth looking at."""


@dataclass
class Search:
    """A recursive search, as its options say."""

    rg: bool
    paths: list[str] = field(default_factory=list)
    follow: bool = False
    only_folders: bool = False  # of those named; with none it searches nothing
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
        if self.only_folders:
            return shlex.quote(f"--exclude={name}")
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
    if prog == "diff":
        return _read_diff(argv[1:])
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


def only_patterns(argv: Sequence[str]) -> set[str]:
    """The words of a ``grep`` or ``rg`` that are what it looks for, and no file."""
    prog = os.path.basename(argv[0])
    if prog in GREPS:
        found = [*_options(argv[1:], _GREP_VALUES, _GREP_LONGS, "efmABCdD")]
    elif prog == "rg":
        found = [*_options(argv[1:], _RG_VALUES, (), "eEfgjmMrtTABCd")]
    else:
        return set()
    patterns = {v for n, v in found if n in ("e", "regexp")}
    plain = [v for n, v in found if not n]
    if not any(n in ("e", "f", "regexp", "file", "files") for n, _ in found):
        patterns |= {*plain[:1]}
        plain = plain[1:]
    return patterns - {*plain, *(v for n, v in found if n and n not in ("e", "regexp"))}


def _read_diff(args: Sequence[str]) -> Search:
    """``diff`` of folders: it opens what lies in them, links too. Without ``-r`` only the
    files at the top, which is not told apart."""
    s = Search(rg=False, follow=True, only_folders=True)
    for name, value in _options(args, _DIFF_VALUES, (), "xXIFUCWSLD"):
        if name in ("x", "exclude"):
            s.files.append((False, value))
            s.no_dirs.append(value)
        elif name in ("from-file", "to-file") or not name:
            s.paths.append(value)
    return s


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


#: git commands that can print the content of files nobody named: is a patch printed
#: without an option for it?; which arguments limit it to paths (2 = also those
#: without a ``--``, 1 = those after it, 0 = none).
_GIT_PATCHES = {
    "diff": (True, 2),
    "show": (True, 2),
    "log": (False, 2),
    "whatchanged": (False, 2),
    "diff-tree": (False, 1),
    "diff-index": (False, 1),
    "diff-files": (False, 1),
    "format-patch": (False, 1),
    "stash show": (False, 0),
    "stash list": (False, 0),
    "reflog": (False, 0),
    "status": (False, 0),
}
#: Options that print a patch, also when shortened, and next to one of _NO_PATCH.
_PATCH = (
    *("patch", "unified", "patch-with-stat", "patch-with-raw", "binary", "cc", "dd"),
    *("remerge-diff", "diff-merges", "check", "no-quiet"),
)
_NO_PATCH = frozenset(
    [
        "s",
        "X",
        "stat",
        "shortstat",
        "numstat",
        "dirstat",
        "dirstat-by-file",
        "cumulative",
        "compact-summary",
        "summary",
        "name-only",
        "name-status",
        "raw",
        "no-patch",
        "quiet",
    ]
)
_GIT_VALUES = (
    *("stat-width", "stat-name-width", "stat-graph-width", "stat-count", "ws-error-highlight"),
    *("src-prefix", "dst-prefix", "line-prefix", "inter-hunk-context", "output-indicator-new"),
    *("output-indicator-old", "output-indicator-context", "ignore-matching-lines"),
    *("diff-algorithm", "anchored", "word-diff-regex", "color-moved-ws", "rotate-to", "skip-to"),
    *("find-object", "diff-filter", "max-depth", "output", "unified", "decorate-refs"),
    *("decorate-refs-exclude", "since", "after", "until", "before", "since-as-filter", "author"),
    *("committer", "grep", "grep-reflog", "max-count", "skip", "date", "glob", "exclude"),
    *("exclude-hidden", "min-age", "max-age", "encoding"),
)
_GIT_GREP_VALUES = (
    *("max-depth", "context", "before-context", "after-context", "threads", "max-count"),
)
_GIT_GREP_UNTRACKED = ("untracked", "no-index", "exclude-standard", "no-exclude-standard")
#: Whole options that are the beginning of one above.
_GIT_FLAGS = frozenset({"stat", "word-diff", "color", "color-moved", "decorate"})
_WILD = re.compile(r"[*?\[\\]")


@dataclass
class GitPrint:
    """What a git command prints the content of."""

    search: bool = False  # `git grep`, not a patch
    whole: bool = False  # everything, whatever paths it names or leaves out
    untracked: bool = False  # also files git does not track
    #: (a path or pattern, from the top of the repository?, taken literally?)
    paths: list[tuple[str, bool, bool]] = field(default_factory=list)
    left_out: list[tuple[str, bool, bool]] = field(default_factory=list)

    def pathspec(self, spec: str) -> None:
        """Adds a pathspec. One not understood: all is printed, nothing left out."""
        words, rest = set[str](), spec
        if spec.startswith(":("):
            inner, _, rest = spec[2:].partition(")")
            words = set(inner.split(",")) - {""}
        elif spec.startswith(":"):
            rest = spec[1:].lstrip("!^/")
            signs = spec[1 : len(spec) - len(rest)]
            words = {"top" if c == "/" else "exclude" for c in signs}
            if rest[:1] in tuple("\"#%&',-;<=>@_`~"):
                words.add("?")
            rest = rest.removeprefix(":")
        out = "exclude" in words
        if words - {"exclude", "top", "literal"}:
            self.whole = self.whole or not out
        else:
            (self.left_out if out else self.paths).append(
                (rest, "top" in words, "literal" in words)
            )


def _git_options(
    args: Sequence[str], values: Sequence[str], shorts: str, glued: str
) -> tuple[list[tuple[str, str]], list[str], list[str] | None]:
    """The options, the plain arguments before a ``--``, and those after it (``None``
    = there is no ``--``). An option that git may take for the value of the one
    before it is given as ``("?", option)``."""
    options: list[tuple[str, str]] = []
    plain: list[str] = []
    i = 0
    while i < len(args):
        a = args[i]
        i += 1
        wants = False
        if a == "--":
            return options, plain, list(args[i:])
        if a.startswith("--"):
            name, eq, value = a[2:].partition("=")
            options.append((name, value))
            wants = not eq and (
                name in values
                or (name not in _GIT_FLAGS and any(v.startswith(name) for v in values))
            )
        elif a.startswith("-") and a != "-":
            for j, ch in enumerate(a[1:], 2):
                options.append((ch, a[j:] if ch in shorts + glued else ""))
                if ch in shorts + glued:
                    wants = ch in shorts and not a[j:]
                    break
        else:
            plain.append(a)
        if wants and i < len(args):
            if args[i].startswith("-"):
                options.append(("?", args[i]))  # and it is read as an option, too
            else:
                options[-1] = (options[-1][0], args[i])
                i += 1
    return options, plain, None


def _any_of(names: set[str], options: Sequence[str]) -> bool:
    """Is one of the long ``options`` given, shortened or not?"""
    return any(o.startswith(n) for n in names if len(n) > 1 for o in options)


#: ``REV:PATH``, ``:PATH`` or ``:STAGE:PATH``; not ``:/text`` or ``REV^{/text}``.
_BLOB = re.compile(r"(?::[0-3]:|(?:[^:{}]|\{[^{}]*\})*:(?!/))(.*)", re.DOTALL)


def _blob(arg: str) -> str | None:
    """The path in a ``REV:PATH``; ``None`` = it is none, or not surely one."""
    m = _BLOB.fullmatch(arg)
    return None if m is None or ".." in arg or arg.endswith("}") else m[1]


def read_git(
    argv: Sequence[str], exists: Callable[[str], bool], unknown: frozenset[str] = frozenset()
) -> GitPrint | None:
    """What the git command ``argv`` prints; ``None`` = no content of files, or only
    of files it names one by one (:func:`git_files`). ``exists``: is there a file of
    this name, seen from git's folder? ``unknown``: words the shell will change."""
    if argv[0] != "git" or len(argv) < 2:
        return None
    sub, args = argv[1], argv[2:]
    if sub == "grep":
        return _read_git_grep(args, exists, unknown)
    if sub == "stash":
        sub, args = " ".join(argv[1:3]), argv[3:]
    if sub not in _GIT_PATCHES:
        return None
    patch, limits = _GIT_PATCHES[sub]
    options, plain, after = _git_options(args, _GIT_VALUES, "SGOnlUL", "XMCB")
    names = {n for n, _ in options}
    if sub == "format-patch":
        patch = _any_of(names, ("stdout",))
    elif sub == "status":
        patch = "v" in names or _any_of(names, ("verbose",))
    elif names & set("puUcL?") or _any_of(names, _PATCH):
        patch = True
    elif names & _NO_PATCH or (sub == "show" and "q" in names):
        patch = False
    elif sub == "stash show" and options:  # any option, and its --stat is gone
        patch = True
    if not patch:
        return None
    if "no-index" in names:  # compares two files or folders, git's or not
        two = [*plain, *(after or [])][:2]
        return GitPrint(
            whole=bool(unknown & {*two}), untracked=True, paths=[(p, False, True) for p in two]
        )
    lines = [v for n, v in options if n == "L"]
    out = GitPrint(whole=not limits or _any_of(names, ("full-diff",)))
    if sub == "stash show":  # a stash may hold such files
        out.untracked = "u" in names or _any_of(names, ("include-untracked", "only-untracked"))
    if lines:  # `log -L 1,5:FILE`: these lines only
        out.paths = [(v.rpartition(":")[2], False, True) for v in lines]
        out.whole = any(u.endswith(v) for u in unknown for v in lines)
        return out
    return _limit(out, plain, after, exists, unknown, plain_too=limits == 2, show=sub == "show")


def grep_words(args: Sequence[str]) -> tuple[list[str], list[str]]:
    """Of ``git grep``: the plain words that may be commits (so not the pattern), and the
    options as they are typed."""
    options, plain, after = _git_options(args, _GIT_GREP_VALUES, "efmABC", "O")
    names = {n for n, _ in options}
    if not {"e", "f"} & names:
        if plain:
            plain = plain[1:]
        elif after:  # `git grep -- PATTERN [REV…] [-- PATH…]`
            rest = after[1:]
            plain = rest[: rest.index("--") if "--" in rest else len(rest)]
    end = list(args).index("--") if "--" in args else len(args)
    return plain, [a for a in args[:end] if a.startswith("-")]


def _read_git_grep(
    args: Sequence[str], exists: Callable[[str], bool], unknown: frozenset[str]
) -> GitPrint | None:
    # As for grep: the options that print names or counts only make no difference.
    options, plain, after = _git_options(args, _GIT_GREP_VALUES, "efmABC", "O")
    names = {n for n, _ in options}
    if not {"e", "f"} & names:
        if plain:
            plain = plain[1:]
        elif after:  # `git grep -- PATTERN [REV…] [-- PATH…]`
            rest = after[1:]
            cut = rest.index("--") if "--" in rest else len(rest)
            plain, after = rest[:cut], rest[cut + 1 :] if "--" in rest else None
        else:
            return None  # no pattern: only its usage
    out = GitPrint(search=True, untracked=_any_of(names, _GIT_GREP_UNTRACKED))
    return _limit(out, plain, after, exists, unknown, plain_too=True)


def _limit(
    out: GitPrint,
    plain: list[str],
    after: list[str] | None,
    exists: Callable[[str], bool],
    unknown: frozenset[str],
    *,
    plain_too: bool,
    show: bool = False,
) -> GitPrint | None:
    """Puts in the paths that the arguments limit the command to."""
    paths, objects = list(after or []), []
    for a in plain:
        if a in unknown:
            objects.append(a)
            out.whole = out.whole or after is None  # it may be a path, too
        elif after is None and (
            a.startswith((":(", ":!", ":^"))
            or exists(a)
            or (_WILD.search(a) and not set(a) & set(":{^@"))
        ):
            paths.append(a)
        else:
            objects.append(a)
    blobs = [None if a in unknown else _blob(a) for a in objects]
    if show and blobs and None not in blobs and not paths:
        return None  # files, which git_files() looks at, or the names in a folder
    if not plain_too:
        paths = list(after or [])
    trees = [b for b in blobs if b is not None]
    if trees and not show:  # two folders of older states: paths are seen from there
        out.whole = out.whole or len(trees) < len(blobs)
        out.paths = [(b, not b.startswith("./"), True) for b in trees]
        if not paths or any(not exists(p) for p in paths):
            return out
    for p in paths:
        if p in unknown or re.search(r"\{.*,.*\}", p):
            out.whole = True
        else:
            out.pathspec(p)
    return out


def _covers(path: PurePath, pattern: str, literal: bool, *, surely: bool) -> bool:
    """Does the pathspec cover this file? ``surely``: in doubt no, else yes."""
    name = path.as_posix()
    bare = pattern.rstrip("/")
    if bare in ("", ".") or name.startswith(bare + "/") or name == pattern:
        return True
    wild = None if literal else _WILD.search(pattern)
    if wild is None:
        return name == bare and not surely
    if "[" in pattern or "\\" in pattern:  # git reads these in its own way
        return not surely and name.startswith(pattern[: wild.start()])
    return any(
        fnmatchcase(n, pattern)
        for n in (name, *(() if surely else (p.as_posix() for p in path.parents)))
    )


def files_printed(
    g: GitPrint, at: Path, top: Path, tracked: Callable[[], Iterable[str] | None]
) -> list[Path]:
    """The secret-looking files that ``g`` covers: those that are ``tracked`` (paths
    from the top; ``None`` = not known, then those of the working tree), and those
    it names in full, there or not. ``at``: git's folder; ``top``: the repository's.
    :class:`TooMany` as in :func:`files_searched`."""

    def view(path: Path) -> PurePath | None:
        return path.relative_to(top) if path == top or top in path.parents else None

    def place(spec: tuple[str, bool, bool]) -> tuple[str, bool] | None:
        """(pattern from the top, literal?); ``None`` = outside."""
        text, from_top, literal = spec
        p = os.path.normpath(os.path.join(top if from_top else at, text))
        rel = os.path.relpath(p, top)
        slash = "/" if text.endswith("/") else ""
        return None if rel.startswith("..") else (rel + slash, literal)

    here = "." if not g.search else os.path.relpath(at, top)
    placed = [place(s) for s in g.paths]
    everything = g.whole or not placed or None in placed
    # A search without a path is one of git's folder, a patch is of all.
    covered = [(here, True)] if everything else [s for s in placed if s is not None]
    if g.whole and g.search:
        covered = [(".", True)]
    left_out = [s for s in map(place, g.left_out) if s is not None and not g.whole]
    found: set[Path] = set()
    folders: list[Path] = []
    for pattern, literal in covered:
        wild = None if literal else _WILD.search(pattern)
        start = top / (os.path.dirname(pattern[: wild.start()]) if wild else pattern)
        if start.is_dir():
            folders.append(start)
        elif wild is None and is_forbidden(PurePath(pattern)):
            found.add(top / pattern)
    # A path outside the repository makes `git diff` compare any two files.
    listed = None if g.untracked or None in placed else tracked()
    if listed is not None:
        starts = [f.relative_to(top).parts for f in folders] or [()]
        for name in listed:
            rel = PurePath(name)
            if (
                is_forbidden(rel)
                and any(_covers(rel, *s, surely=False) for s in covered)
                and not all(_SKIPPED & {*rel.parts[len(s) : -1]} for s in starts)
            ):
                found.add(top / rel)
        folders = []
    for path in files_searched(Search(rg=False), folders, view):
        rel = path.relative_to(top)
        if any(_covers(rel, *s, surely=False) for s in covered):
            found.add(path)
    return sorted(
        p for p in found if not any(_covers(p.relative_to(top), *s, surely=True) for s in left_out)
    )


def git_without(path: PurePath, at: PurePath) -> str:
    """The pathspec that leaves this file out; both seen from the same folder."""
    parts = path.parts
    n = next((i for i in range(1, len(parts)) if is_forbidden(PurePath(parts[i - 1], "x"))), 0)
    name = os.path.relpath(PurePath(*parts[:n]) if n else path, at)
    literal = ",literal" if _WILD.search(name) else ""
    return shlex.quote(f":(exclude{literal}){name}")


__all__ = [
    "GREPS",
    "GitPrint",
    "Search",
    "TooMany",
    "files_printed",
    "files_searched",
    "git_files",
    "git_without",
    "grep_words",
    "read_git",
    "read_search",
]

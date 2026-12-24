# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a git command that changes a repository would do, read from its words.

The shipped rules allow the local operations (``git add``, ``git commit``,
``git switch``, …). They hold only for the forms this module knows: every command
has the list of its harmless options, and one that is not on it — shortened,
interactive, running a program, throwing work away — asks. So does a form that
would throw away changes in files the line does not name.

:func:`read_write` looks at words only. :func:`published` and :func:`stored` ask git
itself, with queries (``rev-list``, ``ls-files``) that change nothing and run no hook.
"""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path


@dataclass(frozen=True)
class _Opts:
    """The options that change nothing about who decides: ``flags`` and ``values``
    (one letter each, the second kind takes a value), ``longs`` and ``takes``."""

    flags: str
    values: str
    longs: frozenset[str]
    takes: frozenset[str]


def _opts(flags: str = "", values: str = "", longs: str = "", takes: str = "") -> _Opts:
    return _Opts(flags, values, frozenset(longs.split()), frozenset(takes.split()))


_COMMANDS: dict[str, _Opts] = {
    "add": _opts(
        "AunvfN",
        longs="all no-all update dry-run verbose force intent-to-add refresh ignore-errors "
        "ignore-missing ignore-removal no-ignore-removal renormalize sparse chmod",
    ),
    "commit": _opts(
        "aqsoz",
        "mFC",
        "all quiet signoff no-signoff only amend no-edit allow-empty dry-run short branch "
        "porcelain long null status no-status reset-author untracked-files",
        "message file reuse-message fixup squash trailer cleanup",
    ),
    "switch": _opts(
        "dqt", "c", "detach quiet track no-track guess no-guess progress no-progress", "create"
    ),
    "checkout": _opts(
        "dqt",
        "b",
        "detach quiet track no-track guess no-guess progress no-progress ours theirs",
    ),
    "restore": _opts(
        "SWq", "s", "staged worktree quiet progress no-progress ours theirs", "source"
    ),
    "merge": _opts(
        "nqv",
        "mXF",
        "ff no-ff ff-only squash no-squash commit no-commit stat no-stat quiet verbose no-edit "
        "log no-log signoff no-signoff allow-unrelated-histories abort continue quit",
        "message file strategy-option into-name",
    ),
    "rebase": _opts(
        "nqvm",
        "X",
        "merge continue skip abort quit quiet verbose stat no-stat keep-empty no-keep-empty "
        "fork-point no-fork-point no-autosquash no-autostash no-update-refs",
        "onto strategy-option",
    ),
    "cherry-pick": _opts(
        "nxs",
        "mX",
        "no-commit signoff ff allow-empty keep-redundant-commits continue skip abort quit",
        "mainline strategy-option",
    ),
    "revert": _opts(
        "ns",
        "mX",
        "no-commit no-edit signoff reference continue skip abort quit",
        "mainline strategy-option",
    ),
    "tag": _opts(
        "alin0123456789",
        "mF",
        "annotate list ignore-case column no-column omit-empty contains no-contains merged "
        "no-merged points-at color",
        "message file sort format cleanup",
    ),
    "stash": _opts(
        "qkuS",
        "m",
        "quiet keep-index no-keep-index include-untracked no-include-untracked staged index",
        "message",
    ),
    "mv": _opts("nvk", longs="dry-run verbose sparse"),
    "rm": _opts("rnq", longs="cached dry-run quiet ignore-unmatch sparse"),
    "reset": _opts("qN", longs="soft mixed quiet no-refresh refresh intent-to-add"),
    "init": _opts("q", "b", "quiet", "initial-branch"),
    "worktree": _opts("vz", longs="verbose porcelain"),
    "config": _opts(
        "lz",
        longs="get get-all get-regexp list global system local worktree show-origin show-scope "
        "name-only bool int bool-or-int path expiry-date null all includes no-includes",
        takes="type default",
    ),
}
#: Configuration names whose values can carry credentials.
_KEEPS_SECRETS = re.compile(
    r"url|header|credential|token|password|secret|proxy|askpass|\*", re.IGNORECASE
)
_READS_CONFIG = frozenset({"--get", "--get-all", "--get-regexp", "--list", "-l", "get", "list"})

#: git commands that reach another machine. No shipped rule names one, so they ask.
#: This is the one place that says which they are ("git-network" in agent.yaml): a
#: setting that opens the network to the agent is to be asked here.
GIT_NETWORK = frozenset({"clone", "fetch", "pull", "push", "ls-remote", "submodule"})
_REMOTE_CHANGES = frozenset({"add", "set-url", "update", "prune", "set-head", "show"})

# Others that move HEAD, a branch or a tag, or remove what only a branch or a log
# still holds. A worktree shares all of these with the repository it was made from.
_MOVE_REFS = frozenset(
    [
        "am",
        "bisect",
        "fast-import",
        "filter-branch",
        "gc",
        "maintenance",
        "notes",
        "pack-refs",
        "prune",
        "pull",
        "repack",
        "replace",
        "symbolic-ref",
        "update-ref",
    ]
)
_WHY = {
    **dict.fromkeys(("e", "edit", "i", "interactive", "p", "patch"), "is interactive"),
    **dict.fromkeys(("x", "exec"), "runs commands"),
    **dict.fromkeys(("no-verify",), "skips the repository's hooks"),
    **dict.fromkeys(
        (
            "f",
            "force",
            "hard",
            "keep",
            "discard-changes",
            "d",
            "D",
            "delete",
            "B",
            "C",
            "force-create",
        ),
        "may throw work away",
    ),
}
_LISTS_TAGS = frozenset(
    ["l", "list", "n", "contains", "no-contains", "merged", "no-merged", "points-at"]
)
_WILD = re.compile(r"[*?\[\\]")
#: Variables in front of git that change neither what it does nor who did it.
HARMLESS_VARS = re.compile(r"(?:LC_\w+|LANG|LANGUAGE|TZ|TERM|NO_COLOR|GIT_TRACE\w*)\Z")
#: Those that count when they were set earlier in the line, too.
IDENTITY_VARS = re.compile(r"(?:GIT_(?!TRACE)\w+|EMAIL|SKIP|HUSKY\w*|PRE_COMMIT\w*)\Z")


@dataclass
class GitWrite:
    """What the words of one command say it does."""

    asks: str = ""  # why no shipped rule may allow it
    refs: bool = False  # moves HEAD, a branch, a tag or the stash
    #: Pathspecs whose content it stores; ``[]`` = everything, ``None`` = none.
    adds: list[str] | None = None
    new: bool = False  # … also of files that git does not track yet
    force: bool = False  # … and of ignored ones
    files: list[str] = field(default_factory=list)  # changed or taken away, by name
    folders: bool = False  # a name may be a folder's, with all that is in it
    moves: tuple[list[str], str] | None = None
    reads: list[str] = field(default_factory=list)  # files that become a message
    #: The commits it writes anew, as arguments of ``git rev-list``.
    rewrites: list[str] | None = None


def _read(args: Sequence[str], o: _Opts) -> tuple[dict[str, str], list[str], list[str] | None, str]:
    """(the options with their values, the plain arguments before a ``--``, those after
    it or ``None``, the first option that is not in ``o``)"""
    names, plain, i = dict[str, str](), list[str](), 0
    while i < len(args):
        a = args[i]
        i += 1
        if a == "--":
            return names, plain, list(args[i:]), ""
        if a.startswith("--"):
            name, eq, value = a[2:].partition("=")
            if name in o.takes and not eq and i < len(args):
                value, i = args[i], i + 1
            elif name not in o.longs | o.takes:
                return names, plain, None, a
            names[name] = value
        elif a.startswith("-") and a != "-":
            for j, ch in enumerate(a[1:], 2):
                if ch not in o.flags + o.values:
                    return names, plain, None, f"-{ch}"
                names[ch] = a[j:] if ch in o.values else ""
                if ch in o.values:
                    if not a[j:] and i < len(args):
                        names[ch], i = args[i], i + 1
                    break
        else:
            plain.append(a)
    return names, plain, None, ""


def _vague(spec: str, is_dir: Callable[[str], bool]) -> bool:
    """May this pathspec mean more than one file with this name?"""
    return not spec or spec.startswith(":") or bool(_WILD.search(spec)) or is_dir(spec)


def read_write(
    argv: Sequence[str], exists: Callable[[str], bool], is_dir: Callable[[str], bool]
) -> GitWrite | None:
    """What ``argv`` (``git``, a command, its arguments) changes; ``None`` = it is not
    one of the commands above. The functions tell about a name seen from git's folder."""
    if argv[0] != "git" or len(argv) < 2 or argv[1] not in _COMMANDS:
        return None
    sub, args = argv[1], list(argv[2:])
    verb = ""
    if sub == "stash":
        verb = args.pop(0) if args and not args[0].startswith("-") else "push"
        if verb == "list":
            return None
        if verb not in ("push", "pop", "apply"):
            why = {"drop": "throws a stash away", "clear": "throws every stash away"}
            said = why.get(verb, "is not a form that runs without asking")
            return GitWrite(f"git stash {verb} {said}", refs=verb != "show")
    elif sub == "worktree":
        verb = args.pop(0) if args else ""
        if verb != "list":
            return GitWrite(f"git worktree {verb} changes the worktrees", refs=True)
    elif sub == "config":
        if not args or args[0] not in _READS_CONFIG:
            return GitWrite("git config may change the configuration; read one value with --get")
        if args[0] not in ("--get", "get") or any(_KEEPS_SECRETS.search(a) for a in args[1:]):
            # A token in a remote's address or in a header is part of the configuration.
            return GitWrite("git config would print values that may hold a password or token")
        args = args[1:] if not args[0].startswith("-") else args
    options, plain, after, odd = _read(args, _COMMANDS[sub])
    names = set(options)
    w = GitWrite(reads=[v for n, v in options.items() if n in ("F", "file") and v != "-"])
    if odd:
        name = odd.lstrip("-").partition("=")[0]
        said = _WHY.get(name, "is not an option that runs without asking")
        if sub == "commit":
            said = {"n": _WHY["no-verify"], "v": "prints a patch"}.get(name, said)
        w.asks = f"git {sub} {odd} {said}"
    paths = [*plain, *(after or [])]
    if sub == "add":
        update = bool(names & {"u", "update", "renormalize"})
        w.new, w.force = not update, bool(names & {"f", "force"})
        if paths or update or names & {"A", "all"} or odd:
            w.adds = paths
    elif sub == "commit":
        w.refs = True
        if paths or names & {"a", "all"}:
            w.adds = paths
        if "amend" in names:
            w.rewrites = ["--max-count=1", "HEAD"]
    elif sub == "checkout":
        # `git checkout NAME` is about files when there is one of that name, and
        # `git checkout '*.py'` always.
        spec = bool(plain) and (exists(plain[0]) or _vague(plain[0], lambda _: False))
        if after is not None or spec:
            w.files = paths[1:] if after is not None and plain else paths
        else:
            w.files = plain[1:]
        w.refs = not w.files or bool(names & {"b", "d", "detach", "t", "track"})
    elif sub == "restore":
        if not names & {"S", "staged"} or names & {"W", "worktree"}:
            w.files = paths
    elif sub == "rebase":
        w.refs = True
        if not names & {"continue", "skip", "abort", "quit"}:
            up = plain[0] if plain else "@{upstream}"
            tip = plain[1] if len(plain) > 1 else "HEAD"
            w.rewrites = [tip, "^" + ("@{-1}" if up == "-" else up)]
    elif sub == "tag":
        w.refs = bool(odd) or (bool(paths) and not names & _LISTS_TAGS)
    elif sub == "stash":
        w.refs = True
        if verb == "push" and (odd or names & {"u", "include-untracked"}):
            w.adds, w.new = paths, True
    elif sub == "mv":
        if len(paths) > 1:
            w.moves = (paths[:-1], paths[-1])
    elif sub == "rm":
        w.files, w.folders = paths, True
    elif sub == "reset":
        w.refs = bool(plain) and plain[0] not in ("HEAD", "@") and not exists(plain[0])
        w.refs = w.refs and len(paths) < 2
        if odd:  # `--hard` …: what follows it is not read
            w.refs = any(a not in ("HEAD", "@") for a in args if not a.startswith("-"))
    elif sub == "init":
        w.refs, w.files, w.folders = True, paths, True
    elif sub in ("merge", "cherry-pick", "revert", "switch"):
        w.refs = True
    if w.asks or sub == "init":
        return w
    if sub in ("checkout", "restore") and any(_vague(f, is_dir) for f in w.files):
        w.asks = (
            f"git {sub} would throw away the changes in files it does not name; "
            "name them one by one"
        )
    elif sub == "rm" and any(_vague(f, lambda _: False) for f in w.files):
        w.asks = "git rm with a pattern: name the files or folders"
    return w


def moves_refs(argv: Sequence[str]) -> bool:
    """Is it another command (:func:`read_write` does not know it) that changes what
    all worktrees of a repository share?"""
    sub, rest = argv[1] if len(argv) > 1 else "", argv[2:]
    if sub == "reflog":
        return rest[:1] in (["expire"], ["delete"], ["drop"])
    return sub in _MOVE_REFS and not (sub == "notes" and rest[:1] in ([], ["list"], ["show"]))


def uses_network(argv: Sequence[str]) -> bool:
    if len(argv) < 2:
        return False
    if argv[1] == "remote":
        return bool(_REMOTE_CHANGES & {*argv[2:4]})
    return argv[1] in GIT_NETWORK


# -- what only git knows ---------------------------------------------------------------


def _ask_git(at: Path, args: Sequence[str]) -> str | None:
    """The answer of a git query; ``None`` = it failed."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    env |= {"GIT_OPTIONAL_LOCKS": "0", "GIT_NO_LAZY_FETCH": "1", "GIT_TERMINAL_PROMPT": "0"}
    try:
        r = subprocess.run(
            ["git", "-c", "core.fsmonitor=false", *args],
            cwd=at,
            env=env,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return None if r.returncode else os.fsdecode(r.stdout)


def published(at: Path, commits: Sequence[str]) -> bool:
    """Does a remote-tracking branch hold one of these commits? Not known = yes."""
    own = _ask_git(at, ["rev-list", *commits, "--"])
    new = _ask_git(at, ["rev-list", *commits, "--not", "--remotes", "--"])
    return own is None or own != new


def stored(at: Path, top: Path, w: GitWrite, *, moved: bool) -> tuple[list[str], list[str]] | None:
    """The files (from ``top``) whose content ``w`` stores: those new to git, and the
    tracked ones that changed. ``None`` = not known. ``moved``: files may change before
    it runs, ``.gitignore`` too, so all that could be stored counts."""
    where, specs = (at, w.adds) if w.adds else (top, [])

    def listed(*options: str) -> list[str] | None:
        said = _ask_git(where, ["ls-files", "-z", "--full-name", *options, "--", *specs])
        return None if said is None else [n for n in said.split("\0") if n]

    new: list[str] | None = []
    if w.new:
        new = listed("-o", *([] if w.force or moved else ["--exclude-standard"]))
    old = listed("-c" if moved else "-m")
    return None if new is None or old is None else (new, old)


__all__ = [
    "GIT_NETWORK",
    "GitWrite",
    "moves_refs",
    "published",
    "read_write",
    "stored",
    "uses_network",
]

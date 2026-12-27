# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a git command that changes a repository would do, read from its words.

The shipped rules allow the local operations (``git add``, ``git commit``,
``git switch``, …). They hold only for the forms this module knows: every command
has the list of its harmless options, and one that is not on it — shortened,
interactive, running a program, throwing work away — asks. So does a form that
would throw away changes in files the line does not name.

:func:`read_write` looks at words only. :func:`published`, :func:`stored` and the others
below ask git itself, with queries (``rev-list``, ``ls-files``, …) that change nothing.
They run through :mod:`.gitrun`: no program that the repository's configuration names
runs, and none could see the gateway's credentials.
"""

from __future__ import annotations

import hashlib
import os
import re
import stat
import subprocess
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePath

from llm_gate.agent import searches
from llm_gate.agent.gitrun import run_git
from llm_gate.knowledge.secrets import is_forbidden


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
    "clean": _opts("ndxXq", "e", "dry-run quiet", "exclude"),
    "config": _opts(
        "z",
        longs="get global system local worktree show-origin show-scope "
        "bool int bool-or-int path expiry-date null includes no-includes",
        takes="type default",
    ),
}
#: The configuration names that may be read without asking. Any other value may be a
#: password (``sendemail.smtpPass``), an address with a token in it, or a command.
_PLAIN_CONFIG = re.compile(
    r"user\.(?:name|email)|init\.defaultbranch|branch\..+\.(?:merge|rebase)|remote\..+\.fetch"
    r"|core\.(?:abbrev|autocrlf|bare|eol|filemode|ignorecase|logallrefupdates|precomposeunicode"
    r"|quotepath|repositoryformatversion|safecrlf|symlinks|whitespace)"
    r"|(?:pull|merge)\.ff|pull\.rebase|push\.default|merge\.conflictstyle|color\.ui"
    r"|(?:commit|tag)\.gpgsign|rebase\.auto(?:squash|stash)|diff\.algorithm",
    re.IGNORECASE,
)
#: What ``git tag --format`` may print: not ``raw`` or ``contents``, which show the
#: object itself, and a tag can stand for a file.
_PLAIN_FIELDS = re.compile(
    r"%\((?:refname|objectname|objecttype|creatordate|(?:tagger|author|committer)(?:name|date)?"
    r"|subject|align|end|color|if|then|else)(?::[^()]*)?\)|%%|%[0-9a-f]{2}",
    re.IGNORECASE,
)
_PRINTS_CONFIG = frozenset({"--get-all", "--get-regexp", "--list", "-l", "list"})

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
    tree: bool = False  # brings in files that the line does not name, or an older state
    source: str = ""  # the revision that ``files`` come from, "" = the index
    marked: bool = False  # there is a ``--`` in front of the files
    either: str = ""  # a file's name that git takes for a revision, if there is one
    target: str = ""  # what a tag is given to
    shows: str = ""  # why it may print the content of a file
    #: The one revision whose files a ``git switch`` or ``git merge`` brings in.
    brings: str = ""
    stays: bool = False  # it changes no file, and the index neither
    stash: str | None = None  # the stash whose patch it may print, "" = the last


_STATS = frozenset(["stat", "shortstat", "numstat", "name-only", "name-status", "summary"])
_STASH_SHOW = _opts("puU", longs=f"patch include-untracked only-untracked {' '.join(_STATS)}")


def _read(
    args: Sequence[str], o: _Opts
) -> tuple[list[tuple[str, str]], list[str], list[str] | None, str]:
    """(the options with their values, the plain arguments before a ``--``, those after
    it or ``None``, the first option that is not in ``o``)"""
    names, plain, i = list[tuple[str, str]](), list[str](), 0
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
            names.append((name, value))
        elif a.startswith("-") and a != "-":
            for j, ch in enumerate(a[1:], 2):
                if ch not in o.flags + o.values:
                    return names, plain, None, f"-{ch}"
                value = a[j:] if ch in o.values else ""
                if ch in o.values and not value and i < len(args):
                    value, i = args[i], i + 1
                names.append((ch, value))
                if ch in o.values:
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
        if verb == "show":
            given, plain, after, odd = _read(args, _STASH_SHOW)
            stats = {n for n, _ in given} & _STATS
            which = [*plain, *(after or [])]
            w = GitWrite(stays=True, stash=None if stats and not odd else "".join(which[:1]))
            if odd or len(which) > 1:
                w.asks = f"git stash show {odd or which[1]} is not a form that runs without asking"
            return w
        if verb not in ("push", "pop", "apply"):
            why = {"drop": "throws a stash away", "clear": "throws every stash away"}
            said = why.get(verb, "is not a form that runs without asking")
            return GitWrite(f"git stash {verb} {said}", refs=True)
    elif sub == "worktree":
        verb = args.pop(0) if args else ""
        if verb != "list":
            return GitWrite(f"git worktree {verb} changes the worktrees", refs=True)
    elif sub == "config":
        if args and args[0] in _PRINTS_CONFIG:
            return GitWrite("git config would print values that may hold a password or token")
        verb = args.pop(0) if args and args[0] == "get" else ""
    options, plain, after, odd = _read(args, _COMMANDS[sub])
    names = {n for n, _ in options}
    w = GitWrite(reads=[v for n, v in options if n in ("F", "file") and v != "-"])
    w.marked = after is not None
    if odd:
        name = odd.lstrip("-").partition("=")[0]
        said = _WHY.get(name, "is not an option that runs without asking")
        if sub == "commit":
            said = {"n": _WHY["no-verify"], "v": "prints a patch"}.get(name, said)
        w.asks = f"git {sub} {odd} {said}"
    paths = [*plain, *(after or [])]
    asked = verb == "get" or "get" in names
    if sub == "config" and not asked and (odd or len(paths) != 1):
        w.asks = "git config may change the configuration; read one value with --get"
    elif (
        sub == "config" and not odd and not (len(paths) == 1 and _PLAIN_CONFIG.fullmatch(paths[0]))
    ):
        w.asks = (
            "git config --get may print a password or token; without asking it reads only "
            "names such as user.name, core.autocrlf or branch.NAME.merge"
        )
    if sub == "clean":
        w.stays = not odd and bool(names & {"n", "dry-run"})
        if not w.stays:
            w.asks = "git clean deletes files that git does not know; look at them with -n"
    elif sub == "add":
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
        if plain and (after is not None or w.files != plain):
            w.source = plain[0]
        # A name that is a file's and a branch's switches to the branch.
        w.refs = after is None or not after or bool(names & {"b", "d", "detach", "t", "track"})
        w.either = plain[0] if spec and after is None else ""
        w.tree = bool(plain) and not after and not w.either
        w.stays = not odd and not paths and "b" in names
        w.brings = plain[0] if w.tree and len(paths) == 1 and not odd else ""
    elif sub == "restore":
        if not names & {"S", "staged"} or names & {"W", "worktree"}:
            w.files = paths
        w.source = next((v for n, v in reversed(options) if n in ("s", "source")), "")
    elif sub == "rebase":
        w.refs = True
        if not names & {"continue", "skip", "abort", "quit"}:
            up = plain[0] if plain else "@{upstream}"
            tip = plain[1] if len(plain) > 1 else "HEAD"
            w.rewrites = [tip, "^" + ("@{-1}" if up == "-" else up)]
    elif sub == "tag":
        w.refs = bool(odd) or (bool(paths) and not names & _LISTS_TAGS)
        w.target = paths[1] if w.refs and len(paths) > 1 else ""
        if any(n == "format" and "%" in _PLAIN_FIELDS.sub("", v) for n, v in options):
            w.shows = "git tag --format may print the content of a file"
    elif sub == "stash":
        w.refs = w.tree = True
        if verb == "push" and (odd or names & {"u", "include-untracked"}):
            w.adds, w.new = paths, True
    elif sub == "mv":
        if len(paths) > 1:
            w.moves = (paths[:-1], paths[-1])
    elif sub == "rm":
        w.files, w.folders = paths, True
    elif sub == "reset":
        # Without a `--` the first word may be a revision, also where a file has its name.
        w.refs = bool(plain) and plain[0] not in ("HEAD", "@") and not after
        w.tree = bool(odd)
        if odd:  # `--hard` …: what follows it is not read
            w.refs = any(a not in ("HEAD", "@") for a in args if not a.startswith("-"))
    elif sub == "init":
        w.refs, w.files, w.folders = True, paths, True
    elif sub in ("merge", "cherry-pick", "revert", "switch"):
        w.refs = True
    if sub in ("merge", "rebase", "cherry-pick", "revert"):
        w.tree = True
        ways = [v for n, v in options if n in ("X", "strategy-option")]
        if bad := next((v for v in ways if v not in ("ours", "theirs")), ""):
            w.asks = w.asks or f"git {sub} -X {bad} may put files into other places"
    elif sub == "switch":
        # `git switch -c NAME` stays where it is.
        w.tree = bool(paths) or bool(odd)
        w.stays = not odd and not paths and bool(names & {"c", "create"})
        w.brings = paths[0] if len(paths) == 1 and not odd else ""
    if sub == "merge" and len(paths) == 1 and not odd:
        w.brings = "" if names & {"abort", "continue", "quit"} else paths[0]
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


def shares_refs(argv: Sequence[str], exists: Callable[[str], bool]) -> bool:
    """May this ``git fetch`` or ``git push`` write branches or tags of the repository it
    runs in (``git fetch . HEAD:refs/heads/x``, ``git push . HEAD:x``)?"""
    if len(argv) < 2 or argv[1] not in ("fetch", "push"):
        return False
    args = list(argv[2:])
    plain = [a for a in args if not a.startswith("-")]
    if argv[1] == "push":
        return any(a.startswith((".", "/", "~", "file:")) or exists(a) for a in plain)
    for a in args:
        name, _, value = a.partition("=")
        if a.startswith("--"):
            wide = ("--tags", "--prune-tags", "--stdin", "--refmap", "--update-head-ok", "--all")
            if ":" in value or (len(name) > 2 and any(w.startswith(name) for w in wide)):
                return True
        elif a.startswith("-") and set(a[1:]) & set("tPu"):
            return True
    # The first name may be an address (host:path); a refspec has none before it.
    first = plain[0] if plain else ""
    if ":" in first and not re.match(r"[a-z+]+://|[^\s/:]+@[^\s/:]+:", first):
        return True
    return any(":" in a for a in plain[1:])


def uses_network(argv: Sequence[str]) -> bool:
    if len(argv) < 2:
        return False
    if argv[1] == "remote":
        return bool(_REMOTE_CHANGES & {*argv[2:4]})
    return argv[1] in GIT_NETWORK


# -- what only git knows ---------------------------------------------------------------


def _ask_git(at: Path, args: Sequence[str], **env: str) -> str | None:
    """The answer of a git query; ``None`` = it failed."""
    try:
        r = run_git(at, args, env={"GIT_OPTIONAL_LOCKS": "0", **env}, timeout=20, own_env=False)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    return None if r.returncode else os.fsdecode(r.stdout)


def published(at: Path, commits: Sequence[str]) -> bool:
    """Does a remote-tracking branch hold one of these commits? Not known = yes."""
    own = _ask_git(at, ["rev-list", *commits, "--"])
    new = _ask_git(at, ["rev-list", *commits, "--not", "--remotes", "--"])
    return own is None or own != new


#: git commands that show nothing of what is in a commit: they change files only, or tell
#: names and settings. Every other one is looked at.
NO_HISTORY = frozenset(
    ["", "merge-base", "describe", "name-rev", "remote", "config", "version", "help"]
    + ["ls-files", "check-ignore", "check-attr", "count-objects", "add", "mv", "rm", "init"]
    + ["status", "clean", "commit", "push", "fetch"]
)
#: Options with which git takes commits that no word names.
_ALL_REFS = re.compile(
    r"--(?:all|branches|remotes|tags|glob|reflog|walk-reflogs|alternate-refs|bisect|stdin"
    r"|batch(?:-check|-command|-all-objects)?)(?:=.*)?"
)
#: They list the objects or the commits of all branches.
_LISTS_ALL = frozenset({"for-each-ref", "show-ref", "show-branch", "fsck", "reflog"})
#: Options of ``git log`` and its like whose value is the next word, and no commit.
_TEXT_VALUES = frozenset(
    ["-S", "-G", "--grep", "--author", "--committer", "--grep-reflog", "--since", "--until"]
    + ["--after", "--before", "--date"]
)
_STASH = frozenset({"list", "show", "apply", "pop", "branch"})
_LOGS = frozenset(
    ["log", "show", "diff", "shortlog", "whatchanged", "rev-list", "diff-tree", "diff-index"]
)
#: A field of ``--format`` that tells more than names and dates.
_TELLS_MORE = re.compile(
    r"%\((?!(?:refname|HEAD|objecttype|creatordate|upstream|align|end|color|if|then|else)[:)=])"
)


def other_history(at: Path, argv: Sequence[str], unknown: Collection[str] = ()) -> str:
    """What in this git command, run in ``at``, shows work that did not lead to ``HEAD``:
    another branch, a stash, an earlier state; ``""`` = nothing. Commits that ``HEAD``
    contains are its own, whatever names them. ``unknown``: words that are known only when
    the shell runs."""
    sub, args = argv[1] if len(argv) > 1 else "", list(argv[2:])
    if sub in unknown:
        return f"git {sub}"
    if sub in _LISTS_ALL or (sub == "stash" and args[:1] and args[0] in _STASH):
        return f"git {' '.join(argv[1:3])}" if sub == "stash" else f"git {sub}"
    if sub in ("branch", "tag"):
        for a in args:
            if _TELLS_MORE.search(a):
                return f"{a} (only names and dates)"
            if sub == "tag" and re.match(r"-[afilsv]*n", a):
                return "git tag -n"
        return ""
    if sub in NO_HISTORY or sub == "stash":
        return ""
    options, names = _revisions(sub, args)
    for o in options:
        if _ALL_REFS.fullmatch(o) or (o == "-g" and sub != "grep"):
            return o
        if sub == "cat-file" and o.startswith("--b"):  # --batch…, shortened or not
            return o
        if o in unknown and (sub == "restore" or re.match(r"-[$`]|--[^=]*[$`]", o)):
            return o
    for name in names:
        if name in unknown:
            return f"{name} is not known before the shell runs"
        if bad := _not_in_head(at, "@{-1}" if name == "-" else name):
            return bad
    return ""


def _revisions(sub: str, args: Sequence[str]) -> tuple[list[str], list[str]]:
    """The options of a git command, and the words that it may read as commits."""
    if sub == "grep":
        plain, options = searches.grep_words(args)
        return options, plain
    options, names, i = [], list[str](), 0
    while i < len(args) and args[i] != "--":
        a = args[i]
        i += 1
        if not a.startswith("-") or a == "-":
            names.append(a)
            continue
        options.append(a)
        if sub == "restore":
            # `--source=REV`, `-sREV`, `-WsREV`; after a space it is a word of its own.
            value = a.partition("=")[2] if a[:2] == "--" else a[1:].partition("s")[2]
            names += [value] if value else []
        elif sub in _LOGS and a in _TEXT_VALUES:
            i += 1
    return options, names


def _not_in_head(at: Path, word: str) -> str:
    """The name in ``word`` (``A..B``, ``^A``, ``A:PATH``) of a commit that ``HEAD`` does
    not contain, or of a tree or a file that is not in it now; ``""`` = none."""
    names = [word, *re.split(r"\.{2,3}", word)]
    names += [x for n in names if ":" in n[1:] for x in (n[: n.find(":", 1)], n[: n.rfind(":")])]
    # `A^{tree}` and `A^@` are no commits, and show what is in one.
    names += [re.sub(r"(?:\^(?:@|!|-\d*|\{[^{}]*\}))+\Z", "", n) for n in names]
    for n in dict.fromkeys(names):
        rev = n.lstrip("^")
        if not rev or rev.startswith("-"):
            continue
        tries = [rev]
        if re.fullmatch(r"[0-9a-fA-F]{4,}", rev):  # a short id may be one of several things
            tries += [f"{rev}^{{commit}}", f"{rev}^{{tree}}"]
        for t in tries:
            sha = (_ask_git(at, ["rev-parse", "-q", "--verify", t]) or "").strip()
            if not sha:
                continue
            if is_commit(at, sha):
                if _ask_git(at, ["merge-base", "--is-ancestor", sha, "HEAD"]) is None:
                    return rev
                if t == rev:
                    break  # git reads the plain id as this commit: its tree is not asked for
            # Of `A:PATH` and `A^{tree}` the A is looked at by itself; `:PATH` is the index.
            elif not re.search(r"[:^]", rev) and not _in_tree_of_head(at, sha):
                return rev
    return ""


def _in_tree_of_head(at: Path, sha: str) -> bool:
    """Is this the id of a file or folder of the current commit? (From an older one it is not
    told: reading all of a long history for one word costs too much.)"""
    top = _ask_git(at, ["rev-parse", "HEAD^{tree}"]) or ""
    said = _ask_git(at, ["ls-tree", "-r", "-t", "-z", "--full-tree", "HEAD"]) or ""
    return sha == top.strip() or any(
        row.partition("\t")[0].endswith(f" {sha}") for row in said.split("\0")
    )


def is_commit(at: Path, name: str) -> bool:
    """Is it a commit, or a tag of one? A tag can also be given to a file."""
    if name.startswith("-"):
        return False
    said = _ask_git(at, ["cat-file", "-t", name])
    if said is not None and said.strip() == "tag":
        said = _ask_git(at, ["cat-file", "-t", f"{name}^{{}}"])
    return said is not None and said.strip() == "commit"


def written(at: Path, w: GitWrite) -> list[tuple[str, str]] | None:
    """(mode, path from the top) of every file that a ``git checkout`` or ``git restore``
    of ``w.files`` writes, there now or not. ``None`` = not known."""
    if w.source.startswith("-"):
        return None
    if w.source:
        args = ["ls-tree", "-r", "-z", "--full-name", w.source]
    else:
        args = ["ls-files", "--stage", "-z", "--full-name"]
    said = _ask_git(at, [*args, "--", *w.files])
    if said is None:
        return None
    rows = (row.partition("\t") for row in said.split("\0") if row)
    return [(meta.split(" ")[0], name) for meta, _, name in rows]


def _same(path: Path, blob: str) -> bool:
    """Has the file the content that git stored? Compared here, byte by byte: git itself
    would run the filters."""
    try:
        info = os.lstat(path)
        if stat.S_ISLNK(info.st_mode):
            data = os.fsencode(os.readlink(path))
        elif stat.S_ISREG(info.st_mode) and info.st_size <= 32_000_000:
            data = path.read_bytes()
        else:
            return False
    except OSError:
        return False
    kind = "sha1" if len(blob) == 40 else "sha256"
    return hashlib.new(kind, b"blob %d\0" % len(data) + data).hexdigest() == blob


def stored(
    at: Path, top: Path, w: GitWrite, *, moved: bool, uncovered: bool
) -> tuple[list[str], list[str]] | None:
    """The secret-looking files (from ``top``) whose content ``w`` stores: those new to
    git, and the tracked ones that changed. ``None`` = not known. ``moved``: files may
    change before it runs, so all tracked ones count; ``uncovered``: a ``.gitignore``,
    too, so the ignored ones count as well."""
    where, specs = (at, w.adds) if w.adds else (top, [])

    def listed(*options: str) -> list[str] | None:
        said = _ask_git(where, ["ls-files", "-z", "--full-name", *options, "--", *specs])
        return None if said is None else [n for n in said.split("\0") if n]

    new: list[str] | None = []
    if w.new:
        new = listed("-o", *([] if w.force or uncovered else ["--exclude-standard"]))
    rows = listed("--stage")
    if new is None or rows is None:
        return None
    old = []
    for row in rows:
        meta, _, name = row.partition("\t")
        if is_forbidden(PurePath(name)) and (moved or not _same(top / name, meta.split(" ")[1])):
            old.append(name)
    return [n for n in new if is_forbidden(PurePath(n))], list(dict.fromkeys(old))


def is_tracked(top: Path, name: str) -> bool:
    return bool(_ask_git(top, ["ls-files", "-z", "--", name], GIT_LITERAL_PATHSPECS="1"))


def tracked(top: Path) -> list[str] | None:
    said = _ask_git(top, ["ls-files", "-z"])
    return None if said is None else [n for n in said.split("\0") if n]


def untracked_secrets(top: Path) -> list[str] | None:
    """The secret-looking files that ``git add -A`` would bring in; ``None`` = not known."""
    said = _ask_git(top, ["ls-files", "-z", "-o", "--exclude-standard"])
    if said is None:
        return None
    return [n for n in said.split("\0") if n and is_forbidden(PurePath(n))]


@dataclass
class Brought:
    """What the files of another commit change in the working tree."""

    links: set[str]  # new or changed links and submodules, from the top
    ignores: bool  # may an ignore file leave out less than now?


def _files(said: str | None) -> dict[str, tuple[str, str]] | None:
    """name → (mode, blob) of ``git ls-tree -r -z`` or ``git ls-files --stage -z``."""
    if said is None:
        return None
    out = {}
    for row in said.split("\0"):
        meta, _, name = row.partition("\t")
        if name:
            words = meta.split(" ")
            out[name] = (words[0], words[2] if words[1] in ("blob", "commit") else words[1])
    return out


def _tree(top: Path, rev: str) -> dict[str, tuple[str, str]] | None:
    return _files(_ask_git(top, ["ls-tree", "-r", "-z", "--full-tree", rev]))


def _commit(top: Path, name: str, *, switch: bool, moved: bool) -> str:
    """The commit that ``name`` stands for; ``""`` = not known. ``moved``: HEAD and the
    current branch may be others by then, so only the name of a branch is one."""
    query = ["rev-parse", "--verify", "-q"]
    if name.startswith("-"):
        if name != "-" or not switch or moved:
            return ""
        name = "@{-1}"
    branch = _ask_git(top, [*query, f"refs/heads/{name}^{{commit}}"])
    if switch and branch:
        return branch.strip()
    if moved:
        tag = _ask_git(top, [*query, f"refs/tags/{name}"])
        return branch.strip() if branch and tag is None else ""
    return (_ask_git(top, [*query, f"{name}^{{commit}}"]) or "").strip()


def brought(top: Path, w: GitWrite, sub: str, *, moved: bool) -> Brought | None:
    """What ``git switch``, ``checkout`` or ``merge`` of the revision ``w.brings`` brings
    in. ``None`` = not known, or files that look secret, or links whose place a merge may
    choose. ``moved``: an earlier part of the line moves HEAD."""
    if not w.brings:
        return None
    new = _commit(top, w.brings, switch=sub != "merge", moved=moved)
    here = _files(_ask_git(top, ["ls-files", "--stage", "-z", "--full-name", ":/"]))
    there = _tree(top, new) if new else None
    if here is None or there is None:
        return None
    if any(is_forbidden(PurePath(n)) and n not in here for n in there):
        return None
    odd = {n for n, v in there.items() if v[0] in ("120000", "160000") and here.get(n) != v}
    if sub != "merge":
        return Brought(odd, ignores=True)
    if odd:
        return None
    return Brought(odd, ignores=moved or _merge_uncovers(top, new, there))


def _merge_uncovers(top: Path, new: str, there: dict[str, tuple[str, str]]) -> bool:
    """May the merge of ``new`` leave ignore files that leave out less? Not when that side
    changed none, or only added lines."""
    base = (_ask_git(top, ["merge-base", "HEAD", new]) or "").strip()
    old = _tree(top, base) if base else None
    if old is None:
        return True

    def text(files: dict[str, tuple[str, str]], name: str) -> str | None:
        if name not in files:
            return ""
        mode, blob = files[name]
        return _ask_git(top, ["cat-file", "blob", blob]) if mode.startswith("100") else None

    for name in {n for n in (*old, *there) if PurePath(n).name.casefold() == ".gitignore"}:
        if old.get(name) == there.get(name):
            continue
        a, b = text(old, name), text(there, name)
        if name not in there or a is None or b is None or not ignores_as_much(a, b):
            return True
    return False


def stash_secrets(top: Path, name: str) -> list[str] | None:
    """The secret-looking files that a stash holds; ``None`` = not known."""
    if name.startswith("-"):
        return None
    if not name or name.isdigit():
        name = f"stash@{{{name or 0}}}"
        if not _ask_git(top, ["rev-parse", "--git-dir"]):
            return []  # no repository
        if _ask_git(top, ["for-each-ref", "refs/stash"]) == "":
            return []  # no stash
    said = _ask_git(top, ["rev-parse", "--verify", "-q", f"{name}^{{commit}}"])
    parents = _ask_git(top, ["rev-parse", f"{name}^@"])
    if not said or parents is None:
        return None
    changed = _ask_git(
        top, ["diff-tree", "-r", "-z", "--no-renames", "--name-only", f"{name}^1", said.strip()]
    )
    names = None if changed is None else changed.split("\0")
    if names is not None and len(parents.split()) > 2:  # git stash -u
        extra = _tree(top, f"{name}^3")
        names = None if extra is None else [*names, *extra]
    return None if names is None else [n for n in names if n and is_forbidden(PurePath(n))]


def addresses_hold_secrets(at: Path) -> bool:
    """May ``git remote -v`` print a password or token? Also when it cannot be told."""
    said = _ask_git(at, ["config", "--includes", "-z", "--get-regexp", r"^(remote|url)\..*"])
    if said is None:  # there are none, or git failed
        return bool(_ask_git(at, ["remote"]))
    return any(
        re.search(
            r"://[^/@\s]*:[^/@\s]*@|://[^/@\s]{12,}@|[?&][\w-]*(?:token|key|secret|pass)",
            row,
            re.IGNORECASE,
        )
        for row in said.split("\0")
    )


def unchanged(at: Path, w: GitWrite, name: str) -> list[str]:
    """The files called ``name`` (from the top) that a ``git checkout`` or ``git restore``
    of ``w.files`` leaves as they are now."""
    top = (_ask_git(at, ["rev-parse", "--show-toplevel"]) or "").rstrip("\n")
    if not top or w.source.startswith("-"):
        return []
    rows = (
        _tree(at, w.source)
        if w.source
        else _files(_ask_git(at, ["ls-files", "--stage", "-z", "--full-name", ":/"]))
    )
    return [
        n
        for n, (_, blob) in (rows or {}).items()
        if PurePath(n).name.casefold() == name and _same(Path(top) / n, blob)
    ]


def ignored(at: Path) -> list[str]:
    """What the ignore rules hide in and below ``at``, a whole folder as ``name/``."""
    args = ["ls-files", "-o", "-i", "--exclude-standard", "--directory", "-z"]
    return [n for n in (_ask_git(at, args) or "").split("\0") if n]


def ignores_as_much(old: str, new: str) -> bool:
    """Does an ignore file with the text ``new`` leave out all that ``old`` did? Only when
    every line is still there, in order, and no line that takes something back is new."""

    def rules(text: str) -> list[str]:
        return [x for line in text.splitlines() if (x := line.rstrip()) and x[0] != "#"]

    had = rules(old)
    n = 0
    for line in rules(new):
        if n < len(had) and line == had[n]:
            n += 1
        elif line.lstrip().startswith("!"):
            return False
    return n == len(had)


__all__ = [
    "GIT_NETWORK",
    "Brought",
    "GitWrite",
    "addresses_hold_secrets",
    "brought",
    "ignored",
    "ignores_as_much",
    "is_commit",
    "is_tracked",
    "moves_refs",
    "other_history",
    "published",
    "read_write",
    "shares_refs",
    "stash_secrets",
    "stored",
    "tracked",
    "unchanged",
    "untracked_secrets",
    "uses_network",
    "written",
]

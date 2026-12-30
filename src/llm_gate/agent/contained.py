# SPDX-License-Identifier: AGPL-3.0-or-later
"""Worker commands that no rule allows, run in a sandbox instead of being refused
(``cascade.worker.commands``, docs/CODING-AGENT.md §3).

A worker runs without a person who could be asked, in a worktree made for it. At the
level ``rules`` a command that would ask is refused. The other two run it in the sandbox
of :mod:`llm_gate.eval.sandbox` (on macOS the one of :mod:`.setup_macos`):

* ``contained``: a command **reads or sends, never both**. Without a network it sees the
  system, the tools and the project, and of the rest of the machine what the command line
  names (:func:`named_paths`), without credential stores (:func:`view`). A line that only
  fetches (:func:`fetches`) has the network and sees only the project and the tools, unless
  the project's class closes the web tools.
* ``open``: it reads all files, credential stores too, and has the network.

At both levels it writes in the worktree and in a cache of its own only, files that the rules
protect are read-only, and git shows the commit that is checked out and nothing else
(:meth:`Box._snapshot`): the history of other branches and of earlier attempts is no worker's
business. What a rule allows runs there too: a test runs what the worker wrote, and a
program that only reads finds by a link or a variable what its words do not name. Outside
runs nothing but git where it changes the index or files under git, with all that the
repository could make it start switched off (:mod:`.workgit`). A deny rule still refuses;
only those that keep package installs away are lifted (:meth:`Box.lifted`). What has read outside the project makes the
whole job one for local models (:attr:`.webtools.WebJob.read_outside`).

Who switches it on: the person's own ``agent.yaml``, the option ``--commands``, or, for
``contained``, the list in llm-gate's own state (:func:`trusted`), where ``llm-gate new``
enters what it creates. Nothing in a repository does.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import secrets
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from copy import copy
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, Any

from llm_gate import config, paths
from llm_gate.agent import (
    boxstart,
    gitplaces,
    gitrun,
    packages,
    plainfile,
    setup_macos,
    setup_run,
    setup_writable,
    workgit,
)
from llm_gate.agent.permissions import (
    BY_PROC,
    MATERIAL_RULES,
    PRIVILEGE,
    UNKNOWN_PATH,
    UNREADABLE,
    Decision,
    Policy,
    RuleSet,
    _content_mark,
    _glob_re,
    command_matches,
)
from llm_gate.agent.settings import Settings, user_config_dir
from llm_gate.agent.workgit import repositories
from llm_gate.config import PACKAGE_DEFAULTS, ConfigLoader
from llm_gate.eval import sandbox
from llm_gate.knowledge.secrets import forbidden_dir, is_forbidden, redact

if TYPE_CHECKING:
    from llm_gate.agent.webtools import WebJob

SETTING = "cascade.worker.commands"
LEVELS = ("rules", "contained", "open")
#: In the configuration also this: ``contained`` in the projects of :func:`trusted`.
AUTO = "auto"
#: Who trusted a project, in the list: a person by command, not ``llm-gate new``.
BY_OWNER = "the owner"

_MAX_ENTRIES = 50_000  # files and folders of one named place that are looked at
_MAX_BLOB, _MAX_BLOBS = 20_000_000, 200_000_000  # bytes: one file, all files of git's copy
_MAX_MOUNTS = 2_000  # of one command: bubblewrap takes 9000 arguments
_SPARE = (".vite-temp", ".vite", ".cache", ".tmp", ".vitest-cache")
_INSTALLED = frozenset({"node_modules", "site-packages", ".venv", "venv", "__pycache__", ".tox"})
#: No file in them is looked at where git ignores them (:meth:`Box._folders`).
_NOT_WALKED = _INSTALLED | {".git", "target"}


def configured(cascade: Mapping[str, Any] | None) -> str:
    """The setting, from the ``cascade`` block of ``agent.yaml``."""
    worker = (cascade or {}).get("worker") or {}
    level = str((worker.get("commands") if isinstance(worker, Mapping) else None) or AUTO)
    if level not in (AUTO, *LEVELS):
        raise ValueError(f"{SETTING} is {level!r}, not one of {', '.join((AUTO, *LEVELS))}")
    return level


# -- which projects are trusted ----------------------------------------------------------------


def _trust_file() -> Path:
    return paths.state_root() / "agent" / "trusted-projects.json"


def _entries() -> dict[str, dict[str, Any]]:
    try:
        data = json.loads(_trust_file().read_text(encoding="utf-8"))
        return {str(k): dict(v) for k, v in data.items()}
    except (OSError, ValueError, AttributeError, TypeError):
        return {}


def _place(project: Path) -> tuple[Path, Path] | None:
    """The main checkout of ``project`` and the file with its mark, in git's own folder."""
    main, _ = gitplaces.main_checkout(Path(os.path.realpath(project)))
    git = main / ".git"
    if git.is_symlink() or not git.is_dir() or (git / "llm-gate").is_symlink():
        return None
    return main, git / "llm-gate" / "machine"


def _entry(project: Path) -> dict[str, Any] | None:
    """The word on this very repository. The list is kept by path; the mark in its git
    folder tells it from another repository that came to the same place, since a clone
    brings nothing of that folder and an archive cannot know the mark."""
    if (at := _place(project)) is None:
        return None
    row = _entries().get(str(at[0]))
    try:
        mark = at[1].read_text(encoding="utf-8").strip() if not at[1].is_symlink() else ""
    except (OSError, ValueError):
        return None
    return row if row and mark and row.get("mark") == mark else None


def trusted(project: Path) -> bool:
    row = _entry(project)
    return row is not None and row.get("commands") == "contained"


def level_of(project: Path, setting: str) -> str:
    """The level that ``setting`` means for this project. A no of the person holds."""
    row = _entry(project)
    if row is not None and row.get("commands") == "rules":
        return "rules"
    if setting == AUTO and sys.platform == "darwin" and (row or {}).get("by") != BY_OWNER:
        return "rules"  # not tried there: only where a person asked for it
    if setting == AUTO:
        return "contained" if trusted(project) else "rules"
    return setting


def remember(project: Path, *, by: str, contained: bool = True) -> None:
    """Write the word on ``project`` down, in llm-gate's own state on this machine."""
    if (at := _place(project)) is None:
        raise ValueError(f"{project} has no git repository of its own")
    main, note = at
    mark = secrets.token_hex(16)
    note.parent.mkdir(parents=True, exist_ok=True)
    note.unlink(missing_ok=True)
    note.write_text(mark + "\n", encoding="utf-8")
    rows = {k: v for k, v in _entries().items() if os.path.isdir(k)}
    rows[str(main)] = {
        "mark": mark,
        "by": by,
        "commands": "contained" if contained else "rules",
    }
    file = _trust_file()
    file.parent.mkdir(parents=True, exist_ok=True)
    part = file.with_name(f"{file.name}.{secrets.token_hex(4)}")
    part.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    part.replace(file)


# -- what a command line says ------------------------------------------------------------------

_KEYWORDS = frozenset(
    ["do", "then", "else", "elif", "if", "while", "until", "time", "!", "nohup", "exec", "command"]
    + ["env", "builtin"]
)
_SEPARATORS = re.compile(r"[;&|()\n`{}]|\$\(")
_ASSIGNS = re.compile(r"[A-Za-z_]\w*=")


def _bare(words: list[str]) -> list[str]:
    while words and (words[0] in _KEYWORDS or _ASSIGNS.match(words[0])):
        words = words[1:]
    return words


def _pieces(text: str) -> list[list[str]]:
    """The simple commands of a text that cannot be read with confidence, roughly: too many
    rather than too few."""
    out = (_bare([w.strip("'\"\\") for w in p.split()]) for p in _SEPARATORS.split(text))
    return [p for p in out if p]


def commands_of(d: Decision, command: str) -> list[list[str]]:
    """The words of each command of the line."""
    out = [_bare(list(words)) for words in d.commands]
    unread = any(rule == UNREADABLE for rule, _ in d.needs) or not d.commands
    return [w for w in [*out, *(_pieces(command) if unread else [])] if w]


def fetches(words: Sequence[str]) -> str:
    """``packages`` for a command that installs or fetches packages, ``web`` for one that
    asks any address, ``""`` for all others."""
    if not words:
        return ""
    prog, args = PurePath(words[0]).name, list(words[1:])
    if re.fullmatch(r"python[0-9.]*", prog) and args[:2] == ["-m", "pip"]:
        prog, args = "pip", args[2:]
    plain = [a for a in args if not a.startswith(("-", "+"))]
    one, two = (*plain, "", "")[:2]
    if prog in ("npm", "pnpm"):
        yes = one in ("install", "i", "ci", "add")
    elif prog == "yarn":
        yes = one in ("", "install", "add") and not {"--version", "-v", "--help"} & set(args)
    elif re.fullmatch(r"pip[0-9.]*", prog):
        yes = one == "install"
    elif prog == "uv":
        yes = one in ("sync", "add") or (one == "pip" and two in ("install", "sync"))
        yes = yes and "--offline" not in args
    elif prog == "cargo":
        yes = one in ("fetch", "build", "b", "install") and not {"--offline", "--frozen"} & set(
            args
        )
    elif prog == "go":
        yes = one == "get" or (one == "mod" and two in ("download", "tidy"))
    elif prog in ("flutter", "dart"):
        yes = one == "pub" and two == "get" and "--offline" not in args
    elif prog == "git":
        return "web" if one == "clone" and any(a.startswith("https://") for a in args) else ""
    else:
        return "web" if prog in ("curl", "wget") else ""
    return "packages" if yes else ""


#: What may stand beside a fetch in a line that gets the network.
_BESIDE_FETCH = frozenset({"cd", "mkdir"})


def _builds(words: list[list[str]]) -> bool:
    """Does the line fetch only what is missing for a build? It may do without the network."""
    return all(w[0] == "cargo" for w in words if fetches(w))


_END = r"[^\s'\"`;|&<>(){}$*?\[\]\\,:]*"
_NAMED = re.compile(
    rf"(?:~|\$HOME\b|\$\{{HOME\}})(?:/{_END})?"
    rf"|(?<![\w./~}}$*?\]-])/(?!/){_END}"
    rf"|(?<![\w/.-])(?:[\w.-]+/)*\.\.(?:/{_END})?"
)
_QUOTED = re.compile(r"'([~/][^'\n]*)'|\"((?:[~/]|\$HOME/|\$\{HOME\}/)[^\"\n]*)\"")
_SYSTEM = ("/usr", "/bin", "/sbin", "/lib", "/lib64", "/dev", "/proc", "/sys", "/tmp", "/run")
_SYSTEM_MAC = ("/System", "/Library/Developer", "/private/tmp", "/private/var")


def _under(p: Path, tops: Iterable[str | Path]) -> bool:
    return any(p == Path(t) or Path(t) in p.parents for t in tops)


def named_paths(command: str, root: Path) -> list[Path]:
    """The places outside ``root`` that the command line names and that are there, as it
    names them. Of a pattern the folder that it begins in. Not the system's own programs."""
    home = str(Path.home())
    found: list[str] = []
    for m in _NAMED.finditer(command):
        text = m[0]
        if command[m.end() : m.end() + 1] in tuple("*?[{$"):
            text = text.rpartition("/")[0] or text
        found.append(text)
    found += [m[1] or m[2] for m in _QUOTED.finditer(command)]
    out: dict[Path, None] = {}
    for text in found:
        text = re.sub(r"^(?:~|\$HOME\b|\$\{HOME\})(?=/|\Z)", lambda _m: home, text)
        if text.startswith("~"):
            continue
        p = Path(os.path.normpath(root / text))
        try:
            real = Path(os.path.realpath(p))
            if not real.exists():
                continue
        except (OSError, ValueError):
            continue
        if _under(real, [root, *_SYSTEM, *(_SYSTEM_MAC if sys.platform == "darwin" else ())]):
            continue
        if real in (Path(home), *Path(home).parents) and real != Path(home):
            continue  # `/` and `/home` say nothing about what is wanted
        out[p] = None
    return list(out)


# -- what of the machine it sees ---------------------------------------------------------------


def _private_places() -> list[Path]:
    """Closed to every ``contained`` command, whatever they are called: what llm-gate keeps
    and how it is set up, with the file that has its token."""
    out = [paths.state_root(), user_config_dir(), Path("/etc/llm-gate")]
    out += [r for r in ConfigLoader().roots if not _under(r, ("/usr",)) and r.name != "defaults"]
    if sys.platform == "darwin":
        out.append(Path.home() / "Library")
    return [Path(os.path.realpath(p)) for p in out]


@dataclass
class View:
    """A place that a command may read, and what of it stays closed."""

    top: Path
    folders: list[Path] = field(default_factory=list)
    files: list[Path] = field(default_factory=list)
    shallow: bool = False  # too large to look at: its folders are all closed


def _closed_name(p: Path) -> bool:
    home = Path(os.path.realpath(Path.home()))
    rel = p.relative_to(home) if p == home or home in p.parents else p
    return is_forbidden(rel) or any(forbidden_dir(x) or x == ".git" for x in rel.parts)


def view(top: Path, private: Iterable[Path]) -> View | None:
    """What may be shown of ``top`` (links followed); ``None`` = nothing. Every folder and
    file in it is looked at by its name: those of the secret rules, git's own folders and
    everything that is no plain file (a socket is a way out) stay closed."""
    closed = {*private}
    if _under(top, closed) or _closed_name(top):
        return None
    out = View(top)
    if not top.is_dir():
        return out if top.is_file() else None

    def look(folder: Path, into: list[Path]) -> int:
        n = 0
        try:
            entries = list(os.scandir(folder))
        except OSError:
            return 0
        for e in entries:
            n += 1
            p = folder / e.name
            if e.is_symlink():
                continue  # it leads nowhere unless its end is shown too
            if e.is_dir(follow_symlinks=False):
                shut = forbidden_dir(e.name) or e.name == ".git" or p in closed
                (out.folders if shut else into).append(p)
            elif is_forbidden(PurePath(e.name)) or not e.is_file(follow_symlinks=False):
                out.files.append(p)
        return n

    first: list[Path] = []
    seen = look(top, first)
    shallow = View(top, [*out.folders, *first], list(out.files), True)
    todo = list(first)
    while todo and seen <= _MAX_ENTRIES and len(out.folders) + len(out.files) <= _MAX_MOUNTS // 2:
        seen += look(todo.pop(0), todo)
    if not todo:
        return out
    return shallow if len(shallow.folders) + len(shallow.files) <= _MAX_MOUNTS // 2 else None


@lru_cache(maxsize=4)
def _system_view(private: tuple[Path, ...]) -> tuple[View, ...]:
    found = (view(Path(p), private) for p in ("/etc", "/opt") if os.path.isdir(p))
    return tuple(v for v in found if v is not None)


#: An installation of a language in the home folder is known by this in it.
_KNOWN_BY = {"python": "lib/python3*/os.py", "node": "include/node", "go": "src/runtime"}


def _installation(program: Path, kind: str) -> Path | None:
    """The folder that ``program`` is installed in, when that is one of a language."""
    top = Path(os.path.realpath(program)).parent.parent
    if _under(top, ("/usr", "/opt", "/bin")) or setup_writable.refused(top):
        return None
    return top if any(top.glob(_KNOWN_BY[kind])) else None


def _link_hops(at: Path) -> list[Path]:
    """The places that a link leads through, the last one too: a folder above it may be a
    link, and it then has another name than the real one."""
    out: list[Path] = []
    for _ in range(20):
        if not at.is_symlink():
            break
        at = Path(os.path.normpath(at.parent / os.readlink(at)))
        out.append(at)
    return out


def _toolchains(linked: Iterable[Path]) -> tuple[list[tuple[Path, Path]], list[str]]:
    """Languages in the home folder: (what, where it is seen) and more of ``PATH``. The
    Pythons of the linked environments, and what ``PATH`` finds."""
    seen: dict[tuple[Path, Path], None] = {}
    path: list[str] = []
    for env in linked:
        python = env / "bin" / "python"
        if not python.exists() or (top := _installation(python, "python")) is None:
            continue
        seen[top, top] = None
        # uv links `cpython-3.12-…` to the release that it stands for.
        for hop in _link_hops(python):
            name = hop.parent.parent
            if name != top and os.path.realpath(name) == str(top):
                seen[top, name] = None
    for program, kind in (("node", "node"), ("go", "go")):
        found = shutil.which(program)
        if found and (top := _installation(Path(found), kind)):
            seen[top, top] = None
            path.append(str(top / "bin"))
    rustup = Path(os.environ.get("RUSTUP_HOME") or Path.home() / ".rustup")
    cargo = Path.home() / ".cargo" / "bin"
    if (rustup / "toolchains").is_dir():
        seen[Path(os.path.realpath(rustup)), Path.home() / ".rustup"] = None
        if (cargo / "cargo").exists():
            seen[Path(os.path.realpath(cargo)), cargo] = None
            path.append(str(cargo))
    return list(seen), path


def _crates(root: Path, homes: Sequence[Path]) -> Path | None:
    """Of these folders of cargo the one that has most of what the project's lock names now.
    This only chooses; what is seen of one is what :mod:`.packages` finds."""
    want: set[str] = set()
    for lock in [root / "Cargo.lock", *root.glob("*/Cargo.lock")]:
        try:
            text = plainfile.read_text(root, lock, errors="replace")
        except OSError:
            continue
        rows = re.findall(r'^name = "([^"]+)"\nversion = "([^"]+)"\nsource', text, re.MULTILINE)
        want |= {f"{n}-{v}.crate" for n, v in rows}
        want |= {*re.findall(r'^source = "git\+[^"#]*#([0-9a-f]{7})', text, re.MULTILINE)}
    best: tuple[int, Path] | None = None
    for h in homes:
        if not (h / "registry").is_dir() and not (h / "git").is_dir():
            continue
        there = {p.name for p in (h / "registry" / "cache").glob("*/*.crate")}
        there |= {p.name[:7] for p in (h / "git" / "checkouts").glob("*/*")}
        if best is None or len(want & there) > best[0]:
            best = len(want & there), h
    return best[1] if best else None


def _pub_cache(root: Path, homes: Sequence[Path]) -> Path | None:
    """The same for pub: a command finds packages only in the one cache that it is told."""
    want: set[str] = set()
    for lock in [root / "pubspec.lock", *root.glob("*/pubspec.lock")]:
        text = plainfile.text(root, lock, limit=1_000_000)
        for name, row in re.findall(r"^  ([\w.-]+):\n((?:    .*\n?)+)", text, re.MULTILINE):
            said = dict(re.findall(r"^ +(version|resolved-ref): \"?([^\"\s]+)", row, re.MULTILINE))
            want.add(said.get("resolved-ref") or f"{name}-{said.get('version')}")
    best: tuple[int, Path] | None = None
    for h in homes:
        if not h.is_dir():
            continue
        there = {p.name for p in h.glob("hosted/*/*")}
        there |= {p.name.rpartition("-")[2] for p in (h / "git").glob("*-*")}
        if best is None or len(want & there) > best[0]:
            best = len(want & there), h
    return best[1] if best else None


# -- the settings of cargo and npm in a project ------------------------------------------------

_MAX_SETTINGS = 100_000  # bytes; a larger file is none that a person wrote
#: What says that a credential may stand in such a file. The user of ``ssh://git@…`` is none,
#: and neither is `always-auth`. No part looks at the same text again and again: a command may
#: have written it.
_CREDENTIAL = re.compile(
    r"(?:token|passw(?:or)?d|passphrase|secret|credential|(?:api|access|private)[-_]?key)s?(?![a-z])"
    r"|_auth|authorization|^[ \t]*(?:key[ \t]*=|//[^=\s]*:_)|-----BEGIN"
    r"|://(?!git@)[^/\s\"'@]*@|:[^\s\"'/@:]+@",
    re.IGNORECASE | re.MULTILINE,
)


def _without_settings(name: str) -> str:
    """For the settings of cargo or npm in a project (``x/.cargo/config.toml``, ``x/.npmrc``)
    the path without what makes it look like a secret; ``""`` = another file."""
    p = PurePath(name)
    if p.name == ".npmrc":
        return str(p.with_name("npmrc"))
    if p.parent.name == ".cargo" and p.name in ("config", "config.toml"):
        return str(p.parent.with_name(p.name))
    return ""


# -- the rules of the package ------------------------------------------------------------------


def _own_denies() -> set[str]:
    """The deny rules for commands in the configuration files of this machine and its people:
    all but the one that comes with the package."""
    out: set[str] = set()
    for file in getattr(config.load("agent"), "sources", None) or []:
        if Path(file).parent == PACKAGE_DEFAULTS:
            continue
        data = config._load_yaml(Path(file))
        given = data.get("permissions")
        if isinstance(given, Mapping):
            out |= set(RuleSet.of(given, str(file)).patterns("deny", "bash"))
    return out


# -- one command -------------------------------------------------------------------------------


@dataclass(frozen=True)
class Plan:
    """How one command runs. ``outside``: it may read what is not the project's."""

    command: str
    network: bool = False
    views: tuple[View, ...] = ()
    outside: bool = False
    fetch: str = ""
    note: str = ""
    git: bool = False  # nothing but git commands


#: Where the sandbox itself is the answer: it holds nothing that must not be read.
_OK_RULES = (
    UNREADABLE,
    UNKNOWN_PATH,
    BY_PROC,
    "a linked folder given to a program that may write",
)
_OUTSIDE = "a read outside the project"
_SECRET_RULES = ("a read of a secret file", "a search that would print a secret file")
assert {_OUTSIDE, *_SECRET_RULES} <= MATERIAL_RULES  # their names, as permissions.py has them


@dataclass
class Box:
    """The sandbox of one run's commands."""

    level: str  # contained | open
    policy: Policy
    settings: Settings
    project: Path
    job: WebJob
    cfg: setup_run.SetupConfig
    databases: bool = False
    last: Plan | None = None  # of the command that was looked at last; None = by the rules
    removed: list[str] = field(default_factory=list)  # what the last one left and may not
    stuck: str = ""  # of that, what could not be taken away or looked into
    #: The small repository for each commit that was checked out.
    snapshots: dict[str, Path] = field(default_factory=dict)
    #: Files that the last of them leaves out, for they are large.
    large: list[str] = field(default_factory=list)
    #: Settings of cargo and npm in the project that the last command could not read.
    masked: list[str] = field(default_factory=list)
    left: int = 0  # packages that the lock files name and the last command did not see
    #: The commit that the job started from: its lock files say which packages a command sees.
    base: str = ""
    #: Shared by all runs of the job: not empty = the small repository could not be made, and
    #: nobody waits for that again.
    failed: list[str] = field(default_factory=list)

    def at(self, policy: Policy) -> Box:
        """The same for another run of the job."""
        new = replace(self, policy=policy, last=None, removed=[], stuck="", left=0)
        new.snapshots, new.large, new.masked = {}, [], []
        return new

    @property
    def root(self) -> Path:
        return self.policy.root

    def _beside(self, what: str) -> Path:
        """A folder of this run. It goes away with the worktree (:mod:`.workspace`); that of a
        project itself lies in llm-gate's state, until :meth:`drop`."""
        root = self.root
        if (root / ".git").is_file() and root.parent.name == "worktrees":
            return root.with_name(f"{root.name}.{what}")
        key = hashlib.sha256(os.fsencode(root)).hexdigest()[:16]
        return Path(os.path.realpath(paths.state_root())) / "agent" / "boxes" / f"{key}.{what}"

    @property
    def cache(self) -> Path:
        """Where the commands of this run keep packages."""
        return self._beside("cache")

    @property
    def notes(self) -> Path:
        """What llm-gate itself keeps for this run. No command writes here: one could lead
        our own writes elsewhere by a link."""
        return self._beside("box")

    def drop(self) -> None:
        for d in (self.cache, self.notes):
            shutil.rmtree(d, ignore_errors=True)

    def fetched(self) -> bool:
        """Had a command of the job the network? Then its files may be nobody's we know."""
        return self.job.fetched

    # -- may it?
    def lifted(self) -> list[str]:
        """The shipped deny rules that do not hold here: those of package installs. At
        ``contained`` only the ones for a command that :func:`fetches` knows. One that also
        stands in a configuration file of the person is theirs, and holds."""
        shipped = setup_run.shipped_install_denies() - _own_denies()
        if self.level == "open":
            return sorted(shipped)
        return sorted(p for p in shipped if fetches(p.split()))

    def look(self, command: str, *, private: bool = False) -> tuple[Decision, Plan | None]:
        """The word on a command, and how it runs; ``None`` = not in the sandbox: not at all,
        or as :func:`.workgit.outside_line` writes it. ``private``: the session has read something private."""
        self.last = None
        d = self.policy.check_bash(command, self.root)
        words = commands_of(d, command)
        if d.allowed:
            if any(workgit.changes(w) for w in words):
                try:
                    workgit.outside_line(self.policy, command)
                except workgit.Refused as exc:
                    need = [("a git command that changes something, beside others", "")]
                    return Decision("ask", str(exc), d.parts, "bash", command, need), None
                return d, None
            return self._planned(command, d, words, private, forced=True)
        if d.verdict == "deny":
            if not any(fetches(w) for w in words) and self.level != "open":
                return d, None
            free = copy(self.policy)
            rules = free.base.as_dict()
            gone = set(self.lifted())
            held = [p for p in rules.get("deny", {}).get("bash", []) if p not in gone]
            rules.setdefault("deny", {})["bash"] = held
            free.base = replace(free.base, rules=rules)
            again = free.check_bash(command, self.root)
            if again.verdict == "deny":
                return d, None
            d = again
        if why := self._held(d, words, command):
            return replace(d, verdict="ask" if d.allowed else d.verdict, reason=why), None
        return self._planned(command, d, words, private)

    def _held(self, d: Decision, words: list[list[str]], command: str) -> str:
        """Why the sandbox does not help; ``""`` = it runs there."""
        opened = self.level == "open"
        ok = (*_OK_RULES, _OUTSIDE, *(_SECRET_RULES if opened else ()))
        if not d.allowed and not d.needs:
            return d.reason
        if any(r not in ok and not r.startswith("no allow rule for ") for r, _ in d.needs):
            return d.reason
        if not opened and "looks like a secret file" in d.reason:
            return d.reason
        if any(
            w[0] == "git" and not fetches(w) and not self._allowed(w)
            for w in words
            if ("no allow rule for git", "") in [(r, "") for r, _ in d.needs]
        ):
            return d.reason
        if not any(r == UNREADABLE for r, _ in d.needs):
            return ""
        # The rules could not read it, so what they refuse is looked for in its text.
        gone = set(self.lifted())
        patterns = [
            p
            for verdict in ("deny", "ask")
            for layer, pats in self.policy._layers(verdict, "bash").items()
            for p in pats
            if layer != "base" or p not in gone
        ]
        for name in sorted(self.policy.ask_assignments):
            if re.search(rf"(?<![\w${{]){name}(?!\w)|\$\{{{name}:?=", command):
                return f"it may set {name}, which the rules ask about (ask_assignments)"
        for w in _pieces(command):
            for i in range(len(w)):
                rest = [PurePath(w[i]).name or w[i], *w[i + 1 :]]
                if rest[0] in PRIVILEGE:
                    return f"{rest[0]} runs as another user"
                if hit := next((p for p in patterns if command_matches(p, rest)), ""):
                    return f"it holds {hit!r}, which a rule does not let run"
        return ""

    def _allowed(self, words: list[str]) -> bool:
        return copy(self.policy).check_bash(shlex.join(words), self.root).allowed

    def _planned(
        self,
        command: str,
        d: Decision,
        words: list[list[str]],
        private: bool,
        *,
        forced: bool = False,
    ) -> tuple[Decision, Plan | None]:
        """``forced``: a rule allows it."""
        only_git = bool(words) and all(w[0] in ("git", "cd") for w in words)
        kinds = [k for w in words if (k := fetches(w))]
        unread = not d.commands or any(r == UNREADABLE for r, _ in d.needs)
        # Whatever else is on the line would have the network too, with the project before it.
        alone = not unread and all(fetches(w) or w[0] in _BESIDE_FETCH for w in words)
        writes = "writes only in the worktree, git changes nothing"
        why = self._offline(kinds, private) if kinds and self.level != "open" else ""
        if self.level == "open":
            note = f"[ran open: {writes}]"
            plan = Plan(command, True, (), True, kinds[0] if kinds else "", note)
        elif why and alone and not forced and not _builds(words):
            need = [("network of a worker", "")]
            return Decision("ask", why, d.parts, "bash", command, need), None
        elif kinds and alone and not why:
            lost = named_paths(command, self.root)
            more = "; the files outside the project that it names are not there" if lost else ""
            note = f"[ran contained: network, but only the project's files{more}; {writes}]"
            plan = Plan(
                command, True, (), False, "packages" if "packages" in kinds else "web", note
            )
        else:
            named = [] if self.job.mcp else named_paths(command, self.root)
            private_places = _private_places()
            views, shut = list[View](), list[Path]()
            links = [*self.policy.links.values()]
            named = [p for p in named if not _under(Path(os.path.realpath(p)), links)]
            for p in named:
                v = view(Path(os.path.realpath(p)), private_places)
                if v is None:
                    shut.append(p)
                else:
                    views.append(replace(v, top=v.top))
            more = "".join(f"; {p} is closed" for p in shut[:2])
            if any(v.shallow for v in views):
                more += "; a large folder shows no subfolders, so name the one you need"
            sees = "the project and what the command names" if views else "only the project"
            if kinds:
                more += f"; {why or 'to fetch, use a command that does nothing else'}"
            note = f"[ran contained: no network, sees {sees}{more}; {writes}]"
            plan = Plan(command, False, tuple(views), bool(views), "", note)
        plan = replace(plan, git=only_git)
        self.last = plan
        reason = f"runs {self.level}" + (f" ({d.reason})" if d.reason else "")
        return Decision("allow", reason, d.parts, "bash", command), plan

    def _offline(self, kinds: list[str], private: bool) -> str:
        """Why no command of this job gets the network now; ``""`` = one that fetches does."""
        if self.job.mcp:
            return "the worker of an MCP client gets no network"
        if private or self.job.read_outside or self.job.material:
            return (
                "this job has read something that is not the project's, so no command of it "
                "gets the network any more; go on without it"
            )
        if closed := self._web_closed():
            what = "from an address of your own " if "web" in kinds else ""
            return f"nothing is fetched {what}here: {closed}"
        return ""

    def _web_closed(self) -> str:
        """As for the web tools: a command with the network can send the project, so in a
        private one no command has it. An installer too runs what stands in the project."""
        from llm_gate.agent.webtools import WebSettings, closed_for

        try:
            ws = WebSettings.from_config(self.settings.web)
        except ValueError as exc:
            return str(exc)
        return closed_for(self.project, self.root, self.settings, ws)

    def of_check(self, command: str, folder: str) -> Plan:
        """How a check of the project runs."""
        there = f"cd {shlex.quote(folder)} || exit 1\n" if folder else ""
        return Plan(there + command, network=self.level == "open", outside=self.level == "open")

    # -- the files of the worktree
    def _guarded(self) -> tuple[list[Path], list[Path]]:
        """The files of the worktree that no command may change, and those that it may not
        read either."""
        kept, shut, masked = list[Path](), list[Path](), list[str]()
        policy, root = self.policy, self.root
        rule, unread = self._denied("write"), self._denied("read")
        lost: list[Path] = []
        whole = self._whole()
        for at, entries in self._folders(lost):
            rel = "" if at == root else f"{at.relative_to(root).as_posix()}/"
            all_kept = _under(at, whole)
            for e in entries:
                if e.is_symlink() or e.is_dir(follow_symlinks=False):
                    continue
                p, name = at / e.name, rel + e.name
                if all_kept or (
                    rule.match(name) and policy.check_write(p, link=True).verdict == "deny"
                ):
                    kept.append(p)
                if self._closed(name, unread):
                    shut.append(p)
                    masked += [name] if _without_settings(name) and not unread.match(name) else []
        if lost:
            self.stuck = self._lost(lost)
        self.masked = masked
        return kept, shut

    def _whole(self) -> list[Path]:
        """The folders that a deny rule for ``write`` names themselves: each is closed by one mount,
        in the place of all that is in it. A sandbox takes some thousands of them, and a code
        generator may own more files than that."""
        folders: list[Path] = []
        for name in self._literal("write"):
            at = self.root / name
            if at == self.root or not at.is_dir() or os.path.realpath(at) != str(at):
                continue  # behind a link lies another place
            if self.policy.check_write(at / "x", link=True).verdict == "deny":
                folders.append(at)
        return [d for d in folders if not _under(d.parent, folders)]

    def _folders(self, lost: list[Path]) -> Iterator[tuple[Path, list[os.DirEntry[str]]]]:
        """The folders of the worktree, but for those of installed packages or of a build: by
        their name, and by git, which ignores them and has no file in them."""
        todo, known = [self.root], set[str]()
        while todo:
            maybe: list[str] = []
            for top in todo:
                for at, entries in workgit.folders(top, lost, _NOT_WALKED):
                    yield at, entries
                    maybe += [
                        (at / e.name).relative_to(self.root).as_posix()
                        for e in entries
                        if e.name in _NOT_WALKED - {".git"} and e.is_dir(follow_symlinks=False)
                    ]
            if maybe and not known:
                known = {"", *self._tracked_folders()}
            ignored = workgit.ignored(self.root, [n for n in maybe if n not in known])
            todo = [self.root / n for n in maybe if n not in ignored]

    def _tracked_folders(self) -> set[str]:
        """Every folder that git has a file in, in the commit or in the index."""
        out = set[str]()
        for args in (("ls-tree", "-rz", "--name-only", "HEAD"), ("ls-files", "-z")):
            said = gitrun.run_git(self.root, args).stdout
            for name in os.fsdecode(said).split("\0"):
                folder = name.rpartition("/")[0]
                while folder and folder not in out:
                    out.add(folder)
                    folder = folder.rpartition("/")[0]
        return out

    def _literal(self, kind: str) -> list[str]:
        """The paths of the worktree that such a rule names without a wildcard."""
        return list(dict.fromkeys(g for g in self._globs(kind) if g and not set(g) & set("*?")))

    def _denied(self, kind: str) -> re.Pattern[str]:
        """The files of the worktree that a deny rule for ``read`` or ``write`` names."""
        globs = []
        for g in self._globs(kind):
            body = _glob_re(g).pattern.removesuffix(r"\Z")
            globs.append(body if any(c in g for c in "*?") else f"{body}(?:/.*)?")
        # Not a match of `(?!)`: no rule, no file.
        return re.compile("(?:" + ("|".join(f"(?:{g})" for g in globs) or "(?!)") + r")\Z")

    def _globs(self, kind: str) -> list[str]:
        """The deny rules for ``kind`` that speak of the worktree, relative to it."""
        root, globs = self.root, []
        for pats in self.policy._layers("deny", kind).values():
            for pat in pats:
                g = os.path.expanduser(pat.strip())
                if os.path.isabs(g):
                    if not g.startswith(f"{root}/"):
                        continue
                    g = g[len(str(root)) + 1 :]
                globs.append(g.removeprefix("./").rstrip("/"))
        return globs

    def _closed(self, name: str, unread: re.Pattern[str]) -> bool:
        """May no command read this file of the worktree? ``unread``: :meth:`_denied`."""
        p = self.root / name
        if unread.match(name) and self.policy.check_read(p).verdict == "deny":
            return True
        secret = self.level != "open" and is_forbidden(PurePath(name))
        if not secret or self.policy.check_read(p).allowed:
            return False
        rest = _without_settings(name)
        return not rest or is_forbidden(PurePath(rest)) or not self._plain_settings(name)

    def _plain_settings(self, name: str) -> bool:
        """Does no credential stand in this file of settings, neither on the disk nor in what
        git has of it? One that is not in the commit counts as if one did: it is nobody's
        published file."""
        if "\n" in name:
            return False
        asked = f"HEAD:{name}\n:{name}\n".encode("utf-8", "surrogateescape")
        try:
            data = gitrun.run_git(self.root, ["cat-file", "--batch"], stdin=asked).stdout
        except (OSError, subprocess.SubprocessError):
            return False
        texts = list[str]()
        for _ in range(2):
            head, _, data = data.partition(b"\n")
            words = head.split()
            if len(words) != 3 or words[1] != b"blob":
                return False
            if (size := int(words[2])) > _MAX_SETTINGS:
                return False
            texts.append(data[:size].decode("utf-8", "replace"))
            data = data[size + 1 :]
        try:
            now = plainfile.read_text(self.root, name, errors="replace", limit=_MAX_SETTINGS)
            texts.append(now)
        except FileNotFoundError:
            pass
        except OSError:
            return False
        return not any(_CREDENTIAL.search(t) or redact(t) != t for t in texts)

    def _lost(self, lost: Sequence[Path]) -> str:
        name = lost[0].relative_to(self.root).as_posix()
        return f"{name if len(name) < 200 else name[:200] + '…'} (it cannot be looked into)"

    def marks(self) -> dict[str, str]:
        """The protected files and what is in them, before and after a command."""
        own = {p.relative_to(self.root).as_posix(): _content_mark(p) for p in self._guarded()[0]}
        return {**self.policy.protected_state(), **own}

    # -- the command line
    def _env(self, plan: Plan) -> tuple[dict[str, str], list[tuple[Path, Path]]]:
        """Its environment, and the caches of others that it may read: (what, where)."""
        setup_cache, own = setup_run.cache_dir().resolve(), self.cache
        self.left = 0
        env = {
            **setup_run._sandbox_env(setup_cache, self.cfg),
            "HOME": str(Path.home()),
            "TMPDIR": "/tmp",
            "XDG_CACHE_HOME": str(own / "xdg"),
            "PIP_CACHE_DIR": str(own / "pip"),
            "UV_CACHE_DIR": str(own / "uv"),
            "npm_config_cache": str(own / "npm"),
            "CARGO_HOME": str(own / "cargo"),
            "GOPATH": str(own / "go"),
            "GOFLAGS": "-modcacherw",
            "PIP_NO_INDEX": "0" if plan.network else "1",
            "CARGO_NET_OFFLINE": "false" if plan.network else "true",
            "GIT_OPTIONAL_LOCKS": "0",
        }
        if (own / "pub").is_dir() or plan.fetch:
            env["PUB_CACHE"] = str(own / "pub")
        if plan.network:
            # Of the packages of other projects it sees nothing: it could send them.
            env["GOPROXY"] = "https://proxy.golang.org,direct"
            return env, []
        env |= {"UV_OFFLINE": "1", "UV_NO_SYNC": "1", "npm_config_offline": "true"}
        pubs = [own / "pub", setup_cache / "pub", Path.home() / ".pub-cache"]
        if (pub := _pub_cache(self.root, pubs)) is not None:
            env["PUB_CACHE"] = str(pub)
        homes = [own / "cargo", setup_cache / "cargo", Path.home() / ".cargo"]
        best = _crates(self.root, homes)
        seen = self._packages(best if best != own / "cargo" else None, setup_cache)
        self.left = seen.left
        if seen.cargo is not None:
            # A home of links: cargo's own has the token of the registry in it.
            env["CARGO_HOME"] = str(seen.cargo)
        env["GOPROXY"] = f"file://{seen.go},off" if seen.go is not None else "off"
        env["GOSUMDB"] = "off"
        return env, seen.mounts

    def _packages(self, cargo: Path | None, setup_cache: Path) -> packages.Shown:
        """The packages of others that the lock files of :attr:`base` name."""
        home = Path.home()
        of = "none" if cargo is None else "home" if cargo.parent == home else "setup"
        at = self.notes / f"packages-{self.base or 'none'}-{of}"
        try:
            ready = (at / "shown.json").is_file()
            return packages.shown(
                packages.Named() if ready else packages.named(self.root, self.base),
                at,
                cargo=cargo,
                go=[d / "go/pkg/mod/cache/download" for d in (setup_cache, home)],
                pub=[home / ".pub-cache", setup_cache / "pub"],
                git=setup_run.sandbox_backend() != "sandbox-exec",
            )
        except (OSError, ValueError, subprocess.SubprocessError):
            with suppress(OSError):  # none then, and nobody waits for them again
                at.mkdir(parents=True, exist_ok=True)
                (at / "shown.json").write_text('{"mounts": []}', encoding="utf-8")
            return packages.Shown()

    def _snapshot(self) -> tuple[Path, Path] | None:
        """(a small repository, where git looks for that of this worktree): the commit that is
        checked out and nothing before or beside it, and what is staged now. git in the sandbox
        works on it, read-only: it tells what changed in the worktree, and a build learns its
        version. The content of a file that is closed (:meth:`_closed`) is not in it.
        ``None``: not to be had."""
        if self.failed:
            return None
        try:
            git = Path(os.fsdecode(self._git(self.root, "rev-parse", "--absolute-git-dir")))
            head = os.fsdecode(self._git(self.root, "rev-parse", "--verify", "HEAD"))
            if not (git / "index").is_file():
                return None
        except (OSError, subprocess.SubprocessError):
            return None  # nothing is checked out yet
        try:
            if head not in self.snapshots:
                self.snapshots[head] = self._small_repository(git, head)
            at = self.snapshots[head]
            self._take_index(at, git)
            return at / ".git", Path(os.path.realpath(git))
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            self.failed.append(type(exc).__name__)
            return None

    def _tree(self) -> tuple[set[str], set[str], set[str]]:
        """Of the commit that is checked out: its trees, its files that may be read, and the
        names of the others. Large ones (:attr:`large`) are among these: a copy of them for
        each worktree would take more time and room than git's word on them is worth."""
        unread, trees, files, closed = self._denied("read"), set[str](), set[str](), set[str]()
        rows = os.fsdecode(self._git(self.root, "ls-tree", "-rtzl", "HEAD")).split("\0")
        sizes = dict[str, int]()
        for row in rows:
            said, _, name = row.partition("\t")
            if (n := (*said.split(), "", "", "", "")[3]).isdigit():
                sizes[name] = int(n)
        total, self.large = sum(sizes.values()), []
        for name, size in sorted(sizes.items(), key=lambda x: -x[1]):
            if size <= _MAX_BLOB and total <= _MAX_BLOBS:
                break
            total -= size
            self.large.append(name)
        large = {*self.large}
        for row in rows:
            said, _, name = row.partition("\t")
            _, kind, oid = (*said.split(), "", "", "")[:3]
            if kind == "tree":
                trees.add(oid)
            elif kind == "blob" and (name in large or self._closed(name, unread)):
                closed.add(name)
            elif kind == "blob":
                files.add(oid)
        return trees, files, closed

    def _small_repository(self, git: Path, head: str) -> Path:
        trees, files, closed = self._tree()
        key = hashlib.sha256("\0".join(sorted(closed)).encode("utf-8", "replace")).hexdigest()[:8]
        at = self.notes / f"git-{head}-{key}"
        if at.is_dir():
            return at
        for old in self.notes.glob("git-*"):
            shutil.rmtree(old, ignore_errors=True)
        part = Path(tempfile.mkdtemp(prefix="git-part-", dir=self.notes))
        try:
            kind = os.fsdecode(self._git(self.root, "rev-parse", "--show-object-format"))
            self._git(part, "init", "-q", "--template=", f"--object-format={kind}")
            own = part / ".git"
            top = self._git(self.root, "rev-parse", "HEAD^{tree}")
            self._give(own, {head, os.fsdecode(top), *trees, *files})
            (own / "shallow").write_text(f"{head}\n", encoding="utf-8")
            branch = self._said(self.root, "symbolic-ref", "-q", "HEAD")
            self._git(part, "config", "core.logAllRefUpdates", "false")
            if branch:
                self._git(part, "symbolic-ref", "HEAD", branch)
            self._git(
                part, "update-ref", branch or "--no-deref", *([] if branch else ["HEAD"]), head
            )
            keys = (
                r"^core\.(autocrlf|eol|filemode|ignorecase|precomposeunicode|quotepath|symlinks)$"
            )
            rows = self._said(self.root, "config", "--includes", "-z", "--get-regexp", keys)
            settings = dict(r.partition("\n")[::2] for r in rows.split("\0") if r)
            for name, value in {**settings, "diff.ignoreSubmodules": "all"}.items():
                self._git(part, "config", name, value)
            (own / "info").mkdir(exist_ok=True)
            rules = gitplaces._common(self.root) / "info" / "exclude"
            text = rules.read_text(encoding="utf-8", errors="replace") if rules.is_file() else ""
            links = [re.sub(r"([\\*?\[\] ])", r"\\\1", f"/{n}") for n in self.policy.links]
            (own / "info" / "exclude").write_text("\n".join([text, *links, ""]), encoding="utf-8")
            (part / "closed").write_text("\0".join(sorted(closed)), encoding="utf-8")
            part.rename(at)
            return at
        finally:
            shutil.rmtree(part, ignore_errors=True)

    def _give(self, own: Path, oids: Iterable[str]) -> None:
        """Copy these objects of the project's repository into the small one."""
        packs = own / "objects" / "pack"
        packs.mkdir(parents=True, exist_ok=True)
        wanted = "".join(f"{o}\n" for o in sorted(oids)).encode()
        r = gitrun.run_git(self.root, ["pack-objects", "-q", str(packs / "pack")], stdin=wanted)
        if r.returncode:
            raise subprocess.SubprocessError("git pack-objects")

    def _sizes(self, oids: Iterable[str]) -> dict[str, int]:
        names = "".join(f"{o}\n" for o in sorted(oids)).encode()
        if not names:
            return {}
        args = ["cat-file", "--batch-check=%(objectname) %(objectsize)"]
        said = os.fsdecode(gitrun.run_git(self.root, args, stdin=names).stdout)
        rows = (row.split() for row in said.splitlines())
        return {r[0]: int(r[1]) for r in rows if len(r) == 2 and r[1].isdigit()}

    def _take_index(self, at: Path, git: Path) -> None:
        """Give the small repository the index that the worktree has now, with what is staged
        and with what git knows of the files on the disk, so that it need not read them all."""
        real, note = git / "index", at / "index-of"
        now = real.stat()
        sign = f"{now.st_ino} {now.st_size} {now.st_mtime_ns}"
        if note.is_file() and note.read_text(encoding="utf-8") == sign:
            return
        closed = {n for n in (at / "closed").read_text(encoding="utf-8").split("\0") if n}
        unread, staged = self._denied("read"), dict[str, str]()
        for row in os.fsdecode(self._git(self.root, "ls-files", "--stage", "-z")).split("\0"):
            said, _, name = row.partition("\t")
            mode, oid = (*said.split(), "", "")[:2]
            if not name or mode == "160000":
                continue
            if name in closed or self._closed(name, unread):
                closed.add(name)
            else:
                staged[oid] = name
        new = {*staged} - self._tree()[1]
        for oid, size in self._sizes(new).items():
            if size > _MAX_BLOB:
                new.discard(oid)
                closed.add(staged[oid])
                self.large.append(staged[oid])
        if new:
            self._give(at / ".git", new)
        for shared in git.glob("sharedindex.*"):
            shutil.copy2(shared, at / ".git" / shared.name)
        part = at / ".git" / "index.part"
        shutil.copy2(real, part)
        part.replace(at / ".git" / "index")
        if closed:
            # Else it would look for their content, to compare it.
            names = "\0".join(sorted(closed)).encode("utf-8", "surrogateescape")
            args = ["update-index", "--skip-worktree", "-z", "--stdin"]
            gitrun.run_git(at, args, stdin=names)
        # What changed in the moment when the index was written is told by its time.
        os.utime(at / ".git" / "index", ns=(now.st_atime_ns, now.st_mtime_ns))
        note.write_text(sign, encoding="utf-8")

    @staticmethod
    def _said(at: Path, *args: str) -> str:
        """What git says; ``""`` also where it has nothing to say."""
        return os.fsdecode(gitrun.run_git(at, args).stdout).strip("\n")

    @staticmethod
    def _git(at: Path, *args: str) -> bytes:
        r = gitrun.run_git(at, args)
        if r.returncode:
            raise subprocess.SubprocessError(f"git {args[0]}")
        return r.stdout.rstrip(b"\n")

    @contextmanager
    def started(self, plan: Plan) -> Iterator[tuple[list[str], dict[str, str]]]:
        """The command line for ``plan``, and the environment to start it with. Whatever
        starts one: a line with the network may leave fetched files behind, and one that
        reads outside makes the job local. Afterwards no repository, pipe or socket that it made
        is left."""
        for d in (self.cache, self.notes):
            d.mkdir(parents=True, exist_ok=True)
        self.job.fetched = self.job.fetched or plan.network
        self.job.read_outside = self.job.read_outside or plan.outside
        there, self.removed, self.stuck = workgit.scan(self.root), [], ""
        try:
            with self._line(plan, there.repositories) as line:
                yield line
        finally:
            now = workgit.scan(self.root)
            for p in sorted((now.repositories - there.repositories) | (now.odd - there.odd)):
                name = p.relative_to(self.root).as_posix()
                if workgit.take_away(p):
                    self.removed.append(name)
                else:
                    self.stuck = f"{name} (it cannot be removed)"
            if now.lost:
                self.stuck = self._lost(now.lost)

    @contextmanager
    def _line(
        self, plan: Plan, repos: Iterable[Path]
    ) -> Iterator[tuple[list[str], dict[str, str]]]:
        kept, shut = self._guarded()
        if whole := self._whole():
            kept = [*whole, *(p for p in kept if not _under(p, whole))]
        # Those that were there stay as they are.
        kept += [p.parent if p.name == "HEAD" else p for p in repos]
        env, caches = self._env(plan)
        linked = [Path(os.path.realpath(p)) for p in self.policy.links.values()]
        own = [p for n in ("", "*/", "*/*/") for p in self.root.glob(f"{n}.venv") if p.is_dir()]
        tools, path = _toolchains([*linked, *own])
        tools = [*tools, *caches, *((Path(os.path.realpath(p)), p) for p in self.cfg.dirs())]
        pythons = setup_run.cache_dir().resolve() / "uv-python"  # environments lead there
        if pythons.is_dir():
            tools.append((pythons, pythons))
        # Not for a line with the network: its small repository says who committed.
        notes = () if plan.network and self.level != "open" else (self.notes,)
        tools += [(p, p) for p in (*linked, *notes)]
        for name, real in self.policy.links.items():
            at = self.root / name
            if at.is_symlink() and os.path.realpath(at) == str(real):
                tools += [(real, hop) for hop in _link_hops(at) if not _under(hop, [self.root])]
        # The project's rules know the folder of a link by the path that git's worktree has.
        base = os.environ.get("PATH", os.defpath) if self.level == "open" else self.cfg.path()
        env["PATH"] = ":".join(dict.fromkeys([*path, *base.split(":")]))
        if setup_run.sandbox_backend() == "sandbox-exec":
            with tempfile.TemporaryDirectory(dir=self.cache, ignore_cleanup_errors=True) as t:
                env["TMPDIR"] = str(Path(t).resolve())
                ro = [a for a, _ in tools]
                if plan.git and (small := self._snapshot()) is not None:
                    env |= {"GIT_DIR": str(small[0]), "GIT_WORK_TREE": str(self.root)}
                yield self._macos(plan, env, ro, kept, shut, Path(t).resolve()), dict(os.environ)
            return
        shut_too = "sockets" if plan.network and self.level != "open" else "keys"
        argv = [*starter(shut_too), *self._bwrap(plan, env, tools, kept, shut)]
        yield argv, {"PATH": os.environ.get("PATH", os.defpath)}

    def _bwrap(
        self,
        plan: Plan,
        env: dict[str, str],
        tools: list[tuple[Path, Path]],
        kept: list[Path],
        shut: list[Path],
    ) -> list[str]:
        root, opened = self.root, self.level == "open"
        home = Path(os.path.realpath(Path.home()))
        under: list[str] = []
        if opened:
            under += ["--tmpfs", "/run"]
            for gone in self._history():
                under += ["--tmpfs", str(gone)]
            for sock in _sockets():
                under += ["--ro-bind-try", "/dev/null", str(sock)]
            for name in ("dri", "kfd", *_nvidia()):
                under += ["--dev-bind-try", f"/dev/{name}", f"/dev/{name}"]
        else:
            under += ["--dir", str(home)]
            for v in plan.views:
                under += ["--ro-bind", str(v.top), str(v.top)]
            for v in (*plan.views, *_system_view(tuple(_private_places()))):
                for folder in v.folders:
                    under += ["--tmpfs", str(folder)]
                for file in v.files:
                    under += ["--ro-bind-try", "/dev/null", str(file)]
        # All mounts are at real places, so that what is closed is closed by every name, and
        # another name of a place is a link here too.
        # What the sandbox shows with the links that are in it, and what it covers of that.
        shown = ["/"] if opened else [*(str(v.top) for v in plan.views), *sandbox.SYSTEM_RO]
        covered = [str(f) for v in plan.views for f in v.folders]
        if opened:
            covered = ["/tmp", *map(str, self._history())]
        mounted: list[tuple[Path, Path]] = []
        for what, where in dict.fromkeys((a, _real_home(b)) for a, b in tools):
            linked = os.path.realpath(where) != str(where)
            if linked and _under(where, shown) and not _under(where, covered):
                continue  # nothing can be mounted on a link, and it leads there itself
            under += ["--ro-bind-try", str(what), str(where)]
            mounted.append((what, where))
        for spare in self._spares(mounted):
            under += ["--tmpfs", str(spare)]
        if not opened:
            taken = [*(v.top for v in plan.views), *(_real_home(w) for _, w in tools)]
            for alias, to in _aliases(plan, root, home, taken):
                under += ["--symlink", str(to), str(alias)]
        argv = sandbox.argv(
            root,
            ["/bin/bash", "-c", plan.command],
            env=env,
            cwd=root,
            network=plan.network,
            under=under,
            whole=opened,
        )
        more = ["--ro-bind-try", "/dev/null", "/proc/keys"]
        more += ["--bind", str(self.cache), str(self.cache)]
        # A folder with a protected file in it is a mount itself: it cannot be moved away.
        above = {q for p in (*kept, *shut) for q in p.parents if root in q.parents}
        for folder in sorted(above):
            more += ["--bind", str(folder), str(folder)]
        for p in (root / ".git", root / ".llm-gate", *kept):
            if p.exists():
                more += ["--ro-bind", str(p), str(p)]
        if (root / ".git").is_dir():  # the project itself, not a worktree of it
            more += ["--tmpfs", str(root / ".git")]
        # Not for a line with the network: who committed is no one's business there.
        small = None if plan.network and not opened else self._snapshot()
        if small is not None:
            more += ["--ro-bind", str(small[0]), str(small[1])]
        for p in shut:
            more += ["--ro-bind", "/dev/null", str(p)]
        if plan.network:
            resolv = os.path.realpath("/etc/resolv.conf")
            if resolv.startswith("/run/") and os.path.exists(resolv):
                more += ["--ro-bind", resolv, resolv]
        for sock in setup_run.database_sockets() if self.databases else ():
            more += ["--ro-bind-try", str(sock), str(sock)]
        at = argv.index("--")
        if at + len(more) > 8_500:
            raise OSError(self._too_many(kept, shut))
        return [*argv[:at], *more, *argv[at:]]

    def _spares(self, mounted: Sequence[tuple[Path, Path]]) -> list[Path]:
        """The folders in a linked ``node_modules`` where a build tool keeps what it can make
        again (Vite stops when it cannot write its own settings there). Each is an empty one of
        the command's own: nothing of it stays, and the project's packages stay read-only.
        ``mounted``: (what, where it is seen). The link of a worktree of a worktree leads through
        the other one's, and what is mounted there is a place of its own."""
        found = []
        for real in self.policy.links.values():
            if real.name != "node_modules" or not real.is_dir():
                continue
            for name in _SPARE:
                at = real / name
                with contextlib.suppress(OSError):
                    at.mkdir(exist_ok=True)  # a mount needs its place; the tool makes it too
                if at.is_dir() and not at.is_symlink():
                    found += [where / name for what, where in mounted if what == real]
        return found

    def _too_many(self, kept: Sequence[Path], shut: Sequence[Path]) -> str:
        files = sorted({p.relative_to(self.root).as_posix() for p in (*kept, *shut)})
        said = gitrun.run_git(self.root, ["ls-tree", "-rz", "--name-only", "HEAD"]).stdout
        ours = {*os.fsdecode(said).split("\0")}
        made = [n for n in files if n not in ours]
        what = "that are protected or look like secrets, more than the sandbox can close"
        if len(made) * 2 > len(files):
            return f"the commands of this run made {len(made)} files {what}: {made[0]}, …"
        return f"the project has {len(files)} files {what}: {files[0] if files else ''}, …"

    def _macos(
        self,
        plan: Plan,
        env: dict[str, str],
        ro: list[Path],
        kept: list[Path],
        shut: list[Path],
        tmp: Path,
    ) -> list[str]:
        closed = [*shut]
        for v in plan.views:
            closed += [*v.folders, *v.files]
        opened = self.level == "open"
        named = [v.top for v in plan.views]
        if opened:
            closed += self._history()
            hidden = []
        else:
            hidden = [*_private_places(), Path("/etc/llm-gate"), Path("/srv")]
            closed += [
                p for v in _system_view(tuple(_private_places())) for p in (*v.folders, *v.files)
            ]
        # A folder above a protected file could be moved away with it.
        above = {q for p in (*kept, *shut) for q in p.parents if self.root in q.parents}
        return setup_macos.argv(
            self.root,
            self.cache,
            tmp,
            plan.command,
            ro=[*ro, *named],
            env=env,
            network=plan.network,
            kept=kept,
            closed=closed,
            hidden=hidden,
            fixed=sorted(above),
            whole=opened,
        )

    def _history(self) -> list[Path]:
        """git's folder of the project and what llm-gate keeps of earlier runs: a worker does
        not see other branches or earlier attempts, at any level."""
        out = [paths.state_root() / "agent"]
        try:
            out.append(gitplaces._common(self.root))
        except (OSError, ValueError):
            pass
        return [p for q in out if (p := Path(os.path.realpath(q))).is_dir()]

    def take_back(self, plan: Plan, before: Mapping[str, str]) -> str:
        """An installer writes a lock file where there was none. It is protected, and no
        worker asked for it by name, so it goes again; what the result says about it."""
        if plan.fetch != "packages":
            return ""
        gone = [p for p in self._guarded()[0] if p.relative_to(self.root).as_posix() not in before]
        for p in gone:
            p.unlink()
        names = ", ".join(p.relative_to(self.root).as_posix() for p in gone[:5])
        return f"[taken back, for it is protected: {names}]" if gone else ""

    def said(self) -> str:
        """What the last command left behind and is no longer there, and what git did not
        tell it; ``""`` = nothing."""
        out = []
        if names := ", ".join(self.removed[:5]):
            out.append(f"[removed: no git repository of its own, pipe or socket stays: {names}]")
        command = self.last.command if self.last is not None else ""
        if self.large and re.search(r"\bgit\b", command):
            names = ", ".join(self.large[:5])
            out.append(f"[git has no content of large files here and tells no change: {names}]")
        if names := ", ".join(self.masked[:5]):
            out.append(
                f"[no command can read {names}: a credential may stand there, or git does not have it]"
            )
        if self.left:
            out.append(
                f"[{self.left} packages of the lock files are not there: at most {packages.MOST} "
                "crates and as many packages of pub are shown]"
            )
        return "\n".join(out)

    def ended(self, before: Mapping[str, str]) -> str:
        """After the command: which protected files are others now; ``""`` = none."""
        if self.stuck:
            return f"a command left what may not stay in the worktree: {self.stuck}"
        why = self.policy.broken_rules(before, self.marks())
        return why.replace("git changed", "a command changed", 1)


def starter(what: str) -> list[str]:
    """What stands before ``bwrap`` (:mod:`.boxstart`)."""
    return [sys.executable, "-I", "-S", os.path.abspath(boxstart.__file__), what]


def _real_home(p: Path) -> Path:
    """``p`` with the home folder by its real name: ``/home`` may be a link."""
    home = Path.home()
    return Path(os.path.realpath(home), p.relative_to(home)) if _under(p, [home]) else p


def _aliases(plan: Plan, root: Path, home: Path, taken: Sequence[Path]) -> list[tuple[Path, Path]]:
    """(name, where it leads) of the places that go by another name too: the home folder and
    what the command names. None inside a mount, which has its links, or above one."""
    out: dict[Path, Path] = {}
    named = named_paths(plan.command, root) if plan.views else []
    for p in [Path.home(), *sorted(_real_home(p) for p in named)]:
        real = Path(os.path.realpath(p))
        if p == real or _under(p, [*out, *taken, *_SYSTEM[:8], *sandbox.SYSTEM_RO]):
            continue
        if any(p in t.parents for t in (home, *taken)):
            continue
        out[p] = real
    return list(out.items())


def _nvidia() -> list[str]:
    try:
        return [n for n in os.listdir("/dev") if n.startswith("nvidia")]
    except OSError:
        return []


def _sockets() -> list[Path]:
    """The sockets with a name that programs of this machine listen on, outside the folders
    that a sandbox has of its own: a program behind one works with all rights of the user."""
    out: dict[Path, None] = {}
    try:
        lines = Path("/proc/net/unix").read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    for line in lines[1:]:
        name = line.split(None, 7)[7:]
        if not name or not name[0].startswith("/"):
            continue
        p = Path(os.path.realpath(name[0]))
        try:
            if not _under(p, ("/run", "/tmp", "/dev", "/proc")) and stat.S_ISSOCK(p.stat().st_mode):
                out[p] = None
        except OSError:
            continue
    return list(out)


# -- switching it on ---------------------------------------------------------------------------


@lru_cache(maxsize=4)
def _works(_program: str, backend: str, whole: bool) -> str:
    """Does the sandbox start here? A kernel may refuse the namespaces it needs."""
    with tempfile.TemporaryDirectory(prefix="llm-gate-probe-") as t:
        at = Path(os.path.realpath(t))
        argv = (
            [*starter("sockets"), *sandbox.argv(at, ["/bin/bash", "-c", "true"], whole=whole)]
            if backend == "bwrap"
            else setup_macos.argv(at, at, at, "true", network=False, whole=whole)
        )
        try:
            r = subprocess.run(argv, capture_output=True, timeout=20, check=False)
        except (OSError, subprocess.SubprocessError) as exc:
            return str(exc)
    return "" if r.returncode == 0 else r.stderr.decode("utf-8", "replace").strip()[:200] or "?"


def problem(level: str, cfg: setup_run.SetupConfig, project: Path) -> str:
    """Why no command can be contained here; ``""`` = it can."""
    backend = setup_run.sandbox_backend()
    if not backend:
        need = setup_macos.SANDBOX_EXEC if sys.platform == "darwin" else "bubblewrap (bwrap)"
        return f"{need} is not installed"
    if backend == "bwrap" and os.uname().machine not in boxstart.MACHINES:
        return f"there is no filter for a processor of the kind {os.uname().machine}"
    if why := _works(shutil.which("bwrap") or "", backend, level == "open"):
        return f"the sandbox does not start on this machine: {why}"
    if level == "open":
        return ""
    # What must not be seen is hidden by its place, so it may not lie where all is seen.
    hidden = [Path.home(), paths.state_root(), user_config_dir(), project]
    seen = (
        sandbox.SYSTEM_RO if backend == "bwrap" else ("/usr", "/opt", "/Library", "/Applications")
    )
    for p in (Path(os.path.realpath(h)) for h in hidden):
        if _under(p, seen):
            return f"{p} lies in a folder that every command sees"
        if top := next((d for d in cfg.dirs() if setup_writable.within(p, d.resolve())), None):
            return f"{top} of new.setup.tool_dirs holds {p}"
    return ""


def attach(policy: Policy, settings: Settings, project: Path, asked: str, job: WebJob) -> str:
    """Give ``policy`` the sandbox that the person wants for its worker (``asked``: the option
    ``--commands``, "" = not given). Returns a notice, "" = nothing to say."""
    policy.box_settled = True
    cascade = settings.raw.get("cascade")
    level = asked or configured(cascade)
    if level not in (AUTO, *LEVELS):
        raise ValueError(f"--commands is {level!r}, not one of {', '.join(LEVELS)}")
    if not asked:
        level = level_of(project, level)
    if level == "rules":
        return ""
    said = ""
    if level == "open" and job.mcp:
        # Its result goes to another program, which may be a cloud model's.
        level, said = "contained", f"{SETTING}: open is not for the workers of an MCP client"
    cfg = replace(
        setup_run.SetupConfig.from_config((settings.raw.get("new") or {}).get("setup")),
        sandbox=True,
        pass_env=[],  # for setup commands and generators, never for a worker
    )
    if why := problem(level, cfg, Path(os.path.realpath(project))):
        return f"{SETTING}: {level} is not possible ({why}); commands run by the rules only"
    worker = (cascade or {}).get("worker") or {}
    if setup_run.sandbox_backend() == "sandbox-exec":
        said = f"{said}. " if said else ""
        said += f"{SETTING}: {level} was never tried on a Mac; look at what the commands do"
    policy.box = Box(
        level,
        policy,
        settings,
        project,
        job,
        cfg,
        databases=worker.get("database_sockets") is True,
        base=_commit(project),
    )
    if level == "open":
        more = f". {said}" if said else ""
        return (
            f"{SETTING}: open — commands of the workers read every file, keys too, and have the "
            "network. A task that runs one stays with the local models: no review by Claude" + more
        )
    return said


def _commit(project: Path) -> str:
    """What is checked out in ``project``; ``""`` = nothing yet."""
    try:
        r = gitrun.run_git(project, ["rev-parse", "-q", "--verify", "HEAD^{commit}"])
    except (OSError, subprocess.SubprocessError):
        return ""
    return os.fsdecode(r.stdout).strip() if r.returncode == 0 else ""


def guidance(box: Box | None) -> str:
    """For the system prompt of a worker: what its commands may do beyond the rules."""
    if box is None:
        return ""
    net = (
        "They have the network and see all files of the machine."
        if box.level == "open"
        else "A line that does nothing but fetch packages (npm ci, uv sync, pip install, cargo "
        "fetch) has the network, where the project's class allows it, and sees only the "
        "project; every other one has no network and sees the project "
        "and the places outside that its command line names. After a read outside the project "
        "nothing gets the network."
    )
    return (
        "Commands run in a sandbox here, also those that no rule allows, so shell loops, scripts "
        f"and programs of the project work. {net} They write only in the worktree, not in "
        "protected files. git shows them the worktree against one commit, without its history; git "
        "add, restore, mv and rm need a line of their own, with plain words. A git "
        "repository that a command makes is removed again; the files beside it stay."
    )


#: Said once when a job has read outside the project.
LOCAL_FROM_NOW = (
    "a worker's command could read files that are not the project's, so this job stays with the "
    "local models from there on: Claude neither helps with it nor reviews it"
)

#: Said once when a worker's command had the network.
FETCHED = (
    "contains fetched files, or may: a worker's command had the network, and nobody approved "
    "what it brought; look at the change before you run it outside a sandbox"
)

__all__ = [
    "AUTO",
    "BY_OWNER",
    "FETCHED",
    "LEVELS",
    "LOCAL_FROM_NOW",
    "SETTING",
    "Box",
    "Plan",
    "View",
    "attach",
    "commands_of",
    "configured",
    "fetches",
    "guidance",
    "named_paths",
    "problem",
    "remember",
    "repositories",
    "trusted",
    "view",
]

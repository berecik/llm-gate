# SPDX-License-Identifier: AGPL-3.0-or-later
"""Commands that own folders (``generators`` of a module's specification,
docs/NEW-PROJECT.md §9): what one may say, and which folders one may own.

A framework with a code generator rewrites whole folders outside the new module. No model
may write there, and the names of the files are not known in advance, so a patch is the
wrong tool: the person approves the *command* and its folders. llm-gate then checks where
the command wrote (:meth:`.addmodule.AddGenerator.run_tree`), not what. A generated file that lies
among the project's own files is owned alone (``owns_files``), not with its folder.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import unicodedata
from collections.abc import Container, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Any

from llm_gate.agent import plainfile, shellparse, starts
from llm_gate.agent.judgekit import _RUNNER_NAMES
from llm_gate.agent.permissions import KEPT, Policy
from llm_gate.agent.spec import SetupStep, SpecError, _id, _items, _path, _text, _texts, _unique
from llm_gate.agent.webtext import one_line, visible
from llm_gate.agent.workspace import git
from llm_gate.knowledge.secrets import is_forbidden

#: When one runs. ``before_setup``: in the setup stage too, ahead of the setup commands (a
#: scaffold whose folder they install into).
WHEN = ("before_setup", "setup", "after_build")
_DEFAULT_WHEN = ("setup", "after_build")
#: ``network: database``: the sockets of local database servers and never the network.
DATABASE = "database"
#: Files at the root that llm-gate itself writes a section in.
_SHARED = frozenset({"makefile", "gnumakefile", "readme.md", "agents.md"})
#: Installed packages in an owned folder are not the project's own files.
_INSTALLED = frozenset({".venv", "node_modules", ".dart_tool", "__pycache__"})
#: Folders whose files run on this machine or on a server without anybody calling them, and
#: folders of installed packages.
_NEVER = frozenset({".venv", "venv", "node_modules", ".github", ".circleci", ".husky", ".githooks"})
_HOOKS = frozenset({".husky", ".githooks"})
_TESTS = re.compile(
    r"(?:^|/)(?:tests?|__tests__|specs?)/|(?:^|/)(?:test_[^/]*|conftest)\.py$|"
    r"(?:_test|_spec|\.test|\.spec)\.\w+$",
    re.IGNORECASE,
)
#: Files that decide what is checked, or what git sees: no command owns one of them alone.
_STEERS = re.compile(
    r"\.git\w+|(?:gnu)?makefile|.*\.mk|\.?justfile|taskfile\.ya?ml|pyproject\.toml|setup\.(?:cfg|py)"
    r"|tox\.ini|\.?pytest\.ini|conftest\.py|\.?mypy\.ini|\.?ruff\.toml|package\.json|cargo\.toml"
    r"|go\.mod|pubspec\.yaml|(?:package-lock|npm-shrinkwrap)\.json|pnpm-lock\.yaml|bun\.lockb?"
    r"|go\.sum|[\w-]+\.lock"
    # tests, types and lint
    r"|.*\.config\.[\w.]+|vitest\.workspace\.\w+|[tj]sconfig[\w.-]*\.json"
    r"|(?:jest|vitest)[.-]setup\..*|setuptests\..*|jest\.preset\..*|(?:karma|wdio|protractor)\.conf\..*"
    r"|cypress\.json|mocha\.opts|phpunit\.xml(?:\.dist)?|phpstan\.neon(?:\.dist)?|oxlint(?:rc)?\.json"
    r"|pylintrc|dprint\.json"
    r"|pytest\.toml|noxfile\.py|pyrightconfig\.json|biome\.jsonc?|deno\.jsonc?|(?:turbo|nx)\.json"
    r"|(?:clippy|rustfmt)\.toml|analysis_options\.yaml"
    # loaded before the program that was asked for
    r"|.*\.pth|build\.rs|manage\.py|hatch_build\.py"
    # CI and hooks
    r"|(?:bitbucket-pipelines|buildspec|cloudbuild|appveyor)\.ya?ml|jenkinsfile.*|azure-pipelines.*\.ya?ml|lefthook.*\.(?:ya?ml|toml|json)"
    # builds and what is installed
    r"|makefile\..*|cmakelists\.txt|.*\.cmake|.*\.gradle(?:\.kts)?|gradle\.properties"
    r"|gradlew(?:\.bat)?|gradle-wrapper\..*|pom\.xml|go\.work|gemfile|rakefile|pnpm-workspace\.yaml"
    r"|rust-toolchain(?:\.toml)?|mise\.toml|(?:[\w.-]*[_-])?(?:requirements|constraints)[\w.-]*\.(?:txt|in)"
    r"|(?:.*\.)?(?:docker|container)file.*|(?:docker-)?compose[\w.-]*\.ya?ml"
    r"|taskfile\.dist\.ya?ml|gulpfile\..*|gruntfile\..*|meson\.build|build(?:\.bazel)?"
    r"|workspace(?:\.bazel)?|module\.bazel|configure|podfile|fastfile|artisan|procfile"
    r"|(?:angular|lerna|rush)\.json|(?:bunfig|uv|hatch)\.toml|pipfile|.*\.versions\.toml"
    # what agents are told
    r"|(?:agents|claude|gemini)(?:\.\w+)?\.md|copilot-instructions\.md"
)
#: Scripts that somebody may start, by their name or their folder.
_SCRIPTS = re.compile(
    r"\.(?:sh|bash|zsh|fish|ps1|bat|cmd|py|rb|pl|mjs|cjs)$|(?:^|/)(?:bin|scripts?|tools?)/",
    re.IGNORECASE,
)
_WHY = 600  # characters of a reason that are shown
_HEAD = 4096  # bytes in which the first three lines are looked for
_SHOWN = 5


@dataclass
class TreeGenerator:
    """One command and the folders that only it writes. ``approved``: ``True`` and ``False``
    are the person's word, ``None`` = nobody was asked. A file cannot say it."""

    id: str
    command: str
    cwd: str = "."
    owns: list[str] = field(default_factory=list)
    check: str = ""  # exits 0 when the folders are current
    when: list[str] = field(default_factory=lambda: list(_DEFAULT_WHEN))
    #: ``True``: also after the build, and for the check. :data:`DATABASE` is true as a word,
    #: so nothing asks this field: :attr:`online` and :attr:`databases` do.
    network: bool | str = False
    why: str = ""
    approved: bool | None = None
    owns_files: list[str] = field(default_factory=list)  # single files, beside the folders
    #: Folders for its build output, which git ignores: in no change, and not taken back.
    scratch: list[str] = field(default_factory=list)

    @property
    def online(self) -> bool:
        return self.network is True

    @property
    def databases(self) -> bool:
        return self.network == DATABASE

    @property
    def passed_late(self) -> bool:
        """Does a line of it get the variables of ``new.setup.pass_env`` after the build?"""
        return (self.online or self.databases) and ("after_build" in self.when or bool(self.check))

    @property
    def passed(self) -> bool:
        """… or at any time? As :func:`.sandbox_call` hands them on."""
        return self.passed_late or any(w != "after_build" for w in self.when)

    def step(self) -> SetupStep:
        return SetupStep(self.command, self.cwd, self.why)

    def steps(self) -> list[SetupStep]:
        """Every command line that a yes allows."""
        return [self.step(), *([SetupStep(self.check, self.cwd)] if self.check else [])]

    def same(self, other: TreeGenerator) -> bool:
        return replace(self, approved=None) == replace(other, approved=None)

    def owner_of(self, path: str) -> bool:
        return path in self.owns_files or any(path.startswith(f"{o}/") for o in self.owns)

    @property
    def everything(self) -> list[str]:
        return [*self.owns, *self.owns_files]

    @property
    def is_script(self) -> bool:
        """Do its lines have the form of :mod:`.starts`?"""
        return all(script_of(s.command) for s in self.steps())

    @property
    def folders(self) -> str:
        """All that it owns; a folder ends with a slash."""
        return ", ".join([*(f"{o}/" for o in self.owns), *self.owns_files])

    @property
    def status(self) -> str:
        return {True: "approved", False: "refused", None: "not approved"}[self.approved]

    def as_dict(self) -> dict[str, Any]:
        """Every field. ``scratch`` only when it says something: words, marks and specifications
        that were stored before there was this key still count."""
        row = asdict(self)
        return row if self.scratch else {k: v for k, v in row.items() if k != "scratch"}

    def mark(self) -> str:
        """Another one for each other definition."""
        said = json.dumps(self.row(), sort_keys=True)
        return hashlib.sha256(said.encode("utf-8", "surrogatepass")).hexdigest()

    def row(self) -> dict[str, Any]:
        """How a plan and a result name it."""
        row = {k: v for k, v in self.as_dict().items() if k != "approved"}
        return row if self.owns_files else {k: v for k, v in row.items() if k != "owns_files"}


def _plain(text: str, where: str) -> str:
    """``text`` when a person sees all of it: no invisible or formatting character."""
    if not text.isprintable() or visible(text) != text:
        raise SpecError(f"{where} must be one line of printable, visible characters")
    return text


def _command(v: Any, where: str) -> str:
    out = _plain(_text(v, where), where)
    # What is shown is what runs: no gap that pushes the rest off the screen.
    out = " ".join(out.split())
    if not out:
        return out
    try:
        parts = shellparse.parse(out)
    except shellparse.ParseError as exc:
        raise SpecError(f"{where} cannot be read: {exc}") from exc
    if len(parts) != 1 or parts[0].redirects or parts[0].after or parts[0].braced:
        raise SpecError(f"{where} must be one command, without shell operators")
    return out


def _folder(v: str, where: str) -> str:
    raw = v.strip()
    if not raw:
        raise SpecError(f"{where}: an empty name")
    out = _path(raw.removesuffix("**") if raw.endswith("/**") else raw, where, dot=False)
    return _plain(out, where)


def _file(v: str, where: str) -> str:
    if not v.strip():
        raise SpecError(f"{where}: an empty name")
    if v.strip().endswith("/"):
        raise SpecError(f"{where}: {v.strip()!r} is a folder; folders go under `owns`")
    return _plain(_path(v.strip(), where, dot=False), where)


def parse(rows: Any, where: str = "generators") -> list[TreeGenerator]:
    """The entries of a specification or a recipe; :class:`SpecError` for what cannot be
    read. An ``approved`` in them is dropped."""
    out = []
    for i, r in enumerate(_items(rows, where, tuple(TreeGenerator.__dataclass_fields__)), 1):
        at = f"{where}[{i}]"
        command = _command(r.get("command"), f"{at}.command")
        if not command:
            raise SpecError(f"{at}.command is missing")
        owns = r.get("owns")
        when = r.get("when")
        words = _texts([when] if isinstance(when, str) else when, f"{at}.when")
        if bad := [w for w in words if w not in WHEN]:
            raise SpecError(f"{at}.when: {bad[0]!r} is not one of {', '.join(WHEN)}")
        network = r.get("network", False)
        if not (isinstance(network, bool) or network == DATABASE):
            raise SpecError(f"{at}.network must be true or false, or the word {DATABASE}")
        single, scratch = r.get("owns_files"), r.get("scratch")
        for key, said in (("owns", owns), ("owns_files", single), ("scratch", scratch)):
            each = said if isinstance(said, list) else [said]
            if any(isinstance(x, str) and not x.strip() for x in each):
                raise SpecError(f"{at}.{key}: an empty name")
        folders = _texts([owns] if isinstance(owns, str) else owns, f"{at}.owns")
        files = _texts([single] if isinstance(single, str) else single, f"{at}.owns_files")
        builds = _texts([scratch] if isinstance(scratch, str) else scratch, f"{at}.scratch")
        out.append(
            TreeGenerator(
                _id(r.get("id") or f"g{i}", f"{at}.id"),
                command,
                _plain(_path(r.get("cwd"), f"{at}.cwd"), f"{at}.cwd"),
                list(dict.fromkeys(_folder(o, f"{at}.owns") for o in folders)),
                _command(r.get("check"), f"{at}.check"),
                [w for w in WHEN if w in words] or list(_DEFAULT_WHEN),
                network,
                _text(r.get("why"), f"{at}.why"),
                owns_files=list(dict.fromkeys(_file(f, f"{at}.owns_files") for f in files)),
                scratch=list(dict.fromkeys(_folder(s, f"{at}.scratch") for s in builds)),
            )
        )
    _unique([g.id for g in out], where)
    return out


# -- what a command line starts --------------------------------------------------------------

_HAD = "A generator must be code that you have already"


def advice(command: str) -> str:
    """What the person does with a line that has another form."""
    return (
        "Put the command in a script, commit it, and name the script: sh tools/gen.sh. The "
        f"script's line: {command}"
    )


def script_of(command: str) -> str:
    """The file that the line runs; ``""`` = it does not have the form of :mod:`.starts`."""
    try:
        return starts.read(command).file
    except starts.NoScript:
        return ""


def agents_code(step: SetupStep, places: Mapping[str, str]) -> str:
    """Why this line is no script that the person has already, by its words alone; ``""`` =
    nothing says so. ``places``: what the agents of this run may write, and how to call it."""
    try:
        file = starts.read(step.command).file
    except starts.NoScript as exc:
        return f"is not of the form `sh FILE …` or `./FILE …` ({exc}). {advice(step.command)}"
    for place, whose in places.items():
        if within(file, place):
            return f"runs {file}, a file that {whose}. {_HAD}"
    return ""


def link_in(root: Path, path: str) -> str:
    """The first part of ``path`` that is a link in ``root``; ``""`` = none. What is written
    through one may land anywhere."""
    at = root
    for part in PurePosixPath(path).parts:
        at = at / part
        if at.is_symlink():
            return at.relative_to(root).as_posix()
    return ""


class Tracked:
    """The files of one commit: the code that the person has."""

    def __init__(self, root: Path, commit: str) -> None:
        self.root = root
        self.files: dict[str, tuple[str, str]] = {}  # plain ones: mode and blob
        self.links: set[str] = set()
        for row in git(root, "ls-tree", "-r", "-z", commit).stdout.split("\0"):
            meta, _, name = row.partition("\t")
            if name:
                mode, kind, blob = meta.split()
                if mode == "120000":
                    self.links.add(name)
                elif kind == "blob":
                    self.files[name] = (mode, blob)

    @classmethod
    def now(cls, root: Path, scripts: Iterable[str]) -> Tracked:
        """The files as a run would take them now, committed or not, without a new object in git.
        Only those of ``scripts`` have their blob."""
        new = cls.__new__(cls)
        new.root, new.files, new.links = root, {}, set()
        for name in git(root, "ls-files", "-coz", "--exclude-standard").stdout.split("\0"):
            at = root / name
            if name and at.is_symlink():
                new.links.add(name)
            elif name and at.is_file():
                new.files[name] = ("100755" if at.stat().st_mode & 0o100 else "100644", "")
        for name in new.files.keys() & set(scripts):
            blob = git(root, "hash-object", "--", name).stdout.strip()
            new.files[name] = (new.files[name][0], blob)
        return new

    def missing(self, step: SetupStep) -> str:
        """Why the script of this line is none that the person has; ``""`` = it is one, or the
        line has another form (:func:`agents_code` says so)."""
        try:
            script = starts.read(step.command)
        except starts.NoScript:
            return ""
        file = script.file
        if file not in self.files:
            return (
                f"runs {file}, which git does not track as a plain file at the commit that the run "
                f"begins with. {_HAD}: commit it and start a new run"
            )
        if not script.program and self.files[file][0] != "100755":
            return f"runs {file}, which is not executable in git: use `sh {file}`, or commit it so"
        if link := link_in(self.root, file):
            return f"runs {file}, which goes through a link ({link})"
        here = PurePosixPath(step.cwd or ".")
        tracked = next(
            (f.as_posix() for f in (here, *here.parents) if f.as_posix() in self.links), ""
        )
        if link := tracked or link_in(self.root, here.as_posix()):
            return f"runs in {here}, which goes through a link ({link})"
        return ""

    def changed(self, file: str) -> bool:
        """Is this file of the commit another one in the folder now?"""
        blob = self.files[file][1]
        try:
            data = plainfile.read_bytes(self.root, file)
        except OSError:
            return True
        made = hashlib.new("sha256" if len(blob) == 64 else "sha1", usedforsecurity=False)
        made.update(b"blob %d\0" % len(data) + data)  # as git names it
        return made.hexdigest() != blob


def similar(a: TreeGenerator, b: TreeGenerator) -> bool:
    """Is one perhaps the other in other words? The same script or line, or a folder that both
    would own."""
    if (script_of(a.command) or a.command) == (script_of(b.command) or b.command):
        return True
    return any(overlap(x, y) for x in a.everything for y in b.everything)


def _plain_name(path: str) -> str:
    """``path`` without case and without letters that only look different: a fullwidth M is
    an M."""
    return unicodedata.normalize("NFKC", path).casefold()


def within(a: str, b: str) -> bool:
    """Is the path ``a`` the path ``b``, or in it? As a disk that ignores case sees it."""
    a, b = _plain_name(a), _plain_name(b)
    return a == b or a.startswith(f"{b}/")


def overlap(a: str, b: str) -> bool:
    return within(a, b) or within(b, a)


# -- which folders ---------------------------------------------------------------------------


def secret_place(path: str) -> bool:
    """Is this file, or a file in this folder, one that llm-gate keeps from everybody?"""
    parts = PurePosixPath(path.lower()).parts
    return any(p.startswith(".env") for p in parts) or any(
        is_forbidden(p) for p in (path, path.lower(), f"{path}/x", f"{path.lower()}/x")
    )


def new_secret(path: str) -> bool:
    """:func:`secret_place`, but not in a folder of installed packages."""
    return secret_place(path) and not _INSTALLED.intersection(PurePosixPath(path).parts)


def name_problem(path: str) -> str:
    """Why no command may own the folder ``path``, by its name alone; ``""`` = it may."""
    parts = list(PurePosixPath(_plain_name(path)).parts)
    if KEPT.intersection(parts):
        return "is in a .git or .llm-gate folder"
    if found := _NEVER.intersection(parts):
        return f"is in {min(found)}/: installed packages, git hooks or CI workflows"
    if parts[0] == "acceptance":
        return "holds the acceptance tests"
    if len(parts) == 1 and parts[0] in _SHARED:
        return "is a file that llm-gate writes a section in"
    if secret_place(path) or secret_place(_plain_name(path)):
        return "is a place for secrets"
    return ""


def file_name_problem(path: str) -> str:
    """Why no command may own the single file ``path``, by its name alone; ``""`` = it may."""
    if why := name_problem(path):
        return why
    plain = PurePosixPath(_plain_name(path))
    if any(p.startswith(".") for p in plain.parts):
        return "is hidden, or in a hidden folder: such files steer tools"
    if _STEERS.fullmatch(plain.name):
        return "decides what is built, checked, installed or told to agents"
    if {plain.name, "/".join(plain.parts[-2:])}.intersection(_RUNNER_NAMES):
        return "would be loaded by Python instead of a package, or before any program"
    return ""


def file_problem(root: Path, path: str, rules: Policy | None = None) -> str:
    """The same by what is there now, and by the rules of the project: a file that they close
    to every write is not opened by a generator."""
    if why := file_name_problem(path):
        return why
    at = root
    for part in PurePosixPath(path).parts:
        if at != root and os.path.lexists(at / ".git"):
            return f"is in another repository ({at.relative_to(root).as_posix()}/)"
        at = at / part
        if at.is_symlink():
            return f"goes through a link ({at.relative_to(root).as_posix()})"
    if (hooks := hooks_folder(root)) and within(path, hooks):
        return f"is in the folder of git hooks ({hooks}, core.hooksPath)"
    if rules is not None:
        seen = rules.root / path
        if "deny" in (rules.check_read(seen).verdict, rules.check_write(seen).verdict):
            return "is closed by your permission rules"
    if at.is_dir():
        return "is a folder, not a file: folders go under `owns`"
    if os.path.lexists(at) and not at.is_file():
        return "is no plain file"
    return ""


def place_problem(root: Path, path: str, rules: Policy | None = None) -> str:
    """The same by what is there now: a link, a file, a repository or a secret in it.
    ``rules``: what the owner's rules keep from being read is a secret as well."""
    if why := name_problem(path):
        return why
    at = root
    for part in PurePosixPath(path).parts:
        at = at / part
        if at.is_symlink():
            return f"goes through a link ({at.relative_to(root).as_posix()})"

    if (hooks := hooks_folder(root)) and overlap(path, hooks):
        return f"is, or holds, the folder of git hooks ({hooks}, core.hooksPath)"

    def closed(name: str) -> bool:
        return rules is not None and rules.check_read(rules.root / name).verdict == "deny"

    if closed(path):
        return "is closed by your permission rules"
    if not at.exists():
        return ""
    if not at.is_dir():
        return "is a file, not a folder: single files go under `owns_files`"
    for folder, dirs, files in os.walk(at):
        here = Path(folder).relative_to(root)
        for name in sorted([*dirs, *files]):
            full = (here / name).as_posix()
            if name.casefold() in KEPT:
                return f"holds {full}"
            if name.casefold() in _HOOKS:
                return f"holds {full}, git hooks"
            if name not in _INSTALLED and (secret_place(full) or closed(full)):
                return f"holds {full}, a place for secrets"
        dirs[:] = [d for d in dirs if d not in _INSTALLED]
    return ""


def scratch_name_problem(path: str, taken: Iterable[tuple[str, str]]) -> str:
    """Why no command may leave its build output in the folder ``path``, by names alone; ``""`` =
    it may. ``taken``: places, and whose they are."""
    if why := name_problem(path):
        return why
    if hit := next(((o, whose) for o, whose in taken if overlap(path, o)), None):
        return f"overlaps {hit[0]}, and {hit[0]} belongs to {hit[1]}"
    return ""


def places_of(generators: Iterable[TreeGenerator]) -> list[tuple[str, str]]:
    """What they own, and whose it is."""
    return [(o, f"the generator {g.id}") for g in generators for o in g.everything]


def ignored(root: Path, folder: str) -> bool:
    """Does git ignore what is in ``folder``, also when it tracks something there?"""
    args = ("check-ignore", "-q", "--no-index", "--", f"{folder}/x")
    return git(root, *args, check=False).returncode == 0


def scratch_problem(
    root: Path,
    path: str,
    tracked: Tracked,
    taken: Iterable[tuple[str, str]],
    rules: Policy | None = None,
) -> str:
    """The same by what is there now: a link, a file, or what git would have in a change."""
    if why := scratch_name_problem(path, taken):
        return why
    if link := link_in(root, path):
        return f"goes through a link ({link})"
    if (hooks := hooks_folder(root)) and overlap(path, hooks):
        return f"is, or holds, the folder of git hooks ({hooks}, core.hooksPath)"
    if rules is not None and rules.check_read(rules.root / path).verdict == "deny":
        return "is closed by your permission rules"
    if os.path.lexists(root / path) and not (root / path).is_dir():
        return "is a file, not a folder"
    if any(within(n, path) for n in (*tracked.files, *tracked.links)):
        return "cannot be scratch: git tracks files in it"
    if not ignored(root, path):
        return "cannot be scratch: git does not ignore it, so it would be part of a change"
    return ""


def hooks_folder(root: Path) -> str:
    """``core.hooksPath`` when it is a folder of the project, relative to it."""
    keys = ("config", "--show-scope", "-z", "--type=path", "--get-all", "core.hooksPath")
    cells = git(root, *keys, check=False).stdout.split("\0")
    # llm-gate's own git calls set another one, as a variable.
    said = [v for s, v in zip(cells[::2], cells[1::2], strict=False) if s != "command"]
    if not said or not said[-1]:
        return ""
    real = os.path.realpath(root)
    rel = os.path.relpath(os.path.realpath(os.path.join(real, said[-1])), real)
    return "" if rel == "." or rel.startswith("..") else rel


def marked(root: Path, name: str) -> bool:
    """Do the first lines of this file say that it is generated?"""
    try:
        text = plainfile.read_bytes(root, name)[:_HEAD].decode("utf-8", errors="replace")
    except OSError:
        return False
    head = "\n".join(text.splitlines()[:3]).lower()
    return "generated" in head and bool(re.search(r"do not edit|\bby ", head))


def unmarked(root: Path, folders: Sequence[str]) -> list[str]:
    """The tracked files in ``folders`` that nothing calls generated: neither
    ``linguist-generated`` in ``.gitattributes`` nor their first three lines."""
    if not folders:
        return []
    spec = [f":(top,literal){f}" for f in folders]
    names = [n for n in git(root, "ls-files", "-z", "--", *spec).stdout.split("\0") if n]
    if not names:
        return []
    stdin = b"".join(os.fsencode(n) + b"\0" for n in names)
    r = git(root, "check-attr", "-z", "--stdin", "linguist-generated", stdin=stdin)
    cells = r.stdout.split("\0")
    said = {
        n for n, v in zip(cells[::3], cells[2::3], strict=False) if v.lower() in ("set", "true")
    }
    return [n for n in dict.fromkeys(names) if n not in said and not marked(root, n)]


def looks_like_test(name: str) -> bool:
    return bool(_TESTS.search(name))


def steering(files: Sequence[str]) -> str:
    """A warning about single files that look like tests or scripts, there or not."""
    if not (found := [f for f in files if _TESTS.search(f) or _SCRIPTS.search(f)]):
        return ""
    return (
        f"it would own what looks like a test or a script ({', '.join(found[:_SHOWN])}): this "
        "command could change what judges the work, or what somebody runs later"
    )


def tests_in(root: Path, folders: Sequence[str]) -> str:
    """A warning when git tracks files there that look like tests."""
    if not folders:
        return ""
    spec = [f":(top,literal){f}" for f in folders]
    names = git(root, "ls-files", "-z", "--", *spec).stdout.split("\0")
    if not (found := [n for n in names if _TESTS.search(n)]):
        return ""
    return (
        f"it would own {len(found)} file(s) that look like the project's tests ({found[0]}): this "
        "command could change what judges the work"
    )


def warning(files: Sequence[str]) -> str:
    if not files:
        return ""
    more = ", …" if len(files) > _SHOWN else ""
    return (
        f"{len(files)} tracked files there do not look generated; they may be overwritten: "
        f"{', '.join(files[:_SHOWN])}{more}"
    )


# -- for people and models -------------------------------------------------------------------


def escaped(label: str, text: str) -> list[str]:
    """A letter of another alphabet can look like one of ours."""
    if text.isascii():
        return []
    return [f"  ! {label} has letters beyond ASCII: {text.encode('unicode_escape').decode()}"]


def runs_agents_code(
    g: TreeGenerator, module: str, patches: Iterable[str] = (), places: Iterable[str] = ()
) -> str:
    """The line that says so when it can; ``patches``: ids of the approved ones; ``places``:
    all that agents may write, for a line that names one of them."""
    if "after_build" in g.when or g.check:
        ids = ", ".join(patches)
        more = f" (and in the files of patch {ids})" if ids else ""
        what = "this command" if "after_build" in g.when else "its check"
        return f"After the build {what} may run code that the agents wrote in {module}/{more}"
    said = _plain_name(f"{g.cwd} {g.command}")
    if named := [p for p in places if _plain_name(p) in said]:
        return f"This command may run what is in {named[0]}, which agents write"
    return ""


def scratch_shown(g: TreeGenerator) -> list[str]:
    """What the person is told of its ``scratch``."""
    if not g.scratch:
        return []
    folders = ", ".join(f"{s}/" for s in g.scratch)
    said = (
        f"  This command may also leave build output in: {folders}. git ignores that, so it is in "
        "no change; nobody looks at it and it is not taken back, also when the command fails. "
        "Later runs of the command and the checks of the same task find it there"
    )
    out = [said]
    for s in g.scratch:
        out += escaped("a folder", s)
    return out


def shown(
    g: TreeGenerator,
    module: str,
    *,
    sandbox: bool,
    patches: Iterable[str] = (),
    places: Iterable[str] = (),
    sockets: Iterable[str] = (),
    passed: Sequence[str] = (),
) -> list[str]:
    """What the person says yes or no to. Command, check and folders are whole and as they
    run (:func:`parse` lets nothing invisible through); the reason is a model's, one line.
    ``sockets``: those of the database servers that are here now. ``passed``: the names of the
    variables of ``new.setup.pass_env``."""
    out = [f"Generator {g.id}: [{g.cwd}] {g.command}"]
    out += escaped("the command", g.command) + escaped("its folder", g.cwd)
    folders = ", ".join(f"{o}/" for o in g.owns)
    more = f"the new module's folder {module}/" if module else ""
    if folders:
        folders = f": {folders}" + (f" (and in {more})" if more else "")
    elif more:
        folders = f" {more}"
    if folders:
        out.append(f"  This command may rewrite everything in{folders}")
    if g.owns_files:
        files = ", ".join(g.owns_files)
        out.append(f"  This command may replace each of these single files as a whole: {files}")
    out += scratch_shown(g)
    for o in g.owns:
        out += escaped("a folder", o)
    for o in g.owns_files:
        out += escaped("a file", o)
    online = ", with the network"
    offline = online if g.online else ", without the network"
    if g.databases:
        online = offline = ", without the network, with the databases of this computer"
    if not sandbox:  # then nothing keeps it from the network
        online = offline = ""
    runs = []
    if "before_setup" in g.when:
        runs.append(f"before the setup commands{online}")
    if "setup" in g.when:
        runs.append(f"after the setup commands{online}")
    if "after_build" in g.when:
        runs.append(f"after every build round{offline}")
    out.append(f"  it runs: {'; '.join(runs)}")
    if g.check:
        out.append(f"  its check{offline}: {g.check}")
        out += escaped("its check", g.check)
    if line := runs_agents_code(g, module, patches, places):
        out.append(f"  {line}")
    if passed and g.passed:
        late = ". After the build code that agents wrote can read them" if g.passed_late else ""
        out.append(f"  It gets these variables of your shell: {', '.join(passed)}{late}")
    if g.databases and sandbox:
        found = ", ".join(sockets)
        out.append(
            "  It may read, change and delete what your user can in "
            + (f"these databases: {found}" if found else "the databases of this computer")
        )
        if not found:
            out.append(
                "  no socket of a database server is here now; one over TCP cannot be reached"
            )
        out.append(
            "  llm-gate cannot take back what it does there. A superuser of the server can start "
            "programs outside the sandbox"
        )
        if "after_build" in g.when or g.check:
            out.append("  After the build this holds for code that the agents wrote, too")
    if not sandbox:
        out.append("  new.setup.sandbox is false: it has all of your rights, and the network")
    if g.why:
        out.append(f"  why: {one_line(g.why, _WHY)}")
    return out


def for_agents(generators: Iterable[TreeGenerator], cannot_run: Container[str] = ()) -> str:
    """What judge and builders are told of the approved and the refused ones, and of those
    that ``cannot_run`` (their marks)."""
    generators = list(generators)
    yes = [g for g in generators if g.approved]
    no = [g for g in generators if g.approved is False]
    out = []
    if yes:
        listed = "\n".join(
            f"- {g.folders}: written by `{g.command}`" + (f" ({g.why})" if g.why else "")
            for g in yes
        )
        what = "Folders and files" if any(g.owns_files for g in yes) else "Folders"
        out.append(
            f"{what} that a command writes, and nobody else. Read them; never change, add or "
            f"delete a file there, also not through a command:\n{listed}\nllm-gate runs these "
            "commands itself after your work. When something is missing there that follows from "
            "a change of yours, finish the change and stop: it is generated then."
        )
    for left_out, head in (
        (False, "The owner refused these commands"),
        (True, "These commands cannot run here"),
    ):
        rows = [g for g in no if (g.mark() in cannot_run) is left_out]
        listed = "\n".join(f"- `{g.command}` (it would write {g.folders})" for g in rows)
        if rows:
            out.append(f"{head}; do not run or need them:\n{listed}")
    return "\n\n".join(out)


def owners(generators: Iterable[TreeGenerator]) -> Mapping[str, str]:
    """glob → who writes there, of the approved ones."""
    return {
        glob: f"{shown} is written by the generator {g.id} (`{g.command}`) alone, and llm-gate "
        "runs it after your work: change what it reads, not what it writes"
        for g in generators
        if g.approved
        for glob, shown in (
            *((f"{o}/**", f"{o}/") for o in g.owns),
            *((f, f) for f in g.owns_files),
        )
    }


def note_of(name: str, owned: Mapping[str, str]) -> str:
    """Who writes the file ``name``, by what :func:`owners` said; ``""`` = no generator."""
    for glob, note in owned.items():
        folder = glob.removesuffix("**")
        if name == glob or (folder != glob and name.startswith(folder)):
            return note
    return ""


__all__ = [
    "DATABASE",
    "WHEN",
    "Tracked",
    "TreeGenerator",
    "advice",
    "agents_code",
    "escaped",
    "file_name_problem",
    "file_problem",
    "for_agents",
    "hooks_folder",
    "ignored",
    "link_in",
    "looks_like_test",
    "marked",
    "name_problem",
    "new_secret",
    "note_of",
    "overlap",
    "owners",
    "parse",
    "place_problem",
    "places_of",
    "scratch_name_problem",
    "scratch_problem",
    "scratch_shown",
    "script_of",
    "secret_place",
    "shown",
    "similar",
    "steering",
    "tests_in",
    "unmarked",
    "warning",
    "within",
]

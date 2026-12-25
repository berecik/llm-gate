# SPDX-License-Identifier: AGPL-3.0-or-later
"""Commands that own folders (``generators`` of a module's specification,
docs/NEW-PROJECT.md §9): what one may say, and which folders one may own.

A framework with a code generator rewrites whole folders outside the new module. No model
may write there, and the names of the files are not known in advance, so a patch is the
wrong tool: the person approves the *command* and its folders. llm-gate then checks where
the command wrote (:meth:`.addmodule.AddGenerator.run_tree`), not what.
"""

from __future__ import annotations

import os
import posixpath
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Any

from llm_gate.agent import shellparse
from llm_gate.agent.permissions import KEPT, Policy
from llm_gate.agent.spec import SetupStep, SpecError, _id, _items, _path, _text, _texts, _unique
from llm_gate.agent.webtext import one_line, visible
from llm_gate.agent.workspace import git
from llm_gate.knowledge.secrets import is_forbidden

#: When one runs. ``before_setup``: in the setup stage too, ahead of the setup commands (a
#: scaffold whose folder they install into).
WHEN = ("before_setup", "setup", "after_build")
_DEFAULT_WHEN = ("setup", "after_build")
#: Files at the root that llm-gate itself writes a section in.
_SHARED = frozenset({"makefile", "gnumakefile", "readme.md", "agents.md"})
#: Installed packages in an owned folder are not the project's own files.
_INSTALLED = frozenset({".venv", "node_modules", ".dart_tool", "__pycache__"})
#: Folders whose files run on this machine or on a server without anybody calling them, and
#: folders of installed packages.
_NEVER = frozenset({".venv", "venv", "node_modules", ".github", ".husky", ".githooks"})
_HOOKS = frozenset({".husky", ".githooks"})
_TESTS = re.compile(
    r"(?:^|/)(?:tests?|__tests__|specs?)/|(?:^|/)(?:test_[^/]*|conftest)\.py$|"
    r"(?:_test|_spec|\.test|\.spec)\.\w+$",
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
    network: bool = False  # also after the build, and for the check
    why: str = ""
    approved: bool | None = None

    def step(self) -> SetupStep:
        return SetupStep(self.command, self.cwd, self.why)

    def steps(self) -> list[SetupStep]:
        """Every command line that a yes allows."""
        return [self.step(), *([SetupStep(self.check, self.cwd)] if self.check else [])]

    def same(self, other: TreeGenerator) -> bool:
        return replace(self, approved=None) == replace(other, approved=None)

    def owner_of(self, path: str) -> bool:
        return any(path.startswith(f"{o}/") for o in self.owns)

    @property
    def folders(self) -> str:
        return ", ".join(f"{o}/" for o in self.owns)

    @property
    def status(self) -> str:
        return {True: "approved", False: "refused", None: "not approved"}[self.approved]

    def row(self) -> dict[str, Any]:
        """How a plan and a result name it."""
        return {k: v for k, v in asdict(self).items() if k != "approved"}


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
    out = _path(raw.removesuffix("**") if raw.endswith("/**") else raw, where, dot=False)
    return _plain(out, where)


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
        if not isinstance(network, bool):
            raise SpecError(f"{at}.network must be true or false")
        folders = _texts([owns] if isinstance(owns, str) else owns, f"{at}.owns")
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
            )
        )
    _unique([g.id for g in out], where)
    return out


# -- what a command line starts --------------------------------------------------------------

#: They start the program that is named after them …
_WRAPPERS = ("env", "nice", "time", "timeout", "xargs", "npx", "pnpx", "bunx", "uvx")
#: … these behind a word such as `run`, …
_MANAGERS = ("uv", "poetry", "pdm", "pipenv", "hatch", "bundle")
#: … and these run a script.
_SCRIPTED = re.compile(
    r"(?:python|pypy)[\d.]*|node|nodejs|deno|bun|tsx|ts-node|ruby|perl|php|lua|Rscript|dart|go|"
    r"(?:ba|da|z|k)?sh"
)
#: Task runners → the file with the tasks.
_TASKS = {
    **dict.fromkeys(("make", "gmake"), ("Makefile", "makefile", "GNUmakefile")),
    **dict.fromkeys(("npm", "pnpm", "yarn"), ("package.json",)),
    "just": ("justfile", "Justfile", ".justfile"),
    "task": ("Taskfile.yml", "Taskfile.yaml"),
}
#: Options that name another file or folder with tasks.
_ELSEWHERE = {
    **dict.fromkeys(("make", "gmake"), ("-f", "--file", "--makefile", "-C", "--directory")),
    **dict.fromkeys(("npm", "pnpm", "yarn"), ("-C", "--prefix", "--dir", "--cwd")),
    **dict.fromkeys(("just", "task"), ("-f", "-d", "--justfile", "--taskfile", "--dir")),
}
_VERBS = frozenset({"run", "exec", "tool", "generate", "x"})
_FLAG = re.compile(r"-[uBEIsSOvbq]+")  # of Python: no value comes after it
_NUMBER = re.compile(r"\d+(?:\.\d+)?[smhd]?")


def _words(command: str) -> list[str]:
    try:
        parts = shellparse.parse(command)
    except shellparse.ParseError:
        return command.split()
    return [w.value for p in parts for w in p.words]


def entry_points(command: str, cwd: str = ".") -> list[str]:
    """The files and folders, relative to the project, that this line runs as far as the
    line itself tells: its program, the script given to an interpreter, the file of a task
    runner. What those read or import is not known here."""
    out: list[str] = []

    def add(word: str, base: str = cwd) -> None:
        word = word.removesuffix("/...")  # all packages of Go below it
        if word and not word.startswith(("/", "~")):
            out.append(posixpath.normpath(posixpath.join(base, word)))

    words = [w for w in _words(command) if not re.fullmatch(r"[A-Za-z_]\w*=.*", w)]
    while words:
        first, *words = words
        name = posixpath.basename(first)
        if "/" in first:
            add(first)
        if name in _WRAPPERS or name in _MANAGERS:
            words = _behind(name, words)
            continue
        if name in _TASKS:
            _tasks(name, words, cwd, add)
        elif _SCRIPTED.fullmatch(name):
            _script(name, words, add)
        break
    return list(dict.fromkeys(out))


def _behind(name: str, words: list[str]) -> list[str]:
    """What comes after a wrapper's own options. A word after an option may be its value: it
    is one when it is no program that is known here and no path."""
    option = False
    while words:
        w = words[0]
        known = posixpath.basename(w) in (*_WRAPPERS, *_MANAGERS, *_TASKS)
        known = known or "/" in w or bool(_SCRIPTED.fullmatch(w))
        plain = _NUMBER.fullmatch(w) or (name in _MANAGERS and w in _VERBS)
        if not w.startswith("-") and not plain and (known or not option or len(words) == 1):
            break
        option = w.startswith("-") and "=" not in w
        words = words[1:]
    return words


def _tasks(name: str, words: list[str], cwd: str, add: Any) -> None:
    for x in _TASKS[name]:
        add(x)
    for i, w in enumerate(words):
        option, eq, value = w.partition("=")
        if option in _ELSEWHERE[name]:
            value = value if eq else "".join(words[i + 1 : i + 2])
        elif w[:2] in _ELSEWHERE[name] and not w.startswith("--"):  # `-Cfolder`
            value = w[2:]
        else:
            continue
        add(value)
        for x in _TASKS[name]:
            add(x, posixpath.join(cwd, value))


def _script(name: str, words: list[str], add: Any) -> None:
    option = False  # is the word before an option that may have a value?
    for i, w in enumerate(words):
        if name.startswith(("python", "pypy")) and w == "-m":
            module = "".join(words[i + 1 : i + 2]).replace(".", "/")
            add(module)
            add(f"{module}.py")
            return
        if w.startswith("-"):
            option = "=" not in w and not _FLAG.fullmatch(w)
            continue
        if "/" in w or w == "." or re.search(r"\.[A-Za-z]\w*$", w):
            add(w)
            if not option:
                return
        option = False


def _same_job(command: str, cwd: str) -> tuple[str, ...]:
    """Program and script of a line, however it is spelled."""
    words = [w for w in _words(command) if not w.startswith("-")]
    first = re.sub(r"[\d.]+$", "", posixpath.basename(words[0])) if words else ""
    if first in _TASKS:  # `make a` is not `make b`
        return (first, *words[1:])
    if first in _MANAGERS or _SCRIPTED.fullmatch(first):
        words = [w for w in words if w not in _VERBS]
    scripts = [e for e in entry_points(command, cwd) if "bin/" not in e]
    return ("", scripts[-1]) if scripts else (first, *words[1:2])


def similar(a: TreeGenerator, b: TreeGenerator) -> bool:
    """Is one perhaps the other in other words? The same program and script, or a folder
    that both would own."""
    if _same_job(a.command, a.cwd) == _same_job(b.command, b.cwd):
        return True
    return any(overlap(x, y) for x in a.owns for y in b.owns)


def within(a: str, b: str) -> bool:
    """Is the path ``a`` the path ``b``, or in it? As a disk that ignores case sees it."""
    a, b = a.casefold(), b.casefold()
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
    parts = [p.casefold() for p in PurePosixPath(path).parts]
    if KEPT.intersection(parts):
        return "is in a .git or .llm-gate folder"
    if found := _NEVER.intersection(parts):
        return f"is in {min(found)}/: installed packages, git hooks or CI workflows"
    if parts[0] == "acceptance":
        return "holds the acceptance tests"
    if len(parts) == 1 and parts[0] in _SHARED:
        return "is a file that llm-gate writes a section in"
    if secret_place(path):
        return "is a place for secrets"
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
        return "is a file, not a folder"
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


def _marked(p: Path) -> bool:
    try:
        if p.is_symlink():
            return False
        with p.open("rb") as f:
            text = f.read(_HEAD).decode("utf-8", errors="replace")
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
    return [n for n in dict.fromkeys(names) if n not in said and not _marked(root / n)]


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


def _escaped(label: str, text: str) -> list[str]:
    """A letter of another alphabet can look like one of ours."""
    if text.isascii():
        return []
    return [f"  ! {label} has letters beyond ASCII: {text.encode('unicode_escape').decode()}"]


def runs_agents_code(g: TreeGenerator, module: str, patches: Iterable[str] = ()) -> str:
    """The line that says so when it can; ``patches``: ids of the approved ones."""
    if "after_build" not in g.when and not g.check:
        return ""
    ids = ", ".join(patches)
    more = f" (and in the files of patch {ids})" if ids else ""
    what = "this command" if "after_build" in g.when else "its check"
    return f"After the build {what} may run code that the agents wrote in {module}/{more}"


def shown(
    g: TreeGenerator, module: str, *, sandbox: bool, patches: Iterable[str] = ()
) -> list[str]:
    """What the person says yes or no to. Command, check and folders are whole and as they
    run (:func:`parse` lets nothing invisible through); the reason is a model's, one line."""
    out = [f"Generator {g.id}: [{g.cwd}] {g.command}"]
    out += _escaped("the command", g.command) + _escaped("its folder", g.cwd)
    out.append(
        f"  This command may rewrite everything in: {g.folders}"
        + (f" (and in the new module's folder {module}/)" if module else "")
    )
    for o in g.owns:
        out += _escaped("a folder", o)
    online = ", with the network"
    offline = online if g.network else ", without the network"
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
        out += _escaped("its check", g.check)
    if line := runs_agents_code(g, module, patches):
        out.append(f"  {line}")
    if not sandbox:
        out.append("  new.setup.sandbox is false: it has all of your rights, and the network")
    if g.why:
        out.append(f"  why: {one_line(g.why, _WHY)}")
    return out


def for_agents(generators: Iterable[TreeGenerator]) -> str:
    """What judge and builders are told of the approved and the refused ones."""
    yes = [g for g in generators if g.approved]
    no = [g for g in generators if g.approved is False]
    out = []
    if yes:
        listed = "\n".join(
            f"- {g.folders}: written by `{g.command}`" + (f" ({g.why})" if g.why else "")
            for g in yes
        )
        out.append(
            "Folders that a command writes, and nobody else. Read them; never change, add or "
            f"delete a file there, also not through a command:\n{listed}\nllm-gate runs these "
            "commands itself after your work. When something is missing there that follows from "
            "a change of yours, finish the change and stop: it is generated then."
        )
    if no:
        listed = "\n".join(f"- `{g.command}` (it would write {g.folders})" for g in no)
        out.append(f"The owner refused these commands; do not run or need them:\n{listed}")
    return "\n\n".join(out)


def owners(generators: Iterable[TreeGenerator]) -> Mapping[str, str]:
    """glob → who writes there, of the approved ones."""
    return {
        f"{o}/**": f"{o}/ is written by the generator {g.id} (`{g.command}`) alone, and llm-gate "
        "runs it after your work: change what it reads, not what it writes"
        for g in generators
        if g.approved
        for o in g.owns
    }


__all__ = [
    "WHEN",
    "TreeGenerator",
    "entry_points",
    "for_agents",
    "hooks_folder",
    "name_problem",
    "new_secret",
    "overlap",
    "owners",
    "parse",
    "place_problem",
    "secret_place",
    "shown",
    "similar",
    "tests_in",
    "unmarked",
    "warning",
    "within",
]

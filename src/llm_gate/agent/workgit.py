# SPDX-License-Identifier: AGPL-3.0-or-later
"""The git commands of a worker that run outside the sandbox, and the walk over a worktree
that finds what could make git run something.

A git command that only reads runs in the sandbox of :mod:`.contained`, on a small
repository. One that changes the index or the files under git (``git add``, ``git restore
--staged``) needs the real one. :func:`outside_line` knows it by the words that the shell
would give to it, not by the text of the line, and writes the line anew from them; it runs
with the settings of :func:`.gitrun.worker_env`, so that no program of the repository starts.
"""

from __future__ import annotations

import os
import shlex
import shutil
import stat
import subprocess
from collections.abc import Collection, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from llm_gate.agent import gitwrites, shellparse
from llm_gate.agent.gitrun import run_git
from llm_gate.agent.permissions import (
    DEVICES,
    Policy,
    _git_normalise,
    _git_words,
    _unwrap,
)

# -- the folders of a worktree ------------------------------------------------------------------


def _entries(here: Path) -> list[os.DirEntry[str]] | None:
    """What is in a folder, also in one whose rights a command took away: they are given
    back. ``None`` = it cannot be looked into."""
    try:
        if not os.access(here, os.R_OK | os.X_OK):
            at = here.lstat()
            if at.st_uid != os.geteuid():
                return []  # nobody's of ours: no command made it, and git cannot read it either
            os.chmod(here, stat.S_IMODE(at.st_mode) | 0o700)
        return list(os.scandir(here))
    except FileNotFoundError:
        return []
    except OSError:
        return None


def folders(
    root: Path, lost: list[Path], skip: Collection[str] = ()
) -> Iterator[tuple[Path, list[os.DirEntry[str]]]]:
    """Each folder below ``root`` with its entries; not into links and what ``skip`` names,
    nor into a ``.git``. ``lost`` gets those that cannot be looked into (a path longer than
    the system takes is one)."""
    todo = [root]
    while todo:
        here = todo.pop()
        if (entries := _entries(here)) is None:
            lost.append(here)
            continue
        yield here, entries
        todo += [
            here / e.name
            for e in entries
            if e.name not in skip
            and e.name.casefold() != ".git"
            and e.is_dir(follow_symlinks=False)
        ]


@dataclass
class Found:
    """What a command may have left in a worktree that is not just files."""

    #: Each ``.git``, file or folder, and the ``HEAD`` of each bare repository. ``git add`` and
    #: ``git diff`` in the root start git in such a folder, with *its* configuration, which
    #: names programs.
    repositories: set[Path] = field(default_factory=set)
    #: Pipes, sockets and devices: who opens a pipe waits for ever.
    odd: set[Path] = field(default_factory=set)
    lost: list[Path] = field(default_factory=list)  # folders that cannot be looked into


def scan(root: Path) -> Found:
    """All folders are looked at, those of installed packages too."""
    out = Found()
    for here, entries in folders(root, out.lost):
        names = {e.name for e in entries}
        if (
            here != root
            and "HEAD" in names
            and ({"objects", "refs"} <= names or "commondir" in names)
        ):
            out.repositories.add(here / "HEAD")
        for e in entries:
            if e.name.casefold() == ".git":
                if here != root or e.name != ".git":
                    out.repositories.add(here / e.name)
            elif not (
                e.is_symlink()
                or e.is_dir(follow_symlinks=False)
                or e.is_file(follow_symlinks=False)
            ):
                out.odd.add(here / e.name)
    return out


def repositories(root: Path) -> set[Path]:
    """What makes a folder below ``root`` a git repository (:class:`Found`)."""
    return scan(root).repositories


def take_away(p: Path) -> bool:
    """Remove ``p``, whatever rights the command left on it and its folder."""
    try:
        os.chmod(p.parent, stat.S_IMODE(p.parent.stat().st_mode) | 0o700)
        if p.is_dir() and not p.is_symlink():
            os.chmod(p, 0o700)
            for here, below, _ in os.walk(p):  # each before it is looked into
                for name in below:
                    if not os.path.islink(os.path.join(here, name)):
                        os.chmod(os.path.join(here, name), 0o700)
            shutil.rmtree(p)
        else:
            p.unlink()
    except OSError:
        pass
    return not os.path.lexists(p)


# -- git outside the sandbox --------------------------------------------------------------------

ALONE = (
    "a git command that changes something (add, restore, mv, rm …) runs outside the sandbox: "
    "give it a line of its own, with plain words"
)
OLDER = (
    "a worker's git brings back files as they are in HEAD or in the index, not in another "
    "revision: write the older content yourself if you need it"
)
#: `git status` with no more than these may stand beside a change.
_STATUS = frozenset({"-s", "-b", "-sb", "--short", "--branch", "--porcelain"})


class Refused(ValueError):
    """Why a line is not run."""


def changes(argv: Sequence[str]) -> bool:
    """Does the git command ``argv`` (its options before the subcommand taken away) need the
    real repository, for it changes it? One that is not known counts as reading: in the
    sandbox it can change nothing."""
    if len(argv) < 2 or argv[0] != "git":
        return False
    if argv[1] == "stage":
        return True
    w = gitwrites.read_write(argv, lambda _: False, lambda _: False)
    if w is None or argv[1] in ("config", "worktree"):
        return False
    if argv[1] == "tag":
        return w.refs or bool(w.asks)
    return not w.stays


@dataclass
class _Git:
    """One git command of a line."""

    before: list[str]  # its options before the subcommand
    argv: list[str]  # git, the subcommand and the arguments as the shell gives them
    at: Path


def _read(
    policy: Policy, command: str
) -> Iterator[tuple[shellparse.SimpleCommand, list[str] | _Git]]:
    """The commands of a line; for one of git its parts. :class:`Refused` where a word is not
    known before the shell runs."""
    try:
        cmds = shellparse.parse(command)
    except shellparse.ParseError as exc:
        raise Refused(ALONE) from exc
    cwd = policy.root
    for c in cmds:
        words, why = _unwrap(list(c.words))
        if why or not words or words[0].dynamic:
            raise Refused(ALONE)
        words = [shellparse.Word(policy._program(words[0].value, cwd)), *words[1:]]
        if words[0].value != "git":
            if words[0].value == "cd" and len(words) == 2 and not words[1].dynamic:
                cwd = policy.resolve(words[1].value, cwd)
            yield c, [w.value for w in words]
            continue
        argv, why, at = _git_normalise([w.value for w in words], words, policy, cwd)
        given = words[len(words) - len(argv) + 1 :]
        if why or (args := _git_words(given, at)) is None:
            raise Refused(ALONE)
        before = [w.value for w in words[1 : len(words) - len(given)]]
        yield c, _Git(before, ["git", *args], at)


def outside_line(policy: Policy, command: str) -> str:
    """The line that runs outside the sandbox for ``command``, which has a git command that
    changes something: nothing but such ones, ``cd`` and a plain ``git status``, each written
    with the words that were looked at. :class:`Refused` = it does not run."""
    program = _git_program(policy.root)
    out: list[str] = []
    for c, one in _read(policy, command):
        if c.piped or c.nested or c.braced or c.assigns:
            raise Refused(ALONE)
        if c.after not in ("", ";", "\n", "&&", "||"):
            raise Refused(ALONE)
        for r in c.redirects:
            to = r.target.value
            if not (r.op == ">&" and to.isdigit()) and (r.reads or to not in DEVICES):
                raise Refused(ALONE)
        if isinstance(one, _Git):
            plain = one.argv[1:2] == ["status"] and set(one.argv[2:]) <= _STATUS
            if not plain and not changes(one.argv):
                raise Refused(ALONE)
            if _older(one.argv, one.at):
                raise Refused(OLDER)
            words = [program, *one.before, *one.argv[1:]]
        elif one[0] == "cd" and len(one) == 2 and not any(w.glob or w.dynamic for w in c.words):
            words = one
        else:
            raise Refused(ALONE)
        out += [shlex.join(words), "\n" if c.after in ("", ";", "\n") else f" {c.after} "]
    if why := stores_repository(policy, command):
        raise Refused(why)
    return "".join(out)


def _older(argv: Sequence[str], at: Path) -> bool:
    """Would it bring content, into a file or the index, from a revision that is not checked
    out? git in the sandbox shows none, so this is no way around it."""
    if argv[1] == "reset":
        before = argv[2 : argv.index("--")] if "--" in argv else argv[2:]
        named = next((a for a in before if not a.startswith("-")), "")
        return named not in ("", *_CHECKED_OUT)
    w = gitwrites.read_write(argv, lambda n: os.path.lexists(at / n), lambda _: False)
    return w is not None and w.source not in ("", *_CHECKED_OUT)


_CHECKED_OUT = ("HEAD", "@")


def _git_program(root: Path) -> str:
    """git by its whole path, and not one that lies in the worktree."""
    found = shutil.which("git", path=clean_path(root))
    if found is None:
        raise Refused("git is not installed")
    return found


def clean_path(root: Path) -> str:
    """``PATH`` without what a command may have put there: folders of the worktree."""
    out = []
    for d in os.environ.get("PATH", os.defpath).split(os.pathsep):
        real = Path(os.path.realpath(d))
        if os.path.isabs(d) and real != root and root not in real.parents:
            out.append(d)
    return os.pathsep.join(out)


def stores_repository(policy: Policy, command: str) -> str:
    """Why a ``git add`` of the line is not run: what it adds is, or has in it, a git
    repository of its own. That would be a link to it in the index, and every later ``git
    status`` would start git in there. ``""`` = there is none."""
    root, found = policy.root, None
    for _, one in _read(policy, command):
        if not isinstance(one, _Git) or one.argv[1:2] not in (["add"], ["stage"]):
            continue
        w = gitwrites.read_write(["git", "add", *one.argv[2:]], lambda _: True, lambda _: False)
        if w is None or w.adds is None:
            continue
        whole = not w.adds or any(gitwrites._vague(a, lambda _: False) for a in w.adds)
        tops = [root] if whole else [policy.resolve(a, one.at) for a in w.adds]
        if found is None:
            seen = scan(root)
            if seen.lost:
                return f"{seen.lost[0].relative_to(root)} cannot be looked into"
            found = sorted({p.parent for p in seen.repositories})
        for repo in found:
            if not any(repo == t or t in repo.parents or repo in t.parents for t in tops):
                continue
            if not w.force and _ignored(root, repo):
                continue
            name = repo.relative_to(root).as_posix() or "the root"
            return f"{name} is a git repository of its own: git add would store a link to it"
    return ""


def ignored(root: Path, folders: Sequence[str]) -> set[str]:
    """Those of these folders whose content git ignores. A folder may do that by a file of its
    own (``.venv/.gitignore``), so it is asked about a file in it."""
    if not folders:
        return set()
    names = "\0".join(f"{n}/any" for n in folders)
    data = names.encode("utf-8", "surrogateescape")
    try:
        r = run_git(root, ["check-ignore", "-z", "--stdin"], stdin=data)
    except (OSError, subprocess.SubprocessError):
        return set()
    return {n.removesuffix("/any") for n in os.fsdecode(r.stdout).split("\0") if n}


def _ignored(root: Path, folder: Path) -> bool:
    name = folder.relative_to(root).as_posix()
    try:
        return run_git(root, ["check-ignore", "-q", "--", name]).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


__all__ = [
    "ALONE",
    "OLDER",
    "Found",
    "Refused",
    "changes",
    "clean_path",
    "folders",
    "ignored",
    "outside_line",
    "repositories",
    "scan",
    "stores_repository",
    "take_away",
]

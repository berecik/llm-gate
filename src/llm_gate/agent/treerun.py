# SPDX-License-Identifier: AGPL-3.0-or-later
"""One run of a command that owns folders (:mod:`.owned`): the script is held against the one
the person said yes to, it runs in the sandbox of the setup commands, and then llm-gate looks where
it wrote. A write anywhere else, a secret in what it wrote, or a run that fails is taken back
whole (:mod:`.treeguard`).

Nothing here knows of a module or a stage: :class:`.AddGenerator` says what is different there.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from collections.abc import Callable, Container, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from llm_gate.agent import owned, setup_env, starts
from llm_gate.agent.artifacts import MANIFESTS
from llm_gate.agent.gitrun import run_git
from llm_gate.agent.judgekit import database_problem
from llm_gate.agent.permissions import Policy
from llm_gate.agent.settings import user_permissions_file
from llm_gate.agent.setup_run import (
    SetupConfig,
    SetupResult,
    refusal,
    run_setup,
    run_step,
    step_key,
    through_links,
)
from llm_gate.agent.spec import SetupStep
from llm_gate.agent.treeguard import (
    Guard,
    blobs,
    entries,
    is_folder,
    scan,
    unreadable,
    unshare,
)
from llm_gate.agent.workspace import WorkspaceError, git, nested_repositories, snapshot
from llm_gate.knowledge.secrets import TOKEN_PATTERNS

#: A command that failed for what is around it, not for the code that it reads: no agent
#: can mend that.
_AROUND = re.compile(
    r"connection (?:refused|failed|timed out)|could(?: not|n't) connect|can(?:not|'t) connect"
    r"|operation not permitted|permission denied|command not found|no space left"
    r"|name or service not known|(?:temporary failure in )?name resolution|\.s\.PGSQL\."
    r"|authentication failed|access denied|read-only file system|network is unreachable"
    r"|could(?: not|n't) resolve host"
    # cargo, npm and uv, for a package that is not in the cache of the sandbox
    r"|offline mode|--offline was specified|ENOTCACHED|network (?:was|is) disabled"
    r"|not a git repository|\bgitfile\b",
    re.IGNORECASE,
)
#: The words of git for a ``.git`` that leads nowhere are others in each of its versions.
_NO_GIT = re.compile(r"not a git repository|\bgitfile\b", re.IGNORECASE)
#: As for the commands of a worker: other branches and earlier attempts are not for code that
#: agents may have written.
_GIT_CLOSED = (
    "a generator has no git repository in its sandbox: list files with `find` or a glob "
    "(docs/LADDER.md §13)"
)
_READ_ONLY = re.compile("read-only file system", re.IGNORECASE)


#: Lock files of package managers: a tool rewrites one when it does not fit the manifest.
_LOCKS = frozenset({*MANIFESTS, "go.sum"})
#: The path of one in an output.
_LOCK_PATH = re.compile(
    rf"[^\s`'\"()<>:,;]*(?<![\w.-])(?:{'|'.join(map(re.escape, sorted(_LOCKS)))})(?![\w-]|\.\w)"
)
#: What cargo, uv, npm, pnpm and pub say when one would have to change and they may not do it.
_LOCK_STAYS = re.compile(
    r"--(?:locked|frozen)\W{1,3}(?:was|is) (?:passed|provided|specified|used|set)"
    r"|\block ?file\b[^\n]{0,300}? needs? to be updated"
    r"|package\.json and [^\n]{0,80}? (?:are|is) (?:not )?in sync"
    r"|frozen-lockfile\W{1,3}because"
    r"|unable to satisfy \W?pubspec\.yaml|without \W?--enforce-lockfile",
    re.IGNORECASE,
)
#: Said of a linked folder that a command wants to write in.
_LINKED = "is linked from the project, so a command can read it here and not write in it"


class TreeError(Exception):
    """The command did not run, or what it did was taken back; the message says why."""


def surroundings(r: SetupResult) -> bool:
    """Did it fail for what is around it, as far as its end and its output tell?"""
    if r.status != "failed" or r.exit_code == 127:
        return r.status != "ok"
    return bool(_AROUND.search(r.output) or database_problem(r.output))


def lock_that_stays(output: str) -> str:
    """The lock file that would have to change, as a tool that may not change it names it; ``""`` =
    the output does not say so. Only the tools' own words count, together with such a name."""
    if not (said := _LOCK_STAYS.search(output)):
        return ""
    begin = output.rfind("\n", 0, said.start()) + 1
    found = _LOCK_PATH.search(output, begin) or _LOCK_PATH.search(output)
    return found[0] if found else ""


# -- what changed ----------------------------------------------------------------------------


def diff_rows(
    root: Path, before: str, after: str
) -> dict[str, tuple[tuple[str, str] | None, tuple[str, str] | None]]:
    """path -> (mode, object) before and after; ``None`` = it is not there"""
    raw = git(root, "diff-tree", "-r", "-z", "--no-renames", before, after).stdout
    cells = raw.split("\0")
    out = {}
    for meta, name in zip(cells[::2], cells[1::2], strict=False):
        old_mode, mode, old, new, _ = meta.lstrip(":").split()
        out[name] = (
            (old_mode, old) if old_mode.strip("0") else None,
            (mode, new) if mode.strip("0") else None,
        )
    return out


def changes(root: Path, before: str, after: str) -> dict[str, str]:
    """path -> its line for ``git update-index --index-info``"""
    return {
        n: f"{new[0]} {new[1]}\t{n}" if new else f"0 {'0' * 40}\t{n}"
        for n, (_, new) in diff_rows(root, before, after).items()
    }


def secrets_in(
    root: Path,
    before: str,
    after: str,
    folders: Iterable[str],
    values: Mapping[str, str],
    *,
    shapes: bool = True,
) -> list[str]:
    """The files in ``folders``, or named there, that got a secret between two trees: one of
    ``values`` (value -> its key), or (``shapes``) what is a credential by its form. With the
    name of the key, never with the value. What the same file held before is no news."""
    named = set(folders)
    heads = tuple(f"{f}/" for f in named)
    rows = [
        (n, old, new)
        for n, (old, new) in diff_rows(root, before, after).items()
        if (n in named or n.startswith(heads)) and new and new[0] != "160000"
    ]
    olds = [old[1] for _, old, _ in rows if old and old[0] != "160000"]
    was = blobs(root, olds)
    out = []
    for (n, old, _), data in zip(rows, blobs(root, [new[1] for _, _, new in rows]), strict=True):
        first = next(was) if old and old[0] != "160000" else b""
        for value, key in values.items():
            v = value.encode("utf-8", "surrogateescape")
            if v in data and v not in first:
                out.append(f"{n} holds the value of the secret {key}")
        text, past = (x.decode("utf-8", "replace") for x in (data, first))
        if shapes and any(m[0] not in past for p in TOKEN_PATTERNS for m in p.finditer(text)):
            out.append(f"{n} holds what looks like a key or a token")
    return out


def passed_in_files(
    root: Path,
    passed: Mapping[str, str],
    before: str = "HEAD",
    among: Iterable[str] | None = None,
    leaves: Iterable[str] = (),
) -> str:
    """The files that hold a value of ``new.setup.pass_env`` (``passed``), or are named or linked
    so: of those that git would take now and, with ``among``, that are named there. What the same
    file held in ``before`` is no news. ``leaves``: more patterns that git will ignore. Nothing is
    put into git for this."""
    values = {os.fsencode(v): name for v, name in setup_env.searched(passed).items()}
    if not values:
        return ""
    patterns = [f"--exclude={p}" for p in leaves]
    listed = git(root, "ls-files", "-moz", "--exclude-standard", *patterns).stdout
    names, out = {n for n in listed.split("\0") if n}, []
    for n in sorted(names if among is None else names.intersection(among)):
        p = root / n
        try:
            data = os.fsencode(os.readlink(p)) if p.is_symlink() else p.read_bytes()
        except OSError:  # gone, or a folder
            continue
        for value, name in values.items():
            if value not in data and value not in os.fsencode(n):
                continue
            old = run_git(root, ["cat-file", "blob", f"{before}:{n}"])
            if old.returncode or value not in old.stdout:
                shown = setup_env.mask(os.fsencode(n), passed).decode("utf-8", "replace")
                out.append(f"{shown} holds the value of the secret {name}")
    return "; ".join(dict.fromkeys(out))


# -- the way back ----------------------------------------------------------------------------


def take_back(
    guard: Guard,
    notices: list[str],
    skip: Iterable[str] = (),
    *,
    also: Callable[[], None] = lambda: None,
    retry: str = "",
) -> str:
    """Put everything back; ``""``, or what is not as it was, as the end of a message. While a
    file outside is not, the guard stays. ``also``: what else goes back. ``retry``: the option
    with which the person has it tried again."""
    try:
        lost = guard.restore(skip)
        also()
    except (OSError, ValueError, WorkspaceError, subprocess.SubprocessError) as exc:
        more = f". {retry} tries that again first" if retry else ""
        return f"\nNot all of it could be taken back: {exc}{more}"
    inside = [n for n in lost if guard.may_write(n)]
    if inside:
        note = (
            f"files that git ignores, changed or deleted by {guard.what}, could not be put "
            f"back: {', '.join(inside[:5])}"
        )
        notices += [note] if note not in notices else []
    outside = [n for n in lost if n not in inside]
    if there := [n for n in outside if os.path.lexists(guard.root / n)]:
        return (
            "\ngit does not have these files and llm-gate had no copy, so they are as "
            f"{guard.what} left them: {', '.join(there[:5])}. Delete them in {guard.root}"
            + (f" before {retry}" if retry else "")
        )
    guard.clear()
    if outside:
        return f"\nThese files, which git ignores, are gone: {', '.join(outside[:5])}"
    return ""


def rewrote_locks(names: Sequence[str]) -> str:
    """What a person can do about the lock files among ``names``; ``""`` = there is none."""
    if not (found := [n for n in names if Path(n).name in _LOCKS]):
        return ""
    return (
        f".\nA tool that it calls rewrote {', '.join(found[:5])}: very likely a package was added or "
        "changed, and the lock file did not fit any more. A generator may not own a lock file. Let "
        "its script run the tool locked (such as `cargo build --locked`), so that this fails at "
        "once and says why, and update the lock file by hand before the run. In a ladder you can "
        "also name the lock file under `owner_review` in .llm-gate/protected.yaml: a task may then "
        "change it, and waits for you"
    )


def _ignored_note(gid: str, names: Sequence[str]) -> str:
    more = f" and {len(names) - 5} more" if len(names) > 5 else ""
    return (
        f"git ignores what the generator {gid} wrote in {', '.join(names[:5])}{more}: it is not "
        "committed, and not there for the agents"
    )


# -- the run ---------------------------------------------------------------------------------


@dataclass
class TreeRun:
    """Runs generators in the worktree ``root``. ``commit``: the state whose scripts the person
    said yes to. ``guard_folder``: where the way back is kept while one runs."""

    root: Path
    guard_folder: Path
    setup: SetupConfig
    commit: str
    deadline: float
    permissions: Mapping[str, Any] = field(default_factory=dict)  # those of agent.yaml
    links: Sequence[str] = ()  # folders of installed packages that may be links here
    #: The folders that those lead to: a command may read them.
    ro: Callable[[], Sequence[Path]] = lambda: ()
    #: What agents may write, of all files of ``commit``, and how to call it.
    places: Callable[[Container[str]], Mapping[str, str]] = lambda _files: {}
    own: str = ""  # one more folder that every generator may write in
    values: Mapping[str, str] = field(default_factory=dict)  # secrets to look for → the key
    leaves: Sequence[str] = ()  # see :func:`passed_in_files`
    #: ``network``, ``ro`` and ``databases`` as for :func:`.run_step`, the last only when true.
    runner: Callable[..., SetupResult] = run_step
    notices: list[str] = field(default_factory=list)
    #: id → the files in its places that git ignores, of all runs that share ``notices``.
    ignored: dict[str, list[str]] = field(default_factory=dict)
    undo: Callable[[Guard], str] | None = None  # instead of :func:`take_back`
    settle: Callable[[], None] = lambda: None  # after a run before the build, ahead of the look
    refused: Callable[[SetupResult], None] = lambda _r: None  # hears of a refused command
    #: Why the last one failed: "around" = not for the code, "code" = maybe, "" = else
    fault: str = ""
    lock: str = ""  # … and the lock file that would have to change (:func:`lock_that_stays`)
    #: What a person hears of files that were written outside the places of a generator.
    about: Callable[[Sequence[str]], str] = rewrote_locks

    def linked(self) -> list[str]:
        return [d for d in self.links if (self.root / d).is_symlink()]

    def readable(self) -> list[Path]:
        """:attr:`ro`, and each place that a link to one of them leads through."""
        return through_links(self.root, self.linked(), self.ro())

    def guard(
        self,
        what: str,
        inside: Sequence[str],
        *,
        files: Iterable[str] = (),
        extra: Mapping[str, Any] | None = None,
        aside: Sequence[str] = (),
    ) -> Guard:
        """The worktree as it is before ``what`` runs. It is written down first, so that a run
        which is killed in the middle can be taken back by the next one."""
        before = snapshot(self.root, exclude=self.linked())
        folder = self.guard_folder
        return Guard.start(
            self.root, folder, what, before, inside, extra, files=list(files), aside=aside
        )

    def guard_for(self, g: owned.TreeGenerator) -> Guard:
        """The one that :meth:`run` needs."""
        return self._guarded(g, f"the generator {g.id}")

    def _guarded(self, g: owned.TreeGenerator, what: str) -> Guard:
        places, aside = [*g.owns, *g.owns_files], g.scratch
        try:
            unshare(self.root, [p for p in places if not owned.link_in(self.root, p)])
            unshare(self.root, [p for p in aside if not owned.link_in(self.root, p)], inner=True)
        except OSError as exc:
            raise TreeError(f"{what} did not run: {exc}") from exc
        inside = [*g.owns, *([self.own] if self.own else [])]
        return self.guard(what, inside, files=g.owns_files, aside=aside)

    def may_own(
        self, g: owned.TreeGenerator, rules: Policy | None, kept: Sequence[str] = ()
    ) -> None:
        """:class:`TreeError` when something that it owns cannot be, by what is there now.
        ``kept``: those of its files that the project keeps from every change."""
        for o in g.owns:
            if why := owned.place_problem(self.root, o, rules):
                raise TreeError(f"the generator {g.id} may not own {o}: it {why}")
        if kept:
            raise TreeError(
                f"the generator {g.id} may not own {kept[0]}: .llm-gate/protected.yaml keeps it"
            )
        for f in g.owns_files:
            if why := owned.file_problem(self.root, f, rules):
                raise TreeError(f"the generator {g.id} may not own {f}: it {why}")
        for s in g.scratch:
            if link := owned.link_in(self.root, s):
                why = (
                    f"{link} {_LINKED}; name it under `scratch` or link it, not both"
                    if link in self.links
                    else f"{link} is a link"
                )
                raise TreeError(f"the generator {g.id} cannot build in {s}: {why}")
            if not owned.ignored(self.root, s):
                raise TreeError(f"the generator {g.id} cannot build in {s}: git does not ignore it")

    def _read_only_link(self, output: str, cwd: str) -> str:
        """The linked folder that ``output`` names where it says that something is read-only."""
        lines = output.splitlines()
        near = "\n".join(
            x for n, x in enumerate(lines) if any(map(_READ_ONLY.search, lines[n : n + 4]))
        )

        def named(path: str) -> bool:
            return bool(re.search(rf"(?<![\w./-])(?:\./)?{re.escape(path)}(?![\w.-])", near))

        links = self.linked() if near else []
        for d in links:
            at = self.root / d
            here = os.path.relpath(at, self.root / cwd)
            if any(map(named, (d, here, str(at), os.path.realpath(at)))):
                return d
        # A script that went into a folder first names the end of the path only.
        ends = [d for d in links if named(Path(d).name)]
        return ends[0] if len(ends) == 1 else ""

    def _hints(self, r: SetupResult) -> list[str]:
        """What a failed command could not know about its sandbox."""
        link = self._read_only_link(r.output, r.cwd)
        git_asked = _NO_GIT.search(r.output)
        return [f"{link} {_LINKED}"] * bool(link) + [_GIT_CLOSED] * bool(git_asked)

    def script_line(self, g: owned.TreeGenerator, step: SetupStep) -> str:
        """How the script of ``step`` is started now. :class:`TreeError` when it is not the
        person's any more: a yes was for the code that they had."""
        self.fault = self.lock = ""
        tracked = owned.Tracked(self.root, self.commit)
        places = self.places(tracked.files)
        if why := owned.agents_code(step, places) or tracked.missing(step):
            raise TreeError(f"the generator {g.id} did not run: `{step.command}` {why}")
        script = starts.read(step.command)
        if tracked.changed(script.file):
            raise TreeError(
                f"the generator's script was changed: {script.file} is not as in the commit that "
                f"the run began with, so the generator {g.id} did not run. Put it back (git checkout "
                f"{self.commit[:12]} -- {script.file} in {self.root}), or commit your change and "
                "start a new run"
            )
        return script.line(self.root)

    def step(
        self, g: owned.TreeGenerator, step: SetupStep, *, network: bool, after_agents: bool
    ) -> SetupResult:
        """One of its command lines, as a setup command runs; what the project has installed can
        be read, for a generator that is part of it. ``after_agents``: see :func:`.run_step`. The
        script is started by its place in the worktree, and only when it is the one of
        ``commit``."""
        ro = self.readable()
        user = user_permissions_file()
        line = self.script_line(g, step)

        def runner(s: SetupStep, root: Path, cfg: Any, deadline: float) -> SetupResult:
            if why := refusal(line, root, self.permissions, user, s.cwd):
                return SetupResult(s.command, s.cwd, "refused", output=why)
            kw: dict[str, Any] = {"network": network, "ro": ro, "after_agents": after_agents}
            if g.databases:
                kw["databases"] = True
            r = self.runner(replace(s, command=line), root, cfg, deadline, **kw)
            return replace(r, command=s.command)

        (r,) = run_setup(
            [step],
            self.root,
            self.setup,
            approved=[step_key(s) for s in g.steps()] if g.approved else [],
            base=self.permissions,
            user_file=user,
            deadline=self.deadline,
            runner=runner,
        )
        return r

    def look(self, g: owned.TreeGenerator) -> SetupResult:
        """Its own ``check``, on code that agents may have written. What that writes is taken back,
        wherever it is; :class:`TreeError` when that cannot be done."""
        guard = self._guarded(g, f"the check of the generator {g.id}")
        more = ""
        try:
            step = SetupStep(g.check, g.cwd)
            r = self.step(g, step, network=g.online, after_agents=True)
            if r.status != "ok":
                r = replace(r, output="\n".join([r.output, *self._hints(r)]))
        finally:
            more = self.taken_back(guard)
        if more:
            raise TreeError(f"the check of the generator {g.id}, `{g.check}`, wrote files.{more}")
        return r

    def taken_back(self, guard: Guard) -> str:
        return self.undo(guard) if self.undo else take_back(guard, self.notices)

    def run(
        self,
        g: owned.TreeGenerator,
        guard: Guard,
        row: dict[str, Any],
        *,
        after_agents: bool,
        keep: Callable[[Mapping[str, str]], None],
    ) -> None:
        """Run it and look where it wrote. A change anywhere else, also one that git does not
        show, or a run that fails, is taken back whole: :class:`TreeError`. ``row`` gets its
        ``status``, ``seconds`` and ``files``. ``keep`` gets what changed (:func:`changes`) while
        there is still a way back. After a good run the caller clears ``guard``, when the run is
        written down."""
        try:
            self._ran(g, guard, row, after_agents, keep)
        except BaseException as exc:
            row.update({"status": "failed" if row["status"] == "ok" else row["status"]})
            row["files"] = 0
            more = self.taken_back(guard)
            if more and isinstance(exc, Exception):
                raise TreeError(f"{exc}{more}") from exc
            raise

    def _ran(
        self,
        g: owned.TreeGenerator,
        guard: Guard,
        row: dict[str, Any],
        late: bool,
        keep: Callable[[Mapping[str, str]], None],
    ) -> None:
        links = self.linked()
        nested = set(nested_repositories(self.root, guard.before, links))
        network = g.online or (not late and not g.databases)
        r = self.step(g, g.step(), network=network, after_agents=late)
        row.update({"status": r.status, "seconds": r.seconds})
        now, wrong = scan(self.root), []
        self.fault = ""
        if r.status != "ok":
            self.fault = "around" if surroundings(r) else "code"
            self.lock = lock_that_stays(r.output) if r.status == "failed" else ""
            if r.status == "refused":
                self.refused(r)
            wrong.append(
                f"the generator {g.id}, `{r.command}` in {r.cwd}: {r.status}\n{r.output[-2000:]}"
            )
            wrong += self._hints(r)

        def bad(
            what: str, names: list[str], about: Callable[[Sequence[str]], str] = rewrote_locks
        ) -> None:
            if names:
                self.fault = self.lock = ""
                row["status"] = "wrote elsewhere"
                wrong.append(
                    f"the generator {g.id} {what}: {', '.join(names[:5])}. All that it did was "
                    "thrown away" + about(names)
                )

        more = f" and {self.own}/" if self.own else ""
        bad(
            f"changed files outside its folders ({g.folders}){more}",
            guard.foreign(now, [g.cwd]),
            self.about,
        )
        if wrong:
            raise TreeError("\n".join(wrong))
        closed = [n for n in guard.changed(now) if n in now and unreadable(now[n])]
        bad("left what cannot be read, or is neither file nor folder", closed)
        if not wrong:
            for n in sorted(set(nested_repositories(self.root, guard.before, links)) - nested):
                self._drop_repository(n)
                self.notices.append(f"the generator {g.id} started a repository in {n}: removed")
            if not late:
                self.settle()
            now = scan(self.root)
        files = [n for n in guard.changed(now) if n in now and not is_folder(now[n])]
        mine = [n for n in files if g.owner_of(n)]
        bad("wrote files for secrets, namely these", [n for n in mine if owned.new_secret(n)])
        if wrong:
            raise TreeError("\n".join(wrong))
        # Before git has a copy of it.
        passed = self.setup.passed()
        if found := passed_in_files(self.root, passed, guard.before, files, self.leaves):
            row["status"] = "wrote elsewhere"
            raise TreeError(f"the generator {g.id} wrote a secret, in this place: {found}")
        after = snapshot(self.root, exclude=links, base=guard.before)
        changed = changes(self.root, guard.before, after)
        bad("changed files that are not its own", [n for n in changed if not guard.may_write(n)])
        places = [*guard.inside, *guard.files]
        found_here = secrets_in(self.root, guard.before, after, places, self.values)
        bad("wrote a secret, in this place", found_here)
        if wrong:
            raise TreeError("\n".join(wrong))
        row["files"] = len(changed)
        keep(changed)
        known = {*entries(self.root, guard.before), *entries(self.root, after)}
        if unseen := [n for n in mine if n not in known]:
            had = self.ignored.get(g.id, [])
            every = self.ignored[g.id] = list(dict.fromkeys([*had, *unseen]))
            # One notice for all runs, with the files of all of them.
            old, note = _ignored_note(g.id, had), _ignored_note(g.id, every)
            self.notices[:] = [*(n for n in self.notices if n not in (old, note)), note]

    def _drop_repository(self, name: str) -> None:
        for p in (self.root / name).iterdir():
            if p.name.casefold() == ".git":
                shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()


__all__ = [
    "TreeError",
    "TreeRun",
    "changes",
    "diff_rows",
    "lock_that_stays",
    "passed_in_files",
    "rewrote_locks",
    "secrets_in",
    "surroundings",
    "take_back",
]

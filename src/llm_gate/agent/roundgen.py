# SPDX-License-Identifier: AGPL-3.0-or-later
"""The generators of a project at work in a ladder (docs/LADDER.md §13).

:class:`Generators` is what one run holds of ``.llm-gate/generators.yaml`` and of the person's
words, read once before any work. :class:`TaskGenerators` belongs to one try of a task: after each
round it takes back what anybody else wrote in an owned place, runs the generators whose inputs
changed, and remembers the state of the owned places that llm-gate itself made. The ladder holds
the change of the task against that state.
"""

from __future__ import annotations

import re
import shlex
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from llm_gate.agent import laddergen, owned, setup_run
from llm_gate.agent.artifacts import MANIFESTS
from llm_gate.agent.checks import CheckResult
from llm_gate.agent.headless import SetupError
from llm_gate.agent.laddergen import GENERATORS_FILE, LadderGenerator
from llm_gate.agent.openings import not_open
from llm_gate.agent.permissions import Policy, path_matches
from llm_gate.agent.settings import Settings
from llm_gate.agent.setup_run import SetupConfig, SetupResult
from llm_gate.agent.testguard import _ANSI
from llm_gate.agent.trace import Trace
from llm_gate.agent.treeguard import entries, put, scan
from llm_gate.agent.treerun import TreeError, TreeRun, diff_rows, rewrote_locks, surroundings
from llm_gate.agent.webtext import one_line
from llm_gate.agent.webtools import WebJob
from llm_gate.agent.workspace import (
    WorkspaceError,
    Worktree,
    file_at,
    git,
    nested_repositories,
    other_attributes,
    tree_diff,
)
from llm_gate.knowledge.secrets import redact

Runner = Callable[..., SetupResult]
#: Names in a text for a model, and in a row of the result.
_NAMES = 20
_TAIL = 2000
#: The attributes by which git changes what it keeps of a file, or what it shows of it.
_ATTRIBUTES = ("text", "crlf", "eol", "ident", "filter", "working-tree-encoding", "diff")
#: What a worker is asked to say when the rest needs the generated files; :meth:`.TaskGenerators.left` reads it.
NEEDS_FORM = "NEEDS GENERATED: <what is left>"
#: What came of a failure that a worker gets one round for, and no second one.
_LOCK, _DELETED = "lock", "deleted"
_OLD_FILES = "The checks did not run, and the generated files are the old ones."
_NO_LOCK = (
    "a package was added or changed, and the lock file is a person's to change, before the task"
)
_MADE_AGAIN = ": the task deleted them, and the generator made them again"
_NEEDS = re.compile(r"^\W*NEEDS GENERATED\W*:\W*(\w.*)$", re.MULTILINE)


# -- one run ---------------------------------------------------------------------------------


@dataclass
class Generators:
    """Those of one ladder. ``gen.approved`` of each is the person's word."""

    all: list[LadderGenerator]
    when: dict[str, str]  # id → the day of the word
    start: str  # the tree that the words are about: its scripts are the approved ones
    setup: SetupConfig
    permissions: Mapping[str, Any]
    rules: Policy
    runner: Runner
    web: WebJob  # what all rounds of the job share: may Claude still see it?
    owner_review: Sequence[str] = ()  # globs: a task may change these, and it waits for the owner
    #: id → were its files current at the start, and at the end? Not there = nobody looked,
    #: ``None`` = it could not be told.
    before: dict[str, bool | None] = field(default_factory=dict)
    after: dict[str, bool | None] = field(default_factory=dict)
    #: What the tasks of the run have to say, and for :attr:`.TreeRun.ignored`.
    notices: list[str] = field(default_factory=list)
    ignored: dict[str, list[str]] = field(default_factory=dict)

    @classmethod
    def load(
        cls,
        project: Path,
        tree: str,
        settings: Settings,
        rules: Policy,
        closed: Mapping[str, Sequence[str]],
        runner: Runner,
        web: WebJob,
        owner_review: Sequence[str] = (),
    ) -> Generators | None:
        """``None`` = the project has no such file. :class:`SetupError` for one that this run
        cannot use, or without a valid word on each entry. ``closed``: the lists of
        ``protected.yaml`` that keep a file from a change, with their globs."""
        cfg = SetupConfig.from_config((settings.raw.get("new") or {}).get("setup"))
        said = laddergen.standing(project, tree, cfg)
        if not said:
            there = git(project, "ls-tree", "--name-only", tree, "--", GENERATORS_FILE).stdout
            if not there.strip():
                return None
        wrong = [why for _, why in words_missing(said)]
        every = [e for e, _, _ in said]
        if any(word != "no" for _, word, _ in said):
            if not cfg.sandbox:
                wrong = ["new.setup.sandbox is false, and a generator runs only in the sandbox"]
            elif why := setup_run.sandbox_problem(cfg):
                wrong = [f"no generator can run: {why}"]
        closed_too = closed_anyway(entries(project, tree), [e.gen for e in every], rules, closed)
        wrong += [f"{gid}: {why}" for gid, why in closed_too]
        if wrong:
            raise SetupError(f"{GENERATORS_FILE}: " + "; ".join(wrong))
        for e, word, _ in said:
            e.gen.approved = word == "yes"
        when = laddergen.days(project)
        return cls(every, when, tree, cfg, settings.permissions, rules, runner, web, owner_review)

    @property
    def active(self) -> list[LadderGenerator]:
        return [e for e in self.all if e.gen.approved]

    @property
    def closed(self) -> list[str]:
        """What nobody in a task may write: the owned places, and the scripts that run."""
        places = [o for e in self.all for o in e.gen.everything]
        return list(dict.fromkeys([*places, *(s for e in self.active for s in e.scripts)]))

    def whose(self, name: str) -> LadderGenerator | None:
        """The generator in whose place the file ``name`` is."""
        return next((e for e in self.all if _in(name, e.gen.everything)), None)

    def rows(self) -> list[dict[str, Any]]:
        """For the result of the ladder."""
        return [
            {
                "id": e.gen.id,
                "command": e.gen.command,
                "owns": e.gen.owns,
                "owns_files": e.gen.owns_files,
                "inputs": list(e.inputs),
                "scratch": e.gen.scratch,
                "network": e.gen.network,
                "approved": e.gen.approved,
                "approved_on": self.when.get(e.gen.id, "") if e.gen.approved else "",
                "current_before": self.before.get(e.gen.id),
                "current_after": self.after.get(e.gen.id),
            }
            for e in self.all
        ]

    def tree_run(
        self,
        wt: Worktree,
        deadline: float,
        notices: list[str],
        ignored: dict[str, list[str]] | None = None,
    ) -> TreeRun:
        """What runs one of them in ``wt``."""
        gits = Path(git(wt.path, "rev-parse", "--absolute-git-dir").stdout.rstrip("\n"))
        return TreeRun(
            wt.path,
            gits / "llm-gate-guard",
            self.setup,
            commit=self.start,
            deadline=deadline,
            permissions=self.permissions,
            links=wt.linked,
            ro=lambda: list(wt.targets.values()),
            runner=self.runner,
            notices=notices,
            ignored={} if ignored is None else ignored,
        )

    def for_task(self) -> TaskGenerators:
        """Those of one try of a task, whose notices are the run's."""
        return TaskGenerators(self, notices=self.notices, ignored=self.ignored)

    def stale(self, wt: Worktree, deadline: float, trace: Trace) -> dict[str, CheckResult | None]:
        """id → why the files of an approved generator are not current in ``wt``, ``None`` = they
        are: by its ``check``, else by a run. With the status ``error`` that could not be told: the
        command did not get to its end, or failed for what is around it. ``wt`` is thrown away
        afterwards, and nothing of it goes into the work, so this does not say that the job read
        outside."""
        out: dict[str, CheckResult | None] = {}
        run = self.tree_run(wt, deadline, [])
        for e in self.active:
            g, started, why = e.gen, time.monotonic(), ""
            status, code = "fail", None
            try:
                run.may_own(g, self.rules)
                if g.check:
                    r = run.look(g)
                    if surroundings(r):
                        status, why = "error", f"{r.status}\n{r.output}"
                    elif r.status != "ok":
                        only = f"Only `{g.command}` writes {g.folders}"
                        code, why = r.exit_code, f"{r.status}\n{r.output}\n{only}"
                elif wrote := self._writes(run, g):
                    why = (
                        f"`{g.command}` changed {_some(wrote)}. (One that writes something else each "
                        "time needs a `check`.)"
                    )
            except TreeError as exc:
                status, why = "error", str(exc)
            seconds = round(time.monotonic() - started, 2)
            said = redact(why)[-_TAIL:]
            line = g.check or g.command
            out[g.id] = (
                CheckResult(f"generator {g.id}", line, status, code, seconds, said) if why else None
            )
            trace.hop(
                level="0",
                role="generate",
                verdict="current" if not why else "not current" if status == "fail" else "not told",
                seconds=seconds,
                detail=f"{g.id}: {said}"[:400],
            )
        return out

    @staticmethod
    def _writes(run: TreeRun, g: owned.TreeGenerator) -> list[str]:
        """The files that a run of it changes."""
        wrote, row = list[str](), dict[str, Any](status="failed")
        guard = run.guard_for(g)
        run.run(g, guard, row, after_agents=True, keep=wrote.extend)
        guard.clear()
        return wrote

    def again(self, wt: Worktree, before: str, deadline: float, trace: Trace) -> None:
        """Run in ``wt`` what is due since the tree ``before``, whose generated files were
        current. :class:`.WorkspaceError` when that cannot be done."""
        made = TaskGenerators(self)
        made.begin(wt, trace, before)
        made.after_round(deadline)
        if made.failed or made.late:
            why = made.stopped or (made.red.output if made.red else "no time was left for it")
            raise WorkspaceError(f"the files for the old code could not be generated: {why}")

    def told(self) -> str:
        """What the worker of a task is told."""
        out = []
        for e in self.active:
            g, scripts = e.gen, " and ".join(e.scripts)
            reads = f" ({', '.join(e.inputs)})" if e.inputs else ""
            out.append(
                f"These files are written by `{g.command}` and by nobody else: {g.folders}. Read "
                "them; never change, add or delete one, also not through a command: it is put "
                f"back. Do not run that command, and do not change {scripts}. llm-gate runs it "
                f"when your round ends and you changed what it reads{reads}, and then the checks. "
                "Until then the generated files are the old ones, so a check that you run yourself "
                "may fail for that. If the command fails, you get its output."
            )
        if self.active:
            out.append(
                "When the checks pass after your round, the task is over. So write now also the "
                "code that uses what will be generated, when you can tell how it will look. When "
                "you cannot, end your reply with one line exactly in this form, and you get one "
                f"more round after the command ran, once:\n{NEEDS_FORM}"
            )
        out += [
            f"These files are written by a command that does not run here: {e.gen.folders}. Read "
            "them; never change, add or delete one, also not through a command: it is put back."
            for e in self.all
            if not e.gen.approved
        ]
        return "\n\n".join(out)

    def by_hand(self, root: Path, before: str, after: str) -> str:
        """The tree ``after`` with the owned places as they were in ``before``."""
        rows = {n: old for n, (old, _) in diff_rows(root, before, after).items() if self.whose(n)}
        return _with_rows(root, after, rows) if rows else after

    def shown(self, root: Path, before: str, after: str) -> tuple[str, list[dict[str, str]]]:
        """The diff for a reviewer: what was written by hand, and of the generated files their
        names and sizes. With the files written by hand."""
        diff, files = tree_diff(root, before, self.by_hand(root, before, after))
        return "\n\n".join(
            x for x in (diff.rstrip("\n"), self.listed(root, before, after)) if x
        ), files

    def listed(self, root: Path, before: str, after: str) -> str:
        sizes = _sizes(root, before, after)
        out = []
        for e in self.all:
            mine = [n for n in sizes if _in(n, e.gen.everything)]
            names = [f"{n} (+{sizes[n][0]} -{sizes[n][1]})" for n in mine[:_NAMES]]
            more = f" and {len(mine) - _NAMES} more" if len(mine) > _NAMES else ""
            if mine:
                out.append(f"- `{e.gen.command}`: {', '.join(names)}{more}")
        if not out:
            return ""
        return (
            "# Generated files, not shown\nCommands of the project wrote these after the change "
            "above. Their content was not shown to you, only their names and numbers of lines. "
            "Nobody may change one by hand; to change it, change what its command reads.\n"
            + "\n".join(out)
        )


def words_missing(said: Iterable[tuple[LadderGenerator, str, str]]) -> list[tuple[str, str]]:
    """(id, why) for each generator without a word of the person that counts."""
    out = []
    for e, word, what in said:
        how = f"look at it with `llm-gate generators approve {e.gen.id}` (or refuse it)"
        if word == "none":
            out.append((e.gen.id, f"the generator {e.gen.id} has no word of yours: {how}"))
        elif word == "changed":
            why = f"the generator {e.gen.id} changed since your word ({what}): {how}"
            out.append((e.gen.id, why))
    return out


def closed_anyway(
    known: Iterable[str],
    every: Sequence[owned.TreeGenerator],
    rules: Policy,
    closed: Mapping[str, Sequence[str]],
) -> list[tuple[str, str]]:
    """(id, why) for owned places that another rule closes to every change, so to the generator as
    well. ``known``: the files of the project."""
    lists = {f"{k} in .llm-gate/protected.yaml": v for k, v in closed.items()}
    denied = [p for pats in rules._layers("deny", "write").values() for p in pats]
    lists["a deny rule for write in the permissions"] = denied
    known, out = list(known), list[tuple[str, str]]()
    for g in every:
        for place in (*g.everything, *g.scratch):
            does = "owns" if place in g.everything else "builds in"
            files = [n for n in known if owned.within(n, place)]
            for what, globs in lists.items():
                if hit := next((x for x in globs if _meets(x, place, files, rules.root)), ""):
                    out.append((g.id, f"it {does} {place}, which {what} closes ({hit!r})"))
    return out


def _meets(glob: str, place: str, files: Iterable[str], root: Path) -> bool:
    """Does ``glob`` name something in ``place``, or begin in there?"""
    if any(path_matches(glob, root / n, root) for n in (place, f"{place}/x", *files)):
        return True
    begin = re.split(r"[*?]", glob.strip().removeprefix("./"), maxsplit=1)[0].rstrip("/")
    return bool(begin) and owned.within(begin, place)


def _in(name: str, places: Iterable[str]) -> bool:
    return any(owned.within(name, p) for p in places)


def _with_rows(root: Path, tree: str, rows: Mapping[str, tuple[str, str] | None]) -> str:
    """``tree`` with these files under (mode, object); ``None`` = without it."""
    lines = [
        f"{x[0]} {x[1]}\t{n}\0" if x else f"0 {'0' * 40}\t{n}\0"
        for n, x in sorted(rows.items(), key=lambda r: r[1] is not None)  # what goes, first
    ]
    with tempfile.TemporaryDirectory(prefix="llm-gate-index-") as td:
        env = {"GIT_INDEX_FILE": str(Path(td) / "index")}
        git(root, "read-tree", tree, env=env)
        stdin = "".join(lines).encode("utf-8", "surrogateescape")
        git(root, "update-index", "--add", "-z", "--index-info", env=env, stdin=stdin)
        return git(root, "write-tree", env=env).stdout.strip()


def _sizes(root: Path, before: str, after: str) -> dict[str, tuple[int, int]]:
    """file → lines added and removed; a binary file has none."""
    raw = git(root, "diff", "--numstat", "-z", "--no-renames", before, after).stdout
    out = {}
    for row in filter(None, raw.split("\0")):
        plus, minus, name = row.split("\t", 2)
        out[name] = (int(plus) if plus.isdigit() else 0, int(minus) if minus.isdigit() else 0)
    return out


def _in_short(gid: str, status: str, text: str) -> str:
    """For a person: the generator and the last lines of what it said."""
    lines = [one_line(x, 300) for x in _ANSI.sub("", text).splitlines()]
    last = " / ".join([x for x in lines if any(c.isalnum() for c in x)][-2:])
    return last if f"the generator {gid}" in last else f"the generator {gid}, {status}: {last}"


# -- one task --------------------------------------------------------------------------------


@dataclass
class TaskGenerators:
    """One try of a task, in its worktree. After :meth:`after_round`: ``red`` = a generator that
    the code broke, to stand in the place of the checks; ``stopped`` = why no more rounds can
    help; ``late`` = its time was over. ``said`` tells the person of either: the generator and the
    last lines of its output. ``asked``: :attr:`red` itself says what the worker has to do, once."""

    of: Generators
    red: CheckResult | None = None
    stopped: str = ""
    late: bool = False
    said: str = ""
    asked: bool = False
    note: str = ""  # for the next round of a worker
    ran: bool = False  # one ran well after the last round
    extended: bool = False  # the worker had its one more round (:meth:`left`)
    notices: list[str] = field(default_factory=list)
    ignored: dict[str, list[str]] = field(default_factory=dict)
    base: str = ""
    state: str = ""  # a tree whose owned places are as llm-gate left them
    _seen: dict[str, str] = field(default_factory=dict)  # id → the tree after its last good run
    #: Of the last failure: id, tree, result, :attr:`said`, and whether the same again is the end.
    _failed: tuple[str, str, CheckResult, str, bool] | None = None
    _told: dict[str, str] = field(default_factory=dict)  # what was asked once → :attr:`said` then
    _rows: dict[str, dict[str, Any]] = field(default_factory=dict)

    def begin(self, wt: Worktree, trace: Trace, base: str = "") -> None:
        """``base``: the tree that it starts from, when that is not the one of ``wt``."""
        self.wt, self.trace = wt, trace
        self.base = self.state = base or wt.base_tree
        self._seen = {e.gen.id: self.base for e in self.of.active}

    @property
    def failed(self) -> bool:
        return bool(self.red or self.stopped)

    def after_round(self, deadline: float, *, answered: bool = True, final: str = "") -> None:
        """``answered``: there was a round; else only what stands in an owned place is looked at.
        ``final``: the worker's last reply."""
        self.note = ""
        if self.stopped:
            return
        if answered:
            self.red, self.ran, self.said, self.asked = None, False, "", False
        now = self.put_back()
        if self.stopped or self.red or not answered:
            return
        if _LOCK in self._told and (why := self._needs_package(final)):
            self._stop(f"{self._told[_LOCK]}; the worker says: {why}")
            return
        for e in self.of.active:
            if not self._due(e, now):
                continue
            if self._failed and self._failed[:2] == (e.gen.id, now):
                _, _, red, said, end = self._failed  # the same files: it would say the same
                if end:
                    self._stop(said)
                else:
                    self.red, self.said = red, said
                return
            if time.monotonic() >= deadline:
                self.late = True
                return
            self._run(e, now, deadline)
            if self.failed or self.late:
                return
            now = self.state

    @staticmethod
    def left(final: str) -> str:
        """What a worker's last reply says is left to do with the generated files; ``""`` =
        nothing."""
        said = [x.strip() for x in _NEEDS.findall(final) if x.strip() != "what is left>"]
        return one_line("; ".join(dict.fromkeys(said)), 600)

    @staticmethod
    def _needs_package(final: str) -> str:
        """Why the task cannot be done without a new package, when a worker says so."""
        names = {*MANIFESTS, *MANIFESTS.values(), "go.sum", "go.mod"}
        found = [(PurePosixPath(f).name, why) for f, why in not_open(final)]
        rows = [why for name, why in found if name in names and why[:1] != "<"]
        return next((why or "it needs the package" for why in rows), "")

    # -- what others wrote there
    def put_back(self) -> str:
        """Make the closed places what llm-gate left there, whoever changed them. The state of
        the worktree after that."""
        root = self.wt.path
        if self.stopped:
            return self.state
        for place in self.of.closed:
            if link := owned.link_in(root, place):
                self._stop(
                    f"{link} is a link now, in the place of what {self._writer(place)} writes"
                )
                return self.state
        if why := self._ruled_by_task(self._probes()) or self._scratch_shown():
            self.red = self._red_rule(*why)
            return self.state
        try:
            now = self.wt.tree()
        except WorkspaceError as exc:
            found = nested_repositories(self.wt.path, self.base, self.wt.linked)
            if not any(_in(n, self.of.closed) for n in found):
                raise
            self._stop(str(exc))
            return self.state
        wrong = self._strange(now)
        if not wrong:
            return now
        try:
            self._restore(wrong)
            now = self.wt.tree()
            left = self._strange(now)
        except (OSError, WorkspaceError, subprocess.SubprocessError) as exc:
            self._stop(f"what was changed in {', '.join([*wrong][:5])} cannot be put back: {exc}")
            return self.state
        if left:
            self._stop(f"what was changed in {', '.join([*left][:5])} cannot be put back")
            return self.state
        for name in wrong:
            row = self._row(self._writer_of(name))
            row["put_back"] += [name] if name not in row["put_back"] else []
        self._tell(
            f"What was changed in these files was put back, because only a command of the project "
            f"writes them, or runs them: {_some(wrong)}."
        )
        return now

    def _strange(self, tree: str) -> dict[str, tuple[str, str] | None]:
        """What is not as llm-gate left it in the closed places of ``tree``: name → how it was."""
        closed = self.of.closed
        rows = diff_rows(self.wt.path, self.state, tree)
        return {n: old for n, (old, _) in rows.items() if _in(n, closed)}

    def _restore(self, rows: Mapping[str, tuple[str, str] | None]) -> None:
        root = self.wt.path
        put(root, {n: x for n, x in rows.items() if x is None})
        there = {n: x for n, x in rows.items() if x is not None}
        for n in there:
            while link := owned.link_in(root, n):  # below the place: nothing is written through it
                (root / link).unlink()
            if (root / n).is_dir():
                shutil.rmtree(root / n)
        put(root, there)

    def _writer_of(self, name: str) -> LadderGenerator:
        found = self.of.whose(name)
        return found or next(
            e for e in self.of.active if _in(name, e.scripts) or _in(name, e.gen.scratch)
        )

    def _writer(self, place: str) -> str:
        return f"the generator {self._writer_of(place).gen.id}"

    # -- ignore rules, whose files are there for the checks and in no change, and attributes,
    # -- by which git keeps other bytes than were written, or shows none
    def _ruled_by_task(self, names: Sequence[str]) -> tuple[str, str] | None:
        """The first of ``names`` for which the task gave git another rule, and what is wrong."""
        if hidden := self._hidden_by_task(names):
            name, source, rule = hidden
            return name, (
                f"The rule {rule!r} in {source} makes git ignore files that a command of the "
                f"project writes ({name}), so they would not be in your change. Take that rule out "
                f"of {source}."
            )
        if other := other_attributes(self.wt.path, self.base, names, _ATTRIBUTES):
            name, now = next(iter(other.items()))
            return name, (
                f"Since your change .gitattributes says something else of {name}, which a command "
                f"of the project writes ({now}), so git would keep or show it in another way. Take "
                "that rule out of .gitattributes, or put back what you took out."
            )
        return None

    def _scratch_shown(self) -> tuple[str, str] | None:
        """A folder for build output that git does not ignore any more, and what is wrong: that
        output would be in the change."""
        root = self.wt.path
        for s in (s for e in self.of.active for s in e.gen.scratch if not owned.link_in(root, s)):
            if not owned.ignored(root, s):
                return s, (
                    f"Since your change git does not ignore {s}/ any more, where a command of the "
                    "project leaves its build output, so that would be in your change. Change "
                    f".gitignore so that git ignores {s}/ again."
                )
        return None

    def _probes(self) -> list[str]:
        places = [o for e in self.of.active for o in e.gen.everything]
        folders = [f"{o}/x" for e in self.of.active for o in e.gen.owns]
        return [*folders, *(n for n in entries(self.wt.path, self.state) if _in(n, places))]

    def _hidden_by_task(self, names: Iterable[str]) -> tuple[str, str, str] | None:
        """The first of ``names`` that git ignores by a rule that was not there before the task,
        with the file of the rule and the rule."""
        root = self.wt.path
        names = [n for n in names if not owned.link_in(root, PurePosixPath(n).parent.as_posix())]
        stdin = "".join(f"{n}\0" for n in names).encode("utf-8", "surrogateescape")
        args = ("check-ignore", "-v", "-z", "--no-index", "--stdin")
        cells = git(root, *args, check=False, stdin=stdin).stdout.split("\0")
        for source, rule, name in zip(cells[::4], cells[2::4], cells[3::4], strict=False):
            if rule.startswith("!") or PurePosixPath(source).name != ".gitignore":
                continue
            old = (file_at(root, self.base, source) or b"").decode("utf-8", "replace").split("\n")
            try:
                now = (root / source).read_text("utf-8", "replace").split("\n")
            except OSError:
                now = []
            opened = [x for x in old if x.startswith("!") and x not in now]
            if opened or rule not in (*old, *(x.rstrip() for x in old)):
                return name, source, rule
        return None

    def _red_rule(self, name: str, text: str) -> CheckResult:
        e = self._writer_of(name)
        self._row(e)["status"] = "failed"
        self._row(e)["output_tail"] = text
        self.said = f"the generator {e.gen.id}: {one_line(text, 400)}"
        return CheckResult(f"generator {e.gen.id}", e.gen.command, "fail", output=text)

    # -- the run
    def _due(self, e: LadderGenerator, now: str) -> bool:
        """Did something change that it reads, since its last good run? What an earlier
        generator wrote counts too."""
        rows = diff_rows(self.wt.path, self._seen[e.gen.id], now)
        names = [n for n in rows if not _in(n, e.gen.everything)]
        if e.inputs:
            root = self.wt.path
            return any(path_matches(g, root / n, root) for n in names for g in e.inputs)
        later = [o for x in self.of.all[self.of.all.index(e) :] for o in x.gen.everything]
        return any(not _in(n, later) for n in names)

    def _run(self, e: LadderGenerator, now: str, deadline: float) -> None:
        g, root = e.gen, self.wt.path
        if g.online or g.databases:
            self.of.web.read_outside = True  # what it read may be in the files from now on
            self.of.web.fetched = self.of.web.fetched or g.online
        run = self.of.tree_run(self.wt, deadline, self.notices, self.ignored)
        said: dict[str, Any] = {"status": "failed", "seconds": 0.0, "files": 0}
        row, wrote = self._row(e), list[str]()
        hidden: list[tuple[str, str]] = []
        deleted: list[str] = []

        def about(names: Sequence[str]) -> str:
            """Were the files that it wrote elsewhere all there before the task, and gone when it
            began?"""
            if any(n in guard.rows for n in names) or {*names} - entries(root, self.base).keys():
                return rewrote_locks(names)
            deleted.extend(names)
            return _MADE_AGAIN

        run.about = about

        def keep(changed: Mapping[str, str]) -> None:
            """The last moment at which it can all be taken back."""
            new = [n for n in guard.changed(scan(root)) if g.owner_of(n)]
            if found := self._ruled_by_task(new):
                hidden.append(found)
                raise TreeError("a rule of the task hides or changes what it wrote")
            wrote.extend(changed)

        error = ""
        try:
            run.may_own(g, self.of.rules)
            guard = run.guard_for(g)
            row["runs"] += 1
            run.run(g, guard, said, after_agents=True, keep=keep)
            made = self.wt.tree()
            rows = diff_rows(root, now, made)
            if other := [n for n in rows if _in(n, self.of.closed) and not _in(n, g.everything)]:
                # Not its doing: the run itself was looked at. Never taken for llm-gate's own.
                run.fault = "around"
                raise TreeError(f"something else changed {_some(other)} while it ran")
            self.state, self.ran = made, True
            self._seen[g.id] = made
            guard.clear()
        except TreeError as exc:
            error = redact(str(exc))
            if said["status"] == "failed" and not run.fault and not hidden:
                said["status"] = "refused"  # it did not start
        finally:
            row["seconds"] = round(row["seconds"] + said["seconds"], 2)
            self.trace.hop(
                level="0",
                role="generate",
                verdict=said["status"],
                seconds=round(said["seconds"], 2),
                detail=f"{g.id}: {error or f'{len(wrote)} files changed'}"[:400],
            )
        row["status"], row["output_tail"] = said["status"], error[-_TAIL:]
        if not error:
            if wrote:
                self._tell(
                    f"After your last round llm-gate ran `{g.command}`. These generated files are "
                    f"new or others now, so read them again: {_some(wrote)}."
                )
            return
        kept = (run.guard_folder / "guard.json").exists()  # not all was taken back
        said_short = _in_short(g.id, said["status"], error)
        asks = self._asks(g, run, error, deleted) if not hidden and not kept else None
        if hidden and not kept:
            self.red = self._red_rule(*hidden[0])
        elif asks is not None and asks[0] in self._told:  # it was told, and nothing came of it
            self._stop(error, asks[1])
            return
        elif asks is not None or (run.fault == "code" and not kept):
            todo = "Mend what this command reads; do not write its files yourself."
            self.said = said_short
            if asks is not None:
                kind, self.said, todo = asks
                self.asked, self._told[kind] = True, self.said
            text = f"{error}\n{_OLD_FILES} {todo}"
            self.red = CheckResult(
                f"generator {g.id}", g.command, "fail", None, round(said["seconds"], 2), text
            )
        elif said["status"] == "timeout" and time.monotonic() >= deadline:
            self.late = True
            return
        else:
            if run.fault == "around" and said["status"] == "failed":
                around = "for what is around it, not for the change: "
                error, said_short = f"{around}{error}", f"{around}{said_short}"
            self._stop(error, said_short)
            return
        self._failed = (g.id, now, self.red, self.said, self.asked)

    def _asks(
        self, g: owned.TreeGenerator, run: TreeRun, error: str, deleted: Sequence[str]
    ) -> tuple[str, str, str] | None:
        """For a failure that "mend what it reads" would send a worker the wrong way with: its kind,
        what the person is told, and what the worker has to do. It gets one round for it, since it
        can take back what it did; the same failure after that ends the task."""
        again = "When the command fails in this way again, the task ends."
        if deleted:
            back = shlex.join(["git", "checkout", "HEAD", "--", *deleted[:_NAMES]])
            more = f" (and {len(deleted) - _NAMES} more)" if len(deleted) > _NAMES else ""
            todo = (
                f"Put these files back as they were: `{back}`{more}. If the task needs them gone, "
                f"say in your final answer that this command makes them again. {again}"
            )
            gone = f"{', '.join(deleted[:5])}{' and more' if len(deleted) > 5 else ''}"
            said = f"the task deleted {gone}, and the generator {g.id} made them again"
            return _DELETED, one_line(f"{said}: they are outside its folders", 700), todo
        root = f"{self.wt.path}/"
        lock = re.sub(r"^(?:\.\.?/)+", "", run.lock.removeprefix(root))
        if not lock or self._may_change(lock):
            return None
        name = PurePosixPath(lock).name
        lines = [x for x in _ANSI.sub("", error).splitlines() if name in x]
        line = one_line((lines or [error])[-1].replace(root, ""), 300)
        todo = (
            f"Your change added or changed a package, so {lock} would have to change, and lock "
            "files are closed to you: only a person changes one. Take the change of the package "
            "back and do the task without it. If the task cannot be done without the package, do "
            "not work around it: end your final answer with one line exactly in this form, and the "
            "task ends and a person decides:\n"
            f"NOT OPEN: {lock} — <the package, and why the task needs it>\n{again}"
        )
        return _LOCK, f"{_NO_LOCK} ({lock}). The generator {g.id}: {line}", todo

    def _may_change(self, lock: str) -> bool:
        """Do the rules of the project let a task change this lock file, for the owner to accept?"""
        root, globs = self.wt.path, self.of.owner_review
        every = entries(root, self.base) if globs else ()
        names = [n for n in every if n == lock or n.endswith(f"/{lock}")] or [lock]
        return any(path_matches(g, root / n, root) for g in globs for n in names)

    def _stop(self, why: str, said: str = "") -> None:
        self.stopped = redact(why)
        self.said = redact(said) or one_line(self.stopped, 700)

    def _tell(self, text: str) -> None:
        self.note = f"{self.note}\n\n{text}" if self.note else text

    # -- for others
    def shown(self) -> str:
        """The change so far, for a supervisor."""
        return self.of.shown(self.wt.path, self.base, self.wt.tree())[0]

    def foreign(self, root: Path, after: str) -> list[str]:
        """What a change that leads to the tree ``after`` has in a closed place and llm-gate did
        not put there. ``root``: any worktree of the repository."""
        if not self.state:
            return []
        return [n for n in diff_rows(root, self.state, after) if _in(n, self.of.closed)]

    def _row(self, e: LadderGenerator) -> dict[str, Any]:
        new = {"id": e.gen.id, "status": "", "runs": 0, "seconds": 0.0, "put_back": []}
        return self._rows.setdefault(e.gen.id, {**new, "output_tail": ""})

    def rows(self, root: Path) -> list[dict[str, Any]]:
        """For the result of the task: the generators that ran, or whose places were put back."""
        sizes = _sizes(root, self.base, self.state) if self._rows else {}
        out = []
        for e in self.of.all:
            if (row := self._rows.get(e.gen.id)) is None:
                continue
            mine = [x for n, x in sizes.items() if _in(n, e.gen.everything)]
            lines = {"added": sum(a for a, _ in mine), "removed": sum(r for _, r in mine)}
            back = row["put_back"][:_NAMES]
            out.append({**row, "files": len(mine), **lines, "put_back": back})
        return out


def _some(names: Iterable[str]) -> str:
    names = list(names)
    more = f" and {len(names) - _NAMES} more" if len(names) > _NAMES else ""
    return ", ".join(names[:_NAMES]) + more


__all__ = ["Generators", "TaskGenerators", "closed_anyway", "words_missing"]

# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate code --check``: would a ladder with these options start and find what it needs
(docs/LADDER.md §12)? It looks at what a real run reads first, with the same readers. It asks
no model, runs no check, makes no worktree, takes no slot and writes nothing."""

from __future__ import annotations

import json
import os
import re
import sys
from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, TextIO

from llm_gate import paths
from llm_gate.agent import checks as project_checks
from llm_gate.agent import contained, laddergen, owned, plainfile, roundgen, setup_run, starts
from llm_gate.agent.branches import check_branch
from llm_gate.agent.cascade import CascadeConfig
from llm_gate.agent.cascade_cli import with_result
from llm_gate.agent.focus import closed
from llm_gate.agent.gate import find
from llm_gate.agent.gitrun import filtered
from llm_gate.agent.headless import RESULT_SCHEMA_VERSION, SetupError
from llm_gate.agent.ladder import PROTECTED_FILE, Ladder, Rules, Task
from llm_gate.agent.ladder_cli import ladder_for, load_tasks, parse_deadline
from llm_gate.agent.laddergen import GENERATORS_FILE, LadderGenerator
from llm_gate.agent.permissions import (
    PROJECT_RULES_FILE,
    Policy,
    parse_rule,
    path_matches,
)
from llm_gate.agent.reviewrules import REVIEW_FILE, checked_rules
from llm_gate.agent.settings import Settings, user_permissions_file
from llm_gate.agent.setup_run import SetupConfig, links_wanted, worktree_links
from llm_gate.agent.webtext import one_line
from llm_gate.agent.workspace import WorkspaceError, find_root, git, is_repo
from llm_gate.slots import LEASE_ENV, Held, Lease

PREFLIGHT_SCHEMA = 1
#: The exit code when something would stop a run. No other command of ``llm-gate code`` uses it.
NOT_READY = 8
_EXIT = {"ok": 0, "error": 1, "usage": 2, "not_ready": NOT_READY, "interrupted": 130}
_GATE_TIMEOUT_S = 10.0
#: What git keeps while one of these is not finished.
_UNFINISHED = {
    "MERGE_HEAD": "merge",
    "rebase-merge": "rebase",
    "rebase-apply": "rebase",
    "CHERRY_PICK_HEAD": "cherry-pick",
    "REVERT_HEAD": "revert",
}
#: Lock file → the folder in the package cache where an offline command looks, how to fill it,
#: the folder that serves as well when it is linked, and how a script calls the tool.
_PACKAGES = {
    "Cargo.lock": ("cargo", "CARGO_HOME={} cargo fetch --locked", "", r"cargo"),
    "package-lock.json": ("npm", "npm_config_cache={} npm ci", "node_modules", r"np[mx]"),
    "uv.lock": ("uv", "UV_CACHE_DIR={} uv sync --locked", ".venv", r"uvx?"),
    "pubspec.lock": ("pub", "PUB_CACHE={} dart pub get", "", r"dart|flutter"),
    "go.sum": ("go", "GOPATH={} go mod download", "", r"go"),
}
#: … in a line that is no comment, with a word or an option after it: also as the words of a list.
_CALLS = r"^(?!\s*(?:#|//)).*(?<![\w.-])(?:{})[\"']?,?[ \t]+[\"']?{}"
#: ``go`` is a word of English, too.
_GO_ON = r"(?:build|generate|get|install|list|mod|run|test|tool|vet)\b"
#: A call of git that needs a repository, in a line of a script that is no comment: also as the
#: words of a list, ``["git", "ls-files"]``.
_ASKS_GIT = re.compile(
    r"^(?!\s*(?:#|//)).*(?<![\w./-])git[\"']?,?\s+[\"']?"
    r"(?:-C\b|ls-files|ls-tree|rev-parse|rev-list|log|describe|diff|status|show|grep|cat-file|archive)",
    re.MULTILINE,
)


@dataclass(frozen=True)
class Item:
    item: str
    status: str  # ok | warn | fail | skipped
    detail: str


def run_preflight(cwd: Path, job: str = "", *, output: str = "text", **options: Any) -> int:
    """The command, with the options of :func:`.ladder_cli.run_ladder`."""
    out = options.pop("out", None) or sys.stdout
    return with_result(
        lambda: _run(cwd, output=output, out=out, **options),
        lambda message, status: usage(message, output, out, status=status),
    )


def usage(message: str, output: str, out: TextIO, *, status: str = "usage") -> int:
    code = _EXIT[status]
    if output == "json":
        said = "error" if status == "usage" else status
        report = {"status": said, "stop_reason": status, "exit_code": code, "error": message}
        out.write(json.dumps({**_head(), **report}) + "\n")
    else:
        print(f"llm-gate code --check: {message}", file=sys.stderr)
    return code


def _head() -> dict[str, Any]:
    return {"version": RESULT_SCHEMA_VERSION, "kind": "preflight", "schema": PREFLIGHT_SCHEMA}


def _run(
    cwd: Path,
    *,
    output: str,
    out: TextIO,
    tasks: Path | list[Task] | None = None,
    branch: str = "",
    branch_force: bool = False,
    deadline: str = "",
    apply: bool = False,
    max_time: float = 0.0,
    **options: Any,  # of ladder_for
) -> int:
    project = find_root(cwd)
    try:
        ladder = ladder_for(cwd, **options)
    except (SetupError, WorkspaceError, ValueError) as exc:
        items = [Item("settings", "fail", f"{exc}; nothing else was looked at")]
    else:
        items = _Look(project, ladder, options).all(tasks, branch, branch_force)
        if deadline:
            items.append(_told("deadline", lambda: _deadline(deadline)))
    bad = [i for i in items if i.status == "fail"]
    status = "not_ready" if bad else "ok"
    code = _EXIT[status]
    if output == "json":
        report = {
            **_head(),
            "status": status,
            "exit_code": code,
            "error": "; ".join(f"{i.item}: {i.detail}" for i in bad),
            "project": str(project),
            "items": [asdict(i) for i in items],
        }
        out.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    else:
        out.writelines(f"{shown(i)}\n" for i in items)
    out.flush()
    return code


def shown(i: Item) -> str:
    """Its line for a person."""
    word = "FAIL" if i.status == "fail" else i.status
    return f"{word:<8}{one_line(i.item, 80)}: {one_line(i.detail, 600)}"


def _told(item: str, look: Callable[[], Item | str]) -> Item:
    """What ``look`` says, or the error with which a run would end there."""
    try:
        got = look()
    except (SetupError, WorkspaceError, OSError, ValueError) as exc:
        return Item(item, "fail", str(exc))
    return Item(item, "ok", got) if isinstance(got, str) else got


def _deadline(text: str) -> str:
    parse_deadline(text)
    return f"the next {text.strip()}"


class _Look:
    def __init__(self, project: Path, ladder: Ladder, options: dict[str, Any]) -> None:
        assert ladder.settings is not None  # ladder_for read them
        self.project, self.ladder, self.options = project, ladder, options
        self.s: Settings = ladder.settings
        self.links: list[str] = []
        self.policy: Policy | None = None
        self.never: tuple[str, ...] = ()
        self.append_only: tuple[str, ...] = ()
        self.judges: list[project_checks.Check] = []  # the project's own

    def all(self, tasks: Path | list[Task] | None, branch: str, force: bool) -> list[Item]:
        out = [
            Item("settings", "ok", "agent.yaml and the options can be read"),
            gate(self.s, self.ladder.cascade_cfg),
            _told("slot", lambda: slot(self.ladder.slot)),
        ]
        tree = _told("worktree", self.worktree)
        out.append(tree)
        if not is_repo(self.project):
            rest = ["links", "permissions.yaml", "checks.yaml", "protected.yaml"]
            rest += ["tasks"] * (tasks is not None) + ["branch"] * bool(branch)
            return [*out, *(Item(n, "skipped", "there is no working tree") for n in rest)]
        out.append(_told("links", self.linked))
        out.append(_told("permissions.yaml", self.permissions))
        out += self.checks()
        out.append(_told("protected.yaml", self.protected))
        if os.path.lexists(self.project / REVIEW_FILE):
            out.append(_told("review.md", self.review))
        if os.path.lexists(self.project / GENERATORS_FILE):
            out += self.generators()
        if tasks is not None:
            out += self.tasks(tasks)
        if branch:
            out.append(_told("branch", lambda: self.branch(branch, force)))
        return out

    # -- the project ---------------------------------------------------------------------
    def worktree(self) -> Item | str:
        root = self.project
        if not is_repo(root):
            raise WorkspaceError(f"{root} is not a git repository with a working tree")
        rows = git(root, "ls-files", "-u", "-z").stdout.split("\0")
        if left := sorted({r.partition("\t")[2] for r in rows if r}):
            raise WorkspaceError(
                "conflicts are not resolved, and their marks would be part of the code: "
                f"{_some(left)}"
            )
        own = Path(git(root, "rev-parse", "--absolute-git-dir").stdout.rstrip("\n"))
        shared = git(root, "rev-parse", "--path-format=absolute", "--git-common-dir").stdout
        state = paths.state_root()
        there = next(p for p in (state, *state.parents) if p.exists())
        for place in (Path(shared.rstrip("\n")), there):
            if not os.access(place, os.W_OK | os.X_OK):
                raise WorkspaceError(f"{place} cannot be written to")
        if found := [what for name, what in _UNFINISHED.items() if (own / name).exists()]:
            return Item(
                "worktree", "warn", f"a {found[0]} is not finished; a run takes it as it is"
            )
        return "one can be made"

    def linked(self) -> Item | str:
        wanted = links_wanted(self.ladder.worktree_link, self.s.worktree_link)
        self.links, said = worktree_links(self.project, wanted)
        if said:
            return Item("links", "warn", "; ".join(said))
        return f"linked: {', '.join(self.links)}" if self.links else "nothing is linked"

    def seen(self, name: str) -> bool:
        """Is this file in the state that a run starts from: git tracks it or does not ignore it?"""
        return name in self.listed(name)

    def listed(self, name: str) -> list[str]:
        """The files of that state at or below ``name``."""
        args = ["ls-files", "-coz", "--exclude-standard", "--", f":(literal){name}"]
        return [n for n in git(self.project, *args).stdout.split("\0") if n]

    def own_text(self, name: str) -> str | None:
        """As :func:`.reviewrules.tracked_text`, which needs that state as a tree."""
        if not os.path.lexists(self.project / name):
            return None
        if not self.seen(name):
            raise SetupError(f"{name} is ignored by git, so it cannot be trusted")
        if not plainfile.is_file(self.project, name):
            raise SetupError(f"{name} must be a regular file")
        return plainfile.read_text(self.project, name, errors="surrogateescape")

    def permissions(self) -> Item | str:
        user = user_permissions_file()
        links = {n: self.project / n for n in self.links}
        try:
            policy = Policy.load(
                self.project, self.s.permissions, user, links=links, returns_diff=True
            )
            for text in self.options.get("allow", ()):
                policy.grant(*parse_rule(text))
            for text in self.options.get("deny", ()):
                policy.forbid(*parse_rule(text))
        except ValueError as exc:
            raise SetupError(f"permissions: {exc}") from exc
        self.policy = policy
        there = (self.project / PROJECT_RULES_FILE).is_file()
        if there and not self.seen(PROJECT_RULES_FILE):
            raise SetupError(f"{PROJECT_RULES_FILE} is ignored by git, so a run does not get it")
        of_checks = project_checks.unknown_keys(self.project)
        if said := [x for x in policy.unknown_keys if x not in of_checks]:
            return Item("permissions.yaml", "warn", "; ".join(said))
        files = [str(user)] * user.is_file() + [PROJECT_RULES_FILE] * there
        return f"read: {', '.join(files)}" if files else "none; the rules of agent.yaml hold"

    def checks(self) -> list[Item]:
        name = project_checks.CHECKS_FILE
        found: list[project_checks.Check] = []

        def look() -> Item | str:
            nonlocal found
            if (self.project / name).is_file() and not self.seen(name):
                raise SetupError(f"{name} is ignored by git, so a run does not get it")
            found, source = project_checks.discover(self.project)
            if not found:
                return Item("checks.yaml", "warn", "the project has no checks: nothing judges")
            if said := project_checks.unknown_keys(self.project):
                return Item("checks.yaml", "warn", "; ".join(said))
            return f"{len(found)} check(s) from {source}"

        out = [_told("checks.yaml", look)]
        self.judges = found
        for c in found:
            out.append(self.allowed(f"check {c.name}", c))
        return out

    def allowed(self, item: str, check: project_checks.Check) -> Item:
        """May a run start this command, where it is to run? It is not started."""
        if self.policy is None:
            return Item(item, "skipped", "the permission rules cannot be read")
        if no := project_checks.not_run(check, self.project, self.policy):
            return Item(item, "fail", f"{check.shown}: {no.output}")
        if check.cwd and not self.listed(check.cwd):
            why = (
                f"{check.shown}: git has no file in {check.cwd}/, so a run does not get that folder"
            )
            return Item(item, "fail", why)
        return Item(item, "ok", f"allowed: {check.shown}")

    def protected(self) -> str:
        text = self.own_text(PROTECTED_FILE)
        if text is None:
            return "none"
        rules = Rules.of(text)
        self.never, self.append_only = rules.never, rules.append_only
        counted = asdict(rules)
        return ", ".join(f"{k}: {len(v)}" for k, v in counted.items())

    def review(self) -> str:
        return f"{len(checked_rules(self.own_text(REVIEW_FILE) or ''))} characters"

    def generators(self) -> list[Item]:
        """The file, and a line for each entry. Nothing of them is started."""
        found: list[LadderGenerator] = []

        def look() -> str:
            nonlocal found
            found = laddergen.parse(self.own_text(GENERATORS_FILE) or "")
            return f"{len(found)} generator(s)" if found else "it names none"

        first = _told("generators.yaml", look)
        if not found:
            return [first]
        try:
            return [first, *self.each(found), *self.closed_to_checks()]
        except (SetupError, WorkspaceError, OSError, ValueError) as exc:
            return [first, *(Item(f"generator {e.gen.id}", "fail", str(exc)) for e in found)]

    def closed_to_checks(self) -> list[Item]:
        """Said once: which check writes there cannot be told without running it."""
        asked = self.ladder.worker.commands
        if not asked:
            asked = contained.level_of(
                self.project, contained.configured(self.s.raw.get("cascade"))
            )
        if asked != "contained":
            return []
        why = (
            "at the command level `contained` the folders and files of the generators are read-only "
            "for the checks too, so a check that writes them anew fails"
        )
        return [Item("generated places", "warn", why)]

    def each(self, found: list[LadderGenerator]) -> list[Item]:
        root = self.project
        cfg = SetupConfig.from_config((self.s.raw.get("new") or {}).get("setup"))
        tracked = owned.Tracked.now(root, [f for e in found for f in e.scripts])
        wrong = laddergen.problems(root, tracked, found, self.policy)
        said = laddergen.words(root, tracked, found, cfg)
        wrong += roundgen.words_missing(said)
        if self.policy is not None:
            closed = {"never": self.never, "append_only": self.append_only}
            wrong += roundgen.closed_anyway(
                tracked.files, [e.gen for e in found], self.policy, closed
            )
        when, out = laddergen.days(root), []
        for e, word, _ in said:
            g, item = e.gen, f"generator {e.gen.id}"
            bad = [why for gid, why in wrong if gid == g.id]
            if word != "no":
                bad += self.cannot_run(e, cfg)
            if bad:
                out.append(Item(item, "fail", "; ".join(dict.fromkeys(bad))))
            elif word == "no":
                why = f"refused on {when[g.id]}: it does not run, and its files stay as they are"
                out.append(Item(item, "ok", why))
            else:
                doubts = self.doubts(e, tracked.files)
                yes = f"approved on {when[g.id]}"
                out.append(Item(item, "warn" if doubts else "ok", "; ".join([yes, *doubts])))
        return out

    def cannot_run(self, e: LadderGenerator, cfg: SetupConfig) -> list[str]:
        """What would keep its command lines from running, as far as it can be told."""
        if not cfg.sandbox:
            return ["new.setup.sandbox is false, and a generator runs only in the sandbox"]
        root, steps = self.project, e.gen.steps()
        out = [setup_run.sandbox_problem(cfg), setup_run.interpreter_problem(root, cfg)]
        for step in steps:
            try:
                line = starts.read(step.command).line(root)
            except starts.NoScript:
                continue  # said already
            user = user_permissions_file()
            if why := setup_run.refusal(line, root, self.s.permissions, user, step.cwd):
                out.append(f"`{step.command}`: {why}")
        for s in e.gen.scratch:
            if link := next((d for d in self.links if owned.within(s, d)), ""):
                out.append(
                    f"it builds in {s}, and {link} is linked into the worktree, where a command can "
                    "only read it: name it under `scratch` or link it, not both"
                )
        for name in setup_run.missing_programs(steps, cfg):
            out.append(
                f"{name} is not on the sandbox's PATH: name its folder in new.setup.tool_dirs"
            )
        return [x for x in out if x]

    def no_packages(self, e: LadderGenerator, files: Iterable[str]) -> str:
        """The package managers of the project, by its lock ``files``, for which an offline command
        finds nothing here. Only those that a script of ``e`` names, or beside whose lock file it
        builds: a lock file alone, also among its inputs, says nothing of what it calls."""
        text = "\n".join(plainfile.text(self.project, s) for s in e.scripts)
        builds = [Path(s).parent for s in e.gen.scratch]
        out = {}
        for p in map(Path, sorted(files)):
            if (row := _PACKAGES.get(p.name)) is None:
                continue
            name, fill, installed, tool = row
            call = _CALLS.format(tool, _GO_ON if name == "go" else r"[\w@+-]")
            if p.parent not in builds and not re.search(call, text, re.MULTILINE):
                continue
            at = setup_run.cache_dir() / name
            if installed and (p.parent / installed).as_posix() in self.links:
                continue
            if at.is_dir() and any(at.iterdir()):
                continue
            # Its own packages are in there too, without a source.
            if name == "cargo" and "\nsource = " not in plainfile.text(self.project, p):
                continue
            out[name] = f"{name} (`{fill.format(at)}`)"
        if not out:
            return ""
        return (
            "it runs without the network, and llm-gate's package cache has nothing for "
            f"{', '.join(out.values())}. By its script, or by a lock file beside its `scratch`, it "
            "may need that: then fill it first (docs/LADDER.md §13)"
        )

    def asks_git(self, e: LadderGenerator) -> str:
        """The first of its scripts that calls git, by its text."""
        texts = ((s, plainfile.text(self.project, s)) for s in e.scripts)
        return next((s for s, text in texts if _ASKS_GIT.search(text)), "")

    def doubts(self, e: LadderGenerator, files: Iterable[str]) -> list[str]:
        g = e.gen
        out = [owned.warning(owned.unmarked(self.project, g.everything))]
        if g.online:
            out.append("it runs code of agents with the network, and the job then stays local")
        if g.databases and not setup_run.database_sockets():
            out.append("it needs a database, and no socket of one is here now")
        if not g.online:
            out.append(self.no_packages(e, files))
        if script := self.asks_git(e):
            out.append(
                f"{script} calls git, and a generator has no git repository in its sandbox, so that "
                "may fail: `find` or a glob lists files"
            )
        # What is installed is there to be read; other tools keep a state in their folder.
        links = [d for d in self.links if Path(d).name not in (".venv", "node_modules")]
        if links := [d for d in links if not any(owned.within(d, o) for o in g.owns)]:
            out.append(
                f"{_some(links)} is linked into the worktree, where a command can only read it: if "
                "this one writes there, it may fail"
            )
        if not g.check:
            out.append("it has no `check`, so it runs at the start and at the end of each run")
        if not e.inputs:
            out.append("it has no `inputs`, so it runs after every round that changed a file")
        return [x for x in out if x]

    # -- the job -------------------------------------------------------------------------
    def tasks(self, file: Path | list[Task]) -> list[Item]:
        """The list, and a line for each check that a task brings."""
        found: list[Task] = []

        def look() -> str:
            nonlocal found
            found = load_tasks(file, self.ladder.cfg.max_tasks)
            for t in found:
                for f in t.focus:
                    if why := self.no_focus(f.file):
                        raise SetupError(f"task {t.id}: focus: {why}")
            return f"{len(found)} task(s): {', '.join(t.id for t in found)}"

        first = _told("tasks", look)
        return [first, *(self.own_check(t.check) for t in found if t.check)]

    def own_check(self, check: project_checks.Check) -> Item:
        said = self.allowed(check.name, check)
        if said.status != "ok" or project_checks.the_projects(check, self.judges, self.project):
            return said
        if (like := project_checks.looks_like(check, self.judges)) is None:
            return said
        why = (
            f"{said.detail}; it looks like the project's check {like.name}, `{like.shown}`, in other "
            "words. A run takes them for two, so it stops when that one fails before any work: when "
            "it is the same, write it as the project does"
        )
        return Item(said.item, "warn", why)

    def no_focus(self, name: str) -> str:
        if self.policy is None:
            return "the permission rules cannot be read"
        root = self.project
        return closed(
            name,
            self.policy,
            protected=any(path_matches(g, root / name, root) for g in self.never),
            there=lambda: self.seen(name) and plainfile.is_file(root, name),
        )

    def branch(self, name: str, force: bool) -> Item | str:
        check_branch(self.project, name, force)
        if raw := filtered(self.project):
            raise SetupError(f"it would not be written: a filter rewrites {_some(raw)}")
        return name


def _some(names: list[str]) -> str:
    return ", ".join(names[:5]) + (f" and {len(names) - 5} more" if len(names) > 5 else "")


def gate(s: Settings, cfg: CascadeConfig) -> Item:
    """Does it answer now, and serve the models of the local levels? Nobody waits for it."""
    if not s.token:
        return Item("gate", "fail", "there is no gate token (LLM_GATE_TOKEN, token_file)")
    levels = [("1", cfg.fast_model)]
    if cfg.deep_model and cfg.deep_model != cfg.fast_model:
        levels.append(("1b", cfg.deep_model))
    found = find(
        list(dict.fromkeys([s.url, *s.urls])), s.token, _GATE_TIMEOUT_S, [m for _, m in levels]
    )
    hit = found.best or found.other
    if hit is None:
        why = "; ".join(
            f"{p.url}: " + ("the token is refused (401)" if p.status == 401 else p.why)
            for p in found.probes
        )
        return Item("gate", "fail", f"no gate answers: {why}")
    if hit.names is None:
        return Item("gate", "warn", f"{hit.url} answers, but not with a list of its models")
    said = [f"level {lv}: {m!r}" for lv, m in levels]
    gone = [f"level {lv}: {m!r}" for lv, m in levels if m not in hit.names]
    if not gone:
        return Item("gate", "ok", f"{hit.url} serves {', '.join(said)}")
    why = f"{hit.url} does not serve {', '.join(gone)} (it serves: "
    why += f"{', '.join(hit.names) or 'nothing'})"
    return Item("gate", "fail" if len(gone) == len(levels) else "warn", why)


def slot(held: Held | None) -> Item | str:
    if held is None:
        return "no GPU slot is asked for"
    state = held.slots.status(held.name)
    outer, _, lease = os.environ.get(LEASE_ENV, "").partition(":")
    if outer == held.name and held.slots.holds(Lease(outer, lease)):
        return f"{held.name}: this job has it"
    words = f"{held.name}: {held.slots.words(held.name)}"
    if not state["held"] and not state["wanted"]:
        return words
    if held.wait_s > 0:
        return Item("slot", "warn", f"{words}; a run waits up to {held.wait_s:g} s for it")
    return Item("slot", "fail", f"{words}, and a run would not wait for it")


__all__ = [
    "NOT_READY",
    "PREFLIGHT_SCHEMA",
    "Item",
    "gate",
    "run_preflight",
    "shown",
    "slot",
    "usage",
]

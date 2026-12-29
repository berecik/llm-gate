# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate do`` — a small job in the current folder, from the shell (docs/DO.md).

llm-gate do WORDS…                 the words are the task; no quotes needed
llm-gate do -                      the task from standard input
llm-gate do                        asks for one line (in a terminal)
llm-gate do -n WORDS…              dry run: says what it would do
llm-gate do --undo [ID]            take back what the last run here did
llm-gate do --background WORDS…    as a job in the background (docs/JOBS.md)
llm-gate do --memory               the notes of earlier runs that count here

The agent of ``llm-gate code`` with another front end: the folder is the current one, not
the top of its repository; one task, then the end; the summary of what changed comes from
llm-gate, not from the model; and what the file tools did can be taken back
(:mod:`.journal`). The permission checks are the agent's own, unchanged. What is stricter
here is given to them as rules (:func:`rules_for`).
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path, PurePath
from typing import Any, TextIO

import yaml

from llm_gate import paths
from llm_gate.agent.client import ChatClient, GateAway
from llm_gate.agent.gitplaces import repository
from llm_gate.agent.headless import (
    EXIT_CODES,
    RESULT_SCHEMA_VERSION,
    Options,
    ResultParser,
    SetupError,
    StderrEvents,
    build,
    exit_code,
    load_settings,
    memory_lines,
    result_json,
    wants_json,
)
from llm_gate.agent.journal import (
    Journal,
    JournalError,
    Net,
    find,
    prune,
    shown,
    undo,
    without_filled,
)
from llm_gate.agent.loop import Events
from llm_gate.agent.memory_run import MODES, memory_notices, snapshot_source
from llm_gate.agent.permissions import KEPT, Decision, Policy, RuleSet, command_matches
from llm_gate.agent.procgroup import orderly_stop, signals_held
from llm_gate.agent.repl import TermEvents, colour_diff
from llm_gate.agent.settings import Settings, user_permissions_file
from llm_gate.agent.tools import ToolResult
from llm_gate.agent.workspace import edits_diff
from llm_gate.knowledge.secrets import root_forbidden
from llm_gate.limits import amount, count

NAMES = 20  # files of one kind that the summary names
#: Files and folders that are compared before and after a run, to see what commands did.
MAX_ENTRIES = 20_000
#: Not looked into for that: they change by themselves.
_NOISE = frozenset(
    {".git", "node_modules", ".venv", "__pycache__", ".mypy_cache", ".ruff_cache", ".pytest_cache"}
)
#: Of the shipped allow list, what only reads. A dry run keeps the base rules that begin so.
READS = (
    *("ls", "pwd", "cat", "head", "tail", "wc", "file", "stat", "du", "tree", "echo", "which"),
    *("grep", "egrep", "fgrep", "rg", "diff", "cmp", "sort", "uniq", "cut", "tr", "basename"),
    *("dirname", "realpath", "date", "true", "false", "find", "jq", "git status", "git diff"),
    *("git log", "git show", "git blame", "git ls-files", "git rev-parse", "git grep"),
    *("git branch", "git stash list", "git remote -v", "git worktree list"),
    *("git remote get-url", "git config", "git describe", "git shortlog", "git reflog"),
    *("git merge-base", "git name-rev", "git rev-list", "git ls-tree", "git check-ignore"),
    *("git check-attr", "git count-objects", "git clean"),
)
#: No write anywhere: a deny rule of the session, which no other rule lifts.
NO_WRITES = "write:/**"
#: In the home folder: hidden files and folders are settings, keys and state.
_HOME_DENY = (
    *("write:.*", "write:.*/**"),
    *(f"read:{d}" for d in (".ssh", ".gnupg", ".config", ".aws", ".kube", ".password-store")),
)
NO_YES = (
    "there is no -y: inside the folder the file tools ask nothing, and what a command does cannot "
    "be held to the folder. Allow the program you mean, e.g. --allow 'bash:ffmpeg'"
)

JOB = """

# This run: a small job from the shell

A person typed one request at the shell in {root}. It may be any folder (photos, documents, \
data), not a software project; what is said above about code and tests is for jobs about code.
- Do exactly what was asked and nothing more. Be brief.
- Nobody can answer a question of yours. When the request can be read in two ways that would \
change files differently, only look at the files, say what the two readings are, and stop \
without changing anything.
- To change files use move, copy, mkdir, delete, edit and write, one call per file; several \
calls may go in one reply. Do not use mv, cp, rm, sed -i or a script for it: only what \
these tools did can be undone.
- Touch nothing outside this folder.
- glob leaves out what git ignores and folders like build and dist; ls and find show all.
- At the end answer the question, or say in a few lines what you did. The list of changed \
files is printed for you."""
MACHINE = """
- search_knowledge with project "*" also finds the state of this machine: services, disks, \
memory, GPUs."""
DRY = """
- This is a DRY RUN. Nothing may be changed, and every call that changes something is \
refused. Look at the files, then say exactly what you would do, file by file."""


def parser() -> ResultParser:
    p = ResultParser(
        prog="llm-gate do",
        usage="llm-gate do [options] WORDS…  |  llm-gate do [options] -  |  llm-gate do --undo [ID]",
        description="A small job in the current folder, done by your own model through llm-gate.",
        epilog="Options come before the task: from its first word on all is text. See docs/DO.md.",
    )
    p.add_argument("-C", "--cwd", default=".", metavar="DIR", help="the folder (default: here)")
    p.add_argument("-m", "--model", default="", metavar="NAME", help="served model")
    p.add_argument(
        "-n", "--dry-run", action="store_true", help="change nothing, say what would be done"
    )
    p.add_argument("--output", choices=("text", "json"), default="text")
    p.add_argument("--max-steps", type=int, default=0, help="model turns (default: do.max_steps)")
    p.add_argument("--max-time", type=float, default=0.0, help="seconds (default: do.max_time_s)")
    p.add_argument(
        "--allow",
        action="append",
        default=[],
        metavar="KIND:PATTERN",
        help="allow for this run without asking, e.g. 'bash:ffmpeg' (bash, read or web)",
    )
    p.add_argument("--deny", action="append", default=[], metavar="KIND:PATTERN")
    p.add_argument("--here", action="store_true", help="work in the home folder itself")
    p.add_argument(
        "--undo", action="store_true", help="take back the last run in this folder, or run ID"
    )
    p.add_argument(
        "--background",
        action="store_true",
        help="as a job (llm-gate job); in a git repository on a branch of its own",
    )
    p.add_argument("-v", "--verbose", action="store_true", help="more output, and the whole diff")
    p.add_argument(
        "--memory", action="store_true", help="show the notes of earlier runs that count here"
    )
    p.add_argument("--no-memory", action="store_true", help="without those notes, and keep none")
    p.add_argument(
        "--remember",
        choices=MODES,
        default="",
        help="keep notes for later runs: after a question, by itself, or not at all",
    )
    p.add_argument("-y", "--yes", action="store_true", help=argparse.SUPPRESS)
    return p


_VALUED = (
    *("--cwd", "--model", "--output", "--max-steps", "--max-time", "--allow", "--deny"),
    "--remember",
)


def split_line(argv: Sequence[str]) -> tuple[list[str], list[str]]:
    """The options, and the words of the task: from the first argument on that is neither
    an option nor the value of one. ``--`` ends the options, too."""
    i = 0
    while i < len(argv):
        a = argv[i]
        if a == "--":
            return list(argv[:i]), list(argv[i + 1 :])
        if a == "-" or not a.startswith("-"):
            break
        if a.startswith("--"):  # a shortened one is argparse's to judge
            takes = "=" not in a and any(v.startswith(a) for v in _VALUED)
        else:  # -m NAME, -mNAME, -nm NAME
            at = next((k for k, c in enumerate(a) if c in "Cm"), 0)
            takes = at == len(a) - 1
        i += 2 if takes else 1
    return list(argv[:i]), list(argv[i:])


# -- the settings, the folder and its rules ----------------------------------------------------


@dataclass
class DoConfig:
    """``agent.yaml do``."""

    model: str = ""
    max_steps: int = 30
    max_time_s: float = 300.0
    knowledge: bool = False
    cloud: bool = False
    keep_runs: int = 20
    keep_days: float = 14.0
    max_mb: float = 200.0

    @classmethod
    def from_config(cls, cfg: Any) -> DoConfig:
        """:class:`ValueError`, naming the key, for what cannot be meant."""

        def block(value: Any, name: str) -> Mapping[str, Any]:
            if value is None:
                return {}
            if not isinstance(value, Mapping):
                raise ValueError(f"{name} must be a mapping")  # noqa: TRY004 — a config error
            return value

        def flag(name: str) -> bool:
            value = c.get(name, False)
            if not isinstance(value, bool):
                raise ValueError(f"do.{name} must be true or false")  # noqa: TRY004
            return value

        c = block(cfg, "do")
        u = block(c.get("undo"), "do.undo")
        return cls(
            model=str(c.get("model") or ""),
            max_steps=count(c.get("max_steps", cls.max_steps), "do.max_steps"),
            max_time_s=amount(c.get("max_time_s", cls.max_time_s), "do.max_time_s"),
            knowledge=flag("knowledge"),
            cloud=flag("cloud"),
            keep_runs=count(u.get("keep_runs", cls.keep_runs), "do.undo.keep_runs"),
            keep_days=amount(u.get("keep_days", cls.keep_days), "do.undo.keep_days"),
            max_mb=amount(u.get("max_mb", cls.max_mb), "do.undo.max_mb"),
        )


def refused_folder(root: Path, *, here: bool) -> str:
    """Why no job runs in ``root`` (a resolved path); ``""`` = one may."""
    home = Path(os.path.realpath(Path.home()))
    state = Path(os.path.realpath(paths.state_root()))
    if not root.is_dir():
        return f"{root} is not a folder"
    if root == home:
        if here:
            return ""
        return f"{root} is your home folder; go to the folder you mean, or say --here"
    if root == Path(root.anchor) or root in home.parents:
        return f"{root} holds the whole system or every home folder; go to the folder you mean"
    # The second one: a file system that does not tell upper from lower case.
    if root_forbidden(root) or root_forbidden(PurePath(str(root).lower())):
        return f"{root} is a place for settings and keys; no job runs there"
    if KEPT.intersection(p.casefold() for p in root.parts):
        return f"{root} is inside a .git or .llm-gate folder; no job runs there"
    if state in (root, *root.parents):
        return f"{root} is where llm-gate keeps its own state; no job runs there"
    return ""


def rules_for(root: Path, s: Settings, *, dry_run: bool) -> tuple[Policy, list[str]]:
    """The rules of a job in ``root``, and what to tell the person about them. The
    layers of ``llm-gate code``, but:

    * a permissions file in the folder, or at the top of the repository around it, only
      makes the rules tighter: what it allows does not count. Paths in the one at the top
      are taken from there;
    * below the top of a repository every git command asks: git acts on all of it;
    * nothing is written outside the folder, also where a rule of the user allows it;
    * a dry run has no allow rules for commands but those for reading.
    """
    found = repository(root)
    top = found[0] if found is not None else root
    base = RuleSet.of(s.permissions, "agent.yaml permissions")
    tight: dict[str, dict[str, list[str]]] = {"ask": {}, "deny": {}}
    asked: list[str] = []
    notes: list[str] = []
    user = RuleSet()
    for place in dict.fromkeys((root, top)):
        policy = Policy.load(place, s.permissions, user_permissions_file())
        user, given = policy.user, policy.project.as_dict()
        asked += policy.project.ask_assignments
        if given.pop("allow", None) or policy.ignored_web:
            notes.append(f"what {policy.project.source} allows does not count in a job")
        for verdict, kinds in given.items():
            for kind, patterns in kinds.items():
                for pat in patterns:
                    if place != root and kind in ("read", "write") and pat[:1] not in ("/", "~"):
                        pat = f"{top}/{pat.removeprefix('./')}"
                    tight[verdict].setdefault(kind, []).append(pat)
    if top != root:
        tight["ask"].setdefault("bash", []).append("git")
        notes.append(f"the folder is in the git repository {top}: git commands ask")
    mine = user.as_dict()
    mine.get("allow", {}).pop("write", None)
    if dry_run:
        mine.get("allow", {}).pop("bash", None)
        base = _reading(base)
    out = Policy(
        root,
        base=base,
        user=RuleSet(mine, user.source, user.ask_assignments),
        project=RuleSet(
            tight, "the permissions files of the folder and its repository", tuple(asked)
        ),
    )
    return out, notes


def _reading(rules: RuleSet) -> RuleSet:
    """``rules`` with only those allow rules for commands that begin with one of READS;
    the guards of the base layer still hold for them (``find -delete`` asks)."""
    data = rules.as_dict()
    allow = data.setdefault("allow", {})
    allow["bash"] = [
        p for p in allow.get("bash", []) if any(command_matches(r, p.split()) for r in READS)
    ]
    return RuleSet(data, rules.source, rules.ask_assignments)


def may_have_changed(commands: Sequence[Mapping[str, Any]], root: Path, s: Settings) -> list[str]:
    """Those of the run's commands that are not known to have only read."""
    policy = Policy(root, base=_reading(RuleSet.of(s.permissions)))
    policy.forbid(*NO_WRITES.split(":", 1))
    lines = dict.fromkeys(str(c["command"]) for c in commands)
    return [c for c in lines if not policy.check_bash(c, policy.root).allowed]


# -- what changed ------------------------------------------------------------------------------


def listing(root: Path) -> dict[str, tuple[Any, ...]] | None:
    """Every file and folder below ``root`` with what shows a change of it; ``None`` when
    there are more than :data:`MAX_ENTRIES`."""
    out: dict[str, tuple[Any, ...]] = {}
    state = os.path.realpath(paths.state_root())
    todo = [str(root)]
    while todo:
        here = todo.pop()
        try:
            with os.scandir(here) as entries:
                for e in entries:
                    if e.name in _NOISE or e.path == state:
                        continue
                    if len(out) >= MAX_ENTRIES:
                        return None
                    rel = os.path.relpath(e.path, root)
                    if e.is_dir(follow_symlinks=False):
                        out[f"{rel}/"] = ()
                        todo.append(e.path)
                    else:
                        st = e.stat(follow_symlinks=False)
                        out[rel] = (st.st_mode, st.st_size, st.st_mtime_ns)
        except OSError:
            continue  # gone meanwhile, or closed to us
    return out


def by_others(
    before: dict[str, tuple[Any, ...]] | None,
    after: dict[str, tuple[Any, ...]] | None,
    known: set[str],
    net: Net,
) -> list[dict[str, str]] | None:
    """What changed, but not by a file tool: a command did it, or somebody meanwhile.
    ``known``: the paths the tools touched. ``None`` = too many files to tell."""
    if before is None or after is None:
        return None
    known = known - set(net.since)
    added = without_filled(n for n in after if n not in before and n.rstrip("/") not in known)
    gone = without_filled(n for n in before if n not in after and n.rstrip("/") not in known)
    changed = [n for n in after if n not in known and n in before and before[n] != after[n]]
    out = [{"path": n, "change": "added"} for n in added]
    out += [{"path": n, "change": "deleted"} for n in gone]
    out += [{"path": n, "change": "modified"} for n in changed]
    return sorted(out, key=lambda x: x["path"])


def files_changed(net: Net, others: list[dict[str, str]] | None) -> list[dict[str, str]]:
    rows: dict[str, dict[str, str]] = {o["path"]: dict(o) for o in others or []}
    for change, names in (
        ("added", net.added),
        ("deleted", net.deleted),
        ("modified", net.modified),
    ):
        rows.update({n: {"path": n, "change": change} for n in names})
    rows.update({b: {"path": b, "change": "moved", "from": a} for a, b in net.moved})
    return [rows[n] for n in sorted(rows)]


# -- the terminal ------------------------------------------------------------------------------


class DoEvents(TermEvents):
    """The front end of the interactive mode with one line per call. ``verbose``: the
    first lines of each result, too (the diff comes at the end)."""

    def __init__(self, out: TextIO, reader: Callable[[str], str], *, verbose: bool) -> None:
        super().__init__(out, reader=reader)
        self.verbose = verbose

    def tool_end(
        self, name: str, args: dict[str, Any], result: ToolResult, decision: Decision
    ) -> None:
        if not result.ok or (self.verbose and not result.display):
            super().tool_end(name, args, result, decision)


@dataclass
class Job:
    root: Path
    task: str
    options: Options
    output: str = "text"
    dry_run: bool = False
    here: bool = False
    verbose: bool = False
    #: Can a person be asked? Else what asks is refused and listed.
    terminal: bool = False
    out: TextIO = field(default_factory=lambda: sys.stdout)
    err: TextIO = field(default_factory=lambda: sys.stderr)
    reader: Callable[[str], str] = input


def run_job(job: Job, *, settings: Settings | None = None, client: ChatClient | None = None) -> int:
    started = time.monotonic()
    root = job.root
    events: Events
    if job.terminal:
        events = DoEvents(job.out, job.reader, verbose=job.verbose)
    else:
        events = StderrEvents(job.err) if job.verbose else Events()
    try:
        s = settings or load_settings()
        cfg = DoConfig.from_config(s.raw.get("do"))
        s.model = cfg.model or s.model
        s.limits.max_steps = cfg.max_steps
        s.limits.max_wall_s = cfg.max_time_s
        own = bool(s.knowledge.get("enabled", True))
        s.knowledge = {**s.knowledge, "enabled": cfg.knowledge and own}
        rules, notices = rules_for(root, s, dry_run=job.dry_run)
        built = build(
            replace(job.options, deny=(*job.options.deny, *_denied(job))),
            root,
            # A dry run asks nothing: a yes could change something.
            interactive=job.terminal and not job.dry_run,
            events=events,
            settings=s,
            client=client,
            cloud=cfg.cloud,
            rules=rules,
            job=JOB.format(root=root)
            + (MACHINE if s.knowledge["enabled"] and snapshot_source() else "")
            + (DRY if job.dry_run else ""),
        )
    except (SetupError, ValueError, yaml.YAMLError, OSError) as exc:
        return _usage(str(exc), job.output, job.out, job.err)
    except GateAway as exc:
        return _usage(str(exc), job.output, job.out, job.err, "gate_unreachable")
    keeps = cfg.keep_runs > 0
    journal = Journal(root, built.session.id, task=job.task, max_mb=cfg.max_mb, enabled=keeps)
    built.agent.tools = journal.wrap(built.agent.tools)
    if job.terminal:
        about = memory_notices(built.memory.report()) if built.memory is not None else []
        for n in (*notices, *about):
            events.notice(n)
    before = listing(root)
    protected = built.policy.protected_state()
    result = built.agent.run(job.task)
    with signals_held():  # what was done is written down and said, also after Ctrl-C
        broken = built.policy.changed_rules(protected)
        if broken and result.stop_reason != "interrupted":
            built.agent.refuse_run(broken)
        net = journal.net()
        known = {rel for op in journal.ops if not op.idle for rel in op.marks}
        others = by_others(before, listing(root), known, net)
        ran = may_have_changed(built.ctx.commands, root, s)
        kept = journal.finish(ran, others or [])
        if keeps:
            prune(cfg.keep_runs, cfg.keep_days)
        result.error = "; ".join(x for x in (result.error, broken, journal.problem) if x)
        code = exit_code(result.stop_reason, len(built.agent.refused))
        files = files_changed(net, others)
        diff, _ = edits_diff(root, built.ctx.originals)
        report = {
            **result_json(built, result, diff, files, code, 0.0, None, False),
            "kind": "do",
            "dry_run": job.dry_run,
            "not_by_tools": others,
            "undo": {"id": journal.id, "too_large": journal.lost, "commands": journal.commands}
            if kept
            else None,
            "notices": notices,
            "wall_s": round(time.monotonic() - started, 2),
        }
        if job.output == "json":
            job.out.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        else:
            _summary(job, report, net, journal, events)
        job.out.flush()
    return code


def _denied(job: Job) -> list[str]:
    """What the rules of the session forbid, besides ``--deny``."""
    out = [NO_WRITES] if job.dry_run else []
    if job.here:
        out += _HOME_DENY
    state = Path(os.path.realpath(paths.state_root()))
    if job.root in state.parents:
        out += [f"write:{state}", f"write:{state}/**"]
    return out


def _summary(job: Job, r: dict[str, Any], net: Net, journal: Journal, events: Events) -> None:
    """What the run came to: in the terminal below the answer, else on standard error,
    with the answer alone on standard output."""
    to = job.out if job.terminal else job.err
    if isinstance(events, TermEvents):
        events._nl()
    elif r["final"]:
        job.out.write(r["final"].rstrip() + "\n")
        job.out.flush()
    if job.verbose and r["diff"]:
        style = events.st if isinstance(events, TermEvents) else None
        diff = str(r["diff"])
        to.write(colour_diff(diff, style, max_lines=sys.maxsize) if style else diff.rstrip())
        to.write("\n")
    lines = []

    def named(what: str, names: Sequence[str]) -> None:
        if names:
            more = f" … and {len(names) - NAMES} more" if len(names) > NAMES else ""
            lines.append(f"{what} {len(names)}: {', '.join(names[:NAMES])}{more}")

    named("moved", [f"{shown(a)} → {shown(b)}" for a, b in net.moved])
    for what, some in (("added", net.added), ("changed", net.modified), ("deleted", net.deleted)):
        named(what, [shown(n) for n in some])
    others = r["not_by_tools"]
    if others:
        verb = {"modified": "changed"}
        rows = [f"{verb.get(o['change'], o['change'])} {shown(o['path'])}" for o in others]
        named("not by the file tools (a command, or somebody meanwhile)", rows)
    if not lines:
        lines.append("dry run: nothing was changed" if job.dry_run else "nothing was changed")
    if others is None:
        lines.append(f"more than {MAX_ENTRIES} files here: what commands changed is not listed")
    if undo_ := r["undo"]:
        if any(not op.idle for op in journal.ops):
            at = (
                ""
                if Path(os.path.realpath(".")) == job.root
                else f"-C {shlex.quote(str(job.root))} "
            )
            lines.append(f"undo: llm-gate do {at}--undo")
            if repository(job.root) is not None:
                lines.append("this is in a git repository: git diff shows the changes, too")
        named("too large to keep for undo", [shown(n) for n in undo_["too_large"]])
        named("commands, which undo does not take back", [f"`{c}`" for c in undo_["commands"]])
    for x in r["refused"]:
        lines.append(f"refused {x['tool']}: {x['target']} ({x['reason']})")
    if not job.terminal:
        lines += [f"note: {n}" for n in r["notices"]]
    lines += memory_lines(r)
    if r["error"]:
        lines.append(f"error: {r['error']}")
    lines.append(
        f"[{r['stop_reason']}] {r['steps']} steps, {r['tokens']['total']} tokens, {r['wall_s']} s"
    )
    to.write("\n".join(lines) + "\n")
    to.flush()


def _usage(message: str, output: str, out: TextIO, err: TextIO, reason: str = "usage") -> int:
    """What kept the job from starting: as text on ``err``, or as the JSON result."""
    code = EXIT_CODES[reason]
    if output == "json":
        head = {"version": RESULT_SCHEMA_VERSION, "kind": "do", "status": "error"}
        said = {**head, "stop_reason": reason, "exit_code": code, "error": message}
        out.write(json.dumps(said) + "\n")
    else:
        err.write(f"llm-gate do: {message}\n")
    return code


# -- undo --------------------------------------------------------------------------------------


def run_undo(root: Path, run_id: str, output: str, out: TextIO, err: TextIO) -> int:
    """0 = all of it was taken back, 3 = not all of it (said which), 1 = nothing was,
    2 = there is no such run."""
    report: dict[str, Any] = {"version": RESULT_SCHEMA_VERSION, "kind": "undo"}
    try:
        journal = find(root, run_id)
    except JournalError as exc:
        return _usage(str(exc), output, out, err)
    report |= {"id": journal.id, "project": str(journal.root)}
    try:
        with signals_held():
            done = undo(journal)
    except JournalError as exc:
        if output == "json":
            report |= {"status": "error", "exit_code": 1, "error": str(exc)}
            out.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        else:
            err.write(f"llm-gate do: {exc}\n")
        return 1
    code = EXIT_CODES["done_with_refusals"] if done.left else 0
    if output == "json":
        report |= {"status": "incomplete" if code else "ok", "exit_code": code, "error": ""}
        report |= {"moved_back": [{"from": a, "to": b} for a, b in done.moved_back]}
        report |= {"restored": done.restored, "removed": done.removed, "left": done.left}
        out.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        return code
    out.write(f"run {journal.id} in {journal.root}: {shown(journal.task)}\n")
    rows = [
        ("moved back", [f"{shown(a)} → {shown(b)}" for a, b in done.moved_back]),
        ("restored", [shown(x) for x in done.restored]),
        ("removed", [shown(x) for x in done.removed]),
    ]
    for what, names in rows:
        if names:
            more = f" … and {len(names) - NAMES} more" if len(names) > NAMES else ""
            out.write(f"{what} {len(names)}: {', '.join(names[:NAMES])}{more}\n")
    if not any(names for _, names in rows):
        out.write("the file tools changed nothing in it\n")
    out.writelines(f"not taken back — {shown(x)}\n" for x in done.left)
    return code


def _leaves(rule: str) -> bool:
    """An allow rule for writing that is not about the folder (a relative one always is)."""
    kind, _, pattern = rule.partition(":")
    return kind.strip() == "write" and pattern.strip()[:1] in ("/", "~")


# -- the command -------------------------------------------------------------------------------


def main(
    argv: list[str] | None = None,
    *,
    out: TextIO | None = None,
    err: TextIO | None = None,
    reader: Callable[[str], str] = input,
    terminal: bool | None = None,  # None = are standard input and output one?
) -> int:
    out, err = out or sys.stdout, err or sys.stderr
    options, words = split_line(sys.argv[1:] if argv is None else argv)
    p = parser()
    if wants_json(options):
        p.report = lambda message: _usage(message, "json", out, err)
    a = p.parse_args(options)

    def refuse(message: str) -> int:
        return _usage(message, a.output, out, err)

    if terminal is None:
        terminal = sys.stdin is not None and sys.stdin.isatty() and sys.stdout.isatty()
    terminal = terminal and a.output == "text"  # a question would stand in the JSON
    root = Path(os.path.realpath(a.cwd))
    if a.yes:
        return refuse(NO_YES)
    try:
        count(a.max_steps, "--max-steps")
        amount(a.max_time, "--max-time")
    except ValueError as exc:
        return refuse(str(exc))
    if a.undo:
        if len(words) > 1 or a.dry_run:
            return refuse("--undo takes at most the ID of a run, and no --dry-run")
        return run_undo(root, "".join(words), a.output, out, err)
    if a.memory:
        from llm_gate.agent.memory_cli import main as memory_main

        if words:
            return refuse("--memory shows the notes and takes no task")
        as_json = ["--json"] if a.output == "json" else []
        return memory_main(["list", "--here", "-C", str(root), *as_json], out=out, err=err)
    if a.no_memory and a.remember:
        return refuse("--no-memory keeps nothing, so it takes no --remember")
    if any(_leaves(r) for r in a.allow):
        return refuse("--allow write: takes a path in the folder; nothing is written outside it")
    if a.dry_run and a.allow:
        return refuse("--dry-run changes nothing, so it takes no --allow")
    if a.background:
        from llm_gate.agent.job_cli import NO_REMEMBER, begin

        if a.dry_run:
            return refuse("--background takes no --dry-run")
        if a.remember:
            return refuse(NO_REMEMBER)
        same = ("model", "allow", "deny", "max_time", "max_steps", "no_memory")
        given = {k: getattr(a, k) for k in same}
        task = sys.stdin.read() if words == ["-"] else " ".join(words)
        how = {**given, "here": a.here}
        return begin(root, task, how, as_json=a.output == "json", out=out, err=err)
    if why := refused_folder(root, here=a.here):
        return refuse(why)
    try:
        if words == ["-"]:
            task = sys.stdin.read()
        elif not words and terminal:
            task = reader("What should be done here? ")
        else:
            task = " ".join(words)
        if not task.strip():
            return refuse("no task: write it after the options, or '-' to read it from stdin")
        job = Job(
            root,
            task,
            Options(
                cwd=root,
                model=a.model,
                max_steps=a.max_steps,
                max_time=a.max_time,
                allow=tuple(a.allow),
                deny=tuple(a.deny),
                memory="off" if a.no_memory else "on",
                remember="off" if a.dry_run else a.remember,  # it changes nothing
                # An answer that a program reads may go anywhere, as that of `code -p`.
                private_notes=terminal,
            ),
            output=a.output,
            dry_run=a.dry_run,
            here=root == Path(os.path.realpath(Path.home())),
            verbose=a.verbose,
            terminal=terminal,
            out=out,
            err=err,
            reader=reader,
        )
        with orderly_stop():
            return run_job(job)
    except EOFError:
        return refuse("no task")
    except KeyboardInterrupt:
        err.write("\n")
        return EXIT_CODES["interrupted"]


__all__ = ["DoConfig", "Job", "main", "parser", "refused_folder", "rules_for", "run_job"]

# SPDX-License-Identifier: AGPL-3.0-or-later
"""Building an agent for a project, and running one task without a person.

``llm-gate code -p "task"`` runs the task to its end and prints either the
final text (``--output text``) or one JSON object (``--output json``, the
schema is :data:`RESULT_SCHEMA_VERSION` and documented in
``docs/CODING-AGENT.md``). Nothing can be asked: an action that would need
the owner's word is refused and listed under ``refused``.

The exit code says how it ended (:data:`EXIT_CODES`). Another program — the
cascade, an MCP tool, Claude Code through its shell — can use it as a local
worker; with ``--worktree`` the work happens in a fresh git worktree and the
result is a diff, the owner's working tree untouched.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, NoReturn, TextIO

from llm_gate.agent import contained
from llm_gate.agent.client import ChatClient, Completion, GateAway
from llm_gate.agent.cloud import fallback_allowed
from llm_gate.agent.handover import clean_new_files
from llm_gate.agent.idle import Repeats, repeat_limit
from llm_gate.agent.loop import Agent, Events, RunResult, target_of
from llm_gate.agent.memory import MemoryConfig, memory_dir
from llm_gate.agent.memory_run import RunMemory, open_memory
from llm_gate.agent.permissions import Decision, Policy, parse_rule, refused_by_rule
from llm_gate.agent.prompt import system_prompt
from llm_gate.agent.session import Session, list_sessions
from llm_gate.agent.settings import (
    GateConfigError,
    NoGateError,
    Settings,
    user_instructions_file,
    user_permissions_file,
)
from llm_gate.agent.setup_run import links_given, links_wanted, worktree_links
from llm_gate.agent.tools import ToolContext, ToolResult
from llm_gate.agent.webtools import WebJob, guidance, open_web
from llm_gate.agent.workspace import Tracker, WorkspaceError, Worktree

RESULT_SCHEMA_VERSION = 1

# stop reason → exit code. "done" with refused actions exits 3.
EXIT_CODES: dict[str, int] = {
    "done": 0,
    "upstream_error": 1,
    "gate_unreachable": 1,
    "usage": 2,
    "done_with_refusals": 3,
    "max_steps": 4,
    "no_progress": 4,
    "time_limit": 5,
    "context_full": 6,
    "empty_reply": 6,
    "interrupted": 130,
}


def exit_code(stop_reason: str, refused: int) -> int:
    if stop_reason == "done" and refused:
        return EXIT_CODES["done_with_refusals"]
    return EXIT_CODES.get(stop_reason, 1)


class ResultParser(argparse.ArgumentParser):
    """A command line whose errors also reach a program: ``report`` gets the
    message before the usual text on standard error and exit code 2."""

    report: Callable[[str], object] | None = None

    def error(self, message: str) -> NoReturn:
        if self.report is not None:
            self.report(message)
        super().error(message)


def has_flag(argv: Sequence[str], flag: str, shortest: str) -> bool:
    """Is ``flag`` given, for a command line that argparse did not accept?
    ``shortest`` is its shortest abbreviation that argparse takes."""
    options = argv[: argv.index("--")] if "--" in argv else argv
    return any(a.startswith(shortest) and flag.startswith(a) for a in options)


def wants_json(argv: Sequence[str]) -> bool:
    """Does ``argv`` ask for ``--output json``? Read before argparse, which may
    refuse the line: the last ``text`` or ``json`` counts, other values do not."""
    options = list(argv[: argv.index("--")] if "--" in argv else argv)
    wanted = ""
    for i, a in enumerate(options):
        name, eq, value = a.partition("=")
        if name.startswith("--o") and "--output".startswith(name):
            value = value if eq else "".join(options[i + 1 : i + 2])
            wanted = value if value in ("text", "json") else wanted
    return wanted == "json"


class SetupError(Exception):
    """Bad options or configuration (exit 2)."""


@dataclass
class Options:
    """What the command line says about one agent."""

    cwd: Path
    model: str = ""
    max_steps: int = 0
    max_time: float = 0.0
    allow: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()
    resume: str | None = None  # a session id, "" = the last one here
    worktree: bool = False
    keep_worktree: bool = False
    link: tuple[str, ...] = ()  # --link, () = by worktree.link
    links: Mapping[str, Path] = field(default_factory=dict)  # Worktree.targets
    returns_diff: bool = False  # cwd is a worktree made for this run (permissions.Policy)
    own_history: bool = False  # git shows only what led to this worktree (permissions.Policy)
    #: The notes of earlier runs (docs/MEMORY.md): "on" for a run that a person started,
    #: "worker" for one whose answer goes to a program (it gets notes only with
    #: ``memory.workers: recall``, and keeps none).
    memory: str = "off"
    remember: str = ""  # ask, auto or off; "" = by memory.auto
    #: False: the text of this run may go to a cloud model, so it gets no private notes.
    private_notes: bool = True
    idle_steps: int = 0  # Agent.idle_steps; only for a run that has to change something
    commands: str = ""  # --commands: the level of :mod:`.contained`, "" = by the configuration


@dataclass
class Built:
    agent: Agent
    settings: Settings
    policy: Policy
    ctx: ToolContext
    session: Session
    resumed: bool
    memory: RunMemory | None = None
    said: tuple[str, ...] = ()  # about the sandbox of its commands, and keys of no meaning


def build(
    opts: Options,
    root: Path,
    *,
    interactive: bool,
    events: Events | None = None,
    settings: Settings | None = None,
    client: ChatClient | None = None,
    session_dir: Path | None = None,
    project: Path | None = None,
    cloud: bool = True,
    privacy: str = "",
    web_job: WebJob | None = None,
    rules: Policy | None = None,
    job: str = "",
) -> Built:
    """``rules``: those of the whole job, read before its first run; else the files are
    read now. ``project``: whose privacy class counts, and whose passages are searched,
    when ``root`` is a worktree of it.
    ``privacy``: that class, where the caller has decided it already. ``web_job``: what
    this agent shares with the others of a cascade or ladder.
    ``job``: an addition to the system prompt.
    ``cloud=False``: never let the gate fall back to Claude, whatever the class.
    :class:`GateAway` when no gate came back in time (``gate_wait_s``)."""
    s = settings or load_settings()
    if opts.model:
        s.model = opts.model
    if opts.max_steps:
        s.limits.max_steps = opts.max_steps
    if opts.max_time:
        s.limits.max_wall_s = opts.max_time
    if client is None:
        if not s.token:
            raise SetupError(
                "LLM_GATE_TOKEN is not set: the gate needs its token (export it, or name "
                "an environment file only you can read as token_file in agent.yaml)"
            )
        try:
            s.find_gate()
        except NoGateError as exc:
            raise SetupError(str(exc)) from exc
        client = ChatClient(s.url, s.token, **client_options(s))
    try:
        web = open_web(s, root, project or root, privacy=privacy, job=web_job)
    except ValueError as exc:
        raise SetupError(str(exc)) from exc
    how: dict[str, Any] = {
        "links": opts.links,
        "returns_diff": opts.returns_diff,
        "own_history": opts.own_history,
        "project_web": web is not None and web.settings.project_rules,
    }
    try:
        if rules is not None:
            policy = rules.for_run(root, **how)
        else:
            policy = Policy.load(root, s.permissions, user_permissions_file(), **how)
    except ValueError as exc:
        raise SetupError(f"permissions: {exc}") from exc
    for verdict, given in (("allow", opts.allow), ("deny", opts.deny)):
        for text in given:
            try:
                kind, pattern = parse_rule(text)
            except ValueError as exc:
                raise SetupError(str(exc)) from exc
            (policy.grant if verdict == "allow" else policy.forbid)(kind, pattern)
    said = list(policy.unknown_keys)
    if opts.returns_diff and not policy.box_settled:
        try:
            told = contained.attach(
                policy, s, project or root, opts.commands, web_job if web_job else WebJob()
            )
        except ValueError as exc:
            raise SetupError(str(exc)) from exc
        said += [told] if told else []
    if events is not None:
        for note in said:
            events.notice(note)
    job = "\n\n".join(x for x in (job, contained.guidance(policy.box)) if x)
    # In a project that holds llm-gate's state (a home folder under git) the notes are still
    # no project files: written there by hand they would pass every question.
    if root.resolve() in (notes := memory_dir().resolve()).parents:
        for kind in ("read", "write"):
            policy.forbid(kind, f"{notes}/**")
    ctx = ToolContext(root, policy, s, client, web=web, project=project, privacy=privacy)
    if opts.returns_diff:  # a worker: nobody is there to see that it is stuck
        try:
            ctx.repeats = Repeats(repeat_limit(s.raw))
        except ValueError as exc:
            raise SetupError(f"agent.yaml: {exc}") from exc
    session, resumed = _session(opts, root, s.model, session_dir)
    cloud = cloud and _cloud_allowed(project or root, root, s)
    memory = None
    uses = _uses_memory(opts, s)
    if uses:
        # Private notes only where no text of the run can leave: not to Claude, and not in a
        # query or an address of the web tools.
        web_open = web is not None and not web.closed and not web.settings.allow_private
        try:
            memory = open_memory(
                s,
                root,
                project or root,
                mode="off" if opts.memory == "worker" else opts.remember,
                interactive=interactive,
                events=events,
                run=session.id,
                private=opts.private_notes and not cloud and not web_open,
                privacy=privacy,
            )
        except ValueError as exc:
            raise SetupError(f"agent.yaml: {exc}") from exc
    agent = Agent(
        s,
        client,
        ctx,
        system=system_prompt(
            root,
            instruction_files=s.instruction_files,
            max_chars=s.instructions_max_chars,
            knowledge=bool(s.knowledge.get("enabled", True)),
            web=guidance(web) if web is not None else "",
            job=job,
            owner=user_instructions_file() if uses else None,
            notes=memory.prompt if memory is not None else "",
            links=not opts.returns_diff,
        ),
        session=session,
        events=events,
        interactive=interactive,
    )
    agent.cloud = cloud
    agent.idle_steps = opts.idle_steps
    if resumed:
        agent.resume(session)
    if memory is not None:
        agent.tools.update(memory.tools())
        if memory.recalled.private:
            agent.holds_private_notes()
    return Built(agent, s, policy, ctx, session, resumed, memory, tuple(said))


def _uses_memory(opts: Options, s: Settings) -> bool:
    """Does this run get ``ai.md`` and the notes, by its kind and ``memory.workers``?"""
    if opts.memory != "worker":
        return opts.memory == "on"
    try:
        return MemoryConfig.from_config(s.raw.get("memory")).workers == "recall"
    except ValueError as exc:
        raise SetupError(f"agent.yaml: {exc}") from exc


def client_options(s: Settings) -> dict[str, Any]:
    """The timeouts and addresses of a :class:`ChatClient`."""
    return {
        "connect_s": s.connect_s,
        "first_byte_s": s.first_byte_s,
        "idle_s": s.idle_s,
        "gate_wait_s": s.gate.gate_wait_s,
        "probe_s": s.gate.probe_timeout_s,
        "urls": s.urls,
    }


def _cloud_allowed(project: Path, root: Path, s: Settings) -> bool:
    """By the project's class; and its instruction files, which go into the
    system prompt, must be its own (not links to somewhere else)."""
    top = root.resolve()
    if any(top not in (root / f).resolve().parents for f in s.instruction_files):
        return False
    return fallback_allowed(project, s.raw)[0]


def load_settings() -> Settings:
    """``agent.yaml`` and the environment; a bad gate setting is a :class:`SetupError`."""
    try:
        return Settings.from_config()
    except GateConfigError as exc:
        raise SetupError(str(exc)) from exc


def _session(opts: Options, root: Path, model: str, directory: Path | None) -> tuple[Session, bool]:
    if opts.resume is None:
        return Session.create(root, model, directory=directory), False
    if opts.resume == "":
        found = Session.latest_for(root, directory=directory)
        if found is None:
            raise SetupError(f"no earlier session in {root}")
        return found, True
    try:
        return Session.open(opts.resume, directory=directory), True
    except FileNotFoundError as exc:
        raise SetupError(str(exc)) from exc


class StderrEvents(Events):
    """``--verbose`` in headless mode: progress on standard error."""

    def __init__(self, out: TextIO | None = None) -> None:
        self.out = out or sys.stderr

    def text(self, piece: str) -> None:
        self.out.write(piece)
        self.out.flush()

    def turn_end(self, completion: Completion) -> None:
        if completion.content and not completion.content.endswith("\n"):
            self.out.write("\n")

    def tool_start(self, name: str, args: dict[str, Any]) -> None:
        target = target_of(args)
        self.out.write(f"\n> {name} {str(target)[:200]}\n")

    def tool_end(
        self, name: str, args: dict[str, Any], result: ToolResult, decision: Decision
    ) -> None:
        if not result.ok:
            self.out.write(f"  {result.text.splitlines()[0][:200] if result.text else 'error'}\n")

    def notice(self, message: str) -> None:
        self.out.write(f"\n[{message}]\n")


def run_headless(
    opts: Options,
    task: str,
    *,
    output: str = "text",
    verbose: bool = False,
    out: TextIO | None = None,
    settings: Settings | None = None,
    client: ChatClient | None = None,
    session_dir: Path | None = None,
) -> int:
    """Run ``task`` to its end; print the result; return the exit code."""
    from llm_gate.agent.workspace import find_root

    out = out or sys.stdout
    started = time.monotonic()
    project = find_root(opts.cwd)
    wt: Worktree | None = None
    try:
        events = StderrEvents() if verbose else Events()
        s = settings or load_settings()
        if opts.worktree:
            from llm_gate.agent.session import new_id

            wanted = links_wanted(links_given(project, opts.link), s.worktree_link)
            link, unlinked = worktree_links(project, wanted)
            wt = Worktree.create(project, f"wt-{new_id()}", link)
            wt.unlinked = unlinked
            root, opts = wt.path, replace(opts, links=wt.targets, returns_diff=True)
        else:
            root = project
        built = build(
            opts,
            root,
            interactive=False,
            events=events,
            settings=s,
            client=client,
            session_dir=session_dir,
            project=project,
        )
        tracker = Tracker(root)
        if wt is None:
            tracker.start()
        protected = built.policy.protected_state()
    except (SetupError, WorkspaceError) as exc:
        if wt is not None:
            wt.remove()
        return usage_error(str(exc), output, out)
    except GateAway as exc:
        if wt is not None:
            wt.remove()
        return usage_error(str(exc), output, out, "gate_unreachable")
    try:
        result = built.agent.run(task)
        diff, files, wrong, headers = "", list[dict[str, str]](), "", list[str]()
        try:
            if wt is not None:
                diff, files = wt.diff()
                if cleaned := clean_new_files(wt.path, wt.base_tree, files):
                    headers += cleaned
                    diff, files = wt.diff()
            else:
                diff, files = tracker.result(built.ctx.originals)
        except (WorkspaceError, OSError, ValueError, subprocess.SubprocessError) as exc:
            wrong = f"{exc}; the files are as the run left them"
        if wt is not None and (moved := wt.moved()):
            wrong = "; ".join(x for x in (wrong, moved) if x)
        changed = built.policy.changed_rules(protected)
        if changed and result.stop_reason != "interrupted":
            built.agent.refuse_run(changed)
    finally:
        # What could not be read is only there.
        keep = opts.keep_worktree or (wt is not None and bool(wt.broken))
        if wt is not None and not keep:
            wt.remove()
    code = exit_code(result.stop_reason, len(built.agent.refused))
    if changed:
        result.error = "; ".join(x for x in (result.error, changed) if x)
    if wrong:
        code = 130 if result.stop_reason == "interrupted" else 1
        result.error = "; ".join(x for x in (result.error, wrong) if x)
    report = result_json(built, result, diff, files, code, time.monotonic() - started, wt, keep)
    if headers:
        report["notices"] = [*report.get("notices", []), *headers]
    if output == "json":
        out.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    else:
        if report["final"]:
            out.write(report["final"].rstrip() + "\n")
        _text_summary(report, sys.stderr)
    out.flush()
    return code


def result_json(
    built: Built,
    result: RunResult,
    diff: str,
    files: list[dict[str, str]],
    code: int,
    wall: float,
    wt: Worktree | None,
    kept: bool,
) -> dict[str, Any]:
    agent = built.agent
    return {
        "version": RESULT_SCHEMA_VERSION,
        "session": built.session.id,
        "status": "ok" if code == 0 else "incomplete" if code in (3, 4, 5, 6) else "error",
        "stop_reason": result.stop_reason,
        "exit_code": code,
        "error": result.error,
        "final": agent.without_secrets(result.final),
        "model": agent.model,
        "project": str(built.ctx.root if wt is None else wt.project),
        "worktree": None if wt is None else {"path": str(wt.path), "kept": kept},
        "files_changed": files,
        "diff": diff,
        "commands": list(built.ctx.commands),
        "refused": list(agent.refused),
        "refused_by_rule": refused_by_rule(agent.refused),
        "todos": list(built.ctx.todos),
        "steps": result.steps,
        "tokens": agent.totals.as_dict(),
        "tool_calls": dict(agent.totals.tool_calls),
        "tool_errors": dict(agent.totals.tool_errors),
        "wall_s": round(wall, 2),
        # only where the web tools are on: tool, host, status and bytes of each request
        **({"web": list(built.ctx.web.requests)} if built.ctx.web is not None else {}),
        # only where the memory is on (docs/MEMORY.md)
        **({"memory": built.memory.report()} if built.memory is not None else {}),
        # only where there are any: what happened to the project meanwhile
        **(
            {"notices": said}
            if (said := [*built.said, *([*wt.unlinked, *wt.notices] if wt is not None else ())])
            else {}
        ),
    }


def usage_error(message: str, output: str, out: TextIO, reason: str = "usage") -> int:
    code = EXIT_CODES[reason]
    if output == "json":
        out.write(
            json.dumps(
                {
                    "version": RESULT_SCHEMA_VERSION,
                    "status": "error",
                    "stop_reason": reason,
                    "exit_code": code,
                    "error": message,
                }
            )
            + "\n"
        )
    else:
        print(f"llm-gate code: {message}", file=sys.stderr)
    return code


def _text_summary(report: dict[str, Any], err: TextIO) -> None:
    files = ", ".join(f["path"] for f in report["files_changed"]) or "none"
    err.write(
        f"[{report['stop_reason']}] steps {report['steps']}, "
        f"{report['tokens']['total']} tokens, {report['wall_s']} s; files changed: {files}\n"
    )
    if report["exit_code"] == EXIT_CODES["done_with_refusals"]:
        err.write("  the model said it is done; exit code 3 is only for what was refused:\n")
    err.writelines(
        f"  refused {r['tool']}: {r['target']} ({r['reason']})\n" for r in report["refused"]
    )
    err.writelines(f"  note: {n}\n" for n in report.get("notices", ()))
    err.writelines(f"  {line}\n" for line in memory_lines(report))
    if report["error"]:
        err.write(f"  error: {report['error']}\n")


def memory_lines(report: Mapping[str, Any]) -> list[str]:
    """What the memory of a run did, for a person: the notes that were kept."""
    m = report.get("memory") or {}
    out = [f"remembered [{n['id']}] ({n['level']}): {n['text']}" for n in m.get("stored", ())]
    return out + ([str(m["problem"])] if m.get("problem") else [])


def sessions_table(root: Path | None = None, *, limit: int = 20) -> list[dict[str, Any]]:
    items = list_sessions()
    if root is not None:
        items = [i for i in items if i.get("root") == str(root)]
    return items[:limit]


__all__ = [
    "EXIT_CODES",
    "RESULT_SCHEMA_VERSION",
    "Built",
    "Options",
    "ResultParser",
    "SetupError",
    "StderrEvents",
    "build",
    "client_options",
    "exit_code",
    "has_flag",
    "load_settings",
    "memory_lines",
    "result_json",
    "run_headless",
    "sessions_table",
    "usage_error",
    "wants_json",
]

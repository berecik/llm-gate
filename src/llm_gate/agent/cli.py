# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate code`` — the terminal coding agent (also ``python -m llm_gate.agent``).

llm-gate code                      interactive, in the current project
llm-gate code -p "task"            one task, headless (--output text|json)
llm-gate code --continue           continue the last session of this project
llm-gate code --resume [ID]        continue a session (no ID: the last one here)
llm-gate code sessions             list sessions
llm-gate code --cascade -p "task"  local models first, Claude only when needed (docs/CASCADE.md)
llm-gate code --ladder -p "job"    split a job into tasks, one cascade each (docs/LADDER.md)
llm-gate code --ladder --tasks F   the same with your own list of tasks
llm-gate code --check [--tasks F]  would a ladder start here? No model, no change (docs/LADDER.md)
llm-gate code -p "task" --background   the same as a job (docs/JOBS.md)
llm-gate code commands [LEVEL]     may workers run commands without a rule in this project?
llm-gate code cost [--days N]      what cascades and ladders used, per level
llm-gate code trace [ID]           one cascade's or ladder's hops (default: the last)
llm-gate code --claude [ARGS…]     start Claude Code on the gate instead
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from datetime import datetime
from pathlib import Path

from llm_gate.agent import contained
from llm_gate.agent.client import GateAway
from llm_gate.agent.contained import LEVELS
from llm_gate.agent.headless import (
    EXIT_CODES,
    Options,
    ResultParser,
    SetupError,
    build,
    has_flag,
    load_settings,
    run_headless,
    sessions_table,
    usage_error,
    wants_json,
)
from llm_gate.agent.memory_run import MODES
from llm_gate.agent.procgroup import orderly_stop
from llm_gate.agent.session import list_sessions
from llm_gate.agent.workspace import find_root
from llm_gate.limits import amount


def parser() -> ResultParser:
    p = ResultParser(
        prog="llm-gate code",
        description="A coding agent on your own models, through llm-gate.",
        epilog="llm-gate code sessions — list sessions; llm-gate code --claude — Claude Code "
        "on the gate. See docs/CODING-AGENT.md.",
    )
    p.add_argument(
        "-p", "--print", dest="task", metavar="TASK", help="run TASK headless ('-' = stdin)"
    )
    p.add_argument("--output", choices=("text", "json"), default="text", help="headless output")
    p.add_argument("-m", "--model", default="", help="served model (default: agent.model)")
    p.add_argument("-C", "--cwd", default=".", help="project folder (default: here)")
    p.add_argument(
        "-c", "--continue", dest="cont", action="store_true", help="continue the last session here"
    )
    p.add_argument(
        "-r", "--resume", nargs="?", const="", default=None, metavar="ID", help="continue a session"
    )
    p.add_argument("--worktree", action="store_true", help="headless: work in a fresh git worktree")
    p.add_argument("--keep-worktree", action="store_true", help="do not remove the worktree")
    p.add_argument(
        "--link",
        action="append",
        default=[],
        metavar="WHAT",
        help="for a run in a worktree: which installed folders are linked into it: auto, none, or "
        "a folder as seen from the project's root, e.g. api/.venv (repeatable); default "
        "worktree.link",
    )
    p.add_argument("--max-steps", type=int, default=0)
    p.add_argument("--max-time", type=float, default=0.0, help="seconds")
    p.add_argument(
        "--allow",
        action="append",
        default=[],
        metavar="KIND:PATTERN",
        help="allow for this run, e.g. 'bash:make build'",
    )
    p.add_argument("--deny", action="append", default=[], metavar="KIND:PATTERN")
    p.add_argument(
        "--commands",
        choices=LEVELS,
        default="",
        help="for a run in a worktree: worker commands that no rule allows are refused (rules), "
        "run in a sandbox (contained), or in one with all files and the network (open); default "
        "cascade.worker.commands",
    )
    p.add_argument("-v", "--verbose", action="store_true", help="headless: progress on stderr")
    p.add_argument(
        "--background",
        action="store_true",
        help="with -p: as a job (llm-gate job), a cascade or with --ladder a ladder",
    )
    p.add_argument(
        "--no-memory",
        action="store_true",
        help="without the notes of earlier runs (docs/MEMORY.md)",
    )
    p.add_argument(
        "--remember",
        choices=MODES,
        default="",
        help="keep notes for later runs: after a question, by itself, or not (default: "
        "memory.auto); with -p it also switches the memory on",
    )
    p.add_argument("--show-reasoning", action="store_true", help="show the model's reasoning")
    c = p.add_argument_group("cascade and ladder (docs/CASCADE.md, docs/LADDER.md)")
    how = c.add_mutually_exclusive_group()
    how.add_argument(
        "--cascade", action="store_true", help="with -p: checks, local models, then Claude"
    )
    how.add_argument(
        "--ladder",
        action="store_true",
        help="with -p: split the job into tasks, run each as a cascade, review the whole",
    )
    c.add_argument(
        "--apply", action="store_true", help="cascade: apply the diff when the checks pass"
    )
    c.add_argument(
        "--plan",
        dest="plan",
        action="store_const",
        const=True,
        default=None,
        help="cascade: have level 3 plan first",
    )
    c.add_argument("--no-plan", dest="plan", action="store_const", const=False)
    c.add_argument("--local-only", action="store_true", help="cascade: never call Claude")
    c.add_argument(
        "--deep-model",
        default=None,
        metavar="NAME",
        help="cascade: the level-1b model ('' = none; default cascade.models.deep); "
        "-m sets the level-1 model",
    )
    c.add_argument(
        "--purpose", default="", metavar="NAME", help="book Claude calls under this budget line"
    )
    c.add_argument(
        "--max-usd",
        type=float,
        default=None,
        metavar="USD",
        help="the most this run may spend on the API (0 = no API call)",
    )
    c.add_argument(
        "--slot",
        default=None,
        metavar="NAME",
        help="hold this GPU slot while running (docs/SLOTS.md; '' = none; default cascade.slot)",
    )
    c.add_argument(
        "--slot-wait", type=float, default=None, metavar="S", help="seconds to wait for the slot"
    )
    c.add_argument(
        "--fix-baseline",
        action="store_true",
        help="work although the checks fail before any work (else the run stops there)",
    )
    c.add_argument(
        "--check",
        action="store_true",
        help="with or without --ladder and its options: would such a run start? One line for each "
        "thing it needs; nothing is run or changed; exit code 8 when something would stop it",
    )
    n = p.add_argument_group("ladder only (docs/LADDER.md; --max-time bounds a ladder too)")
    n.add_argument("--tasks", metavar="FILE", help="your own tasks (JSON list); nobody splits")
    n.add_argument("--branch", metavar="NAME", help="leave the result as this new git branch")
    n.add_argument("--branch-force", action="store_true", help="replace the branch if it exists")
    n.add_argument(
        "--reproduce",
        action="store_true",
        help="take a change only with a new test that fails on the code as it was",
    )
    n.add_argument(
        "--max-task-files",
        type=int,
        default=None,
        metavar="N",
        help="take no change of a task with more files (default ladder.max_task_files: no limit)",
    )
    n.add_argument(
        "--max-task-lines",
        type=int,
        default=None,
        metavar="N",
        help="the same for the lines, added and removed together (ladder.max_task_lines)",
    )
    n.add_argument(
        "--deadline", metavar="HH:MM", help="start nothing after this local time (the next such)"
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args_in = list(sys.argv[1:] if argv is None else argv)
    if _wants_claude(args_in):
        rest = list(args_in)
        rest.remove("--claude")
        return _launch_claude(rest)
    if args_in[:1] == ["sessions"]:
        return _sessions(args_in[1:])
    if args_in[:1] == ["commands"]:
        return _commands(args_in[1:])
    if args_in[:1] in (["cost"], ["trace"]):
        from llm_gate.agent.cascade_cli import cost_main, trace_main

        return (cost_main if args_in[0] == "cost" else trace_main)(args_in[1:])
    p = parser()
    if wants_json(args_in):
        p.report = lambda message: _report(message, args_in)
    a = p.parse_args(args_in)
    task = a.task
    if task == "-":
        task = sys.stdin.read()
    wrong = ""
    try:
        for option in ("max_time", "max_usd", "slot_wait"):
            if (value := getattr(a, option)) is not None:
                amount(value, f"--{option.replace('_', '-')}")
    except ValueError as exc:
        wrong = str(exc)
    only = [("--tasks", a.tasks), ("--branch", a.branch), ("--deadline", a.deadline)]
    flags = [("--branch-force", a.branch_force or None), ("--reproduce", a.reproduce or None)]
    flags += [("--max-task-files", a.max_task_files), ("--max-task-lines", a.max_task_lines)]
    if not (a.ladder or a.check) and (given := [n for n, v in [*only, *flags] if v is not None]):
        wrong = f"{', '.join(given)} needs --ladder"
    if (a.ladder or a.cascade) and (a.no_memory or a.remember) and not a.background:
        wrong = "--no-memory and --remember are not for --cascade and --ladder (memory.workers)"
    if a.no_memory and a.remember:
        wrong = "--no-memory keeps nothing, so it takes no --remember"
    if a.background:
        return _background(a, task, wrong)
    if a.check and not wrong and (a.cascade or (task is not None and not a.ladder)):
        wrong = "--check is about a ladder: it takes --ladder and its options, and does no task"
    if a.ladder or a.check:
        from llm_gate.agent.ladder_cli import run_ladder
        from llm_gate.agent.ladder_cli import usage as ladder_usage

        if a.check:
            from llm_gate.agent.preflight import run_preflight as run_ladder
            from llm_gate.agent.preflight import usage as ladder_usage

        problem = wrong
        if not a.check and a.tasks is None and (task is None or not task.strip()):
            problem = "--ladder needs a job (-p JOB) or your own tasks (--tasks FILE)"
        elif empty := next((n for n, v in only if v is not None and not v.strip()), ""):
            problem = f"{empty} is empty"
        elif a.branch_force and a.branch is None:
            problem = "--branch-force needs --branch NAME"
        elif a.plan is not None:
            problem = "--ladder always plans; drop --plan/--no-plan"
        if problem:
            return ladder_usage(problem, a.output, sys.stdout)
        return run_ladder(
            Path(a.cwd).resolve(),
            task or "",
            output=a.output,
            apply=a.apply,
            local_only=a.local_only,
            model=a.model,
            deep_model=a.deep_model,
            allow=tuple(a.allow),
            deny=tuple(a.deny),
            commands=a.commands,
            keep_worktree=a.keep_worktree,
            tasks=Path(a.tasks) if a.tasks else None,
            branch=a.branch or "",
            branch_force=a.branch_force,
            deadline=a.deadline or "",
            max_time=a.max_time,
            purpose=a.purpose,
            max_usd=a.max_usd,
            slot=a.slot,
            slot_wait=a.slot_wait,
            fix_baseline=a.fix_baseline,
            reproduce=a.reproduce,
            max_task_files=a.max_task_files,
            max_task_lines=a.max_task_lines,
            link=tuple(a.link),
        )
    if a.cascade:
        from llm_gate.agent.cascade_cli import run_cascade
        from llm_gate.agent.cascade_cli import usage as cascade_usage

        if task is None or not task.strip():
            wrong = "--cascade needs a task (-p TASK)"
        if wrong:
            return cascade_usage(wrong, a.output, sys.stdout)
        return run_cascade(
            Path(a.cwd).resolve(),
            task,
            output=a.output,
            apply=a.apply,
            plan=a.plan,
            local_only=a.local_only,
            model=a.model,
            deep_model=a.deep_model,
            allow=tuple(a.allow),
            deny=tuple(a.deny),
            commands=a.commands,
            keep_worktree=a.keep_worktree,
            purpose=a.purpose,
            max_usd=a.max_usd,
            slot=a.slot,
            slot_wait=a.slot_wait,
            fix_baseline=a.fix_baseline,
            link=tuple(a.link),
        )
    if a.commands and not a.worktree:
        wrong = "--commands needs a run in a worktree: --cascade, --ladder or -p --worktree"
    if a.link and not a.worktree:
        wrong = "--link needs a run in a worktree: --cascade, --ladder or -p --worktree"
    if wrong:
        return _refuse(wrong, a.output)
    if a.purpose or a.fix_baseline or any(x is not None for x in (a.max_usd, a.slot, a.slot_wait)):
        return _refuse(
            "--purpose, --max-usd, --slot, --slot-wait and --fix-baseline "
            "need --cascade or --ladder",
            a.output,
        )
    opts = Options(
        cwd=Path(a.cwd).resolve(),
        model=a.model,
        max_steps=a.max_steps,
        max_time=a.max_time,
        allow=tuple(a.allow),
        deny=tuple(a.deny),
        commands=a.commands,
        resume="" if a.cont else a.resume,
        worktree=a.worktree,
        keep_worktree=a.keep_worktree,
        link=tuple(a.link),
        # The answer of -p mostly goes to a program: as a worker, unless a person says else.
        memory="off" if a.no_memory else "on" if task is None or a.remember else "worker",
        remember=a.remember,
        private_notes=task is None,
    )
    if task is not None:
        if not task.strip():
            return _refuse("the task is empty", a.output)
        with orderly_stop():
            return run_headless(opts, task, output=a.output, verbose=a.verbose)
    if a.worktree:
        return _refuse("--worktree works with -p only", a.output)
    return _interactive(opts, show_reasoning=a.show_reasoning)


def _background(a: argparse.Namespace, task: str | None, wrong: str) -> int:
    """``--background``: the same options, given to ``llm-gate job start``."""
    from llm_gate.agent.job_cli import NO_REMEMBER, begin

    other = {
        "--continue": a.cont,
        "--resume": a.resume is not None,
        "--worktree": a.worktree,
        "--keep-worktree": a.keep_worktree,
        "--tasks": a.tasks is not None,
        "--branch": a.branch is not None,
        "--branch-force": a.branch_force,
        "--deadline": a.deadline is not None,
        "--reproduce": a.reproduce,
        "--max-task-files": a.max_task_files is not None,
        "--max-task-lines": a.max_task_lines is not None,
        "--check": a.check,
    }
    if given := [k for k, v in other.items() if v]:
        wrong = f"--background does not take {', '.join(given)}"
    elif a.remember:
        wrong = NO_REMEMBER
    elif task is None or not task.strip():
        wrong = "--background needs a task (-p TASK)"
    if wrong:
        return _refuse(wrong, a.output)
    same = (
        *("model", "deep_model", "allow", "deny", "max_time", "max_steps", "plan", "ladder"),
        *("local_only", "fix_baseline", "purpose", "max_usd", "slot", "no_memory", "commands"),
        "link",
    )
    how = {k: getattr(a, k) for k in same}
    how |= {"wait": a.slot_wait, "apply_when_green": a.apply}
    return begin(Path(a.cwd), task or "", how, as_json=a.output == "json")


def _report(message: str, argv: list[str]) -> None:
    """The JSON result for a command line argparse refused, of the kind it asked for."""
    if has_flag(argv, "--check", "--ch"):
        from llm_gate.agent.preflight import usage as check_usage

        check_usage(message, "json", sys.stdout)
    elif has_flag(argv, "--ladder", "--la"):
        from llm_gate.agent.ladder_cli import usage as ladder_usage

        ladder_usage(message, "json", sys.stdout)
    elif has_flag(argv, "--cascade", "--ca"):
        from llm_gate.agent.cascade_cli import usage as cascade_usage

        cascade_usage(message, "json", sys.stdout)
    else:
        usage_error(message, "json", sys.stdout)


def _refuse(message: str, output: str) -> int:
    """A usage error without a cascade or ladder: always on standard error, and
    as a result when one was asked for."""
    print(f"llm-gate code: {message}", file=sys.stderr)
    if output == "json":
        usage_error(message, output, sys.stdout)
    return EXIT_CODES["usage"]


def _wants_claude(argv: list[str]) -> bool:
    for i, a in enumerate(argv):
        if a == "--claude" and not (i > 0 and argv[i - 1] in ("-p", "--print")):
            return True
    return False


def _launch_claude(rest: list[str]) -> int:
    try:
        launcher = importlib.import_module("llm_gate.agent.launcher")
    except ModuleNotFoundError as exc:
        if exc.name != "llm_gate.agent.launcher":
            raise
        print(
            "llm-gate code --claude: the Claude Code launcher is not installed in this "
            "version of llm-gate (llm_gate.agent.launcher is missing)",
            file=sys.stderr,
        )
        return EXIT_CODES["usage"]
    return int(launcher.main(rest) or 0)


def _interactive(opts: Options, *, show_reasoning: bool) -> int:
    from llm_gate.agent.repl import Repl, TermEvents

    root = find_root(opts.cwd)
    events = TermEvents(show_reasoning=show_reasoning)
    if opts.resume == "" and not _has_session(root):
        opts.resume = None
        print("(no earlier session here; starting a new one)", file=sys.stderr)
    try:
        built = build(opts, root, interactive=True, events=events)
    except SetupError as exc:
        print(f"llm-gate code: {exc}", file=sys.stderr)
        return EXIT_CODES["usage"]
    except GateAway as exc:
        print(f"llm-gate code: {exc}", file=sys.stderr)
        return EXIT_CODES["gate_unreachable"]
    with orderly_stop(leave=True):  # Ctrl-C belongs to the prompt
        return Repl(built, events).loop()


def _has_session(root: Path) -> bool:
    return any(i.get("root") == str(root) for i in list_sessions())


def _commands(argv: list[str]) -> int:
    """``llm-gate code commands``: the person's word on this project, kept on this machine."""
    p = argparse.ArgumentParser(
        prog="llm-gate code commands",
        description="Show or set whether workers in this project run commands without a rule "
        "in a sandbox (docs/CODING-AGENT.md, section 3).",
    )
    # Not `open`: that is for the person's own agent.yaml, or for one run.
    p.add_argument("level", nargs="?", choices=("contained", "rules"))
    p.add_argument("-C", "--cwd", default=".", metavar="DIR", help="the project (default: here)")
    a = p.parse_args(argv)
    root = find_root(Path(a.cwd).resolve())
    try:
        if a.level:
            contained.remember(root, by=contained.BY_OWNER, contained=a.level == "contained")
        given = contained.configured(load_settings().raw.get("cascade"))
    except (OSError, ValueError, SetupError) as exc:
        print(f"llm-gate code commands: {exc}", file=sys.stderr)
        return EXIT_CODES["usage"]
    print(f"{root}: {contained.level_of(root, given)} ({contained.SETTING}: {given})")
    return 0


def _sessions(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="llm-gate code sessions", description="List sessions.")
    p.add_argument("--all", action="store_true", help="every project, not only this one")
    p.add_argument("-n", "--limit", type=int, default=20)
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    root = None if a.all else find_root(Path.cwd())
    items = sessions_table(root, limit=a.limit)
    if a.json:
        print(json.dumps(items, ensure_ascii=False, indent=2))
        return 0
    if not items:
        print("no sessions" + ("" if a.all else " in this project (--all for every project)"))
        return 0
    for i in items:
        when = datetime.fromtimestamp(float(i["updated"])).strftime("%Y-%m-%d %H:%M")
        where = f"  {i.get('root', '')}" if a.all else ""
        stop = i.get("stop") or "-"
        print(
            f"{i['id']}  {when}  {i.get('steps', 0):>3} steps  {stop:<14} {i.get('prompt', '')}{where}"
        )
    return 0


__all__ = ["main", "parser"]

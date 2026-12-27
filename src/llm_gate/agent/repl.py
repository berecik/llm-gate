# SPDX-License-Identifier: AGPL-3.0-or-later
"""The terminal front end: a plain read-eval-print loop.

Streamed answers, one line per tool call, coloured diffs for edits, a
question for every action that needs the owner's word, and ``/`` commands.
Ctrl-C stops the current step (a running command is killed) and returns to
the prompt; Ctrl-D or ``/quit`` leaves.
"""

from __future__ import annotations

import copy
import os
import shlex
import subprocess
import sys
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

from llm_gate import paths
from llm_gate.agent.cascade import Cascade, LocalWorker, apply_diff, config_from
from llm_gate.agent.cascade_cli import print_summary
from llm_gate.agent.headless import Built, SetupError
from llm_gate.agent.journal import shown
from llm_gate.agent.loop import Events, RunResult, target_of
from llm_gate.agent.memory import LEVELS, MemoryBroken
from llm_gate.agent.memory_run import memory_notices
from llm_gate.agent.permissions import KINDS, Decision, Policy, parse_rule
from llm_gate.agent.session import Session, list_sessions
from llm_gate.agent.tools import ToolResult, render_todos
from llm_gate.agent.webtools import WebJob
from llm_gate.agent.workspace import WorkspaceError

HELP = """\
/help                         this list
/model [NAME]                 show or change the model
/permissions                  show the rules
/permissions allow KIND PAT   allow for this session (KIND: bash, read, write, web)
/permissions deny KIND PAT    deny for this session
/cost                         tokens, requests and time so far
/compact                      shorten old tool results now
/todo                         the agent's task list
/memory                       the notes of earlier runs that count here
/remember [LEVEL:] TEXT       keep a note (LEVEL: system, project, dir)
/forget ID                    remove a note
/cascade [--plan] [--local-only] TASK
                              run TASK through the cascade in a worktree (checks,
                              local models, Claude when needed); asks before applying
/resume [ID]                  list this project's sessions, or continue one
/quit                         leave (also Ctrl-D)
Ctrl-C stops the current step."""

DIFF_LINES = 80
CASCADE_USAGE = "usage: /cascade [--plan] [--local-only] TASK"


class Style:
    def __init__(self, enabled: bool) -> None:
        self.enabled = enabled

    def __call__(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.enabled else text

    def dim(self, t: str) -> str:
        return self("2", t)

    def red(self, t: str) -> str:
        return self("31", t)

    def green(self, t: str) -> str:
        return self("32", t)

    def yellow(self, t: str) -> str:
        return self("33", t)

    def cyan(self, t: str) -> str:
        return self("36", t)

    def bold(self, t: str) -> str:
        return self("1", t)


def colour_diff(diff: str, st: Style, max_lines: int = DIFF_LINES) -> str:
    lines = diff.splitlines()
    out = []
    for ln in lines[:max_lines]:
        if ln.startswith(("+++", "---")):
            out.append(st.bold(ln))
        elif ln.startswith("@@"):
            out.append(st.cyan(ln))
        elif ln.startswith("+"):
            out.append(st.green(ln))
        elif ln.startswith("-"):
            out.append(st.red(ln))
        else:
            out.append(ln)
    if len(lines) > max_lines:
        out.append(st.dim(f"… {len(lines) - max_lines} more lines"))
    return "\n".join(out)


class TermEvents(Events):
    def __init__(
        self,
        out: TextIO | None = None,
        *,
        colour: bool | None = None,
        reader: Callable[[str], str] = input,
        show_reasoning: bool = False,
    ) -> None:
        self.out = out or sys.stdout
        if colour is None:
            colour = self.out.isatty() and not os.environ.get("NO_COLOR")
        self.st = Style(bool(colour))
        self.reader = reader
        self.show_reasoning = show_reasoning
        self._mid_line = False

    def _w(self, s: str) -> None:
        self.out.write(s)
        self.out.flush()

    def _nl(self) -> None:
        if self._mid_line:
            self._w("\n")
            self._mid_line = False

    def text(self, piece: str) -> None:
        self._w(piece)
        self._mid_line = not piece.endswith("\n")

    def reasoning(self, piece: str) -> None:
        if self.show_reasoning:
            self._w(self.st.dim(piece))
            self._mid_line = not piece.endswith("\n")

    def tool_start(self, name: str, args: dict[str, Any]) -> None:
        self._nl()
        target = target_of(args)
        if name in ("search_knowledge", "web_search"):
            target = args.get("query", "")
        self._w(self.st.cyan(f"● {name}") + f" {str(target)[:300]}\n")

    def tool_end(
        self, name: str, args: dict[str, Any], result: ToolResult, decision: Decision
    ) -> None:
        if result.display and result.ok:
            self._w(colour_diff(result.display, self.st) + "\n")
            return
        lines = result.text.strip().splitlines()
        if not result.ok:
            self._w(self.st.red("  " + (lines[0] if lines else "error")[:300]) + "\n")
            return
        shown = lines[:4] if name != "todo" else lines
        for ln in shown:
            self._w(self.st.dim("  " + ln[:200]) + "\n")
        if len(lines) > len(shown):
            self._w(self.st.dim(f"  … {len(lines) - len(shown)} more lines") + "\n")

    def notice(self, message: str) -> None:
        self._nl()
        self._w(self.st.yellow(f"[{message}]") + "\n")

    def ask(self, decision: Decision, tool: str, args: dict[str, Any]) -> str:
        self._nl()
        what = "; ".join(decision.parts) or decision.target
        self._w(self.st.yellow(f"  {tool} needs your permission: {decision.reason}") + "\n")
        if what:
            self._w(f"  {what}\n")
        while True:
            try:
                ans = self.reader("  Allow? [y]es once / [a]lways this session / [N]o: ")
            except EOFError:
                return "no"
            a = ans.strip().lower()
            if a in ("y", "yes", "t", "tak"):
                return "yes"
            if a in ("a", "always", "z", "zawsze"):
                return "always"
            if a in ("", "n", "no", "nie"):
                return "no"

    def ask_note(self, where: str, kind: str, text: str, warning: str) -> tuple[str, str]:
        self._nl()
        self._w(self.st.yellow(f"  keep this {kind} for later runs, for {shown(where)}?") + "\n")
        self._w(f"  “{text}”\n")
        if warning:
            self._w(self.st.red(f"  Careful: {warning}.") + "\n")
        while True:
            try:
                ans = self.reader("  Keep? [y]es / [e]dit / [n]o / [a]lways for this run: ")
                a = ans.strip().lower()
                if a in ("e", "edit"):
                    return "edit", self.reader("  The note: ")
            except EOFError:
                return "no", ""
            if a in ("y", "yes", "t", "tak"):
                return "yes", ""
            if a in ("a", "always", "z", "zawsze"):
                return "always", ""
            if a in ("", "n", "no", "nie"):
                return "no", ""

    def confirm(self, question: str) -> bool:
        self._nl()
        try:
            ans = self.reader(f"  {question} [y]es / [N]o: ")
        except EOFError:
            return False
        return ans.strip().lower() in ("y", "yes", "t", "tak")


def session_rules(policy: Policy) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """The session's allow and deny rules (``KIND:PATTERN``) for a worktree of
    the project. Absolute paths inside the project become relative, so they hold
    in the worktree; an allowed write to any other absolute path is left out:
    the cascade changes nothing outside its worktree."""

    def rules(verdict: str) -> tuple[str, ...]:
        out = []
        for kind in KINDS:
            for pat in policy.session.patterns(verdict, kind):
                if kind in ("read", "write"):
                    full = Path(os.path.expanduser(pat))
                    if full == policy.root:
                        pat = "**"
                    elif policy.root in full.parents:
                        pat = full.relative_to(policy.root).as_posix()
                    elif full.is_absolute() and kind == "write" and verdict == "allow":
                        continue
                out.append(f"{kind}:{pat}")
        return tuple(out)

    return rules("allow"), rules("deny")


class Repl:
    def __init__(
        self,
        built: Built,
        events: TermEvents,
        *,
        reader: Callable[[str], str] = input,
        interactive: bool | None = None,  # None = is standard input a terminal?
    ) -> None:
        if interactive is None:
            interactive = sys.stdin is not None and sys.stdin.isatty()
        self.interactive = interactive
        self._notes: list[str] = []  # for the model, sent with the next prompt
        self.b = built
        self.ev = events
        self.reader = reader
        self.out = events.out
        self.st = events.st

    def _w(self, s: str) -> None:
        self.out.write(s + "\n")
        self.out.flush()

    def banner(self) -> None:
        a = self.b.agent
        self._w(
            self.st.bold("llm-gate code")
            + f" — {a.model} via {self.b.settings.url}\n"
            + f"project {self.b.ctx.root}, session {self.b.session.id}"
            + (" (resumed)" if self.b.resumed else "")
            + "\n/help for commands, Ctrl-C stops a step, Ctrl-D leaves."
        )
        if (mem := self.b.memory) is not None:
            for line in memory_notices(mem.report()):
                self._w(self.st.dim(line))

    def loop(self) -> int:
        _readline_setup()
        self.banner()
        while True:
            try:
                line = self.reader("\n› ")
            except EOFError:
                self._w("")
                return 0
            except KeyboardInterrupt:
                self._w("\n(Ctrl-D or /quit to leave)")
                continue
            line = line.strip()
            if not line:
                continue
            if line.startswith("/"):
                if self.command(line) == "quit":
                    return 0
                continue
            result = self.b.agent.run(self._with_notes(line))
            self.after(result)

    def after(self, r: RunResult) -> None:
        self.ev._nl()
        if r.stop_reason == "done":
            return
        msg = {
            "interrupted": "stopped",
            "max_steps": f"step limit reached ({r.steps} steps)",
            "time_limit": "time limit reached",
            "context_full": "the conversation no longer fits the context; /compact or start anew",
            "upstream_error": "the model did not answer",
            "gate_unreachable": "no answer from the gate",
            "empty_reply": "the model gave no answer",
        }.get(r.stop_reason, r.stop_reason)
        self._w(self.st.yellow(f"[{msg}{': ' + r.error if r.error else ''}]"))

    # -- slash commands ----------------------------------------------------------------
    def command(self, line: str) -> str:
        try:
            words = shlex.split(line)
        except ValueError:
            words = line.split()
        cmd, args = words[0].lower(), words[1:]
        a = self.b.agent
        if cmd in ("/quit", "/exit", "/q"):
            return "quit"
        if cmd == "/help":
            self._w(HELP)
        elif cmd == "/model":
            if args:
                a.set_model(args[0])
            self._w(f"model: {a.model} (then {', '.join(a.models[a.model_index + 1 :]) or '-'})")
        elif cmd == "/permissions":
            self._permissions(args)
        elif cmd == "/cost":
            t = a.totals
            calls = sum(t.tool_calls.values())
            errs = sum(t.tool_errors.values())
            self._w(
                f"tokens: {t.prompt_tokens} in, {t.completion_tokens} out"
                f"{' (estimated)' if t.estimated else ''}, {t.cached_tokens} cached; "
                f"{t.requests} requests, {t.seconds:.1f} s of model time; "
                f"{calls} tool calls, {errs} failed. "
                + (
                    f"{a.cloud_answers} answer(s) came from Claude: see the gate's spend ledger."
                    if a.cloud_answers
                    else "Local models: no money spent."
                )
            )
        elif cmd == "/compact":
            n, saved = a.compact(force=True)
            self._w(f"compacted {n} message(s), {saved} characters; ~{a.estimate_tokens()} tokens")
        elif cmd == "/todo":
            self._w(render_todos(self.b.ctx.todos) or "(no task list)")
        elif cmd in ("/memory", "/remember", "/forget"):
            self._memory(cmd, line[len(cmd) :].strip())
        elif cmd == "/cascade":
            self._cascade(line[len(cmd) :].strip())  # the raw text: quotes are the task's
        elif cmd in ("/resume", "/sessions"):
            self._resume(args)
        else:
            self._w(f"unknown command {cmd}; /help lists them")
        return ""

    # -- the notes of earlier runs -------------------------------------------------------
    def _memory(self, cmd: str, text: str) -> None:
        from llm_gate.agent import memory_cli

        ctx, mem = self.b.ctx, self.b.memory
        try:
            here = memory_cli.Here.of(ctx.project or ctx.root, self.b.settings)
            if cmd == "/memory":
                if mem is None:
                    self._w("the memory is off in this session")
                self._w(memory_cli.table(here.places()) or "no notes here")
            elif cmd == "/forget":
                scope, note = here.store.find(text, here.scopes)
                here.store.forget(scope, [note.id])
                self._w(f"forgot [{note.id}] “{note.text}”")
            else:
                level, colon, rest = text.partition(":")
                if not (colon and level.strip() in LEVELS):
                    level, rest = here.default_level, text
                private = mem.private(level.strip(), ctx) if mem is not None else None
                note = here.add(
                    level.strip(),
                    rest,
                    confirm=self.ev.confirm,
                    private=private,
                    run=self.b.session.id,
                )
                self._w(f"kept as [{note.id}] ({note.level}, {note.kind}); later runs get it")
        except (KeyError, ValueError, MemoryBroken) as exc:
            self._w(str(exc.args[0]))

    # -- the cascade -------------------------------------------------------------------
    def _with_notes(self, line: str) -> str:
        """The prompt with what happened since the last one. Part of the user's
        message, not one of its own: some chat templates refuse two in a row."""
        out = "\n\n".join([line, *self._notes])
        self._notes.clear()
        return out

    def _cascade(self, text: str) -> None:
        flags = {"--plan": False, "--local-only": False}
        while text.startswith("--"):
            flag, _, rest = text.partition(" ")
            if flag not in flags:
                self._w(f"unknown option {flag}; {CASCADE_USAGE}")
                return
            flags[flag] = True
            text = rest.strip()
        if not text:
            self._w(CASCADE_USAGE)
            return
        try:
            outcome = self._run_cascade(text, flags["--plan"], flags["--local-only"])
        except KeyboardInterrupt:
            self._w(self.st.yellow("\n[cascade stopped; nothing applied]"))
            outcome = "stopped by the user; nothing applied"
        except (SetupError, WorkspaceError, ValueError, OSError, subprocess.SubprocessError) as exc:
            self._w(self.st.red(f"/cascade: {exc}"))
            outcome = f"could not run ({exc}); nothing applied"
        note = f"Note: the user ran the cascade on the task {text[:200]!r}: {outcome}"
        self._notes.append(f"[{' '.join(note.split())}]")

    def _run_cascade(self, task: str, plan: bool, local_only: bool) -> str:
        """Run it, show it, ask about the diff; returns the outcome in one line."""
        s = self.b.settings
        allow, deny = session_rules(self.b.policy)
        job = WebJob(material=self.b.ctx.private_material)
        self._w(self.st.dim("cascade running in a separate worktree; Ctrl-C stops it"))
        r = (
            Cascade(
                self.b.ctx.root,
                config_from(s),
                # a copy per round: a run sets its own model and limits
                worker=LocalWorker(
                    lambda: copy.deepcopy(s),
                    allow=allow,
                    deny=deny,
                    stop_on_interrupt=True,
                    web=job,
                ),
                settings=s,
                local_only=local_only,
                plan=plan or None,
                fix_baseline=True,  # a person asked for exactly this work
            )
            .run(task)
            .data
        )
        if job.read_outside:  # its answer and its change may hold what a command read
            self.b.agent.holds_outside("the cascade")
        if (
            job.requests or job.material or job.read_outside
        ):  # its changes may come from outside the project
            self.b.ctx.outside = self.b.ctx.outside or "the cascade"
        if r["final"]:
            self._w(r["final"].rstrip())
        if r["diff"]:
            self._w("\n" + colour_diff(r["diff"], self.st, max_lines=sys.maxsize))
        print_summary(r, self.out)
        if not r["diff"]:
            return f"{r['status']}, no changes"
        applied = self._apply(r)
        self._w(f"  {applied}")
        files = ", ".join(f["path"] for f in r["files_changed"])
        return f"{r['status']}, changes to {files}: {applied}"

    def _apply(self, r: dict[str, Any]) -> str:
        if r["status"] not in ("ok", "unreviewed"):
            return "not applied (the cascade did not succeed)"
        if not self.interactive:
            return "not applied (nobody to ask: standard input is not a terminal)"
        what = "this diff" if r["status"] == "ok" else "this UNREVIEWED diff"
        try:
            ans = self.reader(f"  Apply {what} to the working tree? [y]es / [N]o: ")
        except (EOFError, KeyboardInterrupt):
            ans = ""
        if ans.strip().lower() not in ("y", "yes", "t", "tak"):
            return "not applied (the user said no)"
        err = apply_diff(self.b.ctx.root, r["diff"])
        return f"not applied: {err}" if err else "applied to the working tree"

    def _permissions(self, args: list[str]) -> None:
        pol = self.b.policy
        if len(args) >= 3 and args[0] in ("allow", "deny") and args[1] in KINDS:
            pattern = " ".join(args[2:])
            try:
                parse_rule(f"{args[1]}:{pattern}")
            except ValueError as exc:
                self._w(str(exc))
                return
            (pol.grant if args[0] == "allow" else pol.forbid)(args[1], pattern)
            self._w(f"{args[0]} {args[1]} {pattern!r} for this session")
            return
        if args:
            self._w("usage: /permissions [allow|deny KIND PATTERN]")
            return
        d = pol.describe()
        self._w(f"project root: {d['root']}")
        for layer in ("session", "project", "user", "base"):
            rules = d[layer]
            src = rules.get("file") if isinstance(rules, dict) else None
            body = {k: v for k, v in rules.items() if k != "file"}
            if not body:
                self._w(f"{layer}: (none){' — ' + str(src) if src else ''}")
                continue
            self._w(f"{layer}:{' ' + str(src) if src else ''}")
            for verdict, kinds in body.items():
                for kind, pats in kinds.items():
                    shown = ", ".join(pats[:12]) + (
                        f" … +{len(pats) - 12}" if len(pats) > 12 else ""
                    )
                    self._w(f"  {verdict} {kind}: {shown}")

    def _resume(self, args: list[str]) -> None:
        if not args:
            root = str(self.b.ctx.root)
            items = [i for i in list_sessions() if i.get("root") == root][:15]
            if not items:
                self._w("no sessions in this project yet")
            for i in items:
                when = datetime.fromtimestamp(float(i["updated"])).strftime("%Y-%m-%d %H:%M")
                self._w(f"{i['id']}  {when}  {i.get('steps', 0):>3} steps  {i.get('prompt', '')}")
            return
        try:
            s = Session.open(args[0])
        except FileNotFoundError as exc:
            self._w(str(exc))
            return
        self.b.session = s
        self.b.agent.resume(s)
        if self.b.memory is not None:
            self.b.memory.run = s.id
        self._w(f"resumed {s.id} ({len(self.b.agent.messages) - 1} messages)")


def _readline_setup() -> None:
    try:
        import readline
    except ImportError:  # pragma: no cover — not on every platform
        return
    hist = paths.state_root() / "agent" / "history"
    try:
        hist.parent.mkdir(parents=True, exist_ok=True)
        if hist.exists():
            readline.read_history_file(str(hist))
        readline.set_history_length(1000)
        import atexit

        def save() -> None:
            try:
                readline.write_history_file(str(hist))
                os.chmod(hist, 0o600)
            except OSError:
                pass

        atexit.register(save)
    except OSError:
        pass


__all__ = ["HELP", "Repl", "Style", "TermEvents", "colour_diff"]

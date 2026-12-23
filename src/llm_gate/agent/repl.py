# SPDX-License-Identifier: AGPL-3.0-or-later
"""The terminal front end: a plain read-eval-print loop.

Streamed answers, one line per tool call, coloured diffs for edits, a
question for every action that needs the owner's word, and ``/`` commands.
Ctrl-C stops the current step (a running command is killed) and returns to
the prompt; Ctrl-D or ``/quit`` leaves.
"""

from __future__ import annotations

import os
import shlex
import sys
from collections.abc import Callable
from datetime import datetime
from typing import Any, TextIO

from llm_gate import paths
from llm_gate.agent.headless import Built
from llm_gate.agent.loop import Events, RunResult
from llm_gate.agent.permissions import KINDS, Decision
from llm_gate.agent.session import Session, list_sessions
from llm_gate.agent.tools import ToolResult, render_todos

HELP = """\
/help                         this list
/model [NAME]                 show or change the model
/permissions                  show the rules
/permissions allow KIND PAT   allow for this session (KIND: bash, read, write)
/permissions deny KIND PAT    deny for this session
/cost                         tokens, requests and time so far
/compact                      shorten old tool results now
/todo                         the agent's task list
/resume [ID]                  list this project's sessions, or continue one
/quit                         leave (also Ctrl-D)
Ctrl-C stops the current step."""

DIFF_LINES = 80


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
        target = args.get("command") or args.get("path") or args.get("pattern") or ""
        if name == "search_knowledge":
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


class Repl:
    def __init__(
        self,
        built: Built,
        events: TermEvents,
        *,
        reader: Callable[[str], str] = input,
    ) -> None:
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
            result = self.b.agent.run(line)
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
                f"{calls} tool calls, {errs} failed. Local models: no money spent."
            )
        elif cmd == "/compact":
            n, saved = a.compact(force=True)
            self._w(f"compacted {n} message(s), {saved} characters; ~{a.estimate_tokens()} tokens")
        elif cmd == "/todo":
            self._w(render_todos(self.b.ctx.todos) or "(no task list)")
        elif cmd in ("/resume", "/sessions"):
            self._resume(args)
        else:
            self._w(f"unknown command {cmd}; /help lists them")
        return ""

    def _permissions(self, args: list[str]) -> None:
        pol = self.b.policy
        if len(args) >= 3 and args[0] in ("allow", "deny") and args[1] in KINDS:
            pattern = " ".join(args[2:])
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
        self.b.agent.session = s
        self.b.agent.load_history(s.messages())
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

# SPDX-License-Identifier: AGPL-3.0-or-later
"""The agent loop: ask the model, run the tools it calls, repeat.

One :meth:`Agent.run` is one task (a prompt). It stops when the model answers
without calling a tool (``done``), or at a limit: ``max_steps`` model turns,
``max_wall_s`` seconds, a context that compaction can no longer bring under
the budget (``context_full``), an upstream that keeps failing
(``upstream_error``), a gate that is away and does not come back within
``gate_wait_s`` (``gate_unreachable``), a model that keeps answering nothing (``empty_reply``),
where a change is expected a run of steps that only read (``no_progress``, :mod:`.idle`),
a GPU slot that another job took (``slot_lost``), or Ctrl-C (``interrupted``).

* **Models.** ``agent.model`` first; when the gate does not know it or none of
  its upstreams answers before the first byte, the ``fallback_models`` in turn
  (the one that answered is kept for the rest of the session). A stream cut
  mid-way is asked again (``stream_retries``) — nothing of that turn has run yet.
  When Claude may have written it for money, it is asked again locally only.
* **Tool calls.** Several in one turn run one after another, in order. A call
  with arguments that are not JSON, an unknown tool or a missing argument gets
  an error result that says how to fix it. Tool calls written as
  ``<tool_call>{…}</tool_call>`` text (some local models do that when their
  server does not parse them) are read too. What the conversation keeps of a call
  always is a JSON object (:func:`sound_calls`): a model server that reads the
  arguments of earlier calls refuses every further request with one that is cut.
* **Permissions.** Every call is checked (:mod:`.permissions`); ``ask`` goes
  to :meth:`Events.ask` when interactive and is refused when headless; every
  refusal is kept in :attr:`Agent.refused`.
* **Context.** Before each request the size is estimated; above
  ``compact_at`` of :meth:`Agent.budget` the oldest tool results (never the last
  ``keep_tool_results``) are shortened to one line, then the long arguments of
  the calls before those, until ``compact_to`` is reached: every compaction
  costs the model server its prompt cache, so it must not run at every step. When
  even that does not fit, the oldest steps are left out whole. A server that says
  the prompt is too long for it gets the shortened conversation once.
"""

from __future__ import annotations

import itertools
import json
import re
import time
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from typing import Any

from llm_gate.agent.client import (
    ChatClient,
    ClientStopped,
    Completion,
    GateAway,
    GateError,
    StreamBroken,
    ToolCall,
)
from llm_gate.agent.cloud import stays_inside
from llm_gate.agent.idle import acts, nudge
from llm_gate.agent.permissions import (
    BROKEN_RULES,
    GREP_TOOL,
    RULES_CHANGED,
    Decision,
    allow_options,
)
from llm_gate.agent.session import MEMORY, Session, close_open_calls
from llm_gate.agent.settings import Settings
from llm_gate.agent.shellparse import HEREDOC
from llm_gate.agent.spec import SPEC_FILE
from llm_gate.agent.stubs import call_stub, reply_stub, result_stub
from llm_gate.agent.tools import (
    Tool,
    ToolContext,
    ToolError,
    ToolResult,
    all_tools,
    missing_required,
    normalise_args,
    resolve_tool,
)
from llm_gate.agent.webtools import is_material, known_values, map_strings, without_values
from llm_gate.knowledge.secrets import redact

CHARS_PER_TOKEN = 3.5
WINDOW_AGAIN_S = 20.0  # between two questions about a model's context size
STOP_REASONS = (
    "done",
    "max_steps",
    "no_progress",
    "time_limit",
    "context_full",
    "upstream_error",
    "gate_unreachable",
    "empty_reply",
    "slot_lost",
    "interrupted",
)
_TEXT_CALL = re.compile(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", re.DOTALL)
_CONTEXT_ERR = re.compile(r"context|too long|too many tokens|exceed", re.IGNORECASE)
#: The same from a gate whose model servers all refused: its answer quotes them, so only
#: words that cannot be about anything else.
_CONTEXT_REFUSED = re.compile(
    r"context (size|length|window)|(prompt|input|request) is too long|too many tokens"
    r"|exceed_context|exceeds? the (available |maximum )?context",
    re.IGNORECASE,
)
#: A limit of requests or tokens for a time: shortening the conversation is no answer to it.
_RATE_LIMIT = re.compile(r"\bper (second|minute|hour|day)\b|rate.?limit|HTTP 429", re.IGNORECASE)
_AFTER_REFUSAL = 0.9  # of the size that was refused
MIN_ANSWER = 1024  # tokens; less is no answer
CLOSING_S = 120.0  # for the answer to Agent.closing, and never more than the run has left
CLOSING_TOKENS = 2048  # its length, with what a model thinks before it
_TEXT_IDS = itertools.count(1)
_LONG_ARGUMENT = 400  # characters of one argument that compaction leaves alone
NUDGE = (
    "Your last reply was empty. Either call a tool to continue the task, or reply "
    "with a short summary of what you did."
)
NUDGE_CUT = (
    "Your last reply was cut off at the limit of {limit} tokens before it said anything. "
    "Think briefly, then call one tool to take the next small step."
)
NUDGE_NO_TOOLS = "You said nothing yet{cut}. Think briefly, then give the answer itself."
LEFT_OUT = "[{n} earlier step(s) of this work were left out here to save space.]"


class Events:
    """What the agent tells its front end. The defaults print nothing and
    refuse every permission question."""

    def text(self, piece: str) -> None:
        return None

    def reasoning(self, piece: str) -> None:
        return None

    def turn_start(self, step: int, model: str) -> None:
        return None

    def turn_end(self, completion: Completion) -> None:
        return None

    def tool_start(self, name: str, args: dict[str, Any]) -> None:
        return None

    def tool_end(
        self, name: str, args: dict[str, Any], result: ToolResult, decision: Decision
    ) -> None:
        return None

    def notice(self, message: str) -> None:
        return None

    def ask(self, decision: Decision, tool: str, args: dict[str, Any]) -> str:
        """``"yes"`` (this once), ``"always"`` (this session) or ``"no"``."""
        return "no"

    def ask_note(self, where: str, kind: str, text: str, warning: str) -> tuple[str, str]:
        """May this note be kept? ``"yes"``, ``"always"`` (all of this level in this run),
        ``"no"``, or ``"edit"`` with the person's own text."""
        return "no", ""

    def confirm(self, question: str) -> bool:
        return False


_CANNOT_ASK = "needs permission, and headless mode cannot ask"
_NAMED = 25  # allowed commands a refusal names at most


@dataclass(slots=True)
class RunResult:
    stop_reason: str
    final: str = ""
    steps: int = 0
    seconds: float = 0.0
    error: str = ""


@dataclass
class Totals:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    cached_tokens: int = 0
    requests: int = 0
    seconds: float = 0.0
    estimated: bool = False
    tool_calls: Counter[str] = field(default_factory=Counter)
    tool_errors: Counter[str] = field(default_factory=Counter)

    def as_dict(self) -> dict[str, Any]:
        return {
            "prompt": self.prompt_tokens,
            "completion": self.completion_tokens,
            "total": self.prompt_tokens + self.completion_tokens,
            "cached": self.cached_tokens,
            "requests": self.requests,
            "model_seconds": round(self.seconds, 2),
            "estimated": self.estimated,
        }


class _Stop(Exception):
    def __init__(self, reason: str, error: str = "") -> None:
        super().__init__(error or reason)
        self.reason = reason
        self.error = error


class Agent:
    def __init__(
        self,
        settings: Settings,
        client: ChatClient,
        ctx: ToolContext,
        *,
        system: str,
        session: Session | None = None,
        events: Events | None = None,
        interactive: bool = False,
        tools: dict[str, Tool] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.settings = settings
        self.client = client
        self.ctx = ctx
        self.session = session
        self.events = events or Events()
        self.interactive = interactive
        self.tools = (
            tools
            if tools is not None
            else all_tools(
                knowledge=bool(settings.knowledge.get("enabled", True)),
                web=ctx.web,
                scope=str(settings.knowledge.get("scope", "project")),
            )
        )
        self.clock = clock
        self.models = settings.models()
        self.model_index = 0
        self.messages: list[dict[str, Any]] = [{"role": "system", "content": system}]
        self.totals = Totals()
        self.refused: list[dict[str, Any]] = []
        # May the gate fall back to Claude for this project (agent/cloud.py)?
        # Off unless the builder says so; a private session never may.
        self.cloud = False
        self.private = session is None or session.may_hold_private(ctx.root)
        if session is not None:
            ctx.private_material = session.private_material(ctx.root)
            ctx.outside = session.outside(ctx.root)
        ctx.may_leave = lambda: not self.private
        self.private_notes = False  # did the system prompt get private notes (memory_run.py)?
        self.cloud_answers = 0
        #: After so many steps in a row that only read: one reminder, and after as many
        #: again the end. 0 = off: only the caller knows whether a change is expected.
        self.idle_steps = 0
        #: Asked once, without tools, when the steps ran out: the answer is the run's last
        #: reply. "" = nothing is asked. For a run whose reader waits for that reply.
        self.closing = ""
        self._windows: dict[str, int] = {}  # model → its context size, as the gate told it
        self._window_asked: dict[str, float] = {}  # … and when it was asked for
        self._caps: dict[str, int] = {}  # model → its budget after a refusal for length
        self._max_tokens = self.settings.limits.max_output_tokens  # of the last request
        self._acted = False  # did a call of this step do more than read?
        self._logged = 0  # messages already written to the session
        self._log_new()

    # -- state -------------------------------------------------------------------------
    @property
    def model(self) -> str:
        return self.models[self.model_index]

    def set_model(self, name: str) -> None:
        self.models = [name, *[m for m in self.settings.models() if m != name]]
        self.model_index = 0

    def load_history(self, messages: list[dict[str, Any]]) -> None:
        """Continue an earlier conversation (system prompt kept from now)."""
        kept = [sound_calls(m) for m in close_open_calls(messages)]
        self.messages = [self.messages[0], *kept]
        self._logged = len(self.messages)

    def resume(self, session: Session) -> None:
        """Continue ``session``, with what it is known to hold."""
        self.session = session
        self.private = session.may_hold_private(self.ctx.root)
        self.ctx.private_seen = False
        self.ctx.private_material = session.private_material(self.ctx.root)
        self.ctx.outside = session.outside(self.ctx.root)
        self.load_history(session.messages())
        if self.private_notes:
            self.holds_private_notes()

    def holds_private_notes(self) -> None:
        """The system prompt has notes from private work: this session is for local models
        only, and without the web tools, as after a private passage."""
        self.private_notes = self.private = True
        if not self.ctx.private_material:
            self.ctx.private_material = MEMORY
            self._log({"type": "private", "why": MEMORY})

    def _inside(self, name: str, args: dict[str, Any]) -> bool:
        """Does this call read the project only? A sandboxed command cannot do otherwise
        when nothing else is there for it."""
        box = self.ctx.policy.box
        if name == "bash" and box is not None and box.last is not None:
            return not box.last.outside
        return stays_inside(name, args, self.ctx.policy)

    def holds_outside(self, why: str) -> None:
        """This session gets the work of one whose commands could read the whole machine."""
        self.ctx.private_seen = True
        self._note_private(why, {})

    def _note_private(self, why: str, args: dict[str, Any]) -> None:
        """From now on this session is for local models only; and without the web
        tools when what was read is private as far as can be told."""
        material = not self.ctx.private_material and (
            self.ctx.private_seen or is_material(why, args, self.ctx.policy)
        )
        if material:
            self.ctx.private_material = why
            if self.ctx.web is not None:
                self.ctx.web.close_job(why)
        first, self.ctx.outside = not self.ctx.outside, self.ctx.outside or why
        if material or first or not self.private:
            self.private = True
            self._log({"type": "private", "why": why, **({} if material else {"material": False})})

    def _log(self, record: dict[str, Any]) -> None:
        if self.session is not None:
            self.session.append(self._clean(record))

    def _clean(self, value: Any) -> Any:
        """Where the web tools are on: without the values of known keys, which the
        model may have put into a URL that was then refused."""
        web = self.ctx.web
        return value if web is None else map_strings(value, web.clean)

    def refuse_run(self, why: str) -> None:
        """A finding about the whole run, once: a git command that changed the files of the
        rules is listed already."""
        rules = (BROKEN_RULES, RULES_CHANGED)
        if not any(n["rule"] in rules for r in self.refused for n in r["needs"]):
            row = {"tool": "run", "target": "", "verdict": "refused", "reason": why}
            needs = [{"rule": RULES_CHANGED, "allow": ""}]
            self.refused.append(self.without_secrets({**row, "needs": needs}))

    def without_secrets(self, value: Any) -> Any:
        """For what leaves the run (the result, a list of refusals): as the session file
        has it, and without the values of the keys that this process knows."""
        keys = [self.settings.token, *known_values()]
        return map_strings(value, lambda text: redact(without_values(text, keys)))

    def _log_new(self) -> None:
        for m in self.messages[self._logged :]:
            self._log({"type": "message", "message": m})
        self._logged = len(self.messages)

    def _add(self, message: dict[str, Any]) -> None:
        self.messages.append(message)
        self._log_new()

    # -- context -----------------------------------------------------------------------
    def _size(self) -> int:
        size = sum(len(json.dumps(m, ensure_ascii=False)) for m in self.messages)
        return size + sum(len(json.dumps(t.schema())) for t in self.tools.values())

    def estimate_tokens(self) -> int:
        return int(self._size() / CHARS_PER_TOKEN)

    def budget(self) -> int:
        """The tokens above which this conversation is shortened for the current model: by
        its context size, else ``limits.context_tokens``; less once it refused that much."""
        budget = self.settings.limits.budget(self.window())
        return min(budget, self._caps.get(self.model, budget))

    def window(self) -> int:
        """The context size of the current model: ``limits.model_context``, else what the
        gate says about it; 0 = not known."""
        own = self.settings.limits.model_context.get(self.model, 0)
        return own or self._windows.get(self.model, 0)

    def _learn_window(self) -> None:
        """Ask the gate how much the model takes. It may know only after the model's first
        answer, so it is asked again when the conversation would be shortened for want of
        that number. Without an answer the default holds."""
        limits, model = self.settings.limits, self.model
        if limits.model_context.get(model) or model in self._windows:
            return
        now, asked = time.monotonic(), self._window_asked.get(model)
        full = self.estimate_tokens() > self.budget() * limits.compact_at
        if asked is not None and (not full or now - asked < WINDOW_AGAIN_S):
            return
        self._window_asked[model] = now
        try:
            size = self.client.context_length(model)
        except Exception:  # noqa: BLE001 — a size is never worth a failed run
            return
        if size > 0:
            self._windows[model] = size

    def compact(self, *, force: bool = False) -> tuple[int, int]:
        """Shorten old tool results, then the long arguments of old tool calls,
        oldest first, until the context is down to ``compact_to``. Forced: all
        of them, and old long replies. Returns (messages shortened, characters
        saved)."""
        limits = self.settings.limits
        keep = 2 if force else max(0, limits.keep_tool_results)
        share = min(limits.compact_to, limits.compact_at)
        target = 0 if force else self.budget() * share * CHARS_PER_TOKEN
        size = self._size()
        tool_idx = [i for i, m in enumerate(self.messages) if m.get("role") == "tool"]
        old = tool_idx[: max(0, len(tool_idx) - keep)]
        # The calls whose results are all old: those before the call that the
        # first kept result answers.
        first_kept = tool_idx[len(old)] if len(old) < len(tool_idx) else len(self.messages)
        calls = [i for i, m in enumerate(self.messages[:first_kept]) if m.get("tool_calls")][:-1]
        n, saved = 0, 0
        for i in (*old, *calls):
            if size <= target:
                break
            m = self.messages[i]
            short = _short_result(m) if m.get("role") == "tool" else _short_calls(m)
            less = len(json.dumps(m, ensure_ascii=False)) - len(
                json.dumps(short, ensure_ascii=False)
            )
            if less <= 0:
                continue
            self.messages[i] = short
            n += 1
            saved += less
            size -= less
        if force:
            last_user = max(
                (i for i, m in enumerate(self.messages) if m.get("role") == "user"), default=0
            )
            for i, m in enumerate(self.messages[:last_user]):
                c = m.get("content")
                if m.get("role") == "assistant" and isinstance(c, str) and len(c) > 2000:
                    short_c = f"{c[:1500]}\n{reply_stub(c[1500:])}"
                    self.messages[i] = {**m, "content": short_c}
                    n += 1
                    saved += len(c) - len(short_c)
        if n:
            self._log({"type": "compact", "messages": n, "chars_saved": saved, "forced": force})
        return n, saved

    def drop_oldest(self, target: int) -> int:
        """Leave out the oldest steps (a call with its results) whole, and what the
        user said between them, until the context is down to ``target`` tokens. The first
        message of the user, the last one and the last two steps stay. A long session
        needs it: many short calls and placeholders add up. Returns the steps left out."""
        users = [i for i, m in enumerate(self.messages) if m.get("role") == "user"]
        steps = [i for i, m in enumerate(self.messages) if m.get("tool_calls")]
        if not users or len(steps) <= 2:
            return 0
        first, last = users[0], users[-1]
        end = steps[-2]
        room = self._size() - int(target * CHARS_PER_TOKEN)
        gone: set[int] = set()
        for i in range(first + 1, end):
            # A result goes with its call.
            if room <= 0 and self.messages[i].get("role") != "tool":
                break
            if i != last:
                gone.add(i)
                room -= len(json.dumps(self.messages[i], ensure_ascii=False))
        n = sum(1 for i in gone if self.messages[i].get("tool_calls"))
        if not n:
            return 0
        note = LEFT_OUT.format(n=n)
        head = self.messages[first]
        self.messages[first] = {**head, "content": f"{head.get('content') or ''}\n\n{note}"}
        self.messages = [m for i, m in enumerate(self.messages) if i not in gone]
        self._logged = len(self.messages)
        self._log({"type": "compact", "messages": len(gone), "dropped": True, "forced": True})
        return n

    def _fit(self) -> None:
        """Shorten the conversation when it is over the budget. It ends only when it does not
        fit the model at all; short of that the answer gets less room (:meth:`_body`)."""
        self._learn_window()
        budget, window = self.budget(), self.window()
        if self.estimate_tokens() <= budget * self.settings.limits.compact_at:
            return
        n, _ = self.compact()
        if n:
            self.events.notice(f"compacted {n} old message(s) to fit the context")
        # In a small window half of it may be less than the job itself: before the newest
        # steps go too, a quarter is enough for the answer.
        room = max(budget, min(window * 3 // 4, self._caps.get(self.model, window)))
        if self.estimate_tokens() > room * 0.95:
            n, _ = self.compact(force=True)
            if n:
                self.events.notice(f"compacted {n} more message(s)")
        if self.estimate_tokens() > room * 0.95:
            n = self.drop_oldest(int(room * self.settings.limits.compact_at))
            if n:
                self.events.notice(f"left out the {n} oldest step(s)")
        most = window or self.settings.limits.context_tokens
        if self.estimate_tokens() > most:
            raise _Stop(
                "context_full",
                f"the conversation (~{self.estimate_tokens()} tokens) no longer fits "
                f"the context {'size' if window else 'budget'} of {most}",
            )

    # -- one model turn ----------------------------------------------------------------
    def _body(self) -> dict[str, Any]:
        most = self.settings.limits.max_output_tokens
        if window := self.window():
            most = min(most, max(MIN_ANSWER, window - self.estimate_tokens()))
        self._max_tokens = most
        body: dict[str, Any] = {
            "model": self.model,
            "messages": self.messages,
            "max_tokens": most,
        }
        if self.tools:  # an empty list is an error for some servers
            body["tools"] = [t.schema() for t in self.tools.values()]
        if self.settings.temperature is not None:
            body["temperature"] = self.settings.temperature
        return body

    def _request(self) -> Completion:
        shorter: Iterator[Callable[[], int]] = iter(
            (
                lambda: self.compact(force=True)[0],
                lambda: self.drop_oldest(self.estimate_tokens() // 2),
            )
        )
        broken = 0
        paid = False  # may an answer to this turn have been paid for already?
        while True:
            last = self.model_index + 1 == len(self.models)
            cloud = self.cloud and last and not self.private and not paid
            try:
                return self.client.chat(
                    self._body(),
                    on_text=self.events.text,
                    on_reasoning=self.events.reasoning,
                    cloud=cloud,
                )
            except StreamBroken as exc:
                broken += 1
                paid = paid or cloud
                if broken > self.settings.limits.stream_retries:
                    raise _Stop("upstream_error", f"{self.model}: {exc}") from exc
                self.events.notice(f"the answer broke off ({exc}); asking again")
            except ClientStopped as exc:
                raise _Stop("slot_lost", str(exc)) from exc
            except GateAway as exc:  # no other model of this gate can answer either
                raise _Stop("gate_unreachable", str(exc)) from exc
            except GateError as exc:
                parts = [] if exc.status == 429 else str(exc).split(";")  # one for each server
                said = ";".join(x for x in parts if not _RATE_LIMIT.search(x))
                full = (_CONTEXT_ERR if exc.status == 400 else _CONTEXT_REFUSED).search(said)
                if full:  # another server may have answered than the one that was known
                    self._windows.pop(self.model, None)
                    self._window_asked.pop(self.model, None)
                if _CONTEXT_REFUSED.search(said):
                    # The gate may tell the same size again. This much was too much.
                    cap = int(self.estimate_tokens() * _AFTER_REFUSAL)
                    self._caps[self.model] = min(cap, self._caps.get(self.model, cap))
                # First what is long is shortened, then the oldest steps go.
                if full and any(shorten() for shorten in shorter):
                    self.events.notice("the model's context is full; compacted and retrying")
                    continue
                if exc.failover and self.model_index + 1 < len(self.models):
                    self.model_index += 1
                    self.events.notice(f"{exc}; trying {self.model}")
                    self._fit()  # this one may take less
                    continue
                # A 400 may be about anything; only the certain words end it as full.
                sure = _CONTEXT_REFUSED.search(said)
                reason = "context_full" if full and sure else "upstream_error"
                raise _Stop(reason, str(exc)) from exc

    # -- tools -------------------------------------------------------------------------
    def _instead(self, d: Decision) -> str:
        """What to do after a refusal that headless mode could not ask about: the
        nearest commands that are allowed here, and for whoever reads the log the
        options that would have allowed this one. A deny rule names nothing."""
        if self.interactive or not d.reason.startswith(_CANNOT_ASK):
            return ""
        options = allow_options(d.needs)
        owner = f" (To allow it, the next run needs: {options})" if options else ""
        if d.kind != "bash":
            return owner
        policy = self.ctx.policy
        rules = [
            r
            for x in (policy.session, policy.project, policy.user)
            for r in x.patterns("allow", "bash")
        ]
        if not (policy.root / SPEC_FILE).is_file():  # a new project's own rules say it all
            programs = {p.split(" ")[0] for p in d.parts}
            rules += [
                r for r in policy.base.patterns("allow", "bash") if r.split(" ")[0] in programs
            ]
            if "sed" in programs:
                rules.append("sed -n 1,40p")
        names = [r for r in dict.fromkeys(rules) if policy.check_bash(r, policy.root).allowed]
        if not names:
            return " Use the read, glob and grep tools to look at files." + owner
        return (
            " Commands you may run here: "
            + ", ".join(f"`{n}`" for n in names[:_NAMED])
            + " (python3 counts as python; every command of a line must be allowed)."
            + owner
        )

    def _decide(self, tool: Tool, args: dict[str, Any]) -> Decision:
        if tool.check is None:
            return Decision("allow", "", kind=tool.name)
        try:
            d = tool.check(args, self.ctx)
        except ToolError:
            return Decision("allow", "")  # the tool reports the bad argument itself
        if d.verdict == "ask":
            if not self.interactive:
                return Decision(
                    "deny",
                    f"{_CANNOT_ASK}: {d.reason}",
                    d.parts,
                    d.kind,
                    d.target,
                    d.needs,
                )
            answer = self.events.ask(d, tool.name, args)
            if answer == "always":
                self.ctx.policy.grant_decision(d)
                return Decision(
                    "allow", "allowed for this session by the owner", d.parts, d.kind, d.target
                )
            if answer == "yes":
                return Decision("allow", "allowed once by the owner", d.parts, d.kind, d.target)
            return Decision("deny", "the owner said no", d.parts, d.kind, d.target)
        return d

    def _call(self, call: ToolCall, *, cut: bool = False) -> str:
        """``cut``: the answer with this call ended at the limit of its length."""
        started = time.monotonic()
        tool = resolve_tool(self.tools, call.name)
        args: dict[str, Any] = {}
        decision = Decision("allow", "")
        if tool is None:
            result = ToolResult(
                f"Error: there is no tool named {call.name!r}. "
                f"The tools are: {', '.join(self.tools)}.",
                ok=False,
            )
            name = call.name or "?"
        else:
            name = tool.name
            parsed, err = _parse_args(call.arguments)
            if err and cut:
                limit = self._max_tokens
                about = _path_in(call.arguments)
                result = ToolResult(
                    f"Error: your answer was cut off at the limit of {limit} tokens in the "
                    f"middle of this call of {name}{f' ({about})' if about else ''}, so it "
                    "did not run. Do it in smaller parts: a long file as a first part with "
                    "write (at most about 150 lines), then the rest with edit, one part per "
                    "answer. Think briefly.",
                    ok=False,
                )
            elif err:
                result = ToolResult(
                    f"Error: the arguments of {name} are not a JSON object ({err}). "
                    f"Call it again with arguments like {_example(tool)}.",
                    ok=False,
                )
            else:
                args = normalise_args(parsed, tool.params)
                missing = missing_required(tool, args)
                if missing:
                    result = ToolResult(
                        f"Error: {name} needs {', '.join(missing)}. "
                        f"Call it again with arguments like {_example(tool)}.",
                        ok=False,
                    )
                else:
                    self.events.tool_start(name, args)
                    decision = self._decide(tool, args)
                    if decision.verdict != "allow":
                        row = {
                            "tool": name,
                            "target": decision.target or target_of(args),
                            "verdict": "refused",
                            "reason": decision.reason,
                            "needs": [{"rule": r, "allow": a} for r, a in decision.needs],
                        }
                        self.refused.append(self.without_secrets(row))
                        # A search and a here-document have a way that is meant to be
                        # taken; else none is.
                        lead = (
                            "Search with the grep tool now, and do not"
                            if GREP_TOOL in decision.reason
                            else "Put that text into a file with the write tool, then run the "
                            "command on the file; do not"
                            if HEREDOC in decision.reason
                            else "Do not"
                        )
                        result = ToolResult(
                            f"Error: not permitted — {decision.reason}. {lead} try the same "
                            "thing another way; continue without it, or say in your final "
                            "reply what you could not do." + self._instead(decision),
                            ok=False,
                        )
                    else:
                        # Before and after: a command may remove the link it read.
                        if not self._inside(name, args):
                            self._note_private(name, args)
                        self._acted = self._acted or acts(name, args)
                        asked = len(self.ctx.web.requests) if self.ctx.web else 0
                        result = self._run_tool(tool, args)
                        if self.ctx.broken_rules:
                            why, self.ctx.broken_rules = self.ctx.broken_rules, ""
                            self.refused.append(
                                self.without_secrets(
                                    {
                                        "tool": name,
                                        "target": target_of(args),
                                        "verdict": "refused",
                                        "reason": why,
                                        "needs": [{"rule": BROKEN_RULES, "allow": ""}],
                                    }
                                )
                            )
                        for rec in self.ctx.web.requests[asked:] if self.ctx.web else []:
                            self._log({"type": "web", **rec})
                            self.ctx.outside = self.ctx.outside or name
                        if self.ctx.private_seen or not self._inside(name, args):
                            self._note_private(name, args)
        self.totals.tool_calls[name] += 1
        if not result.ok:
            self.totals.tool_errors[name] += 1
        self.events.tool_end(name, args, result, decision)
        self._log(
            {
                "type": "tool",
                "id": call.id,
                "name": name,
                "args": args or call.arguments,
                "verdict": decision.verdict,
                "reason": decision.reason,
                "ok": result.ok,
                "chars": len(result.text),
                "seconds": round(time.monotonic() - started, 3),
            }
        )
        return result.text

    def _run_tool(self, tool: Tool, args: dict[str, Any]) -> ToolResult:
        try:
            return tool.run(args, self.ctx)
        except ToolError as exc:
            return ToolResult(f"Error: {exc}", ok=False)
        except KeyboardInterrupt:
            raise
        except Exception as exc:  # noqa: BLE001 — the model reads the failure
            return ToolResult(f"Error: {tool.name} failed: {type(exc).__name__}: {exc}", ok=False)

    # -- the task ----------------------------------------------------------------------
    def _last_word(self, left: float) -> str:
        """The answer to :attr:`closing`, within ``left`` seconds. ``""`` = there is none (an
        error, an empty reply, a tool call): then the conversation stays as it was."""
        left = min(CLOSING_S, left, self.client.wait_until - time.monotonic())
        if not self.closing or left <= 0:
            return ""
        question = {"role": "user", "content": self.closing}
        kept, logged = self.messages, self._logged
        self.messages = [*kept, question]  # shortened for this one request only
        said = ""
        try:
            with self.client.ends_in(left, "no time left for the last word"):
                self._fit()
                body = self._body()
                body.pop("tools", None)
                body["max_tokens"] = min(body["max_tokens"], CLOSING_TOKENS)
                comp = self.client.chat(
                    body, on_text=self.events.text, on_reasoning=self.events.reasoning
                )
            self._account(comp)
            self.events.turn_end(comp)
            # Offered no tools, a server may leave a call in the text, in the model's own form.
            if not comp.tool_calls and "<tool_call>" not in comp.content:
                said = comp.content.strip()
        except (_Stop, ClientStopped, GateError, StreamBroken):
            pass
        finally:
            self.messages, self._logged = kept, logged
        if said:
            self._add(question)
            self._add({"role": "assistant", "content": said})
        return said

    def run(self, task: str) -> RunResult:
        started = self.clock()
        deadline = time.monotonic() + self.settings.limits.max_wall_s
        self.ctx.deadline = deadline
        if self.ctx.web is not None:
            self.ctx.web.start_run()
        # Time spent waiting for the gate to come back is not the task's.
        waited = self.client.waited_s
        self._add({"role": "user", "content": task})
        steps = 0
        nudged = False
        idle = 0
        final = ""
        try:
            while True:
                lost = self.client.waited_s - waited
                if steps >= self.settings.limits.max_steps:
                    used = self.clock() - started - lost
                    final = self._last_word(self.settings.limits.max_wall_s - used)
                    raise _Stop("max_steps")
                if self.clock() - started - lost > self.settings.limits.max_wall_s:
                    raise _Stop("time_limit")
                self._fit()
                steps += 1
                self.events.turn_start(steps, self.model)
                comp = self._request()
                self.ctx.deadline = deadline + self.client.waited_s - waited
                self._account(comp)
                self.events.turn_end(comp)
                calls = comp.tool_calls
                content = comp.content
                if not calls:
                    calls, content = text_tool_calls(content)
                cut = comp.finish_reason == "length"
                msg = Completion(content=content, tool_calls=calls).message()
                self._add(sound_calls(msg))
                if not calls:
                    if not content.strip():
                        if nudged:
                            raise _Stop("empty_reply")
                        nudged = True
                        limit = self._max_tokens
                        nudge_text = NUDGE_CUT.format(limit=limit) if cut else NUDGE
                        if not self.tools:
                            ended = f": the limit of {limit} tokens was reached" if cut else ""
                            nudge_text = NUDGE_NO_TOOLS.format(cut=ended)
                        self._add({"role": "user", "content": nudge_text})
                        continue
                    final = content
                    raise _Stop("done")
                self._acted = False
                for call in calls:
                    out = self._call(call, cut=cut)
                    self._add({"role": "tool", "tool_call_id": call.id, "content": out})
                if self.ctx.repeats and self.ctx.repeats.stuck:
                    raise _Stop("no_progress", self.ctx.repeats.stuck)
                idle = 0 if self._acted else idle + 1
                if self.idle_steps and idle == self.idle_steps:
                    self._add({"role": "user", "content": nudge(idle)})
                elif self.idle_steps and idle >= 2 * self.idle_steps:
                    raise _Stop("no_progress", f"{idle} steps in a row changed nothing")
        except _Stop as stop:
            result = RunResult(stop.reason, final, steps, self.clock() - started, stop.error)
        except KeyboardInterrupt:
            fixed = close_open_calls(self.messages)
            if len(fixed) != len(self.messages):
                self.messages = fixed
                self._log_new()
            result = RunResult("interrupted", final, steps, self.clock() - started)
        self._log(
            {
                "type": "end",
                "stop_reason": result.stop_reason,
                "error": result.error,
                "steps": result.steps,
                "seconds": round(result.seconds, 2),
                "tokens": self.totals.as_dict(),
                "tool_calls": dict(self.totals.tool_calls),
                "tool_errors": dict(self.totals.tool_errors),
            }
        )
        return result

    def _account(self, comp: Completion) -> None:
        t = self.totals
        t.requests += 1
        t.seconds += comp.seconds
        if comp.upstream.startswith("cloud:"):
            self.cloud_answers += 1
            self.events.notice(f"no local model answered; {comp.upstream[6:]} did (paid)")
        if "prompt_tokens" in comp.usage:
            t.prompt_tokens += comp.usage.get("prompt_tokens", 0)
            t.completion_tokens += comp.usage.get("completion_tokens", 0)
            t.cached_tokens += comp.usage.get("cached_tokens", 0)
        else:
            t.estimated = True
            t.prompt_tokens += self.estimate_tokens()
            size = len(comp.content) + sum(len(c.arguments) for c in comp.tool_calls)
            t.completion_tokens += int(size / CHARS_PER_TOKEN)
        self._log(
            {
                "type": "usage",
                "model": self.model,
                "served_by": comp.model,
                "upstream": comp.upstream,
                "usage": comp.usage,
                "finish_reason": comp.finish_reason,
                "seconds": round(comp.seconds, 3),
            }
        )


def _short_result(m: dict[str, Any]) -> dict[str, Any]:
    content = str(m.get("content") or "")
    if len(content) <= 240:  # a placeholder is shorter, too
        return m
    return {**m, "content": result_stub(content)}


def _short_calls(m: dict[str, Any]) -> dict[str, Any]:
    """The message with the long arguments of its calls shortened: what was
    written is in the file, and the placeholder says which. The arguments stay JSON."""
    calls = []
    for call in m["tool_calls"]:
        fn = call["function"]
        try:
            args = json.loads(fn["arguments"])
        except ValueError:
            args = None
        if isinstance(args, dict) and len(fn["arguments"]) > _LONG_ARGUMENT:
            path = normalise_args(args).get("path")
            about = path if isinstance(path, str) else ""

            def short(text: str, about: str = about) -> str:
                return text if len(text) <= _LONG_ARGUMENT else call_stub(text, about)

            arguments = json.dumps(map_strings(args, short), ensure_ascii=False)
            call = {**call, "function": {**fn, "arguments": arguments}}
        calls.append(call)
    return {**m, "tool_calls": calls}


def _parse_args(raw: str) -> tuple[dict[str, Any], str]:
    text = (raw or "").strip()
    if not text:
        return {}, ""
    if text.startswith("```"):
        text = text.strip("`").removeprefix("json").strip()
    try:
        val = json.loads(text)
    except ValueError as exc:
        return {}, str(exc)
    if isinstance(val, str):  # arguments encoded twice
        try:
            val = json.loads(val)
        except ValueError as exc:
            return {}, str(exc)
    if not isinstance(val, dict):
        return {}, f"got {type(val).__name__}"
    return val, ""


def _sound(text: str) -> bool:
    """A JSON object for a strict reader too: Python also takes ``NaN``, ``1e999`` and half
    of a surrogate pair."""
    try:
        val = json.loads(text)
        json.dumps(val, ensure_ascii=False, allow_nan=False).encode("utf-8")
    except (ValueError, RecursionError):  # a UnicodeEncodeError is a ValueError
        return False
    return isinstance(val, dict)


def sound_calls(m: dict[str, Any]) -> dict[str, Any]:
    """The message with arguments that every model server can read: a JSON object. What
    is none (an answer cut at its length limit, a line that the session file redacted)
    becomes ``{}``; the result of the call says what was wrong with it."""
    if not m.get("tool_calls"):
        return m
    calls = []
    for call in m["tool_calls"]:
        fn = call.get("function") or {}
        raw = fn.get("arguments")
        text = raw if isinstance(raw, str) else json.dumps(raw or {}, ensure_ascii=False)
        if not _sound(text):
            text = json.dumps(_parse_args(text)[0], ensure_ascii=False)
            text = text if _sound(text) else "{}"
        calls.append(call if text == raw else {**call, "function": {**fn, "arguments": text}})
    return {**m, "tool_calls": calls}


def _path_in(raw: str) -> str:
    """The file that a broken call named, when it got that far."""
    m = re.search(r'"path"\s*:\s*"([^"\\]{1,200})"', raw or "")
    return m.group(1) if m else ""


def _example(tool: Tool) -> str:
    ex = {k: ("…" if tool.params.get(k, {}).get("type") == "string" else 1) for k in tool.required}
    return json.dumps(ex, ensure_ascii=False)


def target_of(args: dict[str, Any]) -> str:
    """What a call is about, in a word for the terminal and the log."""
    for k in ("command", "url", "path", "pattern", "query", "text", "id"):
        if isinstance(args.get(k), str):
            return str(args[k])
    ends = [args[k] for k in ("source", "destination") if isinstance(args.get(k), str)]
    return " → ".join(ends)


def text_tool_calls(content: str) -> tuple[list[ToolCall], str]:
    """``<tool_call>{"name": …, "arguments": {…}}</tool_call>`` written as text."""
    calls: list[ToolCall] = []
    for m in _TEXT_CALL.finditer(content or ""):
        try:
            obj = json.loads(m.group(1))
        except ValueError:
            continue
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
            continue
        args = obj.get("arguments", obj.get("parameters", {}))
        calls.append(
            ToolCall(
                f"text_call_{next(_TEXT_IDS)}",
                obj["name"],
                args if isinstance(args, str) else json.dumps(args),
            )
        )
    if not calls:
        return [], content
    return calls, _TEXT_CALL.sub("", content).strip()


__all__ = [
    "STOP_REASONS",
    "Agent",
    "Events",
    "RunResult",
    "Totals",
    "sound_calls",
    "target_of",
    "text_tool_calls",
]

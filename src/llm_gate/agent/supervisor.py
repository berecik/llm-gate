# SPDX-License-Identifier: AGPL-3.0-or-later
"""The cascade's supervisors: Claude, reached two ways.

A supervisor gets the task, the change (a diff), the checks' results and the
trail of earlier rounds, and answers with a strict verdict:

* ``{"verdict": "approve"}`` — the change is right;
* ``{"verdict": "changes", "changes": ["…", …]}`` — concrete instructions a
  smaller model can carry out;
* ``{"verdict": "plan", "steps": ["…", …]}`` — in ``plan`` mode, at the start;
* ``{"verdict": "split", "tasks": [{…}, …]}`` — in ``split`` mode, the ladder's
  planner (:mod:`.ladder`).

Two implementations of :class:`Supervisor`:

:class:`ClaudeCli` — **the subscription route, tried first.** The installed
Claude Code runs as a child process (``claude -p``) in the cascade's worktree.
Its environment is the caller's *minus* every API key, provider switch and
gateway variable (:func:`cli_env`), so it can only use the owner's
subscription login; the subscription's own OAuth variables are kept. Review and
plan runs get read-only tools; a level-2 fix run may edit the worktree and run
the project's checks, nothing else. A run that hits the plan's usage limit, or
finds no login, comes back as the outcome ``limit`` / ``auth`` — never as a
verdict.

:class:`ApiSupervisor` — **the API backup**, used only with
``cascade.api_backup: true``: one Messages API call through llm-gate's Claude
backend (``ANTHROPIC_API_KEY``), under its own ledger purpose and daily cap,
checked before the call and recorded after it. It has no tools: it reads the
diff and the check output it is given and answers with a verdict.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

from llm_gate.agent.allowance import RunSpend
from llm_gate.agent.checks import CheckResult
from llm_gate.agent.childenv import NO_SYNC
from llm_gate.agent.procgroup import run_group
from llm_gate.agent.tools import SECRET_ENV, _cap
from llm_gate.knowledge.secrets import redact

#: The subscription's own credentials: kept in the ``claude -p`` child (they
#: *are* the subscription login when it is passed by environment, see
#: ``claude setup-token``).
SUBSCRIPTION_VARS = frozenset(
    {"CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CODE_OAUTH_REFRESH_TOKEN", "CLAUDE_CODE_OAUTH_SCOPES"}
)
#: Removed by prefix from the child: every ``ANTHROPIC_*`` variable (API keys,
#: endpoints such as the gate's ``ANTHROPIC_BASE_URL``, auth tokens, model
#: overrides, provider settings), every provider switch, and every llm-gate
#: variable (the gate's URL and token).
CLI_REMOVED_PREFIXES = ("ANTHROPIC_", "CLAUDE_CODE_USE_", "LLM_GATE_", "BLAZEN_")

VERDICT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["approve", "changes", "plan"]},
        "changes": {"type": "array", "items": {"type": "string"}},
        "steps": {"type": "array", "items": {"type": "string"}},
        "summary": {"type": "string"},
    },
    "required": ["verdict"],
}

#: The shape in ``split`` mode (the ladder's planner).
SPLIT_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["split"]},
        "tasks": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "id": {"type": "string"},
                    "title": {"type": "string"},
                    "instruction": {"type": "string"},
                    "files": {"type": "array", "items": {"type": "string"}},
                    "depends_on": {"type": "array", "items": {"type": "string"}},
                    "size": {"type": "string", "enum": ["small", "medium", "large"]},
                    "risk": {"type": "string", "enum": ["low", "medium", "high"]},
                },
                "required": ["id", "title", "instruction"],
            },
        },
        "summary": {"type": "string"},
    },
    "required": ["verdict", "tasks"],
}

#: The most characters of a prompt; the middle of longer material is cut.
PROMPT_CHARS = 60000

#: Outcomes that are not verdicts.
UNAVAILABLE = ("limit", "auth", "timeout", "garbage", "error", "budget", "unavailable")

_LIMIT_RE = re.compile(
    r"usage limit|session limit|weekly limit|limit reached|hit your [\w -]*limit|"
    r"rate[ _-]?limit|out of (?:extra )?usage|5-hour limit",
    re.IGNORECASE,
)
_AUTH_RE = re.compile(
    r"not logged in|please run /login|/login\b|authentication[_ ]failed|invalid api key|"
    r"oauth token (?:has )?expired|unauthori[sz]ed|credit balance|not signed in|"
    r"oauth_org_not_allowed|account_on_hold",
    re.IGNORECASE,
)


@dataclass
class Request:
    """What a supervisor is asked."""

    mode: str  # plan | review | fix | split
    task: str
    root: Path  # the worktree
    diff: str = ""
    checks: list[CheckResult] = field(default_factory=list)
    trail: list[str] = field(default_factory=list)
    risks: list[str] = field(default_factory=list)  # why a review was triggered
    allow_edits: bool = False  # fix mode: may it edit the worktree?
    check_commands: list[str] = field(default_factory=list)  # what a fix run may run
    model: str = ""  # the configured name for this level (opus, fable, …)
    outline: str = ""  # split mode: the project's files
    max_tasks: int = 0  # split mode: the most tasks to return
    undone: bool = False  # fix mode: the checks pass, but nobody did the task
    rules: str = ""  # review mode: the project's own (:mod:`.reviewrules`)
    linked: bool = False  # fix mode: installed packages are only links in ``root``


@dataclass
class Verdict:
    # approve | changes | plan | split | limit | auth | timeout | garbage | error | budget
    outcome: str
    changes: list[str] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    summary: str = ""
    route: str = ""  # subscription | api
    model: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    usd: float = 0.0  # money actually spent (the API route)
    usd_unsettled: float = 0.0  # of `usd`: the upper bound of calls that failed
    usd_notional: float = 0.0  # what Claude Code reports a subscription call would cost
    seconds: float = 0.0
    detail: str = ""
    tasks: list[dict[str, Any]] = field(default_factory=list)  # split mode

    @property
    def available(self) -> bool:
        return self.outcome not in UNAVAILABLE

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class Supervisor(Protocol):
    route: str

    def ask(self, req: Request) -> Verdict: ...


# -- prompts --------------------------------------------------------------------------------

_JSON_RULE = (
    "Answer with ONE JSON object and nothing else (no prose, no code fences). "
    "Each item of `changes` or `steps` is one concrete instruction a smaller model can "
    "carry out on its own: the file, what to change, and why."
)
PROMPTS = {
    "plan": (
        "You plan work for a smaller local coding model that will do it in this "
        "repository (you may read files; do not change anything). Break the task "
        "below into a short ordered list of steps.\n" + _JSON_RULE + "\n"
        'Shape: {"verdict": "plan", "steps": ["…"], "summary": "one line"}'
    ),
    "review": (
        "You are the reviewer at the top of a coding cascade. Smaller local models made "
        "the change below in this working directory (a git worktree; you may read "
        "files, you may not change them), and the project's checks ran with the "
        "results below. Judge whether the change does the task correctly and safely.\n"
        + _JSON_RULE
        + "\n"
        'Shape: {"verdict": "approve"} when it is right, or {"verdict": "changes", '
        '"changes": ["…"]} when it must change.'
    ),
    "fix": (
        "Smaller local models tried the task below in this working directory (a git "
        "worktree) and {state}\n"
        "{edit_rule}\n" + _JSON_RULE + "\n"
        'Shape: {"verdict": "approve", "summary": "what you changed"} when the checks '
        'pass now, or {"verdict": "changes", "changes": ["…"]} with what still has to '
        "change."
    ),
    "split": (
        "You split a job into tasks for smaller local coding models that will do them in "
        "this repository (you may read files; do not change anything).\n"
        "Rules:\n"
        "- At most {max_tasks} tasks, and as few as make sense. A small job is ONE task.\n"
        "- After EACH task on its own, all of the project's checks must pass: keep a change, "
        "its callers and its tests in the same task.\n"
        "- If checks below fail before any work, the FIRST task must make them all pass.\n"
        "- `instruction` stands on its own: the files, what to change, and why. The model "
        "that does the task sees neither this conversation nor the other tasks.\n"
        "- `depends_on` lists the ids of tasks whose result this one needs; `files` the files "
        "you expect to change; `size` is small, medium or large (hard for a small model); "
        "`risk` is low, medium or high.\n"
        "Answer with ONE JSON object and nothing else (no prose, no code fences).\n"
        'Shape: {"verdict": "split", "tasks": [{"id": "t1", "title": "…", "instruction": '
        '"…", "files": ["…"], "depends_on": [], "size": "small", "risk": "low"}], '
        '"summary": "one line"}'
    ),
}
_EDIT_RULE_YES = (
    "Fix it here with the smallest change that makes the checks pass, then run the "
    "failing checks again. You may run only these commands: {commands}."
)
_EDIT_RULE_NO = "Do not edit files; describe the fix as changes."
_STATE_RED = (
    "the project's checks still fail. The trail of their attempts is below: do not repeat what "
    "already failed. Find the cause."
)
_STATE_UNDONE = (
    "were cut off (steps, time) before they changed anything. The project's checks pass, but "
    "that says nothing about the task. Answer approve without a change only when the task needs "
    "none, and say why in the summary."
)
_UNDONE_RULE_YES = (
    "Do the task here with the smallest change that is right, then run the checks. You may run "
    "only these commands: {commands}."
)


#: Over the project's own rules, in ``review`` mode.
_RULES = (
    "# Rules of this project that a change must keep\n"
    "They come from the project's owner. A change that breaks one of them is not approved, also "
    "when it does the task: answer with `changes` and quote the rule."
)


def build_prompt(req: Request, *, max_chars: int = PROMPT_CHARS) -> str:
    """The supervisor's prompt: the fixed instruction, then the material. Every
    piece of material is passed through the secret redactor."""
    return redact(_cap(_prompt_text(req), max_chars))


def prompt_is_cut(req: Request) -> bool:
    """Is part of the material left out of :func:`build_prompt` for its length?"""
    return len(_prompt_text(req)) > PROMPT_CHARS


def _prompt_text(req: Request) -> str:
    head = PROMPTS[req.mode]
    if req.mode == "split":
        head = head.replace("{max_tasks}", str(req.max_tasks))
    if req.mode == "fix":
        rule = (
            (_UNDONE_RULE_YES if req.undone else _EDIT_RULE_YES).format(
                commands=", ".join(req.check_commands) or "(none)"
            )
            if req.allow_edits
            else _EDIT_RULE_NO
        )
        head = head.replace("{edit_rule}", rule)
        head = head.replace("{state}", _STATE_UNDONE if req.undone else _STATE_RED)
    parts = [head]
    if req.rules and req.mode == "review":  # at the front, where nothing is cut
        parts.append(f"{_RULES}\n\n{req.rules}")
    parts.append(f"# Task\n{req.task.strip()}")
    if req.risks:
        parts.append("# Why this review\n" + "\n".join(f"- {r}" for r in req.risks))
    if req.trail:
        parts.append("# Trail of earlier rounds\n" + "\n".join(f"- {t}" for t in req.trail))
    if req.checks:
        lines = []
        for c in req.checks:
            lines.append(f"## {c.name} ({c.command}): {c.status}")
            if not c.ok and c.output:
                lines.append(c.output)
        parts.append("# Checks\n" + "\n".join(lines))
    if req.outline:
        parts.append(f"# The project's files\n{req.outline}")
    if req.mode not in ("plan", "split"):
        parts.append("# The change (git diff)\n" + (req.diff.strip() or "(no change yet)"))
    return "\n\n".join(parts)


# -- parsing --------------------------------------------------------------------------------


def find_verdict_json(text: str) -> dict[str, Any] | None:
    """The last JSON object in ``text`` that has a ``verdict`` (fences, prose
    around it and several objects are all tolerated)."""
    dec = json.JSONDecoder()
    found: dict[str, Any] | None = None
    i = text.find("{")
    while i != -1:
        try:
            obj, end = dec.raw_decode(text, i)
        except ValueError:
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict) and "verdict" in obj:
            found = obj
        i = text.find("{", end)
    return found


def _strings(v: Any) -> list[str]:
    if isinstance(v, str):
        return [v] if v.strip() else []
    if isinstance(v, list):
        return [str(x).strip() for x in v if str(x).strip()]
    return []


def verdict_from(obj: Mapping[str, Any], mode: str) -> Verdict:
    """A verdict object → :class:`Verdict` (``garbage`` when it does not fit)."""
    v = str(obj.get("verdict", "")).strip().lower()
    changes, steps = _strings(obj.get("changes")), _strings(obj.get("steps"))
    summary = str(obj.get("summary") or "")[:2000]
    if v == "approve":
        return Verdict("approve", summary=summary)
    if v == "changes" and changes:
        return Verdict("changes", changes=changes, summary=summary)
    if v == "plan" and mode == "plan" and (steps or changes):
        return Verdict("plan", steps=steps or changes, summary=summary)
    raw = obj.get("tasks")
    if v == "split" and mode == "split" and isinstance(raw, list):
        tasks = [dict(t) for t in raw if isinstance(t, Mapping)]
        if tasks:
            return Verdict("split", tasks=tasks, summary=summary)
    return Verdict("garbage", detail=f"unusable verdict: {json.dumps(obj)[:300]}")


def classify_failure(text: str) -> str:
    """``limit`` / ``auth`` / ``error`` from an error message."""
    if _LIMIT_RE.search(text):
        return "limit"
    if _AUTH_RE.search(text):
        return "auth"
    return "error"


def parse_cli_output(stdout: str, stderr: str, returncode: int, mode: str) -> Verdict:
    """What ``claude -p --output-format json`` printed → :class:`Verdict`.

    The documented result object carries ``is_error``, ``result`` (the final
    text), ``structured_output`` (with ``--json-schema``), ``usage`` and
    ``total_cost_usd``. A failed sign-in or a usage limit sets ``is_error``
    with the message in ``result``; some failures print plain text instead.
    Seen in practice (Claude Code 2.1.357) besides: ``modelUsage`` keyed by the
    model the alias resolved to (recorded as the verdict's model) and
    ``permission_denials`` (tool calls the permission rules refused; noted in
    the verdict's detail)."""
    data: Any = None
    out = stdout.strip()
    if out:
        try:
            data = json.loads(out)
        except ValueError:
            for line in reversed(out.splitlines()):
                try:
                    data = json.loads(line)
                    break
                except ValueError:
                    continue
    if isinstance(data, list):  # stream-shaped: the last result message
        data = next(
            (m for m in reversed(data) if isinstance(m, dict) and m.get("type") == "result"),
            None,
        )
    if not isinstance(data, dict):
        both = f"{stdout}\n{stderr}"
        kind = classify_failure(both)
        if kind == "error" and returncode == 0:
            kind = "garbage"
        return Verdict(kind, detail=_cap(both.strip(), 600) or f"exit code {returncode}")
    raw_usage = data.get("usage")
    usage: dict[str, Any] = raw_usage if isinstance(raw_usage, dict) else {}
    tokens_in = (
        int(usage.get("input_tokens") or 0)
        + int(usage.get("cache_read_input_tokens") or 0)
        + int(usage.get("cache_creation_input_tokens") or 0)
    )
    tokens_out = int(usage.get("output_tokens") or 0)
    notional = float(data.get("total_cost_usd") or 0.0)
    result = str(data.get("result") or "")
    obj: Any = None
    if data.get("is_error") or str(data.get("subtype", "success")) != "success":
        v = Verdict(
            classify_failure(f"{result}\n{stderr}"),
            detail=_cap(result or stderr or str(data.get("subtype")), 600),
        )
    else:
        obj = data.get("structured_output")
        if not (isinstance(obj, dict) and "verdict" in obj):
            obj = find_verdict_json(result)
        if obj is None:
            v = Verdict("garbage", detail=_cap(result, 600) or "empty result")
        else:
            v = verdict_from(obj, mode)
    v.tokens_in, v.tokens_out, v.usd_notional = tokens_in, tokens_out, notional
    used = data.get("modelUsage")
    if isinstance(used, dict) and used:
        v.model = ",".join(str(k) for k in used)
    denied = data.get("permission_denials")
    if isinstance(denied, list) and denied:
        names = ", ".join(str(d.get("tool_name")) for d in denied[:5] if isinstance(d, dict))
        note = f"{len(denied)} tool call(s) refused by the permission rules: {names}"
        v.detail = f"{v.detail}; {note}" if v.detail else note
    return v


# -- the subscription route: claude -p ------------------------------------------------------


def cli_env(environ: Mapping[str, str]) -> dict[str, str]:
    """The ``claude -p`` child's environment: the caller's without any API key,
    provider switch or gateway variable (the launcher's removal list, every
    ``ANTHROPIC_*``, ``LLM_GATE_*`` and ``CLAUDE_CODE_USE_*`` variable, and the
    agent's secret list). The subscription's own OAuth variables stay."""
    from llm_gate.agent.launcher import REMOVED_VARS

    removed = (set(REMOVED_VARS) | set(SECRET_ENV)) - SUBSCRIPTION_VARS
    out = {
        k: v
        for k, v in environ.items()
        if k not in removed and (k in SUBSCRIPTION_VARS or not k.startswith(CLI_REMOVED_PREFIXES))
    }
    out["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    return out


READ_TOOLS = ("Read", "Glob", "Grep")
EDIT_TOOLS = ("Edit", "Write")


def cli_argv(
    command: str,
    req: Request,
    *,
    max_turns: int,
    extra: Sequence[str] = (),
) -> list[str]:
    """The ``claude -p`` command line (the prompt goes in on standard input).

    Flags, as documented in Claude Code's CLI reference
    (code.claude.com/docs/en/cli-reference) and headless guide
    (code.claude.com/docs/en/headless):

    * ``-p`` print mode; ``--output-format json`` one result object;
      ``--json-schema`` the verdict shape (``structured_output`` in the result);
    * ``--model`` the configured model (alias or full name);
    * ``--max-turns`` a bound on agentic turns; ``--no-session-persistence``;
    * ``--restricted``: no command-running tools or WebFetch unless ``--tools``
      names them, file tools confined to the working directory, only managed
      settings and ``--settings`` loaded (so no user ``apiKeyHelper`` and no
      project hooks), ``bypassPermissions`` refused;
    * ``--tools`` the built-in tools available at all; ``--allowedTools`` what
      runs without a prompt; ``--disallowedTools "mcp__*"`` no MCP tools;
      ``--strict-mcp-config`` no MCP servers from config files;
    * ``--permission-mode dontAsk`` and ``--permission-prompts none``: anything
      not pre-allowed is denied, nothing waits for a person.

    The working directory is the worktree (set as the child's ``cwd``; there is
    no flag for it)."""
    tools = list(READ_TOOLS)
    allowed = list(READ_TOOLS)
    if req.mode == "fix" and req.allow_edits:
        tools += [*EDIT_TOOLS, "Bash"]
        for c in req.check_commands:  # the command alone, and with arguments
            allowed += [f"Bash({c})", f"Bash({c} *)"]
        allowed[len(READ_TOOLS) : len(READ_TOOLS)] = EDIT_TOOLS
    argv = [
        command,
        "-p",
        "--output-format",
        "json",
        "--json-schema",
        json.dumps(SPLIT_SCHEMA if req.mode == "split" else VERDICT_SCHEMA, separators=(",", ":")),
        "--max-turns",
        str(max_turns),
        "--no-session-persistence",
        "--restricted",
        "--tools",
        ",".join(tools),
        "--allowedTools",
        ",".join(allowed),
        "--disallowedTools",
        "mcp__*,WebFetch,WebSearch",
        "--strict-mcp-config",
        "--permission-mode",
        "dontAsk",
        "--permission-prompts",
        "none",
    ]
    if req.model:
        argv += ["--model", req.model]
    return argv + list(extra)


Runner = Callable[[list[str], str, Path, dict[str, str], float], tuple[int, str, str]]


def run_child(
    argv: list[str], stdin: str, cwd: Path, env: dict[str, str], timeout: float
) -> tuple[int, str, str]:
    """Run a child to its end or until ``timeout`` (then all it started is
    stopped and :class:`subprocess.TimeoutExpired` raised)."""
    return run_group(argv, stdin, cwd, env, timeout)


@dataclass
class ClaudeCli:
    """``claude -p`` on the owner's subscription."""

    command: str = "claude"
    timeout_s: float = 900.0
    max_turns: int = 30
    extra_args: list[str] = field(default_factory=list)
    environ: Mapping[str, str] | None = None
    runner: Runner = run_child
    route: str = "subscription"

    def ask(self, req: Request) -> Verdict:
        argv = cli_argv(self.command, req, max_turns=self.max_turns, extra=self.extra_args)
        env = cli_env(os.environ if self.environ is None else self.environ)
        env |= NO_SYNC if req.linked else {}
        started = time.monotonic()
        try:
            code, out, err = self.runner(argv, build_prompt(req), req.root, env, self.timeout_s)
        except FileNotFoundError:
            return Verdict(
                "unavailable",
                route=self.route,
                model=req.model,
                detail=f"`{self.command}` not found (install Claude Code or set claude.command)",
            )
        except subprocess.TimeoutExpired:
            return Verdict(
                "timeout",
                route=self.route,
                model=req.model,
                seconds=round(time.monotonic() - started, 2),
                detail=f"no answer in {self.timeout_s:.0f} s; stopped",
            )
        except OSError as exc:  # it could not be started: Claude was not asked
            return Verdict("unavailable", route=self.route, model=req.model, detail=str(exc))
        v = parse_cli_output(out, err, code, req.mode)
        v.route, v.model = self.route, v.model or req.model
        v.seconds = round(time.monotonic() - started, 2)
        return v


# -- the API backup -------------------------------------------------------------------------


@dataclass
class ApiSupervisor:
    """One Messages API call through llm-gate's Claude backend
    (``ANTHROPIC_API_KEY``), under its own ledger purpose and daily cap."""

    budget: Any  # routing.cloud_budget.CloudBudget
    purpose: str = "cascade"
    daily_cap_usd: float = 1.0
    model: str = ""
    max_tokens: int = 4096
    effort: str = "high"
    timeout_s: float = 300.0
    llm_factory: Callable[..., Any] | None = None
    api_key: str | None = None
    route: str = "api"
    run: RunSpend = field(default_factory=RunSpend)  # shared by a run's supervisors

    def ask(self, req: Request) -> Verdict:
        from llm_gate.llm.anthropic_llm import BudgetError
        from llm_gate.routing.cloud_budget import DAY, text_bytes

        key = os.environ.get("ANTHROPIC_API_KEY", "") if self.api_key is None else self.api_key
        if not key and self.llm_factory is None:
            return Verdict("unavailable", route=self.route, detail="ANTHROPIC_API_KEY is not set")
        prompt = build_prompt(req)
        system = PROMPTS[req.mode].split("\n", 1)[0]
        size = text_bytes(prompt, system)
        est = self.budget.estimate(self.model, size, self.max_tokens)
        spent = self.budget.today_spent(self.purpose)
        if spent + est > self.daily_cap_usd:
            return Verdict(
                "budget",
                route=self.route,
                model=self.model,
                detail=f"{self.purpose} API cap: ${spent:.2f} spent today of ${self.daily_cap_usd:.2f}, "
                f"next call up to ${est:.2f}",
            )
        if not self.budget.allows(DAY, est):
            return Verdict(
                "budget", route=self.route, model=self.model, detail="the Claude budget is used up"
            )
        factory = self.llm_factory
        if factory is None:
            from llm_gate.llm.anthropic_llm import AnthropicLlm

            factory = AnthropicLlm
        llm = factory(
            api_key=key,
            model=self.model or None,
            effort=self.effort,
            max_tokens=self.max_tokens,
            timeout=self.timeout_s,
            budget=self.budget,
            purpose=self.purpose,
            charge_failed=True,
        )
        started = time.monotonic()
        model = str(getattr(llm, "model", self.model))
        most = self.budget.estimate(model, size, self.max_tokens)
        if not self.run.reserve(most):
            return Verdict(
                "budget",
                route=self.route,
                model=self.model,
                detail=f"the run's own limit (--max-usd): ${self.run.usd:.2f} used of "
                f"${self.run.max_usd or 0.0:.2f}, next call up to ${most:.2f}",
            )
        spent = most  # until it is known
        try:
            text, usage, usd = llm.chat_with_usage(prompt, system=system)
            spent = float(usd)
        except Exception as exc:  # noqa: BLE001 — any failure is an outcome, not a crash
            spent = float(getattr(exc, "usd", 0.0))
            return Verdict(
                "budget" if isinstance(exc, BudgetError) else classify_failure(str(exc)),
                route=self.route,
                model=self.model,
                usd=round(spent, 6),
                usd_unsettled=round(spent, 6) if getattr(exc, "unsettled", False) else 0.0,
                seconds=round(time.monotonic() - started, 2),
                detail=_cap(str(exc), 600),
            )
        except KeyboardInterrupt as exc:
            setattr(exc, "usd", most)  # noqa: B010 — what the ledger books for it, for the trace
            raise
        finally:
            self.run.settle(most, spent)
        obj = find_verdict_json(text)
        v = (
            verdict_from(obj, req.mode)
            if obj
            else Verdict("garbage", detail=_cap(text, 600) or "empty")
        )
        v.route, v.model = self.route, str(getattr(llm, "model", self.model))
        v.tokens_in = int(usage.get("input_tokens", 0)) + int(
            usage.get("cache_read_input_tokens", 0)
        )
        v.tokens_out = int(usage.get("output_tokens", 0))
        v.usd = round(float(usd), 6)
        v.seconds = round(time.monotonic() - started, 2)
        return v


__all__ = [
    "CLI_REMOVED_PREFIXES",
    "PROMPTS",
    "PROMPT_CHARS",
    "SPLIT_SCHEMA",
    "SUBSCRIPTION_VARS",
    "UNAVAILABLE",
    "VERDICT_SCHEMA",
    "ApiSupervisor",
    "ClaudeCli",
    "Request",
    "Supervisor",
    "Verdict",
    "build_prompt",
    "classify_failure",
    "cli_argv",
    "cli_env",
    "find_verdict_json",
    "parse_cli_output",
    "prompt_is_cut",
    "run_child",
    "verdict_from",
]

# SPDX-License-Identifier: AGPL-3.0-or-later
"""The cascade: each kind of compute for what it is good at.

One policy, used by ``llm-gate code --cascade`` and by the gateway's MCP
worker tools (``gateway/local_tools.py``). See docs/CASCADE.md.

Levels

* **0** — the project's checks (:mod:`.checks`): tests, linters, type
  checkers. They judge every result first and cost nothing.
* **1** — the own agent on the fast local model, headless, in a git worktree.
* **1b** — the same session continued on the deep local model, when it answers.
* **2** — a supervisor (Claude) debugs and fixes, with the whole trail.
* **3** — a supervisor plans at the start of a large task and reviews at the
  end of a risky or large change.

The policy (thresholds under ``cascade:`` in ``agent.yaml``)

* A local round = one worker run, then the checks. Passing checks end the
  chain at that level unless a review trigger fires (risk patterns by path
  and content, change size, a sampling rate); then level 3 reviews.
* After ``escalate_after`` failed rounds at a level the chain climbs: 1 → 1b
  → 2. Fix rounds carry the failing checks' output and resume the session.
* A worker that was cut (steps, time, …) before it changed anything has not said
  that nothing needs to change: the round counts as failed, also when the checks
  pass. ``no_change_reason`` in the result tells the two apart.
* The chain ends at the first supervisor that answers ``approve`` (a level-2
  fix counts when the checks pass after it). A supervisor's ``changes`` go
  back down to the lowest local level (``changes_to``) as a new round.
* Bounds: ``max_rounds`` local rounds, ``max_supervisor_calls`` supervisor
  calls, ``max_time_s`` wall time.
* Cuts: a project whose class (manifest or ``privacy.projects``) is in
  ``privacy.local_only`` never leaves the local levels unless the class is in
  ``privacy.allow_cloud``; a supervisor that is out of budget, at its plan
  limit or logged out ends the chain where it is. The result says the chain
  was cut, and why.
* Claude is reached on the subscription first (``claude -p``); the API key
  only with ``api_backup: true``, under the ledger purpose ``cascade`` and its
  own daily cap.
"""

from __future__ import annotations

import json
import math
import os
import random
import re
import time
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from llm_gate.agent import branches, contained, plainfile
from llm_gate.agent.allowance import (
    RunSpend,
    check_max_usd,
    check_purpose,
    purpose_calls,
    routes,
    start_call,
)
from llm_gate.agent.checks import (
    BASELINE_FAILED,
    Check,
    CheckResult,
    ChecksError,
    all_pass,
    baseline_cut,
    baseline_report,
    discover,
    failure_report,
    run_checks,
)
from llm_gate.agent.clash import main_lines
from llm_gate.agent.client import ChatClient, GateAway
from llm_gate.agent.gate import find_waiting
from llm_gate.agent.gitrun import run_git
from llm_gate.agent.handover import clean_new_files
from llm_gate.agent.headless import (
    RESULT_SCHEMA_VERSION,
    Options,
    SetupError,
    build,
    load_settings,
)
from llm_gate.agent.loop import Events
from llm_gate.agent.openings import NOT_OPEN_FORM
from llm_gate.agent.permissions import Policy, parse_rule, refused_by_rule
from llm_gate.agent.reviewrules import review_rules
from llm_gate.agent.session import new_id
from llm_gate.agent.settings import Settings, user_permissions_file
from llm_gate.agent.setup_run import Links, links_wanted, unlinked_hint, worktree_links
from llm_gate.agent.stubs import stub_added
from llm_gate.agent.supervisor import (
    ApiSupervisor,
    ClaudeCli,
    Request,
    Supervisor,
    Verdict,
)
from llm_gate.agent.testguard import WRONG_TEST_FORM, wrong_tests
from llm_gate.agent.tools import render_todos
from llm_gate.agent.trace import Trace
from llm_gate.agent.webtools import WebJob, known_values, without_values
from llm_gate.agent.workspace import (
    MASKED,
    Diff,
    WorkspaceError,
    Worktree,
    find_root,
    git,
    is_repo,
)
from llm_gate.knowledge.secrets import is_forbidden, redact
from llm_gate.limits import amount, count
from llm_gate.slots import Held, SlotBusy

if TYPE_CHECKING:
    from llm_gate.agent.roundgen import TaskGenerators

#: Exit codes of ``llm-gate code --cascade``.
CASCADE_EXIT = {
    "ok": 0,
    "failed": 1,
    "error": 1,
    "usage": 2,
    "unreviewed": 3,
    "no_change": 4,
    "busy": 5,
    "owner_review": 7,  # of a ladder alone; 6 is taken by the headless agent
    "interrupted": 130,
}

#: Why a chain ended whose local rounds are used up.
LOCAL_FAILED = "local levels could not make the checks pass"
#: Why it ended when git could not tell what was changed. The worktree is then kept.
WORK_LOST = "the changes could not be read"
#: A worker's stop reason when it ran out of its own bounds, in words.
RAN_OUT = {
    "max_steps": "steps ran out",
    "no_progress": "it made no progress",
    "time_limit": "time ran out",
}
#: What cut a worker that did not come to its own end, in words.
WORKER_CUT = {
    "max_steps": "the worker ran out of steps",
    "no_progress": "the worker made no progress and was stopped",
    "time_limit": "the worker ran out of time",
    "context_full": "the worker ran out of context",
    "empty_reply": "the worker stopped answering",
    "upstream_error": "the model server broke off the worker's run",
}
#: Why a run changed nothing (``no_change_class``), in words. Taken from what happened, never
#: from what the worker wrote: whether it means "nothing has to change" or "I could not find
#: the place" cannot be told apart, so both are ``no_edit``.
NO_CHANGE_CLASS = {
    "no_edit": "the worker ended without an edit: nothing to change, or it did not find where",
    "reverted": "it was changed and all of it was taken back",
    "tests_red": "the checks failed with the change, and it was taken back or not taken",
    "not_reproduced": "no new test fails on the code as it was, so the change was not taken",
    "blocked_by_test": "the task needs an existing test changed that the project protects",
    "links_changed": "a program wrote into the project's installed packages, through a link",
    "already_green": "the task's own check passed before any work, so nothing was done: either it is "
    "done already, or the check does not really run here",
    "too_big": "the change was over the limit of files or lines, so it was not taken",
    "old_lines_kept": "what the review asked for was done by altering lines that were there before "
    "this run, which the project keeps (append_only), so that was not taken",
    "generator_failed": "a code generator of the project failed or could not run after the change",
    "out_of_steps": "the worker was cut (steps, time, context, no progress) without a change",
    "other": "something else; see the error and the trail",
}
_LATE = "the answer took longer than its time"
#: Asked once, without tools, after a round whose steps ran out (:attr:`.loop.Agent.closing`):
#: else what the worker found out about a wrong test or a closed file is lost.
CLOSING = f"""\
You are out of steps. Do not call tools in this answer. Say in a few lines what is done, what is \
not, and why.
If a test that you were given is wrong itself, add one line for each such test, exactly in this \
form:
{WRONG_TEST_FORM}
If the cause is in a file that is closed to you, add one line for each such file, exactly in this \
form:
{NOT_OPEN_FORM}"""
#: Ends after which the next round begins a new conversation: the old one is what the server
#: refused, or it is too long to go on with.
_START_ANEW = ("upstream_error", "context_full")
#: How much of what a cut worker left behind goes into the next round's prompt.
_NOTE_CHARS = 1500
#: Red checks of others that a worker is shown beside its own ones.
_BROKEN = 3
_NOTE_FILES = 20

#: Risk areas: a change touching one of these (by path, or by a line it adds
#: or removes) is reviewed at level 3 although its checks pass.
DEFAULT_RISK: dict[str, dict[str, list[str]]] = {
    "auth": {
        "paths": [r"(^|/)(auth|login|session|permissions?|acl|oauth|jwt|crypto|security)\b"],
        "content": [
            r"\b(password|passwd|secret|api[_-]?key|jwt|bcrypt|argon2|hmac|csrf)\b",
            r"\bauthori[sz]",
            r"\bauthenticat",
        ],
    },
    "money": {
        "paths": [r"(^|/)(payments?|billing|invoices?|pricing|checkout|wallet|ledger)\b"],
        "content": [r"\b(price|amount|currency|refund|invoice|charge|payment|balance)\b"],
    },
    "migrations": {
        "paths": [r"(^|/)(migrations?|alembic)/", r"\.sql$"],
        "content": [r"\b(ALTER|DROP|CREATE)\s+(TABLE|INDEX|COLUMN)\b"],
    },
    "deletion": {
        "paths": [],
        "content": [
            r"\brm\s+-[a-zA-Z]*[rf]",
            r"\bshutil\.rmtree\b",
            r"\bos\.(remove|unlink|rmdir)\b",
            r"\.unlink\(",
            r"\bDELETE\s+FROM\b",
            r"\bTRUNCATE\b",
            r"\bremove_dir_all\b",
        ],
    },
    "concurrency": {
        "paths": [],
        "content": [
            r"\b(threading|multiprocessing|asyncio)\b",
            r"\b(Lock|RLock|Semaphore|Mutex|RwLock|Condition)\b",
            r"\bgo\s+func\b",
            r"\bsync\.(Mutex|WaitGroup)\b",
            r"\bAtomic\w*\b",
        ],
    },
    "public_interface": {
        "paths": [r"(^|/)(api|openapi|proto)\b", r"\.proto$", r"(^|/)__init__\.py$"],
        # a signature removed or changed: a definition on a removed line
        "content_removed": [
            r"^\s*(def|class|async def)\s+[A-Za-z]",
            r"^\s*pub\s+(fn|struct|enum|trait)\b",
            r"^\s*export\s",
            r"^\s*func\s+[A-Z]",
        ],
    },
}


# -- configuration ---------------------------------------------------------------------------


@dataclass
class CascadeConfig:
    fast_model: str = "gate-code-fast"
    deep_model: str = "gate-code"
    max_rounds: int = 6
    escalate_after: int = 2
    max_supervisor_calls: int = 3
    max_time_s: float = 3600.0
    changes_to: str = "fast"
    worker_max_steps: int = 40
    worker_max_time_s: float = 900.0
    worker_idle_steps: int = 10  # 0 = a worker may read until its steps run out
    checks_baseline: bool = True
    checks_output_chars: int = 6000
    plan_enabled: bool = True
    plan_task_chars: int = 2000
    review_enabled: bool = True
    review_local: bool = True  # a ladder's, by a local model where Claude may not be asked
    review_lines: int = 300
    review_files: int = 10
    review_sample_rate: float = 0.0
    risk: dict[str, dict[str, list[str]]] = field(default_factory=lambda: dict(DEFAULT_RISK))
    level2_model: str = "opus"
    level2_edit: bool = True
    level2_max_turns: int = 40
    level2_timeout_s: float = 1200.0
    level3_model: str = "fable"
    level3_max_turns: int = 30
    level3_timeout_s: float = 900.0
    subscription_daily_calls: int = 40
    claude_extra_args: list[str] = field(default_factory=list)
    api_backup: bool = False
    api_purpose: str = "cascade"
    api_daily_usd: float = 1.0
    api_max_usd: float | None = None  # of one run (--max-usd)
    purpose: str = ""  # the caller's budget line (--purpose); "" = api_purpose
    purposes: dict[str, int] = field(default_factory=dict)  # → subscription calls a day
    api_level2_model: str = ""
    api_level3_model: str = ""
    api_max_tokens: int = 4096
    privacy_manifest: str = ""
    privacy_local_only: list[str] = field(default_factory=lambda: ["private", "client"])
    privacy_allow_cloud: list[str] = field(default_factory=list)
    privacy_projects: dict[str, str] = field(default_factory=dict)
    mcp_roots: list[str] = field(default_factory=list)
    mcp_max_steps: int = 30
    mcp_max_time_s: float = 600.0

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None) -> CascadeConfig:
        c = dict(cfg or {})
        d = cls()

        def sub(key: str) -> dict[str, Any]:
            v = c.get(key) or {}
            return dict(v) if isinstance(v, Mapping) else {}

        models, worker, checks = sub("models"), sub("worker"), sub("checks")
        plan, review, sup, api = sub("plan"), sub("review"), sub("supervisor"), sub("api")
        privacy, mcp = sub("privacy"), sub("mcp")
        l2 = dict(sup.get("level2") or {})
        l3 = dict(sup.get("level3") or {})
        api_models = dict(api.get("models") or {})
        risk = review.get("risk")
        return cls(
            fast_model=str(models.get("fast", d.fast_model) or ""),
            deep_model=str(models.get("deep", d.deep_model) or ""),
            max_rounds=count(c.get("max_rounds", d.max_rounds), "cascade.max_rounds"),
            escalate_after=max(
                1, count(c.get("escalate_after", d.escalate_after), "cascade.escalate_after")
            ),
            max_supervisor_calls=count(
                c.get("max_supervisor_calls", d.max_supervisor_calls),
                "cascade.max_supervisor_calls",
            ),
            max_time_s=amount(c.get("max_time_s", d.max_time_s), "cascade.max_time_s"),
            changes_to=str(c.get("changes_to", d.changes_to)),
            worker_max_steps=count(
                worker.get("max_steps", d.worker_max_steps), "cascade.worker.max_steps"
            ),
            worker_max_time_s=amount(
                worker.get("max_time_s", d.worker_max_time_s), "cascade.worker.max_time_s"
            ),
            worker_idle_steps=count(
                worker.get("idle_steps", d.worker_idle_steps), "cascade.worker.idle_steps"
            ),
            checks_baseline=bool(checks.get("baseline", d.checks_baseline)),
            checks_output_chars=count(
                checks.get("output_chars", d.checks_output_chars), "cascade.checks.output_chars"
            ),
            plan_enabled=bool(plan.get("enabled", d.plan_enabled)),
            plan_task_chars=count(
                plan.get("task_chars", d.plan_task_chars), "cascade.plan.task_chars"
            ),
            review_enabled=bool(review.get("enabled", d.review_enabled)),
            review_local=bool(review.get("local", d.review_local)),
            review_lines=count(review.get("lines", d.review_lines), "cascade.review.lines"),
            review_files=count(review.get("files", d.review_files), "cascade.review.files"),
            review_sample_rate=amount(
                review.get("sample_rate", d.review_sample_rate), "cascade.review.sample_rate"
            ),
            risk=dict(risk) if isinstance(risk, Mapping) else dict(DEFAULT_RISK),
            level2_model=str(l2.get("model", d.level2_model) or ""),
            level2_edit=bool(l2.get("edit", d.level2_edit)),
            level2_max_turns=count(
                l2.get("max_turns", d.level2_max_turns), "cascade.supervisor.level2.max_turns"
            ),
            level2_timeout_s=amount(
                l2.get("timeout_s", d.level2_timeout_s), "cascade.supervisor.level2.timeout_s"
            ),
            level3_model=str(l3.get("model", d.level3_model) or ""),
            level3_max_turns=count(
                l3.get("max_turns", d.level3_max_turns), "cascade.supervisor.level3.max_turns"
            ),
            level3_timeout_s=amount(
                l3.get("timeout_s", d.level3_timeout_s), "cascade.supervisor.level3.timeout_s"
            ),
            subscription_daily_calls=count(
                sup.get("subscription_daily_calls", d.subscription_daily_calls),
                "cascade.supervisor.subscription_daily_calls",
            ),
            claude_extra_args=[str(a) for a in (sup.get("extra_args") or [])],
            api_backup=bool(c.get("api_backup", d.api_backup)),
            api_purpose=str(api.get("purpose", d.api_purpose)),
            api_daily_usd=amount(api.get("daily_usd", d.api_daily_usd), "cascade.api.daily_usd"),
            api_max_usd=check_max_usd(api.get("max_usd_per_run")),
            purpose=check_purpose(str(c["purpose"])) if c.get("purpose") else "",
            purposes=purpose_calls(sub("purposes")),
            api_level2_model=str(api_models.get("level2", "") or ""),
            api_level3_model=str(api_models.get("level3", "") or ""),
            api_max_tokens=count(api.get("max_tokens", d.api_max_tokens), "cascade.api.max_tokens"),
            privacy_manifest=str(privacy.get("manifest", "") or ""),
            privacy_local_only=[
                str(x) for x in privacy.get("local_only", d.privacy_local_only) or []
            ],
            privacy_allow_cloud=[str(x) for x in privacy.get("allow_cloud") or []],
            privacy_projects={str(k): str(v) for k, v in (privacy.get("projects") or {}).items()},
            mcp_roots=[str(x) for x in mcp.get("roots") or []],
            mcp_max_steps=count(mcp.get("max_steps", d.mcp_max_steps), "cascade.mcp.max_steps"),
            mcp_max_time_s=amount(
                mcp.get("max_time_s", d.mcp_max_time_s), "cascade.mcp.max_time_s"
            ),
        )

    @property
    def ledger_purpose(self) -> str:
        return self.purpose or self.api_purpose

    @property
    def purpose_daily_calls(self) -> int | None:
        """The caller's own bound on subscription calls; ``None`` without a
        purpose, 0 for one that was given none."""
        return self.purposes.get(self.purpose, 0) if self.purpose else None


# -- privacy ---------------------------------------------------------------------------------


def _inside(path: Path, base: Path) -> bool:
    try:
        path.relative_to(base)
    except ValueError:
        return False
    return True


def _real(p: str | Path) -> Path:
    return Path(os.path.realpath(os.path.expanduser(os.path.expandvars(str(p)))))


def classify_project(project: Path, cfg: CascadeConfig) -> tuple[str, str]:
    """The project's privacy class and where it came from.

    ``privacy.projects`` (path → class) first, then the project manifest
    (``origin: client`` → ``client``; ``rag: private`` → ``private``;
    ``rag: yes`` → ``shareable``; otherwise ``unmarked``). The deepest match
    wins. A project in neither is ``unknown``. What ``llm-gate new`` recorded
    for its projects is held against the manifest's answer (:func:`_registered`),
    and a local class in the project's own file always holds (:func:`file_class`)."""
    project = _real(project)
    if (configured := configured_class(project, cfg)) is not None:
        return configured
    best: tuple[int, str, str] | None = None
    from llm_gate import paths
    from llm_gate.knowledge.manifest import load_manifest, local_host, map_path

    mpath = (
        _real(cfg.privacy_manifest)
        if cfg.privacy_manifest
        else paths.state_root() / "corpus" / "manifest.jsonl"
    )
    here = local_host()
    for e in load_manifest(mpath):
        local = map_path(e, {}, here)
        if local is None:
            continue
        p = _real(local)
        if not _inside(project, p) or (best is not None and len(p.parts) <= best[0]):
            continue
        if e.origin == "client":
            cls = "client"
        elif e.rag == "private":
            cls = "private"
        elif e.rag == "yes":
            cls = "shareable"
        else:
            cls = "unmarked"
        best = (len(p.parts), cls, f"manifest {mpath.name}: {e.id}")
    cls, why = _registered(project, best or (0, "unknown", "in no manifest"), cfg)
    if cloud_allowed(cls, cfg) and (own := file_class(project, cfg)) is not None:
        return own
    return cls, why


def file_class(project: Path, cfg: CascadeConfig) -> tuple[str, str] | None:
    """The class in ``.llm-gate/project.yaml`` of the project or a folder above
    it, if that class stays local. The file moves with the project, but anybody
    can write one: a class that may reach the cloud grants nothing here. A file
    that cannot be read, or names no known class, counts as ``private``."""
    from llm_gate.agent.spec import PRIVACY, SPEC_FILE

    project = _real(project)
    for folder in (project, *project.parents):
        p = folder / SPEC_FILE
        cls, why = "private", f"{p} cannot be read, so it stays local"
        try:
            data = yaml.safe_load(plainfile.read_text(folder, SPEC_FILE))
            if isinstance(data, dict) and data.get("privacy") in PRIVACY:
                cls, why = data["privacy"], str(p)
        except (FileNotFoundError, NotADirectoryError):
            if not p.is_symlink():
                continue
        except (OSError, ValueError, RecursionError, yaml.YAMLError):
            pass
        if not cloud_allowed(cls, cfg):
            return cls, why
    return None


def configured_class(project: Path, cfg: CascadeConfig) -> tuple[str, str] | None:
    """What ``cascade.privacy.projects`` says about the project, if anything."""
    project = _real(project)
    best: tuple[int, str, str] | None = None
    for path, cls in cfg.privacy_projects.items():
        p = _real(path)
        if _inside(project, p) and (best is None or len(p.parts) > best[0]):
            best = (len(p.parts), cls, f"agent.yaml cascade.privacy.projects[{path}]")
    return None if best is None else (best[1], best[2])


def _registered(project: Path, found: tuple[int, str, str], cfg: CascadeConfig) -> tuple[str, str]:
    """``found`` (depth, class, source), unless the registry of ``llm-gate
    new`` makes the project more local, or holds the person's own choice for
    exactly this project (:mod:`.privacy_registry`)."""
    from llm_gate.agent import privacy_registry as reg

    depth, cls, why = found
    try:
        e = reg.lookup(project)
    except reg.RegistryError as exc:
        if not cloud_allowed(cls, cfg):
            return cls, why
        return "private", f"the privacy registry cannot be read, so it stays local ({exc})"
    if e is not None:
        chosen = e.confirmed and e.path == project and len(e.path.parts) >= depth
        more_local = cloud_allowed(cls, cfg) and not cloud_allowed(e.cls, cfg)
        if chosen or more_local:
            return e.cls, "chosen in llm-gate new" if e.confirmed else "set by llm-gate new"
    return cls, why


def cloud_allowed(cls: str, cfg: CascadeConfig) -> bool:
    return cls not in cfg.privacy_local_only or cls in cfg.privacy_allow_cloud


# -- review triggers -------------------------------------------------------------------------


def _diff_lines(diff: str) -> tuple[list[str], list[str]]:
    added, removed = [], []
    for line in diff.splitlines():
        if line.startswith(("+++", "---")):
            continue
        if line.startswith("+"):
            added.append(line[1:])
        elif line.startswith("-"):
            removed.append(line[1:])
    return added, removed


def review_triggers(
    diff: str,
    files: list[dict[str, str]],
    cfg: CascadeConfig,
    *,
    rng: Callable[[], float] = random.random,
) -> list[str]:
    """Why a change whose checks pass should still be reviewed (empty = no
    review): a risk area by path or content, its size, or the sample."""
    out: list[str] = []
    added, removed = _diff_lines(diff)
    paths = [f["path"] for f in files]
    for name, spec in cfg.risk.items():
        hit = ""
        for pat in spec.get("paths") or []:
            rx = re.compile(pat, re.IGNORECASE)
            if m := next((p for p in paths if rx.search(p)), None):
                hit = f"path {m}"
                break
        if not hit:
            for pat in spec.get("content") or []:
                rx = re.compile(pat)
                if any(rx.search(line) for line in (*added, *removed)):
                    hit = f"content /{pat}/"
                    break
        if not hit:
            for pat in spec.get("content_removed") or []:
                rx = re.compile(pat)
                if any(rx.search(line) for line in removed):
                    hit = f"removed or changed definition /{pat}/"
                    break
        if not hit and name == "deletion" and any(f.get("change") == "deleted" for f in files):
            hit = "a file is deleted"
        if hit:
            out.append(f"risk: {name} ({hit})")
    n = len(added) + len(removed)
    if cfg.review_lines and n >= cfg.review_lines:
        out.append(f"size: {n} lines changed (review from {cfg.review_lines})")
    if cfg.review_files and len(files) >= cfg.review_files:
        out.append(f"size: {len(files)} files changed (review from {cfg.review_files})")
    if cfg.review_sample_rate > 0 and rng() < cfg.review_sample_rate:
        out.append(f"sample: {cfg.review_sample_rate:.0%} of changes are reviewed")
    return out


# -- the local worker ------------------------------------------------------------------------


@dataclass
class WorkerRun:
    model: str
    stop_reason: str
    final: str = ""
    error: str = ""
    session: str = ""
    steps: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    seconds: float = 0.0
    commands: list[dict[str, Any]] = field(default_factory=list)
    refused: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: dict[str, int] = field(default_factory=dict)
    tool_errors: dict[str, int] = field(default_factory=dict)
    gate_wait_s: float = 0.0  # spent waiting for the gate to come back
    private_weights: bool = False  # a model tuned on private material answered
    looked: list[str] = field(default_factory=list)  # the project's files it read, latest last
    note: str = ""  # its last words and its list of things to do; for local levels only
    edited: bool = False  # one of its tools changed a file, also when it was changed back

    @property
    def gate_away(self) -> bool:
        """The gate went away and stayed away: no word about the model."""
        return self.stop_reason == "gate_unreachable"

    @property
    def unavailable(self) -> bool:
        """The model never answered (unknown to the gate, no upstream)."""
        return self.stop_reason == "upstream_error" and self.steps <= 1 and not self.commands


@dataclass
class LocalWorker:
    """The own agent, headless, in-process (:func:`headless.build` +
    :meth:`Agent.run`), one run per round. The session is resumed across
    rounds and models, so a fix round sees the whole trail."""

    settings_factory: Callable[[], Settings] = load_settings
    client: ChatClient | None = None
    session_dir: Path | None = None
    allow: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()
    knowledge_private: bool | None = None  # None = agent.yaml's choice
    memory: bool = True  # False = no notes and no ai.md, whatever memory.workers says
    batch: bool = False  # part of a job that holds a GPU slot
    #: The agent turns Ctrl-C into a result. True = it ends the whole job, not only the round.
    stop_on_interrupt: bool = False
    wait_until: float = math.inf  # the job's end (monotonic): no gate is waited for after it
    slot: Held | None = None  # the round is stopped when this slot is lost
    links: Mapping[str, Path] = field(default_factory=dict)  # the worktree's linked folders
    #: Set by the cascade and the ladder: the real project (a round works in a worktree,
    #: which no list of projects names) and the class they work by.
    project: Path | None = None
    privacy: str = ""
    #: One for all rounds: ``replace()`` hands the same one on.
    web: WebJob = field(default_factory=WebJob)
    #: The permission rules of the whole job, read before its first round: a round may
    #: have written other ones, or a program that it started.
    rules: Policy | None = None
    #: :attr:`.loop.Agent.idle_steps`. Set by the cascade, whose rounds have to change
    #: something; a planner or ``local_prepare`` only reads.
    idle_steps: int = 0
    closing: str = ""  # :attr:`.loop.Agent.closing`. Set by the cascade, for its rounds only
    events: Events | None = None  # who watches the rounds (nobody can be asked)
    commands: str = ""  # --commands: the level of :mod:`.contained`, "" = by the configuration

    @property
    def only_answers(self) -> bool:
        """May it use no file and no command? Then an answer that is cut off loses no work,
        and its time holds for the request too, not only between two steps."""
        return {"read:**", "write:**", "bash:*"} <= set(self.deny)

    @property
    def no_tools(self) -> bool:
        """Is every kind of tool closed to it? Then none is offered: a model that is offered one
        calls it, and spends on the refusal the step that its answer needed."""
        return self.only_answers and "web:*" in self.deny

    def bound_wait(self, s: Settings) -> None:
        """Keep the wait for a gate that is away within the job's own time."""
        if s.gate.gate_wait_s > 0:  # 0 = do not wait at all, which is another answer
            left = max(0.001, self.wait_until - time.monotonic())
            s.gate = replace(s.gate, gate_wait_s=min(s.gate.gate_wait_s, left))

    def _keeps_private(self, s: Settings) -> bool:
        """Does all that this worker says stay here? Not when a supervisor may read it, or
        an MCP client, nor when nobody said what class the project has."""
        if self.web.mcp or not self.privacy:
            return False
        return not cloud_allowed(self.privacy, config_from(s))

    def run(
        self,
        root: Path,
        task: str,
        model: str,
        *,
        resume: str | None,
        max_steps: int,
        max_time: float,
    ) -> WorkerRun:
        s = self.settings_factory()
        s.fallback_models = []  # the level is the model: no silent fallback
        self.bound_wait(s)
        if self.knowledge_private is not None:
            s.knowledge = {**s.knowledge, "include_private": self.knowledge_private}
        opts = Options(
            cwd=root,
            model=model,
            max_steps=max_steps,
            max_time=max_time,
            allow=self.allow,
            deny=self.deny,
            resume=resume,
            links=self.links,
            returns_diff=True,
            own_history=True,
            memory="worker" if self.memory else "off",
            private_notes=self._keeps_private(s),
            idle_steps=self.idle_steps,
        )
        started = time.monotonic()
        try:
            built = build(
                opts,
                root,
                interactive=False,
                events=self.events,
                settings=s,
                client=self.client,
                session_dir=self.session_dir,
                cloud=False,  # a local level (or MCP worker) is never silently Claude
                project=self.project,
                privacy=self.privacy,
                web_job=self.web,
                rules=self.rules,
            )
        except GateAway as exc:
            seconds = round(time.monotonic() - started, 2)
            return WorkerRun(
                model, "gate_unreachable", error=str(exc), seconds=seconds, gate_wait_s=seconds
            )
        built.agent.closing = self.closing
        if self.no_tools:
            built.agent.tools = {}
        client = built.agent.client
        client.start(self.wait_until)
        waited = client.waited_s
        if self.batch:
            client.batch = True
        late = client.ends_in(max_time, _LATE) if self.only_answers else nullcontext()
        with late, nullcontext() if self.slot is None else self.slot.on_lost(client.stop):
            result = built.agent.run(task)
        if result.error == _LATE:
            result = replace(result, stop_reason="time_limit")
        if self.stop_on_interrupt and result.stop_reason == "interrupted":
            raise KeyboardInterrupt
        t = built.agent.totals
        return WorkerRun(
            model=built.agent.model,
            stop_reason=result.stop_reason,
            final=result.final,
            error=result.error,
            session=built.session.id,
            steps=result.steps,
            tokens_in=t.prompt_tokens,
            tokens_out=t.completion_tokens,
            seconds=round(time.monotonic() - started, 2),
            commands=list(built.ctx.commands),
            refused=list(built.agent.refused),
            tool_calls=dict(t.tool_calls),
            tool_errors=dict(t.tool_errors),
            gate_wait_s=round(client.waited_s - waited, 2),
            private_weights=client.private_weights,
            looked=files_read(built.agent.messages, root),
            note=last_note(built.agent.messages, built.ctx.todos),
            edited=bool(built.ctx.originals),
        )


def files_read(messages: list[dict[str, Any]], root: Path) -> list[str]:
    """The project's files that the ``read`` and ``symbol`` calls named, the latest last. Only names of
    files that are there, inside the project and not secret-looking."""
    top = _real(root)
    out: dict[str, None] = {}
    for m in messages:
        for call in m.get("tool_calls") or []:
            fn = call.get("function") or {}
            if fn.get("name") not in ("read", "symbol"):
                continue
            try:
                name = json.loads(fn.get("arguments") or "{}")["path"]
                p = _real(top / str(name))
                rel = p.relative_to(top)
                if not p.is_file() or is_forbidden(rel):
                    continue
            except (ValueError, KeyError, TypeError, OSError):
                continue
            out.pop(rel.as_posix(), None)
            out[rel.as_posix()] = None
    return list(out)[-_NOTE_FILES:]


def last_note(messages: list[dict[str, Any]], todos: list[dict[str, str]]) -> str:
    """The last words of a worker and its list of things to do, bounded."""
    said = next(
        (
            str(m["content"]).strip()
            for m in reversed(messages)
            if m.get("role") == "assistant" and str(m.get("content") or "").strip()
        ),
        "",
    )
    parts = [said[-_NOTE_CHARS:]] if said else []
    if todos:
        parts.append("Its list:\n" + render_todos(todos)[:_NOTE_CHARS])
    return "\n".join(parts)


# -- prompts for the local rounds ------------------------------------------------------------


def first_prompt(task: str, checks: list[Check], steps: list[str]) -> str:
    out = [task.strip()]
    if steps:
        out.append("A plan to follow:\n" + "\n".join(f"{i}. {s}" for i, s in enumerate(steps, 1)))
    if checks:
        out.append(
            "When you are done, the project's checks will be run: "
            + "; ".join(c.shown for c in checks)
            + ". Run them yourself before you finish if you can. Do not weaken, skip or "
            "delete tests to make them pass."
        )
    return "\n\n".join(out)


def fix_prompt(results: list[CheckResult], note: str = "", *, told: bool = False) -> str:
    """``told``: the output itself says what to do, and to look for a cause would be wrong."""
    lead = note or "The project's checks fail after your change."
    todo = "Do what is said there" if told else "Find the cause and fix it"
    return (
        f"{lead}\n\n{failure_report(results)}\n\n{todo}. Do not weaken, "
        "skip or delete tests. Finish with a short summary of what you changed."
    )


def broken_words(red: Sequence[CheckResult]) -> str:
    """What the change of a round broke of the work of others, in short: its own red checks
    are shown in full."""
    rows = [f"- {r.name}: `{r.command}`\n{main_lines(r.output)}" for r in red[:_BROKEN]]
    if more := [r.name for r in red[_BROKEN:]]:
        rows.append(f"- and {', '.join(more)}")
    return (
        "You broke what others built: these checks were green before your work and are red now. "
        "They have to be green again at the end.\n" + "\n".join(rows)
    )


def objected_prompt(wrong: str) -> str:
    return (
        f"All checks pass, but your change is not taken as it is:\n\n{wrong}\n\nYour work is in the "
        "files. Put only this right, and keep the rest. Finish with a short summary."
    )


def generated_prompt(left: str, results: list[CheckResult]) -> str:
    """For a worker that waited for generated files: they are made now."""
    out = (
        "The command that writes the generated files has run now. You said that this is left to "
        f"do:\n{left}\n\nRead the generated files that you need and do it now. There is no further "
        "round for this. Finish with a short summary."
    )
    red = failure_report(results)
    return f"{out}\n\nThese checks fail so far:\n\n{red}" if not all_pass(results) else out


def anew_prompt(task: str, stop: str, prompt: str) -> str:
    """``prompt`` for a worker that does not have the conversation before it: with the task."""
    return (
        f"{task}\n\nAnother worker has begun this: {WORKER_CUT[stop]}. What it changed is in the "
        f"files already; go on from there.\n\n{prompt}"
    )


def undone_prompt(task: str, wr: WorkerRun, results: Sequence[CheckResult] = ()) -> str:
    """The next round after a worker that was cut before it changed anything."""
    why = WORKER_CUT.get(wr.stop_reason, "the worker was cut")
    out = [
        f"This task is not done: {why} before anything was changed.",
        f"The task:\n{task.strip()[:_NOTE_CHARS]}",
    ]
    if wr.looked:
        out.append("Files read so far: " + ", ".join(wr.looked))
    if wr.note:
        out.append(f"The last words of the round before:\n{wr.note}")
    if not all_pass(list(results)):
        out.append(f"The project's checks fail:\n\n{failure_report(list(results))}")
    out.append(
        "Do not start the search again. Read only what you still need, then make the change. "
        "If you are sure that nothing has to change, say so and why. Finish with a short summary."
    )
    return "\n\n".join(out)


def second_look_prompt(task: str) -> str:
    """For the next level, after a worker that said it was done and changed nothing."""
    return (
        "Another worker looked at this task and ended without a change. The checks pass, but they "
        "passed before any work too, so they do not show that the task is done. Look for "
        f"yourself, and do not rely on what was said before.\n\nThe task:\n{task.strip()}\n\n"
        "Make the change. If nothing has to change, leave the files alone and say what in the "
        "code shows it. If you cannot find the place, say where you looked. Finish with a short "
        "summary."
    )


def changes_prompt(changes: list[str], who: str) -> str:
    items = "\n".join(f"- {c}" for c in changes)
    return (
        f"{who} asked for these changes:\n{items}\n\nMake them, run the checks, and finish "
        "with a short summary."
    )


# -- the cascade -----------------------------------------------------------------------------


@dataclass
class CascadeResult:
    data: dict[str, Any]

    @property
    def status(self) -> str:
        return str(self.data["status"])

    @property
    def exit_code(self) -> int:
        return int(self.data["exit_code"])


def workspace_cut(exc: WorkspaceError) -> dict[str, str]:
    return {"kind": "workspace", "why": f"{exc}; the worktree was kept"[:600]}


class _End(Exception):
    def __init__(self, level: str, reason: str, cut: dict[str, str] | None = None) -> None:
        super().__init__(reason)
        self.level = level
        self.reason = reason
        self.cut = cut


@dataclass(frozen=True)
class Parent:
    """The ladder (:mod:`.ladder`) a cascade is one task of. The cascade then
    works on the ladder's integration worktree, so what depends on the real
    project — its privacy class above all — is decided there and passed down."""

    ladder: str
    task: str
    project: Path
    privacy: tuple[str, str]  # class, and where it came from
    checks: tuple[Check, ...]
    checks_source: str
    private_weights: bool = False  # the tree holds work of a model with private weights


def consult(
    supervisors: list[Supervisor],
    req: Request,
    level: str,
    *,
    cfg: CascadeConfig,
    trace: Trace,
    notices: list[str],
) -> tuple[Verdict, int]:
    """The subscription first, then the API backup (when
    enabled): the answer and how many calls were made."""
    calls = 0
    last = Verdict("unavailable", detail="no supervisor configured")
    booked = {"purpose": cfg.purpose} if cfg.purpose else {}
    for sup in supervisors:
        more: dict[str, Any] = dict(booked)
        if sup.route == "subscription":
            call, why = start_call(cfg, trace, level=level, role=req.mode, **booked)
            if not call:
                last = Verdict("budget", route="subscription", detail=why)
                trace.hop(
                    level=level,
                    role=req.mode,
                    route="subscription",
                    verdict="budget",
                    detail=last.detail,
                    **booked,
                )
                continue
            more["call"] = call
        try:
            v = sup.ask(req)
        except BaseException as exc:
            usd = float(getattr(exc, "usd", 0.0))
            trace.hop(
                level=level,
                role=req.mode,
                model=req.model,
                route=sup.route,
                usd=usd,
                verdict="interrupted" if isinstance(exc, KeyboardInterrupt) else "error",
                detail=f"{type(exc).__name__}: {exc}"[:400],
                **more,
                **({"usd_unsettled": usd} if usd else {}),
            )
            raise
        calls += 1
        trace.hop(
            level=level,
            role=req.mode,
            model=v.model or req.model,
            route=v.route or sup.route,
            tokens_in=v.tokens_in,
            tokens_out=v.tokens_out,
            usd=v.usd,
            usd_notional=v.usd_notional,
            verdict=v.outcome,
            seconds=v.seconds,
            detail=("; ".join(x for x in (v.summary, v.detail) if x) or "; ".join(v.changes))[:400],
            **more,
            **({"usd_unsettled": v.usd_unsettled} if v.usd_unsettled else {}),
        )
        if v.outcome in ("limit", "auth"):
            notices.append(
                f"Claude ({v.route}) could not be used: "
                + (
                    "the plan's usage limit is reached"
                    if v.outcome == "limit"
                    else "Claude Code is not logged in"
                )
                + (f" ({v.detail[:200]})" if v.detail else "")
            )
        if v.available:
            return v, calls
        last = v
    return last, calls


@dataclass
class Cascade:
    """One cascade run over ``project``. ``local_only`` stops at the local
    levels (the MCP worker tools); ``supervisors`` replaces the built ones
    (tests)."""

    project: Path
    cfg: CascadeConfig
    worker: LocalWorker = field(default_factory=LocalWorker)
    settings: Settings | None = None
    local_only: bool = False
    plan: bool | None = None  # None = by the task's size
    supervisors: dict[str, list[Supervisor]] | None = None
    trace_dir: Path | None = None
    rng: Callable[[], float] = random.random
    clock: Callable[[], float] = time.monotonic
    worktree_link: Links = None  # None = by the setting
    keep_worktree: bool = False
    extra_checks: list[Check] = field(default_factory=list)  # run after the discovered ones
    parent: Parent | None = None  # set by the ladder
    start_level: str = "1"  # "1b" = start on the deep model when it is served
    slot: Held | None = None  # the GPU slot the local rounds run under
    #: Ctrl-C ends the run with a result (status ``interrupted``), not an exception.
    result_on_interrupt: bool = False
    #: Work although the checks fail before any work: making them pass is the task.
    fix_baseline: bool = False
    #: A level whose worker says "done" and changed nothing is not asked again: the
    #: same files fail the same checks. The chain climbs at once.
    climb_unchanged: bool = False
    #: A worker that ends without a change while the checks pass is not the last word: the next
    #: local level looks once. No supervisor is asked because of it. (:attr:`climb_unchanged`
    #: is about checks that fail.)
    climb_no_change: bool = False
    #: Leave a result that is ok or unreviewed as this new local branch, one commit.
    branch: str = ""
    #: Asked after red checks of a round: may mend the layout of the files in the worktree,
    #: until a time (monotonic). Says whether it changed anything, and what happened.
    tidy: Callable[[Worktree, list[CheckResult], float], tuple[bool, str]] | None = None
    #: Asked about the last reply of each round: why more rounds would be of no use, as the
    #: worker says; ``""`` = go on. It ends the chain, but for a change whose checks pass.
    gives_up: Callable[[str], str] | None = None
    #: Asked before that, with the worktree, the last reply and the results of the checks: what
    #: to tell the worker: that the checks contradict its reply, or what a red one means;
    #: ``""`` = nothing. The same words are told once in a run, with what the next round gets
    #: anyhow. Also asked, as ``gives_up`` is, when the reply is empty.
    contradicts: Callable[[Worktree, str, list[CheckResult]], str] | None = None
    #: Asked after each round whose checks are red, with the worktree, the round's last reply and
    #: the results: does an existing test stand in the way? What it says ends the chain at once,
    #: before another round, level or supervisor; ``""`` = go on.
    blocked: Callable[[Worktree, str, list[CheckResult]], str] | None = None
    #: Asked with the worktree when all checks of a round pass: what the worker still has to put
    #: right in its change; ``""`` = nothing. It has the change before it then, and would have to
    #: make it again when the caller only refused it at the end. The same words are said once.
    objects: Callable[[Worktree], str] | None = None
    #: The project's code generators, for a task of a ladder (:mod:`.roundgen`): asked after each
    #: round, before the checks.
    generators: TaskGenerators | None = None
    say: Callable[[str], None] | None = None  # gets each hop as one line
    #: Told the id of the run and its worktree, before any work.
    on_start: Callable[[str, Worktree], None] | None = None
    said: list[str] = field(default_factory=list, init=False)  # about the workers' sandbox

    def __post_init__(self) -> None:
        self.spend = RunSpend(self.cfg.api_max_usd)  # one Cascade = one run

    # -- building ------------------------------------------------------------------------
    def _supervisors(self, level: str) -> list[Supervisor]:
        if self.supervisors is not None:
            return list(self.supervisors.get(level, []))
        s = self.settings or load_settings()
        two = level == "2"
        out: list[Supervisor] = [
            ClaudeCli(
                command=s.gate.command,
                timeout_s=self.cfg.level2_timeout_s if two else self.cfg.level3_timeout_s,
                max_turns=self.cfg.level2_max_turns if two else self.cfg.level3_max_turns,
                extra_args=list(self.cfg.claude_extra_args),
            )
        ]
        if self.cfg.api_backup:
            from llm_gate.routing.cloud_budget import CloudBudget

            budget = CloudBudget.from_config()
            purpose = self.cfg.ledger_purpose
            if self.cfg.purpose:  # a caller's purpose without a cap has none to spend
                cap = budget.daily_caps.get(purpose, 0.0)
            else:
                cap = min(self.cfg.api_daily_usd, budget.daily_caps.get(purpose, math.inf))
            # Also held against calls of other cascades that are running now.
            budget.daily_caps[purpose] = cap
            out.append(
                ApiSupervisor(
                    budget=budget,
                    purpose=purpose,
                    daily_cap_usd=cap,
                    model=self.cfg.api_level2_model if two else self.cfg.api_level3_model,
                    max_tokens=self.cfg.api_max_tokens,
                    run=self.spend,
                )
            )
        return out

    # -- running -------------------------------------------------------------------------
    def run(self, task: str) -> CascadeResult:
        started = self.clock()
        project = find_root(self.project)
        if self.branch and is_repo(project):  # else Worktree.create says so
            branches.check_branch(project, self.branch, False)
        s = self.settings or load_settings()
        trace = Trace(directory=self.trace_dir, say=self.say)
        wt = self._worktree(project, s, trace.id)
        try:
            if self.on_start is not None:
                self.on_start(trace.id, wt)
            return self._run(task, project, s, trace, wt, started)
        finally:
            if not self.keep_worktree and not wt.broken:  # else the work is only there
                wt.remove()

    def _worktree(self, project: Path, s: Settings, run_id: str) -> Worktree:
        wanted = links_wanted(self.worktree_link, s.worktree_link)
        link, unlinked = worktree_links(project, wanted)
        wt = Worktree.create(project, f"cascade-{run_id}", link)
        wt.unlinked = unlinked
        return wt

    def try_checks(self, checks: list[Check], deadline: float) -> list[CheckResult]:
        """``checks`` in an unchanged worktree of the kind that :meth:`run` works in, with its
        links and its rules. No model is asked."""
        project = find_root(self.project)
        s = self.settings or load_settings()
        wt = self._worktree(project, s, new_id())
        try:
            chars = self.cfg.checks_output_chars
            policy = self._policy(wt, s)
            return run_checks(checks, wt.path, policy, output_chars=chars, deadline=deadline)
        finally:
            wt.remove()

    def _policy(self, wt: Worktree, s: Settings) -> Policy:
        how: dict[str, Any] = {"links": wt.targets, "returns_diff": True}
        rules: Policy | None = getattr(self.worker, "rules", None)
        try:
            if rules is not None:
                policy = rules.for_run(wt.path, **how)
            else:
                policy = Policy.load(wt.path, s.permissions, user_permissions_file(), **how)
        except ValueError as exc:
            raise SetupError(f"permissions: {exc}") from exc
        for verdict, given in (("allow", self.worker.allow), ("deny", self.worker.deny)):
            for text in given:
                kind, pattern = parse_rule(text)
                (policy.grant if verdict == "allow" else policy.forbid)(kind, pattern)
        self.said = list(policy.unknown_keys)
        job = getattr(self.worker, "web", None)
        if isinstance(job, WebJob) and not policy.box_settled:
            whose = self.parent.project if self.parent else find_root(self.project)
            try:
                said = contained.attach(policy, s, whose, getattr(self.worker, "commands", ""), job)
            except ValueError as exc:
                raise SetupError(str(exc)) from exc
            self.said += [said] if said else []
        return policy

    def read_outside(self) -> bool:
        """Could a worker's command of this job read what is not the project's?"""
        return bool(getattr(getattr(self.worker, "web", None), "read_outside", False))

    def fetched(self) -> bool:
        """Did a worker's command of this job have the network?"""
        return bool(getattr(getattr(self.worker, "web", None), "fetched", False))

    def _run(
        self, task: str, project: Path, s: Settings, trace: Trace, wt: Worktree, started: float
    ) -> CascadeResult:
        cfg = self.cfg
        root = wt.path
        policy = self._policy(wt, s)
        parent = self.parent
        # A ladder looks itself at the files that it protects by rules of its own.
        guard = policy.for_run(root, links=wt.targets, returns_diff=True) if parent else policy
        protected = guard.protected_state()
        try:
            checks, checks_source = (
                (list(parent.checks), parent.checks_source) if parent else discover(root)
            )
        except ChecksError as exc:
            raise SetupError(str(exc)) from exc
        known = {(c.command, c.cwd) for c in checks}
        checks = checks + [c for c in self.extra_checks if (c.command, c.cwd) not in known]
        # The change of a ladder's task is reviewed by the ladder.
        own_rules = "" if parent else review_rules(project, root, wt.base_tree)
        privacy, privacy_why = parent.privacy if parent else classify_project(project, cfg)
        cloud = not self.local_only and cloud_allowed(privacy, cfg)
        tuned = parent.private_weights if parent else False

        def may_ask() -> bool:
            """May Claude see this work? Not what a model with private weights wrote, nor
            what a worker did that could read outside the project."""
            return cloud and not tuned and not self.read_outside()

        trace.write(
            {
                "type": "start",
                "id": trace.id,
                "task": task[:200],
                "project": str(parent.project if parent else project),
                **({"ladder": parent.ladder, "ladder_task": parent.task} if parent else {}),
                "privacy": privacy,
                "checks": [c.shown for c in checks],
                "checks_source": checks_source,
                "local_only": self.local_only,
            }
        )
        st = _State(task=task)
        st.notices += self.said
        if (made := self.generators) is not None:
            made.begin(wt, trace)
        deadline = time.monotonic() + cfg.max_time_s
        worker = self.worker
        if isinstance(worker, LocalWorker):
            worker = replace(
                worker,
                wait_until=deadline,
                slot=self.slot,
                links=wt.targets,
                project=parent.project if parent else project,
                privacy=privacy,
                rules=policy,
                # A run that may not write is a question.
                idle_steps=0
                if policy.check_write(root / "new-file").verdict == "deny"
                else cfg.worker_idle_steps,
                closing=CLOSING,
            )

        beside = {c.shown for c in checks if c.after}

        def own_part(results: list[CheckResult]) -> list[CheckResult]:
            """What the next round is about: the task's own checks, and those of others alone when
            these pass."""
            own = [r for r in results if r.command not in beside]
            return results if all_pass(own) else own

        def broke(results: list[CheckResult]) -> str:
            """The checks of others that are red beside the task's own ones."""
            if all_pass([r for r in results if r.command not in beside]):
                return ""
            was_red = {r.command for r in st.before if not r.ok}
            red = [
                r
                for r in results
                if r.command in beside and r.status == "fail"
                if r.command not in was_red
            ]
            return broken_words(red) if red else ""

        def checks_now(role: str = "checks") -> list[CheckResult]:
            t0 = time.monotonic()
            chars, later = cfg.checks_output_chars, [c for c in checks if c.after]
            now = checks if role == "baseline" else [c for c in checks if not c.after]
            res = run_checks(now, root, policy, output_chars=chars, deadline=deadline)
            said = [f"{r.name}:{r.status}" for r in res]
            if role != "baseline" and later:
                # Red for a whole round: what the work broke elsewhere may be the reason, or be
                # mended with it. The first round begins sooner without them.
                if all_pass(res) or st.own_red:
                    res += run_checks(later, root, policy, output_chars=chars, deadline=deadline)
                    said = [f"{r.name}:{r.status}" for r in res]
                else:
                    said.append(f"not run: {' '.join(c.name for c in later)}")
            verdict = "pass" if all_pass(res) else "fail"
            trace.hop(
                level="0",
                role=role,
                verdict=verdict if checks else "none",
                seconds=round(time.monotonic() - t0, 2),
                detail=", ".join(said),
            )
            return res

        def judge_round() -> list[CheckResult]:
            """The checks after a round. A red formatter is no matter for a model, nor is a
            copied header that says who wrote a new file. A generator that failed stands for
            them all: they would look at old files."""
            if made is not None and made.red:
                return [made.red]
            res = look_at_round()
            if made is not None:
                made.put_back()  # what a check wrote there
                if made.red:
                    return [made.red]
            if ruled := wt.kept_otherwise():
                said = (
                    f"Since your change .gitattributes says something else of {ruled}, so git "
                    "would keep other content than the file has, and the checks saw what nobody "
                    "else would get. Take that rule out of .gitattributes."
                )
                res = [*res, CheckResult("attributes", ".gitattributes", "fail", output=said)]
            return res

        def look_at_round() -> list[CheckResult]:
            if parent is None:
                for told in clean_new_files(root, wt.base_tree, wt.diff()[1]):
                    st.notices += [told] if told not in st.notices else []
            res = checks_now()
            if self.tidy is None or all_pass(res) or time.monotonic() >= deadline:
                return res
            t0 = time.monotonic()
            changed, said = self.tidy(wt, res, deadline)
            if not said:
                return res
            trace.hop(
                level="0",
                role="format",
                verdict="changed" if changed else "none",
                seconds=round(time.monotonic() - t0, 2),
                detail=said[:400],
            )
            if said not in st.notices:
                st.notices.append(said)
            return checks_now() if changed else res

        def generator_end(level: str) -> None:
            """The end of the chain where no round can mend it."""
            if made is None:
                return
            if made.late:
                why = {"kind": "time", "why": f"max_time_s {cfg.max_time_s:g} reached"}
                raise _End(level, "time limit", why)
            if made.stopped:
                why = {"kind": "generator", "why": made.said}
                raise _End(level, "the generated files cannot be made", why)

        def cut_reason(why_local: str) -> dict[str, str]:
            if self.local_only:
                return {"kind": "local_only", "why": why_local}
            if cloud:
                why = PRIVATE_WEIGHTS_CUT if tuned else contained.LOCAL_FROM_NOW
                return {"kind": "privacy", "why": why}
            return {
                "kind": "privacy",
                "why": f"project class {privacy!r} ({privacy_why}) stays on the local levels "
                "(cascade.privacy.local_only)",
            }

        def supervise(level: str, req: Request) -> Verdict:
            v, calls = consult(
                self._supervisors(level),
                req,
                level,
                cfg=cfg,
                trace=trace,
                notices=st.notices,
            )
            st.supervisor_calls += calls
            return v

        def unavailable_cut(v: Verdict) -> dict[str, str]:
            kind = "budget" if v.outcome == "budget" else "supervisor"
            return {"kind": kind, "why": f"{v.outcome}: {v.detail}"[:400]}

        local_levels = [("1", cfg.fast_model)]
        if cfg.deep_model and cfg.deep_model != cfg.fast_model:
            local_levels.append(("1b", cfg.deep_model))
        changes_idx = 1 if cfg.changes_to == "deep" and len(local_levels) > 1 else 0

        def review_or_end(level: str, triggers: list[str], results: list[CheckResult]) -> None:
            """Checks pass at ``level``: end here, or have level 3 review."""
            if not triggers or not cfg.review_enabled:
                raise _End(level, "checks pass")
            st.review_wanted = triggers
            if not may_ask():
                raise _End(
                    level,
                    "checks pass; review wanted but not allowed",
                    cut_reason("a local-only run (--local-only, or an MCP worker tool)"),
                )
            if st.supervisor_calls >= cfg.max_supervisor_calls:
                raise _End(
                    level,
                    "checks pass; review wanted",
                    {"kind": "rounds", "why": "max_supervisor_calls reached"},
                )
            diff, _ = wt.diff()
            v = supervise(
                "3",
                Request(
                    "review",
                    task,
                    root,
                    diff,
                    results,
                    list(st.trail),
                    triggers,
                    model=cfg.level3_model,
                    rules=own_rules,
                ),
            )
            st.ruled = bool(own_rules) and v.outcome in ("approve", "changes")
            if v.outcome == "approve":
                st.reviewed = True
                raise _End("3", "approved by the reviewer")
            if v.outcome == "changes":
                st.trail.append(f"level 3 review asked for: {'; '.join(v.changes)[:500]}")
                st.prompt = changes_prompt(v.changes, "The reviewer")
                st.level_idx, st.fails = changes_idx, 0
                return
            raise _End(level, "checks pass; review wanted", unavailable_cut(v))

        served: list[str] | None = None
        gate_away = ""
        results: list[CheckResult] = []
        end: _End

        def gate_gone(level: str, why: str) -> _End:
            """A gate that is away is no failure of the work or of a model: no
            level is given up for it and no supervisor is asked."""
            st.gate_lost = True
            if time.monotonic() >= deadline:
                why = f"max_time_s {cfg.max_time_s:g} reached while the gate was away: {why}"
                return _End(level, "time limit", {"kind": "time", "why": why[:400]})
            return _End(level, "the gate did not answer", {"kind": "gate", "why": why[:400]})

        try:
            # Which local models does the gate serve? A level whose model it does not
            # list is recorded as unavailable without a round (when the list can be read).
            try:
                served = served_models(
                    s,
                    models=[m for _, m in local_levels],
                    wait_s=min(s.gate.gate_wait_s, max(0.0, deadline - time.monotonic())),
                )
            except GateAway as exc:
                gate_away = str(exc)
            tuned = tuned or private_among(served, [m for _, m in local_levels])
            for lv, mdl in local_levels:
                if served is not None and mdl not in served:
                    st.dead.add(lv)
                    st.trail.append(f"level {lv}: the gate does not serve {mdl!r}")
                    trace.hop(
                        level=lv,
                        role="worker",
                        model=mdl,
                        verdict="unavailable",
                        detail=f"the gate does not serve {mdl!r} (it serves: "
                        f"{', '.join(served) or 'nothing'})",
                    )

            if self.start_level == "1b" and len(local_levels) > 1 and "1b" not in st.dead:
                st.level_idx = 1

            # level 0 before anything: what fails already
            if checks and cfg.checks_baseline and not gate_away:
                st.before = checks_now("baseline")
                if not all_pass(st.before) and not self.fix_baseline:
                    st.last_checks = st.before  # the state of the result
                    if time.monotonic() >= deadline:  # no word about the checks
                        why = {"kind": "time", "why": f"max_time_s {cfg.max_time_s:g} reached"}
                        raise _End("0", "time limit", why)
                    raise _End("0", BASELINE_FAILED, baseline_cut(st.before))

            # level 3 plan for a large task
            want_plan = (
                self.plan
                if self.plan is not None
                else (cfg.plan_enabled and len(task) >= cfg.plan_task_chars)
            )
            no_local = bool(gate_away) or len(st.dead) == len(local_levels)
            if (
                want_plan
                and may_ask()
                and not no_local
                and st.supervisor_calls < cfg.max_supervisor_calls
            ):
                v = supervise("3", Request("plan", task, root, model=cfg.level3_model))
                if v.outcome == "plan":
                    st.steps = v.steps
                    st.trail.append(f"level 3 plan: {len(v.steps)} steps")
            st.prompt = first_prompt(task, checks, st.steps)

            if gate_away:
                raise gate_gone(local_levels[st.level_idx][0], gate_away)
            while True:
                if st.rounds >= cfg.max_rounds:
                    raise _End(
                        local_levels[st.level_idx][0],
                        "round limit",
                        {"kind": "rounds", "why": f"max_rounds {cfg.max_rounds} reached"},
                    )
                if self.clock() - started > cfg.max_time_s:
                    raise _End(
                        local_levels[st.level_idx][0],
                        "time limit",
                        {"kind": "time", "why": f"max_time_s {cfg.max_time_s:g} reached"},
                    )
                alive = [i for i, (lv, _) in enumerate(local_levels) if lv not in st.dead]
                if not alive:
                    raise _End(
                        local_levels[st.level_idx][0],
                        "no local model answers",
                        {"kind": "local", "why": "; ".join(st.trail[-2:])[:400]},
                    )
                if st.level_idx not in alive:
                    later = [i for i in alive if i > st.level_idx]
                    st.level_idx = later[0] if later else alive[0]
                level, model = local_levels[st.level_idx]
                tree = wt.tree()
                if made is not None and made.note:
                    st.prompt, made.note = f"{made.note}\n\n{st.prompt}", ""
                anew = st.last_stop if st.last_stop in _START_ANEW else ""
                try:
                    with gpu_round(self.slot, deadline):
                        if self.clock() - started > cfg.max_time_s:  # it waited too long
                            why = {"kind": "time", "why": f"max_time_s {cfg.max_time_s:g} reached"}
                            raise _End(level, "time limit", why)
                        wr = worker.run(
                            root,
                            anew_prompt(first_prompt(task, checks, st.steps), anew, st.prompt)
                            if anew
                            else st.prompt,
                            model,
                            resume=None if anew else st.session,
                            max_steps=self.worker_steps(),
                            max_time=min(
                                cfg.worker_max_time_s, max(30.0, deadline - time.monotonic())
                            ),
                        )
                except SlotBusy as exc:  # not the model's fault: no supervisor is asked
                    why = {"kind": "slot", "why": str(exc)[:400]}
                    raise _End(level, "the GPU slot was not free", why) from exc
                st.rounds += 1
                st.add(wr)
                if made is not None:  # what follows from its work, before anybody looks at it
                    away = wr.unavailable or wr.gate_away or wr.stop_reason == "slot_lost"
                    reply = redact(without_values(wr.final, [s.token, *known_values()]))
                    made.after_round(deadline, answered=not away, final=reply)
                # Nothing done in this round, or all of the work taken back.
                now = wt.tree()
                idle = wr.stop_reason == "done" and now in (tree, wt.base_tree)
                # Cut with nothing changed at all: that is no word that nothing has to change.
                undone = wr.stop_reason in WORKER_CUT and now == wt.base_tree
                st.edited = st.edited or wr.edited or {tree, now} != {wt.base_tree}
                if not wr.unavailable and wr.stop_reason in (*WORKER_CUT, "done"):
                    st.undone = wr.stop_reason if undone else ""
                if wr.final:
                    st.final_from = {
                        "round": st.rounds,
                        "level": level,
                        "model": wr.model,
                        "changed": not idle,
                    }
                tuned = tuned or wr.private_weights
                trace.hop(
                    level=level,
                    role="worker",
                    model=wr.model,
                    tokens_in=wr.tokens_in,
                    tokens_out=wr.tokens_out,
                    verdict="unavailable" if wr.unavailable else wr.stop_reason,
                    seconds=wr.seconds,
                    detail=(
                        f"model {model!r} did not answer: {wr.error}"
                        if wr.unavailable
                        else wr.error or wr.final[:200]
                    )[:400],
                    **({"gate_wait_s": wr.gate_wait_s} if wr.gate_wait_s else {}),
                )
                if wr.gate_away:
                    raise gate_gone(level, wr.error)
                if wr.stop_reason == "slot_lost":  # the next round waits for the slot again
                    st.session = wr.session or st.session
                    st.trail.append(f"round {st.rounds}, level {level}: {wr.error}")
                    continue
                generator_end(level)
                nxt = [
                    i
                    for i, (lv, _) in enumerate(local_levels)
                    if i > st.level_idx and lv not in st.dead
                ]
                if wr.unavailable:
                    st.dead.add(level)
                    st.trail.append(f"level {level} ({model}) did not answer: {wr.error[:200]}")
                    if nxt:
                        st.level_idx, st.fails = nxt[0], 0
                        continue
                    if st.second_look and now == wt.base_tree:  # the first word stands
                        raise _End(local_levels[st.level_idx - 1][0], "checks pass")
                    if not st.session and len(st.dead) < len(local_levels):
                        continue  # started at 1b: level 1 has not been tried
                    if not st.session:  # no local model has worked on it at all
                        raise _End(
                            level,
                            "no local model answers",
                            {"kind": "local", "why": wr.error[:300]},
                        )
                    results = st.last_checks  # the state the earlier rounds left
                else:
                    st.session = wr.session or st.session
                    results = judge_round()
                    st.last_checks = results
                    st.own_red = not all_pass([r for r in results if r.command not in beside])
                    generator_end(level)  # a check may have done it, too
                    judged = bool(checks or results)  # a generator can fail without any check
                    st.red = st.red or (now != wt.base_tree and not all_pass(results))
                    passed = (
                        all_pass(results) and not undone if judged else wr.stop_reason == "done"
                    )
                    untrue = ""
                    if self.contradicts:
                        untrue = self.contradicts(wt, wr.final, results)
                    why_not = self.gives_up(wr.final) if self.gives_up else ""
                    if why_not and (not passed or now == wt.base_tree):
                        raise _End(level, why_not, {"kind": "not_open", "why": why_not})
                    in_the_way = self.blocked if wr.final and not all_pass(results) else None
                    if in_the_way and (why_not := in_the_way(wt, wr.final, results)):
                        raise _End(level, why_not, {"kind": "blocked_by_test", "why": why_not})
                    left = made.left(wr.final) if made is not None else ""
                    if (
                        left
                        and made is not None
                        and made.ran
                        and not made.extended
                        and st.rounds < cfg.max_rounds
                        and self.clock() - started <= cfg.max_time_s
                    ):
                        made.extended = True  # no failure, whatever the checks say
                        st.trail.append(
                            f"round {st.rounds}, level {level} ({wr.model}): one more round for "
                            f"what needs the generated files: {left}"
                        )
                        st.prompt = generated_prompt(left, results)
                        continue
                    if left and passed:
                        st.notices.append(
                            "the worker said that something is left to do with the generated "
                            f"files, and it got no more round for it: {redact(left)}"
                        )
                    if (
                        passed
                        and self.objects
                        and st.rounds < cfg.max_rounds
                        and self.clock() - started <= cfg.max_time_s
                        and (wrong := self.objects(wt))
                        and wrong not in st.objected
                    ):
                        st.objected.add(wrong)
                        st.trail.append(
                            f"round {st.rounds}, level {level} ({wr.model}): the checks pass, but "
                            f"the change is not taken so: {wrong[:300]}"
                        )
                        st.prompt = objected_prompt(wrong)
                        continue
                    if passed:
                        diff, files = wt.diff()
                        if (
                            self.climb_no_change
                            and nxt
                            and not st.second_look
                            and not diff.strip()
                            and st.rounds < cfg.max_rounds
                            and self.clock() - started <= cfg.max_time_s
                        ):
                            st.second_look = True
                            st.trail.append(
                                f"round {st.rounds}, level {level} ({wr.model}): it changed "
                                "nothing and the checks pass; the next level looks once"
                            )
                            st.prompt = second_look_prompt(task)
                            st.level_idx, st.fails = nxt[0], 0
                            continue
                        review_or_end(
                            level, review_triggers(diff, files, cfg, rng=self.rng), results
                        )
                        continue
                    if st.second_look and undone and all_pass(results):
                        # Cut without a change, too: the word of the level before stands.
                        st.undone, st.word_stands = "", True
                        raise _End(level, "checks pass")
                    st.fails += 1
                    told = made is not None and made.asked
                    failing = ", ".join(r.name for r in results if not r.ok)
                    failing = failing or ("none" if judged else wr.stop_reason)
                    st.trail.append(
                        f"round {st.rounds}, level {level} ({wr.model}): {wr.stop_reason}; "
                        f"failing: {failing}"
                        + ("; it changed nothing" if idle else "")
                        + (f"; {undone_words(wr)}" if undone else "")
                    )
                    stalled = wr.stop_reason == "no_progress"
                    st.prompt = (
                        undone_prompt(task, wr, own_part(results))
                        if undone and (stalled or all_pass(results))
                        else fix_prompt(own_part(results), told=told)
                        if judged
                        else "You did not finish the task. Continue it and finish with a summary."
                    )
                    if untrue and untrue not in st.contradicted:
                        st.contradicted.add(untrue)
                        st.prompt = f"{untrue}\n\n{st.prompt}"
                    if said := broke(results):
                        st.prompt = f"{said}\n\n{st.prompt}"
                    if told:  # one round for the level that did it, and no other one
                        continue
                    # One that only read does so again: the next level gets what it found.
                    # Where there is none, the note is worth another try here.
                    helper = may_ask() and st.supervisor_calls < cfg.max_supervisor_calls
                    climb = (idle and self.climb_unchanged) or (stalled and (nxt or helper))
                    if st.fails < cfg.escalate_after and not climb:
                        continue
                    if nxt:
                        st.level_idx, st.fails = nxt[0], 0
                        continue
                # level 2
                if wr.gate_wait_s and time.monotonic() > deadline:
                    # The checks had no time left because of the gate, not of the work.
                    why = {"kind": "time", "why": f"max_time_s {cfg.max_time_s:g} reached"}
                    raise _End(level, "time limit", why)
                if not may_ask():
                    raise _End(
                        level,
                        LOCAL_FAILED,
                        cut_reason("a local-only run (--local-only, or an MCP worker tool)"),
                    )
                if st.supervisor_calls >= cfg.max_supervisor_calls:
                    raise _End(
                        level,
                        LOCAL_FAILED,
                        {"kind": "rounds", "why": "max_supervisor_calls reached"},
                    )
                diff = made.shown() if made is not None else wt.diff()[0]
                v = supervise(
                    "2",
                    Request(
                        "fix",
                        task,
                        root,
                        diff,
                        results,
                        list(st.trail),
                        allow_edits=cfg.level2_edit,
                        check_commands=[c.shown for c in checks],
                        model=cfg.level2_model,
                        undone=bool(st.undone) and all_pass(results),
                        linked=bool(wt.linked),
                    ),
                )
                if not v.available:
                    raise _End(level, LOCAL_FAILED, unavailable_cut(v))
                if made is not None and cfg.level2_edit:
                    made.after_round(deadline)
                    generator_end("2")
                after = judge_round() if cfg.level2_edit else results
                st.last_checks = after
                generator_end("2")
                if v.outcome == "approve" and (all_pass(after) if checks or after else True):
                    st.trail.append(f"level 2 fixed it: {v.summary[:300]}")
                    st.fixed_by_supervisor = True
                    st.undone = ""  # when nothing is changed now, that is the supervisor's word
                    diff, files = wt.diff()
                    trig = review_triggers(diff, files, cfg, rng=self.rng)
                    if not trig:
                        raise _End("2", "fixed by the supervisor; checks pass")
                    review_or_end("2", trig, after)
                    continue
                told = made is not None and made.asked
                if v.outcome == "changes":
                    st.trail.append(f"level 2 asked for: {'; '.join(v.changes)[:500]}")
                    st.prompt = changes_prompt(v.changes, "A senior engineer")
                    if told:
                        st.prompt = f"{fix_prompt(after, told=True)}\n\n{st.prompt}"
                else:
                    st.trail.append("level 2's own fix did not make the checks pass")
                    st.prompt = fix_prompt(
                        after, "A senior engineer tried a fix; the checks still fail.", told=told
                    )
                st.level_idx, st.fails = changes_idx, 0
        except _End as e:
            end = e
        except KeyboardInterrupt as exc:
            if not self.result_on_interrupt:
                raise
            why = {"kind": "interrupted", "why": str(exc) or "stopped by a signal"}
            end = _End(local_levels[st.level_idx][0], "interrupted", why)
        except WorkspaceError as exc:
            end = _End(local_levels[st.level_idx][0], WORK_LOST, workspace_cut(exc))
        diff, files = "", []
        try:
            diff, files = wt.diff()
        except WorkspaceError as exc:
            end = _End(end.level, WORK_LOST, workspace_cut(exc))
        # The tasks of a ladder run side by side; it looks once, at its own end.
        moved = "" if parent else wt.moved()
        final_checks = st.last_checks or results
        error = ""
        stopped = ("slot", "interrupted", "workspace", "generator", BASELINE_FAILED)
        if end.cut is not None and (st.gate_lost or end.cut["kind"] in stopped):
            ok, error = False, f"{end.reason}: {end.cut['why']}"
            if end.cut["kind"] == BASELINE_FAILED and (
                hint := unlinked_hint(project, self.worktree_link, s.worktree_link)
            ):
                st.notices.append(hint)
                error = f"{error}; {hint}"
        elif not st.worked and not st.fixed_by_supervisor:
            # nothing ran: never a success, whatever the (unchanged) checks say
            ok = False
            asked = ", ".join(
                f"{lv}: {m!r} (cascade.models.{'fast' if lv == '1' else 'deep'})"
                for lv, m in local_levels
            )
            error = (
                f"no local level could run: {asked}"
                + (
                    f"; the gate serves: {', '.join(served) or 'nothing'}"
                    if served is not None
                    else ""
                )
                + ". Set cascade.models.fast / cascade.models.deep in agent.yaml to served "
                "names (or -m NAME / --deep-model NAME for one run)."
            )
        else:
            done = st.last_stop == "done" or st.word_stands
            ok = bool(final_checks) and all_pass(final_checks) if checks or final_checks else done
        if end.cut is not None and end.cut["kind"] == "interrupted":
            status = "interrupted"
        elif not ok:
            status = "failed"
            if not error:
                broke_it = made.said if made is not None and made.red else ""
                error = f"{end.reason}: {broke_it}" if broke_it else end.reason
        elif not diff.strip():
            status = "no_change"
            error = "the checks pass but nothing was changed"
            if st.undone:
                error = f"{WORKER_CUT[st.undone]} without a change{st.said_by_server()}"
        elif st.review_wanted and not st.reviewed and end.cut is not None:
            status = "unreviewed"
        else:
            status = "ok"
        project_moved: dict[str, str] = {}
        if moved:
            project_moved = {"why": moved, "status": status}
            status = status if status == "interrupted" else "failed"
            error = "; ".join(x for x in (error, moved) if x)
        rules_changed: dict[str, str] = {}
        if why_rules := guard.changed_rules(protected, lets=policy):
            rules_changed = {"why": why_rules, "status": status}
            status = status if status == "interrupted" else "failed"
            error = "; ".join(x for x in (error, why_rules) if x)
        code = CASCADE_EXIT[status]
        reason = end.reason
        if reason == LOCAL_FAILED and not (checks or final_checks):  # nothing to make pass
            reason = f"the worker did not finish in {st.rounds} round(s): " + RAN_OUT.get(
                st.last_stop, f"it stopped with {st.last_stop}{st.said_by_server()}"
            )
            error = reason if error == end.reason else error
        stop_reason = end.reason
        if reason == LOCAL_FAILED and status == "no_change":  # the checks do pass
            reason = stop_reason = error
        why_no_change = ""
        if st.worked and not diff.strip() and status != "interrupted":
            why_no_change = "ran_out" if st.undone else "said_done"
        no_change_class = st.no_change_class(all_pass(final_checks)) if why_no_change else ""
        branch = None
        if self.branch:
            good = ("ok", "unreviewed")
            branch = branches.report(self.branch, ["t1"], "pass" if checks else "none")
            if status in good or (not rules_changed and project_moved.get("status") in good):
                start = git(root, "rev-parse", "HEAD").stdout.strip()
                body = f"Status: {status}\nLevel: {end.level}\nCascade: {trace.id}"
                title = redact(task.strip().splitlines()[0])[:120]
                step = branches.Step("t1", wt.tree(), title, body)
                held = branches.MOVED if project_moved else ""
                branches.write(
                    wt, start, [step], branch, kind="cascade", run_id=trace.id, withheld=held
                )
                if branch["error"] and not held:
                    st.notices.append(f"no branch {self.branch!r}: {branch['error']}")
            else:
                branch["error"] = f"not written: the cascade ended {status}"
        chain_end = {"level": end.level, "reason": reason, "cut": end.cut}
        hops = [r for r in _read_trace(trace) if r.get("type") == "hop"]
        rec_end = trace.write(
            {
                "type": "end",
                "status": status,
                "chain_end": chain_end,
                "worker_end": st.last_stop,
                "no_change_reason": why_no_change,
                "no_change_class": no_change_class,
                "rounds": st.rounds,
                "supervisor_calls": st.supervisor_calls,
                "usd": round(sum(float(h.get("usd") or 0) for h in hops), 6),
                "wall_s": round(self.clock() - started, 2),
            }
        )
        by_level: dict[str, dict[str, Any]] = {}
        for h in hops:
            row = by_level.setdefault(
                str(h.get("level")),
                {"hops": 0, "tokens_in": 0, "tokens_out": 0, "usd": 0.0, "usd_notional": 0.0},
            )
            row["hops"] += 1
            row["tokens_in"] += int(h.get("tokens_in") or 0)
            row["tokens_out"] += int(h.get("tokens_out") or 0)
            row["usd"] = round(row["usd"] + float(h.get("usd") or 0), 6)
            row["usd_notional"] = round(row["usd_notional"] + float(h.get("usd_notional") or 0), 6)
        data = {
            "version": RESULT_SCHEMA_VERSION,
            "kind": "cascade",
            "cascade": trace.id,
            "session": st.session,
            "status": status,
            "stop_reason": stop_reason,
            "exit_code": code,
            "error": error,
            "final": redact(without_values(st.final, [s.token, *known_values()])),
            "final_from": st.final_from,
            "wrong_tests": [
                redact(without_values(x, [s.token, *known_values()])) for x in st.wrong_tests
            ],
            "model": st.model,
            "project": str(project),
            "worktree": {"path": str(root), "kept": self.keep_worktree or bool(wt.broken)},
            "files_changed": files,
            "diff": diff,
            "commands": st.commands,
            "refused": st.refused,
            "refused_by_rule": refused_by_rule(st.refused),
            "todos": [],
            "steps": st.steps_total,
            "tokens": {
                "prompt": st.tokens_in,
                "completion": st.tokens_out,
                "total": st.tokens_in + st.tokens_out,
            },
            "tool_calls": st.tool_calls,
            "tool_errors": st.tool_errors,
            "wall_s": rec_end["wall_s"],
            # the cascade's own fields
            "levels": hops,
            "by_level": by_level,
            "chain_end": chain_end,
            "worker_end": st.last_stop,  # how the last local round ended
            "no_change_reason": why_no_change,  # "" | said_done | ran_out
            "no_change_class": no_change_class,  # "" | a key of NO_CHANGE_CLASS
            "levels_tried": levels_tried(hops),
            "privacy": {
                "class": privacy,
                "source": privacy_why,
                "cloud_allowed": may_ask(),
                "private_weights": tuned,
                "read_outside": self.read_outside(),
            },
            "fetched": self.fetched(),  # the change may hold files that a command fetched
            "checks": [r.as_dict() for r in final_checks],
            "baseline": baseline_report(st.before),
            "checks_before": [r.as_dict() for r in st.before],
            "checks_source": checks_source,
            # why files that the rules protect fail the run, and its status without that
            "rules_changed": rules_changed,
            # the same for the project's branches, index and git settings
            "project_moved": project_moved,
            "branch": branch,
            "plan": st.steps,
            "review": {
                "wanted": st.review_wanted,
                "done": st.reviewed,
                **({"rules": True} if st.ruled else {}),
            },
            "rounds": st.rounds,
            "supervisor_calls": st.supervisor_calls,
            "cost": {
                "usd": rec_end["usd"],
                "usd_notional": round(sum(float(h.get("usd_notional") or 0) for h in hops), 6),
            },
            "cost_by_route": routes(hops),
            "purpose": cfg.ledger_purpose,
            "notices": [
                *st.notices,
                *([contained.LOCAL_FROM_NOW] if cloud and self.read_outside() else []),
                *([contained.FETCHED] if self.fetched() else []),
                *([] if parent else [*wt.unlinked, *wt.notices]),
            ],
            "trail": st.trail,
        }
        return CascadeResult(data)

    def worker_steps(self) -> int:
        return self.cfg.worker_max_steps


def levels_tried(hops: Iterable[Mapping[str, Any]]) -> list[str]:
    """The levels that worked on it, in order: a local model that answered, or a supervisor
    that was asked to fix it and did answer."""
    away = ("unavailable", "gate_unreachable")
    return list(
        dict.fromkeys(
            str(h["level"])
            for h in hops
            if (h.get("role") == "worker" and h.get("verdict") not in away)
            or (h.get("role") == "fix" and h.get("verdict") in ("approve", "changes"))
        )
    )


def undone_words(wr: WorkerRun) -> str:
    """For the trail, which a supervisor may read: no words of the worker's own."""
    read = f" (it had read: {', '.join(wr.looked)})" if wr.looked else ""
    return f"{WORKER_CUT[wr.stop_reason]} without a change{read}"


def slot_for(
    settings: Settings,
    owner: str,
    *,
    name: str | None = None,
    wait_s: float | None = None,
    purpose: str = "",
) -> Held | None:
    """The GPU slot a run from the command line works under: ``name`` and
    ``wait_s``, else ``cascade.slot`` and ``cascade.slot_wait_s``."""
    c = settings.raw.get("cascade") or {}
    name = str(c.get("slot") or "") if name is None else name
    wait = (
        amount(c.get("slot_wait_s", 600), "cascade.slot_wait_s")
        if wait_s is None
        else amount(wait_s, "--slot-wait")
    )
    if not name:
        return None
    return Held(name, owner, purpose=purpose, wait_s=wait)


def gpu_round(slot: Held | None, deadline: float) -> AbstractContextManager[None]:
    """One stretch of local model work, under ``slot`` when there is one."""
    return nullcontext() if slot is None else slot.round(deadline - time.monotonic())


#: Why Claude is not asked about work that a model with private weights did.
PRIVATE_WEIGHTS_CUT = (
    "a local model of this run was tuned on private material (private_weights), so its work "
    "stays on the local levels"
)


class Served(list[str]):
    """The names the gate lists; ``private``: those with ``private_weights``."""

    private: Collection[str] = ()


def private_among(served: list[str] | None, models: Iterable[str]) -> bool:
    """Is one of ``models`` known to have private weights? (An answer says it too,
    for a list that could not be read.)"""
    private = served.private if isinstance(served, Served) else ()
    return any(m in private for m in models)


def served_models(
    s: Settings,
    timeout: float = 10.0,
    *,
    models: Collection[str] = (),
    wait_s: float | None = None,
) -> list[str] | None:
    """The model names the gate lists (``GET /v1/models``), or None when the
    list cannot be read (then every level is simply tried).

    A gate that is away is waited for (``gate_wait_s``, or ``wait_s``) at every
    address; when it stays away: :class:`GateAway`. While an address is away,
    another that answers counts only if it serves one of ``models``: a restart
    must not look like a model that is not served."""
    wait = s.gate.gate_wait_s if wait_s is None else wait_s
    urls = list(dict.fromkeys([s.url, *s.urls])) if wait > 0 else [s.url]
    found = find_waiting(urls, s.token, timeout, models, wait_s=wait)
    hit = found.best or found.other
    if hit is None or hit.names is None:
        return None
    names = Served(hit.names)
    names.private = hit.private
    return names


def _read_trace(trace: Trace) -> list[dict[str, Any]]:
    from llm_gate.agent.trace import read

    return read(trace.path)


@dataclass
class _State:
    task: str
    prompt: str = ""
    session: str | None = None
    level_idx: int = 0
    fails: int = 0
    rounds: int = 0
    supervisor_calls: int = 0
    trail: list[str] = field(default_factory=list)
    steps: list[str] = field(default_factory=list)
    notices: list[str] = field(default_factory=list)
    dead: set[str] = field(default_factory=set)
    before: list[CheckResult] = field(default_factory=list)
    last_checks: list[CheckResult] = field(default_factory=list)
    review_wanted: list[str] = field(default_factory=list)
    reviewed: bool = False
    ruled: bool = False  # a reviewer who had the rules of the project answered
    workers: int = 0
    worked: int = 0  # worker runs whose model answered
    fixed_by_supervisor: bool = False
    gate_lost: bool = False  # the run ended because the gate stayed away
    last_stop: str = ""
    last_error: str = ""
    undone: str = ""  # the stop reason of a last worker that was cut with nothing changed
    edited: bool = False  # in some round a file was changed, also when it was changed back
    contradicted: set[str] = field(default_factory=set)  # what Cascade.contradicts said
    objected: set[str] = field(default_factory=set)  # what Cascade.objects said
    own_red: bool = False  # after the last round a check was red that is not of another task
    red: bool = False  # the checks failed on a change of some round
    second_look: bool = False  # the next level looks, or looked (Cascade.climb_no_change)
    word_stands: bool = False  # it was cut without a change: the level before had said "done"
    final: str = ""
    final_from: dict[str, Any] | None = None  # the round that ``final`` is from
    wrong_tests: list[str] = field(default_factory=list)  # that any round's last reply names
    model: str = ""
    tokens_in: int = 0
    tokens_out: int = 0
    steps_total: int = 0
    commands: list[dict[str, Any]] = field(default_factory=list)
    refused: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: dict[str, int] = field(default_factory=dict)
    tool_errors: dict[str, int] = field(default_factory=dict)

    def no_change_class(self, green: bool) -> str:
        """Which of :data:`NO_CHANGE_CLASS`, for a run that left nothing. ``green``: the checks
        pass now, so what made them fail before was the change."""
        if self.fixed_by_supervisor:  # it approved without an edit
            return "other"
        if self.undone or self.last_stop in WORKER_CUT:
            return "out_of_steps"
        if self.last_stop != "done":
            return "other"
        if self.red and green:
            return "tests_red"
        return "reverted" if self.edited else "no_edit"

    def said_by_server(self) -> str:
        """What the model server answered, for the person who has to mend it."""
        said = redact(self.last_error).strip()[:300] if self.last_stop == "upstream_error" else ""
        return f": {said}" if said else ""

    def add(self, wr: WorkerRun) -> None:
        self.workers += 1
        if wr.unavailable or (wr.gate_away and wr.steps <= 1):
            return
        self.worked += 1
        self.last_stop, self.last_error = wr.stop_reason, wr.error
        if wr.final:
            self.final = wr.final
            self.wrong_tests += [x for x in wrong_tests(wr.final) if x not in self.wrong_tests]
        self.model = wr.model
        self.tokens_in += wr.tokens_in
        self.tokens_out += wr.tokens_out
        self.steps_total += wr.steps
        self.commands += wr.commands
        self.refused += wr.refused
        for k, v in wr.tool_calls.items():
            self.tool_calls[k] = self.tool_calls.get(k, 0) + v
        for k, v in wr.tool_errors.items():
            self.tool_errors[k] = self.tool_errors.get(k, 0) + v


def apply_diff(project: Path, diff: str, *, reverse: bool = False) -> str:
    """``git apply`` the cascade's diff to the project's working tree (or take
    it back out); returns an error message, or ``""``."""
    whole = diff.patch if isinstance(diff, Diff) else diff
    if not whole.strip():
        return ""
    if all(line.startswith(MASKED) for line in whole.splitlines()):
        # Its text, without the patch: git would call it no patch at all.
        return "the diff only names secret-looking files; their content is left out of it"

    def now(name: str) -> str:
        p = project / name
        inside = p.resolve().is_relative_to(project.resolve())
        return p.read_text("utf-8", "replace") if inside and p.is_file() else ""

    if not reverse and (name := stub_added(whole, now)):
        return (
            f"{name} would get a placeholder of the agent's own (of its compacted conversation or "
            "of a shortened output), or the mark of a redaction, instead of the text; nothing was "
            "applied"
        )
    args = ["apply", "--whitespace=nowarn", *(["-R"] if reverse else []), "-"]
    r = run_git(project, args, stdin=whole.encode("utf-8"))
    err = r.stderr.decode("utf-8", "replace").strip()
    return "" if r.returncode == 0 else (err or f"git apply: exit {r.returncode}")


def config_from(settings: Settings) -> CascadeConfig:
    return CascadeConfig.from_config(settings.raw.get("cascade"))


__all__ = [
    "CASCADE_EXIT",
    "DEFAULT_RISK",
    "NO_CHANGE_CLASS",
    "PRIVATE_WEIGHTS_CUT",
    "WORKER_CUT",
    "Cascade",
    "CascadeConfig",
    "CascadeResult",
    "LocalWorker",
    "Parent",
    "WorkerRun",
    "apply_diff",
    "changes_prompt",
    "classify_project",
    "cloud_allowed",
    "config_from",
    "configured_class",
    "consult",
    "file_class",
    "first_prompt",
    "fix_prompt",
    "gpu_round",
    "levels_tried",
    "private_among",
    "review_triggers",
    "slot_for",
]

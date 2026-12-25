# SPDX-License-Identifier: AGPL-3.0-or-later
"""The gateway's MCP worker tools: the cascade's local levels for another agent.

``local_generate`` (a spec and target files → a diff), ``local_fix`` (a
failing check → a diff) and ``local_prepare`` (a question → the relevant
files, symbols and passages) let an agent behind the gateway — Claude Code,
an IDE's agent — hand mechanical work to the local models. Each runs **only
the local levels** (checks, the fast and the deep local model; never Claude)
in a throw-away git worktree of a repository the caller names, with step and
time limits, and returns the diff and the checks' output. Nothing is applied:
the caller reviews the diff and applies it (``git apply``) itself.

They are advertised only when ``cascade.mcp.roots`` in ``agent.yaml`` lists
at least one folder; the repository must lie inside one of them. A repository
whose privacy class stays local (``cascade.privacy.local_only``) is refused:
what these tools return goes into the calling agent's context, which may be a
cloud model. One job runs at a time.
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from llm_gate.agent.cascade import (
    Cascade,
    CascadeConfig,
    LocalWorker,
    classify_project,
    cloud_allowed,
)
from llm_gate.agent.checks import Check
from llm_gate.agent.settings import agent_config
from llm_gate.agent.webtools import WebJob
from llm_gate.config import load

TEXT_MAX = 20000
FILES_MAX = 50
_JOB = threading.Lock()


class LocalToolError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


_REPO = {
    "type": "string",
    "description": "Absolute path of a git repository on the gate's machine, inside an "
    "allowed root (cascade.mcp.roots).",
}
_FILES = {
    "type": "array",
    "items": {"type": "string"},
    "maxItems": FILES_MAX,
    "description": "Paths relative to the repository that the work concerns.",
}
_LIMITS = {
    "max_steps": {"type": "integer", "minimum": 1, "description": "Model turns per round."},
    "max_time_s": {"type": "number", "minimum": 30, "description": "Wall time for the job."},
}

MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "local_generate",
        "title": "Have the local models write a change (returns a diff)",
        "description": (
            "Give the owner's local coding models a precise spec; they implement it in a "
            "throw-away git worktree of the repository and the project's checks (tests, "
            "linters) are run. Returns the diff, the files changed and each check's result "
            "and output. Nothing is applied: review the diff, then `git apply` it yourself. "
            "Best for well-specified, mechanical work. Local models only; never Claude."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "repo": _REPO,
                "spec": {"type": "string", "description": "What to build or change, precisely."},
                "files": _FILES,
                **_LIMITS,
            },
            "required": ["repo", "spec"],
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "openWorldHint": False},
    },
    {
        "name": "local_fix",
        "title": "Have the local models fix a failing check (returns a diff)",
        "description": (
            "Give the local models a failing check (its command and output); they look for "
            "the cause and fix it in a throw-away worktree, then the checks run again. "
            "Returns the diff and the checks' results. Nothing is applied."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "repo": _REPO,
                "failure": {"type": "string", "description": "The failing output."},
                "check": {
                    "type": "string",
                    "description": "The command that fails (run again after the fix; it "
                    "must be allowed by the permission rules).",
                },
                "files": _FILES,
                **_LIMITS,
            },
            "required": ["repo", "failure"],
        },
        "annotations": {"readOnlyHint": False, "destructiveHint": False, "openWorldHint": False},
    },
    {
        "name": "local_prepare",
        "title": "Have the local models find what a question touches",
        "description": (
            "A local model reads the repository (read-only) and returns the files and "
            "symbols relevant to the question, with a short note on each, plus matching "
            "passages from the knowledge base. Use it to gather context cheaply before "
            "you work."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "repo": _REPO,
                "question": {"type": "string"},
                "max_files": {"type": "integer", "minimum": 1, "maximum": 30, "default": 10},
                **_LIMITS,
            },
            "required": ["repo", "question"],
        },
        "annotations": {"readOnlyHint": True, "openWorldHint": False},
    },
]
MCP_TOOL_NAMES = frozenset(t["name"] for t in MCP_TOOLS)


def config() -> CascadeConfig:
    return CascadeConfig.from_config(agent_config().get("cascade"))


def advertised_tools(cfg: CascadeConfig | None = None) -> list[dict[str, Any]]:
    """The worker tools, listed only when ``cascade.mcp.roots`` names a folder."""
    c = cfg or config()
    return MCP_TOOLS if c.mcp_roots else []


# -- validation ------------------------------------------------------------------------------


def _text(args: dict[str, Any], key: str) -> str:
    v = args.get(key)
    if not isinstance(v, str) or not v.strip():
        raise LocalToolError(400, f"{key} must be a non-empty string")
    if len(v) > TEXT_MAX:
        raise LocalToolError(400, f"{key} is longer than {TEXT_MAX} characters")
    return v.strip()


def _files(args: dict[str, Any]) -> list[str]:
    files = args.get("files") or []
    if not isinstance(files, list) or not all(isinstance(f, str) for f in files):
        raise LocalToolError(400, "files must be a list of paths")
    if len(files) > FILES_MAX:
        raise LocalToolError(400, f"at most {FILES_MAX} files")
    for f in files:
        if f.startswith("/") or ".." in Path(f).parts:
            raise LocalToolError(400, f"files are paths inside the repository: {f!r}")
    return [str(f) for f in files]


def repo_path(args: dict[str, Any], cfg: CascadeConfig) -> Path:
    """The repository, resolved, inside an allowed root and allowed to leave
    this machine's local levels' results to the caller."""
    raw = args.get("repo")
    if not isinstance(raw, str) or not raw.strip():
        raise LocalToolError(400, "repo must be the absolute path of a git repository")
    if not os.path.isabs(os.path.expanduser(raw)):
        raise LocalToolError(400, "repo must be an absolute path")
    repo = Path(os.path.realpath(os.path.expanduser(raw)))
    roots = [Path(os.path.realpath(os.path.expanduser(r))) for r in cfg.mcp_roots]
    if not any(repo == r or repo.is_relative_to(r) for r in roots):
        raise LocalToolError(403, "repo is outside the allowed roots (cascade.mcp.roots)")
    if not (repo / ".git").exists():
        raise LocalToolError(400, "repo is not the top folder of a git repository")
    cls, why = classify_project(repo, cfg)
    if not cloud_allowed(cls, cfg):
        raise LocalToolError(403, f"repo is {cls} ({why}); its contents stay with the local models")
    return repo


def _limits(args: dict[str, Any], cfg: CascadeConfig) -> tuple[int, float]:
    steps = args.get("max_steps", cfg.mcp_max_steps)
    secs = args.get("max_time_s", cfg.mcp_max_time_s)
    if not isinstance(steps, int) or steps < 1:
        raise LocalToolError(400, "max_steps must be a positive integer")
    if not isinstance(secs, (int, float)) or not 30 <= secs < math.inf:
        raise LocalToolError(400, "max_time_s must be at least 30")
    return min(steps, cfg.mcp_max_steps), min(float(secs), cfg.mcp_max_time_s)


# -- the tools -------------------------------------------------------------------------------

#: These tools answer a cloud agent.
PRIVATE_WEIGHTS = (
    "the local model was tuned on private material (private_weights); its work stays "
    "with the local models"
)


def _tuned(cfg: CascadeConfig) -> bool:
    """Is a model of the cascade marked in this gate's own configuration?"""
    models = (load("llm").get("gateway") or {}).get("code_models") or {}
    specs = [models.get(m) for m in (cfg.fast_model, cfg.deep_model)]
    return any(
        isinstance(s, Mapping) and s.get("private_weights") not in (None, False) for s in specs
    )


CascadeFactory = Callable[..., Cascade]
WorkerFactory = Callable[..., LocalWorker]


def _run_local(
    repo: Path,
    task: str,
    cfg: CascadeConfig,
    steps: int,
    secs: float,
    *,
    extra: list[Check],
    cascade_factory: CascadeFactory,
) -> dict[str, Any]:
    cfg.worker_max_steps = steps
    cfg.worker_max_time_s = secs
    cfg.max_time_s = secs
    cfg.plan_enabled = False
    c = cascade_factory(repo, cfg, extra_checks=extra)
    r = c.run(task).data
    if r["privacy"].get("private_weights"):
        raise LocalToolError(403, PRIVATE_WEIGHTS)
    return {
        "status": r["status"],
        "error": r["error"],
        "applied": False,
        "note": "Not applied. Review the diff, then `git apply` it in the repository.",
        "diff": r["diff"],
        "files_changed": r["files_changed"],
        "checks": [
            {k: ch[k] for k in ("name", "command", "status", "exit_code", "output")}
            for ch in r["checks"]
        ],
        "checks_source": r["checks_source"],
        "chain_end": r["chain_end"],
        "worker_end": r["worker_end"],
        "no_change_reason": r["no_change_reason"],
        "review_wanted": r["review"]["wanted"],
        "levels": [
            {k: h.get(k) for k in ("level", "role", "model", "verdict", "tokens_in", "tokens_out")}
            for h in r["levels"]
        ],
        "rounds": r["rounds"],
        "final": r["final"],
        "refused": r["refused"],
        "refused_by_rule": r["refused_by_rule"],
        "tokens": r["tokens"],
        "wall_s": r["wall_s"],
    }


def _default_cascade(repo: Path, cfg: CascadeConfig, **kw: Any) -> Cascade:
    worker = LocalWorker(knowledge_private=False, web=WebJob(mcp=True))
    # The caller asked for exactly this work: a failing test is often the task.
    return Cascade(repo, cfg, worker=worker, local_only=True, fix_baseline=True, **kw)


def _prepare(
    repo: Path,
    question: str,
    max_files: int,
    steps: int,
    secs: float,
    cfg: CascadeConfig,
    *,
    knowledge: Any,
    worker_factory: WorkerFactory,
) -> dict[str, Any]:
    worker = worker_factory(
        deny=("write:**", "bash:*"), knowledge_private=False, web=WebJob(mcp=True)
    )
    prompt = (
        f"Question about this repository: {question}\n\n"
        "Do not change anything. Use read, glob and grep (and search_knowledge) to find "
        f"the files and symbols that matter for it (at most {max_files} files). Then answer "
        'with ONE JSON object and nothing else: {"files": [{"path": "…", "why": "…"}], '
        '"symbols": [{"name": "…", "path": "…", "line": 1}], "notes": "…"}'
    )
    started = time.monotonic()
    wr = worker.run(repo, prompt, cfg.fast_model, resume=None, max_steps=steps, max_time=secs)
    if wr.private_weights:
        raise LocalToolError(403, PRIVATE_WEIGHTS)
    if wr.gate_away:
        raise LocalToolError(503, wr.error[:300])
    if wr.unavailable or wr.stop_reason == "upstream_error":
        raise LocalToolError(
            503,
            f"the local model {cfg.fast_model!r} (cascade.models.fast) did not answer: "
            f"{wr.error[:300]}",
        )
    found: dict[str, Any] = {}
    text = wr.final or ""
    dec = json.JSONDecoder()
    i = text.find("{")
    while i != -1:
        try:
            obj, end = dec.raw_decode(text, i)
        except ValueError:
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict) and ("files" in obj or "symbols" in obj):
            found = obj
        i = text.find("{", end)
    files = [f for f in found.get("files") or [] if isinstance(f, dict)][:max_files]
    symbols = [s for s in found.get("symbols") or [] if isinstance(s, dict)]
    passages: list[dict[str, Any]] = []
    if knowledge is not None:
        try:
            hits = knowledge.search(question, top_k=5, include_private=False)
            passages = [
                {
                    "path": getattr(h, "path", ""),
                    "lines": [getattr(h, "start", 0), getattr(h, "end", 0)],
                    "source": getattr(h, "source", ""),
                    "text": str(getattr(h, "text", ""))[:1500],
                }
                for h in hits
            ]
        except Exception:  # noqa: BLE001 — the answer stands without passages
            passages = []
    return {
        "files": files,
        "symbols": symbols,
        "notes": str(found.get("notes") or ("" if found else text[:4000])),
        "passages": passages,
        "model": wr.model,
        "stop_reason": wr.stop_reason,
        "tokens": {"prompt": wr.tokens_in, "completion": wr.tokens_out},
        "wall_s": round(time.monotonic() - started, 2),
    }


def mcp_tool(
    name: str,
    args: dict[str, Any],
    *,
    knowledge: Any = None,
    cfg: CascadeConfig | None = None,
    cascade_factory: CascadeFactory = _default_cascade,
    worker_factory: WorkerFactory = LocalWorker,
) -> str:
    c = cfg or config()
    if name not in MCP_TOOL_NAMES or not c.mcp_roots:
        raise LocalToolError(404, f"unknown tool {name!r}")
    repo = repo_path(args, c)
    if _tuned(c):
        raise LocalToolError(403, PRIVATE_WEIGHTS)
    steps, secs = _limits(args, c)
    if not _JOB.acquire(blocking=False):
        raise LocalToolError(409, "a local job is already running; try again later")
    try:
        if name == "local_prepare":
            max_files = args.get("max_files", 10)
            if not isinstance(max_files, int) or not 1 <= max_files <= 30:
                raise LocalToolError(400, "max_files must be an integer 1-30")
            out = _prepare(
                repo,
                _text(args, "question"),
                max_files,
                steps,
                secs,
                c,
                knowledge=knowledge,
                worker_factory=worker_factory,
            )
            return json.dumps(out, ensure_ascii=False)
        files = _files(args)
        extra: list[Check] = []
        if name == "local_generate":
            task = _text(args, "spec")
        else:
            failure = _text(args, "failure")
            check = str(args.get("check") or "").strip()
            if check:
                extra.append(Check("reported", check, secs))
            task = (
                (f"This check fails:\n$ {check}\n" if check else "This fails:\n")
                + f"{failure}\n\nFind the cause in the code and fix it. Do not weaken, skip "
                "or delete tests."
            )
        if files:
            task += "\n\nThe files concerned: " + ", ".join(files)
        out = _run_local(repo, task, c, steps, secs, extra=extra, cascade_factory=cascade_factory)
        return json.dumps(out, ensure_ascii=False)
    finally:
        _JOB.release()


__all__ = [
    "MCP_TOOLS",
    "MCP_TOOL_NAMES",
    "LocalToolError",
    "advertised_tools",
    "config",
    "mcp_tool",
    "repo_path",
]

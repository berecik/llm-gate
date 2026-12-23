# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate code --ladder -p JOB`` (see docs/LADDER.md)."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, TextIO

from llm_gate.agent.cascade import CASCADE_EXIT, LocalWorker, apply_diff, config_from
from llm_gate.agent.checks import ChecksError
from llm_gate.agent.headless import RESULT_SCHEMA_VERSION, SetupError, load_settings
from llm_gate.agent.ladder import Ladder, LadderConfig
from llm_gate.agent.workspace import WorkspaceError, find_root


def run_ladder(
    cwd: Path,
    job: str,
    *,
    output: str = "text",
    apply: bool = False,
    local_only: bool = False,
    model: str = "",
    deep_model: str | None = None,
    allow: tuple[str, ...] = (),
    deny: tuple[str, ...] = (),
    keep_worktree: bool = False,
    out: TextIO | None = None,
    ladder: Ladder | None = None,
) -> int:
    out = out or sys.stdout
    try:
        if ladder is None:
            s = load_settings()
            cfg = config_from(s)
            if model:
                cfg.fast_model = model
            if deep_model is not None:
                cfg.deep_model = deep_model
            ladder = Ladder(
                cwd,
                LadderConfig.from_config(s.raw.get("ladder")),
                cfg,
                worker=LocalWorker(allow=allow, deny=deny),
                settings=s,
                local_only=local_only,
                keep_worktree=keep_worktree,
            )
        result = ladder.run(job).data
    except (SetupError, WorkspaceError, ChecksError, ValueError) as exc:
        return _usage(str(exc), output, out)
    applied = ""
    result["applied"] = False
    if apply and result["status"] in ("ok", "unreviewed") and result["diff"]:
        err = apply_diff(find_root(cwd), result["diff"])
        result["applied"] = not err
        applied = err or "applied to the working tree"
        if err:
            result["apply_error"] = err
    if output == "json":
        out.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    else:
        if result["diff"] and not result["applied"]:
            out.write(result["diff"])
        _summary(result, sys.stderr, applied)
    out.flush()
    return int(result["exit_code"])


def _usage(message: str, output: str, out: TextIO) -> int:
    code = CASCADE_EXIT["usage"]
    if output == "json":
        report = {
            "version": RESULT_SCHEMA_VERSION,
            "kind": "ladder",
            "status": "error",
            "stop_reason": "usage",
            "exit_code": code,
            "error": message,
        }
        out.write(json.dumps(report, ensure_ascii=False) + "\n")
    else:
        print(f"llm-gate code --ladder: {message}", file=sys.stderr)
    return code


def _summary(r: dict[str, Any], err: TextIO, applied: str) -> None:
    ce, by = r["chain_end"], r["planned_by"]
    err.write(
        f"[ladder {r['ladder']}] {r['status']}: {ce['reason']}; {len(r['tasks'])} task(s), "
        f"{r['rounds']} local round(s), {r['supervisor_calls']} supervisor call(s); "
        f"API ${r['cost']['usd']:.4f}\n"
        f"  planned by: level {by['level']} {by['model']}"
        + (f" ({by['why']})" if by["why"] else "")
        + "\n"
    )
    for t in r["tasks"]:
        end = (t["chain_end"] or {}).get("level", "-")
        err.write(f"  task {t['id']}: {t['status']} (level {end}) {t['title']}\n")
        if t["error"]:
            err.write(f"    {t['error']}\n")
    if r["error"]:
        err.write(f"  error: {r['error']}\n")
    if ce["cut"]:
        err.write(f"  chain cut ({ce['cut']['kind']}): {ce['cut']['why']}\n")
    err.writelines(f"  check {c['name']}: {c['status']}\n" for c in r["checks"])
    err.writelines(f"  notice: {n}\n" for n in r["notices"])
    if applied:
        err.write(f"  {applied}\n")
    elif r["diff"]:
        partial = " (partial: a failed ladder is never applied)" if r["status"] == "failed" else ""
        err.write(f"  not applied{partial}\n")


__all__ = ["run_ladder"]

# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate code --ladder -p JOB`` (see docs/LADDER.md)."""

from __future__ import annotations

import json
import re
import sys
import time
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, TextIO

from llm_gate.agent.allowance import for_caller
from llm_gate.agent.cascade import (
    CASCADE_EXIT,
    NO_CHANGE_CLASS,
    LocalWorker,
    apply_diff,
    config_from,
    slot_for,
)
from llm_gate.agent.cascade_cli import applied_words, for_terminal, with_result
from llm_gate.agent.checks import ChecksError
from llm_gate.agent.headless import RESULT_SCHEMA_VERSION, SetupError, load_settings
from llm_gate.agent.ladder import LADDER_SCHEMA, Ladder, LadderConfig, Task, read_tasks, size_limit
from llm_gate.agent.procgroup import signals_held
from llm_gate.agent.setup_run import links_given, run_step
from llm_gate.agent.webtext import printable
from llm_gate.agent.workspace import WorkspaceError, find_root
from llm_gate.slots import SlotBusy


def parse_deadline(text: str, now: datetime | None = None) -> float:
    """``HH:MM`` as the next such local time (Unix time)."""
    m = re.fullmatch(r"([01]?\d|2[0-3]):([0-5]\d)", text.strip())
    if not m:
        raise ValueError(f"--deadline: {text!r} is not a time of day HH:MM")
    now = now or datetime.now()
    at = now.replace(hour=int(m[1]), minute=int(m[2]), second=0, microsecond=0)
    return (at if at > now else at + timedelta(days=1)).timestamp()


def load_tasks(path: Path | list[Task], max_tasks: int) -> list[Task]:
    """The tasks of a file, or those that a command of llm-gate's own has read already."""
    if isinstance(path, list):
        return path
    try:
        raw = json.loads(path.read_text(encoding="utf-8-sig"))
        return read_tasks(raw, max_tasks)
    except (OSError, ValueError, RecursionError) as exc:
        raise SetupError(f"--tasks {path}: {exc}") from exc


def run_ladder(cwd: Path, job: str, *, output: str = "text", **options: Any) -> int:
    """The command (:func:`_run` has the options); it always writes a result."""
    out = options.pop("out", None) or sys.stdout
    return with_result(
        lambda: _run(cwd, job, output=output, out=out, **options),
        lambda message, status: usage(message, output, out, status=status),
    )


def ladder_for(
    cwd: Path,
    *,
    local_only: bool = False,
    model: str = "",
    deep_model: str | None = None,
    allow: tuple[str, ...] = (),
    deny: tuple[str, ...] = (),
    commands: str = "",
    keep_worktree: bool = False,
    purpose: str = "",
    max_usd: float | None = None,
    slot: str | None = None,
    slot_wait: float | None = None,
    fix_baseline: bool = False,
    reproduce: bool = False,
    max_task_files: int | None = None,
    max_task_lines: int | None = None,
    link: tuple[str, ...] = (),
) -> Ladder:
    """The ladder that these options of the command line ask for."""
    s = load_settings()
    cfg = config_from(s)
    if model:
        cfg.fast_model = model
    if deep_model is not None:
        cfg.deep_model = deep_model
    cfg = for_caller(cfg, purpose, max_usd)
    rules = LadderConfig.from_config(s.raw.get("ladder"))
    if (files := size_limit(max_task_files, "--max-task-files")) is not None:
        rules = replace(rules, max_task_files=files)
    if (lines := size_limit(max_task_lines, "--max-task-lines")) is not None:
        rules = replace(rules, max_task_lines=lines)
    held = slot_for(s, "llm-gate-ladder", name=slot, wait_s=slot_wait, purpose=cfg.purpose)
    return Ladder(
        cwd,
        replace(rules, reproduce=rules.reproduce or reproduce),
        cfg,
        worker=LocalWorker(
            allow=allow,
            deny=deny,
            commands=commands,
            batch=held is not None,
            stop_on_interrupt=True,
        ),
        settings=s,
        local_only=local_only,
        keep_worktree=keep_worktree,
        slot=held,
        result_on_interrupt=True,
        fix_baseline=fix_baseline,
        worktree_link=links_given(find_root(cwd), link),
        generators=run_step,
    )


def _run(
    cwd: Path,
    job: str,
    *,
    output: str = "text",
    apply: bool = False,
    tasks: Path | list[Task] | None = None,
    branch: str = "",
    branch_force: bool = False,
    deadline: str = "",
    max_time: float = 0.0,
    out: TextIO,
    ladder: Ladder | None = None,
    **options: Any,  # of ladder_for
) -> int:
    try:
        ladder = ladder or ladder_for(cwd, **options)
        if tasks is not None:
            ladder = replace(ladder, tasks=load_tasks(tasks, ladder.cfg.max_tasks))
        if branch:
            ladder = replace(ladder, branch=branch, branch_force=branch_force)
        if deadline:
            ladder = replace(ladder, deadline=parse_deadline(deadline))
        if max_time:
            ladder = replace(ladder, cfg=replace(ladder.cfg, max_time_s=max_time))
        if ladder.slot is not None and ladder.deadline is not None:
            left = max(0.0, ladder.deadline - time.time())
            ladder.slot.wait_s = min(ladder.slot.wait_s, left)
        with ladder.slot or nullcontext():
            result = ladder.run(job).data
    except SlotBusy as exc:
        return usage(str(exc), output, out, status="busy")
    except (SetupError, WorkspaceError, ChecksError, ValueError) as exc:
        return usage(str(exc), output, out)
    with signals_held(drop=True):  # the result is there: it is applied and written whole
        applied = ""
        result["applied"] = result["applied_without_review"] = False
        if apply and result["status"] in ("ok", "unreviewed") and result["diff"]:
            err = apply_diff(find_root(cwd), result["diff"])
            result["applied"] = not err
            result["applied_without_review"] = not err and result["status"] == "unreviewed"
            applied = err or applied_words(result)
            if err:
                result["apply_error"] = err
        if output == "json":
            out.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        else:
            if result["diff"] and not result["applied"]:
                out.write(for_terminal(result["diff"], out))
            _summary(result, sys.stderr, applied)
        out.flush()
    return int(result["exit_code"])


def usage(message: str, output: str, out: TextIO, *, status: str = "usage") -> int:
    """A result without a run: ``status`` is the reason (a key of the exit codes)."""
    reason = status
    code = CASCADE_EXIT[reason]
    if output == "json":
        report = {
            "version": RESULT_SCHEMA_VERSION,
            "kind": "ladder",
            "schema": LADDER_SCHEMA,
            "status": "error" if status == "usage" else status,
            "stop_reason": reason,
            "exit_code": code,
            "error": message,
        }
        out.write(json.dumps(report) + "\n")
    else:
        print(f"llm-gate code --ladder: {message}", file=sys.stderr)
    return code


def _summary(r: dict[str, Any], err: TextIO, applied: str) -> None:
    ce, by = r["chain_end"], r["planned_by"]
    err.write(
        f"[ladder {r['ladder']}] {r['status']}: {ce['reason']}; {len(r['tasks'])} task(s), "
        f"{r['rounds']} local round(s), {r['supervisor_calls']} supervisor call(s); "
        f"API ${r['cost']['usd']:.4f}\n"
        f"  planned by: {'' if by['level'] == 'caller' else 'level '}{by['level']} {by['model']}"
        + (f" ({by['why']})" if by["why"] else "")
        + "\n"
    )
    for t in r["tasks"]:
        end = (t["chain_end"] or {}).get("level", "-")
        err.write(f"  task {t['id']}: {t['status']} (level {end}) {printable(t['title'])}\n")
        if t["error"]:
            err.write(f"    {printable(t['error'])}\n")
        if own := t.get("owner_branch"):
            what = own["commit"][:12] if own["written"] else f"not written ({own['error']})"
            err.write(f"    branch {own['name']}: {what}\n")
        if why := t["no_change_class"]:
            err.write(f"    nothing changed ({why}): {NO_CHANGE_CLASS[why]}\n")
            if t["levels_tried"]:
                err.write(f"    levels tried: {', '.join(t['levels_tried'])}\n")
    if r["error"]:
        err.write(f"  error: {printable(r['error'])}\n")
    if ce["cut"]:
        err.write(f"  chain cut ({ce['cut']['kind']}): {printable(ce['cut']['why'])}\n")
        for key, what in (("not_started", "not started"), ("dropped", "stopped and dropped")):
            if ids := ce["cut"].get(key):
                err.write(f"    {what}: {', '.join(ids)}\n")
    err.writelines(f"  check {c['name']}: {c['status']}\n" for c in r["checks"])
    err.writelines(f"  notice: {n}\n" for n in r["notices"])
    if b := r["branch"]:
        what = (
            f"{b['commit'][:12]}, tasks {', '.join(b['tasks'])}; checks: {b['checks']}"
            if b["written"]
            else f"not written ({b['error'] or 'no task was integrated'})"
        )
        err.write(f"  branch {b['name']}: {what}\n")
    if applied:
        err.write(f"  {applied}\n")
    elif r["diff"]:
        partial = {
            "failed": " (partial: a failed ladder is never applied)",
            "owner_review": " (the owner must look first)",
        }.get(r["status"], "")
        err.write(f"  not applied{partial}\n")


__all__ = ["ladder_for", "load_tasks", "parse_deadline", "run_ladder", "usage"]

# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate code --cascade -p TASK``, ``llm-gate code cost`` and
``llm-gate code trace [ID]`` (see docs/CASCADE.md)."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from collections.abc import Callable
from contextlib import nullcontext
from pathlib import Path
from typing import Any, TextIO

from llm_gate.agent import trace as tr
from llm_gate.agent.allowance import for_caller
from llm_gate.agent.cascade import (
    CASCADE_EXIT,
    NO_CHANGE_CLASS,
    Cascade,
    LocalWorker,
    apply_diff,
    config_from,
    slot_for,
)
from llm_gate.agent.checks import ChecksError
from llm_gate.agent.headless import SetupError, load_settings
from llm_gate.agent.laddergen import GENERATORS_FILE
from llm_gate.agent.procgroup import orderly_stop, signals_held
from llm_gate.agent.setup_run import links_given
from llm_gate.agent.webtext import printable
from llm_gate.agent.workspace import WorkspaceError, find_root
from llm_gate.slots import SlotBusy

#: What the headless summary says about a diff it did not apply.
NOT_APPLIED = "not applied (--apply applies it when the checks pass)"


def applied_words(result: dict[str, Any]) -> str:
    """What the summary says about a diff that was applied."""
    if not result["applied_without_review"]:
        return "applied to the working tree"
    wanted = "; ".join(result["review"]["wanted"])
    if result["review"].get("by") == "local":
        said = {"accept": "accepts it", "object": "objects to it"}[result["review"]["verdict"]]
        wanted += f"; a local model {said}"
    return "applied without review to the working tree" + (f" (wanted: {wanted})" if wanted else "")


def with_result(run: Callable[[], int], usage: Callable[..., int]) -> int:
    """``run()``; when it cannot give its own result, ``usage`` writes a short one:
    after a signal, and after an error nobody expected (its traceback goes to
    standard error)."""
    try:
        with orderly_stop():
            return run()
    except KeyboardInterrupt as exc:
        return usage(str(exc) or "stopped by a signal", status="interrupted")
    except Exception as exc:  # noqa: BLE001 — a caller needs a result, whatever broke
        traceback.print_exc()
        text = " ".join(str(exc).split())[:400]
        return usage(f"{type(exc).__name__}: {text}", status="error")


def run_cascade(cwd: Path, task: str, *, output: str = "text", **options: Any) -> int:
    """The command (:func:`_run` has the options); it always writes a result."""
    out = options.pop("out", None) or sys.stdout
    return with_result(
        lambda: _run(cwd, task, output=output, out=out, **options),
        lambda message, status: usage(message, output, out, status=status),
    )


def cascade_for(
    cwd: Path,
    *,
    plan: bool | None = None,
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
    link: tuple[str, ...] = (),
) -> Cascade:
    """The cascade that these options of the command line ask for."""
    s = load_settings()
    cfg = config_from(s)
    if model:
        cfg.fast_model = model
    if deep_model is not None:
        cfg.deep_model = deep_model
    cfg = for_caller(cfg, purpose, max_usd)
    held = slot_for(s, "llm-gate-cascade", name=slot, wait_s=slot_wait, purpose=cfg.purpose)
    return Cascade(
        cwd,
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
        plan=plan,
        keep_worktree=keep_worktree,
        slot=held,
        result_on_interrupt=True,
        fix_baseline=fix_baseline,
        worktree_link=links_given(find_root(cwd), link),
    )


def _run(
    cwd: Path,
    task: str,
    *,
    output: str = "text",
    apply: bool = False,
    out: TextIO,
    cascade: Cascade | None = None,
    **options: Any,  # of cascade_for
) -> int:
    try:
        cascade = cascade or cascade_for(cwd, **options)
        with cascade.slot or nullcontext():
            result = cascade.run(task).data
        if (find_root(cwd) / GENERATORS_FILE).is_file():
            result["notices"].append(
                f"{GENERATORS_FILE} is for ladders only: no generator ran, and what one owns was "
                "open to the worker"
            )
    except SlotBusy as exc:
        return usage(str(exc), output, out, status="busy")
    except (SetupError, WorkspaceError, ChecksError, ValueError) as exc:
        return usage(str(exc), output, out)
    with signals_held(drop=True):  # the result is there: it is applied and written whole
        applied = ""
        if apply and result["status"] in ("ok", "unreviewed") and result["diff"]:
            err = apply_diff(find_root(cwd), result["diff"])
            result["applied"] = not err
            result["applied_without_review"] = not err and result["status"] == "unreviewed"
            applied = err or applied_words(result)
            if err:
                result["apply_error"] = err
        else:
            result["applied"] = result["applied_without_review"] = False
        if output == "json":
            out.write(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
        else:
            if result["final"]:
                out.write(printable(result["final"].rstrip()) + "\n")
            if result["diff"] and not result["applied"]:
                out.write("\n" + for_terminal(result["diff"], out))
            print_summary(result, sys.stderr, applied or NOT_APPLIED)
        out.flush()
    return int(result["exit_code"])


def for_terminal(diff: str, out: TextIO) -> str:
    """A diff as it is, for a file or a pipe (it can be applied); on a terminal without
    what would steer it."""
    return printable(diff) if out.isatty() else diff


def usage(message: str, output: str, out: TextIO, *, status: str = "usage") -> int:
    """A result without a run: ``status`` is the reason (a key of the exit codes)."""
    reason = status
    code = CASCADE_EXIT[reason]
    if output == "json":
        out.write(
            json.dumps(
                {
                    "version": 1,
                    "kind": "cascade",
                    "status": "error" if status == "usage" else status,
                    "stop_reason": reason,
                    "exit_code": code,
                    "error": message,
                }
            )
            + "\n"
        )
    else:
        print(f"llm-gate code --cascade: {message}", file=sys.stderr)
    return code


def print_summary(r: dict[str, Any], err: TextIO, diff_note: str = "") -> None:
    """The short summary for a person; ``diff_note`` says what became of the diff."""
    ce = r["chain_end"]
    cut = ce.get("cut")
    err.write(
        f"[cascade {r['cascade']}] {r['status']}: ended at level {ce['level']} "
        f"({ce['reason']}); {r['rounds']} local round(s), {r['supervisor_calls']} "
        f"supervisor call(s); API ${r['cost']['usd']:.4f}\n"
    )
    if r.get("error"):
        err.write(f"  error: {printable(r['error'])}\n")
    if why := r.get("no_change_class"):
        err.write(f"  nothing changed ({why}): {NO_CHANGE_CLASS[why]}\n")
    if cut:
        err.write(f"  chain cut ({cut['kind']}): {printable(cut['why'])}\n")
    err.writelines(f"  check {c['name']}: {c['status']}\n" for c in r["checks"])
    err.writelines(f"  notice: {n}\n" for n in r["notices"])
    if r["diff"] and diff_note:
        err.write(f"  {diff_note}\n")


def cost_main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="llm-gate code cost", description="Cascade use per level.")
    p.add_argument("--days", type=float, default=30.0)
    p.add_argument("--json", action="store_true")
    a = p.parse_args(argv)
    s = tr.summary(a.days)
    print(json.dumps(s, indent=2) if a.json else tr.render_summary(s))
    return 0


def trace_main(argv: list[str]) -> int:
    p = argparse.ArgumentParser(prog="llm-gate code trace", description="One cascade's hops.")
    p.add_argument("id", nargs="?", default="", help="a cascade id or its start (default: last)")
    p.add_argument("--json", action="store_true")
    p.add_argument("--list", action="store_true", help="list cascades")
    a = p.parse_args(argv)
    if a.list:
        for f in tr.traces()[:50]:
            recs = tr.read(f)
            start = next((r for r in recs if r.get("type") == "start"), {})
            end = next((r for r in recs if r.get("type") == "end"), {})
            level = (end.get("chain_end") or {}).get("level", "?")
            kind = "ladder: " if start.get("kind") == "ladder" else ""
            print(
                f"{f.stem}  {end.get('status', 'running?'):<11} L{level:<3} {kind}"
                f"{start.get('task', '')[:70]}"
            )
        return 0
    path = tr.find(a.id)
    if path is None:
        print(f"no cascade trace {a.id!r}" if a.id else "no cascade traces yet", file=sys.stderr)
        return 1
    recs = tr.read(path)
    if a.json:
        print(json.dumps(recs, indent=2, ensure_ascii=False))
        return 0
    print(tr.render_trace(recs))
    for cid in [c for r in recs if r.get("type") == "task" for c in r.get("cascades") or []]:
        if child := tr.find(cid):  # a ladder: its tasks' cascades follow
            print("\n" + tr.render_trace(tr.read(child)))
    return 0


__all__ = [
    "applied_words",
    "cascade_for",
    "cost_main",
    "for_terminal",
    "print_summary",
    "run_cascade",
    "trace_main",
    "usage",
    "with_result",
]

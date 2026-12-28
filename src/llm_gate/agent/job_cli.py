# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate job`` — work in the background (docs/JOBS.md).

llm-gate job start [options] -- TASK…   start a job and return at once
llm-gate job list [--all]               the jobs of this project, or all
llm-gate job show ID                    how it stands, or what came of it
llm-gate job log ID [-f]                what it wrote; -f: go on until it ends
llm-gate job wait ID [--timeout S]      until it ends; exit code: the job's
llm-gate job stop ID                    end it; its work so far stays as a patch
llm-gate job branch ID                  the branch of a result that was held back
llm-gate job drop ID [--branch]         forget it; --branch: its branch, too
llm-gate job prune                      forget old jobs (jobs.keep, jobs.keep_days)

ID: the whole id, or a beginning or an end of it that no other job has.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from datetime import datetime
from pathlib import Path
from typing import Any, TextIO

import yaml

from llm_gate.agent import jobs
from llm_gate.agent.contained import LEVELS
from llm_gate.agent.headless import SetupError, load_settings
from llm_gate.agent.jobs import Job, JobError
from llm_gate.agent.webtext import printable
from llm_gate.agent.workspace import WorkspaceError, find_root, git
from llm_gate.limits import amount

NAMES = 20  # files and refusals that `show` names
TAIL = 10  # lines of the log in `show`
EXIT_USAGE = 2
NO_REMEMBER = "a job keeps no notes for later runs, so --background takes no --remember"
EXIT_STILL_OPEN = 75  # `wait --timeout`: the job has not ended (EX_TEMPFAIL)


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="llm-gate job",
        description="Work in the background: on a branch of its own in a git repository, "
        "in the folder elsewhere. See docs/JOBS.md.",
    )
    cmd = p.add_subparsers(dest="cmd", required=True)

    def add(name: str, text: str, *, job: bool = True) -> argparse.ArgumentParser:
        c = cmd.add_parser(name, help=text, description=text)
        if job:
            c.add_argument("id", metavar="ID")
        c.add_argument("--json", action="store_true", help="the result as JSON")
        return c

    s = add("start", "Start a job and return at once: job start [options] -- TASK…", job=False)
    s.add_argument("words", nargs="*", metavar="TASK", help="the task; '-' = standard input")
    s.add_argument("-C", "--cwd", default=".", metavar="DIR", help="the project (default: here)")
    s.add_argument("-m", "--model", default="", metavar="NAME", help="served model")
    s.add_argument("--allow", action="append", default=[], metavar="KIND:PATTERN")
    s.add_argument("--deny", action="append", default=[], metavar="KIND:PATTERN")
    s.add_argument(
        "--commands",
        choices=LEVELS,
        default="",
        help="in a repository: worker commands without a rule are refused (rules) or run in a "
        "sandbox (contained, open); docs/CODING-AGENT.md",
    )
    s.add_argument("--max-time", type=float, default=0.0, metavar="S", help="seconds of work")
    s.add_argument(
        "--no-memory",
        action="store_true",
        help="without the notes of earlier runs, also with memory.workers: recall",
    )
    s.add_argument(
        "--wait",
        type=float,
        default=None,
        metavar="S",
        help="seconds to wait for its turn and the GPU slot (default: jobs.wait_s)",
    )
    r = s.add_argument_group("in a git repository (docs/CASCADE.md, docs/LADDER.md)")
    r.add_argument("--ladder", action="store_true", help="a ladder instead of one cascade")
    r.add_argument("--plan", dest="plan", action="store_const", const=True, default=None)
    r.add_argument("--no-plan", dest="plan", action="store_const", const=False)
    r.add_argument("--local-only", action="store_true", help="never call Claude")
    r.add_argument("--deep-model", default=None, metavar="NAME")
    r.add_argument("--fix-baseline", action="store_true", help="work although the checks fail")
    r.add_argument(
        "--link",
        action="append",
        default=[],
        metavar="WHAT",
        help="installed folders in its worktree: auto, none, or a folder (repeatable)",
    )
    r.add_argument("--purpose", default="", metavar="NAME")
    r.add_argument("--max-usd", type=float, default=None, metavar="USD")
    r.add_argument("--slot", default=None, metavar="NAME", help="'' = none")
    r.add_argument(
        "--apply-when-green",
        action="store_true",
        help="also apply the result, if it is ok and the working tree clean and at the same commit",
    )
    f = s.add_argument_group("in another folder (docs/DO.md)")
    f.add_argument("--max-steps", type=int, default=0, metavar="N")
    f.add_argument("--here", action="store_true", help="work in the home folder itself")

    ls = add("list", "The jobs of this project.", job=False)
    ls.add_argument("--all", action="store_true", help="of every project")
    ls.add_argument("-C", "--cwd", default=".", metavar="DIR")
    add("show", "How a job stands, or what came of it.")
    lg = add("log", "What a job wrote.")
    lg.add_argument("-f", "--follow", action="store_true", help="go on until it ends")
    w = add("wait", "Wait until a job ends; the exit code is the job's.")
    w.add_argument("--timeout", type=float, default=None, metavar="S", help="then exit code 75")
    add("stop", "End a job; what it did so far stays as a patch.")
    add("branch", "Write the branch of a good result that was held back.")
    d = add("drop", "Forget a job that has ended.")
    d.add_argument("--branch", action="store_true", help="delete its branch, too, merged or not")
    add("prune", "Forget old jobs.", job=False)
    return p


def _json(value: Any, out: TextIO) -> None:
    out.write(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def _fail(message: str, as_json: bool, out: TextIO, err: TextIO, code: int = EXIT_USAGE) -> int:
    if as_json:
        head = {"version": jobs.JOB_SCHEMA, "kind": "job", "status": "error"}
        _json({**head, "exit_code": code, "error": message}, out)
    else:
        err.write(f"llm-gate job: {message}\n")
    return code


def begin(
    cwd: Path,
    task: str,
    options: Mapping[str, Any],
    *,
    as_json: bool = False,
    out: TextIO | None = None,
    err: TextIO | None = None,
) -> int:
    """``job start``, also for ``llm-gate do --background`` and ``code --background``."""
    out, err = out or sys.stdout, err or sys.stderr
    try:
        job = jobs.start(cwd, task, options)
    except JobError as exc:
        return _fail(str(exc), as_json, out, err)
    if as_json:
        _json(job.as_dict(), out)
        return 0
    out.write(f"job {job.id} started in the background ({job.data['kind']})\n")
    if b := job.data["branch"]:
        out.write(f"  a good result goes to the branch {b['name']}\n")
    out.write(f"  llm-gate job show {job.id} · log -f · wait · stop\n")
    return 0


def main(
    argv: list[str] | None = None, *, out: TextIO | None = None, err: TextIO | None = None
) -> int:
    out, err = out or sys.stdout, err or sys.stderr
    args = list(sys.argv[1:] if argv is None else argv)
    words: list[str] = []
    if args[:1] == ["start"] and "--" in args:
        at = args.index("--")
        args, words = args[:at], args[at + 1 :]
    a = parser().parse_args(args)
    try:
        if a.cmd == "start":
            words = [*a.words, *words]
            task = sys.stdin.read() if words == ["-"] else " ".join(words)
            how = {k: getattr(a, k) for k in jobs.OPTIONS}
            return begin(Path(a.cwd), task, how, as_json=a.json, out=out, err=err)
        if a.cmd == "list":
            return _list(a, out)
        if a.cmd == "prune":
            cfg = jobs.JobsConfig.from_config(load_settings().raw.get("jobs"))
            gone = jobs.prune(cfg)
            if a.json:
                _json({"dropped": gone}, out)
            else:
                out.write(f"{len(gone)} job(s) dropped\n")
            return 0
        return _one(a, jobs.find(a.id), out)
    except (JobError, SetupError, WorkspaceError, ValueError, yaml.YAMLError) as exc:
        return _fail(str(exc), a.json, out, err)
    except (OSError, subprocess.SubprocessError) as exc:
        return _fail(str(exc), a.json, out, err, 1)
    except KeyboardInterrupt:  # `log -f` and `wait`: the job goes on
        err.write("\n")
        return 130


def _one(a: argparse.Namespace, job: Job, out: TextIO) -> int:
    if a.cmd == "log":
        return _log(job, follow=a.follow, as_json=a.json, out=out)
    if a.cmd == "drop":
        done = jobs.drop(job, branch=a.branch)
        if a.json:
            _json({"id": job.id, "dropped": True, "notes": done}, out)
        else:
            out.writelines(f"{line}\n" for line in done)
        return 0
    if a.cmd == "branch":
        name = jobs.take_branch(job)
        if a.json:
            _json(job.as_dict(), out)
        else:
            out.write(f"the branch {name} is written\n")
        return 0
    if a.cmd == "stop":
        open_before = not job.ended
        job = jobs.stop(job)
        if a.json:
            _json(job.as_dict(), out)
        else:
            what = "is" if open_before else "had ended already:"
            out.write(f"job {job.id} {what} {job.status}\n")
            if (job.dir / "change.patch").exists() and job.status != "done":
                out.write(f"  its work so far: {job.dir / 'change.patch'}\n")
        return 0
    if a.cmd == "wait":
        if a.timeout is not None:
            amount(a.timeout, "--timeout")
        job = jobs.wait(job, a.timeout)
        if a.json:
            _json(job.as_dict(), out)
        elif job.ended:
            out.write(f"job {job.id}: {_state(job)}\n")
        else:
            out.write(f"job {job.id} has not ended: {_state(job)}\n")
        return int(job.data["exit_code"] or 0) if job.ended else EXIT_STILL_OPEN
    if a.json:
        _json({**job.as_dict(), "branch_state": _branch_state(job), "result": job.result()}, out)
    else:
        out.write(printable(_show(job)))
    return 0


# -- words for a person ----------------------------------------------------------------------


def _when(at: Any) -> str:
    return datetime.fromtimestamp(float(at)).strftime("%Y-%m-%d %H:%M") if at else "-"


def _state(job: Job) -> str:
    d = job.data
    if job.status == "queued":
        return "queued, waits for " + ("its turn" if d["waiting"] == "turn" else "the GPU slot")
    extra = {"no_change": " (nothing was changed)", "unreviewed": " (not reviewed)"}
    return job.status + (extra.get(str(d.get("outcome")), "") if job.status == "done" else "")


def _list(a: argparse.Namespace, out: TextIO) -> int:
    found = jobs.all_jobs(None if a.all else find_root(Path(os.path.realpath(a.cwd))))
    if a.json:
        _json([j.as_dict() for j in found], out)
        return 0
    if not found:
        out.write("no jobs" + ("" if a.all else " in this project (--all for every project)"))
        out.write("\n")
    for j in found:
        where = f"  {j.project}" if a.all else ""
        task = " ".join(str(j.data["task"]).split())
        line = f"{j.id}  {_when(j.data['created'])}  {j.status:<8} {task[:60]}{where}\n"
        out.write(printable(line))
    return 0


def _branch_state(job: Job) -> str:
    return jobs.branch_state(job) if job.project.is_dir() else ""


def _tail(path: Path, lines: int) -> list[str]:
    try:
        with path.open("rb") as f:
            f.seek(max(0, path.stat().st_size - 20_000))
            text = f.read().decode("utf-8", "replace")
    except OSError:
        return []
    return [x for x in text.splitlines() if x.strip()][-lines:]


def _named(what: str, names: Sequence[str]) -> str:
    more = f" … and {len(names) - NAMES} more" if len(names) > NAMES else ""
    return f"{what} {len(names)}: {', '.join(names[:NAMES])}{more}"


def _show(job: Job) -> str:
    d, r = job.data, job.result()
    lines = [
        f"job {job.id} ({d['kind']}): {_state(job)}",
        f"  task: {' '.join(str(d['task']).split())[:500]}",
        f"  project: {d['project']} ({d['privacy']})",
        f"  created {_when(d['created'])}, started {_when(d['started'])}, "
        f"ended {_when(d['ended'])}"
        + (f", exit code {d['exit_code']}" if d["exit_code"] is not None else ""),
    ]
    if d["reason"]:
        lines.append(f"  reason: {d['reason']}")
    if r.get("final"):
        lines += ["", *(f"  | {x}" for x in str(r["final"]).strip().splitlines()[:30]), ""]
    if files := r.get("files_changed"):
        lines.append(
            "  " + _named("files changed", [f"{f['path']} ({f['change']})" for f in files])
        )
    if checks := r.get("checks"):
        lines.append("  checks: " + ", ".join(f"{c['name']} {c['status']}" for c in checks))
    if (review := r.get("review")) and review["wanted"]:
        done = "made" if review["done"] else "NOT made"
        if review.get("by") == "local":
            done = f"made by a local model only ({review['verdict']})"
        lines.append(f"  review {done}, wanted because of: {'; '.join(review['wanted'])[:300]}")
    for x in (r.get("refused") or [])[:NAMES]:
        lines.append(f"  refused {x['tool']}: {x['target']} ({str(x['reason'])[:200]})")
    if usd := (r.get("cost") or {}).get("usd"):
        lines.append(f"  API ${usd:.4f}")
    lines += _branch_lines(job, r)
    if d["options"].get("apply_when_green") and job.ended:
        said = "applied" if d["applied"] else f"not applied: {d['not_applied'] or d['reason']}"
        lines.append(f"  working tree: {said}")
    if d["kind"] == "do" and d["undo"]:
        where = shlex.quote(str(job.project))
        lines.append(f"  undo: llm-gate do -C {where} --undo {d['undo']}")
    if job.status not in ("queued", "running", "done") and (job.dir / "change.patch").exists():
        lines.append(f"  its change, to look at or `git apply`: {job.dir / 'change.patch'}")
    if job.status == "lost" and d.get("worktree"):
        lines.append(f"  its worktree is still there: {d['worktree']['path']}")
        lines.append(f"  llm-gate job stop {job.id} keeps the change as a patch and removes it")
    if n := d["notice"]:
        how = ": ".join(str(n[k]) for k in ("via", "reason") if n.get(k))
        said = "sent" if n["status"] == "queued" else n["status"]
        lines.append(f"  notice: {said}" + (f" ({how})" if how else ""))
    if job.status != "done" and (tail := _tail(job.log, TAIL)):
        lines += [f"  the end of the log ({job.log}):", *(f"  > {x[:200]}" for x in tail)]
    return "\n".join(lines) + "\n"


def _branch_lines(job: Job, r: Mapping[str, Any]) -> list[str]:
    b = job.data["branch"]
    if not b or not job.ended:
        return []
    if not b["written"]:
        moved = r.get("project_moved") or {}
        if b["commit"] and moved.get("status") in jobs.GOOD:
            return [
                "  the work itself is good, but the project's branches, index or git settings",
                "  changed during the run",
                f"  if that was you: llm-gate job branch {job.id} writes the branch {b['name']}",
            ]
        return [f"  no branch: {b['error']}"] if b.get("error") else []
    state = _branch_state(job)
    out = [f"  branch {b['name']} ({state or 'the project is gone'})"]
    if state not in ("unmerged", "merged"):
        return out
    here = git(job.project, "symbolic-ref", "-q", "--short", "HEAD", check=False).stdout.strip()
    name = shlex.quote(b["name"])
    if b["includes_uncommitted"]:
        out.append("  its first commit holds changes that were not committed when the work began")
    if state == "unmerged":
        out.append(f"  look:  git diff {shlex.quote(here or 'HEAD')}...{name}")
        out.append(f"  take:  git merge {name}")
    out.append(f"  drop:  llm-gate job drop {job.id} --branch")
    return out


def _log(job: Job, *, follow: bool, as_json: bool, out: TextIO) -> int:
    if as_json:
        text = job.log.read_text(encoding="utf-8", errors="replace")
        _json({"id": job.id, "status": job.status, "log": text}, out)
        return 0
    with job.log.open(encoding="utf-8", errors="replace") as f:
        while True:
            now = Job.read(job.dir)  # before the log: what comes with the end is read, too
            while piece := f.read(65536):
                out.write(printable(piece))
            out.flush()
            if not follow or now is None or now.ended:
                return 0
            time.sleep(0.2)


__all__ = ["begin", "main", "parser"]

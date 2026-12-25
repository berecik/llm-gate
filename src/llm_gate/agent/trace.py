# SPDX-License-Identifier: AGPL-3.0-or-later
"""The cascade's trace: one JSONL file per cascade run under
``<state>/agent/cascade/<id>.jsonl``.

Records (each with ``ts`` and ``type``):

* ``start`` — the task (first 200 characters), project, privacy class, the
  checks found and where from;
* ``call`` — a call on the subscription is about to be made: ``call`` (its id),
  ``role``, ``purpose``. The ``hop`` with the same ``call`` settles it;
* ``hop`` — one step of the chain: ``level`` (``0``, ``1``, ``1b``, ``2``,
  ``3``), ``role`` (checks, worker, plan, review, fix), ``model``, ``route``
  (local, subscription, api), ``tokens_in`` / ``tokens_out``, ``usd`` (money
  spent: the API route only), ``usd_notional`` (what Claude Code reports a
  subscription call would have cost), ``verdict``, ``seconds``, ``detail``;
* ``end`` — where the chain ended and why, the cut if any, totals.

A ladder (:mod:`.ladder`) has a file of its own here: a ``start`` with ``kind:
ladder``, its own hops (split, integration checks, review), a ``split`` record
(who planned, the tasks), one ``task`` record per finished task with the ids of
its ``cascades``, and an ``end``. The hops of a task are in its cascade's file
only, so nothing is counted twice; that file's ``start`` names the ``ladder``.

Strings are passed through the secret redactor before they are written. The
trace stays on this machine; ``llm-gate code cost`` and ``llm-gate code trace``
read it.
"""

from __future__ import annotations

import fcntl
import json
import os
import time
from collections import defaultdict
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from llm_gate import paths
from llm_gate.agent.session import new_id, scrub

LEVELS = ("0", "1", "1b", "2", "3")
#: Outcomes of a call that did no work: Claude was not asked, or refused at once.
NOT_A_CALL = ("limit", "auth", "budget", "unavailable")


def trace_dir() -> Path:
    return paths.state_root() / "agent" / "cascade"


class Trace:
    def __init__(
        self,
        cid: str | None = None,
        *,
        directory: Path | None = None,
        say: Callable[[str], None] | None = None,
    ) -> None:
        """``say`` gets each hop as one line, for whoever watches the run."""
        self.id = cid or new_id()
        self.say = say
        self.dir = directory or trace_dir()
        self.path = self.dir / f"{self.id}.jsonl"

    def write(self, record: dict[str, Any]) -> dict[str, Any]:
        self.dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.dir, 0o700)
        except OSError:
            pass
        rec = {"ts": round(time.time(), 3), **scrub(record)}
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        with os.fdopen(fd, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        return rec

    def hop(self, **fields: Any) -> dict[str, Any]:
        base = {
            "type": "hop",
            "level": "",
            "role": "",
            "model": "",
            "route": "local",
            "tokens_in": 0,
            "tokens_out": 0,
            "usd": 0.0,
            "usd_notional": 0.0,
            "verdict": "",
            "seconds": 0.0,
            "detail": "",
        }
        base.update(fields)
        rec = self.write(base)
        if self.say is not None:
            detail = " ".join(str(rec["detail"]).split())[:200]
            self.say(
                f"[level {rec['level']}] {rec['role']} {rec['model']}: {rec['verdict']}, "
                f"{rec['seconds']} s" + (f" — {detail}" if detail else "")
            )
        return rec


def read(path: Path) -> list[dict[str, Any]]:
    out = []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return []
    for line in lines:
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if isinstance(rec, dict):
            out.append(rec)
    return out


def traces(directory: Path | None = None) -> list[Path]:
    """Trace files, newest first."""
    d = directory or trace_dir()
    if not d.is_dir():
        return []
    return sorted(d.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)


def hops_since(since: float, directory: Path | None = None) -> Iterator[dict[str, Any]]:
    """Every hop recorded at or after ``since`` (a Unix time)."""
    for p in traces(directory):
        if p.stat().st_mtime < since:
            break
        for rec in read(p):
            if rec.get("type") == "hop" and float(rec.get("ts", 0)) >= since:
                yield rec


def start_of_today() -> float:
    """The last local midnight, as in the spend ledger."""
    now = datetime.now()
    return now.replace(hour=0, minute=0, second=0, microsecond=0).timestamp()


def subscription_calls_today(directory: Path | None = None, purpose: str | None = None) -> int:
    """Calls begun on the subscription today; with ``purpose``, only those made
    for it. One that has no hop yet counts (it runs, or its process was killed),
    one that did no work (:data:`NOT_A_CALL`) does not."""
    since = start_of_today()
    n = 0
    for p in traces(directory):
        if p.stat().st_mtime < since:
            break
        recs = read(p)
        void = {r.get("call") for r in recs if r.get("verdict") in NOT_A_CALL}
        for r in recs:
            begun = r.get("type") == "call" and r.get("call") not in void
            # a hop of its own: from a version without `call` records
            alone = (
                r.get("type") == "hop"
                and r.get("route") == "subscription"
                and "call" not in r
                and r.get("verdict") not in NOT_A_CALL
            )
            n += (
                (begun or alone)
                and float(r.get("ts", 0)) >= since
                and (purpose is None or r.get("purpose", "") == purpose)
            )
    return n


@contextmanager
def calls_locked(directory: Path | None = None) -> Iterator[None]:
    """Only one process at a time compares the subscription calls with their
    caps and records a new one."""
    d = directory or trace_dir()
    d.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd = os.open(d / "calls.lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def find(cid: str, directory: Path | None = None) -> Path | None:
    """A trace by id or unique prefix; ``""`` = the newest."""
    files = traces(directory)
    if not cid:
        return files[0] if files else None
    matches = [p for p in files if p.stem == cid] or [p for p in files if p.stem.startswith(cid)]
    return matches[0] if len(matches) == 1 else None


def summary(days: float = 30.0, directory: Path | None = None) -> dict[str, Any]:
    """Cascades, hops, tokens and money per level over the last ``days``."""
    since = (datetime.now(UTC) - timedelta(days=days)).timestamp()
    per: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "hops": 0,
            "tokens_in": 0,
            "tokens_out": 0,
            "usd": 0.0,
            "usd_notional": 0.0,
            "seconds": 0.0,
        }
    )
    ends: dict[str, int] = defaultdict(int)
    cut: dict[str, int] = defaultdict(int)
    runs = ladders = 0
    for p in traces(directory):
        if p.stat().st_mtime < since:
            break
        every = read(p)
        recs = [r for r in every if float(r.get("ts", 0)) >= since]
        if not recs:
            continue
        is_ladder = every[0].get("kind") == "ladder"
        ladders += is_ladder
        runs += not is_ladder
        for r in recs:
            if r.get("type") == "hop":
                key = str(r.get("level") or "?")
                if r.get("route") and r.get("route") != "local":
                    key += f" ({r['route']})"
                row = per[key]
                row["hops"] += 1
                for k in ("tokens_in", "tokens_out"):
                    row[k] += int(r.get(k) or 0)
                for k in ("usd", "usd_notional", "seconds"):
                    row[k] = round(row[k] + float(r.get(k) or 0.0), 6)
            elif r.get("type") == "end" and not is_ladder:
                ends[str(r.get("chain_end", {}).get("level", "?"))] += 1
                if (r.get("chain_end") or {}).get("cut"):
                    cut[str(r["chain_end"]["cut"].get("kind", "?"))] += 1
    total_usd = round(sum(v["usd"] for v in per.values()), 6)
    return {
        "days": days,
        "cascades": runs,
        "ladders": ladders,
        "levels": dict(sorted(per.items())),
        "chain_ends": dict(ends),
        "cuts": dict(cut),
        "usd": total_usd,
        "usd_notional": round(sum(v["usd_notional"] for v in per.values()), 6),
        "subscription_calls_today": subscription_calls_today(directory),
    }


def render_summary(s: dict[str, Any]) -> str:
    lines = [
        (
            f"cascades in the last {s['days']:g} days: {s['cascades']}"
            + (f" (and {s['ladders']} ladders above them)" if s.get("ladders") else "")
            + "; "
            f"API spend ${s['usd']:.4f}; "
            f"subscription calls today: {s['subscription_calls_today']}"
        ),
        (
            f"{'level':<22}{'hops':>6}{'tokens in':>12}{'tokens out':>12}{'usd':>10}"
            f"{'notional':>10}{'seconds':>10}"
        ),
    ]
    for level, r in s["levels"].items():
        lines.append(
            f"{level:<22}{r['hops']:>6}{r['tokens_in']:>12}{r['tokens_out']:>12}"
            f"{r['usd']:>10.4f}{r['usd_notional']:>10.4f}{r['seconds']:>10.1f}"
        )
    if s["chain_ends"]:
        lines.append(
            "chain ended at: " + ", ".join(f"{k}: {v}" for k, v in sorted(s["chain_ends"].items()))
        )
    if s["cuts"]:
        lines.append("cut: " + ", ".join(f"{k}: {v}" for k, v in sorted(s["cuts"].items())))
    lines.append(
        "(usd = money spent on the API route; notional = what Claude Code reports a "
        "subscription call would cost, not billed per call)"
    )
    return "\n".join(lines)


def render_trace(records: list[dict[str, Any]]) -> str:
    out = []
    settled = {r.get("call") for r in records if r.get("type") == "hop"}
    for r in records:
        t = r.get("type")
        if t == "start":
            out.append(
                f"{r.get('kind', 'cascade')} {r.get('id', '')}: {r.get('task', '')!r}\n"
                f"  project {r.get('project', '')} (privacy: {r.get('privacy', '?')}), "
                f"checks from {r.get('checks_source', '?')}: {', '.join(r.get('checks', []))}"
            )
        elif t == "hop":
            cost = f" ${r['usd']:.4f}" if r.get("usd") else ""
            note = f" ~${r['usd_notional']:.4f}" if r.get("usd_notional") else ""
            out.append(
                f"  L{r.get('level', '?'):<3}{r.get('role', ''):<8}{r.get('route', ''):<13}"
                f"{r.get('model', '') or '-':<18}{r.get('verdict', ''):<12}"
                f"{r.get('tokens_in', 0):>8}/{r.get('tokens_out', 0):<8}"
                f"{float(r.get('seconds', 0)):>8.1f}s{cost}{note}"
                + (f"  {str(r.get('detail', ''))[:120]}" if r.get("detail") else "")
            )
        elif t == "call" and r.get("call") not in settled:
            out.append(f"  L{r.get('level', '?'):<3}{r.get('role', ''):<8}call without an outcome")
        elif t == "split":
            by = r.get("planned_by") or {}
            out.append(
                f"  split by {'' if by.get('level') == 'caller' else 'level '}"
                f"{by.get('level', '?')} {by.get('model', '')}: "
                f"{len(r.get('tasks') or [])} task(s)" + (f"; {by['why']}" if by.get("why") else "")
            )
        elif t == "task":
            out.append(
                f"  task {r.get('id', '')} ({r.get('title', '')}): {r.get('status', '')}, "
                f"cascades {', '.join(r.get('cascades') or []) or '-'}"
                + (f"; {str(r['error'])[:120]}" if r.get("error") else "")
            )
        elif t == "end":
            ce = r.get("chain_end") or {}
            cut = ce.get("cut")
            out.append(
                f"  end: level {ce.get('level', '?')}, {ce.get('reason', '')}"
                + (f"; cut ({cut.get('kind')}): {cut.get('why')}" if cut else "")
                + f"; status {r.get('status', '?')}"
            )
    return "\n".join(out)


__all__ = [
    "LEVELS",
    "NOT_A_CALL",
    "Trace",
    "calls_locked",
    "find",
    "hops_since",
    "read",
    "render_summary",
    "render_trace",
    "start_of_today",
    "subscription_calls_today",
    "summary",
    "trace_dir",
    "traces",
]

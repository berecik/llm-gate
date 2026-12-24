# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate-loop`` — the nightly loop.

    llm-gate-loop run [--dry-run] [--until HH:MM]   one night; for a timer
    llm-gate-loop status [--json]                   the last report, the cycle, the model in use
    llm-gate-loop resolve                           the path of the model the server may load
    llm-gate-loop promote ID                        put a model into use that "would promote"
    llm-gate-loop rollback                          back to the previous model
    llm-gate-loop abandon                           give the cycle under way up

``run`` ends with 0 (also when there was nothing to do), 1 = a step failed, 2 = the
configuration, 3 = another run, or a program of one that was killed, is still going.
``resolve`` ends with 0 and a path, 3 = nothing is promoted, 4 = refused; for 3 and 4
the server loads its base model. See docs/LOOP.md.
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
from datetime import datetime
from typing import Any

from llm_gate.agent.childenv import shield_process
from llm_gate.loop import report
from llm_gate.loop.cycle import Retrain
from llm_gate.loop.night import Failed, Night
from llm_gate.loop.nightly import Nightly, tell, window
from llm_gate.loop.settings import ConfigError, LoopConfig, clock, load_config
from llm_gate.loop.store import Refused, Store, StoreError

NOTHING, REFUSED = 3, 4


def _say(text: str) -> None:
    print(text, file=sys.stderr, flush=True)


def _store(cfg: LoopConfig) -> Store:
    return Store().configure(cfg.machine_id, cfg.synced_paths)


def cmd_run(a: argparse.Namespace, cfg: LoopConfig) -> int:
    if a.until:
        clock(a.until, datetime.now())
    store = _store(cfg)
    if a.dry_run:
        return _dry(cfg, store, a.until)
    if not cfg.enabled:
        _say("the loop is off (loop.yaml enabled)")
        if (c := store.cycle()) and c.state == "promoting":
            _say("a promotion was cut off; `llm-gate-loop rollback` takes it back")
        return 0
    if problems := cfg.problems():
        _say("loop.yaml: " + "; ".join(problems))
        return 2
    store.prepare(cfg.synced_paths)
    with store.lock() as mine:
        if not mine:
            _say("another run is going")
            return 3
        if left := store.orphans():
            _say(f"still going from a run that was killed: {', '.join(left)}; stop it first")
            return 3
        nightly = Nightly(cfg, store, until=a.until)

        def stop(*_: Any) -> None:
            nightly.night.signalled = True

        before = {s: signal.signal(s, stop) for s in (signal.SIGTERM, signal.SIGINT)}
        try:
            doc = nightly.run()
        finally:
            for s, h in before.items():
                signal.signal(s, h)
        tell(cfg, doc)
    print(report.render(doc), end="")
    return 0 if doc["ok"] else 1


def _dry(cfg: LoopConfig, store: Store, until: str) -> int:
    """What ``run`` would do now. Nothing is written or started."""
    print(f"loop: {'on' if cfg.enabled else 'off'}")
    print(f"index: {cfg.index}; usage: {_on(cfg.usage)}; tune: {_on(cfg.tune)}")
    print(f"retrain: {_on(cfg.retrain)}; promote: {_on(cfg.promote)}")
    problems = cfg.problems()
    if why := store.misplaced(cfg.synced_paths):
        problems.append(f"the state directory is not a place for private models ({why})")
    if cfg.retrain and not store.machine:
        problems.append(report.REASONS["no_machine_id"])
    if cfg.retrain:
        c = store.cycle()
        due = Retrain(cfg, store, Night(store)).due()
        print(f"cycle: {report.STATES[c.state] if c else 'a new one is due' if due else 'not due'}")
        if until or cfg.window[0]:
            w = window(cfg, datetime.now(), until)
            print(f"window: {f'{w[0]:%H:%M} to {w[1]:%H:%M}' if w else 'not now'}")
        print(f"slot: {cfg.slot or 'none'}")
    for p in problems:
        print(f"problem: {p}")
    return 2 if problems else 0


def _on(x: bool) -> str:
    return "on" if x else "off"


def cmd_status(a: argparse.Namespace, cfg: LoopConfig) -> int:
    store = _store(cfg)
    c, s, last = store.cycle(), store.serving(), report.latest(store)
    try:
        path = store.resolve(quick=True)
        serves = "the base model" if path is None else f"model {store.in_use()}"
    except Refused as exc:
        serves = f"model {store.in_use()} is refused: {report.REASONS[exc.code]}"
    waiting = store.waiting()
    if s.get("unchecked"):
        serves += f" (model {s['current']} is not checked yet)"
    if s.get("rollback_pending"):
        serves += " (the rollback command has not succeeded yet)"
    if a.json:
        doc = {
            "enabled": cfg.enabled,
            "serving": {**s, "words": serves},
            "cycle": {"id": c.id, "state": c.state, "nights": c.nights} if c else None,
            "would_promote": waiting,
            "last_report": last,
        }
        print(json.dumps(doc, indent=1))
        return 0
    print(f"loop: {_on(cfg.enabled)}")
    print(f"in use: {serves}")
    print(f"cycle: {f'{c.id}, {report.STATES[c.state]}, night {c.nights}' if c else 'none'}")
    if waiting:
        print(f"waiting for `llm-gate-loop promote`: {', '.join(waiting)}")
    print()
    print(report.render(last) if last else "no report yet", end="" if last else "\n")
    return 0


def cmd_resolve(_a: argparse.Namespace, cfg: LoopConfig) -> int:
    try:
        path = _store(cfg).resolve()
    except Refused as exc:
        _say(f"refused: {report.REASONS[exc.code]}")
        return REFUSED
    if path is None:
        _say("nothing is promoted")
        return NOTHING
    print(path)
    return 0


def _by_hand(store: Store, cfg: LoopConfig) -> Retrain:
    return Retrain(cfg, store, Night(store, grace_s=cfg.grace_s))


def cmd_promote(a: argparse.Namespace, cfg: LoopConfig) -> int:
    from dataclasses import replace

    if problems := replace(cfg, promote=True, retrain=True).problems():
        _say("loop.yaml: " + "; ".join(problems))
        return 2
    store = _store(cfg)
    store.prepare(cfg.synced_paths)
    with store.lock() as mine:
        if not mine or store.orphans():
            _say("a run is going")
            return 3
        c = next((x for x in store.finished() if x.id == a.id), None)
        if c is None or c.state != "would_promote":
            _say("no model of this id waits to be promoted (llm-gate-loop status)")
            return 1
        if store.cycle() is not None:
            _say("a cycle is under way; let it finish, or `llm-gate-loop abandon`")
            return 1
        job = _by_hand(store, cfg)
        try:
            store.promotable(c.id)
        except Refused as exc:
            _say(report.REASONS[exc.code])
            return REFUSED
        if not store.compared_with_current(c.id):
            _say(report.REASONS["compared_with_another"])
            return REFUSED
        if not job.may_go_live(c.id):
            _say(report.REASONS["not_marked_private"])
            return REFUSED
        c.state, c.reason, c.finished, c.before, c.undo = "promoting", "", "", None, ""
        store.save(c)
        try:
            job.promote(c)
        except Failed as exc:
            _say(report.REASONS[report.code(exc.code)])
            return 1
    _say(f"model {a.id} is in use")
    return 0


def cmd_rollback(_a: argparse.Namespace, cfg: LoopConfig) -> int:
    if not cfg.commands["rollback"]:
        _say("loop.yaml: commands.rollback is empty")
        return 2
    store = _store(cfg)
    store.prepare(cfg.synced_paths)
    with store.lock() as mine:
        if not mine or store.orphans():
            _say("a run is going")
            return 3
        s, job = store.serving(), _by_hand(store, cfg)
        try:
            if (c := store.cycle()) and c.state == "promoting":  # cut off: one step back
                job.take_back(c, "taken_back")
                target = store.in_use()
            elif s["current"] is None and not s.get("rollback_pending"):
                _say("nothing is promoted")
                return NOTHING
            else:
                target = job.roll_back()
        except Failed as exc:
            _say(report.REASONS[report.code(exc.code)])
            return 1
    _say(f"in use: {f'model {target}' if target else 'the base model'}")
    return 0


def cmd_abandon(_a: argparse.Namespace, cfg: LoopConfig) -> int:
    store = _store(cfg)
    store.prepare(cfg.synced_paths)
    with store.lock() as mine:
        if not mine or store.orphans():
            _say("a run is going; stop it first")
            return 3
        c = store.cycle()
        if c is None:
            _say("no cycle is under way")
            return 0
        if c.state == "promoting":
            try:
                _by_hand(store, cfg).take_back(c, "taken_back")
            except Failed as exc:
                _say(report.REASONS[report.code(exc.code)])
                return 1
        else:
            store.finish(c, "abandoned", "by_person", datetime.now())
    _say(f"cycle {c.id} is given up")
    return 0


def main(argv: list[str] | None = None) -> int:
    if argv is None:  # a process of its own, which may hold keys
        shield_process()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(
        prog="llm-gate-loop",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run", help="one night")
    s.add_argument("--dry-run", action="store_true", help="say what would be done")
    s.add_argument("--until", default="", metavar="HH:MM", help="the window is from now to then")
    s.set_defaults(fn=cmd_run)
    s = sub.add_parser("status", help="how it stands")
    s.add_argument("--json", action="store_true")
    s.set_defaults(fn=cmd_status)
    s = sub.add_parser("resolve", help="the path of the model the server may load")
    s.set_defaults(fn=cmd_resolve)
    s = sub.add_parser("promote", help="put a model into use that waits for you")
    s.add_argument("id")
    s.set_defaults(fn=cmd_promote)
    sub.add_parser("rollback", help="back to the previous model").set_defaults(fn=cmd_rollback)
    sub.add_parser("abandon", help="give the cycle under way up").set_defaults(fn=cmd_abandon)
    a = p.parse_args(argv)
    try:
        return int(a.fn(a, load_config()))
    except ConfigError as exc:
        _say(f"loop.yaml: {exc}")
        return 2
    except StoreError as exc:
        _say(str(exc))
        return 2

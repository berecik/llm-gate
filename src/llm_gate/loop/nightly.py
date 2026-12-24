# SPDX-License-Identifier: AGPL-3.0-or-later
"""One night: the small steps first, then, inside the window, the retrain. A step
that fails does not stop the others; whatever happens, there is a report."""

from __future__ import annotations

import logging
import os
import sys
import time
from collections.abc import Callable
from datetime import datetime, timedelta
from typing import Any

from llm_gate.loop import report
from llm_gate.loop.cycle import CLOCK_SLACK, Retrain
from llm_gate.loop.night import NOT_NOW, Failed, Night, NotNow
from llm_gate.loop.settings import LoopConfig, clock
from llm_gate.loop.store import Store, StoreError, read_json, write_json

log = logging.getLogger("llm_gate.loop")
WAIT = timedelta(hours=2)  # how long before its start a run waits for the window


def window(cfg: LoopConfig, now: datetime, until: str = "") -> tuple[datetime, datetime] | None:
    """The window of this run: under way, or beginning within :data:`WAIT`."""
    if until:
        end = clock(until, now)
        return now, end if end > now else end + timedelta(days=1)
    first, last = (clock(t, now) for t in cfg.window)
    length = (last - first) % timedelta(days=1) or timedelta(days=1)
    for day in (-1, 0, 1):
        start = first + timedelta(days=day)
        if start - WAIT <= now < start + length - timedelta(seconds=cfg.grace_s):
            return start, start + length
    return None


class Nightly:
    def __init__(
        self,
        cfg: LoopConfig,
        store: Store,
        *,
        until: str = "",
        retrain: Callable[..., Retrain] = Retrain,
        now: Callable[[], datetime] = datetime.now,
        poll_s: float = 1.0,
    ) -> None:
        self.cfg, self.store, self.until, self.now = cfg, store, until, now
        self.make = retrain
        self.night = Night(store, grace_s=cfg.grace_s, poll_s=poll_s)
        self.reporter = report.Reporter(store, now(), cfg.keep_days)

    def run(self) -> dict[str, Any]:
        steps: dict[str, dict[str, Any]] = {}
        todo: list[tuple[str, bool, Callable[[], dict[str, Any]]]] = [
            ("index", self.cfg.index != "off", self.index),
            ("usage", self.cfg.usage, self.usage),
            ("tune", self.cfg.tune, self.tune),
            ("retrain", self.cfg.retrain or self._unfinished(), self.retrain),
        ]
        for name, on, step in todo:
            if on:
                steps[name] = self._contained(step)
                self.reporter.event(
                    name, str(steps[name].get("state", "")), str(steps[name].get("reason", ""))
                )
        return self.reporter.write(steps)

    def _contained(self, step: Callable[[], dict[str, Any]]) -> dict[str, Any]:
        try:
            if self.night.signalled:
                raise NotNow("signal")
            return step()
        except NotNow as exc:
            return {"status": "not now", "reason": report.code(exc.code)}
        except Failed as exc:
            return {"status": "failed", "reason": report.code(exc.code), "exit": exc.exit}
        except Exception:
            log.exception("a step of the loop failed")  # stderr, not the report
            return {"status": "failed", "reason": "error"}

    # -- the small steps -------------------------------------------------------------------
    def _own(self, what: str, *argv: str) -> None:
        done = self.night.run([sys.executable, "-m", *argv], what, env=dict(os.environ))
        if done.stopped:
            raise NotNow(done.stopped)
        if done.code != 0:
            raise Failed("command_failed", done.code)

    def index(self) -> dict[str, Any]:
        if self.cfg.index == "run":
            self._own("index", "llm_gate.knowledge", "index", "--refresh", "nightly")
            return {"status": "ok"}
        from llm_gate.health import FAIL, WARN, Health

        if Health().index().status in (FAIL, WARN):
            return {"status": "failed", "reason": "index_old"}
        return {"status": "ok"}

    def usage(self) -> dict[str, Any]:
        from llm_gate.config import load
        from llm_gate.gateway.usage_log import usage_dir

        names = set((load("llm").get("gateway") or {}).get("code_models") or {})
        return {"status": "ok", "models": report.usage(usage_dir(), names, self.now())}

    def tune(self) -> dict[str, Any]:
        path = self.store.root / "steps.json"
        done = read_json(path) or {}
        if last := done.get("tune"):
            age = self.now() - datetime.fromisoformat(last)
            soon = timedelta(days=self.cfg.tune_every_days) - timedelta(hours=12)
            if -CLOCK_SLACK <= age < soon:
                return {"status": "ok"}
        try:
            self._own("tune", "llm_gate.knowledge", "tune")
        except Failed as exc:
            if exc.exit != NOT_NOW:
                raise
            raise NotNow("tune_no_vectors") from exc  # not recorded: tried again next night
        write_json(path, {**done, "tune": self.now().isoformat(timespec="seconds")})
        return {"status": "ok"}

    # -- the retrain -----------------------------------------------------------------------
    def _unfinished(self) -> bool:
        """A promotion or a rollback to be taken care of, whatever is switched on."""
        c = self.store.cycle()
        return bool(c and c.state == "promoting") or "rollback_pending" in self.store.serving()

    def retrain(self) -> dict[str, Any]:
        job = self.make(
            self.cfg,
            self.store,
            self.night,
            say=lambda state, reason: self.reporter.event("cycle", state, reason),
            now=self.now,
        )
        c = self.store.cycle()
        cid = c.id if c else ""
        moved = {"note": "clock_moved"} if job.clock_moved() else {}
        if c is None and not self._unfinished() and not (self.cfg.retrain and job.due()):
            return {"status": "ok", "reason": "not_due", **moved}

        def go() -> dict[str, Any]:
            job.recover()
            if not self.cfg.retrain or (self.store.cycle() is None and not job.due()):
                return {"status": "ok"}
            self._wait_for_window()
            job.go()
            return {"status": "ok"}

        out = self._contained(go) | moved
        self.store.prune(self.cfg.keep_versions)
        cid = cid or self.night.cycle
        c = self.store.cycle() or next((x for x in self.store.finished() if x.id == cid), None)
        if c is not None:
            out |= {"state": c.state, "nights": c.nights}
            if c.reason and "reason" not in out:
                out["reason"] = c.reason if c.reason in report.REASONS else ""
            if c.dataset:
                out |= {"examples": c.dataset["examples"], "new": c.dataset["new"]}
            if c.decision:
                out["decision"] = c.decision
        return out

    def _wait_for_window(self) -> None:
        if not self.until and not self.cfg.window[0]:
            return
        w = window(self.cfg, self.now(), self.until)
        if w is None:
            raise NotNow("outside_window")
        while self.now() < w[0]:
            if self.night.signalled:
                raise NotNow("signal")
            time.sleep(min(self.night.poll_s, 1.0))
        self.night.end = w[1].timestamp()


def tell(cfg: LoopConfig, doc: dict[str, Any]) -> None:
    """One quiet notice; its text is a fixed phrase."""
    if not cfg.notice or not (key := report.notice(doc)):
        return
    from llm_gate.owner.notify import notify

    try:
        notify(key=key, kind="info", priority="low", source="loop")
    except (OSError, ValueError) as exc:
        log.warning("no notice (%s)", type(exc).__name__)


__all__ = ["Nightly", "StoreError", "tell", "window"]

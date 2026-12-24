# SPDX-License-Identifier: AGPL-3.0-or-later
"""One night's time and GPU, and the programs that run in it.

:class:`Night` knows when to stop and why: the end of the window, a person who needs
the GPU, a lost slot, or a signal. The first reason stays. The programs learn of it
through the yield file (``LLM_GATE_SLOT_YIELD_FILE``, as under ``llm-gate slot run``)
and a SIGTERM; nothing outlives the window.
"""

from __future__ import annotations

import os
import re
import signal
import subprocess
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from llm_gate.agent.procgroup import _signal_group
from llm_gate.dataset import private
from llm_gate.loop.store import Store
from llm_gate.slots import LEASE_ENV, YIELD_ENV, Held

NOT_NOW = 75
KILL_AFTER_S = 60.0  # after a SIGTERM that came because a person needs the GPU
QUICK_S = 10.0  # for programs with nothing to save
_SECRET = re.compile(r"TOKEN|SECRET|PASSW|API_?KEY|CREDENTIAL|_KEY$|^KEY", re.IGNORECASE)


class NotNow(Exception):
    """Another night, and nobody's fault. ``code`` is one of the report's reasons."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class Failed(Exception):
    """A step went wrong. ``exit`` is a program's exit code."""

    def __init__(self, code: str, exit: int | None = None) -> None:
        super().__init__(code)
        self.code, self.exit = code, exit


@dataclass(frozen=True)
class Ended:
    code: int
    last_line: str = ""
    stopped: str = ""  # why it was asked to end


def clean_env(extra: Mapping[str, str] | None = None) -> dict[str, str]:
    """The environment without what looks like a secret, and ``extra``."""
    return {k: v for k, v in os.environ.items() if not _SECRET.search(k)} | dict(extra or {})


@dataclass
class Night:
    store: Store
    end: float | None = None  # Unix time
    grace_s: float = 300.0
    cycle: str = ""
    poll_s: float = 1.0
    now: Callable[[], float] = time.time
    reason: str = ""  # window | person | slot_lost | signal
    signalled: bool = False
    held: Held | None = None
    _log_day: str = field(default_factory=lambda: time.strftime("%Y-%m-%d"))

    # -- when to stop --------------------------------------------------------------------
    @property
    def deadline(self) -> float | None:
        """When everything is asked to end: ``grace_s`` before the window does."""
        return None if self.end is None else self.end - self.grace_s

    def left(self) -> float:
        return float("inf") if self.deadline is None else self.deadline - self.now()

    def stop(self) -> str:
        """Why to stop, ``""`` = go on. A reason stays for the rest of the night."""
        if self.reason:
            return self.reason
        if self.signalled:
            self.reason = "signal"
        elif self.left() <= 0:
            self.reason = "window"
        elif self.held is not None and self.held.lease is not None:
            if self.held.asked == "lost":
                self.reason = "slot_lost"
            elif self.held.asked or self.held.slots.wanted(self.held.name):
                self.reason = "person"
        if self.reason and self.held is not None:
            private.write_text(self._yield_file, "")
        return self.reason

    def check(self) -> None:
        if why := self.stop():
            raise NotNow(why)

    @property
    def _yield_file(self) -> Path:
        return self.store.root / "yield"

    @contextmanager
    def gpu(self, held: Held | None) -> Iterator[None]:
        """GPU work under ``held`` (None = no slot is configured)."""
        self._yield_file.unlink(missing_ok=True)
        if held is None:
            yield
            return
        with held:
            self.held = held
            try:
                yield
            finally:
                self._yield_file.unlink(missing_ok=True)
                self.held = None

    # -- programs ------------------------------------------------------------------------
    def env(self, extra: Mapping[str, str] | None = None) -> dict[str, str]:
        out = clean_env({"LLM_GATE_LOOP_CYCLE": self.cycle, "LLM_GATE_LOOP_DEADLINE": ""})
        if self.deadline is not None:
            out["LLM_GATE_LOOP_DEADLINE"] = str(int(self.deadline))
        if self.held is not None and self.held.lease is not None:
            out[LEASE_ENV] = f"{self.held.name}:{self.held.lease.id}"
            out[YIELD_ENV] = str(self._yield_file)
        return out | dict(extra or {})

    def start(self, argv: Sequence[str], what: str, env: Mapping[str, str]) -> Program:
        logs = self.store.root / "logs"
        out, err = (logs / f"{self._log_day}-{what}.{x}" for x in ("out", "err"))
        with private.open_file(out) as o, private.open_file(err) as e:
            try:
                proc = subprocess.Popen(
                    list(argv),
                    env=dict(env),
                    cwd=self.store.root,
                    stdin=subprocess.DEVNULL,
                    stdout=o,
                    stderr=e,
                    start_new_session=True,
                )
            except OSError as exc:
                raise Failed("cannot_start", 127) from exc
        return Program(self, proc, out, self.store.adopt(proc.pid, what))

    def run(
        self,
        argv: Sequence[str],
        what: str,
        *,
        env: Mapping[str, str] | None = None,
        timeout: float = float("inf"),
        saves: bool = False,
        broken: Callable[[], str] = lambda: "",
        until_stop: bool = True,
    ) -> Ended:
        """Run a program to its end. ``saves``: it has something to save when it is
        asked to end. ``broken``: why it cannot go on. ``until_stop`` False: the
        night's end does not stop it, only ``timeout`` does."""
        p = self.start(argv, what, self.env() if env is None else env)
        began = time.monotonic()
        try:
            while p.poll() is None:
                why = self.stop() if until_stop else ""
                if not why and time.monotonic() - began > timeout:
                    why = "timeout"
                if why := why or broken():
                    return p.end(why, saves=saves)
                time.sleep(self.poll_s)
        finally:
            p.close()
        return Ended(p.code, p.last_line())


class Program:
    def __init__(self, night: Night, proc: subprocess.Popen[Any], out: Path, record: Path) -> None:
        self.night, self.proc, self.out, self.record = night, proc, out, record

    def poll(self) -> int | None:
        return self.proc.poll()

    @property
    def code(self) -> int:
        code = self.proc.returncode
        return 128 - code if code < 0 else code

    def last_line(self) -> str:
        try:
            lines = self.out.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return ""
        return next((x for x in reversed(lines) if x.strip()), "")

    def end(self, why: str, *, saves: bool = False) -> Ended:
        """Ask it to end, then make it. One that ``saves`` gets time for that: a
        person's request comes through the yield file first."""
        night, grace = self.night, self.night.grace_s
        term, kill = 0.0, QUICK_S
        if saves and why == "person":
            term, kill = grace, grace + KILL_AFTER_S
        elif saves and why != "timeout":
            kill = min(grace, 30.0) if why == "signal" else grace
        began, asked = time.monotonic(), False
        while self.poll() is None:
            waited = time.monotonic() - began
            late = night.end is not None and night.now() >= night.end
            if waited >= kill or (late and asked):
                break
            if not asked and (waited >= term or night.signalled or night.left() <= 0):
                asked = True
                _signal_group(self.proc.pid, signal.SIGTERM)
            time.sleep(min(night.poll_s, 0.2))
        self.close()
        return Ended(self.code, self.last_line(), why)

    def close(self) -> None:
        """Nothing of its process group is left after this."""
        _signal_group(self.proc.pid, signal.SIGKILL)
        self.proc.wait()
        self.record.unlink(missing_ok=True)

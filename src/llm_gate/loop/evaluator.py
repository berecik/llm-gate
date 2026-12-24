# SPDX-License-Identifier: AGPL-3.0-or-later
"""How the two models are measured: ``llm-gate-eval`` against a spare local port.

:class:`Evaluator` is the seam for a host program that measures something else."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from collections.abc import Callable, Mapping
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Protocol

from llm_gate.loop.decide import Item, Repeat
from llm_gate.loop.night import Failed, Night, NotNow
from llm_gate.loop.settings import LoopConfig
from llm_gate.loop.store import read_json


class Evaluator(Protocol):
    def fingerprint(self, seed: int) -> str:
        """Changes whenever older measurements can no longer be compared."""
        ...

    def result(self, directory: Path) -> Repeat | None:
        """The finished repeat in ``directory``; None = not finished."""
        ...

    def measure(
        self, night: Night, directory: Path, repeat: int, seed: int, broken: Callable[[], str]
    ) -> None:
        """Do, or go on with, one repeat against the server on ``serve.port``."""
        ...


def _lost(error: str) -> bool:
    """Did the harness or the server fail, and not the model?"""
    return error.startswith(("harness:", "gateway unreachable", "HTTP 5"))


def items(doc: Mapping[str, Any]) -> dict[str, Item]:
    seen: Counter[str] = Counter()

    def name(tid: str) -> str:  # older task sets give two tasks one id
        seen[tid] += 1
        return tid if seen[tid] == 1 else f"{tid}#{seen[tid]}"

    return {
        name(str(r["id"])): Item(
            score=float(bool(r.get("passed"))),
            primary=r.get("task_metric") == "tests",
            tools=r.get("kind") == "commit",
            calls=int(r.get("calls") or 0),
            invalid=int(r.get("invalid_calls") or 0),
            error=_lost(str(r.get("error") or "")),
        )
        for r in doc.get("results") or ()
    }


class Harness:
    """``llm-gate-eval run``, one process per repeat."""

    def __init__(self, cfg: LoopConfig) -> None:
        self.cfg = cfg

    def fingerprint(self, seed: int) -> str:
        from llm_gate import eval as package
        from llm_gate.eval.settings import eval_dir

        h = hashlib.sha256()
        taskset = eval_dir() / "tasks" / f"{self.cfg.taskset}.json"
        try:
            h.update(taskset.read_bytes())
        except OSError as exc:
            raise Failed("no_taskset") from exc
        for s in self.cfg.skip_tasks:
            p = Path(s).expanduser()
            h.update(p.read_bytes() if p.is_file() else s.encode())
        for p in sorted(Path(str(package.__file__)).parent.glob("*.py")):
            h.update(p.read_bytes())
        h.update(json.dumps([self.cfg.kinds, self.cfg.base, seed]).encode())
        return h.hexdigest()[:16]

    def _file(self, directory: Path) -> tuple[Path, dict[str, Any]] | None:
        oldest = datetime.now(UTC) - timedelta(days=self.cfg.max_age_days)
        for p in sorted(directory.glob("*.json"), reverse=True):
            doc = read_json(p)
            try:
                if isinstance(doc, dict) and datetime.fromisoformat(doc["started"]) >= oldest:
                    return p, doc
            except (KeyError, TypeError, ValueError):
                continue
        return None

    def result(self, directory: Path) -> Repeat | None:
        found = self._file(directory)
        return items(found[1]) if found and found[1].get("complete") else None

    def measure(
        self, night: Night, directory: Path, repeat: int, seed: int, broken: Callable[[], str]
    ) -> None:
        cfg, begun = self.cfg, self._file(directory)
        skips = [str(Path(s).expanduser()) if s[:1] in "~/" else s for s in cfg.skip_tasks]
        argv = [
            *(sys.executable, "-m", "llm_gate.eval", "run"),
            *("--taskset", cfg.taskset, "--model", cfg.name, "--subset", "full", "--no-style"),
            *("--gateway", f"http://127.0.0.1:{cfg.port}", "--out-dir", str(directory)),
            *("--repeats", "1", "--start-repeat", str(repeat), "--seed", str(seed)),
            *("--kinds", *cfg.kinds),
            *(("--skip-tasks", *skips) if skips else ()),
            *(("--resume", str(begun[0])) if begun else ()),
        ]
        env = night.env(
            {
                "LLM_GATE_EVAL_MODELS": cfg.name,
                "LLM_GATE_EVAL_PAUSE_ON_GAMEMODE": cfg.name,  # it runs on this machine's GPU
                "LLM_GATE_TOKEN": "local",  # the server on the spare port asks for none
                "NO_PROXY": "127.0.0.1",
                "no_proxy": "127.0.0.1",
            }
        )
        done = night.run(argv, "eval", env=env, broken=broken)
        if done.stopped == "server_gone":
            raise Failed("server_gone")
        if done.stopped:
            raise NotNow(done.stopped)
        if done.code == 3:
            raise NotNow("eval_paused")
        if done.code == 2 and begun:
            begun[0].unlink(missing_ok=True)  # it cannot be continued: next time from the start
        if done.code != 0 or self.result(directory) is None:
            raise Failed("eval_failed", done.code)

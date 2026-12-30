# SPDX-License-Identifier: AGPL-3.0-or-later
"""A worker that does again what was done already, without a model (docs/NEW-PROJECT.md §4).

A piece may be red for a reason that is none of its own, and that llm-gate has mended since. Its
work then goes through everything that a new one goes through, the checks, the rules and the
review; only nobody has to write it a second time.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from llm_gate.agent.cascade import LocalWorker, WorkerRun, apply_diff


@dataclass
class Replayed(LocalWorker):
    #: The change and the last words about it, until they are used; ``replace()`` hands the same
    #: list on. When the change does not fit, or is not enough, a model goes on as always.
    work: list[tuple[str, str]] = field(default_factory=list)
    #: What the first round was asked: a model that takes over has not heard it.
    asked: list[str] = field(default_factory=list)

    @classmethod
    def of(cls, worker: LocalWorker, diff: str, final: str) -> Replayed:
        same = {f.name: getattr(worker, f.name) for f in fields(LocalWorker)}
        return cls(**same, work=[(diff, final)])

    def run(self, root: Path, task: str, model: str, **kw: Any) -> WorkerRun:
        if self.work:
            diff, final = self.work.pop()
            if not apply_diff(root, diff):
                self.asked.append(task)
                return WorkerRun("", "done", final=final, edited=True)
        elif self.asked and not kw.get("resume"):
            task = f"{self.asked[0]}\n\nThis was done already, and is in the files.\n\n{task}"
        return super().run(root, task, model, **kw)


__all__ = ["Replayed"]

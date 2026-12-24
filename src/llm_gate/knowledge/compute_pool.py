# SPDX-License-Identifier: AGPL-3.0-or-later
"""One compute pool over every node's GPUs/CPUs.

Workers come from the mesh registry (any category — ``embed`` for the RAG,
``llm`` for local review models); each carries a ``when`` policy:

* ``always``    — usable any time (e.g. an iGPU dedicated to this work);
* ``night``     — only inside the night window AND when the GPU isn't busy with
  something else;
* ``idle``      — any time the GPU isn't busy with something else (e.g. a
  desktop GPU that is also used for games: a game, vLLM or heavy foreign work
  pushes the RAG off it);

  both judge the GPU of the machine llm-gate runs on, so a worker on another
  machine with one of them is never used (``embed.busy_unless_here``);
* ``reachable`` — whenever a short health probe answers (a laptop that sleeps
  and travels; future nodes).

A worker may carry ``fallback_urls``: the pool uses the first of ``url`` and
those that answers its probe (a direct cable first, else a VPN address) and
re-checks the choice every ``probe_ttl_s``.

:meth:`ComputePool.pick` returns the best worker allowed right now;
:meth:`ComputePool.map_batches` spreads bulk work over *all* allowed workers
(work-stealing threads; a failed batch goes back on the queue for another
worker, a worker that fails repeatedly is dropped for the run). Adding a
machine to the pool is one mesh entry — no code change.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from typing import Any

from llm_gate.slots import Held, SlotBusy, slot_of

log = logging.getLogger("llm_gate.knowledge.pool")


ALWAYS = "always"
NIGHT = "night"
IDLE = "idle"
REACHABLE = "reachable"


@dataclass(frozen=True)
class Worker:
    name: str
    node: str
    url: str
    model: str
    when: str = REACHABLE
    priority: int = 50  # higher first
    weight: int = 1  # parallel batches this worker takes
    fallback_urls: tuple[str, ...] = ()  # tried in order when ``url`` doesn't answer
    attrs: dict[str, Any] = field(default_factory=dict)


def workers_from_mesh(mesh: Any, category: str) -> list[Worker]:
    """Mesh resources of ``category`` (with a URL) → workers."""
    out: list[Worker] = []
    for res in mesh.resources(category):
        if not getattr(res, "url", None):
            continue
        a = dict(getattr(res, "attrs", {}) or {})
        out.append(
            Worker(
                name=res.name,
                node=res.node,
                url=str(res.url),
                model=str(a.get("model", "")),
                when=str(a.get("when", REACHABLE)),
                priority=int(a.get("priority", 50)),
                weight=max(1, int(a.get("parallel", 1))),
                fallback_urls=tuple(str(u) for u in (a.get("fallback_urls") or ())),
                attrs=a,
            )
        )
    return out


def in_window(now: datetime, window: tuple[int, int]) -> bool:
    start, end = window
    h = now.hour
    return (start <= h < end) if start < end else (h >= start or h < end)


# How often bulk work asks again whether a shared GPU is still free for it.
RECHECK_S = 5.0


class ComputePool[B, R]:
    def __init__(
        self,
        workers: Sequence[Worker],
        *,
        probe: Callable[[Worker], bool],
        gpu_busy: Callable[[Worker], bool] | None = None,
        clock: Callable[[], datetime] = datetime.now,
        night: tuple[int, int] = (23, 7),
        probe_ttl_s: float = 60.0,
        monotonic: Callable[[], float] = time.monotonic,
        hold: Callable[[str], Held] = lambda slot: Held(slot, "llm-gate-embed"),
    ) -> None:
        self.workers = sorted(workers, key=lambda w: -w.priority)
        self._probe = probe
        self._gpu_busy = gpu_busy or (lambda _w: False)
        self._clock = clock
        self._night = night
        self._ttl = probe_ttl_s
        self._mono = monotonic
        self._hold = hold  # a GPU slot's name → a claim to it that does not wait
        self._cache: dict[str, tuple[float, str | None]] = {}  # name → (checked, url)
        self._lock = threading.Lock()

    # -- policy ------------------------------------------------------------------
    def _resolve(self, w: Worker) -> Worker | None:
        """``w`` at the first of its URLs that answers (cached), or None."""
        now = self._mono()
        with self._lock:
            at, url = self._cache.get(w.name, (-1e18, None))
            if now - at < self._ttl:
                return replace(w, url=url) if url else None
        url = None
        for cand in (w.url, *w.fallback_urls):
            try:
                ok = bool(self._probe(replace(w, url=cand)))
            except Exception:  # noqa: BLE001 — a probe error = down
                ok = False
            if ok:
                url = cand
                break
        with self._lock:
            prev = self._cache.get(w.name, (0.0, None))[1]
            self._cache[w.name] = (now, url)
        if url and prev and url != prev:
            log.info("pool: %s now via %s", w.name, url)
        return replace(w, url=url) if url else None

    def mark_down(self, w: Worker) -> None:
        with self._lock:
            self._cache[w.name] = (self._mono(), None)

    def _policy_ok(self, w: Worker) -> bool:
        if w.when == NIGHT and not in_window(self._clock(), self._night):
            return False
        return not (w.when in (NIGHT, IDLE) and self._gpu_busy(w))

    def resolved(self, w: Worker) -> Worker | None:
        """``w`` as it can be used right now (its answering URL), or None."""
        return self._resolve(w) if self._policy_ok(w) else None

    def allowed(self, w: Worker) -> bool:
        return self.resolved(w) is not None

    def available(self) -> list[Worker]:
        return [r for w in self.workers if (r := self.resolved(w)) is not None]

    def pick(self) -> Worker | None:
        return next((r for w in self.workers if (r := self.resolved(w)) is not None), None)

    def status(self) -> list[dict[str, Any]]:
        out = []
        for w in self.workers:
            r = self.resolved(w)
            out.append(
                {
                    "name": w.name,
                    "node": w.node,
                    "when": w.when,
                    "allowed": r is not None,
                    "url": r.url if r else None,
                }
            )
        return out

    # -- work ----------------------------------------------------------------------
    def call(
        self,
        fn: Callable[[Worker, B], R],
        item: B,
        *,
        prefer: Callable[[Worker], bool] | None = None,
    ) -> R:
        """Run one item on the best allowed worker, falling to the next on error.
        ``prefer`` moves matching workers to the front (a latency-bound query
        wants the always-on local GPU, not a node that may need a cold load).
        Workers are checked lazily, so a query answered by the first one never
        pays for probing the rest (``nvidia-smi``, a sleeping Mac)."""
        last: Exception | None = None
        order = sorted(self.workers, key=lambda w: not prefer(w)) if prefer else list(self.workers)
        for cand in order:
            w = self.resolved(cand)
            if w is None:
                continue
            try:
                return fn(w, item)
            except Exception as exc:  # noqa: BLE001
                log.warning("pool: %s failed (%s) — next worker", w.name, exc)
                self.mark_down(w)
                last = exc
        raise RuntimeError(f"no compute worker could run the job: {last}")

    def map_batches(
        self,
        fn: Callable[[Worker, B], R],
        batches: Sequence[B],
        *,
        max_failures: int = 3,
        stop: Callable[[], bool] = lambda: False,
    ) -> list[R | None]:
        """Run every batch on whichever allowed worker is free; results in order.
        A batch nobody could run comes back as ``None``. A worker whose GPU slot
        another job holds, or a person needs, is left out (docs/SLOTS.md)."""
        if not batches:
            return []
        held: dict[str, Held] = {}
        try:
            workers = self._with_slots(self.available(), held)
            return self._map(fn, batches, workers, held, max_failures=max_failures, stop=stop)
        finally:
            for h in held.values():
                h.close()

    def _with_slots(self, workers: Sequence[Worker], held: dict[str, Held]) -> list[Worker]:
        """The workers whose slot is ours now; the slots taken go into ``held``."""
        out: list[Worker] = []
        busy: set[str] = set()
        for w in workers:
            slot = slot_of(w.attrs)
            if slot and slot not in held and slot not in busy:
                h = self._hold(slot)
                try:
                    held[slot] = h.acquire()
                except SlotBusy as exc:
                    log.info("pool: %s left out: %s", w.name, exc)
                    busy.add(slot)
            if slot not in busy:
                out.append(w)
        return out

    def _map(
        self,
        fn: Callable[[Worker, B], R],
        batches: Sequence[B],
        workers: Sequence[Worker],
        held: Mapping[str, Held],
        *,
        max_failures: int,
        stop: Callable[[], bool],
    ) -> list[R | None]:
        started = self._mono()
        results: list[R | None] = [None] * len(batches)
        if not workers:
            return results
        todo: queue.Queue[tuple[int, int]] = queue.Queue()
        for i in range(len(batches)):
            todo.put((i, 0))
        failures: dict[str, int] = {}
        lock = threading.Lock()
        checked: dict[str, tuple[float, bool]] = {}

        def still_ok(w: Worker) -> bool:
            """A game (or the morning, or a person) may have come since the run began."""
            slot = slot_of(w.attrs)
            if slot in held and held[slot].asked:
                return False
            if w.when not in (NIGHT, IDLE):
                return True
            with lock:
                at, ok = checked.get(w.name, (started, True))
                if self._mono() - at >= RECHECK_S:
                    ok = self._policy_ok(w)
                    checked[w.name] = (self._mono(), ok)
                return ok

        def run(w: Worker) -> None:
            while not stop():
                if not still_ok(w):
                    log.info("pool: %s is needed for something else — leaving it", w.name)
                    return
                try:
                    i, tries = todo.get_nowait()
                except queue.Empty:
                    return
                try:
                    results[i] = fn(w, batches[i])
                except Exception as exc:  # noqa: BLE001
                    with lock:
                        failures[w.name] = failures.get(w.name, 0) + 1
                        dead = failures[w.name] >= max_failures
                    log.warning("pool: batch %d on %s failed (%s)", i, w.name, exc)
                    if tries + 1 < max_failures * len(workers):
                        todo.put((i, tries + 1))
                    if dead:
                        log.warning("pool: dropping %s for this run", w.name)
                        return

        threads = [
            threading.Thread(target=run, args=(w,), daemon=True)
            for w in workers
            for _ in range(w.weight)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return results


__all__ = [
    "ALWAYS",
    "IDLE",
    "NIGHT",
    "REACHABLE",
    "ComputePool",
    "Worker",
    "in_window",
    "workers_from_mesh",
]

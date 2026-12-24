# SPDX-License-Identifier: AGPL-3.0-or-later
"""Embeddings through the compute pool — Ollama ``/api/embed`` on every node.

Every worker serves the same model (``bge-m3``, 1024-d, multilingual), so
vectors from every node are interchangeable. Vectors are
L2-normalised here.
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from llm_gate.knowledge.compute_pool import (
    ALWAYS,
    ComputePool,
    Worker,
    workers_from_mesh,
)

log = logging.getLogger("llm_gate.knowledge.embed")

Vecs = npt.NDArray[np.float32]

# The query path keeps bge-m3 resident on the always-on worker (~0.7 GB) so a
# question never waits for a cold load, and gives up fast so the next worker
# (or no RAG at all) can still answer inside the turn's budget.
QUERY_KEEP_ALIVE = "24h"
QUERY_TIMEOUT_S = 5.0


def _post(url: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode("utf-8"), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        out = json.loads(resp.read().decode("utf-8"))
    return out if isinstance(out, dict) else {}


def ollama_embed(
    w: Worker, texts: Sequence[str], *, timeout: float = 120.0, keep_alive: str = "30m"
) -> Vecs:
    body = {
        "model": w.model or "bge-m3",
        "input": list(texts),
        "keep_alive": keep_alive,
        "truncate": True,
    }
    data = _post(w.url.rstrip("/") + "/api/embed", body, timeout)
    emb = data.get("embeddings")
    if not isinstance(emb, list) or len(emb) != len(texts):
        raise RuntimeError(f"{w.name}: bad embed response")
    arr = np.asarray(emb, dtype=np.float32)
    norms = np.clip(np.linalg.norm(arr, axis=1, keepdims=True), 1e-9, None)
    return (arr / norms).astype(np.float32)


def ollama_probe(w: Worker, timeout: float = 1.5) -> bool:
    try:
        with urllib.request.urlopen(w.url.rstrip("/") + "/api/version", timeout=timeout) as resp:
            return bool(resp.status == 200)
    except Exception:  # noqa: BLE001
        return False


# A foreign process holding this much VRAM owns the GPU (vLLM takes ~21 GiB);
# A small resident model (a speech recogniser, ~3 GiB) and the desktop compositor don't count.
FOREIGN_VRAM_MIB = 12 * 1024


def _run(argv: Sequence[str]) -> str:
    exe = shutil.which(argv[0])
    if not exe:
        raise FileNotFoundError(argv[0])
    return subprocess.run(
        [exe, *argv[1:]], capture_output=True, text=True, timeout=10, check=False
    ).stdout


def gpu_state(run: Callable[[Sequence[str]], str] = _run) -> dict[str, Any]:
    """Utilisation, per-process VRAM and GameMode — what ``nvidia_busy`` judges."""
    util = max(
        int(x)
        for x in run(
            ["nvidia-smi", "--query-gpu=utilization.gpu", "--format=csv,noheader,nounits"]
        ).split()
    )
    procs: list[tuple[str, int]] = []
    root = ET.fromstring(run(["nvidia-smi", "-q", "-x"]))
    for p in root.iter("process_info"):
        name = (p.findtext("process_name") or "").strip()
        mem = (p.findtext("used_memory") or "0").split()[0]
        procs.append((name, int(mem) if mem.isdigit() else 0))
    try:
        game = "is active" in run(["gamemoded", "-s"])
    except (OSError, subprocess.SubprocessError):
        game = False
    return {"util": util, "procs": procs, "game": game}


def nvidia_busy(
    threshold_pct: int = 20, state: Callable[[], dict[str, Any]] = gpu_state
) -> Callable[[Worker], bool]:
    """A ``gpu_busy`` check for ``night``/``idle`` workers (an NVIDIA GPU).

    Busy when a game runs (GameMode — a model loaded beside a game can crash
    the GPU driver), when a foreign process holds ``FOREIGN_VRAM_MIB`` (vLLM),
    or when the GPU works hard with no Ollama on it (someone else's job). Our own
    embedding load (Ollama on the GPU) never makes it busy — otherwise the pool
    would push itself off after its first round."""

    def busy(_w: Worker) -> bool:
        try:
            st = state()
        except Exception:  # noqa: BLE001 — can't tell → don't touch it
            return True
        if st["game"]:
            return True
        ours = any("ollama" in n.lower() for n, _ in st["procs"])
        foreign = max((m for n, m in st["procs"] if "ollama" not in n.lower()), default=0)
        if foreign >= FOREIGN_VRAM_MIB:
            return True
        return bool(st["util"] >= threshold_pct and not ours)

    return busy


def busy_unless_here(mesh: Any, busy: Callable[[Worker], bool]) -> Callable[[Worker], bool]:
    """``busy`` for this machine's workers. Another machine's GPU cannot be seen
    from here (its model server does not say whether a game runs), so it counts as
    busy, like any GPU whose state is not known."""

    def check(w: Worker) -> bool:
        urls = (w.url, *w.fallback_urls)
        return not mesh.is_here(w.node, urls, local=bool(w.attrs.get("local"))) or busy(w)

    return check


class PoolEmbedder:
    """Embed through the pool: one query on the best worker, bulk across all."""

    def __init__(
        self,
        pool: ComputePool[Any, Any],
        *,
        batch: int = 32,
        embed_fn: Callable[[Worker, Sequence[str]], Vecs] = ollama_embed,
    ) -> None:
        self.pool = pool
        self.batch = batch
        self._embed = embed_fn

    @classmethod
    def from_mesh(
        cls, mesh: Any = None, *, category: str = "embed", night: tuple[int, int] = (23, 7)
    ) -> PoolEmbedder:
        if mesh is None:
            from llm_gate.mesh import Mesh

            mesh = Mesh.load()
        pool: ComputePool[Any, Any] = ComputePool(
            workers_from_mesh(mesh, category),
            probe=ollama_probe,
            gpu_busy=busy_unless_here(mesh, nvidia_busy()),
            night=night,
        )
        return cls(pool)

    @property
    def available(self) -> bool:
        return self.pool.pick() is not None

    def embed_query(self, text: str) -> Vecs:
        """One question, on the latency path: an ``always`` worker (the local
        GPU, model kept resident) first; the other workers only if it fails."""
        out: Vecs = self.pool.call(
            lambda w, t: self._embed_query(w, t), [text], prefer=lambda w: w.when == ALWAYS
        )
        return np.asarray(out[0], dtype=np.float32)

    def _embed_query(self, w: Worker, texts: Sequence[str]) -> Vecs:
        if self._embed is ollama_embed:
            return ollama_embed(w, texts, timeout=QUERY_TIMEOUT_S, keep_alive=QUERY_KEEP_ALIVE)
        return self._embed(w, texts)

    def embed_many(
        self, texts: Sequence[str], *, stop: Callable[[], bool] = lambda: False
    ) -> list[Vecs | None]:
        """Per-batch results (``None`` = that batch could not be embedded)."""
        batches = [list(texts[i : i + self.batch]) for i in range(0, len(texts), self.batch)]
        return self.pool.map_batches(lambda w, b: self._embed(w, b), batches, stop=stop)


__all__ = [
    "FOREIGN_VRAM_MIB",
    "PoolEmbedder",
    "busy_unless_here",
    "gpu_state",
    "nvidia_busy",
    "ollama_embed",
    "ollama_probe",
]

# SPDX-License-Identifier: AGPL-3.0-or-later
"""When a disk, a GPU or a machine goes away in the middle of the work."""

from __future__ import annotations

import shutil
from pathlib import Path

from llm_gate.knowledge.compute_pool import ComputePool, Worker
from llm_gate.knowledge.knowledge import Knowledge


def _knowledge(tmp_path: Path, *roots: Path) -> Knowledge:
    cfg = {"enabled": True, "sources": {"docs": {"paths": [str(r) for r in roots]}}}
    return Knowledge(cfg, root=tmp_path / "rag")


def test_an_unmounted_source_keeps_its_passages(tmp_path):
    disk, home = tmp_path / "disk", tmp_path / "home"
    for d in (disk, home):
        d.mkdir()
        (d / "heron.md").write_text(f"The heron nests by the {d.name} pond.\n")
        (d / "old.md").write_text("An old page about a stork.\n")
    k = _knowledge(tmp_path, disk, home)
    k.index(k.sources[0], embed=False)
    (home / "old.md").unlink()

    # Unmounted: the mount point is an empty directory, or it is gone.
    shutil.rmtree(disk)
    disk.mkdir()
    assert k.index(k.sources[0], embed=False).files_removed == 1  # only home/old.md
    disk.rmdir()
    assert k.index(k.sources[0], embed=False).files_removed == 0
    paths = {h.path for h in k.search("heron pond", embed_query=False)}
    assert paths == {str(disk / "heron.md"), str(home / "heron.md")}

    # Back, with one file deleted: now that deletion counts.
    disk.mkdir()
    (disk / "heron.md").write_text("The heron nests by the disk pond.\n")
    assert k.index(k.sources[0], embed=False).files_removed == 1


def test_a_root_taken_out_of_the_configuration_leaves_the_index(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    for d in (a, b):
        d.mkdir()
        (d / "x.md").write_text("text about herons\n")
    k = _knowledge(tmp_path, a, b)
    k.index(k.sources[0], embed=False)
    k = _knowledge(tmp_path, a)
    assert k.index(k.sources[0], embed=False).files_removed == 1


def test_a_game_that_starts_during_bulk_embedding_gets_the_gpu():
    game = {"on": False}
    ran: list[str] = []
    clock = {"t": 0.0}

    def fn(w: Worker, b: int) -> int:
        ran.append(w.name)
        clock["t"] += 10.0
        game["on"] = len(ran) >= 3
        return b

    pool = ComputePool(
        [Worker("gaming-gpu", "gpu-box", "http://x", "m", when="idle")],
        probe=lambda _w: True,
        gpu_busy=lambda _w: game["on"],
        monotonic=lambda: clock["t"],
    )
    out = pool.map_batches(fn, list(range(20)))
    assert out[:3] == [0, 1, 2] and out[3:] == [None] * 17  # left for the next run

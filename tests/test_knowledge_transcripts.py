# SPDX-License-Identifier: AGPL-3.0-or-later
"""The ``transcripts`` source: files over the size limit are reported once per
run instead of skipped silently, and a day's transcripts.jsonl becomes passages
of consecutive segments with time and speaker kept."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import yaml

from llm_gate.config import PACKAGE_DEFAULTS
from llm_gate.knowledge.chunker import chunk_transcripts
from llm_gate.knowledge.knowledge import Knowledge
from llm_gate.knowledge.secrets import REDACTED
from llm_gate.knowledge.sources import SizeSkips, iter_files, load_sources
from llm_gate.knowledge.store import Store

CONFIGS = PACKAGE_DEFAULTS


class _NoEmbed:
    available = False
    batch = 32

    def embed_query(self, text: str) -> np.ndarray:
        raise RuntimeError("no worker")


def _segments(day: Path, rows: list[dict]) -> Path:
    day.mkdir(parents=True, exist_ok=True)
    p = day / "transcripts.jsonl"
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
    return p


def _row(hms: str, text: str, sim: float | None = 0.6, playing: bool = False) -> dict:
    return {
        "file": f"{hms.replace(':', '')}-0.flac",
        "ts": f"2026-12-22T{hms}.100+01:00",
        "text": text,
        "logprob": -0.2,
        "speaker_sim": sim,
        "playing": playing,
    }


def test_size_skips_are_counted_and_warned_once(tmp_path, caplog):
    root = tmp_path / "docs"
    root.mkdir()
    (root / "small.md").write_text("x\n")
    (root / "big.md").write_text("y" * 3000)
    (root / "bigger.md").write_text("z" * 5000)
    src = load_sources({"sources": {"d": {"paths": [str(root)], "max_kb": 2}}})[0]
    sk = SizeSkips()
    assert [p.name for _r, p in iter_files(src, skipped=sk)] == ["small.md"]
    assert sk.count == 2 and sk.largest == 5000 and sk.largest_path.endswith("bigger.md")
    k = Knowledge(
        {"enabled": True, "sources": {"d": {"paths": [str(root)], "max_kb": 2}}},
        store=Store(tmp_path / "rag", dim=8),
        embedder=_NoEmbed(),
        root=tmp_path / "rag",
    )
    with caplog.at_level(logging.WARNING, logger="llm_gate.knowledge"):
        st = k.index(k.sources[0], embed=False)
    assert st.files_too_big == 2 and st.files_indexed == 1
    warns = [r for r in caplog.records if "over the size limit" in r.getMessage()]
    assert len(warns) == 1 and "bigger.md" in warns[0].getMessage()


def test_transcripts_default_fits_a_days_file():
    cfg = yaml.safe_load((CONFIGS / "rag.yaml").read_text(encoding="utf-8"))
    src = cfg["sources"]["transcripts"]
    assert src["private"] is True and src["format"] == "transcripts"
    assert src["max_kb"] * 1024 >= 2 * 1024 * 1024  # a day is ~1.2 MB


def test_transcripts_become_timed_passages_with_speakers(tmp_path):
    rows = [
        _row("08:15:02", "włącz radio trójka"),
        _row("08:15:30", "dobrze", sim=0.1),
        _row("08:16:00", "reklama", sim=None, playing=True),
        _row("08:16:10", "", sim=0.9),  # empty: dropped
        _row("08:17:00", "token sk-ant-api03-AbCdEfGhIjKlMnOpQrStUvWxYz012345"),
        _row("09:00:00", "po przerwie", sim=0.5),
    ]  # > 10 min gap
    p = _segments(tmp_path / "transcripts" / "2026-12-22", rows)
    text = p.read_text() + "not json\n"
    chunks = chunk_transcripts(
        text,
        path=str(p),
        source="transcripts",
        private=True,
        label="transcripts/2026-12-22/transcripts.jsonl",
        owner_sim=0.45,
    )
    assert len(chunks) == 2
    a, b = chunks
    assert a.private and b.private and a.path == str(p)
    assert a.title.endswith("› 2026-12-22 08:15:02–08:17:00")
    assert a.text.splitlines()[:3] == [
        "08:15:02 [owner] włącz radio trójka",
        "08:15:30 [other] dobrze",
        "08:16:00 [media] reklama",
    ]
    assert "sk-ant" not in a.text and REDACTED in a.text
    assert (a.start, a.end) == (1, 5) and (b.start, b.end) == (6, 6)
    assert b.text == "09:00:00 [owner] po przerwie"


def test_transcripts_split_at_the_size_budget(tmp_path):
    rows = [_row(f"10:{m:02d}:00", "słowo " * 40) for m in range(30)]
    p = _segments(tmp_path / "transcripts" / "2026-12-22", rows)
    chunks = chunk_transcripts(
        p.read_text(), path=str(p), source="transcripts", private=True, max_chars=1000
    )
    assert len(chunks) > 5 and all(len(c.text) <= 1000 for c in chunks)
    assert sum(c.end - c.start + 1 for c in chunks) == 30  # every segment once


def test_a_big_transcript_day_is_indexed_privately(tmp_path):
    rows = [
        _row(f"{h:02d}:{m:02d}:00", "rozmowa o pogodzie " * 6)
        for h in range(8, 20)
        for m in range(0, 60, 2)
    ]
    p = _segments(tmp_path / "transcripts" / "2026-12-22", rows * 2)
    assert p.stat().st_size > 512 * 1024 / 8  # over the old limit scaled below
    cfg = yaml.safe_load((CONFIGS / "rag.yaml").read_text(encoding="utf-8"))
    tsrc = dict(
        cfg["sources"]["transcripts"],
        paths=[str(tmp_path / "transcripts")],
        enabled=True,
        max_age_days=0,
    )
    k = Knowledge(
        {"enabled": True, "sources": {"transcripts": tsrc}},
        store=Store(tmp_path / "rag", dim=8),
        embedder=_NoEmbed(),
        root=tmp_path / "rag",
    )
    st = k.index(k.sources[0], embed=False)
    assert st.files_indexed == 1 and st.files_too_big == 0 and st.chunks > 1
    hits = k.search("rozmowa o pogodzie", embed_query=False, include_private=False)
    assert hits == []
    hits = k.search("rozmowa o pogodzie", embed_query=False)
    assert hits and hits[0].private and hits[0].source == "transcripts"
    assert Path(hits[0].path).parent.name == "2026-12-22"  # day_review counts days so

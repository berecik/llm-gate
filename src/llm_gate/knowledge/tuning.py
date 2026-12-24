# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tuning the knowledge base's search from test questions.

* :func:`sample_test_chunks` picks random shareable chunks; a model (any model
  you trust with them) writes one question per chunk that the chunk answers.
* :func:`save_questions` keeps those questions in ``<rag>/eval/questions.jsonl``
  (``question``, ``path``, ``start``, ``end``; at most ``cap``). An answer is
  ``{"fragment": <index into the sampled chunks>, "question": "..."}``; the
  Polish key ``pytanie`` is accepted too.
* :func:`tune` measures MRR@10 / hit@5 over the stored questions for a small
  grid of fusion weights and keeps the best in ``<rag>/tuning.json`` only when
  it beats the current setting (plus a cosine floor that passes 90 % of the
  correct hits, bounded). ``llm-gate-rag tune`` runs it. When a question gets
  no vector (no embedding worker answered), nothing is measured or changed.

``llm-gate-rag code-eval --rebuild`` writes code questions built locally from
doc comments, in the same format.
"""

from __future__ import annotations

import json
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any


def _jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.is_file():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def sample_test_chunks(
    store: Any,
    n: int,
    *,
    sources: Sequence[str] = ("dev", "system"),
    rng: random.Random | None = None,
) -> list[dict[str, Any]]:
    rng = rng or random.Random()
    rows = store.db.execute(
        "SELECT id, source, path, start, end_, title, text FROM chunks WHERE private=0 "
        f"AND source IN ({','.join('?' * len(sources))}) AND length(text) > 400 "
        "ORDER BY random() LIMIT ?",
        [*sources, n * 3],
    ).fetchall()
    rng.shuffle(rows)
    return [
        {
            "id": int(r[0]),
            "source": r[1],
            "path": r[2],
            "start": int(r[3] or 0),
            "end": int(r[4] or 0),
            "title": r[5],
            "text": str(r[6])[:900],
        }
        for r in rows[:n]
    ]


def save_questions(
    root: Path, tests: Sequence[dict[str, Any]], answers: Sequence[Any], cap: int = 300
) -> int:
    path = root / "eval" / "questions.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    have = _jsonl(path)
    seen = {str(q.get("question", "")).lower() for q in have}
    added = 0
    for a in answers:
        if not isinstance(a, dict):
            continue
        k = a.get("fragment")
        q = str(a.get("question") or a.get("pytanie") or "").strip()
        if not isinstance(k, int) or not 0 <= k < len(tests) or not q or q.lower() in seen:
            continue
        t = tests[k]
        have.append({"question": q, "path": t["path"], "start": t["start"], "end": t["end"]})
        seen.add(q.lower())
        added += 1
    have = have[-cap:]
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in have), encoding="utf-8"
    )
    return added


def tune(
    knowledge: Any,
    *,
    grid: Sequence[tuple[float, float]] = (
        (1.0, 1.0),
        (1.5, 1.0),
        (1.0, 0.5),
        (2.0, 1.0),
        (1.0, 1.5),
        (0.7, 1.0),
    ),
    min_improvement: float = 0.01,
) -> dict[str, Any]:
    """Measure MRR@10 / hit@5 on the stored questions for each fusion weighting;
    keep the best (and a cosine floor that passes 90 % of correct hits) only
    when it beats the current setting. Without a vector for every question
    nothing is measured: a search on the words alone says nothing about the
    weights, and the stored ones stay as they are."""
    qs = _jsonl(knowledge.root / "eval" / "questions.jsonl")
    if len(qs) < 10:
        return {"questions": len(qs), "note": "too few test questions (at least 10)"}
    vecs = []
    for q in qs:
        try:
            vecs.append(knowledge.embedder.embed_query(str(q["question"])))
        except Exception:  # noqa: BLE001
            vecs.append(None)
    if missing := sum(v is None for v in vecs):
        return {
            "questions": len(qs),
            "without_vector": missing,
            "tuned": None,
            "note": f"skipped: {missing} of {len(qs)} questions could not be embedded; "
            "the stored weights are unchanged",
        }
    cur = knowledge.search_params()

    def evaluate(w_vec: float, w_fts: float) -> tuple[float, float, list[float]]:
        mrr = hit5 = 0.0
        coss: list[float] = []
        for q, v in zip(qs, vecs, strict=True):
            hits = knowledge.store.search(
                str(q["question"]), v, top_k=10, w_vec=w_vec, w_fts=w_fts, include_private=False
            )
            for rank, h in enumerate(hits, 1):
                if h.path == q["path"] and h.start <= int(q["end"]) and h.end >= int(q["start"]):
                    mrr += 1.0 / rank
                    hit5 += 1.0 if rank <= 5 else 0.0
                    if h.cos is not None:
                        coss.append(h.cos)
                    break
        n = float(len(qs))
        return mrr / n, hit5 / n, coss

    base_mrr, base_hit5, _ = evaluate(float(cur["w_vec"]), float(cur["w_fts"]))
    best = (base_mrr, float(cur["w_vec"]), float(cur["w_fts"]))
    results = {}
    for w_vec, w_fts in grid:
        mrr, _h, _c = evaluate(w_vec, w_fts)
        results[f"{w_vec}/{w_fts}"] = round(mrr, 4)
        if mrr > best[0] + min_improvement:
            best = (mrr, w_vec, w_fts)
    _m, _h, coss = evaluate(best[1], best[2])
    out: dict[str, Any] = {
        "questions": len(qs),
        "without_vector": 0,
        "mrr_before": round(base_mrr, 4),
        "hit5_before": round(base_hit5, 4),
        "grid": results,
    }
    changed = (best[1], best[2]) != (float(cur["w_vec"]), float(cur["w_fts"]))
    tuned: dict[str, float] = {"w_vec": best[1], "w_fts": best[2]}
    if len(coss) >= 10:
        floor = sorted(coss)[max(0, int(len(coss) * 0.1) - 1)]
        tuned["min_cos"] = round(min(0.65, max(0.30, floor - 0.02)), 3)
        changed = changed or abs(tuned["min_cos"] - float(cur["min_cos"])) > 0.01
    if changed:
        (knowledge.root / "tuning.json").write_text(json.dumps(tuned), encoding="utf-8")
    out.update({"mrr_after": round(best[0], 4), "tuned": tuned if changed else None})
    return out


__all__ = ["sample_test_chunks", "save_questions", "tune"]

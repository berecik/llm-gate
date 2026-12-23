# SPDX-License-Identifier: AGPL-3.0-or-later
"""Local retrieval test for code — built without sending code anywhere.

For a sample of documented definitions in the indexed repositories, the query
is the definition's doc comment / docstring (first sentence) and the target is
the definition's file and signature line. Questions are written in the format of
``<rag>/eval/questions.jsonl`` (``question``, ``path``, ``start``, ``end``) plus
``lang``, to ``<rag>/eval/code-questions.jsonl``, so the nightly tuner can use
them as they are. :func:`evaluate` reports recall@5 and MRR@10 per language.

Caveat: the docstring is also inside its target chunk, so the keyword ranker
gets help; the numbers compare chunkings and weights, they are not absolute.
"""

from __future__ import annotations

import json
import random
import re
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

from llm_gate.knowledge.code_chunker import find_defs, language_of

MIN_WORDS = 5
_COMMENT = re.compile(r"^\s*(#|//|/\*|\*|@)")
_PY_DOC = re.compile(r'^\s*[rRuU]?("""|\'\'\')\s*(.*?)(?:\1|$)', re.DOTALL)
_MARK = re.compile(r"^(///?|/\*\*?|\*/?|#)\s?")


def _first_sentence(doc: str) -> str:
    doc = doc.strip()
    if not doc:
        return ""
    doc = re.split(r"(?<=[.!?])\s|\n\s*\n", doc)[0]
    return " ".join(doc.split())[:200]


def doc_of(lines: list[str], start: int, sig: int, lang: str) -> str:
    """The doc text of a definition whose block starts at ``start`` and whose
    signature is line ``sig`` (both 0-based)."""
    if lang == "python":
        j = sig
        while j < len(lines) and not lines[j].rstrip().endswith(":"):
            j += 1
        m = _PY_DOC.match("\n".join(lines[j + 1 : j + 12]))
        return _first_sentence(m.group(2)) if m else ""
    parts = [
        _MARK.sub("", lines[k].strip())
        for k in range(start, sig)
        if not lines[k].strip().startswith(("@", "#["))
    ]
    return _first_sentence(" ".join(parts))


def questions_for_file(path: Path, text: str) -> list[dict[str, Any]]:
    lang = language_of(path)
    if not lang:
        return []
    lines = [ln.rstrip() for ln in text.replace("\r\n", "\n").split("\n")]
    out: list[dict[str, Any]] = []
    for d in [x for top in find_defs(lines, lang) for x in (top, *top.children)]:
        sig = d.start
        while sig < len(lines) and (not lines[sig].strip() or _COMMENT.match(lines[sig])):
            sig += 1
        doc = doc_of(lines, d.start, sig, lang)
        if len(doc.split()) >= MIN_WORDS:
            out.append(
                {
                    "question": doc,
                    "path": str(path),
                    "start": sig + 1,
                    "end": sig + 1,
                    "lang": lang,
                    "symbol": d.name,
                }
            )
    return out


def build(files: Iterable[Path], *, per_lang: int = 60, seed: int = 23) -> list[dict[str, Any]]:
    """Sample up to ``per_lang`` documented definitions per language."""
    by: dict[str, list[dict[str, Any]]] = {}
    for p in files:
        try:
            text = p.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        for q in questions_for_file(p, text):
            by.setdefault(q["lang"], []).append(q)
    rnd = random.Random(seed)
    out: list[dict[str, Any]] = []
    for lang in sorted(by):
        items = by[lang]
        rnd.shuffle(items)
        out.extend(items[:per_lang])
    return out


def evaluate(
    qs: list[dict[str, Any]], search: Callable[[str], list[Any]]
) -> dict[str, dict[str, float]]:
    """recall@5 and MRR@10 per language (and ``ALL``); ``search(question)``
    returns hits with ``path``, ``start`` and ``end``."""
    acc: dict[str, list[float]] = {}
    for q in qs:
        rank = None
        for r, h in enumerate(search(str(q["question"]))[:10]):
            if h.path == q["path"] and h.start <= int(q["end"]) and h.end >= int(q["start"]):
                rank = r
                break
        for key in (str(q.get("lang", "")), "ALL"):
            a = acc.setdefault(key, [0.0, 0.0, 0.0])
            a[0] += 1.0 if rank is not None and rank < 5 else 0.0
            a[1] += 0.0 if rank is None else 1.0 / (rank + 1)
            a[2] += 1.0
    return {
        k: {"n": int(v[2]), "recall@5": round(v[0] / v[2], 3), "mrr@10": round(v[1] / v[2], 3)}
        for k, v in sorted(acc.items())
    }


def write(qs: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in qs), encoding="utf-8")
    tmp.replace(path)


__all__ = ["build", "doc_of", "evaluate", "questions_for_file", "write"]

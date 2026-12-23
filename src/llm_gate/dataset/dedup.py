# SPDX-License-Identifier: AGPL-3.0-or-later
"""Near-duplicate removal: MinHash over the words of an example's target.

Project skeletons and everything generated from them would otherwise dominate a
personal data set. Estimated Jaccard similarity of 4-word shingles, candidates
from banded signatures; deterministic, numpy only.
"""

from __future__ import annotations

import re
import zlib
from collections.abc import Sequence

import numpy as np
import numpy.typing as npt

PERMUTATIONS = 64
BANDS = 16
SHINGLE = 4
_PRIME = (1 << 31) - 1
_WORD = re.compile(r"\w+|[^\s\w]")


def shingles(text: str) -> npt.NDArray[np.int64]:
    words = _WORD.findall(text)
    n = max(1, len(words) - SHINGLE + 1)
    grams = {zlib.crc32(" ".join(words[i : i + SHINGLE]).encode()) % _PRIME for i in range(n)}
    return np.fromiter(sorted(grams), dtype=np.int64)


def signatures(texts: Sequence[str]) -> npt.NDArray[np.int64]:
    rng = np.random.default_rng(1)
    a = rng.integers(1, _PRIME, PERMUTATIONS, dtype=np.int64)
    b = rng.integers(0, _PRIME, PERMUTATIONS, dtype=np.int64)
    out = np.empty((len(texts), PERMUTATIONS), dtype=np.int64)
    for i, t in enumerate(texts):
        s = shingles(t)
        # a and s are below 2**31, so a*s + b stays below 2**63
        out[i] = ((s[:, None] * a[None, :] + b[None, :]) % _PRIME).min(axis=0)
    return out


def near_duplicates(texts: Sequence[str], threshold: float) -> dict[int, int]:
    """``index → index of the earlier text it repeats``; keep the first of a group,
    so callers order texts by preference."""
    if not texts:
        return {}
    sig = signatures(texts)
    rows = PERMUTATIONS // BANDS
    buckets: dict[tuple[int, bytes], list[int]] = {}
    out: dict[int, int] = {}
    for i in range(len(texts)):
        keys = [(b, sig[i, b * rows : (b + 1) * rows].tobytes()) for b in range(BANDS)]
        candidates = sorted({j for k in keys for j in buckets.get(k, ())})
        if candidates:
            same = (sig[candidates] == sig[i]).mean(axis=1)
            best = int(same.argmax())
            if same[best] >= threshold:
                out[i] = candidates[best]
                continue
        for k in keys:
            buckets.setdefault(k, []).append(i)
    return out


__all__ = ["near_duplicates", "signatures"]

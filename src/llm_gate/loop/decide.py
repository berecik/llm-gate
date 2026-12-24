# SPDX-License-Identifier: AGPL-3.0-or-later
"""Is the candidate better than the current model? A pure function of the results.

Both models did the same tasks the same number of times. The score of a task is its
mean over the repeats; what counts is the difference per task, and the bootstrap
draws tasks, not attempts: the repeats of one task are not independent evidence.
When the data cannot tell, the answer is to keep the current model.
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from typing import Any

PROMOTE, KEEP = "promote", "keep"
MIN_TASKS = 20  # fewer say nothing
DRAWS = 4000


@dataclass(frozen=True)
class Rule:
    margin: float = 0.03
    confidence: float = 0.95  # one-sided
    tool_call_margin: float = 0.01
    max_lost: float = 0.02  # share of attempts the harness or the server may lose


@dataclass(frozen=True)
class Item:
    """One attempt at one task."""

    score: float
    primary: bool = True  # counts for the decision (test-based)
    tools: bool = False  # cannot be done without a tool call
    calls: int = 0
    invalid: int = 0
    error: bool = False  # lost by the harness or the server, no word about the model


#: One pass over the tasks: task id → attempt.
Repeat = Mapping[str, Item]


@dataclass(frozen=True)
class Decision:
    verdict: str  # promote | keep
    # better | worse | too_small | cannot_tell | tool_calls | not_comparable | incomplete
    reason: str
    tasks: int = 0
    repeats: int = 0
    candidate: float = 0.0  # mean score of the primary tasks
    current: float = 0.0
    gain: float = 0.0
    low: float = 0.0  # one-sided bounds at Rule.confidence
    high: float = 0.0
    detectable: float = 0.0  # a true gain this large is found four times in five
    confidence: float = 0.95
    invalid_candidate: float = 0.0  # share of malformed tool calls
    invalid_current: float = 0.0
    invalid_rise_high: float = 0.0  # upper bound of the rise
    silent_candidate: float = 0.0  # tasks per repeat without any valid call that need one
    silent_current: float = 0.0

    def to_json(self) -> dict[str, Any]:
        return {k: round(v, 4) if isinstance(v, float) else v for k, v in asdict(self).items()}


def _same_tasks(arms: Sequence[Repeat]) -> bool:
    kinds = [{k: (i.primary, i.tools) for k, i in r.items()} for r in arms]
    return all(k == kinds[0] for k in kinds)


def _bounds(draws: list[float], confidence: float) -> tuple[float, float]:
    draws.sort()
    cut = int((1 - confidence) * len(draws))
    return draws[cut], draws[-1 - cut]


def _rate(rows: Sequence[tuple[int, int, int, int]]) -> tuple[float, float]:
    invalid_c, calls_c, invalid_b, calls_b = (sum(r[i] for r in rows) for i in range(4))
    return invalid_c / calls_c if calls_c else 0.0, invalid_b / calls_b if calls_b else 0.0


def incomplete(repeat: Repeat, rule: Rule | None = None) -> bool:
    """Did the server or the harness lose too many attempts of this repeat?"""
    lost = sum(i.error for i in repeat.values())
    return lost > (rule or Rule()).max_lost * len(repeat)


def _worst(arm: Sequence[Repeat], **lost: Any) -> list[Repeat]:
    return [{k: replace(i, **lost) if i.error else i for k, i in r.items()} for r in arm]


def _silent(arm: Sequence[Repeat]) -> float:
    quiet = sum(i.tools and i.calls <= i.invalid for r in arm for i in r.values())
    return quiet / len(arm)


def decide(
    candidate: Sequence[Repeat], current: Sequence[Repeat], rule: Rule | None = None
) -> Decision:
    """What was lost counts as the worst case for the candidate: its own lost attempts
    as failed, those of the current model as passed and without a malformed call."""
    rule = rule or Rule()
    n = len(candidate)
    same = _same_tasks([*candidate, *current])
    too_many = any(incomplete(r, rule) for r in (*candidate, *current))
    candidate = _worst(candidate, score=0.0)
    current = _worst(current, score=1.0, tools=False, invalid=0)
    arms = [*candidate, *current]
    if not n or n != len(current) or not same:
        return Decision(KEEP, "not_comparable", repeats=n)
    ids = sorted(k for k, i in arms[0].items() if i.primary)
    if len(ids) < MIN_TASKS or too_many:
        reason = "incomplete" if too_many else "not_comparable"
        return Decision(KEEP, reason, tasks=len(ids), repeats=n)

    def mean(arm: Sequence[Repeat], task: str) -> float:
        return statistics.fmean(r[task].score for r in arm)

    rng = random.Random(0)  # the same data always give the same answer
    diffs = [mean(candidate, t) - mean(current, t) for t in ids]
    gain = statistics.fmean(diffs)
    low, high = _bounds(
        [statistics.fmean(rng.choices(diffs, k=len(ids))) for _ in range(DRAWS)], rule.confidence
    )
    calls = [
        (
            sum(r[t].invalid for r in candidate),
            sum(r[t].calls for r in candidate),
            sum(r[t].invalid for r in current),
            sum(r[t].calls for r in current),
        )
        for t in sorted(arms[0])
        if any(r[t].calls for r in arms)
    ]
    rise_high = 0.0
    if calls:
        drawn = (_rate(rng.choices(calls, k=len(calls))) for _ in range(DRAWS))
        rise_high = _bounds([c - b for c, b in drawn], rule.confidence)[1]
    invalid_c, invalid_b = _rate(calls)
    silent_c, silent_b = _silent(candidate), _silent(current)
    z = statistics.NormalDist().inv_cdf
    error = statistics.stdev(diffs) / math.sqrt(len(ids))
    if high < 0:
        reason = "worse"
    elif high < rule.margin:
        reason = "too_small"
    elif low <= 0:
        reason = "cannot_tell"
    elif gain < rule.margin:
        reason = "too_small"
    elif rise_high > rule.tool_call_margin or silent_c > silent_b:
        reason = "tool_calls"
    else:
        reason = "better"
    return Decision(
        PROMOTE if reason == "better" else KEEP,
        reason,
        tasks=len(ids),
        repeats=n,
        candidate=statistics.fmean(mean(candidate, t) for t in ids),
        current=statistics.fmean(mean(current, t) for t in ids),
        gain=gain,
        low=low,
        high=high,
        detectable=(z(rule.confidence) + z(0.8)) * error,
        confidence=rule.confidence,
        invalid_candidate=invalid_c,
        invalid_current=invalid_b,
        invalid_rise_high=rise_high,
        silent_candidate=silent_c,
        silent_current=silent_b,
    )


def hopeless(candidate: Repeat, current: Repeat, rule: Rule | None = None) -> bool:
    """After the first repeat: is even the upper bound below the margin? It can only
    end a measurement early with "keep", never with "promote", so it does not make
    a false "better" any more likely."""
    rule = rule or Rule()
    d = decide([candidate], [current], rule)
    return d.reason not in ("not_comparable", "incomplete") and d.high < rule.margin


def sentence(d: Decision) -> str:
    """The decision in one plain sentence."""

    def pts(x: float) -> str:
        return f"{100 * x:+.1f}"

    level = f"{100 * (2 * d.confidence - 1):.0f} %"
    measured = (
        f"the measured gain is {pts(d.gain)} points ({level} interval {pts(d.low)} to "
        f"{pts(d.high)}, {d.tasks} tasks, {d.repeats} repeats)"
    )
    return {
        "better": f"Better: {measured}, and tool calls are no worse.",
        "worse": f"Worse: {measured}.",
        "too_small": f"Too small to matter: {measured}, below the margin that was set.",
        "cannot_tell": (
            f"Cannot tell: {measured}, and a set of this size misses a true gain of less than "
            f"about {100 * d.detectable:.0f} points more than one time in five, so the current "
            "model stays."
        ),
        "tool_calls": (
            f"Not taken: {measured}, but tool calls may have become worse (malformed "
            f"{100 * d.invalid_candidate:.1f} % against {100 * d.invalid_current:.1f} %)."
        ),
        "not_comparable": (
            "No decision: the two models were not measured on the same tasks, or on too few."
        ),
        "incomplete": "No decision: too many attempts were lost by the server or the harness.",
    }[d.reason]

# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm_gate.loop.decide``: when a candidate counts as better."""

from __future__ import annotations

import random
from dataclasses import replace
from typing import Any

import pytest

from llm_gate.loop import decide as module
from llm_gate.loop.decide import Item, Rule, decide, hopeless, incomplete, sentence


def arm(rate: float, n: int = 160, repeats: int = 3, seed: int = 0, **kw: Any) -> list[Any]:
    """Tasks of differing difficulty; the same ones for both models."""
    hard = random.Random(5)
    level = {f"t{i}": hard.random() for i in range(n)}
    rng = random.Random(seed)
    return [
        {
            k: Item(float(rng.random() < min(1, max(0, rate + (v - 0.5) * 0.6))), calls=4, **kw)
            for k, v in level.items()
        }
        for _ in range(repeats)
    ]


def test_a_clear_gain_is_promoted_and_the_same_data_always_say_the_same() -> None:
    d = decide(arm(0.75, seed=1), arm(0.5, seed=2))
    assert (d.verdict, d.reason) == ("promote", "better")
    assert d.low > 0 and d.gain == pytest.approx(d.candidate - d.current)
    assert d == decide(arm(0.75, seed=1), arm(0.5, seed=2))
    assert "Better" in sentence(d)


def test_no_difference_is_cannot_tell_and_says_what_it_could_have_missed() -> None:
    d = decide(arm(0.52, seed=1), arm(0.5, seed=2))
    assert (d.verdict, d.reason) == ("keep", "cannot_tell")
    text = sentence(d)
    assert text.startswith("Cannot tell:") and text.count(". ") == 0
    for part in (f"{100 * d.low:+.1f} to {100 * d.high:+.1f}", "160 tasks", "90 % interval"):
        assert part in text
    assert f"less than about {100 * d.detectable:.0f} points" in text and d.detectable > 0


def test_the_same_model_is_rarely_better() -> None:
    wrong = sum(
        decide(arm(0.5, 80, 1, seed=2 * i), arm(0.5, 80, 1, seed=2 * i + 1)).verdict == "promote"
        for i in range(30)
    )
    assert wrong <= 5  # 5 % expected


def test_worse_and_too_small() -> None:
    assert decide(arm(0.4, seed=1), arm(0.7, seed=2)).reason == "worse"
    a, b = arm(0.6, seed=1), arm(0.5, seed=2)
    assert decide(a, b).reason == "better"
    assert decide(a, b, Rule(margin=0.5)).reason == "too_small"


def test_worse_tool_calls_stop_a_better_score() -> None:
    good, base = arm(0.8, seed=1), arm(0.5, seed=2)
    bad = [{k: replace(i, invalid=1) if k < "t3" else i for k, i in r.items()} for r in good]
    d = decide(bad, base)
    assert (d.verdict, d.reason) == ("keep", "tool_calls") and d.invalid_candidate > 0.05
    # A model that no longer calls a tool where the task needs one.
    need = [{k: replace(i, tools=True) for k, i in r.items()} for r in base]
    mute = [{k: replace(i, tools=True, calls=4 * (k != "t1")) for k, i in r.items()} for r in good]
    assert decide(mute, need).reason == "tool_calls"
    assert decide(need, need).reason != "tool_calls"


def test_what_cannot_be_compared() -> None:
    a, b = arm(0.9, seed=1), arm(0.1, seed=2)
    assert decide([], []).reason == "not_comparable"
    assert decide(a, b[:2]).reason == "not_comparable"
    assert decide([{k: v for k, v in r.items() if k != "t1"} for r in a], b).reason == (
        "not_comparable"
    )
    assert decide(arm(0.9, n=19), arm(0.1, n=19)).reason == "not_comparable"
    lost = [{k: replace(i, error=k < "t2") for k, i in r.items()} for r in b]
    d = decide(a, lost)
    assert (d.verdict, d.reason) == ("keep", "incomplete") and "lost" in sentence(d)
    assert not hopeless(lost[0], a[0])
    # Tasks judged by similarity are measured, but do not decide.
    soft = [{**r, **{f"s{i}": Item(0.0, primary=False) for i in range(99)}} for r in a]
    base = [{**r, **{f"s{i}": Item(1.0, primary=False) for i in range(99)}} for r in b]
    assert decide(soft, base).reason == "better"


def test_an_early_end_can_only_reject() -> None:
    assert hopeless(arm(0.3, seed=1)[0], arm(0.7, seed=2)[0])
    assert not hopeless(arm(0.9, seed=1)[0], arm(0.3, seed=2)[0])
    assert not hopeless(arm(0.55, seed=1)[0], arm(0.5, seed=2)[0])
    assert not hopeless(arm(0.1, 5)[0], arm(0.9, 5)[0])  # nothing to go by


def test_what_was_lost_counts_against_the_candidate() -> None:
    def runs(score: float, lost: int = 0) -> list[Any]:
        one = {
            f"t{i:03}": Item(score * (i >= lost), error=i < lost, tools=True) for i in range(100)
        }
        return [{k: replace(i, calls=0 if i.error else 2) for k, i in one.items()}] * 3

    # One model, all passed; the current one lost some of its attempts.
    d = decide(runs(1.0), runs(1.0, lost=2))
    assert (d.verdict, d.gain, d.current) == ("keep", 0.0, 1.0)
    d = decide(runs(1.0, lost=2), runs(1.0))
    assert d.gain == pytest.approx(-0.02)
    # A lost attempt of the current model is no silent one either.
    assert d.silent_candidate == 2 and decide(runs(1.0), runs(1.0, lost=2)).silent_current == 0
    assert not incomplete(runs(1.0, lost=2)[0]) and incomplete(runs(1.0, lost=3)[0])
    assert decide(runs(1.0), runs(0.0, lost=3)).reason == "incomplete"
    assert decide(runs(1.0), runs(0.0, lost=3), Rule(max_lost=0.03)).reason == "better"


@pytest.mark.parametrize("lost", [(0, 0), (2, 0), (0, 2), (2, 2)])
def test_equal_models_are_promoted_no_more_often_than_the_level_says(
    lost: tuple[int, int], monkeypatch: pytest.MonkeyPatch
) -> None:
    """As many attempts lost as the rule allows, on either side."""
    monkeypatch.setattr(module, "DRAWS", 300)

    def once(seed: int) -> bool:
        rng = random.Random(seed)
        level = [rng.choice([0, 0, 1, 1, 0.5]) for _ in range(100)]

        def arm(gone: int) -> list[Any]:
            out = []
            for _ in range(3):
                away = set(rng.sample(range(100), gone))
                out.append(
                    {
                        f"t{i:03}": Item(float(i not in away and rng.random() < p), error=i in away)
                        for i, p in enumerate(level)
                    }
                )
            return out

        return decide(arm(lost[0]), arm(lost[1])).verdict == "promote"

    assert sum(map(once, range(300))) <= 15  # 5 %

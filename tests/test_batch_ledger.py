# SPDX-License-Identifier: AGPL-3.0-or-later
"""A batch in the spend ledger: booked at its worst case, corrected once on the same day."""

from __future__ import annotations

import json
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from llm_gate.gateway.batch_check import BatchLimits, check_batch
from llm_gate.gateway.batch_state import BatchState
from llm_gate.routing.cloud_budget import HOLD_TTL_S, NIGHT, CloudBudget

MODEL = "claude-opus-5-5"
# At half price: $0.20.
USED = {"input_tokens": 50_000, "output_tokens": 10_000}
FIRST, SECOND = datetime(2026, 12, 3, 2), datetime(2026, 12, 4, 2)


class Ledger:
    def __init__(self, folder: Path, **caps: float) -> None:
        self.now = FIRST
        self.budget = CloudBudget(
            folder / "spend.jsonl", clock=lambda: self.now, daily_caps={NIGHT: 5.0, **caps}
        )

    def hold(self, usd: float = 1.0, ref: str = "r1") -> str | None:
        return self.budget.reserve(NIGHT, usd, book=MODEL, ref=ref, batch=True)

    def book(self, usd: float = 1.0, ref: str = "r1") -> None:
        key = self.hold(usd, ref)
        assert key
        self.budget.charge(key)

    def settle(self, usage: Any = USED, ref: str = "r1") -> float | None:
        return self.budget.settle(ref, NIGHT, MODEL, usage)

    def rows(self) -> list[dict[str, Any]]:
        path = self.budget.path
        return [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []


@pytest.fixture
def ledger(tmp_path: Path) -> Ledger:
    return Ledger(tmp_path)


def later(monkeypatch: pytest.MonkeyPatch) -> None:
    """More time goes by than a reservation lives."""
    real = time.time
    monkeypatch.setattr(time, "time", lambda: real() + HOLD_TTL_S + 1)


def test_a_batch_is_booked_at_its_worst_case_and_corrected_on_the_same_day(ledger: Ledger) -> None:
    ledger.book(1.0)
    assert ledger.budget.today_spent(NIGHT) == 1.0
    ledger.now = SECOND
    assert ledger.settle() == pytest.approx(0.2)
    assert ledger.budget.today_spent(NIGHT) == 0
    assert ledger.budget.spent_since(FIRST, purpose=NIGHT) == pytest.approx(0.2)
    booking, correction = ledger.rows()
    assert (booking["ref"], booking["batch"], booking["unsettled"]) == ("r1", True, True)
    assert (correction["settles"], correction["ts"]) == ("r1", booking["ts"])
    assert correction["usd"] == pytest.approx(-0.8)
    assert (correction["input_tokens"], correction["output_tokens"]) == (50_000, 10_000)


def test_a_booking_does_not_expire(ledger: Ledger, monkeypatch: pytest.MonkeyPatch) -> None:
    ledger.book(1.0)
    later(monkeypatch)
    assert ledger.budget.held() == 0
    assert ledger.budget.today_spent(NIGHT) == 1.0
    assert len(ledger.rows()) == 1


def test_a_second_settle_changes_nothing_and_says_the_first_cost(ledger: Ledger) -> None:
    ledger.book()
    ledger.settle()
    before = ledger.rows()
    assert ledger.settle({"input_tokens": 1}) == pytest.approx(0.2)
    assert ledger.rows() == before


def test_two_that_settle_at_once_write_one_correction(ledger: Ledger) -> None:
    ledger.book()
    with ThreadPoolExecutor(4) as pool:
        costs = list(pool.map(lambda _: ledger.settle(), range(8)))
    assert costs == pytest.approx([0.2] * 8)
    assert [r.get("settles") for r in ledger.rows()] == [None, "r1"]


def test_a_batch_that_is_never_settled_keeps_its_worst_case(ledger: Ledger) -> None:
    ledger.book(1.0, "r1")
    ledger.book(2.0, "r2")
    ledger.settle(ref="r2")
    assert ledger.budget.today_spent(NIGHT) == pytest.approx(1.0 + 0.2)


def test_a_hold_that_is_still_there_is_booked_first(
    ledger: Ledger, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger.hold(1.0)
    ledger.settle()
    assert [r["usd"] for r in ledger.rows()] == pytest.approx([1.0, -0.8])
    later(monkeypatch)
    assert ledger.budget.held() == 0
    assert len(ledger.rows()) == 2


def test_the_hold_of_a_dead_process_is_booked_with_its_ref(
    ledger: Ledger, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger.hold(1.0)
    later(monkeypatch)
    ledger.budget.held()
    assert [(r["ref"], r["batch"], r["usd"]) for r in ledger.rows()] == [("r1", True, 1.0)]
    assert ledger.settle() == pytest.approx(0.2)


def test_a_process_that_dies_between_the_row_and_the_hold_books_once(
    ledger: Ledger, monkeypatch: pytest.MonkeyPatch
) -> None:
    ledger.hold(1.0)
    holds = ledger.budget.path.with_name("spend.jsonl.holds")
    before = holds.read_text()
    key = next(iter(json.loads(before)))  # put back below, as a crash would leave it
    ledger.budget.charge(key)
    holds.write_text(before)
    later(monkeypatch)
    ledger.budget.held()
    assert len(ledger.rows()) == 1


def test_without_a_booking_the_real_cost_is_written_and_no_credit(ledger: Ledger) -> None:
    assert ledger.settle() == pytest.approx(0.2)
    assert [r["usd"] for r in ledger.rows()] == pytest.approx([0.2])
    assert ledger.settle() == pytest.approx(0.2)
    assert len(ledger.rows()) == 1


def test_a_correction_after_the_month_has_ended_belongs_to_the_month_before(
    ledger: Ledger,
) -> None:
    ledger.now = datetime(2026, 12, 31, 23)
    ledger.book(1.0)
    ledger.now = datetime(2027, 1, 1, 1)
    ledger.settle()
    assert ledger.budget.month_spent() == 0
    assert ledger.budget.spent_since(datetime(2026, 12, 1)) == pytest.approx(0.2)


def test_a_batch_without_a_result_is_settled_at_nothing(ledger: Ledger) -> None:
    ledger.book(1.0)
    assert ledger.settle({}) == 0
    assert ledger.budget.today_spent(NIGHT) == 0


def test_the_usage_of_a_refusal_counts_although_it_may_be_free(ledger: Ledger) -> None:
    ledger.book(1.0)
    assert ledger.settle({"input_tokens": 50_000, "output_tokens": 0}) == pytest.approx(0.1)


def test_a_ledger_that_cannot_be_read_is_not_settled(ledger: Ledger) -> None:
    ledger.book(1.0)
    good = ledger.budget.path.read_bytes()
    ledger.budget.path.write_bytes(good + b"\xff\n")
    assert ledger.settle() is None
    assert ledger.budget.path.read_bytes() == good + b"\xff\n"


def test_the_daily_cap_refuses_a_booking_that_would_pass_it(tmp_path: Path) -> None:
    ledger = Ledger(tmp_path, night=0.6)
    assert ledger.hold(0.69) is None
    assert ledger.rows() == [] and ledger.budget.held() == 0
    ledger.book(0.4, "r2")
    assert ledger.hold(0.4, "r3") is None


def test_the_worst_case_of_a_checked_batch_is_priced_as_a_batch(ledger: Ledger) -> None:
    params = {
        "model": MODEL,
        "max_tokens": 16_000,
        "messages": [{"role": "user", "content": "a"}],
    }
    body = {"requests": [{"custom_id": "one", "params": params}], "shareable": ["one"]}
    checked = check_batch(body, BatchLimits(models=(MODEL,)))
    usd = ledger.budget.cost(MODEL, checked.worst_case(), batch=True)
    assert usd == pytest.approx((checked.input_tokens * 4 + 16_000 * 20) / 1e6 / 2)
    params["cache_control"] = {"type": "ephemeral"}
    cached = check_batch(body, BatchLimits(models=(MODEL,)))
    usd = ledger.budget.cost(MODEL, cached.worst_case(), batch=True)
    assert usd == pytest.approx((cached.cache_write_tokens * 5 + 16_000 * 20) / 1e6 / 2)


@pytest.mark.parametrize("booked", [False, True])
def test_a_crash_before_the_batch_is_noted_as_open_can_be_mended(
    ledger: Ledger, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, booked: bool
) -> None:
    key = ledger.hold(1.0)
    state = BatchState(tmp_path / "batches.json")
    state.begin("night-key", {}, ref="r1", purpose=NIGHT, model=MODEL, requests=1, reserved_usd=1.0)
    if booked:
        ledger.budget.charge(str(key))
    # The process dies here. The next one starts, some time later.
    later(monkeypatch)
    (cut,) = BatchState(tmp_path / "batches.json").recover()
    assert (cut.ref, cut.state) == ("r1", "unknown")
    assert ledger.budget.left(NIGHT) == pytest.approx(5.0 - 1.0)
    assert [(r["ref"], r["usd"]) for r in ledger.rows()] == [(cut.ref, cut.reserved_usd)]
    assert ledger.budget.settle(cut.ref, cut.purpose, cut.model, USED) == pytest.approx(0.2)


def test_a_single_call_leaves_the_rows_it_always_left(ledger: Ledger) -> None:
    key = ledger.budget.reserve(NIGHT, 0.5, book=MODEL)
    assert key
    hold = json.loads(ledger.budget.path.with_name("spend.jsonl.holds").read_text())[key]
    assert list(hold) == ["purpose", "usd", "at", "book", "ts"]
    ledger.budget.charge(key)
    assert ledger.budget.path.read_text() == (
        '{"ts": "2026-12-03T02:00:00", "purpose": "night", "who": "night (unsettled)", '
        '"model": "claude-opus-5-5", "batch": false, "usd": 0.5, "unsettled": true, '
        '"input_tokens": 0, "output_tokens": 0, "cache_read_input_tokens": 0, '
        '"cache_creation_input_tokens": 0}\n'
    )

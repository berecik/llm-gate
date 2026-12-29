# SPDX-License-Identifier: AGPL-3.0-or-later
"""The state file of the batches: one key is one batch, also after a restart."""

from __future__ import annotations

import os
import stat
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier
from typing import Any

import pytest

from llm_gate.gateway.batch_state import Batch, BatchConflict, BatchState, BatchStateError

KEY = "night-2026-01-02"
DAY = 86400.0
BODY = {
    "requests": [{"custom_id": "day-review", "params": {"system": [{"text": "Private words"}]}}],
    "shareable": ["day-review"],
}
OTHER = {"requests": [], "shareable": []}


class Clock:
    now = 1_000_000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def path(tmp_path: Path) -> Path:
    return tmp_path / "gateway" / "batches.json"


@pytest.fixture
def state(path: Path, clock: Clock) -> BatchState:
    return BatchState(path, clock=clock)


def begin(
    state: BatchState, key: str = KEY, body: Any = BODY, ref: str = "r1", purpose: str = "night"
) -> tuple[Batch, bool]:
    return state.begin(
        key, body, ref=ref, purpose=purpose, model="claude-test-1", requests=1, reserved_usd=0.5
    )


def conflict(state: BatchState, **what: Any) -> BatchConflict:
    with pytest.raises(BatchConflict) as caught:
        begin(state, **what)
    return caught.value


def test_the_same_key_never_starts_a_second_batch(path: Path) -> None:
    together = Barrier(2)

    def submit(ref: str) -> str:
        own = BatchState(path)
        together.wait()
        try:
            return "submits" if begin(own, ref=ref)[1] else "stored"
        except BatchConflict as exc:
            return exc.reason

    with ThreadPoolExecutor(2) as pool:
        assert sorted(pool.map(submit, ["r1", "r2"])) == ["in-progress", "submits"]


@pytest.mark.parametrize("reached", ["open", "ended", "settled"])
def test_the_same_key_and_body_give_the_stored_batch_after_a_restart(
    path: Path, state: BatchState, reached: str
) -> None:
    begin(state)
    state.opened("r1", "msgbatch_1")
    if reached != "open":
        state.ended("r1")
    if reached == "settled":
        state.settled("r1", 0.2)
    again = BatchState(path, clock=state.clock)
    again.recover()
    batch, fresh = begin(again, ref="r2")
    assert (batch.ref, batch.batch_id, batch.state, fresh) == ("r1", "msgbatch_1", reached, False)
    assert again.find(KEY, BODY) == batch


def test_the_same_key_with_another_body_is_a_conflict(state: BatchState) -> None:
    begin(state)
    state.opened("r1", "msgbatch_1")
    assert conflict(state, body=OTHER).reason == "key-reused"
    with pytest.raises(BatchConflict, match="key-reused"):
        state.find(KEY, OTHER)


def test_the_order_of_the_fields_makes_no_other_body(state: BatchState) -> None:
    begin(state)
    state.opened("r1", "msgbatch_1")
    assert state.find(KEY, dict(reversed(BODY.items())))


def test_a_submit_that_a_restart_cut_off_is_unknown_and_not_sent_again(
    path: Path, state: BatchState
) -> None:
    begin(state)
    again = BatchState(path, clock=state.clock)
    assert [(b.ref, b.state) for b in again.recover()] == [("r1", "unknown")]
    assert conflict(again).reason == "unknown"


def test_an_unknown_batch_does_not_block_a_new_key(state: BatchState) -> None:
    begin(state)
    state.unclear("r1")
    assert begin(state, key="night-second", ref="r2")[1]


@pytest.mark.parametrize("sent", [False, True])
def test_a_purpose_has_one_open_batch(state: BatchState, sent: bool) -> None:
    begin(state)
    if sent:
        state.opened("r1", "msgbatch_1")
    blocked = conflict(state, key="night-second", ref="r2")
    assert (blocked.reason, blocked.batch.ref) == ("open-batch", "r1")
    assert begin(state, key="other-purpose", ref="r3", purpose="reports")[1]
    if sent:
        state.ended("r1")
        assert begin(state, key="night-second", ref="r2")[1]


def test_a_refused_batch_frees_its_key(state: BatchState) -> None:
    begin(state)
    state.refused("r1")
    assert state.batches() == []
    assert begin(state, body=OTHER, ref="r2")[1]


def test_a_batch_is_found_by_the_id_of_the_provider(state: BatchState) -> None:
    begin(state)
    assert state.by_id("") is None  # it has no id yet
    state.opened("r1", "msgbatch_1")
    found = state.by_id("msgbatch_1")
    assert found and found.ref == "r1"
    assert state.by_id("msgbatch_2") is None


def test_only_the_steps_of_the_plan_are_possible(state: BatchState) -> None:
    begin(state)
    with pytest.raises(ValueError, match="submitting"):
        state.settled("r1", 0.1)
    state.opened("r1", "msgbatch_1")
    with pytest.raises(ValueError, match="open"):
        state.refused("r1")
    with pytest.raises(ValueError, match="no such batch"):
        state.ended("r9")
    assert [b.state for b in state.batches()] == ["open"]


def test_a_settled_batch_keeps_its_first_cost(state: BatchState) -> None:
    begin(state)
    state.opened("r1", "msgbatch_1")
    state.ended("r1")
    state.settled("r1", 0.2)
    with pytest.raises(ValueError, match="settled"):
        state.settled("r1", 0.1)
    assert state.batches()[0].settled_usd == 0.2


@pytest.mark.parametrize(
    ("settled", "keep_days", "kept", "gone"),
    [(True, 30.0, 30, 31), (True, 5.0, 5, 6), (False, 5.0, 29, 30), (False, 40.0, 40, 41)],
)
def test_an_old_batch_is_dropped_but_not_while_it_can_be_settled(
    path: Path, clock: Clock, settled: bool, keep_days: float, kept: int, gone: int
) -> None:
    state = BatchState(path, keep_days=keep_days, clock=clock)
    begin(state)
    state.opened("r1", "msgbatch_1")
    if settled:
        state.ended("r1")
        state.settled("r1", 0.2)
    start = clock.now
    clock.now = start + kept * DAY
    assert state.by_id("msgbatch_1")
    clock.now = start + gone * DAY
    assert state.by_id("msgbatch_1") is None
    begin(state, key="night-second", ref="r2")
    assert "msgbatch_1" not in path.read_text()


def test_the_file_has_no_text_and_no_custom_id(path: Path, state: BatchState) -> None:
    begin(state)
    text = path.read_text()
    assert KEY in text
    assert "Private" not in text and "day-review" not in text


def test_the_hash_of_a_body_differs_from_one_file_to_another(tmp_path: Path) -> None:
    hashes = {begin(BatchState(tmp_path / name))[0].body for name in ("a.json", "b.json")}
    assert len(hashes) == 2


def test_only_the_owner_can_read_the_file(path: Path, state: BatchState) -> None:
    begin(state)
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700


@pytest.mark.parametrize(
    "text",
    [
        "",
        "{",
        "[]",
        '{"version": 2, "salt": "00", "batches": []}',
        '{"version": 1, "salt": 5, "batches": []}',
        '{"version": 1, "salt": "00", "batches": [{"ref": "r1"}]}',
        '{"version": 1, "salt": "00", "batches": [5]}',
    ],
)
def test_a_damaged_file_means_no_submit_and_is_left_alone(
    path: Path, state: BatchState, text: str
) -> None:
    path.parent.mkdir()
    path.write_text(text)
    with pytest.raises(BatchStateError):
        begin(state)
    assert path.read_text() == text


def test_an_entry_with_a_state_nobody_knows_is_damage(path: Path, state: BatchState) -> None:
    begin(state)
    path.write_text(path.read_text().replace("submitting", "sleeping"))
    with pytest.raises(BatchStateError):
        state.batches()


def test_a_write_that_fails_leaves_the_old_file(
    path: Path, state: BatchState, monkeypatch: pytest.MonkeyPatch
) -> None:
    begin(state)
    before = path.read_text()

    def full(*_: Any) -> None:
        raise OSError("no space")

    monkeypatch.setattr(os, "replace", full)
    with pytest.raises(BatchStateError):
        state.opened("r1", "msgbatch_1")
    assert path.read_text() == before


def test_a_cost_that_is_no_number_does_not_damage_the_file(state: BatchState) -> None:
    begin(state)
    state.opened("r1", "msgbatch_1")
    state.ended("r1")
    with pytest.raises(ValueError):
        state.settled("r1", float("nan"))
    assert state.batches()[0].state == "ended"


def test_reading_makes_no_file(path: Path, state: BatchState) -> None:
    assert state.batches() == [] and state.find(KEY, BODY) is None
    assert not path.parent.exists()


@pytest.mark.parametrize("key", ["", "short", "x" * 65, "night 2026-01-02", KEY + "\n"])
def test_a_key_of_another_form_is_refused(state: BatchState, key: str) -> None:
    with pytest.raises(ValueError, match="key"):
        begin(state, key=key)

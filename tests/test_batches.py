# SPDX-License-Identifier: AGPL-3.0-or-later
"""Submit, status, results, cancel and settling of a batch (gateway/batches.py), without
HTTP. The provider is a scripted fake that counts its calls; nothing is sent."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from email.message import Message
from pathlib import Path
from typing import Any

import pytest
from test_cloud_fallback import ledger, rows

from llm_gate.gateway import batches as door
from llm_gate.gateway.batch_check import BatchLimits, BatchRefused
from llm_gate.gateway.batch_state import SETTLED, UNKNOWN, BatchState
from llm_gate.gateway.batches import BatchError, Batches
from llm_gate.gateway.passthrough import Passthrough
from llm_gate.gateway.server import content_text

MODEL = "claude-opus-5-5"
HOST = "https://provider.example"
SAID = "The warehouse robot counts every blue crate twice at night."
KEY = "night-2026-03-20"
USAGE = {"input_tokens": 10_000, "output_tokens": 2_000}
COST = 0.04  # of USAGE, at half of $4 and $20 a million


class HttpError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__("it quotes the request")
        self.status_code = status_code


class ConnectError(Exception):
    """Named as the one of the SDK's HTTP library: nothing was sent."""


def not_sent() -> Exception:
    exc = Exception("no connection")
    exc.__cause__ = ConnectError()
    return exc


class FakeBatches:
    """``client.messages.batches``. ``fail``: what the next call of a name raises, or
    answers instead."""

    def __init__(self) -> None:
        self.messages = self.batches = self
        self.base_url = f"{HOST}/"
        self.calls: list[str] = []
        self.sent: list[dict[str, Any]] = []
        self.known: dict[str, dict[str, Any]] = {}
        self.lines: dict[str, list[dict[str, Any]]] = {}
        self.fail: dict[str, list[Any]] = {}

    def _called(self, name: str) -> Any:
        self.calls.append(name)
        planned = self.fail.get(name)
        out = planned.pop(0) if planned else None
        if isinstance(out, Exception):
            raise out
        return out

    def create(self, **kw: Any) -> Any:
        self.sent.append(kw)
        if (odd := self._called("create")) is not None:
            return odd
        n = f"msgbatch_{len(self.known) + 1}"
        counts = dict.fromkeys(("succeeded", "errored", "canceled", "expired"), 0)
        self.known[n] = {
            "id": n,
            "type": "message_batch",
            "processing_status": "in_progress",
            "request_counts": counts | {"processing": len(kw["requests"])},
            "results_url": None,
        }
        return dict(self.known[n])

    def end(self, n: str = "msgbatch_1", *lines: dict[str, Any], **counts: int) -> None:
        """The batch has ended with these result lines; ``counts`` when they differ."""
        kinds = [line["result"]["type"] for line in lines]
        full = {
            k: kinds.count(k) for k in ("processing", "succeeded", "errored", "canceled", "expired")
        }
        self.lines[n] = list(lines)
        self.known[n] |= {
            "processing_status": "ended",
            "request_counts": full | counts,
            "results_url": f"{HOST}/v1/messages/batches/{n}/results",
        }

    def retrieve(self, n: str) -> Any:
        return self._called("retrieve") or dict(self.known[n])

    def cancel(self, n: str) -> Any:
        self._called("cancel")
        self.known[n]["processing_status"] = "canceling"
        return dict(self.known[n])

    def results(self, n: str) -> Iterator[dict[str, Any]]:
        self._called("results")
        return iter(self.lines[n])


def line(kind: str = "succeeded", name: str = "day-review", usage: Any = USAGE) -> dict[str, Any]:
    result: dict[str, Any] = {"type": kind}
    if kind == "succeeded":
        result["message"] = {"model": MODEL, "content": [], "usage": usage}
    return {"custom_id": name, "result": result}


def body(text: str = "The notes of the day.", *more: str, **params: Any) -> dict[str, Any]:
    """What the nightly client sends."""
    form = {"type": "json_schema", "schema": {"type": "object", "properties": {"z": {}, "a": {}}}}
    names = ["day-review", *(f"r{n}" for n in range(len(more)))]
    requests = [
        {
            "custom_id": name,
            "params": {
                "model": MODEL,
                "max_tokens": 16000,
                "system": [{"type": "text", "text": "Review — "}, {"type": "text", "text": "ż"}],
                "messages": [{"role": "user", "content": said}],
                "thinking": {"type": "adaptive"},
                "output_config": {"effort": "high", "format": form},
                **params,
            },
        }
        for name, said in zip(names, (text, *more), strict=True)
    ]
    return {"requests": requests, "shareable": names}


HEADERS = {
    "X-LLM-Gate-Cloud": "allow",
    "X-LLM-Gate-Purpose": "night",
    "X-LLM-Gate-Batch-Key": KEY,
}


class Site:
    """The door over one state file and one ledger; :meth:`restarted` is a new process."""

    def __init__(self, folder: Path, provider: FakeBatches, caps: Any) -> None:
        self.folder, self.provider, self.caps = folder, provider, caps
        self.pt = Passthrough({})
        self.budget = ledger(folder, daily_caps=caps, night_reserve_usd=0.0)
        self.state = BatchState(folder / "batches.json")
        limits = BatchLimits(models=(MODEL, "claude-unpriced"))
        self.door = Batches(self.budget, self.state, self.pt, limits, client=provider)

    def restarted(self) -> Site:
        new = Site(self.folder, self.provider, self.caps)
        new.door.start()
        return new

    def submit(self, body_: Any = None, **headers: str | None) -> dict[str, Any]:
        """``headers``: ``key``, ``purpose``, … instead of the usual ones; None = left out."""
        names = {
            "key": "X-LLM-Gate-Batch-Key",
            "purpose": "X-LLM-Gate-Purpose",
            "cloud": "X-LLM-Gate-Cloud",
            "most": "X-LLM-Gate-Max-USD",
            "beta": "anthropic-beta",
        }
        sent = Message()
        for name, value in (HEADERS | {names[k]: v for k, v in headers.items()}).items():
            if value is not None:
                sent[name] = value
        return self.door.submit(
            sent,
            body() if body_ is None else body_,
            owner=True,
            trusted=True,
            query_of=content_text,
        )

    def refusal(self, *args: Any, **kw: Any) -> tuple[int, str]:
        with pytest.raises((BatchError, BatchRefused)) as caught:
            self.submit(*args, **kw)
        return caught.value.status, caught.value.reason

    def spent(self) -> float:
        return round(self.budget.today_spent("night"), 6)

    def one(self) -> Any:
        return self.state.batches()[0]


@pytest.fixture
def provider() -> FakeBatches:
    return FakeBatches()


@pytest.fixture
def site(tmp_path: Path, provider: FakeBatches) -> Site:
    return Site(tmp_path, provider, {"night": 0.6})


# -- submit -----------------------------------------------------------------------------------


def test_the_clients_body_reaches_the_provider_unchanged(site: Site) -> None:
    site.submit()
    assert json.dumps(site.provider.sent) == json.dumps([{"requests": body()["requests"]}])


def test_a_sent_batch_is_booked_at_its_worst_case(site: Site) -> None:
    site.submit()
    booked = site.one().reserved_usd
    assert 0.16 < booked < 0.17  # 16,000 tokens out are $0.16
    assert site.spent() == pytest.approx(booked, abs=1e-5) and site.budget.held() == 0


@pytest.mark.parametrize("failure", [HttpError(400), HttpError(429), not_sent()])
def test_a_batch_the_provider_refused_costs_nothing_and_frees_its_key(
    site: Site, failure: Exception
) -> None:
    site.provider.fail["create"] = [failure]
    assert site.refusal() == (502, "provider")
    assert rows(site.budget) == [] and site.budget.held() == 0
    assert site.submit()["id"] == "msgbatch_1"


@pytest.mark.parametrize(
    "failure",
    [TimeoutError(), HttpError(500), HttpError(408), {"no": "id"}, {"id": "../x"}],
    ids=["timeout", "500", "408", "no id", "odd id"],
)
def test_a_lost_answer_costs_the_worst_case_and_is_never_sent_again(
    site: Site, failure: Any
) -> None:
    site.provider.fail["create"] = [failure]
    assert site.refusal() == (409, "unknown")
    assert site.spent() == pytest.approx(site.one().reserved_usd, abs=1e-5)
    assert site.one().state == UNKNOWN and site.budget.held() == 0
    assert site.refusal() == (409, "unknown") and site.provider.calls == ["create"]


@pytest.mark.parametrize(
    ("change", "answer"),
    [
        ({"cloud": None}, (403, "cloud")),
        ({"body_": body(SAID)}, (403, "private")),
        ({"body_": body() | {"shareable": []}}, (403, "shareable")),
        ({"purpose": None}, (400, "shape")),
        ({"purpose": "code"}, (400, "shape")),
        ({"key": None}, (400, "shape")),
        ({"key": "short"}, (400, "shape")),
        ({"beta": "some-feature"}, (400, "shape")),
        ({"body_": body(model="claude-other")}, (404, "model")),
        ({"body_": body(model="claude-unpriced")}, (503, "config")),
        ({"most": "0.1"}, (429, "budget")),
        ({"most": "much"}, (429, "budget")),
        ({"body_": body("x" * 250_000)}, (429, "budget")),
    ],
)
def test_a_refused_batch_is_not_sent_booked_or_remembered(
    site: Site, change: dict[str, Any], answer: tuple[int, str]
) -> None:
    site.pt.work.passages.add(SAID)
    assert site.refusal(**change) == answer
    assert site.provider.calls == [] and site.state.batches() == []
    assert rows(site.budget) == [] and site.budget.held() == 0


@pytest.mark.parametrize("change", [{"most": "0.6"}, {}], ids=["over the caller's", "over the cap"])
def test_a_refusal_for_money_names_the_worst_case(site: Site, change: dict[str, str]) -> None:
    with pytest.raises(BatchError, match=r"up to \$0\.67.*over the \$0\.60"):
        site.submit(body("x" * 250_000), **change)


def test_without_a_cap_the_missing_setting_is_named(tmp_path: Path, provider: FakeBatches) -> None:
    s = Site(tmp_path, provider, {})
    with pytest.raises(BatchError, match=r"budget\.daily_caps\.night") as caught:
        s.submit()
    assert (caught.value.status, caught.value.reason) == (503, "config") and not provider.calls
    assert s.submit(most="0.5")["id"]  # the caller's own cap is one


def test_no_budget_block_means_no_batch(site: Site) -> None:
    site.door.budget = None
    assert site.refusal() == (503, "config") and site.provider.calls == []


@pytest.mark.parametrize(("file", "word"), [("batches.json", "state"), ("spend.jsonl", "ledger")])
def test_nothing_is_sent_when_it_cannot_be_written_down(site: Site, file: str, word: str) -> None:
    (site.folder / file).mkdir()
    assert site.refusal() == (503, word)
    assert site.provider.calls == [] and site.budget.held() == 0


# -- the same key again -----------------------------------------------------------------------


def test_the_same_submit_returns_the_same_batch_also_after_a_restart(site: Site) -> None:
    first = site.submit()
    assert site.submit() == first
    assert site.restarted().submit() == first
    assert site.provider.calls.count("create") == 1 and len(rows(site.budget)) == 1


def test_a_key_belongs_to_one_body(site: Site) -> None:
    site.submit()
    assert site.refusal(body("Other notes.")) == (409, "key-reused")


def test_a_submit_cut_by_a_crash_is_not_repeated(site: Site) -> None:
    site.state.begin(
        KEY, body(), ref="r", purpose="night", model=MODEL, requests=1, reserved_usd=0.2
    )
    assert site.refusal() == (409, "in-progress")
    assert site.restarted().refusal() == (409, "unknown") and site.provider.calls == []


def test_two_submits_at_once_make_one_batch(site: Site) -> None:
    sending, go = threading.Event(), threading.Event()
    create = site.provider.create

    def slow(**kw: Any) -> Any:
        sending.set()
        go.wait(10)
        return create(**kw)

    site.provider.create = slow  # type: ignore[method-assign]
    first = threading.Thread(target=site.submit)
    first.start()
    try:
        assert sending.wait(10)
        assert site.refusal() == (409, "in-progress")
        assert site.refusal(key="another-key") == (409, "open-batch")
    finally:
        go.set()
        first.join(10)
    assert site.provider.calls == ["create"]


def test_a_purpose_has_one_open_batch_until_the_provider_has_ended_it(site: Site) -> None:
    site.submit()
    assert site.refusal(key="another-key") == (409, "open-batch")
    site.provider.end("msgbatch_1", line())
    assert site.submit(key="another-key")["id"] == "msgbatch_2"
    assert site.one().state == SETTLED


@pytest.mark.parametrize(("hours", "blocked"), [(47, True), (49, False)])
def test_a_batch_the_provider_forgot_blocks_its_purpose_for_two_days(
    site: Site, hours: int, blocked: bool
) -> None:
    site.submit()
    booked = site.spent()
    now = time.time() + hours * 3600
    site.state.clock = lambda: now
    site.provider.fail["retrieve"] = [HttpError(404)] * 9
    if blocked:
        assert site.refusal(key="another-key") == (409, "open-batch")
    else:
        assert site.submit(key="another-key")["id"] == "msgbatch_2"
        assert site.spent() == pytest.approx(2 * booked)


@pytest.mark.parametrize("answer", [None, HttpError(400), TimeoutError()])
def test_a_second_gateway_that_starts_during_a_submit_does_not_disturb_it(
    site: Site, answer: Exception | None
) -> None:
    create = site.provider.create

    def slow(**kw: Any) -> Any:
        site.restarted()
        return create(**kw)

    site.provider.create = slow  # type: ignore[method-assign]
    site.provider.fail["create"] = [answer]
    if answer is None:
        assert site.submit()["id"] == "msgbatch_1"
        assert site.door.status("msgbatch_1")["id"] == "msgbatch_1"
    elif isinstance(answer, HttpError):
        assert site.refusal() == (502, "provider") and site.state.batches() == []
    else:
        assert site.refusal() == (409, "unknown") and site.one().state == UNKNOWN


def test_a_batch_that_vanished_from_the_list_while_it_was_sent_is_in_the_log(
    site: Site, caplog: pytest.LogCaptureFixture
) -> None:
    create = site.provider.create

    def emptied(**kw: Any) -> Any:
        site.state.path.unlink()
        return create(**kw)

    site.provider.create = emptied  # type: ignore[method-assign]
    assert site.refusal() == (503, "state")
    assert "msgbatch_1" in caplog.text and site.spent() > 0.16


def failing_writes(site: Site, monkeypatch: pytest.MonkeyPatch, *which: int) -> None:
    """The writes of the state file with these numbers fail, counted from now."""
    write, done = site.state._write, []

    def sometimes(file: Any) -> None:
        done.append(1)
        if len(done) in which:
            raise OSError("no space left")
        write(file)

    monkeypatch.setattr(site.state, "_write", sometimes)


def test_the_key_of_a_refused_batch_is_freed_at_the_second_try(
    site: Site, monkeypatch: pytest.MonkeyPatch
) -> None:
    failing_writes(site, monkeypatch, 2)
    site.provider.fail["create"] = [HttpError(400)]
    assert site.refusal() == (502, "provider")
    assert site.submit()["id"] == "msgbatch_1"


def test_the_key_of_a_refused_batch_is_freed_at_the_next_start(
    site: Site, monkeypatch: pytest.MonkeyPatch
) -> None:
    failing_writes(site, monkeypatch, 2, 3)
    site.provider.fail["create"] = [HttpError(400)]
    assert site.refusal() == (503, "state")
    assert site.spent() == 0 and site.budget.held() == 0
    assert site.restarted().submit()["id"] == "msgbatch_1"


@pytest.mark.parametrize("trace", ["hold", "row", "nothing"])
def test_a_start_frees_no_key_whose_batch_may_be_paid(site: Site, trace: str) -> None:
    hold = site.budget.reserve("night", 0.2, book=MODEL, ref="r", batch=True)
    assert hold is not None
    if trace == "row":
        site.budget.charge(hold)
    if trace == "nothing":  # a power cut may have taken the ledger's last lines
        site.budget.release(hold)
    site.state.begin(
        KEY, body(), ref="r", purpose="night", model=MODEL, requests=1, reserved_usd=0.2
    )
    assert site.restarted().refusal() == (409, "unknown")


# -- status and settling ---------------------------------------------------------------------


def test_an_ended_batch_is_settled_once_without_the_client_fetching_results(site: Site) -> None:
    site.submit()
    site.provider.end("msgbatch_1", line())
    for _ in range(3):
        assert site.door.status("msgbatch_1")["processing_status"] == "ended"
    assert list(site.door.results("msgbatch_1"))
    assert site.spent() == pytest.approx(COST) and len(rows(site.budget)) == 2
    assert site.one().settled_usd == pytest.approx(COST)


@pytest.mark.parametrize(
    ("lines", "usd"),
    [
        ([line("canceled"), line(name="r0")], COST),
        ([line(), line(name="r0")], 2 * COST),
        ([line("expired"), line("errored", "r0")], 0.0),
    ],
    ids=["cancelled in the middle", "two", "none succeeded"],
)
def test_only_what_succeeded_is_paid(site: Site, lines: list[Any], usd: float) -> None:
    site.submit(body("One", "Two"))
    site.provider.end("msgbatch_1", *lines)
    site.door.status("msgbatch_1")
    assert site.spent() == pytest.approx(usd) and site.one().state == SETTLED


@pytest.mark.parametrize(
    ("lines", "counts"),
    [
        ([], {"succeeded": 1}),
        ([line(usage=None)], {}),
        ([line(usage={"input_tokens": 5})], {}),
        ([line(usage={"input_tokens": 5, "output_tokens": -9})], {}),
        ([], {}),
    ],
    ids=["a line is missing", "no usage", "half a usage", "a usage below zero", "no counts"],
)
def test_a_batch_whose_cost_is_not_clear_stays_at_its_worst_case(
    site: Site, lines: list[Any], counts: dict[str, int]
) -> None:
    site.submit()
    site.provider.end("msgbatch_1", *lines, **counts)
    assert site.door.status("msgbatch_1")["processing_status"] == "ended"
    assert site.spent() == pytest.approx(site.one().reserved_usd, abs=1e-5)
    site.provider.end("msgbatch_1", line())
    later(site)
    site.door.status("msgbatch_1")
    assert site.spent() == pytest.approx(COST)


def later(site: Site, seconds: float = 301) -> None:
    site.door.clock = lambda: time.monotonic() + seconds


def test_a_batch_that_cannot_be_settled_is_tried_every_five_minutes(site: Site) -> None:
    site.submit()
    site.provider.end("msgbatch_1", line(usage=None))
    for _ in range(3):
        site.door.status("msgbatch_1")
        site.door.settle_open()
    assert site.provider.calls.count("results") == 1
    later(site)
    site.door.status("msgbatch_1")
    assert site.provider.calls.count("results") == 2


def test_settling_an_old_batch_holds_up_a_submit_for_a_moment_only(
    site: Site, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(door, "SWEEP_S", 0.2, raising=False)
    go = threading.Event()

    def slow(_: str) -> Iterator[dict[str, Any]]:
        go.wait(5)
        return iter([line()])

    site.submit()
    site.provider.end("msgbatch_1", line())
    site.provider.results = slow  # type: ignore[method-assign]
    started = time.monotonic()
    try:
        assert site.submit(key="another-key")["id"] == "msgbatch_2"
        assert time.monotonic() - started < 3
    finally:
        go.set()


def test_what_could_not_be_settled_is_settled_at_the_next_start(
    site: Site, monkeypatch: pytest.MonkeyPatch
) -> None:
    site.submit()
    site.provider.end("msgbatch_1", line())
    monkeypatch.setattr(site.budget, "settle", lambda *a: None)
    site.door.status("msgbatch_1")
    assert site.one().state != SETTLED
    new = site.restarted()
    new.door.settle_open()
    assert new.one().state == SETTLED and new.spent() == pytest.approx(COST)


def test_no_answer_has_an_address_of_the_provider(site: Site) -> None:
    assert site.submit()["results_url"] is None
    site.provider.end("msgbatch_1", line())
    answer = site.door.status("msgbatch_1")
    assert answer["results_url"] == "/v1/messages/batches/msgbatch_1/results"
    assert HOST not in json.dumps(answer) and answer["request_counts"]["succeeded"] == 1


@pytest.mark.parametrize(
    "url",
    [
        "https://elsewhere.example/results",
        "http://provider.example/results",
        "https://provider.example:8443/results",
        "https://provider.example@elsewhere.example/results",
        "https://provider.example\\@elsewhere.example/results",
        "//elsewhere.example/results",
        None,
    ],
)
def test_results_are_fetched_from_the_provider_only(site: Site, url: str | None) -> None:
    site.submit()
    site.provider.end("msgbatch_1", line())
    site.provider.known["msgbatch_1"]["results_url"] = url
    with pytest.raises(BatchError) as caught:
        site.door.results("msgbatch_1")
    assert (caught.value.status, caught.value.reason) == (502, "provider")
    assert "results" not in site.provider.calls and site.one().state != SETTLED


# -- results and cancel ----------------------------------------------------------------------


def test_results_are_given_only_for_a_batch_of_this_door(site: Site) -> None:
    site.submit()
    site.provider.known["msgbatch_9"] = {"id": "msgbatch_9", "processing_status": "ended"}
    for ask in (site.door.status, site.door.results, site.door.cancel):
        with pytest.raises(BatchError) as caught:
            ask("msgbatch_9")
        assert (caught.value.status, caught.value.reason) == (404, "not-found")
    assert site.provider.calls == ["create"]


def test_after_a_cancel_the_results_wait_for_the_end_and_can_be_read_again(site: Site) -> None:
    site.submit()
    assert site.door.cancel("msgbatch_1")["processing_status"] == "canceling"
    with pytest.raises(BatchError) as caught:
        site.door.results("msgbatch_1")
    assert (caught.value.status, caught.value.reason) == (409, "not-ended")
    site.provider.end("msgbatch_1", line())
    for _ in range(2):
        assert [json.loads(row) for row in site.door.results("msgbatch_1")] == [line()]
    assert site.spent() == pytest.approx(COST)


def test_a_cancel_that_comes_too_late_answers_with_the_batch(site: Site) -> None:
    site.submit()
    site.provider.end("msgbatch_1", line())
    site.provider.fail["cancel"] = [HttpError(400)]
    assert site.door.cancel("msgbatch_1")["processing_status"] == "ended"


@pytest.mark.parametrize("call", ["status", "results", "cancel"])
def test_a_provider_that_fails_while_reading_may_be_asked_again(site: Site, call: str) -> None:
    site.submit()
    site.provider.fail = {"retrieve": [HttpError(529)], "cancel": [HttpError(529)]}
    with pytest.raises(BatchError) as caught:
        getattr(site.door, call)("msgbatch_1")
    assert (caught.value.status, caught.value.reason, caught.value.again) == (502, "provider", True)
    assert "quotes" not in caught.value.message


# -- configuration ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "wrong",
    [
        {"enabled": "yes"},
        {"purposes": []},
        {"purposes": "night"},
        {"models": MODEL},
        {"models": ["claude-unpriced"]},
        {"max_requests": 0},
        {"max_tokens": float("nan")},
        {"keep_days": 0},
        {"modles": []},
    ],
    ids=lambda w: str(w),
)
def test_a_bad_setting_stops_the_start(tmp_path: Path, wrong: dict[str, Any]) -> None:
    cfg = {"enabled": True, "models": [MODEL]} | wrong
    with pytest.raises(ValueError, match=r"gateway\.batch"):
        door.from_config(cfg, ledger(tmp_path), Passthrough({}))


@pytest.mark.parametrize("wrong", [True, "on", ["night"], 5])
def test_a_batch_setting_must_be_a_mapping(tmp_path: Path, wrong: Any) -> None:
    with pytest.raises(ValueError, match=r"gateway\.batch must be a mapping"):
        door.from_config(wrong, ledger(tmp_path), Passthrough({}))


def test_the_door_exists_only_when_it_is_switched_on(tmp_path: Path) -> None:
    def made(cfg: Any) -> Any:
        return door.from_config(cfg, ledger(tmp_path), Passthrough({}))

    assert made(None) is None and made({"models": [MODEL]}) is None
    assert made({"enabled": True, "models": [MODEL]}) is not None

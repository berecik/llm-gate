# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate-loop``: the retrain through every state and cut off in each, which model
resolves, the site's commands, the window and the slot, the report. Fakes only."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from loop_fake import (
    Ended,
    FakeEvaluator,
    FakeSite,
    repeat,
    write_dataset,
    write_lock,
)

from llm_gate.loop import cli, nightly, report
from llm_gate.loop import cycle as cycle_mod
from llm_gate.loop import store as store_mod
from llm_gate.loop.cycle import Retrain, dataset_class, order
from llm_gate.loop.evaluator import Harness
from llm_gate.loop.night import Failed, Night, NotNow, clean_env
from llm_gate.loop.nightly import Nightly, window
from llm_gate.loop.settings import ConfigError, config_from, load_config
from llm_gate.loop.store import Refused, Store, StoreError
from llm_gate.slots import Slots

SECRET = "sk-test-planted-0000"


class Killed(BaseException):
    """The power went."""


class World:
    """A state directory, a fake site and what one night is made of."""

    def __init__(self, tmp: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        self.tmp, self.mp = tmp, monkeypatch
        self.state = tmp / "state"
        self.lock = write_lock(self.state)
        self.site = FakeSite(tmp / "site-Acme")
        self.store = Store(machine="m1")
        self.examples = 5
        self.private, self.live = True, True
        self.evaluator: Any = None
        self.better()
        run = Night.run

        def fake_run(night: Night, argv: Any, what: str, **kw: Any) -> Ended:
            if what != "dataset":
                return run(night, argv, what, **kw)
            write_dataset(self.datasets / argv[argv.index("--name") + 1], self.examples, self.lock)
            return Ended(0)

        monkeypatch.setattr(Night, "run", fake_run)
        monkeypatch.setattr(cycle_mod, "_rows", lambda _cfg: [])

    @property
    def datasets(self) -> Path:
        return self.state / "corpus" / "datasets"

    def scores(self, candidate: int, current: int) -> None:
        self.evaluator = FakeEvaluator(
            0, {"candidate": lambda r: repeat(candidate), "current": lambda r: repeat(current)}
        )

    def better(self) -> None:
        self.scores(35, 15)

    def retrain(self, night: Night | None = None, cls: Any = Retrain, **over: Any) -> Retrain:
        self.store.prepare()
        return cls(  # type: ignore[no-any-return]
            self.site.config(**over),
            self.store,
            night or Night(self.store, grace_s=1, poll_s=0.02),
            evaluator=self.evaluator,
            is_private=lambda _m: self.private,
            live_check=lambda _m: self.live,
        )


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    monkeypatch.setenv("LLM_GATE_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("LLM_GATE_SLOT_DIR", str(tmp_path / "slots"))
    monkeypatch.setenv("LLM_GATE_TOKEN", SECRET)
    for k in ("LLM_GATE_EVAL_DIR", "LLM_GATE_DATASET_DIR", "LLM_GATE_SLOT_LEASE"):
        monkeypatch.delenv(k, raising=False)
    return World(tmp_path, monkeypatch)


# -- a whole cycle ------------------------------------------------------------------------------


def test_a_better_model_goes_live_and_resolves(world: World) -> None:
    c = world.retrain().go()
    assert c is not None and (c.state, c.reason, c.nights) == ("live", "better", 1)
    path = world.store.resolve()
    assert path is not None and (path / "weights.bin").read_text() == "weights"
    assert world.store.serving() == {"current": c.id, "previous": None, "generation": 1}
    train, serve, base, promote = world.site.calls()
    assert set(train[1]) == {"--dataset", "--work", "--out"}
    assert serve[1]["--artifact"] == str(path) and base[1]["--artifact"] == "none"
    assert promote[1] == {"--artifact": str(path), "--previous": "none"}
    # No site command gets the owner's token.
    assert train[2] == ["LLM_GATE_LOOP_CYCLE", "LLM_GATE_LOOP_DEADLINE"]
    assert world.store.cycle() is None and not world.store.work(c.id).exists()
    assert not list((world.store.root / "children").iterdir())
    for p in world.store.root.rglob("*"):
        if p.name == "done":  # the fake evaluator's
            continue
        assert p.stat().st_mode & 0o077 == 0, p
    # Not again tomorrow, but in a week.
    job = world.retrain()
    assert not job.due() and job.go() is None
    job.now = lambda: datetime.now() + timedelta(days=6.8)
    assert job.due()


@pytest.mark.parametrize(
    ("over", "private", "scores", "ends"),
    [
        ({"promote": False}, True, (35, 15), ("would_promote", "promote_off")),
        ({}, False, (35, 15), ("would_promote", "not_marked_private")),
        ({}, True, (15, 15), ("kept", "too_small")),
        ({}, True, (5, 35), ("kept", "worse")),
    ],
)
def test_what_is_not_promoted_does_not_resolve(
    world: World, over: Any, private: bool, scores: tuple[int, int], ends: tuple[str, str]
) -> None:
    world.private = private
    world.scores(*scores)
    c = world.retrain(**over).go()
    assert c is not None and (c.state, c.reason) == ends
    assert world.store.resolve() is None and world.site.calls("promote") == []


def test_too_little_new_material_trains_nothing(world: World) -> None:
    world.retrain().go()
    later = world.retrain()
    later.now = lambda: datetime.now() + timedelta(days=8)
    world.examples = 6  # one more than last time
    c = later.go()
    assert c is not None and (c.state, c.reason) == ("skipped", "nothing_new")
    assert c.dataset["new"] == 1 and len(world.site.calls("train")) == 1
    assert not Path(c.dataset["path"]).exists()


def test_a_shareable_class_needs_everything_cleared() -> None:
    def version(tokens: int = 0, models: Any = ()) -> dict[str, Any]:
        kinds = {"transcript": {"tokens": tokens}}
        return {"projects": {"a": 1, "b": 1}, "models": models, "stats": {"kinds": kinds}}

    own = [{"id": x, "class": "own", "rag": "yes"} for x in "ab"]
    assert dataset_class(version(), own) == "shareable"
    for v, rows in (
        (version(1), own),
        (version(models=["gate-code"]), own),
        (version(), own[:1]),
        (version(), [own[0], {**own[1], "rag": "private"}]),
        (version(), [own[0], {**own[1], "class": "client"}]),
    ):
        assert dataset_class(v, rows) == "private"


def test_the_order_is_balanced_and_a_hopeless_candidate_ends_early(world: World) -> None:
    c, b = "candidate", "current"
    assert order(3) == [(c, 1), (b, 1), (b, 2), (c, 2), (c, 3), (b, 3)]
    world.scores(5, 35)
    done = world.retrain(eval={"repeats": 3}).go()
    assert done is not None and done.reason == "worse"
    assert sorted(r for _m, r in world.evaluator.measured) == [1, 1, 2]


def test_measurements_are_kept_until_something_about_them_changes(world: World) -> None:
    ev = world.evaluator
    ev.pause = 2
    job = world.retrain()
    for _ in range(2):
        with pytest.raises(NotNow, match="eval_paused"):
            job.go()
    c = world.store.cycle()
    assert c is not None and (c.state, c.nights, c.failures) == ("evaluating", 2, 0)
    (world.store.root / "runs" / c.measured / c.id / "r1" / "done").write_text("")
    ev.print = "g"  # another task set: nothing measured before counts
    c = job.go()
    assert c is not None and c.state == "live" and c.measured.startswith("g")
    assert len(ev.measured) == 4 and len(world.site.calls("train")) == 1


# -- cut off ------------------------------------------------------------------------------------


class InProcess(Retrain):
    """The site's programs as functions, to cut the loop off many times quickly."""

    promoted: list[str]

    def train(self, c: Any) -> None:
        out = self.store.model(c.id) / "files" / "adapter"
        out.mkdir(parents=True, exist_ok=True)
        (out / "w").write_text("w")
        self.store.seal(c, "adapter", "", self.now())
        self._to(c, "evaluating")

    @contextmanager
    def served(self, artifact: Path | None) -> Iterator[Callable[[], str]]:
        yield lambda: ""

    def command(self, name: str, artifact: Path | None, previous: Path | None = None) -> None:
        self.promoted.append(name)
        if name == "promote":
            assert self.store.resolve() == artifact  # what the server would load now


@pytest.mark.parametrize("live", [True, False])
def test_cut_off_at_every_write_it_ends_the_same(
    world: World, live: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    real, at = store_mod.write_json, {"n": 0, "kill": -1, "after": False}
    world.live = live

    def write(path: Path, data: Any) -> None:
        at["n"] += 1
        mine = at["n"] == at["kill"]
        if mine and not at["after"]:
            raise Killed
        real(path, data)
        if mine:
            raise Killed

    monkeypatch.setattr(store_mod, "write_json", write)
    InProcess.promoted = []
    root, kill, cuts = world.store.root, 0, 0
    while True:
        kill += 1
        for after in (False, True):
            world.store = Store(root.with_name(f"loop-{kill}-{after}"), "m1")
            world.better()
            at.update(n=0, kill=-1)
            job = world.retrain(cls=InProcess)
            at.update(n=0, kill=kill, after=after)
            cut = False
            for _ in range(3):
                try:
                    job.go()
                except Killed:
                    cut = True
                    job = world.retrain(cls=InProcess)
                except Failed as exc:
                    assert not live and exc.code == "live_check_failed"
                if world.store.finished():
                    break
            cuts += cut
            (c,) = world.store.finished()
            assert world.store.cycle() is None
            if live:
                assert c.state == "live" and world.store.serving()["current"] == c.id
                assert world.store.resolve() is not None
            else:
                assert (c.state, c.reason) == ("abandoned", "live_check_failed")
                assert world.store.resolve() is None
                assert InProcess.promoted[-1] == "rollback"
            world.store = Store(root, "m1")
            shutil.rmtree(world.datasets, ignore_errors=True)
        if not cut:
            break
    assert cuts >= 16  # every state was cut off


def test_a_new_cycle_never_takes_the_place_of_a_finished_one(world: World) -> None:
    world.store.prepare()
    now = datetime(2026, 1, 1)
    a = world.store.new_cycle(now)
    world.store.finish(a, "kept", "worse", now)
    assert (a.id, world.store.new_cycle(now).id) == ("20260101", "20260101-2")


# -- which model may be loaded --------------------------------------------------------------------


def test_only_the_sealed_files_on_this_machine_resolve(world: World) -> None:
    c = world.retrain().go()
    assert c is not None
    st, d = world.store, world.store.model(c.id)

    def why(store: Store = st) -> str:
        with pytest.raises(Refused) as exc:
            store.resolve()
        return exc.value.code

    weights = d / "files" / "adapter" / "weights.bin"
    weights.write_text("wEights")
    assert why() == "changed_files"
    assert st.resolve(quick=True)  # a status line looks at names and sizes only
    weights.write_text("weights")
    (d / "files" / "more").write_text("")
    assert why() == "changed_files"
    (d / "files" / "more").unlink()
    (d / "files" / "link").symlink_to(weights)
    assert why() == "link_in_files"
    (d / "files" / "link").unlink()
    assert st.resolve() is not None
    assert why(Store(machine="m2")) == why(Store(machine="")) == "other_machine"
    decision = (d / "decision.json").read_text()
    (d / "decision.json").write_text(decision.replace('"promote"', '"keep"'))
    assert why() == "not_decided"
    (d / "decision.json").write_text(decision)
    seal = (d / "seal.json").read_text()
    (d / "seal.json").write_text(seal.replace('"private"', '"shareable"'))
    assert why() == "not_decided"  # the decision was about another seal
    (d / "seal.json").unlink()
    assert why() == "no_seal"
    (st.root / "serving.json").write_text("{")
    assert why() == "no_record"


def test_private_models_do_not_lie_in_a_repository_or_a_synced_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    st = Store(tmp_path / "a" / "loop", "m")
    st.prepare((tmp_path / "b",))
    for synced in (tmp_path / "a", tmp_path / "a" / "loop" / "models"):
        with pytest.raises(StoreError, match="synced"):
            st.prepare((synced,))
    (tmp_path / "a" / ".git").mkdir()
    with pytest.raises(StoreError, match="git"):
        st.prepare()
    assert (st.root / "models" / "CACHEDIR.TAG").read_text().startswith("Signature: 8a477f59")


def test_old_models_are_deleted_but_never_one_in_use(world: World) -> None:
    st = world.store
    st.prepare()
    for name in ("1", "2", "3", "4", "5"):
        st.model(name).mkdir()
    st.serve("1", "2")
    st.prune(1)
    assert sorted(p.name for p in (st.root / "models").iterdir() if p.is_dir()) == ["1", "2", "5"]


# -- promotion ------------------------------------------------------------------------------------


@pytest.mark.parametrize("how", ["promote", "check"])
def test_a_failed_promotion_is_taken_back(world: World, how: str) -> None:
    if how == "promote":
        world.site.next("promote", "exit 1")
    else:
        world.live = False
    with pytest.raises(Failed, match=r"promote_failed|live_check_failed"):
        world.retrain().go()
    assert world.store.resolve() is None and world.store.cycle() is None
    assert world.store.finished()[-1].state == "abandoned"
    assert world.site.calls("rollback")[0][1] == {"--artifact": "none"}


def test_a_failed_rollback_is_tried_again(world: World) -> None:
    world.live = False
    world.site.next("rollback", "exit 1")
    for _ in range(4):  # it is never given up
        with pytest.raises(Failed, match="rollback_failed"):
            world.retrain().go()
        assert world.store.resolve() is None  # a server that asks gets the base model
    world.site.next("rollback", "")
    with pytest.raises(Failed, match="live_check_failed"):
        world.retrain().go()
    assert len(world.site.calls("promote")) == 1 and world.store.cycle() is None


# -- the site's commands ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("what", "do", "error", "code", "state"),
    [
        ("train", "exit 75", NotNow, "trainer_not_now", "training"),
        ("train", "exit 4", NotNow, "trainer_saved", "training"),
        ("train", '{"finished": false}', NotNow, "trainer_saved", "training"),
        ("train", "exit 9", Failed, "trainer_failed", "training"),
        ("train", '{"artifact": "../.."}', Failed, "no_artifact", "training"),
        ("train", '{"artifact": "nothing"}', Failed, "no_artifact", "training"),
        ("serve", "exit 75", NotNow, "server_not_now", "evaluating"),
        ("serve", "exit 1", Failed, "server_failed", "evaluating"),
        ("serve", "sleep", Failed, "server_not_ready", "evaluating"),
    ],
)
def test_exit_codes(
    world: World, what: str, do: str, error: type[Exception], code: str, state: str
) -> None:
    world.site.next(what, do)
    with pytest.raises(error) as exc:
        world.retrain(serve={"ready_s": 1}).go()
    assert getattr(exc.value, "code", "") == code
    c = world.store.cycle()
    assert c is not None and c.state == state and c.failures == (error is Failed)
    world.site.next(what, "")
    c = world.retrain().go()
    assert c is not None and c.state == "live"


def test_three_failures_or_too_many_nights_end_a_cycle(world: World) -> None:
    world.site.next("train", "exit 1")
    for _ in range(3):
        with pytest.raises(Failed):
            world.retrain().go()
    c = world.store.finished()[-1]
    assert (c.state, c.reason, world.store.cycle()) == ("abandoned", "trainer_failed", None)
    world.site.next("train", "exit 4")
    now = datetime.now() + timedelta(days=8)
    for _ in range(2):
        job = world.retrain(retrain={"max_nights": 2, "min_new_examples": 1})
        job.now = lambda: now
        with pytest.raises(NotNow):
            job.go()
    got = world.retrain(retrain={"max_nights": 2, "min_new_examples": 1}).go()
    assert got is not None and got.reason == "too_many_nights"


def test_a_moved_lock_ends_a_cycle(world: World) -> None:
    world.site.next("train", "exit 4")
    with pytest.raises(NotNow):
        world.retrain().go()
    write_lock(world.state, "2026-02-02T00:00:00+00:00")
    c = world.retrain().go()
    assert c is not None and (c.state, c.reason) == ("abandoned", "lock_moved")


def test_a_command_that_is_not_there_and_a_port_in_use(world: World) -> None:
    with pytest.raises(Failed, match="cannot_start"):
        world.retrain(commands={"train": ["/nonexistent/trainer"]}).go()
    import socket

    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        with pytest.raises(Failed, match="port_busy"):
            world.retrain(serve={"port": s.getsockname()[1]}).go()


def test_what_looks_like_a_secret_stays_out_of_the_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for k in ("ANTHROPIC_API_KEY", "HF_TOKEN", "db_password", "MY_SECRET", "SSH_KEY"):
        monkeypatch.setenv(k, SECRET)
    env = clean_env({"X": "1"})
    assert SECRET not in env.values() and env["X"] == "1" and "PATH" in env


# -- the end of a night -------------------------------------------------------------------------------


def _during(world: World, act: Callable[[], None]) -> threading.Thread:
    def wait() -> None:
        for _ in range(500):
            if (world.site.ctl / "started").exists():
                return act()
            time.sleep(0.02)

    t = threading.Thread(target=wait, daemon=True)
    t.start()
    return t


def test_the_window_ends_a_trainer_that_ignores_it(world: World) -> None:
    world.site.next("train", "stubborn")
    night = Night(world.store, grace_s=0.5, poll_s=0.02)
    _during(world, lambda: setattr(night, "end", time.time() + 1.0))
    with pytest.raises(NotNow, match="window"):
        world.retrain(night).go()
    assert night.end is not None and time.time() < night.end + 2
    with pytest.raises(ProcessLookupError):
        os.kill(int((world.site.ctl / "started").read_text()), 0)
    c = world.store.cycle()
    assert c is not None and (c.state, c.failures) == ("training", 0)


def test_a_signal_ends_the_night(world: World) -> None:
    world.site.next("train", "sleep")
    night = Night(world.store, grace_s=5, poll_s=0.02)
    _during(world, lambda: setattr(night, "signalled", True))
    with pytest.raises(NotNow, match="signal"):
        world.retrain(night).go()


def test_a_person_who_needs_the_gpu_gets_it(world: World) -> None:
    world.site.next("train", "polite")  # saves and ends when the yield file appears
    night = Night(world.store, grace_s=20, poll_s=0.02)

    def ask() -> None:
        assert Slots().holds(night.held.lease)  # type: ignore[union-attr,arg-type]
        Slots().want("gpu")

    _during(world, ask)
    began = time.monotonic()
    with pytest.raises(NotNow, match="person"):
        world.retrain(night, slot="gpu").go()
    assert time.monotonic() - began < 15 and night.held is None
    assert not Slots().words("gpu").startswith("held")


def test_a_taken_slot_is_another_night(world: World) -> None:
    assert Slots().take("gpu", "somebody") is not None
    with pytest.raises(NotNow, match="slot_busy"):
        world.retrain(slot="gpu", slot_wait_s=0).go()
    assert world.site.calls("train") == []


def test_a_decision_at_dawn_is_carried_out_the_next_night(world: World) -> None:
    night = Night(world.store, poll_s=0.02)
    job = world.retrain(night)
    job.say = lambda state, _r: setattr(night, "signalled", state == "decided")
    with pytest.raises(NotNow, match="signal"):
        job.go()
    assert world.site.calls("promote") == []
    c = world.retrain().go()
    assert c is not None and c.state == "live"


def test_windows() -> None:
    cfg = config_from({"window": {"start": "23:00", "end": "05:00", "grace_s": 600}})

    def at(h: int, m: int = 0) -> Any:
        w = window(cfg, datetime(2026, 1, 10, h, m))
        return w and tuple(f"{x:%d %H:%M}" for x in w)

    assert at(23, 30) == at(21, 30) == ("10 23:00", "11 05:00")
    assert at(4, 0) == ("09 23:00", "10 05:00")
    assert at(4, 55) is None and at(12) is None and at(20, 59) is None
    until = window(cfg, datetime(2026, 1, 10, 12), "06:00")
    assert until == (datetime(2026, 1, 10, 12), datetime(2026, 1, 11, 6))


# -- the harness as evaluator ----------------------------------------------------------------------


def test_the_harness_gets_a_command_it_understands(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    from llm_gate.eval import cli as eval_cli

    (world.state / "eval" / "tasks").mkdir()
    (world.state / "eval" / "tasks" / "t.json").write_text("{}")
    cfg = world.site.config(eval={"skip_tasks": ["x/1"]})
    h = Harness(cfg)
    assert h.fingerprint(1) != h.fingerprint(2)
    assert h.fingerprint(1) != Harness(replace(cfg, base="b")).fingerprint(1)
    with pytest.raises(Failed, match="no_taskset"):
        Harness(replace(cfg, taskset="none")).fingerprint(1)
    d = world.tmp / "r2"
    d.mkdir()
    now = datetime.now().astimezone()
    row = {"id": "a", "kind": "commit", "task_metric": "tests", "passed": True}
    results = [
        {**row, "calls": 3, "invalid_calls": 1},
        {**row, "id": "b", "passed": False, "error": "HTTP 503: x"},
        {**row, "id": "c", "kind": "function", "task_metric": "similarity", "error": "HTTP 400"},
    ]
    doc = {"started": now.isoformat(), "complete": False, "results": results}
    (d / "run.json").write_text(json.dumps(doc))
    seen: list[Any] = []
    code = {"exit": 0}

    def run(_night: Night, argv: Any, _what: str, **kw: Any) -> Ended:
        monkeypatch.setattr(eval_cli, "cmd_run", lambda a: seen.append((a, kw["env"])) or 0)
        assert eval_cli.main(argv[3:]) == 0
        if not code["exit"]:
            (d / "run.json").write_text(json.dumps({**doc, "complete": True}))
        return Ended(code["exit"])

    monkeypatch.setattr(Night, "run", run)
    night = Night(world.store)
    code["exit"] = 3
    with pytest.raises(NotNow, match="eval_paused"):
        h.measure(night, d, 2, 1, lambda: "")
    code["exit"] = 0
    h.measure(night, d, 2, 1, lambda: "")
    a, env = seen[-1]
    assert (a.model, a.start_repeat, a.repeats, a.subset) == ("candidate", 2, 1, "full")
    assert a.resume == str(d / "run.json") and a.skip_tasks == ["x/1"] and a.out_dir == str(d)
    assert env["LLM_GATE_EVAL_MODELS"] == "candidate" and SECRET not in env.values()
    got = h.result(d)
    assert got is not None and (got["a"].score, got["a"].invalid, got["a"].tools) == (1.0, 1, True)
    assert got["b"].error and not got["c"].error and not got["c"].primary
    old = {**doc, "complete": True, "started": (now - timedelta(days=31)).isoformat()}
    (d / "run.json").write_text(json.dumps(old))
    assert h.result(d) is None


# -- the night as a whole -----------------------------------------------------------------------------


def _night(world: World, **over: Any) -> dict[str, Any]:
    cfg = world.site.config(**over)
    world.store.prepare()

    def make(cfg: Any, store: Store, night: Night, **kw: Any) -> Retrain:
        return Retrain(
            cfg,
            store,
            night,
            evaluator=world.evaluator,
            is_private=lambda _m: world.private,
            live_check=lambda _m: world.live,
            **kw,
        )

    return Nightly(cfg, world.store, retrain=make, poll_s=0.02).run()


def test_nothing_private_reaches_the_report_the_notice_or_the_events(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A project name, a path and a secret in everything the loop sees: the site's paths
    and output, the dataset, the base's name, the usage file, an exception's text."""
    from llm_gate.owner import notify

    usage = world.state / "gateway" / "usage"
    usage.mkdir(parents=True)
    line = {"model": f"Acme-{SECRET}", "status": 200, "seconds": 1, "tool_calls": 2}
    (usage / f"{datetime.now():%Y-%m-%d}.jsonl").write_text(json.dumps(line) + "\n{broken\n")
    told: list[Any] = []
    monkeypatch.setattr(notify, "notify", lambda *a, **kw: told.append((a, kw)))
    steps = {"steps": {"index": "off", "usage": True}, "serve": {"base": f"Acme {SECRET}"}}
    docs = []
    for scores, do in (((35, 15), "exit 1"), ((35, 15), ""), ((15, 15), "")):
        world.scores(*scores)
        world.site.next("promote", do)
        docs.append(_night(world, retrain={"every_days": 0, "min_new_examples": 0}, **steps))
        nightly.tell(world.site.config(), docs[-1])

    class Boom:
        def __init__(self, *_a: Any, **_kw: Any) -> None:
            pass

        def due(self) -> bool:
            raise RuntimeError(f"/home/someone/Acme {SECRET}")

    world.store.prepare()
    cfg = world.site.config(**steps)
    docs.append(Nightly(cfg, world.store, retrain=Boom).run())  # type: ignore[arg-type]
    assert [d["ok"] for d in docs] == [False, True, True, False]
    assert docs[0]["steps"]["retrain"]["reason"] == "promote_failed"
    assert docs[1]["steps"]["usage"]["models"] == {
        "other": {"requests": 1, "failed": 0, "seconds": 1, "completion_tokens": 0, "tool_calls": 2}
    }
    root = world.store.root
    everything = [json.dumps(docs), json.dumps(told), (root / "events.jsonl").read_text()]
    everything += [p.read_text() for p in (root / "reports").iterdir()]
    everything += [report.render(d) for d in docs]
    assert [kw["key"] for _a, kw in told] == ["loop.failed", "loop.live", "loop.kept"]
    assert all(kw["priority"] == "low" for _a, kw in told)
    for text in everything:
        for planted in ("acme", SECRET, str(world.tmp).lower(), "/home/", "words about"):
            assert planted.lower() not in text.lower()
    # The planted words were there to be found.
    logs = "".join(p.read_text() for p in (root / "logs").iterdir())
    assert "site-Acme" in logs


def test_a_failed_step_does_not_stop_the_others_and_every_word_is_known(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Nightly, "index", lambda _self: 1 / 0)
    doc = _night(world, steps={"index": "check"})
    assert not doc["ok"] and doc["steps"]["index"] == {"status": "failed", "reason": "error"}
    assert doc["steps"]["retrain"]["state"] == "live"
    text = report.render(doc)
    assert "Needs a look" in text and "Better:" in text
    import re

    source = "".join(p.read_text() for p in Path(str(cli.__file__)).parent.glob("*.py"))
    used = re.findall(r'(?:Failed|NotNow|Refused)\(\s*"(\w+)"', source)
    used += re.findall(r'self\._finish\(c, "\w+", "(\w+)"\)', source)
    assert len(used) > 25 and set(used) - {"better"} <= set(report.REASONS)


def test_outside_the_window_nothing_is_started(world: World) -> None:
    start = datetime.now() + timedelta(hours=5)
    w = {"start": f"{start:%H:%M}", "end": f"{start + timedelta(hours=1):%H:%M}"}
    doc = _night(world, window=w)
    assert doc["ok"] and doc["steps"]["retrain"] == {
        "status": "not now",
        "reason": "outside_window",
    }
    assert world.store.cycle() is None


def test_the_small_steps(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    ran: list[tuple[str, ...]] = []

    def run(_night: Night, argv: Any, what: str, **_kw: Any) -> Ended:
        ran.append((what, *argv[2:]))
        return Ended(1 if what == "index" else 0)

    monkeypatch.setattr(Night, "run", run)
    over: dict[str, Any] = {
        "steps": {"index": "run", "tune": True, "usage": False},
        "retrain": {"enabled": False},
    }
    doc = _night(world, **over)
    assert doc["steps"]["index"] == {"status": "failed", "reason": "command_failed", "exit": 1}
    assert doc["steps"]["tune"] == {"status": "ok"} and "retrain" not in doc["steps"]
    _night(world, **over)
    assert [r[0] for r in ran] == ["index", "tune", "index"]  # tuning has its own rhythm
    assert ran[0][1:] == ("llm_gate.knowledge", "index", "--refresh", "nightly")


# -- the command -------------------------------------------------------------------------------------


@pytest.fixture
def site_yaml(world: World, monkeypatch: pytest.MonkeyPatch) -> Callable[..., None]:
    import yaml

    monkeypatch.setattr(store_mod, "machine_id", lambda: "m1")
    (world.tmp / "config").mkdir()
    monkeypatch.setenv(
        "LLM_GATE_CONFIG_ROOT",
        f"{Path(str(cli.__file__)).parents[1] / 'defaults'}{os.pathsep}{world.tmp / 'config'}",
    )

    def write(**over: Any) -> None:
        text = yaml.safe_dump(world.site.raw(**over))
        (world.tmp / "config" / "loop.yaml").write_text(text)

    return write


def test_off_by_default(world: World, capsys: Any) -> None:
    cfg = load_config()
    assert not (cfg.enabled or cfg.retrain or cfg.promote or cfg.tune)
    assert cfg == config_from({}) and cfg.index == "check"
    assert cli.main(["run"]) == 0 and "off" in capsys.readouterr().err
    assert cli.main(["run", "--dry-run"]) == 0 and cli.main(["status"]) == 0
    assert cli.main(["resolve"]) == 3
    assert not world.store.root.exists()


def test_a_dry_run_writes_nothing(world: World, site_yaml: Any, capsys: Any) -> None:
    site_yaml()
    assert cli.main(["run", "--dry-run", "--until", "06:00"]) == 0
    out = capsys.readouterr().out
    assert "a new one is due" in out and "window:" in out
    site_yaml(eval={"taskset": ""}, commands={"rollback": []})
    assert cli.main(["run", "--dry-run"]) == 2
    out = capsys.readouterr().out
    assert "eval.taskset is empty" in out and "commands.rollback is empty" in out
    assert cli.main(["run"]) == 2
    assert not world.store.root.exists() and world.site.calls() == []


def test_a_config_that_cannot_be_meant(world: World) -> None:
    for raw in (
        {"window": {"start": "01:00"}},
        {"window": {"start": "1am", "end": "2am"}},
        {"commands": {"train": "train.sh --fast"}},
        {"steps": {"index": "sometimes"}},
        {"decide": {"confidence": 95}},
        {"serve": {"name": "a b"}},
    ):
        with pytest.raises(ConfigError):
            config_from(raw)
    assert config_from({"steps": {"index": False}}).index == "off"
    loose = config_from({"enabled": "yes", "promote": 1, "retrain": {"enabled": "true"}})
    assert not (loose.enabled or loose.promote or loose.retrain)


def test_one_run_at_a_time_and_no_program_left_over(
    world: World, site_yaml: Any, capsys: Any
) -> None:
    site_yaml(retrain={"enabled": False})
    world.store.prepare()
    with world.store.lock() as mine:
        assert mine and cli.main(["run"]) == 3
    left = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        record = world.store.adopt(left.pid, "train")
        assert cli.main(["run"]) == 3 and "train" in capsys.readouterr().err
        assert cli.main(["abandon"]) == 3
        # The same number, but another process: not ours.
        record.write_text(json.dumps({"pid": left.pid, "what": "train", "start": "1"}))
        assert cli.main(["run"]) == 0 and not record.exists()
    finally:
        left.kill()
        left.wait()


def test_sigterm_ends_the_command_with_a_report(world: World, site_yaml: Any) -> None:
    site_yaml()
    world.store.prepare()
    c = world.store.new_cycle(datetime.now())
    at = world.datasets / f"loop-{c.id}"
    write_dataset(at, 5, world.lock)
    c.state, c.dataset = "training", {"path": str(at), "lock_id": world.lock, "examples": 5}
    c.dataset["new"] = 5
    world.store.save(c)
    world.site.next("train", "sleep")
    p = subprocess.Popen([sys.executable, "-m", "llm_gate.loop", "run"], stdout=subprocess.PIPE)
    try:
        for _ in range(1000):
            if (world.site.ctl / "started").exists():
                break
            time.sleep(0.02)
        p.send_signal(signal.SIGTERM)
        out, _ = p.communicate(timeout=30)
    finally:
        p.kill()
    assert p.returncode == 0 and b"the run was stopped" in out
    last = report.latest(world.store)
    assert last is not None and last["steps"]["retrain"]["reason"] == "signal"
    assert world.store.orphans() == []


def test_promote_roll_back_and_abandon_by_hand(
    world: World, site_yaml: Any, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    monkeypatch.setattr(cli, "Retrain", lambda *a: world.retrain())
    site_yaml(promote=False)
    c = world.retrain(promote=False).go()
    assert c is not None and c.state == "would_promote"
    assert cli.main(["promote", "nothing"]) == 1
    world.private = False
    assert cli.main(["promote", c.id]) == 4
    world.private = True
    assert cli.main(["promote", c.id]) == 0
    capsys.readouterr()
    assert cli.main(["resolve"]) == 0
    assert capsys.readouterr().out.strip() == str(world.store.resolve())
    assert cli.main(["status"]) == 0 and f"in use: model {c.id}" in capsys.readouterr().out
    assert cli.main(["status", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["serving"]["current"] == c.id
    assert cli.main(["rollback"]) == 0 and cli.main(["resolve"]) == 3
    assert cli.main(["rollback"]) == 3  # and not forward again
    assert world.site.calls("rollback")[0][1] == {"--artifact": "none"}
    # A cycle under way.
    assert cli.main(["abandon"]) == 0
    world.store.new_cycle(datetime.now())
    assert cli.main(["abandon"]) == 0 and world.store.cycle() is None
    assert world.store.finished()[-1].reason == "by_person"


def test_rollback_goes_to_the_model_before(world: World) -> None:
    first = world.retrain(retrain={"every_days": 0}).go()
    world.evaluator.scores["candidate"] = lambda r: repeat(35)
    second = world.retrain(retrain={"every_days": 0, "min_new_examples": 0}).go()
    assert first is not None and second is not None and second.state == "kept"  # no better
    st = world.store
    st.record_decision(second.id, "promote", {})
    st.serve(second.id, first.id)
    assert world.retrain().roll_back() == first.id and st.serving()["current"] == first.id
    assert st.resolve() == st.promotable(first.id)
    assert world.retrain().roll_back() is None and st.resolve() is None


def test_health_has_a_line_only_when_the_loop_is_on(
    world: World, site_yaml: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    from llm_gate import health

    h = health.Health(state=world.state, probe=lambda *_a, **_kw: 0, run=lambda _argv: "")
    assert "loop" not in {c.name for c in h.all()}
    site_yaml()
    by = {c.name: c for c in h.all()}
    assert by["loop"].status == health.WARN and "no night" in by["loop"].text
    doc = _night(world)
    assert doc["ok"] and h.loop().status == health.OK and "in use" in h.loop().text
    h.now = lambda: datetime.now() + timedelta(hours=40)
    assert h.loop().status == health.WARN
    c = world.store.finished()[-1]
    (world.store.model(c.id) / "seal.json").unlink()
    assert h.loop().status == health.FAIL
    assert "pętla" in health.sentence([h.loop()], "pl")

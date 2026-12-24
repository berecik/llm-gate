# SPDX-License-Identifier: AGPL-3.0-or-later
"""GPU slots: leases, expiry, a person's precedence, ``llm-gate slot``, and how
the cascade, the ladder, bulk embedding, the gateway and ``health`` honour them."""

from __future__ import annotations

import io
import json
import os
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, Reply, text, tools
from test_cascade import (  # noqa: F401 — _env is an autouse fixture
    FIX,
    FakeSup,
    _env,
    by_model,
    cascade,
    hops,
    make_repo,
)
from test_ladder import ladder, rules, split, statuses, sup, task

import llm_gate
from llm_gate.agent import trace as tr
from llm_gate.agent.cascade_cli import run_cascade
from llm_gate.agent.ladder_cli import run_ladder
from llm_gate.agent.settings import Settings, agent_config
from llm_gate.agent.supervisor import Verdict
from llm_gate.gateway.passthrough import CodeModel, NoUpstream, Passthrough, Upstream
from llm_gate.gateway.passthrough import code_models_from_config as code_models
from llm_gate.health import Health
from llm_gate.knowledge.compute_pool import ComputePool, Worker
from llm_gate.mesh import Mesh
from llm_gate.slots import LEASE_ENV, WANTED_S, Held, Lease, SlotBusy, Slots, configured, main

HEADER = "X-LLM-Gate-Priority"


@pytest.fixture(autouse=True)
def _slot_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_GATE_SLOT_DIR", str(tmp_path / "slots"))


class Clock:
    """Wall and monotonic time that pass only while somebody sleeps."""

    def __init__(self) -> None:
        self.now = 1_800_000_000.0
        self.on_sleep: Callable[[], None] = lambda: None

    def __call__(self) -> float:
        return self.now

    def sleep(self, s: float) -> None:
        self.now += s
        self.on_sleep()


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def slots(tmp_path: Path, clock: Clock) -> Slots:
    return Slots(tmp_path / "s", clock=clock)


def held(slots: Slots, clock: Clock, **kw: Any) -> Held:
    kw = {"beat_s": 3600.0, **kw}  # renewed by hand
    return Held("gpu", "job", slots=slots, sleep=clock.sleep, monotonic=clock, **kw)


def take(slots: Slots, owner: str = "other") -> Lease:
    lease = slots.take("gpu", owner)
    assert lease is not None
    return lease


def until(cond: Callable[[], bool], timeout: float = 10.0) -> None:
    end = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < end, "timed out"
        time.sleep(0.01)


# -- leases ---------------------------------------------------------------------------------


def test_one_holder_at_a_time(slots: Slots) -> None:
    a = take(slots, "a")
    assert slots.take("gpu", "b") is None
    assert slots.take("other-gpu", "b") is not None
    assert slots.words("gpu").startswith("held by a")
    assert not slots.release(Lease("gpu", "wrong"))
    assert slots.release(a) and not slots.release(a)
    assert slots.words("gpu") == "free"
    take(slots, "b")
    assert (slots.dir / "gpu.json").stat().st_mode & 0o777 == 0o600


def test_a_crashed_holder_expires(slots: Slots, clock: Clock) -> None:
    a = take(slots, "a")
    clock.now += 100
    assert slots.renew(a) == "ok"
    clock.now += 119
    assert slots.take("gpu", "b") is None
    clock.now += 2
    assert slots.renew(a) == "ok"  # late, but nobody took it
    clock.now += 121
    take(slots, "b")
    assert slots.renew(a) == "lost" and not slots.release(a)


def test_an_unreadable_lease_counts_until_it_is_old(slots: Slots, clock: Clock) -> None:
    slots.release(take(slots))
    p = slots.dir / "gpu.json"
    p.write_text("{half")
    os.utime(p, (clock.now, clock.now))
    assert slots.take("gpu", "b") is None and "unreadable" in slots.words("gpu")
    clock.now += 121
    take(slots, "b")


def test_a_clock_that_was_set_back_does_not_block_for_long(slots: Slots, clock: Clock) -> None:
    take(slots)
    clock.now -= 3600
    assert slots.take("gpu", "b") is not None


def test_a_person_keeps_jobs_off_for_a_while(slots: Slots, clock: Clock) -> None:
    a = take(slots, "a")
    slots.want("gpu")
    assert slots.renew(a) == "yield" and "person" in slots.words("gpu")
    slots.release(a)
    assert slots.take("gpu", "b") is None
    clock.now += WANTED_S + 1
    take(slots, "b")


@pytest.mark.parametrize("bad", ["", "../x", "GPU", "a/b", "x" * 33, "a b"])
def test_names_are_plain(slots: Slots, bad: str) -> None:
    with pytest.raises(ValueError):
        slots.take(bad, "me")
    with pytest.raises(ValueError):
        slots.take("gpu", "some one")


def test_two_processes_race_and_one_wins(tmp_path: Path) -> None:
    code = (
        "import sys; from pathlib import Path; from llm_gate.slots import Slots; "
        "sys.stdin.readline(); print(Slots(Path(sys.argv[1])).take('gpu', 'p') is not None)"
    )
    ps = [
        subprocess.Popen(
            [sys.executable, "-c", code, str(tmp_path / "s")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env=child_env(),
        )
        for _ in range(4)
    ]
    for p in ps:
        assert p.stdin is not None
        p.stdin.write("\n")
        p.stdin.flush()
    assert sorted(p.communicate(timeout=30)[0].strip() for p in ps) == ["False"] * 3 + ["True"]


def child_env() -> dict[str, str]:
    return {**os.environ, "PYTHONPATH": str(Path(llm_gate.__file__).parents[1])}


# -- a job that holds a slot ------------------------------------------------------------------


def test_waiting_is_bounded_and_says_who_has_it(slots: Slots, clock: Clock) -> None:
    other = take(slots, "trainer")
    clock.on_sleep = lambda: slots.renew(other) and None
    start = clock.now
    with pytest.raises(SlotBusy, match="held by trainer.*waited 5 min"):
        held(slots, clock, wait_s=300).acquire()
    assert clock.now - start == pytest.approx(300)


def test_a_holder_gives_way_to_a_person_between_rounds(slots: Slots, clock: Clock) -> None:
    with held(slots, clock, wait_s=600) as h:
        first = h.lease
        assert first is not None
        with h.round():
            slots.want("gpu")
            h.asked = slots.renew(first)
            assert slots.holds(first)  # never in the middle of one
        start = clock.now
        with h.round():
            assert h.lease is not None and h.lease != first
        assert clock.now - start >= WANTED_S - 2
    assert slots.words("gpu") == "free"


def test_a_holder_that_does_not_get_it_back_gives_up_for_good(slots: Slots, clock: Clock) -> None:
    h = held(slots, clock, wait_s=30).acquire()
    slots.want("gpu")
    h.asked = "yield"
    with pytest.raises(SlotBusy, match="person"), h.round():
        raise AssertionError
    then = clock.now
    with pytest.raises(SlotBusy), h.round():
        raise AssertionError
    assert clock.now == then  # at once
    h.close()


def test_threads_share_one_lease_and_yield_together(slots: Slots, clock: Clock) -> None:
    h = held(slots, clock, wait_s=600).acquire()
    first, inside, leave = h.lease, threading.Event(), threading.Event()

    def long_round() -> None:
        with h.round():
            inside.set()
            assert leave.wait(10)

    t = threading.Thread(target=long_round)
    t.start()
    assert inside.wait(10)
    with h.round():
        assert h.lease == first
    h.asked = "yield"
    got: list[Any] = []

    def next_round() -> None:
        with h.round():
            got.append(h.lease)

    t2 = threading.Thread(target=next_round)
    t2.start()
    time.sleep(0.05)
    assert first is not None and not got and slots.holds(first)  # the other is still at work
    leave.set()
    t.join(10)
    t2.join(10)
    assert got and got[0] != first
    h.close()


def test_the_lease_is_renewed_in_the_background(tmp_path: Path) -> None:
    s = Slots(tmp_path / "s")
    with Held("gpu", "job", slots=s, ttl_s=1, beat_s=0.05) as h:
        time.sleep(1.2)
        assert s.take("gpu", "b") is None
        s.want("gpu")
        until(lambda: h.asked == "yield")


def test_a_job_inside_slot_run_uses_its_lease(
    slots: Slots, clock: Clock, monkeypatch: pytest.MonkeyPatch
) -> None:
    outer = take(slots, "night")
    monkeypatch.setenv(LEASE_ENV, f"gpu:{outer.id}")
    with held(slots, clock) as h:
        assert h.adopted
        with h.round():
            pass
    assert slots.holds(outer)  # not ours to give back
    h = held(slots, clock).acquire()
    slots.release(outer)
    with pytest.raises(SlotBusy, match="gone"), h.round():
        pass
    with held(slots, clock) as h2:  # an old lease means nothing
        assert not h2.adopted


def test_a_directory_that_cannot_be_used_is_busy_with_a_reason(tmp_path: Path) -> None:
    (tmp_path / "file").write_text("")
    with pytest.raises(SlotBusy, match="cannot be used"):
        Held("gpu", "job", slots=Slots(tmp_path / "file" / "s")).acquire()


# -- the command line ---------------------------------------------------------------------------


def test_take_renew_release_status(capsys: Any, tmp_path: Path) -> None:
    assert main(["take", "gpu", "--owner", "me", "--purpose", "train"]) == 0
    lease = capsys.readouterr().out.strip()
    assert main(["take", "gpu", "--owner", "you"]) == 1
    assert "held by me (train)" in capsys.readouterr().err
    assert main(["wait", "gpu", "--timeout", "0"]) == 1
    assert main(["renew", "gpu", lease]) == 0
    Slots().want("gpu")
    assert main(["renew", "gpu", lease]) == 3
    assert main(["status"]) == 0
    out = capsys.readouterr().out
    assert str(tmp_path / "slots") in out and "held by me" in out
    assert main(["status", "--json"]) == 0
    got = json.loads(capsys.readouterr().out)
    assert got["directory"] == str(tmp_path / "slots") and got["second_directory"] is None
    assert got["slots"][0]["owner"] == "me" and got["slots"][0]["wanted"] is True
    assert main(["release", "gpu", lease]) == 0
    assert main(["renew", "gpu", lease]) == 4 and main(["release", "gpu", lease]) == 4
    assert main(["take", "GPU", "--owner", "me"]) == 2


def test_run_holds_the_slot_and_passes_the_exit_code(tmp_path: Path, capsys: Any) -> None:
    out = tmp_path / "out"
    script = (
        f'echo "$LLM_GATE_SLOT_LEASE" > {out}; cat "$LLM_GATE_SLOT_DIR/gpu.json" >> {out}; exit 7'
    )
    assert main(["run", "gpu", "--owner", "me", "--", "sh", "-c", script]) == 7
    env, data = out.read_text().split("\n", 1)
    assert env == f"gpu:{json.loads(data)['id']}"
    assert Slots().words("gpu") == "free"
    assert main(["run", "gpu", "--owner", "me", "--", "/no/such/program"]) == 127
    assert main(["run", "gpu", "--owner", "me"]) == 2
    assert Slots().words("gpu") == "free"
    take(Slots(), "other")
    assert main(["run", "gpu", "--owner", "me", "--", "touch", str(tmp_path / "no")]) == 75
    assert "held by other" in capsys.readouterr().err and not (tmp_path / "no").exists()


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGINT])
def test_run_forwards_signals_and_gives_the_slot_back(tmp_path: Path, sig: int) -> None:
    script = "trap 'echo stopped; exit 9' TERM INT; echo ready; while :; do sleep 0.05; done"
    argv = [sys.executable, "-m", "llm_gate.gateway", "slot", "run", "gpu", "--owner", "me", "--"]
    p = subprocess.Popen(
        [*argv, "sh", "-c", script],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        text=True,
        env=child_env(),
        start_new_session=True,
    )
    assert p.stdout is not None and p.stdout.readline() == "ready\n"
    assert Slots().status("gpu")["held"]
    p.send_signal(sig)
    out, _ = p.communicate(timeout=20)
    assert out == "stopped\n" and p.returncode == 9
    assert Slots().words("gpu") == "free"


def test_run_can_be_stopped_while_it_waits(tmp_path: Path) -> None:
    take(Slots(), "other")
    argv = [sys.executable, "-m", "llm_gate.gateway", "slot", "run", "gpu", "--owner", "me"]
    p = subprocess.Popen(
        [*argv, "--wait", "60", "--", "touch", str(tmp_path / "no")], env=child_env()
    )
    time.sleep(1.5)
    p.send_signal(signal.SIGTERM)
    assert p.wait(timeout=20) == 128 + signal.SIGTERM
    assert not (tmp_path / "no").exists()


# -- the directory --------------------------------------------------------------------------


def test_the_directory_follows_no_redirection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LLM_GATE_SLOT_DIR")
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "xdg"))
    plain = Slots().dir
    assert plain == tmp_path / "xdg" / "llm-gate" / "slots"
    for var in ("LLM_GATE_STATE_DIR", "LLM_GATE_RUNTIME_DIR", "BLAZEN_RUNTIME_DIR"):
        monkeypatch.setenv(var, str(tmp_path / var))
    code = (
        "from pathlib import Path; from llm_gate import paths; from llm_gate.slots import Slots\n"
        f"d = lambda: Path({str(tmp_path / 'host')!r})\n"
        "paths.set_host_dirs(state=d, runtime=d, models=d)\n"
        "print(Slots().take('gpu', 'host') is not None)"
    )
    argv = [sys.executable, "-c", code]

    def host() -> str:
        r = subprocess.run(argv, env=child_env(), capture_output=True, text=True, check=True)
        return r.stdout.strip()

    assert host() == "True"
    assert Slots().dir == plain and Slots().take("gpu", "shell") is None
    Slots().release(Lease("gpu", Slots().status("gpu")["lease"]))
    take(Slots(), "shell")
    assert host() == "False"


def test_without_a_runtime_directory(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_GATE_SLOT_DIR")
    monkeypatch.delenv("XDG_RUNTIME_DIR")
    uid = os.getuid()
    monkeypatch.setattr("llm_gate.slots._own_dir", lambda _p: True)
    assert Slots().dir == Path(f"/run/user/{uid}/llm-gate/slots")
    monkeypatch.setattr("llm_gate.slots._own_dir", lambda _p: False)
    assert Slots().dir == Path(f"/tmp/llm-gate-{uid}/slots")


def test_somebody_elses_directory_is_not_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LLM_GATE_SLOT_DIR")
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "llm-gate").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(PermissionError):
        Slots().take("gpu", "me")


def test_status_warns_about_leases_in_the_default_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path / "xdg"))
    home = Slots(tmp_path / "xdg" / "llm-gate" / "slots")
    lease = take(home, "trainer")
    assert main(["status", "--json"]) == 5
    got = capsys.readouterr()
    assert "WARNING" in got.err and str(home.dir) in got.err
    assert json.loads(got.out)["second_directory"] == {"directory": str(home.dir), "held": ["gpu"]}
    home.release(lease)
    assert main(["status"]) == 0 and "WARNING" not in capsys.readouterr().err
    take(home, "trainer")
    monkeypatch.delenv("LLM_GATE_SLOT_DIR")
    assert main(["status"]) == 0  # the default directory itself


# -- a yield, seen from a shell ---------------------------------------------------------------


def test_status_says_since_when_a_yield_is_asked(slots: Slots, clock: Clock) -> None:
    slots.want("gpu")
    s = slots.status("gpu")
    assert s["wanted"] and s["yield_asked"] is False and s["yield_asked_since"] is None
    clock.now += WANTED_S + 1
    lease = take(slots)
    first = clock.now
    for _ in range(3):
        slots.want("gpu")
        clock.now += 35
    s = slots.status("gpu")
    assert s["yield_asked"] is True and s["yield_asked_since"] == first
    assert slots.renew(lease) == "yield"
    clock.now += 30
    assert slots.status("gpu")["held"] and not slots.status("gpu")["yield_asked"]


def test_a_shell_loop_sees_the_yield_file(tmp_path: Path) -> None:
    script = (
        'echo "$LLM_GATE_SLOT_YIELD_FILE"; '
        'while [ ! -e "$LLM_GATE_SLOT_YIELD_FILE" ]; do sleep 0.05; done; echo saved'
    )
    argv = [sys.executable, "-m", "llm_gate.gateway", "slot", "run", "gpu", "--owner", "me", "--"]
    p = subprocess.Popen(
        [*argv, "sh", "-c", script], stdout=subprocess.PIPE, text=True, env=child_env()
    )
    assert p.stdout is not None
    flag = Path(p.stdout.readline().strip())
    assert flag.is_absolute() and flag.parent == tmp_path / "slots" and not flag.exists()
    Slots().want("gpu")
    out, _ = p.communicate(timeout=20)
    assert out == "saved\n" and p.returncode == 0 and not flag.exists()


# -- the cascade and the ladder -------------------------------------------------------------------


def _agent_config(monkeypatch: pytest.MonkeyPatch, url: str, **cascade_cfg: Any) -> None:
    def load() -> Settings:
        cfg = agent_config()
        cfg["gate_urls"] = [url]
        cfg["cascade"] = {**cfg["cascade"], **cascade_cfg}
        s = Settings.from_config(cfg, environ={"LLM_GATE_TOKEN": "t0ken"})
        s.url, s.token = url, "t0ken"
        return s

    monkeypatch.setenv("LLM_GATE_URL", url)  # for the workers
    for mod in ("cascade_cli", "ladder_cli"):
        monkeypatch.setattr(f"llm_gate.agent.{mod}.load_settings", load)


@pytest.mark.parametrize("run", [run_cascade, run_ladder])
def test_a_busy_slot_means_exit_5_and_no_call_at_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, run: Any
) -> None:
    repo = make_repo(tmp_path / "proj")
    take(Slots(), "trainer")
    monkeypatch.setattr(
        "llm_gate.agent.supervisor.run_child",
        lambda *_a: pytest.fail("Claude was called because the GPU is busy"),
    )
    out = io.StringIO()
    with FakeModel([]) as f:
        _agent_config(monkeypatch, f.url, slot="gpu", slot_wait_s=0)
        assert run(repo, "fix", output="json", out=out) == 5
        assert not f.bodies
    got = json.loads(out.getvalue())
    assert got["status"] == got["stop_reason"] == "busy" and "held by trainer" in got["error"]
    assert not tr.traces()


def test_a_run_holds_the_slot_and_says_it_is_a_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = make_repo(tmp_path / "proj")
    seen: list[str] = []

    def answer(body: dict[str, Any], idx: int) -> Reply:
        seen.append(Slots().status("gpu").get("owner", "nobody"))
        return text("no")

    out = io.StringIO()
    with FakeModel(answer) as f:
        _agent_config(monkeypatch, f.url)
        run_cascade(
            repo, "fix", output="json", local_only=True, slot="gpu", fix_baseline=True, out=out
        )
        assert seen and set(seen) == {"llm-gate-cascade"}
        assert {h.get(HEADER) for h in f.headers} == {"batch"}
        assert Slots().words("gpu") == "free"
        f.headers.clear()
        run_cascade(
            repo, "fix", output="json", local_only=True, fix_baseline=True, out=io.StringIO()
        )
        assert f.headers and all(HEADER not in h for h in f.headers)


class Lost(Held):
    """A slot that is given up before round ``after``."""

    def __init__(self, after: int) -> None:
        super().__init__("gpu", "job")
        self.after, self.n = after, 0

    def round(self, max_wait: float = 0.0) -> Any:
        self.n += 1
        if self.n > self.after:
            self._gave_up = "slot 'gpu' is held by trainer"
        return super().round(max_wait)


@pytest.mark.parametrize("after", [0, 1])
def test_a_slot_lost_on_the_way_never_leads_to_claude(tmp_path: Path, after: int) -> None:
    repo = make_repo(tmp_path / "proj")
    l2 = FakeSup([Verdict("approve")])
    with FakeModel(by_model(gate_code_fast=[text("no")] * 9)) as f:
        c = cascade(f, repo, tmp_path, sups={"2": [l2], "3": [l2]}, deep_model="")
        with Lost(after) as c.slot:
            res = c.run("fix").data
    assert not l2.calls and res["supervisor_calls"] == 0
    assert res["status"] == "failed" and res["chain_end"]["cut"]["kind"] == "slot"
    assert "held by trainer" in res["error"]
    assert not [h for h in hops(res, "worker") if h["verdict"] == "unavailable"]


def test_a_ladder_that_loses_its_slot_stops_without_claude(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")
    with FakeModel(rules(default="no")) as f:
        lad = ladder(f, repo, tmp_path, top=[split(task("a"), task("b"))], fix=[])
        with Lost(0) as lad.slot:
            res = lad.run("job").data
    assert len(sup(lad, "3").calls) == 1 and not sup(lad, "2").calls  # the split only
    assert set(statuses(res).values()) <= {"failed", "skipped"}
    assert res["status"] == "failed" and res["chain_end"]["cut"]["kind"] == "slot"
    assert not f.bodies


def test_no_round_starts_when_the_wait_took_all_the_time(tmp_path: Path) -> None:
    now = {"t": 0.0}

    class Slow(Held):
        def round(self, max_wait: float = 0.0) -> Any:
            now["t"] += 100
            return super().round(max_wait)

    repo = make_repo(tmp_path / "proj")
    with FakeModel([]) as f:
        c = cascade(f, repo, tmp_path, deep_model="", max_time_s=60)
        c.clock = lambda: now["t"]
        with Slow("gpu", "job") as c.slot:
            res = c.run("fix").data
        assert not f.bodies
    assert res["status"] == "failed" and res["chain_end"]["cut"]["kind"] == "time"


def test_the_deadline_bounds_the_wait_for_the_slot(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = make_repo(tmp_path / "proj")
    take(Slots(), "trainer")
    monkeypatch.setattr("llm_gate.agent.ladder_cli.parse_deadline", lambda _t: time.time() + 0.3)
    with FakeModel([]) as f:
        _agent_config(monkeypatch, f.url)
        started = time.monotonic()
        out = io.StringIO()
        kw: dict[str, Any] = {"slot": "gpu", "slot_wait": 600.0, "deadline": "07:00"}
        assert run_ladder(repo, "fix", output="json", out=out, **kw) == 5
    assert time.monotonic() - started < 20
    assert json.loads(out.getvalue())["schema"] == 1


def test_parallel_tasks_share_the_slot(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", "def add(a, b):\n    return a + b\n")
    top = [split(task("a"), task("b"))]
    mk = [
        ("DO-a", lambda: tools(("write", {"path": "a.txt", "content": "a\n"}))),
        ("DO-b", lambda: tools(("write", {"path": "b.txt", "content": "b\n"}))),
    ]
    with FakeModel(rules(*mk)) as f:
        lad = ladder(f, repo, tmp_path, top=top, parallel=2, allow=("write:**",))
        with Held("gpu", "job") as lad.slot:
            res = lad.run("job").data
    assert statuses(res) == {"a": "ok", "b": "ok"}


# -- bulk embedding ---------------------------------------------------------------------------------


def _pool() -> ComputePool[Any, Any]:
    ws = [
        Worker("big", "gpu-box", "u1", "m", when="always", priority=90, attrs={"slot": "gpu"}),
        Worker("small", "laptop", "u2", "m", when="reachable"),
    ]
    return ComputePool(ws, probe=lambda _w: True)


def test_bulk_embedding_skips_a_busy_gpu_and_catches_up_later() -> None:
    other = take(Slots(), "trainer")
    pool = _pool()
    assert set(pool.map_batches(lambda w, _b: w.name, [1, 2, 3])) == {"small"}
    assert pool.call(lambda w, _b: w.name, 1) == "big"  # one question does not wait
    alone = ComputePool[Any, Any](pool.workers[:1], probe=lambda _w: True)
    assert alone.map_batches(lambda w, _b: w.name, [1, 2]) == [None, None]
    Slots().release(other)
    assert alone.map_batches(lambda w, _b: w.name, [1, 2]) == ["big", "big"]
    assert Slots().words("gpu") == "free"


def test_bulk_embedding_leaves_when_a_person_comes(monkeypatch: pytest.MonkeyPatch) -> None:
    claims: list[Held] = []

    def hold(slot: str) -> Held:
        claims.append(Held(slot, "embed"))
        return claims[-1]

    pool = ComputePool[Any, Any](_pool().workers[:1], probe=lambda _w: True, hold=hold)

    def work(w: Worker, b: int) -> int:
        if b == 1:
            claims[0].asked = "yield"
        return b

    assert pool.map_batches(work, [0, 1, 2, 3]) == [0, 1, None, None]
    assert Slots().words("gpu") == "free"


# -- the gateway ------------------------------------------------------------------------------------


def _gate(slot: str = "gpu") -> tuple[Passthrough, CodeModel]:
    # port 9 on the loopback: refused at once
    m = CodeModel("gate-code", (Upstream("u", ("http://127.0.0.1:9",), slot=slot),))
    return Passthrough({"gate-code": m}), m


def _ask(pt: Passthrough, m: CodeModel, **kw: Any) -> None:
    with pytest.raises(NoUpstream):
        pt.open(m, {"messages": []}, stream=False, **kw)
    pt._down.clear()


def test_a_persons_request_marks_the_slot(tmp_path: Path) -> None:
    pt, m = _gate()
    _ask(pt, m, batch=True)
    time.sleep(0.05)
    assert not Slots().wanted("gpu")
    _ask(pt, m)
    until(lambda: Slots().wanted("gpu"))


def test_marking_never_blocks_fails_or_floods() -> None:
    pt, m = _gate()
    gate, asked = threading.Event(), []

    def stuck(slot: str) -> None:
        asked.append(slot)
        gate.wait(10)
        raise OSError("disk full")

    pt.want = stuck
    started = time.monotonic()
    for _ in range(5):
        _ask(pt, m)
    assert time.monotonic() - started < 5
    gate.set()
    assert asked == ["gpu"]


def test_without_a_slot_the_gateway_does_nothing(tmp_path: Path) -> None:
    pt, m = _gate(slot="")
    pt.want = lambda _s: pytest.fail("nothing to mark")
    _ask(pt, m)
    assert not pt._wanted and not (tmp_path / "slots").exists()


def _mesh(slot: str) -> Mesh:
    res = {"kind": "openai", "url": "http://x", "slot": slot}
    return Mesh({"nodes": {"gpu-box": {"resources": {"llm": {"coder": res}}}}})


def test_the_slot_comes_from_the_mesh() -> None:
    spec = {"gate-code": {"upstreams": ["coder"]}}
    assert code_models(spec, _mesh("gpu"))["gate-code"].upstreams[0].slot == "gpu"
    assert code_models(spec, _mesh("../x"))["gate-code"].upstreams[0].slot == ""
    assert configured(_mesh("gpu")) == ["gpu"] and configured(_mesh("../x")) == []


# -- health -------------------------------------------------------------------------------------------


def test_health_shows_slots_only_when_there_are_some(tmp_path: Path) -> None:
    def names(mesh: Mesh) -> dict[str, str]:
        h = Health(
            llm={},
            rag={},
            mesh=mesh,
            state=tmp_path,
            probe=lambda *_a, **_k: 0,
            run=lambda _argv: "",
        )
        return {c.name: c.text for c in h.all()}

    assert "slots" not in names(Mesh({}))
    assert names(_mesh("gpu"))["slots"] == "gpu free"
    Slots().take("gpu", "trainer")
    assert "held by trainer" in names(Mesh({}))["slots"]


# -- the clock and a lease that is lost while work runs ---------------------------------------


def test_setting_the_wall_clock_ends_no_live_lease(tmp_path: Path) -> None:
    wall, mono = Clock(), Clock()
    mono.now = 5000.0
    slots = Slots(tmp_path / "s", clock=wall, monotonic=mono)
    lease = slots.take("gpu", "a", ttl_s=100)
    assert lease is not None
    for jump in (-600.0, 7200.0):
        wall.now += jump
        assert slots.take("gpu", "b") is None and slots.holds(lease)
        assert slots.status("gpu")["expires_in_s"] == 100
    mono.now += 101  # the holder really is silent
    assert slots.take("gpu", "b") is not None and slots.renew(lease) == "lost"


def test_a_lease_from_before_a_reboot_goes_by_the_wall_clock(tmp_path: Path) -> None:
    wall, mono = Clock(), Clock()
    slots = Slots(tmp_path / "s", clock=wall, monotonic=mono)
    assert slots.take("gpu", "a", ttl_s=100) is not None
    mono.now = 10.0
    assert slots.take("gpu", "b") is None
    wall.now += 101
    assert slots.take("gpu", "b") is not None


def test_a_round_ends_when_its_slot_is_lost(tmp_path: Path) -> None:
    repo, slots = make_repo(tmp_path / "proj"), Slots()
    held = Held("gpu", "night", slots=slots, beat_s=0.05, wait_s=5)
    slow = threading.Event()  # the first answer takes 10 s to begin

    def pick(_body: dict[str, Any], idx: int) -> Reply:
        if idx == 0:  # the lease is gone while the model writes
            assert held.lease is not None
            slots.release(held.lease)
            return text("too late")
        return tools(FIX) if idx == 1 else text("Fixed.")

    with FakeModel(pick) as fake, held:
        handler: Any = fake.server.RequestHandlerClass
        send = handler.send_response

        def late(self: Any, *a: Any) -> None:
            if len(fake.bodies) == 1:
                slow.wait(10)
            send(self, *a)

        handler.send_response = late
        fake.server.handle_error = lambda *_a: None  # type: ignore[method-assign]
        run = cascade(fake, repo, tmp_path)
        run.slot = held
        began = time.monotonic()
        res = run.run("fix add").data
        took = time.monotonic() - began
        slow.set()
    assert took < 8 and res["status"] == "ok" and res["chain_end"]["level"] == "1"
    assert [h["verdict"] for h in hops(res, "worker")] == ["slot_lost", "done"]


@pytest.mark.parametrize("bad", ["nan", "inf", "-1"])
def test_a_time_on_the_slot_command_line_is_a_number(bad: str) -> None:
    assert main(["run", "gpu", "--owner", "a", f"--wait={bad}", "--", "true"]) == 2
    assert main(["take", "gpu", "--owner", "a", f"--ttl={bad}"]) == 2
    assert main(["wait", "gpu", f"--timeout={bad}"]) == 2

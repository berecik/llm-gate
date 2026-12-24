# SPDX-License-Identifier: AGPL-3.0-or-later
"""A gate that is restarted in the middle of a run: a real local server that
goes away and comes back on the same port. The cascade, the ladder, its local
split, the model list and the harness ride through it; a gate that stays away
ends the run without a supervisor call; a slow model is not a missing gate."""

from __future__ import annotations

import errno
import io
import json
import socket
import threading
import time
from collections.abc import Callable
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, Reply, text, tools
from test_cascade import FIX, GOOD, FakeSup, _env, _l2_fix, cascade, hops, make_repo  # noqa: F401
from test_ladder import ladder, rules, split, sup, task, write

from llm_gate.agent import new_cli
from llm_gate.agent.cascade import Cascade, served_models
from llm_gate.agent.client import ChatClient, GateAway, GateError
from llm_gate.agent.gate import away_kind, probe, proxy_away
from llm_gate.agent.headless import Options, run_headless
from llm_gate.agent.ladder import Ladder
from llm_gate.agent.loop import Agent
from llm_gate.agent.permissions import Policy
from llm_gate.agent.settings import GateConfigError, GateSettings, Settings, agent_config
from llm_gate.agent.tools import ToolContext
from llm_gate.dataset.localmodel import LocalGateway, LocalModel, NotNow
from llm_gate.eval import agent as eval_agent
from llm_gate.eval import run as eval_run

STARTED, BACK = "gate not answering, waiting up to", "the gate is back after"


class Gate(FakeModel):
    """The fake model server, able to go away and come back on its port."""

    def __init__(self, script: Any = None) -> None:
        super().__init__(script or [])
        self.server.handle_error = lambda *_a: None  # type: ignore[method-assign]
        self.up = True

    def stop(self) -> None:
        if self.up:
            self.up = False
            super().close()

    close = stop

    def start(self) -> None:
        address, handler = self.server.server_address, self.server.RequestHandlerClass
        self.server = ThreadingHTTPServer(address, handler)  # type: ignore[arg-type]
        self.server.handle_error = lambda *_a: None  # type: ignore[method-assign]
        self.up = True
        threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        ).start()

    def restart(self, away_s: float = 0.4) -> None:
        self.stop()
        threading.Timer(away_s, self.start).start()


def then(act: Callable[[], None], reply: Reply) -> Callable[[], Reply]:
    """``reply``, and the gate goes while it is on its way."""

    def go() -> Reply:
        act()
        return reply

    return go


def scripted(*replies: Reply | Callable[[], Reply]) -> Any:
    def pick(_body: dict[str, Any], idx: int) -> Reply:
        r = replies[idx] if idx < len(replies) else text("I could not do it.")
        return r() if callable(r) else r

    return pick


def waiting(run: Cascade | Ladder, wait_s: float) -> Any:
    """The run with ``gate_wait_s`` set, for it and for its workers."""
    make = run.worker.settings_factory

    def settings() -> Settings:
        s = make()
        s.gate.gate_wait_s = wait_s
        return s

    run.worker.settings_factory = settings
    run.settings = settings()
    return run


def settings(url: str | list[str], wait_s: float = 5.0) -> Settings:
    cfg = agent_config()
    cfg |= {"gate_urls": [url] if isinstance(url, str) else url, "gate_wait_s": wait_s}
    return Settings.from_config(cfg, environ={"LLM_GATE_TOKEN": "t0ken"})


def lines(capsys: pytest.CaptureFixture[str]) -> tuple[int, int]:
    err = capsys.readouterr().err
    return err.count(STARTED), err.count(BACK)


# -- the cascade -------------------------------------------------------------------------------


def test_a_cascade_round_survives_a_restart(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo, s2 = make_repo(tmp_path / "proj"), FakeSup([_l2_fix])
    with Gate() as gate:
        gate.script = scripted(then(gate.restart, tools(FIX)), text("Fixed."))
        run = waiting(cascade(gate, repo, tmp_path, sups={"2": [s2]}, escalate_after=1), 10)
        res = run.run("fix add").data
    assert res["status"] == "ok" and res["chain_end"]["level"] == "1" and not s2.calls
    [worker] = hops(res, "worker")
    assert worker["verdict"] == "done" and worker["gate_wait_s"] > 0
    assert lines(capsys) == (1, 1)  # not one line per attempt


def test_a_gate_that_stays_away_is_not_a_dead_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo, s2 = make_repo(tmp_path / "proj"), FakeSup([_l2_fix])
    with Gate() as gate:
        gate.script = scripted(then(gate.stop, tools(FIX)))
        run = waiting(cascade(gate, repo, tmp_path, sups={"2": [s2], "3": [s2]}), 0.6)
        res = run.run("fix add").data
    assert res["status"] == "failed" and res["exit_code"] == 1
    assert res["chain_end"]["cut"]["kind"] == "gate"
    assert "unreachable for 0.6 s" in res["error"] and not s2.calls
    assert [h["verdict"] for h in hops(res, "worker")] == ["gate_unreachable"]  # not 1b too
    assert res["supervisor_calls"] == 0 and lines(capsys) == (1, 0)


def test_a_gate_away_from_the_start_ends_the_cascade_at_once(tmp_path: Path) -> None:
    repo, s = make_repo(tmp_path / "proj"), FakeSup([_l2_fix])
    with Gate() as gate:
        gate.stop()
        run = waiting(cascade(gate, repo, tmp_path, sups={"2": [s], "3": [s]}), 0.3)
        run.plan = True
        res = run.run("fix add").data
    assert res["chain_end"]["cut"]["kind"] == "gate" and res["exit_code"] == 1
    assert not s.calls and not hops(res)


def test_without_a_wait_it_is_as_before(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo, s2 = make_repo(tmp_path / "proj"), FakeSup([_l2_fix])
    with Gate() as gate:
        gate.script = scripted(then(gate.stop, text("Done, I think.")))
        run = waiting(cascade(gate, repo, tmp_path, sups={"2": [s2]}, escalate_after=1), 0)
        res = run.run("fix add").data
        assert served_models(settings(gate.url, 0)) is None
    assert [h["verdict"] for h in hops(res, "worker")] == ["done", "unavailable"]
    assert len(s2.calls) == 1 and lines(capsys) == (0, 0)


# -- the ladder --------------------------------------------------------------------------------


def test_a_ladder_task_survives_a_restart(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    with Gate() as gate:
        gate.script = rules(
            ("DO-a", then(gate.restart, write("a.txt", "a\n"))), ("DO-b", write("b.txt", "b\n"))
        )
        lad = waiting(ladder(gate, repo, tmp_path, top=[split(task("a"), task("b"))]), 10)
        res = lad.run("job").data
    assert res["status"] == "ok" and [t["status"] for t in res["tasks"]] == ["ok", "ok"]
    assert not sup(lad, "2").calls and len(sup(lad, "3").calls) == 1  # the split


def test_a_ladder_whose_gate_stays_away(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    with Gate() as gate:
        gate.script = rules(("DO-a", then(gate.stop, write("a.txt", "a\n"))))
        lad = waiting(ladder(gate, repo, tmp_path, top=[split(task("a"), task("b"))]), 0.4)
        res = lad.run("job").data
        assert res["status"] == "failed" and res["exit_code"] == 1
        assert res["chain_end"]["cut"]["kind"] == "gate" and "unreachable" in res["error"]
        assert not sup(lad, "2").calls and len(sup(lad, "3").calls) == 1
        # and one that is away before the split: not even that is paid for
        lad = waiting(ladder(gate, repo, tmp_path, top=[split(task("a"))]), 0.3)
        res = lad.run("job").data
    assert res["chain_end"]["cut"]["kind"] == "gate" and res["exit_code"] == 1
    assert res["tasks"] == [] and not sup(lad, "3").calls


def test_the_local_split_survives_a_restart(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    plan = {"verdict": "split", "tasks": [task("a"), task("b")]}
    with Gate() as gate:
        asked: list[str] = []

        def pick(body: dict[str, Any], _idx: int) -> Reply:
            last = body["messages"][-1]
            asked.append(str(last["content"]))
            if len(asked) == 1:  # the planner looks at a file, then the gate goes
                gate.restart()
                return tools(("read", {"path": "calc.py"}))
            if len(asked) == 2:
                return text(json.dumps(plan))
            if last["role"] != "user":
                return text("Done.")
            return write("a.txt" if "DO-a" in last["content"] else "b.txt", "x\n")

        gate.script = pick
        lad = waiting(ladder(gate, repo, tmp_path, local_only=True), 10)
        res = lad.run("job").data
        assert res["planned_by"]["level"] == "1" and len(res["tasks"]) == 2
        assert [t["status"] for t in res["tasks"]] == ["ok", "ok"]

        asked.clear()
        gate.script = lambda _b, _i: then(gate.stop, tools(("read", {"path": "calc.py"})))()
        res = waiting(ladder(gate, repo, tmp_path, local_only=True), 0.3).run("job").data
    assert res["chain_end"]["cut"]["kind"] == "gate" and res["tasks"] == []


def test_waiting_for_the_gate_ends_with_the_ladder(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    with Gate() as gate:
        gate.script = rules(("DO-a", then(gate.stop, write("a.txt", "a\n"))))
        lad = waiting(ladder(gate, repo, tmp_path, max_time_s=1.5, deadline_grace_s=0.5), 60)
        lad.supervisors = {"2": [], "3": [FakeSup([split(task("a"), task("b"))])]}
        began = time.monotonic()
        res = lad.run("job").data
    assert time.monotonic() - began < 15 and res["status"] == "failed"
    assert res["chain_end"]["cut"]["kind"] == "time"


# -- the model list and the addresses ----------------------------------------------------------


def test_served_models_waits(capsys: pytest.CaptureFixture[str]) -> None:
    with Gate() as gate:
        gate.served = ["m"]
        gate.restart()
        assert served_models(settings(gate.url)) == ["m"]
        assert lines(capsys) == (1, 1)
        gate.stop()
        with pytest.raises(GateAway):
            served_models(settings(gate.url, 0.3))


def test_another_address_counts_only_if_it_serves_the_model() -> None:
    with Gate() as first, Gate() as other:
        first.served, other.served = ["m"], ["other"]
        s = settings([first.url, other.url])
        s.model, s.fallback_models = "m", []
        first.restart()
        assert served_models(s, models=["m"]) == ["m"]
        first.restart()
        assert s.find_gate() == first.url
        other.served = ["m", "other"]
        first.stop()
        began = time.monotonic()
        assert served_models(s, models=["m"]) == ["m", "other"]
        assert s.find_gate() == other.url and time.monotonic() - began < 2
        other.served = ["other"]  # and when the first stays away, the other it is
        s.gate.gate_wait_s = 0.3
        assert served_models(s, models=["m"]) == ["other"]


def test_a_request_goes_on_at_another_address() -> None:
    with Gate() as first, Gate([text("from the other")]) as other:
        other.served = ["m"]
        first.stop()
        c = ChatClient(first.url, "t", gate_wait_s=5, urls=[first.url, other.url])
        assert c.chat({"model": "m", "messages": []}).content == "from the other"
        assert c.base_url == other.url


# -- one request -------------------------------------------------------------------------------

BODY: dict[str, Any] = {"model": "m", "messages": []}


def broken() -> Reply:
    raise RuntimeError("the connection ends without an answer")


def test_a_request_cut_before_its_answer_is_sent_again() -> None:
    with Gate(scripted(broken, text("hello"))) as gate:
        assert ChatClient(gate.url, "t", gate_wait_s=5).chat(BODY).content == "hello"
        assert len(gate.bodies) == 2


def test_a_request_that_may_cost_money_is_sent_once() -> None:
    with Gate(scripted(broken, text("hello"))) as gate:
        with pytest.raises(GateError):
            ChatClient(gate.url, "t", gate_wait_s=5).chat(BODY, cloud=True)
        assert len(gate.bodies) == 1
        gate.restart()  # but one the gate has not seen may be sent
        assert ChatClient(gate.url, "t", gate_wait_s=5).chat(BODY, cloud=True).content == "hello"


def test_a_request_that_always_ends_the_connection_is_given_up() -> None:
    with Gate(lambda _b, _i: broken()) as gate:
        with pytest.raises(GateError) as exc:
            ChatClient(gate.url, "t", gate_wait_s=60).chat(BODY)
        assert not isinstance(exc.value, GateAway) and exc.value.failover
        assert len(gate.bodies) == 4


def test_a_slow_model_is_not_a_missing_gate(capsys: pytest.CaptureFixture[str]) -> None:
    def slow(_body: dict[str, Any], _idx: int) -> Reply:
        time.sleep(1)
        return text("late")

    with Gate(slow) as gate:
        with pytest.raises(GateError) as exc:
            ChatClient(gate.url, "t", first_byte_s=0.2, gate_wait_s=60).chat(BODY)
        assert exc.value.failover and not exc.value.away and len(gate.bodies) == 1
    assert lines(capsys) == (0, 0)


def run_agent(gate: Gate, root: Path, **limits: Any) -> tuple[Any, Agent]:
    s = settings(gate.url)
    for k, v in limits.items():
        setattr(s.limits, k, v)
    client = ChatClient(s.url, s.token, gate_wait_s=s.gate.gate_wait_s)
    agent = Agent(s, client, ToolContext(root, Policy(root), s, client), system="x")
    return agent.run("go"), agent


def test_a_partly_streamed_answer_is_asked_for_again_as_a_whole_turn(tmp_path: Path) -> None:
    with Gate() as gate:
        half = tools(("write", {"path": "a.txt", "content": "a"}), text="half", cut=True)
        gate.script = scripted(then(gate.restart, half), text("whole"))
        r, agent = run_agent(gate, tmp_path)
    assert r.stop_reason == "done" and r.final == "whole" and r.steps == 1
    assert gate.bodies[0]["messages"] == gate.bodies[1]["messages"]
    assert not (tmp_path / "a.txt").exists()  # no call of the cut answer ran
    assert "half" not in str(agent.messages)


def test_waiting_is_not_the_task_s_time(tmp_path: Path) -> None:
    with Gate() as gate:
        gate.script = scripted(
            then(lambda: gate.restart(1.2), tools(("glob", {"pattern": "*"}))),
            tools(("glob", {"pattern": "*"})),
            text("done"),
        )
        r, agent = run_agent(gate, tmp_path, max_wall_s=1.0)
    assert r.stop_reason == "done" and agent.client.waited_s > 1


def test_what_counts_as_away() -> None:
    assert away_kind(ConnectionRefusedError()) == "unsent"
    assert away_kind(OSError(errno.EHOSTUNREACH, "no route")) == "unsent"
    assert away_kind(ConnectionResetError()) == away_kind(BrokenPipeError()) == "cut"
    assert not away_kind(TimeoutError()) and not away_kind(socket.gaierror(-2, "unknown"))
    for status in (502, 503):
        assert proxy_away(status, {"Server": "proxy"}, b"<html>Bad Gateway</html>")
        assert proxy_away(status, {}, b"")
        assert not proxy_away(status, {}, b'{"error": {"message": "no upstream"}}')
        assert not proxy_away(status, {"X-LLM-Gate-Upstream": "gpu-box"}, b"")
    assert not proxy_away(504, {}, b"") and not proxy_away(500, {}, b"")
    with Gate() as gate:
        assert not probe(gate.url, "t", 2).away  # 404 is an answer
        gate.stop()
        assert probe(gate.url, "t", 2).away


def test_the_setting() -> None:
    def wait(**cfg: Any) -> float:
        return GateSettings.from_config(cfg).gate_wait_s

    assert wait() == 120 and wait(gate_wait_s=0) == 0
    assert agent_config()["gate_wait_s"] == 120
    for bad in (-1, float("inf"), float("nan")):
        with pytest.raises(GateConfigError):
            wait(gate_wait_s=bad)


# -- the commands ------------------------------------------------------------------------------


def test_headless_and_new_say_that_the_gate_is_away(tmp_path: Path) -> None:
    with Gate() as gate, Gate() as other:
        gate.stop()
        other.stop()
    for urls in ([gate.url], [gate.url, other.url]):  # one is not probed, two are
        out = io.StringIO()
        opts = Options(cwd=tmp_path)
        code = run_headless(opts, "x", output="json", out=out, settings=settings(urls, 0.3))
        got = json.loads(out.getvalue())
        assert code == got["exit_code"] == 1 and got["stop_reason"] == "gate_unreachable"
    out = io.StringIO()
    argv = [str(tmp_path / "new"), "-p", "a tool", "--output", "json"]
    assert new_cli.main(argv, out=out, settings=settings(gate.url, 0.3)) == 1
    assert "unreachable" in json.loads(out.getvalue())["error"]
    assert not (tmp_path / "new").exists()


# -- the harness and the dataset ---------------------------------------------------------------


def test_the_harness_waits_and_its_time_does_not_count(tmp_path: Path) -> None:
    with Gate() as gate:
        gate.script = scripted(text("answer", json_body=True))
        gw = eval_agent.Gateway(gate.url + "/v1", token="t")
        gw.gate_wait_s = 5
        gate.restart(0.8)
        res = eval_agent.run_loop(
            gw, "m", [], [], lambda *_: "", sampling=eval_agent.Sampling(), max_steps=2, wall_s=60
        )
        assert res.final_text == "answer" and res.stop == "text"
        assert gw.waited_s > 0.5 > res.usage.model_seconds

        class Paid(eval_agent.Gateway):
            cloud_header = "allow"

        gate.script = scripted(*[broken] * 9)
        paid, asked = Paid(gate.url + "/v1", token="t"), len(gate.bodies)
        paid.gate_wait_s = 5
        with pytest.raises(eval_agent.ModelError):
            paid.chat(BODY)
        assert len(gate.bodies) == asked + 1

        gate.stop()
        gw.gate_wait_s = 0.3
        with pytest.raises(eval_agent.GateGone):
            gw.chat(BODY)
        local = LocalGateway(gate.url + "/v1", token="t")
        local.gate_wait_s = 0.3
        model = LocalModel(local, "m", tmp_path, allowed=frozenset({"m"}), retry_s=(60, 60))
        began = time.monotonic()
        with pytest.raises(NotNow, match="unreachable"):
            model.ask("anything")
        assert time.monotonic() - began < 10  # waited for once, not once per retry


def test_a_run_stops_when_the_gate_stays_away(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The tasks that are left are not scored as failures of the model."""
    asked: list[str] = []

    def runner(t: dict[str, Any], *_a: Any) -> dict[str, Any]:
        asked.append(t["id"])
        if len(asked) == 2:
            raise eval_agent.GateGone("the gate was unreachable")
        return {"passed": True, "score": 1.0, "metric": "facts"}

    spec = {"id": "r", "name": "r", "source": str(tmp_path)}
    monkeypatch.setattr(eval_run, "RUNNERS", {"question": runner})
    monkeypatch.setattr(eval_run, "mirror", lambda *_a: None)
    tasks = [{"id": f"q{i}", "kind": "question", "language": "python", "repo": "r"} for i in "123"]
    p = eval_run.run_taskset(
        {"repos": [spec], "tasks": tasks},
        eval_run.RunConfig(
            "m", False, 1, eval_agent.Sampling(), subset="full", allowed_models=frozenset({"m"})
        ),
        mirrors=tmp_path,
        work=tmp_path / "work",
        gw=eval_agent.Gateway("http://127.0.0.1:1/v1", token="t"),
        out_dir=tmp_path / "runs",
        lock_id="l",
    )
    doc = json.loads(p.read_text())
    assert asked == ["q1", "q2"] and len(doc["results"]) == 1
    assert not doc["complete"] and "unreachable" in doc["stopped"]

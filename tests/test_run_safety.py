# SPDX-License-Identifier: AGPL-3.0-or-later
"""What bounds a run's money, calls and time holds when runs overlap, are
killed, meet a dying gate, or are given a limit that is no number."""

from __future__ import annotations

import contextlib
import http.client
import io
import json
import logging
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from agent_fake import text, tools
from test_cascade import FIX, FakeSup, _env, cascade, make_repo  # noqa: F401 — _env: autouse
from test_gate_wait import Gate, scripted, settings, then, waiting
from test_ladder import ladder, rules, split, statuses, task, write

import llm_gate
from llm_gate import health
from llm_gate.agent import launcher, procgroup
from llm_gate.agent import trace as tr
from llm_gate.agent.allowance import start_call, subscription_refusal
from llm_gate.agent.cascade import CascadeConfig, consult
from llm_gate.agent.cascade_cli import run_cascade
from llm_gate.agent.cli import main as code_main
from llm_gate.agent.client import ChatClient, GateAway, GateError, StreamBroken
from llm_gate.agent.gate import probe
from llm_gate.agent.ladder import LadderConfig, Meter, Metered
from llm_gate.agent.ladder_cli import run_ladder
from llm_gate.agent.loop import Agent
from llm_gate.agent.permissions import Policy
from llm_gate.agent.settings import GateConfigError, GateSettings, Settings, probe_gates
from llm_gate.agent.supervisor import ApiSupervisor, Request, Verdict
from llm_gate.agent.tools import ToolContext
from llm_gate.dataset.localmodel import LocalGateway
from llm_gate.eval import agent as eval_agent
from llm_gate.llm.mesh_openai import MeshOpenAiLlm
from llm_gate.routing import cloud_budget
from llm_gate.routing.cloud_budget import CloudBudget, text_bytes

SRC = str(Path(llm_gate.__file__).parents[1])


@pytest.fixture(autouse=True)
def _own_signals() -> Iterator[None]:
    """As in a fresh process: `llm-gate-rag`, run in-process by another test,
    leaves its own handler behind."""
    signals = {signal.SIGTERM: signal.SIG_DFL, signal.SIGHUP: signal.SIG_DFL}
    old = {s: signal.signal(s, h) for s, h in signals.items()}
    yield
    for s, h in old.items():
        signal.signal(s, h)


def child_env() -> dict[str, str]:
    return {**os.environ, "PYTHONPATH": SRC}


def until(done: Callable[[], bool], limit_s: float = 15.0) -> None:
    end = time.monotonic() + limit_s
    while not done():
        assert time.monotonic() < end, "it did not happen in time"
        time.sleep(0.02)


# -- subscription calls: counted before they are made --------------------------------------------

ONE_CALL = """
import sys
from pathlib import Path
from llm_gate.agent.cascade import CascadeConfig, consult
from llm_gate.agent.procgroup import orderly_stop
from llm_gate.agent.supervisor import ClaudeCli, Request
from llm_gate.agent.trace import Trace

root = Path(sys.argv[1])
cfg = CascadeConfig(purpose="nightly", purposes={"nightly": 1})
with orderly_stop():
    v, _ = consult([ClaudeCli(command=str(root / "claude"))], Request("review", "t", root), "3",
                   cfg=cfg, trace=Trace(directory=root / "traces"), notices=[])
print(v.outcome)
"""


def fake_claude(root: Path, seconds: float) -> Path:
    """A `claude` that notes its start and its process group."""
    exe = root / "claude"
    exe.write_text(f"#!/bin/sh\necho start $$ >> {root}/log\nsleep {seconds}\n")
    exe.chmod(0o755)
    return root / "log"


def begin(root: Path) -> subprocess.Popen[bytes]:
    return subprocess.Popen(
        [sys.executable, "-c", ONE_CALL, str(root)], env=child_env(), stderr=subprocess.DEVNULL
    )


def test_runs_at_the_same_time_share_one_cap(tmp_path: Path) -> None:
    log = fake_claude(tmp_path, 0.5)
    runs = [begin(tmp_path) for _ in range(3)]
    for r in runs:
        assert r.wait(timeout=30) == 0
    assert log.read_text().count("start") == 1
    assert tr.subscription_calls_today(tmp_path / "traces", "nightly") == 1


@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGHUP, signal.SIGKILL])
def test_a_killed_call_is_counted(tmp_path: Path, sig: signal.Signals) -> None:
    log = fake_claude(tmp_path, 60)
    run = begin(tmp_path)
    until(lambda: log.exists() and log.read_text().endswith("\n"))
    run.send_signal(sig)
    assert run.wait(timeout=15) != 0
    assert tr.subscription_calls_today(tmp_path / "traces", "nightly") == 1
    assert begin(tmp_path).wait(timeout=30) == 0  # refused: the cap is 1
    assert log.read_text().count("start") == 1
    group = int(log.read_text().split()[1])
    if sig == signal.SIGKILL and sys.platform != "linux":  # nobody can clean up after that one
        os.killpg(group, signal.SIGKILL)
        return

    def gone() -> bool:
        try:
            os.killpg(group, 0)
        except ProcessLookupError:
            return True
        return False

    until(gone)


def test_only_calls_that_did_work_use_the_allowance(tmp_path: Path) -> None:
    cfg = CascadeConfig(subscription_daily_calls=2)
    trace = tr.Trace(directory=tmp_path)

    def ask(outcome: str) -> None:
        sup = FakeSup([Verdict(outcome)])
        consult([sup], Request("review", "t", tmp_path), "3", cfg=cfg, trace=trace, notices=[])

    for outcome in ("unavailable", "limit", "auth"):
        ask(outcome)
        trace.hop(route="subscription", verdict=outcome)  # as an older version wrote it
    assert tr.subscription_calls_today(tmp_path) == 0
    ask("error")
    assert tr.subscription_calls_today(tmp_path) == 1 and not subscription_refusal(cfg, tmp_path)
    assert start_call(cfg, trace)[0]  # begun, no outcome yet
    assert start_call(cfg, trace)[0] == "" and subscription_refusal(cfg, tmp_path)


def test_the_ladders_daily_counts_begin_again_at_midnight(monkeypatch: pytest.MonkeyPatch) -> None:
    day = [1000.0]
    monkeypatch.setattr(tr, "start_of_today", lambda: day[0])
    end = time.monotonic() + 60
    m = Meter(9, end, 1, 0, purpose="nightly", purpose_calls=1, purpose_today=0)
    assert m.take("subscription", "fix") == "" and "today" in m.take("subscription", "fix")
    day[0] += 86400
    assert m.take("subscription", "fix") == "" and "today" in m.take("subscription", "fix")


def test_a_ladder_gets_back_the_day_count_of_a_call_never_made(tmp_path: Path) -> None:
    m = Meter(9, time.monotonic() + 60, 1, 0)
    sup = Metered(FakeSup([Verdict("unavailable"), Verdict("approve")]), m)
    req = Request("fix", "t", tmp_path)
    assert [sup.ask(req).outcome for _ in range(3)] == ["unavailable", "approve", "budget"]


# -- a signal ends a run with a result ------------------------------------------------------------


def test_orderly_stop_and_who_owns_the_signals() -> None:
    before = signal.getsignal(signal.SIGTERM)
    with pytest.raises(KeyboardInterrupt, match="SIGTERM"), procgroup.orderly_stop():
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(5)
    assert signal.getsignal(signal.SIGTERM) == before
    with pytest.raises(SystemExit) as e, procgroup.orderly_stop(leave=True):
        os.kill(os.getpid(), signal.SIGTERM)
        time.sleep(5)
    assert e.value.code == 143
    with procgroup.orderly_stop(), procgroup.signals_held(drop=True):
        os.kill(os.getpid(), signal.SIGTERM)  # the result is being written: too late


def test_a_signal_while_a_child_starts_leaves_no_child(monkeypatch: pytest.MonkeyPatch) -> None:
    started: list[subprocess.Popen[Any]] = []
    real = subprocess.Popen

    def popen(*a: Any, **kw: Any) -> Any:
        started.append(real(*a, **kw))
        os.kill(os.getpid(), signal.SIGTERM)
        return started[0]

    monkeypatch.setattr(procgroup.subprocess, "Popen", popen)
    with pytest.raises(KeyboardInterrupt), procgroup.orderly_stop():
        procgroup.start_group(["sleep", "30"])
    assert started[0].poll() is not None


def stop_soon(when: Callable[[], bool]) -> None:
    def go() -> None:
        until(when)
        os.kill(os.getpid(), signal.SIGTERM)

    threading.Thread(target=go, daemon=True).start()


def test_a_stopped_cascade_writes_its_result(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")
    asked = threading.Event()

    def slow(_req: Request) -> Verdict:
        asked.set()
        time.sleep(20)
        raise AssertionError("not stopped")

    with Gate() as gate:
        run = cascade(gate, repo, tmp_path, sups={"2": [FakeSup([slow])]}, escalate_after=1)
        run.result_on_interrupt = True
        out = io.StringIO()
        stop_soon(asked.is_set)
        code = run_cascade(repo, "fix add", output="json", out=out, cascade=run)
    res = json.loads(out.getvalue())
    assert code == res["exit_code"] == 130 and res["status"] == "interrupted"
    assert res["chain_end"]["cut"] == {"kind": "interrupted", "why": "SIGTERM"}
    assert res["cost_by_route"]["subscription"]["calls"] == 1
    assert tr.subscription_calls_today() == 1


def test_a_stopped_ladder_keeps_what_is_done_and_leaves_no_child(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", checks=None)
    top = [split(task("a"), task("b", depends_on=["a"]), task("c", depends_on=["a"]), task("d"))]
    top[0].tasks[3]["depends_on"] = ["b"]
    script = rules(
        ("DO-a", write("a.txt", "a")),
        ("DO-b", tools(("bash", {"command": "sleep 30"}))),
        ("DO-c", tools(("bash", {"command": "sleep 30"}))),
    )
    with Gate() as gate:
        gate.script = script
        lad = ladder(gate, repo, tmp_path, top=top, allow=("bash:*",), parallel=2)
        lad.result_on_interrupt, lad.branch = True, "night"
        out = io.StringIO()
        children: list[subprocess.Popen[Any]] = []

        def both_run() -> bool:
            children[:] = [p for p in list(procgroup._live) if "sleep 30" in str(p.args)]
            return len(children) == 2

        stop_soon(both_run)
        began = time.monotonic()
        code = run_ladder(repo, "job", output="json", out=out, ladder=lad)
        assert time.monotonic() - began < 15
    res = json.loads(out.getvalue())
    assert code == 130 and res["status"] == "interrupted"
    assert statuses(res) == {"a": "ok", "b": "dropped", "c": "dropped", "d": "skipped"}
    assert res["chain_end"]["cut"]["not_started"] == ["d"]
    assert res["branch"]["written"] and res["branch"]["checks"] == "unknown"
    assert all(p.poll() is not None for p in children)


# -- a gate that dies while it answers --------------------------------------------------------------


@pytest.fixture
def raw_server() -> Iterator[Callable[[bytes], str]]:
    """Servers that answer every request with fixed bytes and hang up."""
    socks = []

    def start(answer: bytes) -> str:
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        s.listen(16)
        socks.append(s)

        def serve() -> None:
            while True:
                try:
                    c, _ = s.accept()
                except OSError:
                    return
                with c:
                    c.recv(65536)
                    c.sendall(answer)

        threading.Thread(target=serve, daemon=True).start()
        return f"http://127.0.0.1:{s.getsockname()[1]}"

    yield start
    for s in socks:
        s.close()


CHAT = {"model": "m", "messages": [{"role": "user", "content": "x"}]}
CUT_LIST = b'HTTP/1.1 200 OK\r\nContent-Length: 500\r\n\r\n{"data": ['
CUT_502 = b"HTTP/1.1 502 Bad Gateway\r\nContent-Length: 500\r\n\r\n{"
NOT_HTTP = b"garbage, not http\r\n"


@pytest.mark.parametrize("answer", [CUT_LIST, CUT_502, NOT_HTTP])
def test_a_reply_that_breaks_off_is_a_gate_that_is_away(
    raw_server: Callable[[bytes], str], answer: bytes
) -> None:
    url = raw_server(answer)
    assert probe(url, "t0ken", 2).away
    # half of an answer is the loop's to ask for again; everything else is the gate's absence
    kind = StreamBroken if answer is CUT_LIST else GateError
    with pytest.raises(kind):
        ChatClient(url, "t0ken").chat(CHAT)
    with pytest.raises(StreamBroken if answer is CUT_LIST else GateAway):
        ChatClient(url, "t0ken", gate_wait_s=0.3).chat(CHAT)


@pytest.mark.parametrize("kind", ["cascade", "ladder"])
def test_a_gate_that_dies_in_the_model_list_still_gives_a_result(
    tmp_path: Path, raw_server: Callable[[bytes], str], kind: str
) -> None:
    repo, url, out = make_repo(tmp_path / "proj"), raw_server(CUT_LIST), io.StringIO()
    with Gate() as gate:
        make: Any = cascade if kind == "cascade" else ladder
        run = waiting(make(gate, repo, tmp_path), 0.4)
        run.settings.url, run.settings.urls = url, [url]
        command: Any = run_cascade if kind == "cascade" else run_ladder
        code = command(repo, "fix add", output="json", out=out, **{kind: run})
    res = json.loads(out.getvalue())
    assert code == 1 and res["status"] == "failed" and res["chain_end"]["cut"]["kind"] == "gate"


@pytest.mark.parametrize("kind", ["cascade", "ladder"])
def test_an_error_nobody_expected_is_a_result_too(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], kind: str
) -> None:
    class Broken:
        slot = None

        def run(self, _task: str) -> Any:
            raise http.client.IncompleteRead(b"half\nof it")

    out = io.StringIO()
    command: Any = run_cascade if kind == "cascade" else run_ladder
    assert command(tmp_path, "x", output="json", out=out, **{kind: Broken()}) == 1
    res = json.loads(out.getvalue())
    assert res["kind"] == kind and res["status"] == res["stop_reason"] == "error"
    assert res["error"].startswith("IncompleteRead: ") and "\n" not in res["error"]
    assert "Traceback" in capsys.readouterr().err


# -- a turn that may have been paid for -----------------------------------------------------------


@pytest.mark.parametrize("restart", [True, False])
def test_a_cut_turn_is_never_paid_for_twice(tmp_path: Path, restart: bool) -> None:
    with Gate() as gate:
        half = text("half", cut=True)
        gate.script = scripted(
            then(gate.restart, half) if restart else half, tools(("ls", {})), text("whole")
        )
        s = settings(gate.url)
        s.fallback_models = []
        client = ChatClient(s.url, s.token, gate_wait_s=5)
        ctx = ToolContext(tmp_path, Policy(tmp_path), s, client)
        agent = Agent(s, client, ctx, system="x")
        agent.cloud, agent.private = True, False
        got = agent.run("go")
        sent = [h.get("X-LLM-Gate-Cloud") for h in gate.headers]
    assert got.final == "whole"
    assert sent == ["allow", "never", "allow"]  # the next turn is a new one


# -- the wait for the gate is part of the run's time --------------------------------------------------


def test_the_wait_ends_with_the_cascades_own_time(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")
    with Gate() as gate:
        gate.script = scripted(then(gate.stop, tools(FIX)))
        run = waiting(cascade(gate, repo, tmp_path, max_time_s=1.0), 8)
        began = time.monotonic()
        res = run.run("fix add").data
        took = time.monotonic() - began
    assert took < 5 and res["status"] == "failed"
    assert res["chain_end"]["cut"]["kind"] == "time" and "gate" in res["error"]


# -- the token stays with the gate --------------------------------------------------------------------


@pytest.fixture
def redirected() -> Iterator[tuple[str, list[str]]]:
    """A server that sends every request on to another host, and what that got."""
    got: list[str] = []

    class Other(BaseHTTPRequestHandler):
        def log_message(self, *_a: Any) -> None:
            return

        def do_GET(self) -> None:
            got.append(str(self.headers.get("Authorization")))
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b'{"data": []}')

    other = ThreadingHTTPServer(("127.0.0.1", 0), Other)

    class Gate_(Other):
        def do_GET(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(302)
            self.send_header("Location", f"http://127.0.0.1:{other.server_address[1]}/v1/models")
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_POST = do_GET

    first = ThreadingHTTPServer(("127.0.0.1", 0), Gate_)
    for srv in (other, first):
        threading.Thread(target=srv.serve_forever, args=(0.02,), daemon=True).start()
    yield f"http://127.0.0.1:{first.server_address[1]}", got
    for srv in (first, other):
        srv.shutdown()
        srv.server_close()


def _quiet(call: Callable[[], Any]) -> None:
    """Only what the other host saw matters."""
    with contextlib.suppress(Exception):
        call()


def test_no_client_takes_the_token_to_another_host(redirected: tuple[str, list[str]]) -> None:
    url, got = redirected
    answer = probe(url, "t0ken", 2)
    assert answer.status == 302 and answer.names is None and not answer.away
    assert not probe(url, "t0ken", 2, proxies=True).names
    assert health.http_status(f"{url}/v1/models", "t0ken") == 302
    with pytest.raises(GateError, match="302"):
        ChatClient(url, "t0ken").chat(CHAT)
    _quiet(lambda: probe_gates([url, url + "/"], "test", "t0ken", 2))
    _quiet(lambda: launcher._request(f"{url}/v1/models", "t0ken", 2))
    _quiet(lambda: MeshOpenAiLlm(url, "m", api_key="t0ken").available())
    _quiet(lambda: MeshOpenAiLlm(url, "m", api_key="t0ken").chat("x"))
    for make in (eval_agent.Gateway, LocalGateway):
        client = make(f"{url}/v1", "t0ken")
        _quiet(lambda c=client: c._post_once("/chat/completions", {"model": "m"}))
    assert got == []


# -- limits that are no numbers ------------------------------------------------------------------------

BAD_NUMBERS = [float("nan"), float("inf"), float("-inf"), -1, "x", True, None]


@pytest.mark.parametrize("bad", BAD_NUMBERS)
def test_a_cap_must_be_a_number(bad: Any) -> None:
    for budget in (
        {"daily_caps": {"nightly": bad}},
        {"daily_avg_usd": bad},
        {"monthly_usd": bad},
        {"headroom_usd": bad},
        {"night_reserve_usd": bad},
        {"ide_daily_usd": bad},
    ):
        with pytest.raises(ValueError, match="not a finite number"):
            CloudBudget.from_config({"budget": budget})
    for cfg in (
        {"max_time_s": bad},
        {"max_supervisor_calls": bad},
        {"supervisor": {"subscription_daily_calls": bad}},
        {"api": {"daily_usd": bad}},
    ):
        with pytest.raises(ValueError, match="not a finite number"):
            CascadeConfig.from_config(cfg)
    with pytest.raises(ValueError, match="not a finite number"):
        LadderConfig.from_config({"max_time_s": bad})
    for key in ("gate_wait_s", "probe_timeout_s", "check_timeout_s"):
        with pytest.raises(GateConfigError, match=key):
            GateSettings.from_config({key: bad})
    with pytest.raises(GateConfigError, match="max_wall_s"):
        Settings.from_config({"limits": {"max_wall_s": bad}}, environ={})


def test_a_fraction_of_a_call_is_not_no_cap() -> None:
    with pytest.raises(ValueError, match="whole number"):
        CascadeConfig.from_config({"supervisor": {"subscription_daily_calls": 0.5}})


def test_a_bad_limit_on_the_command_line_is_a_usage_error(
    capsys: pytest.CaptureFixture[str],
) -> None:
    for option in ("--max-time", "--max-usd", "--slot-wait"):
        for mode in ("--cascade", "--ladder"):
            for value in ("nan", "inf", "-1"):
                assert code_main([mode, "-p", "x", "--output", "json", f"{option}={value}"]) == 2, (
                    option,
                    mode,
                    value,
                )
                res = json.loads(capsys.readouterr().out)
                assert (
                    res["exit_code"] == 2
                    and res["stop_reason"] == "usage"
                    and option in res["error"]
                ), (option, mode, value)


# -- the ledger and the estimate --------------------------------------------------------------------------


def budget(path: Path, **cfg: Any) -> CloudBudget:
    return CloudBudget.from_config({"budget": cfg}, path=path)


def test_a_torn_line_hides_no_other_row(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(cloud_budget, "_warned", set())
    path = tmp_path / "ledger.jsonl"
    row = json.dumps({"ts": datetime.now().isoformat(), "purpose": "day", "usd": 0.5})
    path.write_text(row + "\n" + row[: len(row) // 2])
    b = budget(path)
    usage = {"input_tokens": 100_000, "output_tokens": 0}
    cost = b.record("day", "claude-opus-5-6", usage)
    assert path.read_text().count("\n") == 3 and path.read_text().endswith("\n")
    with caplog.at_level(logging.ERROR):
        assert b.today_spent() == pytest.approx(0.5 + cost)
        b.today_spent()
    assert [r.message for r in caplog.records if "DAMAGED" in r.message and "line 2" in r.message]
    assert len(caplog.records) == 1  # once
    # an older version put the next row on the torn line
    path.write_text(row[: len(row) // 2] + row + "\n" + row + row + "\n" + '{"usd": NaN}\n')
    assert b.today_spent() == pytest.approx(1.5)
    path.write_bytes(b"\xff\xfe\n")  # not a ledger at all: unknown is not $0
    assert b.reserve("day", 0.01) is None


def test_no_script_costs_more_than_the_estimate(tmp_path: Path) -> None:
    b = budget(tmp_path / "l.jsonl")
    for sample in ("漢字仮名", "a1!}", "🙂", "zażółć", "\udc80"):
        prompt = sample * 5000
        # the worst a byte-level tokenizer can do: a token for every byte
        most = b.cost("claude-opus-5-6", {"input_tokens": text_bytes(prompt), "output_tokens": 100})
        assert b.estimate("claude-opus-5-6", text_bytes(prompt), 100) >= most, sample


def test_a_run_limit_holds_for_dense_text(tmp_path: Path) -> None:
    calls: list[Any] = []

    class Llm:
        model = "claude-opus-5-6"

        def __init__(self, **_kw: Any) -> None:
            return

        def chat_with_usage(self, *a: Any, **_kw: Any) -> Any:
            calls.append(a)
            raise AssertionError("over the limit")

    b = budget(tmp_path / "l.jsonl", daily_avg_usd=50, daily_caps={"cascade": 50})
    sup = ApiSupervisor(b, daily_cap_usd=50, model=Llm.model, llm_factory=Llm, api_key="x")
    sup.run.max_usd = 0.2
    v = sup.ask(Request("review", "漢" * 40_000, tmp_path))
    assert v.outcome == "budget" and not calls

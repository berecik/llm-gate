# SPDX-License-Identifier: AGPL-3.0-or-later
"""`llm-gate health`: the ledger, tokens, modes, addresses, classes, evaluation
and units an operator would otherwise have to look up. Everything is faked."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from llm_gate import mesh as mesh_mod
from llm_gate.config import load
from llm_gate.health import FAIL, OFF, OK, WARN, Check, Health
from llm_gate.mesh import Mesh

NOW = datetime(2026, 12, 23, 9, 0)
BUDGET = {"monthly_usd": 50, "daily_avg_usd": 1.0, "headroom_usd": 0.0}


def _health(tmp_path: Path, **kw: Any) -> Health:
    args: dict[str, Any] = {
        "llm": {},
        "rag": {},
        "agent": {},
        "mesh": Mesh({}),
        "state": tmp_path,
        "probe": lambda _url, _token="", timeout=0: 0,
        "connect": lambda _host, _port: True,
        "run": lambda _argv: "",
        "now": lambda: NOW,
        "environ": {},
        "free_bytes": lambda _p: 500 * 10**9,
        **kw,
    }
    return Health(**args)


# -- the spend ledger -------------------------------------------------------------------


def _ledger(tmp_path: Path, *rows: dict[str, Any]) -> Path:
    p = tmp_path / "cloud-spend.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


def test_spend_shows_the_caps_and_the_open_reservations_and_writes_nothing(tmp_path):
    ledger = _ledger(tmp_path, {"ts": "2026-12-23T08:00:00", "purpose": "nightly", "usd": 0.25})
    holds = tmp_path / "cloud-spend.jsonl.holds"
    now = time.time()
    old = {"purpose": "code", "usd": 9.0, "at": now - 5000, "book": "claude-x"}
    holds.write_text(json.dumps({"a": {"purpose": "code", "usd": 0.5, "at": now}, "b": old}))
    before = {p: p.read_bytes() for p in (ledger, holds)}
    budget = {**BUDGET, "daily_caps": {"nightly": 0.5, "spare": 0}}
    got = _health(tmp_path, llm={"budget": budget}).spend()
    assert got.status == OK
    assert "$0.25 today, $0.25 of $50 this month ($23.00 allowed up to today)" in got.text
    assert "nightly $0.25 of $0.50 today" in got.text and "spare $0.00 of $0.00" in got.text
    assert "code $0.00 of $1.00 today" in got.text and "eval" not in got.text
    assert "1 open reservation(s) of $0.50" in got.text
    assert {p: p.read_bytes() for p in (ledger, holds)} == before  # b was not booked by looking


def test_a_ledger_that_cannot_be_used_is_a_failure(tmp_path):
    llm = {"budget": BUDGET}
    fresh = _health(tmp_path, llm=llm).spend()
    assert fresh.status == OK and "no ledger yet" in fresh.text
    assert list(tmp_path.iterdir()) == []
    ledger = _ledger(tmp_path)
    ledger.write_bytes(b"\xff\xfe\n")
    got = _health(tmp_path, llm=llm).spend()
    assert got.status == FAIL and "cannot be read" in got.text and "$0.00" not in got.text
    ledger.unlink()
    ledger.mkdir()
    assert _health(tmp_path, llm=llm).spend().status == FAIL
    ledger.rmdir()
    (tmp_path / "cloud-spend.jsonl.holds").mkdir()  # no reservation can be made
    assert _health(tmp_path, llm=llm).spend().status == FAIL


@pytest.mark.parametrize("mode", [0o200, 0o400])
def test_a_ledger_without_the_right_to_read_or_write(tmp_path, monkeypatch, mode):
    ledger = _ledger(tmp_path)
    real = os.access
    lost = os.R_OK if mode == 0o200 else os.W_OK
    monkeypatch.setattr(
        os, "access", lambda p, m: not (Path(p) == ledger and m & lost) and real(p, m)
    )
    assert _health(tmp_path, llm={"budget": BUDGET}).spend().status == FAIL


# -- model servers ------------------------------------------------------------------------


def _code(tmp_path: Path, environ: dict[str, str], **attrs: Any) -> tuple[Check, list[str]]:
    sent: list[str] = []

    def probe(url: str, token: str = "", timeout: float = 0) -> int:
        sent.append(token)
        return 200 if token == "right" else 401

    llm = {"coder": {"kind": "openai", "url": "http://192.0.2.2:1", **attrs}}
    h = _health(
        tmp_path,
        llm={"gateway": {"code_models": {"gate-code": {"upstreams": ["coder"]}}}},
        mesh=Mesh({"nodes": {"gpu-box": {"resources": {"llm": llm}}}}),
        probe=probe,
        environ=environ,
    )
    return h.code(), sent


def test_a_model_server_that_refuses_the_token_is_not_ok(tmp_path):
    got, sent = _code(tmp_path, {"BOX_TOKEN": "right"}, token_env="BOX_TOKEN")
    assert got.status == OK and sent == ["right"]
    got, _sent = _code(tmp_path, {"BOX_TOKEN": "wrong"}, token_env="BOX_TOKEN")
    assert got.status == FAIL and "refuses our token" in got.text and "wrong" not in got.text
    # A shell without the gateway's environment cannot tell: a warning, not a failure.
    got, _sent = _code(tmp_path, {}, token_env="BOX_TOKEN")
    assert got.status == WARN and "BOX_TOKEN is not set here" in got.text
    got, _sent = _code(tmp_path, {})
    assert got.status == FAIL and "sends it none" in got.text


def test_the_quick_start_is_healthy_without_a_mesh_or_a_state_directory(tmp_path):
    asked: list[str] = []

    def probe(url: str, token: str = "", timeout: float = 0) -> int:
        asked.append(url)
        return 200

    h = _health(
        tmp_path / "not" / "there",
        llm=load("llm"),
        rag=load("rag"),
        agent=None,
        probe=probe,
        environ={"LLM_GATE_OLLAMA_URL": "http://127.0.0.1:11434"},
        token="t",
        free_bytes=lambda p: 500 * 10**9 if p.exists() else 1 // 0,
    )
    got = {c.name: c for c in h.all()}
    assert got["chat"] == Check("chat", OK, "ollama-11b up")
    assert "http://127.0.0.1:11434/api/version" in asked
    assert [c for c in got.values() if c.status in (WARN, FAIL)] == []
    h.environ = {}
    assert "LLM_GATE_OLLAMA_URL is not set" in h.chat().text and h.chat().status == FAIL


def _pool(tmp_path: Path, node: str, **attrs: Any) -> Check:
    embed = {"w": {"kind": "ollama", "url": "http://192.0.2.9:1", **attrs}}
    data = {"self": "gpu-box", "nodes": {node: {"resources": {"embed": embed}}}}
    up = {"probe": lambda _url, _token="", timeout=0: 200}
    return _health(tmp_path, rag={"enabled": True}, mesh=Mesh(data), **up).embed()


@pytest.mark.parametrize("when", ["idle", "night"])
def test_a_shared_gpu_on_another_machine_is_a_config_warning(tmp_path, when):
    assert _pool(tmp_path, "gpu-box", when=when).status == OK
    got = _pool(tmp_path, "laptop", when=when)
    assert got.status == WARN and "never used from here: w" in got.text
    assert _pool(tmp_path, "laptop", when="reachable").status == OK


# -- files, addresses, classes ---------------------------------------------------------------


def test_modes_of_the_secret_files_and_the_state(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    conf = tmp_path / "config" / "llm-gate"
    conf.mkdir(parents=True)
    state = tmp_path / "state"
    state.mkdir(mode=0o700)
    own, gate = tmp_path / "token.env", conf / "gate.env"
    for f in (own, gate):
        f.write_text("LLM_GATE_TOKEN=not-to-be-shown\n")
        f.chmod(0o600)
    h = _health(state, agent={"token_file": str(own)})
    assert h.files() == Check("files", OK, "3 private")
    gate.chmod(0o640)
    state.chmod(0o755)
    got = h.files()
    assert got.status == WARN and "gate.env has mode 640 (chmod 600)" in got.text
    assert "has mode 755 (chmod 700)" in got.text and "not-to-be-shown" not in got.text


def _listen(tmp_path: Path, down: str = "", **gateway: Any) -> Check:
    h = _health(tmp_path, llm={"gateway": gateway}, connect=lambda host, _port: host != down)
    return h.listen()


def test_listen_addresses(tmp_path):
    got = _listen(tmp_path)
    assert got == Check("listen", OK, "gate on 127.0.0.1:18100; Ollama door off")
    both = ["127.0.0.1", "192.0.2.10"]
    got = _listen(tmp_path, "192.0.2.10", listen=both)
    assert got.status == WARN and "192.0.2.10:18100 NOT LISTENING" in got.text
    got = _listen(tmp_path, listen=both)
    assert got.status == OK and "a token is needed, allow_from is empty" in got.text
    ollama = {"enabled": True, "port": 11500}
    assert _listen(tmp_path, ollama=ollama).status == OK  # this machine only
    got = _listen(tmp_path, listen=both, ollama=ollama)
    assert got.status == WARN and "192.0.2.10:11500" in got.text and "NO token" in got.text
    got = _listen(tmp_path, listen=["0.0.0.0"], ollama=ollama, allow_from=["192.0.2.0/24"])
    assert got.status == OK and "only callers in allow_from (1)" in got.text


def test_privacy_classes(tmp_path):
    h = _health(tmp_path)
    got = h.privacy()  # a new install has neither: said, but no alarm
    assert got.status == OFF and "`unknown`, which may go to Claude" in got.text
    source = {"enabled": True, "sources": {"archive": {"enabled": True, "manifest": "m"}}}
    assert _health(tmp_path, rag=source).privacy().status == WARN  # one was there once
    local = {"cascade": {"privacy": {"manifest": str(tmp_path / "x"), "local_only": ["unknown"]}}}
    got = _health(tmp_path, agent=local).privacy()
    assert got.status == WARN and "which stays local" in got.text

    manifest = tmp_path / "corpus" / "manifest.jsonl"
    manifest.parent.mkdir()
    row = json.dumps({"id": "p", "path": "/p", "rag": "yes"}) + "\n"
    manifest.write_text(row)
    got = h.privacy()
    assert got.status == OK and "1 projects in the manifest; 0 in the registry" in got.text
    manifest.write_text(row + "{half\n")
    assert h.privacy().status == WARN and "1 damaged line(s)" in h.privacy().text
    manifest.write_bytes(b"\xff")
    assert h.privacy().status == FAIL
    manifest.unlink()
    manifest.mkdir()
    assert h.privacy().status == FAIL
    manifest.rmdir()

    registry = tmp_path / "agent" / "privacy.jsonl"
    registry.parent.mkdir()
    registry.write_text(json.dumps({"path": "/p", "class": "client", "confirmed": True}) + "\n")
    assert h.privacy().status == OK and "1 in the registry" in h.privacy().text
    registry.write_text("{half")
    got = h.privacy()
    assert got.status == WARN and "the registry cannot be read" in got.text


# -- the evaluation -----------------------------------------------------------------------


def _run_file(root: Path, day: str, **kw: Any) -> None:
    (root / "runs").mkdir(parents=True, exist_ok=True)
    doc = {"arm": "gate-code", "started": f"2026-{day}T08:00:00+00:00", "complete": True}
    doc |= {"summary": {"all": {"passed": 3, "n": 4}}, **kw}
    (root / "runs" / f"2026{day.replace('-', '')}.json").write_text(json.dumps(doc))


@pytest.fixture
def utc(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("TZ", "UTC")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


def test_the_age_of_the_last_complete_run_and_the_lock(tmp_path, utc):
    from llm_gate.eval.lock import build_lock, write_lock

    h, root = _health(tmp_path), tmp_path / "eval"
    assert h.eval().status == OFF
    _run_file(root, "12-22", complete=False)
    assert h.eval().status == WARN and "no complete run" in h.eval().text
    _run_file(root, "12-20")
    got = h.eval()
    assert got.status == WARN and "passed 3 of 4 on 2026-12-20 (3 days ago)" in got.text
    assert "NO HELD-OUT LOCK" in got.text
    path = root / "heldout.lock.json"
    write_lock(path, build_lock([], b"", cutoff="2026-10-01T00:00:00+00:00", held_out={}))
    assert h.eval().status == OK
    h.cfg = {"eval_max_age_d": 2}
    assert h.eval().status == WARN and "too old" in h.eval().text
    h.cfg = {"eval_max_age_d": 0}
    assert h.eval().status == OK
    path.write_text("{half")
    assert h.eval().status == WARN and "lock cannot be read" in h.eval().text


# -- systemd ------------------------------------------------------------------------------


def _systemd(units: dict[str, tuple[str, str]], due: dict[str, float], enabled: list[str]) -> Any:
    """A fake systemctl. ``units``: name → (active, sub); ``due``: timer → seconds ago."""

    def run(argv: list[str]) -> str:
        if "is-active" in argv:
            return "\n".join(units.get(n, ("inactive", ""))[0] for n in argv[3:])
        if "list-units" in argv:
            return json.dumps([{"unit": u, "active": a, "sub": s} for u, (a, s) in units.items()])
        if "list-unit-files" in argv:
            return json.dumps([{"unit_file": u, "state": "enabled"} for u in enabled])
        if "list-timers" in argv:
            at = NOW.timestamp()
            return json.dumps([{"unit": u, "next": int((at - s) * 1e6)} for u, s in due.items()])
        return ""

    return run


def test_failed_units_and_timers_that_do_not_fire(tmp_path):
    assert _health(tmp_path).units().status == OFF  # without systemd nothing is said
    waiting = ("active", "waiting")
    units = {"llm-gate.service": ("active", "running"), "llm-gate-a.timer": waiting}
    fine = _systemd(units, {"llm-gate-a.timer": -3600}, ["llm-gate-a.timer"])
    assert _health(tmp_path, run=fine).units() == Check("units", OK, "2 llm-gate units fine")
    late = _systemd(units, {"llm-gate-a.timer": 7200}, [])
    got = _health(tmp_path, run=late).units()
    assert got.status == WARN and "llm-gate-a.timer was due 2 h ago" in got.text
    # While the job runs, its timer waits for it.
    busy = {**units, "llm-gate-a.timer": ("active", "running")}
    assert (
        _health(tmp_path, run=_systemd(busy, {"llm-gate-a.timer": 7200}, [])).units().status == OK
    )
    stopped = _systemd(units, {}, ["llm-gate-b.timer"])
    got = _health(tmp_path, run=stopped).units()
    assert got.status == WARN and got.text == "llm-gate-b.timer is enabled but stopped"
    failed = _systemd({**units, "llm-gate-b.service": ("failed", "failed")}, {}, [])
    llm = {"health": {"units": ["llm-gate-b.service"]}}
    for h in (_health(tmp_path, run=failed), _health(tmp_path, run=failed, llm=llm)):
        assert h.units() == Check("units", FAIL, "llm-gate-b.service failed")


# -- which machine a worker is on ------------------------------------------------------------


def test_a_shared_gpu_is_judged_on_its_own_machine_only(monkeypatch):
    from llm_gate.knowledge.compute_pool import Worker
    from llm_gate.knowledge.embed import busy_unless_here

    monkeypatch.setattr(mesh_mod, "own_address", lambda h: h == "192.0.2.10")
    looked: list[str] = []

    def idle(w: Worker) -> bool:
        looked.append(w.name)
        return False

    here = Worker("here", "gpu-box", "http://192.0.2.10:1", "m", when="idle")
    away = Worker("away", "laptop", "http://192.0.2.20:1", "m", when="idle")
    for data in ({}, {"self": "gpu-box"}):
        busy = busy_unless_here(Mesh(data), idle)
        assert not busy(here) and busy(away)
    assert looked == ["here", "here"]  # this machine's GPU says nothing about the other's
    # A tunnel ends at a loopback address; the node's name decides when it is known.
    tunnel = Worker("t", "laptop", "http://127.0.0.1:1", "m", when="idle")
    assert busy_unless_here(Mesh({"self": "gpu-box"}), idle)(tunnel)


def test_own_address():
    assert mesh_mod.own_address("127.0.0.1") and mesh_mod.own_address("::1")
    assert not mesh_mod.own_address("192.0.2.77")

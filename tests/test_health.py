# SPDX-License-Identifier: AGPL-3.0-or-later
"""`llm-gate health`: every part, looked at without waking or paying for anything."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pytest

from llm_gate import health
from llm_gate.health import FAIL, OFF, OK, WARN, Health, on_demand_ports, sentence
from llm_gate.knowledge.cli import cmd_index
from llm_gate.knowledge.knowledge import Knowledge
from llm_gate.mesh import Mesh

NOW = datetime(2026, 12, 23, 9, 0)
SOCKETS = json.dumps(
    [
        {"listen": "0.0.0.0:12000", "unit": "coder.socket", "activates": "coder.service"},
        {"listen": "10.0.0.1:18080", "unit": "link@.socket", "activates": "link@.service"},
        {"listen": "/run/user/1/bus", "unit": "dbus.socket", "activates": "dbus.service"},
    ]
)


def _mesh() -> Mesh:
    def llm(url: str, **kw: Any) -> dict[str, Any]:
        return {"kind": "openai", "url": url, **kw}

    return Mesh(
        {
            "nodes": {
                "gpu-box": {
                    "resources": {
                        "llm": {
                            "chat-s": llm("http://127.0.0.1:18080"),
                            "coder": llm("http://127.0.0.1:12000"),
                        },
                        "embed": {"box-embed": {"kind": "ollama", "url": "http://127.0.0.1:1"}},
                    }
                },
                "laptop": {
                    "resources": {
                        "llm": {
                            "big": llm(
                                "http://192.0.2.2:1",
                                fallback_urls=["http://192.0.2.3:1"],
                                when="reachable",
                            )
                        }
                    }
                },
            }
        }
    )


def _health(tmp_path: Path, *, up: set[str], **kw: Any) -> tuple[Health, list[str]]:
    asked: list[str] = []

    def probe(url: str, token: str = "", timeout: float = 0) -> int:
        asked.append(url)
        return 200 if any(url.startswith(u) for u in up) else 0

    def run(argv: list[str]) -> str:
        if "list-sockets" in argv:
            return SOCKETS if "--user" in argv else ""
        return "\n".join("failed" if u.startswith("bad") else "active" for u in argv[3:])

    llm = {
        "routing": {
            "tasks": {"open_qa": ["claude", "smart", "gpt-5.5", "chat-s"], "code": ["chat-s"]},
            "backends": {"smart": {"kind": "claude"}},
        },
        "gateway": {
            "port": 18100,
            "models": {"gate-chat": "open_qa", "gate-rag": "code"},
            "code_models": {"gate-code": {"upstreams": ["big", "coder"]}},
        },
        "budget": {"monthly_usd": 50, "daily_avg_usd": 1.0, "headroom_usd": 0.0},
        "health": kw.pop("cfg", {}),
    }
    args: dict[str, Any] = {
        "rag": {"enabled": True},
        "free_bytes": lambda _p: 500 * 10**9,
        "now": lambda: NOW,
        "connect": lambda _host, _port: True,
        **kw,
    }
    h = Health(
        llm=llm, mesh=_mesh(), state=tmp_path, token="t", probe=probe, run=run, environ={}, **args
    )
    return h, asked


def _by_name(h: Health) -> dict[str, health.Check]:
    return {c.name: c for c in h.all()}


def test_a_healthy_stack_is_one_line_per_part_and_wakes_nothing(tmp_path):
    h, asked = _health(tmp_path, up={"http://127.0.0.1:18100", "http://127.0.0.1"})
    got = _by_name(h)
    parts = "gate chat code embed index eval spend disk units notices listen files clients privacy"
    assert list(got) == parts.split()
    assert (got["gate"].status, got["chat"].status, got["embed"].status) == (OK, OK, OK)
    assert got["chat"].text == "chat-s up"  # the paid models are never probed
    # The laptop is away and the local coder starts on demand: both are fine,
    # and the on-demand port was not connected to.
    assert got["code"].status == OK and got["code"].text == "big away, coder loaded"
    assert not any(":12000" in u for u in asked)
    assert {"http://192.0.2.2:1/v1/models", "http://192.0.2.3:1/v1/models"} <= set(asked)
    assert got["eval"].status == OFF and got["units"].status == OFF


def test_a_dead_gate_model_unit_and_missing_mount_are_reported(tmp_path):
    cfg = {"mounts": ["/data"], "units": ["good.service", "bad.service"]}
    h, _a = _health(tmp_path, up=set(), cfg=cfg, ismount=lambda _p: False)
    got = _by_name(h)
    assert got["gate"].status == FAIL and "does not answer" in got["gate"].text
    assert got["chat"].status == FAIL and "chat-s DOWN" in got["chat"].text
    assert got["units"].status == FAIL and got["units"].text == "bad.service failed"
    assert got["disk"].status == WARN and "/data" in got["disk"].text
    h, _a = _health(tmp_path, up=set(), free_bytes=lambda _p: 10**9)
    assert _by_name(h)["disk"].status == FAIL


def test_index_age_counts_full_runs_only(tmp_path, monkeypatch):
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "a.md").write_text("text\n")
    src = {"docs": {"paths": [str(tmp_path / "docs")]}}
    k = Knowledge({"enabled": True, "sources": src}, root=tmp_path / "rag")
    h, _a = _health(tmp_path, up=set())
    assert h.index().status == FAIL  # no store yet

    def index_at(stamp: str, names: list[str], refresh: str) -> None:
        monkeypatch.setattr("llm_gate.knowledge.cli.time.strftime", lambda _f: stamp)
        cmd_index(k, names, refresh, True)

    index_at("2026-12-21T03:00:00", [], "nightly")
    index_at("2026-12-23T08:17:00", [], "hourly")
    got = h.index()
    assert got.status == WARN and "nightly run 2 days ago" in got.text
    assert "1 passages, 1 not embedded" in got.text
    index_at("2026-12-23T03:00:00", [], "nightly")
    assert h.index().status == OK


def test_spend_eval_and_questions(tmp_path):
    rows = [
        {"ts": "2026-12-23T08:00:00", "purpose": "day", "usd": 0.25},
        {"ts": "2026-12-20T08:00:00", "purpose": "ide", "usd": 1.0},
        {"ts": "2026-12-23T08:01:00", "purpose": "openai", "usd": 0.0},
    ]
    ledger = tmp_path / "cloud-spend.jsonl"
    ledger.write_text("".join(json.dumps(r) + "\n" for r in rows))
    (tmp_path / "eval" / "runs").mkdir(parents=True)
    run = {
        "arm": "gate-code",
        "started": "2026-12-22T10:00:00",
        "summary": {"all": {"passed": 12, "n": 22}},
    }
    (tmp_path / "eval" / "runs" / "20261222.json").write_text(json.dumps(run))
    (tmp_path / "eval" / "runs" / "20261223.json").write_text("{half")
    h, _a = _health(tmp_path, up=set())
    # The ledger's own clock is the real one; count from the test's day.
    from llm_gate.routing import cloud_budget

    real = cloud_budget.CloudBudget.from_config

    def fixed(*a: Any, **kw: Any) -> Any:
        b = real(*a, **kw)
        b.clock = lambda: NOW
        return b

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cloud_budget.CloudBudget, "from_config", fixed)
        got = h.spend()
    assert got.status == OK and "$0.25 today, $1.25 of $50" in got.text
    assert "1 OpenAI calls today" in got.text
    assert "gate-code passed 12 of 22 on 2026-12-22" in h.eval().text


def test_on_demand_ports_and_the_spoken_sentence():
    assert on_demand_ports(lambda a: SOCKETS if "--user" in a else "") == {12000: "coder.service"}
    assert on_demand_ports(lambda _a: "") == {}
    fine = [health.Check("gate", OK, ""), health.Check("eval", OFF, "")]
    bad = [*fine, health.Check("disk", WARN, "/data"), health.Check("index", FAIL, "x")]
    for lang in ("pl", "en"):
        assert sentence(fine, lang) != sentence(bad, lang)
        for name in (
            "gate",
            "chat",
            "code",
            "embed",
            "index",
            "eval",
            "spend",
            "disk",
            "units",
            "listen",
            "files",
            "privacy",
        ):
            one = sentence([health.Check(name, FAIL, "")], lang)
            assert "health." not in one and "{" not in one
    assert sentence(bad, "pl") == "Brama modeli wymaga uwagi: dysk, indeks bazy wiedzy."


def test_the_command(monkeypatch, capsys):
    from llm_gate.gateway.__main__ import main

    parts = [health.Check("gate", OK, "answers"), health.Check("disk", WARN, "low")]
    monkeypatch.setattr(Health, "all", lambda _self: parts)
    assert main(["health"]) == 1
    assert "WARN  disk" in capsys.readouterr().out
    assert main(["health", "--json"]) == 1
    assert json.loads(capsys.readouterr().out)["ok"] is False
    parts.pop()
    assert main(["health", "--sentence", "--lang", "en"]) == 0
    assert "everything is fine" in capsys.readouterr().out


def test_doctor_is_another_word_for_health(monkeypatch: pytest.MonkeyPatch) -> None:
    from llm_gate.gateway.__main__ import main as gate_main

    seen: list[list[str] | None] = []
    monkeypatch.setattr(health, "main", lambda argv: seen.append(argv) or 0)
    assert gate_main(["doctor", "--json"]) == gate_main(["health", "--json"]) == 0
    assert seen == [["--json"], ["--json"]]

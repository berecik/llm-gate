# SPDX-License-Identifier: AGPL-3.0-or-later
"""The Claude spend ledger and allowance (llm.yaml budget)."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from llm_gate.llm.anthropic_llm import AnthropicLlm
from llm_gate.routing.cloud_budget import DAY, NIGHT, CloudBudget


def _budget(tmp_path: Path, now: datetime, **kw: Any) -> CloudBudget:
    return CloudBudget(path=tmp_path / "spend.jsonl", clock=lambda: now, **kw)


# -- budget -----------------------------------------------------------------------------


def test_cost_uses_opus_prices_and_batch_discount(tmp_path):
    b = _budget(tmp_path, datetime(2026, 12, 22, 12))
    usage = {"input_tokens": 1_000_000, "output_tokens": 100_000}
    assert b.cost("claude-opus-5-5", usage) == pytest.approx(4.0 + 2.0)
    assert b.cost("claude-opus-5-5", usage, batch=True) == pytest.approx(3.0)
    obj = SimpleNamespace(
        input_tokens=0,
        output_tokens=0,
        cache_read_input_tokens=1_000_000,
        cache_creation_input_tokens=None,
    )
    assert b.cost("claude-opus-5-5", obj) == pytest.approx(0.2)


def test_allowance_is_an_average_with_a_night_reserve(tmp_path):
    now = datetime(2026, 12, 3, 15)
    b = _budget(tmp_path, now)
    assert b.cap_to_date() == pytest.approx(2.0 * 3 + 2.0)
    assert b.left(NIGHT) == pytest.approx(8.0) and b.left(DAY) == pytest.approx(7.4)
    b.record(DAY, "claude-opus-5-5", {"input_tokens": 1_000_000, "output_tokens": 150_000})
    assert b.month_spent() == pytest.approx(7.0) and b.today_spent() == pytest.approx(7.0)
    assert b.allows(DAY) and not b.allows(DAY, estimate_usd=0.5)
    assert b.allows(NIGHT, estimate_usd=0.5)
    # Last month's spend doesn't count; the monthly cap does.
    rows = [json.loads(x) for x in b.path.read_text().splitlines()]
    rows[0]["ts"] = "2026-11-30T23:00:00"
    b.path.write_text(json.dumps(rows[0]) + "\n")
    assert b.month_spent() == 0.0
    late = _budget(tmp_path, datetime(2026, 12, 31, 12), monthly_usd=50)
    assert late.cap_to_date() == 50


def test_claude_is_skipped_when_over_budget_and_spend_is_recorded(tmp_path):
    now = datetime(2026, 12, 1, 9)
    # Room for one 512-token call (at most $0.0103), not for two.
    b = _budget(tmp_path, now, daily_avg_usd=0.011, headroom_usd=0.0, night_reserve_usd=0.0)
    resp = SimpleNamespace(
        stop_reason="end_turn",
        model="claude-opus-5-5",
        content=[SimpleNamespace(type="text", text="Hej.")],
        usage={"input_tokens": 1000, "output_tokens": 600},
    )
    msgs = SimpleNamespace(create=lambda **kw: resp)
    llm = AnthropicLlm(
        api_key="k", client=SimpleNamespace(beta=SimpleNamespace(messages=msgs)), budget=b
    )
    assert llm.available
    assert llm.chat("hej") == "Hej."
    assert b.today_spent() == pytest.approx((1000 * 4 + 600 * 20) / 1e6)
    assert not llm.available  # $0.016 > the $0.011 allowance


def test_router_gives_claude_the_budget(tmp_path, monkeypatch):
    from llm_gate.routing.model_router import ModelRouter, Task

    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    cfg = {
        "routing": {"tasks": {"open_qa": ["claude"]}},
        "budget": {"monthly_usd": 0, "ledger": str(tmp_path / "s.jsonl")},
    }
    assert ModelRouter(cfg).first(Task.OPEN_QA) is None  # $0 budget → skipped
    cfg["budget"]["monthly_usd"] = 100
    first = ModelRouter(cfg).first(Task.OPEN_QA)
    assert first is not None and first[1].budget is not None


def test_without_monthly_usd_the_month_is_31_average_days(tmp_path):
    b = CloudBudget.from_config({"budget": {"daily_avg_usd": 1.5}}, path=tmp_path / "s.jsonl")
    assert b.monthly_usd == pytest.approx(46.5)

# SPDX-License-Identifier: AGPL-3.0-or-later
"""A caller's own budget line: ``--purpose`` and ``--max-usd``, the daily bounds
per purpose, API calls that failed, and the spend per route in the result."""

from __future__ import annotations

import io
import json
import threading
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, text
from test_cascade import (  # noqa: F401 — _env is an autouse fixture
    _SDK,
    BAD,
    FIX,
    FakeSup,
    _env,
    by_model,
    cascade,
    hops,
    make_repo,
    settings_for,
)
from test_ladder import ladder, rules, split, task, tools

from llm_gate.agent import trace as tr
from llm_gate.agent.allowance import RunSpend, check_max_usd, check_purpose, for_caller, routes
from llm_gate.agent.cascade import Cascade, CascadeConfig
from llm_gate.agent.cascade_cli import run_cascade
from llm_gate.agent.cli import main
from llm_gate.agent.ladder import Meter
from llm_gate.agent.supervisor import ApiSupervisor, Request, Verdict
from llm_gate.llm.anthropic_llm import AnthropicError, AnthropicLlm
from llm_gate.routing.cloud_budget import CloudBudget

MODEL = "claude-opus-5-5"
APPROVE = '{"verdict": "approve"}'


def site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **files: str) -> None:
    """Site configuration over the package defaults."""
    from llm_gate.config import PACKAGE_DEFAULTS

    d = tmp_path / "site"
    d.mkdir(exist_ok=True)
    for name, body in files.items():
        (d / f"{name}.yaml").write_text(body)
    monkeypatch.setenv("LLM_GATE_CONFIG_ROOT", f"{PACKAGE_DEFAULTS}:{d}")


def book(tmp_path: Path, **kw: Any) -> CloudBudget:
    kw = {"monthly_usd": 100, "daily_avg_usd": 10, "night_reserve_usd": 0, **kw}
    return CloudBudget(tmp_path / "ledger.jsonl", **kw)


def rows(b: CloudBudget) -> list[dict[str, Any]]:
    return [json.loads(x) for x in b.path.read_text().splitlines()]


def api(b: CloudBudget, sdk: Any, **kw: Any) -> ApiSupervisor:
    return ApiSupervisor(
        budget=b,
        model=MODEL,
        api_key="sk-test-not-real",
        llm_factory=lambda **k: AnthropicLlm(client=sdk, **k),
        **kw,
    )


class Broken(_SDK):
    """An SDK whose call fails after it was sent."""

    def __init__(self, exc: BaseException) -> None:
        super().__init__("")

        def create(**kw: Any) -> Any:
            raise exc

        self.beta.messages.create = create


# -- the name and its allowance -------------------------------------------------------------


@pytest.mark.parametrize(
    "bad", ["", "Nightly", "a b", "x" * 33, "9x", "-x", "a\n", "żaba", "night", "ide", "code"]
)
def test_a_purpose_is_a_short_plain_word(bad: str) -> None:
    with pytest.raises(ValueError, match="purpose"):
        check_purpose(bad)


def test_max_usd_must_be_a_finite_amount() -> None:
    assert check_max_usd(None) is None and check_max_usd(0) == 0.0
    for bad in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            check_max_usd(bad)


def test_a_purpose_without_an_allowance_is_refused_before_any_work(tmp_path: Path) -> None:
    out = io.StringIO()
    code = run_cascade(tmp_path, "fix", output="json", purpose="nightly", out=out)
    assert code == 2
    assert "budget.daily_caps.nightly" in json.loads(out.getvalue())["error"]
    assert not tr.traces()


def test_a_missing_half_of_the_allowance_is_zero(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site(tmp_path, monkeypatch, llm="budget: {daily_caps: {nightly: 0.5}}\n")
    cfg = for_caller(CascadeConfig(api_backup=True), "nightly")
    assert cfg.purpose_daily_calls == 0
    sup = Cascade(tmp_path, cfg, settings=settings_for("http://x"))._supervisors("3")[1]
    assert isinstance(sup, ApiSupervisor)
    assert (sup.purpose, sup.daily_cap_usd) == ("nightly", 0.5)

    cfg = for_caller(CascadeConfig(api_backup=True, purposes={"weekly": 3}), "weekly")
    assert cfg.purpose_daily_calls == 3
    sup = Cascade(tmp_path, cfg, settings=settings_for("http://x"))._supervisors("3")[1]
    assert isinstance(sup, ApiSupervisor)
    assert sup.daily_cap_usd == 0.0 and sup.budget.left("weekly") == 0.0


def test_the_config_can_name_the_purpose(tmp_path: Path) -> None:
    c = CascadeConfig.from_config(
        {
            "purpose": "nightly",
            "purposes": {"nightly": {"subscription_daily_calls": 4}, "bare": None},
            "api": {"max_usd_per_run": 0.25},
        }
    )
    assert (c.ledger_purpose, c.purpose_daily_calls, c.api_max_usd) == ("nightly", 4, 0.25)
    assert c.purposes["bare"] == 0
    with pytest.raises(ValueError):
        CascadeConfig.from_config({"purpose": "night"})
    with pytest.raises(ValueError, match="purposes.nightly"):
        CascadeConfig.from_config({"purposes": {"nightly": 4}})
    plain = CascadeConfig.from_config({})
    assert (plain.ledger_purpose, plain.purpose_daily_calls) == ("cascade", None)
    assert for_caller(plain, "cascade").purpose == ""  # the default one, by name


def test_the_cascade_never_raises_a_cap_of_the_ledger(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def cap(daily: float) -> float:
        cfg = CascadeConfig(api_backup=True, api_daily_usd=daily)
        sup: Any = Cascade(tmp_path, cfg, settings=settings_for("http://x"))._supervisors("2")[1]
        assert sup.budget.daily_caps["cascade"] == sup.daily_cap_usd
        return float(sup.daily_cap_usd)

    assert cap(1.0) == 1.0  # not in daily_caps
    site(tmp_path, monkeypatch, llm="budget: {daily_caps: {cascade: 0.2}}\n")
    assert cap(1.0) == 0.2
    assert cap(0.1) == 0.1


# -- subscription calls ---------------------------------------------------------------------


def _calls(n: int, **kw: Any) -> None:
    for _ in range(n):
        tr.Trace().hop(level="3", role="review", route="subscription", verdict="approve", **kw)


@pytest.mark.parametrize(
    ("mine", "others", "calls", "why"),
    [
        (1, 5, 1, ""),
        (2, 0, 0, "cascade.purposes.nightly.subscription_daily_calls"),
        (0, 10, 0, "cascade.supervisor.subscription_daily_calls"),  # the global one holds too
    ],
)
def test_subscription_calls_are_bounded_per_purpose(
    tmp_path: Path, mine: int, others: int, calls: int, why: str
) -> None:
    repo = make_repo(tmp_path / "proj")
    _calls(mine, purpose="nightly")
    _calls(others)
    l2 = FakeSup([Verdict("changes", changes=["+ not -"])])
    kw: dict[str, Any] = {"purpose": "nightly", "purposes": {"nightly": 2}}
    with FakeModel(by_model(gate_code_fast=[text("no"), text("no"), tools(FIX), text("ok")])) as f:
        res = (
            cascade(
                f,
                repo,
                tmp_path,
                sups={"2": [l2]},
                deep_model="",
                subscription_daily_calls=10,
                **kw,
            )
            .run("fix")
            .data
        )
    assert len(l2.calls) == calls and res["purpose"] == "nightly"
    assert res["cost_by_route"]["subscription"]["calls"] == calls
    if why:
        assert res["chain_end"]["cut"]["kind"] == "budget"
        assert why in res["chain_end"]["cut"]["why"]
    assert tr.subscription_calls_today(purpose="nightly") == mine + calls
    assert tr.subscription_calls_today() == mine + others + calls


def test_the_ladder_meter_counts_the_purpose_too() -> None:
    m = Meter(9, float("inf"), 40, 5, purpose="nightly", purpose_calls=2, purpose_today=1)
    assert m.take("subscription", "fix") == ""
    assert "cascade.purposes.nightly" in m.take("subscription", "fix")
    assert m.take("api", "fix") == ""
    assert Meter(9, float("inf"), 40, 5).take("subscription", "fix") == ""


# -- API dollars ----------------------------------------------------------------------------


def test_the_api_call_is_booked_under_the_purpose(tmp_path: Path) -> None:
    b = book(tmp_path, daily_caps={"nightly": 1.0})
    v = api(b, _SDK(APPROVE), purpose="nightly").ask(Request("review", "t", tmp_path))
    assert v.outcome == "approve" and v.usd > 0 and v.usd_unsettled == 0
    assert [(r["purpose"], r["who"]) for r in rows(b)] == [("nightly", "nightly")]
    assert b.today_spent("cascade") == 0


@pytest.mark.parametrize(
    ("purpose", "who"), [("day", "chat"), ("ide", "ide"), ("cascade", "cascade"), ("x", "x")]
)
def test_the_ledger_names_who_spent(tmp_path: Path, purpose: str, who: str) -> None:
    b = book(tmp_path)
    AnthropicLlm("k", client=_SDK("hi"), budget=b, purpose=purpose).chat("x")
    assert rows(b)[0]["who"] == who


def test_the_run_limit_is_checked_before_the_call(tmp_path: Path) -> None:
    b, sdk = book(tmp_path), _SDK(APPROVE)
    run = RunSpend(0.15)
    sup = api(b, sdk, run=run)
    req = Request("review", "t", tmp_path)
    assert sup.ask(req).outcome == "approve"  # at most $0.08 each, in fact much less
    assert 0 < run.usd < 0.02
    run.usd = 0.1
    v = sup.ask(req)
    assert v.outcome == "budget" and "--max-usd" in v.detail and len(sdk.calls) == 1
    assert api(b, sdk, run=RunSpend(0.0)).ask(req).outcome == "budget"
    assert len(sdk.calls) == 1


def test_the_run_limit_holds_across_threads() -> None:
    run, got = RunSpend(1.0), []
    ts = [threading.Thread(target=lambda: got.append(run.reserve(0.3))) for _ in range(8)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    assert sum(got) == 3


def test_a_call_that_timed_out_is_charged_at_its_upper_bound(tmp_path: Path) -> None:
    b, run = book(tmp_path), RunSpend(5.0)
    v = api(b, Broken(TimeoutError("timed out")), run=run).ask(Request("review", "t", tmp_path))
    assert not v.available and v.usd == v.usd_unsettled > 0
    (row,) = rows(b)
    assert row["unsettled"] is True and row["usd"] == pytest.approx(v.usd)
    assert row["purpose"] == "cascade" and b.held() == 0
    assert run.usd == pytest.approx(v.usd, abs=1e-6)


def test_an_error_status_costs_nothing(tmp_path: Path) -> None:
    exc = RuntimeError("overloaded")
    exc.status_code = 529  # type: ignore[attr-defined]
    b, run = book(tmp_path), RunSpend(5.0)
    v = api(b, Broken(exc), run=run).ask(Request("review", "t", tmp_path))
    assert not v.available and v.usd == 0 == run.usd and rows(b) == [] and b.held() == 0


def test_a_refused_call_reports_what_it_cost(tmp_path: Path) -> None:
    class Refusing(_SDK):
        def __init__(self) -> None:
            super().__init__("")
            inner = self.beta.messages.create

            def create(**kw: Any) -> Any:
                r = inner(**kw)
                r.stop_reason = "refusal"
                return r

            self.beta.messages.create = create

    b = book(tmp_path)
    v = api(b, Refusing()).ask(Request("review", "t", tmp_path))
    assert not v.available and v.usd_unsettled == 0
    assert v.usd == pytest.approx(rows(b)[0]["usd"]) and v.usd > 0


def test_a_conversation_call_that_fails_is_not_charged(tmp_path: Path) -> None:
    """Only a supervisor asks for ``charge_failed``."""
    b = book(tmp_path)
    with pytest.raises(AnthropicError):
        AnthropicLlm("k", client=Broken(TimeoutError()), budget=b).chat("x")
    assert rows(b) == [] and b.held() == 0


# -- the result -----------------------------------------------------------------------------


def test_routes_count_only_calls_that_did_work() -> None:
    got = routes(
        [
            {"route": "local", "verdict": "done"},
            {"route": "subscription", "verdict": "approve", "usd_notional": 0.5},
            {"route": "subscription", "verdict": "limit"},
            {"route": "api", "verdict": "timeout", "usd": 0.2, "usd_unsettled": 0.2},
            {"route": "api", "verdict": "budget"},
        ]
    )
    assert got == {
        "subscription": {"calls": 1, "usd_notional": 0.5},
        "api": {"calls": 1, "usd": 0.2, "usd_unsettled": 0.2},
    }


def test_a_ladder_reports_its_tasks_calls_too(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", BAD)
    top = [split(task("a"), route="subscription", usd_notional=0.25)]
    fix = [Verdict("changes", changes=["REPAIR"], route="api", usd=0.5)]
    with FakeModel(rules(("REPAIR", lambda: tools(FIX)))) as f:
        res = ladder(f, repo, tmp_path, top=top, fix=fix).run("job").data
    r = res["cost_by_route"]
    assert r["subscription"]["calls"] >= 1 and r["subscription"]["usd_notional"] == 0.25
    assert r["api"] == {"calls": 1, "usd": 0.5, "usd_unsettled": 0.0}
    assert res["purpose"] == "cascade" and res["cost"]["usd"] == 0.5


def test_without_a_purpose_the_trace_is_as_before(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")
    l2 = FakeSup([Verdict("approve")])
    with FakeModel(by_model(gate_code_fast=[])) as f:
        res = cascade(f, repo, tmp_path, sups={"2": [l2]}, deep_model="").run("fix").data
    assert all("purpose" not in h and "usd_unsettled" not in h for h in hops(res))


def test_the_options_need_a_cascade_or_ladder(capsys: Any) -> None:
    assert main(["-p", "x", "--purpose", "nightly"]) == 2
    assert main(["-p", "x", "--max-usd", "1"]) == 2
    assert "--cascade or --ladder" in capsys.readouterr().err
    assert main(["--ladder", "-p", "x", "--max-usd", "nan"]) == 2

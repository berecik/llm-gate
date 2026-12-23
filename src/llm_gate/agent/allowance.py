# SPDX-License-Identifier: AGPL-3.0-or-later
"""A caller's own budget line for a cascade or ladder run (``--purpose``,
``--max-usd``), and what a run used per route. See docs/CASCADE.md §3.

A purpose has two daily bounds, both inside the global ones: API dollars
(``llm.yaml budget.daily_caps.NAME``) and subscription calls (``agent.yaml
cascade.purposes.NAME.subscription_daily_calls``). A purpose with neither is
refused; one that is missing counts as 0, which allows nothing.
"""

from __future__ import annotations

import math
import re
import threading
from collections.abc import Iterable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from llm_gate.agent.trace import subscription_calls_today

if TYPE_CHECKING:
    from llm_gate.agent.cascade import CascadeConfig

_NAME = re.compile(r"[a-z][a-z0-9-]{0,31}")
#: Purposes with a meaning of their own in the ledger ("night" may spend the
#: money kept aside for the nightly batch job).
RESERVED = frozenset({"day", "night", "ide", "openai", "code", "eval"})
#: Outcomes of a call that did no work.
NOT_A_CALL = ("limit", "auth", "budget", "unavailable")


def check_purpose(name: str) -> str:
    """``name`` when a caller may book under it, else :class:`ValueError`."""
    if not _NAME.fullmatch(name):
        raise ValueError(
            "a purpose is 1 to 32 lowercase letters, digits and dashes, beginning with a letter"
        )
    if name in RESERVED:
        raise ValueError(f"purpose {name!r} is reserved")
    return name


def check_max_usd(value: Any) -> float | None:
    """A per-run limit in dollars; ``None`` = no limit of its own."""
    if value is None:
        return None
    usd = float(value)
    if not math.isfinite(usd) or usd < 0:
        raise ValueError("the most a run may spend is a number of dollars, 0 or more")
    return usd


def purpose_calls(cfg: Mapping[str, Any]) -> dict[str, int]:
    """``cascade.purposes`` → subscription calls a day; what is not set is 0."""
    out = {}
    for name, spec in cfg.items():
        if spec is not None and not isinstance(spec, Mapping):
            raise ValueError(f"cascade.purposes.{name}: subscription_daily_calls: N is needed")
        out[str(name)] = max(0, int((spec or {}).get("subscription_daily_calls") or 0))
    return out


def for_caller(
    cfg: CascadeConfig, purpose: str = "", max_usd: float | None = None
) -> CascadeConfig:
    """``cfg`` with the caller's choices. :class:`ValueError` for a purpose that
    nobody gave an allowance."""
    if purpose:
        check_purpose(purpose)
        cfg = replace(cfg, purpose="" if purpose == cfg.api_purpose else purpose)
    if max_usd is not None:
        cfg = replace(cfg, api_max_usd=check_max_usd(max_usd))
    if cfg.purpose and cfg.purpose not in cfg.purposes:
        from llm_gate.routing.cloud_budget import CloudBudget

        if cfg.purpose not in CloudBudget.from_config().daily_caps:
            raise ValueError(
                f"purpose {cfg.purpose!r} has no allowance: set budget.daily_caps.{cfg.purpose} "
                f"in llm.yaml (API dollars a day) or cascade.purposes.{cfg.purpose}."
                "subscription_daily_calls in agent.yaml"
            )
    return cfg


def subscription_refusal(cfg: CascadeConfig, trace_dir: Path | None) -> str:
    """Why no more subscription calls may be made today, or ``""``."""
    cap = cfg.subscription_daily_calls
    if cap and subscription_calls_today(trace_dir) >= cap:
        return f"{cap} subscription calls today (cascade.supervisor.subscription_daily_calls)"
    own = cfg.purpose_daily_calls
    if own is not None and subscription_calls_today(trace_dir, cfg.purpose) >= own:
        return purpose_refusal(cfg.purpose, own)
    return ""


def purpose_refusal(purpose: str, cap: int) -> str:
    return (
        f"{cap} subscription calls today for purpose {purpose!r} "
        f"(cascade.purposes.{purpose}.subscription_daily_calls)"
    )


class RunSpend:
    """The API dollars of one run, shared by its tasks (thread-safe). The most a
    call can cost is set aside before it and replaced by its cost after it."""

    def __init__(self, max_usd: float | None = None) -> None:
        self.max_usd = max_usd
        self.usd = 0.0  # spent or set aside
        self._lock = threading.Lock()

    def reserve(self, usd: float) -> bool:
        with self._lock:
            if self.max_usd is not None and self.usd + usd > self.max_usd:
                return False
            self.usd += usd
            return True

    def settle(self, reserved: float, actual: float) -> None:
        with self._lock:
            self.usd += actual - reserved


def routes(hops: Iterable[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Supervisor calls and what they cost, per route."""
    sub: dict[str, Any] = {"calls": 0, "usd_notional": 0.0}
    api: dict[str, Any] = {"calls": 0, "usd": 0.0, "usd_unsettled": 0.0}
    for h in hops:
        row = {"subscription": sub, "api": api}.get(str(h.get("route")))
        if row is None:
            continue
        row["calls"] += h.get("verdict") not in NOT_A_CALL
        for k in row.keys() - {"calls"}:
            row[k] = round(row[k] + float(h.get(k) or 0.0), 6)
    return {"subscription": sub, "api": api}


__all__ = [
    "NOT_A_CALL",
    "RESERVED",
    "RunSpend",
    "check_max_usd",
    "check_purpose",
    "for_caller",
    "purpose_calls",
    "purpose_refusal",
    "routes",
    "subscription_refusal",
]

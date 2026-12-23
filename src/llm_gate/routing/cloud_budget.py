# SPDX-License-Identifier: AGPL-3.0-or-later
"""Claude spend ledger + allowance (``llm.yaml budget``).

Every Claude call (the gateway, and any other process that shares the ledger,
such as a nightly batch job) records the tokens the
API reported (``response.usage``) and their dollar cost in one JSONL ledger
shared by all processes (``flock``-guarded appends). Before a call the router
asks :meth:`CloudBudget.allows`:

* month-to-date spend may not exceed ``daily_avg_usd × day-of-month + headroom_usd``
  (an *average*: quiet days leave room for busy ones), and never ``monthly_usd``;
* daytime calls keep ``night_reserve_usd`` aside for a nightly batch job;
* IDE traffic (purpose ``ide``, e.g. the gateway's RAG model for IDEs) also
  stays under its own ``ide_daily_usd`` per day, so coding can't eat the money
  meant for conversation.

Over the allowance, Claude is simply skipped — the chain falls to the next
backend (ChatGPT, then the local models).
"""

from __future__ import annotations

import fcntl
import json
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from llm_gate.paths import state_root

# USD per million tokens. Opus 5.5 list prices; batch requests are half price.
DEFAULT_PRICES: dict[str, dict[str, float]] = {
    "claude-opus-5-5": {"input": 4.0, "output": 20.0, "cache_read": 0.20, "cache_write": 5.0},
}
_FALLBACK_PRICE = {"input": 4.0, "output": 20.0, "cache_read": 0.20, "cache_write": 5.0}
BATCH_FACTOR = 0.5

DAY = "day"
NIGHT = "night"
IDE = "ide"


def default_ledger_path() -> Path:
    return state_root() / "cloud-spend.jsonl"


def _usage_dict(usage: Any) -> dict[str, int]:
    """``response.usage`` (SDK object or dict) → plain ints."""
    keys = (
        "input_tokens",
        "output_tokens",
        "cache_read_input_tokens",
        "cache_creation_input_tokens",
    )
    out: dict[str, int] = {}
    for k in keys:
        v = usage.get(k) if isinstance(usage, Mapping) else getattr(usage, k, None)
        out[k] = int(v or 0)
    return out


@dataclass
class CloudBudget:
    path: Path
    monthly_usd: float = 62.0  # default: 31 × daily_avg_usd
    daily_avg_usd: float = 2.0
    headroom_usd: float = 2.0
    night_reserve_usd: float = 0.6
    ide_daily_usd: float = 1.0
    prices: Mapping[str, Mapping[str, float]] | None = None
    clock: Callable[[], datetime] = datetime.now

    @classmethod
    def from_config(cls, cfg: Any = None, *, path: Path | None = None) -> CloudBudget:
        if cfg is None:
            from llm_gate.config import load

            cfg = load("llm")
        b = (cfg.get("budget", {}) if hasattr(cfg, "get") else {}) or {}
        daily = float(b.get("daily_avg_usd", 2.0))
        return cls(
            path=Path(os.path.expanduser(str(b.get("ledger", ""))))
            if b.get("ledger")
            else (path or default_ledger_path()),
            monthly_usd=float(b.get("monthly_usd", 31 * daily)),
            daily_avg_usd=daily,
            headroom_usd=float(b.get("headroom_usd", 2.0)),
            night_reserve_usd=float(b.get("night_reserve_usd", 0.6)),
            ide_daily_usd=float(b.get("ide_daily_usd", 1.0)),
            prices=b.get("prices") or None,
        )

    # -- cost ------------------------------------------------------------------
    def price(self, model: str) -> Mapping[str, float]:
        table = {**DEFAULT_PRICES, **(self.prices or {})}
        return table.get(model, _FALLBACK_PRICE)

    def cost(self, model: str, usage: Any, *, batch: bool = False) -> float:
        u = _usage_dict(usage)
        p = self.price(model)
        usd = (
            u["input_tokens"] * p["input"]
            + u["output_tokens"] * p["output"]
            + u["cache_read_input_tokens"] * p["cache_read"]
            + u["cache_creation_input_tokens"] * p["cache_write"]
        ) / 1e6
        return usd * (BATCH_FACTOR if batch else 1.0)

    def record(
        self, purpose: str, model: str, usage: Any, *, batch: bool = False, who: str = ""
    ) -> float:
        usd = self.cost(model, usage, batch=batch)
        row = {
            "ts": self.clock().isoformat(timespec="seconds"),
            "purpose": purpose,
            "who": who,
            "model": model,
            "batch": batch,
            "usd": round(usd, 6),
            **_usage_dict(usage),
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.write(json.dumps(row) + "\n")
        return usd

    # -- reading ---------------------------------------------------------------
    def _rows(self) -> list[dict[str, Any]]:
        try:
            lines = self.path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        out = []
        for ln in lines:
            try:
                out.append(json.loads(ln))
            except ValueError:
                continue
        return out

    def spent_since(self, since: datetime, *, purpose: str | None = None) -> float:
        total = 0.0
        for r in self._rows():
            try:
                ts = datetime.fromisoformat(str(r.get("ts", "")))
            except ValueError:
                continue
            if ts >= since and (purpose is None or r.get("purpose") == purpose):
                total += float(r.get("usd", 0.0))
        return total

    def month_spent(self) -> float:
        now = self.clock()
        return self.spent_since(now.replace(day=1, hour=0, minute=0, second=0, microsecond=0))

    def today_spent(self, purpose: str | None = None) -> float:
        now = self.clock()
        return self.spent_since(
            now.replace(hour=0, minute=0, second=0, microsecond=0), purpose=purpose
        )

    def cap_to_date(self) -> float:
        """What may have been spent by the end of today this month."""
        return min(self.monthly_usd, self.daily_avg_usd * self.clock().day + self.headroom_usd)

    def left(self, purpose: str = DAY) -> float:
        """Dollars still allowed for ``purpose`` right now."""
        free = self.cap_to_date() - self.month_spent()
        if purpose != NIGHT:
            free -= self.night_reserve_usd
        if purpose == IDE:
            free = min(free, self.ide_daily_usd - self.today_spent(IDE))
        return max(0.0, free)

    def allows(self, purpose: str = DAY, estimate_usd: float = 0.0) -> bool:
        return self.left(purpose) > estimate_usd


__all__ = ["DAY", "IDE", "NIGHT", "CloudBudget", "default_ledger_path"]

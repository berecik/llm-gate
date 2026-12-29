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
  meant for conversation;
* any purpose in ``daily_caps`` stays under its own cap per day (``code``: the
  coding models' cloud fallback, ``eval``: the evaluation harness's cloud arm).

A check alone does not hold when several requests run at once, so a caller
**reserves** the most a call can cost (:meth:`CloudBudget.reserve`) before it is
sent and releases that when the real cost is in the ledger. Reservations live in
``<ledger>.holds`` beside the ledger, under the same kind of lock, so they count
across threads and processes; one left behind by a crash expires. A reservation made
with ``book=model`` is then written to the ledger at its full amount, marked
``unsettled``, because the call may have been billed.

A **batch** says what it cost hours later, so its reservation is booked at the full amount
as soon as it is sent (:meth:`CloudBudget.charge`): a row does not expire. When the batch
has ended, :meth:`CloudBudget.settle` writes one correcting row, normally below zero, with
the date of the booking. The two belong together by ``ref`` and ``settles``. A batch that
is never settled stays at its worst case.

OpenAI calls are recorded too (purpose ``openai``, tokens only, ``usd`` 0): they
are visible, but not part of Claude's allowance and not capped.

Over the allowance, Claude is simply skipped — the chain falls to the next
backend (ChatGPT, then the local models).
"""

from __future__ import annotations

import fcntl
import json
import logging
import math
import os
import secrets
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from llm_gate.limits import amount
from llm_gate.paths import state_root

log = logging.getLogger("llm_gate.cloud_budget")

# USD per million tokens, list prices (platform.claude.com/docs, Pricing, read
# 2026-12-23; cache_write = the 5-minute cache). Batch requests are half price.
DEFAULT_PRICES: dict[str, dict[str, float]] = {
    "claude-opus-5-5": {"input": 4.0, "output": 20.0, "cache_read": 0.20, "cache_write": 5.0},
    "claude-opus-5-6": {"input": 4.0, "output": 20.0, "cache_read": 0.20, "cache_write": 5.0},
    "claude-sonnet-5-6": {"input": 2.0, "output": 10.0, "cache_read": 0.10, "cache_write": 2.5},
    "claude-fable-5-2": {"input": 8.0, "output": 40.0, "cache_read": 0.20, "cache_write": 10.0},
}
# A model that is not listed counts at the dearest current list price: an
# allowance may end early because of it, never late. Set `prices` to correct it.
_FALLBACK_PRICE = {"input": 10.0, "output": 50.0, "cache_read": 1.0, "cache_write": 12.5}
BATCH_FACTOR = 0.5
# An upper estimate of the input: a token stands for at least one byte of the text
# (:func:`text_bytes`), whatever the script; ordinary text has 3-4 bytes per token.
# On top, what the API adds around the text itself.
ESTIMATE_OVERHEAD_TOKENS = 100
HOLD_TTL_S = 900.0  # longer than any single call
# Causes of an SDK connection error that mean the request was never sent.
_NOT_SENT = frozenset({"ConnectError", "ConnectTimeout"})

DAY = "day"
NIGHT = "night"
IDE = "ide"
CODE = "code"  # tools and coding models: always under a daily cap
OPENAI = "openai"
# Purposes that always have a daily cap; 0 = no such call. ``budget.daily_caps``.
DEFAULT_DAILY_CAPS: dict[str, float] = {CODE: 1.0, "eval": 0.0}


def default_ledger_path() -> Path:
    return state_root() / "cloud-spend.jsonl"


def text_bytes(*texts: str) -> int:
    """The length of ``texts`` in UTF-8 bytes, for :meth:`CloudBudget.estimate`."""
    return sum(len(t.encode("utf-8", "surrogatepass")) for t in texts)


def _countable(obj: Any) -> bool:
    """Is this a ledger row whose dollars can be added up?"""
    try:
        return isinstance(obj, dict) and math.isfinite(float(obj.get("usd", 0.0)))
    except (TypeError, ValueError):
        return False


def _parse(line: str) -> tuple[list[dict[str, Any]], bool]:
    """The rows in one line of the ledger, and whether something in it could
    not be read. A process that dies while it writes leaves a line without its
    end; an older version then put the next row on the same line."""
    dec = json.JSONDecoder()
    rows: list[dict[str, Any]] = []
    torn, i = False, 0
    while line[i:].strip():
        start = line.find("{", i)
        if start < 0:
            return rows, True
        torn = torn or bool(line[i:start].strip())
        try:
            obj, i = dec.raw_decode(line, start)
        except ValueError:
            torn, i = True, start + 1
            continue
        if _countable(obj):
            rows.append(obj)
        else:
            torn = True
    return rows, torn


_warned: set[Path] = set()  # ledgers whose damage this process has reported


def not_billed(exc: BaseException) -> bool:
    """A failed call that cost nothing: the API answered with an error status,
    or was never reached."""
    code = getattr(exc, "status_code", None)
    if isinstance(code, int) and code >= 400:
        return True
    return type(exc.__cause__).__name__ in _NOT_SENT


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


def _held(holds: Mapping[str, Any], purpose: str | None = None) -> float:
    return sum(
        float(h.get("usd", 0.0))
        for h in holds.values()
        if purpose is None or h.get("purpose") == purpose
    )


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
    # Daily caps of further purposes, inside the allowance (e.g. ``cascade``).
    daily_caps: dict[str, float] = field(default_factory=dict)
    hold_ttl_s: float = HOLD_TTL_S

    @classmethod
    def from_config(cls, cfg: Any = None, *, path: Path | None = None) -> CloudBudget:
        if cfg is None:
            from llm_gate.config import load

            cfg = load("llm")
        b = (cfg.get("budget", {}) if hasattr(cfg, "get") else {}) or {}

        def usd(key: str, default: float) -> float:
            return amount(b.get(key, default), f"llm.yaml budget.{key}")

        daily = usd("daily_avg_usd", 2.0)
        for model, rates in (b.get("prices") or {}).items():
            for kind, rate in (rates or {}).items():
                if rate is not None:
                    amount(rate, f"llm.yaml budget.prices.{model}.{kind}")
        return cls(
            path=Path(os.path.expanduser(str(b.get("ledger", ""))))
            if b.get("ledger")
            else (path or default_ledger_path()),
            monthly_usd=usd("monthly_usd", 31 * daily),
            daily_avg_usd=daily,
            headroom_usd=usd("headroom_usd", 2.0),
            night_reserve_usd=usd("night_reserve_usd", 0.6),
            ide_daily_usd=usd("ide_daily_usd", 1.0),
            prices=b.get("prices") or None,
            daily_caps={
                **DEFAULT_DAILY_CAPS,
                **{
                    str(k): amount(v, f"llm.yaml budget.daily_caps.{k}")
                    for k, v in (b.get("daily_caps") or {}).items()
                },
            },
        )

    # -- cost ------------------------------------------------------------------
    def price(self, model: str) -> Mapping[str, float]:
        listed = DEFAULT_PRICES.get(model, _FALLBACK_PRICE)
        own = (self.prices or {}).get(model) or {}  # may set only some of them
        return {**listed, **{k: v for k, v in own.items() if v is not None}}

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
        self._append(row)
        return usd

    def _append(self, row: Mapping[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a+b") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            if f.seek(0, os.SEEK_END):
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":  # a writer died in the middle of its row
                    f.write(b"\n")
            f.write(json.dumps(row).encode() + b"\n")

    def record_openai(self, model: str, usage: Any) -> None:
        """An OpenAI call: tokens only, outside Claude's allowance (``usd`` 0)."""
        u = usage if isinstance(usage, Mapping) else {}
        self._append(
            {
                "ts": self.clock().isoformat(timespec="seconds"),
                "purpose": OPENAI,
                "who": "chat",
                "model": model,
                "batch": False,
                "usd": 0.0,
                "unpriced": True,
                "input_tokens": int(u.get("prompt_tokens") or u.get("input_tokens") or 0),
                "output_tokens": int(u.get("completion_tokens") or u.get("output_tokens") or 0),
            }
        )

    # -- reservations ------------------------------------------------------------
    def estimate(self, model: str, size: int, max_tokens: int) -> float:
        """The most one call can cost: ``size`` UTF-8 bytes of input (one token
        per byte, whatever the script), ``max_tokens`` out. It holds for
        ``model`` without tools, images or cache writes. The API may add more
        around the text than :data:`ESTIMATE_OVERHEAD_TOKENS`, or let a dearer
        model answer after a refusal; what its ``usage`` says is recorded."""
        p = self.price(model)
        tokens_in = size + ESTIMATE_OVERHEAD_TOKENS
        return float(tokens_in * p["input"] + max_tokens * p["output"]) / 1e6

    @contextmanager
    def _holds(self) -> Iterator[dict[str, Any]]:
        """The live reservations, under an exclusive lock; changes are saved."""
        path = self.path.with_name(self.path.name + ".holds")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a+", encoding="utf-8") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            f.seek(0)
            try:
                data = json.loads(f.read() or "{}")
            except ValueError:
                data = {}

            def save(left: dict[str, Any]) -> None:
                f.seek(0)
                f.truncate()
                f.write(json.dumps(left))
                f.flush()

            now = time.time()
            holds: dict[str, Any] = {}
            booked = False
            for k, h in data.items() if isinstance(data, dict) else ():
                if not isinstance(h, dict):
                    continue
                if now - float(h.get("at", 0)) < self.hold_ttl_s:
                    holds[k] = h
                elif h.get("book"):
                    try:
                        self._book(h)
                        booked = True
                    except OSError:
                        holds[k] = h  # not written down: it stays reserved
            if booked:
                save(holds)  # at once, so that no row is written twice
            yield holds
            save(holds)

    def _book(self, hold: Mapping[str, Any]) -> None:
        """A call that never said what it cost, as spent, on the day it was made."""
        ref = hold.get("ref")
        if ref and self._has_booking(ref):
            return  # a process died after it wrote the row, before it dropped the hold
        self._append(
            {
                "ts": hold.get("ts") or self.clock().isoformat(timespec="seconds"),
                "purpose": hold.get("purpose"),
                "who": f"{hold.get('purpose')} (unsettled)",
                "model": hold["book"],
                "batch": bool(hold.get("batch")),
                "usd": float(hold.get("usd", 0.0)),
                "unsettled": True,
                **_usage_dict({}),
                **({"ref": ref} if ref else {}),
            }
        )

    def _has_booking(self, ref: str) -> bool:
        try:
            return any(r.get("ref") == ref for r in self._rows())
        except UnicodeDecodeError:
            return False  # not known: rather booked twice than not at all

    def reserve(
        self, purpose: str, usd: float, *, book: str = "", ref: str = "", batch: bool = False
    ) -> str | None:
        """Set ``usd`` aside for a call about to be made; ``None`` when it does
        not fit (or cannot be written down: money that can't be counted isn't
        spent). Release it after :meth:`record`. With ``book`` (the model's
        name), one never released becomes a ledger row when it expires. ``ref`` (an id of
        the caller's, for :meth:`settle`) and ``batch`` go into that row."""
        try:
            with self._holds() as holds:
                # The ledger must be there to append to, and readable to the end:
                # :meth:`_rows` takes one it can't read for an empty one.
                with self.path.open("a+", encoding="utf-8") as f:
                    f.seek(0)
                    for _ in f:
                        pass
                if self._left(purpose, holds) < usd:
                    return None
                key = secrets.token_hex(8)
                holds[key] = {"purpose": purpose, "usd": round(usd, 6), "at": time.time()}
                if book:
                    ts = self.clock().isoformat(timespec="seconds")
                    holds[key] |= {"book": book, "ts": ts}
                    if ref:
                        holds[key]["ref"] = ref
                    if batch:
                        holds[key]["batch"] = True
                return key
        except (OSError, UnicodeDecodeError):
            return None

    def release(self, key: str) -> None:
        try:
            with self._holds() as holds:
                holds.pop(key, None)
        except OSError:
            pass  # it expires

    def charge(self, key: str) -> None:
        """Book a reservation made with ``book`` as spent, now: its call may
        have been billed, but never said for how much."""
        try:
            with self._holds() as holds:
                if key in holds:
                    self._book(holds[key])
                    del holds[key]
        except OSError:
            pass  # it is booked when it expires

    def settle(self, ref: str, purpose: str, model: str, usage: Any) -> float | None:
        """Correct the booking ``ref`` of a batch to what its ``usage`` costs (that of all
        its results, added up). Returns the cost, or ``None`` when the ledger cannot be read
        or written: try again later. Only the first call writes; another gets the cost that
        was settled then.

        The correction has the date of the booking, so it changes the day and the month in
        which the batch was sent. Without a booking (a lost ledger) the cost is written as
        an ordinary row of today: nothing is given back that was not booked. The API reports
        the ``usage`` of a refusal also when it is free, so the cost is an upper bound."""
        try:
            with self._holds() as holds:  # its lock: one settles at a time
                for key in [k for k, h in holds.items() if h.get("ref") == ref]:
                    self._book(holds[key])
                    del holds[key]
                # Not _rows(): that takes a ledger it can't open for an empty one.
                with self.path.open("a+", encoding="utf-8") as f:
                    f.seek(0)
                    rows = [row for line in f.read().split("\n") for row in _parse(line)[0]]
                booked = [row for row in rows if row.get("ref") == ref]
                done = [row for row in rows if row.get("settles") == ref]
                before = sum(float(row.get("usd", 0.0)) for row in booked + done)
                if done:
                    return round(before, 6)
                usd = max(0.0, self.cost(model, usage, batch=True))
                self._append(
                    {
                        "ts": booked[0]["ts"]
                        if booked
                        else self.clock().isoformat(timespec="seconds"),
                        "purpose": purpose,
                        "who": f"{purpose} (settled)",
                        "model": model,
                        "batch": True,
                        "usd": round(usd - before, 6),
                        **_usage_dict(usage),
                        "settles": ref,
                    }
                )
                return round(usd, 6)
        except (OSError, UnicodeDecodeError):
            return None

    def is_settled(self, ref: str) -> bool:
        """Does the ledger say what the batch ``ref`` really cost? False when in doubt."""
        try:
            return any(row.get("settles") == ref for row in self._rows())
        except (OSError, UnicodeDecodeError):
            return False

    def held(self, purpose: str | None = None) -> float:
        """Dollars reserved by calls that are running now."""
        try:
            with self._holds() as holds:
                return _held(holds, purpose)
        except OSError:
            return 0.0

    # -- reading ---------------------------------------------------------------
    def _rows(self) -> list[dict[str, Any]]:
        try:
            # Rows are ASCII, so a torn one is still text. A file that is not raises
            # here, and Claude is not called: its spend is unknown.
            lines = self.path.read_text(encoding="utf-8").split("\n")
        except OSError:
            return []
        out = []
        bad = []
        for n, line in enumerate(lines, 1):
            rows, torn = _parse(line)
            out += rows
            if torn:
                bad.append(n)
        if bad and self.path not in _warned:
            _warned.add(self.path)
            log.error(
                "SPEND LEDGER DAMAGED: %s, line %s: what cannot be read there is NOT counted in "
                "the spend. Compare with the provider's console and mend or remove the line.",
                self.path,
                ", ".join(map(str, bad[:10])) + (" …" if len(bad) > 10 else ""),
            )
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

    def today_count(self, purpose: str) -> int:
        """How many calls of ``purpose`` the ledger has for today."""
        day = self.clock().date().isoformat()
        return sum(
            r.get("purpose") == purpose and str(r.get("ts", "")).startswith(day)
            for r in self._rows()
        )

    def cap_to_date(self) -> float:
        """What may have been spent by the end of today this month."""
        return min(self.monthly_usd, self.daily_avg_usd * self.clock().day + self.headroom_usd)

    def left(self, purpose: str = DAY) -> float:
        """Dollars still allowed for ``purpose`` right now (running calls' reservations
        count as spent)."""
        if not self.path.parent.is_dir():
            return self._left(purpose, {})
        try:
            with self._holds() as holds:
                return self._left(purpose, holds)
        except OSError:
            return 0.0

    def _left(self, purpose: str, holds: Mapping[str, Any]) -> float:
        free = self.cap_to_date() - self.month_spent() - _held(holds)
        if purpose != NIGHT:
            free -= self.night_reserve_usd
        caps = {IDE: self.ide_daily_usd, **self.daily_caps}
        if purpose in caps:
            free = min(free, caps[purpose] - self.today_spent(purpose) - _held(holds, purpose))
        return max(0.0, free)

    def allows(self, purpose: str = DAY, estimate_usd: float = 0.0) -> bool:
        return self.left(purpose) > estimate_usd


__all__ = [
    "CODE",
    "DAY",
    "IDE",
    "NIGHT",
    "OPENAI",
    "CloudBudget",
    "default_ledger_path",
    "not_billed",
    "text_bytes",
]

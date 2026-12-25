# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the coding models were used for, in numbers only.

``<state>/gateway/usage/<day>.jsonl``, one line per request: time, door, served
model name, status, seconds, tokens and how many tools the model called. No text, no
path, no client, no project. Off unless ``llm.yaml gateway.usage_log.enabled``.
"""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Callable, Mapping
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any

log = logging.getLogger("llm_gate.gateway")

TOKENS = ("prompt_tokens", "completion_tokens", "cached")


class ToolCalls:
    """Counts the tool calls in an OpenAI answer, whole or line by line."""

    def __init__(self) -> None:
        self._seen: set[tuple[int, int]] = set()

    @property
    def n(self) -> int:
        return len(self._seen)

    def feed(self, raw: bytes) -> None:
        if b'"tool_calls"' not in raw:
            return
        try:
            for c in json.loads(raw.strip().removeprefix(b"data:")).get("choices") or ():
                said = c.get("message") or c.get("delta") or {}
                for i, call in enumerate(said.get("tool_calls") or ()):
                    self._seen.add((int(c.get("index") or 0), int(call.get("index", i))))
        except (ValueError, TypeError, AttributeError, RecursionError):
            return


class UsageLog:
    """Appends to today's file and drops files older than ``keep_days``. A request
    never fails because of it."""

    def __init__(
        self, directory: Path, *, keep_days: int = 90, now: Callable[[], datetime] = datetime.now
    ) -> None:
        self.dir, self.keep_days, self._now = directory, keep_days, now
        self._pruned: date | None = None

    def add(
        self,
        door: str,
        model: str,
        status: int,
        seconds: float,
        ttfb: float,
        usage: Mapping[str, Any],
        tool_calls: int,
    ) -> None:
        now = self._now()
        row = {
            "at": now.isoformat(timespec="seconds"),
            "door": door,
            "model": model,
            "status": status,
            "seconds": round(seconds, 2),
            "ttfb_s": round(ttfb, 2),
            **{k: usage[k] for k in TOKENS if isinstance(usage.get(k), int)},
            "tool_calls": tool_calls,
        }
        try:
            self.dir.mkdir(parents=True, exist_ok=True, mode=0o700)
            if self._pruned != now.date():
                self._pruned = now.date()
                self._prune(now.date())
            flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
            fd = os.open(self.dir / f"{now:%Y-%m-%d}.jsonl", flags, 0o600)
            with os.fdopen(fd, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        except OSError as exc:
            log.debug("gateway: usage not written (%s)", exc)

    def _prune(self, today: date) -> None:
        for p in self.dir.glob("*.jsonl"):
            try:
                day = date.fromisoformat(p.stem)
            except ValueError:
                continue
            if today - day > timedelta(days=self.keep_days):
                p.unlink(missing_ok=True)


def from_config(cfg: Mapping[str, Any]) -> UsageLog | None:
    """``gateway.usage_log`` → the log, or None when it is off."""
    raw = cfg.get("usage_log")
    c = raw if isinstance(raw, Mapping) else {}
    if c.get("enabled") is not True:
        return None
    return UsageLog(usage_dir(), keep_days=max(1, int(c.get("keep_days", 90))))


def usage_dir() -> Path:
    from llm_gate.paths import state_root

    return state_root() / "gateway" / "usage"


__all__ = ["ToolCalls", "UsageLog", "from_config", "usage_dir"]

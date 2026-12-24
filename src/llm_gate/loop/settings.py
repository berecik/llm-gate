# SPDX-License-Identifier: AGPL-3.0-or-later
"""``loop.yaml`` as a checked object. What it switches on needs a plain ``true``."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from llm_gate import limits
from llm_gate.loop.decide import Rule

COMMANDS = ("train", "serve", "promote", "rollback")


class ConfigError(ValueError):
    """``loop.yaml`` cannot be used."""


@dataclass(frozen=True)
class LoopConfig:
    enabled: bool = False
    index: str = "check"  # check | run | off
    usage: bool = True
    tune: bool = False
    tune_every_days: float = 7
    retrain: bool = False
    every_days: float = 7
    min_new_examples: int = 200
    max_nights: int = 8
    dataset_config: str = ""
    window: tuple[str, str] = ("", "")
    grace_s: float = 300
    slot: str = ""
    slot_wait_s: float = 600
    commands: Mapping[str, tuple[str, ...]] = field(
        default_factory=lambda: dict.fromkeys(COMMANDS, ())
    )
    port: int = 0
    name: str = "candidate"
    ready_s: float = 600
    base: str = ""
    live_model: str = ""
    taskset: str = ""
    skip_tasks: tuple[str, ...] = ()
    kinds: tuple[str, ...] = ("commit", "function")
    repeats: int = 3
    max_age_days: float = 30
    rule: Rule = field(default_factory=Rule)
    promote: bool = False
    keep_versions: int = 2
    synced_paths: tuple[Path, ...] = ()
    machine_id: str = ""
    keep_days: int = 90
    notice: bool = True

    def problems(self) -> list[str]:
        """What a retrain still needs."""
        if not self.retrain:
            return []
        out = [f"commands.{c} is empty" for c in ("train", "serve") if not self.commands[c]]
        if not 1 <= self.port <= 65535:
            out.append("serve.port is not a port")
        if not self.taskset:
            out.append("eval.taskset is empty")
        if self.repeats < 1:
            out.append("eval.repeats is below 1")
        if self.promote:
            out += [
                f"commands.{c} is empty" for c in ("promote", "rollback") if not self.commands[c]
            ]
            if not self.live_model:
                out.append("serve.live_model is empty")
        return out


def _words(name: str, raw: Any) -> tuple[str, ...]:
    if raw in (None, ""):
        return ()
    if not isinstance(raw, list):
        raise ConfigError(f"commands.{name} must be a list of words, e.g. [/path/to/{name}.sh]")
    return tuple(str(x) for x in raw)


def _list(raw: Any) -> tuple[str, ...]:
    return tuple(str(x) for x in ([raw] if isinstance(raw, str) else raw or ()) if str(x))


def clock(text: str, now: datetime) -> datetime:
    """``HH:MM`` on the day of ``now``."""
    try:
        at = datetime.strptime(text, "%H:%M")
    except ValueError:
        raise ConfigError(f"a time looks like 04:15, not {text!r}") from None
    return now.replace(hour=at.hour, minute=at.minute, second=0, microsecond=0)


def _num(name: str, value: Any) -> float:
    """A setting that is a finite number of 0 or more (never NaN or infinity)."""
    try:
        return limits.amount(value, name)
    except ValueError as exc:
        raise ConfigError(str(exc)) from None


def _whole(name: str, value: Any) -> int:
    try:
        return limits.count(value, name)
    except ValueError as exc:
        raise ConfigError(str(exc)) from None


def config_from(raw: Mapping[str, Any]) -> LoopConfig:
    def sub(key: str) -> Mapping[str, Any]:
        v = raw.get(key)
        return v if isinstance(v, Mapping) else {}

    steps, train, window, serve = sub("steps"), sub("retrain"), sub("window"), sub("serve")
    ev, dec, report, cmds = sub("eval"), sub("decide"), sub("report"), sub("commands")
    d = LoopConfig()
    index = steps.get("index", d.index)
    index = "off" if index is False else str(index)  # YAML reads `off` as false
    if index not in ("check", "run", "off"):
        raise ConfigError("steps.index is check, run or off")
    times = (str(window.get("start") or ""), str(window.get("end") or ""))
    if bool(times[0]) != bool(times[1]):
        raise ConfigError("window needs both start and end, or neither")
    for t in times:
        if t:
            clock(t, datetime.now())
    name = str(serve.get("name") or d.name)
    if not re.fullmatch(r"[\w.-]{1,64}", name):
        raise ConfigError("serve.name is one word")
    rule = Rule(
        margin=_num("margin", dec.get("margin", Rule.margin)),
        confidence=_num("confidence", dec.get("confidence", Rule.confidence)),
        tool_call_margin=_num(
            "tool_call_margin", dec.get("tool_call_margin", Rule.tool_call_margin)
        ),
        max_lost=_num("max_lost", dec.get("max_lost", Rule.max_lost)),
    )
    if not 0.5 < rule.confidence < 1 or rule.margin < 0 or rule.tool_call_margin < 0:
        raise ConfigError("decide: confidence is between 0.5 and 1, the margins are 0 or more")
    if not 0 <= rule.max_lost <= 0.05:
        raise ConfigError("decide.max_lost is a share between 0 and 0.05")
    keep = _whole("keep_versions", raw.get("keep_versions", d.keep_versions))
    if keep < 1:
        raise ConfigError("keep_versions is 1 or more")
    return LoopConfig(
        enabled=raw.get("enabled") is True,
        index=index,
        usage=steps.get("usage", d.usage) is True,
        tune=steps.get("tune") is True,
        tune_every_days=_num("tune_every_days", raw.get("tune_every_days", d.tune_every_days)),
        retrain=train.get("enabled") is True,
        every_days=_num("every_days", train.get("every_days", d.every_days)),
        min_new_examples=_whole(
            "min_new_examples", train.get("min_new_examples", d.min_new_examples)
        ),
        max_nights=_whole("max_nights", train.get("max_nights", d.max_nights)),
        dataset_config=str(train.get("dataset_config") or ""),
        window=times,
        grace_s=_num("grace_s", window.get("grace_s", d.grace_s)),
        slot=str(raw.get("slot") or ""),
        slot_wait_s=_num("slot_wait_s", raw.get("slot_wait_s", d.slot_wait_s)),
        commands={c: _words(c, cmds.get(c)) for c in COMMANDS},
        port=int(serve.get("port") or 0),
        name=name,
        ready_s=_num("ready_s", serve.get("ready_s", d.ready_s)),
        base=str(serve.get("base") or ""),
        live_model=str(serve.get("live_model") or ""),
        taskset=str(ev.get("taskset") or ""),
        skip_tasks=_list(ev.get("skip_tasks")),
        kinds=_list(ev.get("kinds")) or d.kinds,
        repeats=_whole("repeats", ev.get("repeats", d.repeats)),
        max_age_days=_num("max_age_days", ev.get("max_age_days", d.max_age_days)),
        rule=rule,
        promote=raw.get("promote") is True,
        keep_versions=keep,
        synced_paths=tuple(Path(p).expanduser() for p in _list(raw.get("synced_paths"))),
        machine_id=str(raw.get("machine_id") or "").strip(),
        keep_days=_whole("keep_days", report.get("keep_days", d.keep_days)),
        notice=report.get("notice", d.notice) is True,
    )


def load_config() -> LoopConfig:
    from llm_gate.config import load

    try:
        return config_from(load("loop").data)
    except (TypeError, ValueError) as exc:
        raise ConfigError(str(exc)) from exc

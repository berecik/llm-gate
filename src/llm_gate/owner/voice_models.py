# SPDX-License-Identifier: AGPL-3.0-or-later
"""The models that rewrite a notice or read a spoken answer.

A model is named as in ``llm.yaml routing``: ``ollama-11b``, an ``llm`` resource of
``mesh.yaml``, an entry of ``routing.backends``. The router of the conversation models
builds it, so what counts as cloud here is what counts as cloud there, and a paid call
goes through the same spend ledger, reservation and allowance.

Two rules are kept here and not left to the configuration:

* the first step is local whatever ``model`` names: a cloud backend, or another gateway
  that is not marked ``private: true``, is not asked;
* the levels in ``cloud`` are asked only for text that is ``shareable``, and a paid one
  only when ``llm.yaml`` has a ``budget`` block.

A third one is a number: ``cloud_max_per_day`` calls of cloud levels a day, the interpreter and
the answers together. A call is counted before it is made; where that cannot be done, there is
none.

Every call runs in a thread of its own, so a model that hangs cannot hold a notice up.
One that is still busy with an earlier call is skipped.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from copy import copy
from dataclasses import dataclass
from datetime import date
from typing import Any

from llm_gate.config import Config
from llm_gate.config import load as load_config

log = logging.getLogger("llm_gate.notify")

LOCAL = "local"
CLOUD = "cloud:"
CLOUD_HEADER = "X-LLM-Gate-Cloud"  # gateway.cloud_code has it too, and imports a lot
_LEAST_S = 0.2  # with less time than this a level is not asked
_THOUGHT = re.compile(r"^\s*<think>.*?</think>", re.DOTALL)
# For a model server that speaks the OpenAI protocol: a short answer, at once.
_SHORT = {
    "max_tokens": 500,
    "temperature": 0,
    "chat_template_kwargs": {"enable_thinking": False},
}

#: Tests put their fakes here: backend name → an object with ``available`` and ``chat``.
fakes: dict[str, Any] | None = None

_lock = threading.Lock()
_routers: dict[str, Any] = {}  # by name, all of the configuration `_built_for`
_built_for = ""
_busy: dict[tuple[str, str], threading.Semaphore] = {}


@dataclass(frozen=True)
class Reply:
    """What one level said: ``text``, or ``why`` there is none."""

    level: str  # "local" or "cloud:<name>"
    text: str = ""
    why: str = ""


class _Limit(Exception):
    """Enough calls were made."""


def _router(name: str) -> Any:
    """A router with one chain, ``name``; kept while the configuration is the same."""
    global _built_for
    from llm_gate.routing.model_router import ModelRouter

    data = dict(load_config("llm").data)
    data["routing"] = {**(data.get("routing") or {}), "tasks": {name: [name]}}
    if fakes is not None:
        return ModelRouter(Config("llm", data), backends=dict(fakes))
    whole = json.dumps(load_config("llm").data, sort_keys=True, default=str)
    with _lock:
        if whole != _built_for:
            _routers.clear()
            _built_for = whole
        if name not in _routers:
            _routers[name] = ModelRouter(Config("llm", data))
        return _routers[name]


def _count_cloud() -> bool:
    """One more call of a cloud level today, in ``<state>/proxy/cloud-calls.json``; ``False``
    when that is one too many, or when it cannot be read or written."""
    from llm_gate.owner import notify

    path, today = notify.state_dir() / "cloud-calls.json", date.today().isoformat()
    try:
        most = int(notify.config()["cloud_max_per_day"])
        with notify._questions_locked():
            count = 0
            if path.exists():
                seen = json.loads(path.read_text(encoding="utf-8"))
                # A day to come is one before the clock was put back: no new day for that.
                count = int(seen["count"]) if str(seen["day"]) >= today else 0
            may = 0 <= count < most
            notify._write_json(path, {"day": today, "count": count + may})
            return may
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        log.warning("%s: no cloud call (%s)", path.name, type(exc).__name__)
        return False


def _chat(
    name: str,
    local: bool,
    system: str,
    user: str,
    seconds: float,
    may: Callable[[bool], bool] | None,
) -> str:
    from llm_gate.llm.anthropic_llm import AnthropicLlm
    from llm_gate.llm.mesh_openai import MeshOpenAiLlm
    from llm_gate.llm.openai import OpenAiClient
    from llm_gate.routing.cloud_budget import CODE, DAY

    router = _router(name)
    if local and router.is_cloud(name):
        raise PermissionError("not a local model")
    if router.is_paid(name) and not load_config("llm").get("budget"):
        raise PermissionError("no budget block")
    for _name, llm in router.route(name, local_only=local):
        if isinstance(llm, (AnthropicLlm, OpenAiClient)):
            llm = copy(llm)  # these settings are this call's
            # Nobody waits for a late answer, but it may have been billed.
            llm.charge_failed = True
        if hasattr(llm, "timeout"):
            llm.timeout = max(1.0, seconds)
        if isinstance(llm, MeshOpenAiLlm):
            llm.extra = _SHORT
            if not router.is_cloud(name):  # should it be a gateway: none of its paid models
                llm.more_headers = {CLOUD_HEADER: "never"}
        if isinstance(llm, AnthropicLlm) and llm.purpose == DAY:
            llm.purpose = CODE  # the tools' own cap, not the money for conversation
            if not llm.available:
                continue
        if (may and not may(not local)) or not (local or _count_cloud()):
            raise _Limit
        return _THOUGHT.sub("", str(llm.chat(user, system=system))).strip()
    raise ConnectionError("not available")  # away, no key, or the budget is used up


def _one(
    step: str,
    level: str,
    name: str,
    system: str,
    user: str,
    seconds: float,
    may: Callable[[bool], bool] | None,
) -> Reply:
    from llm_gate.routing.model_router import _LOCAL as IN_PROCESS

    # A model in this process cannot answer two questions at once, whoever asks.
    slot = ("", name) if name in IN_PROCESS else (step, name)
    with _lock:
        free = _busy.setdefault(slot, threading.Semaphore(1))
    if not free.acquire(blocking=False):
        return Reply(level, why="busy")
    got: list[Reply] = []

    def work() -> None:
        try:
            text = _chat(name, level == LOCAL, system, user, seconds, may)
            got.append(Reply(level, text, "" if text else "empty"))
        except _Limit:
            got.append(Reply(level, why="limit"))
        except Exception as exc:  # noqa: BLE001 — its text may quote the prompt: its kind only
            log.info("%s: %s gave no answer (%s)", step, level, type(exc).__name__)
            got.append(Reply(level, why="failed"))
        finally:
            free.release()

    t = threading.Thread(target=work, daemon=True, name=f"llm-gate-{step}")
    t.start()
    t.join(seconds)
    return got[0] if got else Reply(level, why="timeout")


def replies(
    step: str,
    cfg: dict[str, Any],
    system: str,
    user: str,
    *,
    shareable: bool,
    deadline: float,
    may: Callable[[bool], bool] | None = None,
) -> Iterator[Reply]:
    """Ask the levels in order, one for each turn of the caller's loop: the local
    ``cfg["model"]``, then, only for ``shareable`` text, those of ``cfg["cloud"]``. All end
    by ``deadline`` (:func:`time.monotonic`); a level that others follow gets half of what
    is left. ``may`` is asked before each call, with "is it a cloud level?"."""
    levels: list[tuple[str, str]] = []
    if model := str(cfg.get("model") or ""):
        levels.append((LOCAL, model))
    cloud = cfg.get("cloud") or []
    if shareable and isinstance(cloud, Sequence) and not isinstance(cloud, str):
        levels += [(CLOUD + str(n), str(n)) for n in cloud]
    for i, (level, name) in enumerate(levels):
        left = deadline - time.monotonic()
        if left < _LEAST_S:
            yield Reply(level, why="timeout")
            return
        yield _one(step, level, name, system, user, left if i + 1 == len(levels) else left / 2, may)

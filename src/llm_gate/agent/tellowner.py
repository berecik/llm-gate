# SPDX-License-Identifier: AGPL-3.0-or-later
"""A notice for the owner from a command: on this machine, else through the gate.

Notices may be on only where the gate runs: its service has a configuration of its own, or
it is another machine. A command that finds them off here hands the sentence to the gate it
works with (``POST /v1/notify``, docs/OWNER-NOTICES.md §5).

What is sent is the sentence that would have been spoken here. A gate on another machine
gets ``away`` instead, when the caller names one: the words that may leave this machine.
"""

from __future__ import annotations

import ipaddress
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from llm_gate.agent.client import ChatClient, GateError
from llm_gate.agent.settings import GateConfigError, Settings
from llm_gate.knowledge.secrets import redact
from llm_gate.owner import notify as owner_notify

VIAS = ("auto", "local", "gate")
NOTIFY_PATH = "/v1/notify"
GATE_S = 3.0  # for one address
TOTAL_S = 10.0  # for all of them
SENT_MAX = 600  # what the gate's door takes (owner_doors.TEXT_MAX)


@dataclass(frozen=True)
class Phrase:
    """A key of ``phrases.yaml`` and what goes into it."""

    key: str
    params: Mapping[str, Any] = field(default_factory=dict)


def on_this_machine(url: str) -> bool:
    """Is the address a loopback one? By its text: a name that has to be looked up, or an
    address of a network card, counts as another machine."""
    try:
        host = urlsplit(url).hostname or ""
        return host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def tell_owner(
    phrase: Phrase,
    *,
    kind: str,
    priority: str,
    source: str,
    away: Phrase | None = None,
    via: str = "auto",
) -> dict[str, Any]:
    """What became of the notice: ``status`` (``queued``, ``held``, ``dropped``; ``off``: the
    gate has notices off; ``failed``), ``via`` (``local``, ``gate``) and mostly a ``reason``.
    Never raises, and takes no longer than about :data:`TOTAL_S`."""
    here: dict[str, Any] = {}
    if via != "gate":
        here = _local(phrase, kind=kind, priority=priority, source=source)
        off = here["status"] == "dropped" and here.get("reason") == "disabled"
        if via == "local" or not off:
            return here
    try:
        s = Settings.from_config()
    except (GateConfigError, OSError, ValueError) as exc:
        return here or _failed(f"no usable gate settings ({type(exc).__name__})")
    if not s.token:
        return here or _failed("there is no token for the gate")

    got: list[dict[str, Any]] = []
    until = time.monotonic() + TOTAL_S

    def send() -> None:
        try:
            got.append(_through(s, phrase, away or phrase, kind, priority, until))
        except Exception as exc:  # noqa: BLE001 — the text may quote the token: its kind only
            got.append(_failed(type(exc).__name__))

    # A thread: looking up a name and an answer that trickles in obey no socket timeout.
    t = threading.Thread(target=send, daemon=True)
    t.start()
    t.join(TOTAL_S)
    return got[0] if got else _failed(f"no answer in {TOTAL_S:g} s")


def _local(phrase: Phrase, *, kind: str, priority: str, source: str) -> dict[str, Any]:
    try:
        said = owner_notify.notify(
            key=phrase.key,
            params=dict(phrase.params),
            kind=kind,
            priority=priority,
            source=source,
        )
    except Exception as exc:  # noqa: BLE001 — a notice never ends the work it is about
        return {"status": "failed", "via": "local", "reason": f"{type(exc).__name__}: {exc}"[:200]}
    return _result(said, "local")


def _through(
    s: Settings, phrase: Phrase, away: Phrase, kind: str, priority: str, until: float
) -> dict[str, Any]:
    """The first gate, in the configured order, that takes the notice."""
    off, broken = False, []
    for url in s.urls:
        left = until - time.monotonic()
        if left <= 0:
            broken.append(f"no time left for {url}")
            break
        p = phrase if on_this_machine(url) else away
        body = {
            "text": owner_notify.worded(p.key, dict(p.params), limit=SENT_MAX),
            "kind": kind,
            "priority": priority,
            "as_is": True,  # a phrase: no model at the gate is to word it
        }
        try:
            said = ChatClient(url, s.token).post_json(NOTIFY_PATH, body, timeout=min(GATE_S, left))
        except GateError as exc:
            if exc.status == 404 and "notices are off" in str(exc):
                off = True
            else:
                broken.append(str(exc))
            continue
        if isinstance(said, dict) and said.get("status") in ("queued", "held", "dropped"):
            return _result(said, "gate")
        broken.append(f"{url} gave an answer that is not a gate's")
    if off and not broken:
        return {"status": "off", "via": "gate", "reason": "the gate has notices off, too"}
    return _failed("; ".join(broken))


def _result(said: Mapping[str, Any], via: str) -> dict[str, Any]:
    out = {"status": said["status"], "via": via}
    if why := said.get("reason"):
        out["reason"] = str(why)[:200]
    return out


def _failed(why: str) -> dict[str, Any]:
    return {"status": "failed", "via": "gate", "reason": redact(why)[:300]}


__all__ = ["VIAS", "Phrase", "on_this_machine", "tell_owner"]

# SPDX-License-Identifier: AGPL-3.0-or-later
"""The gateway's doors to the owner: notices and questions.

``POST /v1/notify``, ``POST /v1/ask``, ``GET /v1/ask/<id>`` and the MCP tools
``notify_owner`` / ``ask_owner`` / ``owner_answer`` let coding agents behind
the gateway send the owner a short notice (spoken by a voice assistant when one
is connected, see docs/OWNER-NOTICES.md) and ask a closed question. The work is
done by ``llm_gate.owner.notify``; this module only validates input and shapes
replies. Nothing here calls a model, and nothing is queued when notify.yaml has
``enabled: false``.
"""

from __future__ import annotations

import json
import time
from typing import Any

from llm_gate.gateway.clients import Client
from llm_gate.owner import notify as owner_notify

ASK_WAIT_DEFAULT_S = 120
ASK_WAIT_MAX_S = 280  # below common client tool-call timeouts
TEXT_MAX = 600  # accepted input; the spoken text is cut further
CLIENT_QUESTION_S = 300  # the longest that a named client's question stays open


class DoorError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status


def _text(body: dict[str, Any], field: str = "text") -> str:
    text = body.get(field)
    if not isinstance(text, str) or not text.strip():
        raise DoorError(400, f"{field} must be a non-empty string")
    if len(text) > TEXT_MAX:
        raise DoorError(400, f"{field} is longer than {TEXT_MAX} characters")
    return text


def _enabled() -> None:
    if not owner_notify.config().get("enabled"):
        raise DoorError(404, "owner notices are off on this host (notify.yaml)")


def notify(body: dict[str, Any], *, source: str, guest: Client | None = None) -> dict[str, Any]:
    """``guest``: the named client that asks, instead of ``source``. It is named aloud and
    has an hourly number of its own (``notices_per_hour``)."""
    _enabled()
    kind = str(body.get("kind", "info"))
    if kind not in owner_notify.KINDS or kind == "question":
        raise DoorError(
            400, f"kind must be one of {[k for k in owner_notify.KINDS if k != 'question']}"
        )
    priority = str(body.get("priority", ""))
    if priority and priority not in owner_notify.PRIORITIES:
        raise DoorError(400, f"priority must be one of {list(owner_notify.PRIORITIES)}")
    return owner_notify.notify(
        _text(body),
        kind=kind,
        priority=priority,
        source=source,
        client=guest.name if guest else "",
        per_hour=guest.notices_per_hour if guest else 0,
    )


def _public(q: dict[str, Any]) -> dict[str, Any]:
    return {
        k: q.get(k)
        for k in (
            "id",
            "text",
            "options",
            "cli_only",
            "status",
            "answer",
            "via",
            "asked",
            "expires",
        )
    }


def ask(body: dict[str, Any], *, source: str, guest: Client | None = None) -> dict[str, Any]:
    """``guest``: as for :func:`notify`; it has one open question at a time, for at most
    :data:`CLIENT_QUESTION_S`."""
    _enabled()
    options = body.get("options") or []
    if not (isinstance(options, list) and all(isinstance(o, str) for o in options)):
        raise DoorError(400, "options must be a list of strings")
    if len(options) == 1 or len(options) > int(owner_notify.config()["questions"]["max_options"]):
        raise DoorError(400, "give no options (yes / no) or two to four")
    timeout = body.get("timeout_s")
    if timeout is not None and not (isinstance(timeout, (int, float)) and 30 <= timeout <= 86400):
        raise DoorError(400, "timeout_s must be 30-86400")
    wait = body.get("wait_s", 0)
    if not isinstance(wait, (int, float)) or not wait >= 0:  # nan too
        raise DoorError(400, "wait_s must be a non-negative number")
    if guest is not None:
        timeout = min(timeout or CLIENT_QUESTION_S, CLIENT_QUESTION_S)
    try:
        q = owner_notify.ask(
            _text(body),
            options,
            cli_only=bool(body.get("cli_only")),
            timeout_s=timeout,
            source=source,
            client=guest.name if guest else "",
            per_hour=guest.notices_per_hour if guest else 0,
        )
    except owner_notify.TooMany as exc:
        raise DoorError(429, str(exc)) from exc
    return _public(wait_answer(str(q["id"]), min(float(wait), ASK_WAIT_MAX_S)))


def wait_answer(qid: str, wait_s: float) -> dict[str, Any]:
    deadline = time.monotonic() + wait_s
    while True:
        q = owner_notify.get_question(qid)
        if q is None:
            raise DoorError(404, "no such question")
        if q["status"] != "open" or time.monotonic() >= deadline:
            return q
        time.sleep(1.0)


def get(qid: str, *, asker: str = "") -> dict[str, Any]:
    """A question; with ``asker`` (the source of its questions) only one of its own."""
    q = owner_notify.get_question(qid)
    if q is None or (asker and q.get("source") != asker):
        raise DoorError(404, "no such question")
    return _public(q)


MCP_TOOLS: list[dict[str, Any]] = [
    {
        "name": "notify_owner",
        "title": "Tell the owner something (spoken aloud when a speaker is connected)",
        "description": (
            "Speak one short sentence to the owner in the room, in their current language "
            "(write it in that language if you know it, otherwise English). Use for a "
            "finished or failed long task, or something they must know now. No code, no "
            "secrets, no file contents: it is said aloud. Low-priority notices wait while "
            "media plays and until the morning."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "One or two short sentences."},
                "kind": {
                    "type": "string",
                    "enum": ["info", "done", "failed", "escalated", "budget", "node"],
                    "default": "info",
                },
                "priority": {"type": "string", "enum": ["low", "normal", "high"]},
            },
            "required": ["text"],
        },
    },
    {
        "name": "ask_owner",
        "title": "Ask the owner a closed question by voice",
        "description": (
            "Ask the owner a yes/no question, or one with two to four options; it is "
            "said aloud and they answer by voice or with the `llm-gate-owner answer` "
            "command. "
            "Waits up to wait_s seconds; if the status is still `open`, call owner_answer "
            "later with the id. Set cli_only for anything destructive or that spends "
            "money: such a question cannot be answered by voice. An unanswered question "
            "is never consent."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "The question, one sentence."},
                "options": {
                    "type": "array",
                    "items": {"type": "string"},
                    "maxItems": 4,
                    "description": "Omit for yes / no.",
                },
                "cli_only": {"type": "boolean", "default": False},
                "wait_s": {
                    "type": "number",
                    "default": ASK_WAIT_DEFAULT_S,
                    "maximum": ASK_WAIT_MAX_S,
                },
                "timeout_s": {"type": "number", "description": "When the question expires."},
            },
            "required": ["text"],
        },
    },
    {
        "name": "owner_answer",
        "title": "Read the owner's answer to an earlier question",
        "description": "Status and answer of a question asked with ask_owner.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "id": {"type": "string"},
                "wait_s": {"type": "number", "default": 0, "maximum": ASK_WAIT_MAX_S},
            },
            "required": ["id"],
        },
    },
]
MCP_TOOL_NAMES = frozenset(t["name"] for t in MCP_TOOLS)


def advertised_tools() -> list[dict[str, Any]]:
    """The owner tools, listed only where notices are switched on."""
    return MCP_TOOLS if owner_notify.config().get("enabled") else []


def mcp_tool(name: str, args: dict[str, Any], *, guest: Client | None = None) -> str:
    """``guest``: the named client that calls; it reads answers to its own questions."""
    if name == "notify_owner":
        return json.dumps(notify(args, source="mcp", guest=guest), ensure_ascii=False)
    if name == "ask_owner":
        return json.dumps(
            ask({"wait_s": ASK_WAIT_DEFAULT_S, **args}, source="mcp", guest=guest),
            ensure_ascii=False,
        )
    if name == "owner_answer":
        wait = args.get("wait_s", 0)
        if not isinstance(wait, (int, float)) or not wait >= 0:  # nan too
            raise DoorError(400, "wait_s must be a non-negative number")
        if guest is not None:
            get(str(args.get("id", "")), asker=owner_notify.CLIENT_SOURCE + guest.name)
        return json.dumps(
            _public(wait_answer(str(args.get("id", "")), min(float(wait), ASK_WAIT_MAX_S))),
            ensure_ascii=False,
        )
    raise DoorError(404, f"unknown tool {name!r}")

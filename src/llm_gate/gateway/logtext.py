# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a caller sent, as the gateway's log may show it: one short printable line, and no
token. Every log call that formats such a value goes through :func:`shown`."""

from __future__ import annotations

import re
from typing import Any

from llm_gate.knowledge.secrets import redact

TOKEN_PREFIX = "lgc_"  # of the tokens that `llm-gate clients add` makes
LOG_CHARS = 80
MESSAGE_CHARS = 300  # an error message of ours that quotes something
_TOKEN = re.compile(re.escape(TOKEN_PREFIX) + r"[A-Za-z0-9_-]*")
_LOOK_AT = 2000  # characters; the rest is never looked at


def shown(value: Any, limit: int = LOG_CHARS) -> str:
    """``value`` for a line of the log: tokens masked, whatever is not printable (a line
    break, an escape) as ``?``, at most ``limit`` characters."""
    text = str(value)[:_LOOK_AT]
    text = _TOKEN.sub(TOKEN_PREFIX + "…", redact(text))
    text = "".join(c if c.isprintable() else "?" for c in text)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def quoted(value: Any) -> str:
    """``value`` for a message about ``clients.yaml``: what may be a token pasted in the
    wrong place is not repeated."""
    text = str(value)
    if text.startswith(TOKEN_PREFIX) or len(text) > 32:
        return f"(a value of {len(text)} characters, not shown)"
    return repr(value)


__all__ = ["LOG_CHARS", "MESSAGE_CHARS", "TOKEN_PREFIX", "quoted", "shown"]

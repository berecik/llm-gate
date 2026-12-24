# SPDX-License-Identifier: AGPL-3.0-or-later
"""The environment of the commands that an agent runs, and of llm-gate's own git
calls in a tree that an agent can write: without the credentials of the gateway."""

from __future__ import annotations

import os

# Environment variables the agent's commands never see.
SECRET_ENV = (
    "LLM_GATE_TOKEN",
    "BLAZEN_GATEWAY_TOKEN",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "OPENAI_API_KEY",
    "CHAT_GPT_KEY",
    "BRAVE_SEARCH_API_KEY",
    "BRAVE_API_KEY",
)
_OWN_PREFIXES = ("LLM_GATE_", "BLAZEN_")
_SECRET_WORDS = ("TOKEN", "KEY", "SECRET", "PASSWORD")


def is_secret_var(name: str) -> bool:
    """A variable a command run by an agent must not see: the listed credentials
    and every credential of the gateway itself (``LLM_GATE_TOKEN_PREVIOUS``,
    ``LLM_GATE_TOKEN_SHAREABLE``, … — whatever is added later)."""
    if name in SECRET_ENV:
        return True
    return name.startswith(_OWN_PREFIXES) and any(w in name for w in _SECRET_WORDS)


def child_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not is_secret_var(k)}
    env.pop("CDPATH", None)  # `cd x` means the folder x here, as the rules read it
    env.update({"PAGER": "cat", "GIT_PAGER": "cat", "GIT_TERMINAL_PROMPT": "0"})
    # No one can type into an editor: git takes the message it has, or says it is empty.
    env.update({"GIT_EDITOR": "true", "GIT_SEQUENCE_EDITOR": "true"})
    return env


__all__ = ["SECRET_ENV", "child_env", "is_secret_var"]

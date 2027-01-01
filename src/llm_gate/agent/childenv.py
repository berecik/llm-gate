# SPDX-License-Identifier: AGPL-3.0-or-later
"""The environment of the commands that an agent runs, and of llm-gate's own git
calls in a tree that an agent can write: without the credentials of the gateway."""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping
from pathlib import Path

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
_PR_SET_DUMPABLE = 4  # linux/prctl.h
_OWN_PREFIXES = ("LLM_GATE_", "BLAZEN_")
_SECRET_WORDS = ("TOKEN", "KEY", "SECRET", "PASSWORD")


def is_secret_var(name: str) -> bool:
    """A variable a command run by an agent must not see: the listed credentials
    and every credential of the gateway itself (``LLM_GATE_TOKEN_PREVIOUS``,
    ``LLM_GATE_TOKEN_SHAREABLE``, … — whatever is added later)."""
    if name in SECRET_ENV:
        return True
    return name.startswith(_OWN_PREFIXES) and any(w in name for w in _SECRET_WORDS)


def shield_process() -> bool:
    """Keep this process's memory and first environment, with the keys in it, from other
    programs of the same user: a test that an agent runs could read them from ``/proc``
    (taking a key out of ``os.environ`` leaves it there). For the start of a command, on
    Linux: what it starts is not affected, and it leaves no core dump. False = not done."""
    if sys.platform != "linux":
        return False
    import ctypes

    try:
        return bool(ctypes.CDLL(None).prctl(_PR_SET_DUMPABLE, 0, 0, 0, 0) == 0)
    except (OSError, AttributeError):  # a C library without it
        return False


def with_git_settings(env: Mapping[str, str], settings: Mapping[str, str]) -> dict[str, str]:
    """``env`` with more settings for git, which count more than those of any file. As
    variables, not as ``-c``: there a name with a ``=`` would be read as another one."""
    try:
        n = int(env.get("GIT_CONFIG_COUNT", "0"))
    except ValueError:
        n = 0
    out = dict(env)
    for i, (key, value) in enumerate(settings.items(), n):
        out[f"GIT_CONFIG_KEY_{i}"], out[f"GIT_CONFIG_VALUE_{i}"] = key, value
    out["GIT_CONFIG_COUNT"] = str(n + len(settings))
    return out


#: Working trees of a run -> a file with ignore rules that git gets there, for the folders
#: that llm-gate linked into them (:meth:`.workspace.Worktree.create`).
_IGNORES: dict[str, str] = {}


def ignore_in(root: Path, rules: Path | None) -> None:
    """From now on git gets the file ``rules`` as ``core.excludesFile`` in ``root``;
    ``None`` = no more."""
    if rules is None:
        _IGNORES.pop(os.path.realpath(root), None)
    else:
        _IGNORES[os.path.realpath(root)] = str(rules)


#: Where ``.venv`` is a link to the project's own: ``uv run`` then starts with what is installed.
#: Else it installs first what the manifest names, for every run that has the same link, or fails
#: because it cannot write there. ``uv sync`` does not hear it.
NO_SYNC = {"UV_NO_SYNC": "1"}


def child_env(root: Path | None = None, *, linked: bool = False) -> dict[str, str]:
    """``root``: the project or worktree in which the command starts. ``linked``: installed
    packages are only links there."""
    env = {k: v for k, v in os.environ.items() if not is_secret_var(k)}
    env.update(NO_SYNC if linked else {})
    env.pop("CDPATH", None)  # `cd x` means the folder x here, as the rules read it
    env.update({"PAGER": "cat", "GIT_PAGER": "cat", "GIT_TERMINAL_PROMPT": "0"})
    # No one can type into an editor: git takes the message it has, or says it is empty.
    env.update({"GIT_EDITOR": "true", "GIT_SEQUENCE_EDITOR": "true"})
    # A plain folder with HEAD, objects/ and refs/ in it is a repository to git, with a
    # configuration that names programs. git takes one only where it is told to.
    settings = {"safe.bareRepository": "explicit"}
    if root is not None and (rules := _IGNORES.get(os.path.realpath(root))):
        settings["core.excludesFile"] = rules
    return with_git_settings(env, settings)


__all__ = [
    "NO_SYNC",
    "SECRET_ENV",
    "child_env",
    "ignore_in",
    "is_secret_var",
    "shield_process",
    "with_git_settings",
]

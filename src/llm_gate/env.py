# SPDX-License-Identifier: AGPL-3.0-or-later
"""Environment variables, with the legacy names still honoured.

Every setting is read as ``LLM_GATE_<NAME>`` first. When that is unset, the
older ``BLAZEN_<NAME>`` spelling (the variable names this code used before it
became a project of its own) is read instead, so an existing install keeps
working while it switches over. Where the old name differed by more than the
prefix, the caller passes it as ``legacy``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

PREFIX = "LLM_GATE_"
LEGACY_PREFIX = "BLAZEN_"


def get(
    name: str,
    default: str | None = None,
    *,
    legacy: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> str | None:
    """``LLM_GATE_<name>``, else the legacy variable, else ``default``."""
    env = os.environ if environ is None else environ
    value = env.get(PREFIX + name)
    if value is None:
        value = env.get(legacy or (LEGACY_PREFIX + name))
    return default if value is None else value


def get_str(
    name: str,
    default: str = "",
    *,
    legacy: str | None = None,
    environ: Mapping[str, str] | None = None,
) -> str:
    """Like :func:`get`, never ``None``."""
    value = get(name, None, legacy=legacy, environ=environ)
    return default if value is None else value


def is_set(name: str, *, legacy: str | None = None) -> bool:
    return bool(get(name, None, legacy=legacy))


__all__ = ["LEGACY_PREFIX", "PREFIX", "get", "get_str", "is_set"]

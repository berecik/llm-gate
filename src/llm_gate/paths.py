# SPDX-License-Identifier: AGPL-3.0-or-later
"""Where llm-gate keeps its state and its runtime files.

* **State** (knowledge store, spend ledger, notices and questions):
  ``LLM_GATE_STATE_DIR``; else the parent of the legacy ``BLAZEN_DATA_DIR``
  (an older install kept its state beside that directory); else
  ``$XDG_DATA_HOME/llm-gate`` (``~/.local/share/llm-gate``).
* **Runtime** (the spoken-notice spool, the current-language marker):
  ``LLM_GATE_RUNTIME_DIR`` (or the legacy ``BLAZEN_RUNTIME_DIR``); else
  ``$XDG_RUNTIME_DIR/llm-gate``; else ``/tmp/llm-gate-<uid>``.
* **Models** (GGUF files of the in-process backend): ``LLM_GATE_MODELS_DIR``
  (or ``BLAZEN_MODELS_DIR``); else ``<state>/models``.

A program that embeds llm-gate can give its own answer for each of these (and
for the mesh registry file) with :func:`set_host_dirs`. The ``LLM_GATE_*``
variable still wins; the host's answer comes next, before the legacy variable
and the built-in default. A host function that returns ``None`` has no opinion.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path

from llm_gate import env

HostDir = Callable[[], Path | None]
_HOST_KEYS = ("state", "runtime", "models", "mesh")
_host: dict[str, HostDir] = {}


def set_host_dirs(
    *,
    state: HostDir | None = None,
    runtime: HostDir | None = None,
    models: HostDir | None = None,
    mesh: HostDir | None = None,
) -> None:
    """Install the embedding program's directory functions (replacing any set
    before; a call without arguments removes them). ``mesh`` returns the mesh
    registry *file*."""
    _host.clear()
    for key, fn in zip(_HOST_KEYS, (state, runtime, models, mesh), strict=True):
        if fn is not None:
            _host[key] = fn


def host_path(key: str) -> Path | None:
    """The embedding program's answer for ``key`` (``state`` / ``runtime`` /
    ``models`` / ``mesh``), or ``None``."""
    fn = _host.get(key)
    return fn() if fn is not None else None


def state_root() -> Path:
    """The directory that holds ``rag/``, ``cloud-spend.jsonl`` and ``proxy/``."""
    if d := os.environ.get("LLM_GATE_STATE_DIR"):
        return Path(d).expanduser()
    if (host := host_path("state")) is not None:
        return host
    if legacy := os.environ.get("BLAZEN_DATA_DIR"):
        return Path(legacy).expanduser().parent
    xdg = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(xdg) / "llm-gate"


def runtime_dir() -> Path:
    """The runtime directory (spool and language marker)."""
    if (own := os.environ.get(env.PREFIX + "RUNTIME_DIR")) is not None:
        return Path(own)
    if (host := host_path("runtime")) is not None:
        return host
    if (override := env.get("RUNTIME_DIR")) is not None:
        return Path(override)
    if (xdg := os.environ.get("XDG_RUNTIME_DIR")) is not None:
        return Path(xdg) / "llm-gate"
    return Path(f"/tmp/llm-gate-{os.getuid()}")


def models_dir() -> Path:
    """Model files for the in-process llama.cpp backend (``LLM_GATE_MODELS_DIR``)."""
    if own := os.environ.get(env.PREFIX + "MODELS_DIR"):
        return Path(own).expanduser()
    if (host := host_path("models")) is not None:
        return host
    if d := env.get("MODELS_DIR"):
        return Path(d).expanduser()
    return state_root() / "models"


__all__ = ["HostDir", "host_path", "models_dir", "runtime_dir", "set_host_dirs", "state_root"]

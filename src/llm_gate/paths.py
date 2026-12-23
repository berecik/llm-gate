# SPDX-License-Identifier: AGPL-3.0-or-later
"""Where llm-gate keeps its state and its runtime files.

* **State** (knowledge store, spend ledger, notices and questions):
  ``LLM_GATE_STATE_DIR``; else the parent of the legacy ``BLAZEN_DATA_DIR``
  (an older install kept its state beside that directory); else
  ``$XDG_DATA_HOME/llm-gate`` (``~/.local/share/llm-gate``).
* **Runtime** (the spoken-notice spool, the current-language marker):
  ``LLM_GATE_RUNTIME_DIR`` (or the legacy ``BLAZEN_RUNTIME_DIR``); else
  ``$XDG_RUNTIME_DIR/llm-gate``; else ``/tmp/llm-gate-<uid>``.
"""

from __future__ import annotations

import os
from pathlib import Path

from llm_gate import env


def state_root() -> Path:
    """The directory that holds ``rag/``, ``cloud-spend.jsonl`` and ``proxy/``."""
    if d := os.environ.get("LLM_GATE_STATE_DIR"):
        return Path(d).expanduser()
    if legacy := os.environ.get("BLAZEN_DATA_DIR"):
        return Path(legacy).expanduser().parent
    xdg = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(xdg) / "llm-gate"


def runtime_dir() -> Path:
    """The runtime directory (spool and language marker)."""
    if (override := env.get("RUNTIME_DIR")) is not None:
        return Path(override)
    if (xdg := os.environ.get("XDG_RUNTIME_DIR")) is not None:
        return Path(xdg) / "llm-gate"
    return Path(f"/tmp/llm-gate-{os.getuid()}")


def models_dir() -> Path:
    """Model files for the in-process llama.cpp backend (``LLM_GATE_MODELS_DIR``)."""
    if d := env.get("MODELS_DIR"):
        return Path(d).expanduser()
    return state_root() / "models"


__all__ = ["models_dir", "runtime_dir", "state_root"]

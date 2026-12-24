# SPDX-License-Identifier: AGPL-3.0-or-later
"""Where the harness keeps its files and what it may run (``agent.yaml eval``).

* **Data** (the held-out lock, task sets, run results, reports):
  ``LLM_GATE_EVAL_DIR`` (legacy ``BLAZEN_EVAL_DIR``), else
  ``<state>/eval`` (:func:`llm_gate.paths.state_root`, which follows the
  legacy ``BLAZEN_DATA_DIR`` too).
* **Scratch** (repo mirrors, task copies): ``LLM_GATE_EVAL_WORK`` (legacy
  ``BLAZEN_EVAL_WORK``), else ``<eval dir>/work``.
* **The manifest**: ``eval.manifest``, else ``<state>/corpus/manifest.jsonl``.
* **The repositories**: ``eval.repos``, else ``<eval dir>/repos.json``.
* **Models a run may measure**: ``LLM_GATE_EVAL_MODELS`` (comma-separated),
  else ``eval.models``. **Pause on GameMode**: ``LLM_GATE_EVAL_PAUSE_ON_GAMEMODE``,
  else ``eval.pause_on_gamemode`` (model-name prefixes).
* **The gate**: ``--gateway``, else ``LLM_GATE_URL``, else the first of
  ``agent.yaml gate_urls``, else ``http://127.0.0.1:<gateway.port>``; its token
  as for ``llm-gate code`` (``LLM_GATE_TOKEN`` or ``token_file``).
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from llm_gate import env
from llm_gate.limits import amount
from llm_gate.paths import state_root

DEFAULT_SMOKE = {"commit": 6, "function": 8, "question": 8}
DEFAULT_VERIFY_RUNS = 2


def eval_config() -> dict[str, Any]:
    """The ``eval`` section of ``agent.yaml`` (package defaults underneath)."""
    from llm_gate.agent.settings import agent_config

    section = agent_config().get("eval") or {}
    return dict(section) if isinstance(section, Mapping) else {}


def _names(raw: Any) -> list[str]:
    if isinstance(raw, str):
        raw = raw.split(",")
    if not isinstance(raw, (list, tuple)):
        return []
    return [str(x).strip() for x in raw if str(x).strip()]


def eval_dir() -> Path:
    if d := env.get("EVAL_DIR"):
        return Path(d).expanduser()
    return state_root() / "eval"


def work_dir() -> Path:
    if d := env.get("EVAL_WORK"):
        return Path(d).expanduser()
    return eval_dir() / "work"


def default_manifest(cfg: Mapping[str, Any] | None = None) -> Path:
    cfg = eval_config() if cfg is None else cfg
    if m := str(cfg.get("manifest") or "").strip():
        return Path(m).expanduser()
    return state_root() / "corpus" / "manifest.jsonl"


def repos_file(cfg: Mapping[str, Any] | None = None) -> Path:
    """``repos.json``: where each repository and its test environment are now."""
    cfg = eval_config() if cfg is None else cfg
    if r := str(cfg.get("repos") or "").strip():
        return Path(r).expanduser()
    return eval_dir() / "repos.json"


def verify_runs(cfg: Mapping[str, Any] | None = None) -> int:
    """How often the solved state of a task is tested before it is accepted."""
    cfg = eval_config() if cfg is None else cfg
    return max(1, int(cfg.get("verify_runs") or DEFAULT_VERIFY_RUNS))


def allowed_models(cfg: Mapping[str, Any] | None = None) -> frozenset[str]:
    if (raw := env.get("EVAL_MODELS")) is not None:
        return frozenset(_names(raw))
    cfg = eval_config() if cfg is None else cfg
    return frozenset(_names(cfg.get("models")))


def cloud_models(cfg: Mapping[str, Any] | None = None) -> tuple[frozenset[str], float]:
    """``eval.cloud``: the gate routes of the cloud arm and the cap per run (USD)."""
    cfg = eval_config() if cfg is None else cfg
    raw = cfg.get("cloud")
    c = raw if isinstance(raw, Mapping) else {}
    return frozenset(_names(c.get("models"))), amount(
        c.get("max_usd_per_run") or 0.0, "eval.cloud.max_usd_per_run"
    )


def pause_on_gamemode(cfg: Mapping[str, Any] | None = None) -> tuple[str, ...]:
    if (raw := env.get("EVAL_PAUSE_ON_GAMEMODE")) is not None:
        return tuple(_names(raw))
    cfg = eval_config() if cfg is None else cfg
    return tuple(_names(cfg.get("pause_on_gamemode")))


def smoke_per_kind(cfg: Mapping[str, Any] | None = None) -> dict[str, int]:
    cfg = eval_config() if cfg is None else cfg
    raw = cfg.get("smoke")
    if not isinstance(raw, Mapping):
        return dict(DEFAULT_SMOKE)
    return {str(k): int(v) for k, v in raw.items()}


def generate_config(cfg: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """``eval.generate``: the generation benchmark's cases and time limits."""
    cfg = eval_config() if cfg is None else cfg
    raw = cfg.get("generate")
    c = raw if isinstance(raw, Mapping) else {}
    return {
        "cases_dir": str(c.get("cases_dir") or ""),
        **{
            k: float(c.get(k) or v)
            for k, v in (
                ("start_timeout_s", 120),
                ("check_timeout_s", 20),
                ("own_timeout_s", 900),
            )
        },
    }


def rag_scratch(cfg: Mapping[str, Any] | None = None) -> tuple[str, ...]:
    cfg = eval_config() if cfg is None else cfg
    raw = cfg.get("rag_exclude_paths")
    if raw is None:
        from llm_gate.eval.agent import RAG_SCRATCH_SEGMENTS

        return RAG_SCRATCH_SEGMENTS
    return tuple(_names(raw))


def gate_url(explicit: str | None = None) -> str:
    """The gate's OpenAI base URL (ending in ``/v1``); never probed."""
    from llm_gate.agent import settings as agent_settings

    gate = agent_settings.GateSettings.from_config(agent_settings.agent_config())
    urls, _ = agent_settings.candidate_urls(explicit or None, os.environ, gate)
    return urls[0] + "/v1"


def gate_wait_s() -> float:
    """``agent.yaml gate_wait_s``: how long a gate that is away is waited for."""
    from llm_gate.agent import settings as agent_settings

    return agent_settings.GateSettings.from_config(agent_settings.agent_config()).gate_wait_s


def gate_token() -> str:
    """The gate token (``LLM_GATE_TOKEN``, legacy ``BLAZEN_GATEWAY_TOKEN``, or
    ``agent.yaml token_file``); ``GateConfigError`` when there is none."""
    from llm_gate.agent import settings as agent_settings

    gate = agent_settings.GateSettings.from_config(agent_settings.agent_config())
    return agent_settings.find_token(os.environ, gate)


__all__ = [
    "DEFAULT_SMOKE",
    "DEFAULT_VERIFY_RUNS",
    "allowed_models",
    "cloud_models",
    "default_manifest",
    "eval_config",
    "eval_dir",
    "gate_token",
    "gate_url",
    "gate_wait_s",
    "generate_config",
    "pause_on_gamemode",
    "rag_scratch",
    "repos_file",
    "smoke_per_kind",
    "verify_runs",
    "work_dir",
]

# SPDX-License-Identifier: AGPL-3.0-or-later
"""The agent's settings: ``agent.yaml`` (layered like every llm-gate config,
with the package defaults always underneath) plus the environment."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from llm_gate import env
from llm_gate.config import PACKAGE_DEFAULTS, load

DEFAULT_PORT = 18100


def _merge(dst: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _merge(dst[k], v)
        else:
            dst[k] = v
    return dst


def agent_config() -> dict[str, Any]:
    """``agent.yaml``: the shipped defaults with whatever the config stack
    (or a host program's loader) says on top."""
    base = yaml.safe_load((PACKAGE_DEFAULTS / "agent.yaml").read_text(encoding="utf-8")) or {}
    try:
        site = load("agent").data
    except Exception:  # noqa: BLE001 — a host loader without an agent config
        site = {}
    return _merge(base, dict(site or {}))


def gate_url(cfg: dict[str, Any]) -> str:
    """``LLM_GATE_URL``, else ``agent.gate_url``, else the local gateway port."""
    if url := env.get_str("URL").strip():
        return url.rstrip("/")
    if url := str(cfg.get("gate_url") or "").strip():
        return url.rstrip("/")
    try:
        port = int(load("llm").get("gateway.port", DEFAULT_PORT) or DEFAULT_PORT)
    except (OSError, ValueError, yaml.YAMLError):
        port = DEFAULT_PORT
    return f"http://127.0.0.1:{port}"


def gate_token() -> str:
    """``LLM_GATE_TOKEN`` (legacy ``BLAZEN_GATEWAY_TOKEN``)."""
    return env.get_str("TOKEN", legacy="BLAZEN_GATEWAY_TOKEN").strip()


def user_permissions_file() -> Path:
    """``LLM_GATE_PERMISSIONS``, else ``$XDG_CONFIG_HOME/llm-gate/permissions.yaml``."""
    if p := env.get_str("PERMISSIONS").strip():
        return Path(p).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(xdg) / "llm-gate" / "permissions.yaml"


@dataclass(slots=True)
class Limits:
    max_steps: int = 60
    max_wall_s: float = 1800.0
    context_tokens: int = 32768
    compact_at: float = 0.75
    keep_tool_results: int = 6
    max_output_tokens: int = 8192
    stream_retries: int = 1


@dataclass(slots=True)
class Settings:
    url: str
    token: str
    model: str
    fallback_models: list[str]
    temperature: float | None
    limits: Limits
    connect_s: float
    first_byte_s: float
    idle_s: float
    instruction_files: list[str]
    instructions_max_chars: int
    tools: dict[str, dict[str, Any]]
    knowledge: dict[str, Any]
    worktree_link: list[str]
    permissions: dict[str, Any]
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_config(cls, cfg: dict[str, Any] | None = None) -> Settings:
        c = agent_config() if cfg is None else cfg
        lim = c.get("limits") or {}
        to = c.get("timeouts") or {}
        ins = c.get("instructions") or {}
        temp = c.get("temperature")
        defaults = Limits()
        return cls(
            url=gate_url(c),
            token=gate_token(),
            model=str(c.get("model") or "gate-code-fast"),
            fallback_models=[str(m) for m in (c.get("fallback_models") or [])],
            temperature=None if temp is None else float(temp),
            limits=Limits(
                max_steps=int(lim.get("max_steps", defaults.max_steps)),
                max_wall_s=float(lim.get("max_wall_s", defaults.max_wall_s)),
                context_tokens=int(lim.get("context_tokens", defaults.context_tokens)),
                compact_at=float(lim.get("compact_at", defaults.compact_at)),
                keep_tool_results=int(lim.get("keep_tool_results", defaults.keep_tool_results)),
                max_output_tokens=int(lim.get("max_output_tokens", defaults.max_output_tokens)),
                stream_retries=int(lim.get("stream_retries", defaults.stream_retries)),
            ),
            connect_s=float(to.get("connect_s", 5)),
            first_byte_s=float(to.get("first_byte_s", 600)),
            idle_s=float(to.get("idle_s", 300)),
            instruction_files=[str(f) for f in (ins.get("files") or [])],
            instructions_max_chars=int(ins.get("max_chars", 12000)),
            tools={str(k): dict(v or {}) for k, v in (c.get("tools") or {}).items()},
            knowledge=dict(c.get("knowledge") or {}),
            worktree_link=[str(x) for x in ((c.get("worktree") or {}).get("link") or [])],
            permissions=dict(c.get("permissions") or {}),
            raw=c,
        )

    def models(self) -> list[str]:
        """The model, then its fallbacks, without repeats."""
        out: list[str] = []
        for m in [self.model, *self.fallback_models]:
            if m and m not in out:
                out.append(m)
        return out

    def tool(self, name: str, key: str, default: Any) -> Any:
        return (self.tools.get(name) or {}).get(key, default)


__all__ = [
    "Limits",
    "Settings",
    "agent_config",
    "gate_token",
    "gate_url",
    "user_permissions_file",
]

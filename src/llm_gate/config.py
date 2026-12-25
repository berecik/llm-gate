# SPDX-License-Identifier: AGPL-3.0-or-later
"""Layered YAML configuration.

A config is named (``llm``, ``rag``, ``notify``, ``clients``, ``phrases``) and resolved from
a list of roots, later roots winning key by key (a deep merge):

1. the defaults shipped inside the package (``llm_gate/defaults/<name>.yaml``);
2. ``/etc/llm-gate/<name>.yaml`` (a system-wide site config);
3. ``$XDG_CONFIG_HOME/llm-gate/<name>.yaml`` (``~/.config/llm-gate``).

``LLM_GATE_CONFIG_ROOT`` (or the legacy ``BLAZEN_CONFIG_ROOT``) replaces that
list: one directory, or several separated by ``:`` (``defaults_dir:site_dir``,
the later one wins). It is a full replacement: the package defaults are then
read only if they are on that list. An existing install that already points
``BLAZEN_CONFIG_ROOT`` at its defaults and its site directory keeps working
unchanged.

A program that embeds llm-gate and has a configuration stack of its own can
hand :func:`set_loader` its loader; every :func:`load` in this process then
resolves through it (its files must then carry every key llm-gate reads).
"""

from __future__ import annotations

import os
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from llm_gate import env

PACKAGE_DEFAULTS = Path(__file__).resolve().parent / "defaults"


def default_roots() -> tuple[Path, ...]:
    xdg = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return (PACKAGE_DEFAULTS, Path("/etc/llm-gate"), Path(xdg) / "llm-gate")


@dataclass(slots=True)
class Config:
    """Resolved configuration for one logical name (e.g. ``"llm"``).

    The raw merged tree is in :attr:`data`; :meth:`get` walks dotted paths.
    """

    name: str
    data: dict[str, Any]
    sources: list[Path] = field(default_factory=list)

    def get(self, path: str, default: Any = None) -> Any:
        """Walk a dotted path (``"gateway.port"``) and return the leaf."""
        node: Any = self.data
        for part in path.split("."):
            if not isinstance(node, Mapping) or part not in node:
                return default
            node = node[part]
        return node

    def require(self, path: str) -> Any:
        """Like :meth:`get`, but raise ``KeyError`` if the key is missing."""
        sentinel = object()
        value = self.get(path, sentinel)
        if value is sentinel:
            raise KeyError(f"{self.name}: missing required key {path!r}")
        return value


class ConfigLoader:
    """Resolves the layered YAML stack (see the module docstring)."""

    def __init__(
        self,
        roots: Iterable[Path] | None = None,
        env_overrides: Mapping[str, str] | None = None,
    ) -> None:
        if (override_root := env.get("CONFIG_ROOT")) is not None:
            self._roots = tuple(Path(p).expanduser() for p in override_root.split(os.pathsep) if p)
        else:
            self._roots = tuple(roots) if roots is not None else default_roots()
        self._env_overrides = dict(env_overrides or os.environ)

    @property
    def roots(self) -> tuple[Path, ...]:
        return self._roots

    def load(self, name: str) -> Config:
        """Load and merge the config named *name* (without the .yaml suffix)."""
        sources: list[Path] = []
        merged: dict[str, Any] = {}
        for root in self._roots:
            path = root / f"{name}.yaml"
            if path.is_file():
                _deep_merge_into(merged, _load_yaml(path))
                sources.append(path)
        _apply_env_overrides(merged, name, self._env_overrides)
        return Config(name=name, data=merged, sources=sources)


# A host program's own loader (see set_loader), or None.
_host_loader: Callable[[str], Any] | None = None


def set_loader(loader: Callable[[str], Any] | None) -> None:
    """Resolve every config of this process through ``loader`` (``None`` goes
    back to :class:`ConfigLoader`).

    ``loader(name)`` returns an object with a ``data`` mapping (the merged
    tree) and optionally ``sources`` — e.g. the host program's own ``Config``.
    For a program that embeds llm-gate and keeps one configuration stack for
    both (its files then hold llm-gate's keys too)."""
    global _host_loader
    _host_loader = loader


def load(name: str) -> Config:
    """The config named ``name``: through the host loader when one is set
    (:func:`set_loader`), else through :class:`ConfigLoader`."""
    if _host_loader is not None:
        got = _host_loader(name)
        data = getattr(got, "data", got)
        return Config(
            name=name,
            data=dict(data) if isinstance(data, Mapping) else {},
            sources=[Path(p) for p in getattr(got, "sources", None) or []],
        )
    return ConfigLoader().load(name)


def files_of(name: str) -> list[Path] | None:
    """Every place where :func:`load` looks for ``name``, there or not; ``None`` when a
    host loader decides that."""
    if _host_loader is not None:
        return None
    return [root / f"{name}.yaml" for root in ConfigLoader().roots]


# ----- helpers ------------------------------------------------------------


def _load_yaml(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    parsed = yaml.safe_load(text) or {}
    if not isinstance(parsed, dict):
        raise ValueError(  # noqa: TRY004 — a config error, kept as ValueError
            f"{path}: top-level YAML must be a mapping, got {type(parsed).__name__}"
        )
    return parsed


def _deep_merge_into(dst: dict[str, Any], src: Mapping[str, Any]) -> None:
    for k, v in src.items():
        if isinstance(v, Mapping) and isinstance(dst.get(k), Mapping):
            _deep_merge_into(dst[k], v)
        else:
            dst[k] = v


# Config name → {environment variable suffix: dotted key}. Read as
# LLM_GATE_<suffix>, else BLAZEN_<suffix>.
_ENV_MAP: dict[str, dict[str, str]] = {
    "llm": {"LLM_MODEL": "active_model"},
}


def _apply_env_overrides(data: dict[str, Any], name: str, environ: Mapping[str, str]) -> None:
    for suffix, dotted in _ENV_MAP.get(name, {}).items():
        if (raw := env.get(suffix, environ=environ)) is None:
            continue
        value: Any = [s.strip() for s in raw.split(",")] if "," in raw else raw
        _set_dotted(data, dotted, value)


def _set_dotted(data: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    node = data
    for part in parts[:-1]:
        next_node = node.get(part)
        if not isinstance(next_node, dict):
            next_node = {}
            node[part] = next_node
        node = next_node
    node[parts[-1]] = value


__all__ = [
    "PACKAGE_DEFAULTS",
    "Config",
    "ConfigLoader",
    "default_roots",
    "files_of",
    "load",
    "set_loader",
]

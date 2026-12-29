# SPDX-License-Identifier: AGPL-3.0-or-later
"""The mesh registry (``mesh.yaml``): your machines and what each one serves.

A :class:`Resource` is one advertised capability (an LLM or embedding endpoint)
on a node, carrying that node's name and host so a caller can reach it.
:class:`Mesh` is the whole registry with lookup helpers. Pure data, no network;
probing reachability is the caller's job. See ``defaults/mesh.example.yaml``.

Location: ``LLM_GATE_MESH`` (or the legacy ``BLAZEN_MESH``; a program that
embeds llm-gate may name its own file, see :func:`llm_gate.paths.set_host_dirs`), else
``/etc/llm-gate/mesh.yaml``, else ``$XDG_CONFIG_HOME/llm-gate/mesh.yaml``.
"""

from __future__ import annotations

import ipaddress
import os
import socket
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import yaml

from llm_gate import env
from llm_gate.paths import host_path

#: ``kind`` of an ``llm`` resource that is another llm-gate (docs/CLIENTS.md §5)
GATE = "gate"
#: On every request that one gateway sends to another. It only ever closes doors: the
#: other gateway serves such a request itself or refuses it, and never sends it on.
HOP_HEADER = "X-LLM-Gate-Hop"
#: On the refusals of a gateway: the word for the reason, as in its ledger.
REFUSED_HEADER = "X-LLM-Gate-Refused"
#: The refusals that are about our token at a gateway (wrong, not allowed, used up). Only
#: these keep it from being asked again for a while. Any other error may be the doing of one
#: request, and must not decide where the next caller's goes.
SHUT_STATUS = frozenset({401, 403, 429})
SHUT_S = 30.0  # how long, when it does not say
SHUT_MAX_S = 300.0  # the most it can ask for with Retry-After

SYSTEM_PATH = Path("/etc/llm-gate/mesh.yaml")


def user_path() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(xdg) / "llm-gate" / "mesh.yaml"


def deployed_path() -> Path | None:
    """The registry file in use, or None when there is none: ``LLM_GATE_MESH``,
    the embedding program's answer (:func:`llm_gate.paths.set_host_dirs`),
    ``BLAZEN_MESH``, then the system and user files."""
    if own := os.environ.get(env.PREFIX + "MESH"):
        return Path(own).expanduser()
    if (host := host_path("mesh")) is not None:
        return host
    if p := env.get("MESH"):
        return Path(p).expanduser()
    for p2 in (SYSTEM_PATH, user_path()):
        if p2.is_file():
            return p2
    return None


def shut_for(retry_after: str | None, default: float = SHUT_S) -> float:
    """Seconds to leave a gateway alone that refused, by its ``Retry-After``."""
    text = (retry_after or "").strip()
    if not (text.isascii() and text.isdigit()):  # a date, or nothing that can be read
        return default
    return min(SHUT_MAX_S, max(1.0, float(text[:9])))


def own_address(host: str) -> bool:
    """Whether ``host`` (a name or an address) is this machine. Sends nothing to it:
    only an address of one's own can be bound."""
    try:
        found = {str(i[4][0]) for i in socket.getaddrinfo(host, None)}
    except (OSError, UnicodeError):
        return False
    for addr in found:
        ip = ipaddress.ip_address(addr.split("%")[0])
        if ip.is_loopback or ip.is_unspecified:
            return True
        family = socket.AF_INET6 if ip.version == 6 else socket.AF_INET
        try:
            with socket.socket(family, socket.SOCK_DGRAM) as s:
                s.bind((addr, 0))
                return True
        except OSError:
            continue
    return False


@dataclass
class Resource:
    node: str  # which node advertises it
    host: str  # that node's address
    kind: str  # "openai" / "ollama" / ...
    name: str  # resource id, e.g. "ollama-11b"
    category: str  # "llm" | "embed" | ...
    url: str | None = None  # network endpoint (None for local-only)
    local: bool = False
    attrs: dict[str, Any] = field(default_factory=dict)  # model/language/speaker/...

    @property
    def reachable_url(self) -> str | None:
        return self.url

    @property
    def is_gate(self) -> bool:
        """Another llm-gate, not a model server."""
        return self.kind == GATE

    @property
    def private(self) -> bool:
        """A gateway on a machine of the owner's, which may see private material. Only a
        plain ``true`` counts."""
        return self.attrs.get("private") is True

    @property
    def urls(self) -> tuple[str, ...]:
        """Its addresses in the order they are tried."""
        more = self.attrs.get("fallback_urls") or ()
        return tuple(str(u).rstrip("/") for u in (self.url, *more) if u)

    def token(self, environ: Mapping[str, str]) -> str:
        """The bearer token that is sent there: the variable named by ``token_env``."""
        name = str(self.attrs.get("token_env") or "")
        return environ.get(name, "") if name else ""


class Mesh:
    def __init__(self, data: dict[str, Any], *, self_node: str | None = None) -> None:
        self._nodes: dict[str, Any] = data.get("nodes", {}) or {}
        self.self_node = env.get("NODE") or self_node or data.get("self")

    @classmethod
    def load(cls, path: str | None = None) -> Mesh:
        p = Path(path) if path else deployed_path()
        if p is None:
            return cls({})
        try:
            data = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
        except (OSError, yaml.YAMLError):
            data = {}
        return cls(data)

    @property
    def nodes(self) -> list[str]:
        return list(self._nodes)

    def host(self, node: str) -> str | None:
        n = self._nodes.get(node)
        return n.get("host") if n else None

    def is_here(self, node: str, urls: Iterable[str], *, local: bool = False) -> bool:
        """Whether a resource runs on this machine: its node is ours (``self:`` or
        ``LLM_GATE_NODE``); when we do not know our own name, it is marked
        ``local`` or one of its URLs is an address of this machine."""
        if self.self_node:
            return node == self.self_node
        hosts = (urlsplit(str(u)).hostname for u in urls)
        return local or any(own_address(h) for h in hosts if h)

    def _iter(self, category: str) -> Iterator[Resource]:
        for node, ndata in self._nodes.items():
            host = ndata.get("host", "")
            for name, attrs in (ndata.get("resources", {}).get(category, {}) or {}).items():
                attrs = attrs or {}
                yield Resource(
                    node=node,
                    host=host,
                    name=name,
                    category=category,
                    kind=attrs.get("kind", name),
                    url=attrs.get("url"),
                    local=bool(attrs.get("local", False)),
                    attrs=attrs,
                )

    def resources(self, category: str) -> list[Resource]:
        """Every resource of a category (``llm`` / ``embed``) across nodes."""
        return list(self._iter(category))

    def token_names(self) -> set[str]:
        """The variables that hold a token by a ``token_env``, in every category."""
        found = set()
        for ndata in self._nodes.values():
            for category in (ndata.get("resources") or {}) if ndata else ():
                rows = ndata["resources"][category] or {}
                found |= {str((r or {}).get("token_env") or "") for r in rows.values()}
        return found - {""}

    def resource(self, category: str, name: str) -> Resource | None:
        """A specific resource by category + name (e.g. ``llm``/``ollama-11b``)."""
        return next((r for r in self._iter(category) if r.name == name), None)


__all__ = [
    "GATE",
    "HOP_HEADER",
    "REFUSED_HEADER",
    "SHUT_STATUS",
    "Mesh",
    "Resource",
    "own_address",
    "shut_for",
]

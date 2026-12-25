# SPDX-License-Identifier: AGPL-3.0-or-later
"""Task-based LLM routing.

Every request names a task (``command``, ``recommend``, ``open_qa``, ``code``);
each task has an ordered chain of backends in ``llm.yaml routing.tasks``, from
the cheapest capable one to the most expensive, and the router yields the
*available* ones in that order so the caller tries each and falls to the next.
Built-in backend names:

* ``bielik-1.5b`` / ``bielik-4.5b`` — in-process llama.cpp models
  (:class:`~llm_gate.llm.localllm.LocalLlm`, the ``local`` extra); the GGUF
  file comes from ``llm.yaml models``.
* ``ollama-11b`` — an Ollama server on your network (URL from the mesh
  registry, else ``LLM_GATE_OLLAMA_URL``).
* ``gpt-5.5``   — OpenAI, only when a key is present.
* ``claude``    — Anthropic Claude, only when a key is present; any entry with
  ``kind: claude`` in ``routing.backends`` is another Claude configuration
  (its own ``max_tokens`` / ``effort`` / budget ``purpose``).
* any **mesh OpenAI peer** — a name that isn't one of the above but is
  advertised in ``mesh.yaml`` as an ``llm`` resource with ``kind: openai``.
  Built generically from the resource's URL + model tag; unreachable peers fail
  their probe and drop out, so a peer is strict-improvement and never a
  precondition.
* **another llm-gate**: such a resource with ``kind: gate``. Unless it is marked
  ``private: true`` it counts as a cloud backend for whatever is private.

All backends satisfy the :class:`llm_gate.llm.localllm.Llm` protocol
(``available`` / ``chat`` / ``chat_stream``).

RAM: on a small machine only one large local model fits, so
``single_local_model`` evicts the other local model before a different one is
used. Network reachability probes are cached for a short TTL so routing costs
nothing per turn when a box is up.
"""

from __future__ import annotations

import logging
import os
import time
from collections.abc import Callable, Iterator, Sequence
from enum import StrEnum
from typing import TYPE_CHECKING, Any

from llm_gate.config import load
from llm_gate.llm.localllm import LocalLlm
from llm_gate.mesh import GATE, deployed_path

if TYPE_CHECKING:
    from llm_gate.llm.localllm import Llm

log = logging.getLogger("llm_gate.model_router")

_LOCAL = ("bielik-1.5b", "bielik-4.5b")
# Cloud backends: availability is a key check (no probe); private knowledge-base
# passages are never sent to them.
_CLOUD = frozenset({"gpt-5.5", "claude"})

# Fallback order if llm.yaml carries no routing block.
_DEFAULT_TASKS = {
    "command": ["ollama-11b", "bielik-1.5b"],
    "recommend": ["ollama-11b", "bielik-4.5b"],
    "open_qa": ["gpt-5.5", "ollama-11b", "bielik-4.5b"],
    "code": ["gpt-5.5", "ollama-11b", "bielik-4.5b"],
}


class Task(StrEnum):
    """What kind of thinking a request needs — selects the backend order."""

    COMMAND = "command"
    RECOMMEND = "recommend"
    OPEN_QA = "open_qa"
    # Code questions from IDEs (the gateway's RAG model for IDEs).
    CODE = "code"


class _LocalSlot:
    """Wraps a local :class:`LocalLlm` so that using it first evicts the *other*
    local model (single-resident constraint on a small machine). Transparent: it
    forwards the ``Llm`` protocol and reports the wrapped model's availability."""

    def __init__(self, name: str, llm: Llm, router: ModelRouter) -> None:
        self._name = name
        self._llm = llm
        self._router = router

    @property
    def available(self) -> bool:
        return bool(self._llm.available)

    # Conversation mode: pure forwarders — ``history`` ((user,
    # assistant) turns, oldest first) passes through to the wrapped Llm, but only
    # when truthy so pre-history fakes/backends keep working unchanged.
    def chat(
        self,
        user: str,
        *,
        system: str | None = None,
        history: Sequence[tuple[str, str]] | None = None,
    ) -> str:
        self._router._activate_local(self._name)
        kwargs: dict[str, Any] = {"history": history} if history else {}
        return self._llm.chat(user, system=system, **kwargs)

    def chat_stream(
        self,
        user: str,
        *,
        system: str | None = None,
        history: Sequence[tuple[str, str]] | None = None,
    ) -> Iterator[str]:
        self._router._activate_local(self._name)
        kwargs: dict[str, Any] = {"history": history} if history else {}
        yield from self._llm.chat_stream(user, system=system, **kwargs)


class ModelRouter:
    """Resolve the ordered list of available backends for a task."""

    def __init__(
        self,
        cfg: object | None = None,
        *,
        ollama: Llm | None = None,
        openai: Llm | None = None,
        backends: dict[str, Llm] | None = None,
        local_factory: Callable[[str], Llm] | None = None,
        clock: Callable[[], float] = time.monotonic,
        mesh: Any = None,
    ) -> None:
        conf = cfg if cfg is not None else load("llm")
        routing = (conf.get("routing", {}) or {}) if hasattr(conf, "get") else {}
        self._tasks: dict[str, list[str]] = routing.get("tasks", {}) or _DEFAULT_TASKS
        self._backend_cfg: dict[str, dict[str, Any]] = routing.get("backends", {}) or {}
        # Claude spend budget: when llm.yaml has a ``budget``
        # block, the claude backend checks + records spend (cloud_budget.py).
        self._budget_cfg = conf if hasattr(conf, "get") and conf.get("budget") else None
        self._single_local = bool(routing.get("single_local_model", True))
        self._probe_ttl = float(routing.get("ollama_probe_ttl_s", 30))
        # Where a plain conversation reply comes from: the command
        # decision stays on the COMMAND chain; when set (e.g. ``open_qa``), a
        # chat-only answer is re-asked on this task's chain (cloud first).
        self.chat_task: str = str(routing.get("chat_task", "") or "")
        self._clock = clock
        # The mesh registry supplies the *where* (a network backend's URL); llm.yaml
        # keeps the *policy* (task→backend order). Lazily loaded so tests/offline
        # construction don't require it. Injected backends (below) bypass resolution.
        self._mesh = mesh
        # Injected backends win (tests); otherwise build real ones lazily.
        self._built: dict[str, Llm | None] = {}
        if ollama is not None:
            self._built["ollama-11b"] = ollama
        if openai is not None:
            self._built["gpt-5.5"] = openai
        if backends:  # inject arbitrary named backends (e.g. a fake mesh peer)
            self._built.update(backends)
        self._local_factory = local_factory or (lambda model: LocalLlm(model_name=model))
        self._active_local: str | None = None
        # Per-backend TTL cache for network reachability probes (ollama-11b + any
        # mesh OpenAI peer), keyed by name so each peer is probed independently.
        self._probe_cache: dict[str, tuple[float, bool]] = {}

    # -- backend construction (lazy, cached) -------------------------------
    def _backend_entry(self, name: str) -> dict[str, Any]:
        entry = self._backend_cfg.get(name, {}) if isinstance(self._backend_cfg, dict) else {}
        return entry if isinstance(entry, dict) else {}

    def _model_name(self, name: str) -> str:
        return str(self._backend_entry(name).get("model", ""))

    def is_cloud(self, name: str) -> bool:
        """Whether ``name`` sends the conversation off the owner's machines, so that it
        gets nothing private: :meth:`is_paid`, or another gateway that is not marked
        ``private: true``."""
        if self.is_paid(name):
            return True
        res = self._gate(name)
        return res is not None and not res.private

    def is_gate(self, name: str) -> bool:
        """Is ``name`` another gateway, whoever's?"""
        return self._gate(name) is not None

    def addresses(self, task: Task | str) -> dict[str, tuple[str, ...]]:
        """Every backend of ``task`` and where it is, without asking or building one."""
        out: dict[str, tuple[str, ...]] = {}
        for name in self._tasks.get(task.value if isinstance(task, Task) else str(task), []):
            res = None if self.is_paid(name) or name in _LOCAL else self._mesh_resource("llm", name)
            urls = tuple(getattr(res, "urls", ()))
            if not urls and (url := getattr(self._built.get(name), "url", "")):
                urls = (str(url),)
            if not urls and name == "ollama-11b":
                from llm_gate.llm.ollama import OllamaLlm

                urls = (OllamaLlm().url,)
            out[name] = urls
        return out

    def is_paid(self, name: str) -> bool:
        """A built-in cloud backend, or one marked ``cloud: true`` in llm.yaml or on its
        mesh resource (e.g. another gateway that may pass the conversation on to
        Claude/ChatGPT)."""
        if (
            name in _CLOUD
            or self._is_claude(name)
            or bool(self._backend_entry(name).get("cloud", False))
        ):
            return True
        if name in _LOCAL:
            return False
        res = self._mesh_resource("llm", name)
        return bool(res is not None and (getattr(res, "attrs", None) or {}).get("cloud", False))

    def _gate(self, name: str) -> Any:
        """The mesh resource of ``name`` when that is another gateway, else None."""
        if name in _CLOUD or name in _LOCAL or self._is_claude(name):
            return None
        res = self._mesh_resource("llm", name)
        return res if res is not None and getattr(res, "kind", "") == GATE else None

    def _is_claude(self, name: str) -> bool:
        """``claude`` itself, or any entry with ``kind: claude`` (its own
        max_tokens / effort / budget purpose, e.g. ``claude-ide``)."""
        return name == "claude" or self._backend_entry(name).get("kind") == "claude"

    def _mesh_resource(self, category: str, name: str) -> Any:
        """A mesh registry resource (lazy-loaded) by category + name, or None.

        Auto-load uses only a deployed registry (:func:`llm_gate.mesh.deployed_path`);
        an injected mesh always wins (tests pass one explicitly)."""
        if self._mesh is None:
            if deployed_path() is None:
                return None
            try:
                from llm_gate.mesh import Mesh

                self._mesh = Mesh.load()
            except Exception:  # noqa: BLE001 — no mesh → env fallback
                return None
        try:
            return self._mesh.resource(category, name)
        except Exception:  # noqa: BLE001
            return None

    def _mesh_url(self, category: str, name: str) -> str | None:
        """A network backend's endpoint from the mesh, or None to fall back to the
        env-configured default. Only the URL is taken — the served model tag stays
        the backend's own (OllamaLlm default)."""
        res = self._mesh_resource(category, name)
        return res.url if (res and res.url) else None

    def _build(self, name: str) -> Llm | None:
        if name in self._built:
            return self._built[name]
        try:
            if name == "ollama-11b":
                # Lazy imports: a backend's module is loaded only when it is used.
                from llm_gate.llm.ollama import (
                    OllamaLlm,
                )

                # URL from the mesh registry (the "where"); env is the fallback.
                url = self._mesh_url("llm", name)
                inst: Llm = OllamaLlm(url=url) if url else OllamaLlm()
            elif name == "gpt-5.5":
                from llm_gate.llm.openai import (
                    OpenAiClient,
                )

                on_usage = None
                if self._budget_cfg is not None:
                    from llm_gate.routing.cloud_budget import (
                        CloudBudget,
                    )

                    on_usage = CloudBudget.from_config(self._budget_cfg).record_openai
                inst = OpenAiClient(on_usage=on_usage)
            elif self._is_claude(name):
                from llm_gate.llm.anthropic_llm import (
                    AnthropicLlm,
                )

                entry = self._backend_entry(name)
                cap = entry.get("max_tokens", 512)
                budget = None
                if self._budget_cfg is not None:
                    from llm_gate.routing.cloud_budget import (
                        CloudBudget,
                    )

                    budget = CloudBudget.from_config(self._budget_cfg)
                inst = AnthropicLlm(
                    max_tokens=int(cap),
                    budget=budget,
                    effort=str(entry.get("effort") or "") or None,
                    purpose=str(entry.get("purpose") or "day"),
                )
            elif name in _LOCAL:
                inst = self._local_factory(self._model_name(name))
            else:
                # A generic OpenAI-compatible peer advertised in the mesh (e.g. a
                # laptop's llama-server). The mesh supplies the URL +
                # served model tag; an offline peer just fails its probe and drops.
                res = self._mesh_resource("llm", name)
                if res is not None and res.kind in ("openai", GATE) and res.url:
                    from llm_gate.llm.mesh_openai import (
                        MeshOpenAiLlm,
                    )

                    token_env = str(res.attrs.get("token_env", "") or "")
                    gate = res.kind == GATE
                    model = str(res.attrs.get("model", ""))
                    if gate and not model:
                        log.warning("backend %s: a gateway in a chain needs `model`", name)
                    inst = MeshOpenAiLlm(
                        url=res.url,
                        # The other gateway adds no passages: this one has decided.
                        model=model.removesuffix("+rag") if gate else model,
                        token=os.environ.get(token_env, "") if token_env else "",
                        gate=gate,
                        fallback_urls=res.urls[1:] if gate else (),
                    )
                else:
                    log.warning("unknown backend %r in routing config", name)
                    inst = None  # type: ignore[assignment]
        except Exception as exc:  # noqa: BLE001 — a build failure just drops this backend
            log.warning("backend %s unavailable to build: %s", name, exc)
            inst = None  # type: ignore[assignment]
        self._built[name] = inst
        return inst

    # -- availability ------------------------------------------------------
    def _available(self, name: str, inst: Llm) -> bool:
        # Local models + the cloud (a cheap key check) probe directly; networked
        # backends (Ollama, any mesh OpenAI peer) do a real HTTP round-trip,
        # so their result is TTL-cached per name to keep routing free per turn.
        if name in _LOCAL or name in _CLOUD or self._is_claude(name):
            return bool(inst.available)
        checked_at, ok = self._probe_cache.get(name, (-1e9, False))
        now = self._clock()
        if now - checked_at < self._probe_ttl:
            return ok
        ok = bool(inst.available)  # 3 s network probe
        self._probe_cache[name] = (now, ok)
        return ok

    # -- single-resident local eviction ------------------------------------
    def _activate_local(self, name: str) -> None:
        if not self._single_local or self._active_local == name:
            self._active_local = name
            return
        prev = self._active_local
        if prev is not None and prev in self._built:
            evict = getattr(self._built[prev], "close", None)
            if callable(evict):
                log.info("evicting local model %s to load %s (single-resident)", prev, name)
                try:
                    evict()
                except Exception:  # noqa: BLE001, S110 — best-effort eviction
                    pass
        self._active_local = name

    # -- public ------------------------------------------------------------
    def route(
        self,
        task: Task | str,
        *,
        local_only: bool = False,
        paid: bool = True,
        gates: bool = True,
        open_gates: bool = True,
    ) -> Iterator[tuple[str, Llm]]:
        """Yield ``(name, backend)`` for the available backends of ``task`` in
        configured order, so the caller can try each and log which answered.
        ``local_only`` drops every cloud backend (a turn whose evidence is the
        owner's private notes/documents — the knowledge base's privacy rule).
        ``paid`` False: no :meth:`is_paid` backend (a named client asks). ``gates`` False:
        no other gateway (the request came from one). ``open_gates`` False: none that is not
        marked ``private``. A gateway is yielded without a probe: callers may hold a lock
        here, and it finds out by itself, quickly, when it is asked."""
        key = task.value if isinstance(task, Task) else str(task)
        for name in self._tasks.get(key, []):
            if (local_only and self.is_cloud(name)) or (not paid and self.is_paid(name)):
                continue
            gate = self._gate(name)
            if gate is not None and not (gates and (open_gates or gate.private)):
                continue
            inst = self._build(name)
            if inst is None or (gate is None and not self._available(name, inst)):
                continue
            yield name, (_LocalSlot(name, inst, self) if name in _LOCAL else inst)

    def first(self, task: Task | str) -> tuple[str, Llm] | None:
        """The first available (name, backend) for ``task``, or ``None``."""
        key = task.value if isinstance(task, Task) else str(task)
        for name in self._tasks.get(key, []):
            inst = self._build(name)
            if inst is not None and self._available(name, inst):
                return name, (_LocalSlot(name, inst, self) if name in _LOCAL else inst)
        return None


__all__ = ["ModelRouter", "Task"]

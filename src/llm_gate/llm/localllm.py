# SPDX-License-Identifier: AGPL-3.0-or-later
"""In-process local model (llama.cpp / GGUF) and the shared chat protocol.

:class:`Llm` is the chat surface every backend of the router satisfies
(``available`` / ``chat`` / ``chat_stream``); :class:`LlmError` is the error a
backend raises when it cannot answer. :class:`LocalLlm` runs a GGUF model in
this process through ``llama-cpp-python`` (the optional ``local`` extra),
imported lazily so tests run without the binding and without loading a model.
The backend is a :class:`LlmBackend` ``Protocol`` so tests inject a fake.
"""

from __future__ import annotations

import importlib.util
import os
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any, Protocol

from llm_gate.config import Config, load
from llm_gate.paths import models_dir


class LlmError(RuntimeError):
    """Raised when a local LLM generation cannot be performed."""


class Llm(Protocol):
    """The chat surface the router needs — satisfied by :class:`LocalLlm` and by
    :class:`llm_gate.llm.ollama.OllamaLlm` and the other network backends."""

    @property
    def available(self) -> bool: ...

    def chat(
        self,
        user: str,
        *,
        system: str | None = None,
        history: Sequence[tuple[str, str]] | None = None,
    ) -> str: ...

    def chat_stream(
        self,
        user: str,
        *,
        system: str | None = None,
        history: Sequence[tuple[str, str]] | None = None,
    ) -> Iterator[str]: ...


def models_root() -> Path:
    """On-disk model tree: ``LLM_GATE_MODELS_DIR`` (or the legacy
    ``BLAZEN_MODELS_DIR``), else ``<state>/models``."""
    return models_dir()


def resolve_model_path(cfg: Config, name: str | None = None) -> Path | None:
    """Resolve a CPU GGUF from ``llm.yaml``, or ``None`` if unset.

    ``name`` picks a specific catalogue entry (e.g. ``bielik-1.5b-v3-instruct-q4_k_m``)
    so the :class:`ModelRouter` can serve different local models per task; it
    defaults to ``active_model``. The model *name* contains dots (``qwen2.5-…``)
    so we index the ``models`` mapping directly rather than via
    :meth:`Config.get`'s dotted walk.
    """
    active = name or cfg.get("active_model")
    if not active:
        return None
    active = str(active)
    models = cfg.get("models", {}) or {}
    entry = models.get(active, {}) if isinstance(models, dict) else {}
    cpu = entry.get("cpu", {}) if isinstance(entry, dict) else {}
    file = cpu.get("file", f"{active}.gguf") if isinstance(cpu, dict) else f"{active}.gguf"
    return models_root() / "llm" / active / str(file)


def _llama_importable() -> bool:
    return importlib.util.find_spec("llama_cpp") is not None


class LlmBackend(Protocol):
    """Minimal seam over llama.cpp so tests can inject a fake.

    ``generate_stream`` is optional — :meth:`LocalLlm.chat_stream` falls back to
    a single :meth:`generate` chunk for backends that don't implement it.
    """

    def generate(
        self, *, system: str, user: str, history: Sequence[tuple[str, str]] | None = None
    ) -> str: ...


class _LlamaCppBackend:
    """Real backend. Imports llama-cpp-python lazily (CPU, GGUF chat template)."""

    def __init__(
        self,
        model_path: Path,
        *,
        n_ctx: int,
        n_threads: int,
        n_batch: int,
        use_mmap: bool,
        use_mlock: bool,
        temperature: float,
        top_p: float,
        top_k: int,
        repeat_penalty: float,
        seed: int,
        max_tokens: int,
    ) -> None:
        from llama_cpp import Llama

        # Typed as Any: llama-cpp-python ships partial stubs; keep the untyped
        # surface from leaking into strict-mypy callers.
        self._llm: Any = Llama(
            model_path=str(model_path),
            n_ctx=n_ctx,
            n_threads=n_threads,
            n_batch=n_batch,
            use_mmap=use_mmap,
            use_mlock=use_mlock,
            n_gpu_layers=0,
            seed=seed,
            verbose=False,
        )
        self._temperature = temperature
        self._top_p = top_p
        self._top_k = top_k
        self._repeat_penalty = repeat_penalty
        self._seed = seed
        self._max_tokens = max_tokens

    def close(self) -> None:
        """Release the native llama.cpp context + weights (frees RAM)."""
        llm, self._llm = self._llm, None
        close = getattr(llm, "close", None)
        if callable(close):
            close()

    def _messages(
        self, system: str, user: str, history: Sequence[tuple[str, str]] | None = None
    ) -> list[dict[str, str]]:
        # Conversation mode: ``history`` is (user, assistant) turns,
        # oldest first, spliced between the system message and the current user
        # message. Falsy history → exactly the two-message shape used before.
        msgs = [{"role": "system", "content": system}]
        for prev_user, prev_assistant in history or ():
            msgs.append({"role": "user", "content": prev_user})
            msgs.append({"role": "assistant", "content": prev_assistant})
        msgs.append({"role": "user", "content": user})
        return msgs

    def generate(
        self, *, system: str, user: str, history: Sequence[tuple[str, str]] | None = None
    ) -> str:
        # create_chat_completion applies the model's own chat template from the
        # GGUF metadata (e.g. Bielik or Qwen2.5 ChatML) — no manual formatting.
        out = self._llm.create_chat_completion(
            messages=self._messages(system, user, history),
            temperature=self._temperature,
            top_p=self._top_p,
            top_k=self._top_k,
            repeat_penalty=self._repeat_penalty,
            seed=self._seed,
            max_tokens=self._max_tokens,
        )
        return str(out["choices"][0]["message"]["content"]).strip()

    def generate_stream(
        self, *, system: str, user: str, history: Sequence[tuple[str, str]] | None = None
    ) -> Iterator[str]:
        """Yield reply token text as llama.cpp produces it (``stream=True``)."""
        stream = self._llm.create_chat_completion(
            messages=self._messages(system, user, history),
            temperature=self._temperature,
            top_p=self._top_p,
            top_k=self._top_k,
            repeat_penalty=self._repeat_penalty,
            seed=self._seed,
            max_tokens=self._max_tokens,
            stream=True,
        )
        for chunk in stream:
            piece = chunk["choices"][0].get("delta", {}).get("content")
            if piece:
                yield str(piece)


class LocalLlm:
    """On-device conversational client. Pass ``backend`` in tests."""

    def __init__(
        self,
        *,
        backend: LlmBackend | None = None,
        config_name: str = "llm",
        system_prompt: str | None = None,
        model_name: str | None = None,
    ) -> None:
        cfg = load(config_name)
        self._cfg = cfg
        self.model_name = model_name or str(cfg.get("active_model", ""))
        self._model_path = resolve_model_path(cfg, model_name)
        self.system_prompt = system_prompt or str(cfg.get("system_prompt", ""))
        self._backend = backend
        # Sampling / runtime, defaulting to the llm.yaml values.
        self._temperature = float(cfg.get("temperature", 0.4))
        self._top_p = float(cfg.get("top_p", 0.9))
        self._top_k = int(cfg.get("top_k", 40))
        self._repeat_penalty = float(cfg.get("repeat_penalty", 1.1))
        self._seed = int(cfg.get("seed", 0))
        self._max_tokens = int(cfg.get("max_tokens_per_reply", 256))
        self._n_ctx = int(cfg.get("n_ctx", 4096))
        self._n_threads = int(cfg.get("cpu.threads", os.cpu_count() or 4))
        self._n_batch = int(cfg.get("cpu.n_batch", 256))
        self._use_mmap = bool(cfg.get("cpu.use_mmap", True))
        self._use_mlock = bool(cfg.get("cpu.use_mlock", False))

    @property
    def available(self) -> bool:
        """True when a chat can actually be served (binding + model present)."""
        if self._backend is not None:
            return True
        if self._model_path is None or not self._model_path.exists():
            return False
        return _llama_importable()

    def _ensure_backend(self) -> LlmBackend:
        if self._backend is None:
            if self._model_path is None:
                raise LlmError("no active_model configured for the local LLM")
            if not self._model_path.exists():
                raise LlmError(f"local LLM model not found: {self._model_path}")
            self._backend = _LlamaCppBackend(
                self._model_path,
                n_ctx=self._n_ctx,
                n_threads=self._n_threads,
                n_batch=self._n_batch,
                use_mmap=self._use_mmap,
                use_mlock=self._use_mlock,
                temperature=self._temperature,
                top_p=self._top_p,
                top_k=self._top_k,
                repeat_penalty=self._repeat_penalty,
                seed=self._seed,
                max_tokens=self._max_tokens,
            )
        return self._backend

    def chat(
        self,
        user: str,
        *,
        system: str | None = None,
        history: Sequence[tuple[str, str]] | None = None,
    ) -> str:
        """Freeform reply to ``user`` (the model replies in the user's language)."""
        # Conversation mode: forward ``history`` only when truthy so
        # backends with a bare generate(*, system, user) — e.g. test fakes —
        # keep working unchanged, and falsy history behaves exactly as before.
        kwargs: dict[str, Any] = {"history": history} if history else {}
        return self._ensure_backend().generate(
            system=system or self.system_prompt, user=user, **kwargs
        )

    def chat_stream(
        self,
        user: str,
        *,
        system: str | None = None,
        history: Sequence[tuple[str, str]] | None = None,
    ) -> Iterator[str]:
        """Stream the reply as token-text chunks.

        Falls back to a single chunk (the whole reply) for backends without a
        ``generate_stream`` — e.g. the deterministic fakes used in tests.
        """
        backend = self._ensure_backend()
        sys = system or self.system_prompt
        # Same conditional forwarding as chat() — see the comment there.
        kwargs: dict[str, Any] = {"history": history} if history else {}
        stream = getattr(backend, "generate_stream", None)
        if stream is None:
            yield backend.generate(system=sys, user=user, **kwargs)
            return
        yield from stream(system=sys, user=user, **kwargs)

    def close(self) -> None:
        """Free the loaded model's RAM. The :class:`ModelRouter` calls this to
        evict one local model before loading another on a small machine (only
        one large local model fits). llama.cpp releases the native weights when
        the backend is dropped; it re-loads lazily on the next chat."""
        backend, self._backend = self._backend, None
        close = getattr(backend, "close", None)
        if callable(close):
            try:
                close()
            except Exception:  # noqa: BLE001, S110 — best-effort teardown
                pass

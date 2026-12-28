# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tier 0 — the on-device LLM client (offline; no binding, no model load).

All tests inject a fake backend so they run with neither llama-cpp-python nor a
2 GB GGUF present — `make test-fast` stays fast and hermetic.
"""

from __future__ import annotations

import sys
import types
from typing import ClassVar

import pytest

from llm_gate.config import PACKAGE_DEFAULTS, load
from llm_gate.llm.localllm import (
    LlmError,
    LocalLlm,
)

CONFIGS = PACKAGE_DEFAULTS


@pytest.fixture(autouse=True)
def _config_root(monkeypatch):
    monkeypatch.setenv("LLM_GATE_CONFIG_ROOT", str(CONFIGS))


class FakeLlm:
    """Implements the LlmBackend Protocol (generate only — no streaming)."""

    def __init__(self, reply: str = "ok") -> None:
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def generate(self, *, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.reply


def test_the_system_prompt_is_the_caller_s_or_the_one_of_the_config():
    fake = FakeLlm()
    llm = LocalLlm(backend=fake)
    assert llm.available
    assert llm.chat("cześć", system="S") == llm.chat("co słychać?") == "ok"
    assert fake.calls == [("S", "cześć"), (llm.system_prompt, "co słychać?")]
    assert "helpful assistant" in llm.system_prompt


# ---------------------------------------------------------------------------
# The llama.cpp backend — driven with a fake `llama_cpp.Llama` (no real model).
# ---------------------------------------------------------------------------


class _FakeLlama:
    """Stand-in for llama_cpp.Llama: canned chat completions, sync + stream."""

    last_kwargs: ClassVar[dict] = {}

    def __init__(self, **kwargs) -> None:
        _FakeLlama.last_kwargs = kwargs

    def create_chat_completion(self, *, stream: bool = False, **_kw):
        if not stream:
            return {"choices": [{"message": {"content": "  Cześć!  "}}]}
        chunks = [
            {"choices": [{"delta": {"content": "Cześć"}}]},
            {"choices": [{"delta": {"content": ". "}}]},
            {"choices": [{"delta": {}}]},  # no content → skipped
            {"choices": [{"delta": {"content": "Jak?"}}]},
        ]
        return iter(chunks)


@pytest.fixture
def _fake_llama_cpp(monkeypatch):
    """Inject a fake `llama_cpp` module so the lazy import resolves to it."""
    import importlib.machinery

    mod = types.ModuleType("llama_cpp")
    mod.Llama = _FakeLlama
    mod.__spec__ = importlib.machinery.ModuleSpec("llama_cpp", loader=None)
    monkeypatch.setitem(sys.modules, "llama_cpp", mod)
    return mod


def test_local_llm_uses_llamacpp_backend_when_model_present(_fake_llama_cpp, tmp_path, monkeypatch):
    """End-to-end through LocalLlm: real `_ensure_backend` builds the llama backend."""
    monkeypatch.setenv("LLM_GATE_MODELS_DIR", str(tmp_path))
    cfg = load("llm")
    active = cfg.get("active_model")
    file = cfg.get("models", {})[active]["cpu"]["file"]
    model = tmp_path / "llm" / active / file
    model.parent.mkdir(parents=True, exist_ok=True)
    model.write_bytes(b"\x00")

    llm = LocalLlm()
    assert llm.available is True
    assert llm.chat("hej") == "Cześć!"  # stripped
    assert _FakeLlama.last_kwargs["n_ctx"] == cfg.get("n_ctx")
    assert _FakeLlama.last_kwargs["n_gpu_layers"] == 0
    assert list(llm.chat_stream("hej")) == ["Cześć", ". ", "Jak?"]  # the empty delta is dropped


def test_ensure_backend_raises_without_active_model(monkeypatch):
    """No active_model in config → LlmError, not a crash."""

    def fake_load(_name):
        from llm_gate.config import Config

        return Config(name="llm", data={}, sources=[])

    monkeypatch.setattr("llm_gate.llm.localllm.load", fake_load)
    llm = LocalLlm()
    assert llm.available is False
    with pytest.raises(LlmError, match="no active_model"):
        llm.chat("hej")


def test_a_missing_model_file_is_an_error(monkeypatch, tmp_path):
    """active_model set but the GGUF is absent, whether the binding is importable or not."""
    monkeypatch.setenv("LLM_GATE_MODELS_DIR", str(tmp_path))
    llm = LocalLlm()
    assert llm.available is False
    with pytest.raises(LlmError, match="not found"):
        llm.chat("hej")

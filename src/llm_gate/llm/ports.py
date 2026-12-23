# SPDX-License-Identifier: AGPL-3.0-or-later
"""The chat port every backend binds to: :class:`LlmPort` (``available`` /
``chat`` / ``chat_stream``) and :class:`LlmError`. The canonical definition is
the :class:`llm_gate.llm.localllm.Llm` protocol, promoted here under one stable
name."""

from __future__ import annotations

from typing import TYPE_CHECKING

from llm_gate.llm.localllm import Llm as LlmPort
from llm_gate.llm.localllm import LlmError

__all__ = ["LlmError", "LlmPort"]

if TYPE_CHECKING:
    # Static conformance: the llama.cpp adapter must satisfy the port.
    from llm_gate.llm.localllm import LocalLlm

    def _adapter_conforms(adapter: LocalLlm) -> LlmPort:
        return adapter

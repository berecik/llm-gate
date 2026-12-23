# SPDX-License-Identifier: AGPL-3.0-or-later
"""The gateway: one OpenAI-compatible (and Ollama-compatible, and MCP) endpoint
in front of local and paid models.

Conversation models (``gateway.models``, default ``gate-command`` → the
``command`` chain, ``gate-chat`` → ``open_qa``, ``gate-rag`` → ``code``) are
answered by the first backend of their chain; coding models
(``gateway.code_models``) are forwarded untouched to your own model servers.
Run with ``llm-gate`` (``python -m llm_gate.gateway``). See docs/CONFIGURATION.md
and docs/PRIVACY.md.
"""

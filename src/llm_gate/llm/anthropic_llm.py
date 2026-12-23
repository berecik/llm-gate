# SPDX-License-Identifier: AGPL-3.0-or-later
"""Claude backend — usually the top of a conversation chain.

A typical chain for open conversation is ``claude`` → ``gpt-5.5`` → a local
model; the order is configuration (``llm.yaml routing.tasks``), see
docs/PRIVACY.md.

Uses the official ``anthropic`` SDK (the ``cloud`` extra), lazy-imported, so
the tests and a local-only install never need it. Same ``Llm`` surface as the other backends
(``available`` / ``chat`` / ``chat_stream``); any failure — missing SDK, API error,
a refusal the server-side fallback couldn't answer — raises :class:`LlmError` so
the router moves on to the next backend.
"""

from __future__ import annotations

import os
from collections.abc import Iterator, Sequence
from types import SimpleNamespace
from typing import Any

from llm_gate import env
from llm_gate.llm.localllm import LlmError
from llm_gate.routing.cloud_budget import _usage_dict

DEFAULT_MODEL = "claude-opus-5-5"
# A conversation turn, not an essay — low effort keeps the latency down.
DEFAULT_EFFORT = "low"
# A classifier refusal is retried server-side on the model Anthropic recommends.
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


class AnthropicError(LlmError):
    """A Claude call failed; the router tries the next backend."""


class AnthropicLlm:
    """Thin chat wrapper over the Messages API."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str | None = None,
        effort: str | None = None,
        max_tokens: int = 512,
        timeout: float = 60.0,
        client: Any = None,
        budget: Any = None,
        purpose: str = "day",
    ) -> None:
        self.api_key = api_key if api_key is not None else os.environ.get("ANTHROPIC_API_KEY", "")
        self.model = model or env.get("CLAUDE_MODEL") or DEFAULT_MODEL
        self.effort = effort or env.get("CLAUDE_EFFORT") or DEFAULT_EFFORT
        self.max_tokens = max_tokens
        self.timeout = timeout
        self._client = client  # injected in tests; built lazily otherwise
        # Claude spend budget (cloud_budget.CloudBudget): skipped
        # when the allowance is used up; every answered call is recorded.
        self.budget = budget
        self.purpose = purpose

    @property
    def available(self) -> bool:
        """True when a call can be made (key present, budget left). No network probe."""
        if not (bool(self.api_key) or self._client is not None):
            return False
        return self.budget is None or bool(self.budget.allows(self.purpose))

    def _sdk(self) -> Any:
        if self._client is None:
            try:
                import anthropic
            except ImportError as exc:
                raise AnthropicError("anthropic SDK not installed (cloud extra)") from exc
            self._client = anthropic.Anthropic(api_key=self.api_key, timeout=self.timeout)
        return self._client

    @staticmethod
    def _messages(user: str, history: Sequence[tuple[str, str]] | None) -> list[dict[str, str]]:
        msgs: list[dict[str, str]] = []
        for prev_user, prev_assistant in history or ():
            msgs.append({"role": "user", "content": prev_user})
            msgs.append({"role": "assistant", "content": prev_assistant})
        msgs.append({"role": "user", "content": user})
        return msgs

    def _kwargs(
        self, user: str, system: str | None, history: Sequence[tuple[str, str]] | None
    ) -> dict[str, Any]:
        if not self.available:
            raise AnthropicError("ANTHROPIC_API_KEY is not set or the Claude budget is used up")
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": self._messages(user, history),
            "output_config": {"effort": self.effort},
            "fallbacks": "default",
            "betas": [_FALLBACK_BETA],
        }
        if system:
            kwargs["system"] = system
        return kwargs

    # -- spend -------------------------------------------------------------------
    def _reserve(self, kwargs: dict[str, Any]) -> str:
        """Set the call's highest possible cost aside; no room, no call."""
        if self.budget is None:
            return ""
        chars = len(str(kwargs.get("system") or "")) + sum(
            len(m["content"]) for m in kwargs["messages"]
        )
        hold = self.budget.reserve(
            self.purpose, self.budget.estimate(self.model, chars, self.max_tokens)
        )
        if not hold:
            raise AnthropicError("the call does not fit in what is left of the Claude budget")
        return str(hold)

    def _release(self, hold: str) -> None:
        if hold:
            self.budget.release(hold)

    def _create(self, kwargs: dict[str, Any]) -> Any:
        """One non-streaming call, reserved before and recorded after."""
        hold = self._reserve(kwargs)
        try:
            resp = self._sdk().beta.messages.create(**kwargs)
            self._record(resp)
            return resp
        except AnthropicError:
            raise
        except Exception as exc:
            raise AnthropicError(f"claude call failed: {type(exc).__name__}: {exc}") from exc
        finally:
            self._release(hold)

    def _record_partial(self, stream: Any, chars: int) -> None:
        """A stream that ended early is billed for what was generated: the input
        tokens it reported, the output estimated from the text that came."""
        try:
            snap = stream.current_message_snapshot
            usage = _usage_dict(snap.usage)
        except Exception:  # noqa: BLE001 — it broke before the first event
            return
        usage["output_tokens"] = max(usage["output_tokens"], chars // 3)
        self._record(SimpleNamespace(model=getattr(snap, "model", ""), usage=usage))

    def _record(self, resp: Any) -> None:
        if self.budget is not None and getattr(resp, "usage", None) is not None:
            try:
                self.budget.record(
                    self.purpose,
                    str(getattr(resp, "model", "") or self.model),
                    resp.usage,
                    who=self.purpose if self.purpose in ("ide", "cascade") else "chat",
                )
            except OSError:
                pass  # a ledger write failure must not cost the answer

    def chat(
        self,
        user: str,
        *,
        system: str | None = None,
        history: Sequence[tuple[str, str]] | None = None,
    ) -> str:
        resp = self._create(self._kwargs(user, system, history))
        if getattr(resp, "stop_reason", None) == "refusal":
            raise AnthropicError("claude declined the request")
        text = "".join(
            getattr(block, "text", "")
            for block in getattr(resp, "content", []) or []
            if getattr(block, "type", "") == "text"
        ).strip()
        if not text:
            raise AnthropicError("claude returned no text")
        return text

    def chat_with_usage(
        self, user: str, *, system: str | None = None
    ) -> tuple[str, dict[str, int], float]:
        """One answer with what it used: (text, ``usage`` as plain ints, dollars).
        Recorded in the ledger under :attr:`purpose` like :meth:`chat`."""
        resp = self._create(self._kwargs(user, system, None))
        usage = getattr(resp, "usage", None)
        keys = (
            "input_tokens",
            "output_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
        )
        u = {k: int(getattr(usage, k, 0) or 0) for k in keys} if usage is not None else {}
        usd = 0.0
        if self.budget is not None and usage is not None:
            usd = float(self.budget.cost(str(getattr(resp, "model", "") or self.model), usage))
        if getattr(resp, "stop_reason", None) == "refusal":
            raise AnthropicError("claude declined the request")
        text = "".join(
            getattr(block, "text", "")
            for block in getattr(resp, "content", []) or []
            if getattr(block, "type", "") == "text"
        ).strip()
        return text, u, usd

    def chat_stream(
        self,
        user: str,
        *,
        system: str | None = None,
        history: Sequence[tuple[str, str]] | None = None,
    ) -> Iterator[str]:
        """One chunk with the whole reply (use :meth:`stream_text` to stream)."""
        yield self.chat(user, system=system, history=history)

    def stream_text(
        self,
        user: str,
        *,
        system: str | None = None,
        history: Sequence[tuple[str, str]] | None = None,
    ) -> Iterator[str]:
        """Token-streamed answer for the IDE (long code replies start at once).
        Fails with :class:`AnthropicError` before the first piece, so the caller
        can still move on to the next backend; the spend is recorded at the end."""
        kwargs = self._kwargs(user, system, history)
        hold = self._reserve(kwargs)
        final: Any = None
        chars = 0
        try:
            with self._sdk().beta.messages.stream(**kwargs) as stream:
                try:
                    for piece in stream.text_stream:
                        chars += len(piece)
                        yield piece
                    final = stream.get_final_message()
                    self._record(final)
                finally:
                    if final is None:  # the client left, or the stream broke
                        self._record_partial(stream, chars)
        except AnthropicError:
            raise
        except Exception as exc:
            raise AnthropicError(f"claude stream failed: {type(exc).__name__}: {exc}") from exc
        finally:
            self._release(hold)
        if getattr(final, "stop_reason", None) == "refusal":
            raise AnthropicError("claude declined the request")


__all__ = ["AnthropicError", "AnthropicLlm"]

# SPDX-License-Identifier: AGPL-3.0-or-later
"""OpenAI adapter (chat completions; the ``gpt-5.5`` backend of the router).

Same public surface as the other backends (``available`` / ``chat`` /
``chat_stream``) so the router can chain them.

Activates the moment ``OPENAI_API_KEY`` (or ``CHAT_GPT_KEY``) is set in the
environment. No SDK dependency — just ``urllib`` — and the HTTP
``transport`` is injectable so tests run fully offline and deterministically.
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Sequence
from typing import Any

DEFAULT_MODEL = "gpt-4o-mini"
_ENDPOINT = "https://api.openai.com/v1/chat/completions"
# The Responses endpoint carries the hosted `web_search` tool — live internet
# research (news briefs) goes here; plain chat stays on chat-completions.
_RESPONSES_ENDPOINT = "https://api.openai.com/v1/responses"

# A transport takes (url, headers, json_body) and returns the parsed response.
Transport = Callable[[str, dict[str, str], dict[str, Any]], dict[str, Any]]


class OpenAiError(RuntimeError):
    """Raised when a live OpenAI call fails."""


def _http_transport(
    url: str, headers: dict[str, str], body: dict[str, Any], timeout: float | None = None
) -> dict[str, Any]:
    data = json.dumps(body).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers)
    # A web_search research call (reasoning model browsing live pages) routinely
    # needs 1-2 min; plain chat stays on the tight budget. Keyed off the URL so
    # the injectable Transport signature stays (url, headers, body).
    timeout = timeout or (150 if url == _RESPONSES_ENDPOINT else 30)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            result: dict[str, Any] = json.loads(resp.read().decode("utf-8"))
            return result
    except urllib.error.HTTPError as e:  # pragma: no cover - network path
        raise OpenAiError(
            f"OpenAI HTTP {e.code}: {e.read().decode('utf-8', 'replace')[:200]}"
        ) from e
    except urllib.error.URLError as e:  # pragma: no cover - network path
        raise OpenAiError(f"OpenAI unreachable: {e.reason}") from e


class OpenAiClient:
    """Thin client over the OpenAI chat-completions endpoint."""

    def __init__(
        self,
        api_key: str | None = None,
        *,
        model: str | None = None,
        temperature: float | None = 0.4,
        transport: Transport | None = None,
        on_usage: Callable[[str, Any], None] | None = None,
    ):
        # (model, the response's ``usage``) after each answered call: the ledger.
        self._on_usage = on_usage
        # CHAT_GPT_KEY is read first (an older name for the same key);
        # OPENAI_API_KEY is the conventional one.
        self.api_key = (
            api_key
            if api_key is not None
            else (os.environ.get("CHAT_GPT_KEY") or os.environ.get("OPENAI_API_KEY", ""))
        )
        self.model = model or os.environ.get("OPENAI_MODEL") or DEFAULT_MODEL
        self.temperature = temperature
        #: seconds for a call, instead of the transport's own
        self.timeout: float | None = None
        #: a call without an answer may have been billed: it is recorded, with an estimate
        self.charge_failed = False
        self._own_transport = transport

    def _transport(self, url: str, headers: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
        try:
            if self._own_transport is not None:
                return self._own_transport(url, headers, body)
            return _http_transport(url, headers, body, self.timeout)
        except Exception as exc:
            # An error status or an address that is not reached costs nothing.
            timed_out = isinstance(exc.__cause__ or exc, TimeoutError) or "timed out" in str(exc)
            if self.charge_failed and (timed_out or not isinstance(exc, OpenAiError)):
                size = len(json.dumps(body, ensure_ascii=False).encode("utf-8", "replace"))
                self._record({"usage": {"prompt_tokens": size // 3}})
            raise

    @property
    def available(self) -> bool:
        """True when an OpenAI call can actually be made (key present)."""
        return bool(self.api_key)

    def _messages(
        self,
        user: str,
        system: str | None,
        history: Sequence[tuple[str, str]] | None = None,
    ) -> list[dict[str, str]]:
        # Conversation mode: ``history`` is (user, assistant) turns,
        # oldest first, spliced between the system message and the current user
        # message. Falsy history → exactly the same messages as before.
        messages: list[dict[str, str]] = []
        if system:
            messages.append({"role": "system", "content": system})
        for prev_user, prev_assistant in history or ():
            messages.append({"role": "user", "content": prev_user})
            messages.append({"role": "assistant", "content": prev_assistant})
        messages.append({"role": "user", "content": user})
        return messages

    def chat(
        self,
        user: str,
        *,
        system: str | None = None,
        history: Sequence[tuple[str, str]] | None = None,
    ) -> str:
        """Freeform reply to ``user`` (OpenAI replies in the user's language)."""
        if not self.available:
            raise OpenAiError("OPENAI_API_KEY is not set")
        messages = self._messages(user, system, history)
        body: dict[str, Any] = {"model": self.model, "messages": messages}
        # Web-search models (e.g. gpt-4o-search-preview, used for live news) reject
        # `temperature`; omit it when None so those models are callable.
        if self.temperature is not None:
            body["temperature"] = self.temperature
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        try:
            resp = self._transport(_ENDPOINT, headers, body)
        except OpenAiError as e:
            # Reasoning-family models (gpt-5.6-sol etc.) accept only the default
            # temperature and 400 on any other value. Drop the param and retry
            # once so the model choice isn't coupled to sampling params.
            if "temperature" not in body or "'temperature'" not in str(e):
                raise
            del body["temperature"]
            resp = self._transport(_ENDPOINT, headers, body)
        self._record(resp)
        return _extract_text(resp)

    def _record(self, resp: dict[str, Any]) -> None:
        if self._on_usage is not None:
            try:
                self._on_usage(str(resp.get("model") or self.model), resp.get("usage") or {})
            except OSError:
                pass  # a ledger write failure must not cost the answer

    def research(self, user: str, *, system: str | None = None) -> str:
        """Web-grounded answer: the Responses API with the hosted ``web_search``
        tool, so the model actually reads today's internet. Raises
        :class:`OpenAiError` when the key is missing, the call fails, or no text
        came back."""
        if not self.available:
            raise OpenAiError("OPENAI_API_KEY is not set")
        body: dict[str, Any] = {
            "model": self.model,
            "tools": [{"type": "web_search"}],
            "input": user,
        }
        if system:
            body["instructions"] = system
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }
        resp = self._transport(_RESPONSES_ENDPOINT, headers, body)
        self._record(resp)
        parts: list[str] = []
        for item in resp.get("output") or []:
            if item.get("type") != "message":
                continue
            for chunk in item.get("content") or []:
                if chunk.get("type") == "output_text" and chunk.get("text"):
                    parts.append(chunk["text"])
        text = "\n".join(parts).strip()
        if not text:
            raise OpenAiError("OpenAI research returned no text")
        return text

    def chat_stream(
        self,
        user: str,
        *,
        system: str | None = None,
        history: Sequence[tuple[str, str]] | None = None,
    ) -> Iterator[str]:
        """Satisfy the ``Llm`` protocol: yield the whole reply as one chunk (no
        token streaming from the completions transport)."""
        yield self.chat(user, system=system, history=history)


def _extract_text(resp: dict[str, Any]) -> str:
    try:
        text = str(resp["choices"][0]["message"]["content"]).strip()
    except (KeyError, IndexError, TypeError) as e:
        # Keys only: errors are logged, and logs hold no question or answer text.
        keys = sorted(resp) if isinstance(resp, dict) else type(resp).__name__
        raise OpenAiError(f"unexpected OpenAI response shape: {keys}"[:300]) from e
    if not text:
        raise OpenAiError("OpenAI returned an empty response")
    return text

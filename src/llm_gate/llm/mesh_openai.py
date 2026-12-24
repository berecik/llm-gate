# SPDX-License-Identifier: AGPL-3.0-or-later
"""Generic OpenAI-compatible LLM backend for a **mesh peer** on your network.

A node can advertise an ``llm`` resource of ``kind: openai`` in ``mesh.yaml``
— e.g. a laptop serving a model over ``llama-server`` or ``mlx_lm.server``
(OpenAI-compatible ``POST /v1/chat/completions``). This client
lets the :class:`~llm_gate.routing.model_router.ModelRouter`
route to any such peer by name without a hardcoded adapter per model.

Same surface as :class:`~llm_gate.llm.ollama.OllamaLlm`
(``available`` / ``chat`` / ``chat_stream``) so the router treats it identically.
It is **keyless** (a trusted LAN peer, not a cloud service) and **strict-improvement**:
``available`` is a cheap reachability probe, so an offline peer just drops out and
routing falls through to the next backend of the chain. It never reaches a
cloud endpoint — only the ``url`` the mesh resolved for that peer.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Iterator, Sequence

from llm_gate.llm.localllm import LlmError
from llm_gate.net import refuse_redirects


class MeshOpenAiError(LlmError):
    """Raised when a mesh OpenAI peer cannot serve a completion.

    Subclasses :class:`LlmError` so the router's ``except LlmError`` path handles a
    peer failure exactly like a local-model failure (fall to the next backend).
    """


class MeshOpenAiLlm:
    """Minimal OpenAI chat-completions client for a LAN mesh peer.

    ``url`` is the peer's base (e.g. ``http://192.0.2.20:11436``); the chat
    endpoint is ``{url}/v1/chat/completions`` and the reachability probe is
    ``{url}/v1/models``.
    """

    def __init__(
        self, url: str, *, model: str = "", timeout: float = 120.0, token: str = ""
    ) -> None:
        self.url = url.rstrip("/")
        self.model = model
        self.timeout = timeout
        # Bearer token for an authenticated peer (e.g. another llm-gate).
        self.token = token

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        headers = dict(extra or {})
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        return headers

    @property
    def available(self) -> bool:
        """True when the peer's OpenAI server is reachable (cheap ``/v1/models``)."""
        if not self.url:
            return False
        try:
            probe = urllib.request.Request(f"{self.url}/v1/models", headers=self._headers())
            with urllib.request.urlopen(refuse_redirects(probe), timeout=3) as resp:
                return bool(getattr(resp, "status", 200) == 200)
        except (urllib.error.URLError, OSError):
            return False

    def _messages(
        self,
        user: str,
        system: str | None,
        history: Sequence[tuple[str, str]] | None = None,
    ) -> list[dict[str, str]]:
        # Conversation mode: ``history`` is (user, assistant) turns,
        # oldest first, spliced between the system message and the current user
        # message. Falsy history → exactly the same messages as before.
        msgs: list[dict[str, str]] = []
        if system:
            msgs.append({"role": "system", "content": system})
        for prev_user, prev_assistant in history or ():
            msgs.append({"role": "user", "content": prev_user})
            msgs.append({"role": "assistant", "content": prev_assistant})
        msgs.append({"role": "user", "content": user})
        return msgs

    def _request(
        self,
        *,
        stream: bool,
        user: str,
        system: str | None,
        history: Sequence[tuple[str, str]] | None = None,
    ) -> urllib.request.Request:
        body = json.dumps(
            {
                "model": self.model,
                "messages": self._messages(user, system, history),
                "stream": stream,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{self.url}/v1/chat/completions",
            data=body,
            headers=self._headers({"Content-Type": "application/json"}),
        )
        return refuse_redirects(req)

    def chat(
        self,
        user: str,
        *,
        system: str | None = None,
        history: Sequence[tuple[str, str]] | None = None,
    ) -> str:
        """One-shot reply (non-streaming)."""
        try:
            with urllib.request.urlopen(
                self._request(stream=False, user=user, system=system, history=history),
                timeout=self.timeout,
            ) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
            raise MeshOpenAiError(f"mesh openai chat failed: {exc}") from exc
        try:
            return str(data["choices"][0]["message"]["content"]).strip()
        except (KeyError, IndexError, TypeError) as exc:
            keys = sorted(data) if isinstance(data, dict) else type(data).__name__
            raise MeshOpenAiError(f"unexpected response shape: {keys}"[:200]) from exc

    def chat_stream(
        self,
        user: str,
        *,
        system: str | None = None,
        history: Sequence[tuple[str, str]] | None = None,
    ) -> Iterator[str]:
        """Satisfy the ``Llm`` protocol: yield the whole reply as one chunk."""
        yield self.chat(user, system=system, history=history)

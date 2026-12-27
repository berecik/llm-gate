# SPDX-License-Identifier: AGPL-3.0-or-later
"""Generic OpenAI-compatible LLM backend for a **mesh peer** on your network.

A node can advertise an ``llm`` resource of ``kind: openai`` in ``mesh.yaml``
— e.g. a laptop serving a model over ``llama-server`` or ``mlx_lm.server``
(OpenAI-compatible ``POST /v1/chat/completions``). This client
lets the :class:`~llm_gate.routing.model_router.ModelRouter`
route to any such peer by name without a hardcoded adapter per model.

Same surface as :class:`~llm_gate.llm.ollama.OllamaLlm`
(``available`` / ``chat`` / ``chat_stream``) so the router treats it identically.
With ``gate`` the peer is another llm-gate: its requests carry ``X-LLM-Gate-Hop``, its
addresses are tried in turn (one that takes no connection is left out for ``DOWN_S``), a
refusal of our token (:data:`~llm_gate.mesh.SHUT_STATUS`) keeps it out for a while, and an
answer of a model that it marks as tuned on private material is not taken, because nothing
here would know. No proxy of the environment sees a request or the token.
Otherwise it is **keyless** (a trusted LAN peer, not a cloud service) and **strict-improvement**:
``available`` is a cheap reachability probe, so an offline peer just drops out and
routing falls through to the next backend of the chain. It never reaches a
cloud endpoint — only the ``url`` the mesh resolved for that peer.
"""

from __future__ import annotations

import http.client
import json
import socket
import time
import urllib.error
import urllib.request
from collections.abc import Iterator, Sequence
from urllib.parse import urlsplit

from llm_gate.llm.localllm import LlmError
from llm_gate.mesh import HOP_HEADER, SHUT_STATUS, shut_for
from llm_gate.net import refuse_redirects

CONNECT_S = 3.0  # for a gateway: a laptop that sleeps must not cost the whole timeout
DOWN_S = 30.0  # how long an address of it that takes no connection is left out
MAX_ANSWER = 8 * 1024 * 1024  # bytes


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
        self,
        url: str,
        *,
        model: str = "",
        timeout: float = 120.0,
        token: str = "",
        gate: bool = False,
        fallback_urls: Sequence[str] = (),
    ) -> None:
        self.url = url.rstrip("/")
        self.model = model
        self.timeout = timeout
        # Bearer token for an authenticated peer (e.g. another llm-gate).
        self.token = token
        self.gate = gate
        #: more fields for the request, e.g. ``max_tokens``
        self.extra: dict[str, object] = {}
        self.more_headers: dict[str, str] = {}
        #: the addresses of the one gateway, in the order they are tried
        self.urls = (self.url, *(u.rstrip("/") for u in fallback_urls))
        self._busy_until = 0.0
        self._down: dict[str, float] = {}
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def _headers(self, extra: dict[str, str] | None = None) -> dict[str, str]:
        headers = {**self.more_headers, **(extra or {})}
        if self.token:
            headers["Authorization"] = f"Bearer {self.token}"
        if self.gate:
            headers[HOP_HEADER] = "1"
        return headers

    @property
    def available(self) -> bool:
        """True when the peer's OpenAI server is reachable (cheap ``/v1/models``)."""
        return any(self._answers(url) for url in self.urls if url)

    def _answers(self, url: str) -> bool:
        try:
            probe = urllib.request.Request(f"{url}/v1/models", headers=self._headers())
            with self._opener.open(refuse_redirects(probe), timeout=3) as resp:
                return bool(getattr(resp, "status", 200) == 200)
        except (urllib.error.URLError, OSError, http.client.HTTPException):
            return False

    def _reached(self) -> str:
        """The first address of the gateway that takes a connection now."""
        for url in self.urls:
            if time.monotonic() < self._down.get(url, 0.0):
                continue
            at = urlsplit(url)
            port = at.port or (443 if at.scheme == "https" else 80)
            try:
                socket.create_connection((at.hostname or "", port), timeout=CONNECT_S).close()
            except OSError:
                self._down[url] = time.monotonic() + DOWN_S
                continue
            return url
        raise MeshOpenAiError("the gateway is away")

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
        url: str = "",
    ) -> urllib.request.Request:
        body = json.dumps(
            {
                **self.extra,
                "model": self.model,
                "messages": self._messages(user, system, history),
                "stream": stream,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            f"{url or self.url}/v1/chat/completions",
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
        if self.gate and time.monotonic() < self._busy_until:
            raise MeshOpenAiError("the gateway refused a moment ago")
        url = self._reached() if self.gate else self.url
        try:
            with self._opener.open(
                self._request(stream=False, user=user, system=system, history=history, url=url),
                timeout=self.timeout,
            ) as resp:
                if self.gate and resp.headers.get("X-LLM-Gate-Private-Weights"):
                    raise MeshOpenAiError("the gateway's model has private_weights")
                raw = resp.read(MAX_ANSWER + 1)
                if len(raw) > MAX_ANSWER:
                    raise MeshOpenAiError("mesh openai chat failed: the answer is too long")
                data = json.loads(raw.decode("utf-8"))
        except urllib.error.HTTPError as exc:
            with exc:
                if self.gate and exc.code in SHUT_STATUS:
                    wait = shut_for(exc.headers.get("Retry-After"))
                    self._busy_until = time.monotonic() + wait
                raise MeshOpenAiError(f"mesh openai chat failed: {exc}") from exc
        except (OSError, http.client.HTTPException, ValueError, RecursionError) as exc:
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

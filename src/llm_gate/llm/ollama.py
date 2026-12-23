# SPDX-License-Identifier: AGPL-3.0-or-later
"""Network LLM backend via **Ollama** (the router's ``ollama-11b``).

Points at an Ollama server on your network (for example a GPU box at
``http://gpu-box.lan:11434``). Same surface as
:class:`llm_gate.llm.localllm.LocalLlm` (``available`` / ``chat`` /
``chat_stream``). The URL comes from the mesh registry, else from
``LLM_GATE_OLLAMA_URL`` (legacy ``BLAZEN_LLM_OLLAMA_URL``); it reaches only that
host over plain HTTP, never a cloud service.
"""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from collections.abc import Iterator, Sequence

from llm_gate import env
from llm_gate.llm.localllm import LlmError

_DEFAULT_MODEL = "SpeakLeash/bielik-11b-v2.3-instruct:Q8_0"


class OllamaError(LlmError):
    """Raised when the Ollama endpoint cannot serve a completion.

    Subclasses :class:`LlmError` so the router's ``except LlmError`` path handles
    a remote failure exactly like a local-model failure.
    """


class OllamaLlm:
    """Minimal Ollama chat client matching the ``LocalLlm`` surface."""

    def __init__(
        self,
        url: str | None = None,
        *,
        model: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        self.url = (
            url if url is not None else env.get_str("OLLAMA_URL", legacy="BLAZEN_LLM_OLLAMA_URL")
        ).rstrip("/")
        self.model = model or env.get_str(
            "OLLAMA_MODEL", _DEFAULT_MODEL, legacy="BLAZEN_LLM_OLLAMA_MODEL"
        )
        self.timeout = timeout

    @property
    def available(self) -> bool:
        """True when the endpoint is configured and reachable."""
        if not self.url:
            return False
        try:
            with urllib.request.urlopen(f"{self.url}/api/version", timeout=3) as resp:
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
        payload: dict[str, object] = {
            "model": self.model,
            "messages": self._messages(user, system, history),
            "stream": stream,
        }
        # Power saving: how long Ollama keeps the model in VRAM after a reply —
        # the GPU can't reach its idle P-state while loaded. Ollama's own default
        # is 5m; LLM_GATE_OLLAMA_KEEP_ALIVE (legacy BLAZEN_LLM_KEEP_ALIVE)
        # overrides ("2m", "0" = unload immediately, "-1" = keep forever).
        if keep := env.get("OLLAMA_KEEP_ALIVE", legacy="BLAZEN_LLM_KEEP_ALIVE"):
            payload["keep_alive"] = keep
        body = json.dumps(payload).encode("utf-8")
        return urllib.request.Request(
            f"{self.url}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
        )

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
            raise OllamaError(f"ollama chat failed: {exc}") from exc
        return str(data.get("message", {}).get("content", "")).strip()

    def chat_stream(
        self,
        user: str,
        *,
        system: str | None = None,
        history: Sequence[tuple[str, str]] | None = None,
    ) -> Iterator[str]:
        """Token/sentence chunks as they arrive (newline-delimited JSON)."""
        try:
            with urllib.request.urlopen(
                self._request(stream=True, user=user, system=system, history=history),
                timeout=self.timeout,
            ) as resp:
                for raw in resp:
                    line = raw.strip()
                    if not line:
                        continue
                    chunk = json.loads(line.decode("utf-8"))
                    piece = chunk.get("message", {}).get("content", "")
                    if piece:
                        yield str(piece)
                    if chunk.get("done"):
                        break
        except (urllib.error.URLError, OSError, json.JSONDecodeError) as exc:
            raise OllamaError(f"ollama stream failed: {exc}") from exc

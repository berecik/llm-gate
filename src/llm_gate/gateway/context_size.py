# SPDX-License-Identifier: AGPL-3.0-or-later
"""How many tokens a coding model's server takes, for ``GET /v1/models``.

A client that knows the size can use all of it; one that guesses throws away what it
has read. The size of a model is that of the server that answered for it last: its
``context_tokens`` in ``mesh.yaml``, else what the server says itself (``n_ctx`` in
``/props`` of llama-server, ``max_model_len`` in ``/v1/models`` of vLLM).

A server is asked only after it has answered a request, in a thread of its own and
rarely. So nothing waits for it, and a list of the models never wakes a machine or
loads a model. Another gateway is not asked. What is not known is left out."""

from __future__ import annotations

import contextlib
import http.client
import json
import logging
import socket
import threading
import time
from collections.abc import Callable
from typing import TYPE_CHECKING, Any
from urllib.parse import urlsplit

from llm_gate.limits import context_size

if TYPE_CHECKING:
    from llm_gate.gateway.passthrough import CodeModel, Upstream

log = logging.getLogger("llm_gate.gateway")

AGAIN_S = 600.0  # a server may be started anew with another size
AGAIN_FAILED_S = 60.0
TIMEOUT_S = 5.0  # of one read
LOOKUP_S = 10.0  # of all of it
_MAX_BYTES = 4 * 1024 * 1024  # /props holds the chat template


def _hang_up(sock: socket.socket) -> None:
    with contextlib.suppress(OSError):
        # Not the method of a TLS socket, which another thread is reading.
        socket.socket.shutdown(sock, socket.SHUT_RDWR)


def _get(url: str, path: str, token: str, left: float) -> Any:
    parts = urlsplit(url)
    cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    conn = cls(parts.hostname or "", parts.port, timeout=min(TIMEOUT_S, left))
    # The timeout is that of one read; a server that sends byte by byte needs an end too.
    cut: threading.Timer | None = None
    try:
        conn.connect()
        cut = threading.Timer(left, _hang_up, args=(conn.sock,))
        cut.daemon = True
        cut.start()
        headers = {"Authorization": f"Bearer {token}"} if token else {}
        conn.request("GET", parts.path.rstrip("/") + path, headers=headers)
        resp = conn.getresponse()
        raw = resp.read(_MAX_BYTES)
        return json.loads(raw) if resp.status == 200 else None
    finally:
        if cut is not None:
            cut.cancel()
        conn.close()


def ask(url: str, model: str = "", token: str = "") -> int:
    """What the model server at ``url`` says about ``model``; 0 = nothing."""
    end = time.monotonic() + LOOKUP_S
    for path in ("/props", "/v1/models"):
        left = end - time.monotonic()
        if left <= 0:
            break
        try:
            data = _get(url, path, token, left)
        except (OSError, ValueError, RecursionError, http.client.HTTPException):
            continue
        if not isinstance(data, dict):
            continue
        if path == "/props":
            # Of one slot: what a single request may use.
            settings = data.get("default_generation_settings")
            found = context_size(settings.get("n_ctx")) if isinstance(settings, dict) else 0
        else:
            listed = data.get("data")
            rows = [r for r in listed if isinstance(r, dict)] if isinstance(listed, list) else []
            rows = [r for r in rows if not model or r.get("id") == model]
            found = context_size(rows[0].get("max_model_len")) if len(rows) == 1 else 0
        if found:
            return found
    return 0


class ContextSizes:
    """What is known, and who answered last."""

    def __init__(self, clock: Callable[[], float] = time.monotonic) -> None:
        self._clock = clock
        self._lock = threading.Lock()
        self._last: dict[str, tuple[Upstream, str]] = {}  # model → who answered, and where
        self._known: dict[tuple[str, str], int] = {}  # (address, name there) → size
        self._next: dict[tuple[str, str], float] = {}  # when it may be asked again
        self._asking: set[tuple[str, str]] = set()  # one thread for each at a time

    def of(self, model: CodeModel) -> int:
        """The size of ``model``; 0 = not known. Before any answer: what the
        configuration says of the first server."""
        with self._lock:
            up, url = self._last.get(model.name, (None, ""))
            if up is not None:
                return up.context_size or self._known.get((url, up.model), 0)
        return model.upstreams[0].context_size if model.upstreams else 0

    def answered(self, model: CodeModel, up: Upstream, url: str) -> None:
        """``up`` has just answered for ``model`` at ``url``."""
        key, now = (url, up.model), self._clock()
        with self._lock:
            self._last[model.name] = (up, url)
            if up.context_size or up.gate or now < self._next.get(key, now):
                return
            if key in self._asking:
                return
            self._asking.add(key)
            self._next[key] = now + AGAIN_FAILED_S
        try:
            threading.Thread(target=self._learn, args=(key, up.token), daemon=True).start()
        except RuntimeError as exc:
            with self._lock:
                self._asking.discard(key)
            log.debug("gateway: the context size of %s is not asked (%s)", up.name, exc)

    def _learn(self, key: tuple[str, str], token: str) -> None:
        found = 0
        try:
            found = ask(*key, token)
        except Exception as exc:  # noqa: BLE001 — a size is never worth a failure
            log.debug("gateway: no context size (%s)", type(exc).__name__)
        with self._lock:
            self._asking.discard(key)
            if found:
                self._known[key] = found
                self._next[key] = self._clock() + AGAIN_S
            else:  # another server may run there now, so what the last one said is no answer
                self._known.pop(key, None)


__all__ = ["ContextSizes", "ask"]

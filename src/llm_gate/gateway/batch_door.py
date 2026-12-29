# SPDX-License-Identifier: AGPL-3.0-or-later
"""The routes of :mod:`.batches`, in the shape of the Messages API so that its SDK can be
pointed at the gateway::

    POST /v1/messages/batches               submit
    GET  /v1/messages/batches/ID            status
    GET  /v1/messages/batches/ID/results    the results, a JSON object per line
    POST /v1/messages/batches/ID/cancel     cancel

There is no list and no delete. A refusal names its reason in one word
(``X-LLM-Gate-Refused``) and tells the SDK not to repeat the request by itself. The log gets
the route, counts, ids and that word, never a text.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from typing import Any

from llm_gate.gateway import anthropic
from llm_gate.gateway.batch_check import BatchRefused
from llm_gate.gateway.batches import BATCHES_PATH, BatchError, Batches
from llm_gate.gateway.logtext import shown
from llm_gate.mesh import REFUSED_HEADER

log = logging.getLogger("llm_gate.gateway")
RESULTS_TYPE = "application/x-jsonl"


def is_batch(route: str) -> bool:
    return route == BATCHES_PATH or route.startswith(BATCHES_PATH + "/")


def _whole(lines: Iterator[bytes], batch_id: str) -> Iterator[bytes]:
    """``lines``; when the provider breaks off, the connection breaks off too, so that the
    client cannot take a part for the whole."""
    try:
        yield from lines
    except BatchError as exc:
        log.warning("gateway: the results of batch %s broke off: %s", batch_id, exc)
        raise ConnectionResetError from exc


def serve(
    h: Any,
    batches: Batches,
    route: str,
    *,
    client: str,
    owner: bool,
    trusted: bool,
    query_of: Callable[[Any], str],
) -> None:
    """Answer the request that the handler ``h`` (``server.make_handler``) has read the
    head of. ``route``: its path as it was sent. ``owner``: it came with a token of the owner's."""
    batch_id, _, action = route[len(BATCHES_PATH) + 1 :].partition("/")
    what = (h.command, "submit" if route == BATCHES_PATH else action)
    if h.headers.get("Transfer-Encoding") or (
        h.command == "GET" and h.headers.get("Content-Length") not in (None, "0")
    ):
        h.close_connection = True  # a body nobody reads must not be taken for a request
    try:
        if not owner:  # the table of clients.py refuses them before; this is the rule itself
            raise BatchError(403, "owner", "only the owner's tokens may use this door")
        if what == ("POST", "submit"):
            answer = batches.submit(
                h.headers, _body(h), owner=owner, trusted=trusted, query_of=query_of
            )
        elif not batch_id:
            raise BatchError(404, "not-found", "no such route: submit, status, results, cancel")
        elif what == ("GET", ""):
            answer = batches.status(batch_id)
        elif what == ("GET", "results"):
            lines = batches.results(batch_id)
            log.info("gateway %s batch %s: results", client, batch_id)
            h._stream(RESULTS_TYPE, _whole(lines, batch_id))
            return
        elif what == ("POST", "cancel"):
            if h.headers.get("Content-Length") not in (None, "0"):
                _body(h)  # nothing is read from it, but it must not be left on the line
            answer = batches.cancel(batch_id)
        else:
            raise BatchError(404, "not-found", "no such route: submit, status, results, cancel")
    except (BatchError, BatchRefused) as exc:
        did = shown(action or what[1] or "status")
        log.info("gateway %s batch %s → %d (%s)", client, did, exc.status, exc.reason)
        headers = {REFUSED_HEADER: exc.reason}
        if not getattr(exc, "again", False):
            headers["x-should-retry"] = "false"
        anthropic.send_error(h, exc.status, exc.message, headers=headers)
        return
    log.info("gateway %s batch %s: %s", client, answer.get("id"), answer.get("processing_status"))
    h._send(200, answer)


def _body(h: Any) -> Any:
    from llm_gate.gateway.server import GatewayError  # it imports this module

    try:
        return h._body()
    except GatewayError as exc:
        reason = "too-large" if exc.status == 413 else "shape"
        raise BatchError(exc.status, reason, str(exc)) from exc


__all__ = ["is_batch", "serve"]

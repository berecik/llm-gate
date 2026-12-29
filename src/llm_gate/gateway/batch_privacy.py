# SPDX-License-Identifier: AGPL-3.0-or-later
"""May a batch leave the owner's machines?

There is no privacy rule of its own here. The caller must have said ``allow`` and must have
named every request in ``shareable`` (:mod:`.batch_check`); then each request is asked
exactly what a single cloud call is asked (:meth:`.passthrough.Passthrough.conversation_may_leave`).
One that may not leave refuses the whole batch. Nothing is sent, booked or remembered.

The gateway cannot know what a text is about. It recognises only what it answered itself
from private material, and not after a restart. For the rest the caller's word stands.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from typing import Any

from llm_gate.gateway import anthropic
from llm_gate.gateway.batch_check import BatchLimits, BatchRefused, CheckedBatch, check_batch
from llm_gate.gateway.cloud_code import CLOUD_HEADER, header_allows
from llm_gate.gateway.passthrough import Passthrough


def _strings(value: Any) -> Iterator[str]:
    """Every string inside a JSON value, the names of its fields too: the model reads those
    of a schema."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for name, inner in value.items():
            yield name
            yield from _strings(inner)
    elif isinstance(value, list):
        for inner in value:
            yield from _strings(inner)


def _said(params: Mapping[str, Any]) -> list[dict[str, Any]]:
    """All that the model would read of a request, as the messages of a single call: the
    translation of the Messages door, and the texts it puts elsewhere (an output schema,
    the stop sequences) as one more system message, a line for each."""
    messages: list[dict[str, Any]] = anthropic.to_openai(
        params, model=str(params["model"]), max_tokens_cap=params["max_tokens"]
    )["messages"]
    rest = {k: v for k, v in params.items() if k not in ("model", "system", "messages")}
    return [{"role": "system", "content": "\n".join(_strings(rest))}, *messages]


def check_leaving(
    pt: Passthrough,
    headers: Any,
    body: Any,
    limits: BatchLimits,
    *,
    owner: bool,
    trusted: bool,
    query_of: Callable[[Any], str],
) -> CheckedBatch:
    """The batch as it may be sent, or :class:`BatchRefused` at the first reason against it.
    ``owner``: the request came with a token of the owner's; for anybody else nothing is
    read. ``trusted``, ``query_of``: as for :meth:`Passthrough.prepare`."""
    if not owner:
        raise BatchRefused(403, "owner", "only the owner's tokens may send a batch")
    if not header_allows(headers):
        raise BatchRefused(403, "cloud", f"{CLOUD_HEADER}: allow is needed, exactly once")
    checked = check_batch(body, limits)
    for i, request in enumerate(checked.requests):
        try:
            leaves = pt.conversation_may_leave(
                headers, _said(request["params"]), trusted=trusted, query_of=query_of
            )
        except RecursionError:  # a schema nested deeper than can be looked through
            leaves = False
        if not leaves:
            why = f"requests.{i}: it holds, or may hold, something private"
            raise BatchRefused(403, "private", why, i)
    return checked


__all__ = ["check_leaving"]

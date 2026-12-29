# SPDX-License-Identifier: AGPL-3.0-or-later
"""The check of a Message Batches body: may this shape be sent, and what can it cost?

:func:`check_batch` is a pure function: no network, no ledger, no state. It accepts what is
on its lists and refuses everything else by name, so a new field of the provider's API stays
closed until somebody has thought about it. Text only and no tools: with either of them
``max_tokens`` and the length of the text are no bound on the cost.

One bad request refuses the whole batch. A refusal names the field and the index of the
request (from 0, as in the API's own errors), never a value: it may end up in a log.

What the check cannot know is whether a text is private. ``shareable`` is the caller's
word, given for each request.
"""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

# What the API puts around the text of a request, in tokens.
REQUEST_OVERHEAD_TOKENS = 100
# The provider adds a system prompt of its own that explains an output schema. Its size is
# not documented ("slightly"): THIS NUMBER IS A GUESS, meant to be generous.
SCHEMA_OVERHEAD_TOKENS = 1000

EFFORTS = ("low", "medium", "high", "xhigh", "max")
_CUSTOM_ID = re.compile(r"[a-zA-Z0-9_-]{1,64}")
_FIELD = re.compile(r"[a-zA-Z0-9_-]{1,40}")
_PARAMS = frozenset(
    {
        "model",
        "max_tokens",
        "system",
        "messages",
        "stop_sequences",
        "output_config",
        "thinking",
        "cache_control",
    }
)
_PROMPT = ("system", "messages", "output_config")  # the parts that are billed as input


@dataclass(frozen=True)
class BatchLimits:
    """How much one batch may hold. No model is allowed unless it is listed."""

    models: Sequence[str] = ()
    max_requests: int = 2
    max_tokens: int = 16_000  # per request
    max_input_bytes: int = 256 * 1024  # all requests together


class BatchRefused(Exception):
    """The batch is not sent. ``index``: the request at fault, if it is one request's.
    ``reason``: ``shape``, ``shareable``, ``model`` or ``too-large``."""

    def __init__(self, status: int, reason: str, message: str, index: int | None = None) -> None:
        super().__init__(message)
        self.status, self.reason, self.message, self.index = status, reason, message, index


@dataclass(frozen=True)
class CheckedBatch:
    """What may be sent, and the most it can be billed for, in tokens. The input of a
    request with a cache mark counts as cache writes, which cost more."""

    requests: list[dict[str, Any]]
    model: str
    input_bytes: int
    input_tokens: int
    cache_write_tokens: int
    output_tokens: int

    def worst_case(self) -> dict[str, int]:
        """The same as a ``usage``, for ``CloudBudget.cost(..., batch=True)``."""
        return {
            "input_tokens": self.input_tokens,
            "cache_creation_input_tokens": self.cache_write_tokens,
            "output_tokens": self.output_tokens,
        }


class _At:
    """A place in the body, for the text of a refusal."""

    def __init__(self, path: str = "", index: int | None = None) -> None:
        self.path, self.index = path, index

    def __truediv__(self, name: str | int) -> _At:
        return _At(f"{self.path}.{name}" if self.path else str(name), self.index)

    def refuse(self, why: str, status: int = 400, reason: str = "shape") -> BatchRefused:
        return BatchRefused(status, reason, f"{self.path or 'body'}: {why}", self.index)

    def fields(self, value: Any, allowed: frozenset[str] | set[str]) -> Mapping[str, Any]:
        """``value`` as an object that has no other field than the ``allowed`` ones."""
        if not isinstance(value, dict):
            raise self.refuse("must be an object")
        for name in value:
            if name not in allowed:
                # The caller made the name up, so it is repeated only if it looks like one.
                shown = name if _FIELD.fullmatch(name) else "(a field)"
                raise (self / shown).refuse("not accepted by this door")
        return value


def _cache_mark(value: Any, at: _At) -> None:
    # No ttl: the price table does not know what an hour's cache costs.
    if at.fields(value, {"type"}).get("type") != "ephemeral":
        raise (at / "type").refuse('must be "ephemeral"')


def _text(value: Any, at: _At) -> bool:
    """Check a text or a list of text blocks. Has it a cache mark?"""
    if isinstance(value, str) and value:
        return False
    if not isinstance(value, list) or not value:
        raise at.refuse("must be a text or a list of text blocks, and not empty")
    marked = False
    for n, block in enumerate(value):
        here = at / n
        if isinstance(block, dict) and block.get("type") != "text":
            raise (here / "type").refuse('must be "text"')
        here.fields(block, {"type", "text", "cache_control"})
        if not isinstance(block.get("text"), str) or not block["text"]:
            raise (here / "text").refuse("must be a text that is not empty")
        if "cache_control" in block:
            _cache_mark(block["cache_control"], here / "cache_control")
            marked = True
    return marked


def _message(value: Any, at: _At) -> bool:
    """Check the one user message. Has it a cache mark?"""
    if not isinstance(value, list) or len(value) != 1:
        raise at.refuse("must hold exactly one message")
    message = (at / 0).fields(value[0], {"role", "content"})
    if message.get("role") != "user":
        raise (at / 0 / "role").refuse('must be "user"')
    return _text(message.get("content"), at / 0 / "content")


def _output_config(value: Any, at: _At) -> bool:
    """Check ``output_config``. Has it a schema?"""
    config = at.fields(value, {"effort", "format"})
    if "effort" in config and config["effort"] not in EFFORTS:
        raise (at / "effort").refuse(f"must be one of {', '.join(EFFORTS)}")
    if "format" not in config:
        return False
    form = (at / "format").fields(config["format"], {"type", "schema"})
    if form.get("type") != "json_schema":
        raise (at / "format" / "type").refuse('must be "json_schema"')
    if not isinstance(form.get("schema"), dict):
        raise (at / "format" / "schema").refuse("must be an object")
    return True


def _size(params: Mapping[str, Any], at: _At) -> int:
    """The bytes of the prompt as JSON: a token stands for at least one of them."""
    size = 0
    for name in (*_PROMPT, "stop_sequences"):
        if name not in params:
            continue
        try:
            data = json.dumps(params[name], ensure_ascii=False, allow_nan=False).encode()
        except (ValueError, RecursionError):  # half a character, NaN, nested too deep
            raise (at / name).refuse("cannot be written as JSON in UTF-8") from None
        size += len(data) if name in _PROMPT else 0
    return size


def _custom_ids(body: Mapping[str, Any], limits: BatchLimits) -> list[str]:
    """The names of the requests, after the check that each was declared shareable."""
    requests = body.get("requests")
    if not isinstance(requests, list) or not requests:
        raise _At("requests").refuse("must be a list that is not empty")
    if len(requests) > limits.max_requests:
        raise _At("requests").refuse(
            f"more than the {limits.max_requests} that one batch may hold", 413, "too-large"
        )
    ids: list[str] = []
    for i, request in enumerate(requests):
        at = _At(f"requests.{i}", i)
        name = at.fields(request, {"custom_id", "params"}).get("custom_id")
        if not isinstance(name, str) or not _CUSTOM_ID.fullmatch(name):
            raise (at / "custom_id").refuse("must be 1 to 64 of the characters A-Z a-z 0-9 _ -")
        if name in ids:
            raise (at / "custom_id").refuse("used twice in this batch")
        ids.append(name)

    declared = body.get("shareable")
    if not isinstance(declared, list):
        raise _At("shareable").refuse("must list every custom_id", 403, "shareable")
    for i, name in enumerate(ids):
        if name not in declared:
            at = _At(f"requests.{i}.custom_id", i)
            raise at.refuse("not declared in shareable", 403, "shareable")
    for n, name in enumerate(declared):
        if name not in ids or name in declared[:n]:
            why = "named twice" if name in ids else "names no request of this batch"
            raise _At(f"shareable.{n}").refuse(why, 403, "shareable")
    return ids


def check_batch(body: Any, limits: BatchLimits) -> CheckedBatch:
    """The requests of ``body`` as they may be sent (``shareable`` is not among them), with
    the most they can cost; :class:`BatchRefused` at the first fault."""
    ids = _custom_ids(_At().fields(body, {"requests", "shareable"}), limits)
    model: Any = None
    size = plain = cached = out = 0
    clean: list[dict[str, Any]] = []
    for i, name in enumerate(ids):
        at = _At(f"requests.{i}.params", i)
        params = at.fields(body["requests"][i].get("params"), _PARAMS)

        if not isinstance(params.get("model"), str):
            raise (at / "model").refuse("must be the name of a model")
        model = params["model"] if i == 0 else model
        if params["model"] != model:
            raise (at / "model").refuse("must be the same for the whole batch")
        if model not in limits.models:
            raise (at / "model").refuse("not a model of this door", 404, "model")

        most = params.get("max_tokens")
        if type(most) is not int or not 1 <= most <= limits.max_tokens:  # True is an int too
            raise (at / "max_tokens").refuse(f"must be a whole number, 1 to {limits.max_tokens}")

        marked = _message(params.get("messages"), at / "messages")
        if "system" in params:
            marked = _text(params["system"], at / "system") or marked
        if "cache_control" in params:
            _cache_mark(params["cache_control"], at / "cache_control")
            marked = True
        if "thinking" in params:
            thinking = params["thinking"]
            if isinstance(thinking, dict) and thinking.get("type") != "adaptive":
                raise (at / "thinking" / "type").refuse('must be "adaptive"')
            (at / "thinking").fields(thinking, {"type"})
        stops = params.get("stop_sequences", [])
        if not isinstance(stops, list) or not all(isinstance(s, str) for s in stops):
            raise (at / "stop_sequences").refuse("must be a list of texts")
        schema = "output_config" in params and _output_config(
            params["output_config"], at / "output_config"
        )

        own = _size(params, at)
        size += own
        if size > limits.max_input_bytes:
            why = f"with it the batch has more than {limits.max_input_bytes} bytes of input"
            raise at.refuse(why, 413, "too-large")
        tokens = own + REQUEST_OVERHEAD_TOKENS + (SCHEMA_OVERHEAD_TOKENS if schema else 0)
        if marked:
            cached += tokens
        else:
            plain += tokens
        out += most
        clean.append({"custom_id": name, "params": dict(params)})
    return CheckedBatch(clean, model, size, plain, cached, out)


__all__ = ["BatchLimits", "BatchRefused", "CheckedBatch", "check_batch"]

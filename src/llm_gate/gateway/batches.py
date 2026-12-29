# SPDX-License-Identifier: AGPL-3.0-or-later
"""Message Batches through the gateway: submit, status, results, cancel, and what they cost.
Without HTTP; the routes are in :mod:`.batch_door`.

A submit goes: check and privacy (:mod:`.batch_privacy`) → was this key used before → is a
batch of the purpose still open → reserve the worst case → write down ``submitting`` →
send, once → write down the provider's id → book the worst case. A batch that the provider
refused, or that was never sent, costs nothing and frees its key. When the answer was lost
(a timeout, a cut connection, a 5xx) the batch may exist and may be paid: its worst case
stays booked and its key never sends again.

A batch that has ended is **settled** the first time the gateway sees it, whoever asks: at
a status call, at the next submit, or when the gateway starts. The gateway then reads the
results itself, adds up their ``usage`` and corrects the booking once. If that sum is not
beyond doubt, the worst case stays and a look five minutes later tries again. Results are
never kept.
"""

from __future__ import annotations

import json
import logging
import math
import re
import secrets
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from llm_gate.gateway.batch_check import BatchLimits
from llm_gate.gateway.batch_privacy import check_leaving
from llm_gate.gateway.batch_state import (
    ENDED,
    KEEP_DAYS,
    OPEN,
    SETTLED,
    Batch,
    BatchConflict,
    BatchState,
    BatchStateError,
)
from llm_gate.gateway.cloud_code import MAX_HEADER, CloudCoder, CloudRefused, max_usd
from llm_gate.gateway.passthrough import Passthrough
from llm_gate.limits import amount, count
from llm_gate.routing.cloud_budget import DEFAULT_PRICES, CloudBudget, not_billed

log = logging.getLogger("llm_gate.gateway")

BATCHES_PATH = "/v1/messages/batches"
PURPOSE_HEADER = "X-LLM-Gate-Purpose"
KEY_HEADER = "X-LLM-Gate-Batch-Key"
TIMEOUT_S = 120.0  # well under the 15 minutes that a reservation lives
SETTLE_EVERY_S = 300.0  # so often are the results of a batch read to settle it
SWEEP_S = 3.0  # so long a submit waits for a look at the batches before it
# The start of an address, written in the plainest way: no user, no backslash.
_ORIGIN = re.compile(r"(https?)://(\[[0-9a-fA-F:.]+\]|[A-Za-z0-9.-]+)(?::(\d{1,5}))?(?=/|$)")
_ID = re.compile(r"[A-Za-z0-9_-]{1,128}")
_USAGE = (
    "input_tokens",
    "output_tokens",
    "cache_read_input_tokens",
    "cache_creation_input_tokens",
)
_COUNTS = ("processing", "succeeded", "errored", "canceled", "expired")
# What an answer may have of the provider's batch object; ``results_url`` is our own.
_SHOWN = (
    "id",
    "type",
    "processing_status",
    "request_counts",
    "created_at",
    "expires_at",
    "ended_at",
    "cancel_initiated_at",
    "archived_at",
)


class BatchError(Exception):
    """A request of the door that fails. ``reason``: one word for programs. ``again``: the
    very same request may simply be sent once more."""

    def __init__(self, status: int, reason: str, message: str, *, again: bool = False) -> None:
        super().__init__(message)
        self.status, self.reason, self.message, self.again = status, reason, message, again


def _conflict(exc: BatchConflict) -> BatchError:
    name = exc.batch.batch_id or "one whose id is not known"
    why = {
        "key-reused": f"this {KEY_HEADER} belongs to a batch with another body ({name})",
        "in-progress": "this very submit is under way; ask again in a minute",
        "unknown": "the answer to this submit was lost: the batch may exist and may be paid. "
        "It is not sent again; a new key sends a second one",
        "open-batch": f"the purpose {exc.batch.purpose!r} has a batch that has not ended ({name})",
    }
    return BatchError(409, exc.reason, why[exc.reason])


def _state_failed(exc: BatchStateError) -> BatchError:
    return BatchError(503, "state", f"the list of sent batches: {exc}")


def _kind(exc: BaseException) -> str:
    """What went wrong. Not the provider's own words: they may quote the request."""
    code = getattr(exc, "status_code", None)
    return f"{type(exc).__name__}{f' {code}' if code else ''}"


def _plain(obj: Any) -> dict[str, Any]:
    """An answer of the SDK as a dict, with the fields that the provider sent."""
    out = obj if isinstance(obj, dict) else obj.to_dict(mode="json")
    if not isinstance(out, dict):
        raise TypeError("not an object")
    return out


def _origin(url: Any) -> tuple[str, str, int] | None:
    """Scheme, host and port of an address; ``None`` when it has none, or is an odd one."""
    found = _ORIGIN.match(str(url))
    if found is None:
        return None
    scheme, host, port = found.groups()
    return scheme, host.lower(), int(port or (443 if scheme == "https" else 80))


def _refused(exc: Exception) -> bool:
    """Is it sure that a failed submit made no batch? Stricter than :func:`not_billed`, as
    one call may be the money of a whole night: a 5xx or a timeout leaves it open."""
    code = getattr(exc, "status_code", None)
    if isinstance(code, int):
        return 400 <= code < 500 and code != 408
    return not_billed(exc)


def _ledger_works(path: Path) -> bool:
    """A reservation that fails does not say why; this tells a full budget from a ledger
    that cannot be read and written."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        for file in (path, path.with_name(path.name + ".holds")):
            with file.open("a+", encoding="utf-8") as f:
                f.seek(0)
                for _ in f:
                    pass
    except (OSError, UnicodeDecodeError):
        return False
    return True


def _tokens(line: Mapping[str, Any]) -> dict[str, int] | None:
    """The ``usage`` of a succeeded result; ``None`` when it cannot be relied on."""
    message = line["result"].get("message")
    usage = message.get("usage") if isinstance(message, dict) else None
    if not isinstance(usage, dict):
        return None
    out: dict[str, int] = {}
    for name in _USAGE:
        n = usage.get(name)
        if n is None and name.startswith("cache_"):
            n = 0  # may be absent or null
        if type(n) is not int or n < 0:
            return None
        out[name] = n
    return out


class Batches:
    """The door's work. ``pt`` answers what is private. ``client``: the SDK client, for
    tests; built from ``ANTHROPIC_API_KEY`` otherwise."""

    def __init__(
        self,
        budget: CloudBudget | None,
        state: BatchState,
        pt: Passthrough,
        limits: BatchLimits,
        *,
        purposes: Sequence[str] = ("night",),
        client: Any = None,
    ) -> None:
        self.budget, self.state, self.pt, self.limits = budget, state, pt, limits
        self.purposes = tuple(purposes)
        # Only for its SDK client, which never repeats a call by itself.
        self._coder = CloudCoder(budget, client=client, timeout_s=TIMEOUT_S)
        self._submitting = threading.Lock()  # from the look at the state to its change
        self._settling = threading.Lock()
        self._sweep: threading.Thread | None = None
        self.clock: Callable[[], float] = time.monotonic
        self._tried: dict[str, float] = {}  # ref → when its results were last read to settle

    def start(self) -> None:
        """Once, before the first request, and only in a gateway that will serve."""
        settled = self.budget.is_settled if self.budget is not None else lambda ref: False
        try:
            for batch in self.state.recover(settled):
                log.warning(
                    "gateway: a batch of purpose %s was being sent when the gateway stopped; "
                    "it may be paid ($%.2f stay booked)",
                    batch.purpose,
                    batch.reserved_usd,
                )
        except BatchStateError as exc:
            log.error("gateway: %s: no batch is sent", exc)

    # -- the provider ----------------------------------------------------------------------

    def _provider(self) -> Any:
        try:
            return self._coder._sdk().messages.batches
        except CloudRefused as exc:
            raise BatchError(503, "config", str(exc)) from exc

    def _read(self, name: str, batch: Batch) -> Any:
        """Call the provider for a batch it has. A failure changed nothing."""
        call = getattr(self._provider(), name)
        try:
            return call(batch.batch_id)
        except Exception as exc:
            raise self._failed(exc) from exc

    @staticmethod
    def _failed(exc: Exception) -> BatchError:
        if getattr(exc, "status_code", None) == 404:
            return BatchError(404, "not-found", "the provider has no such batch any more")
        why = f"the provider did not answer as it should ({_kind(exc)})"
        return BatchError(502, "provider", why, again=True)

    def _known(self, batch_id: str) -> Batch:
        """The batch, if it was sent by this door: the key sees those of others too."""
        try:
            batch = self.state.by_id(batch_id)
        except BatchStateError as exc:
            raise _state_failed(exc) from exc
        if batch is None:
            raise BatchError(404, "not-found", "no batch with this id came through this door")
        return batch

    @staticmethod
    def _answer(batch: Batch, seen: Mapping[str, Any]) -> dict[str, Any]:
        """The batch for the client. The SDK sends its credentials to ``results_url``, so
        that must be an address of the gateway."""
        ended = seen.get("processing_status") == "ended"
        url = f"{BATCHES_PATH}/{batch.batch_id}/results" if ended else None
        return {k: seen[k] for k in _SHOWN if k in seen} | {"results_url": url}

    # -- submit ----------------------------------------------------------------------------

    def _asked(self, headers: Any) -> tuple[str, str]:
        """The purpose and the key of a submit."""
        if headers.get("anthropic-beta") is not None:
            raise BatchError(400, "shape", "anthropic-beta: not accepted by this door")
        purposes = headers.get_all(PURPOSE_HEADER) or []
        if len(purposes) != 1 or purposes[0] not in self.purposes:
            names = ", ".join(self.purposes)
            raise BatchError(400, "shape", f"{PURPOSE_HEADER} must be one of: {names}")
        keys = headers.get_all(KEY_HEADER) or []
        if len(keys) != 1:
            raise BatchError(400, "shape", f"{KEY_HEADER} is needed, exactly once")
        return purposes[0], keys[0]

    def _worst(self, headers: Any, purpose: str, model: str, usage: Any) -> float:
        """The most the batch can cost, if it may be sent at all as far as is known here."""
        b = self.budget
        if b is None:
            raise BatchError(503, "config", "no budget block in llm.yaml: cloud calls are off")
        if model not in DEFAULT_PRICES and model not in (b.prices or {}):
            raise BatchError(503, "config", f"budget.prices in llm.yaml has no price for {model}")
        limit = max_usd(headers)
        if limit is None and purpose not in b.daily_caps:
            raise BatchError(
                503,
                "config",
                f"no cap: set budget.daily_caps.{purpose} in llm.yaml, or send {MAX_HEADER}",
            )
        usd = b.cost(model, usage, batch=True)
        if limit is not None and usd > limit:
            raise self._too_dear(usd, limit, f"of {MAX_HEADER}")
        return usd

    @staticmethod
    def _too_dear(usd: float, allowed: float, whose: str) -> BatchError:
        most, may = math.ceil(usd * 100) / 100, math.floor(max(0.0, allowed) * 100 + 1e-6) / 100
        why = f"this batch may cost up to ${most:.2f}, over the ${may:.2f} {whose}"
        return BatchError(429, "budget", why)

    def _reserve(self, b: CloudBudget, purpose: str, model: str, usd: float, ref: str) -> str:
        if not _ledger_works(b.path):
            raise BatchError(503, "ledger", "the spend ledger cannot be read and written")
        hold = b.reserve(purpose, usd, book=model, ref=ref, batch=True)
        if hold is None:
            raise self._too_dear(usd, b.left(purpose), f"that {purpose!r} has left")
        return hold

    def submit(
        self,
        headers: Any,
        body: Any,
        *,
        owner: bool,
        trusted: bool,
        query_of: Callable[[Any], str],
    ) -> dict[str, Any]:
        """Send ``body`` once under its key and return the batch, or return the one that
        the key made earlier. :class:`BatchError` or :class:`.BatchRefused` otherwise."""
        checked = check_leaving(
            self.pt, headers, body, self.limits, owner=owner, trusted=trusted, query_of=query_of
        )
        purpose, key = self._asked(headers)
        try:
            if (stored := self._stored(key, body)) is not None:
                return self.status(stored.batch_id)
            usd = self._worst(headers, purpose, checked.model, checked.worst_case())
            provider = self._provider()
            self._settle_soon()  # an open batch may have ended by now
            with self._submitting:
                if (stored := self._stored(key, body)) is None:
                    batch, hold = self._begin(key, body, purpose, checked.model, usd)
            if stored is not None:
                return self.status(stored.batch_id)
            batch, seen = self._send(provider, batch, hold, checked.requests)
        except BatchConflict as exc:
            raise _conflict(exc) from exc
        except BatchStateError as exc:
            raise _state_failed(exc) from exc
        return self._answer(batch, seen)

    def _stored(self, key: str, body: Any) -> Batch | None:
        try:
            return self.state.find(key, body)
        except ValueError as exc:
            raise BatchError(400, "shape", f"{KEY_HEADER}: {exc}") from exc

    def _begin(
        self, key: str, body: Any, purpose: str, model: str, usd: float
    ) -> tuple[Batch, str]:
        """Set the money aside and write down that the batch is about to be sent."""
        for other in self.state.batches():
            if other.blocks(purpose, self.state.clock()):
                raise BatchConflict("open-batch", other)  # said before the money it holds
        assert self.budget is not None
        ref = secrets.token_hex(8)
        hold = self._reserve(self.budget, purpose, model, usd, ref)
        try:
            batch, fresh = self.state.begin(
                key,
                body,
                ref=ref,
                purpose=purpose,
                model=model,
                requests=len(body["requests"]),
                reserved_usd=round(usd, 6),
            )
            if not fresh:  # another process on the same file was faster
                raise BatchConflict("in-progress", batch)
        except BaseException:
            self.budget.release(hold)
            raise
        return batch, hold

    def _send(
        self, provider: Any, batch: Batch, hold: str, requests: list[dict[str, Any]]
    ) -> tuple[Batch, dict[str, Any]]:
        """The one call that costs money."""
        assert self.budget is not None
        try:
            seen = _plain(provider.create(requests=requests))
            batch_id = seen.get("id")
            if not isinstance(batch_id, str) or not _ID.fullmatch(batch_id):
                raise ValueError("no id of a batch")
        except BaseException as exc:
            if isinstance(exc, Exception) and _refused(exc):
                self._free(self.budget, batch, hold)
                why = f"the provider did not take the batch ({_kind(exc)}); nothing was spent"
                raise BatchError(502, "provider", why) from exc
            self.budget.charge(hold)
            try:
                batch = self.state.unclear(batch.ref)
            except ValueError as gone:
                log.error("gateway: %s: the list of sent batches was changed meanwhile", gone)
            log.error(
                "gateway: the answer to a batch was lost (%s); $%.2f stay booked",
                _kind(exc),
                batch.reserved_usd,
            )
            if not isinstance(exc, Exception):
                raise
            raise BatchConflict("unknown", batch) from exc
        try:
            return self.state.opened(batch.ref, batch_id), seen
        except (BatchStateError, ValueError) as exc:
            # Paid, and nobody can ask for it here: the log is the only trace of its id.
            log.error("gateway: batch %s was sent, but could not be written down", batch_id)
            why = f"the batch was sent and is paid, but could not be written down: {exc}"
            raise BatchError(503, "state", why) from exc
        finally:
            self.budget.charge(hold)

    def _free(self, budget: CloudBudget, batch: Batch, hold: str) -> None:
        """The provider refused the batch: give back its key and its money. If the key
        cannot be freed, also not at a second try, the ledger says that the batch cost
        nothing, and the next start (:meth:`start`) frees the key by that."""
        failed: BatchStateError | None = None
        for _ in range(2):
            try:
                self.state.refused(batch.ref)
            except BatchStateError as exc:
                failed = exc
                continue
            except ValueError:
                pass  # it is not in the list any more
            budget.release(hold)
            return
        budget.settle(batch.ref, batch.purpose, batch.model, {})
        why = (
            f"the provider refused the batch and nothing was spent, but its key is taken ({failed})"
        )
        raise BatchError(503, "state", f"{why}; a restart of the gateway frees it") from failed

    # -- status and settling ---------------------------------------------------------------

    def status(self, batch_id: str) -> dict[str, Any]:
        batch = self._known(batch_id)
        return self._answer(batch, self._look(batch))

    def _look(self, batch: Batch, name: str = "retrieve") -> dict[str, Any]:
        """The batch as the provider has it now (after ``name``); settled if it has ended."""
        try:
            seen = _plain(self._read(name, batch))
        except (AttributeError, TypeError) as exc:
            raise self._failed(exc) from exc
        if seen.get("processing_status") == "ended" and batch.state != SETTLED:
            self._settle(batch.ref, seen)
        return seen

    def _settle_soon(self) -> None:
        """:meth:`settle_open` in the background, with a moment for it to finish."""
        with self._submitting:
            if self._sweep is None or not self._sweep.is_alive():
                self._sweep = threading.Thread(target=self.settle_open, daemon=True)
                self._sweep.start()
            sweep = self._sweep
        sweep.join(SWEEP_S)

    def _resting(self, ref: str) -> bool:
        """Were the results of this batch read to settle it a moment ago, in vain?"""
        tried = self._tried.get(ref)
        return tried is not None and self.clock() - tried < SETTLE_EVERY_S

    def settle_open(self) -> None:
        """Look at every batch that is not settled. Failures wait for the next time."""
        try:
            waiting = [
                b
                for b in self.state.batches()
                if b.state == OPEN or (b.state == ENDED and not self._resting(b.ref))
            ]
        except BatchStateError as exc:
            log.error("gateway: %s", exc)
            return
        for batch in waiting:
            try:
                self._look(batch)
            except BatchError as exc:
                log.warning("gateway: batch %s: %s", batch.batch_id, exc)

    def _settle(self, ref: str, seen: Mapping[str, Any]) -> None:
        """Correct the booking of an ended batch, or leave it for the next look."""
        if not self._settling.acquire(blocking=False):
            return  # another request is at it
        try:
            batch = next((b for b in self.state.batches() if b.ref == ref), None)
            if batch is None or batch.state not in (OPEN, ENDED):
                return
            if batch.state == OPEN:
                batch = self.state.ended(ref)
            if self._resting(ref):
                return
            self._tried[ref] = self.clock()
            usage = self._usage(batch, seen)
            if usage is None or self.budget is None:
                log.warning("gateway: batch %s: its cost is not clear yet", batch.batch_id)
                return
            usd = self.budget.settle(ref, batch.purpose, batch.model, usage)
            if usd is None:
                log.warning("gateway: batch %s: the ledger cannot be written", batch.batch_id)
                return
            self.state.settled(ref, usd)
            del self._tried[ref]
            log.info(
                "gateway: batch %s settled at $%.4f ($%.4f were booked)",
                batch.batch_id,
                usd,
                batch.reserved_usd,
            )
        except (BatchError, BatchStateError, ValueError) as exc:
            log.warning("gateway: a batch could not be settled yet: %s", exc)
        finally:
            self._settling.release()

    def _usage(self, batch: Batch, seen: Mapping[str, Any]) -> dict[str, int] | None:
        """What the results of ``batch`` used, added up; ``None`` when one is missing."""
        counts = seen.get("request_counts")
        total = dict.fromkeys(_USAGE, 0)
        if not isinstance(counts, dict):
            return None
        numbers = [counts.get(k, 0) for k in _COUNTS]
        if not all(type(n) is int for n in numbers) or sum(numbers) != batch.requests:
            return None
        succeeded = counts.get("succeeded", 0)
        if succeeded == 0:
            return total
        found = 0
        for line in self._lines(batch, seen):
            if line["result"].get("type") != "succeeded":
                continue
            if (used := _tokens(line)) is None:
                return None
            found += 1
            total = {k: n + used[k] for k, n in total.items()}
        return total if found == succeeded else None

    # -- results and cancel ----------------------------------------------------------------

    def _lines(self, batch: Batch, seen: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
        """The results. The SDK takes the provider key to the address in ``results_url``,
        so that must be the provider's own."""
        url = seen.get("results_url")
        home = _origin(self._coder._sdk().base_url)
        if not isinstance(url, str) or home is None or _origin(url) != home:
            log.error("gateway: batch %s: its results are not at the provider", batch.batch_id)
            raise BatchError(502, "provider", "the results are not at the provider's address")
        rows = self._read("results", batch)
        try:
            for row in rows:
                line = _plain(row)
                if not isinstance(line.get("result"), dict):
                    raise TypeError("a line without a result")
                yield line
        except Exception as exc:
            raise self._failed(exc) from exc

    def results(self, batch_id: str) -> Iterator[bytes]:
        """The result lines, passed on as they come; :class:`BatchError` before the first
        one when there are none yet."""
        batch = self._known(batch_id)
        seen = self._look(batch)
        if seen.get("processing_status") != "ended":
            raise BatchError(
                409, "not-ended", "the batch has not ended: there are no results yet, ask later"
            )
        lines = self._lines(batch, seen)
        first = next(lines, None)

        def written() -> Iterator[bytes]:
            line = first
            while line is not None:
                yield json.dumps(line).encode() + b"\n"
                line = next(lines, None)

        return written()

    def cancel(self, batch_id: str) -> dict[str, Any]:
        """Ask the provider to stop. What had finished is billed; the batch still has to end."""
        batch = self._known(batch_id)
        try:
            return self._answer(batch, self._look(batch, "cancel"))
        except BatchError as exc:
            code = getattr(exc.__cause__, "status_code", None)
            if exc.reason != "provider" or not isinstance(code, int) or code >= 500:
                raise
            return self.status(batch_id)  # refused: it has probably ended


# -- configuration ---------------------------------------------------------------------------


def from_config(
    cfg: Mapping[str, Any] | None, budget: CloudBudget | None, pt: Passthrough
) -> Batches | None:
    """``llm.yaml gateway.batch``; ``None`` while it is switched off. :class:`ValueError`
    names a setting that cannot be used."""
    if cfg is not None and not isinstance(cfg, Mapping):
        raise ValueError("gateway.batch must be a mapping, such as {enabled: true}")
    c = dict(cfg or {})
    if (on := c.pop("enabled", False)) is not True:
        if on is not False:
            raise ValueError("gateway.batch.enabled must be true or false")
        return None

    def names(key: str, default: Sequence[str]) -> tuple[str, ...]:
        value = c.pop(key, None)
        value = list(default) if value is None else value
        if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
            raise ValueError(f"gateway.batch.{key} must be a list of names")
        return tuple(value)

    def number(key: str, default: int) -> int:
        n = count(c.pop(key, default), f"gateway.batch.{key}")
        if n < 1:
            raise ValueError(f"gateway.batch.{key} must be 1 or more")
        return n

    limits = BatchLimits(
        models=names("models", ()),
        max_requests=number("max_requests", BatchLimits.max_requests),
        max_tokens=number("max_tokens", BatchLimits.max_tokens),
        max_input_bytes=number("max_input_bytes", BatchLimits.max_input_bytes),
    )
    purposes = names("purposes", ("night",))
    if not purposes:
        raise ValueError("gateway.batch.purposes must name at least one purpose")
    keep_days = amount(c.pop("keep_days", KEEP_DAYS), "gateway.batch.keep_days")
    if keep_days < 1:  # a key must be known longer than its night
        raise ValueError("gateway.batch.keep_days must be 1 or more")
    if c:
        raise ValueError(f"gateway.batch.{next(iter(c))}: no such setting")
    known = DEFAULT_PRICES if budget is None else {**DEFAULT_PRICES, **(budget.prices or {})}
    for model in limits.models:
        if model not in known:
            raise ValueError(f"gateway.batch.models: no price for {model} (budget.prices)")
    return Batches(budget, BatchState(keep_days=keep_days), pt, limits, purposes=purposes)


__all__ = [
    "BATCHES_PATH",
    "KEY_HEADER",
    "PURPOSE_HEADER",
    "BatchError",
    "Batches",
    "from_config",
]

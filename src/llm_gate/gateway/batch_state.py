# SPDX-License-Identifier: AGPL-3.0-or-later
"""The batches this gateway has sent, in one small file (``<state>/gateway/batches.json``).

It answers three questions, also after a restart: was this key used before, and for which
batch; is a batch of this purpose still open; is this id of the provider one of ours.

::

    submitting → open → ended → settled
         │  └→ (removed: refused by the provider, nothing spent)
         └→ unknown

``submitting`` is written before the call to the provider. An entry left in it by a process
that died becomes ``unknown`` (:meth:`BatchState.recover`): the batch may exist and may be
paid, so its key never sends again. If the process is alive after all (a second gateway was
started on the same file), it still writes down what became of its batch.

The file is changed under a lock and replaced as a whole. It holds no text and no
``custom_id``, only a salted hash of the body. One that cannot be read or written raises
:class:`BatchStateError`, and then nothing may be sent: a repeated submit would not be
recognised. Only storage is here; money and the provider are the caller's part.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import re
import secrets
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

from llm_gate.paths import state_root

SUBMITTING, OPEN, ENDED, SETTLED, UNKNOWN = "submitting", "open", "ended", "settled", "unknown"
STATES = frozenset({SUBMITTING, OPEN, ENDED, SETTLED, UNKNOWN})
VERSION = 1
KEEP_DAYS = 30.0
BLOCK_S = 48 * 3600.0  # a batch expires after 24 hours; one that seems open longer is lost
_LAST_S = 32_503_680_000.0  # the year 3000: no time that a clock gave is later
RESULT_DAYS = 29.0  # so long the provider keeps the results: the last chance to settle
_DAY_S = 86400.0
_KEY = re.compile(r"[A-Za-z0-9_-]{8,64}")


class BatchStateError(OSError):
    """The state file cannot be read or written, so no batch may be sent."""


@dataclass(frozen=True)
class Batch:
    ref: str  # our own id, also in the ledger
    key: str
    body: str  # salted hash
    purpose: str
    model: str
    requests: int
    reserved_usd: float
    submitted_at: float  # seconds since the epoch
    state: str = SUBMITTING
    batch_id: str = ""  # the provider's
    settled_usd: float | None = None

    def blocks(self, purpose: str, now: float) -> bool:
        """Does it keep a second batch of ``purpose`` from being sent?"""
        under_way = self.state in (SUBMITTING, OPEN) and now - self.submitted_at < BLOCK_S
        return under_way and self.purpose == purpose


class BatchConflict(Exception):
    """This submit may not go out. ``reason``: ``key-reused`` (the key belongs to another
    body), ``in-progress`` (the same submit is under way), ``unknown`` (its answer was lost,
    it may be paid) or ``open-batch`` (the purpose has one). ``batch``: the one in the way."""

    def __init__(self, reason: str, batch: Batch) -> None:
        super().__init__(reason)
        self.reason, self.batch = reason, batch


@dataclass
class _File:
    salt: str
    batches: list[Batch]


def default_path() -> Path:
    return state_root() / "gateway" / "batches.json"


def _number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _batch(row: Any) -> Batch:
    """A row of the file; :class:`ValueError` or :class:`TypeError` for a damaged one."""
    batch = Batch(**row)
    texts = (batch.ref, batch.key, batch.body, batch.purpose, batch.model, batch.batch_id)
    if not (
        all(isinstance(t, str) for t in texts)
        and type(batch.requests) is int
        and _number(batch.reserved_usd)
        and _number(batch.submitted_at)
        and 0 <= batch.submitted_at < _LAST_S
        and batch.state in STATES
        and (batch.settled_usd is None or _number(batch.settled_usd))
    ):
        raise ValueError("a damaged entry")
    return batch


class BatchState:
    def __init__(
        self,
        path: Path | None = None,
        *,
        keep_days: float = KEEP_DAYS,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.path, self.keep_days, self.clock = path or default_path(), keep_days, clock

    # -- the file --------------------------------------------------------------------------

    def _kept(self, batch: Batch) -> bool:
        done = batch.state in (SETTLED, UNKNOWN)
        days = self.keep_days if done else max(self.keep_days, RESULT_DAYS)
        return self.clock() - batch.submitted_at <= days * _DAY_S

    def _read(self) -> _File:
        """What the file says now, without the entries that are too old."""
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            if data["version"] != VERSION or not isinstance(data["batches"], list):
                raise ValueError("not a file of this version")
            bytes.fromhex(data["salt"])
            batches = [_batch(row) for row in data["batches"]]
        except FileNotFoundError:
            return _File(secrets.token_hex(16), [])
        except OSError as exc:
            raise BatchStateError(f"{self.path.name} cannot be read") from exc
        except (ValueError, TypeError, KeyError, RecursionError) as exc:
            raise BatchStateError(f"{self.path.name} is damaged") from exc
        return _File(data["salt"], [b for b in batches if self._kept(b)])

    def _write(self, file: _File) -> None:
        """As a whole or not at all, also through a crash."""
        data = {
            "version": VERSION,
            "salt": file.salt,
            # Checked here too: what could not be read back must not get in.
            "batches": [asdict(_batch(asdict(b))) for b in file.batches],
        }
        part = self.path.with_name(f".{self.path.name}.tmp")  # one writer: we hold the lock
        fd = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with open(fd, "w", encoding="utf-8") as f:
            json.dump(data, f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(part, self.path)
        folder = os.open(self.path.parent, os.O_RDONLY)
        try:
            os.fsync(folder)  # the new name too: "submitting" must outlive a power cut
        finally:
            os.close(folder)

    @contextmanager
    def _changed(self) -> Iterator[_File]:
        """The file, to be changed under the lock; saved when the block ends well."""
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            lock = os.open(
                self.path.with_name(f".{self.path.name}.lock"), os.O_RDWR | os.O_CREAT, 0o600
            )
            try:
                fcntl.flock(lock, fcntl.LOCK_EX)
                file = self._read()
                yield file
                self._write(file)
            finally:
                os.close(lock)
        except BatchStateError:
            raise
        except OSError as exc:
            raise BatchStateError(f"{self.path.name} cannot be written") from exc

    # -- a submit --------------------------------------------------------------------------

    @staticmethod
    def _hash(salt: str, body: Any) -> str:
        text = json.dumps(body, sort_keys=True, separators=(",", ":"))
        return hashlib.blake2b(text.encode(), key=bytes.fromhex(salt), digest_size=32).hexdigest()

    def _stored(self, file: _File, key: str, body: Any) -> Batch | None:
        if not _KEY.fullmatch(key):
            raise ValueError("the batch key must be 8 to 64 of the characters A-Z a-z 0-9 _ -")
        batch = next((b for b in file.batches if b.key == key), None)
        if batch is None:
            return None
        if batch.body != self._hash(file.salt, body):
            raise BatchConflict("key-reused", batch)
        if batch.state in (SUBMITTING, UNKNOWN):
            raise BatchConflict("unknown" if batch.state == UNKNOWN else "in-progress", batch)
        return batch

    def find(self, key: str, body: Any) -> Batch | None:
        """The batch that this very submit made earlier; ``None`` when the key is new;
        :class:`BatchConflict` when the key cannot be used for ``body``. Changes nothing:
        for a look before money is reserved. :meth:`begin` asks again."""
        return self._stored(self._read(), key, body)

    def begin(
        self,
        key: str,
        body: Any,
        *,
        ref: str,
        purpose: str,
        model: str,
        requests: int,
        reserved_usd: float,
    ) -> tuple[Batch, bool]:
        """Take the right to submit ``body`` under ``key``. ``(batch, True)``: written down
        as ``submitting``, and this caller alone sends it. ``(batch, False)``: it was sent
        before. :class:`BatchConflict`: neither."""
        with self._changed() as file:
            if (stored := self._stored(file, key, body)) is not None:
                return stored, False
            for b in file.batches:
                if b.blocks(purpose, self.clock()):
                    raise BatchConflict("open-batch", b)
            batch = Batch(
                ref=ref,
                key=key,
                body=self._hash(file.salt, body),
                purpose=purpose,
                model=model,
                requests=requests,
                reserved_usd=reserved_usd,
                submitted_at=self.clock(),
            )
            file.batches.append(batch)
        return batch, True

    # -- the steps after it ----------------------------------------------------------------

    def _step(self, ref: str, *before: str, **changes: Any) -> Batch:
        """Change the batch ``ref``, which must be in one of the states ``before``; without
        ``changes`` it is removed."""
        with self._changed() as file:
            for n, batch in enumerate(file.batches):
                if batch.ref != ref:
                    continue
                if batch.state not in before:
                    raise ValueError(f"the batch is {batch.state}, not {before[0]}")
                new = replace(batch, **changes)
                file.batches[n : n + 1] = [new] if changes else []
                return new
            raise ValueError("no such batch")

    def opened(self, ref: str, batch_id: str) -> Batch:
        """The provider took it."""
        return self._step(ref, SUBMITTING, UNKNOWN, state=OPEN, batch_id=batch_id)

    def refused(self, ref: str) -> None:
        """The provider refused it, or it was never sent: the key is free again."""
        self._step(ref, SUBMITTING, UNKNOWN)

    def unclear(self, ref: str) -> Batch:
        """The answer to the submit was lost: the batch may exist and may be paid."""
        return self._step(ref, SUBMITTING, UNKNOWN, state=UNKNOWN)

    def ended(self, ref: str) -> Batch:
        return self._step(ref, OPEN, state=ENDED)

    def settled(self, ref: str, usd: float) -> Batch:
        """Its real cost is in the ledger."""
        return self._step(ref, ENDED, state=SETTLED, settled_usd=usd)

    def recover(self, unpaid: Callable[[str], bool] = lambda ref: False) -> list[Batch]:
        """Once, when the gateway starts and before it takes a request: what an earlier
        process left in ``submitting`` is ``unknown`` from now on. Returns those.
        ``unpaid`` says of a ``ref`` that the provider surely refused that batch: such an
        entry is removed, and its key is free."""
        if not any(b.state == SUBMITTING for b in self._read().batches):
            return []
        with self._changed() as file:
            free = [b.ref for b in file.batches if b.state == SUBMITTING and unpaid(b.ref)]
            file.batches = [b for b in file.batches if b.ref not in free]
            cut = [b.ref for b in file.batches if b.state == SUBMITTING]
            file.batches = [replace(b, state=UNKNOWN) if b.ref in cut else b for b in file.batches]
            return [b for b in file.batches if b.ref in cut]

    # -- reading ---------------------------------------------------------------------------

    def batches(self) -> list[Batch]:
        """All that are remembered, the oldest first."""
        return self._read().batches

    def by_id(self, batch_id: str) -> Batch | None:
        """The batch with the provider's ``batch_id``, if it came through this gateway."""
        return next((b for b in self.batches() if batch_id and b.batch_id == batch_id), None)


__all__ = ["Batch", "BatchConflict", "BatchState", "BatchStateError", "default_path"]

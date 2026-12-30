# SPDX-License-Identifier: AGPL-3.0-or-later
"""The person's words on the patches and generators of ``llm-gate add``: what each yes and each no was
said to. A run that goes on looks here first (docs/NEW-PROJECT.md §9)."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import date
from typing import Any

from llm_gate.agent.owned import TreeGenerator

#: The kinds of entries.
PATCH, GENERATOR = "patch", "generator"
#: What an entry does. The other fields are its id and its reasons.
_ACTS = {
    PATCH: ("service", "files", "change", "installs_app"),
    GENERATOR: ("command", "cwd", "check", "owns", "owns_files", "scratch", "when", "network"),
}
#: Texts in which more spaces are the same thing.
_SPACED = ("command", "check", "change")


def row_of(entry: Any) -> dict[str, Any]:
    """The entry without the word on it."""
    row = entry.as_dict() if isinstance(entry, TreeGenerator) else asdict(entry)
    return {k: v for k, v in row.items() if k != "approved"}


def mark_of(row: dict[str, Any]) -> str:
    said = json.dumps(row, sort_keys=True)
    return hashlib.sha256(said.encode("utf-8", "surrogatepass")).hexdigest()


def act_of(kind: str, row: Mapping[str, Any]) -> str:
    """The fields of an entry that do something, however they are ordered."""
    out = {}
    for k in _ACTS[kind]:
        v = row.get(k)
        out[k] = (
            sorted(set(v))
            if isinstance(v, list)
            else " ".join(v.split())
            if k in _SPACED and isinstance(v, str)
            else v
        )
    return json.dumps(out, sort_keys=True)


def rows_problem(rows: Any) -> str:
    """What is wrong with stored rows; ``""`` = nothing."""
    if not isinstance(rows, list):
        return "words is no list"
    for n, r in enumerate(rows, 1):
        if not (
            isinstance(r, dict)
            and r.get("kind") in _ACTS
            and isinstance(r.get("entry"), dict)
            and all(isinstance(r.get(k), str) for k in ("id", "mark", "when"))
            and "approved" in r
            and (r["approved"] is None or isinstance(r["approved"], bool))
            and r["mark"] == mark_of(r["entry"])
            and r["entry"].get("id") == r["id"]
        ):
            return f"the word {n} cannot be read"
    return ""


@dataclass
class Words:
    """Rows of ``kind``, ``id``, ``mark`` (the digest of the entry), ``entry``, ``approved`` (``None`` =
    nobody was asked) and ``when``, the oldest first; ``pass_env`` has the variables that the
    person was told a generator gets. ``keep`` is told after each change."""

    rows: list[dict[str, Any]] = field(default_factory=list)
    keep: Callable[[list[dict[str, Any]]], None] = lambda _rows: None

    def add(
        self,
        kind: str,
        entry: Any,
        approved: bool | None,
        when: str | None = None,
        pass_env: Sequence[str] = (),
    ) -> None:
        row = row_of(entry)
        mark = mark_of(row)
        if when is None:  # the day of the word, not of the run that found it again
            had = self.same(kind, entry)
            again = had is not None and had["approved"] == approved
            when = had["when"] if had and again else date.today().isoformat()
        self.rows = [r for r in self.rows if (r["kind"], r["mark"]) != (kind, mark)]
        self.rows.append(
            {"kind": kind, "id": entry.id, "mark": mark, "entry": row, "approved": approved}
            | {"when": when}
            | ({"pass_env": list(pass_env)} if pass_env else {})
        )
        self.keep(self.rows)

    def last(self, kind: str, entry: Any) -> dict[str, Any] | None:
        """The last row with the entry's id: what the entry is compared with."""
        mine = (r for r in reversed(self.rows) if (r["kind"], r["id"]) == (kind, entry.id))
        return next(mine, None)

    def same(self, kind: str, entry: Any) -> dict[str, Any] | None:
        """What was said to this entry. A no to the same act wins (:func:`act_of`), whatever its id
        and its reasons are, until there is a later yes to that act; else the last row with its id
        counts, when it is of this very entry."""
        act = act_of(kind, row_of(entry))
        said: Iterator[dict[str, Any]] = (
            r
            for r in reversed(self.rows)
            if r["kind"] == kind and r["approved"] is not None and act_of(kind, r["entry"]) == act
        )
        if (word := next(said, None)) and word["approved"] is False:
            return word
        last = self.last(kind, entry)
        return last if last and last["mark"] == mark_of(row_of(entry)) else None

    def has(self, kind: str, entry: Any) -> bool:
        """Is there a row of this very entry?"""
        mark = mark_of(row_of(entry))
        return any((r["kind"], r["mark"]) == (kind, mark) for r in self.rows)

    def knows(self, kind: str, entry: Any) -> bool:
        return self.has(kind, entry) or self.same(kind, entry) is not None

    def forget(self, about: Callable[[dict[str, Any]], bool]) -> None:
        self.rows = [r for r in self.rows if not about(r)]


__all__ = ["GENERATOR", "PATCH", "Words", "act_of", "mark_of", "row_of", "rows_problem"]

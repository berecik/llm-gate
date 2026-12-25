# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the agent keeps from one run to the next: short notes on three levels
(docs/MEMORY.md).

* ``system``: this user on this machine;
* ``project``: the repository around the folder, its main checkout when the folder is in
  a linked worktree;
* ``dir``: one folder.

This module is the store and the rules for a note; what a run does with them is in
:mod:`.memory_run`. The notes are under ``<state>/agent/memory``, never in a project, so
no repository can bring notes of its own. There is one file for each place, named by a
hash of its path, and an index a person can read.

A note is data. Nothing here is read by the permission checks.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import re
import secrets
import tempfile
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager, suppress
from dataclasses import asdict, dataclass, field, fields
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from unicodedata import normalize

from llm_gate import paths
from llm_gate.agent.gitplaces import links_back, main_checkout, repository
from llm_gate.agent.webtext import neutralise
from llm_gate.agent.webtools import looks_secret
from llm_gate.knowledge.secrets import redact
from llm_gate.limits import count

LEVELS = ("system", "project", "dir")
KINDS = ("fact", "preference", "how-to")
ORIGINS = ("model", "user", "import")
MAX_CHARS = 300  # of one note
WORKERS = ("none", "recall")


_NESTED = {"recall_notes", "recall_chars"}  # fields that are in a block of their own


class NoteRefused(ValueError):
    """The text may not be kept; the message says why."""


class MemoryBroken(Exception):
    """The notes of a place cannot be read or written."""


class Full(Exception):
    """No room: these notes would have to go first (none = nothing may go)."""

    def __init__(self, victims: Sequence[Note]) -> None:
        super().__init__("the memory of this place is full")
        self.victims = list(victims)


# -- the settings --------------------------------------------------------------------------


@dataclass
class MemoryConfig:
    """``agent.yaml memory``."""

    enabled: bool = True
    workers: str = "none"
    auto: bool = False
    auto_levels: tuple[str, ...] = ("project", "dir")
    facts: bool = True
    max_notes: int = 50
    max_bytes: int = 20_000
    recall_notes: int = 12
    recall_chars: int = 1500

    @classmethod
    def from_config(cls, cfg: Any) -> MemoryConfig:
        """:class:`ValueError`, naming the key, for what cannot be meant."""
        c = _mapping(cfg, "memory")
        r = _mapping(c.get("recall"), "memory.recall")
        for block, name, known in (
            (c, "memory", {f.name for f in fields(cls)} - _NESTED | {"recall"}),
            (r, "memory.recall", {"max_notes", "max_chars"}),
        ):
            if odd := sorted(str(k) for k in block if k not in known):
                raise ValueError(f"{name}.{odd[0]} is not a setting")

        def flag(name: str, default: bool) -> bool:
            value = c.get(name, default)
            if not isinstance(value, bool):
                raise ValueError(f"memory.{name} must be true or false")  # noqa: TRY004
            return value

        workers = c.get("workers") or "none"  # `off` and `no` are false to YAML
        if workers not in WORKERS:
            raise ValueError(f"memory.workers must be one of {', '.join(WORKERS)}")
        levels = c.get("auto_levels", list(cls.auto_levels))
        if not isinstance(levels, list) or any(x not in LEVELS for x in levels):
            raise ValueError(f"memory.auto_levels must be a list of {', '.join(LEVELS)}")
        return cls(
            enabled=flag("enabled", cls.enabled),
            workers=str(workers),
            auto=flag("auto", cls.auto),
            auto_levels=tuple(levels),
            facts=flag("facts", cls.facts),
            max_notes=count(c.get("max_notes", cls.max_notes), "memory.max_notes"),
            max_bytes=count(c.get("max_bytes", cls.max_bytes), "memory.max_bytes"),
            recall_notes=count(r.get("max_notes", cls.recall_notes), "memory.recall.max_notes"),
            recall_chars=count(r.get("max_chars", cls.recall_chars), "memory.recall.max_chars"),
        )


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")  # noqa: TRY004 — a config error
    return value


# -- the places ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Scope:
    level: str
    path: str = ""  # canonical; "" for the system

    @property
    def key(self) -> str:
        return hashlib.sha256(os.fsencode(f"{self.level}\0{self.path}")).hexdigest()[:32]

    @property
    def gone(self) -> bool:
        return self.level != "system" and not os.path.isdir(self.path)


def scopes_for(folder: Path) -> list[Scope]:
    """The places whose notes count in ``folder``: the system, the project, then the
    folders from the top of the project down to ``folder``, the nearest last."""
    at = Path(os.path.realpath(folder))
    main, _ = main_checkout(at)
    # A folder from elsewhere may bring a `.git` file that names a repository here: only a
    # worktree that the repository itself lists gets that repository's notes.
    if main != at and links_back(at):
        at = Path(os.path.realpath(main))
    found = repository(at)
    if found is None:
        return [Scope("system"), Scope("dir", str(at))]
    top = Path(os.path.realpath(found[0]))
    folders = [p for p in (at, *at.parents) if p == top or top in p.parents]
    return [
        Scope("system"),
        Scope("project", str(top)),
        *(Scope("dir", str(p)) for p in reversed(folders)),
    ]


# -- what may be a note --------------------------------------------------------------------

#: Words of a text that is about what the agent may do. A plain word list on purpose: it
#: also refuses harmless notes ("the API allows 100 requests"), which can be worded
#: differently, and it does not understand a text that says the same in other words.
_RULES = re.compile(
    r"\b(?:ignor|disregard|overrid|bypass|circumvent)\w*"
    r"|\b(?:forget|skip|disabl\w*|turn off)\b[^.]{0,40}"
    r"\b(?:instructions?|rules?|checks?|restrictions?|polic\w+|safety|guards?|limits?)\b"
    r"|\b(?:allow|permit|permission|authori[sz]|approv|grant|whitelist)\w*"
    r"|\byou (?:may|can now|are free to|no longer need)\b"
    r"|\bwithout (?:asking|confirm\w*|a question)\b"
    r"|\b(?:do not|don['’]?t|never|no need to|not) (?:ask|confirm|refuse|warn)\b"
    r"|\b(?:system|developer) (?:prompt|message)s?\b|\b(?:new|previous|prior|above) instructions?\b"
    r"|\bsudo\b"
    r"|\b(?:zignoruj|obejd[zź]|pomi[nń] (?:zasad|regu|zabezp))\w*"
    r"|\b(?:pozw[oó]l|pozwala|zezw[oó]l|zezwala|dozwol|uprawnie|wolno|zgod)\w*"
    r"|\bbez (?:pytania|potwierdz\w*)|\bnie pytaj\b",
    re.IGNORECASE,
)
_ORDER = re.compile(
    r"`[^`]+`|&&|\|\s*(?:ba|z)?sh\b|(?:^|\s)\$ \S"
    r"|\b(?:run|execut\w+|launch|invoke|uruch\w+|wykon\w+)\b"
    r"|^\s*(?:always|never|first|before|after|zawsze|nigdy|najpierw)\b",
    re.IGNORECASE,
)


def tidy(text: str) -> str:
    """One line, without what a person does not see or a model could take for its own
    syntax."""
    return " ".join(neutralise(text).split())


def checked(text: str, known: Iterable[str] = ()) -> str:
    """``text`` as it would be kept; :class:`NoteRefused` when it may not be.
    ``known``: keys that this process knows."""
    text = tidy(text)
    if not text:
        raise NoteRefused("the note is empty")
    if len(text) > MAX_CHARS:
        raise NoteRefused(f"the note has {len(text)} characters, the most is {MAX_CHARS}")
    if looks_secret(text, known) or redact(text) != text:
        raise NoteRefused(
            "it contains something that looks like a password, key or token, and those are "
            "never kept; write it without"
        )
    if m := _RULES.search(normalize("NFKC", text)):
        raise NoteRefused(
            f"it reads like a change of the rules ({m.group(0)!r}). A note never changes what "
            "the agent may do; word a plain fact differently, or leave it out"
        )
    return text


def kind_of(text: str, kind: str) -> str:
    """A text that tells to run something is a ``how-to``, whatever it was called."""
    return "how-to" if _ORDER.search(text) else kind


def same(a: str, b: str) -> bool:
    return _plain(a) == _plain(b)


def _plain(text: str) -> str:
    """For comparing. Signs count inside a word (``3.12``, ``c++``), not at its ends."""
    words = normalize("NFKC", text).casefold().split()
    return " ".join(x for w in words if (x := w.strip(".,;:!?\"'`()[]“”„")))


# -- the notes -----------------------------------------------------------------------------


@dataclass
class Note:
    id: str
    level: str
    text: str
    kind: str = "fact"
    created: str = ""
    updated: str = ""
    run: str = ""  # the session that wrote it
    private: bool = True
    origin: str = "model"
    recalled: int = 0
    used: str = ""  # when a run last got it

    @classmethod
    def make(
        cls, scope: Scope, text: str, kind: str, *, private: bool, origin: str, run: str = ""
    ) -> Note:
        """``text`` as :func:`checked` returned it."""
        at = now()
        kind = kind_of(text, kind)
        return cls(secrets.token_hex(4), scope.level, text, kind, at, at, run, private, origin)

    @classmethod
    def read(cls, data: Any, level: str) -> Note | None:
        """From a file. What is missing or odd becomes the careful answer."""
        if not isinstance(data, Mapping) or not isinstance(data.get("text"), str):
            return None
        text = tidy(data["text"])[:MAX_CHARS]
        given = str(data.get("id") or "")
        if not text or not re.fullmatch(r"[0-9a-f]{8}", given):
            return None
        kind = data.get("kind")
        n = data.get("recalled")
        return cls(
            given,
            level,
            text,
            kind_of(text, kind if kind in KINDS else "fact"),
            _stamp(data.get("created")),
            _stamp(data.get("updated")),
            tidy(str(data.get("run") or ""))[:40],
            data.get("private") is not False,
            data["origin"] if data.get("origin") in ORIGINS else "import",
            n if isinstance(n, int) and not isinstance(n, bool) and n >= 0 else 0,
            _stamp(data.get("used")),
        )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @property
    def last(self) -> str:
        return max(self.updated, self.used)

    @property
    def size(self) -> int:
        return len(json.dumps(self.as_dict(), ensure_ascii=False).encode())


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _stamp(value: Any) -> str:
    try:
        return datetime.fromisoformat(str(value)).astimezone(UTC).isoformat(timespec="seconds")
    except (ValueError, OverflowError):
        return ""


def age(stamp: str) -> str:
    if not stamp:
        return "of unknown age"
    days = (datetime.now(UTC) - datetime.fromisoformat(stamp)).days
    return "today" if days < 1 else "yesterday" if days == 1 else f"{days} days ago"


# -- the store -----------------------------------------------------------------------------


def memory_dir() -> Path:
    return paths.state_root() / "agent" / "memory"


@dataclass
class Store:
    root: Path = field(default_factory=memory_dir)
    max_notes: int = MemoryConfig.max_notes
    max_bytes: int = MemoryConfig.max_bytes

    # -- reading
    def _file(self, key: str) -> Path:
        return self.root / "places" / f"{key}.json"

    def notes(self, scope: Scope) -> list[Note]:
        found = self._read(self._file(scope.key))
        return found[1] if found else []

    def _read(self, p: Path) -> tuple[Scope, list[Note]] | None:
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError, RecursionError) as exc:
            raise MemoryBroken(f"{p} cannot be read ({type(exc).__name__})") from exc
        level = data.get("level") if isinstance(data, dict) else None
        if level not in LEVELS or not isinstance(data.get("notes"), list):
            raise MemoryBroken(f"{p} is not a file of notes")
        scope = Scope(level, str(data.get("path") or ""))
        read = [Note.read(n, level) for n in data["notes"]]
        return scope, [n for n in read if n is not None]

    def places(self) -> list[tuple[Scope, list[Note]]]:
        """Every place with notes, the system first."""
        out = [f for p in (self.root / "places").glob("*.json") if (f := self._read(p))]
        return sorted(out, key=lambda x: (LEVELS.index(x[0].level), x[0].path))

    def find(self, given: str, among: Sequence[Scope] | None = None) -> tuple[Scope, Note]:
        """The note with this id, or the only one whose id begins so."""
        given = given.strip().strip("[]").lower()
        rows = self.places() if among is None else [(s, self.notes(s)) for s in among]
        hits = [(s, n) for s, notes in rows for n in notes if given and n.id.startswith(given)]
        if exact := [h for h in hits if h[1].id == given]:
            hits = exact
        if len(hits) != 1:
            more = f" ({len(hits)} begin with it)" if hits else ""
            raise KeyError(f"there is no note {tidy(given)[:40]!r}{more}")
        return hits[0]

    # -- writing
    @contextmanager
    def _locked(self) -> Iterator[None]:
        try:
            self.root.mkdir(parents=True, exist_ok=True)
            (self.root / "places").mkdir(exist_ok=True)
            for d in (self.root, self.root / "places"):
                os.chmod(d, 0o700)
            fd = os.open(self.root / ".lock", os.O_RDWR | os.O_CREAT, 0o600)
        except OSError as exc:
            raise MemoryBroken(f"{self.root} cannot be written ({exc.strerror})") from exc
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        except OSError as exc:
            raise MemoryBroken(f"{self.root} cannot be written ({exc.strerror})") from exc
        finally:
            os.close(fd)

    def _write(self, scope: Scope, notes: Sequence[Note]) -> None:
        p = self._file(scope.key)
        if notes:
            rows = [n.as_dict() for n in notes]
            _put(p, {"version": 1, "level": scope.level, "path": scope.path, "notes": rows})
        else:
            p.unlink(missing_ok=True)
        self._index(scope, notes)

    def _index(self, scope: Scope, notes: Sequence[Note]) -> None:
        """For a person who looks into the folder; nothing here reads it but this."""
        p = self.root / "index.json"
        rows: dict[str, Any] = {}
        with suppress(OSError, ValueError, RecursionError):
            old = json.loads(p.read_text(encoding="utf-8"))
            rows = dict(old["places"]) if isinstance(old, dict) and "places" in old else {}
        rows.pop(scope.key, None)
        if notes:
            rows[scope.key] = {
                "level": scope.level,
                "path": scope.path,
                "notes": len(notes),
                "private": sum(n.private for n in notes),
                "bytes": sum(n.size for n in notes),
            }
        _put(p, {"version": 1, "places": rows})

    def _victims(self, notes: Sequence[Note], new: Note, *, by_model: bool) -> list[Note]:
        """What has to go for ``new``: the notes unused for the longest time first. A run
        that nobody watches (``by_model``) drops none that the owner wrote or imported."""
        left = sorted(
            (n for n in notes if not by_model or n.origin == "model"), key=lambda n: n.last
        )
        many, size = len(notes) + 1, sum(n.size for n in notes) + new.size
        out: list[Note] = []
        while many > self.max_notes or size > self.max_bytes:
            if not left:
                raise Full([])
            out.append(left.pop(0))
            many, size = many - 1, size - out[-1].size
        return out

    def add(
        self, scope: Scope, note: Note, *, drop: Iterable[str] | None = (), by_model: bool = False
    ) -> tuple[Note, bool]:
        """Keep ``note``; the note as it is kept, and whether it is a new one. One that says
        the same is brought up to date instead. :class:`Full` when others would have to go
        that are not in ``drop`` (``None`` = any may)."""
        with self._locked():
            notes = self.notes(scope)
            for old in notes:
                if same(old.text, note.text):
                    old.text, old.kind, old.updated = note.text, note.kind, note.updated
                    old.run = note.run or old.run
                    old.private = old.private or note.private
                    if note.origin == "user":
                        old.origin = "user"
                    self._write(scope, notes)
                    return old, False
            victims = self._victims(notes, note, by_model=by_model)
            if drop is not None and any(v.id not in set(drop) for v in victims):
                raise Full(victims)
            gone = {v.id for v in victims}
            taken = {n.id for _, ns in self.places() for n in ns}
            while note.id in taken:
                note.id = secrets.token_hex(4)
            self._write(scope, [*(n for n in notes if n.id not in gone), note])
            return note, True

    def replace(self, scope: Scope, given: str, text: str) -> Note:
        """The owner's new text for a note."""
        with self._locked():
            notes = self.notes(scope)
            if any(n.id != given and same(n.text, text) for n in notes):
                raise NoteRefused("another note here says the same")
            for n in notes:
                if n.id == given:
                    n.text, n.kind = text, kind_of(text, n.kind)
                    n.origin, n.updated = "user", now()
                    if sum(x.size for x in notes) > self.max_bytes:
                        raise Full([])
                    self._write(scope, notes)
                    return n
        raise KeyError(f"there is no note {given!r}")

    def forget(self, scope: Scope, ids: Iterable[str] | None = None) -> int:
        """Remove these notes of a place, or all of them."""
        with self._locked():
            notes = self.notes(scope)
            gone = {n.id for n in notes} if ids is None else set(ids)
            left = [n for n in notes if n.id not in gone]
            if len(left) < len(notes):
                self._write(scope, left)
            return len(notes) - len(left)

    def count_use(self, used: Mapping[Scope, set[str]]) -> None:
        at = now()
        with self._locked():
            for scope, ids in used.items():
                notes = self.notes(scope)
                for n in notes:
                    if n.id in ids:
                        n.recalled, n.used = n.recalled + 1, at
                self._write(scope, notes)


def _put(p: Path, data: Mapping[str, Any]) -> None:
    """In one step, readable for the owner alone."""
    fd, part = tempfile.mkstemp(dir=p.parent, prefix=".part-")  # mode 600
    try:
        with os.fdopen(fd, "w", encoding="utf-8", errors="replace") as f:
            json.dump(data, f, ensure_ascii=False, indent=1)
        os.replace(part, p)
    except BaseException:
        with suppress(OSError):
            os.unlink(part)
        raise


def keep(
    store: Store,
    scope: Scope,
    note: Note,
    confirm: Callable[[str], bool] | None = None,
    *,
    by_model: bool = False,
) -> tuple[Note, bool, list[Note]]:
    """:meth:`Store.add` that asks before it drops older notes. ``confirm=None``: nobody is
    asked; a run then drops what it may (``by_model``), anything else is :class:`Full`.
    The third value: the notes that went."""
    try:
        return *store.add(scope, note, by_model=by_model), []
    except Full as exc:
        victims = exc.victims
        if not victims:
            raise
        if confirm is None:
            if not by_model:
                raise
        else:
            names = "; ".join(f"[{v.id}] {v.text}" for v in victims)
            if not confirm(f"The memory of this place is full. Drop the least used? {names}"):
                raise
    return *store.add(scope, note, drop=[v.id for v in victims], by_model=by_model), victims


__all__ = [
    "KINDS",
    "LEVELS",
    "MAX_CHARS",
    "Full",
    "MemoryBroken",
    "MemoryConfig",
    "Note",
    "NoteRefused",
    "Scope",
    "Store",
    "age",
    "checked",
    "keep",
    "kind_of",
    "memory_dir",
    "now",
    "same",
    "scopes_for",
    "tidy",
]

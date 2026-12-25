# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate memory`` — the notes that the agent keeps between runs (docs/MEMORY.md).

llm-gate memory [list] [--here|--all] [--level L] [--json]
llm-gate memory show ID
llm-gate memory add --level system|project|dir [--kind K] TEXT…
llm-gate memory edit ID                     opens $VISUAL or $EDITOR
llm-gate memory forget ID… | --level L | --gone
llm-gate memory export FILE                 plain JSON ('-' = standard output)
llm-gate memory import FILE                 never replaces a note that is there

"Here" is the folder of ``-C``: the system, the project around it, and the folders from
its top down to it.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
import tempfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

import yaml

from llm_gate.agent.journal import shown
from llm_gate.agent.memory import (
    KINDS,
    LEVELS,
    MAX_CHARS,
    Full,
    MemoryBroken,
    MemoryConfig,
    Note,
    Scope,
    Store,
    age,
    checked,
    keep,
    same,
    scopes_for,
)
from llm_gate.agent.memory_run import Class
from llm_gate.agent.settings import Settings
from llm_gate.agent.webtools import known_values

Places = Sequence[tuple[Scope, list[Note]]]
FORMAT = "llm-gate-memory"


class Usage(ValueError):
    """What was asked cannot be done; the message says why."""


@dataclass
class Here:
    """The memory as the owner has it, in one folder."""

    folder: Path
    settings: Settings
    store: Store
    scopes: list[Scope]

    @classmethod
    def of(cls, folder: Path, settings: Settings) -> Here:
        cfg = MemoryConfig.from_config(settings.raw.get("memory"))
        store = Store(max_notes=cfg.max_notes, max_bytes=cfg.max_bytes)
        return cls(folder, settings, store, scopes_for(folder))

    @property
    def default_level(self) -> str:
        return "project" if any(s.level == "project" for s in self.scopes) else "dir"

    def places(self) -> Places:
        return [(s, self.store.notes(s)) for s in self.scopes]

    def scope(self, level: str) -> Scope:
        for s in reversed(self.scopes):
            if s.level == level:
                return s
        raise Usage(f"there is no {level} here: the folder is in no git repository")

    def text(self, given: str) -> str:
        return checked(given, [self.settings.token, *known_values()])

    def add(
        self,
        level: str,
        text: str,
        *,
        kind: str = "fact",
        private: bool | None = None,
        confirm: Callable[[str], bool] | None = None,
        run: str = "",
    ) -> Note:
        """Keep a note of the owner's. ``private=None``: by the class of the folder."""
        scope, text = self.scope(level), self.text(text)
        if private is None:
            private = Class.of(self.folder, self.folder, self.settings).private(level)
        note = Note.make(scope, text, kind, private=private, origin="user", run=run)
        try:
            return keep(self.store, scope, note, confirm)[0]
        except Full as exc:
            raise Usage("the memory of this place is full; forget some notes first") from exc


# -- showing -------------------------------------------------------------------------------


def table(places: Places) -> str:
    out = []
    for scope, notes in places:
        if notes:
            gone = "  (the folder is gone)" if scope.gone else ""
            out.append(f"{scope.level}{' ' + shown(scope.path) if scope.path else ''}{gone}")
            out += [_line(n) for n in notes]
    return "\n".join(out)


def _line(n: Note) -> str:
    marks = [n.kind, age(n.updated), f"recalled {n.recalled}×"]
    marks += ["private"] if n.private else []
    marks += [] if n.origin == "model" else [f"by {n.origin}"]
    return f"  [{n.id}] {n.text}  ({', '.join(marks)})"


def _row(scope: Scope, n: Note) -> dict[str, Any]:
    return {**n.as_dict(), "path": scope.path}


# -- the command ---------------------------------------------------------------------------


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="llm-gate memory",
        description="The notes that the agent keeps between runs. See docs/MEMORY.md.",
    )
    sub = p.add_subparsers(dest="what", required=True, metavar="COMMAND")

    def command(name: str, text: str) -> argparse.ArgumentParser:
        c = sub.add_parser(name, help=text, description=text)
        c.add_argument("-C", "--cwd", default=".", metavar="DIR", help="the folder (default: here)")
        return c

    c = command("list", "the notes that count here (the default command)")
    where = c.add_mutually_exclusive_group()
    where.add_argument("--here", action="store_true", help="those that count in this folder")
    where.add_argument("--all", action="store_true", help="those of every place")
    c.add_argument("--level", choices=LEVELS)
    c.add_argument("--json", action="store_true")
    c = command("show", "all about one note")
    c.add_argument("id")
    c = command("add", "keep a note")
    c.add_argument("--level", choices=LEVELS, required=True)
    c.add_argument("--kind", choices=KINDS, default="fact")
    who = c.add_mutually_exclusive_group()
    who.add_argument("--private", dest="private", action="store_const", const=True, default=None)
    who.add_argument(
        "--shareable", dest="private", action="store_const", const=False, help="Claude may see it"
    )
    c.add_argument("text", nargs="+")
    c = command("edit", "change the text of a note in $VISUAL or $EDITOR")
    c.add_argument("id")
    c = command("forget", "remove notes")
    c.add_argument("id", nargs="*")
    c.add_argument("--level", choices=LEVELS, help="all notes of this level here")
    c.add_argument("--gone", action="store_true", help="those of folders that are not there")
    c.add_argument("-y", "--yes", action="store_true", help="do not ask")
    c = command("export", "write all notes to a new file")
    c.add_argument("file")
    c.add_argument("--shareable", action="store_true", help="without the private ones")
    c = command("import", "add the notes of such a file")
    c.add_argument("file")
    c.add_argument("-y", "--yes", action="store_true", help="do not ask")
    return p


COMMANDS = ("list", "show", "add", "edit", "forget", "export", "import")


def main(
    argv: list[str] | None = None,
    *,
    out: TextIO | None = None,
    err: TextIO | None = None,
    reader: Callable[[str], str] = input,
    terminal: bool | None = None,
) -> int:
    out, err = out or sys.stdout, err or sys.stderr
    given = list(sys.argv[1:] if argv is None else argv)
    if not given or (given[0] not in COMMANDS and given[0] not in ("-h", "--help")):
        given.insert(0, "list")
    a = parser().parse_args(given)
    if terminal is None:
        terminal = sys.stdin is not None and sys.stdin.isatty() and sys.stdout.isatty()

    def ask(question: str) -> bool:
        try:
            return reader(f"{question} [y]es / [N]o: ").strip().lower() in ("y", "yes", "t", "tak")
        except EOFError:
            return False

    try:
        here = Here.of(Path(os.path.realpath(a.cwd)), Settings.from_config())
        return _run(a, here, out, ask if terminal else None)
    except (KeyError, ValueError, MemoryBroken, yaml.YAMLError, OSError) as exc:
        text = exc.args[0] if isinstance(exc, KeyError) else exc
        err.write(f"llm-gate memory: {text}\n")
        return 2
    except KeyboardInterrupt:
        err.write("\n")
        return 130


def _run(a: argparse.Namespace, here: Here, out: TextIO, ask: Callable[[str], bool] | None) -> int:
    store = here.store
    if a.what == "list":
        places = store.places() if a.all else here.places()
        places = [p for p in places if a.level in (None, p[0].level)]
        if a.json:
            rows = [_row(s, n) for s, notes in places for n in notes]
            out.write(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
        else:
            more = "" if a.all else " here (--all: every place)"
            out.write((table(places) or f"no notes{more}") + "\n")
        return 0
    if a.what == "show":
        scope, note = store.find(a.id)
        out.writelines(f"{k:<9} {shown(str(v))}\n" for k, v in _row(scope, note).items() if v != "")
        return 0
    if a.what == "add":
        note = here.add(a.level, " ".join(a.text), kind=a.kind, private=a.private, confirm=ask)
        mark = ", private" if note.private else ""
        out.write(f"kept as [{note.id}] ({note.level}, {note.kind}{mark})\n")
        return 0
    if a.what == "edit":
        scope, note = store.find(a.id)
        text = here.text(_edited(note.text))
        if text == note.text:
            out.write("nothing changed\n")
            return 0
        try:
            store.replace(scope, note.id, text)
        except Full as exc:
            raise Usage("the memory of this place is full; the note is as it was") from exc
        out.write(f"[{note.id}] {text}\n")
        return 0
    if a.what == "forget":
        return _forget(a, here, out, ask)
    if a.what == "export":
        return _export(a, here, out)
    return _import(a, here, out, ask)


def _edited(text: str) -> str:
    editor = shlex.split(os.environ.get("VISUAL") or os.environ.get("EDITOR") or "")
    if not editor:
        raise Usage("neither VISUAL nor EDITOR names an editor")
    with tempfile.TemporaryDirectory(prefix="llm-gate-note-") as d:  # mode 700
        p = Path(d) / "note.txt"
        p.write_text(text + "\n", encoding="utf-8")
        code = subprocess.run([*editor, str(p)], check=False).returncode
        if code:
            raise Usage(f"{editor[0]} ended with {code}; the note is as it was")
        return p.read_text(encoding="utf-8")


def _forget(
    a: argparse.Namespace, here: Here, out: TextIO, ask: Callable[[str], bool] | None
) -> int:
    if sum(map(bool, (a.id, a.level, a.gone))) != 1:
        raise Usage("say which: the IDs of notes, --level L or --gone")
    rows: Places
    if a.id:
        found = [here.store.find(i) for i in a.id]
        rows = [(s, [n]) for s, n in found]
    elif a.level:
        scope = here.scope(a.level)
        rows = [(scope, here.store.notes(scope))]
    else:
        rows = [(s, notes) for s, notes in here.store.places() if s.gone]
    many = sum(len(notes) for _, notes in rows)
    if not many:
        out.write("no such notes\n")
        return 0
    if not a.id and not a.yes:  # an ID says exactly which
        if ask is None:
            raise Usage(f"{many} notes would go; say --yes")
        out.write(table(rows) + "\n")
        if not ask(f"Forget {'this note' if many == 1 else f'these {many} notes'}?"):
            out.write("nothing was removed\n")
            return 1
    gone = sum(here.store.forget(s, [n.id for n in notes]) for s, notes in rows)
    out.write(f"forgot {gone}\n")
    return 0


def _export(a: argparse.Namespace, here: Here, out: TextIO) -> int:
    rows = [_row(s, n) for s, notes in here.store.places() for n in notes]
    rows = [r for r in rows if not (a.shareable and r["private"])]
    text = json.dumps({"format": FORMAT, "version": 1, "notes": rows}, ensure_ascii=False, indent=2)
    if a.file == "-":
        out.write(text + "\n")
        return 0
    try:
        fd = os.open(a.file, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except FileExistsError as exc:
        raise Usage(f"{a.file} is there already; name a new file") from exc
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    private = sum(bool(r["private"]) for r in rows)
    out.write(f"wrote {len(rows)} notes, {private} of them private, to {a.file}\n")
    return 0


def _import(
    a: argparse.Namespace, here: Here, out: TextIO, ask: Callable[[str], bool] | None
) -> int:
    raw = sys.stdin.read() if a.file == "-" else Path(a.file).read_text(encoding="utf-8")
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError) as exc:
        raise Usage(f"{a.file} is not JSON") from exc
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise Usage(f"{a.file} is no export of llm-gate memory")
    new: list[tuple[Scope, Note]] = []
    skipped: list[str] = []
    for n, row in enumerate(data.get("notes") or [], 1):
        try:
            scope, note = _read_row(row, here)
        except ValueError as exc:
            skipped.append(f"note {n}: {exc}")
            continue
        others = [*here.store.notes(scope), *(m for s, m in new if s == scope)]
        if any(same(o.text, note.text) for o in others):
            skipped.append(f"note {n}: one here says the same, and stays as it is")
            continue
        new.append((scope, note))
    out.writelines(f"skipped {s}\n" for s in skipped)
    if new and not a.yes:
        if ask is None:
            raise Usage(f"{len(new)} notes would be added; look at them and say --yes")
        by: dict[Scope, list[Note]] = {}
        for scope, note in new:
            by.setdefault(scope, []).append(note)
        out.write(table(list(by.items())) + "\n")
        if not ask(f"Add these {len(new)} notes?"):
            out.write("nothing was added\n")
            return 1
    done = 0
    for scope, note in new:
        try:
            here.store.add(scope, note)
            done += 1
        except Full:
            skipped.append(note.id)
            out.write(f"skipped “{note.text}”: the memory of {shown(scope.path)} is full\n")
    out.write(f"added {done}, skipped {len(skipped)}\n")
    return 0


def _read_row(row: Any, here: Here) -> tuple[Scope, Note]:
    """A note of a file and its place; :class:`ValueError` when it may not be kept. It
    counts as private unless it says that it is not."""
    level = row.get("level") if isinstance(row, dict) else None
    if level not in LEVELS or not isinstance(row.get("text"), str):
        raise ValueError(f"it needs a level and a text of at most {MAX_CHARS} characters")
    path = row.get("path")
    if level != "system" and not (isinstance(path, str) and os.path.isabs(path)):
        raise ValueError("it does not say which folder it is about")
    scope = Scope(level, "" if level == "system" else os.path.realpath(str(path)))
    kind = row.get("kind") if row.get("kind") in KINDS else "fact"
    text = here.text(row["text"])
    note = Note.make(
        scope, text, str(kind), private=row.get("private") is not False, origin="import"
    )
    old = Note.read(row, level)
    if old is not None:  # its id and its dates; its use is not known here
        note.id, note.created = old.id, old.created or note.created
        note.updated = old.updated or note.updated
    return scope, note


__all__ = ["Here", "Usage", "main", "parser", "table"]

# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the file tools of one run changed, kept so that it can be taken back.

``llm-gate do`` wraps the tools that change files (:meth:`Journal.wrap`). Before each
call the state of every path it touches is written down, originals included; after it, a
mark of what is there now. One folder per run, ``<state>/agent/do/<id>/`` (mode 700):

* ``journal.jsonl`` — ``run`` (folder, time, task), ``op`` (before a call), ``done``
  (after it), ``end`` (the commands of the run), ``undone``;
* ``files/`` — the originals of what was edited, replaced or deleted, up to
  ``do.undo.max_mb`` in all. A moved file is not copied: it is moved back.

:func:`undo` first compares every path with the mark that the run left and changes
nothing when one differs. Then it takes the calls back, the last one first. What a
command changed (``bash``) is not in the journal and stays.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import stat
import time
import unicodedata
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, replace
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any

from llm_gate import paths
from llm_gate.agent.session import scrub
from llm_gate.agent.tools import (
    Tool,
    ToolContext,
    ToolError,
    ToolResult,
    _copy_file,
    _deleted,
    _opened,
    _put,
    _resolve,
    _transfer,
)

#: The tools that change files; every other one runs as it is.
CHANGES = frozenset({"edit", "write", "move", "copy", "mkdir", "delete", "download"})
#: A larger file is compared by its size and time, not by its content.
HASHED = 1_000_000
MB = 1_000_000
_ID = re.compile(r"\d{8}-\d{6}-[0-9a-f]{6}\Z")


class JournalError(Exception):
    """Nothing can be taken back, and why."""


def journals_dir() -> Path:
    return paths.state_root() / "agent" / "do"


def mark(p: Path) -> str:
    """What is at ``p``, in a word that is another one after a change."""
    try:
        st = p.lstat()
    except OSError:
        return "none"
    if not _named(p, st):
        return "none"
    if stat.S_ISLNK(st.st_mode):
        return f"link:{os.readlink(p)}"
    if stat.S_ISDIR(st.st_mode):
        return "dir"
    if not stat.S_ISREG(st.st_mode):
        return "other"
    if st.st_size <= HASHED:
        with suppress(OSError, ToolError), _opened(p) as f:
            return f"file:{hashlib.sha256(f.read()).hexdigest()}"
    return f"file:{st.st_size}:{st.st_mtime_ns}"


def _named(p: Path, st: os.stat_result) -> bool:
    """Is there an entry of exactly this name? A disk that takes ``a.txt`` for ``A.txt``
    answers for both, so after a move that only changes the case the old name would
    seem to be there still."""
    other = p.name.swapcase()
    if other == p.name:
        return True
    try:
        alt = (p.parent / other).lstat()
    except OSError:
        return True
    if (alt.st_ino, alt.st_dev) != (st.st_ino, st.st_dev):
        return True
    try:
        names = os.listdir(p.parent)
    except OSError:
        return True
    return unicodedata.normalize("NFC", p.name) in {unicodedata.normalize("NFC", n) for n in names}


@dataclass
class Op:
    """One call of a tool. ``before``: the state of each path that it may change;
    ``pairs``: what a ``move`` moves, folders before what is in them; ``after``: the marks
    when it ended, ``None`` = the run was killed in the middle of it."""

    n: int
    tool: str
    before: list[dict[str, Any]]
    pairs: list[tuple[str, str]] = field(default_factory=list)
    sources: dict[str, str] = field(default_factory=dict)  # the marks of what is moved
    after: dict[str, str] | None = None

    @property
    def marks(self) -> dict[str, str]:
        """The marks before the call, of all that it touches."""
        targets = {b: "none" for _, b in self.pairs}
        return {**targets, **self.sources, **{s["path"]: s["mark"] for s in self.before}}

    @property
    def idle(self) -> bool:
        """Did the call change nothing (an ``edit`` whose text was not found)?"""
        return self.after == self.marks


@dataclass
class Net:
    """What the calls of a run come to in the end. Folders end with ``/`` and are named
    only where no file in them is."""

    added: list[str] = field(default_factory=list)
    modified: list[str] = field(default_factory=list)
    deleted: list[str] = field(default_factory=list)
    moved: list[tuple[str, str]] = field(default_factory=list)
    #: Files that something else (a command) changed after the tool did.
    since: list[str] = field(default_factory=list)


class Journal:
    def __init__(
        self,
        root: Path,
        run_id: str,
        *,
        task: str = "",
        max_mb: float = 200.0,
        enabled: bool = True,
        directory: Path | None = None,
    ) -> None:
        self.root = root
        self.id = run_id
        self.dir = (directory or journals_dir()) / run_id
        self.task = task
        self.enabled = enabled
        self.left = int(max_mb * MB)
        self.ops: list[Op] = []
        self.lost: list[str] = []  # paths whose original was not kept
        self.problem = ""  # why what a call did could not be written down
        self.commands: list[str] = []
        self.others: list[dict[str, str]] = []
        self.undone = False
        self.undone_ops: set[int] = set()

    # -- writing -------------------------------------------------------------------------
    def _make(self) -> None:
        """The folder of this run, made with the first thing that goes into it."""
        if self.dir.is_dir():
            return
        self.dir.parent.mkdir(parents=True, exist_ok=True)
        os.chmod(self.dir.parent, 0o700)
        self.dir.mkdir(mode=0o700)
        (self.dir / "files").mkdir(mode=0o700)
        head = {"type": "run", "id": self.id, "root": str(self.root), "at": time.time()}
        self._write({**head, "task": scrub(self.task[:300])})

    def _write(self, record: Mapping[str, Any]) -> None:
        self._make()
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
        with os.fdopen(os.open(self.dir / "journal.jsonl", flags, 0o600), "a") as f:
            f.write(json.dumps(record) + "\n")  # ASCII, so that any file name survives

    def wrap(self, tools: Mapping[str, Tool]) -> dict[str, Tool]:
        """The same tools; those that change files write down what they do."""
        return {
            n: replace(t, run=partial(self._run, n, t.run)) if self.enabled and n in CHANGES else t
            for n, t in tools.items()
        }

    def _run(
        self,
        name: str,
        run: Callable[[dict[str, Any], ToolContext], ToolResult],
        args: dict[str, Any],
        ctx: ToolContext,
    ) -> ToolResult:
        changed, pairs = _touches(name, args, ctx)  # a wrong argument: the tool's own error
        if not changed and not pairs:
            return run(args, ctx)
        try:
            op = self._begin(name, changed, pairs)
        except OSError as exc:
            raise ToolError(
                f"the undo journal cannot be written ({exc.strerror or exc}), so nothing was "
                "changed; tell the owner"
            ) from exc
        try:
            return run(args, ctx)
        finally:
            self._done(op)

    def _begin(self, name: str, changed: Sequence[Path], pairs: Sequence[tuple[Path, Path]]) -> Op:
        op = Op(len(self.ops) + 1, name, [])
        op.pairs = [(self._rel(a), self._rel(b)) for a, b in pairs]
        op.sources = {self._rel(a): mark(a) for a, _ in pairs}
        for k, p in enumerate(dict.fromkeys(changed)):
            op.before.append(self._state(p, f"{op.n:04d}-{k:04d}"))
        self._write(
            {
                "type": "op",
                "n": op.n,
                "tool": name,
                "before": op.before,
                "pairs": op.pairs,
                "sources": op.sources,
            }
        )
        self.ops.append(op)
        return op

    def _done(self, op: Op) -> None:
        op.after = {rel: mark(self.root / rel) for rel in op.marks}
        if op.idle:
            for s in op.before:
                if blob := s.get("blob"):
                    (self.dir / "files" / blob).unlink(missing_ok=True)
                    self.left += int(s["size"])
        else:
            self.lost += [s["path"] for s in op.before if s.get("lost")]
        try:
            self._write({"type": "done", "n": op.n, "after": op.after})
        except OSError as exc:
            self.problem = f"the undo journal could not be written: {exc.strerror or exc}"

    def _rel(self, p: Path) -> str:
        return p.relative_to(self.root).as_posix()

    def _state(self, p: Path, blob: str) -> dict[str, Any]:
        """``p`` as it is, its content copied to ``files/`` while there is room."""
        out: dict[str, Any] = {"path": self._rel(p), "mark": mark(p)}
        if out["mark"] == "none":
            return out
        st = p.lstat()
        out |= {"mode": stat.S_IMODE(st.st_mode), "mtime_ns": st.st_mtime_ns, "size": st.st_size}
        if out["mark"].startswith(("link:", "dir")):
            return out
        if not stat.S_ISREG(st.st_mode) or st.st_size > self.left:
            return {**out, "lost": True}
        self._make()
        to = self.dir / "files" / blob
        try:
            source = _opened(p)
        except (OSError, ToolError):  # it may be deleted without being readable
            return {**out, "lost": True}
        with source, os.fdopen(os.open(to, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as f:
            shutil.copyfileobj(source, f)
        self.left -= st.st_size
        return {**out, "blob": blob}

    def finish(self, commands: Iterable[str], others: Iterable[Mapping[str, str]]) -> bool:
        """The run is over. ``commands``: those that may have changed something;
        ``others``: what changed, but not by a tool. ``False`` = there is nothing to keep,
        and no journal."""
        self.commands = [str(scrub(c))[:300] for c in commands]
        self.others = [dict(o) for o in others]
        used = any(not op.idle for op in self.ops)
        if not self.enabled or not (used or self.commands):
            if self.dir.is_dir():
                shutil.rmtree(self.dir, ignore_errors=True)
            return False
        try:
            self._write({"type": "end", "commands": self.commands, "others": self.others[:200]})
        except OSError as exc:
            self.problem = f"the undo journal could not be written: {exc.strerror or exc}"
        return True

    # -- reading -------------------------------------------------------------------------
    @classmethod
    def open(cls, folder: Path) -> Journal:
        """:class:`JournalError` for one that cannot be read, or names a path that is not
        plainly below its folder."""
        try:
            lines = (folder / "journal.jsonl").read_text(encoding="utf-8").splitlines()
            records = []
            for i, line in enumerate(lines):
                try:
                    records.append(json.loads(line))
                except ValueError:
                    if i + 1 < len(lines):
                        raise
            head = records[0]
            out = cls(Path(head["root"]), head["id"], task=head["task"], directory=folder.parent)
            for r in records:
                match r["type"]:
                    case "op":
                        pairs = [(str(a), str(b)) for a, b in r["pairs"]]
                        op = Op(int(r["n"]), r["tool"], r["before"], pairs, r["sources"])
                        if not all(_plain(x) for x in op.marks):
                            raise ValueError("a path that leaves the folder")
                        out.ops.append(op)
                    case "done":
                        out.ops[int(r["n"]) - 1].after = r["after"]
                    case "end":
                        out.commands, out.others = r["commands"], r["others"]
                    case "undone" if "n" in r:
                        out.undone_ops.add(int(r["n"]))
                    case "undone":
                        out.undone = True
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
            raise JournalError(f"the journal in {folder} cannot be read: {exc}") from exc
        out.lost = [s["path"] for op in out.ops if not op.idle for s in op.before if s.get("lost")]
        return out

    # -- what it comes to ----------------------------------------------------------------
    def net(self) -> Net:
        first: dict[str, str] = {}
        last: dict[str, str] = {}
        origin: dict[str, str] = {}  # where a path is now → its name at the start, "" = new
        for op in self.ops:
            for rel, was in op.marks.items():
                first.setdefault(rel, was)
            after = op.after or {}
            last.update(after)
            if op.pairs and after.get(op.pairs[0][0]) == "none":
                for (_, b), o in [(x, origin.pop(x[0], x[0])) for x in op.pairs]:
                    origin[b] = o
            else:
                origin |= {r: "" for r, m in op.marks.items() if m == "none" != after.get(r)}
            for rel, m in after.items():
                if m == "none":
                    origin.pop(rel, None)
        now = {rel: mark(self.root / rel) for rel in last}
        out = Net(since=[r for r, m in last.items() if now[r] != m])
        moved = {
            b: o for b, o in origin.items() if o not in ("", b) and first[o] != "none" != now[b]
        }

        def name(rel: str, what: str) -> str:
            return f"{rel}/" if what == "dir" else rel

        out.moved = [(name(o, first[o]), name(b, now[b])) for b, o in sorted(moved.items())]
        # A moved file that was edited too, or that took the place of another one.
        out.modified = [b for b, o in moved.items() if first[o] != now[b] or first[b] != "none"]
        left = set(moved.values())
        for rel, is_now in now.items():
            if rel in moved:
                continue
            was = "none" if rel in left else first[rel]
            if was == "none" != is_now:
                out.added.append(name(rel, is_now))
            elif is_now == "none" != was:
                out.deleted.append(name(rel, was))
            elif was != is_now:
                out.modified.append(rel)
        out.added, out.deleted = without_filled(out.added), without_filled(out.deleted)
        full = {a for a, _ in out.moved}
        kept = without_filled(full)
        out.moved = [x for x in out.moved if x[0] in kept]
        out.modified.sort()
        return out


def without_filled(names: Iterable[str]) -> list[str]:
    """Sorted, without the folders (``name/``) that another name lies in."""
    every = sorted(names)
    above = {f"{p}/" for n in every for p in PurePosixPath(n).parents}
    return [n for n in every if not (n.endswith("/") and n in above)]


def _plain(rel: str) -> bool:
    p = PurePosixPath(rel)
    return bool(p.parts) and not p.is_absolute() and ".." not in p.parts


def _touches(
    name: str, args: dict[str, Any], ctx: ToolContext
) -> tuple[list[Path], list[tuple[Path, Path]]]:
    """The paths that this call changes, and for a ``move`` what it moves. As the tool
    itself finds them; its :class:`ToolError` for arguments that are wrong."""
    pairs: list[tuple[Path, Path]] = []
    if name == "delete":
        p, below = _deleted(args, ctx)
        return [p, *below], []
    if name in ("move", "copy"):
        pairs = _transfer(args, ctx, name)
        to = pairs[0][1]
        changed = [b for _, b in pairs] if name == "copy" else []
        # Where names differ in case only, README may be readme: then nothing is replaced.
        if (
            name == "move"
            and os.path.lexists(to)
            and not os.path.samestat(to.lstat(), pairs[0][0].lstat())
        ):
            changed = [to]
    else:
        if name == "download":
            from llm_gate.agent.webtools import _place

            to = _place(args, ctx)[0]
        else:
            to = _resolve(ctx, args.get("path"))
        changed = [to]
    root = ctx.policy.root
    if to == root:  # `mkdir .`: there already
        return [], []
    if root not in to.parents:
        raise ToolError(f"{to} is outside the folder; nothing was changed")
    made = [a for a in to.parents if root in a.parents and not os.path.lexists(a)]
    return [*changed, *made], pairs if name == "move" else []


# -- the runs that are kept --------------------------------------------------------------------


def _folders(directory: Path | None = None) -> list[Path]:
    """Newest first. The names begin with the second; within one, the folder's own time."""
    d = directory or journals_dir()
    if not d.is_dir():
        return []
    found = [p for p in d.iterdir() if _ID.match(p.name) and p.is_dir()]
    return sorted(found, key=lambda p: (p.name[:15], p.stat().st_mtime_ns), reverse=True)


def prune(keep_runs: int, keep_days: float, *, directory: Path | None = None) -> None:
    """Remove what is over ``keep_runs`` or older than ``keep_days`` (0 = any age)."""
    oldest = time.time() - keep_days * 86400 if keep_days else 0.0
    for i, p in enumerate(_folders(directory)):
        if i >= keep_runs or p.stat().st_mtime < oldest:
            shutil.rmtree(p, ignore_errors=True)


def find(root: Path, run_id: str = "", *, directory: Path | None = None) -> Journal:
    """The run ``run_id`` (or the beginning of its id), else the last one in ``root``
    that was not taken back."""
    folders = _folders(directory)
    if run_id:
        found = [p for p in folders if p.name.startswith(run_id)]
        if len(found) != 1:
            many = f" ({len(found)} begin with it)" if found else ""
            raise JournalError(f"no run {run_id!r} is kept for undo{many}")
        return Journal.open(found[0])
    for p in folders:
        try:
            j = Journal.open(p)
        except JournalError:
            continue
        if j.root == root and not j.undone:
            return j
    raise JournalError(f"no run in {root} is kept for undo (a run in another folder: give its ID)")


# -- undo --------------------------------------------------------------------------------------


@dataclass
class Undone:
    moved_back: list[tuple[str, str]] = field(default_factory=list)
    restored: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    #: What stays as the run left it, and why.
    left: list[str] = field(default_factory=list)


def differences(j: Journal) -> list[str]:
    """The paths that are not as the run left them. While there is one, nothing is
    taken back: somebody's later work could be lost."""
    out: list[str] = []
    first: dict[str, str] = {}
    want: dict[str, str] = {}
    in_moves: set[str] = set()
    for op in _open_ops(j):
        for rel, was in op.marks.items():
            first.setdefault(rel, was)
        in_moves.update(x for pair in op.pairs for x in pair)
        if op.after is None:
            if any(mark(j.root / rel) != was for rel, was in op.marks.items()):
                out.append(f"{op.tool} {next(iter(op.marks))} (the run was killed in the middle)")
            continue
        if op.pairs and "none" not in (op.after[op.pairs[0][0]], op.after[op.pairs[0][1]]):
            out.append(f"{op.pairs[0][0]} (its move stopped halfway)")
        want.update(op.after)
    for rel, left in want.items():
        p = j.root / rel
        if os.path.realpath(p.parent) != str(p.parent):
            out.append(f"{rel} (its folder leads somewhere else now)")
            continue
        now = mark(p)
        # Something the run made and that is gone already, for example a helper script.
        if now == left or (now == first[rel] == "none" and rel not in in_moves):
            continue
        out.append(rel)
    return out


def _open_ops(j: Journal) -> Iterator[Op]:
    return (op for op in j.ops if op.n not in j.undone_ops and not op.idle)


def undo(j: Journal) -> Undone:
    """Take back what the tools did. :class:`JournalError` when nothing was changed
    because a path is not as the run left it (:func:`differences`), or when it stopped
    halfway: it can be called again."""
    if j.undone:
        raise JournalError(f"the run {j.id} was taken back already")
    if not j.root.is_dir():
        raise JournalError(f"the folder {j.root} is not there any more")
    if changed := differences(j):
        more = f" and {len(changed) - 20} more" if len(changed) > 20 else ""
        names = ", ".join(shown(c) for c in changed[:20])
        raise JournalError(f"changed since the run, so nothing was taken back: {names}{more}")
    out = Undone()
    try:
        for op in reversed(list(_open_ops(j))):
            if op.after is not None:
                _reverse(j, op, out)
            j._write({"type": "undone", "n": op.n})
            j.undone_ops.add(op.n)
        j._write({"type": "undone"})
    except (OSError, ToolError) as exc:
        raise JournalError(f"the undo stopped halfway ({exc}); it can be started again") from exc
    j.undone = True
    out.left += [f"what this command may have changed: {c}" for c in j.commands]
    return out


def _reverse(j: Journal, op: Op, out: Undone) -> None:
    root = j.root
    if op.pairs:
        src, dst = op.pairs[0]
        if mark(root / src) == "none" and mark(root / dst) != "none":
            (root / src).parent.mkdir(parents=True, exist_ok=True)
            shutil.move(root / dst, root / src, copy_function=_copy_file)
            out.moved_back.append((dst, src))
    states = sorted(op.before, key=lambda s: s["path"].count("/"))
    for s in reversed(states):  # what is in a folder before the folder
        p = root / s["path"]
        if s["mark"] != "none" or not os.path.lexists(p):
            continue
        if p.is_dir() and not p.is_symlink():
            try:
                p.rmdir()
            except OSError:
                out.left.append(f"the folder {s['path']}: something else is in it now")
                continue
        else:
            p.unlink()
        out.removed.append(s["path"])
    folders = [s for s in states if s["mark"] == "dir" and not os.path.lexists(root / s["path"])]
    for s in folders:
        (root / s["path"]).mkdir()
        out.restored.append(f"{s['path']}/")
    for s in states:
        p = root / s["path"]
        if s["mark"] in ("none", "dir") or mark(p) == s["mark"]:
            continue
        if s.get("lost"):
            out.left.append(f"{s['path']}: its original was too large (or not readable) to keep")
            continue
        if s["mark"].startswith("link:"):
            p.unlink(missing_ok=True)
            p.symlink_to(s["mark"].removeprefix("link:"))
        else:
            with (j.dir / "files" / Path(s["blob"]).name).open("rb") as f:
                _put(p, f, int(s["mode"]))
            os.utime(p, ns=(int(s["mtime_ns"]),) * 2, follow_symlinks=False)
        out.restored.append(s["path"])
    for s in reversed(folders):  # a folder may have been closed for writing
        os.chmod(root / s["path"], int(s["mode"]))
        os.utime(root / s["path"], ns=(int(s["mtime_ns"]),) * 2)


def shown(name: str) -> str:
    """A file name for the terminal: one with control characters is quoted."""
    return name if name.isprintable() else ascii(name)


__all__ = [
    "CHANGES",
    "Journal",
    "JournalError",
    "Net",
    "Undone",
    "differences",
    "find",
    "journals_dir",
    "mark",
    "prune",
    "shown",
    "undo",
    "without_filled",
]

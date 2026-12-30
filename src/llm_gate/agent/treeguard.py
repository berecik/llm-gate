# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a command changed in a worktree, by a plain listing of every file, and the way back.

git does not say all of it: ignored files, Python caches and what lies in the folder of a
submodule are not in its answer, and yet the project's checks may run them. So a
:class:`Guard` lists the whole worktree before a command runs (kind, mode, size and times of
each path; no content is read) and compares afterwards.

:meth:`Guard.restore` puts back what was there byte for byte, path by path: from the tree
object that was made before the command, or from a copy for files that git does not have.
The listing, the copies and the id of that tree lie in the worktree's own git folder until
the command has ended well, so a run that was killed can be put back by the next one.
"""

from __future__ import annotations

import json
import os
import secrets
import shutil
import stat
import tempfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

from llm_gate.agent.workspace import WorkspaceError, _git, git

#: mode, size, time of the last change of the content and of the entry, target of a link.
#: Of a folder only the mode: its times change with every file in it.
Row = list[Any]
#: Bytes of files unknown to git that are copied before a command runs. What does not fit
#: is still compared; it can then not be put back, and the run says so.
MAX_COPIES = 64_000_000
_BATCH = 500


def scan(root: Path, *, mend: bool = False) -> dict[str, Row]:
    """Every path below ``root`` but a ``.git`` folder at the top. Links are not followed. A
    folder that cannot be listed is there without what it holds; ``mend``: it is opened."""
    out: dict[str, Row] = {".": [os.lstat(root).st_mode, 0, 0, 0, ""]}
    todo = [""]
    while todo:
        head = todo.pop()
        at = root / head
        try:
            entries = list(os.scandir(at))
        except PermissionError:
            if not mend:
                continue
            os.chmod(at, 0o700)
            entries = list(os.scandir(at))
        for e in entries:
            name = f"{head}/{e.name}" if head else e.name
            try:
                s = e.stat(follow_symlinks=False)
            except FileNotFoundError:
                continue
            except PermissionError:  # a folder without the right to go into it
                if not mend:
                    out[name] = [0, 0, 0, 0, "?"]
                    continue
                os.chmod(at, 0o700)
                s = e.stat(follow_symlinks=False)
            if stat.S_ISDIR(s.st_mode):
                if name == ".git":
                    continue
                out[name] = [s.st_mode, 0, 0, 0, ""]
                todo.append(name)
            else:
                link = os.readlink(at / e.name) if stat.S_ISLNK(s.st_mode) else ""
                out[name] = [s.st_mode, s.st_size, s.st_mtime_ns, s.st_ctime_ns, link]
    return out


def is_folder(row: Row | None) -> bool:
    return row is not None and stat.S_ISDIR(row[0])


def unreadable(row: Row) -> bool:
    """Neither a link nor a file or a folder that its owner can read."""
    mode = row[0]
    if stat.S_ISLNK(mode):
        return False
    need = 0o500 if stat.S_ISDIR(mode) else 0o400
    return not (stat.S_ISDIR(mode) or stat.S_ISREG(mode)) or mode & need != need


def entries(root: Path, tree: str) -> dict[str, tuple[str, str]]:
    """path → (mode, object) of a tree object, also of the folders of submodules."""
    out = {}
    for line in git(root, "ls-tree", "-r", "-z", tree).stdout.split("\0"):
        meta, tab, name = line.partition("\t")
        if tab:
            mode, _, sha = meta.split()
            out[name] = (mode, sha)
    return out


def blobs(root: Path, shas: Sequence[str]) -> Iterator[bytes]:
    """The contents of these objects, in order and byte for byte."""
    for i in range(0, len(shas), _BATCH):
        part = shas[i : i + _BATCH]
        r = _git(root, ["cat-file", "--batch"], stdin="".join(f"{s}\n" for s in part).encode())
        data, at = r.stdout, 0
        for sha in part:
            end = data.find(b"\n", at)
            words = data[at:end].split()
            if r.returncode != 0 or end < 0 or len(words) != 3:
                raise WorkspaceError(f"git has no object {sha}")
            size = int(words[2])
            yield data[end + 1 : end + 1 + size]
            at = end + 1 + size + 1


def put(root: Path, files: Mapping[str, tuple[str, str] | None]) -> None:
    """Make these files what git has under (mode, object); ``None`` = no file, and no folder
    that is empty then."""
    for name in [n for n, x in files.items() if x is None]:
        (root / name).unlink(missing_ok=True)
        for above in ancestors(name):
            try:
                (root / above).rmdir()
            except OSError:
                break
    there = {n: x for n, x in files.items() if x is not None}
    for (name, (mode, _)), data in zip(
        there.items(), blobs(root, [sha for _, sha in there.values()]), strict=True
    ):
        at = root / name
        at.parent.mkdir(parents=True, exist_ok=True)
        at.unlink(missing_ok=True)
        if mode == "120000":
            at.symlink_to(os.fsdecode(data))
        else:
            at.write_bytes(data)
            at.chmod(0o755 if mode == "100755" else 0o644)


def unshare(root: Path, places: Iterable[str], *, inner: bool = False) -> None:
    """Make each plain file at or below ``places`` one of its own. What a command writes into a file
    is in every other name of it too (a hard link), also outside of ``root``. None of ``places``
    may go through a link; one below them is not followed. ``inner``: a file whose other names are
    all in the same place stays as it is; compilers link their own output, and it can be large."""

    def files(at: Path) -> Iterator[Path]:
        yield at
        for here, _, names in os.walk(at):
            yield from (Path(here, n) for n in names)

    for place in places:
        shared: dict[tuple[int, int], list[Path]] = {}
        for p in files(root / place):
            try:
                st = p.lstat()
            except FileNotFoundError:
                continue
            if stat.S_ISREG(st.st_mode) and st.st_nlink > 1:
                shared.setdefault((st.st_dev, st.st_ino), []).append(p)
        for names in shared.values():
            if inner and names[0].lstat().st_nlink == len(names):
                continue
            for p in names:
                part = p.with_name(f".llm-gate-{secrets.token_hex(6)}")
                shutil.copy2(p, part)
                part.replace(p)


def ancestors(path: str) -> list[str]:
    return [p.as_posix() for p in PurePosixPath(path).parents if p.as_posix() != "."]


@dataclass
class Guard:
    """The state of ``root`` before ``what`` ran. ``folder``: where it is kept."""

    root: Path
    folder: Path
    what: str
    before: str  # a tree object, see workspace.snapshot()
    head: str  # the commit that was checked out
    inside: list[str]  # folders whose files the command may write
    rows: dict[str, Row]
    copies: dict[str, str] = field(default_factory=dict)  # path → its copy in ``folder``
    extra: dict[str, Any] = field(default_factory=dict)  # the caller's own
    files: list[str] = field(default_factory=list)  # single files that it may write as well
    #: Folders that nobody looks at: what is written there stays, whatever becomes of the run.
    aside: list[str] = field(default_factory=list)

    # -- keeping it ----------------------------------------------------------------------
    @classmethod
    def start(
        cls,
        root: Path,
        folder: Path,
        what: str,
        before: str,
        inside: Sequence[str],
        extra: Mapping[str, Any] | None = None,
        files: Sequence[str] = (),
        aside: Sequence[str] = (),
    ) -> Guard:
        head = git(root, "rev-parse", "HEAD").stdout.strip()
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir(parents=True)
        g = cls(root, folder, what, before, head, list(inside), scan(root), {}, dict(extra or {}))
        g.files, g.aside = list(files), list(aside)
        g.rows = {n: r for n, r in g.rows.items() if not g._in_aside(n)}
        known, left = entries(root, before), MAX_COPIES
        for name, row in g.rows.items():
            if not stat.S_ISREG(row[0]) or name in known or g.may_write(name) or row[1] > left:
                continue
            try:
                shutil.copyfile(root / name, folder / str(len(g.copies)))
            except OSError:
                continue  # it cannot be read: compared, not copied
            left -= row[1]
            g.copies[name] = str(len(g.copies))
        data = {k: v for k, v in vars(g).items() if k not in ("root", "folder")}
        part = folder / "guard.part"
        with part.open("w", encoding="utf-8") as f:
            json.dump(data, f)
            f.flush()
            os.fsync(f.fileno())
        part.replace(folder / "guard.json")
        return g

    @classmethod
    def left(cls, root: Path, folder: Path) -> Guard | None:
        """That of a run that did not come to its end."""
        p = folder / "guard.json"
        if not p.exists():
            return None
        try:
            return cls(root, folder, **json.loads(p.read_text(encoding="utf-8")))
        except (OSError, ValueError, TypeError) as exc:
            raise WorkspaceError(f"{p} cannot be read: {exc}") from exc

    def clear(self) -> None:
        # The listing first: without it the rest means nothing.
        (self.folder / "guard.json").unlink(missing_ok=True)
        shutil.rmtree(self.folder, ignore_errors=True)

    # -- looking -------------------------------------------------------------------------
    def may_write(self, name: str) -> bool:
        return name in self.files or any(name.startswith(f"{d}/") for d in self.inside)

    def _in_aside(self, name: str) -> bool:
        return any(name.startswith(f"{d}/") for d in self.aside)

    def changed(self, now: Mapping[str, Row]) -> list[str]:
        """Every path that is new, gone or another one, but for those in ``aside``."""
        return sorted(
            n
            for n in {*self.rows, *now}
            if self.rows.get(n) != now.get(n) and not self._in_aside(n)
        )

    def foreign(self, now: Mapping[str, Row], folders: Iterable[str] = ()) -> list[str]:
        """What changed outside of ``inside`` and ``files``. The folders above those, and
        ``folders`` with the ones above them, may come and go. One of ``files`` stays a plain
        file, no link and no folder, and one that is there stays as executable as it was."""
        own = {*self.inside, *self.aside}
        way = {p for d in (*own, *folders) for p in (d, *ancestors(d))}
        way |= {p for f in self.files for p in ancestors(f)}
        out = []
        for n in self.changed(now):
            old, new = self.rows.get(n), now.get(n)
            if n in self.files:
                was = old is not None and stat.S_ISREG(old[0])
                if new is not None and (
                    not stat.S_ISREG(new[0]) or (was and old and (old[0] ^ new[0]) & 0o111)
                ):
                    out.append(n)
                continue
            if self.may_write(n):
                continue
            plain = all(r is None or is_folder(r) for r in (old, new))
            if plain and (n in own or (n in way and (old is None or new is None))):
                continue
            out.append(n)
        # A folder says nothing where a file in it is named.
        above = {p for n in out for p in ancestors(n)}
        return [n for n in out if n not in above]

    # -- the way back --------------------------------------------------------------------
    def restore(self, skip: Iterable[str] = ()) -> list[str]:
        """Put everything back. What cannot be, because git does not have it and there is no
        copy, is returned; it is as the command left it, or gone."""
        kept = set(skip)
        now = scan(self.root, mend=True)
        # A folder with such a one in it stays too.
        kept |= {
            p
            for d in self.aside
            for p in (d, *ancestors(d))
            if is_folder(now.get(d)) and self.rows.get(p) is None
        }
        diff = [n for n in self.changed(now) if n not in kept]
        opened = self._remove(diff, now)
        for n in diff:
            if is_folder(self.rows.get(n)) and not is_folder(now.get(n)):
                self._open(n, opened)
                (self.root / n).mkdir()
                opened.add(n)
        todo = [n for n in diff if (r := self.rows.get(n)) is not None and not is_folder(r)]
        lost = self._write(todo, opened)
        modes = {n for n in diff if is_folder(self.rows.get(n))} | opened
        for n in sorted(modes, key=len, reverse=True):
            if is_folder(self.rows.get(n)):
                os.chmod(self.root / n, stat.S_IMODE(self.rows[n][0]))
        if git(self.root, "rev-parse", "HEAD").stdout.strip() != self.head:
            git(self.root, "update-ref", "HEAD", self.head)  # the commit of this very command
        return lost

    def _open(self, name: str, opened: set[str]) -> None:
        """Make the folder of ``name`` writable; its mode is put back at the end."""
        above = PurePosixPath(name).parent.as_posix()
        at = self.root / above
        if at.stat().st_mode & 0o300 != 0o300:
            os.chmod(at, 0o700)
            opened.add(above)

    def _remove(self, diff: Sequence[str], now: Mapping[str, Row]) -> set[str]:
        opened: set[str] = set()
        for n in reversed(diff):  # what a folder holds comes before it
            old, new = self.rows.get(n), now.get(n)
            if new is None or (old is not None and stat.S_IFMT(old[0]) == stat.S_IFMT(new[0])):
                continue
            self._open(n, opened)
            if is_folder(new):
                (self.root / n).rmdir()
            else:
                (self.root / n).unlink()
        return opened

    def _write(self, names: Sequence[str], opened: set[str]) -> list[str]:
        # `.git` and the attributes first: git reads both for the files after them.
        names = sorted(names, key=lambda n: (n != ".git", not n.endswith(".gitattributes"), n))
        early = [n for n in names if n == ".git"]
        self._place(early, {}, opened)
        rest = [n for n in names if n not in early]
        known = entries(self.root, self.before) if rest else {}
        lost: list[str] = []
        for i in range(0, len(rest), _BATCH):
            lost += self._place(rest[i : i + _BATCH], known, opened)
        return lost

    def _place(
        self, names: Sequence[str], known: Mapping[str, tuple[str, str]], opened: set[str]
    ) -> list[str]:
        """Write these files as they were. Each one is a new file: the old one may have
        another name somewhere."""
        lost: list[str] = []
        files = [n for n in names if n in known and stat.S_ISREG(self.rows[n][0])]
        data = dict(zip(files, blobs(self.root, [known[n][1] for n in files]), strict=True))
        # Line ends that git changes on the way out: the size tells.
        if other := [n for n in files if len(data[n]) != self.rows[n][1]]:
            data |= self._converted(other)
        for n in names:
            row, at = self.rows[n], self.root / n
            part = at.with_name(f".llm-gate-{secrets.token_hex(6)}")
            self._open(n, opened)
            if row[4] and stat.S_ISLNK(row[0]):
                part.symlink_to(row[4])
            elif n in data:
                part.write_bytes(data[n])
            elif n in self.copies:
                shutil.copyfile(self.folder / self.copies[n], part)
            else:
                lost.append(n)
                continue
            if not part.is_symlink():
                os.chmod(part, stat.S_IMODE(row[0]))
            part.replace(at)
        return lost

    def _converted(self, names: Sequence[str]) -> dict[str, bytes]:
        """These files as git checks them out."""
        with tempfile.TemporaryDirectory(prefix="llm-gate-restore-", dir=self.folder) as td:
            env = {"GIT_INDEX_FILE": str(Path(td) / "index")}
            git(self.root, "read-tree", self.before, env=env)
            stdin = b"".join(os.fsencode(n) + b"\0" for n in names)
            args = ("checkout-index", "-z", "--stdin", f"--prefix={td}/tree/")
            git(self.root, *args, env=env, stdin=stdin)
            return {n: (Path(td) / "tree" / n).read_bytes() for n in names}


__all__ = [
    "MAX_COPIES",
    "Guard",
    "Row",
    "blobs",
    "entries",
    "is_folder",
    "put",
    "scan",
    "unreadable",
    "unshare",
]

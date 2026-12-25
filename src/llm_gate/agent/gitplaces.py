# SPDX-License-Identifier: AGPL-3.0-or-later
"""Which repository git uses in a folder, found without running git.

git looks from the folder upwards, and at each level it takes two things for a
repository: an entry named ``.git``, and the folder itself when it holds ``HEAD`` with
``objects`` and ``refs`` (a bare repository) or ``HEAD`` with ``commondir`` (what a
linked worktree has). The second kind needs no special name, so any tool that writes
files can make one, and a project from elsewhere can bring one. Its configuration names
programs and folders like that of any other.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from llm_gate.agent import gitindex

#: The top of a repository, and what tells it from another one in the same place.
Repository = tuple[Path, tuple[Any, ...]]


def repository(at: Path) -> Repository | None:
    """The repository that git would use in ``at``, ``None`` = none."""
    for p in (at, *at.parents):
        if os.path.lexists(p / ".git"):
            return p, _mark(p / ".git")
        if _is_git_folder(p):
            return p, ("bare", *_mark(p))
    return None


def _is_git_folder(p: Path) -> bool:
    if not os.path.lexists(p / "HEAD"):
        return False
    if os.path.lexists(p / "commondir"):
        return True
    return os.path.lexists(p / "objects") and os.path.lexists(p / "refs")


def _mark(git: Path) -> tuple[Any, ...]:
    try:
        if git.is_file():
            with git.open("rb") as f:
                return "file", f.read(4096), git.is_symlink()
        info = git.stat()
        return "folder", info.st_dev, info.st_ino, git.is_symlink()
    except OSError:
        return ("unknown",)


def registered(of: Repository | None, root: Path) -> dict[Path, tuple[Any, ...]]:
    """The repositories below ``root`` that belong to ``of``: the submodules in its index
    (and theirs) that are checked out, and its linked worktrees."""
    out: dict[Path, tuple[Any, ...]] = {}
    if of is None or of[1][0] not in ("file", "folder"):
        return out

    def add(folder: Path) -> bool:
        p = Path(os.path.realpath(folder))
        found = repository(p) if p != root and root in p.parents and p not in out else None
        if found is None or found[0] != p or found[1][0] not in ("file", "folder"):
            return False
        out[p] = found[1]
        return True

    todo = [of[0]]
    while todo:
        top = todo.pop()
        if (top / ".gitmodules").is_file():  # else no index is read for nothing
            names = gitindex.submodules(top) or ()
            todo += [Path(os.path.realpath(top / n)) for n in sorted(names) if add(top / n)]
    try:
        for note in sorted((_common(of[0]) / "worktrees").glob("*/gitdir")):
            add(Path(note.read_text(encoding="utf-8").strip()).parent)
    except (OSError, ValueError):
        pass
    return out


def main_checkout(at: Path) -> tuple[Path, str]:
    """The folder that ``at`` stands for in the repository's main checkout, when it is in
    a linked worktree **that this repository made** (else ``at`` itself), and the name of
    the repository's top folder. Whose notes and passages a run gets depends on it, and a
    folder from elsewhere can bring any ``.git`` file and all that it names."""
    found = repository(at)
    if found is None:
        return at, at.name
    top = found[0]
    if (main := _main_of(top)) is None:
        return at, top.name
    return main / at.relative_to(top), main.name


def _main_of(top: Path) -> Path | None:
    """The main checkout of the linked worktree ``top``; ``None`` = it is none, or not one
    that the repository lists. What ``top`` itself says is believed in nothing: its git
    folder must lie in ``worktrees/`` of the very repository that is the answer, where only
    git writes, and the note in there must lead back."""
    file = top / ".git"
    try:
        if file.is_symlink() or not file.is_file():
            return None
        word, _, where = file.read_text(encoding="utf-8").strip().partition(": ")
        if word != "gitdir":
            return None
        own = Path(os.path.realpath(top / where))
        common = Path(os.path.realpath(own / _line(own / "commondir")))
        if common.name != ".git":  # a submodule, or a worktree of a bare repository
            return None
        if own.parent != common / "worktrees":
            return None
        note = own / _line(own / "gitdir")
        # By its folder: `.git` itself could be a link to the one of a real worktree.
        back = note.name == ".git" and os.path.realpath(note.parent) == os.path.realpath(top)
        return common.parent if back else None
    except (OSError, ValueError):
        return None


def _line(note: Path) -> str:
    text = note.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError(f"{note.name} is empty")
    return text


def _common(top: Path) -> Path:
    """The folder that all worktrees of the repository share."""
    git = top / ".git"
    if git.is_file():
        word, _, where = git.read_text(encoding="utf-8").strip().partition(": ")
        if word != "gitdir":
            raise ValueError("the .git file leads nowhere")
        git = top / where
    note = git / "commondir"
    return git / note.read_text(encoding="utf-8").strip() if note.is_file() else git


__all__ = ["Repository", "main_checkout", "registered", "repository"]

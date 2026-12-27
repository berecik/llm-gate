# SPDX-License-Identifier: AGPL-3.0-or-later
"""The packages of cargo, go and pub that a sandboxed command may read (:mod:`.contained`).

These programs keep the packages of all projects of a person in one place, private ones too.
A command without a network that read one could leave it in a file of the project, and a later
line that fetches would send it. So a command sees of these places only what the lock files of
the project name, **as they are in one commit** that no worker's command had a part in:

* a crate of a registry, or a module of go, whose content has the checksum in the lock;
* a package of pub whose recorded checksum is the one in the lock;
* a dependency from git with the address and the whole commit in the lock, and of its
  repository that commit alone: every ``.git`` below it is covered.

A lock in the worktree counts for nothing: a command could write one with names it guessed.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from llm_gate.agent import plainyaml
from llm_gate.agent.gitrun import run_git

_NAMES = ("Cargo.lock", "go.sum", "pubspec.lock")
_MAX_LOCKS = 50
#: Bytes of one lock file, of one that is YAML, and of all that are read.
_MAX_BYTES, _MAX_YAML, _MAX_TOTAL = 8_000_000, 1_000_000, 16_000_000
#: Crates, and packages of pub, of one project that are shown: each is a mount of its own.
MOST = 1_000
_SHA = re.compile(r"[0-9a-f]{40}(?:[0-9a-f]{24})?")
_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.+-]*")


@dataclass
class Named:
    """What the lock files of one commit name."""

    crates: dict[tuple[str, str], str] = field(default_factory=dict)  # → sha256 of the .crate
    cargo_git: set[tuple[str, str]] = field(default_factory=set)  # (address, commit)
    go: dict[tuple[str, str], str] = field(default_factory=dict)  # (module, version[/go.mod]) → h1
    pub: dict[tuple[str, str], str] = field(default_factory=dict)  # → sha256 of the archive
    pub_git: set[tuple[str, str, str]] = field(default_factory=set)  # (name, address, commit)


def named(root: Path, commit: str) -> Named:
    """Read from git, never from the folder. Without a commit nothing is named."""
    out = Named()
    if not commit:
        return out
    r = run_git(root, ["ls-tree", "-rzl", "--full-tree", commit])
    found = []
    for row in os.fsdecode(r.stdout).split("\0") if r.returncode == 0 else ():
        said, _, name = row.partition("\t")
        mode, _, oid, size = (*said.split(), "", "", "", "")[:4]
        file = name.rpartition("/")[2]
        most = _MAX_YAML if file == "pubspec.lock" else _MAX_BYTES
        fits = size.isdigit() and int(size) <= most
        if fits and file in _NAMES and mode.startswith("100"):
            found.append((name.count("/"), name, oid, int(size)))
    total = 0
    for _, name, oid, length in sorted(found)[:_MAX_LOCKS]:
        if (total := total + length) > _MAX_TOTAL:
            break
        r = run_git(root, ["cat-file", "blob", oid])
        text = r.stdout.decode("utf-8", "replace") if r.returncode == 0 else ""
        read = {"Cargo.lock": _cargo, "go.sum": _go, "pubspec.lock": _pub}
        read[name.rpartition("/")[2]](text, out)
    return out


def _cargo(text: str, out: Named) -> None:
    for row in re.split(r"^\[\[package\]\]\s*$", text, flags=re.MULTILINE)[1:]:
        said = dict(re.findall(r'^(name|version|source|checksum) = "([^"]*)"$', row, re.MULTILINE))
        name, version, source = (said.get(k, "") for k in ("name", "version", "source"))
        if source.startswith("git+"):
            url, _, commit = source.removeprefix("git+").rpartition("#")
            if _SHA.fullmatch(commit):
                out.cargo_git.add((_address(url.partition("?")[0]), commit))
        elif said.get("checksum") and _NAME.fullmatch(name) and _NAME.fullmatch(version):
            out.crates[name, version] = said["checksum"]


def _go(text: str, out: Named) -> None:
    for line in text.splitlines():
        words = line.split()
        if len(words) == 3 and words[2].startswith("h1:"):
            module, version = words[0], words[1]
            if not {"", ".", ".."} & {*module.split("/"), *version.split("/")}:
                out.go[module, version] = words[2]


def _pub(text: str, out: Named) -> None:
    try:
        rows = (plainyaml.load(text, limit=_MAX_YAML) or {}).get("packages") or {}
        for name, row in rows.items():
            what: Any = row.get("description")
            if not isinstance(what, dict) or not _NAME.fullmatch(str(name)):
                continue
            version, commit = str(row.get("version")), str(what.get("resolved-ref"))
            if row.get("source") == "hosted" and what.get("sha256") and _NAME.fullmatch(version):
                out.pub[str(what.get("name") or name), version] = str(what["sha256"])
            elif row.get("source") == "git" and _SHA.fullmatch(commit):
                out.pub_git.add((str(name), _address(str(what.get("url"))), commit))
    except (AttributeError, TypeError, ValueError, RecursionError, MemoryError):
        return


def _address(url: str) -> str:
    """The address of a repository as it can be compared: without a user, a password, the
    ``.git`` and the slash at its end."""
    url = re.sub(r"^([a-z+]+://)[^/@]*@", r"\1", url.strip())
    return url.rstrip("/").removesuffix(".git").casefold()


# -- what a command gets ------------------------------------------------------------------------


@dataclass
class Shown:
    """The packages for the commands of one run."""

    #: (what, where it is seen), in this order: a later one may lie in an earlier one.
    mounts: list[tuple[Path, Path]] = field(default_factory=list)
    cargo: Path | None = None  # a CARGO_HOME
    go: Path | None = None  # a folder for GOPROXY
    left: int = 0  # locked ones that are not looked for, being more than :data:`MOST`


def shown(
    want: Named,
    at: Path,
    *,
    cargo: Path | None,
    go: Sequence[Path],
    pub: Sequence[Path],
    git: bool = True,
) -> Shown:
    """Build in ``at`` what the lock names of these caches: links, and copies of small files.
    ``at`` is a folder that no command writes to; a second call finds what is there.
    ``git=False``: no dependencies from git (where nothing can be laid over their ``.git``)."""
    listed = at / "shown.json"
    if listed.is_file():
        said = json.loads(listed.read_text(encoding="utf-8"))
        mounts, left = [(Path(a), Path(b)) for a, b in said["mounts"]], int(said.get("left", 0))
    else:
        shutil.rmtree(at, ignore_errors=True)
        at.parent.mkdir(parents=True, exist_ok=True)
        part = Path(tempfile.mkdtemp(prefix="packages-part-", dir=at.parent))
        try:
            (part / "empty").mkdir()
            left = max(0, len(want.pub) - MOST)
            left += max(0, len(want.crates) - MOST) if cargo is not None else 0
            mounts = _hosted(want, pub, part)
            if cargo is not None:
                mounts += _registry(want, cargo, part)
            _modules(want, go, part / "go")
            if git:
                mounts += _cargo_git(want, cargo, part) if cargo is not None else []
                mounts += _pub_git(want, pub, part)
            # What was built stands under its final name in the list.
            mounts = [
                (at / a.relative_to(part) if a.is_relative_to(part) else a, b) for a, b in mounts
            ]
            data = {"mounts": [[str(a), str(b)] for a, b in mounts], "left": left}
            (part / "shown.json").write_text(json.dumps(data), encoding="utf-8")
            part.rename(at)
        finally:
            shutil.rmtree(part, ignore_errors=True)
    out = Shown(mounts, left=left)
    out.cargo = at / "cargo" if (at / "cargo").is_dir() else None
    out.go = at / "go" if (at / "go").is_dir() else None
    return out


def _sha256(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _take(what: Path, to: Path) -> None:
    """The file ``what`` also as ``to``."""
    to.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(os.path.realpath(what), to)
    except OSError:
        shutil.copyfile(what, to)


def _tree(tree: Path, part: Path, git: Path | None = None) -> list[tuple[Path, Path]]:
    """The mounts for the folder of one package. Every ``.git`` in it is covered: that of a
    submodule has all commits of its repository. ``git``: what is seen in place of the one at
    the top. A folder that cannot be looked through is not shown."""
    mounts = [(Path(os.path.realpath(tree)), tree)]

    def stop(exc: OSError) -> None:
        raise exc

    try:
        for at, folders, files in os.walk(tree, onerror=stop):
            for name in [n for n in (*folders, *files) if n.casefold() == ".git"]:
                p = Path(at, name)
                if p.is_symlink():
                    return []  # nothing can be laid over a link, and it may lead anywhere
                top = git is not None and p == tree / ".git"
                cover = part / "empty" if name in folders else Path(os.devnull)
                mounts.append((git if git is not None and top else cover, p))
            folders[:] = [n for n in folders if n.casefold() != ".git"]
    except OSError:
        return []
    return mounts


def _registry(want: Named, cargo: Path, part: Path) -> list[tuple[Path, Path]]:
    """Of cargo's registries: the archive of a crate, its unpacked folder, and its lines in the
    index. The rest of an index would tell the names of other crates."""
    mounts, home = list[tuple[Path, Path]](), part / "cargo"
    registries = [d.name for d in (cargo / "registry" / "cache").glob("*") if d.is_dir()]
    for (name, version), checksum in sorted(want.crates.items())[:MOST]:
        for registry in registries:
            file = cargo / "registry" / "cache" / registry / f"{name}-{version}.crate"
            if not file.is_file() or _sha256(file) != checksum:
                continue
            _take(file, home / "registry" / "cache" / registry / file.name)
            source = cargo / "registry" / "src" / registry / f"{name}-{version}"
            if source.is_dir() and (seen := _tree(source, part)):
                link = home / "registry" / "src" / registry / source.name
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(source)
                mounts += seen
            index = cargo / "registry" / "index" / registry
            for entry in ("config.json", ".cache/config.json", f".cache/{_index(name)}"):
                to = home / "registry" / "index" / registry / entry
                if (index / entry).is_file() and not to.exists():
                    _take(index / entry, to)
            break
    return mounts


def _index(crate: str) -> str:
    """Where a crate stands in the index of a registry."""
    n = crate.lower()
    if len(n) < 4:
        return f"{len(n)}/{n[0]}/{n}" if len(n) == 3 else f"{len(n)}/{n}"
    return f"{n[:2]}/{n[2:4]}/{n}"


def _modules(want: Named, downloads: Sequence[Path], to: Path) -> None:
    """A folder as ``GOPROXY`` has it. ``go.sum`` has a line for the module and one for its
    ``go.mod``."""
    for (module, said), checksum in want.go.items():
        version = said.removesuffix("/go.mod")
        folder = Path(_escaped(module), "@v")
        for d in downloads:
            stem = d / folder / _escaped(version)
            if said != version:
                file = stem.with_name(f"{stem.name}.mod")
                same = file.is_file() and _h1_of_mod(file) == checksum
            else:
                file, note = (stem.with_name(f"{stem.name}.{x}") for x in ("zip", "ziphash"))
                same = file.is_file() and note.is_file()
                same = same and note.read_text(encoding="utf-8").strip() == checksum
            if not same:
                continue
            info = stem.with_name(f"{stem.name}.info")
            for f in (file, info):
                if f.is_file() and not (to / folder / f.name).exists():
                    _take(f, to / folder / f.name)
            break


def _escaped(name: str) -> str:
    return re.sub(r"[A-Z]", lambda m: "!" + m[0].lower(), name)


def _h1_of_mod(file: Path) -> str:
    whole = hashlib.sha256(f"{_sha256(file)}  go.mod\n".encode()).digest()
    return "h1:" + base64.b64encode(whole).decode()


def _hosted(want: Named, homes: Sequence[Path], part: Path) -> list[tuple[Path, Path]]:
    out = list[tuple[Path, Path]]()
    for (name, version), checksum in sorted(want.pub.items())[:MOST]:
        for home in homes:
            for note in home.glob(f"hosted-hashes/*/{name}-{version}.sha256"):
                folder = home / "hosted" / note.parent.name / f"{name}-{version}"
                if folder.is_dir() and note.read_text(encoding="utf-8").strip() == checksum:
                    out += _tree(folder, part)
    return out


# -- dependencies from git ----------------------------------------------------------------------


def _git(at: Path, *args: str, stdin: bytes = b"", bare: bool = True) -> str:
    r = run_git(at, args, stdin=stdin, bare=bare)
    if r.returncode:
        raise subprocess.SubprocessError(f"git {args[0]}")
    return os.fsdecode(r.stdout).strip()


def _only(repo: Path, commits: Iterable[str], own: Path) -> None:
    """A repository in ``own`` with these commits of ``repo`` and nothing before or beside."""
    own.mkdir(parents=True)
    _git(own, "init", "-q", "--bare", "--template=", bare=False)
    wanted = set[str]()
    for commit in commits:
        wanted |= {commit, _git(repo, "rev-parse", f"{commit}^{{tree}}")}
        for row in _git(repo, "ls-tree", "-rtz", commit).split("\0"):
            _, kind, oid = (*row.partition("\t")[0].split(), "", "", "")[:3]
            if kind in ("blob", "tree"):
                wanted.add(oid)
    pack = own / "objects" / "pack" / "pack"
    pack.parent.mkdir(parents=True, exist_ok=True)
    names = "".join(f"{o}\n" for o in sorted(wanted)).encode()
    _git(repo, "pack-objects", "-q", str(pack), stdin=names)
    (own / "shallow").write_text("".join(f"{c}\n" for c in sorted(commits)), encoding="utf-8")


def _cargo_git(want: Named, cargo: Path, part: Path) -> list[tuple[Path, Path]]:
    mounts = list[tuple[Path, Path]]()
    for repo in sorted((cargo / "git" / "db").glob("*")) if want.cargo_git else ():
        try:
            lines = (repo / "FETCH_HEAD").read_text(encoding="utf-8", errors="replace")
            urls = {_address(x.split()[-1]) for x in lines.splitlines() if x.split()}
            here = {c for url, c in want.cargo_git if url in urls and _has(repo, c)}
            if not here:
                continue
            own = part / "cargo" / "git" / "db" / repo.name
            _only(repo, here, own)
            for tree in sorted((cargo / "git" / "checkouts" / repo.name).glob("*")):
                commit = (
                    _git(tree, "rev-parse", "HEAD", bare=False) if (tree / ".git").is_dir() else ""
                )
                if commit not in here:
                    continue
                alone = part / "trees" / f"{repo.name}-{tree.name}"
                _only(repo, [commit], alone)
                _git(alone, "config", "core.bare", "false")
                _git(alone, "update-ref", "--no-deref", "HEAD", commit)
                if not (seen := _tree(tree, part, alone)):
                    continue
                # cargo looks for the shortest name that the commit has in its repository.
                short = _git(own, "rev-parse", "--short=7", commit)
                link = part / "cargo" / "git" / "checkouts" / repo.name / short
                link.parent.mkdir(parents=True, exist_ok=True)
                link.symlink_to(tree)
                mounts += seen
        except (OSError, subprocess.SubprocessError):
            continue
    return mounts


def _has(repo: Path, commit: str) -> bool:
    return run_git(repo, ["cat-file", "-e", f"{commit}^{{commit}}"], bare=True).returncode == 0


def _pub_git(want: Named, homes: Sequence[Path], part: Path) -> list[tuple[Path, Path]]:
    """pub has the commit in the name of the folder, and in its repository the way to the one
    it was copied from, which knows the address."""
    mounts = list[tuple[Path, Path]]()
    for home in homes if want.pub_git else ():
        for _, url, commit in sorted(want.pub_git):
            for tree in sorted((home / "git").glob(f"*-{commit}")):
                if not (tree / ".git").is_dir():
                    continue
                try:
                    known = {*_remotes(tree)}
                    for up in [u for u in known if Path(u).is_relative_to(home / "git" / "cache")]:
                        known |= {*_remotes(Path(up), bare=True)}
                except (OSError, subprocess.SubprocessError):
                    continue
                if url in {_address(u) for u in known}:
                    mounts += _tree(tree, part)
    return mounts


def _remotes(at: Path, *, bare: bool = False) -> list[str]:
    args = ["config", "--local", "--get-regexp", r"^remote\..*\.url$"]
    said = run_git(at, args, bare=bare)
    return [x.partition(" ")[2] for x in os.fsdecode(said.stdout).splitlines()]


__all__ = ["MOST", "Named", "Shown", "named", "shown"]

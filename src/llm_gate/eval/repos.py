# SPDX-License-Identifier: AGPL-3.0-or-later
"""Repos the harness reads: where they come from, how their tests run.

A :class:`RepoSpec` is stored in the task set, so a run needs nothing but the
task file and the local mirrors. The mirror is a ``git clone --mirror`` under
the work directory; task copies are made with ``git archive`` — plain files, no
``.git``, so a model can never read the answer commit from the history.
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
import tarfile
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

PY_CONFIGS = ("pytest.ini", "pyproject.toml", "tox.ini", "setup.cfg")


@dataclass(frozen=True)
class RepoSpec:
    id: str  # manifest id, e.g. laptop-dev:myproject
    name: str  # short name used in task ids and RAG filters
    source: str  # git URL or path the mirror is cloned from
    python: str = ""  # interpreter for tests ("" = no Python tests)
    ro_paths: tuple[str, ...] = ()  # extra read-only binds (the venv)
    pythonpath: tuple[str, ...] = ()  # repo-relative dirs put on PYTHONPATH for tests
    blocked: tuple[str, ...] = ()  # repo-relative files never shown to a model
    held_out: bool = False
    owner_emails: tuple[str, ...] = ()
    extra: Mapping[str, Any] = field(default_factory=dict)

    def to_json(self) -> dict[str, Any]:
        d = asdict(self)
        d["extra"] = dict(self.extra)
        return d

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> RepoSpec:
        return cls(
            id=str(d["id"]),
            name=str(d["name"]),
            source=str(d["source"]),
            python=str(d.get("python", "")),
            ro_paths=tuple(str(x) for x in d.get("ro_paths", ())),
            pythonpath=tuple(str(x) for x in d.get("pythonpath", ())),
            blocked=tuple(str(x) for x in d.get("blocked", ())),
            held_out=bool(d.get("held_out", False)),
            owner_emails=tuple(str(x) for x in d.get("owner_emails", ())),
            extra=dict(d.get("extra") or {}),
        )

    def is_blocked(self, rel: str) -> bool:
        p = PurePosixPath(rel)
        return any(
            p == PurePosixPath(b) or PurePosixPath(b) in p.parents for b in self.blocked
        ) or p.name.startswith(".env")


def git(repo: Path, *args: str, input_: bytes | None = None) -> bytes:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        input=input_,
    ).stdout


def git_text(repo: Path, *args: str) -> str:
    return git(repo, *args).decode("utf-8", "replace")


def by_name(specs: Sequence[RepoSpec]) -> dict[str, RepoSpec]:
    """The specs by name, which is how tasks and mirrors refer to them. Two
    different repositories under one name are an error."""
    out: dict[str, RepoSpec] = {}
    for s in specs:
        had = out.setdefault(s.name, s)
        if (had.id, had.source) != (s.id, s.source):
            raise ValueError(f"two repositories are named {s.name!r}: {had.id} and {s.id}")
    return out


def _same_source(a: str, b: str) -> bool:
    return a == b or os.path.realpath(a) == os.path.realpath(b)


def mirror(spec: RepoSpec, mirrors: Path) -> Path:
    """A local mirror of ``spec.source`` (cloned once, fetched on later calls).
    One that was cloned from somewhere else is an error."""
    dest = mirrors / f"{spec.name}.git"
    if dest.exists():
        origin = git_text(dest, "config", "--get", "remote.origin.url").strip()
        if not _same_source(origin, spec.source):
            raise ValueError(f"{dest} is a mirror of {origin}, not of {spec.source}: remove it")
        subprocess.run(
            ["git", "-C", str(dest), "fetch", "--quiet", "--prune"],
            check=False,
            capture_output=True,
        )
    else:
        mirrors.mkdir(parents=True, exist_ok=True)
        tmp = Path(tempfile.mkdtemp(prefix=f".{spec.name}-", dir=mirrors))
        try:
            subprocess.run(
                [
                    "git",
                    "clone",
                    "--quiet",
                    "--mirror",
                    spec.source,
                    str(tmp / "m"),
                ],
                check=True,
                capture_output=True,
            )
            try:
                (tmp / "m").rename(dest)
            except OSError:
                if not dest.exists():  # not a lost race with a parallel run
                    raise
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    return dest


def export(mirror_dir: Path, rev: str, dest: Path, *, drop: Sequence[str] = ()) -> None:
    """Files of ``rev`` into ``dest`` (no ``.git``); ``drop`` paths are left out."""
    data = git(mirror_dir, "archive", "--format=tar", rev)
    dest.mkdir(parents=True, exist_ok=True)
    dropped = {PurePosixPath(d) for d in drop}
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        members = []
        for m in tar.getmembers():
            p = PurePosixPath(m.name)
            if p in dropped or any(d in p.parents for d in dropped):
                continue
            if m.issym() or m.islnk():
                continue  # no links out of the sandbox
            members.append(m)
        tar.extractall(dest, members=members, filter="data")


def show(mirror_dir: Path, rev: str, rel: str) -> bytes | None:
    try:
        return git(mirror_dir, "show", f"{rev}:{rel}")
    except subprocess.CalledProcessError:
        return None


def pytest_cwd(root: Path, test_rel: str) -> str:
    """The directory pytest runs from for ``test_rel``: the nearest ancestor with
    a pytest-style config, else the repo root (returned repo-relative)."""
    p = PurePosixPath(test_rel).parent
    while True:
        d = root / p
        for name in PY_CONFIGS:
            f = d / name
            if f.is_file() and (
                name != "pyproject.toml" or "[tool.pytest" in f.read_text("utf-8", "replace")
            ):
                return str(p) if str(p) != "." else ""
        if str(p) in ("", "."):
            return ""
        p = p.parent


def is_python_test(rel: str) -> bool:
    p = PurePosixPath(rel)
    if p.suffix != ".py":
        return False
    return (
        p.name.startswith("test_")
        or p.name.endswith("_test.py")
        or p.name == "conftest.py"
        or any(part in ("tests", "test") for part in p.parts[:-1])
    )

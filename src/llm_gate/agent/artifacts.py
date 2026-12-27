# SPDX-License-Identifier: AGPL-3.0-or-later
"""What builds leave behind in a new project (``llm-gate new``): compiled files
that are no part of a change, and lock files that no longer fit their manifest.
See docs/NEW-PROJECT.md §4."""

from __future__ import annotations

import json
import re
import tempfile
import tomllib
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from llm_gate.agent import plainfile
from llm_gate.agent.gitrun import run_git
from llm_gate.agent.workspace import Diff, git, snapshot, tree_diff

#: ELF, static library, WebAssembly, Java class or universal Mach-O, Mach-O.
_COMPILED = (
    (b"\x7fELF", b"!<arch>\n", b"\0asm", b"\xca\xfe\xba\xbe")
    + (b"\xcf\xfa\xed\xfe", b"\xce\xfa\xed\xfe")
    + (b"\xfe\xed\xfa\xcf", b"\xfe\xed\xfa\xce")
)


def is_compiled(data: bytes) -> bool:
    """Whether a compiler wrote this. The content says so, not the name: Go names
    a program after its module, and nobody writes one of these by hand."""
    windows = data.startswith(b"MZ") and b"\0" in data[:1024]
    return windows or data.startswith(_COMPILED)


def _bytes(root: Path, *args: str, env: dict[str, str], stdin: bytes = b"") -> bytes | None:
    r = run_git(root, args, env=env, stdin=stdin)
    return r.stdout if r.returncode == 0 else None


def without_compiled(
    root: Path, diff: str, files: list[dict[str, str]]
) -> tuple[str, list[dict[str, str]], list[str], list[str]]:
    """``diff`` (against ``root`` as it is) and its files without the compiled
    ones; then those it would add, and those it would change. Everything else in
    it stays. A diff that does not apply comes back as it is."""
    if not diff.strip():
        return diff, files, [], []
    before = snapshot(root)
    added: list[str] = []
    changed: list[str] = []
    with tempfile.TemporaryDirectory(prefix="llm-gate-index-") as td:
        env = {"GIT_INDEX_FILE": str(Path(td) / "index")}
        git(root, "read-tree", before, env=env)
        apply = ("apply", "--cached", "--whitespace=nowarn", "-")
        whole = diff.patch if isinstance(diff, Diff) else diff
        if _bytes(root, *apply, env=env, stdin=whole.encode("utf-8")) is None:
            return diff, files, [], []
        after = git(root, "write-tree", env=env).stdout.strip()
        # ":<mode> <mode> <sha> <sha> <status>" NUL path NUL, not quoted
        raw = git(root, "diff-tree", "-r", "-z", "--no-renames", before, after).stdout.split("\0")
        for meta, name in zip(raw[::2], raw[1::2], strict=False):
            old_mode, new_mode, old, new, status = meta.removeprefix(":").split()
            if not new_mode.startswith("100"):  # deleted, a link, a submodule
                continue
            if not is_compiled(_bytes(root, "cat-file", "blob", new, env=env) or b""):
                continue
            (added if status == "A" else changed).append(name)
            git(root, "update-index", "--force-remove", "--", name, env=env)
            if status != "A":
                put_back = f"{old_mode},{old},{name}"
                git(root, "update-index", "--add", "--cacheinfo", put_back, env=env)
        if not added and not changed:
            return diff, files, [], []
        after = git(root, "write-tree", env=env).stdout.strip()
    return *tree_diff(root, before, after), added, changed


def ignore_files(root: Path, names: Iterable[str]) -> None:
    """Add exactly these files to the project's ``.gitignore``. A *folder* that
    gets the name later is source (a Go package) and stays visible."""
    lines = ""
    for name in names:
        if "\n" not in name:
            path = re.sub(r"([\\*?\[ ])", r"\\\1", name)
            lines += f"/{path}\n!/{path}/\n"
    if lines:
        p = root / ".gitignore"
        if p.is_symlink():
            raise OSError(f"{p} is a link: llm-gate does not write through it")
        text = plainfile.read_text(root, p.name) if p.exists() else ""
        p.write_text(text + ("\n" if text and text[-1] != "\n" else "") + lines, encoding="utf-8")


# -- lock files ------------------------------------------------------------------------------

#: Lock file -> the manifest it is made from. Not ``go.sum``: the go command itself
#: refuses to build when it does not fit ``go.mod``, so `make check` is red then.
MANIFESTS = {
    **dict.fromkeys(("uv.lock", "poetry.lock", "pdm.lock"), "pyproject.toml"),
    **dict.fromkeys(("package-lock.json", "npm-shrinkwrap.json"), "package.json"),
    **dict.fromkeys(("pnpm-lock.yaml", "yarn.lock", "bun.lock", "bun.lockb"), "package.json"),
    "Pipfile.lock": "Pipfile",
    "Cargo.lock": "Cargo.toml",
    "Gemfile.lock": "Gemfile",
    "composer.lock": "composer.json",
    "pubspec.lock": "pubspec.yaml",
}

#: Runs in the sandbox without a network. The package cache is read-only there and uv
#: wants to write to it, so it gets links to it in the sandbox's own /tmp.
UV_LOCK = (
    'cp -rs "$UV_CACHE_DIR" /tmp/uv-cache 2>/dev/null; rm -f /tmp/uv-cache/.lock; '
    "UV_CACHE_DIR=/tmp/uv-cache uv lock --offline"
)


def uv_packages(text: str) -> set[str]:
    """The packages from outside the project in a ``uv.lock``, with their versions."""
    own = {"virtual", "editable", "directory"}
    return {
        f"{p.get('name')} {p.get('version', '')}".strip()
        for p in tomllib.loads(text).get("package", [])
        if own.isdisjoint(p.get("source", {}))
    }


def npm_unlocked(manifest: str, lock: str) -> list[str]:
    """Dependencies that ``package.json`` asks for and its lock file does not know, or
    knows with another range: ``npm ci`` may refuse them. One that is only gone does
    no harm."""
    kinds = ("dependencies", "devDependencies", "optionalDependencies", "peerDependencies")

    def wanted(d: dict[str, Any]) -> set[tuple[str, str]]:
        return {(n, str(v)) for k in kinds for n, v in (d.get(k) or {}).items()}

    locked = json.loads(lock).get("packages", {}).get("")
    if locked is None:  # the format of npm 6 does not repeat the manifest
        return []
    return sorted({f"{n} {v}" for n, v in wanted(json.loads(manifest)) - wanted(locked)})


__all__ = [
    "MANIFESTS",
    "UV_LOCK",
    "ignore_files",
    "is_compiled",
    "npm_unlocked",
    "uv_packages",
    "without_compiled",
]

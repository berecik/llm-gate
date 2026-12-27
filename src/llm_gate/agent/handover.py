# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a module of ``llm-gate add`` leaves for the person who merges it (docs/NEW-PROJECT.md
§9), written by code from what is there: how its packages are installed, a root README where
the project has none, and no header that says of a new file that somebody else wrote it."""

from __future__ import annotations

import os
import posixpath
import re
import shlex
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from llm_gate.agent import plainfile
from llm_gate.agent.gitrun import run_git
from llm_gate.agent.spec import SetupStep
from llm_gate.agent.workspace import git

# -- how it is installed ---------------------------------------------------------------------

#: Commands that install what a manifest or lock file says, and name no package.
_PLAIN = re.compile(
    r"(?:(?:npm|pnpm|yarn|bun) (?:ci|install|i)|yarn|uv sync|poetry install|(?:flutter|dart) pub get)"
    r"(?: --?[\w-]+(?:=\S+)?)*"
)
#: Lock file → the command, and the folder that is there afterwards. The first one counts.
_LOCKS = (
    ("package-lock.json", "npm ci", "node_modules"),
    ("npm-shrinkwrap.json", "npm ci", "node_modules"),
    ("pnpm-lock.yaml", "pnpm install --frozen-lockfile", "node_modules"),
    ("yarn.lock", "yarn install", "node_modules"),
    ("bun.lock", "bun install --frozen-lockfile", "node_modules"),
    ("uv.lock", "uv sync --locked", ".venv"),
    ("poetry.lock", "poetry install", ".venv"),
    ("pubspec.lock", "flutter pub get", ".dart_tool"),
)


@dataclass(frozen=True)
class Install:
    cwd: str
    command: str
    makes: str = ""  # the folder that it leaves, when it is there now

    @property
    def line(self) -> str:
        return f"cd {shlex.quote(self.cwd)} && {self.command}"


def install_steps(root: Path, path: str, setup: Iterable[SetupStep]) -> list[Install]:
    """How the packages of the module in ``path`` are installed again: from its lock files. The
    setup's own command comes first where it only installed what was written down already."""
    said = {
        posixpath.normpath(s.cwd): " ".join(s.command.split())
        for s in setup
        if _PLAIN.fullmatch(" ".join(s.command.split()))
    }
    names = git(root, "ls-files", "-coz", "--exclude-standard", "--", path).stdout.split("\0")
    out: dict[str, Install] = {}
    for name, command, makes in _LOCKS:
        for n in sorted(x for x in names if PurePosixPath(x).name == name):
            cwd = PurePosixPath(n).parent.as_posix()
            if cwd in out:
                continue
            own, tools = said.get(cwd, ""), {command.split()[0]}
            if name == "pubspec.lock":
                tools.add("dart")
            # `npm install` may change the lock file that is there.
            keep = own.split(" ")[0] in tools - {"npm"}
            there = makes if (root / cwd / makes).is_dir() else ""
            out[cwd] = Install(cwd, own if keep else command, there)
    return [out[c] for c in sorted(out)]


def make_section(
    mid: str, check: str, target: str, steps: Sequence[Install], *, install: bool
) -> str:
    """The lines of the root Makefile. ``target``: what runs the check of the module too,
    ``""`` = nothing; ``install``: is there an `install` that can install it too?"""
    names = [*([f"check-{mid}"] if target else []), *([f"install-{mid}"] if steps else [])]
    rows = [f".PHONY: {' '.join(names)}"]
    if target:
        rows += [f"{target}: check-{mid}", f"check-{mid}:"]
        # Without this the first thing that the person reads is "vitest: No such file".
        gone = (
            f"echo 'The packages of {mid} are not installed. Run: make install-{mid}' >&2; exit 1"
        )
        for s in steps:
            if s.makes:
                folder = _make(shlex.quote(f"{s.cwd}/{s.makes}"))
                rows.append(f"\t@test -d {folder} || {{ {gone}; }}")
        rows.append(f"\t$(MAKE) -f {check} check")
    if steps:
        rows += [f"install: install-{mid}"] if install else []
        rows += [f"install-{mid}:", *(f"\t{_make(s.line)}" for s in steps)]
    return "\n".join(rows)


def _make(text: str) -> str:
    return text.replace("$", "$$")


# -- a root README ---------------------------------------------------------------------------

#: What a target is for, by its name alone.
_KINDS = (
    ("Install", r"(?:install|setup|bootstrap|deps)"),
    ("Database", r"(?:db|database|migrate|migrations|seed)"),
    ("Test", r"(?:test|tests|check|lint|e2e|smoke)"),
    ("Run", r"(?:run|start|serve|dev|up)"),
)


def has_readme(*folders: Path) -> bool:
    return any(
        n.casefold().split(".")[0] == "readme" for f in folders if f.is_dir() for n in os.listdir(f)
    )


def root_readme(
    root: Path, name: str, targets: Iterable[str], services: Iterable[tuple[str, str, str]]
) -> str:
    """A short README of facts: make targets that are there, and the parts (id, folder, stack)
    with their own README where they have one. What the targets do is not known here."""
    out = [f"# {name}"]
    found, left = [], list(dict.fromkeys(targets))
    for title, words in _KINDS:
        mine = [t for t in left if re.fullmatch(rf"{words}(?:[-_.][\w.-]+)?", t)]
        left = [t for t in left if t not in mine]
        if mine:
            found.append(f"- {title}: {', '.join(f'`make {t}`' for t in mine[:12])}")
    if found:
        out.append("## Commands\n\nTargets of the `Makefile`:\n\n" + "\n".join(found))
    parts = []
    for sid, path, stack in services:
        if path == ".":
            continue
        row = f"- {sid} ({stack}) in `{path}/`" if stack else f"- {sid} in `{path}/`"
        if plainfile.is_file(root, Path(path, "README.md")):
            row += f": [{path}/README.md]({path}/README.md)"
        parts.append(row)
    if parts:
        out.append("## Parts\n\n" + "\n".join(parts))
    return "\n\n".join(out) + "\n"


# -- who wrote this file? --------------------------------------------------------------------

_TOP = 5  # lines at the beginning of a file that are looked at
_BY_HAND = re.compile(
    r"\b(?:written|created|made|maintained|edited)\s+(?:(?:entirely|completely|only)\s+)?"
    r"(?:by\s+hand|manually|by\s+an?\s+(?:human|person))\b",
    re.IGNORECASE,
)
#: No "generated by": a tool that a builder ran may really have written the file.
_BY_TOOL = re.compile(
    r"\b(?:written|created|scaffolded|bootstrapped)\s+(?:(?:once|initially|automatically)\s+)?"
    r"(?:by|with)\s+\S",
    re.IGNORECASE,
)
#: A line that is a comment as a whole, by the ending of the file.
_HASH = re.compile(r"#(?!!)\s*(.*\S)")
_SLASH = re.compile(r"(?:///?|/\*\*?|\*(?!/))\s*(.*?\S)\s*(?:\*/)?")
_MARKUP = re.compile(r"<!--\s*(.*?\S)\s*-->")
_COMMENTS = {
    **dict.fromkeys((".py", ".sh", ".yaml", ".yml", ".toml", ".mk", ".rb"), _HASH),
    **dict.fromkeys((".js", ".jsx", ".mjs", ".cjs", ".ts", ".tsx", ".css", ".scss"), _SLASH),
    **dict.fromkeys((".rs", ".go", ".dart", ".java", ".kt", ".swift"), _SLASH),
    **dict.fromkeys((".md", ".html", ".vue", ".svelte"), _MARKUP),
}


def without_headers(root: Path, base: str, name: str, before: str = "") -> tuple[str, list[str]]:
    """The text of the file ``name``, which an agent wrote, without the comment lines at its top
    that say who wrote it and cannot be true: *written by hand*, and *created by* some tool when
    another file of the commit ``base`` has the same line, from which it was copied. And these
    lines.
    ``before``: the file as it was; what it said already may be true."""
    pattern = _COMMENTS.get(PurePosixPath(name).suffix)
    if pattern is None:
        return "", []
    try:
        text = plainfile.read_bytes(root, name).decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return "", []
    lines, gone = text.splitlines(keepends=True), list[str]()
    for i, line in reversed(list(enumerate(lines[:_TOP]))):
        bare = line.strip()
        m = pattern.fullmatch(bare)
        # The first line of a longer comment opens it, and the last one closes it.
        if m is None or m[1] in before or bare.startswith("/*") != bare.endswith("*/"):
            continue
        if not (_BY_HAND.search(m[1]) or (_BY_TOOL.search(m[1]) and _known(root, base, m[1]))):
            continue
        gone.insert(0, m[1])
        del lines[i]
        if i == 0:
            while lines and not lines[0].strip():
                del lines[0]
    return "".join(lines), gone


def _known(root: Path, base: str, said: str) -> bool:
    return run_git(root, ["grep", "-qIF", "-e", said, base]).returncode == 0


__all__ = [
    "Install",
    "has_readme",
    "install_steps",
    "make_section",
    "root_readme",
    "without_headers",
]

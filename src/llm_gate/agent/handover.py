# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a module of ``llm-gate add`` leaves for the person who merges it (docs/NEW-PROJECT.md
§9), written by code from what is there: how its packages are installed, a root README where
the project has none, and no header that says of a new file that somebody else wrote it."""

from __future__ import annotations

import os
import posixpath
import re
import shlex
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from llm_gate.agent import plainfile
from llm_gate.agent.gitrun import run_git
from llm_gate.agent.spec import SetupStep
from llm_gate.agent.webtext import one_line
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
    r"\b(?:written|created|made)\s+(?:(?:entirely|completely|only)\s+)?"
    r"(?:by\s+hand|manually|by\s+an?\s+(?:human|person))\b",
    re.IGNORECASE,
)
#: No "generated by": a tool that a builder ran may really have written the file.
_BY_TOOL = re.compile(
    r"\b(?:written|created|scaffolded|bootstrapped)\s+(?:(?:once|initially|automatically)\s+)?"
    r"(?:by|with)\s+\S",
    re.IGNORECASE,
)
#: A line with one of these says more than who wrote the file: a licence, a mark of a generator,
#: an order to a tool, a credit. It stays, whatever else is in it.
_STAYS = re.compile(
    r"copyright|licen[cs]e|spdx|all rights reserved|generated|do not edit|coding:|type:|eslint|noqa"
    r"|pragma|lint"
    # whose work it is, or was
    r"|based on|adapted from|derived from|permission|\bcc-|credit|contributors|courtesy|thanks to"
    r"|na podstawie|za zgodą|autorstwa",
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


#: "This page was written by …": a line of prose that speaks of its own file.
_OF_ITSELF = re.compile(
    r"\W*(?:this\s+(?:file|page|document|readme|module|folder|app)\b.{0,40}?\b)?"
    r"(?:was\s+|is\s+)?(?:written|created|made|scaffolded|bootstrapped|generated)\b",
    re.IGNORECASE,
)


def _kept(before: str, now: str) -> bool:
    """Is more than half of what stood in a file still there?"""
    old = [x.strip() for x in before.splitlines() if x.strip()]
    left = {x.strip() for x in now.splitlines()}
    return 2 * sum(x in left for x in old) > len(old)


def without_headers(
    root: Path, base: str, name: str, before: str = "", *, prose: bool = False
) -> tuple[str, list[str]]:
    """The text of the file ``name``, which an agent wrote, without the comment lines at its top
    that say who wrote it and cannot be true: *written by hand*, and *created by* some tool when
    another file of the commit ``base`` has the same line, from which it was copied. And these
    lines.
    ``before``: the file as it was; what it said already may be true. ``prose``: it is a document.
    One that the agent wrote anew, with at most half of the old lines left, keeps no such line
    of the old one either, and there a sentence about the file itself counts like a comment."""
    return _headers(root, base, name, before, prose)[:2]


def _headers(
    root: Path, base: str, name: str, before: str, prose: bool
) -> tuple[str, list[str], list[str]]:
    """:func:`without_headers`, and the lines that may be as wrong but are left: they say
    something else too, or are not in the comment at the very top."""
    pattern = _COMMENTS.get(PurePosixPath(name).suffix)
    if pattern is None:
        return "", [], []
    try:
        text = plainfile.read_bytes(root, name).decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return "", [], []
    anew = prose and bool(before.strip()) and not _kept(before, text)
    lines, gone, left = text.splitlines(keepends=True), list[str](), list[str]()
    top = _comment_at_top(lines, pattern)
    fence = next((i for i, x in enumerate(lines) if x.lstrip().startswith(("```", "~~~"))), _TOP)
    for i in reversed(range(min(_TOP, len(lines)))):
        bare = lines[i].strip()
        m = pattern.fullmatch(bare)
        own = anew and i < fence
        said = m[1] if m else bare if own and _OF_ITSELF.match(bare) else ""
        if not said or (said in before and not own):
            continue
        tool = _BY_TOOL.search(said)
        if not (_BY_HAND.search(said) or (tool and (own or _known(root, base, said)))):
            continue
        # The first line of a longer comment opens it, and the last one closes it.
        edge = bare.startswith("/*") != bare.endswith("*/")
        if _STAYS.search(said) or not (own or i in top) or edge:
            left.insert(0, said)
            continue
        gone.insert(0, said)
        del lines[i]
        while i == 0 and lines and not lines[0].strip():
            del lines[0]
    return "".join(lines), gone, left


def _comment_at_top(lines: Sequence[str], pattern: re.Pattern[str]) -> set[int]:
    """The lines of the unbroken comment that a file begins with, before any code. A first line
    `#!…` may stand above it. What is not surely a comment ends it."""
    out: set[int] = set()
    inside = False  # of a /* … */ with several lines
    for i, line in enumerate(lines[:_TOP]):
        bare = line.strip()
        if i == 0 and bare.startswith("#!"):
            continue
        if inside:
            if "*/" in bare.removesuffix("*/"):
                break  # code after its end
            inside = not bare.endswith("*/")
        elif pattern is _SLASH and bare.startswith("/*"):
            if "*/" in bare[2:].removesuffix("*/"):
                break
            inside = not bare[2:].endswith("*/")
        elif not pattern.fullmatch(bare) or bare.startswith("*") or "-->" in bare[:-3]:
            break
        out.add(i)
    return out


def headers_said(name: str, gone: Sequence[str]) -> str:
    return (
        f"{name}: an agent wrote this file, so llm-gate took out what its top said of "
        f"who did: {one_line('; '.join(gone), 300)}"
    )


def headers_left(name: str, left: Sequence[str]) -> str:
    return (
        f"{name}: an agent wrote this file, and its first lines may say something else of who did; "
        f"llm-gate left them, look at them: {one_line('; '.join(left), 300)}"
    )


def clean_file(
    root: Path, base: str, name: str, before: str = "", *, prose: bool = False
) -> list[str]:
    """:func:`without_headers` in place; what the person is told."""
    text, gone, left = _headers(root, base, name, before, prose)
    if gone:
        (root / name).write_bytes(text.encode("utf-8"))
    return [
        *([headers_said(name, gone)] if gone else []),
        *([headers_left(name, left)] if left else []),
    ]


def clean_new_files(root: Path, base: str, files: Iterable[Mapping[str, str]]) -> list[str]:
    """:func:`clean_file` for the files that a run has created. ``files``: as
    :func:`.workspace.tree_diff` lists them."""
    new = [f["path"] for f in files if f["change"] == "added"]
    return [said for n in new for said in clean_file(root, base, n)]


def _known(root: Path, base: str, said: str) -> bool:
    return run_git(root, ["grep", "-qIF", "-e", said, base]).returncode == 0


__all__ = [
    "Install",
    "clean_file",
    "clean_new_files",
    "has_readme",
    "install_steps",
    "make_section",
    "root_readme",
    "without_headers",
]

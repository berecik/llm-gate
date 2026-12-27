# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a document says is there, held against what is there: make targets, npm scripts,
files and folders (docs/NEW-PROJECT.md §7). Only what can be looked up; no program is started."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable
from pathlib import Path, PurePosixPath
from typing import Any

from llm_gate.agent import plainfile
from llm_gate.agent.checks import _MAKE_TARGET
from llm_gate.agent.workspace import git

_FENCE = re.compile(r"^[ \t]*```.*?^[ \t]*```", re.DOTALL | re.MULTILINE)
_SPAN = re.compile(r"(\bno\s+(?:such\s+)?)?`([^`\n]+)`", re.IGNORECASE)
_LINK = re.compile(r"\]\(<?([^)\s>#]+)")
_COMMAND = re.compile(r"&&|\|\||;|\|")
#: The last: what the root Makefile of a new project hands on to (:mod:`.newjudge`).
_MAKEFILES = ("GNUmakefile", "makefile", "Makefile", "project.mk")
#: A plain path: no address, route, pattern, placeholder or scoped package.
_PATH = re.compile(r"(?:\.{1,2}/)*[\w.][\w.()\[\]@-]*(?:/[\w.()\[\]@-]+)*/?")
_MEDIA = re.compile(r"(?:application|text|image|audio|video|font|multipart|message|model)/")
_FILE = re.compile(
    r"\.(?:py|pyi|js|jsx|mjs|cjs|ts|tsx|json|toml|ya?ml|md|html|css|mk|sh|rs|go|sql|ini|cfg)$"
)
#: Endings of files, not files: `.js`, `.d.ts`; and names of things that end like one.
_NO_FILE = re.compile(
    r"(?:\.(?:d|test|spec|stories|module|config|min))?\.[A-Za-z]\w*"
    r"|(?:Node|Next|Nuxt|Vue|Nest|Express|Three|Alpine|Ember|Chart|D3)\.js"
)
#: What is made later, or by a person.
_MADE = re.compile(
    r"(?:^|/)(?:\.env[\w.-]*|node_modules|\.?venv|dist|build|coverage|target|__pycache__)(?:/|$)"
)


def false_claims(root: Path, name: str) -> list[str]:
    """What the document ``name`` names and the project does not have. A command may be meant
    for the root or for the document's folder, so either place will do."""
    p = root / name
    text = plainfile.text(root, name)
    home = p.parent
    files = [n for n in git(root, "ls-files", "-coz", "--exclude-standard").stdout.split("\0") if n]
    known = {n for n in files if (root / n).exists()}
    fences = _FENCE.findall(text)
    prose = _FENCE.sub("", text)
    spans = [s.strip() for no, s in _SPAN.findall(prose) if not no]
    lines = [x.strip().removeprefix("$ ") for f in fences for x in f.splitlines()[1:-1]]
    out: list[str] = []
    for line in [*spans, *lines]:
        folders = [root, home]
        for part in _COMMAND.split(line):
            words = part.split("#")[0].split()
            while words and re.fullmatch(r"\w+=\S*", words[0]):
                words = words[1:]
            if words[:1] == ["cd"] and len(words) == 2:
                folders = [f / words[1] for f in folders]
            elif words[:1] == ["make"]:
                out += _targets(root, words[1:], folders)
            elif words[:1] in (["npm"], ["pnpm"], ["yarn"]):
                out += _scripts(root, words, [*folders, *_packages(root, known)])
    for path in [*spans, *_LINK.findall(prose)]:
        if said := _path(path, root, home, known):
            out.append(said)
    return list(dict.fromkeys(out))


def _at(folder: Path, name: str) -> Path:
    """``cd ..`` taken as words; what then lies outside the project is not read."""
    return Path(os.path.normpath(folder / name))


def _targets(root: Path, words: list[str], folders: list[Path]) -> list[str]:
    file, named, rest = "", [], iter(words)
    for w in rest:
        if w in ("-f", "-C"):
            value = next(rest, "")
            file = value if w == "-f" else file
            folders = [f / value for f in folders] if w == "-C" else folders
        elif re.fullmatch(r"[a-z][\w.-]*", w):
            named.append(w)
        elif not w.startswith("-") and "=" not in w:
            break  # a placeholder, or prose
    names = (file,) if file else _MAKEFILES
    texts = [
        plainfile.text(root, _at(f, n))
        for f in folders
        for n in names
        if plainfile.is_file(root, _at(f, n))
    ]
    if not texts:
        return [f"`make {' '.join(words)}`: there is no {file or 'Makefile'}"] if words else []
    have = {t for x in texts for t in _MAKE_TARGET.findall(x)}
    of = f" -f {file}" if file else ""
    return [f"`make{of} {t}`: there is no such target" for t in named if t not in have]


def _packages(root: Path, known: Iterable[str]) -> list[Path]:
    return [(root / n).parent for n in known if PurePosixPath(n).name == "package.json"]


def _scripts(root: Path, words: list[str], folders: list[Path]) -> list[str]:
    rest = [w for w in words[1:] if not w.startswith("-")]
    if rest[:1] == ["run"] and len(rest) > 1:
        script = rest[1]
    elif rest[:1] in (["test"], ["start"]):
        script = rest[0]
    else:
        return []
    if not re.fullmatch(r"[\w:.-]+", script) or "..." in script:
        return []
    for f in folders:
        try:
            data: Any = json.loads(plainfile.text(root, _at(f, "package.json")) or "{}")
            if script in (data.get("scripts") or {}):
                return []
        except (ValueError, AttributeError, TypeError):
            continue
    return [f"`{' '.join(words)}`: no package.json has the script `{script}`"]


def _path(said: str, root: Path, home: Path, known: set[str]) -> str:
    if not _PATH.fullmatch(said) or _MEDIA.match(said) or _MADE.search(said):
        return ""
    if "..." in said or (_NO_FILE.fullmatch(said) and _FILE.search(said)):
        return ""
    if any((f / said).exists() for f in (root, home)):
        return ""
    plain = re.sub(r"^(?:\.{1,2}/)+", "", said).rstrip("/")
    top = plain.split("/")[0]
    # "and/or" is no path: it ends like a file or a folder, or begins in one that is there.
    sure = _FILE.search(plain) or (
        "/" in said and (said.endswith("/") or any((f / top).is_dir() for f in (root, home)))
    )
    if not sure or any(f"/{plain}/" in f"/{n}/" for n in known):
        return ""
    if git(root, "check-ignore", "-q", "--no-index", "--", plain, check=False).returncode == 0:
        return ""
    return f"`{said}`: there is no such file or folder"


__all__ = ["false_claims"]

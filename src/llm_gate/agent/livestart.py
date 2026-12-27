# SPDX-License-Identifier: AGPL-3.0-or-later
"""How an existing service of the project starts, for the live test of a new module
(docs/NEW-PROJECT.md §9).

A model that is not told invents an imitation of the service. So this is read from the
project's own files, and so is whether what the service needs is installed. Nothing is
started. What cannot be known gives a reason, and then no live test is asked for.
"""

from __future__ import annotations

import ast
import os
import re
import shutil
import sys
import tomllib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

from llm_gate.agent import plainfile
from llm_gate.agent.judgekit import (
    _PLAIN,
    _json,
    _sources,
    _tops,
    is_package_name,
    python_packages,
    site_packages,
)

#: Stands for the Python of the tests themselves, for a service without packages.
PYTHON = "{python}"
PORT = "{port}"
_VERBS = ("run", "start", "serve", "dev")
#: Also one of several names in front of the colon.
_TARGET = (
    r"^(?:[\w.%/-]+[ \t]+)*{name}(?:[ \t]+[\w.%/-]+)*[ \t]*:(?!=)[^\n]*\n((?:\t[^\n]*(?:\n|$))+)"
)
#: Servers of JavaScript that take the port as an option.
_OPTION = re.compile(r"^(?:vite|next (?:dev|start)|astro (?:dev|preview))\b")
_APPS = {"FastAPI": "uvicorn", "Starlette": "uvicorn", "Flask": "flask"}


@dataclass(frozen=True)
class Start:
    """A command line that runs a service on a port of the caller's choice."""

    service: str
    cwd: str
    argv: tuple[str, ...]  # with PYTHON and PORT in it
    env_port: bool = False  # the port goes into the variable PORT as well

    def shown(self) -> str:
        said = " ".join(self.argv).replace(PYTHON, "python3").replace(PORT, "<port>")
        return f"PORT=<port> {said}" if self.env_port else said

    def python(self) -> str:
        """The arguments as Python source, with a number ``port``."""
        rows = []
        for a in self.argv:
            if a == PYTHON:
                rows.append("sys.executable")
            elif a == PORT:
                rows.append("str(port)")
            else:
                rows.append(f"{'f' if PORT in a else ''}{_quoted(a)}")
        return f"[{', '.join(rows)}]"

    def javascript(self) -> tuple[str, str]:
        """The program and its arguments as JavaScript source."""
        rows = [
            f"`{a.replace(PORT, '${port}')}`" if PORT in a else _quoted(a)
            for a in ("python3" if x == PYTHON else x for x in self.argv)
        ]
        return rows[0], f"[{', '.join(rows[1:])}]"


def _quoted(text: str) -> str:
    return '"' + text.replace("\\", "\\\\").replace('"', '\\"') + '"'


# -- is what it needs installed? -------------------------------------------------------------


def _wanted(folder: Path) -> list[str]:
    """The packages that the service's manifest names; those for some systems only are left out."""
    rows: list[str] = []
    try:
        data = tomllib.loads(plainfile.text(folder, "pyproject.toml"))
        found = (data.get("project") or {}).get("dependencies")
        rows += [str(x) for x in found] if isinstance(found, list) else []
    except (tomllib.TOMLDecodeError, AttributeError):
        pass
    rows += plainfile.text(folder, "requirements.txt").splitlines()
    names = [re.match(r"[A-Za-z0-9][\w.-]*", r.strip()) for r in rows if ";" not in r]
    return [re.sub(r"[-_.]+", "-", m[0].lower()) for m in names if m]


def _imports(root: Path, p: Path) -> set[str]:
    try:
        nodes = list(ast.walk(ast.parse(plainfile.text(root, p))))
    except (SyntaxError, ValueError, RecursionError):
        return set()
    out = {a.name.split(".")[0] for n in nodes if isinstance(n, ast.Import) for a in n.names}
    return out | {
        n.module.split(".")[0]
        for n in nodes
        if isinstance(n, ast.ImportFrom) and n.module and not n.level
    }


def _python_env(root: Path, path: str, more: Iterable[str], entry: Path | None) -> tuple[str, str]:
    """(the interpreter as seen from the service's folder, what is missing)"""
    folder, wanted = root / path, [*_wanted(root / path), *more]
    own = [v for v in (folder / ".venv", root / ".venv") if (v / "bin" / "python").exists()]
    gone = wanted
    for venv in own:
        have = python_packages(venv)
        gone = [w for w in wanted if w not in have]
        seen = set(sys.stdlib_module_names) | _tops(folder) | _tops(folder / "src")
        for site in site_packages(venv):
            seen |= _tops(site)
        gone += sorted(_imports(root, entry) - seen) if entry and not gone else []
        if not gone:
            return os.path.relpath(venv / "bin" / "python", folder), ""
    if not own and not wanted:
        seen = set(sys.stdlib_module_names) | _tops(folder) | _tops(folder / "src")
        gone = sorted(_imports(root, entry) - seen) if entry else []
        if not gone:
            return PYTHON, ""
    where = " or ".join(dict.fromkeys(f"{x}.venv" for x in (f"{path}/", "")))
    return "", f"{', '.join(dict.fromkeys(gone))} not installed in {where}"


# -- the command -----------------------------------------------------------------------------


def _make(root: Path, path: str, sid: str, alone: bool) -> tuple[tuple[str, ...], str, str] | None:
    """(command, folder, recipe) of a target that runs the service."""
    named = [f"{v}-{sid}" for v in _VERBS] + [f"{sid}-{v}" for v in _VERBS]
    places = [(path, [*_VERBS, *named]), (".", [*named, *(_VERBS if alone else ())])]
    for folder, names in places:
        text = plainfile.text(root, Path(folder, "Makefile"))
        for name in names:
            if m := re.search(_TARGET.format(name=re.escape(name)), text, re.MULTILINE):
                return ("make", name, f"PORT={PORT}"), folder, m[1]
    return None


def _python(root: Path, path: str) -> tuple[list[str], list[str], Path, bool] | str:
    """(arguments behind the interpreter, packages they need, the file, port in PORT?)"""
    folder = root / path
    files = [f for f in _sources(folder, (".py",)) if not re.search(r"(^|/)(tests?/|test_)", f)]
    apps, scripts = [], []
    for f in files[:400]:
        text = plainfile.text(folder, f)
        for m in re.finditer(
            r"^(\w+)(?:\s*:\s*\w+)?\s*=\s*(FastAPI|Starlette|Flask)\(", text, re.MULTILINE
        ):
            apps.append((f, m[1], _APPS[m[2]]))
        if "__main__" in text and re.search(r"environ|getenv", text) and '"PORT"' in text:
            scripts.append(f)
    if len(scripts) == 1:
        return [scripts[0]], [], folder / scripts[0], True
    if len(apps) != 1:
        return "no command that starts it is known"
    f, var, server = apps[0]
    src = f.startswith("src/")
    dotted = f.removeprefix("src/").removesuffix(".py").replace("/", ".")
    dotted = dotted.removesuffix(".__init__")
    if server == "flask":
        args = ["-m", "flask", "--app", f"{'src/' if src else ''}{dotted}:{var}", "run"]
        args += ["--port", PORT]
    else:
        args = ["-m", "uvicorn", f"{dotted}:{var}", "--host", "127.0.0.1", "--port", PORT]
        args += ["--app-dir", "src"] if src else []
    return args, [server], folder / f, False


def find_start(root: Path, path: str, sid: str, *, alone: bool) -> Start | str:
    """How the service ``sid`` in ``path`` starts, or why that is not known. ``alone``: it is
    the project's only one, so `make run` means it."""
    if path != "." and not _PLAIN.fullmatch(path):
        return "its folder has a name that cannot stand in a command"
    folder = root / path
    if folder.exists() and not plainfile.is_folder(root, path):
        return "its folder is reached through a link"
    package = _json(root, Path(path, "package.json"))
    is_python = any((folder / n).exists() for n in ("pyproject.toml", "requirements.txt")) or bool(
        _sources(folder, (".py",))
    )
    missing = ""
    if package and (package.get("dependencies") or package.get("devDependencies")):
        gone = [
            n
            for n in package.get("dependencies") or {}
            if not is_package_name(n)
            or not (folder / "node_modules" / n).is_dir()
            and not (root / "node_modules" / n).is_dir()
        ]
        if gone:
            missing = f"{', '.join(gone[:5])} not installed in {path}/node_modules"

    unusable = ""  # a target that is there, but takes no port
    if made := _make(root, path, sid, alone):
        argv, cwd, recipe = made
        if re.search(r"\$[({]?PORT\b|\$\$\{?PORT\b", recipe):
            if is_python and not package:
                _, missing = _python_env(root, path, (), None)
            return missing or Start(sid, cwd, argv, env_port=True)
        unusable = f"`make {argv[1]}` does not take the port from PORT"
    if package:
        scripts = package.get("scripts")
        scripts = scripts if isinstance(scripts, dict) else {}
        name = next((n for n in ("start", "serve", "dev") if isinstance(scripts.get(n), str)), "")
        if not name:
            return unusable or "its package.json has no script `start`, `serve` or `dev`"
        if missing or shutil.which("npm") is None:
            return missing or "npm is not installed"
        if _OPTION.match(scripts[name]):
            return Start(sid, path, ("npm", "run", name, "--", "--port", PORT))
        code = _sources(folder, (".js", ".mjs", ".cjs", ".ts"))[:400]
        if not any("env.PORT" in plainfile.text(folder, f) for f in code):
            return f"`npm run {name}` does not take the port from PORT"
        return Start(sid, path, ("npm", "run", name), env_port=True)
    if is_python:
        found = _python(root, path)
        if isinstance(found, str):
            return unusable or found
        args, needs, entry, env_port = found
        python, missing = _python_env(root, path, needs, entry)
        return missing or Start(sid, path, (python, *args), env_port=env_port)
    return unusable or "no command that starts it is known"


__all__ = ["PORT", "PYTHON", "Start", "find_start"]

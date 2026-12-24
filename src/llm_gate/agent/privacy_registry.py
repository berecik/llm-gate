# SPDX-License-Identifier: AGPL-3.0-or-later
"""The privacy classes of projects made by ``llm-gate new``:
``<state>/agent/privacy.jsonl``, one record per line, the last one for a path
counts.

A new project is in no manifest yet, and an unlisted project may reach the
cloud. So its class is written here before any agent works on it.
:func:`~.cascade.classify_project` decides what an entry may do:

* ``cascade.privacy.projects`` in the configuration wins over it;
* an entry can make a project *more* local than the manifest says, for the
  folder and everything in it;
* it can make a project *less* local only when it is ``confirmed`` (the person
  chose the class) and names exactly that project;
* a local class in the project's own ``.llm-gate/project.yaml`` holds whatever
  the entry says, so a moved or cloned project stays local.

A file that cannot be read is an error, not an empty list: a class that was
written must not be lost silently.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

from llm_gate import paths


class RegistryError(Exception):
    pass


@dataclass(frozen=True)
class Entry:
    path: Path
    cls: str
    confirmed: bool


def registry_path() -> Path:
    return paths.state_root() / "agent" / "privacy.jsonl"


def record(project: Path, cls: str, *, confirmed: bool) -> None:
    p = registry_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    row = {
        "path": os.path.realpath(project),
        "class": cls,
        "confirmed": confirmed,
        "ts": round(time.time(), 3),
    }
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def entries(path: Path | None = None) -> dict[Path, Entry]:
    """Every recorded project, the last line for each; empty when there is no file."""
    p = path or registry_path()
    try:
        lines = p.read_text(encoding="utf-8").splitlines()
    except FileNotFoundError:
        return {}
    except (OSError, UnicodeDecodeError) as exc:
        raise RegistryError(f"{p}: {exc}") from exc
    out: dict[Path, Entry] = {}
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            e = Entry(Path(str(row["path"])), str(row["class"]), row.get("confirmed") is True)
        except (ValueError, KeyError, TypeError) as exc:
            raise RegistryError(f"{p}: line {n} cannot be read") from exc
        out[e.path] = e
    return out


def lookup(project: Path) -> Entry | None:
    """The entry of the deepest folder that holds ``project`` (a real path)."""
    known = entries()
    for folder in (project, *project.parents):
        if folder in known:
            return known[folder]
    return None


__all__ = ["Entry", "RegistryError", "entries", "lookup", "record", "registry_path"]

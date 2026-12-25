# SPDX-License-Identifier: AGPL-3.0-or-later
"""Sessions: one JSONL file per session under
``<state>/agent/sessions/<id>.jsonl``.

Each line is one record with a ``type``:

* ``meta`` — first line: id, created, project root, model, llm-gate version,
  ``private: false`` (it starts with nothing private in it);
* ``private`` — from here on it may hold private material (and why), so it is
  never sent to the cloud again (docs/PRIVACY.md). ``material: false``: only a command
  of unknown reach ran, which does not close the web tools; another record follows
  when something private is read;
* ``web`` — a request of the web tools: tool, host, status, bytes;
* ``message`` — a chat message exactly as sent to the model (system, user,
  assistant with tool calls, tool results);
* ``tool`` — one tool call: name, arguments, the permission verdict and its
  reason, whether it succeeded, size of the result, seconds;
* ``usage`` — one model request: model, tokens, seconds;
* ``compact`` — old tool results were shortened (how many, characters saved);
* ``end`` — a task finished: stop reason, steps, wall time.

Every string is passed through :func:`llm_gate.knowledge.secrets.redact`
before it is written, so a token printed by a command does not end up on
disk. Sessions stay on the machine; they are the raw material for training
traces, never part of a repository.
"""

from __future__ import annotations

import json
import os
import secrets
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from llm_gate import paths
from llm_gate.knowledge.secrets import redact

MEMORY = "memory"  # as the reason of a ``private`` record: private notes were recalled


def sessions_dir() -> Path:
    return paths.state_root() / "agent" / "sessions"


def new_id() -> str:
    return datetime.now(UTC).strftime("%Y%m%d-%H%M%S-") + secrets.token_hex(3)


def scrub(value: Any) -> Any:
    """Redact every string inside ``value``."""
    if isinstance(value, str):
        return redact(value)
    if isinstance(value, dict):
        return {k: scrub(v) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub(v) for v in value]
    return value


@dataclass
class Session:
    id: str
    path: Path
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(cls, root: Path, model: str, *, directory: Path | None = None) -> Session:
        d = directory or sessions_dir()
        d.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(d, 0o700)
        except OSError:
            pass
        sid = new_id()
        s = cls(sid, d / f"{sid}.jsonl")
        from llm_gate import __version__

        s.meta = {
            "id": sid,
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
            "root": str(root),
            "model": model,
            "version": __version__,
            "private": False,
        }
        s.append({"type": "meta", **s.meta})
        return s

    @classmethod
    def open(cls, sid: str, *, directory: Path | None = None) -> Session:
        d = directory or sessions_dir()
        p = d / f"{sid}.jsonl"
        if not p.is_file():
            matches = sorted(d.glob(f"{sid}*.jsonl")) if sid and "/" not in sid else []
            if len(matches) != 1:
                raise FileNotFoundError(
                    f"no session {sid!r}"
                    + (f" ({len(matches)} start with it)" if len(matches) > 1 else "")
                )
            p = matches[0]
        s = cls(p.stem, p)
        for rec in s.records():
            if rec.get("type") == "meta":
                s.meta = {k: v for k, v in rec.items() if k != "type"}
                break
        return s

    @classmethod
    def latest_for(cls, root: Path, *, directory: Path | None = None) -> Session | None:
        for info in list_sessions(directory=directory):
            if info.get("root") == str(root):
                return cls.open(str(info["id"]), directory=directory)
        return None

    def may_hold_private(self, root: Path) -> bool:
        """True unless the file says it started clean, in this project, and
        nothing private entered it since. An older session does not say."""
        if self.meta.get("private") is not False or self.meta.get("root") != str(root):
            return True
        return any(rec.get("type") == "private" for rec in self.records())

    def private_material(self, root: Path) -> str:
        """What first brought private material in, ``""`` = nothing did. As
        :meth:`may_hold_private`, but a command of unknown reach alone does not count."""
        if self.meta.get("private") is not False or self.meta.get("root") != str(root):
            return "an earlier session"
        for rec in self.records():
            if rec.get("type") == "private" and rec.get("material") is not False:
                return str(rec.get("why") or "a tool")
        return ""

    def outside(self, root: Path) -> str:
        """The first tool that brought in text which may not come from the project (a file
        elsewhere, a program of unknown reach, the web, the knowledge base); ``""`` = none
        did. The agent's own notes (``memory``) do not count."""
        if self.meta.get("private") is not False or self.meta.get("root") != str(root):
            return "an earlier session"
        for rec in self.records():
            kind = rec.get("type")
            if kind == "private" and rec.get("why") != MEMORY:
                return str(rec.get("why") or "a tool")
            if kind == "web":
                return str(rec.get("tool") or "the web")
            if kind == "tool" and rec.get("name") == "search_knowledge":
                return "search_knowledge"
        return ""

    def append(self, record: dict[str, Any]) -> None:
        rec = {"ts": round(time.time(), 3), **scrub(record)}
        line = json.dumps(rec, ensure_ascii=False)
        fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        # Half a character (a surrogate) in a tool's result must not end the session.
        with os.fdopen(fd, "a", encoding="utf-8", errors="replace") as f:
            f.write(line + "\n")

    def records(self) -> Iterator[dict[str, Any]]:
        try:
            f = self.path.open(encoding="utf-8")
        except FileNotFoundError:
            return
        with f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except ValueError:
                    continue  # a line cut by a crash is skipped
                if isinstance(rec, dict):
                    yield rec

    def messages(self) -> list[dict[str, Any]]:
        """The conversation to resume (without the system prompt, which is
        rebuilt). A trailing assistant message whose tool calls have no
        results is completed with "interrupted" results."""
        out: list[dict[str, Any]] = []
        for rec in self.records():
            if rec.get("type") == "message" and isinstance(rec.get("message"), dict):
                msg = rec["message"]
                if msg.get("role") != "system":
                    out.append(msg)
        return close_open_calls(out)


def close_open_calls(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Every assistant tool call needs a tool result before the next turn."""
    out: list[dict[str, Any]] = []
    pending: list[str] = []
    for m in messages:
        if pending and m.get("role") != "tool":
            out.extend(_interrupted(pending))
            pending = []
        if m.get("role") == "tool" and m.get("tool_call_id") in pending:
            pending.remove(m["tool_call_id"])
        out.append(m)
        if m.get("role") == "assistant":
            pending = [str(t.get("id")) for t in m.get("tool_calls") or []]
    out.extend(_interrupted(pending))
    return out


def _interrupted(ids: list[str]) -> list[dict[str, Any]]:
    return [
        {"role": "tool", "tool_call_id": i, "content": "Error: interrupted before it ran"}
        for i in ids
    ]


def list_sessions(*, directory: Path | None = None, limit: int = 0) -> list[dict[str, Any]]:
    """Newest first: id, created, root, model, first prompt, steps, last stop."""
    d = directory or sessions_dir()
    if not d.is_dir():
        return []
    files = sorted(d.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True)
    out = []
    for p in files[: limit or None]:
        info: dict[str, Any] = {"id": p.stem, "updated": p.stat().st_mtime}
        steps = 0
        for rec in Session(p.stem, p).records():
            t = rec.get("type")
            if t == "meta":
                info.update({k: rec.get(k) for k in ("created", "root", "model")})
            elif t == "message" and "prompt" not in info:
                m = rec.get("message") or {}
                if m.get("role") == "user":
                    info["prompt"] = str(m.get("content") or "")[:80]
            elif t == "usage":
                steps += 1
            elif t == "end":
                info["stop"] = rec.get("stop_reason")
        info["steps"] = steps
        out.append(info)
    return out


__all__ = [
    "MEMORY",
    "Session",
    "close_open_calls",
    "list_sessions",
    "new_id",
    "scrub",
    "sessions_dir",
]

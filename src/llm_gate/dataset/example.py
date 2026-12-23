# SPDX-License-Identifier: AGPL-3.0-or-later
"""The shape of one training example.

``messages`` is the chat a served model would see, in the format the evaluation
harness uses (:mod:`llm_gate.eval.agent`): the same tools, prompts and tool
outputs. Two conventions matter to a trainer:

* tool-call ``arguments`` are objects, not JSON strings, because chat templates
  render them that way;
* an assistant message with ``"weight": 0`` is context, never a target. Only
  messages with ``"weight": 1`` carry loss.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

KINDS = ("commit", "completion", "question", "transcript")


@dataclass
class Example:
    kind: str
    project: str
    language: str
    messages: list[dict[str, Any]]
    tools: list[dict[str, Any]] = field(default_factory=list)
    time: int = 0
    origin: dict[str, Any] = field(default_factory=dict)  # commit, path, symbol …
    split: str = "train"

    def text(self) -> str:
        """Everything the model would read or write, without the tool specs."""
        return "\n".join(t for m in self.messages for t in message_texts(m))

    def target(self) -> str:
        """What carries loss."""
        return "\n".join(t for m in self.messages if m.get("weight") == 1 for t in message_texts(m))

    @property
    def id(self) -> str:
        """Hash of the content: the same example has the same id in every version."""
        key = json.dumps([self.kind, self.project, self.messages], sort_keys=True)
        return hashlib.sha256(key.encode()).hexdigest()[:16]

    def to_json(self, chars_per_token: float) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": self.kind,
            "project": self.project,
            "language": self.language,
            "time": self.time,
            "origin": self.origin,
            "tokens_est": round(len(self.text()) / chars_per_token),
            "target_tokens_est": round(len(self.target()) / chars_per_token),
            "messages": self.messages,
            "tools": self.tools,
            "chat_template_kwargs": {"enable_thinking": False},
        }


def message_texts(m: Mapping[str, Any]) -> list[str]:
    out = [str(m["content"])] if m.get("content") else []
    for c in m.get("tool_calls") or ():
        args = c["function"]["arguments"]
        out += [v if isinstance(v, str) else json.dumps(v) for v in args.values()]
    return out


def from_json(d: Mapping[str, Any]) -> Example:
    return Example(
        kind=str(d["kind"]),
        project=str(d["project"]),
        language=str(d["language"]),
        messages=list(d["messages"]),
        tools=list(d.get("tools") or []),
        time=int(d.get("time") or 0),
        origin=dict(d.get("origin") or {}),
    )


def tool_call(n: int, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": f"call_{n}",
        "type": "function",
        "function": {"name": name, "arguments": dict(arguments)},
    }


def calls_message(calls: Sequence[Mapping[str, Any]], *, weight: int) -> dict[str, Any]:
    return {"role": "assistant", "content": "", "tool_calls": list(calls), "weight": weight}


def tool_message(n: int, content: str) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": f"call_{n}", "content": content}


@dataclass
class Tally:
    """Candidates seen, kept and dropped (with reasons), per example type."""

    seen: Counter[str] = field(default_factory=Counter)
    dropped: dict[str, Counter[str]] = field(default_factory=dict)

    def see(self, kind: str, n: int = 1) -> None:
        self.seen[kind] += n

    def drop(self, kind: str, reason: str, n: int = 1) -> None:
        self.dropped.setdefault(kind, Counter())[reason] += n

    def add(self, other: Tally) -> None:
        self.seen.update(other.seen)
        for k, v in other.dropped.items():
            self.dropped.setdefault(k, Counter()).update(v)

    def to_json(self) -> dict[str, Any]:
        return {
            "seen": dict(sorted(self.seen.items())),
            "dropped": {k: dict(v.most_common()) for k, v in sorted(self.dropped.items())},
        }

    @classmethod
    def from_json(cls, d: Mapping[str, Any]) -> Tally:
        return cls(
            Counter(d.get("seen") or {}),
            {k: Counter(v) for k, v in dict(d.get("dropped") or {}).items()},
        )


__all__ = [
    "KINDS",
    "Example",
    "Tally",
    "calls_message",
    "from_json",
    "message_texts",
    "tool_call",
    "tool_message",
]

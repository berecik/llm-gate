# SPDX-License-Identifier: AGPL-3.0-or-later
"""What this gate knows to be private in a conversation, for every door.

:meth:`PrivateWork.why_local` is the one question each door asks before a cloud model
may see a conversation: the conversation models (OpenAI and Ollama protocol), the
coding models (OpenAI and Anthropic protocol) and the direct cloud routes.

Two things keep a conversation local:

* it quotes an answer made from private passages, or by a model tuned on private
  material (``private_weights``);
* while such a model is configured, an earlier answer in it is not one that this process
  saw being made without private material. So everything from before a restart counts as
  private, and one private answer makes the rest of its conversation private.

Only hashes are kept, in memory.
"""

from __future__ import annotations

import hashlib
import json
import re
import threading
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

SETUP = ("system", "developer")  # roles that are no turn of the conversation


# -- what a message says ------------------------------------------------------------------


def content_of(part: Any) -> str:
    return str(part.get("text") or "") if isinstance(part, dict) else ""


def strings(v: Any) -> Iterator[str]:
    """Every string inside a JSON value."""
    if isinstance(v, str):
        yield v
    elif isinstance(v, dict | list):
        for x in v.values() if isinstance(v, dict) else v:
            yield from strings(x)


def unpacked(raw: str) -> list[str]:
    """``raw`` and, if it is JSON, the strings in it (without their escapes),
    JSON inside those too."""
    out, todo = [], [raw]
    while todo:
        text = todo.pop()
        out.append(text)
        if text.lstrip()[:1] in ("{", "[", '"'):
            try:
                todo += strings(json.loads(text))
            except (ValueError, RecursionError):
                pass
    return out


def _texts(message: Mapping[str, Any]) -> list[str]:
    c = message.get("content")
    return [c] if isinstance(c, str) else [content_of(p) for p in c] if isinstance(c, list) else []


def _calls(message: Mapping[str, Any]) -> Iterator[tuple[str, str]]:
    """(name, arguments as text) of a message's tool calls."""
    calls = message.get("tool_calls")
    for tc in calls if isinstance(calls, list) else ():
        fn = tc.get("function") if isinstance(tc, dict) else None
        if isinstance(fn, dict):
            args = fn.get("arguments") or ""
            yield str(fn.get("name") or ""), args if isinstance(args, str) else json.dumps(args)


def said_in(message: Mapping[str, Any]) -> Iterator[str]:
    """All a message carries to the model: its text (a tool result too) and the
    arguments of its tool calls."""
    for text in _texts(message):
        yield from unpacked(text) if message.get("role") == "tool" else [text]
    for _name, args in _calls(message):
        if args:
            yield from unpacked(args)


def answer_message(raw: Sequence[bytes]) -> dict[str, Any]:
    """The assistant message in a JSON answer or its SSE lines, as a client sends it
    back: text and tool calls."""
    text: list[str] = []
    calls: dict[int, dict[str, str]] = {}
    for line in raw:
        try:
            choices = json.loads(line.strip().removeprefix(b"data:")).get("choices") or []
        except (ValueError, AttributeError):
            continue
        for c in choices:
            m = c.get("message") or c.get("delta") or {}
            text.append(str(m.get("content") or ""))
            for i, tc in enumerate(m.get("tool_calls") or []):
                fn = tc.get("function") or {}
                got = calls.setdefault(int(tc.get("index", i)), {"name": "", "arguments": ""})
                for k in got:
                    got[k] += str(fn.get(k) or "")
    return {
        "role": "assistant",
        "content": "".join(text),
        "tool_calls": [{"function": fn} for fn in calls.values()],
    }


def answer_text(raw: Sequence[bytes]) -> str:
    """What the model said, out of a JSON answer or its SSE lines: the text and
    the strings inside tool-call arguments (a sub-agent's prompt is one)."""
    m = answer_message(raw)
    said = [str(m["content"])]
    for _name, args in _calls(m):
        try:
            said += strings(json.loads(args))
        except ValueError:
            said.append(args)
    return "\n".join(said)


# -- what is remembered -------------------------------------------------------------------


class PrivateAnswers:
    """Remembers what was answered from private material, so that the text
    stays with the local models when a client sends it back as history.

    Kept as hashes of the answer and of its sentences (a client may re-wrap or
    cut what it shows), in memory only: after a restart an older conversation is
    not recognised."""

    MIN_SENTENCE = 24  # letters and digits; shorter ones are too common

    def __init__(self, size: int = 20_000) -> None:
        self._seen: OrderedDict[bytes, None] = OrderedDict()
        self._size = size
        self._lock = threading.Lock()

    @classmethod
    def _keys(cls, text: str, *, short: bool = True) -> list[bytes]:
        def key(s: str) -> str:
            return "".join(ch for ch in s.casefold() if ch.isalnum())

        parts = [key(s) for s in re.split(r"[.!?\n]+", text)]
        whole = key(text)
        found = {p for p in parts if len(p) >= cls.MIN_SENTENCE}
        if whole and (short or len(whole) >= cls.MIN_SENTENCE):
            found.add(whole)
        return [hashlib.sha256(p.encode()).digest() for p in found]

    def add(self, text: str) -> None:
        with self._lock:
            for k in self._keys(text):
                self._seen[k] = None
                self._seen.move_to_end(k)
            while len(self._seen) > self._size:
                self._seen.popitem(last=False)

    def quoted(self, text: str, *, short: bool = True) -> bool:
        """``short`` False: a whole answer as short as "yes" does not count."""
        if not self._seen:
            return False
        keys = self._keys(text, short=short)
        with self._lock:
            return any(k in self._seen for k in keys)

    def __contains__(self, text: object) -> bool:
        return self.quoted(str(text))


def _digest(message: Mapping[str, Any]) -> bytes:
    """What a message says, whatever way a client writes its spaces and JSON."""

    def plain(s: str) -> str:
        return "".join(s.split())

    calls = []
    for name, args in _calls(message):
        try:
            args = json.dumps(json.loads(args or "{}"), sort_keys=True)
        except (ValueError, RecursionError):
            args = plain(args)
        calls.append([name, args])
    said = json.dumps([plain("".join(_texts(message))), calls])
    return hashlib.sha256(said.encode()).digest()


class PrivateWork:
    """The memory of one gate. ``tuned``: a model with ``private_weights`` is served."""

    def __init__(self, *, tuned: bool = False, size: int = 50_000) -> None:
        self.tuned = tuned
        self.passages = PrivateAnswers()  # conversation models, from private passages
        self.weights = PrivateAnswers(100_000)  # models tuned on private material
        # The other private answers of the coding models. Only the coding doors look
        # here: code repeats whole lines everywhere, which would pull unrelated
        # conversations onto the local models.
        self.code = PrivateAnswers()
        # An answer and the turn before it → is it private? While ``tuned``, what is
        # not in here counts as private, so forgetting is always safe.
        self._answers: OrderedDict[bytes, bool] = OrderedDict()
        self._size = size
        self._lock = threading.Lock()

    # -- the question ----------------------------------------------------------------------
    def why_local(self, messages: Any, *, code: bool = False) -> str:
        """Why no cloud model may see this conversation; ``""`` = nothing is known
        against it. ``code``: a coding model's door asks."""
        if self.unvouched(messages):
            return "an earlier answer may be the work of a model tuned on private material"
        stores = (self.passages, self.weights, *((self.code,) if code else ()))
        for m in messages if isinstance(messages, list) else ():
            if not isinstance(m, dict):
                continue
            # A person's "yes" quotes nobody.
            short = code or m.get("role") not in ("user", *SETUP)
            if any(s.quoted(t, short=short) for t in said_in(m) for s in stores):
                return "it quotes a private answer"
        return ""

    def unvouched(self, messages: Any) -> bool:
        """While a tuned model is served: is there anything in this conversation but a
        first message and answers seen being made without private material?"""
        if not self.tuned:
            return False
        turns = self._turns(messages)
        if len(turns) == 1 and turns[0].get("role") == "user":
            return False
        keys = [
            self._key(turns[i - 1] if i else {}, m)
            for i, m in enumerate(turns)
            if m.get("role") == "assistant"
        ]
        with self._lock:
            for k in keys:
                if k in self._answers:
                    self._answers.move_to_end(k)
            return not keys or any(self._answers.get(k, True) for k in keys)

    # -- the memory --------------------------------------------------------------------------
    def saw(self, messages: Any, answer: Mapping[str, Any], private: bool) -> None:
        """``answer`` was given to ``messages``. A mark is only ever raised."""
        turns = self._turns(messages)
        if not self.tuned or not turns:
            return
        k = self._key(turns[-1], answer)
        with self._lock:
            self._answers[k] = private or self._answers.get(k, False)
            self._answers.move_to_end(k)
            while len(self._answers) > self._size:
                self._answers.popitem(last=False)

    @staticmethod
    def _turns(messages: Any) -> list[dict[str, Any]]:
        found = messages if isinstance(messages, list) else []
        return [m for m in found if isinstance(m, dict) and m.get("role") not in SETUP]

    @staticmethod
    def _key(before: Mapping[str, Any], answer: Mapping[str, Any]) -> bytes:
        return hashlib.sha256(_digest(before) + _digest(answer)).digest()


__all__ = [
    "PrivateAnswers",
    "PrivateWork",
    "answer_message",
    "answer_text",
    "content_of",
    "said_in",
    "strings",
    "unpacked",
]

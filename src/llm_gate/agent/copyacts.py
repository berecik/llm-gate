# SPDX-License-Identifier: AGPL-3.0-or-later
"""A test of a page that clicks or changes a copy (:func:`acts_on_copy`,
docs/NEW-PROJECT.md §9). What a test cloned to read it is not the page: an event sent there
reaches no program, so nothing that is built later can pass.

Read by the text, as :mod:`.testguard` reads JavaScript. A name is followed to where it was
given its value, through the helpers of the same file. What cannot be followed is no copy.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from llm_gate.agent.testguard import _LEX, _blank, _end
from llm_gate.agent.webtext import one_line

_COPIES = re.compile(r"\b(?:cloneNode|importNode|DOMParser)\b")
_MADE = re.compile(r"\bcreate(?:Element(?:NS)?|DocumentFragment)\b")
#: At its end an expression that is text, a number or a flag, and no element.
_READ = re.compile(
    r"\.\s*(?:textContent|innerText|innerHTML|outerHTML|value|text|length|id|name|className"
    r"|checked|disabled|tagName|getAttribute|hasAttribute|matches|contains|some|every|join"
    r"|trim|toString)\s*(?:\(\s*\))?\s*$"
)
_ACT = re.compile(r"\b(?:fireEvent(?:\.\w+)?|userEvent\.\w+|user\.\w+)\s*\(")
_DIRECT = re.compile(r"[?!]?\.\s*(?:click\(\s*\)|dispatchEvent\()")
#: Calls whose arguments say what is looked for, not where.
_QUERY = re.compile(r"\b(?:get|find|query)(?:All)?By\w+\s*\(")
_METHOD = re.compile(r"(?<!\bArray)\.\s*\w+\s*\(")
_AS = re.compile(r"\bas\s+(?:const\b|[\w.]+(?:<[^<>()]*>)?(?:\[\])*(?:\s*\|\s*[\w.]+)*)")
_TYPE_OF_CALL = re.compile(r"(?<=\w)<[\w.\s|,\[\]]+>(?=\s*\()")
_DECLARED = re.compile(
    r"\b(?:const|let|var)\s+(?P<names>\w+|\{[^{}]*\}|\[[^\[\]]*\])\s*(?::[^=;]+?)?"
    r"(?:=(?![=>])|\bof\b|(?=;|\n))"
)
_FUNCTION = re.compile(r"\bfunction\s+(?P<name>\w+)\s*(?:<[^<>()]*>)?\(")
_ARROW = re.compile(r"(?:\((?P<many>[^()]*)\)\s*(?::[^=;(){}]+)?|\b(?P<one>\w+)\s*)=>")
_EACH = re.compile(r"\.(?:forEach|map|filter|find|some|every)\(\s*(?:async\s*)?$")
_WORD = re.compile(r"(?<![\w$.])[A-Za-z_$][\w$]*")
_DEEP = 12


@dataclass(frozen=True)
class _Name:
    """What a name stands for from ``start`` to ``end`` of the text."""

    name: str
    start: int
    end: int
    value: str = ""  # "" = not known: a parameter
    at: int = 0  # where the value stands
    key: str = ""  # it is this part of the value


def _pieces(text: str) -> list[tuple[str, int]]:
    """``text`` at its commas outside of all brackets, each with its place."""
    out, depth, start = [], 0, 0
    for i, c in enumerate(text):
        depth += (c in "([{") - (c in ")]}")
        if c == "," and not depth:
            out.append((text[start:i], start))
            start = i + 1
    return [*out, (text[start:], start)]


def _until(code: str, at: int, ends: str = ";") -> int:
    """The end of the expression at ``at``: one of ``ends``, a bracket that closes what is
    around it, or the end of a line that is complete."""
    depth = 0
    for i in range(at, len(code)):
        c = code[i]
        if depth == 0 and (c in ends or c in ")]}"):
            return i
        depth += (c in "([{") - (c in ")]}")
        if c == "\n" and not depth and code[at:i].strip():
            after = code[i:].lstrip()[:1]
            if after not in tuple(".?:&|+=") and code[at:i].rstrip()[-1] not in "=(,?:&|+>":
                return i
    return len(code)


def _around(code: str, at: int) -> int:
    """The end of the block that ``at`` stands in."""
    depth = 0
    for i in range(at, len(code)):
        depth += (code[i] == "{") - (code[i] == "}")
        if depth < 0:
            return i
    return len(code)


def _bound(names: str) -> list[tuple[str, str]]:
    """The names of a declaration, each with the part of the value that it is."""
    if names[0] not in "{[":
        return [(names, "")]
    out = []
    for piece, _ in _pieces(names[1:-1]):
        key, _, name = piece.partition("=")[0].partition(":")
        key, name = key.strip(" .\n"), (name or key).strip(" .\n")
        if name.isidentifier():
            out.append((name, key if names[0] == "{" else ""))
    return out


class _Reader:
    def __init__(self, text: str) -> None:
        self.code = _LEX.sub(_blank, text)  # as long as the text
        self.names: list[_Name] = []
        self.returns: dict[str, list[tuple[str, int]]] = {}  # function → what it gives back
        self.seen: set[tuple[int, str, str]] = set()  # looked at for one event
        self.read_names()

    def read_names(self) -> None:
        code = self.code
        for m in _DECLARED.finditer(code):
            at = m.end()
            end = _until(code, at, ";,") if m[0].rstrip()[-1:] in ("=", "f") else at
            stop = _around(code, at)
            if m[0].endswith("of"):  # the names of a loop are there in the loop alone
                body = code.find("{", end)
                stop = _end(code, body, len(code), "{}") if body >= 0 else _until(code, end + 1)
            for name, key in _bound(m["names"]):
                self.names.append(_Name(name, m.start(), stop, code[at:end].strip(), at, key))
            said = m["names"]
            if said.isidentifier() and (f := _ARROW.search(code, at, end)) and self.leads(at, f):
                self.returns[said] = self.given_back(f.end(), end)
        for m in _FUNCTION.finditer(code):
            closed = _end(code, m.end() - 1, len(code), "()")
            body = code.find("{", closed)
            stop = _end(code, body, len(code), "{}") if body >= 0 else closed
            self.parameters(code[m.end() : closed - 1], closed, stop)
            self.returns[m["name"]] = self.given_back(body, stop)
        for m in _ARROW.finditer(code):
            stop = _until(code, m.end(), ";,")
            each = _EACH.search(code, max(0, m.start() - 60), m.start())
            one = (m["one"] or m["many"] or "").split(",")[0].split(":")[0].strip()
            if each and one.isidentifier():
                of = self.before(each.start())
                self.names.append(_Name(one, m.start(), stop, code[of : each.start()].strip(), of))
                continue
            self.parameters(m["many"] or m["one"] or "", m.start(), stop)

    def leads(self, at: int, f: re.Match[str]) -> bool:
        """Is the arrow function ``f`` the value that begins at ``at``, not a part of it?"""
        return self.code[at : f.start()].strip() in ("", "async")

    def parameters(self, text: str, start: int, stop: int) -> None:
        for piece, _ in _pieces(text):
            bare = piece.partition("=")[0].strip()
            inner = bare[: bare.find("}") + 1] if bare.startswith("{") else bare.split(":")[0]
            for name, _ in _bound(inner.strip(" ?.") or "_"):
                self.names.append(_Name(name, start, stop))

    def given_back(self, start: int, stop: int) -> list[tuple[str, int]]:
        code = self.code
        while start < stop and code[start].isspace():
            start += 1
        if code[start : start + 1] != "{":
            return [(code[start:stop].strip(), start)]
        found = re.compile(r"\breturn\b").finditer(code, start, stop)
        return [(code[m.end() : _until(code, m.end())].strip(), m.end()) for m in found]

    def before(self, end: int) -> int:
        """Where the expression begins that ends at ``end``."""
        code, i, depth = self.code, end - 1, 0
        while i >= 0:
            c = code[i]
            if c in ")]":
                depth += 1
            elif c in "([":
                if not depth:
                    break
                depth -= 1
            elif not depth and not (c.isalnum() or c in "_$.?!"):
                gap = code[: i + 1].rstrip()
                if not (c.isspace() and code[i + 1 : end].lstrip()[:1] in (".", "?")) or not gap:
                    break
            i -= 1
        return i + 1

    def where(self, value: str) -> str:
        """``value`` without what is only looked for in it, and without its types."""
        value = _TYPE_OF_CALL.sub("", _AS.sub("", value))
        for rx in (_METHOD, _QUERY):
            at = 0
            while m := rx.search(value, at):
                end = _end(value, m.end() - 1, len(value), "()")
                value, at = f"{value[: m.end()]}){value[end:]}", m.end() + 1
        return value

    def copied(self, value: str, at: int, key: str = "", deep: int = 0) -> bool:
        """Is ``value``, which stands at ``at``, a copy or a part of one? ``key``: only that
        part of an object is asked about."""
        if deep > _DEEP or not value or (at, value, key) in self.seen:
            return False
        self.seen.add((at, value, key))  # it is no copy, or the answer is known already
        if value[0] == "(" and _end(value, 0, len(value), "()") == len(value):
            return self.copied(value[1:-1].strip(), at, key, deep + 1)
        if value[0] == "{":  # an object: `{ a, b: x }`
            for piece, _ in _pieces(value[1:-1]):
                name, _, what = piece.partition(":")
                if (
                    key
                    and name.strip() == key
                    and self.copied((what or name).strip(), at, "", deep + 1)
                ):
                    return True
            return False
        bare = self.where(value).strip().rstrip("!)").strip()
        if _READ.search(bare):
            return False
        if _COPIES.search(bare):
            return True
        for m in _WORD.finditer(bare):
            rest = bare[m.end() :].lstrip()
            part = re.match(r"[?!]?\.\s*(\w+)", rest)
            wanted = part[1] if part else key
            if rest.startswith("(") and m[0] in self.returns:
                if any(self.copied(v, p, key, deep + 1) for v, p in self.returns[m[0]]):
                    return True
            elif self.stands_for_copy(m[0], at, wanted, deep):
                return True
        return False

    def stands_for_copy(self, name: str, at: int, key: str, deep: int) -> bool:
        near = [n for n in self.names if n.name == name and n.start <= at < n.end]
        if not near:
            return False
        n = max(near, key=lambda x: x.start)
        if n.value and self.copied(n.value, n.start, n.key or key, deep + 1):
            return True
        given = re.compile(rf"(?<![\w$.]){re.escape(name)}\s*=(?![=>])")
        for m in given.finditer(self.code, n.start, n.end):
            value = self.code[m.end() : _until(self.code, m.end())].strip()
            if value != n.value and self.copied(value, m.start(), key, deep + 1):
                return True
        if not _MADE.search(n.value):
            return False
        # What the test made is a copy only by what was put into it: a page can be rendered there.
        puts = re.compile(
            rf"(?<![\w$.]){re.escape(name)}\.(?:append|appendChild|prepend|replaceChildren)\("
        )
        for m in puts.finditer(self.code, n.start, n.end):
            value = self.code[m.end() : _end(self.code, m.end() - 1, len(self.code), "()") - 1]
            if self.copied(value.strip(), m.end(), "", deep + 1):
                return True
        return False

    def acts(self) -> list[tuple[int, int, str]]:
        """From, to, and the element of each event that the test sends."""
        out, code = [], self.code
        for m in _ACT.finditer(code):
            end = _end(code, m.end() - 1, len(code), "()")
            first = _pieces(code[m.end() : end - 1])[0][0]
            out.append((m.start(), end, first.strip()))
        for m in _DIRECT.finditer(code):
            at = self.before(m.start())
            if (on := code[at : m.start()].strip()) not in ("fireEvent", "userEvent", "user"):
                out.append((at, m.end(), on))
        return sorted(out)


def acts_on_copy(text: str) -> str:
    """The place where a test sends an event to a copy; ``""`` = there is none."""
    if not _COPIES.search(text):
        return ""
    reader = _Reader(text)
    for start, end, on in reader.acts():
        reader.seen.clear()
        if reader.copied(on, start):
            line = reader.code.count("\n", 0, start) + 1
            return (
                f"line {line}: `{one_line(text[start:end], 60)}` acts on a copy, and the page never "
                "hears of that, so no program can pass. Read from a copy (`.cloneNode(true)`) if you "
                "must cut a part out; click and change only the live control"
            )
    return ""


__all__ = ["acts_on_copy"]

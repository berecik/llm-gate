# SPDX-License-Identifier: AGPL-3.0-or-later
"""The stand-in for `fetch` in a page test: does it look at what is asked? One that gives every
address the same data is right for its own feature only: the next feature asks for something
else in the same page, gets that data too, and the first test turns red for ever.

This reads the text, not a syntax tree. A shape that it does not know is no problem: a false
one costs a whole test.
"""

from __future__ import annotations

import re

from llm_gate.agent.testguard import _LEX, _blank, _end

ALIKE = (
    "the stand-in for `fetch` answers every address alike: answer by method and path, "
    "and 404 for the rest"
)

#: As ``_LEX``, and a regular expression, whose slashes are no comment.
_TOKENS = re.compile(
    rf"(?P<before>[(,=:\[!&|?{{;]\s*)/(?![/*])(?:\\.|\[(?:\\.|[^\]\\\n])*\]|[^/\\\[\n])+/|{_LEX.pattern}",
    re.DOTALL,
)
_GLOBAL = r"(?:globalThis|window|global|self)"
_PLACES = re.compile(
    r"\b(?:vi|jest)\.stubGlobal\(\s*[\"'`]fetch[\"'`]\s*,\s*"
    rf"|\b{_GLOBAL}(?:\s+as\s+[\w\s]+\))?\.fetch\s*=(?!=)\s*"
    rf"|(?=\b(?:vi|jest)\.spyOn\(\s*{_GLOBAL}\s*,\s*[\"'`]fetch[\"'`]\s*\))"
)
_MOCK = re.compile(r"(?:vi|jest)\.(?:fn|spyOn)\s*(?:<[\w\s.,<>\[\]]*>)?\s*(?=\()")
_CHAIN = re.compile(r"\s*\.\s*mock(\w+)\s*(?=\()")
_ARROW = re.compile(r"\s*(?::[^={;]+)?=>\s*")
_NAME = re.compile(r"(\w+)\s*(?:[,;)\n]|as\b|$)")
#: Answers that nobody takes for data: a service that is down, or never answers.
_FAILS = re.compile(
    r"\bstatus\s*:\s*[45]\d\d\b|\bok\s*:\s*false\b|\bthrow\b|\bPromise\.reject\b"
    r"|\bnew Promise(?:<\w+>)?\(\(\)\s*=>\s*\{\s*\}\)"
)
_SETS = re.compile(
    r"\b(?:const|let|var)\s+(\{[^}]*\}|\[[^\]]*\]|\w+)(?:\s*:[^=;\n]*)?\s*=(?![=>])"
    r"|(?<![.\w\]])([\w.]+)\s*=(?![=>])"
)
_RECORDS = re.compile(r"\b(\w+)(?:\.\w+)*\.(?:push|unshift|add)\s*(?=\()|\bconsole\.\w+\s*(?=\()")


def _code(text: str) -> str:
    """The text without comments and strings, as long as before. What a template puts in stays."""

    def blank(m: re.Match[str]) -> str:
        if before := m["before"]:
            return before + " " * (len(m[0]) - len(before))
        out = _blank(m)
        if m[0][0] == "`":
            for x in re.finditer(r"\$\{([^}]*)\}", m[0]):
                out = out[: x.start(1)] + x[1] + out[x.end(1) :]
        return out

    return _TOKENS.sub(blank, text)


def _stop(code: str, at: int) -> int:
    """Where the expression that begins at ``at`` ends."""
    depth = 0
    for i in range(at, len(code)):
        c = code[i]
        if depth == 0 and c in ")]};,":
            return i
        depth += (c in "([{") - (c in ")]}")
        if c != "\n" or depth or not (said := code[at:i].rstrip()):
            continue
        if said[-1] not in "=?:&|+>." and code[i:].lstrip()[:1] not in tuple("?:.&|+"):
            return i
    return len(code)


def _uses(names: set[str], code: str) -> bool:
    return any(re.search(rf"(?<![.\w$]){re.escape(n)}(?![\w$])", code) for n in names)


def _reads(params: str, body: str) -> bool:
    """Does anything in the handler hang on the address or the method? To write them down for
    the test is no such thing, nor is a name that is made of them and never used."""
    parts, at = [], 0
    while at < len(params):
        end = _stop(params, at)
        parts.append(params[at:end].strip().removeprefix("..."))
        at = end + 1
    names = {"arguments"}
    for n, part in enumerate(parts[:2]):
        pattern = re.match(r"\{[^}]*\}|\[[^\]]*\]|\w+", part)
        found = set(re.findall(r"\w+", pattern[0])) if pattern else set()
        if n == 0 or part[:1] not in ("{", "[") or "method" in found:
            names |= found
        if n == 1 and part[:1] not in ("{", "["):  # the body of a request is not its address
            for x in found:
                body = re.sub(
                    rf"\b{x}\s*(?:[?!]?\.(?:body|headers|signal)\b|&&|\?(?![.?]))", "", body
                )
    body = re.sub(r"([{,]\s*)\w+(?=\s*:)", r"\1", body)  # the keys of an object
    cuts = []  # what is set or written down → the names it goes to
    for m in _SETS.finditer(body):
        goes = m[1] or m[2].split(".")[0]
        cuts.append((m.start(), _stop(body, m.end()), m.end(), set(re.findall(r"\w+", goes))))
    for m in _RECORDS.finditer(body):
        cuts.append((m.start(), _end(body, m.end(), len(body), "()"), m.end(), {m[1]} - {None}))
    before = 0
    while before < len(names):
        before = len(names)
        for _, end, value, goes_to in cuts:
            if not goes_to <= names and _uses(names, body[value:end]):
                names |= goes_to
    rest = list(body)
    for start, end, *_ in cuts:
        rest[start:end] = " " * (end - start)
    return _uses(names, "".join(rest))


def _gives_data(answer: str) -> bool:
    fails = len(_FAILS.findall(answer))
    return not fails or len(re.findall(r"\bResponse(?:\.json)?\s*\(", answer)) > fails


def _alike(code: str, at: int, depth: int = 0) -> bool | None:
    """``True``: the stand-in at ``at`` gives every address the same data. ``None``: it is not
    known, or gives none."""
    if depth > 3:
        return None
    if m := _MOCK.match(code, at):
        end = _end(code, m.end(), len(code), "()")
        inner = m.end() + 1
        found = []
        if "spyOn" not in m[0] and code[inner : end - 1].strip():
            found.append(_alike(code, inner + _space(code, inner), depth + 1))
        return _together(found + _chained(code, end, depth))
    # A function, with its parameters in brackets or one bare name.
    m = re.compile(r"(?:async\b\s*)?(function\b\s*\w*\s*)?").match(code, at)
    assert m is not None
    start = m.end()
    if code[start : start + 1] == "(":
        end = _end(code, start, len(code), "()")
        params = code[start + 1 : end - 1]
        if m[1]:
            head = re.compile(r"\s*(?::[^{;]+)?(?=\{)").match(code, end)
        else:
            head = _ARROW.match(code, end)
            if not head:  # `(… ) as typeof fetch`
                inner = at + 1 + _space(code, at + 1)
                return _alike(code, inner, depth + 1) if start == at else None
    else:
        bare = re.compile(r"(\w+)(?=\s*=>)").match(code, start)
        if not bare:
            return _named(code, at, depth)
        params, head = bare[1], _ARROW.match(code, bare.end())
    if not head:
        return None
    begin = head.end()
    block = code[begin : begin + 1] == "{"
    end = _end(code, begin, len(code), "{}") if block else _stop(code, begin)
    if block and code[end - 1] != "}":
        return None
    if _reads(params, code[begin:end]):
        return False
    return True if _gives_data(code[begin:end]) else None


def _space(code: str, at: int) -> int:
    return len(code[at:]) - len(code[at:].lstrip())


def _together(found: list[bool | None]) -> bool | None:
    """Of all the answers of one mock: one that looks at the address is enough."""
    return False if False in found else True if True in found else None


def _chained(code: str, at: int, depth: int) -> list[bool | None]:
    """`.mockResolvedValue(…)` and the like, from ``at`` on."""
    found: list[bool | None] = []
    while m := _CHAIN.match(code, at):
        at, inner = _end(code, m.end(), len(code), "()"), m.end() + 1
        if m[1].startswith("Implementation"):
            found.append(_alike(code, inner + _space(code, inner), depth + 1))
        elif m[1].startswith(("ResolvedValue", "ReturnValue")):
            found.append(True if _gives_data(code[inner : at - 1]) else None)
    return found


def _named(code: str, at: int, depth: int) -> bool | None:
    """A stand-in that has a name: the declaration before it, and what is set on it later."""
    if not (m := _NAME.match(code, at)):
        return None
    name = re.escape(m[1])
    made = re.compile(
        rf"\b(?:const|let|var)\s+{name}(?:\s*:[^=;\n]*)?\s*=\s*|(?=\b(?:async\s+)?function\s+{name}\b)"
    )
    places = [x.end() for x in made.finditer(code)]
    if not places:
        return None
    before = [p for p in places if p < at]
    found = [_alike(code, before[-1] if before else places[0], depth + 1)]
    for x in re.finditer(rf"\b{name}(?=\s*\.\s*mock\w+\s*\()", code):
        found += _chained(code, x.end(), depth)
    return _together(found)


def fetch_problem(text: str) -> str:
    """What is wrong with the stand-ins for `fetch` in a test in JavaScript or TypeScript;
    ``""`` = nothing, or nothing that can be told."""
    code = _code(text)
    for m in _PLACES.finditer(text):
        # What stands in a comment or a string is blanked, and is no stand-in.
        if code[m.start()] == text[m.start()] and _alike(code, m.end()):
            return ALIKE
    return ""


__all__ = ["ALIKE", "fetch_problem"]

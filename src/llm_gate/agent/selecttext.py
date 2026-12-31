# SPDX-License-Identifier: AGPL-3.0-or-later
"""A test of a page that reads the text of a select (docs/NEW-PROJECT.md §4, §9).

`select.textContent` is the text of *all* its options, chosen or not. So "Ada is not chosen any
more" is never true of a select that offers Ada, whatever is built. What is chosen is the text of
`select.selectedOptions[0]`.

Read by the text, as :mod:`.testguard` reads JavaScript, and only where the test itself says that
the element is an ``HTMLSelectElement``.
"""

from __future__ import annotations

import re

from llm_gate.agent.copyacts import _Reader
from llm_gate.agent.webtext import one_line

_READS = re.compile(r"\s*[?!]?\.\s*(textContent|innerText)\b")
_TYPE = r"HTMLSelectElement\b"
_CAST = re.compile(rf"\bas\s+{_TYPE}\s*\)\s*$")
#: `function picker(title: string): HTMLSelectElement {`, `const box = (): HTMLSelectElement =>`
_GIVES = re.compile(
    rf"\bfunction\s+(\w+)\s*\([^()]*\)\s*:\s*{_TYPE}"
    rf"|\b(?:const|let)\s+(\w+)\s*=\s*\([^()]*\)\s*:\s*{_TYPE}(?=[^=;]*=>)"
)
#: `const box: HTMLSelectElement = …`, `const box = … as HTMLSelectElement;`
_IS = re.compile(
    rf"\b(?:const|let)\s+(\w+)\s*(?::\s*{_TYPE}|=(?!=)[^;\n]*\bas\s+{_TYPE}\s*(?=;|\n|$))"
)


def _places(text: str) -> list[tuple[int, int, int]]:
    """Each such read: where its element begins, where that ends, and where the text of all its
    options is asked for (`textContent`)."""
    reader = _Reader(text)
    code = reader.code
    gives = {m[1] or m[2] for m in _GIVES.finditer(code)}
    known = {m[1] for m in _IS.finditer(code)}
    out = []
    for m in _READS.finditer(code):
        at = reader.before(m.start())
        of = code[at : m.start()].strip()
        call = re.match(r"(\w+)\s*\(", of)
        if _CAST.search(of) or of in known or (call and of[-1] == ")" and call[1] in gives):
            out.append((at, m.start(), m.start(1)))
    return out


def all_options_read(text: str) -> str:
    """What to say to the writer of such a test; ``""`` = it has none."""
    for at, _, name in _places(text)[:1]:
        line, end = text.count("\n", 0, at) + 1, name + len("textContent")
        return (
            f"line {line}: `{one_line(text[at:end].strip(), 80)}` is the text of all options of the "
            "select, chosen or not. What is chosen: `select.selectedOptions[0]?.textContent`; what "
            "it offers: `Array.from(select.options)`"
        )
    return ""


def chosen_option_read(text: str) -> str:
    """``text`` with the chosen option read in each of these places; ``""`` = there is none."""
    out = text
    for _, _, name in reversed(_places(text)):
        out = f"{out[:name]}selectedOptions[0]?.{out[name:]}"
    return out if out != text else ""


__all__ = ["all_options_read", "chosen_option_read"]

# SPDX-License-Identifier: AGPL-3.0-or-later
"""The functions, methods and classes of a source file, by name and with their lines.

Only Python is parsed. For every other language, and for Python with a syntax error,
:func:`symbols_of` says so, and :func:`mentions` finds the lines that have the name.
Lines are numbered as the ``read`` tool numbers them."""

from __future__ import annotations

import ast
import difflib
import re
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import accumulate
from pathlib import PurePosixPath

_NEAREST = 5
_MENTIONS = 40


class NotParsed(Exception):
    """The names of this file are not known; the message says why."""


@dataclass(frozen=True)
class Symbol:
    name: str  # with the names around it: "Class.method"
    kind: str  # class | function | method
    first: int  # with its decorators
    last: int

    @property
    def lines(self) -> str:
        return f"{self.first}-{self.last}"


def symbols_of(text: str, file: str) -> list[Symbol]:
    """All of them, in the order of the file; :class:`NotParsed`."""
    if PurePosixPath(file).suffix.lower() not in (".py", ".pyi"):
        raise NotParsed(f"{file} is not Python, the only language that is parsed")
    text = text.removeprefix("\ufeff")
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:
        raise NotParsed(f"{file} cannot be parsed (line {exc.lineno}: {exc.msg})") from exc
    except (ValueError, RecursionError, MemoryError) as exc:
        raise NotParsed(f"{file} cannot be parsed ({type(exc).__name__})") from exc
    # Where a form feed or the like stands, str.splitlines() begins a line and Python does not.
    parts = re.split(r"\r\n|\r|\n", text)
    number = [1, *accumulate((len(f"{p}\n".splitlines()) for p in parts), initial=1)]
    out: list[Symbol] = []
    todo: list[tuple[ast.AST, str, bool]] = [(tree, "", False)]
    while todo:  # no recursion: an expression may be nested deeply
        node, around, in_class = todo.pop()
        for child in ast.iter_child_nodes(node):
            if not isinstance(child, ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef):
                if not isinstance(child, ast.expr):
                    todo.append((child, around, in_class))
                continue
            name = f"{around}{child.name}"
            is_class = isinstance(child, ast.ClassDef)
            kind = "class" if is_class else "method" if in_class else "function"
            first = min([child.lineno, *(d.lineno for d in child.decorator_list)])
            last = number[(child.end_lineno or child.lineno) + 1] - 1
            out.append(Symbol(name, kind, number[first], last))
            todo.append((child, f"{name}.", is_class))
    return sorted(out, key=lambda s: (s.first, -s.last))


def pick(symbols: list[Symbol], name: str) -> tuple[list[Symbol], str]:
    """The one that ``name`` means, or why there is none. More than one only where the file
    defines the same name again (a property and its setter). ``method`` alone
    is enough when only one class has it."""
    want = name.removesuffix("()").replace("::", ".")
    if same := [s for s in symbols if s.name == want]:
        return same, ""
    ends = [s for s in symbols if s.name.endswith(f".{want}")]
    if len({s.name for s in ends}) == 1:
        return ends, ""
    if ends:
        return [], f"{name} is the name of several: {_listed(ends)}"
    last = want.rpartition(".")[2]
    by = {s.name: s for s in reversed(symbols)}
    near = [s for s in by.values() if s.name.rpartition(".")[2] == last][:_NEAREST]
    near += [by[n] for n in difflib.get_close_matches(want, by, _NEAREST)]
    short = {n.rpartition(".")[2]: s for n, s in by.items()}
    near += [short[n] for n in difflib.get_close_matches(last, short, _NEAREST)]
    near = list(dict.fromkeys(near))[:_NEAREST]
    return [], f"there is no {name}" + (f"; the nearest names: {_listed(near)}" if near else "")


def _listed(symbols: list[Symbol]) -> str:
    more = f" and {len(symbols) - 10} more" if len(symbols) > 10 else ""
    return ", ".join(f"{s.name} ({s.lines})" for s in symbols[:10]) + more


def mentions(lines: list[str], name: str) -> list[int]:
    """The numbers of the first lines that have the last part of ``name`` as a word."""
    last = re.split(r"::|[.#]", name.removesuffix("()"))[-1] or name
    word = re.compile(rf"(?<![\w$]){re.escape(last)}(?![\w$])")
    return [n for n, line in enumerate(lines, 1) if word.search(line)][:_MENTIONS]


def row(number: int, line: str) -> str:
    """A line of a file as ``read`` shows it."""
    return f"{number:>6}\t{line}"


def outline_row(s: Symbol) -> str:
    return f"{s.lines}\t{s.kind} {s.name}"


def ranges(numbers: Iterable[int]) -> str:
    """``10-12, 20-20``"""
    out: list[list[int]] = []
    for n in numbers:
        if out and n == out[-1][1] + 1:
            out[-1][1] = n
        else:
            out.append([n, n])
    return ", ".join(f"{a}-{b}" for a, b in out)


__all__ = [
    "NotParsed",
    "Symbol",
    "mentions",
    "outline_row",
    "pick",
    "ranges",
    "row",
    "symbols_of",
]

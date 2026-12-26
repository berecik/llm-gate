# SPDX-License-Identifier: AGPL-3.0-or-later
"""A new app in the settings of a Django project (``llm-gate add``, docs/NEW-PROJECT.md §9).

Django finds the models of an app only when ``INSTALLED_APPS`` names it. That one line is
written by code, for a patch with ``installs_app`` that the person approved, before the tests of the app are
written: :meth:`.AddGenerator.install_app`. Nothing here imports or runs the project.
"""

from __future__ import annotations

import ast
import re

_NAME = "INSTALLED_APPS"
_COMMENT = re.compile(rb"#[^\n]*")
_Literal = ast.List | ast.Tuple


def _only_list(tree: ast.Module) -> tuple[_Literal | None, str]:
    """The one plain list that is ``INSTALLED_APPS`` in this file, or why there is none that
    can be changed safely. What is put together, or changed anywhere else in the file, is
    not: a line in one of its parts may be the wrong one."""
    lists = [
        n.value
        for n in tree.body
        if (isinstance(n, ast.Assign) and len(n.targets) == 1 and _is_name(n.targets[0]))
        or (isinstance(n, ast.AnnAssign) and _is_name(n.target))
    ]
    if not lists:
        return None, f"it does not assign {_NAME} by itself"
    if len(lists) > 1:
        return None, f"it assigns {_NAME} more than once"
    node = lists[0]
    if not isinstance(node, ast.List | ast.Tuple) or not all(
        isinstance(e, ast.Constant) and isinstance(e.value, str) for e in node.elts
    ):
        return None, f"{_NAME} is not a plain list of names there"
    read = {id(c) for n in ast.walk(tree) if isinstance(n, ast.Compare) for c in n.comparators}
    uses = [n for n in ast.walk(tree) if _is_name(n) and id(n) not in read]
    named = [
        n
        for n in ast.walk(tree)
        if (isinstance(n, ast.alias) and _NAME in (n.name, n.asname))
        or (isinstance(n, ast.Constant) and n.value == _NAME)
        # `from .local import *` behind the list may bring another one.
        or (isinstance(n, ast.ImportFrom) and n.names[0].name == "*" and n.lineno > node.lineno)
    ]
    if len(uses) > 1 or named:
        return None, f"it uses or changes {_NAME} in another place too"
    return node, ""


def _is_name(node: ast.AST) -> bool:
    return isinstance(node, ast.Name) and node.id == _NAME


def _named(node: _Literal, app: str) -> bool:
    return any(
        isinstance(e, ast.Constant)
        and isinstance(e.value, str)
        and (e.value == app or e.value.startswith(f"{app}.apps."))
        for e in node.elts
    )


def why_not(data: bytes, app: str) -> str:
    """Why :func:`with_app` cannot add ``app`` to this file; ``""`` = it can."""
    try:
        why = _only_list(ast.parse(data))[1]
    except (SyntaxError, ValueError, RecursionError):
        return "it cannot be read as Python"
    return why or ("" if with_app(data, app) else "the list has a form that is not known")


def with_app(data: bytes, app: str) -> bytes | None:
    """The settings file with ``app`` at the end of ``INSTALLED_APPS``; as it is when the app
    is there already; ``None`` when that cannot be done safely (:func:`why_not`). Nothing else changes: the
    result is read again and compared."""
    try:
        tree = ast.parse(data)
    except (SyntaxError, ValueError, RecursionError):
        return None
    node, _ = _only_list(tree)
    if node is None:
        return None
    if _named(node, app):
        return data
    lines = data.splitlines(keepends=True)
    start = [0]
    for line in lines:
        start.append(start[-1] + len(line))
    if node.end_lineno is None or node.end_col_offset is None:
        return None
    close = start[node.end_lineno - 1] + node.end_col_offset - 1  # of the bracket
    if not node.elts:
        comma = b"," if isinstance(node, ast.Tuple) else b""
        out = data[:close] + f'"{app}"'.encode() + comma + data[close:]
    else:
        last = node.elts[-1]
        if last.end_lineno is None or last.end_col_offset is None:
            return None
        end = start[last.end_lineno - 1] + last.end_col_offset
        quote = b"'" if data[end - 1 : end] == b"'" else b'"'
        new = quote + app.encode() + quote
        comma = b"" if b"," in _COMMENT.sub(b"", data[end:close]) else b","
        if last.end_lineno == node.end_lineno:
            out = data[:end] + b", " + new + data[end:]
        else:
            indent = lines[last.lineno - 1][: last.col_offset]
            indent = indent if not indent.strip() else b"    "
            eol = b"\r\n" if lines[last.end_lineno - 1].endswith(b"\r\n") else b"\n"
            at = start[node.end_lineno - 1]  # the line of the bracket
            out = data[:end] + comma + data[end:at] + indent + new + b"," + eol + data[at:]
    node.elts.append(ast.Constant(app))
    try:
        same = ast.dump(ast.parse(out)) == ast.dump(tree)
    except (SyntaxError, ValueError):
        return None
    return out if same else None


__all__ = ["why_not", "with_app"]

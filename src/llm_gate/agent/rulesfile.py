# SPDX-License-Identifier: AGPL-3.0-or-later
"""Rules that are added to a project's own ``.llm-gate/permissions.yaml``
(docs/NEW-PROJECT.md §9), as text: what the owner wrote stays, with its comments."""

from __future__ import annotations

import copy
import re
from collections.abc import Mapping, Sequence

import yaml

from llm_gate.agent.permissions import RuleSet

Rules = Mapping[tuple[str, str], Sequence[str]]


def with_rules(text: str, new: Rules, note: str) -> str | None:
    """``text`` with the patterns of ``new``, ``(verdict, kind) → patterns``, each under a
    comment ``note``; ``None`` when it is not written so that lines can be put in, or cannot
    be read. What comes out is read again: it holds the old rules and the new ones, no more."""
    try:
        old = yaml.safe_load(text)
        old = {} if old is None else old
        RuleSet.of(old)
        want = copy.deepcopy(old)
        out = text if not text or text.endswith("\n") else f"{text}\n"
        for (verdict, kind), patterns in new.items():
            block = want.setdefault(verdict, {})
            have = block.setdefault(kind, [])
            more = [p for p in patterns if p not in have]
            if more:
                block[kind] = [*more, *have]
                out = _put(out, verdict, kind, more, note)
        return out if yaml.safe_load(out) == want else None
    except (yaml.YAMLError, ValueError, TypeError, AttributeError, RecursionError):
        return None


def _put(text: str, verdict: str, kind: str, patterns: list[str], note: str) -> str:
    def rows(indent: str) -> str:
        items = "".join(f"{indent}- {_quoted(p)}\n" for p in patterns)
        return f"{indent}# {note}\n{items}"

    top = re.search(rf"^{verdict}:[ \t]*(?:#.*)?\n", text, re.MULTILINE)
    if top is None:
        return f"{text}{verdict}:\n  {kind}:\n{rows('    ')}"
    end = re.compile(r"^[^\s#]", re.MULTILINE).search(text, top.end())
    limit = end.start() if end else len(text)
    at = re.compile(rf"^([ \t]+){kind}:[ \t]*(?:#.*)?\n", re.MULTILINE).search(
        text, top.end(), limit
    )
    if at is None:
        first = re.compile(r"^([ \t]+)[^\s#]", re.MULTILINE).search(text, top.end(), limit)
        indent = first[1] if first else "  "
        return f"{text[: top.end()]}{indent}{kind}:\n{rows(indent + '  ')}{text[top.end() :]}"
    item = re.compile(r"^([ \t]*)- ", re.MULTILINE).search(text, at.end(), limit)
    indent = item[1] if item else at[1] + "  "
    return f"{text[: at.end()]}{rows(indent)}{text[at.end() :]}"


def _quoted(pattern: str) -> str:
    return str(yaml.safe_dump(pattern, width=10_000, default_style='"')).strip()


__all__ = ["Rules", "with_rules"]

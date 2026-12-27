# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the sentences of a new project's specification are about (docs/NEW-PROJECT.md §3): the
make targets they name, and what is no feature although it was written as one. A feature gets a
test file in one service. `make run`, the README and one port for page and service are the
project's as a whole, and a layout is seen in a browser only: they belong under ``constraints``."""

from __future__ import annotations

import re
from dataclasses import replace

from llm_gate.agent.fixedtests import _ONE_PORT, _PAGE_AT
from llm_gate.agent.spec import _TEXT, Feature, ProjectSpec
from llm_gate.agent.topics import kind_of_piece

# -- make targets ------------------------------------------------------------------------------

_NAME = r"[a-z][a-z0-9_-]*"
#: In code marks any name is a target. In quotes too, but for the words that follow "make" in
#: prose. Without marks only the usual names are, and not in "make test data".
_MAKE = re.compile(
    rf"`make (?P<code>{_NAME})"
    rf"|['\"‘’“”„«]make (?P<quoted>(?!(?:sure|it|a|an|the|this|that|them|use|do|up|sense)\b){_NAME})"
    r"(?=\s+\w+=\S+['\"’”“»]|['\"’”“»])"
    r"|(?<![\w`'\"-])make (?P<plain>run|test|stop|build|dev|start|install|lint|format|clean|check)\b"
    r"(?!-\w|\s+(?:code|data|times?|cases?|marks?|easy|easier|fast|faster|simple|simpler|possible)\b)"
)


def make_names(text: str) -> list[str]:
    """The make targets that the text names, each once, in its order."""
    return list(dict.fromkeys(m[m.lastgroup or 0] for m in _MAKE.finditer(text)))


# -- what is no feature --------------------------------------------------------------------------

_README = re.compile(
    r"\bREADME(?:\.md)?\b[^.\n]*\b(?:lists?|names?|says?|explains?|describes?|documents?|shows?|"
    r"contains?|has|tells?|covers?)\b"
    r"|\b(?:documented|described|listed|explained|named|said|written)\b[^.\n]*\bin (?:the |a )?README\b",
    re.IGNORECASE,
)
_FRESH = re.compile(r"\b(?:fresh|clean|new) (?:clone|checkout|copy)\b", re.IGNORECASE)
#: "After `make run`, …": how it was started, not what is to be seen.
_STARTED = re.compile(
    r"\s*(?:after|once|when|with|while)\s+(?:running\s+)?[`'\"]?make (?:run|start|dev|up|serve)\b[`'\"]?"
    r"(?:\s+(?:is running|runs|has (?:run|started)|was (?:run|started)))?\s*,?\s*",
    re.IGNORECASE,
)
_REQUEST = re.compile(
    r"\b(GET|POST|PUT|PATCH|DELETE|HEAD)\s+[`'\"]?(?:https?://[^/\s]+)?(/[^\s`'\",]*)"
)
_LAYOUT = re.compile(
    r"\bhorizontal(?:ly)?[ -]scroll|\bscroll\w*\s+(?:horizontal|sideways)|\bviewport\b"
    r"|\boverflow\w*\s+(?:of\s+)?(?:the\s+)?(?:screen|page|window)\b"
    r"|\b(?:at|on|of|to|from|below|above|under|least|width|height|is|are)\s+\d+\s?(?:px|pixels?)\b"
    r"|\b\d+\s?(?:px|pixels?)\s+(?:wide|high|tall|screens?|width|height)\b",
    re.IGNORECASE,
)


def _asks(line: str) -> bool:
    """Does it name a request that a service answers, other than ``GET /``?"""
    return any((m[1], m[2]) != ("GET", "/") for m in _REQUEST.finditer(line))


def _of_project(line: str, page: bool) -> bool:
    """Is it about the project as a whole? ``page``: it has a page beside a service."""
    if _README.search(line):
        return True
    started = _STARTED.match(line)
    rest = line[started.end() :] if started else line
    if _asks(rest):
        return False
    if page and (_PAGE_AT.search(rest) or _ONE_PORT.search(rest)):
        return True
    return bool(make_names(rest) or _FRESH.search(rest))


def _of_layout(line: str) -> bool:
    return not _asks(line) and bool(_LAYOUT.search(line))


def for_a_test(constraint: str) -> bool:
    """May the test of a feature go by it? Not when no such test can show it."""
    return not _of_project(constraint, True) and not _of_layout(constraint)


def _sorted(spec: ProjectSpec) -> list[tuple[Feature, list[str], list[str]]]:
    """(feature, its lines about the project, its lines about the layout), where it has some."""
    page = any(kind_of_piece(s.stack, s.role) == "web" for s in spec.services)
    both = page and len(spec.services) > 1
    out = []
    for f in spec.features:
        ours = [x for x in f.acceptance if _of_project(x, both)]
        layout = [x for x in f.acceptance if page and x not in ours and _of_layout(x)]
        if ours or layout:
            out.append((f, ours, layout))
    return out


def misplaced(spec: ProjectSpec) -> list[str]:
    """What the interviewer is told of such lines."""
    return [
        f"features {f.id}: no test of a feature can show {x!r}. Write it as a sentence under "
        '"constraints" and take it out of "features"'
        for f, ours, layout in _sorted(spec)
        for x in (*ours, *layout)
    ]


def routed(spec: ProjectSpec) -> tuple[ProjectSpec, list[str]]:
    """The specification with these lines under ``constraints``, and a notice for each feature
    that had some. A feature without another line goes with them."""
    features, constraints, notes = [], list(spec.constraints), []
    found = {f.id: (ours, layout) for f, ours, layout in _sorted(spec)}
    for f in spec.features:
        ours, layout = found.get(f.id, ([], []))
        moved = [*ours, *layout]
        left = [x for x in f.acceptance if x not in moved]
        if left or not moved:
            features.append(replace(f, acceptance=left))
        for x in moved:
            said = f"{f.text.rstrip('. ')}: {x}" if f.text and f.text != x else x
            constraints.append(said if len(said) <= _TEXT else x)
        what = (
            f"{f.id} is a constraint now" if not left else f"a part of {f.id} is a constraint now"
        )
        if ours:
            notes.append(
                f"{what}, not a feature with a test: {'; '.join(ours)}. It is about the project as a "
                f"whole: the targets of project.mk, the documentation, or page and service on one port"
            )
        if layout:
            notes.append(
                f"{what}, and nothing tests it: {'; '.join(layout)}. The tests have no browser, so "
                "they see no layout. Look at it yourself"
            )
    if notes and not features:
        note = (
            "no feature is left when what is about the project as a whole is taken out; they stay"
        )
        return spec, [f"{note}, and their tests may not be possible"]
    kept = {f.id for f in features}
    features = [replace(f, needs=[n for n in f.needs if n in kept]) for f in features]
    constraints = list(dict.fromkeys(constraints))
    return replace(spec, features=features, constraints=constraints), notes


__all__ = ["for_a_test", "make_names", "misplaced", "routed"]

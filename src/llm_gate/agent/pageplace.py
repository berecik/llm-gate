# SPDX-License-Identifier: AGPL-3.0-or-later
"""Where the test kit of a page belongs in a project, and whether a page can have one.

The tests of the service ``web`` are in ``acceptance/web/`` and its kit is in the folder ``kit``
there. The settings of vitest that :mod:`judgekit` writes beside it load ``kit/setup.ts`` before
the tests as soon as that file is there. :mod:`.newjudge` writes it (``new.page_kit``).
"""

from __future__ import annotations

import json
import posixpath
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from llm_gate.agent.judgekit import DOMS, OTHER_RUNNERS, RENDERED_BY, _node_packages
from llm_gate.agent.pagekit import page_kit, routes_of
from llm_gate.agent.pagerules import with_rules


def kit_folder(page: str) -> str:
    """The folder of the kit of the service ``page``, from the root of the project."""
    return f"acceptance/{page}/kit"


def app_path(path: str, page: str) -> str:
    """The root component of the page in the folder ``path`` (``.``: the whole project), as an
    import in its kit names it. It has no ending: the builders choose it, and TypeScript takes
    no import that ends in ``.tsx``."""
    return posixpath.relpath(posixpath.join(path, "src/App"), kit_folder(page))


def kit_at(
    path: str, page: str, names: Mapping[str, Any], contract: Any, rules: Any = None
) -> dict[str, str]:
    """The files of the kit of the service ``page`` in the folder ``path``: path in the project
    → text. ``names`` is the data of ``names.json``, ``contract`` the parsed contract of the
    service that the page talks to and ``rules`` the data of ``rules.json``, which is written as
    well; rules with problems are a ValueError."""
    routes = routes_of(contract)
    if rules is not None:
        routes = with_rules(routes, rules)
    files = page_kit(names, routes, app_path(path, page))
    if rules is not None:
        files["rules.json"] = json.dumps(rules, indent=2, ensure_ascii=False) + "\n"
    return {f"{kit_folder(page)}/{name}": text for name, text in files.items()}


def kit_fits(root: Path, path: str, page: str, contract: Any) -> bool:
    """Can the service ``page`` in the folder ``path`` have a kit? Its package.json must name
    vitest, React, Testing Library and a DOM, all of them installed, with no other test runner
    beside them, and the contract must have an operation. A page whose tests were written
    before its names keeps the tests that it has."""
    here = {n for n, v in _node_packages(root, path).items() if v != "not installed"}
    if not here >= {"vitest", *RENDERED_BY} or here.isdisjoint(DOMS):
        return False
    if any((root / path / "node_modules" / n).is_dir() for n in OTHER_RUNNERS):
        return False
    older = any((root / "acceptance" / page).glob("accept_*"))
    if older and not (root / kit_folder(page) / "names.json").is_file():
        return False
    return bool(routes_of(contract)["operations"])

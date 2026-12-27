# SPDX-License-Identifier: AGPL-3.0-or-later
"""A generator that writes in the folder of another service: do the tests of that service still
pass? Its own test target says so, when it has one and a rule allows it."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel
from test_add_generators import Tree, script, spec_with
from test_add_lost_runs import stage
from test_add_module import add, make_project
from test_cascade import _env  # noqa: F401 — autouse fixture

GEN = {"id": "codegen", "command": "python3 tools/gen.py", "owns": ["apps/web/generated"]}
FILE = "apps/web/generated/a.txt"
MAKE = "test:\n\t{command}\n"
#: Red as soon as the file says something else than the first commit.
SAME = MAKE.format(command="grep -q old generated/a.txt")


def build(
    tmp_path: Path, make: str, *texts: str, gen: dict[str, Any] = GEN, **more: str
) -> tuple[dict[str, Any], Tree]:
    left = list(texts)

    def write(root: Path, _n: int) -> None:
        (root / FILE).write_text(left.pop(0) if len(left) > 1 else left[0])

    makes = {"apps/web/Makefile": make} if make else {}
    root, tree = make_project(tmp_path / "p", **{FILE: "old\n", **makes, **more}), Tree(write)
    argv = ("--allow-setup", "--allow-generators", "all")
    with FakeModel(script()) as fake:
        _, r = add(fake, root, tmp_path, *argv, spec=spec_with(gen), tree_runner=tree)
    return r, tree


def untested(r: dict[str, Any]) -> list[str]:
    return [n for n in r["notices"] if "which belongs to the service web" in n]


def test_tests_that_stay_green_are_no_notice(tmp_path: Path) -> None:
    r, _ = build(tmp_path, SAME, "old, and more\n")
    assert r["error"] == "" and untested(r) == [], r


def test_red_after_green_fails_the_setup(tmp_path: Path) -> None:
    r, tree = build(tmp_path, SAME, "new\n")
    assert stage(r, "setup")["status"] == "failed" and len(tree.calls) == 1, r
    assert "`make test (in apps/web/)` was green before the generator codegen" in r["error"]


def test_red_after_the_build_fails_the_run(tmp_path: Path) -> None:
    r, _ = build(tmp_path, SAME, "old, and more\n", "new\n")
    assert stage(r, "accept")["status"] == "failed", r
    assert "a service in which a generator wrote fails its own tests" in r["error"]


@pytest.mark.parametrize(
    ("make", "more", "why"),
    [
        ("", {}, "llm-gate knows no command for them"),
        (MAKE.format(command="false"), {}, "was not green before the generator ran"),
        ("", {"Makefile": "check:\n\ttrue\ntest-web:\n\ttrue\n"}, "--allow 'bash:make test-web'"),
    ],
)
def test_what_was_not_run_is_said(
    tmp_path: Path, make: str, more: dict[str, str], why: str
) -> None:
    r, _ = build(tmp_path, make, "new\n", **more)
    assert r["error"] == "", r
    (n,) = untested(r)
    assert why in n and "codegen rewrote apps/web/generated/" in n and "were not run" in n


def test_a_generator_that_changes_nothing_is_no_notice(tmp_path: Path) -> None:
    r, _ = build(tmp_path, "", "old\n")
    assert r["error"] == "" and untested(r) == [], r

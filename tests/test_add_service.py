# SPDX-License-Identifier: AGPL-3.0-or-later
"""A module that changes a service that is there: does the service still run? Its own `e2e` or
`smoke` target says so, when it has one and a rule allows it."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel
from test_add_lost_runs import stage
from test_add_module import BUILT, SERVER, SPEC, add, make_project, script
from test_cascade import _env  # noqa: F401 — autouse fixture

MAKE = "e2e:\n\tgrep -q {word} server.py\n"
ALLOW = ("--allow", "bash:make e2e")


def build(
    tmp_path: Path, make: str, patched: str, *argv: str, answer: str = "yes"
) -> tuple[dict[str, Any], FakeModel]:
    more = {"apps/api/Makefile": make} if make else {}
    root = make_project(tmp_path / "p", **more)
    made = {"apps/mobile/client.py": BUILT, "apps/api/server.py": patched}
    if answer != "yes":
        made.pop("apps/api/server.py")
    argv = ("--allow-setup", *(("--allow-patches", "all") if answer == "yes" else ()), *argv)
    with FakeModel(script(build=made)) as fake:
        _, r = add(fake, root, tmp_path, *argv, spec=SPEC)
    return r, fake


def unproved(r: dict[str, Any]) -> list[str]:
    return [n for n in r["notices"] if "nothing proves that the running service" in n]


FINE = SERVER + "# the app may ask\n"


def test_a_service_that_still_runs_is_no_notice(tmp_path: Path) -> None:
    r, _ = build(tmp_path, MAKE.format(word="ALLOWED"), FINE, *ALLOW)
    assert r["error"] == "" and unproved(r) == [], r


def test_a_service_that_the_module_broke_stops_the_run(tmp_path: Path) -> None:
    broken = MAKE.format(word="ALLOWED").replace("grep", "! grep -q 'may ask' server.py && grep")
    r, fake = build(tmp_path, broken, FINE, *ALLOW)
    assert stage(r, "accept")["status"] == "failed", r
    assert "was green before the module was built" in r["error"] and "make e2e" in r["error"]
    # The repair is told what is wrong, not that generated files are old.
    assert "a service that the module changes does not run" in r["error"]
    assert "was green before" in "\n".join(str(b["messages"]) for b in fake.bodies)


@pytest.mark.parametrize(
    ("make", "argv", "why"),
    [
        ("", ALLOW, "no make target"),
        (MAKE.format(word="ALLOWED"), (), "no rule allows"),
        (MAKE.format(word="nowhere"), ALLOW, "failed before anything was built"),
    ],
)
def test_what_nothing_proves_is_said(
    tmp_path: Path, make: str, argv: tuple[str, ...], why: str
) -> None:
    r, _ = build(tmp_path, make, FINE, *argv)
    assert r["error"] == "", r
    (n,) = unproved(r)
    assert why in n and "the module changes api" in n


def test_a_refused_patch_changes_no_service(tmp_path: Path) -> None:
    r, _ = build(tmp_path, "", FINE, answer="no")
    assert r["error"] == "" and unproved(r) == [], r

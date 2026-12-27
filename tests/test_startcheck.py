# SPDX-License-Identifier: AGPL-3.0-or-later
"""The check that starts a new project once (:mod:`llm_gate.agent.startcheck`)."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from agent_fake import FakeModel
from test_cascade import _env  # noqa: F401 — autouse fixture
from test_contained import Make, home, make, needs_bwrap  # noqa: F401 — fixtures
from test_new_kit import SPEC, _short, generator  # noqa: F401 — autouse fixture

from llm_gate.agent import startcheck
from llm_gate.agent.checks import run_check
from llm_gate.agent.generate import protected_paths
from llm_gate.agent.newjudge import NewGenerator, root_makefile
from llm_gate.agent.permissions import path_matches
from llm_gate.agent.spec import parse_spec

LIB = {"id": "lib", "path": "lib", "stack": "Python 3", "role": "a command-line tool"}


def project(tmp_path: Path, mk: str, **kw: Any) -> NewGenerator:
    """A project after its judge, with this ``project.mk``."""
    spec = parse_spec({**SPEC, "services": [SPEC["services"][1]], "contracts": [], **kw})
    with FakeModel([]) as fake:
        g = generator(fake, tmp_path, spec)
    g.old = False  # type: ignore[misc]
    g.kits = {s.id: SimpleNamespace(start="x", unit="x", django=False) for s in spec.services}  # type: ignore[misc]
    (g.root / "acceptance").mkdir(parents=True)
    (g.root / startcheck.START_FILE).write_text(startcheck.script())
    (g.root / "Makefile").write_text(root_makefile({}, ["run"]))
    if mk:
        (g.root / "project.mk").write_text(f".PHONY: run\nrun:\n{mk}")
    return g


def start(g: NewGenerator) -> tuple[bool, str]:
    (check,) = g.start_checks()
    assert check in g.targets_checks()
    r = subprocess.run(
        check.command, shell=True, cwd=g.root, capture_output=True, text=True, check=False
    )
    return r.returncode == 0, r.stdout + r.stderr


def gone(pid: int) -> bool:
    for _ in range(40):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return True
        time.sleep(0.05)
    return False


def test_a_path_that_is_wrong_after_a_cd_is_red(tmp_path: Path) -> None:
    g = project(tmp_path, "\tcd api && PYTHONPATH=src exec api/.venv/bin/python -m notes\n")
    (g.root / "api").mkdir()
    ok, out = start(g)
    assert not ok and "api/.venv/bin/python" in out and "ended at once with status 2" in out


def test_without_project_mk_it_is_red(tmp_path: Path) -> None:
    ok, out = start(project(tmp_path, ""))
    assert not ok and "project.mk" in out


@pytest.mark.parametrize("behind", ["", " &"])  # in the foreground, and left in the background
def test_what_stays_up_is_green_and_nothing_is_left(tmp_path: Path, behind: str) -> None:
    line = "\t(trap '' TERM; echo $$PORT > port; sh -c 'echo $$$$ > pid; exec sleep 60')"
    text = startcheck.script().replace("GRACE_S = 0.5, 5.0", "GRACE_S = 0.5, 0.5")
    g = project(tmp_path, f"{line}{behind}\n")
    (g.root / startcheck.START_FILE).write_text(text)  # it ignores SIGTERM: SIGKILL comes
    ok, out = start(g)
    assert ok and "still ran" in out, out
    assert 0 < int((g.root / "port").read_text()) < 65536
    assert gone(int((g.root / "pid").read_text()))


def test_a_start_that_leaves_nothing_running(tmp_path: Path) -> None:
    ok, out = start(project(tmp_path / "a", "\techo hello\n"))
    assert not ok and "hello" in out and "it started nothing that stays" in out
    g = project(tmp_path / "b", "\techo hello\n", services=[LIB])  # no service: it may end
    assert start(g)[0]
    (g.root / "project.mk").write_text("run:\n\tfalse\n")
    assert not start(g)[0]


def test_a_port_that_somebody_else_has_is_no_fault(tmp_path: Path) -> None:
    said = "\t@echo 'Error: listen EADDRINUSE: address already in use :::%s'; exit 1\n"
    ok, out = start(project(tmp_path / "a", said % "80"))
    assert ok and "EADDRINUSE" in out and "notice: a port" in out
    ok, out = start(project(tmp_path / "b", said % "'$$PORT'"))  # it took its own port twice
    assert not ok and "notice" not in out


def test_only_a_target_that_starts_the_project_is_started(tmp_path: Path) -> None:
    g = project(tmp_path, "", summary="Keeps notes. `make stop` ends it.")
    assert g.start_checks() == [] and len(g.targets_checks()) == 1
    assert "Nobody runs the targets" in g.targets_job()
    g.spec.summary = "`make dev` or `make run`"
    assert [c.name for c in g.start_checks()] == ["start dev", "start run"]
    job = g.targets_job()
    assert "`python3 acceptance/_start.py dev`" in job and "free port" in job
    allowed = g.ruled().allow
    assert "bash:python3 acceptance/_start.py run" in allowed
    g.kits["x"] = None
    g.spec.services.append(parse_spec({**SPEC, "contracts": []}).services[0])
    g.kits["web"] = None  # a model wrote a part of the judge: the planner's way
    assert g.start_checks() == []


def test_the_script_is_not_the_workers(tmp_path: Path) -> None:
    kept = protected_paths(parse_spec(SPEC))
    assert any(path_matches(p, tmp_path / startcheck.START_FILE, tmp_path) for p in kept)


@needs_bwrap
def test_it_runs_in_the_sandbox_and_cannot_be_changed_there(make: Make) -> None:  # noqa: F811
    ctx = make()
    (ctx.root / startcheck.START_FILE).write_text(startcheck.script())
    (ctx.root / "Makefile").write_text("run:\n\tpython3 -m http.server $$PORT --bind 127.0.0.1\n")
    check = startcheck.start_check("run", may_end=False)
    ctx.policy.grant("bash", check.command)
    res = run_check(check, ctx.root, ctx.policy)
    assert res.ok and "still ran" in res.output, res
    (ctx.root / "Makefile").write_text(f"run:\n\techo pass > {startcheck.START_FILE}\n")
    res = run_check(check, ctx.root, ctx.policy)
    assert res.status == "fail" and "ended at once with status 2" in res.output, res
    assert (ctx.root / startcheck.START_FILE).read_text() == startcheck.script()

# SPDX-License-Identifier: AGPL-3.0-or-later
"""A stopped child never outlives its call, whatever signals it ignores.

Real processes: a leader and a grandchild that shares its output pipe. The
timeout (or Ctrl-C) is held back until both are ready, so a slow machine
cannot stop them before they ignore the signals.
"""

from __future__ import annotations

import os
import shlex
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from llm_gate.agent import ladder, procgroup, setup_run, supervisor
from llm_gate.agent.checks import Check, run_check
from llm_gate.agent.permissions import Policy
from llm_gate.agent.settings import Settings, agent_config
from llm_gate.agent.spec import SetupStep
from llm_gate.agent.tools import ToolContext, all_tools

GRACE_S = 0.5
READY_S = 60.0  # two interpreters start, on a loaded machine
RETURN_S = 15.0  # far above grace + reaping, far below the children's sleep
SLEEP_S = 300

# argv: pid file, "stubborn" or "polite" leader, "group" or "away" grandchild
CHILD = f"""
import os, signal, subprocess, sys, time
pids, leader, where = sys.argv[1:4]
def ignore():
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
def ready():
    with open(pids, "a") as f:
        f.write(f"{{os.getpid()}}\\n")
if leader == "grandchild":
    ignore()
    ready()
else:
    subprocess.Popen([sys.executable, __file__, pids, "grandchild", where],
                     start_new_session=where == "away")
    if leader == "stubborn":
        ignore()
    else:
        signal.signal(signal.SIGTERM, signal.SIG_DFL)
        signal.signal(signal.SIGINT, signal.SIG_DFL)
    print("started", flush=True)
    ready()
time.sleep({SLEEP_S})
"""


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:  # killed, but not yet reaped by init
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        return not Path("/proc/self/stat").exists()
    return stat.rpartition(")")[2].split()[0] not in "ZX"


def _gone(pids: list[int]) -> bool:
    end = time.monotonic() + 10
    while any(map(_alive, pids)):
        if time.monotonic() > end:
            return False
        time.sleep(0.02)
    return True


class Family:
    """The leader and the grandchild of one test."""

    def __init__(self, root: Path) -> None:
        self.script = root / "child.py"
        self.script.write_text(CHILD)
        self.file = root / "pids"
        self.ready_at = 0.0

    def argv(self, leader: str, where: str = "group") -> list[str]:
        return [sys.executable, str(self.script), str(self.file), leader, where]

    def pids(self) -> list[int]:
        return [int(x) for x in self.file.read_text().split()] if self.file.exists() else []

    def wait_ready(self) -> None:
        end = time.monotonic() + READY_S
        while len(self.pids()) < 2:
            assert time.monotonic() < end, "the children did not start"
            time.sleep(0.02)
        self.ready_at = time.monotonic()


@pytest.fixture
def family(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Family]:
    monkeypatch.setattr(procgroup, "GRACE_S", GRACE_S)
    fam = Family(tmp_path)
    yield fam
    for pid in fam.pids():
        if _alive(pid):
            os.kill(pid, signal.SIGKILL)


def _trigger(monkeypatch: pytest.MonkeyPatch, fam: Family, what: str) -> None:
    """The first ``communicate`` ends by timeout or Ctrl-C once both are ready."""
    real = subprocess.Popen.communicate

    def communicate(self: subprocess.Popen[Any], *a: Any, **kw: Any) -> Any:
        if fam.ready_at:
            return real(self, *a, **kw)
        fam.wait_ready()
        if what == "ctrl-c":
            raise KeyboardInterrupt
        return real(self, *a, **{**kw, "timeout": 0.1})

    monkeypatch.setattr(subprocess.Popen, "communicate", communicate)


def _policy(root: Path) -> Policy:
    policy = Policy(root)
    policy.grant("bash", "*")
    return policy


def _bash(argv: list[str], root: Path) -> str:
    ctx = ToolContext(root, _policy(root), Settings.from_config(agent_config()))
    result = all_tools()["bash"].run({"command": shlex.join(argv)}, ctx)
    assert not result.ok and "timed out" in result.text
    assert ctx.commands[0]["exit_code"] is None
    return result.text


def _check(argv: list[str], root: Path) -> str:
    result = run_check(Check("slow", shlex.join(argv)), root, _policy(root))
    assert (result.status, result.exit_code) == ("timeout", None), result.output
    return result.output


def _setup(argv: list[str], root: Path) -> str:
    step = SetupStep(shlex.join(argv))
    result = setup_run._execute(
        step, root, argv, None, setup_run.SetupConfig(), time.monotonic() + 100
    )
    assert (result.status, result.exit_code) == ("timeout", None)
    return result.output


def _claude(argv: list[str], root: Path) -> str:
    with pytest.raises(subprocess.TimeoutExpired):
        supervisor.run_child(argv, "a prompt", root, dict(os.environ), 100.0)
    return "started"  # the output of a timed-out run is not returned


SITES = {"claude": _claude, "bash": _bash, "check": _check, "setup": _setup}


@pytest.mark.parametrize("leader", ["stubborn", "polite"])
@pytest.mark.parametrize("what", ["timeout", "ctrl-c"])
@pytest.mark.parametrize("site", SITES)
def test_nothing_of_the_group_outlives_the_call(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    family: Family,
    site: str,
    what: str,
    leader: str,
) -> None:
    call: Callable[[list[str], Path], str] = SITES[site]
    _trigger(monkeypatch, family, what)
    if what == "ctrl-c":
        with pytest.raises(KeyboardInterrupt):
            call(family.argv(leader), tmp_path)
    else:
        assert "started" in call(family.argv(leader), tmp_path)
    assert time.monotonic() - family.ready_at < RETURN_S
    assert _gone(family.pids())


@pytest.mark.parametrize("site", SITES)
def test_a_process_that_left_the_group_does_not_hold_the_call(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: Family, site: str
) -> None:
    """It keeps the output pipe open; the call returns with what has arrived."""
    _trigger(monkeypatch, family, "timeout")
    assert "started" in SITES[site](family.argv("polite", "away"), tmp_path)
    assert time.monotonic() - family.ready_at < RETURN_S


def test_a_group_that_is_already_gone(tmp_path: Path) -> None:
    proc = subprocess.Popen(["true"], cwd=tmp_path, start_new_session=True)
    proc.wait(timeout=30)
    procgroup.stop_group(proc)
    assert proc.returncode == 0


def test_the_ladder_still_offers_its_runner() -> None:
    assert ladder.run_group is procgroup.run_group

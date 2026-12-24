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
from llm_gate.eval import sandbox

LINUX = sys.platform == "linux"
linux_only = pytest.mark.skipif(not LINUX, reason="the warden needs Linux")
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
    if LINUX:
        assert _gone(family.pids())


# -- after a normal end ----------------------------------------------------------------------

# argv: pid file, how the server is started. Every shape ends with exit code 0
# and leaves the server behind, without the output pipe.
LEAVER = f"""
import os, subprocess, sys, time
pids, how = sys.argv[1:3]
quiet = dict.fromkeys(("stdin", "stdout", "stderr"), subprocess.DEVNULL)
server = [sys.executable, "-c", "import os, sys, time\\n"
          "open(sys.argv[1], 'a').write(f'{{os.getpid()}}\\\\n'); time.sleep({SLEEP_S})", pids]
def up():
    while not (os.path.exists(pids) and open(pids).read().endswith("\\n")):
        time.sleep(0.02)
if how == "runner":  # `go run`: a test ends the runner, and its child goes on
    code = "import subprocess, sys; subprocess.run(sys.argv[1:])"
    runner = subprocess.Popen([sys.executable, "-c", code, *server], **quiet)
    up()
    runner.kill()
    runner.wait()
elif how == "daemon":  # forks twice, in a session of its own
    if os.fork() == 0:
        os.setsid()
        if os.fork() == 0:
            subprocess.Popen(server, **quiet)
        os._exit(0)
    os.wait()
else:
    subprocess.Popen(server, start_new_session=how == "session", **quiet)
up()
print("served")
"""


def _run_bash(argv: list[str], root: Path) -> str:
    ctx = ToolContext(root, _policy(root), Settings.from_config(agent_config()))
    result = all_tools()["bash"].run({"command": shlex.join(argv)}, ctx)
    assert result.ok, result.text
    return result.text


def _run_check(argv: list[str], root: Path) -> str:
    result = run_check(Check("smoke", shlex.join(argv)), root, _policy(root))
    assert result.ok, result.output
    return result.output


def _run_setup(argv: list[str], root: Path) -> str:
    cfg = setup_run.SetupConfig(sandbox=False)
    step = SetupStep(shlex.join(argv))
    result = setup_run.run_step(step, root, cfg, time.monotonic() + 100)
    assert result.status == "ok", result.output
    return result.output


def _run_claude(argv: list[str], root: Path) -> str:
    code, out, err = supervisor.run_child(argv, "a prompt", root, dict(os.environ), 100.0)
    assert code == 0, err
    return out


ENDED = {"claude": _run_claude, "bash": _run_bash, "check": _run_check, "setup": _run_setup}


def _leaver(root: Path, fam: Family, how: str) -> list[str]:
    script = root / "leaver.py"
    script.write_text(LEAVER)
    return [sys.executable, str(script), str(fam.file), how]


@pytest.mark.parametrize("how", ["runner", "background", "session", "daemon"])
@pytest.mark.parametrize("site", ENDED)
def test_a_server_does_not_outlive_the_command_that_started_it(
    tmp_path: Path, family: Family, site: str, how: str
) -> None:
    if not LINUX and how in ("session", "daemon"):
        pytest.skip("only Linux finds a process that left the group")
    bystander = subprocess.Popen(["sleep", str(SLEEP_S)], cwd=tmp_path)
    try:
        assert "served" in ENDED[site](_leaver(tmp_path, family, how), tmp_path)
        assert len(family.pids()) == 1
        assert _gone(family.pids())
        assert bystander.poll() is None  # same folder, but not the command's
    finally:
        bystander.kill()
        bystander.wait()


@pytest.mark.parametrize("site", ENDED)
def test_without_a_warden_the_group_is_ended(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, family: Family, site: str
) -> None:
    """What macOS gets."""
    monkeypatch.setattr(procgroup, "_has_warden", lambda: False)
    assert "served" in ENDED[site](_leaver(tmp_path, family, "runner"), tmp_path)
    assert len(family.pids()) == 1 and _gone(family.pids())


ONE_CHECK = """
import sys
from pathlib import Path
from llm_gate.agent.checks import Check, run_check
from llm_gate.agent.permissions import Policy

policy = Policy(Path(sys.argv[1]))
policy.grant("bash", "*")
run_check(Check("slow", sys.argv[2]), Path(sys.argv[1]), policy)
"""


@linux_only
@pytest.mark.parametrize("sig", [signal.SIGTERM, signal.SIGKILL])
def test_a_command_ends_when_llm_gate_dies(
    tmp_path: Path, family: Family, sig: signal.Signals
) -> None:
    """No handler runs here: the kernel tells the warden."""
    src = str(Path(procgroup.__file__).parents[2])
    run = subprocess.Popen(
        [sys.executable, "-c", ONE_CHECK, str(tmp_path), shlex.join(family.argv("polite", "away"))],
        env={**os.environ, "PYTHONPATH": src},
    )
    try:
        family.wait_ready()
    finally:
        run.send_signal(sig)
        run.wait(timeout=30)
    assert _gone(family.pids())


@linux_only
def test_the_warden_is_not_noticed(tmp_path: Path) -> None:
    def run(command: str, **env: str) -> tuple[int, str]:
        env = {"PATH": os.defpath, **env}
        code, out, _ = procgroup.run_group(["/bin/sh", "-c", command], "in", tmp_path, env, 60)
        return code, out

    assert run("cat; exit 3") == (3, "in")
    assert run("kill -TERM $$")[0] == -signal.SIGTERM
    assert run("kill -KILL $$")[0] == -signal.SIGKILL
    assert "LC_CTYPE" not in run("env", LANG="C")[1]
    assert "LC_CTYPE=C\n" in run("env", LC_CTYPE="C")[1]
    # a short-lived helper may finish: `cmd > >(tee log)`
    assert run("(sleep 0.1; echo late) &") == (0, "late\n")
    with pytest.raises(FileNotFoundError):
        procgroup.start_group(["no-such-program"], cwd=tmp_path)
    (tmp_path / "plain").write_text("")
    with pytest.raises(PermissionError):
        procgroup.start_group(["./plain"], cwd=tmp_path)


def _with_argument(token: str) -> list[int]:
    """Processes with this argument: a sandbox has process ids of its own."""
    out = []
    for p in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            if token.encode() in p.read_bytes().split(b"\0"):
                out.append(int(p.parent.name))
        except OSError:
            pass
    return out


@linux_only
@pytest.mark.skipif(not sandbox.available(), reason="bubblewrap is not installed")
def test_an_interrupted_sandbox_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    token = f"token-{os.getpid()}-{time.monotonic_ns()}"
    script = f"setsid sh -c 'sleep {SLEEP_S}; :' {token} & sleep {SLEEP_S}"
    seen: list[int] = []

    def communicate(self: subprocess.Popen[Any], *a: Any, **kw: Any) -> Any:
        end = time.monotonic() + READY_S
        while not seen and self.poll() is None and time.monotonic() < end:
            seen.extend(_with_argument(token))
            time.sleep(0.02)
        raise KeyboardInterrupt

    monkeypatch.setattr(subprocess.Popen, "communicate", communicate)
    with pytest.raises(KeyboardInterrupt):
        sandbox.run(tmp_path, ["/bin/sh", "-c", script], timeout_s=60)
    if not seen:
        pytest.skip("bubblewrap cannot make a sandbox here")
    assert _gone(seen)


def test_a_group_that_is_already_gone(tmp_path: Path) -> None:
    proc = subprocess.Popen(["true"], cwd=tmp_path, start_new_session=True)
    proc.wait(timeout=30)
    procgroup.stop_group(proc)
    assert proc.returncode == 0


def test_the_ladder_still_offers_its_runner() -> None:
    assert ladder.run_group is procgroup.run_group

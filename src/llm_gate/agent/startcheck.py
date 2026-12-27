# SPDX-License-Identifier: AGPL-3.0-or-later
"""The check that really starts a new project once (docs/NEW-PROJECT.md §4): ``make run`` and
the like, from the root, for a few seconds. llm-gate writes the script into ``acceptance/``,
where no agent can change it. It runs as every other check does, in the sandbox too."""

from __future__ import annotations

from llm_gate.agent.checks import Check
from llm_gate.agent.judgekit import HEADER

#: The targets that start a project.
STARTS = ("run", "start", "serve", "dev")
START_FILE = "acceptance/_start.py"
#: How long a start is watched. One that is still running then is a good one.
WAIT_S = 5.0

_SCRIPT = '''\
@HEADER@
# Starts `make TARGET` as the owner of the project does, with PORT set to a free port, and stops
# it with all it started. One that ends at once with an error is red, and so is one that leaves
# nothing running, but for `--may-end`: a project without a service.
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
import time

WAIT_S, GRACE_S = @WAIT@, 5.0
IN_USE = re.compile(
    r"address already in use|EADDRINUSE|\\bport \\d+ is (?:already )?in use|port is already allocated",
    re.IGNORECASE,
)


def alive(group, sig=0):
    """Signal the process group; is anything left of it?"""
    try:
        os.killpg(group, sig)
    except ProcessLookupError:
        return False
    except PermissionError:  # macOS says so of a group that has only ended processes
        return False
    return True


def stop(proc):
    end = time.monotonic() + GRACE_S
    left = alive(proc.pid, signal.SIGTERM)
    while left and time.monotonic() < end:
        time.sleep(0.05)
        proc.poll()
        left = alive(proc.pid)
    if left:
        alive(proc.pid, signal.SIGKILL)
    proc.wait()


def main(target, may_end):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = str(s.getsockname()[1])
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))  # so that `finally` runs
    with tempfile.TemporaryFile() as out:
        proc = subprocess.Popen(
            ["make", target],
            stdin=subprocess.DEVNULL,
            stdout=out,
            stderr=subprocess.STDOUT,
            env={**os.environ, "PORT": port},
            start_new_session=True,
        )
        try:
            end = time.monotonic() + WAIT_S
            code = proc.poll()
            # One that ended well may have left the service in the background.
            while time.monotonic() < end and (code is None or (code == 0 and alive(proc.pid))):
                time.sleep(0.05)
                code = proc.poll()
            runs = code is None or (code == 0 and alive(proc.pid))
        finally:
            stop(proc)
        out.seek(0)
        said = out.read().decode("utf-8", "replace")
    if runs:
        print(f"`make {target}` still ran after {WAIT_S:g} s, and was stopped")
        return 0
    print("\\n".join(said.splitlines()[-40:]))
    # The port that it was given was free: when that one is taken, the project took it twice.
    if any(IN_USE.search(x) and port not in x for x in said.splitlines()):
        print(f"notice: a port that `make {target}` wants is in use on this machine. So this")
        print("does not show whether it starts, and is not counted as a fault")
        return 0
    if code:
        print(f"`make {target}` ended at once with status {code} (PORT was {port})")
        return 1
    if may_end:
        print(f"`make {target}` ended with status 0")
        return 0
    print(f"`make {target}` ended at once with status 0: it started nothing that stays")
    return 1


sys.exit(main(sys.argv[1], "--may-end" in sys.argv[2:]))
'''


def script() -> str:
    return _SCRIPT.replace("@HEADER@", HEADER).replace("@WAIT@", f"{WAIT_S:g}")


def start_check(target: str, *, may_end: bool) -> Check:
    """``may_end``: the project has no service, so a start that ends well is a good one."""
    more = " --may-end" if may_end else ""
    return Check(f"start {target}", f"python3 {START_FILE} {target}{more}", 60)


__all__ = ["STARTS", "START_FILE", "script", "start_check"]

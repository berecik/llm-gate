# SPDX-License-Identifier: AGPL-3.0-or-later
"""Child processes in their own process group, and one rule to stop them.

Whoever starts a child with ``start_new_session=True`` stops it with
:func:`stop_group`: signal the whole group politely, wait at most
:data:`GRACE_S`, SIGKILL what is left, reap. No step waits without a bound, so
a process that ignores the polite signal cannot outlive a deadline.
"""

from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

#: How long a group may take to end after the polite signal.
GRACE_S = 5.0
#: How long to wait for the killed child, and for the rest of its output.
REAP_S = 2.0


def _signal_group(pid: int, sig: int) -> bool:
    """Signal a process group; false when it no longer exists."""
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def stop_group(proc: subprocess.Popen[Any], sig: signal.Signals = signal.SIGTERM) -> None:
    """End ``proc`` and its whole process group, in bounded time. The group is
    killed even when the wait is interrupted (a second Ctrl-C)."""
    alive = _signal_group(proc.pid, sig)
    end = time.monotonic() + GRACE_S
    try:
        while alive and time.monotonic() < end:
            time.sleep(0.02)
            proc.poll()  # an unreaped leader would keep the group in existence
            alive = _signal_group(proc.pid, 0)
    finally:
        if alive:
            _signal_group(proc.pid, signal.SIGKILL)
        try:
            proc.wait(timeout=REAP_S)
        except subprocess.TimeoutExpired:
            pass


def close_pipes(proc: subprocess.Popen[Any]) -> None:
    for pipe in (proc.stdin, proc.stdout, proc.stderr):
        if pipe is not None:
            try:
                pipe.close()
            except OSError:  # unsent input for a child that is gone
                pass


def drain(proc: subprocess.Popen[bytes]) -> bytes:
    """What a stopped child wrote to stdout. A process that left the group may
    still hold the pipe: then what has arrived after :data:`REAP_S`."""
    try:
        out, _ = proc.communicate(timeout=REAP_S)
    except subprocess.TimeoutExpired as exc:
        out = exc.output
    finally:
        close_pipes(proc)
    return out or b""


def run_group(
    argv: list[str], stdin: str, cwd: Path, env: dict[str, str], timeout: float
) -> tuple[int, str, str]:
    """Run a child to its end or until ``timeout`` (then
    :class:`subprocess.TimeoutExpired` is raised). Nothing of its process group
    outlives the call, whichever way it ends."""
    proc = subprocess.Popen(
        argv,
        cwd=cwd,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        out, err = proc.communicate(stdin, timeout=timeout)
    except BaseException:  # also Ctrl-C: the terminal's does not reach the group
        try:
            stop_group(proc, signal.SIGINT)  # ends claude's turn cleanly
        finally:
            close_pipes(proc)
        raise
    _signal_group(proc.pid, signal.SIGKILL)  # what it left in the background
    return proc.returncode, out or "", err or ""

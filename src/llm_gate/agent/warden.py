# SPDX-License-Identifier: AGPL-3.0-or-later
"""The parent of one command on Linux: when the command ends, all it started ends.

A process group is not enough: a server that a test started through ``go run``
outlives it after a normal end, and a child that calls ``setsid`` leaves the
group. This small process stands between llm-gate and the command as a *child
subreaper*: a descendant whose parent dies becomes its child, whatever session
or group it is in. So it knows exactly what the command started, and nothing
else is ever signalled. It ends, with the command's exit status, only when no
descendant is left:

* the command ended: what is left gets :data:`SETTLE_S` to finish by itself
  (``cmd > >(tee log)``), then SIGTERM, then after the grace SIGKILL;
* SIGTERM, SIGINT or SIGHUP: passed on to every descendant, SIGKILL after the grace;
* :data:`KILL_NOW`: SIGKILL at once;
* llm-gate died, also by SIGKILL: the kernel sends SIGTERM.

:func:`.procgroup.start_group` runs this file on its own (``python -I -S``,
standard library only) with the grace, its process id and a file descriptor with
the command line as JSON, so the command is not in this process's own command
line, where a ``pkill -f`` of the command would find it.
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time

SETTLE_S = 0.3
#: How long to wait for killed processes that the kernel does not let go of.
GIVE_UP_S = 5.0
KILL_NOW = signal.SIGUSR1
_PASSED_ON = (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)
_PDEATHSIG, _DUMPABLE, _NAME, _SUBREAPER = 1, 4, 15, 36  # linux/prctl.h


def descendants(pid: int) -> list[int]:
    """Every living descendant of ``pid``, from ``/proc``."""
    children: dict[int, list[int]] = {}  # a dead child as a negative number
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat", "rb") as f:
                state, parent = f.read().rpartition(b")")[2].split()[:2]
        except (OSError, ValueError):  # it ended meanwhile
            continue
        dead = state in (b"Z", b"X")  # its other threads may still have children
        children.setdefault(int(parent), []).append(-int(name) if dead else int(name))
    out: list[int] = []
    todo = [pid]
    while todo:
        for child in children.get(todo.pop(), []):
            todo.append(abs(child))
            if child > 0:
                out.append(child)
    return out


def signal_all(pid: int, sig: int) -> None:
    """Signal every descendant of ``pid``, not ``pid`` itself."""
    for p in descendants(pid):
        try:
            os.kill(p, sig)
        except (ProcessLookupError, PermissionError):
            pass


def _exec(argv: list[str], mask: set[int | signal.Signals]) -> None:
    """In the forked child: become the command, in a session of its own."""
    try:
        os.setsid()
        for sig in (signal.SIGPIPE, signal.SIGXFSZ):  # Python ignores them
            signal.signal(sig, signal.SIG_DFL)
        if signal.getsignal(signal.SIGINT) is signal.default_int_handler:
            signal.signal(signal.SIGINT, signal.SIG_DFL)
        signal.pthread_sigmask(signal.SIG_SETMASK, mask)
        os.execvp(argv[0], argv)
    except OSError as exc:
        os.write(2, f"{argv[0]}: {exc.strerror}\n".encode())
    finally:
        os._exit(127)


def _watch(child: int, grace: float) -> int:
    """Until no descendant is left; the wait status of ``child``."""
    me, status = os.getpid(), 0
    term_at = kill_at = float("inf")  # when what is left is asked, and made, to end
    wake = {signal.SIGCHLD, KILL_NOW, *_PASSED_ON}
    while True:
        try:
            while (got := os.waitpid(-1, os.WNOHANG))[0]:
                if got[0] == child:
                    status = got[1]
                    term_at = time.monotonic() + SETTLE_S
        except ChildProcessError:  # no child means no descendant: orphans come here
            return status
        now = time.monotonic()
        if now >= kill_at + GIVE_UP_S:
            return status
        if now >= kill_at:
            signal_all(me, signal.SIGKILL)  # again and again: one may be forking
        elif now >= term_at:
            term_at = float("inf")
            if kill_at == float("inf"):  # otherwise they were asked already
                signal_all(me, signal.SIGTERM)
                kill_at = now + grace
        due = min(term_at, kill_at)
        wait = 0.05 if now >= kill_at else min(max(due - now, 0.0), 3600.0)
        came = signal.sigtimedwait(wake, wait)
        if came is None or came.si_signo == signal.SIGCHLD:
            continue
        if came.si_signo == KILL_NOW:
            kill_at = min(kill_at, time.monotonic())
        else:
            signal_all(me, came.si_signo)
            kill_at = min(kill_at, time.monotonic() + grace)


def main() -> None:
    import ctypes

    grace, parent, fd = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    with open(fd, encoding="utf-8") as f:
        order = json.load(f)
    os.environ.pop("LC_CTYPE", None)  # Python changes it in a C locale
    if order["lc_ctype"] is not None:
        os.environ["LC_CTYPE"] = order["lc_ctype"]
    prctl = ctypes.CDLL(None, use_errno=True).prctl
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)  # ignored = nothing to wait for
    # Blocked signals wait for sigtimedwait; one that came earlier ended this process.
    mask = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGCHLD, KILL_NOW, *_PASSED_ON})
    prctl(_NAME, b"llm-gate-run", 0, 0, 0)
    if prctl(_SUBREAPER, 1, 0, 0, 0) != 0:
        sys.exit("llm-gate: this kernel has no child subreaper")
    prctl(_PDEATHSIG, int(signal.SIGTERM), 0, 0, 0)
    if os.getppid() != parent:  # it died before the line above
        return
    child = os.fork()
    if child == 0:
        _exec(order["argv"], mask)
    null = os.open(os.devnull, os.O_RDWR)
    for own in range(3):  # the pipes belong to the command: it alone keeps them open
        os.dup2(null, own)
    status = _watch(child, grace)
    if os.WIFSIGNALED(status):  # end the same way, without a second core dump
        sig = os.WTERMSIG(status)
        prctl(_DUMPABLE, 0, 0, 0, 0)
        if sig != signal.SIGKILL:
            signal.signal(sig, signal.SIG_DFL)
        signal.pthread_sigmask(signal.SIG_UNBLOCK, {sig})
        os.kill(os.getpid(), sig)
    os._exit(os.waitstatus_to_exitcode(status) & 0xFF)


if __name__ == "__main__":
    main()

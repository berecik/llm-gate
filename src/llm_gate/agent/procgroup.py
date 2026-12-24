# SPDX-License-Identifier: AGPL-3.0-or-later
"""Commands that leave no process behind, and one rule to stop them.

Whoever starts a child with :func:`start_group` ends it with
:func:`stop_group`, also after a normal end: signal all it started politely,
wait at most :data:`GRACE_S`, SIGKILL what is left, reap. No step waits without
a bound, so a process that ignores the polite signal cannot outlive a deadline.

On Linux "all it started" is every descendant, in whatever session: the command
runs under :mod:`.warden`, which also ends it when this process dies.
Elsewhere (macOS) it is the process group: a child that calls ``setsid`` is not
found, and SIGKILL of this process leaves the children behind.

A group of its own also misses the signals its parent gets. A command that runs
such children does so inside :func:`orderly_stop`, which makes SIGTERM and
SIGHUP the same ``KeyboardInterrupt`` as Ctrl-C, so that every ``except`` that
stops a group works for them too.
"""

from __future__ import annotations

import errno
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import weakref
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from llm_gate.agent import warden

#: How long a group may take to end after the polite signal.
GRACE_S = 5.0
#: How long to wait for the killed child, and for the rest of its output.
REAP_S = 2.0
#: A second SIGTERM or SIGHUP this soon after one is taken for the same request.
SAME_STOP_S = 10.0

_lock = threading.Lock()
_live: set[subprocess.Popen[Any]] = set()  # groups that were started and not yet seen to end
_wardens: weakref.WeakSet[subprocess.Popen[Any]] = weakref.WeakSet()  # run by .warden
_closed = 0  # > 0: no group may start (all_stopped)
_held = 0  # > 0: a signal waits (main thread only, as signal handlers are)
_pending = ""
_last = -SAME_STOP_S


def _on_signal(signum: int, _frame: Any) -> None:
    global _pending, _last
    now = time.monotonic()
    if signum != signal.SIGINT and now - _last < SAME_STOP_S:
        return
    _last = now
    name = signal.Signals(signum).name
    if _held:
        _pending = name
    else:
        raise KeyboardInterrupt(name)


@contextmanager
def signals_held(*, drop: bool = False) -> Iterator[None]:
    """A signal of :func:`orderly_stop` waits until the end of the block; with
    ``drop`` it is forgotten when the block was finished."""
    global _held, _pending
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    _held += 1
    try:
        yield
        if drop:
            _pending = ""
    finally:
        _held -= 1
    if _pending and not _held:
        name, _pending = _pending, ""
        raise KeyboardInterrupt(name)


@contextmanager
def orderly_stop(*, leave: bool = False) -> Iterator[None]:
    """SIGTERM and SIGHUP end the block like Ctrl-C, by ``KeyboardInterrupt``
    (its text is the signal's name). ``leave``: by ``SystemExit`` with 128 + N,
    for a prompt that goes on after Ctrl-C. Groups that are still alive at the
    end are stopped. Signals that are ignored (``nohup``) or handled by somebody
    else stay as they are; outside the main thread nothing changes."""
    global _last, _pending
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def exit_now(signum: int, _frame: Any) -> None:
        raise SystemExit(128 + signum)

    _last, _pending = -SAME_STOP_S, ""
    own = (signal.SIG_DFL, signal.default_int_handler)
    signals = (signal.SIGTERM, signal.SIGHUP, *(() if leave else (signal.SIGINT,)))
    old = {s: h for s in signals if (h := signal.getsignal(s)) in own}
    try:
        for s in old:
            signal.signal(s, exit_now if leave else _on_signal)
        yield
    finally:
        try:
            if old:
                _stop_live()
        finally:
            for s, h in old.items():
                signal.signal(s, h)


def _stop_live() -> None:
    with _lock:
        procs = [p for p in _live if p.returncode is None]
        _live.clear()
    for p in procs:  # all at once: one grace for the lot
        _signal_group(p.pid, signal.SIGINT)
    for p in procs:
        stop_group(p, 0)  # signalled already


@contextmanager
def all_stopped() -> Iterator[None]:
    """Stop every group of this process, also those that other threads wait
    for. Until the end of the block none can start: :func:`start_group` raises
    ``KeyboardInterrupt``, which ends the work of those threads."""
    global _closed
    with _lock:
        _closed += 1
    try:
        _stop_live()
        yield
    finally:
        with _lock:
            _closed -= 1


def _has_warden() -> bool:
    return sys.platform == "linux" and bool(sys.executable)


def _find(program: str, cwd: Any, env: dict[str, str] | None) -> None:
    """The error ``Popen`` raises for a program that cannot be started: under
    the warden it would only be an exit code."""
    path = os.path.join(cwd or "", program) if os.sep in program else program
    if shutil.which(path, path=(os.environ if env is None else env).get("PATH", os.defpath)):
        return
    code = errno.EACCES if os.sep in program and os.path.exists(path) else errno.ENOENT
    raise OSError(code, os.strerror(code), program)


def _popen(argv: list[str], **kw: Any) -> subprocess.Popen[Any]:
    if not _has_warden():
        return subprocess.Popen(argv, start_new_session=True, **kw)
    _find(argv[0], kw.get("cwd"), kw.get("env"))
    fd = os.memfd_create("command")
    try:
        with open(fd, "w", encoding="utf-8", closefd=False) as f:
            env = os.environ if kw.get("env") is None else kw["env"]
            json.dump({"argv": argv, "lc_ctype": env.get("LC_CTYPE")}, f)
        os.lseek(fd, 0, os.SEEK_SET)
        own = [sys.executable, "-I", "-S", os.path.abspath(warden.__file__)]
        own += [str(GRACE_S), str(os.getpid()), str(fd)]
        proc = subprocess.Popen(own, start_new_session=True, pass_fds=(fd,), **kw)
    finally:
        os.close(fd)
    proc.args = argv
    _wardens.add(proc)
    return proc


def start_group(argv: list[str], **kw: Any) -> subprocess.Popen[Any]:
    """``Popen`` for a command that :func:`stop_group` can end with all it
    started. A signal that comes while the child is being started stops it: no
    child is left that nobody knows. The calling thread must outlive the
    command: to the kernel it is the parent."""
    proc: subprocess.Popen[Any] | None = None
    try:
        with signals_held(), _lock:
            if _closed:
                raise KeyboardInterrupt("stopping")
            _live.difference_update([p for p in _live if p.returncode is not None])
            proc = _popen(argv, **kw)
            _live.add(proc)
    except BaseException:
        if proc is not None:
            stop_group(proc)
            close_pipes(proc)
        raise
    return proc


def _signal_group(pid: int, sig: int) -> bool:
    """Signal a process group; false when it no longer exists."""
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def stop_group(proc: subprocess.Popen[Any], sig: int = signal.SIGTERM) -> None:
    """End ``proc`` and all it started, in bounded time; after a normal end,
    what it left in the background. It is killed even when the wait is
    interrupted (a second Ctrl-C)."""
    guarded = proc in _wardens
    if guarded and proc.returncode is not None:
        return  # the warden ends last
    alive = _signal_group(proc.pid, sig)  # a warden is alone in its group and passes it on
    end = time.monotonic() + GRACE_S + (REAP_S if guarded else 0)  # the warden kills by itself
    try:
        while alive and time.monotonic() < end:
            time.sleep(0.02)
            proc.poll()  # an unreaped leader would keep the group in existence
            alive = _signal_group(proc.pid, 0)
    finally:
        if alive and guarded:
            _signal_group(proc.pid, warden.KILL_NOW)
            try:
                proc.wait(timeout=REAP_S)
            except subprocess.TimeoutExpired:  # it hangs: do its work
                warden.signal_all(proc.pid, signal.SIGKILL)
        if alive and proc.returncode is None:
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
    :class:`subprocess.TimeoutExpired` is raised). Nothing it started outlives
    the call, whichever way it ends."""
    proc = start_group(
        argv,
        cwd=cwd,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        out, err = proc.communicate(stdin, timeout=timeout)
    except BaseException:  # also Ctrl-C: the terminal's does not reach the group
        try:
            stop_group(proc, signal.SIGINT)  # ends claude's turn cleanly
        finally:
            close_pipes(proc)
        raise
    stop_group(proc)  # what it left in the background
    return proc.returncode, out or "", err or ""

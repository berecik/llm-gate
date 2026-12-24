# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate slot`` — one big job at a time on a GPU (docs/SLOTS.md).

A slot is a name for a GPU. A job takes it before it starts and gives it back
at the end; while it holds it, it renews the lease, so the slot of a job that
crashed is free again when the time to live has passed. Everything is in files
in one directory (:func:`slots_dir`), so programs in any language can take part
through the command line. Nothing is enforced: only jobs that ask are kept apart.

* ``NAME.json``   — the lease, replaced as a whole under a lock on
* ``NAME.lock``;
* ``NAME.wanted`` — its modification time says when a person last needed the
  GPU (the gateway's mark). While that is recent no job may take the slot, and
  a holder is asked to give it back at its next good moment.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import logging
import os
import re
import secrets
import signal
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from llm_gate.limits import amount

log = logging.getLogger("llm_gate.slots")

TTL_S = 120.0
BEAT_S = 10.0  # how often a holder in this process renews
POLL_S = 2.0  # how often one that waits asks again
WANTED_S = 60.0  # how long a person's request keeps jobs off
LOCK_TIMEOUT_S = 5.0
MAX_TTL_S = 86400.0
#: ``NAME:LEASE`` of the job this process is a part of (``llm-gate slot run``).
LEASE_ENV = "LLM_GATE_SLOT_LEASE"
#: A file that is there while that job is asked to give the slot back.
YIELD_ENV = "LLM_GATE_SLOT_YIELD_FILE"
DIR_ENV = "LLM_GATE_SLOT_DIR"
PRIORITY_HEADER = "X-LLM-Gate-Priority"  # batch = a job, not a person

EXIT_OK, EXIT_BUSY, EXIT_USAGE, EXIT_YIELD, EXIT_LOST = 0, 1, 2, 3, 4
EXIT_SPLIT = 5  # `slot status`: leases in a second directory too
EXIT_RUN_BUSY = 75  # `slot run`: 1 would look like the command's own (EX_TEMPFAIL)

_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,31}")
_LABEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,63}")


def default_dir() -> Path:
    """``$XDG_RUNTIME_DIR/llm-gate/slots``; without the variable (cron, a bare
    shell) the directory it would name, else one under ``/tmp``."""
    base = os.environ.get("XDG_RUNTIME_DIR")
    if not base and _own_dir(Path(f"/run/user/{os.getuid()}")):
        base = f"/run/user/{os.getuid()}"
    return (Path(base) / "llm-gate" if base else Path(f"/tmp/llm-gate-{os.getuid()}")) / "slots"


def slots_dir() -> Path:
    """Where the slots are: the same for every process of a user, or they do not
    exclude each other. So it follows neither the state or runtime directory of
    llm-gate nor a program that embeds it; ``LLM_GATE_SLOT_DIR`` alone moves it."""
    own = os.environ.get(DIR_ENV)
    return Path(own).expanduser() if own else default_dir()


def _own_dir(path: Path) -> bool:
    try:
        st = path.lstat()
    except OSError:
        return False
    return stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid()


class SlotBusy(Exception):
    """The slot could not be had; the message says who has it."""


def check_name(name: str) -> str:
    if not _NAME.fullmatch(name):
        raise ValueError(
            f"slot name {name!r}: 1 to 32 lowercase letters, digits and dashes, "
            "beginning with a letter or digit"
        )
    return name


def _label(what: str, text: str) -> str:
    if not _LABEL.fullmatch(text):
        raise ValueError(f"{what} {text!r}: up to 64 letters, digits, dots, dashes, underscores")
    return text


@dataclass(frozen=True)
class Lease:
    slot: str
    id: str


class Slots:
    """The slots of one directory."""

    def __init__(
        self,
        directory: Path | None = None,
        *,
        clock: Callable[[], float] = time.time,
        monotonic: Callable[[], float] | None = None,
    ) -> None:
        self.dir = directory or slots_dir()
        self.clock = clock
        # A made-up wall clock and the machine's own monotonic one do not belong together.
        self.monotonic = time.monotonic if monotonic is None and clock is time.time else monotonic

    # -- files -----------------------------------------------------------------------
    def _ready(self) -> None:
        """The directory, ours alone (another user could prepare one in /tmp)."""
        self.dir.mkdir(mode=0o700, parents=True, exist_ok=True)
        if self.dir == default_dir():
            ours = [self.dir, self.dir.parent]
        else:  # named by the user, who may use a link
            ours = [self.dir.resolve()]
        for d in ours:
            if not _own_dir(d):
                raise PermissionError(f"{d} is not a directory of this user")

    @contextmanager
    def _locked(self, name: str) -> Iterator[None]:
        check_name(name)
        self._ready()
        fd = os.open(self.dir / f"{name}.lock", os.O_RDWR | os.O_CREAT, 0o600)
        try:
            deadline = time.monotonic() + LOCK_TIMEOUT_S
            while True:  # held for a moment only, unless its process was stopped
                try:
                    fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    if time.monotonic() >= deadline:
                        raise
                    time.sleep(0.02)
            yield
        finally:
            os.close(fd)

    def _read(self, name: str) -> dict[str, Any] | None:
        """The live lease, or ``None``. A file that cannot be understood counts
        as a lease until it is old.

        The age is taken from the monotonic clock, which every process of the
        machine shares and nobody can set: a wall clock that jumps ends no lease.
        The wall clock counts for a lease without that time (an older version),
        or with one that is still to come (the machine was started again)."""
        path = self.dir / f"{name}.json"
        now = self.clock()
        try:
            raw = path.read_text(encoding="utf-8")
            at = path.stat().st_mtime
        except FileNotFoundError:
            return None
        try:
            d = json.loads(raw)
            beat, ttl = float(d["beat_at"]), float(d["ttl_s"])
            d["id"], d["owner"], d["taken_at"] = str(d["id"]), str(d["owner"]), float(d["taken_at"])
        except (ValueError, KeyError, TypeError):
            d = {"id": "", "owner": "unknown (unreadable file)", "purpose": "", "taken_at": at}
            beat, ttl = at, TTL_S
            d |= {"beat_at": beat, "ttl_s": ttl}
        age = now - beat
        mono = d.get("beat_mono")
        if self.monotonic is not None and isinstance(mono, (int, float)):
            since = self.monotonic() - mono
            age = since if since >= 0 else age
        d["left_s"] = ttl - age
        # A renewal far in the future: the clock was set back since.
        return d if -ttl < age < ttl else None

    def _beat(self) -> dict[str, float]:
        mono = {} if self.monotonic is None else {"beat_mono": self.monotonic()}
        return {"beat_at": self.clock(), **mono}

    def _write(self, name: str, d: Mapping[str, Any]) -> None:
        tmp = self.dir / f"{name}.tmp"  # only ever written under the lock
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(json.dumps(d))
        os.replace(tmp, self.dir / f"{name}.json")

    # -- leases ----------------------------------------------------------------------
    def take(
        self, name: str, owner: str, *, purpose: str = "", ttl_s: float = TTL_S
    ) -> Lease | None:
        """The slot, or ``None`` when another job has it or a person needs it.
        :class:`OSError` when the directory cannot be used."""
        _label("owner", owner)
        if purpose:
            _label("purpose", purpose)
        if not 1 <= ttl_s <= MAX_TTL_S:
            raise ValueError(f"a time to live is 1 to {MAX_TTL_S:g} seconds")
        with self._locked(name):
            if self.wanted(name) or self._read(name) is not None:
                return None
            lease = Lease(name, secrets.token_hex(8))
            self._write(
                name,
                {
                    "id": lease.id,
                    "owner": owner,
                    "purpose": purpose,
                    "taken_at": self.clock(),
                    **self._beat(),
                    "ttl_s": ttl_s,
                },
            )
            return lease

    def renew(self, lease: Lease) -> str:
        """``ok``, ``yield`` (still yours, but a person needs the GPU) or
        ``lost``. A lease that ran out is still good when nobody took the slot."""
        with self._locked(lease.slot):
            try:
                d = json.loads((self.dir / f"{lease.slot}.json").read_text(encoding="utf-8"))
                mine = d["id"] == lease.id
            except (FileNotFoundError, ValueError, KeyError, TypeError):
                mine = False
            if not mine:
                return "lost"
            self._write(lease.slot, {**d, **self._beat()})
        return "yield" if self.wanted(lease.slot) else "ok"

    def release(self, lease: Lease) -> bool:
        """Give it back; ``False`` when it was not this lease's any more."""
        with self._locked(lease.slot):
            path = self.dir / f"{lease.slot}.json"
            try:
                if json.loads(path.read_text(encoding="utf-8"))["id"] != lease.id:
                    return False
            except (FileNotFoundError, ValueError, KeyError, TypeError):
                return False
            path.unlink()
            return True

    def holds(self, lease: Lease) -> bool:
        d = self._read(lease.slot)
        return d is not None and d["id"] == lease.id

    # -- a person needs the GPU --------------------------------------------------------
    def want(self, name: str) -> None:
        """Note that a person needs the GPU now. Takes no lock."""
        path = self.dir / f"{check_name(name)}.wanted"
        self._ready()
        now = self.clock()
        since = self.wanted_since(name) or now
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(f"{since:.3f}")
        os.utime(path, (now, now))

    def wanted(self, name: str) -> bool:
        try:
            at = (self.dir / f"{name}.wanted").stat().st_mtime
        except OSError:
            return False
        return abs(self.clock() - at) < WANTED_S

    def wanted_since(self, name: str) -> float | None:
        """When the requests began that keep the slot wanted now (Unix time)."""
        if not self.wanted(name):
            return None
        path = self.dir / f"{name}.wanted"
        try:
            return float(path.read_text(encoding="utf-8"))
        except ValueError:  # being written
            return self.clock()
        except OSError:
            return None

    # -- looking -----------------------------------------------------------------------
    def names(self) -> list[str]:
        """The slots that were ever used here."""
        found = {p.stem for ext in ("lock", "wanted") for p in self.dir.glob(f"*.{ext}")}
        return sorted(n for n in found if _NAME.fullmatch(n))

    def status(self, name: str) -> dict[str, Any]:
        d = self._read(check_name(name))
        since = self.wanted_since(name)
        out: dict[str, Any] = {
            "slot": name,
            "held": d is not None,
            "wanted": since is not None,
            "yield_asked": d is not None and since is not None,
            "yield_asked_since": None if d is None or since is None else round(since),
        }
        if d is not None:
            now = self.clock()
            out |= {
                "owner": d["owner"],
                "purpose": str(d.get("purpose") or ""),
                "lease": d["id"],
                "held_s": round(max(0.0, now - d["taken_at"])),
                "expires_in_s": round(d["left_s"]),
            }
        return out

    def words(self, name: str) -> str:
        """The state of a slot in a few words."""
        s = self.status(name)
        if not s["held"]:
            return "free, but a person is using the GPU" if s["wanted"] else "free"
        purpose = f" ({s['purpose']})" if s["purpose"] else ""
        text = f"held by {s['owner']}{purpose} for {_span(s['held_s'])}"
        return text + (", a person is waiting for the GPU" if s["wanted"] else "")


def _span(seconds: float) -> str:
    if seconds < 120:
        return f"{seconds:.0f} s"
    return f"{seconds / 60:.0f} min" if seconds < 7200 else f"{seconds / 3600:.1f} h"


def configured(mesh: Any) -> list[str]:
    """The slots that ``mesh.yaml`` resources name."""
    found = {
        slot_of(r.attrs) for category in ("llm", "embed") for r in mesh.resources(category)
    } - {""}
    return sorted(found)


def slot_of(attrs: Mapping[str, Any]) -> str:
    """A mesh resource's ``slot``; ``""`` without a usable one."""
    name = str(attrs.get("slot") or "")
    if name and not _NAME.fullmatch(name):
        log.warning("mesh: slot name %r is not usable, ignored", name)
        return ""
    return name


# -- holding a slot for the length of a job ---------------------------------------------------


class Held:
    """A slot held by a job in this process, shared by its threads and renewed in
    the background. :meth:`round` marks a stretch of GPU work: between two of
    them the slot is given back when a person needs the GPU, and waited for
    again, never longer than ``wait_s``.

    A job started by ``llm-gate slot run`` on the same slot works under that
    lease: it neither takes nor gives back anything."""

    def __init__(
        self,
        name: str,
        owner: str,
        *,
        purpose: str = "",
        wait_s: float = 0.0,
        slots: Slots | None = None,
        ttl_s: float = TTL_S,
        beat_s: float = BEAT_S,
        stop: Callable[[], bool] = lambda: False,
        sleep: Callable[[float], None] = time.sleep,
        monotonic: Callable[[], float] = time.monotonic,
    ) -> None:
        self.name, self.owner, self.purpose = check_name(name), owner, purpose
        self.wait_s, self.ttl_s, self.beat_s = wait_s, ttl_s, beat_s
        self.slots = slots or Slots()
        self.lease: Lease | None = None
        self.adopted = False
        self.asked = ""  # yield | lost: what the last renewal said
        self._stop, self._sleep, self._mono = stop, sleep, monotonic
        self._gave_up = ""
        self._watchers: list[Callable[[str], None]] = []
        self._active = 0
        self._cond = threading.Condition()
        self._done = threading.Event()
        self._beat: threading.Thread | None = None

    def acquire(self) -> Self:
        """Wait for the slot; :class:`SlotBusy` when it is not free in time."""
        slot, _sep, lease_id = os.environ.get(LEASE_ENV, "").partition(":")
        if slot == self.name and self.slots.holds(outer := Lease(slot, lease_id)):
            self.lease, self.adopted = outer, True
            return self
        self._take(self.wait_s)
        self._beat = threading.Thread(target=self._renew, name=f"slot-{self.name}", daemon=True)
        self._beat.start()
        return self

    def _take(self, wait_s: float) -> None:
        deadline = self._mono() + wait_s
        while True:
            try:
                lease = self.slots.take(
                    self.name, self.owner, purpose=self.purpose, ttl_s=self.ttl_s
                )
                if lease is not None:
                    self.lease, self.asked = lease, ""
                    return
                words = self.slots.words(self.name)
            except OSError as exc:
                raise SlotBusy(
                    f"slot {self.name!r} cannot be used ({self.slots.dir}: {exc})"
                ) from exc
            left = deadline - self._mono()
            if left <= 0 or self._stop():
                waited = f"; waited {_span(wait_s)}" if wait_s > 0 else ""
                raise SlotBusy(f"slot {self.name!r} is {words}{waited}")
            self._sleep(min(POLL_S, left))

    def _renew(self) -> None:
        while not self._done.wait(self.beat_s):
            lease = self.lease
            if lease is None:
                continue
            try:
                state = self.slots.renew(lease)
            except OSError as exc:  # the lease lasts for some more renewals
                log.warning("slot %s: not renewed (%s)", self.name, exc)
                continue
            with self._cond:
                if lease is not self.lease:
                    continue
                self.asked = "" if state == "ok" else state
                told = list(self._watchers) if state == "lost" else []
            for stop in told:
                stop(self._lost())

    def _lost(self) -> str:
        return f"slot {self.name!r} was lost: its lease ran out and another job may have the GPU"

    @contextmanager
    def on_lost(self, stop: Callable[[str], None]) -> Iterator[None]:
        """Within the block ``stop(why)`` is called, from another thread, when a
        renewal finds that the lease is lost: work under it should end now. (An
        adopted lease is renewed, and watched, by ``slot run``.)"""
        with self._cond:
            self._watchers.append(stop)
            late = self.asked == "lost"
        try:
            if late:
                stop(self._lost())
            yield
        finally:
            with self._cond:
                self._watchers.remove(stop)

    def give_up(self, why: str) -> None:
        """The job is being stopped: wait for the slot no longer."""
        self._gave_up, self._stop = why, lambda: True

    @contextmanager
    def round(self, max_wait: float = MAX_TTL_S) -> Iterator[None]:
        """GPU work of one thread. :class:`SlotBusy` when the slot had to be given
        up and was not free again within ``wait_s`` (and ``max_wait``); every later
        round then fails at once."""
        with self._cond:
            if self.adopted:
                if self.lease is None or not self.slots.holds(self.lease):
                    raise SlotBusy(f"slot {self.name!r}: the lease this job ran under is gone")
            elif self.asked or self._gave_up:
                started = self._mono()
                self._cond.wait_for(lambda: not self._active, timeout=max(0.0, max_wait))
                if self.asked and not self._gave_up:
                    if self._active:
                        raise SlotBusy(f"slot {self.name!r}: no time left to wait for it")
                    self.drop()
                    left = max(0.0, max_wait - (self._mono() - started))
                    try:
                        self._take(min(self.wait_s, left))
                    except SlotBusy as exc:
                        self._gave_up = str(exc)
                if self._gave_up:
                    raise SlotBusy(self._gave_up)
            self._active += 1
        try:
            yield
        finally:
            with self._cond:
                self._active -= 1
                self._cond.notify_all()

    def drop(self) -> None:
        lease, self.lease = self.lease, None
        if lease is None or self.adopted:
            return
        try:
            self.slots.release(lease)
        except OSError as exc:
            log.warning("slot %s: not given back (%s); it expires", self.name, exc)

    def close(self) -> None:
        self._done.set()
        self.drop()
        if self._beat is not None:
            self._beat.join(timeout=LOCK_TIMEOUT_S + 1)

    def __enter__(self) -> Self:
        return self.acquire()

    def __exit__(self, *_exc: object) -> None:
        self.close()


# -- command line -------------------------------------------------------------------------------


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="llm-gate slot", description="One big job at a time on a GPU (docs/SLOTS.md)."
    )
    cmd = p.add_subparsers(dest="cmd", required=True)

    def add(name: str, text: str) -> argparse.ArgumentParser:
        return cmd.add_parser(name, help=text, description=text)

    run = add("run", "Hold a slot while a command runs: slot run NAME --owner O -- CMD …")
    take = add("take", "Take a slot and print the lease; renew it before its time is over.")
    for c, wait in ((run, 0.0), (take, 0.0)):
        c.add_argument("name")
        c.add_argument("--owner", required=True, help="who holds it, one word")
        c.add_argument("--purpose", default="", help="what for, one word")
        c.add_argument("--wait", type=float, default=wait, metavar="S", help="seconds to wait")
    take.add_argument("--ttl", type=float, default=TTL_S, metavar="S", help="time to live")
    for name, text in (
        ("renew", "Renew a lease (exit 3: please give it back soon, 4: lost)."),
        ("release", "Give a slot back."),
    ):
        c = add(name, text)
        c.add_argument("name")
        c.add_argument("lease")
    status = add("status", "Who holds what.")
    status.add_argument("name", nargs="?", default="")
    status.add_argument("--json", action="store_true")
    wait_for = add("wait", "Wait until a slot is free (without taking it).")
    wait_for.add_argument("name")
    wait_for.add_argument("--timeout", type=float, required=True, metavar="S")
    return p


def main(argv: list[str]) -> int:
    argv, command = _split(argv)
    a = _parser().parse_args(argv)
    slots = Slots()
    try:
        for option in ("wait", "timeout", "ttl"):
            if hasattr(a, option):
                amount(getattr(a, option), f"--{option}")
        if a.cmd == "status":
            return _status(slots, a.name, a.json)
        check_name(a.name)
        if a.cmd == "run":
            if not command:
                raise ValueError("a command is needed after --")
            return _run(slots, a, command)
        if a.cmd == "take":
            held = Held(a.name, a.owner, purpose=a.purpose, wait_s=a.wait, slots=slots, ttl_s=a.ttl)
            held._take(a.wait)
            print(held.lease.id if held.lease else "")
            return EXIT_OK
        if a.cmd == "wait":
            deadline = time.monotonic() + a.timeout
            while slots.wanted(a.name) or slots._read(a.name) is not None:
                if (left := deadline - time.monotonic()) <= 0:
                    raise SlotBusy(f"slot {a.name!r} is {slots.words(a.name)}")
                time.sleep(min(POLL_S, left))
            return EXIT_OK
        lease = Lease(a.name, a.lease)
        if a.cmd == "release":
            return EXIT_OK if slots.release(lease) else EXIT_LOST
        return {"ok": EXIT_OK, "yield": EXIT_YIELD}.get(slots.renew(lease), EXIT_LOST)
    except ValueError as exc:
        return _fail(str(exc), EXIT_USAGE)
    except SlotBusy as exc:
        return _fail(str(exc), EXIT_BUSY)
    except OSError as exc:
        return _fail(f"{slots.dir} cannot be used ({exc})", EXIT_BUSY)


def _split(argv: list[str]) -> tuple[list[str], list[str]]:
    if argv[:1] == ["run"] and "--" in argv:
        at = argv.index("--")
        return argv[:at], argv[at + 1 :]
    return argv, []


def _fail(message: str, code: int) -> int:
    print(f"llm-gate slot: {message}", file=sys.stderr)
    return code


def _status(slots: Slots, name: str, as_json: bool) -> int:
    from llm_gate.mesh import Mesh

    names = [check_name(name)] if name else sorted({*slots.names(), *configured(Mesh.load())})
    code, elsewhere = EXIT_OK, _elsewhere(slots)
    if elsewhere:
        code = EXIT_SPLIT
        print(
            f"llm-gate slot: WARNING: {DIR_ENV} is set, but jobs also hold slots in "
            f"{default_dir()} ({', '.join(elsewhere)}). The two directories do not exclude "
            "each other: set the variable for every job, or for none.",
            file=sys.stderr,
        )
    if as_json:
        rows = [slots.status(n) for n in names]
        other = {"directory": str(default_dir()), "held": elsewhere} if elsewhere else None
        report = {"directory": str(slots.dir), "slots": rows, "second_directory": other}
        print(json.dumps(report, indent=1))
        return code
    print(f"slots in {slots.dir} (all jobs must use this directory)")
    for n in names:
        print(f"{n:16} {slots.words(n)}")
    if not names:
        print("none used or configured yet")
    return code


def _elsewhere(slots: Slots) -> list[str]:
    """Slots held in the default directory while the variable names another."""
    home = default_dir()
    if not os.environ.get(DIR_ENV) or home.resolve() == slots.dir.resolve():
        return []
    other = Slots(home)
    return [n for n in other.names() if other.status(n)["held"]]


def _run(slots: Slots, a: argparse.Namespace, command: list[str]) -> int:
    """``slot run``: the command's own exit code, 128 + N when a signal ended it."""
    got: list[int] = []
    child: list[subprocess.Popen[bytes]] = []
    flag: Path | None = None  # there while the command is asked to end

    def forward(sig: int, _frame: Any) -> None:
        got.append(sig)
        if child and not (sig == signal.SIGINT and _in_foreground()):
            child[0].send_signal(sig)  # a no-op once the child has ended

    old = {s: signal.signal(s, forward) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    held = Held(
        a.name,
        a.owner,
        purpose=a.purpose,
        wait_s=a.wait,
        slots=slots,
        stop=lambda: bool(got),
    )
    try:
        with held:
            if got:
                return 128 + got[0]
            lease = held.lease
            lease_id = lease.id if lease else ""
            flag = slots.dir.resolve() / f"{a.name}.{lease_id}.yield"
            env = {
                **os.environ,
                LEASE_ENV: f"{a.name}:{lease_id}",
                YIELD_ENV: str(flag),
            }
            try:
                proc = subprocess.Popen(command, env=env)
            except FileNotFoundError:
                return _fail(f"{command[0]}: not found", 127)
            except OSError as exc:
                return _fail(f"{command[0]}: {exc}", 126)
            child.append(proc)
            if got:  # it came while the child was being started
                proc.send_signal(got[0])
            told = ""
            while True:
                try:
                    code = proc.wait(timeout=1.0)
                    return code if code >= 0 else 128 - code
                except subprocess.TimeoutExpired:
                    asked = "lost" if held.asked == "lost" else ""
                    asked = asked or ("yield" if slots.wanted(a.name) else "")
                    _flag(flag, bool(asked))
                    if asked and asked != told:
                        print(f"llm-gate slot: {_ASKED[asked]} ({a.name})", file=sys.stderr)
                    told = asked
    except SlotBusy as exc:
        return 128 + got[0] if got else _fail(str(exc), EXIT_RUN_BUSY)
    finally:
        if flag is not None:
            _flag(flag, False)
        for s, h in old.items():
            signal.signal(s, h)


def _flag(path: Path, there: bool) -> None:
    try:
        if there:
            path.touch(mode=0o600)
        else:
            path.unlink(missing_ok=True)
    except OSError as exc:
        log.warning("slot: %s: %s", path, exc)


_ASKED = {
    "yield": "a person needs the GPU",
    "lost": "the lease was lost, another job may be using the GPU",
}


def _in_foreground() -> bool:
    """Ctrl-C in a terminal reaches the child by itself."""
    try:
        return os.tcgetpgrp(0) == os.getpgrp()
    except OSError:
        return False


__all__ = [
    "LEASE_ENV",
    "PRIORITY_HEADER",
    "Held",
    "Lease",
    "SlotBusy",
    "Slots",
    "check_name",
    "configured",
    "main",
    "slot_of",
]

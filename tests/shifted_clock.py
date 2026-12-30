# SPDX-License-Identifier: AGPL-3.0-or-later
"""The suite on another day: ``LLM_GATE_TEST_CLOCK=+40`` (days from now) or
``2028-02-29T12:00`` (local time) moves the clock of the test process, and the times of files
with it. ``time.monotonic`` and the programs that a test starts keep the real time."""

import datetime as dt
import os
import time
from typing import Any


def shift(to: str) -> None:
    real, real_ns, local, words = time.time, time.time_ns, time.localtime, time.strftime
    set_times, moment = os.utime, dt.datetime
    by = float(to) * 86400 if to[0] in "+-" else moment.fromisoformat(to).timestamp() - real()
    s = int(by)

    def now() -> float:
        return real() + s

    class Kind(type):  # a date that C code made is one of these as well
        def __instancecheck__(cls, it: object) -> bool:
            return isinstance(it, cls.__mro__[1])

    class Date(dt.date, metaclass=Kind):
        today = classmethod(lambda cls: cls.fromtimestamp(now()))

    class DateTime(moment, metaclass=Kind):
        now = classmethod(lambda cls, tz=None: cls.fromtimestamp(now(), tz))
        today = classmethod(lambda cls: cls.fromtimestamp(now()))

        def date(self) -> Any:  # yaml writes by the exact class
            return Date(self.year, self.month, self.day)

    def dated(stat: Any) -> Any:
        def moved(*a: Any, **kw: Any) -> os.stat_result:
            st = stat(*a, **kw)
            more = {k: getattr(st, k) for k in ("st_blksize", "st_blocks", "st_rdev")}
            for k in ("st_atime", "st_mtime", "st_ctime"):
                more[f"{k}_ns"] = getattr(st, f"{k}_ns") + s * 10**9
                more[k] = more[f"{k}_ns"] / 1e9
            return os.stat_result([*st[:7], *(t + s for t in st[7:10])], more)

        return moved

    def utime(path: Any, times: Any = None, *, ns: Any = None, **kw: Any) -> None:
        if times or ns:
            kw["ns"] = tuple(n - s * 10**9 for n in ns or (int(t * 10**9) for t in times))
        set_times(path, **kw)

    dt.date, dt.datetime = Date, DateTime  # type: ignore[misc]
    time.time, time.time_ns = now, lambda: real_ns() + s * 10**9
    time.localtime = lambda at=None: local(now() if at is None else at)
    time.strftime = lambda form, at=None: words(form, local(now()) if at is None else at)
    for name, it in {k: dated(getattr(os, k)) for k in ("stat", "lstat", "fstat")}.items():
        setattr(os, name, it)
    os.utime = utime
    for can in (os.supports_fd, os.supports_dir_fd, os.supports_follow_symlinks):
        can |= {os.stat, os.utime}

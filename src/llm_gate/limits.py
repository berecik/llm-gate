# SPDX-License-Identifier: AGPL-3.0-or-later
"""Reading a cap or a limit, from a configuration file or the command line.

``nan`` and ``inf`` are numbers to Python and to YAML, and every comparison
with ``nan`` is false: a cap of ``nan`` would be no cap at all. So whatever
bounds money, calls or time goes through :func:`amount` or :func:`count`, which
take a finite number of 0 or more and say what is wrong with anything else.
"""

from __future__ import annotations

import math
from typing import Any


def amount(value: Any, name: str) -> float:
    """``value`` as a number of dollars or seconds; :class:`ValueError`, naming
    the setting ``name``, when it is not a finite number of 0 or more."""
    try:
        number = math.nan if isinstance(value, bool) else float(value)
    except (TypeError, ValueError, OverflowError):
        number = math.nan
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{name}: {value!r} is not a finite number of 0 or more")
    return number


def count(value: Any, name: str) -> int:
    """:func:`amount` for a number of things: a whole one."""
    number = amount(value, name)
    if number != int(number):  # 0.5 would become 0, which means "no cap" in places
        raise ValueError(f"{name}: {value!r} is not a whole number")
    return int(number)


__all__ = ["amount", "count"]

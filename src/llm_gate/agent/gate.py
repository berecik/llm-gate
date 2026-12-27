# SPDX-License-Identifier: AGPL-3.0-or-later
"""A gate that is away for a moment (a restart), and waiting for it.

**Away** means that nobody is behind the address right now:

* the connection cannot be made: refused, no route to the host or its network,
  or no answer to the connection attempt itself (``unsent``: the gate never saw
  the request);
* the connection is reset, aborted or closed before any byte of the answer
  (``cut``: the gate may have begun to work on it);
* a 502 or 503 of a proxy in front of the gate: no ``X-LLM-Gate-*`` header and
  no JSON ``error``, which every error of the gate itself has (``cut``);
* what comes back is not HTTP, or a short answer (a model list, an error) ends
  before its end (``cut``).

Everything else is an answer, or a model that takes its time: a timeout after
the connection was made, a 504, any error the gate words itself, a stream that
broke off after it had begun, a host name that does not resolve.

:func:`wait_for` asks again with growing pauses until the bound
(``agent.yaml gate_wait_s``) and says so once on standard error when it starts
and once when the gate is back.
"""

from __future__ import annotations

import errno
import http.client
import json
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field

from llm_gate.limits import context_size
from llm_gate.mesh import HOP_HEADER
from llm_gate.net import refuse_redirects

#: How often one request is sent again because the gate went away under it. A
#: request that ends the connection every time is not a gate that is away.
RESENDS = 3
PROBE_TIMEOUT_S = 3.0
_PAUSE_S = 0.25
_MAX_PAUSE_S = 5.0
_NO_ROUTE = frozenset({errno.EHOSTUNREACH, errno.ENETUNREACH, errno.EHOSTDOWN, errno.ENETDOWN})


class GateError(Exception):
    """``away``: ``unsent`` or ``cut`` when the gate was not there (see the
    module), else ``""``."""

    def __init__(
        self, message: str, *, status: int = 0, failover: bool = False, away: str = ""
    ) -> None:
        super().__init__(message)
        self.status = status
        self.failover = failover
        self.away = away


class GateAway(GateError):
    """The gate did not come back within ``gate_wait_s``. This says nothing
    about any model."""


def away_kind(exc: BaseException) -> str:
    """``unsent``, ``cut`` or ``""`` for a failure before the first byte. A
    timeout is ``""``: only the caller knows what it was waiting for."""
    if isinstance(exc, urllib.error.URLError) and isinstance(exc.reason, BaseException):
        exc = exc.reason
    if isinstance(exc, ConnectionRefusedError):
        return "unsent"
    if isinstance(exc, OSError) and exc.errno in _NO_ROUTE:
        return "unsent"
    if isinstance(exc, http.client.InvalidURL):
        return ""  # nothing was asked
    # HTTPException: not HTTP, or cut in the middle (IncompleteRead)
    return "cut" if isinstance(exc, (ConnectionError, http.client.HTTPException)) else ""


def proxy_away(status: int, headers: Mapping[str, str], body: bytes) -> bool:
    """Is this answer a proxy's word that nobody is behind it?"""
    if status not in (502, 503) or any(k.lower().startswith("x-llm-gate-") for k in headers):
        return False
    try:
        data = json.loads(body)
    except ValueError:
        return True
    return not (isinstance(data, dict) and "error" in data)


def tell(line: str) -> None:
    print(f"llm-gate: {line}", file=sys.stderr, flush=True)


def wait_for[T](
    look: Callable[[], T | None],
    wait_s: float,
    *,
    why: str,
    pause: float = _PAUSE_S,
    check: Callable[[], None] = lambda: None,
) -> T:
    """What ``look`` finds once it finds something; :class:`GateAway` after
    ``wait_s``. ``check`` may end the waiting early by raising."""
    check()
    began = time.monotonic()
    tell(f"gate not answering, waiting up to {round(wait_s, 1):g} s")
    while True:
        check()
        left = began + wait_s - time.monotonic()
        if left <= 0:
            raise GateAway(
                f"the gate was unreachable for {round(wait_s, 1):g} s ({why})", away="unsent"
            )
        time.sleep(min(pause, left))
        pause = min(pause * 2, _MAX_PAUSE_S)
        if (found := look()) is not None:
            tell(f"the gate is back after {time.monotonic() - began:.1f} s")
            return found


def pause_before(resend: int) -> float:
    """The first pause of a wait. A gate that is going down can still accept a
    connection for a moment, so each further one starts later."""
    return _PAUSE_S * 2.0**resend


# -- asking an address -------------------------------------------------------------------------


@dataclass(frozen=True)
class Probe:
    url: str
    status: int = 0
    names: list[str] | None = None  # the models it lists; None = no list
    away: bool = False
    why: str = ""
    private: frozenset[str] = frozenset()  # of ``names``: tuned on private material
    windows: dict[str, int] = field(default_factory=dict)  # name → context size, where it is told


def probe(
    url: str, token: str, timeout: float, *, proxies: bool = False, hop: bool = False
) -> Probe:
    """``GET /v1/models``. ``proxies``: through the environment's HTTP proxy,
    for a caller whose requests go that way too (the agent's do not). ``hop``: as one
    gateway asks another. A redirect
    is an answer that is not followed: the token is for this address only."""
    req = urllib.request.Request(url.rstrip("/") + "/v1/models", method="GET")
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    if hop:
        req.add_header(HOP_HEADER, "1")
    opener = urllib.request.build_opener(*([] if proxies else [urllib.request.ProxyHandler({})]))
    try:
        with opener.open(refuse_redirects(req), timeout=timeout) as resp:  # http(s) only
            status, body = resp.status, resp.read()
    except urllib.error.HTTPError as exc:
        with exc:
            try:
                gone = proxy_away(exc.code, dict(exc.headers.items()), exc.read())
            except (OSError, http.client.HTTPException) as cut:
                gone = bool(away_kind(cut)) or proxy_away(exc.code, dict(exc.headers.items()), b"")
        return Probe(url, exc.code, away=gone, why=f"HTTP {exc.code}")
    except (OSError, ValueError, http.client.HTTPException) as exc:
        # Wrapped = the connection was not made; bare = the gate is slow.
        no_connection = isinstance(getattr(exc, "reason", None), TimeoutError)
        why = str(exc) or type(exc).__name__
        return Probe(url, away=no_connection or bool(away_kind(exc)), why=why)
    try:
        data = json.loads(body)
    except ValueError:
        data = None
    rows = data.get("data") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        return Probe(url, status)
    listed = [r for r in rows if isinstance(r, dict) and r.get("id")]
    private = frozenset(str(r["id"]) for r in listed if r.get("private_weights"))
    windows = {str(r["id"]): n for r in listed if (n := context_size(r.get("context_length")))}
    return Probe(url, status, [str(r["id"]) for r in listed], private=private, windows=windows)


def _plain(model: str) -> str:
    return model.removesuffix(":latest").removesuffix("+rag")


@dataclass(frozen=True)
class Found:
    """One round over the addresses. ``best``: the first that answers and
    serves one of the models asked for; ``other``: the first that answers."""

    best: Probe | None = None
    other: Probe | None = None
    probes: list[Probe] = field(default_factory=list)

    @property
    def wait(self) -> bool:
        """Is it worth waiting? Not when every address is there, and not when
        one refuses (a wrong token) and none answers: waiting mends neither."""
        if self.best is not None:
            return False
        away = [p.away for p in self.probes]
        return any(away) if self.other is not None else bool(away) and all(away)

    @property
    def why(self) -> str:
        return "; ".join(f"{p.url}: {p.why}" for p in self.probes if p.away)


def find(urls: Sequence[str], token: str, timeout: float, models: Collection[str] = ()) -> Found:
    wanted = {_plain(m) for m in models}
    probes: list[Probe] = []
    other: Probe | None = None
    for url in urls:
        p = probe(url, token, timeout)
        probes.append(p)
        if p.status != 200:
            continue
        if not wanted or p.names is None or wanted.intersection(p.names):
            return Found(p, other or p, probes)
        other = other or p
    return Found(None, other, probes)


def find_waiting(
    urls: Sequence[str],
    token: str,
    timeout: float,
    models: Collection[str] = (),
    *,
    wait_s: float,
    check: Callable[[], None] = lambda: None,
) -> Found:
    """:func:`find`, waiting while a restart may be the reason that there is no
    ``best``. An address that answers without the models is the result when the
    others stay away; :class:`GateAway` when all of them do."""
    last = find(urls, token, timeout, models)
    if not last.wait or wait_s <= 0:
        return last

    def look() -> Found | None:
        nonlocal last
        last = find(urls, token, timeout, models)
        return None if last.wait else last

    try:
        return wait_for(look, wait_s, why=last.why, check=check)
    except GateAway:
        if last.other is not None:
            return last
        raise


__all__ = [
    "PROBE_TIMEOUT_S",
    "RESENDS",
    "Found",
    "GateAway",
    "GateError",
    "Probe",
    "away_kind",
    "find",
    "find_waiting",
    "pause_before",
    "probe",
    "proxy_away",
    "tell",
    "wait_for",
]

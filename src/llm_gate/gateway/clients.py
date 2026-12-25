# SPDX-License-Identifier: AGPL-3.0-or-later
"""Named clients of the gateway: a token each, with limits (docs/CLIENTS.md).

Beside the owner's two tokens the gateway takes those of ``clients.yaml``. Only the
SHA-256 of a token is stored there. What a client may do is written beside it: the
doors, the models, the addresses it may come from, how much per day and until when.
Whatever is written, a client never gets a private passage, a tool that works on the
gateway's machine, or a paid model.

* :class:`Client` is one entry, :func:`load_clients` reads and checks all of them.
* :class:`Clients` is what the gateway asks. It reads the files again when one of them
  changed, so a revoked token stops at its next request. While they cannot be used,
  **no** client token is accepted.
* :class:`ClientUsage` counts, per client and day, in
  ``<state>/gateway/clients/<day>.json``; :class:`Charge` is one request in it.
"""

from __future__ import annotations

import fcntl
import fnmatch
import hashlib
import hmac
import json
import logging
import math
import os
import re
import threading
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from datetime import time as clock_time
from pathlib import Path
from typing import Any

import yaml

from llm_gate import config
from llm_gate.gateway.logtext import quoted
from llm_gate.limits import count
from llm_gate.mesh import HOP_HEADER
from llm_gate.net import NetSet
from llm_gate.paths import state_root

log = logging.getLogger("llm_gate.gateway")

NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,31}")
#: ``peer`` = another gateway. Its requests must carry :data:`~llm_gate.mesh.HOP_HEADER`, and
#: no other token's may; they are never sent on to a third gateway.
KINDS = ("client", "peer")
#: door → what it opens. ``GET /v1/models`` is open to every client.
DOORS: dict[str, str] = {
    "chat": "POST /v1/chat/completions",
    "messages": "POST /v1/messages, /v1/messages/count_tokens",
    "rag": "POST /v1/rag/search, and passages of the knowledge base in answers",
    "notify": "POST /v1/notify",
    "ask": "POST /v1/ask, GET /v1/ask/ID",
    "mcp": "POST /mcp, with the tools of the doors rag, notify and ask",
}
DEFAULT_DOORS = ("chat", "messages")
# Every other MCP tool (they run commands or read files here) is never a client's.
TOOL_DOORS = {
    "search_knowledge": "rag",
    "knowledge_status": "rag",
    "notify_owner": "notify",
    "ask_owner": "ask",
    "owner_answer": "ask",
}
ROUTE_DOORS = {
    "/v1/chat/completions": "chat",
    "/v1/messages": "messages",
    "/v1/messages/count_tokens": "messages",
    "/v1/rag/search": "rag",
    "/v1/notify": "notify",
    "/v1/ask": "ask",
    "/mcp": "mcp",
}
RAG_SUFFIX = "+rag"
OPEN_ROUTES = ("/v1/models",)  # no door needed; any other route is refused
KEEP_DAYS = 400
NOTICES_PER_HOUR = 4
NOTICES_MAX = 60
KEYS = frozenset(
    {
        "token_sha256",
        "kind",
        "models",
        "doors",
        "from",
        "daily_requests",
        "daily_tokens",
        "notices_per_hour",
        "expires",
        "disabled",
        "peers",
    }
)


class ClientsError(ValueError):
    """``clients.yaml`` cannot be used. The message goes to the log, so it never quotes a
    value of ``token_sha256`` or anything else that may be a token (:func:`.logtext.quoted`)."""


class UsageBroken(Exception):
    """The usage file of a day cannot be read."""


@dataclass(frozen=True)
class Client:
    """One entry of ``clients.yaml``."""

    name: str
    token_sha256: str = field(repr=False)
    kind: str = "client"
    models: tuple[str, ...] = ()
    doors: tuple[str, ...] = DEFAULT_DOORS
    allow: tuple[str, ...] = ()  # the key ``from``; empty = no limit of its own
    daily_requests: int = 0  # 0 = unlimited, as below
    daily_tokens: int = 0
    notices_per_hour: int = NOTICES_PER_HOUR  # notices and questions together; 0 = none
    expires: date | None = None  # the last day it works
    disabled: bool = False
    # may its requests go on to other gateways, with this node's tokens there: searches, and
    # model requests to one that is not marked ``private``? Nothing for a client of kind peer.
    peers: bool = False

    @property
    def is_peer(self) -> bool:
        return self.kind == "peer"

    def may_use(self, model: str) -> bool:
        """Is the served ``model`` one of this client's? ``NAME+rag`` goes with NAME,
        for a client with the ``rag`` door that is no peer: a gateway adds passages itself."""
        base = model.removesuffix(RAG_SUFFIX)
        if base != model and (self.is_peer or "rag" not in self.doors):
            return False
        return any(fnmatch.fnmatchcase(m, p) for m in (model, base) for p in self.models)

    def may_call(self, tool: str) -> bool:
        """An MCP tool, once the ``mcp`` door is open."""
        return TOOL_DOORS.get(tool) in self.doors

    def state(self, today: date) -> str:
        if self.disabled:
            return "disabled"
        return "expired" if self.expires is not None and today > self.expires else "ok"


@dataclass(frozen=True)
class Refusal:
    """Why a client's request is not served. ``reason`` is the word in the ledger."""

    status: int
    reason: str
    message: str
    retry_after: int = 0


#: for every token but that of a peer
NO_PEER = Refusal(
    400, "hop", f"{HOP_HEADER} is for gateways: only a token of kind peer may send it"
)


# -- the file ------------------------------------------------------------------------------


def _words(value: Any, where: str) -> tuple[str, ...]:
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise ClientsError(f"{where} must be a list of words")
    return tuple(value)


def _date(value: Any, where: str) -> date:
    if isinstance(value, date) and not isinstance(value, datetime):
        return value
    try:
        return date.fromisoformat(value)
    except (TypeError, ValueError):
        raise ClientsError(f"{where} must be a date, YYYY-MM-DD") from None


def _count(value: Any, where: str) -> int:
    try:
        return count(value, where)
    except ValueError:  # its text quotes the value
        raise ClientsError(f"{where} must be a whole number of 0 or more") from None


def _networks(value: Any, where: str) -> tuple[str, ...]:
    allow = _words(value, where)
    for one in allow:
        try:
            NetSet([one])
        except ValueError:
            raise ClientsError(f"{where}: {quoted(one)} is no address or network") from None
    return allow


def parse_client(name: Any, entry: Any) -> Client:
    if not isinstance(name, str) or not NAME.fullmatch(name):
        raise ClientsError(
            f"clients: {quoted(name)} is not a name (a-z, 0-9 and -, at most 32; quote one that "
            "YAML reads as something else)"
        )
    at = f"clients.{name}"
    if not isinstance(entry, Mapping):
        raise ClientsError(f"{at} must be a mapping")
    if unknown := sorted(str(k) for k in entry if k not in KEYS):
        raise ClientsError(
            f"{at}: unknown key {quoted(unknown[0])} (known: {', '.join(sorted(KEYS))})"
        )
    digest = entry.get("token_sha256")
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
        raise ClientsError(f"{at}.token_sha256 must be the 64 hex digits of the token's SHA-256")
    kind = entry.get("kind", "client")
    if kind not in KINDS:
        raise ClientsError(f"{at}.kind must be one of {', '.join(KINDS)}")
    doors = _words(entry.get("doors", list(DEFAULT_DOORS)), f"{at}.doors")
    if wrong := [d for d in doors if d not in DOORS]:
        raise ClientsError(
            f"{at}.doors: no door {quoted(wrong[0])} (there are: {', '.join(DOORS)})"
        )
    notices = _count(entry.get("notices_per_hour", NOTICES_PER_HOUR), f"{at}.notices_per_hour")
    if notices > NOTICES_MAX:
        raise ClientsError(f"{at}.notices_per_hour must be at most {NOTICES_MAX}")
    disabled = entry.get("disabled", False)
    if not isinstance(disabled, bool):  # a typo must not leave a token open
        raise ClientsError(f"{at}.disabled must be true or false")
    peers = entry.get("peers", False)
    if not isinstance(peers, bool):
        raise ClientsError(f"{at}.peers must be true or false")
    return Client(
        name=name,
        token_sha256=digest.lower(),
        kind=kind,
        models=_words(entry.get("models", []), f"{at}.models"),
        doors=tuple(d for d in DOORS if d in doors),
        allow=_networks(entry.get("from", []), f"{at}.from"),
        daily_requests=_count(entry.get("daily_requests", 0), f"{at}.daily_requests"),
        daily_tokens=_count(entry.get("daily_tokens", 0), f"{at}.daily_tokens"),
        notices_per_hour=notices,
        expires=_date(entry["expires"], f"{at}.expires") if "expires" in entry else None,
        disabled=disabled,
        peers=peers,
    )


def parse_clients(data: Mapping[str, Any]) -> tuple[Client, ...]:
    if unknown := sorted(str(k) for k in data if k not in ("version", "clients")):
        raise ClientsError(f"clients.yaml: unknown key {quoted(unknown[0])}")
    entries = data.get("clients") or {}
    if not isinstance(entries, Mapping):
        raise ClientsError("clients.yaml: clients must map a name to its settings")
    out = tuple(parse_client(n, e) for n, e in entries.items())
    owner: dict[str, str] = {}
    for c in out:
        if (other := owner.setdefault(c.token_sha256, c.name)) != c.name:
            raise ClientsError(f"clients.{c.name} has the same token as clients.{other}")
    return out


def load_clients(taken: Iterable[str] = ()) -> tuple[Client, ...]:
    """Every client of the merged ``clients.yaml``; :class:`ClientsError`, and nothing
    else, when it cannot be used. ``taken``: the hashes of the gateway's own tokens, which
    no client may have."""
    try:
        found = parse_clients(config.load("clients").data)
    except ClientsError:
        raise
    except yaml.YAMLError as exc:  # its text quotes the line, which may hold a token
        mark = getattr(exc, "problem_mark", None)
        line = f", line {mark.line + 1}" if mark is not None else ""
        raise ClientsError(f"clients.yaml{line}: not valid YAML") from None
    except OSError as exc:
        raise ClientsError(f"clients.yaml cannot be read ({type(exc).__name__})") from None
    except UnicodeDecodeError:
        raise ClientsError("clients.yaml is not UTF-8") from None
    except Exception as exc:  # noqa: BLE001 — a wrong date, nesting too deep, …
        # Its text may quote the file, so only its kind is told.
        raise ClientsError(f"clients.yaml cannot be used ({type(exc).__name__})") from None
    own = set(taken)
    for c in found:
        if c.token_sha256 in own:
            raise ClientsError(
                f"clients.{c.name} has the same token as the gateway itself: give it one of its own"
            )
    return found


def token_digest(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


# -- what was used ---------------------------------------------------------------------------


def usage_dir() -> Path:
    return state_root() / "gateway" / "clients"


def until_midnight(now: datetime) -> int:
    """Seconds to the next local midnight."""
    then = datetime.combine(now.date() + timedelta(days=1), clock_time())
    return max(1, math.ceil(then.timestamp() - now.timestamp()))


def number(row: Mapping[str, Any], key: str) -> int:
    v = row.get(key, 0)
    if not isinstance(v, int) or isinstance(v, bool) or v < 0:
        raise UsageBroken(f"{key} is not a count")
    return v


class ClientUsage:
    """The ledger: per client and day the requests, the tokens, the last use and the
    refusals. Every change reads and replaces the day's file under one lock, so
    threads and processes do not lose each other's counts and a crash leaves the old
    file whole."""

    def __init__(
        self, directory: Path | None = None, *, now: Callable[[], datetime] = datetime.now
    ) -> None:
        self.dir, self.now = directory or usage_dir(), now

    def day(self, day: date) -> dict[str, dict[str, Any]]:
        """The rows of one day, client → counts. Reading needs no lock."""
        try:
            rows = json.loads((self.dir / f"{day.isoformat()}.json").read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except ValueError as exc:
            raise UsageBroken(f"{day.isoformat()}.json is not JSON") from exc
        if not isinstance(rows, dict) or not all(isinstance(r, dict) for r in rows.values()):
            raise UsageBroken(f"{day.isoformat()}.json holds no counts")
        return rows

    @contextmanager
    def _row(self, day: date, name: str) -> Iterator[dict[str, Any]]:
        """The row of ``name``, to be changed; saved when the block ends well."""
        self.dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        with open(os.open(self.dir / ".lock", os.O_RDWR | os.O_CREAT, 0o600), "rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            path = self.dir / f"{day.isoformat()}.json"
            if not path.exists():
                self._prune(day)
            rows = self.day(day)
            row = rows.setdefault(name, {})
            yield row
            tmp = self.dir / f".{day.isoformat()}.tmp"
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with open(fd, "w", encoding="utf-8") as f:
                json.dump(rows, f)
            os.replace(tmp, path)

    def _prune(self, today: date) -> None:
        for p in self.dir.glob("*.json"):
            try:
                old = today - date.fromisoformat(p.stem) > timedelta(days=KEEP_DAYS)
            except ValueError:
                continue
            if old:
                p.unlink(missing_ok=True)

    def admit(self, c: Client, hold: int = 0) -> tuple[date, Refusal | None]:
        """Count one request of ``c``, unless a daily limit is reached. Checked and
        counted in one step, so requests at the same time cannot pass it together. A
        client with a limit is refused while its use cannot be written down. ``hold``:
        tokens that count as used until :meth:`spent` puts the real number in their place."""
        now = self.now()
        day = now.date()
        full = ""
        try:
            with self._row(day, c.name) as row:
                requests = number(row, "requests")
                tokens = sum(
                    number(row, k) for k in ("prompt_tokens", "completion_tokens", "reserved")
                )
                if c.daily_requests and requests >= c.daily_requests:
                    full = f"{c.daily_requests} requests"
                elif c.daily_tokens and tokens >= c.daily_tokens:
                    full = f"{c.daily_tokens} tokens"
                if full:
                    self._refusal(row, "limit")
                else:
                    row["requests"] = requests + 1
                    row["last"] = now.isoformat(timespec="seconds")
                    self._hold(row, hold)
        except (OSError, UsageBroken) as exc:
            log.warning("gateway: the use of client %s is not counted (%s)", c.name, exc)
            if c.daily_requests or c.daily_tokens:
                return day, Refusal(
                    503, "ledger", "the daily limit of this client cannot be checked now"
                )
            return day, None
        if full:
            return day, Refusal(
                429,
                "limit",
                f"the daily limit of this client is reached ({full})",
                until_midnight(now),
            )
        return day, None

    @staticmethod
    def _hold(row: dict[str, Any], more: int) -> None:
        held = max(0, number(row, "reserved") + more)
        row.pop("reserved", None)
        if held:
            row["reserved"] = held

    def spent(
        self,
        name: str,
        day: date,
        usage: Mapping[str, int],
        *,
        held: int = 0,
        estimated: bool = False,
    ) -> None:
        """What the answer to an admitted request used, on the day it was admitted, in
        place of the ``held`` tokens. ``estimated``: the model server did not say all of it."""
        try:
            with self._row(day, name) as row:
                self._hold(row, -held)
                for k in ("prompt_tokens", "completion_tokens"):
                    if v := usage.get(k, 0):
                        row[k] = number(row, k) + v
                if estimated:
                    row["estimated"] = number(row, "estimated") + 1
        except (OSError, UsageBroken) as exc:
            log.warning("gateway: tokens of client %s are not counted (%s)", name, exc)

    @staticmethod
    def _refusal(row: dict[str, Any], reason: str) -> None:
        refused = row.setdefault("refused", {})
        if not isinstance(refused, dict):
            raise UsageBroken("refused is not a mapping")
        refused[reason] = number(refused, reason) + 1

    def refused(self, name: str, reason: str) -> None:
        try:
            with self._row(self.now().date(), name) as row:
                self._refusal(row, reason)
        except (OSError, UsageBroken) as exc:
            log.warning("gateway: a refusal of client %s is not counted (%s)", name, exc)


#: How far the numbers of another gateway may be from the estimate here: a factor both ways,
#: and as many tokens more for what a chat template adds.
FOREIGN_FACTOR = 4
FOREIGN_SLACK = 200


class Charge:
    """One admitted request of a client. Called with the answer's usage, as far as the
    model server reported it, and an estimate of the tokens that were generated; what was
    not reported is estimated. ``foreign``: another gateway reported it, so it counts only
    as far as it is near the estimate. ``close`` gives back what is held when there was no
    answer."""

    def __init__(self, ledger: ClientUsage, name: str, day: date, prompt: int, held: int) -> None:
        self._ledger, self._name, self._day = ledger, name, day
        self._prompt, self._held, self._open = prompt, held, True

    def __call__(
        self, reported: Mapping[str, Any], generated: int, *, foreign: bool = False
    ) -> None:
        if not self._open:
            return
        self._open = False
        used, estimated = {}, False
        for key, guess in (("prompt_tokens", self._prompt), ("completion_tokens", generated)):
            n = reported.get(key)
            if not isinstance(n, int) or n < 0 or (n == 0 and guess > 0):
                n, estimated = guess, True
            elif foreign:
                near = min(guess * FOREIGN_FACTOR + FOREIGN_SLACK, max(guess // FOREIGN_FACTOR, n))
                n, estimated = near, estimated or near != n
            used[key] = n
        self._ledger.spent(self._name, self._day, used, held=self._held, estimated=estimated)

    def close(self) -> None:
        if self._open:
            self._open = False
            if self._held:
                self._ledger.spent(self._name, self._day, {}, held=self._held)


# -- what the gateway asks -------------------------------------------------------------------


class Clients:
    """The clients as the files have them now, and their ledger."""

    def __init__(self, usage: ClientUsage | None = None) -> None:
        self.usage = usage or ClientUsage()
        #: hashes of the gateway's own tokens; a client with one of them is an error
        self.taken: frozenset[str] = frozenset()
        self._lock = threading.Lock()
        self._seen: object = None
        self._told = ""  # the problem that is in the log already
        self._list: tuple[Client, ...] = ()

    @staticmethod
    def _signature() -> object:
        """What the files look like from outside; a new object (equal to nothing) when
        that cannot be told."""
        places = config.files_of("clients")
        if places is None:
            return object()
        out = []
        for p in places:
            try:
                s = p.stat()
                out.append((s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns))
            except (FileNotFoundError, NotADirectoryError):
                out.append((0, 0, 0, 0))
            except OSError:
                return object()
        return tuple(out)

    def current(self) -> tuple[Client, ...]:
        with self._lock:
            sig = self._signature()  # before reading: a change meanwhile is seen next time
            if sig != self._seen:
                try:
                    self._list, self._seen, self._told = load_clients(self.taken), sig, ""
                except ClientsError as exc:
                    self._list, self._seen = (), None  # tried again at the next request
                    if str(exc) != self._told:
                        self._told = str(exc)
                        log.error("gateway: %s — no client token is accepted", exc)
            return self._list

    def find(self, sent: Iterable[str | None]) -> Client | None:
        """Whose token is in one of these ``Bearer`` headers? Every entry is compared,
        in constant time."""
        clients = self.current()
        found: Client | None = None
        for header in sent:
            token = (header or "").removeprefix("Bearer ")
            if not token or token == header:
                continue
            digest = token_digest(token)
            for c in clients:
                same = hmac.compare_digest(digest, c.token_sha256)
                if same and found is None:
                    found = c
        return found

    def check(
        self, c: Client, address: str, door: str | None, *, hop: bool = False
    ) -> Refusal | None:
        """May ``c`` come from ``address`` through ``door`` today? ``""`` is a route that
        is open to every client, None one that belongs to no door: nobody's. ``hop``: the
        request says that a gateway sent it."""
        state = c.state(self.usage.now().date())
        if state != "ok":
            return Refusal(401, state, f"this client token is {state}")
        if c.allow and address not in NetSet(c.allow):
            return Refusal(403, "from", "this client token may not be used from this address")
        if hop and not c.is_peer:
            return NO_PEER
        if c.is_peer and not hop:
            return Refusal(
                403,
                "hop",
                "this token is for another gateway (kind: gate in its mesh.yaml); a person or "
                "a program needs a client of kind client",
            )
        if door is None:
            return Refusal(404, "door", "not found")
        if door and door not in c.doors:
            return Refusal(
                403, "door", f"this client may not use the door {door!r} ({DOORS[door]})"
            )
        return None


def door_of(route: str) -> str | None:
    """The door of a route, for :meth:`Clients.check`."""
    if route in OPEN_ROUTES:
        return ""
    return "ask" if route.startswith("/v1/ask/") else ROUTE_DOORS.get(route)


def model_refusal(asked: str, allowed: Iterable[str]) -> Refusal:
    names = ", ".join(allowed) or "none"
    return Refusal(
        403, "model", f"this client may not use the model {asked[:100]!r}; it may use: {names}"
    )


__all__ = [
    "DEFAULT_DOORS",
    "DOORS",
    "KEEP_DAYS",
    "KINDS",
    "NOTICES_PER_HOUR",
    "NO_PEER",
    "RAG_SUFFIX",
    "Charge",
    "Client",
    "ClientUsage",
    "Clients",
    "ClientsError",
    "Refusal",
    "UsageBroken",
    "door_of",
    "load_clients",
    "model_refusal",
    "number",
    "parse_client",
    "parse_clients",
    "token_digest",
    "until_midnight",
]

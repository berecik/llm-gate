# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate clients`` — tokens for other machines and people (docs/CLIENTS.md).

llm-gate clients [list] [--json]
llm-gate clients add NAME [--models M…] [--doors D…] [--daily-requests N]
                 [--daily-tokens N] [--notices-per-hour N] [--from CIDR…]
                 [--expires DATE] [--kind client|peer] [--peers]
llm-gate clients revoke NAME               refuse it, keep the record
llm-gate clients remove NAME               forget the entry
llm-gate clients usage [NAME] [--days N] [--json]

``add`` prints the token once; only its SHA-256 is written. The commands change the
``clients.yaml`` of the last configuration directory and write it anew (comments in it
are not kept). The gateway takes the change at the next request.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import secrets
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, TextIO

import yaml

from llm_gate.config import PACKAGE_DEFAULTS, files_of, load
from llm_gate.gateway.clients import (
    DEFAULT_DOORS,
    DOORS,
    KEEP_DAYS,
    KINDS,
    NOTICES_PER_HOUR,
    Client,
    ClientsError,
    ClientUsage,
    UsageBroken,
    load_clients,
    number,
    parse_client,
    token_digest,
)
from llm_gate.gateway.logtext import TOKEN_PREFIX, quoted

COMMANDS = ("list", "add", "revoke", "remove", "usage")
HEADER = "# Clients of the gateway (docs/CLIENTS.md). `llm-gate clients` writes this file anew.\n"


class Usage(ValueError):
    """What was asked cannot be done; the message says why."""


# -- the file ------------------------------------------------------------------------------


def own_file() -> Path:
    """The ``clients.yaml`` that the commands change: the one that wins."""
    places = files_of("clients")
    if not places or places[-1].parent.resolve() == PACKAGE_DEFAULTS:
        raise Usage("there is no configuration directory of your own (LLM_GATE_CONFIG_ROOT)")
    return Path(os.path.realpath(places[-1]))


def _entries(path: Path) -> dict[str, Any]:
    """The raw content of one file that :func:`load_clients` could read."""
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except FileNotFoundError:
        data = {}
    data["clients"] = dict(data.get("clients") or {})
    return dict(data)


@contextmanager
def _changing() -> Iterator[tuple[Path, dict[str, Client], dict[str, Any]]]:
    """(file, the clients there are, the entries of the file, to be changed). Written as
    a whole when the block ends well, one command at a time, for the owner alone."""
    path = own_file()
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    folder = os.open(path.parent, os.O_RDONLY)
    try:
        fcntl.flock(folder, fcntl.LOCK_EX)
        known = {c.name: c for c in load_clients()}
        data = _entries(path)
        yield path, known, data["clients"]
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with open(fd, "w", encoding="utf-8") as f:
            f.write(HEADER + yaml.safe_dump(data, sort_keys=False, allow_unicode=True))
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        os.close(folder)


def _listed(values: list[str] | None) -> list[str]:
    """``a b`` and ``a,b`` alike."""
    return [v for given in values or () for v in given.split(",") if v]


def add(a: argparse.Namespace, today: date) -> tuple[str, Path, Client]:
    token = TOKEN_PREFIX + secrets.token_urlsafe(32)
    entry: dict[str, Any] = {
        "token_sha256": token_digest(token),
        "kind": a.kind,
        "models": _listed(a.models),
        "doors": list(DEFAULT_DOORS) if a.doors is None else _listed(a.doors),
    }
    if allow := _listed(getattr(a, "from")):
        entry["from"] = allow
    for key in ("daily_requests", "daily_tokens"):
        if value := getattr(a, key):
            entry[key] = value
    if a.notices_per_hour != NOTICES_PER_HOUR:
        entry["notices_per_hour"] = a.notices_per_hour
    if a.expires is not None:
        entry["expires"] = a.expires
    if a.peers:
        if a.kind == "peer":
            raise Usage("--peers is for a client: what a gateway asks is never sent on")
        entry["peers"] = True
    client = parse_client(a.name, entry)
    if client.expires is not None:
        if client.expires < today:
            raise Usage(f"{client.expires} is over")
        entry["expires"] = client.expires
    with _changing() as (path, known, entries):
        if a.name in known:
            raise Usage(
                f"there is a client {a.name} already; remove it first, or take another name"
            )
        entries[a.name] = entry
    return token, path, client


def revoke(name: str) -> None:
    with _changing() as (_path, known, entries):
        if name not in known:
            raise Usage(f"there is no client {quoted(name)}")
        entries[name] = {**(entries.get(name) or {}), "disabled": True}


def remove(name: str) -> None:
    with _changing() as (_path, known, entries):
        if name not in known:
            raise Usage(f"there is no client {quoted(name)}")
        # An entry of a lower file would come back to life without the one above it.
        for lower in (files_of("clients") or [])[:-1]:
            if name in _entries(lower)["clients"]:
                raise Usage(f"{name} is also in {lower}: remove it there first, or revoke it")
        entries.pop(name, None)


# -- showing -------------------------------------------------------------------------------


def as_dict(c: Client, today: date) -> dict[str, Any]:
    """A client for a program: everything but the hash."""
    return {
        "name": c.name,
        "kind": c.kind,
        "state": c.state(today),
        "models": list(c.models),
        "doors": list(c.doors),
        "from": list(c.allow),
        "daily_requests": c.daily_requests,
        "daily_tokens": c.daily_tokens,
        "notices_per_hour": c.notices_per_hour,
        "expires": c.expires.isoformat() if c.expires else None,
        "peers": c.peers,
    }


def _columns(rows: list[list[str]]) -> str:
    wide = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    return "".join(
        "  ".join(v.ljust(w) for v, w in zip(r, wide, strict=True)).rstrip() + "\n" for r in rows
    )


def table(clients: tuple[Client, ...], today: date) -> str:
    rows = [["NAME", "KIND", "STATE", "DOORS", "MODELS", "PER DAY", "FROM", "EXPIRES"]]
    for c in clients:
        limits = [f"{c.daily_requests} requests"] if c.daily_requests else []
        limits += [f"{c.daily_tokens} tokens"] if c.daily_tokens else []
        rows.append(
            [
                c.name,
                c.kind + (" (peers)" if c.peers and not c.is_peer else ""),
                c.state(today),
                ",".join(c.doors) or "none",
                ",".join(c.models) or "none",
                ", ".join(limits) or "unlimited",
                ",".join(c.allow) or "anywhere",
                c.expires.isoformat() if c.expires else "never",
            ]
        )
    return _columns(rows)


def usage_rows(ledger: ClientUsage, days: int, name: str | None) -> list[dict[str, Any]]:
    today = ledger.now().date()
    out = []
    for back in range(days):
        day = today - timedelta(days=back)
        for who, row in sorted(ledger.day(day).items()):
            if name in (None, who):
                refused = row.get("refused") or {}
                out.append(
                    {
                        "day": day.isoformat(),
                        "client": who,
                        "requests": number(row, "requests"),
                        "prompt_tokens": number(row, "prompt_tokens"),
                        "completion_tokens": number(row, "completion_tokens"),
                        "estimated": number(row, "estimated"),
                        "reserved": number(row, "reserved"),
                        "last": row.get("last"),
                        "refused": {str(k): number(refused, k) for k in refused},
                    }
                )
    return out


def usage_table(rows: list[dict[str, Any]]) -> str:
    out = [["DAY", "CLIENT", "REQUESTS", "PROMPT", "COMPLETION", "LAST", "REFUSED"]]
    for r in rows:
        refused = ", ".join(f"{k} {n}" for k, n in sorted(r["refused"].items()))
        last = str(r["last"] or "-").partition("T")[2] or "-"
        numbers = [str(r[k]) for k in ("requests", "prompt_tokens", "completion_tokens")]
        out.append([r["day"], r["client"], *numbers, last, refused or "-"])
    text = _columns(out)
    if n := sum(r["estimated"] for r in rows):
        text += f"{n} answer(s) came without token counts: theirs are estimated.\n"
    if n := sum(r["reserved"] for r in rows):
        text += f"{n} more tokens are set aside for answers under way or cut off by a stop.\n"
    return text


def ollama_open(gateway: Any) -> str:
    """What to say when the port that asks for no token is on (``llm.yaml gateway``)."""
    if not ((gateway or {}).get("ollama") or {}).get("enabled"):
        return ""
    return "the Ollama port is on: it takes no token, so no limit of a client holds there"


def _warn_ollama(err: TextIO) -> None:
    if text := ollama_open(load("llm").get("gateway")):
        err.write(f"WARN: {text} (docs/CLIENTS.md §6)\n")


# -- the command ---------------------------------------------------------------------------


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="llm-gate clients",
        description="Tokens for other machines and people, with limits. See docs/CLIENTS.md.",
    )
    sub = p.add_subparsers(dest="what", required=True, metavar="COMMAND")

    def command(name: str, text: str) -> argparse.ArgumentParser:
        return sub.add_parser(name, help=text, description=text)

    c = command("list", "the clients and what they may do (the default command)")
    c.add_argument("--json", action="store_true")
    c = command("add", "make a client; its token is printed once")
    c.add_argument("name", help="a-z, 0-9 and -, at most 32")
    c.add_argument("--models", nargs="+", metavar="M", help="names or globs (default: none)")
    c.add_argument(
        "--doors",
        nargs="+",
        metavar="D",
        help=f"of {', '.join(DOORS)} (default: {' '.join(DEFAULT_DOORS)})",
    )
    c.add_argument("--daily-requests", type=int, default=0, metavar="N", help="0 = unlimited")
    c.add_argument("--daily-tokens", type=int, default=0, metavar="N", help="0 = unlimited")
    c.add_argument(
        "--notices-per-hour",
        type=int,
        default=NOTICES_PER_HOUR,
        metavar="N",
        help=f"notices and questions, with those doors ({NOTICES_PER_HOUR})",
    )
    c.add_argument("--from", nargs="+", metavar="CIDR", help="addresses or networks")
    c.add_argument("--expires", metavar="DATE", help="the last day it works, YYYY-MM-DD")
    c.add_argument(
        "--kind", choices=KINDS, default="client", help="peer = another gateway (kind: gate there)"
    )
    c.add_argument(
        "--peers",
        action="store_true",
        help="its requests may go on to other gateways, on this node's account there",
    )
    c = command("revoke", "refuse a client from now on; the entry stays")
    c.add_argument("name")
    c = command("remove", "take a client out of the file")
    c.add_argument("name")
    c = command("usage", "requests, tokens and refusals per day")
    c.add_argument("name", nargs="?")
    c.add_argument("--days", type=int, default=7, metavar="N", help="today and before (7)")
    c.add_argument("--json", action="store_true")
    return p


def main(
    argv: list[str] | None = None,
    *,
    out: TextIO | None = None,
    err: TextIO | None = None,
    now: Callable[[], datetime] = datetime.now,
) -> int:
    out, err = out or sys.stdout, err or sys.stderr
    given = list(sys.argv[1:] if argv is None else argv)
    if not given or (given[0] not in COMMANDS and given[0] not in ("-h", "--help")):
        given.insert(0, "list")
    a = parser().parse_args(given)
    try:
        return _run(a, out, err, now)
    except (Usage, ClientsError, UsageBroken, OSError) as exc:
        err.write(f"llm-gate clients: {exc}\n")
        return 2


def _run(a: argparse.Namespace, out: TextIO, err: TextIO, now: Callable[[], datetime]) -> int:
    today = now().date()
    if a.what == "list":
        clients = load_clients()
        if a.json:
            out.write(json.dumps([as_dict(c, today) for c in clients], indent=2) + "\n")
        else:
            out.write(table(clients, today) if clients else "no clients\n")
        if clients:
            _warn_ollama(err)
    elif a.what == "add":
        token, path, client = add(a, today)
        out.write(f"{token}\nStore this token now: it is not kept and cannot be shown again.\n")
        err.write(f"{client.name} is in {path}\n")
        if not client.models and {"chat", "messages"} & set(client.doors):
            err.write("It may use no model yet: list some under `models` there.\n")
        if client.daily_tokens and not client.daily_requests:
            err.write(
                "Some models report no tokens (gate-chat, gate-rag), and an answer left early "
                "neither: those are estimates. --daily-requests is exact.\n"
            )
        _warn_ollama(err)
        if "mcp" in client.doors and not {"rag", "notify", "ask"} & set(client.doors):
            err.write("Its door mcp has no tools without one of the doors rag, notify, ask.\n")
    elif a.what == "revoke":
        revoke(a.name)
        out.write(f"{a.name} is revoked: the gateway refuses its next request\n")
    elif a.what == "remove":
        remove(a.name)
        out.write(f"{a.name} is removed; what it used stays in `llm-gate clients usage`\n")
    else:
        if a.days < 1:
            raise Usage("--days must be 1 or more")
        if a.days > KEEP_DAYS:
            raise Usage(f"--days must be at most {KEEP_DAYS}: older days are not kept")
        rows = usage_rows(ClientUsage(now=now), a.days, a.name)
        if a.name and not rows and a.name not in {c.name for c in load_clients()}:
            raise Usage(f"there is no client {quoted(a.name)}, and none of that name was seen")
        if a.json:
            out.write(json.dumps(rows, indent=2) + "\n")
        else:
            out.write(usage_table(rows) if rows else "nothing used\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

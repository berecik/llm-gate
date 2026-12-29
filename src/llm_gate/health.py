# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate health`` — is the whole stack all right, one line per part.

    llm-gate health              one line per part; exit 1 when something needs you
    llm-gate health --json       the same for a program
    llm-gate health --sentence   one sentence to say aloud (pl / en)

It only looks: no model is asked anything, no paid service is called and no
file is written. A model server that systemd starts on demand is *not*
connected to (a connection would load the model); the socket unit's state is
reported instead. A machine whose mesh entry says ``when: reachable`` may be
away without that being a problem.

What to check beyond the configuration itself is ``llm.yaml health``: how old
the index may be, how much free disk to ask for, which paths must be mounted
and which systemd user units must run.
"""

from __future__ import annotations

import argparse
import ipaddress
import json
import os
import shutil
import socket
import sqlite3
import stat
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from llm_gate import env
from llm_gate.config import PACKAGE_DEFAULTS, default_roots, files_of, load
from llm_gate.net import NetSet, refuse_redirects
from llm_gate.paths import state_root
from llm_gate.slots import Slots, configured

OK, WARN, FAIL, OFF = "ok", "warn", "fail", "off"
PROBE_TIMEOUT_S = 3.0
_LOOPBACK = {"127.0.0.1", "::1", "localhost"}
_TAILNET = NetSet(["100.64.0.0/10"])


@dataclass(frozen=True)
class Check:
    """One part of the stack. ``name`` is also the key of its spoken name."""

    name: str
    status: str
    text: str


def http_status(url: str, token: str = "", timeout: float = PROBE_TIMEOUT_S) -> int:
    """The HTTP status of a GET, 0 when nothing answers."""
    req = urllib.request.Request(url)
    if token:
        req.add_header("Authorization", f"Bearer {token}")
    try:
        with urllib.request.urlopen(refuse_redirects(req), timeout=timeout) as resp:
            return int(resp.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)
    except (OSError, ValueError):
        return 0


def tcp_open(host: str, port: int, timeout: float = PROBE_TIMEOUT_S) -> bool:
    """Whether something accepts connections there; nothing is sent."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def gate_offer(url: str, token: str) -> tuple[int, list[str], frozenset[str]]:
    """What another gateway says to our token: the HTTP status (0 = no answer), the models
    it lets us use, and which of them are tuned on private material."""
    from llm_gate.agent.gate import probe
    from llm_gate.gateway.logtext import shown

    got = probe(url, token, PROBE_TIMEOUT_S, hop=True)
    # Another machine wrote these names, and they go to a terminal.
    return got.status, [shown(n) for n in got.names or []], got.private


def in_the_open(url: str) -> bool:
    """Would a token for ``url`` cross the internet unencrypted: plain http to an address that
    is not of this machine, a private network or a tailnet (100.64.0.0/10)? A name counts by
    what it stands for; one that is not known now says nothing."""
    at = urlsplit(url)
    if at.scheme != "http" or not at.hostname:
        return False
    try:
        found = {str(i[4][0]).split("%")[0] for i in socket.getaddrinfo(at.hostname, None)}
    except (OSError, UnicodeError):
        return False
    return any(not _near(ipaddress.ip_address(a)) for a in found)


def _near(ip: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return ip.is_loopback or ip.is_link_local or ip.is_private or str(ip) in _TAILNET


def _run(argv: list[str]) -> str:
    try:
        return subprocess.run(
            argv, capture_output=True, text=True, timeout=5, check=False
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def on_demand_ports(run: Callable[[list[str]], str] = _run) -> dict[int, str]:
    """Local TCP ports held by a systemd socket unit → the unit they start."""
    out: dict[int, str] = {}
    for scope in (["--user"], []):
        raw = run(["systemctl", *scope, "list-sockets", "--output=json", "--no-pager"])
        try:
            rows = json.loads(raw or "[]")
        except ValueError:
            continue
        for r in rows if isinstance(rows, list) else []:
            host, _sep, port = str(r.get("listen", "")).rpartition(":")
            # A socket on another address (a proxy for a direct link) is not this one.
            if port.isdigit() and host.strip("[]") in {*_LOOPBACK, "0.0.0.0", "::", "*", ""}:
                out[int(port)] = str(r.get("activates") or r.get("unit") or "")
    return out


def _rows(raw: str) -> list[dict[str, Any]]:
    """What ``systemctl --output=json`` printed; nothing when it printed no JSON."""
    try:
        rows = json.loads(raw or "[]")
    except ValueError:
        return []
    return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []


def _age(seconds: float) -> str:
    if seconds < 5400:
        return f"{seconds / 60:.0f} min ago"
    return f"{seconds / 3600:.0f} h ago" if seconds < 172800 else f"{seconds / 86400:.0f} days ago"


def _is_loopback(host: str) -> bool:
    try:
        return host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _existing(path: Path) -> Path:
    """``path``, or the nearest folder above it that is there."""
    return next((p for p in (path, *path.parents) if p.exists()), path)


class Health:
    """The checks. Everything that touches the machine can be injected."""

    def __init__(
        self,
        *,
        llm: Any = None,
        rag: Any = None,
        agent: Any = None,
        mesh: Any = None,
        state: Path | None = None,
        token: str = "",
        probe: Callable[..., int] = http_status,
        connect: Callable[[str, int], bool] = tcp_open,
        offer: Callable[[str, str], tuple[int, list[str], frozenset[str]]] = gate_offer,
        run: Callable[[list[str]], str] = _run,
        now: Callable[[], datetime] = datetime.now,
        environ: Mapping[str, str] | None = None,
        ismount: Callable[[str], bool] = os.path.ismount,
        free_bytes: Callable[[Path], int] = lambda p: shutil.disk_usage(p).free,
    ) -> None:
        self.llm = load("llm") if llm is None else llm
        self.rag = load("rag") if rag is None else rag
        if agent is None:
            from llm_gate.agent.settings import agent_config

            agent = agent_config()
        self.agent = agent
        if mesh is None:
            from llm_gate.mesh import Mesh

            mesh = Mesh.load()
        self.mesh = mesh
        self.state = state or state_root()
        self.token, self.probe, self.run, self.now = token, probe, run, now
        self.connect, self.offer = connect, offer
        self.environ = os.environ if environ is None else environ
        self.ismount, self.free_bytes = ismount, free_bytes
        self.cfg: dict[str, Any] = dict(self.llm.get("health", {}) or {})
        self.gateway: dict[str, Any] = dict(self.llm.get("gateway", {}) or {})
        self._sockets: dict[int, str] | None = None

    # -- model servers ----------------------------------------------------------------
    def _server(self, category: str, name: str) -> tuple[str, str]:
        """(state, words) of one model server: ok, away, down, unknown, refused (it
        wants another token) or untested (it wants one that is not known here)."""
        res = self.mesh.resource(category, name)
        if res is not None and res.is_gate and category == "llm":
            state, words, _names, _tuned = self._gateway(res)
            return state, words
        attrs = {} if res is None else res.attrs
        # The router's Ollama backend (model_router.py): the mesh, else the environment.
        ollama = category == "llm" and name == "ollama-11b"
        if res is not None and res.url:
            urls = [str(res.url), *(str(u) for u in attrs.get("fallback_urls") or ())]
        elif ollama and (own := self._ollama_url()):
            urls = [own]
        else:
            return "unknown", "not in the mesh" + (
                ", and LLM_GATE_OLLAMA_URL is not set" if ollama else ""
            )
        ollama = ollama or (res is not None and res.kind == "ollama")
        path = "/api/version" if ollama else "/v1/models"
        # The gateway sends a token to OpenAI-compatible model servers only.
        token_env = "" if ollama or category != "llm" else str(attrs.get("token_env") or "")
        token = self.environ.get(token_env, "") if token_env else ""
        for url in urls:
            parts = urlsplit(url)
            if parts.hostname in _LOOPBACK and self._sockets and parts.port in self._sockets:
                unit = self._sockets[parts.port]
                state = self.run(["systemctl", "--user", "is-active", unit])
                return "ok", "loaded" if state == "active" else "on demand"
            code = self.probe(url.rstrip("/") + path, token, timeout=PROBE_TIMEOUT_S)
            if code == 200:
                return "ok", "up"
            if code in (401, 403):
                if token_env and not token:
                    return "untested", f"up, but wants a token and {token_env} is not set here"
                if token:
                    return "refused", "up, but refuses our token"
                return "refused", "up, but wants a token and the gateway sends it none"
        # `reachable` = a machine that sleeps and travels.
        return ("away", "away") if attrs.get("when") == "reachable" else ("down", "DOWN")

    def _gateway(self, res: Any) -> tuple[str, str, list[str], frozenset[str]]:
        """(state, words) of another gateway, the models it offers us, and the tuned ones."""
        name = str(res.attrs.get("token_env") or "")
        token = res.token(self.environ)
        if not token:
            why = f"{name} is not set here" if name else "its mesh entry has no token_env"
            return "untested", f"no token for it: {why}", [], frozenset()
        for url in res.urls:
            code, names, tuned = self.offer(url, token)
            if code == 200:
                return "ok", "up", names, tuned
            if code:
                said = "refuses our token" if code in (401, 403) else f"HTTP {code}"
                hint = " (is it of kind peer there?)" if code in (400, 401, 403) else ""
                return "refused", f"up, but {said}{hint}", [], frozenset()
        away = res.attrs.get("when") == "reachable"
        return ("away", "away", [], frozenset()) if away else ("down", "DOWN", [], frozenset())

    def _gates(self) -> list[Any]:
        return [r for r in self.mesh.resources("llm") if r.is_gate]

    def _uses(self, name: str) -> list[tuple[str, bool]]:
        """The names under which our coding models ask the gateway ``name``, when it has no
        ``model`` of its own, and whether each is marked as tuned."""
        models = (self.gateway.get("code_models") or {}).items()
        return [
            (str(n), (m or {}).get("private_weights") not in (None, False))
            for n, m in models
            if name in ((m or {}).get("upstreams") or ())
        ]

    def peers(self) -> Check:
        """The other gateways: do they answer and take our token, and what do they offer?"""
        bad, texts = False, []
        gates = self._gates()
        with ThreadPoolExecutor(max_workers=8) as ex:
            answers = list(ex.map(self._gateway, gates))
        for res, (state, words, names, tuned) in zip(gates, answers, strict=True):
            wrong = [] if state in ("ok", "away") else [words]
            if exposed := [u for u in res.urls if in_the_open(u)]:
                plain = (
                    f"plain http to a public address ({urlsplit(exposed[0]).hostname}): the token "
                    "and the questions can be read on the way; use https or a VPN"
                )
                wrong.append(plain)
                words = f"{words}; {plain}"
            if state == "ok":
                words = f"up, offers {', '.join(names) or 'no model'}"
                for ours, marked in self._uses(res.name):
                    asked = str(res.attrs.get("model") or ours)
                    if asked not in names:
                        wrong.append(f"{ours} asks it for {asked}, which it does not offer us")
                    elif asked in tuned and not marked:
                        wrong.append(f"{asked} has private_weights there: mark {ours} here too")
                words = "; ".join([words, *wrong])
            bad |= bool(wrong)
            texts.append(f"{res.name} {words}" + (" (may see private)" if res.private else ""))
        listed = [str(p) for p in self.rag.get("peers") or []]
        for name in listed:
            if name not in {r.name for r in gates}:
                bad = True
                texts.append(f"rag.yaml peers: {name} is no `kind: gate` in the mesh")
        return Check("peers", WARN if bad else OK, ", ".join(texts))

    def _ollama_url(self) -> str:
        return env.get_str("OLLAMA_URL", legacy="BLAZEN_LLM_OLLAMA_URL", environ=self.environ)

    def _servers(self, name: str, category: str, names: Iterable[str]) -> Check:
        names = list(dict.fromkeys(names))
        if not names:
            return Check(name, OFF, "none configured")
        with ThreadPoolExecutor(max_workers=8) as ex:
            states = list(ex.map(lambda n: self._server(category, n), names))
        kinds = {s for s, _w in states}
        bad = kinds & {"down", "unknown", "refused", "untested"}
        status = FAIL if not kinds & {"ok", "untested"} else WARN if bad else OK
        return Check(
            name, status, ", ".join(f"{n} {w}" for n, (_s, w) in zip(names, states, strict=True))
        )

    def gate(self) -> Check:
        port = int(self.gateway.get("port", 18100))
        code = self.probe(f"http://127.0.0.1:{port}/v1/models", self.token, timeout=PROBE_TIMEOUT_S)
        if code == 200 or (code == 401 and not self.token):
            return Check("gate", OK, f"answers on port {port}")
        why = "refuses the token" if code == 401 else f"HTTP {code}" if code else "does not answer"
        return Check("gate", FAIL, f"port {port} {why}")

    def _cloud_names(self) -> set[str]:
        backends = (self.llm.get("routing", {}) or {}).get("backends", {}) or {}
        claude = {n for n, b in backends.items() if isinstance(b, dict) and b.get("kind")}
        return {"claude", "gpt-5.5"} | claude

    def chat(self) -> Check:
        tasks = (self.llm.get("routing", {}) or {}).get("tasks", {}) or {}
        used = [str(b) for t in set((self.gateway.get("models") or {}).values()) for b in tasks[t]]
        skip = self._cloud_names() | {"bielik-1.5b", "bielik-4.5b"}  # paid, or in-process
        return self._servers("chat", "llm", sorted({b for b in used if b not in skip}))

    def code(self) -> Check:
        models = self.gateway.get("code_models") or {}
        ups = [str(u) for m in models.values() for u in (m or {}).get("upstreams") or ()]
        return self._servers("code", "llm", ups)

    def embed(self) -> Check:
        if not self.rag.get("enabled"):
            return Check("embed", OFF, "the knowledge base is off")
        cat = str((self.rag.get("embed", {}) or {}).get("category", "embed"))
        got = self._servers("embed", cat, [r.name for r in self.mesh.resources(cat)])
        if not (blind := self._blind_workers(cat)):
            return got
        return Check(
            "embed",
            FAIL if got.status == FAIL else WARN,
            f"{got.text}; never used from here: {', '.join(blind)} (`when: idle` and `night` "
            "look at this machine's GPU; use `reachable` or `always` for another machine's)",
        )

    def _blind_workers(self, category: str) -> list[str]:
        """Workers on another machine whose ``when`` needs a look at their GPU."""
        return [
            r.name
            for r in self.mesh.resources(category)
            if r.url
            and r.attrs.get("when") in ("idle", "night")
            and not self.mesh.is_here(
                r.node, (r.url, *(r.attrs.get("fallback_urls") or ())), local=r.local
            )
        ]

    # -- state ---------------------------------------------------------------------------
    def index(self) -> Check:
        if not self.rag.get("enabled"):
            return Check("index", OFF, "the knowledge base is off")
        store = str(self.rag.get("store", "") or "")
        root = Path(store).expanduser() if store else self.state / "rag"
        try:
            # immutable=0, mode=ro: a reader beside a running index, nothing is created.
            db = sqlite3.connect(f"file:{root / 'rag.db'}?mode=ro", uri=True, timeout=5)
            try:
                meta = dict(db.execute("SELECT key, value FROM meta WHERE key LIKE 'last_index%'"))
                total, bare = db.execute(
                    "SELECT COUNT(*), COUNT(*) - COUNT(vec) FROM chunks"
                ).fetchone()
            finally:
                db.close()
        except sqlite3.Error as exc:
            return Check("index", FAIL, f"cannot be read ({exc})")
        # The nightly run covers every source; an hourly one only a few.
        kind = "nightly" if "last_index:nightly" in meta else ""
        at = meta.get("last_index:nightly") or meta.get("last_index")
        if not at:
            return Check("index", FAIL, "never finished")
        age = (self.now() - datetime.fromisoformat(at)).total_seconds()
        late = age > float(self.cfg.get("index_max_age_h", 30)) * 3600
        text = f"last {kind} run {_age(age)}".replace("  ", " ") + f", {total} passages"
        return Check(
            "index", WARN if late else OK, text + (f", {bare} not embedded" if bare else "")
        )

    def eval(self) -> Check:
        root = Path(self.environ.get("LLM_GATE_EVAL_DIR") or self.state / "eval").expanduser()
        lock = self._lock_problem(root / "heldout.lock.json")
        runs = False
        for path in sorted((root / "runs").glob("*.json"), reverse=True):
            runs = True
            try:
                d = json.loads(path.read_text(encoding="utf-8"))
                if d.get("complete") is False:
                    continue
                s = d["summary"]["all"]
                text = f"{d['arm']} passed {s['passed']} of {s['n']} on {d['started'][:10]}"
                at = datetime.fromisoformat(d["started"])
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
            if at.tzinfo:  # a run's own clock is UTC, ours is local
                at = at.astimezone().replace(tzinfo=None)
            age = (self.now() - at).total_seconds()
            limit = float(self.cfg.get("eval_max_age_d", 30)) * 86400
            old = 0 < limit < age
            text += f" ({_age(age)}{', too old' if old else ''})"
            return Check("eval", WARN if old or lock else OK, text + (f"; {lock}" if lock else ""))
        if runs:
            return Check("eval", WARN, "no complete run" + (f"; {lock}" if lock else ""))
        if lock and ((root / "tasks").is_dir() or (root / "heldout.lock.json").exists()):
            return Check("eval", WARN, f"no run yet; {lock}")
        return Check("eval", OFF, "no run yet")

    @staticmethod
    def _lock_problem(path: Path) -> str:
        from llm_gate.eval.lock import load_lock

        try:
            load_lock(path)
        except FileNotFoundError:
            return "NO HELD-OUT LOCK"
        except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
            return f"the held-out lock cannot be read ({type(exc).__name__})"
        return ""

    def spend(self) -> Check:
        if not self.llm.get("budget"):
            return Check("spend", OFF, "no budget configured, nothing is metered")
        from llm_gate.routing.cloud_budget import IDE, OPENAI, CloudBudget

        b = CloudBudget.from_config(self.llm, path=self.state / "cloud-spend.jsonl")
        b.clock = self.now
        if why := self._ledger_problem(b.path):
            return Check("spend", FAIL, f"{why}: Claude is not called")
        try:
            held = self._reservations(b.path, b.hold_ttl_s)
            today, month = b.today_spent(), b.month_spent()
        except (OSError, UnicodeDecodeError) as exc:
            return Check(
                "spend",
                FAIL,
                f"the ledger cannot be read ({type(exc).__name__}): Claude is not called",
            )
        text = f"${today:.2f} today, ${month:.2f} of ${b.monthly_usd:.0f} this month"
        text += f" (${b.cap_to_date():.2f} allowed up to today)"
        named = (self.llm.get("budget") or {}).get("daily_caps") or {}
        for purpose, cap in {IDE: b.ide_daily_usd, **b.daily_caps}.items():
            spent = b.today_spent(purpose)
            if cap or spent or purpose in named:
                text += f", {purpose} ${spent:.2f} of ${cap:.2f} today"
        if held:
            text += f", {len(held)} open reservation(s) of ${sum(held):.2f}"
        if not b.path.exists():
            text += ", no ledger yet"
        batches, odd = self._batches()
        text += batches
        n = b.today_count(OPENAI)
        return Check(
            "spend",
            WARN if month >= b.cap_to_date() or odd else OK,
            text + (f", {n} OpenAI calls today (not priced)" if n else ""),
        )

    def _batches(self) -> tuple[str, bool]:
        """What the batches sent through the gateway (``gateway.batch``) hold of the money,
        and whether somebody should look at one."""
        from llm_gate.gateway import batch_state as bs

        now = self.now()
        file = bs.BatchState(self.state / "gateway" / "batches.json", clock=now.timestamp)
        try:
            batches = file.batches()
        except bs.BatchStateError as exc:
            return f", {exc}: no batch is sent", True
        text, odd = "", False
        for states, one in (
            ((bs.SUBMITTING, bs.OPEN), "open batch"),
            ((bs.ENDED,), "batch not settled"),
            ((bs.UNKNOWN,), "batch whose answer was lost"),
        ):
            found = [b for b in batches if b.state in states]
            if not found:
                continue
            first = datetime.fromtimestamp(found[0].submitted_at, now.tzinfo)
            text += f", {len(found)} {one}" if len(found) == 1 else f", {len(found)} × {one}"
            text += (
                f" since {first:%Y-%m-%d %H:%M}, ${sum(b.reserved_usd for b in found):.2f} booked"
            )
            late = now.timestamp() - found[0].submitted_at > 48 * 3600
            odd = odd or late or bs.UNKNOWN in states
        return text, odd

    @staticmethod
    def _ledger_problem(path: Path) -> str:
        """Why a call could not be written down, found without writing."""
        for p in (path, path.with_name(path.name + ".holds")):
            if p.exists():
                if not p.is_file() or not os.access(p, os.R_OK | os.W_OK):
                    return f"{p} cannot be read and written"
            elif not os.access(_existing(p.parent), os.W_OK | os.X_OK):
                return f"{p} cannot be made"
        return ""

    @staticmethod
    def _reservations(ledger: Path, ttl_s: float) -> list[float]:
        """The dollars of the calls running now. ``CloudBudget.held`` would tidy the
        file up; this only reads it."""
        try:
            data = json.loads(ledger.with_name(ledger.name + ".holds").read_text("utf-8") or "{}")
        except (FileNotFoundError, json.JSONDecodeError):  # the ledger takes both for none
            return []
        now = time.time()
        return [
            float(h.get("usd", 0.0))
            for h in (data.values() if isinstance(data, dict) else ())
            if isinstance(h, dict) and now - float(h.get("at", 0)) < ttl_s
        ]

    def disk(self) -> Check:
        gb = self.free_bytes(_existing(self.state)) / 1e9
        gone = [str(m) for m in self.cfg.get("mounts") or [] if not self.ismount(str(m))]
        low = gb < float(self.cfg.get("min_free_gb", 20))
        text = f"{gb:.0f} GB free" + (f", NOT MOUNTED: {', '.join(gone)}" if gone else "")
        return Check("disk", FAIL if low else WARN if gone else OK, text)

    def units(self) -> Check:
        names = [str(u) for u in self.cfg.get("units") or []]
        failed, late, seen = self._own_units(names)
        if not names and not seen:
            return Check("units", OFF, "none listed (llm.yaml health.units)")
        states = (
            [] if not names else self.run(["systemctl", "--user", "is-active", *names]).splitlines()
        )
        states += ["unknown"] * (len(names) - len(states))
        bad = [f"{n} {s}" for n, s in zip(names, states, strict=False) if s != "active"]
        bad += [f"{n} failed" for n in failed if f"{n} failed" not in bad]
        if bad or late:
            return Check("units", FAIL if bad else WARN, ", ".join([*bad, *late]))
        fine = [f"{len(names)} running"] if names else []
        return Check(
            "units", OK, ", ".join([*fine, *([f"{seen} llm-gate units fine"] * bool(seen))])
        )

    def _own_units(self, names: list[str]) -> tuple[list[str], list[str], int]:
        """(failed units, timers that do not fire, units seen) among the user units
        ``llm-gate*`` and the listed ones. Without systemd: nothing."""

        def ask(verb: str, *more: str) -> list[dict[str, Any]]:
            argv = ["systemctl", "--user", verb, *more, "--output=json", "--no-pager"]
            return _rows(self.run([*argv, "llm-gate*", *names]))

        units = {str(r.get("unit")): r for r in ask("list-units", "--all")}
        files = {str(r.get("unit_file")): r.get("state") for r in ask("list-unit-files")}
        failed = [n for n, r in units.items() if r.get("active") == "failed"]
        late = [
            f"{n} is enabled but stopped"
            for n, state in files.items()
            if n.endswith(".timer")
            and state == "enabled"
            and n not in names  # listed: reported as not active
            and units.get(n, {}).get("active", "inactive") == "inactive"
        ]
        now = self.now().timestamp()
        for r in ask("list-timers"):
            n, due = str(r.get("unit")), r.get("next")
            # systemd fires within a minute (AccuracySec); while its job runs, a timer waits.
            busy = units.get(n, {}).get("sub") == "running"
            if isinstance(due, int) and 0 < due / 1e6 < now - 300 and not busy:
                late.append(f"{n} was due {_age(now - due / 1e6)} and has not fired")
        return failed, late, sum(n.startswith("llm-gate") for n in {*units, *files})

    def notices(self) -> Check:
        from llm_gate.owner import notify

        if not notify.config().get("enabled"):
            return Check("notices", OFF, "off")
        now = self.now().timestamp()
        n = 0
        for f in (self.state / "proxy" / "questions").glob("*.json"):
            try:
                q = json.loads(f.read_text(encoding="utf-8"))
                n += q["status"] == "open" and float(q["expires"]) > now
            except (OSError, ValueError, KeyError, TypeError):
                continue
        return Check("notices", OK, f"on, {n} question(s) waiting for you" if n else "on")

    # -- exposure and secrets ------------------------------------------------------------
    def listen(self) -> Check:
        """Every configured address: does it listen, and who may use it?"""
        g = self.gateway
        addrs = [str(a) for a in g.get("listen") or ["127.0.0.1"]]
        allow = list(g.get("allow_from") or [])
        who = f"only callers in allow_from ({len(allow)})" if allow else "allow_from is empty"
        ollama = dict(g.get("ollama") or {})
        doors = [("gate", int(g.get("port", 18100)), "a token is needed")]
        if ollama.get("enabled"):
            doors.append(("Ollama door", int(ollama.get("port", 11500)), "NO token"))
        texts, silent, open_door = [], False, False
        for door, port, guard in doors:
            words = []
            for a in addrs:
                up = self.connect({"0.0.0.0": "127.0.0.1", "::": "::1"}.get(a, a), port)
                silent |= not up
                words.append(f"{a}:{port}" + ("" if up else " NOT LISTENING"))
            text = f"{door} on {', '.join(words)}"
            if not all(_is_loopback(a) for a in addrs):
                text += f" (beyond this machine: {guard}, {who})"
                open_door |= guard == "NO token" and not allow
            texts.append(text)
        if not ollama.get("enabled"):
            texts.append("Ollama door off")
        if silent:
            texts.append("an address missing at the start is skipped until the gate restarts")
        return Check("listen", WARN if silent or open_door else OK, "; ".join(texts))

    def files(self) -> Check:
        """The modes of the files with secrets, and of the state. Never their content."""
        own = self.agent.get("token_file")
        paths = [Path(str(own)).expanduser()] if own else []
        for root in default_roots()[1:]:
            paths += [root / "gate.env", root / "agent.env"]  # what the example units load
        loose, seen = [], 0
        for p in dict.fromkeys([*paths, self.state]):
            try:
                mode = stat.S_IMODE(p.stat().st_mode)
            except OSError:
                continue
            seen += 1
            if mode & (stat.S_IRWXG | stat.S_IRWXO):
                loose.append(f"{p} has mode {mode:o} (chmod {700 if p.is_dir() else 600})")
        if loose:
            return Check("files", WARN, "open to other users: " + ", ".join(loose))
        return Check("files", OK if seen else OFF, f"{seen} private" if seen else "none yet")

    def clients(self) -> Check:
        """The named clients: how many, how many no longer work, who can read the file,
        and whether a port without tokens is open beside them."""
        from llm_gate.gateway.clients import ClientsError, load_clients
        from llm_gate.gateway.clients_cli import ollama_open

        loose = []
        for p in files_of("clients") or []:
            if p.parent == PACKAGE_DEFAULTS:
                continue
            try:
                s = p.stat()
            except OSError:
                continue
            # A file of root's in /etc is readable for the gateway through its group.
            shared = stat.S_IRWXO | (stat.S_IRWXG if s.st_uid == os.getuid() else stat.S_IWGRP)
            if s.st_mode & shared:
                loose.append(f"{p} has mode {stat.S_IMODE(s.st_mode):o} (chmod 600)")
        try:
            found = load_clients()
        except ClientsError as exc:
            return Check("clients", FAIL, f"{exc}: no client token is accepted")
        states = [c.state(self.now().date()) for c in found]
        text = f"{len(found)} client(s)" if found else "none"
        text += "".join(
            f", {states.count(s)} {s}" for s in ("disabled", "expired") if states.count(s)
        )
        wrong = [f"open to other users: {', '.join(loose)}"] if loose else []
        if found and (port := ollama_open(self.gateway)):
            wrong.append(port)
        if wrong:
            return Check("clients", WARN, "; ".join([text, *wrong]))
        return Check("clients", OK if found else OFF, text)

    def privacy(self) -> Check:
        """Can the project classes be read, and what counts where they cannot?"""
        from llm_gate.agent import privacy_registry as reg
        from llm_gate.agent.cascade import CascadeConfig, cloud_allowed
        from llm_gate.knowledge.manifest import parse_entry

        cfg = CascadeConfig.from_config(self.agent.get("cascade"))
        cloud = cloud_allowed("unknown", cfg)
        unknown = f"`unknown`, which {'may go to Claude' if cloud else 'stays local'}"
        own = os.path.expanduser(os.path.expandvars(cfg.privacy_manifest))
        path = Path(own) if own else self.state / "corpus" / "manifest.jsonl"
        words, status, found = [], OK, bool(cfg.privacy_projects)
        try:
            lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            good = 0
            for line in lines:
                try:
                    d = json.loads(line)
                    good += isinstance(d, dict) and parse_entry(d) is not None
                except ValueError:
                    continue
            found = True
            words.append(f"{good} projects in the manifest")
            if good < len(lines):
                status = WARN
                words.append(f"{len(lines) - good} damaged line(s): those projects are {unknown}")
        except FileNotFoundError:
            sources = (self.rag.get("sources") or {}).values() if self.rag.get("enabled") else ()
            wanted = own or any(s and s.get("enabled") and s.get("manifest") for s in sources)
            status = WARN if wanted else OK
            words.append(f"no manifest{f' at {path}' if wanted else ''}")
        except UnicodeDecodeError:
            found, status = True, FAIL
            words.append(f"{path} is not UTF-8: the cascade stops on it")
        except OSError as exc:
            found, status = True, FAIL
            words.append(
                f"{path} cannot be read ({type(exc).__name__}): its projects are {unknown}"
            )
        try:
            chosen = reg.entries(self.state / "agent" / "privacy.jsonl")
            found = found or bool(chosen)
            words.append(f"{len(chosen)} in the registry")
        except reg.RegistryError:
            found, status = True, FAIL if status == FAIL else WARN
            words.append("the registry cannot be read: what could go to Claude is `private`")
        words.append(f"an unlisted project is {unknown}")
        return Check("privacy", OFF if status == OK and not found else status, "; ".join(words))

    def slots(self) -> Check:
        s = Slots()
        return Check("slots", OK, ", ".join(f"{n} {s.words(n)}" for n in self._slots()))

    def loop(self) -> Check:
        from llm_gate.loop import report
        from llm_gate.loop.settings import load_config
        from llm_gate.loop.store import Refused, Store

        cfg = load_config()
        store = Store(self.state / "loop").configure(cfg.machine_id, cfg.synced_paths)
        try:
            store.resolve_again()
        except Refused as exc:
            return Check("loop", FAIL, f"the promoted model: {report.REASONS[exc.code]}")
        s = store.serving()
        if s.get("unchecked") and store.in_use() != s["current"]:
            text = "a promotion was cut off; `llm-gate-loop run` or `rollback` ends it"
            return Check("loop", WARN, text)
        if s.get("rollback_pending"):
            return Check("loop", FAIL, report.REASONS["rollback_failed"])
        if why := store.misplaced(cfg.synced_paths):
            return Check("loop", WARN, f"its directory is not a place for private models ({why})")
        last = report.latest(store)
        if last is None:
            return Check("loop", WARN, "no night yet")
        age = (self.now() - datetime.fromisoformat(last["finished"])).total_seconds()
        if age < -3600:
            return Check("loop", WARN, "the last report is dated in the future: the clock moved")
        text = f"last night {_age(age)}" + ("" if last["ok"] else ", a step FAILED")
        state = (last["steps"].get("retrain") or {}).get("state")
        text += f", {report.STATES[state]}" if state in report.STATES else ""
        return Check("loop", OK if last["ok"] and age < 36 * 3600 else WARN, text)

    def _slots(self) -> list[str]:
        return sorted({*Slots().names(), *configured(self.mesh)})

    def all(self) -> list[Check]:
        self._sockets = on_demand_ports(self.run)
        checks: list[Callable[[], Check]] = [
            self.gate,
            self.chat,
            self.code,
            self.embed,
            self.index,
            self.eval,
            self.spend,
            self.disk,
            self.units,
            self.notices,
            self.listen,
            self.files,
            self.clients,
            self.privacy,
        ]
        if self._gates() or self.rag.get("peers"):
            checks.append(self.peers)
        if self._slots():
            checks.append(self.slots)
        if load("loop").get("enabled") is True:
            checks.append(self.loop)
        out = []
        for fn in checks:
            try:
                out.append(fn())
            except Exception as exc:  # noqa: BLE001 — one broken part must not hide the others
                out.append(Check(fn.__name__, FAIL, f"could not be checked ({type(exc).__name__})"))
        return out


def sentence(checks: Iterable[Check], lang: str) -> str:
    """What a voice assistant can say: all well, or which parts need the owner."""
    from llm_gate.i18n import msg

    bad = [c for c in checks if c.status in (WARN, FAIL)]
    if not bad:
        return msg("health.ok", lang)
    return msg("health.problem", lang, parts=", ".join(msg(f"health.{c.name}", lang) for c in bad))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="llm-gate health", description="Is the stack all right?")
    how = ap.add_mutually_exclusive_group()
    how.add_argument("--json", action="store_true", help="for a program")
    how.add_argument("--sentence", action="store_true", help="one sentence to say aloud")
    ap.add_argument("--lang", choices=["pl", "en"], help="of the sentence (default: the current)")
    a = ap.parse_args(argv)
    from llm_gate.agent.settings import GateSettings, agent_config, gate_token
    from llm_gate.owner.notify import current_language

    checks = Health(token=gate_token(GateSettings.from_config(agent_config()))).all()
    bad = any(c.status in (WARN, FAIL) for c in checks)
    if a.sentence:
        print(sentence(checks, a.lang or current_language()))
    elif a.json:
        print(json.dumps({"ok": not bad, "checks": [asdict(c) for c in checks]}, indent=1))
    else:
        for c in checks:
            print(f"{c.status.upper():4}  {c.name:8} {c.text}")
    return 1 if bad else 0


__all__ = [
    "FAIL",
    "OFF",
    "OK",
    "WARN",
    "Check",
    "Health",
    "main",
    "on_demand_ports",
    "sentence",
    "tcp_open",
]


if __name__ == "__main__":
    raise SystemExit(main())

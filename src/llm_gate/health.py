# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate health`` — is the whole stack all right, in about ten lines.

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
import json
import os
import shutil
import sqlite3
import subprocess
import urllib.error
import urllib.request
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from llm_gate.config import load
from llm_gate.paths import state_root
from llm_gate.slots import Slots, configured

OK, WARN, FAIL, OFF = "ok", "warn", "fail", "off"
PROBE_TIMEOUT_S = 3.0
_LOOPBACK = {"127.0.0.1", "::1", "localhost"}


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
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status)
    except urllib.error.HTTPError as exc:
        return int(exc.code)
    except (OSError, ValueError):
        return 0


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


def _age(seconds: float) -> str:
    if seconds < 5400:
        return f"{seconds / 60:.0f} min ago"
    return f"{seconds / 3600:.0f} h ago" if seconds < 172800 else f"{seconds / 86400:.0f} days ago"


class Health:
    """The checks. Everything that touches the machine can be injected."""

    def __init__(
        self,
        *,
        llm: Any = None,
        rag: Any = None,
        mesh: Any = None,
        state: Path | None = None,
        token: str = "",
        probe: Callable[..., int] = http_status,
        run: Callable[[list[str]], str] = _run,
        now: Callable[[], datetime] = datetime.now,
        environ: Mapping[str, str] | None = None,
        ismount: Callable[[str], bool] = os.path.ismount,
        free_bytes: Callable[[Path], int] = lambda p: shutil.disk_usage(p).free,
    ) -> None:
        self.llm = load("llm") if llm is None else llm
        self.rag = load("rag") if rag is None else rag
        if mesh is None:
            from llm_gate.mesh import Mesh

            mesh = Mesh.load()
        self.mesh = mesh
        self.state = state or state_root()
        self.token, self.probe, self.run, self.now = token, probe, run, now
        self.environ = os.environ if environ is None else environ
        self.ismount, self.free_bytes = ismount, free_bytes
        self.cfg: dict[str, Any] = dict(self.llm.get("health", {}) or {})
        self.gateway: dict[str, Any] = dict(self.llm.get("gateway", {}) or {})
        self._sockets: dict[int, str] | None = None

    # -- model servers ----------------------------------------------------------------
    def _server(self, category: str, name: str) -> tuple[str, str]:
        """(state, words) of one mesh model server: ok, away, down or unknown."""
        res = self.mesh.resource(category, name)
        if res is None or not res.url:
            return "unknown", "not in the mesh"
        path = "/api/version" if res.kind == "ollama" else "/v1/models"
        for url in (str(res.url), *(str(u) for u in res.attrs.get("fallback_urls") or ())):
            parts = urlsplit(url)
            if parts.hostname in _LOOPBACK and self._sockets and parts.port in self._sockets:
                unit = self._sockets[parts.port]
                state = self.run(["systemctl", "--user", "is-active", unit])
                return "ok", "loaded" if state == "active" else "on demand"
            if self.probe(url.rstrip("/") + path, timeout=PROBE_TIMEOUT_S) in (200, 401):
                return "ok", "up"
        # `reachable` = a machine that sleeps and travels.
        return ("away", "away") if res.attrs.get("when") == "reachable" else ("down", "DOWN")

    def _servers(self, name: str, category: str, names: Iterable[str]) -> Check:
        names = list(dict.fromkeys(names))
        if not names:
            return Check(name, OFF, "none configured")
        with ThreadPoolExecutor(max_workers=8) as ex:
            states = list(ex.map(lambda n: self._server(category, n), names))
        kinds = {s for s, _w in states}
        status = FAIL if "ok" not in kinds else WARN if kinds & {"down", "unknown"} else OK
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
        return self._servers("embed", cat, [r.name for r in self.mesh.resources(cat)])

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
        root = Path(self.environ.get("LLM_GATE_EVAL_DIR") or self.state / "eval")
        for path in sorted((root / "runs").glob("*.json"), reverse=True):
            try:
                d = json.loads(path.read_text(encoding="utf-8"))
                s = d["summary"]["all"]
                text = f"{d['arm']} passed {s['passed']} of {s['n']} on {d['started'][:10]}"
            except (OSError, ValueError, KeyError, TypeError):
                continue
            return Check("eval", OK, text)
        return Check("eval", OFF, "no run yet")

    def spend(self) -> Check:
        if not self.llm.get("budget"):
            return Check("spend", OFF, "no budget configured, nothing is metered")
        from llm_gate.routing.cloud_budget import OPENAI, CloudBudget

        b = CloudBudget.from_config(self.llm, path=self.state / "cloud-spend.jsonl")
        today, month = b.today_spent(), b.month_spent()
        text = f"${today:.2f} today, ${month:.2f} of ${b.monthly_usd:.0f} this month"
        n = b.today_count(OPENAI)
        return Check(
            "spend",
            WARN if month >= b.cap_to_date() else OK,
            text + (f", {n} OpenAI calls today (not priced)" if n else ""),
        )

    def disk(self) -> Check:
        gb = self.free_bytes(self.state) / 1e9
        gone = [str(m) for m in self.cfg.get("mounts") or [] if not self.ismount(str(m))]
        low = gb < float(self.cfg.get("min_free_gb", 20))
        text = f"{gb:.0f} GB free" + (f", NOT MOUNTED: {', '.join(gone)}" if gone else "")
        return Check("disk", FAIL if low else WARN if gone else OK, text)

    def units(self) -> Check:
        names = [str(u) for u in self.cfg.get("units") or []]
        if not names:
            return Check("units", OFF, "none listed (llm.yaml health.units)")
        states = self.run(["systemctl", "--user", "is-active", *names]).splitlines()
        states += ["unknown"] * (len(names) - len(states))
        bad = [f"{n} {s}" for n, s in zip(names, states, strict=False) if s != "active"]
        return Check(
            "units", FAIL if bad else OK, ", ".join(bad) if bad else f"{len(names)} running"
        )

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

    def slots(self) -> Check:
        s = Slots()
        return Check("slots", OK, ", ".join(f"{n} {s.words(n)}" for n in self._slots()))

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
        ]
        if self._slots():
            checks.append(self.slots)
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


__all__ = ["FAIL", "OFF", "OK", "WARN", "Check", "Health", "main", "on_demand_ports", "sentence"]


if __name__ == "__main__":
    raise SystemExit(main())

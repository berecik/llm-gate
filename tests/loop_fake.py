# SPDX-License-Identifier: AGPL-3.0-or-later
"""A made-up site for the loop's tests: a trainer, a model server and the promote and
rollback commands, all one small script. What each does next is in ``ctl/<what>``."""

from __future__ import annotations

import json
import socket
import sys
from collections.abc import Callable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from llm_gate.dataset.example import Example
from llm_gate.loop.decide import Item, Repeat
from llm_gate.loop.night import Ended, Night, NotNow
from llm_gate.loop.settings import LoopConfig, config_from

SCRIPT = r"""
import http.server, json, os, pathlib, signal, sys, time
ctl, what, rest = pathlib.Path(sys.argv[1]), sys.argv[2], sys.argv[3:]
a = dict(zip(rest[::2], rest[1::2]))
with (ctl / "calls").open("a") as f:
    f.write(json.dumps([what, a, sorted(k for k in os.environ if "TOKEN" in k or "LOOP" in k)]) + "\n")
do = (ctl / what).read_text() if (ctl / what).exists() else ""
print("words about", ctl)
if do.startswith("exit"):
    sys.exit(int(do.split()[1]))
if do == "stubborn":
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
if do in ("stubborn", "sleep"):
    (ctl / "started").write_text(str(os.getpid()))
    time.sleep(60)
if do == "polite":
    (ctl / "started").write_text("")
    while not os.path.exists(os.environ["LLM_GATE_SLOT_YIELD_FILE"]):
        time.sleep(0.02)
    sys.exit(4)
if what == "train":
    out = pathlib.Path(a["--out"])
    (out / "adapter").mkdir(exist_ok=True)
    (out / "adapter" / "weights.bin").write_text("weights")
    answer = {"artifact": "adapter", "base": str(ctl), "finished": True}
    answer.update(json.loads(do or "{}"))
    print(json.dumps(answer), flush=True)
if what == "serve":
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({"data": [{"id": a["--name"]}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        def log_message(self, *_): pass
    http.server.HTTPServer.allow_reuse_address = True
    http.server.HTTPServer(("127.0.0.1", int(a["--port"])), H).serve_forever()
"""


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class FakeSite:
    def __init__(self, root: Path) -> None:
        self.ctl = root / "ctl"
        self.ctl.mkdir(parents=True)
        (self.ctl / "site.py").write_text(SCRIPT)

    def raw(self, **over: Any) -> dict[str, Any]:
        """A ``loop.yaml`` with everything on."""
        me = [sys.executable, str(self.ctl / "site.py"), str(self.ctl)]
        doc: dict[str, Any] = {
            "enabled": True,
            "steps": {"index": "off", "usage": False},
            "retrain": {"enabled": True, "min_new_examples": 2},
            "window": {"grace_s": 1},
            "commands": {w: [*me, w] for w in ("train", "serve", "promote", "rollback")},
            "serve": {"port": free_port(), "live_model": "gate-code", "ready_s": 20},
            "eval": {"taskset": "t", "repeats": 1},
            "promote": True,
        }
        for k, v in over.items():
            doc[k] = {**doc[k], **v} if isinstance(v, dict) and k in doc else v
        return doc

    def config(self, **over: Any) -> LoopConfig:
        return config_from(self.raw(**over))

    def next(self, what: str, do: str) -> None:
        (self.ctl / what).write_text(do)

    def calls(self, what: str = "") -> list[Any]:
        try:
            rows = [json.loads(x) for x in (self.ctl / "calls").read_text().splitlines()]
        except OSError:
            return []
        return [r for r in rows if not what or r[0] == what]


def repeat(passed: int, of: int = 40, **kw: Any) -> dict[str, Item]:
    """``passed`` of ``of`` test-based tasks done, two well-formed calls each."""
    return {f"t{i}": Item(float(i < passed), calls=2, **kw) for i in range(of)}


class FakeEvaluator:
    """Scores by model; kept in the repeat's folder as the real one does."""

    def __init__(self, port: int, scores: Mapping[str, Callable[[int], Repeat]]) -> None:
        self.port, self.scores = port, scores
        self.measured: list[tuple[str, int]] = []
        self.pause = 0  # this many measurements are cut off first
        self.print = "f"

    def fingerprint(self, seed: int) -> str:
        return f"{self.print}{seed}"

    def result(self, directory: Path) -> Repeat | None:
        if not (directory / "done").exists():
            return None
        arm = "current" if directory.parent.name == "base" else "candidate"
        return self.scores[arm](int(directory.name[1:]))

    def measure(
        self, night: Night, directory: Path, repeat: int, seed: int, broken: Callable[[], str]
    ) -> None:
        assert not broken()
        self.measured.append((directory.parent.name, repeat))
        if self.pause:
            self.pause -= 1
            raise NotNow("eval_paused")
        (directory / "done").write_text("")


def write_dataset(at: Path, n: int, lock_id: str, name: str = "Acme") -> None:
    """A dataset version as ``llm-gate-dataset build`` leaves it, as far as the loop reads it."""
    at.mkdir(parents=True)
    rows = [
        Example("question", name, "en", [{"role": "user", "content": f"q{i}"}]) for i in range(n)
    ]
    (at / "train.jsonl").write_text("".join(json.dumps(e.to_json(3.5)) + "\n" for e in rows))
    (at / "validation.jsonl").write_text("")
    version = {
        "name": at.name,
        "lock_id": lock_id,
        "code": "c",
        "config": "c",
        "projects": {name: {}},
        "models": [],
        "stats": {"examples": n, "kinds": {"transcript": {"tokens": 0}}},
    }
    (at / "version.json").write_text(json.dumps(version))


def write_lock(state: Path, cutoff: str = "2026-01-01T00:00:00+00:00") -> str:
    from llm_gate.eval import lock

    held = lock.HeldOutLock(cutoff, (), datetime.now(UTC).isoformat(), "x")
    (state / "eval").mkdir(parents=True, exist_ok=True)
    lock.write_lock(state / "eval" / "heldout.lock.json", held, overwrite=True)
    return held.lock_id


__all__ = ["Ended", "FakeEvaluator", "FakeSite", "free_port", "repeat", "write_dataset"]

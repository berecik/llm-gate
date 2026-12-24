# SPDX-License-Identifier: AGPL-3.0-or-later
"""One retrain: dataset, training, seal, measurement, decision, promotion.

Every step can be cut off at any point and is done again, or gone on with, the next
night: the state in ``cycle.json`` changes only after a step's result is on disk.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from llm_gate.agent import gate
from llm_gate.dataset import private
from llm_gate.loop.decide import PROMOTE, Repeat, decide, hopeless, incomplete
from llm_gate.loop.evaluator import Evaluator, Harness
from llm_gate.loop.night import NOT_NOW, Failed, Night, NotNow
from llm_gate.loop.settings import LoopConfig
from llm_gate.loop.store import Cycle, Refused, Store
from llm_gate.slots import Held, SlotBusy

SAVED = 4  # the trainer was cut off and can go on
MAX_FAILURES = 3
COMMAND_S = 300.0
CLOCK_SLACK = timedelta(hours=1)
COMPARED = ("live", "kept", "would_promote")  # cycles that got an answer
BASE = "base"  # the name of the untuned model's measurements


def live_gate() -> tuple[str, str]:
    """This machine's gate and its token."""
    from llm_gate.agent.settings import GateSettings, agent_config, gate_token
    from llm_gate.config import load

    port = int((load("llm").get("gateway") or {}).get("port", 18100))
    return f"http://127.0.0.1:{port}", gate_token(GateSettings.from_config(agent_config()))


def marked_private(model: str) -> bool:
    """Does the running gate treat ``model`` as tuned on private material?"""
    url, token = live_gate()
    return model in gate.probe(url, token, 10.0).private


def calls_a_tool(model: str) -> bool:
    """Does the live model answer through the gate, with a well-formed tool call?"""
    url, token = live_gate()
    tool = {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    }
    ask = "Call the tool read_file for the file README.md. Do not answer in text."
    body = {
        "model": model,
        "messages": [{"role": "user", "content": ask}],
        "tools": [tool],
        "temperature": 0,
        "max_tokens": 1000,
    }
    req = urllib.request.Request(
        url + "/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {token}"},
    )
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
            req, timeout=COMMAND_S
        ) as r:
            said = json.loads(r.read())["choices"][0]["message"]
        call = said["tool_calls"][0]["function"]
        return bool(call["name"] == "read_file" and "path" in json.loads(call["arguments"]))
    except (OSError, ValueError, LookupError, TypeError):
        return False


def order(repeats: int) -> list[tuple[str, int]]:
    """Both models in turn, each first in every other pair: a server that slows down
    or a machine that gets busy hits both alike."""
    out: list[tuple[str, int]] = []
    for r in range(1, repeats + 1):
        pair = [("candidate", r), ("current", r)]
        out += pair if r % 2 else pair[::-1]
    return out


class Retrain:
    def __init__(
        self,
        cfg: LoopConfig,
        store: Store,
        night: Night,
        *,
        evaluator: Evaluator | None = None,
        is_private: Callable[[str], bool] = marked_private,
        live_check: Callable[[str], bool] = calls_a_tool,
        say: Callable[[str, str], None] = lambda _state, _reason: None,
        now: Callable[[], datetime] = datetime.now,
    ) -> None:
        self.cfg, self.store, self.night = cfg, store, night
        self.evaluator = evaluator or Harness(cfg)
        self.is_private, self.live_check = is_private, live_check
        self.say, self.now = say, now

    # -- when ----------------------------------------------------------------------------
    def due(self) -> bool:
        """Is it time for a new cycle? Half a day early counts: a nightly timer does
        not start at the same second."""
        done = [x for x in self.store.finished() if not self._in_future(x)]
        if not done:
            return True
        age = self.now() - datetime.fromisoformat(done[-1].started)
        return age > timedelta(days=self.cfg.every_days) - timedelta(hours=12)

    def _in_future(self, c: Cycle) -> bool:
        return datetime.fromisoformat(c.started) > self.now() + CLOCK_SLACK

    def clock_moved(self) -> bool:
        """Is a cycle dated in the future? It does not say when the next one is due."""
        return any(map(self._in_future, self.store.finished()))

    # -- one night -------------------------------------------------------------------------
    def go(self) -> Cycle | None:
        """Take the cycle as far as this night allows; None = none is due. Raises
        :class:`NotNow` and :class:`Failed`; the cycle is then saved for next time,
        or given up."""
        c = self.store.cycle()
        if c is None:
            if not self.due():
                return None
            c = self.store.new_cycle(self.now())
            self.say("dataset", "")
        self.night.cycle = c.id
        try:
            self._steps(c)
        except Failed as exc:
            c.failures += 1
            if c.finished:
                pass
            elif c.state != "promoting" and c.failures >= MAX_FAILURES:
                self._finish(c, "abandoned", exc.code)
            else:
                self.store.save(c)
            raise
        return c

    def _to(self, c: Cycle, state: str) -> None:
        c.state, c.failures = state, 0
        self.store.save(c)
        self.say(state, "")

    def _finish(self, c: Cycle, state: str, reason: str) -> None:
        self.store.finish(c, state, reason, self.now())
        self.say(state, reason)

    def _steps(self, c: Cycle) -> None:
        if c.state == "dataset":
            self.dataset(c)
        if c.state in ("training", "evaluating"):
            if self._lock_moved(c):
                return self._finish(c, "abandoned", "lock_moved")
            if c.nights >= self.cfg.max_nights:
                return self._finish(c, "abandoned", "too_many_nights")
            with self._gpu():
                c.nights += 1
                self.store.save(c)
                if c.state == "training":
                    self.train(c)
                if c.state == "evaluating":
                    self.evaluate(c)
        if c.state == "decided":
            self.settle(c)
        if c.state == "promoting":
            if not self.cfg.promote:
                return self.take_back(c, "promote_off")
            self.promote(c)

    @contextmanager
    def _gpu(self) -> Iterator[None]:
        cfg, night = self.cfg, self.night
        night.check()
        held = None
        if cfg.slot:
            held = Held(
                cfg.slot,
                "llm-gate-loop",
                purpose="retrain",
                wait_s=cfg.slot_wait_s,
                stop=lambda: bool(night.stop()),
            )
        try:
            with night.gpu(held):
                yield
        except SlotBusy as exc:
            raise NotNow(night.stop() or "slot_busy") from exc

    # -- the dataset ---------------------------------------------------------------------
    def dataset(self, c: Cycle) -> None:
        from llm_gate.dataset import build
        from llm_gate.dataset.settings import load_config

        path = Path(self.cfg.dataset_config).expanduser() if self.cfg.dataset_config else None
        try:
            dcfg = load_config(path)
        except (OSError, ValueError) as exc:
            raise Failed("dataset_config") from exc
        name = f"loop-{c.id}"
        at = dcfg.datasets / name
        if not at.exists():
            argv = [sys.executable, "-m", "llm_gate.dataset", "build", "--name", name]
            argv += ["--config", str(path)] if path else []
            # llm-gate's own command: it may need the gate's token.
            done = self.night.run(argv, "dataset", env=dict(os.environ))
            if done.stopped:
                raise NotNow(done.stopped)
            if done.code == 3:
                raise NotNow("model_busy")
            if done.code != 0 or not at.exists():
                raise Failed("dataset_failed", done.code)
        try:
            version = json.loads((at / "version.json").read_text("utf-8"))
            examples = int(version["stats"]["examples"])
            last = next(
                (
                    dcfg.datasets / str(x.dataset["name"])
                    for x in reversed(self.store.finished())
                    if x.state in COMPARED and (dcfg.datasets / str(x.dataset["name"])).is_dir()
                ),
                None,
            )
            new = len(build.changes(last, at)["added"]) if last else examples
            c.dataset = {
                "name": name,
                "path": str(at),
                "examples": examples,
                "new": new,
                "lock_id": version["lock_id"],
                "class": dataset_class(version, _rows(dcfg)),
            }
        except (OSError, ValueError, LookupError, TypeError) as exc:
            raise Failed("dataset_failed") from exc
        if new < self.cfg.min_new_examples:
            shutil.rmtree(at, ignore_errors=True)  # this loop's own, and nothing uses it
            return self._finish(c, "skipped", "nothing_new")
        self._to(c, "training")

    def _lock_moved(self, c: Cycle) -> bool:
        from llm_gate.eval.lock import load_lock
        from llm_gate.eval.settings import eval_dir

        try:
            return load_lock(eval_dir() / "heldout.lock.json").lock_id != str(c.dataset["lock_id"])
        except (OSError, ValueError, LookupError) as exc:
            raise Failed("no_lock") from exc

    # -- training --------------------------------------------------------------------------
    def train(self, c: Cycle) -> None:
        work, files = self.store.work(c.id), self.store.model(c.id) / "files"
        if files.is_symlink():  # left by an attempt that was refused
            files.unlink()
        for d in (work, files.parent, files):
            private.make_dir(d)
        argv = [
            *self.cfg.commands["train"],
            *("--dataset", str(c.dataset["path"]), "--work", str(work), "--out", str(files)),
        ]
        done = self.night.run(argv, "train", saves=True)
        if done.code != 0:
            if done.stopped:
                raise NotNow(done.stopped)
            if done.code in (NOT_NOW, SAVED):
                raise NotNow("trainer_not_now" if done.code == NOT_NOW else "trainer_saved")
            raise Failed("trainer_failed", done.code)
        try:
            said = json.loads(done.last_line)
            finished, artifact = said["finished"] is True, str(said["artifact"])
            base = str(said.get("base") or "")
        except (ValueError, LookupError, TypeError) as exc:
            raise Failed("trainer_answer") from exc
        if not finished:
            raise NotNow(done.stopped or "trainer_saved")
        try:
            self.store.seal(c, artifact, base, self.now())
        except Refused as exc:
            raise Failed(exc.code) from exc
        shutil.rmtree(work, ignore_errors=True)
        self._to(c, "evaluating")

    # -- measurement -------------------------------------------------------------------------
    def evaluate(self, c: Cycle) -> None:
        serving = self.store.serving()
        seed = 1000 * int(serving["generation"]) + 1  # new tasks' luck after every change
        c.measured = self.evaluator.fingerprint(seed)
        self.store.save(c)
        try:
            artifacts = {
                "candidate": self.store.artifact(c.id),
                "current": self.store.resolve(),
            }
        except Refused as exc:
            raise Failed(exc.code) from exc
        root = self.store.root / "runs" / c.measured
        names = {"candidate": c.id, "current": self.store.in_use() or BASE}
        got: dict[str, dict[int, Repeat]] = {"candidate": {}, "current": {}}

        def place(arm: str, repeat: int) -> Path:
            return root / str(names[arm]) / f"r{repeat}"

        def finished(arm: str, repeat: int) -> Repeat | None:
            """None = to be measured; one that lost too much is measured again."""
            have = self.evaluator.result(place(arm, repeat))
            if have is not None and incomplete(have, self.cfg.rule):
                shutil.rmtree(place(arm, repeat))
                return None
            return have

        todo = order(self.cfg.repeats)
        while todo:
            arm = todo[0][0]
            batch = []
            while todo and todo[0][0] == arm:
                batch.append(todo.pop(0)[1])
            missing = []
            for r in batch:
                if (have := finished(arm, r)) is not None:
                    got[arm][r] = have
                else:
                    missing.append(r)
            if missing:
                with self.served(artifacts[arm]) as gone:
                    for r in missing:
                        self.night.check()
                        for d in (root, root / str(names[arm]), place(arm, r)):
                            private.make_dir(d)
                        self.evaluator.measure(self.night, place(arm, r), r, seed, gone)
                        if self.evaluator.result(place(arm, r)) is None:
                            raise Failed("eval_failed")
                        if (found := finished(arm, r)) is None:
                            raise Failed("too_many_lost")
                        got[arm][r] = found
            first = got["candidate"].get(1), got["current"].get(1)
            if first[0] and first[1] and hopeless(first[0], first[1], self.cfg.rule):
                break
        both = sorted(got["candidate"].keys() & got["current"].keys())
        result = decide(
            [got["candidate"][r] for r in both],
            [got["current"][r] for r in both],
            self.cfg.rule,
        )
        verdict = (
            result.verdict if result.verdict != PROMOTE or len(both) == self.cfg.repeats else "keep"
        )
        self.store.record_decision(c.id, verdict, result.to_json())
        c.decision = result.to_json() | {"verdict": verdict}
        self._to(c, "decided")

    @contextmanager
    def served(self, artifact: Path | None) -> Iterator[Callable[[], str]]:
        """The model server on the spare port, while the block runs. Gives a function
        that says ``server_gone`` once it is."""
        cfg, night = self.cfg, self.night
        url = f"http://127.0.0.1:{cfg.port}"
        if _listens(cfg.port):
            raise Failed("port_busy")
        argv = [
            *cfg.commands["serve"],
            *("--artifact", str(artifact) if artifact else "none"),
            *("--port", str(cfg.port), "--name", cfg.name),
        ]
        p = night.start(argv, "serve", night.env())
        try:
            began = time.monotonic()
            while cfg.name not in (gate.probe(url, "", 5.0).names or ()):
                night.check()
                if p.poll() is not None:
                    if p.code == NOT_NOW:
                        raise NotNow("server_not_now")
                    raise Failed("server_failed", p.code)
                if time.monotonic() - began > cfg.ready_s:
                    raise Failed("server_not_ready")
                time.sleep(night.poll_s)
            yield lambda: "server_gone" if p.poll() is not None else ""
        finally:
            p.end("done")

    # -- the decision ------------------------------------------------------------------------
    def settle(self, c: Cycle) -> None:
        if c.decision["verdict"] != PROMOTE:
            return self._finish(c, "kept", str(c.decision["reason"]))
        if not self.cfg.promote:
            return self._finish(c, "would_promote", "promote_off")
        if not self.may_go_live(c.id):
            return self._finish(c, "would_promote", "not_marked_private")
        if not self.store.compared_with_current(c.id):
            return self._finish(c, "would_promote", "compared_with_another")
        self.night.check()  # not in the morning: then the next night
        self._to(c, "promoting")

    def may_go_live(self, cid: str) -> bool:
        """A model that saw private material needs a gate that keeps its work local."""
        return self.store.model_class(cid) == "shareable" or self.is_private(self.cfg.live_model)

    def promote(self, c: Cycle) -> None:
        """Put the model into use, check it live, and take it back when that fails.
        After a power cut the same call finishes, or undoes, what was begun."""
        if c.before is None:
            c.before = self.store.serving()
            self.store.save(c)
        why = c.undo
        if not why:
            with self.store.going_live():
                why = self._put_live(c, c.before["current"])
            if not why:
                return self._finish(c, "live", "better")
        self.take_back(c, why)
        if c.state == "abandoned":
            raise Failed(c.undo)

    def take_back(self, c: Cycle, why: str) -> None:
        """Back to what was in use before the promotion ``c`` began. When the rollback
        command fails, the next night, or a person, tries again."""
        if c.before is not None:
            c.undo = c.undo or why
            self.store.save(c)
            if self.store.serving() != c.before:
                self.store.restore(c.before)
            self.command("rollback", self._artifact_or_base(c.before["current"]))
        c.undo = c.undo or why
        # Switched off is no word against the model: a person can still promote it.
        self._finish(c, "would_promote" if c.undo == "promote_off" else "abandoned", c.undo)

    def recover(self) -> None:
        """What must not wait for the window: a rollback whose command failed, and a
        promotion that was cut off before promoting was switched off."""
        if self.store.serving().get("rollback_pending"):
            self.roll_back()
        c = self.store.cycle()
        if c and c.state == "promoting" and not (self.cfg.promote and self.cfg.retrain):
            self.night.cycle = c.id
            self.take_back(c, "promote_off")

    def _put_live(self, c: Cycle, old: str | None) -> str:
        """``""`` = the model is live and passed its check; else why not."""
        try:
            artifact = self.store.promotable(c.id)
        except Refused as exc:
            return exc.code
        if not self.may_go_live(c.id):
            return "not_marked_private"
        s = self.store.serving()
        if s["current"] != c.id:
            self.store.serve(c.id, old, "unchecked")
        elif not s.get("unchecked"):
            return ""  # cut off after the check
        try:
            self.command("promote", artifact, self._artifact_or_base(old))
        except Failed as exc:
            return exc.code
        if not self.live_check(self.cfg.live_model):
            return "live_check_failed"
        self.store.settled()
        return ""

    def _artifact_or_base(self, cid: str | None) -> Path | None:
        try:
            return self.store.promotable(cid) if cid else None
        except Refused:
            return None

    def command(self, name: str, artifact: Path | None, previous: Path | None = None) -> None:
        """The site's ``promote`` or ``rollback``. A night's end does not cut it off."""
        if not self.cfg.commands[name]:
            raise Failed(f"{name}_failed")
        argv = [*self.cfg.commands[name], "--artifact", str(artifact or "none")]
        if name == "promote":
            argv += ["--previous", str(previous or "none")]
        done = self.night.run(argv, name, timeout=COMMAND_S, until_stop=False)
        if done.code != 0 or done.stopped:
            raise Failed(f"{name}_failed", done.code)

    # -- by hand ----------------------------------------------------------------------------
    def roll_back(self) -> str | None:
        """Back to the previous model; None = the base model. A second call goes on to
        the base model, never forward again. When the command failed, or was cut off,
        the next call only repeats it."""
        s = self.store.serving()
        target: str | None = s["current"]
        if not s.get("rollback_pending"):
            target = s["previous"] if self._artifact_or_base(s["previous"]) else None
            self.store.serve(target, None, "rollback_pending")
        self.command("rollback", self._artifact_or_base(target))
        self.store.settled()
        return target


def _listens(port: int) -> bool:
    import socket

    with socket.socket() as s:
        s.settimeout(1.0)
        return s.connect_ex(("127.0.0.1", port)) == 0


def _rows(dcfg: Any) -> list[dict[str, Any]]:
    from llm_gate.dataset.sources import load_rows

    return load_rows(dcfg)


def dataset_class(version: Mapping[str, Any], rows: list[dict[str, Any]]) -> str:
    """``shareable`` only when everything in the dataset is the owner's own, already
    cleared for a cloud model, and written by neither a session nor a model."""
    by_id = {str(r.get("id")): r for r in rows}
    used = [by_id.get(str(p), {}) for p in version["projects"]]
    clear = all(r.get("class") == "own" and r.get("rag") in ("yes", True) for r in used)
    kinds = version["stats"]["kinds"]
    sessions = (kinds.get("transcript") or {}).get("tokens", 1)
    return "shareable" if used and clear and not sessions and not version["models"] else "private"

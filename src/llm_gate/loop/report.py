# SPDX-License-Identifier: AGPL-3.0-or-later
"""The morning report, the event file and the one notice of a night.

They are made of numbers and of the words in this file only. Whatever a step says
in its own words (a path, a project, an error message) stays in the private logs.
"""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

from llm_gate.dataset import private
from llm_gate.loop.decide import Decision, sentence
from llm_gate.loop.store import Store, read_json, write_json

#: What a report can say, by code. Anything else is reported as ``error``.
REASONS = {
    # not tonight
    "window": "the night's window ended; it goes on next time",
    "person": "a person needed the GPU; it goes on next time",
    "slot_lost": "the GPU slot was lost; it goes on next time",
    "slot_busy": "the GPU slot was taken by another job",
    "signal": "the run was stopped; it goes on next time",
    "outside_window": "it was started outside its window",
    "model_busy": "the local model for the dataset was busy",
    "trainer_not_now": "the trainer said: not now",
    "trainer_saved": "the trainer saved its state and goes on next time",
    "server_not_now": "the model server said: not now",
    "eval_paused": "the measurement was paused and goes on next time",
    "tune_no_vectors": (
        "skipped: not every test question could be embedded; the weights are unchanged, "
        "and it is tried again the next night"
    ),
    "not_due": "no training is due",
    # the end of a cycle
    "nothing_new": "too few new examples to train on",
    "lock_moved": "the held-out lock changed since the dataset was built, so the cycle was given up",
    "too_many_nights": "the cycle took more nights than allowed and was given up",
    "by_person": "the cycle was given up by hand",
    "promote_off": "would promote; promoting is switched off (loop.yaml promote)",
    "taken_back": "the promotion was taken back by hand; the earlier model is back",
    "not_marked_private": (
        "would promote; but the running gate does not mark the live model private_weights"
    ),
    "compared_with_another": "would promote; but the current model changed since the comparison",
    # failures
    "dataset_config": "the dataset configuration cannot be read",
    "dataset_failed": "the dataset could not be built",
    "no_lock": "the held-out lock cannot be read",
    "no_taskset": "the task set cannot be read",
    "cannot_start": "a command could not be started",
    "trainer_failed": "the trainer failed",
    "trainer_answer": "the trainer's last line is not the answer the contract asks for",
    "no_artifact": "the trainer named no artifact inside its output folder",
    "link_in_files": "the model's folder is, or holds, a symbolic link",
    "misplaced": "the model lies in a git repository or in a folder of synced_paths",
    "open_directory": "the model's folder belongs to, or is open to, another user",
    "no_machine_id": (
        "this machine has no machine id of its own to seal a model with (loop.yaml machine_id)"
    ),
    "port_busy": "the port for the model under test is in use",
    "server_failed": "the server of the model under test ended before it was ready",
    "server_not_ready": "the server of the model under test was not ready in time",
    "server_gone": "the server of the model under test ended during the measurement",
    "eval_failed": "the measurement failed",
    "too_many_lost": "the server or the harness lost too many attempts; it is measured again",
    "promote_failed": "the promote command failed; the earlier model is back",
    "live_check_failed": "the new model did not answer with a tool call; the earlier one is back",
    "rollback_failed": "THE ROLLBACK COMMAND FAILED: check which model is served",
    "no_seal": "the model has no seal",
    "other_machine": "the model was sealed on another machine",
    "changed_files": "the model's files are not the sealed ones",
    "not_decided": "there is no decision to promote this model",
    "no_record": "the record of the served model cannot be read",
    "command_failed": "the command failed",
    "index_old": "the last full index run is too old, or failed",
    "timeout": "it took too long and was stopped",
    "clock_moved": "a recorded date lies in the future: the clock was moved; it was left out",
    "error": "an unexpected error; see the private log",
}

STATES = {
    "dataset": "building the dataset",
    "training": "training",
    "evaluating": "measuring",
    "decided": "decided",
    "promoting": "being put into use",
    "live": "the new model is in use",
    "kept": "the current model stays",
    "would_promote": "the new model is better and waits for you",
    "skipped": "nothing new",
    "abandoned": "given up",
}


def code(text: str) -> str:
    return text if text in REASONS else "error" if text else ""


def decision_sentence(d: Mapping[str, Any]) -> str:
    known = {k: v for k, v in d.items() if k in Decision.__dataclass_fields__}
    return sentence(Decision(**known))


def usage(directory: Path, names: set[str], now: datetime, days: int = 7) -> dict[str, Any]:
    """The last ``days`` full days and today, by model; a name the configuration does
    not have now becomes ``other``."""
    out: dict[str, dict[str, float]] = {}
    for back in range(days + 1):
        path = directory / f"{now - timedelta(days=back):%Y-%m-%d}.jsonl"
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            try:
                r = json.loads(line)
                name = r["model"] if r["model"] in names else "other"
                m = out.setdefault(name, dict.fromkeys(_USAGE, 0))
                m["requests"] += 1
                m["failed"] += int(r["status"]) >= 400
                m["seconds"] += float(r["seconds"])
                for k in ("completion_tokens", "tool_calls"):
                    m[k] += int(r.get(k) or 0)
            except (ValueError, LookupError, TypeError):
                continue
    return {k: {x: round(y) for x, y in v.items()} for k, v in sorted(out.items())}


_USAGE = ("requests", "failed", "seconds", "completion_tokens", "tool_calls")


def render(doc: Mapping[str, Any]) -> str:
    out = [f"# Night of {doc['date']}", "", "All right." if doc["ok"] else "**Needs a look.**", ""]
    for name, step in doc["steps"].items():
        if name == "usage":
            if not step["models"]:
                out.append("- **usage**: nothing recorded in the last 7 days")
            for model, n in step["models"].items():
                out.append(
                    f"- **usage** {model}: {n['requests']} requests in 7 days "
                    f"({n['failed']} failed), {n['tool_calls']} tool calls, "
                    f"{n['completion_tokens']} tokens written"
                )
            continue
        words = step["status"]
        if step.get("state"):
            words += f", {STATES[step['state']]}"
        if step.get("reason") in REASONS:
            words += f": {REASONS[step['reason']]}"
        if step.get("exit") is not None:
            words += f" (exit {step['exit']})"
        out.append(f"- **{name}**: {words}")
        if step.get("note") in REASONS:
            out.append(f"  - {REASONS[step['note']]}")
        if step.get("nights"):
            out.append(f"  - nights so far: {step['nights']}")
        if "examples" in step:
            out.append(f"  - examples: {step['examples']}, new: {step['new']}")
        if step.get("decision"):
            out.append(f"  - {decision_sentence(step['decision'])}")
    return "\n".join(out) + "\n"


class Reporter:
    def __init__(self, store: Store, now: datetime, keep_days: int) -> None:
        self.store, self.day, self.keep_days = store, f"{now:%Y-%m-%d}", keep_days
        self.started = now

    def event(self, what: str, state: str = "", reason: str = "") -> None:
        row = {"at": datetime.now().isoformat(timespec="seconds"), "what": what}
        if state in STATES:
            row["state"] = state
        if reason:
            row["reason"] = reason if reason in REASONS or reason in _DECIDED else "error"
        fd = os.open(
            self.store.root / "events.jsonl", os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600
        )
        with os.fdopen(fd, "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")

    def write(self, steps: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
        doc = {
            "format": 1,
            "date": self.day,
            "started": self.started.isoformat(timespec="seconds"),
            "finished": datetime.now().isoformat(timespec="seconds"),
            "ok": all(s.get("status") != "failed" for s in steps.values()),
            "steps": dict(steps),
        }
        at = self.store.root / "reports" / f"{self.day}.json"
        write_json(at, doc)
        private.write_text(at.with_suffix(".md"), render(doc))
        self._prune()
        return doc

    def _prune(self) -> None:
        import shutil

        oldest = (self.started - timedelta(days=self.keep_days)).timestamp()
        for d in ("reports", "logs", "runs"):
            for p in (self.store.root / d).iterdir():
                if p.name == "CACHEDIR.TAG" or p.stat().st_mtime >= oldest:
                    continue
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    p.unlink(missing_ok=True)


_DECIDED = (
    *("better", "worse", "too_small", "cannot_tell", "tool_calls"),
    *("not_comparable", "incomplete"),
)


def latest(store: Store) -> dict[str, Any] | None:
    """The last report; one dated in the future (the clock was moved) only when there
    is no other."""
    found = sorted((store.root / "reports").glob("*.json"), reverse=True)
    tomorrow = f"{datetime.now() + timedelta(days=1):%Y-%m-%d}"
    for p in sorted(found, key=lambda p: p.stem > tomorrow):
        if isinstance(d := read_json(p), dict):
            return d
    return None


def notice(doc: Mapping[str, Any]) -> str:
    """The phrase for this night (phrases.yaml ``loop.*``); ``""`` = nothing to say."""
    if not doc["ok"]:
        return "loop.failed"
    state = (doc["steps"].get("retrain") or {}).get("state")
    return {
        "live": "loop.live",
        "would_promote": "loop.would_promote",
        "kept": "loop.kept",
    }.get(str(state), "")

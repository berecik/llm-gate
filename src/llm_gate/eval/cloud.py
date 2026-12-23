# SPDX-License-Identifier: AGPL-3.0-or-later
"""The cloud reference arm: the same tasks answered by Claude, through a gate
route (``llm.yaml gateway.cloud_models``) that records every call in the spend
ledger. Off unless ``agent.yaml eval.cloud`` names the route and a cap.

* Only tasks from repositories whose privacy class is ``shareable`` are run;
  the others are left out and counted in the result file.
* Before a run its cost is estimated from an earlier local run of the same tasks;
  no such run, or an estimate over the cap, and nothing starts.
* During a run the gate checks the ledger before every call, and
  :class:`CloudGateway` adds up what the gate reports and sends what is left of
  the cap with each call, so the gate refuses one that could pass it. A failed
  call with no reported cost counts at that limit. At the cap, on any error
  of the route, or when an answer does not say what it cost, the run stops and
  is marked incomplete: those tasks are not scored as failures of the model.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llm_gate.eval import agent
from llm_gate.eval.repos import RepoSpec

#: the arm's sampling fields the route does not pass on (Claude rejects them)
IGNORED_SAMPLING = ("temperature", "top_p", "seed")


class CloudStop(Exception):
    """The run must end here (money, or the route does not answer)."""


@dataclass(frozen=True)
class CloudArm:
    """What a cloud run may do: its cap, estimate, and the repositories (ids)."""

    max_usd: float
    estimate_usd: float
    shareable: frozenset[str]


class CloudGateway(agent.Gateway):
    """The gate's client for one cloud run: allows the cloud, counts dollars."""

    cloud_header = "allow"

    def __init__(self, base_url: str, token: str | None = None, *, max_usd: float) -> None:
        super().__init__(base_url, token)
        self.max_usd = max_usd
        self.spent_usd = 0.0
        self.largest_usd = 0.0
        self.unsettled = False  # spent_usd holds an upper bound for a failed call
        self.upstream = ""

    def chat(self, body: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
        # The next call is taken to cost as much as the dearest one so far.
        if self.spent_usd + self.largest_usd >= self.max_usd:
            raise CloudStop(f"${self.spent_usd:.2f} of ${self.max_usd:.2f} spent")
        # Rounded down: the gate must never read more than what is left.
        self.limit_usd = math.floor((self.max_usd - self.spent_usd) * 1e6) / 1e6
        try:
            resp, headers = super().chat(body)
        except (agent.ModelError, ValueError) as exc:
            self._count_failed(getattr(exc, "cost_usd", None))
            raise CloudStop(f"the cloud route failed: {exc}") from exc
        self.upstream = headers.get("x-llm-gate-upstream", "")
        try:
            usd = float(headers["x-llm-gate-cost-usd"])
        except (KeyError, ValueError):
            self._count_failed(None)
            raise CloudStop("the gate did not say what the answer cost") from None
        self.spent_usd += usd
        self.largest_usd = max(self.largest_usd, usd)
        if not self.upstream.startswith("cloud:"):
            raise CloudStop(f"answered by {self.upstream or 'an unnamed server'}, not by the cloud")
        return resp, headers

    def _count_failed(self, usd: float | None) -> None:
        """A call that gave no answer: at its cost, else at the most the gate can
        have reserved for it."""
        self.unsettled = self.unsettled or usd is None
        self.spent_usd += self.limit_usd or 0.0 if usd is None else usd

    def rag_search(self, query: str, top_k: int = 8) -> list[dict[str, Any]]:
        return [h for h in super().rag_search(query, top_k) if h.get("private") is False]


def shareable_repos(specs: Iterable[RepoSpec], manifest: Path) -> frozenset[str]:
    """The ids of the repositories that may go: the manifest calls the id
    shareable, and the folder the harness reads (``source``) is of that class too,
    by the cascade's rules. A source that is no local folder can't be checked, so
    it stays out; so does an id of which any entry fails."""
    from llm_gate.agent.cascade import CascadeConfig, classify_project
    from llm_gate.agent.settings import agent_config
    from llm_gate.knowledge.manifest import load_manifest

    cc = CascadeConfig.from_config(agent_config().get("cascade"))
    cc.privacy_manifest = str(manifest)
    entries = {e.id: e for e in load_manifest(manifest)}
    good: set[str] = set()
    bad: set[str] = set()
    for spec in specs:
        e = entries.get(spec.id)
        source = Path(spec.source)
        ok = (
            e is not None
            and e.origin != "client"
            and e.rag == "yes"
            and source.is_absolute()
            and classify_project(source, cc)[0] == "shareable"
        )
        (good if ok else bad).add(spec.id)
    return frozenset(good - bad)


def local_usage(
    runs_dir: Path, taskset_sha: str, rag: bool, ids: Sequence[str]
) -> list[dict[str, Any]]:
    """Complete local runs that cover the tasks ``ids``, cut down to them, in the
    shape :func:`llm_gate.eval.run.cloud_estimate` reads."""
    out = []
    want = set(ids)
    for path in sorted(runs_dir.glob("*.json")):
        try:
            r = json.loads(path.read_text("utf-8"))
        except (OSError, ValueError):
            continue
        if r.get("cloud") or not r.get("complete"):
            continue
        if r.get("taskset_sha") != taskset_sha or bool(r.get("rag")) != rag:
            continue
        used = {x["id"]: x.get("usage") or {} for x in r.get("results", []) if x["id"] in want}
        if set(used) != want:
            continue
        total = {
            k: sum(int(u.get(k) or 0) for u in used.values())
            for k in ("prompt_tokens", "completion_tokens")
        }
        if total["prompt_tokens"]:
            out.append({"summary": {"all": total}})
    return out


__all__ = [
    "IGNORED_SAMPLING",
    "CloudArm",
    "CloudGateway",
    "CloudStop",
    "local_usage",
    "shareable_repos",
]

# SPDX-License-Identifier: AGPL-3.0-or-later
"""The evaluation harness's cloud arm: which tasks may go, what must be known
before it starts, and what stops it. No network, no real gate."""

from __future__ import annotations

import argparse
import io
import json
import urllib.error
from collections.abc import Mapping
from email.message import Message
from pathlib import Path
from typing import Any, Self

import pytest

from llm_gate.eval import agent, cli, cloud, run
from llm_gate.eval.repos import RepoSpec, mirror

SPECS = [RepoSpec(id=f"dev:{n}", name=n, source=f"/x/{n}") for n in ("open", "priv", "acme", "new")]
MANIFEST = [
    {
        "id": "dev:open",
        "path": "/x/open",
        "class": "own",
        "use": {"rag": True},
    },
    {
        "id": "dev:priv",
        "path": "/x/priv",
        "class": "own",
        "use": {"rag": "private"},
    },
    {
        "id": "dev:acme",
        "path": "/x/acme",
        "class": "client",
        "use": {"rag": True},
    },
]


def task(repo: str, n: int) -> dict[str, Any]:
    return {
        "id": f"question:{repo}:{n}",
        "repo": repo,
        "kind": "question",
        "language": "python",
        "smoke": True,
        "metric": "facts",
        "question": "Where is it?",
        "answer": {"path": "a.py"},
    }


TASKSET = {
    "name": "t",
    "sha256": "abc",
    "repos": [s.to_json() for s in SPECS],
    "tasks": [task("open", 1), task("open", 2), task("priv", 1), task("acme", 1), task("new", 1)],
}


def test_local_arm_sends_never_and_cloud_arm_allow(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []

    class Resp:
        def __init__(self) -> None:
            self.headers = {"X-LLM-Gate-Upstream": "cloud:c", "X-LLM-Gate-Cost-USD": "0.01"}

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

        def read(self) -> bytes:
            return b"{}"

    def urlopen(req: Any, timeout: float) -> Resp:
        seen.append(req.get_header("X-llm-gate-cloud"))
        return Resp()

    monkeypatch.setattr(agent.urllib.request, "urlopen", urlopen)
    agent.Gateway("http://g/v1", token="t").chat({})
    cloud.CloudGateway("http://g/v1", "t", max_usd=1).chat({})
    assert seen == ["never", "allow"]


def test_only_shareable_repositories(tmp_path: Path) -> None:
    m = tmp_path / "manifest.jsonl"
    m.write_text("\n".join(json.dumps(r) for r in MANIFEST))
    assert cloud.shareable_repos(SPECS, m) == {"dev:open"}
    assert cloud.shareable_repos(SPECS, tmp_path / "none.jsonl") == frozenset()


@pytest.mark.parametrize(
    "source", ["/x/priv", "/x/unlisted", "https://example.org/x/open", "host:/x/open", "x/open"]
)
def test_the_source_that_is_read_must_be_shareable_too(tmp_path: Path, source: str) -> None:
    m = tmp_path / "manifest.jsonl"
    m.write_text("\n".join(json.dumps(r) for r in MANIFEST))
    other = RepoSpec(id="dev:open", name="open", source=source)
    assert cloud.shareable_repos([other], m) == frozenset()
    assert cloud.shareable_repos([SPECS[0], other], m) == frozenset()  # one bad entry is enough


def test_a_private_repository_cannot_share_a_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    twin = RepoSpec(id="dev:priv", name="open", source="/x/priv").to_json()
    doc = {**TASKSET, "repos": [twin, *TASKSET["repos"]]}  # type: ignore[misc]
    monkeypatch.setitem(TASKSET, "repos", doc["repos"])
    gw = Scripted([0.01, 0.01])
    with pytest.raises(ValueError, match="two repositories are named 'open'"):
        go(gw, tmp_path, monkeypatch)
    assert gw.asked == 0


def test_a_mirror_of_another_source_is_refused(tmp_path: Path) -> None:
    import subprocess

    for n in ("a", "b"):
        subprocess.run(["git", "init", "-q", str(tmp_path / n)], check=True)
    mirrors = tmp_path / "mirrors"
    spec = RepoSpec(id="x:a", name="a", source=str(tmp_path / "a"))
    assert mirror(spec, mirrors) == mirror(spec, mirrors)
    with pytest.raises(ValueError, match="is a mirror of"):
        mirror(RepoSpec(id="x:b", name="a", source=str(tmp_path / "b")), mirrors)


class Scripted(cloud.CloudGateway):
    """The cloud route without HTTP: ``script`` holds dollars, a header value
    or an error per call."""

    def __init__(self, script: list[Any], max_usd: float = 1.0) -> None:
        super().__init__("http://gate/v1", "t", max_usd=max_usd)
        self.script = script
        self.asked = 0

    def _post(self, path: str, body: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
        self.asked += 1
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        headers = {"x-llm-gate-upstream": "cloud:claude-opus-5-5"}
        if step is not None:
            headers["x-llm-gate-cost-usd"] = str(step)
        answer = {"choices": [{"message": {"content": "It is a.py"}}], "usage": {}}
        return answer, headers


def go(gw: Any, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **kw: Any) -> dict[str, Any]:
    monkeypatch.setattr(run, "mirror", lambda spec, _m: mirrored.append(spec.name))
    mirrored: list[str] = []
    arm = cloud.CloudArm(max_usd=gw.max_usd, estimate_usd=0.02, shareable=frozenset({"dev:open"}))
    cfg = run.RunConfig("gate-claude", False, 1, agent.Sampling(), cloud=arm, **kw)
    out = run.run_taskset(
        TASKSET, cfg, mirrors=tmp_path, work=tmp_path, gw=gw, out_dir=tmp_path / "r", lock_id="l"
    )
    assert mirrored == ["open"]
    doc: dict[str, Any] = json.loads(out.read_text())
    return doc


def test_a_cloud_run_is_marked_and_skips_what_is_not_shareable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    doc = go(Scripted([0.01, 0.02]), tmp_path, monkeypatch)
    assert {r["repo"] for r in doc["results"]} == {"open"} and doc["complete"]
    assert doc["cloud"] is True and doc["cloud_model"] == "claude-opus-5-5"
    assert doc["usd"] == 0.03 and doc["excluded_not_shareable"] == 3
    assert "temperature" in doc["ignored_sampling"]
    assert "Cloud reference runs" in run.summary_md([doc])


@pytest.mark.parametrize(
    ("script", "cap", "asked", "why"),
    [
        ([0.3, 0.3], 0.5, 1, "spent"),  # a second such call would pass the cap
        ([0.01, agent.ModelError("HTTP 503: x")], 1.0, 2, "route failed"),
        ([0.01, None], 1.0, 2, "did not say"),
    ],
)
def test_what_stops_a_run_is_not_scored_as_a_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    script: list[Any],
    cap: float,
    asked: int,
    why: str,
) -> None:
    gw = Scripted(script, cap)
    doc = go(gw, tmp_path, monkeypatch)
    assert gw.asked == asked and why in doc["stopped"]
    assert not doc["complete"] and len(doc["results"]) == 1 and doc["results"][0]["passed"]


class Gate:
    """``urlopen`` of a gate that refuses a call it would reserve too much for."""

    def __init__(self, reserve: float, then: Any = None) -> None:
        self.reserve, self.then, self.limits = reserve, then, []  # type: ignore[var-annotated]

    def __call__(self, req: Any, timeout: float) -> Any:
        limit = req.get_header("X-llm-gate-max-usd")
        self.limits.append(limit)
        if limit is not None and self.reserve > float(limit):
            raise http_error(503, {"X-LLM-Gate-Cost-USD": "0.000000"})
        if self.then is not None:
            raise self.then
        raise AssertionError("the call was made")


def http_error(code: int, headers: dict[str, str]) -> urllib.error.HTTPError:
    msg = Message()
    for k, v in headers.items():
        msg[k] = v
    return urllib.error.HTTPError("http://g", code, "x", msg, io.BytesIO(b"refused"))


def test_the_first_call_is_held_to_the_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    gate = Gate(5.0)
    monkeypatch.setattr(agent.urllib.request, "urlopen", gate)
    gw = cloud.CloudGateway("http://g/v1", "t", max_usd=0.1)
    with pytest.raises(cloud.CloudStop, match="route failed"):
        gw.chat({})
    assert gate.limits == ["0.100000"] and gw.spent_usd == 0 and not gw.unsettled


@pytest.mark.parametrize(
    ("failure", "spent", "unsettled"),
    [
        (TimeoutError(), 0.5, True),  # at most what was left of the cap
        (http_error(502, {}), 0.5, True),
        (http_error(503, {"X-LLM-Gate-Cost-USD": "0.2"}), 0.2, False),
        (http_error(401, {}), 0.0, False),
        (urllib.error.URLError(ConnectionRefusedError()), 0.0, False),
    ],
)
def test_a_failed_call_counts_in_the_runs_dollars(
    monkeypatch: pytest.MonkeyPatch, failure: Exception, spent: float, unsettled: bool
) -> None:
    monkeypatch.setattr(agent.urllib.request, "urlopen", Gate(0.0, failure))
    gw = cloud.CloudGateway("http://g/v1", "t", max_usd=0.5)
    with pytest.raises(cloud.CloudStop):
        gw.chat({})
    assert gw.spent_usd == pytest.approx(spent) and gw.unsettled is unsettled


def test_arm_and_client_must_match(tmp_path: Path) -> None:
    arm = cloud.CloudArm(1.0, 0.1, frozenset())
    kw: dict[str, Any] = {
        "mirrors": tmp_path,
        "work": tmp_path,
        "out_dir": tmp_path,
        "lock_id": "l",
    }
    with pytest.raises(ValueError, match="CloudGateway"):
        cfg = run.RunConfig("x", False, 1, agent.Sampling(), cloud=arm)
        run.run_taskset(TASKSET, cfg, gw=agent.Gateway("http://g", token="t"), **kw)
    with pytest.raises(ValueError, match="CloudGateway"):
        cfg = run.RunConfig("gate-code", False, 1, agent.Sampling())
        run.run_taskset(TASKSET, cfg, gw=Scripted([]), **kw)


def test_before_the_start(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_GATE_EVAL_DIR", str(tmp_path))
    monkeypatch.setenv("LLM_GATE_STATE_DIR", str(tmp_path / "state"))
    m = tmp_path / "state" / "corpus" / "manifest.jsonl"
    m.parent.mkdir(parents=True)
    m.write_text("\n".join(json.dumps(r) for r in MANIFEST))
    a = argparse.Namespace(
        model="gate-claude", rag=False, subset="smoke", kinds=["question"], limit=0
    )

    def why(cap: float) -> str:
        arm, reason = cli._cloud_arm(a, TASKSET, cap)
        return reason if arm is None else f"ok {arm.estimate_usd}"

    assert "max_usd_per_run is 0" in why(0)
    assert "no complete local run" in why(1)
    usage = {"prompt_tokens": 50_000, "completion_tokens": 1000}
    results = [{"id": t["id"], "usage": usage} for t in TASKSET["tasks"]]  # type: ignore[index]
    doc = {"complete": True, "taskset_sha": "abc", "rag": False, "results": results}
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "a.json").write_text(json.dumps(doc))
    # Two shareable tasks: 100k in, 2k out at $4 / $20 per million.
    assert why(1) == "ok 0.44"
    assert "over eval.cloud.max_usd_per_run" in why(0.4)
    (tmp_path / "runs" / "a.json").write_text(json.dumps({**doc, "complete": False}))
    assert "no complete local run" in why(1)


def test_off_by_default() -> None:
    from llm_gate.eval import settings

    assert settings.cloud_models() == (frozenset(), 0.0)

# SPDX-License-Identifier: AGPL-3.0-or-later
"""The evaluation harness: held-out lock, mining, sandbox, tool loop, scoring, CLI.

A tiny synthetic git repo with one commit before and one after the cut-off
stands in for the owner's projects; a scripted fake gate stands in for the model.
Nothing here talks to a network or a real gate."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from llm_gate.eval import (
    agent,
    lock,
    mine,
    run,
    sandbox,
    score,
    settings,
)
from llm_gate.eval.repos import RepoSpec, mirror

OWNER = "owner@example.org"
CUTOFF = "2025-06-15T00:00:00+00:00"  # synthetic: the tiny repo's commits straddle it
needs_bwrap = pytest.mark.skipif(not sandbox.available(), reason="bubblewrap not installed")


def _interpreter_dirs() -> list[Path]:
    """The test interpreter's prefixes plus every directory its symlink chain
    passes through (a uv-managed Python links via a version-alias directory),
    so the sandbox can start it from read-only binds alone."""
    out = [Path(sys.prefix), Path(sys.base_prefix)]
    p = Path(sys.executable)
    for _ in range(10):
        if not p.is_symlink():
            break
        p = p.parent / os.readlink(p)
        out.append(p.parent.parent)
    return list(dict.fromkeys(out))


PY_RO = _interpreter_dirs()

MANIFEST = [
    {
        "id": "dev:own",
        "class": "own",
        "confidence": "high",
        "canonical": True,
        "path": "/x/own",
        "host": "laptop",
        "dup_group": 7,
        "secret_findings": [{"file": "conf/key.py"}],
        "sensitive_files": [[".env", 10]],
    },
    {
        "id": "archive:own",
        "class": "own",
        "confidence": "high",
        "canonical": False,
        "dup_group": 7,
        "dup_of": "dev:own",
        "path": "/a/own",
        "host": "laptop",
    },
    {
        "id": "dev:client",
        "class": "client",
        "confidence": "high",
        "canonical": True,
        "path": "/x/client",
        "host": "laptop",
    },
    {"id": "dev:low", "class": "own", "confidence": "low", "canonical": True, "path": "/x/low"},
]


# -- lock ----------------------------------------------------------------------------------
def test_lock_refuses_client_and_low_confidence_repos() -> None:
    for rid in ("dev:client", "dev:low", "nowhere"):
        with pytest.raises(ValueError):
            lock.build_lock(MANIFEST, b"m", cutoff=CUTOFF, held_out={rid: "x"})


def test_lock_holds_out_repo_copies_and_post_cutoff_commits(tmp_path: Path) -> None:
    lk = lock.build_lock(MANIFEST, b"m", cutoff=CUTOFF, held_out={"dev:own": "test"})
    assert lk.held_out_repos[0].copies == ("archive:own",)
    before = datetime(2025, 6, 1, tzinfo=UTC)
    after = datetime(2025, 6, 20, tzinfo=UTC)
    assert not lk.allows_training("dev:own", before)
    assert not lk.allows_training("archive:own", before)  # a copy is held out too
    assert lk.allows_training("dev:other", before)
    assert not lk.allows_training("dev:other", after)
    assert lk.is_eval_material("dev:other", after) and not lk.is_eval_material("dev:other", before)
    path = tmp_path / "heldout.lock.json"
    lock.write_lock(path, lk)
    again = lock.load_lock(path)
    assert again.lock_id == lk.lock_id
    other = lock.build_lock(MANIFEST, b"m", cutoff="2025-06-20T00:00:00+00:00", held_out={})
    with pytest.raises(FileExistsError):
        lock.write_lock(path, other)
    lock.write_lock(path, lk)  # same lock: no-op
    d = json.loads(path.read_text())
    d["cutoff"] = "2027-01-01T00:00:00+00:00"  # edited by hand
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError):
        lock.load_lock(path)


def test_secret_files_from_both_manifest_shapes() -> None:
    assert lock.secret_files(MANIFEST[0]) == [".env", "conf/key.py"]
    spec = RepoSpec(id="dev:own", name="own", source="", blocked=("conf/key.py",))
    assert spec.is_blocked("conf/key.py") and spec.is_blocked(".env.local")
    assert not spec.is_blocked("conf/other.py")


# -- a tiny repo -------------------------------------------------------------------------------
CALC_1 = '''def add(a, b):
    """Sum."""
    return a + b
'''
TEST_1 = """from calc import add


def test_add():
    assert add(2, 3) == 5
"""
CALC_2 = (
    CALC_1
    + '''

def mul(a, b):
    """Product of two numbers."""
    result = a * b
    if result == -0:
        result = 0
    return result
'''
)
TEST_2 = (
    TEST_1
    + """

def test_mul():
    from calc import mul
    assert mul(4, 5) == 20
"""
)


def _commit(repo: Path, files: Mapping[str, str], msg: str, when: str, email: str = OWNER) -> None:
    for rel, text in files.items():
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text(text)
    env = {
        **os.environ,
        "GIT_AUTHOR_DATE": when,
        "GIT_COMMITTER_DATE": when,
        "GIT_AUTHOR_NAME": "o",
        "GIT_AUTHOR_EMAIL": email,
        "GIT_COMMITTER_NAME": "o",
        "GIT_COMMITTER_EMAIL": email,
    }
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True, env=env)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", msg], check=True, env=env)


@pytest.fixture
def tiny(tmp_path: Path) -> tuple[RepoSpec, Path, lock.HeldOutLock]:
    repo = tmp_path / "tiny"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    _commit(
        repo,
        {"calc.py": CALC_1, "tests/test_calc.py": TEST_1},
        "Start calc with add",
        "2025-06-01T10:00:00+00:00",
    )
    _commit(
        repo,
        {"calc.py": CALC_2, "tests/test_calc.py": TEST_2},
        "Add mul() to calc: multiply two numbers, never return -0",
        "2025-06-20T10:00:00+00:00",
    )
    _commit(
        repo,
        {"README": "someone else\n"},
        "Docs by someone else",
        "2025-06-21T10:00:00+00:00",
        email="other@example.org",
    )
    spec = RepoSpec(
        id="dev:tiny",
        name="tiny",
        source=str(repo),
        python=sys.executable,
        ro_paths=tuple(str(d) for d in PY_RO),
        owner_emails=(OWNER,),
    )
    lk = lock.build_lock(
        [{"id": "dev:tiny", "class": "own", "confidence": "high"}], b"", cutoff=CUTOFF, held_out={}
    )
    return spec, mirror(spec, tmp_path / "mirrors"), lk


def test_eval_commits_are_owner_commits_after_the_cutoff(
    tiny: tuple[RepoSpec, Path, lock.HeldOutLock],
) -> None:
    spec, mdir, lk = tiny
    commits = list(mine.eval_commits(mdir, spec, lk))
    assert [c.message for c in commits] == [
        "Add mul() to calc: multiply two numbers, never return -0"
    ]
    assert {p for _, p, _ in mine.changed(mdir, commits[0])} == {"calc.py", "tests/test_calc.py"}


@needs_bwrap
def test_mine_commit_finds_fail_to_pass(
    tiny: tuple[RepoSpec, Path, lock.HeldOutLock], tmp_path: Path
) -> None:
    spec, mdir, lk = tiny
    drops = mine.Drops()
    tasks = mine.mine_commits(mdir, spec, lk, tmp_path / "scratch", drops)
    assert len(tasks) == 1, drops.to_json()
    t = tasks[0]
    assert t["f2p"] == ["tests.test_calc::test_mul"] or t["f2p"] == ["test_calc::test_mul"]
    assert t["p2p"] == []  # only the changed tests are selected
    assert t["run_tests"] == ["tests/test_calc.py::test_mul"]
    assert drops.kept["python"] == 1


def test_functions_mask_and_replace_roundtrip() -> None:
    f = {x.qualname: x for x in mine.py_functions("calc.py", CALC_2)}["mul"]
    masked = mine.mask_function(CALC_2, f)
    assert "<MASKED" in masked and "a * b" not in masked and '"""Product' in masked
    back = mine.replace_function(masked, mine.py_functions("calc.py", masked)[1], f.source)
    assert back.strip() == CALC_2.strip()


def test_functions_and_questions_only_from_post_cutoff_symbols(
    tiny: tuple[RepoSpec, Path, lock.HeldOutLock], tmp_path: Path
) -> None:
    spec, mdir, lk = tiny
    spec = RepoSpec(**{**spec.to_json(), "python": "", "ro_paths": (), "owner_emails": (OWNER,)})
    head = subprocess.run(
        ["git", "-C", str(mdir), "rev-parse", "HEAD"], capture_output=True, text=True, check=True
    ).stdout.strip()
    fns = mine.mine_functions(mdir, spec, lk, head, tmp_path / "s", mine.Drops())
    assert [t["qualname"] for t in fns] == ["mul"]  # add() predates the cut-off
    assert fns[0]["metric"] == "similarity"  # no Python env → weaker metric
    qs = mine.mine_questions(mdir, spec, lk, head, mine.Drops())
    assert qs == []  # "mul" is shorter than 6 chars


# -- scoring -----------------------------------------------------------------------------------
def test_junit_verdict_and_similarity() -> None:
    xml = (
        '<testsuites><testsuite><testcase classname="t" name="a"/>'
        '<testcase classname="t" name="b"><failure/></testcase>'
        '<testcase classname="t" name="c"><skipped/></testcase></testsuite></testsuites>'
    )
    out = score.parse_junit(xml)
    assert out == {"t::a": "passed", "t::b": "failed", "t::c": "skipped"}
    assert score.verdict(out, ["t::a"], []) == (True, 1.0)
    assert score.verdict(out, ["t::a", "t::b"], []) == (False, 0.5)
    assert score.verdict(out, [], []) == (False, 0.0)
    assert score.similarity("def f(x):\n    return x+1", "def f(x):\n  return x + 1") == 1.0
    assert score.similarity("def f(x): return 1", "def g(y): raise E") < 0.6
    assert score.style_ok({"a.py": 2}, {"a.py": 2}) is True
    assert score.style_ok({"a.py": 0}, {"a.py": 1}) is False


def test_question_scoring() -> None:
    assert run.score_question("It is in `pkg/x/y.py`.", {"path": "pkg/x/y.py"}) == (True, 1.0)
    assert run.score_question("y.py", {"path": "pkg/x/y.py"}) == (False, 0.0)
    assert run.score_question("load_a and helper", {"callers": ["load_a", "load_b"]}) == (
        False,
        0.5,
    )


# -- tools and loop ----------------------------------------------------------------------------
def test_repo_tools_refuse_escape_and_secret_files(tmp_path: Path) -> None:
    (tmp_path / "conf").mkdir()
    (tmp_path / "conf" / "key.py").write_text("KEY = 'x'\n")
    (tmp_path / "a.py").write_text("x = 1\nx = 1\n")
    spec = RepoSpec(id="i", name="r", source="", blocked=("conf/key.py",))
    t = agent.RepoTools(tmp_path, spec)
    assert "outside" in t.call("view_file", {"path": "../../etc/passwd"})
    assert "not available" in t.call("view_file", {"path": "conf/key.py"})
    assert "KEY" not in t.call("search", {"pattern": "KEY"})
    assert "2 times" in t.call(
        "edit_file", {"path": "a.py", "old_text": "x = 1", "new_text": "x = 2"}
    )
    assert t.call("write_file", {"path": "b.py", "content": "y = 1\n"}) == "ok"
    assert t.touched == {"b.py"}


def test_rag_filter_drops_own_repo_and_scratch_copies() -> None:
    hits = [
        {"path": "/code/alpha/x.py"},
        {"path": "/code/beta/y.py"},
        {"path": "/w/_test_projects/eval/src/z/q.py"},
        {"path": "/code/alpha/.claude/worktrees/a/beta/x.py"},
    ]
    assert [h["path"] for h in agent.rag_filter(hits, "alpha")] == ["/code/beta/y.py"]
    assert len(agent.rag_filter(hits, "")) == 2
    assert len(agent.rag_filter(hits, "", scratch=())) == 4  # configurable


class FakeGateway(agent.Gateway):
    """Replays scripted assistant messages; records the requests."""

    def __init__(self, script: list[dict[str, Any]]) -> None:
        super().__init__("http://fake", token="")
        self.script = script
        self.bodies: list[dict[str, Any]] = []

    def chat(self, body: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
        self.bodies.append(json.loads(json.dumps(body)))
        msg = self.script.pop(0) if self.script else {"content": "done"}
        return (
            {
                "choices": [{"message": msg}],
                "usage": {"prompt_tokens": 100, "completion_tokens": 10},
            },
            {"x-llm-gate-upstream": "fake"},
        )

    def rag_search(self, query: str, top_k: int = 8) -> list[dict[str, Any]]:
        return [
            {"source": "dev", "path": "/d/tiny/calc.py", "text": "answer"},
            {"source": "dev", "path": "/d/other/note.md", "text": "hint"},
        ]


def _call(name: str, args: Mapping[str, Any], i: int = 0) -> dict[str, Any]:
    return {
        "content": "",
        "tool_calls": [
            {
                "id": f"c{i}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
        ],
    }


@needs_bwrap
def test_run_taskset_end_to_end_with_scripted_model(
    tiny: tuple[RepoSpec, Path, lock.HeldOutLock], tmp_path: Path
) -> None:
    spec, mdir, lk = tiny
    tasks = mine.mine_commits(mdir, spec, lk, tmp_path / "scratch", mine.Drops())
    assert tasks
    tasks[0]["smoke"] = True
    taskset = {"name": "t", "sha256": "x", "repos": [spec.to_json()], "tasks": tasks}
    fix = "\n\ndef mul(a, b):\n    return a * b or 0\n"
    gw = FakeGateway(
        [
            _call("search_knowledge", {"query": "mul"}, 1),
            _call("view_file", {"path": "calc.py"}, 2),
            _call("write_file", {"path": "calc.py", "content": CALC_1 + fix}, 3),
            _call("finish", {"summary": "added mul"}, 4),
        ]
    )
    cfg = run.RunConfig(
        model="gate-code-fast",
        rag=True,
        repeat=1,
        sampling=agent.Sampling(seed=7),
        subset="smoke",
        kinds=("commit",),
    )
    out = run.run_taskset(
        taskset,
        cfg,
        mirrors=tmp_path / "mirrors",
        work=tmp_path / "w",
        gw=gw,
        out_dir=tmp_path / "runs",
        lock_id=lk.lock_id,
    )
    doc = json.loads(out.read_text())
    r = doc["results"][0]
    assert r["passed"] is True and r["stop"] == "finish" and r["touched"] == ["calc.py"]
    assert doc["complete"] and doc["summary"]["all"]["pass_rate"] == 1.0
    assert gw.bodies[0]["seed"] == 7 and any(
        t["function"]["name"] == "search_knowledge" for t in gw.bodies[0]["tools"]
    )
    rag_reply = gw.bodies[1]["messages"][-1]["content"]
    assert "/d/other/note.md" in rag_reply and "/d/tiny/" not in rag_reply
    assert "mul(4, 5)" not in json.dumps(gw.bodies)  # hidden tests never shown
    assert out.with_suffix(".md").exists()
    assert not (tmp_path / "w" / "runs").exists() or not any((tmp_path / "w" / "runs").iterdir())


def test_cloud_models_are_refused(tmp_path: Path) -> None:
    cfg = run.RunConfig(model="claude-opus-5-5", rag=False, repeat=1, sampling=agent.Sampling())
    with pytest.raises(ValueError, match="not a local model"):
        run.run_taskset(
            {"repos": [], "tasks": []},
            cfg,
            mirrors=tmp_path,
            work=tmp_path,
            gw=FakeGateway([]),
            out_dir=tmp_path,
            lock_id="x",
        )


def test_summary_spread_and_cloud_estimate() -> None:
    runs = [
        {
            "run_id": f"r{i}",
            "arm": "m",
            "lock_id": "L",
            "taskset": "t",
            "subset": "smoke",
            "wall_s": 10.0,
            "complete": True,
            "summary": {
                "all": {
                    "n": 2,
                    "pass_rate": p,
                    "style_ok_rate": 1.0,
                    "prompt_tokens": 1_000_000,
                    "completion_tokens": 100_000,
                }
            },
        }
        for i, p in enumerate((0.5, 1.0, 0.0))
    ]
    md = run.summary_md(runs)
    assert "0.50 [0.00–1.00] (n=2, runs=3)" in md
    assert run.cloud_estimate(runs, {"input": 4.0, "output": 20.0}) == 6.0


def test_sandbox_has_no_network_and_no_home(tmp_path: Path) -> None:
    if not sandbox.available():
        pytest.skip("bubblewrap not installed")
    cfg_dir = Path.home() / ".config"
    res = sandbox.run(
        tmp_path,
        [
            sys.executable,
            "-c",
            (
                "import os,socket,sys\n"
                f"print('config-visible', os.path.exists({str(cfg_dir)!r}))\n"
                "socket.create_connection(('1.1.1.1', 80), timeout=2)"
            ),
        ],
        timeout_s=30,
        ro=list(PY_RO),
    )
    assert res.returncode != 0 and "unreachable" in res.output.lower()
    assert "config-visible False" in res.output


def test_tests_using_selects_only_tests_that_mention_the_function() -> None:
    texts = {"tests/test_calc.py": TEST_2, "tests/test_other.py": "import calc\n"}
    assert mine.tests_using("mul", list(texts), texts) == [
        "tests/test_calc.py::test_mul",
        "tests/test_other.py",
    ]


def test_method_answers_are_indented_snippets_and_still_count() -> None:
    src = "class A:\n    x = 1\n\n    def get(self, k):\n        v = k * 2\n        v += 1\n        v -= 1\n        return v\n"
    f = {x.qualname: x for x in mine.py_functions("a.py", src)}["A.get"]
    answer = "    def get(self, k):\n        return k * 2\n"
    assert score.compiles(answer)
    assert score.similarity(answer, f.source) > 0.3
    new = mine.replace_function(src, f, answer)
    assert score.compiles(new) and "return k * 2" in new


# -- settings: directories, agent.yaml eval, the gate ----------------------------------------
def test_eval_dir_follows_state_root_and_legacy_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLM_GATE_STATE_DIR", str(tmp_path / "state"))
    assert settings.eval_dir() == tmp_path / "state" / "eval"
    assert settings.work_dir() == tmp_path / "state" / "eval" / "work"
    # an older install: state beside BLAZEN_DATA_DIR, so <its parent>/eval
    monkeypatch.delenv("LLM_GATE_STATE_DIR")
    monkeypatch.setenv("BLAZEN_DATA_DIR", str(tmp_path / "old" / "data"))
    assert settings.eval_dir() == tmp_path / "old" / "eval"
    assert settings.default_manifest() == tmp_path / "old" / "corpus" / "manifest.jsonl"
    monkeypatch.setenv("BLAZEN_EVAL_DIR", str(tmp_path / "legacy-eval"))
    monkeypatch.setenv("BLAZEN_EVAL_WORK", str(tmp_path / "legacy-work"))
    assert settings.eval_dir() == tmp_path / "legacy-eval"
    assert settings.work_dir() == tmp_path / "legacy-work"
    monkeypatch.setenv("LLM_GATE_EVAL_DIR", str(tmp_path / "new-eval"))
    assert settings.eval_dir() == tmp_path / "new-eval"


def test_eval_config_defaults_are_neutral_and_overridable(monkeypatch: pytest.MonkeyPatch) -> None:
    assert settings.allowed_models() == {"gate-code", "gate-code-fast"}
    assert settings.pause_on_gamemode() == ()
    assert settings.smoke_per_kind() == {"commit": 6, "function": 8, "question": 8}
    assert settings.rag_scratch() == agent.RAG_SCRATCH_SEGMENTS
    monkeypatch.setenv("LLM_GATE_EVAL_MODELS", "site-code, site-code-fast")
    monkeypatch.setenv("BLAZEN_EVAL_PAUSE_ON_GAMEMODE", "site-code-fast")
    assert settings.allowed_models() == {"site-code", "site-code-fast"}
    assert settings.pause_on_gamemode() == ("site-code-fast",)
    cfg = {"models": ["a"], "smoke": {"commit": 1}, "rag_exclude_paths": [], "manifest": "/m.jsonl"}
    monkeypatch.delenv("LLM_GATE_EVAL_MODELS")
    assert settings.allowed_models(cfg) == {"a"}
    assert settings.smoke_per_kind(cfg) == {"commit": 1}
    assert settings.rag_scratch(cfg) == ()
    assert settings.default_manifest(cfg) == Path("/m.jsonl")


def test_gate_url_and_token(monkeypatch: pytest.MonkeyPatch) -> None:
    assert settings.gate_url() == "http://127.0.0.1:18100/v1"
    assert settings.gate_url("http://gate.example:9000/v1/") == "http://gate.example:9000/v1"
    monkeypatch.setenv("LLM_GATE_URL", "http://gate.example:9001")
    assert settings.gate_url() == "http://gate.example:9001/v1"
    from llm_gate.agent.settings import GateConfigError

    with pytest.raises(GateConfigError):
        settings.gate_token()
    monkeypatch.setenv("BLAZEN_GATEWAY_TOKEN", "t0k")
    assert settings.gate_token() == "t0k"
    assert agent.Gateway("http://x").token == "t0k"


# -- the CLI and files written by earlier versions -------------------------------------------
# A run file in the shape the harness has written since its first version
# (synthetic values; the shape, not the numbers, is what must stay readable).
OLD_RUN = {
    "run_id": "20260101T000000Z-site-code-fast_rag-smoke-r1",
    "model": "site-code-fast",
    "rag": True,
    "arm": "site-code-fast+rag",
    "repeat": 1,
    "sampling": {"temperature": 0.7, "top_p": 0.8, "max_tokens": 8192, "seed": 1},
    "max_steps": 30,
    "subset": "smoke",
    "kinds": ["commit", "function", "question"],
    "taskset": "v1",
    "taskset_sha": "0123456789abcdef",
    "lock_id": "000000000000",
    "started": "2026-01-01T00:00:00+00:00",
    "wall_s": 100.0,
    "complete": True,
    "summary": {
        "all": {
            "n": 2,
            "passed": 1,
            "pass_rate": 0.5,
            "mean_score": 0.5,
            "style_ok_rate": 1.0,
            "errors": 0,
            "seconds": 90.0,
            "completion_tokens": 1000,
            "prompt_tokens": 50000,
        },
        "commit/tests": {
            "n": 1,
            "passed": 1,
            "pass_rate": 1.0,
            "mean_score": 1.0,
            "style_ok_rate": 1.0,
            "errors": 0,
            "seconds": 60.0,
            "completion_tokens": 800,
            "prompt_tokens": 40000,
        },
        "question/facts": {
            "n": 1,
            "passed": 0,
            "pass_rate": 0.0,
            "mean_score": 0.0,
            "style_ok_rate": None,
            "errors": 0,
            "seconds": 30.0,
            "completion_tokens": 200,
            "prompt_tokens": 10000,
        },
    },
    "results": [
        {
            "passed": True,
            "score": 1.0,
            "metric": "tests",
            "style_ok": True,
            "touched": ["calc.py"],
            "tool_calls": {"view_file": 1},
            "steps": 3,
            "stop": "finish",
            "error": "",
            "tests_timed_out": False,
            "usage": {
                "prompt_tokens": 40000,
                "completion_tokens": 800,
                "requests": 3,
                "model_seconds": 50.0,
                "upstreams": ["fake"],
            },
            "id": "commit:tiny:abc",
            "kind": "commit",
            "language": "python",
            "repo": "tiny",
            "task_metric": "tests",
            "seconds": 60.0,
        },
    ],
}


def test_report_and_estimate_read_existing_run_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    from llm_gate.eval import cli

    path = tmp_path / "run.json"
    path.write_text(json.dumps(OLD_RUN))
    out = tmp_path / "reports" / "r.md"
    assert cli.main(["report", str(path), "--out", str(out)]) == 0
    md = capsys.readouterr().out
    assert md == run.summary_md([OLD_RUN]) == out.read_text()
    assert "| commit/tests | 1.00 (n=1) |" in md and "site-code-fast+rag" in md
    assert cli.main(["estimate-cloud", str(path)]) == 0
    assert "≈ $0.22" in capsys.readouterr().out  # 50k × $4 + 1k × $20 per million
    assert cli.main(["estimate-cloud", str(path), "--price-model", "nope"]) == 2


def test_run_refuses_other_lock_and_unlisted_models(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from llm_gate.eval import cli

    monkeypatch.setenv("LLM_GATE_EVAL_DIR", str(tmp_path))
    lk = lock.build_lock(
        [{"id": "dev:tiny", "class": "own", "confidence": "high"}], b"", cutoff=CUTOFF, held_out={}
    )
    lock.write_lock(tmp_path / "heldout.lock.json", lk)
    (tmp_path / "tasks").mkdir()
    (tmp_path / "tasks" / "old.json").write_text(
        json.dumps({"name": "old", "lock_id": "ffffffffffff", "repos": [], "tasks": []})
    )
    (tmp_path / "tasks" / "v1.json").write_text(
        json.dumps({"name": "v1", "lock_id": lk.lock_id, "repos": [], "tasks": []})
    )
    assert cli.main(["run", "--taskset", "old", "--model", "gate-code"]) == 2
    assert "rebuild it" in capsys.readouterr().out
    assert cli.main(["run", "--taskset", "v1", "--model", "claude-opus-5-5"]) == 2
    assert "only the local models" in capsys.readouterr().out
    if sandbox.available():
        # allowed model, tools present, but no token: a clear refusal, no request sent
        assert cli.main(["run", "--taskset", "v1", "--model", "gate-code", "--no-style"]) == 2
        assert "no gate token" in capsys.readouterr().out


def test_missing_bubblewrap_is_a_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from llm_gate.eval import cli

    monkeypatch.setattr(sandbox, "available", lambda: False)
    assert cli.main(["build", "--repos", str(tmp_path / "r.json"), "--name", "x"]) == 2
    assert "bubblewrap" in capsys.readouterr().out
    monkeypatch.setattr(sandbox, "available", lambda: True)
    monkeypatch.setattr(run, "ruff_exe", lambda: None)
    assert "ruff is not installed" in cli._need_tools(style=True)
    assert cli._need_tools(style=False) == ""


def test_merge_joins_parts_and_assigns_smoke(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from llm_gate.eval import cli

    monkeypatch.setenv("LLM_GATE_EVAL_DIR", str(tmp_path))
    lk = lock.build_lock(
        [{"id": "dev:tiny", "class": "own", "confidence": "high"}], b"", cutoff=CUTOFF, held_out={}
    )
    lock.write_lock(tmp_path / "heldout.lock.json", lk)
    (tmp_path / "tasks").mkdir()
    for name in ("a", "b"):
        task = {"id": f"question:{name}:q", "kind": "question", "repo": name, "metric": "facts"}
        (tmp_path / "tasks" / f"{name}.json").write_text(
            json.dumps(
                {
                    "name": name,
                    "lock_id": lk.lock_id,
                    "heads": {name: "0" * 40},
                    "repos": [{"id": f"dev:{name}", "name": name, "source": ""}],
                    "drops": {name: {}},
                    "tasks": [task],
                }
            )
        )
    assert cli.main(["merge", "a", "b", "--name", "v1"]) == 0
    doc = json.loads((tmp_path / "tasks" / "v1.json").read_text())
    assert doc["lock_id"] == lk.lock_id and len(doc["tasks"]) == 2
    assert all(t["smoke"] for t in doc["tasks"])
    assert cli.main(["merge", "a", "--name", "v1"]) == 1  # exists, no --overwrite


# -- tool-call validity, a deadline, an unfinished run ------------------------------------------


def test_invalid_calls_are_counted_by_form_not_by_result() -> None:
    tools = [*agent.REPO_TOOLS, agent.FINISH_TOOL]
    bad_json = _call("view_file", {}, 1)
    bad_json["tool_calls"][0]["function"]["arguments"] = '{"path": '
    a_list = _call("view_file", {}, 2)
    a_list["tool_calls"][0]["function"]["arguments"] = "[1]"
    gw = FakeGateway(
        [
            bad_json,
            a_list,
            _call("no_such_tool", {}, 3),
            _call("edit_file", {"path": "a.py", "old_text": "x"}, 4),  # new_text is missing
            _call("view_file", {"path": "no/such/file"}, 5),  # fails, but is well formed
            _call("finish", {}, 6),
        ]
    )
    done: list[str] = []
    res = agent.run_loop(
        gw,
        "m",
        [],
        tools,
        lambda name, _: done.append(name) or "error: whatever",
        sampling=agent.Sampling(),
        max_steps=9,
        wall_s=60,
        is_finished=lambda: "finish" in done,
    )
    assert res.stop == "finish" and res.calls_json() == {"calls": 6, "invalid_calls": 4}
    summary = run.summarise([{"kind": "commit", "language": "python", **res.calls_json()}] * 2)
    assert summary["all"]["calls"] == 12 and summary["all"]["invalid_calls"] == 8


def test_a_request_never_outlasts_the_deadline() -> None:
    gw = agent.Gateway("http://127.0.0.1:9/v1", token="")
    gw.seconds_left = lambda: 0.0
    with pytest.raises(agent.Stopped):
        gw.chat({})
    left = iter([5.0, 5.0, -1.0, -1.0])  # it ends while the request fails
    gw.seconds_left = lambda: next(left)
    with pytest.raises(agent.Stopped):
        gw.chat({})


def _fake_tasks(monkeypatch: pytest.MonkeyPatch, runner: Any) -> tuple[dict[str, Any], Any]:
    monkeypatch.setattr(run, "mirror", lambda *_: None)
    monkeypatch.setitem(run.RUNNERS, "question", runner)
    spec = RepoSpec(id="dev:r", name="r", source="/nowhere")
    tasks = [
        {"id": f"q{i}", "kind": "question", "language": "python", "repo": "r"} for i in range(4)
    ]
    cfg = run.RunConfig("gate-code", False, 1, agent.Sampling(), subset="full")
    return {"name": "t", "sha256": "s", "repos": [spec.to_json()], "tasks": tasks}, cfg


def test_an_unfinished_run_goes_on_where_it_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    asked: list[str] = []
    end_in = {"q2"}

    def runner(task: Mapping[str, Any], *_: Any) -> dict[str, Any]:
        asked.append(task["id"])
        if task["id"] in end_in:
            raise agent.Stopped("the deadline is reached")
        return {"passed": True, "score": 1.0}

    ts, cfg = _fake_tasks(monkeypatch, runner)

    def go(cfg: Any = cfg, ts: Any = ts, **kw: Any) -> tuple[Path, dict[str, Any]]:
        p = run.run_taskset(
            ts,
            cfg,
            mirrors=tmp_path,
            work=tmp_path / "w",
            gw=FakeGateway([]),
            out_dir=tmp_path / "runs",
            lock_id="L",
            **kw,
        )
        return p, json.loads(p.read_text())

    path, first = go()
    assert not first["complete"] and [r["id"] for r in first["results"]] == ["q0", "q1"]
    for other, why in (
        ({"cfg": replace(cfg, model="gate-code-fast")}, "model"),
        ({"cfg": replace(cfg, sampling=agent.Sampling(seed=2))}, "sampling"),
        ({"cfg": replace(cfg, skip=frozenset({"q3"}))}, "skipped_tasks"),
        ({"ts": {**ts, "sha256": "other"}}, "taskset_sha"),
    ):
        with pytest.raises(ValueError, match=why):
            go(**other, resume=path)
    assert json.loads(path.read_text()) == first
    end_in.clear()
    asked.clear()
    again, doc = go(resume=path)
    assert again == path and asked == ["q2", "q3"] and doc["complete"]
    assert doc["run_id"] == first["run_id"] and doc["started"] == first["started"]
    assert [r["id"] for r in doc["results"]] == ["q0", "q1", "q2", "q3"]
    assert list((tmp_path / "runs").glob("*.json")) == [path]
    with pytest.raises(ValueError, match="complete"):
        go(resume=path)


@pytest.mark.parametrize("stop_at", [1, 2, 3])
def test_two_tasks_with_one_id_are_both_done_after_a_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop_at: int
) -> None:
    """Older sets give a getter and its setter one id."""
    asked: list[int] = []
    stopped: list[int] = []

    def runner(task: Mapping[str, Any], *_: Any) -> dict[str, Any]:
        if task["n"] == stop_at and not stopped:
            stopped.append(1)
            raise agent.Stopped("the deadline is reached")
        asked.append(task["n"])
        return {"passed": True, "score": 1.0}

    ts, cfg = _fake_tasks(monkeypatch, runner)
    for n, t in enumerate(ts["tasks"]):
        t["n"] = n
    ts["tasks"][2]["id"] = "q1"
    kw: dict[str, Any] = {"mirrors": tmp_path, "work": tmp_path / "w", "gw": FakeGateway([])}
    kw |= {"out_dir": tmp_path / "runs", "lock_id": "L"}
    path = run.run_taskset(ts, cfg, **kw)
    doc = json.loads(run.run_taskset(ts, cfg, resume=path, **kw).read_text())
    assert asked == [0, 1, 2, 3] and doc["complete"]
    assert [r["id"] for r in doc["results"]] == ["q0", "q1", "q1", "q3"]
    more = {**doc, "complete": False, "results": [*doc["results"], doc["results"][1]]}
    assert run.resumable(more, cfg, ts, "L") == "it has other tasks"


def test_until_is_the_next_time_the_clock_shows_it() -> None:
    from llm_gate.eval.cli import until_epoch

    now = datetime(2026, 1, 5, 23, 0)
    assert until_epoch("23:30", now) - now.timestamp() == 1800
    assert until_epoch("06:30", now) - now.timestamp() == 7.5 * 3600
    with pytest.raises(ValueError, match="06:30"):
        until_epoch("half six", now)

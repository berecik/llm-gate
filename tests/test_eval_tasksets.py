# SPDX-License-Identifier: AGPL-3.0-or-later
"""Existing task sets: moved repositories, tasks that prove nothing, the masked
definition, unstable tests. Synthetic repositories; no network, no real gate."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from test_eval import (
    CALC_1,
    CALC_2,
    CUTOFF,
    OWNER,
    PY_RO,
    TEST_1,
    TEST_2,
    FakeGateway,
    _commit,
    needs_bwrap,
)

from llm_gate.eval import agent, cli, lock, mine, run, settings, tasksets
from llm_gate.eval.repos import RepoSpec, git_text, mirror

BEFORE, AFTER = "2025-06-01T10:00:00+00:00", "2025-06-20T10:00:00+00:00"
MESSAGE = "Change calc the way the owner asked for"
Files = Mapping[str, str]


class Site:
    """An eval directory, a manifest and one repository, as an owner has them."""

    def __init__(self, tmp: Path, first: Files, second: Files) -> None:
        self.tmp = tmp
        self.repo = tmp / "code" / "tiny"
        self.repo.mkdir(parents=True)
        subprocess.run(["git", "init", "-q", "-b", "main", str(self.repo)], check=True)
        _commit(self.repo, first, "Start calc", BEFORE)
        _commit(self.repo, second, MESSAGE, AFTER)
        self.row: dict[str, Any] = {
            "id": "dev:tiny",
            "class": "own",
            "confidence": "high",
            "path": str(self.repo),
            "git": {"owner_emails": [OWNER]},
        }
        self.entry: dict[str, Any] = {
            "id": "dev:tiny",
            "name": "tiny",
            "source": str(self.repo),
            "python": sys.executable,
            "ro_paths": [str(d) for d in PY_RO],
        }
        self.eval = tmp / "eval"
        self.lock = lock.build_lock([self.row], b"", cutoff=CUTOFF, held_out={})
        lock.write_lock(self.eval / "heldout.lock.json", self.lock)
        self.write()

    def write(self, **changes: Any) -> None:
        self.entry |= changes
        (self.eval / "repos.json").write_text(json.dumps([self.entry]))
        settings.default_manifest().parent.mkdir(parents=True, exist_ok=True)
        settings.default_manifest().write_text(json.dumps(self.row))

    @property
    def spec(self) -> RepoSpec:
        return RepoSpec(
            id="dev:tiny", name="tiny", owner_emails=(OWNER,), **tasksets.places(self.entry, {})
        )

    @property
    def taskset(self) -> Path:
        return self.eval / "tasks" / "v1.json"

    def save(self, tasks: list[dict[str, Any]]) -> None:
        self.taskset.parent.mkdir(exist_ok=True)
        doc = {
            "name": "v1",
            "sha256": "abc",
            "lock_id": self.lock.lock_id,
            "repos": [self.spec.to_json()],
            "tasks": tasks,
        }
        self.taskset.write_text(json.dumps(doc))

    def commit_task(self, f2p: list[str], tests: list[str]) -> dict[str, Any]:
        sha, parent = git_text(self.repo, "log", "-2", "--format=%H").split()
        return {
            "id": "commit:tiny:x",
            "kind": "commit",
            "repo": "tiny",
            "language": "python",
            "commit": sha,
            "parent": parent,
            "instruction": MESSAGE,
            "test_files": sorted({t.partition("::")[0] for t in tests}),
            "run_tests": tests,
            "f2p": f2p,
            "p2p": [],
            "metric": "tests",
            "smoke": True,
        }

    def mine(self, tmp: Path, **kw: Any) -> tuple[list[dict[str, Any]], mine.Drops]:
        drops = mine.Drops()
        mdir = mirror(self.spec, self.eval / "work" / "mirrors")
        return mine.mine_commits(mdir, self.spec, self.lock, tmp / "s", drops, **kw), drops


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("LLM_GATE_EVAL_DIR", str(tmp_path / "eval"))
    monkeypatch.setenv("LLM_GATE_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("LLM_GATE_TOKEN", "t")
    return tmp_path


@pytest.fixture
def site(home: Path) -> Site:
    return Site(
        home,
        {"calc.py": CALC_1, "tests/test_calc.py": TEST_1},
        {"calc.py": CALC_2, "tests/test_calc.py": TEST_2},
    )


MUL = ["tests/test_calc.py::test_mul"]
RUN = ["run", "--taskset", "v1", "--model", "gate-code", "--no-style", "--repeats", "1"]


@pytest.fixture
def gateway(monkeypatch: pytest.MonkeyPatch) -> FakeGateway:
    gw = FakeGateway([])
    monkeypatch.setattr(agent, "Gateway", lambda *_a, **_k: gw)
    monkeypatch.setattr(cli, "_need_tools", lambda **_k: "")
    return gw


def results(site: Site) -> dict[str, Any]:
    (path,) = (site.eval / "runs").glob("*.json")
    doc: dict[str, Any] = json.loads(path.read_text())
    return doc


# -- 1: a repository that moved ------------------------------------------------------------
@needs_bwrap
def test_a_moved_repository_is_found_through_repos_json(
    site: Site, gateway: FakeGateway, capsys: pytest.CaptureFixture[str]
) -> None:
    tasks, _ = site.mine(site.tmp)
    tasks[0]["smoke"] = True
    site.save(tasks)
    mdir = site.eval / "work" / "mirrors" / "tiny.git"
    git_text(mdir, "config", "--unset", "llm-gate.repository")  # a mirror of an older version
    before = site.taskset.read_bytes()

    moved = site.tmp / "archive" / "tiny-old"
    moved.parent.mkdir()
    site.repo.rename(moved)
    assert cli.main(["repoint", "--taskset", "v1"]) == 1
    assert cli.main(RUN) == 2
    assert f"the repository {site.repo} does not exist" in capsys.readouterr().out
    assert gateway.bodies == []

    site.write(source=str(moved))
    assert cli.main(["repoint", "--taskset", "v1"]) == 0
    assert "tiny: 1 tasks" in capsys.readouterr().out
    assert cli.main(RUN) == 0 and gateway.bodies
    doc = results(site)
    assert (doc["taskset_sha"], doc["lock_id"]) == ("abc", site.lock.lock_id)
    assert doc["results"][0]["error"] == "" and doc["skipped_tasks"] == []
    assert site.taskset.read_bytes() == before

    again = site.tmp / "third"  # now the mirror itself knows whose it is
    moved.rename(again)
    site.write(source=str(again))
    assert cli.main(["repoint", "--taskset", "v1"]) == 0
    assert git_text(mdir, "rev-parse", "HEAD") == git_text(again, "rev-parse", "HEAD")


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"python": "/no/such/python"}, "Python interpreter /no/such/python"),
        ({"ro_paths": ["/no/such/venv"]}, "ro_paths entry /no/such/venv"),
        ({"extra": {"node_modules": "/no/such/nm"}}, "node_modules folder /no/such/nm"),
        ({"id": "dev:other"}, "has no entry with the id dev:tiny"),
    ],
)
def test_what_is_not_there_stops_a_run_before_the_model(
    site: Site,
    gateway: FakeGateway,
    capsys: pytest.CaptureFixture[str],
    change: dict[str, Any],
    why: str,
) -> None:
    site.save([site.commit_task(["x"], MUL)])
    site.write(**change)
    assert cli.main(RUN) == 2 and why in capsys.readouterr().out
    assert cli.main(["repoint", "--taskset", "v1"]) == 1 and why in capsys.readouterr().out
    assert gateway.bodies == []
    (site.eval / "repos.json").unlink()
    assert cli.main(RUN) == 2 and "eval.repos" in capsys.readouterr().out


def test_a_lost_commit_names_its_task(
    site: Site, gateway: FakeGateway, capsys: pytest.CaptureFixture[str]
) -> None:
    task = site.commit_task(["x"], MUL)
    site.save([task])
    assert cli.main(["repoint", "--taskset", "v1"]) == 0
    # The history is rewritten: the mirror still holds the object, the repository
    # does not reach it any more.
    git_text(site.repo, "reset", "-q", "--hard", "HEAD~1")
    capsys.readouterr()
    assert cli.main(["repoint", "--taskset", "v1"]) == 1
    assert f"commit:tiny:x: commit {task['commit']} is not there" in capsys.readouterr().out
    assert cli.main(RUN) == 2
    assert f"commit:tiny:x needs {task['commit']}" in capsys.readouterr().out
    assert gateway.bodies == []


def test_resolving_keeps_what_was_mined_and_never_unblocks_a_file(site: Site) -> None:
    recorded = replace(site.spec, blocked=("old.key",), held_out=True)
    ts = {"repos": [recorded.to_json()], "tasks": [{"id": "a", "repo": "tiny"}]}
    site.row["secret_findings"] = [{"file": "new.key"}]
    site.write(name="renamed", source="", pythonpath=["src"])
    specs, problems = tasksets.resolve(ts, settings.repos_file(), settings.default_manifest())
    spec = specs["tiny"]
    assert problems == {} and spec.name == "tiny" and spec.held_out
    assert spec.blocked == ("new.key", "old.key")
    assert spec.source == str(site.repo)  # the manifest's, as for `build`
    assert spec.pythonpath == ("src",)


def test_a_failed_move_leaves_the_mirror_alone(site: Site, tmp_path: Path) -> None:
    mirrors = tmp_path / "m"
    mdir = mirror(site.spec, mirrors)
    refs = git_text(mdir, "show-ref")
    (tmp_path / "empty").mkdir()
    with pytest.raises(subprocess.CalledProcessError):
        mirror(replace(site.spec, source=str(tmp_path / "empty")), mirrors)
    assert git_text(mdir, "show-ref") == refs
    assert git_text(mdir, "config", "remote.origin.url").strip() == str(site.repo)


def test_the_leak_guard_covers_a_checkout_under_another_name() -> None:
    hits = [{"path": "/archive/tiny-old/calc.py"}, {"path": "/archive/tiny-older/x.py"}]
    kept = agent.rag_filter(hits, "tiny", source="/archive/tiny-old")
    assert kept == hits[1:]
    assert agent.rag_filter(hits, "", source="/archive/tiny-old") == hits  # question tasks


# -- 2: tests that pass with no change made ----------------------------------------------------
PASSES_ANYWAY = TEST_1 + "\n\ndef test_more():\n    assert add(1, 1) == 2\n"


@needs_bwrap
def test_a_new_test_that_passes_on_the_parent_is_no_task(home: Path) -> None:
    site = Site(
        home,
        {"calc.py": CALC_1, "tests/test_calc.py": TEST_1},
        {"calc.py": CALC_2, "tests/test_calc.py": PASSES_ANYWAY},
    )
    tasks, drops = site.mine(home)
    assert tasks == []
    assert drops.reasons["python"] == {"no test fails before the commit": 1}


@needs_bwrap
def test_a_file_that_cannot_be_imported_does_not_hide_the_others(home: Path) -> None:
    site = Site(
        home,
        {"calc.py": CALC_1, "tests/test_calc.py": TEST_1},
        {
            "calc.py": CALC_2,
            "tests/test_calc.py": PASSES_ANYWAY,
            "tests/test_mul.py": "from calc import mul\n\n\ndef test_mul():\n    assert mul(2, 2) == 4\n",
        },
    )
    ((task,), _) = site.mine(home)
    assert [t.rpartition("::")[2] for t in task["f2p"]] == ["test_mul"]
    assert [t.rpartition("::")[2] for t in task["p2p"]] == ["test_more"]


@needs_bwrap
def test_verify_lists_defective_tasks_and_run_skips_them(
    site: Site, gateway: FakeGateway, capsys: pytest.CaptureFixture[str]
) -> None:
    (good,), _ = site.mine(site.tmp)
    name = good["f2p"][0].replace("test_mul", "test_add")
    tasks = [
        good,
        # as an older version mined it: "new, so it must have failed"
        {**site.commit_task([name], ["tests/test_calc.py::test_add"]), "id": "commit:tiny:free"},
        {**site.commit_task(["no::such"], MUL), "id": "commit:tiny:never"},
        {**site.commit_task(["x"], MUL), "id": "commit:tiny:lost", "commit": "0" * 40},
        {
            "id": "question:tiny:q",
            "kind": "question",
            "repo": "tiny",
            "language": "python",
            "question": "Where?",
            "answer": {"path": "calc.py"},
            "metric": "facts",
        },
    ]
    for t in tasks:
        t["smoke"] = True
    site.save(tasks)
    before = site.taskset.read_bytes()
    assert cli.main(["verify", "--taskset", "v1"]) == 1
    listed = site.eval / "verify" / "v1.json"
    doc = json.loads(listed.read_text())
    assert doc["defective"] == {
        "commit:tiny:free": "its tests pass with no change made",
        "commit:tiny:never": "the reference solution does not pass",
        "commit:tiny:lost": f"commit {'0' * 40} is not in the repository",
    }
    assert doc["complete"] and doc["not_checked"] == {} and doc["tasks"] == 4
    assert gateway.bodies == [] and site.taskset.read_bytes() == before

    assert cli.main([*RUN, "--skip-tasks", str(listed)]) == 0
    result = results(site)
    assert [r["id"] for r in result["results"]] == [good["id"], "question:tiny:q"]
    assert result["skipped_tasks"] == sorted(doc["defective"]) and result["complete"]
    capsys.readouterr()
    assert "Tasks skipped by choice" in run.summary_md([result])
    other = {**result, "run_id": "b", "skipped_tasks": []}
    assert "did not skip the same tasks" in run.summary_md([result, other])


@needs_bwrap
def test_verify_does_not_blame_a_task_for_the_machine(
    site: Site, monkeypatch: pytest.MonkeyPatch
) -> None:
    site.save([site.commit_task(["x"], MUL)])
    site.write(python="")
    assert cli.main(["verify", "--taskset", "v1"]) == 1
    doc = json.loads((site.eval / "verify" / "v1.json").read_text())
    assert doc["defective"] == {} and "no Python test" in doc["not_checked"]["commit:tiny:x"]


def test_skip_lists(tmp_path: Path) -> None:
    ts = {"sha256": "abc", "tasks": [{"id": i, "kind": "commit"} for i in ("a", "b", "c")]}
    path = tmp_path / "ids"
    path.write_text("# flaky\nb\n\n")
    assert tasksets.read_skips(["a", str(path)], ts) == {"a", "b"}
    path.write_text("nope\n")
    with pytest.raises(tasksets.TaskSetError, match="not in this task set: nope"):
        tasksets.read_skips([str(path)], ts)
    with pytest.raises(tasksets.TaskSetError, match="neither a task"):
        tasksets.read_skips(["zzz"], ts)
    for doc, why in (
        ({"taskset_sha": "other", "complete": True}, "another task set"),
        ({"taskset_sha": "abc", "complete": False}, "did not finish"),
    ):
        path.write_text(json.dumps(doc))
        with pytest.raises(tasksets.TaskSetError, match=why):
            tasksets.read_skips([str(path)], ts)
    # A skipped task leaves a gap; --limit does not fill it with another one.
    cfg = run.RunConfig("m", False, 1, agent.Sampling(), subset="full", limit=2)
    cfg = replace(cfg, skip=frozenset({"a"}))
    assert [t["id"] for t in run.select(ts["tasks"], cfg)] == ["b"]


# -- 3: definitions that share a name -------------------------------------------------------------
BOX = '''class Box:
    @property
    def size(self):
        """How big."""
        value = self._size
        value += 0
        value -= 0
        return value

    @size.setter
    def size(self, new):
        if new < 0:
            raise ValueError(new)
        new += 0
        self._size = new


def twice(a):
    a += 1
    a -= 1
    a *= 2
    return a


def twice(a):
    a += 2
    a -= 2
    a *= 2
    return a
'''


def test_function_tasks_mask_the_definition_they_were_made_from(
    home: Path, gateway: FakeGateway
) -> None:
    site = Site(home, {"README": "x\n"}, {"box.py": BOX})
    site.write(python="", ro_paths=[])
    mdir = mirror(site.spec, home / "m")
    head = git_text(mdir, "rev-parse", "HEAD").strip()
    drops = mine.Drops()
    tasks = mine.mine_functions(mdir, site.spec, site.lock, head, home / "s", drops)
    assert drops.reasons["python"] == {"another definition has the same name and decorators": 2}
    by_id = {t["id"]: t for t in tasks}
    getter = by_id["function:tiny:box.py:Box.size@L3"]
    setter = by_id["function:tiny:box.py:Box.size@L11"]
    assert len(by_id) == 2

    for task, kept, gone, deco in (
        (getter, "self._size = new", "value = self._size", "@property"),
        (setter, "value = self._size", "self._size = new", "@size.setter"),
    ):
        gateway.script, gateway.bodies = [{"content": f"```python\n{task['original']}\n```"}], []
        cfg = run.RunConfig("gate-code", False, 1, agent.Sampling(), style=False)
        r = run.run_function(task, site.spec, mdir, home / "w", gateway, cfg)
        prompt = gateway.bodies[0]["messages"][0]["content"]
        assert kept in prompt and gone not in prompt and f"decorated `{deco}`" in prompt
        assert r["passed"] and r["similarity"] == 1.0
        shutil.rmtree(home / "w")
    old = {k: v for k, v in getter.items() if k != "lineno"}
    assert mine.find_function("box.py", BOX, old) is None


# -- 4: tests that are not stable -----------------------------------------------------------------
@needs_bwrap
def test_an_unstable_test_makes_no_task(site: Site, monkeypatch: pytest.MonkeyPatch) -> None:
    real, calls = mine.score.run_tests, []

    def flaky(root: Path, *a: Any, **k: Any) -> Any:
        """The clock: every second run of the same code fails."""
        out = real(root, *a, **k)
        calls.append(root)
        return (
            replace(out, outcomes=dict.fromkeys(out.outcomes, "failed")) if len(calls) == 2 else out
        )

    monkeypatch.setattr(mine.score, "run_tests", flaky)
    tasks, drops = site.mine(site.tmp)
    assert tasks == [] and drops.reasons["python"] == {mine.UNSTABLE: 1} and len(calls) == 2

    calls.clear()
    head = git_text(site.repo, "rev-parse", "HEAD").strip()
    mdir, drops = site.eval / "work" / "mirrors" / "tiny.git", mine.Drops()
    assert mine.mine_functions(mdir, site.spec, site.lock, head, site.tmp / "s", drops) == []
    assert drops.reasons["python"][mine.UNSTABLE] == 1

    calls.clear()
    task = site.commit_task(["x"], MUL)
    status = tasksets.verify_task(task, site.spec, mdir, site.tmp / "v")
    assert status == (tasksets.DEFECTIVE, mine.UNSTABLE)

    calls[:] = [site.tmp] * 2  # no more surprises; one run is enough when asked for
    tasks, _ = site.mine(site.tmp, verify_runs=1)
    assert len(tasks) == 1 and len(calls) == 4


def test_new_settings_have_defaults() -> None:
    assert settings.verify_runs() == 2 and settings.verify_runs({"verify_runs": 3}) == 3
    assert settings.repos_file() == settings.eval_dir() / "repos.json"
    assert settings.repos_file({"repos": "/r.json"}) == Path("/r.json")

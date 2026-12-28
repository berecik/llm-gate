# SPDX-License-Identifier: AGPL-3.0-or-later
"""git commands that change a repository: which run without asking, what holds them
back (secret files, protected paths, work thrown away, published commits), and that
a run which returns a diff neither loses it nor moves the owner's branches."""

from __future__ import annotations

import functools
import io
import itertools
import json
import re
import shlex
import subprocess
from collections.abc import Sequence
from pathlib import Path

import pytest
from agent_fake import FakeModel, text, tools

from llm_gate.agent import gitwrites
from llm_gate.agent.client import ChatClient
from llm_gate.agent.headless import Options, run_headless
from llm_gate.agent.permissions import RETURNS_DIFF, Policy, RuleSet
from llm_gate.agent.settings import Settings, agent_config
from llm_gate.agent.tools import ToolContext, all_tools
from llm_gate.agent.workspace import Tracker, Worktree

RULES = agent_config()["permissions"]


@pytest.fixture(autouse=True)
def own_git(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No configuration of the machine's, and an identity from here."""
    for name in ("GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE", "GIT_COMMON_DIR"):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / "gitconfig").write_text("[user]\n\tname = t\n\temail = t@example.invalid\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("LLM_GATE_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("LLM_GATE_PERMISSIONS", str(tmp_path / "none.yaml"))


def git(at: Path, *args: str) -> str:
    r = subprocess.run(["git", *args], cwd=at, capture_output=True, text=True, check=True)
    return r.stdout


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    root = tmp_path / "proj"
    for name in ("src/a.py", "src/b.py", "b.txt", "acceptance/x.py"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(f"{name}\n")
    (root / ".gitignore").write_text(".env\n*.log\n")
    (root / ".env").write_text("K=1\n")
    (root / "kept.log").write_text("tracked though ignored\n")
    git(root, "init", "-q", "-b", "main")
    git(root, "add", ".")
    git(root, "add", "-f", "kept.log")
    git(root, "commit", "-qm", "one")
    git(root, "branch", "topic")
    (root / "b.txt").write_text("two\n")
    git(root, "commit", "-qam", "two")
    return root


def policy(root: Path, *, returns_diff: bool = False) -> Policy:
    return Policy(root, base=RuleSet.of(RULES), returns_diff=returns_diff)


ALLOWED = [
    "git add src/a.py b.txt",
    "git add -A",
    "git add . && git commit -m 'a message'",
    "git status && git add -u",
    "git commit -am 'fix {a,b}'",
    "git commit --amend --no-edit",
    "LC_ALL=C timeout 60 git commit -q -m x",
    "git switch topic",
    "git switch -c new",
    "git checkout topic",
    "git checkout -b new main",
    "git checkout -- b.txt",
    "git checkout HEAD~1 b.txt",
    "git restore b.txt",
    "git restore --staged .",
    "git merge --no-ff topic",
    "git merge --abort",
    "git rebase HEAD~1",
    "git rebase --continue",
    "git cherry-pick topic",
    "git revert --no-edit HEAD",
    "git tag v1",
    "git tag -a v1 -m one",
    "git tag -l 'v*'",
    "git stash",
    "git stash push -m x",
    "git stash pop",
    "git stash apply",
    "git mv b.txt c.txt",
    "git mv src lib",
    "git rm b.txt",
    "git rm -r --cached src",
    "git reset",
    "git reset HEAD~1",
    "git reset --soft HEAD~1",
    "git -C src add a.py",
    "git worktree list",
    "git config --get user.name",
]
ASKED = [
    # values that may hold a password or token
    "git config --list",
    "git config -l",
    "git config --get remote.origin.url",
    "git config --get-regexp .",
    "git config --get http.https://example.org/.extraheader",
    # work thrown away
    "git reset --hard",
    "git reset --har",
    "git reset --merge",
    "git clean -fd",
    "git checkout .",
    "git checkout -- .",
    "git checkout src",
    "git checkout '*.py'",
    "git checkout src/*",
    "git checkout :/",
    "git checkout HEAD~1 -- src",
    "git checkout -f topic",
    "git checkout -B topic",
    "git switch -C topic",
    "git switch --discard-changes topic",
    "git restore .",
    "git restore 'src/*.py'",
    "git restore ':(top)b.txt'",
    "git restore --staged --worktree .",
    "git branch -D topic",
    "git branch -f topic",
    "git stash drop",
    "git stash clear",
    "git tag -d v1",
    "git tag -f v1",
    "git rm -f b.txt",
    "git rm -r .",
    "git rm '*.py'",
    "git mv -f b.txt src/a.py",
    # programs, editors, hooks, who commits
    "git rebase -x 'touch y' HEAD~1",
    "git rebase --exec=./x HEAD~1",
    "git rebase {-x,./x} HEAD~1",
    "git rebase -i HEAD~1",
    "git merge -s ./x topic",
    "git add -p",
    "git add -i",
    "git commit -p",
    "git commit -v --dry-run",
    "git commit -n -m x",
    "git commit --no-verify -m x",
    "git commit --no-veri -m x",
    "git commit -m x --author 'x <x@example.invalid>'",
    "git -c user.name=x commit -m x",
    "git -c core.hooksPath=/dev/null commit -m x",
    "GIT_AUTHOR_NAME=x git commit -m x",
    "export GIT_COMMITTER_EMAIL=x; git commit -m x",
    "SKIP=lint git commit -m x",
    "GIT_EDITOR=./x git commit",
    "GIT_DIR=x git add b.txt",
    "git --literal-pathspecs add b.txt",
    "git add --pathspec-from-file=list",
    # secrets
    "git commit -F .env",
    "git commit -F.env",
    "git tag -a v1 --file=.env",
    # not known before it runs
    "git add $F",
    'git commit -m "$(git log -1)"',
    # configuration, network, others
    "git config user.name x",
    "git config --global user.email x@example.invalid",
    "git config --get x --unset y",
    "git config --get x --file /etc/x",
    "git clone https://example.invalid/x",
    "git fetch",
    "git pull",
    "git remote add x https://example.invalid/x",
    "git remote set-url origin x",
    "git submodule update --init",
    "git worktree add ../x",
    "git init",
    "git init sub",
    "git update-ref refs/heads/main topic",
    "git gc",
    "git stash show --output=x",
    "git stash branch x",
]


def test_local_git_runs_and_the_rest_asks(repo: Path) -> None:
    pol = policy(repo)
    for verdict, commands in (("allow", ALLOWED), ("ask", ASKED)):
        for cmd in commands:
            d = pol.check_bash(cmd)
            assert d.verdict == verdict, (cmd, d.reason)


def test_push_stays_denied(repo: Path) -> None:
    for cmd in ("git push", "git push --force", "git add -A && git push"):
        for returns_diff in (False, True):
            assert policy(repo, returns_diff=returns_diff).check_bash(cmd).verdict == "deny", cmd


def test_the_owners_rule_lifts_what_asks(repo: Path) -> None:
    pol = policy(repo)
    d = pol.check_bash("git reset --hard HEAD~1")
    assert "throw work away" in d.reason
    pol.grant("bash", "git reset --hard")
    assert pol.check_bash("git reset --hard HEAD~1").allowed
    pol.grant("bash", "git fetch")
    assert pol.check_bash("git fetch origin").allowed


def test_init_outside_a_repository(tmp_path: Path) -> None:
    root = tmp_path / "plain"
    (root / ".llm-gate").mkdir(parents=True)
    (root / ".llm-gate/checks.yaml").write_text("checks: []\n")
    pol = policy(root)
    assert pol.check_bash("git init -q -b main").allowed
    assert pol.check_bash("git init .").allowed
    assert pol.check_bash("git init ../x").verdict == "deny"
    assert pol.check_bash("git init --template=/tmp/x").verdict == "ask"
    assert pol.check_bash("git init --separate-git-dir ../x").verdict == "ask"


def test_a_repository_larger_than_the_project(repo: Path) -> None:
    pol = policy(repo / "src")
    assert pol.check_bash("git commit -am x").verdict == "ask"
    assert "larger" in pol.check_bash("git add -A").reason


# -- secret files --------------------------------------------------------------------------


def test_a_secret_file_does_not_enter_the_history(repo: Path) -> None:
    pol = policy(repo)
    (repo / "conf").mkdir()
    (repo / "conf/server.key").write_text("k")
    for cmd in ("git add conf/server.key", "git add -f .env", "git -C conf add server.key"):
        d = pol.check_bash(cmd)
        assert d.verdict == "deny" and "into the history" in d.reason, cmd
    for cmd in (
        "git add -A",
        "git add .",
        "git add conf",
        "git add 'conf/*'",
        "git add -n --all",
        "git -C src add -A",
        "git stash -u",
        "git status; git add .",
    ):
        d = pol.check_bash(cmd)
        assert d.verdict == "ask" and "conf/server.key" in d.reason, cmd
        assert ".env" not in d.reason  # ignored
    for cmd in ("git add src", "git add -u", "git add -A -- ':!conf'", "git commit -am x"):
        assert pol.check_bash(cmd).allowed, cmd
    assert ".env" in pol.check_bash("git add -f .").reason


def test_an_ignore_rule_that_the_line_itself_changes(repo: Path) -> None:
    pol = policy(repo)
    assert pol.check_bash("git add -A").allowed
    for first in ("echo > .gitignore", "git rm .gitignore", "git checkout topic"):
        d = pol.check_bash(f"{first} && git add -A")
        assert d.verdict == "ask" and ".env" in d.reason, first


def test_a_tracked_secret_file_that_changed(repo: Path) -> None:
    (repo / "x.key").write_text("k")
    git(repo, "add", "x.key")
    git(repo, "commit", "-qm", "the owner did it")
    pol = policy(repo)
    assert pol.check_bash("git commit -am x").allowed and pol.check_bash("git add .").allowed
    (repo / "x.key").write_text("k2")
    for cmd in ("git commit -am x", "git add -u", "git add .", "git commit . -m x"):
        d = pol.check_bash(cmd)
        assert d.verdict == "ask" and "x.key" in d.reason, cmd
    d = pol.check_bash("git mv x.key x.txt")
    assert d.verdict == "deny" and "plain name" in d.reason


# -- write rules ---------------------------------------------------------------------------


def test_protected_paths_hold_for_git(repo: Path) -> None:
    for returns_diff in (False, True):
        pol = policy(repo, returns_diff=returns_diff)
        pol.forbid("write", "acceptance/**")
        for cmd in (
            "git rm acceptance/x.py",
            "git rm -r acceptance",
            "git mv acceptance old",
            "git mv b.txt acceptance/x.py",
            "git mv b.txt acceptance",
            "git restore acceptance/x.py",
            "git checkout HEAD~1 -- acceptance/x.py",
            "git restore .",
        ):
            d = pol.check_bash(cmd)
            assert d.verdict == "deny" and "acceptance/" in d.reason, cmd
        assert pol.check_bash("git add acceptance/x.py").allowed
        assert pol.check_bash("git mv b.txt ../b.txt").verdict == "deny"
        assert pol.check_bash("git mv b.txt .llm-gate/permissions.yaml").verdict == "deny"


# -- published commits ---------------------------------------------------------------------


def test_published_commits_are_not_rewritten(repo: Path, tmp_path: Path) -> None:
    pol = policy(repo)
    amend = "git commit --amend --no-edit"
    assert pol.check_bash("git rebase HEAD~1").allowed and pol.check_bash(amend).allowed
    git(tmp_path, "init", "-q", "--bare", "remote.git")
    git(repo, "remote", "add", "origin", str(tmp_path / "remote.git"))
    git(repo, "push", "-q", "origin", "main")
    for cmd in ("git rebase HEAD~1", "git rebase --onto topic HEAD~1", amend):
        d = pol.check_bash(cmd)
        assert d.verdict == "ask" and "rewrite" in d.reason, cmd
    (repo / "new.py").write_text("x")
    git(repo, "add", "new.py")
    git(repo, "commit", "-qm", "three")
    assert pol.check_bash("git rebase HEAD~1").allowed and pol.check_bash(amend).allowed
    assert pol.check_bash("git rebase origin/main").allowed
    assert pol.check_bash("git rebase HEAD~2").verdict == "ask"
    assert pol.check_bash("git rebase nothing").verdict == "ask"  # not known


# -- running them --------------------------------------------------------------------------


def context(root: Path) -> ToolContext:
    s = Settings.from_config(agent_config())
    return ToolContext(root, policy(root), s)


def bash(ctx: ToolContext, command: str) -> str:
    return all_tools()["bash"].run({"command": command}, ctx).text


def test_no_identity_is_reported_not_invented(
    repo: Path, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    (tmp_path / "gitconfig").write_text("[user]\n\tuseConfigOnly = true\n")
    out = bash(context(repo), "git commit --allow-empty -m x")
    assert "Do not set or invent them" in out and "[exit code 128]" in out


def test_no_editor_opens(repo: Path) -> None:
    ctx = context(repo)
    git(repo, "config", "core.editor", "touch opened; false")
    assert "[exit code 1]" in bash(ctx, "git commit --allow-empty")  # an empty message
    assert "[exit code 0]" in bash(ctx, "git commit --amend --allow-empty")
    assert not (repo / "opened").exists()


def test_the_diff_of_a_run_that_commits_and_switches(repo: Path) -> None:
    t = Tracker(repo)
    t.start()
    ctx = context(repo)
    (repo / "src/a.py").write_text("new\n")
    bash(ctx, "git add -A && git commit -qm x && git switch -qc other")
    bash(ctx, "git rm -q --cached kept.log && git commit -qm y")  # it stays as a file
    diff, files = t.result({})
    assert files == [{"path": "src/a.py", "change": "modified"}] and "+new" in diff


# -- a run that returns a diff -------------------------------------------------------------

IN_A_WORKTREE = {
    "deny": [
        "git commit -am x",
        "git add -A && git commit -m x",
        "sh -c 'git commit -m x'",
        "X=commit; git $X -m x",
        "git switch topic",
        "git switch -C topic",
        "git checkout topic",
        "git checkout -b new",
        "git merge topic",
        "git rebase topic",
        "git cherry-pick topic",
        "git revert HEAD",
        "git tag v1",
        "git tag -d v1",
        "git stash",
        "git stash pop",
        "git stash drop",
        "git reset HEAD~1",
        "git reset --hard HEAD~1",
        "git branch new",
        "git branch -f topic",
        "git branch -D topic",
        "git update-ref refs/heads/main topic",
        "git symbolic-ref HEAD refs/heads/main",
        "git worktree add ../x",
        "git worktree remove x",
        "git worktree prune",
        "git gc",
        "git prune",
        "git reflog expire --all",
        "git init sub",
        "git pull",
    ],
    "allow": [
        "git add -A",
        "git mv b.txt c.txt",
        "git rm b.txt",
        "git restore -- b.txt",
        "git checkout HEAD~1 -- b.txt",
        "git checkout -- b.txt",
        "git reset",
        "git reset -q HEAD",
        "git reset -- b.txt",
        "git tag -l",
        "git branch",
        "git stash list",
        "git worktree list",
        "git diff",
    ],
}


def test_what_a_worktree_run_may_do(repo: Path) -> None:
    pol, granted = policy(repo, returns_diff=True), policy(repo, returns_diff=True)
    granted.grant("bash", "git")  # no rule lifts it: the branches are the owner's
    granted.grant("bash", "sh")
    for verdict, commands in IN_A_WORKTREE.items():
        for cmd in commands:
            d = pol.check_bash(cmd)
            assert d.verdict == verdict, (cmd, d.reason)
            if verdict == "deny":
                assert RETURNS_DIFF in d.reason, cmd
                assert granted.check_bash(cmd).verdict == "deny", cmd


def test_the_diff_of_a_worktree_is_the_net_change(repo: Path) -> None:
    """Also when a program in it moves ``HEAD`` all the same."""
    wt = Worktree.create(repo, "one")
    try:
        (wt.path / "src/a.py").write_text("new\n")
        want = wt.diff()
        assert [f["path"] for f in want[1]] == ["src/a.py"]
        for args in (
            ["add", "-A"],
            ["commit", "-qm", "x"],
            ["reset", "-q", "HEAD~1"],
            ["rm", "-q", "--cached", "kept.log"],
            ["commit", "-qam", "y"],
            ["switch", "-qc", "mine"],
        ):
            git(wt.path, *args)
            assert wt.diff() == want, args
        (wt.path / "b.txt").unlink()
        git(wt.path, "restore", "b.txt")
        git(wt.path, "mv", "src/b.py", "src/c.py")
        assert {f["path"] for f in wt.diff()[1]} == {"src/a.py", "src/b.py", "src/c.py"}
        # Why a stash is refused there: the files lose the change, the owner gets a stash.
        git(wt.path, "stash")
        assert [f["path"] for f in wt.diff()[1]] == ["src/a.py"]
        assert git(repo, "stash", "list")
    finally:
        wt.remove()


def refs(root: Path) -> str:
    return git(root, "for-each-ref") + git(root, "stash", "list") + git(root, "status", "-sb")


def test_a_worktree_run_end_to_end(repo: Path, tmp_path: Path) -> None:
    calls = [
        ("write", {"path": "src/new.py", "content": "x = 1\n"}),
        ("move", {"source": "src/b.py", "destination": "lib/b.py"}),
        *(
            ("bash", {"command": c})
            for c in (
                "git add -A",
                "git commit -m x",
                "git switch topic",
                "git stash",
                "git rm b.txt",
            )
        ),
    ]
    before = refs(repo)
    with FakeModel([*(tools(c) for c in calls), text("done")]) as fake:
        s = Settings.from_config(agent_config())
        out = io.StringIO()
        code = run_headless(
            Options(repo, worktree=True),
            "do it",
            output="json",
            out=out,
            settings=s,
            client=ChatClient(fake.url, "t"),
            session_dir=tmp_path / "sessions",
        )
    res = json.loads(out.getvalue())
    assert code == 3 and [r["target"] for r in res["refused"]] == [
        "git commit -m x",
        "git switch topic",
        "git stash",
    ]
    assert {(f["path"], f["change"]) for f in res["files_changed"]} == {
        ("src/new.py", "added"),
        ("src/b.py", "deleted"),
        ("lib/b.py", "added"),
        ("b.txt", "deleted"),
    }
    assert refs(repo) == before
    subprocess.run(["git", "apply"], cwd=repo, input=res["diff"], text=True, check=True)
    assert (repo / "lib/b.py").is_file() and not (repo / "b.txt").exists()


# -- old and new ---------------------------------------------------------------------------


def test_only_the_listed_commands_changed(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """The shipped rules with and without the git commands of this list: nothing that
    was denied is allowed, and no other line has another verdict."""
    # Nothing changes here while it looks at 2600 lines, twice: what git says of the
    # repository, and the words of a rule, are found out once.
    words, ask = functools.cache(shlex.split), gitwrites._ask_git
    said: dict[str, str | None] = {}

    def ask_once(at: Path, args: Sequence[str], **env: str) -> str | None:
        key = repr((at, [*args], env))
        if key not in said:
            said[key] = ask(at, args, **env)
        return said[key]

    monkeypatch.setattr(shlex, "split", lambda *a, **kw: [*words(*a, **kw)])
    monkeypatch.setattr(gitwrites, "_ask_git", ask_once)
    listed = [r for r in RULES["allow"]["bash"] if r.split()[1:2] and r.startswith("git ")]
    listed = [r for r in listed if r.split()[1] in gitwrites._COMMANDS and r != "git stash list"]
    assert len(listed) == 18
    old_rules = {**RULES, "allow": {"bash": [r for r in RULES["allow"]["bash"] if r not in listed]}}
    old, new = Policy(repo, base=RuleSet.of(old_rules)), policy(repo)
    subs = [*(r.removeprefix("git ") for r in listed)]
    subs += ["push", "clone", "fetch", "pull", "clean", "gc", "branch", "remote", "status", "diff"]
    subs += ["update-ref", "worktree add x", "config", "log -p", "stash drop", "stash show"]
    options = ["", "-f", "-n", "--hard", "-x ./x", "--output=o", "-m x", "-F .env"]
    ends = ["", ".", "b.txt", ".env", "topic", "../x", "$X", "b.txt && git push"]
    lines = [f"git {' '.join(x)}" for x in itertools.product(subs, options, ends)]
    lines += [
        f"{p} {o} {e}"
        for p in ("ls", "rm", "mv", "cat", "curl", "sudo ls", "pytest")
        for o in options
        for e in ends
    ]
    changed = 0
    for line in lines:
        a, b = old.check_bash(line).verdict, new.check_bash(line).verdict
        if a != b:
            changed += 1
            assert a == "ask", (line, a, b)
            assert any(re.match(re.escape(r) + r"\b", line) for r in listed), line
    assert changed > 100

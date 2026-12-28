# SPDX-License-Identifier: AGPL-3.0-or-later
"""A command that would print a secret-looking file of the project is refused
like a read of it: named by a glob, a variable or in git's history, or met by a
recursive search, a patch or ``git grep``. And none of these is refused when there
is no such file."""

from __future__ import annotations

import hashlib
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from llm_gate.agent import gitindex, searches
from llm_gate.agent.permissions import Policy, RuleSet
from llm_gate.agent.settings import Settings, agent_config
from llm_gate.agent.tools import ToolContext, all_tools

SECRET = "sekret-value"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    r = tmp_path / "proj"
    for name in ("src/a.py", "sub/deep/b.py", "conf/server.key", ".env", "clean/x.txt"):
        (r / name).parent.mkdir(parents=True, exist_ok=True)
        (r / name).write_text(SECRET + "\n")
    for name in ("node_modules/p/.env", "lib/site-packages/certifi/cacert.pem", ".git/x.key"):
        (r / name).parent.mkdir(parents=True, exist_ok=True)
        (r / name).write_text(SECRET + "\n")
    return r


@pytest.fixture(autouse=True)
def no_git_places(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE", "GIT_COMMON_DIR"):
        monkeypatch.delenv(name, raising=False)  # a git hook that runs the tests sets them


def policy(root: Path, **kw: Path) -> Policy:
    return Policy(root, base=RuleSet.of(agent_config()["permissions"]), links=kw)


def test_it_would_print_a_secret_file(root: Path) -> None:
    for cmd in (
        "git show HEAD:.env",
        "git show HEAD~2:conf/old.pem",  # not there now
        "git show :.env",
        "git show :0:.env",
        "git -C sub show HEAD:./.env",
        "git --no-pager show 'HEAD:.env' | head",
        "git diff HEAD~1 -- gone.key",
        "git log -p -- '*.pem'",
        "git blame .env",
        "cat .en?",
        "cat .e*",
        "head -3 conf/*",
        "cat .en{v,x}",
        "cat .{e,f}nv*",
        "cat .{.,}/../x",
        "tail -n 5 .env",
        "sed -n '1,5p' .env",
        "sort .env",
        "sh -c 'cat .env'",
        "grep -rn x .",
        "grep -rn x",
        "grep -r x src conf",
        "grep -R x .",
        "grep --recursive x .",
        "grep --rec x .",
        "grep -d recurse x .",
        "grep --directories=recurse x .",
        "grep -nr -e x .",
        "grep -r --max-count 3 x",
        "grep -rA 3 x .",
        "grep -r --include='*.env' --include='*.key' x .",
        "grep -r --exclude='*.py' x .",
        "cd sub && grep -r x ..",
        "grep -r x *",
        "grep -r x node_modules/p",  # named, so looked into
        "egrep -r x .",
        "/usr/bin/grep -r x .",
        "grep -r --exclude=.env x .",  # conf/server.key is left
        "ls | grep -r x .",
        "rg x",
        "rg x conf",
        "rg -e x",
        "rg --hidden --glob '!*.key' x",
        "rg -uu -g '!*.key' x",
        "rg -g '*' -g '!*.key' x",
        "rg -g '!*.key' -g '*.key' x",
        "RIPGREP_CONFIG_PATH=rc rg x clean",
    ):
        d = policy(root).check_bash(cmd)
        assert d.verdict == "ask", cmd


def test_it_would_not(root: Path) -> None:
    for cmd in (
        "git show HEAD:src/a.py",
        "git show HEAD -- src",
        "git diff main..topic -- src",
        "git log --format='%an: %s' -- src/a.py",
        "cat src/*.py",
        "cat src/{a,b}.py",
        "ls *",
        "head -3 clean/*",
        "grep -rn x src",
        "grep -r x src sub clean",
        "grep -n x src/a.py",
        "grep -r --include='*.py' x .",
        "grep -r --exclude=.env --exclude='*.key' x .",
        "grep -r --exclude .envrc --exclude=.env --exclude-dir=conf x .",
        "cat src/a.py | grep x",
        "rg x src",
        "rg -g '!*.key' x",
        "rg --glob '!conf/**' x",
        "rg -g '*.py' x",
        "cat src/a.py | rg x",
        "grep -r x lib",
        "find . -name '*.py'",
        "jq '{a,b}' clean/x.txt",
    ):
        d = policy(root).check_bash(cmd)
        assert d.verdict == "allow", (cmd, d.reason)


@pytest.mark.parametrize("cmd", ["grep -rn x .", "rg --hidden x", "grep -Rn x . sub"])
def test_the_options_it_names_are_enough(root: Path, cmd: str) -> None:
    (root / ".config").mkdir()
    (root / ".config" / "tool.toml").write_text(SECRET)
    (root / "odd[1].key").write_text(SECRET)
    pol = policy(root)
    d = pol.check_bash(cmd)
    assert d.verdict == "ask" and ".env" in d.reason and "secret-looking" in d.reason
    options = re.sub(r".*leave them out with ", "", d.reason)
    again = f"{cmd} {options}"
    assert pol.check_bash(again).allowed, (again, pol.check_bash(again).reason)
    if shutil.which(cmd.split()[0]):
        r = subprocess.run(
            ["sh", "-c", again.replace(" x", " sekret", 1)],
            cwd=root,
            capture_output=True,
            text=True,
            check=False,
            stdin=subprocess.DEVNULL,
        )
        assert "src/a.py" in r.stdout
        assert not re.search(r"^(\./)?(\.env|conf/|\.config|odd)", r.stdout, re.MULTILINE)


def test_the_owners_read_rules_count(root: Path) -> None:
    pol = policy(root)
    pol.grant("read", ".env")
    assert pol.check_bash("git show HEAD:.env").allowed
    assert pol.check_bash("grep -r x . --exclude='*.key'").allowed
    pol.forbid("read", "conf/server.key")
    assert pol.check_bash("grep -r x conf").verdict == "deny"


def test_links_are_followed_only_when_the_search_does(root: Path, tmp_path: Path) -> None:
    outside, env = tmp_path / "other", tmp_path / "env"
    for d in (outside, env):
        d.mkdir()
        (d / "t.txt").write_text(SECRET)
    for p in (root / ".env", root / "conf" / "server.key"):
        p.unlink()
    (root / "src" / "away").symlink_to(outside)
    (root / "src" / "loop").symlink_to(root / "src")
    (root / ".venv").symlink_to(env)
    pol = policy(root, **{".venv": env})
    assert pol.check_bash("grep -r x .").allowed and pol.check_bash("rg x").allowed
    for cmd in ("grep -R x .", "rg -L x"):
        d = pol.check_bash(cmd)
        assert d.verdict == "ask" and "src/away" in d.reason and ".venv" not in d.reason
    assert pol.check_bash("grep -R x . --exclude-dir=away").allowed
    (env / ".env").write_text(SECRET)
    d = pol.check_bash("grep -R x . --exclude-dir=away")
    assert d.verdict == "ask" and d.reason.endswith("leave them out with --exclude=.env")


def test_a_refused_search_names_the_tool_that_may_do_it(root: Path) -> None:
    from agent_fake import FakeModel, text, tools

    from llm_gate.agent.cascade import LocalWorker
    from llm_gate.agent.settings import Settings, agent_config

    for cmd in ("grep -rn x .", "rg --hidden x"):
        reason = policy(root).check_bash(cmd).reason
        assert (
            "; use the grep tool: it searches all the others and skips secret-looking files by name, or leave them out"
            in reason
        )

    with FakeModel([tools(("bash", {"command": "grep -rn x ."})), text("ok")]) as fake:
        cfg = agent_config()
        cfg["gate_urls"] = [fake.url]

        def settings() -> Settings:
            return Settings.from_config(cfg, environ={"LLM_GATE_TOKEN": "t0ken"})

        worker = LocalWorker(settings_factory=settings, session_dir=root.parent / "sessions")
        wr = worker.run(root, "look", "gate-code-fast", resume=None, max_steps=3, max_time=30)
        said = fake.bodies[1]["messages"][-1]["content"]
    assert len(wr.refused) == 1  # it is still refused
    assert "Search with the grep tool now, and do not try the same thing another way" in said


def test_the_look_is_bounded(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(searches, "MAX_ENTRIES", 5)
    d = policy(root).check_bash("grep -r x .")
    assert d.verdict == "ask" and "smaller folder" in d.reason
    assert policy(root).check_bash("grep -r x clean").allowed


# -- git: patches and `git grep` ---------------------------------------------------------

PATCHES = [
    "git diff",
    "git diff --cached",
    "git diff HEAD~1",
    "git diff main..topic",
    "git diff main topic",
    "git diff --stat -p",
    "git diff --stat -U1",
    "git diff --quiet --no-quiet",
    "git diff -S --stat",  # the text it looks for
    "git diff --check",
    "git log -p",
    "git log --patch",
    "git log -u",
    "git log -3 -wp",
    "git log --oneline --cc",
    "git show",
    "git show HEAD",
    "git show topic --format=%s",
    "git show ':/fix: a'",  # a commit, by its message
    "git show 'HEAD^{/fix: a}'",
    "git stash list -p",
    "git status -v",
    "git --no-pager diff | head",
]
ASKED = ["git stash show -p", "git stash show -U1", "git format-patch --stdout HEAD~1"]
GREPS = ["git grep x", "git grep -n -e x", "git grep -l x", "git grep -c x HEAD", "git grep -- x"]


def test_git_prints_what_is_in_scope(root: Path) -> None:
    pol = policy(root)
    for rule in ("git stash show", "git format-patch"):  # not on the shipped list
        pol.grant("bash", rule)
    for cmd in (*PATCHES, *ASKED, *GREPS):
        d = pol.check_bash(cmd)
        assert d.verdict == "ask" and ".env" in d.reason and "secret-looking" in d.reason, cmd
        assert [a for _, a in d.needs] == [""], cmd
        assert "secret file" in d.needs[0][0], cmd
    for name in (".env", "conf/server.key"):
        (root / name).unlink()
    for cmd in (*PATCHES, *ASKED, *GREPS):
        assert pol.check_bash(cmd).allowed, (cmd, pol.check_bash(cmd).reason)


def test_git_without_the_content(root: Path) -> None:
    pol = policy(root)
    pol.grant("bash", "git stash show")
    for option in (
        *("--stat", "--name-only", "--name-status", "--shortstat", "--numstat", "--no-patch"),
        *("-s", "--quiet", "--raw", "--summary", "--stat=100"),
    ):
        for cmd in ("diff", "diff --cached", "diff main..topic", "log", "show HEAD", "stash show"):
            d = pol.check_bash(f"git {cmd} {option}")
            assert d.allowed, (cmd, option, d.reason)


def test_git_pathspecs(root: Path) -> None:
    clean = [
        "src",
        "src sub",
        "'*.py'",
        "src/a.py",
        "':/src'",
        "':(top)src'",
        "gone.py",
        "'s*'",
    ]
    clean += [". ':!conf' ':!.e*'", "':(exclude)conf' ':^.e*'"]
    covers = [".", "conf", "src conf", "'c*'", "'con?/*'", "'[c]onf'", "':(icase)CONF'", "$X"]
    covers += ["':!conf'", "'*.pem'", "':(exclude,glob)*.key' ':!.e*'", "{src,conf}", "../proj"]
    pol = policy(root)
    for cmd in ("git diff", "git log -p", "git show HEAD", "git grep x"):
        for paths in clean:
            d = pol.check_bash(f"{cmd} -- {paths}")
            assert d.allowed, (cmd, paths, d.reason)
        assert pol.check_bash(f"{cmd} src").allowed, cmd
        for paths in covers:
            assert pol.check_bash(f"{cmd} -- {paths}").verdict == "ask", (cmd, paths)
        # A word that is not surely a path does not make the scope smaller.
        assert pol.check_bash(f"{cmd} main").verdict == "ask", cmd
        assert pol.check_bash(f"{cmd} $X src").verdict == "ask", cmd
        assert (
            pol.check_bash(f"{cmd.replace('git', 'git --glob-pathspecs')} -- src").verdict == "ask"
        ), cmd


def test_git_scope_is_the_repository_or_the_folder(root: Path) -> None:
    pol = policy(root)
    # A patch is of the whole repository, a search of the folder it runs in.
    assert pol.check_bash("cd src && git diff").verdict == "ask"
    assert pol.check_bash("git -C src diff").verdict == "ask"
    assert pol.check_bash("cd src && git grep x").allowed
    assert pol.check_bash("git -C src grep x").allowed
    assert pol.check_bash("git -C conf grep x").verdict == "ask"
    assert pol.check_bash("git -C sub -C ../conf grep x").verdict == "ask"
    assert pol.check_bash("cd src && git diff -- .").allowed
    # Folders of older states.
    assert pol.check_bash("git diff HEAD~1:conf HEAD:conf").verdict == "ask"
    assert pol.check_bash("git diff HEAD~1:src HEAD:src").allowed
    assert pol.check_bash("git grep x HEAD:conf").verdict == "ask"
    assert pol.check_bash("git diff --no-index src conf -- ':!conf'").verdict == "ask"
    assert pol.check_bash("git diff --no-index src sub").allowed
    # Lines of one file, or all the files of the commits that touch a path.
    assert pol.check_bash("git log -L1,5:src/a.py").allowed
    assert pol.check_bash("git log -L1,5:conf/server.key").verdict == "ask"
    assert pol.check_bash("git log -p --full-diff -- src").verdict == "ask"


def test_a_project_below_the_top_of_its_repository(root: Path) -> None:
    pol = policy(root / "src")
    d = pol.check_bash("git diff")
    assert d.verdict == "ask" and ".env" in d.reason
    assert pol.check_bash("git diff -- .").allowed and pol.check_bash("git grep x").allowed


def test_what_the_refusal_of_a_git_command_says(root: Path) -> None:
    (root / ".config").mkdir()
    (root / ".config" / "tool.toml").write_text(SECRET)
    (root / "odd[1].key").write_text(SECRET)
    pol = policy(root)
    d = pol.check_bash("git diff")
    assert "after `--`" in d.reason and "--stat" in d.reason
    assert d.needs == [("a git command that would print a secret file", "")]
    d = pol.check_bash("git grep x")
    assert d.needs == [("a search that would print a secret file", "")]
    again = "git grep x " + re.sub(r".*leave them out with ", "", d.reason)
    assert pol.check_bash(again).allowed, (again, pol.check_bash(again).reason)
    if shutil.which("git"):
        shutil.rmtree(root / ".git")
        for cmd in ("git init -q", "git add -f -- .", again.replace(" x ", " sekret ", 1)):
            r = subprocess.run(
                ["sh", "-c", cmd], cwd=root, capture_output=True, text=True, check=True
            )
        assert "src/a.py" in r.stdout
        assert not re.search(r"^(\.env|conf/|\.config|odd)", r.stdout, re.MULTILINE)


def test_read_rules_and_the_bound_hold_for_git(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pol = policy(root)
    pol.grant("read", ".env")
    assert pol.check_bash("git diff").verdict == "ask"
    pol.grant("read", "conf/**")
    assert pol.check_bash("git diff").allowed
    pol.forbid("read", ".env")
    assert pol.check_bash("git diff").verdict == "deny"
    monkeypatch.setattr(searches, "MAX_ENTRIES", 5)
    d = policy(root).check_bash("git diff")
    assert d.verdict == "ask" and "too many files" in d.reason
    assert policy(root).check_bash("git diff -- src").allowed


# -- a path in a variable of the same line -----------------------------------------------


def test_a_path_in_a_variable(root: Path) -> None:
    for cmd in (
        "F=.env; cat $F",
        'F=.env && cat "$F"',
        "F='.env'\ncat ${F}",
        "F=.e; cat ${F}nv",
        "A=.env; F=$A; cat $F",
        "D=conf; cat $D/server.key",
        "F=.env; F=src/a.py; cat $F",  # which one holds is not followed
        "true || F=src/a.py; F=.env; cat $F",
        "F='src/a.py .env'; cat $F",
        "F='.e*'; cat $F",
        "F=.env; (cat $F)",
        "F=.env; echo $(cat $F)",
        "F=.env; git show HEAD:$F",
        "D=conf; git diff -- $D",
        "D=.; grep -r x $D",
        "D=src; git diff -- $D",  # as for grep -r: it may be another folder
        "F=.env; sh -c 'cat $F'",
        "F=.env sh -c 'cat $F'",
        "env F=.env sh -c 'cat $F'",
        "sh -c 'cat $1' _ .env",
        "sh -c 'cat \"$@\"' _ src/a.py .env",
        "F=/etc/hostname; cat $F",
        "A=xx; " + "A=$A$A; " * 40 + "cat $A",  # and it takes no time
        "; ".join(f"F=f{i}" for i in range(70)) + "; cat $F",
    ):
        assert policy(root).check_bash(cmd).verdict == "ask", cmd


def test_a_variable_set_by_a_command(root: Path) -> None:
    for how in ("export", "declare -x", "readonly"):
        pol = policy(root)
        pol.grant("bash", how)
        d = pol.check_bash(f"{how} F=.env; cat $F")
        assert d.verdict == "ask" and "secret" in d.reason, how
        assert pol.check_bash(f"{how} F=src/a.py; cat $F").allowed, how


def test_other_variables_stay_as_they_were(root: Path) -> None:
    for cmd in (
        "F=src/a.py; cat $F",
        'F=src/a.py && cat "$F" ${F}',
        "P='two words'; grep -n \"$P\" src/a.py",
        "F=.env; cat '$F'",
        "F=.env; cat src/a.py",
        "cat $F; F=.env",
        "cat src/$NAME",
        "sh -c 'cat $1' _ src/a.py",
    ):
        d = policy(root).check_bash(cmd)
        assert d.allowed, (cmd, d.reason)


def test_a_known_value_allows_nothing(root: Path) -> None:
    pol = policy(root)
    for cmd in ("P=ls; $P", "F=src/a.py; rm $F", "F=src/out; echo x > $F", "D=src; cd $D"):
        assert pol.check_bash(cmd).verdict == "ask", cmd
    assert pol.check_bash("F=../x; rm $F").verdict == "deny"  # as when it is written out


# -- git: what it tracks -----------------------------------------------------------------

PRINT_TRACKED = ["git diff", "git diff HEAD", "git log -p", "git show HEAD", "git grep foo"]


def git(at: Path, *args: str) -> str:
    who = ("-c", "user.name=t", "-c", "user.email=t@example.invalid", "-c", "commit.gpgsign=false")
    r = subprocess.run(["git", *who, *args], cwd=at, capture_output=True, text=True, check=True)
    return r.stdout


@pytest.fixture
def repo(root: Path) -> Path:
    """The project as a repository that ignores its secret files."""
    if not shutil.which("git"):
        pytest.skip("no git")
    shutil.rmtree(root / ".git")
    (root / ".gitignore").write_text(".env\n*.key\n")
    git(root, "init", "-q")
    git(root, "add", "src", "sub", "clean", ".gitignore")
    git(root, "commit", "-qm", "one")
    return root


def listed(root: Path) -> set[str]:
    return set(git(root, "ls-files", "-z").split("\0")) - {""}


@pytest.mark.parametrize("version", ["2", "3", "4"])
def test_the_index_is_read(repo: Path, version: str) -> None:
    long = "d" * 200 + "/" + "e" * 200
    for name in ("src/ż ó.py", "src/a", "src/ab", "src/abcdefg", f"{long}/x", f"{long}/y"):
        (repo / name).parent.mkdir(parents=True, exist_ok=True)
        (repo / name).write_text("x")
    git(repo, "add", "-N", "src/ab")  # needs the longer flags of version 3
    git(repo, "add", "src", "d" * 200)
    (repo / "later.py").write_text("x")
    if version != "2":
        git(repo, "add", "-N", "later.py")
    git(repo, "update-index", "--index-version", version)
    data = (repo / ".git" / "index").read_bytes()
    assert data[4:8] == bytes([0, 0, 0, int(version)])
    assert gitindex.tracked(repo) == listed(repo)


def test_the_index_of_a_worktree_and_of_sha256(repo: Path, tmp_path: Path) -> None:
    away = tmp_path / "away"
    git(repo, "worktree", "add", "-q", str(away))
    (away / "only.key").write_text(SECRET)
    git(away, "add", "-f", "only.key")
    assert gitindex.tracked(away) == listed(away) == listed(repo) | {"only.key"}
    assert policy(away).check_bash("git diff").verdict == "ask"
    assert policy(repo).check_bash("git diff").allowed
    other = tmp_path / "other"
    other.mkdir()
    git(other, "init", "-q", "--object-format=sha256")
    (other / "a.py").write_text("x")
    git(other, "add", "a.py")
    assert gitindex.tracked(other) == {"a.py"}


def spoil(repo: Path, how: str) -> None:
    index = repo / ".git" / "index"
    data = index.read_bytes()
    body = data[:-20]
    if how == "split":
        git(repo, "update-index", "--split-index")
    elif how == "sparse":
        git(repo, "sparse-checkout", "set", "--cone", "--sparse-index", "src")
    elif how == "missing":
        index.unlink()
    elif how == "empty":
        index.write_bytes(b"")
    elif how == "short":
        index.write_bytes(data[:100])
    elif how == "changed":
        index.write_bytes(data[:80] + b"?" + data[81:])
    else:
        body = {
            "signature": b"DIRX" + body[4:],
            "version": body[:4] + bytes([0, 0, 0, 5]) + body[8:],
            "count": body[:8] + bytes([0, 0, 0, 200]) + body[12:],
            "extension": body + b"new!" + bytes(4),
        }[how]
        index.write_bytes(body + hashlib.sha1(body, usedforsecurity=False).digest())


@pytest.mark.parametrize(
    "how",
    [
        *("split", "sparse", "missing", "empty", "short", "changed"),
        *("signature", "version", "count", "extension"),
    ],
)
def test_an_index_not_understood(repo: Path, how: str) -> None:
    assert policy(repo).check_bash("git diff").allowed
    spoil(repo, how)
    assert gitindex.tracked(repo) is None
    # Then the names in the working tree count.
    (repo / ".env").write_text(SECRET)
    for cmd in PRINT_TRACKED:
        assert policy(repo).check_bash(cmd).verdict == "ask", cmd


def test_a_big_index_is_not_read(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(gitindex, "MAX_BYTES", 100)
    assert gitindex.tracked(repo) is None
    assert policy(repo).check_bash("git diff").verdict == "ask"


def test_only_tracked_files_count(repo: Path) -> None:
    pol = policy(repo)
    pol.grant("bash", "git stash show")
    kept = [*PRINT_TRACKED, "git status -v", "git stash show -p", "git -C sub diff"]
    kept += ["git diff -- conf", "git status && git diff | head", "git grep GIT_DIR"]
    for cmd in kept:
        assert pol.check_bash(cmd).allowed, (cmd, pol.check_bash(cmd).reason)
    git(repo, "add", "-f", ".env")
    for cmd in [*PRINT_TRACKED, "git status -v", "git stash show -p", "git -C sub diff"]:
        d = pol.check_bash(cmd)
        assert d.verdict == "ask" and ".env" in d.reason and "server.key" not in d.reason, cmd
    assert pol.check_bash("git diff -- src conf").allowed
    (repo / ".env").unlink()  # its lines are still in the patch
    assert pol.check_bash("git diff").verdict == "ask"


def test_when_the_index_does_not_tell(repo: Path) -> None:
    for cmd in (
        "git grep --untracked x",
        "git grep --untr x",
        "git grep --no-index x",
        "git grep --no-exclude-standard --untracked x",
        "git diff --no-index src conf",
        "git diff /dev/null conf",
        "git stash show -p -u",
        "git stash show -p --include-untracked",
        "GIT_INDEX_FILE=x git diff",
        "GIT_DIR=x git diff",
        "env GIT_WORK_TREE=x git diff",
        "export GIT_DIR=x; git diff",
        "GIT_DIR=x sh -c 'git diff'",
        "git add -f .env && git diff --cached",
        "git add -f . ; git diff --cached",
        "git rm --cached .env; git diff HEAD",
        "git reset -q HEAD~1 && git diff",
        "git update-index --add x; git diff",
        "git read-tree HEAD~1; git diff",
        "git restore --staged . && git diff",
        "git checkout HEAD~1 -- . && git diff --cached",
        "sh -c 'git add -f .'; git diff --cached",
        "C=add; git $C -f . ; git diff --cached",
        "git diff --cached & git add -f .",
    ):
        pol = policy(repo)
        pol.grant("bash", "git")
        pol.grant("bash", "export")
        d = pol.check_bash(cmd)
        assert d.verdict == "ask" and "server.key" in d.reason, (cmd, d.reason)


def test_a_bare_git_asks_whatever_is_granted(repo: Path) -> None:
    # It would use the folder it stands in as the repository, with a `config` of its own.
    pol = policy(repo)
    pol.grant("bash", "git")
    d = pol.check_bash("git --bare diff")
    assert d.verdict == "ask" and "--bare" in d.reason, d.reason


def test_the_index_named_by_the_environment(repo: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GIT_INDEX_FILE", "elsewhere")
    assert policy(repo).check_bash("git diff").verdict == "ask"


# -- a source file called secrets ----------------------------------------------------------


@pytest.fixture
def vendored(tmp_path: Path) -> Path:
    r = tmp_path / "vendored"
    (r / "vendor").mkdir(parents=True)
    (r / "a.rs").write_text("fn a() {}\n")
    (r / "vendor" / "secrets.rs").write_text("pub struct Secrets { token: Option<String> }\n")
    return r


def test_a_source_file_called_secrets_is_a_secret_file(vendored: Path) -> None:
    for cmd in (
        *("grep -rn a .", "rg a", "cd vendor && grep -r a ."),
        *("cat vendor/secrets.rs", "grep -n a vendor/secrets.rs"),
    ):
        d = policy(vendored).check_bash(cmd)
        assert d.verdict == "ask", cmd
        if cmd.startswith(("grep -r", "rg", "cd")):
            assert "skips secret-looking files by name" in d.reason, cmd


def test_the_grep_tool_prints_nothing_of_it(vendored: Path) -> None:
    (vendored / "vendor" / "secrets.rs").write_text('pub const DB: &str = "correcthorse";\n')
    (vendored / "b.rs").write_text("pub const B: u8 = 1;\n")
    ctx = ToolContext(vendored, policy(vendored), Settings.from_config(agent_config()))
    out = all_tools()["grep"].run({"pattern": "pub const"}, ctx).text
    assert "b.rs" in out and "correcthorse" not in out and "vendor/secrets.rs" in out

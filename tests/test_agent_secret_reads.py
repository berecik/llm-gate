# SPDX-License-Identifier: AGPL-3.0-or-later
"""A command that would print a secret-looking file of the project is refused
like a read of it: named by a glob or in git's history, or met by a recursive
search. And a search is not refused when there is no such file."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

from llm_gate.agent import searches
from llm_gate.agent.permissions import Policy, RuleSet
from llm_gate.agent.settings import agent_config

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


def policy(root: Path, **kw: Path) -> Policy:
    return Policy(root, base=RuleSet.of(agent_config()["permissions"]), links=kw)


@pytest.mark.parametrize(
    "cmd",
    [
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
    ],
)
def test_it_would_print_a_secret_file(root: Path, cmd: str) -> None:
    d = policy(root).check_bash(cmd)
    assert d.verdict == "ask", cmd


@pytest.mark.parametrize(
    "cmd",
    [
        "git show HEAD:src/a.py",
        "git show HEAD",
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
    ],
)
def test_it_would_not(root: Path, cmd: str) -> None:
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


def test_the_look_is_bounded(root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(searches, "MAX_ENTRIES", 5)
    d = policy(root).check_bash("grep -r x .")
    assert d.verdict == "ask" and "smaller folder" in d.reason
    assert policy(root).check_bash("grep -r x clean").allowed

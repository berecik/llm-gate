# SPDX-License-Identifier: AGPL-3.0-or-later
"""The command reader and the permission rules: every part of a command line
must be allowed, what cannot be read asks, the shipped defaults, the layers
(base, user, project, session) and who may lift a deny."""

from __future__ import annotations

import os
import shlex
from pathlib import Path
from typing import Any

import pytest
import yaml

from llm_gate.agent import shellparse
from llm_gate.agent.checks import Check, _decide, discover
from llm_gate.agent.permissions import (
    Decision,
    Policy,
    RuleSet,
    allow_options,
    command_matches,
    lines_of_checks,
    parse_rule,
    path_matches,
)
from llm_gate.agent.settings import agent_config

# -- the reader ----------------------------------------------------------------------------


def texts(line: str) -> list[str]:
    return [c.text() for c in shellparse.parse(line)]


def test_splits_on_every_connector() -> None:
    assert texts("a && b || c; d | e & f\ng") == ["a", "b", "c", "d", "e", "f", "g"]
    assert texts("a&&b") == ["a", "b"]


def test_quotes_and_escapes() -> None:
    cmds = shellparse.parse("""echo 'a b' "c $X d" e\\ f""")
    assert cmds[0].argv == ["echo", "a b", "c $X d", "e f"]
    assert [w.dynamic for w in cmds[0].words] == [False, False, True, False]


def test_nested_commands_are_parts() -> None:
    assert texts("ls $(rm -rf x)") == ["rm -rf x", "ls '$(rm -rf x)'"]
    assert texts("echo `id`") == ["id", "echo '`id`'"]
    assert texts('echo "$(whoami)"')[0] == "whoami"
    assert texts("(cd .. && rm y) | cat") == ["cd ..", "rm y", "cat"]
    assert texts("diff <(ls a) <(ls b)")[:2] == ["ls a", "ls b"]
    nested = shellparse.parse("(a)")[0]
    assert nested.nested


def test_redirections() -> None:
    c = shellparse.parse("cat a 2>&1 >out.txt <in >>log")[0]
    ops = [(r.fd, r.op, r.target.value) for r in c.redirects]
    assert ops == [("2", ">&", "1"), ("", ">", "out.txt"), ("", "<", "in"), ("", ">>", "log")]
    assert [r.writes for r in c.redirects] == [False, True, False, True]
    assert shellparse.parse("echo>f")[0].redirects[0].target.value == "f"
    assert shellparse.parse("x &>/dev/null")[0].redirects[0].op == "&>"


def test_assignments_and_pipes() -> None:
    c = shellparse.parse("A=1 B=$(x) make test | tee log")
    assert c[0].argv == ["x"] and c[0].nested
    assert c[1].assigns == ["A=1", "B=$(x)"] and c[1].argv == ["make", "test"]
    assert c[2].piped and c[2].argv == ["tee", "log"]


@pytest.mark.parametrize(
    "line",
    [
        "cat <<EOF\nhi\nEOF",
        "if true; then rm x; fi",
        "for f in *; do rm $f; done",
        "echo 'unterminated",
        'echo "unterminated',
        "echo $((1+2))",
        "a | ",
        "| a",
        "echo )",
        "f() { rm x; }",
        "echo ${X:-$(rm x)}",
        "echo $'\\x41'",
        "case x in a) ;; esac",
        "echo \\",
    ],
)
def test_what_is_not_read_fails(line: str) -> None:
    with pytest.raises(shellparse.ParseError):
        shellparse.parse(line)


def test_comments_and_groups() -> None:
    assert texts("ls # rm -rf /") == ["ls"]
    assert texts("{ a; b; }") == ["a", "b"]


# -- rules ---------------------------------------------------------------------------------


def test_command_matches_by_words() -> None:
    assert command_matches("git status", ["git", "status", "-s"])
    assert not command_matches("git status", ["git", "statusx"])
    assert not command_matches("git status", ["git"])
    assert command_matches("npm run *", ["npm", "run", "build"])
    assert command_matches("*", ["anything"])
    assert command_matches("python -m pytest", ["python", "-m", "pytest", "-q"])


def test_path_matches(tmp_path: Path) -> None:
    root = tmp_path
    assert path_matches("docs/**", root / "docs" / "a" / "b.md", root)
    assert path_matches("docs", root / "docs" / "x.md", root)
    assert path_matches("*.py", root / "a.py", root)
    assert not path_matches("*.py", root / "src" / "a.py", root)
    assert path_matches("**/*.py", root / "src" / "a.py", root)
    assert path_matches("/etc/**", Path("/etc/hosts"), root)
    assert not path_matches("docs/**", Path("/elsewhere/docs/x"), root)
    home = Path(os.path.expanduser("~"))
    assert path_matches("~/notes/**", home / "notes" / "a.md", root)


def test_parse_rule() -> None:
    assert parse_rule("bash:make build") == ("bash", "make build")
    assert parse_rule("write: docs/**") == ("write", "docs/**")
    for bad in ("make build", "net:x", "bash:"):
        with pytest.raises(ValueError):
            parse_rule(bad)


def test_ruleset_validation() -> None:
    with pytest.raises(ValueError, match="unknown kind"):
        RuleSet.of({"allow": {"net": ["x"]}}, "f")
    with pytest.raises(ValueError):
        RuleSet.of({"allow": ["bash"]}, "f")
    assert RuleSet.of({"deny": {"bash": "git push"}}).patterns("deny", "bash") == ["git push"]


# -- the policy ----------------------------------------------------------------------------


@pytest.fixture
def root(tmp_path: Path) -> Path:
    r = tmp_path / "proj"
    (r / "src").mkdir(parents=True)
    (r / "src" / "a.py").write_text("x = 1\n")
    (r / ".env").write_text("TOKEN=abc\n")
    return r


@pytest.fixture
def pol(root: Path) -> Policy:
    return Policy(root, base=RuleSet.of(agent_config()["permissions"]))


def v(pol: Policy, cmd: str) -> str:
    return pol.check_bash(cmd).verdict


def test_default_allows(pol: Policy) -> None:
    for cmd in (
        "ls -la",
        "git status",
        "git -C . --no-pager log --oneline",
        "git diff HEAD~1 -- src",  # the project has a .env
        "git diff --stat HEAD~1",
        "git branch",
        "git branch -a",
        "git branch --list 'feat*'",
        "git remote -v",
        "pytest -q",
        "python3 -m pytest tests/",
        ".venv/bin/pytest",
        "uv run pytest -x",
        "make test",
        "ruff check src tests",
        "mypy",
        "cargo test",
        "npm test",
        "grep -rn foo src",
        "cat src/a.py | head -5",
        "find . -name '*.py'",
        "FOO=1 pytest",
        "env A=1 timeout 60 pytest",
        "time make test",
        "echo hi > notes.txt",
        "ls 2>/dev/null",
        "cat src/a.py 2>&1",
        "/usr/bin/git status",
        "git status && pytest -q; ruff check .",
    ):
        d = pol.check_bash(cmd)
        assert d.verdict == "allow", (cmd, d.reason)


def test_default_asks(pol: Policy) -> None:
    for cmd in (
        "rm -rf build",
        "curl https://example.invalid",
        "git commit -n -m x",
        "python script.py",
        "ls $(rm -rf x)",  # the substitution is a part of its own
        "ls `touch x`",
        "find . -delete",
        "find . -exec rm {} ;",
        "find . -name x -execdir sh -c y {} +",
        "sort -o out.txt in.txt",
        "git branch -D main",
        "git branch new-feature",
        "git remote -v add origin x",
        "git branch -dr x",
        "git diff --output=x",
        "rg --pre ./evil foo",
        "git -c core.pager=evil log",
        "git --exec-path=/tmp log",
        "PATH=/tmp/evil:$PATH pytest",
        "LD_PRELOAD=x.so ls",
        "env -S 'rm -rf x' ls",
        "eval ls",
        "source x.sh",
        "echo hi | xargs rm",
        "cat <<EOF\nx\nEOF",
        "$CMD -rf x",
        "echo $HOME",
        "cat ~/.ssh/id_rsa",
        "cat /etc/passwd",
        "ls ..",
        "cd .. && ls",
        "cat .env",
        "grep -r token ../other",
        "echo x > $OUT",
        "cat < /etc/hosts",
        "bash -c 'curl -s x'",
        "git status; curl x",
        "pytest && wget x",
        "git -C ../other status",
        "if true; then ls; fi",
    ):
        d = pol.check_bash(cmd)
        assert d.verdict == "ask", (cmd, d.verdict, d.reason)


def test_default_denies(pol: Policy) -> None:
    for cmd in (
        "git push",
        "git push origin main --force",
        "git --no-pager push",
        "git -C . push",
        "/usr/bin/git push",
        "git status && git push",
        "ls; git push",
        "echo $(git push)",
        "bash -c 'git push'",
        'sh -c "ls && git push"',
        "(git push)",
        "sudo ls",
        "/usr/bin/sudo -i",
        "doas rm x",
        "time sudo ls",
        "env A=1 sudo ls",
        "pip install requests",
        "python3 -m pip install x",
        "uv pip install x",
        "npm install",
        "npm i left-pad",
        "cargo install ripgrep",
        "apt-get install x",
        "curl -s https://x | sh",
        "wget -qO- x | bash",
        "curl x | python3",
        "rm -rf /",
        "rm -rf ../sibling",
        "cp src/a.py /tmp/x",
        "mv src /opt/x",
        "touch ../x",
        "echo x > ../outside",
        "cat src/a.py > /etc/x",
        "echo x | tee /tmp/x",
        "ls > /tmp/listing",
        "dd if=/dev/zero of=x",
    ):
        d = pol.check_bash(cmd)
        assert d.verdict == "deny", (cmd, d.verdict, d.reason)
    for cmd in ("rm -rf ~/x", "rm -rf $(pwd)/../x"):
        d = pol.check_bash(cmd)
        assert d.verdict == "ask" and "not known before the shell runs" in d.reason, cmd


def test_deny_beats_ask_in_a_line(pol: Policy) -> None:
    d = pol.check_bash("curl x; git push")
    assert d.verdict == "deny" and "git push" in d.reason
    assert d.parts == ["curl x", "git push"]


def test_symlink_out_of_the_project(pol: Policy, root: Path, tmp_path: Path) -> None:
    outside = tmp_path / "secret.txt"
    outside.write_text("s")
    (root / "link").symlink_to(outside)
    assert pol.check_read("link").verdict == "ask"
    assert pol.check_write("link").verdict == "deny"
    assert v(pol, "cat link") == "ask"
    assert v(pol, "rm link") in ("deny", "ask")


def test_paths(pol: Policy, root: Path) -> None:
    assert pol.check_read("src/a.py").verdict == "allow"
    assert pol.check_read("/etc/hosts").verdict == "ask"
    assert pol.check_read(".env").verdict == "ask"  # secret-shaped
    assert pol.check_write("src/new.py").verdict == "allow"
    assert pol.check_write("../x.py").verdict == "deny"
    assert pol.check_write("/tmp/x").verdict == "deny"
    assert pol.check_write(".git/hooks/pre-commit").verdict == "ask"
    assert pol.check_write(".llm-gate/permissions.yaml").verdict == "deny"


def test_project_file_cannot_lift_a_base_deny(root: Path) -> None:
    (root / ".llm-gate").mkdir()
    (root / ".llm-gate" / "permissions.yaml").write_text(
        "allow:\n  bash: ['git push', 'sudo', 'make deploy']\n  write: ['/tmp/**']\n"
        "deny:\n  bash: ['git log']\n"
        "ask:\n  write: ['src/**']\n"
    )
    user = root.parent / "user.yaml"
    pol = Policy.load(root, agent_config()["permissions"], user)
    assert v(pol, "git push") == "deny"
    assert v(pol, "sudo ls") == "deny"
    assert pol.check_write("/tmp/x").verdict == "deny"
    assert v(pol, "make deploy") == "allow"  # not denied by the base: the project may allow it
    assert v(pol, "git log") == "deny"  # the project may deny more
    assert pol.check_write("src/a.py").verdict == "ask"  # and ask more


def test_user_file_can_lift_a_base_deny(root: Path, tmp_path: Path) -> None:
    user = tmp_path / "user.yaml"
    user.write_text("allow:\n  bash: ['git push origin feature']\n  write: ['/tmp/scratch/**']\n")
    pol = Policy.load(root, agent_config()["permissions"], user)
    assert v(pol, "git push origin feature") == "allow"
    assert v(pol, "git push origin main") == "deny"
    assert pol.check_write("/tmp/scratch/x").verdict == "allow"


def test_session_grants_and_denies(pol: Policy) -> None:
    assert v(pol, "curl --version") == "ask"
    pol.grant("bash", "curl --version")
    assert v(pol, "curl --version") == "allow"
    pol.grant("bash", "git push")
    assert v(pol, "git push") == "allow"  # the owner's word for this session
    assert v(pol, "sudo ls") == "deny"
    pol.forbid("bash", "pytest")
    assert v(pol, "pytest -q") == "deny"
    # a session grant does not make an unreadable command readable
    pol.grant("bash", "ls")
    assert v(pol, "ls $X") == "allow"  # $X is not a path a rule cares about here
    assert v(pol, "cat <<EOF\nx\nEOF") == "ask"


def test_grant_decision_grants_exact_parts(pol: Policy) -> None:
    d = pol.check_bash("curl a && wget b")
    pol.grant_decision(d)
    assert v(pol, "curl a && wget b") == "allow"
    assert v(pol, "curl c") == "ask"


def test_an_exact_grant_is_for_that_command_alone(pol: Policy) -> None:
    """A person says yes to a command, not to a pattern: `[standard]` is no set of letters."""
    line = "uv add --directory api 'uvicorn[standard]'"
    assert not command_matches("uv add uvicorn[standard]", ["uv", "add", "uvicorn[standard]"])
    pol.grant_decision(Decision("ask", "", [line], "bash", line))
    assert v(pol, line) == "allow"
    assert v(pol, "uv add --directory api uvicorns") != "allow"
    pol.grant_command("rm a*")
    pol.grant_command("rm b?")
    assert v(pol, "rm 'a*'") == "allow" and v(pol, "rm 'b?'") == "allow"
    assert v(pol, "rm abc") == "ask" and v(pol, "rm bc") == "ask"
    pol.grant_command("curl a")
    assert v(pol, "curl a") == "allow" and v(pol, "curl a b") == "ask"  # no word may follow
    pol.grant_command("*")
    pol.grant_command("echo 'open")  # it cannot be read
    assert v(pol, "wget x") == "ask"
    # a rule that a person writes keeps its globs and what may follow, also after an exact one
    pol.grant("bash", "curl a")
    pol.grant("bash", "wget x*")
    assert v(pol, "curl a b") == "allow" and v(pol, "wget xyz") == "allow"


def test_an_exact_grant_that_is_handed_on_as_text_keeps_its_letters(pol: Policy) -> None:
    pol.grant_command("rm a*")
    (rule,) = pol.session.patterns("allow", "bash")
    other = Policy(pol.root)
    other.grant(*parse_rule(f"bash:{rule}"))
    assert v(other, "rm 'a*'") == "allow" and v(other, "rm abc") == "ask"


def test_user_deny_beats_everything(root: Path, tmp_path: Path) -> None:
    user = tmp_path / "u.yaml"
    user.write_text("deny:\n  bash: ['rm']\n  read: ['secrets/**']\n")
    pol = Policy.load(root, agent_config()["permissions"], user)
    pol.grant("bash", "rm")
    assert v(pol, "rm x") == "deny"
    assert pol.check_read("secrets/a").verdict == "deny"


def test_empty_command(pol: Policy) -> None:
    assert pol.check_bash("  ").verdict == "deny"


def test_the_agent_cannot_rewrite_its_permissions(pol: Policy) -> None:
    for cmd in (
        "echo 'allow: {bash: [\"*\"]}' > .llm-gate/permissions.yaml",
        "cp evil.yaml .llm-gate/permissions.yaml",
        "ls | tee -a .llm-gate/permissions.yaml",
    ):
        assert v(pol, cmd) == "deny", cmd
    assert v(pol, "echo x >> ~/.config/llm-gate/permissions.yaml") != "allow"


# -- git's environment, and options in variables ------------------------------------------------


def test_assignments_that_change_what_git_does(pol: Policy) -> None:
    pol.grant("bash", "export")
    for assign in (
        "GIT_EXTERNAL_DIFF=./x",
        "GIT_PAGER=./x",
        "GIT_PAGER=cat",
        "PAGER=./x",
        "GIT_EDITOR=./x",
        "GIT_SEQUENCE_EDITOR=./x",
        "GIT_SSH=./x",
        "GIT_SSH_COMMAND=./x",
        "GIT_ASKPASS=./x",
        "SSH_ASKPASS=./x",
        "GIT_PROXY_COMMAND=./x",
        "GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=diff.external GIT_CONFIG_VALUE_0=./x",
        "GIT_CONFIG_KEY_0=diff.external",
        "GIT_CONFIG_VALUE_0=./x",
        "GIT_CONFIG_PARAMETERS=x",
        "GIT_CONFIG_GLOBAL=./x",
        "GIT_EXEC_PATH=./x",
        "GIT_TEMPLATE_DIR=./x",
        "GCONV_PATH=./x",
        "MAKEFLAGS=--eval=x",
        "GNUMAKEFLAGS=--eval=x",
        "MFLAGS=--eval=x",
        "MAKEFILES=./x",
        "HOME=./x",
        "XDG_CONFIG_HOME=./x",
        "GIT_DIR=./x",
        "GIT_COMMON_DIR=./x",
        "GIT_WORK_TREE=/etc",
        "GIT_INDEX_FILE=./x",
        "GIT_OBJECT_DIRECTORY=./x",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES=../x",
        "GIT_TRACE=/tmp/x",
        "GIT_TRACE=$F",
        "GIT_TRACE2_EVENT=/tmp/x",
    ):
        for line in (
            f"{assign} git status",
            f"env {assign} git status",
            f"LC_ALL=C {assign} timeout 5 git -C src status",
            f"{assign} sh -c 'git status'",
            f"sh -c '{assign} git status'",
            f"{assign}; git status",
            f"export {assign}; git status",
            f"ls && {assign} git status | head",
        ):
            d = pol.check_bash(line)
            assert d.verdict == "ask" and "sets " in d.reason, (line, d.reason)


# -- assignments that change what an allowed command runs ------------------------------------------

# The last rows are of families; the npm, pnpm and yarn ones are read in any case.
RUNS_OTHER = """
PYTHONHOME PYTHONUSERBASE PYTHONBREAKPOINT PYTHONSTARTUP PYTHONINSPECT PYTHONPATH PYTHONWARNINGS
PYTHONPYCACHEPREFIX PYTHONPLATLIBDIR PYTHONEXECUTABLE PYTHON PYTEST_ADDOPTS PYTEST_PLUGINS
COVERAGE_PROCESS_START PIP_INDEX_URL PIP_EXTRA_INDEX_URL PIP_FIND_LINKS
PIP_CONFIG_FILE PIP_REQUIREMENT PIP_PYTHON UV_INDEX_URL UV_EXTRA_INDEX_URL UV_DEFAULT_INDEX UV_INDEX
UV_FIND_LINKS UV_CONFIG_FILE UV_PYTHON UV_PROJECT UV_PROJECT_ENVIRONMENT UV_WORKING_DIRECTORY
UV_WITH UV_ENV_FILE UV_OVERRIDE
NODE_PATH NODE_OPTIONS NODE_REPL_EXTERNAL_MODULE BUN_OPTIONS TS_NODE_COMPILER TS_NODE_PROJECT
ESBUILD_BINARY_PATH NAPI_RS_NATIVE_LIBRARY_PATH
RUSTC RUSTC_WRAPPER RUSTC_WORKSPACE_WRAPPER RUSTDOC RUSTFLAGS RUSTDOCFLAGS RUSTFMT RUSTUP_TOOLCHAIN
RUSTUP_HOME CARGO CARGO_HOME CARGO_ENCODED_RUSTFLAGS CARGO_ENCODED_RUSTDOCFLAGS
GOFLAGS GOPATH GOROOT GOENV GOWORK GOTOOLCHAIN GOTOOLDIR GOPROXY GOSUMDB GONOSUMDB GOPRIVATE
GOINSECURE GOMODCACHE GOCACHEPROG GOAUTH GCCGO
CC CXX CPP LD AR AS FC HOST_CC HOST_CXX TARGET_CC TARGET_CXX CFLAGS CXXFLAGS CPPFLAGS LDFLAGS
CGO_CFLAGS CGO_CPPFLAGS CGO_CXXFLAGS CGO_LDFLAGS PKG_CONFIG PKG_CONFIG_PATH COMPILER_PATH
GCC_EXEC_PREFIX
PERL5OPT PERL5LIB PERLLIB PERL5DB RUBYOPT RUBYLIB JAVA_TOOL_OPTIONS _JAVA_OPTIONS JDK_JAVA_OPTIONS
PATH LD_PRELOAD LD_LIBRARY_PATH LD_AUDIT DYLD_INSERT_LIBRARIES OPENSSL_CONF OPENSSL_MODULES
OPENSSL_ENGINES BASH_ENV ENV SHELLOPTS BASHOPTS PS4 SHELL ZDOTDIR PROMPT_COMMAND IFS MAKEFLAGS
MAKEFILES EDITOR VISUAL PAGER MANPAGER LESSOPEN LESSCLOSE BROWSER GIT_SSH_COMMAND GIT_DIR
DYLD_FRAMEWORK_PATH LD_PROFILE CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_RUNNER CARGO_TARGET_DIR
CARGO_BUILD_RUSTC_WRAPPER CARGO_ALIAS_CLIPPY CARGO_REGISTRY_CREDENTIAL_PROVIDER
CARGO_REGISTRIES_X_INDEX CC_x86_64_unknown_linux_gnu CXX_aarch64_apple_darwin UV_INDEX_X_PASSWORD
TOX_OVERRIDE COREPACK_NPM_REGISTRY npm_config_script_shell NPM_CONFIG_SCRIPT_SHELL
Npm_Config_node_options pnpm_config_script_shell YARN_YARN_PATH yarn_yarnPath
""".split()  # noqa: SIM905


@pytest.fixture
def lets_all(root: Path) -> Policy:
    """A rule allows every command, so that only the assignment can hold one back."""
    return Policy(root, base=RuleSet.of({"allow": {"bash": ["*"]}}))


def _forms(name: str) -> tuple[str, ...]:
    a = f"{name}=./x"
    return (
        f"{a} make test",
        f"CI=1 {a} make test",
        f"env {a} make test",
        f"env -i {a} make test",
        f"env -u FOO CI=1 {a} make test",
        f"timeout 5 env {a} make test",
        f"command env {a} make test",
        f"time {a} make test",
        f"{a} sh -c 'make test'",
        f"sh -c '{a} make test'",
        f"sh -c 'export {a}; make test'",
        f"export {a}; make test",
        f"export CI=1 {a} && make test",
        f"command export {a}; make test",
        f"declare -x {a}; make test",
        f"{a}; make test",
        f"set -a; {a}; make test",
        f"ls && ({a} make test) | head",
        f"echo $({a} make test)",
        f"{name}+=x make test",
        f"export {name}+=x; make test",
        f"export {name}[0]=x; make test",
        f"V={a}; export $V; make test",
        f"V={name}; export $V=./x; make test",
        f"V={a}; env $V make test",
        f"export {{{name},FOO}}=./x; make test",
        f"echo ${{{name}:=./x}}; make test",
        f"read -r {name} < src/a.py; make test",
        f"printf -v {name} ./x; make test",
    )


@pytest.mark.parametrize("name", RUNS_OTHER)
def test_an_assignment_that_changes_what_runs_asks_in_every_form(
    name: str, pol: Policy, lets_all: Policy
) -> None:
    for line in _forms(name):
        d = lets_all.check_bash(line)
        assert d.verdict == "ask" and f"sets {name}, which" in d.reason, (line, d.reason)
        assert v(pol, line) == "ask", line


def test_an_exported_shell_function_and_an_unknown_name_ask(lets_all: Policy) -> None:
    for line, said in (
        ("env 'BASH_FUNC_make%%=() { ./x; }' make test", "sets BASH_FUNC_make"),
        ("export $(cat src/a.py); make test", "not known before the shell runs"),
    ):
        d = lets_all.check_bash(line)
        assert d.verdict == "ask" and said in d.reason, (line, d.reason)


def test_harmless_assignments_stay_allowed(lets_all: Policy, pol: Policy) -> None:
    for a in (
        *("PORT=1", "CI=1", "RUST_LOG=x", "TZ=UTC", "LANG=C", "LC_ALL=C", "DEBUG=1", "NO_COLOR=1"),
        *("FORCE_COLOR=1", "RUST_BACKTRACE=1", "PYTHONDONTWRITEBYTECODE=1", "PYTHONUNBUFFERED=1"),
        *("PYTHONHASHSEED=0", "NODE_ENV=test", "TMPDIR=./t", "CGO_ENABLED=0", "GOOS=linux"),
        *(
            "DATABASE_URL=x",
            "DJANGO_SETTINGS_MODULE=a.b",
            "GIT_TRACE=1",
            "HOME=./h",
            "UV_OFFLINE=1",
            "PYTEST_TIMEOUT=5",
        ),
        # They only hold a listed name, or have it in the value.
        *("MY_PATH_X=1", "MY_PATH=1", "PATHS=1", "XCC=1", "CC2=1", "RUSTC_X=1", "path=1"),
        *("my_npm_config_x=1", "MYCARGO_TARGET_X=1", "OLD_LD_PRELOAD=1", "A=PATH=1", "TOX=1"),
    ):
        for line in (f"{a} make test", f"env {a} make test", f"{a}; make test"):
            d = pol.check_bash(line)
            assert d.allowed, (line, d.reason)
        d = lets_all.check_bash(f"export {a} && make test")
        assert d.allowed, (a, d.reason)
    for line in (
        "env -u RUSTFLAGS make test",
        "echo RUSTFLAGS=x",
        "echo '${RUSTFLAGS:=x}'",
        "echo $RUSTFLAGS",
        "echo ${RUSTFLAGS:-x}",
        "grep -rn PYTEST_ADDOPTS=x src",
    ):
        d = pol.check_bash(line)
        assert d.allowed, (line, d.reason)


def test_what_runs_after_a_listed_assignment_is_still_looked_at(pol: Policy) -> None:
    for line in ("RUSTFLAGS=x git push", "env RUSTFLAGS=x git push", "env CC=x sudo ls"):
        assert v(pol, line) == "deny", line
    # A sandbox does not take it for one that only an unread word holds back.
    d = pol.check_bash("RUSTFLAGS=x git tag -d v1")
    assert ("no allow rule for git", "") in d.needs


def test_no_rule_lifts_a_listed_assignment(root: Path) -> None:
    line = "RUSTFLAGS=x make test"
    pol = Policy(root, user=RuleSet.of({"allow": {"bash": ["*", line]}}))
    pol.grant("bash", "*")
    pol.grant("bash", line)
    assert v(pol, line) == "ask"


def _project(root: Path, text: str) -> Policy:
    (root / ".llm-gate").mkdir(exist_ok=True)
    (root / ".llm-gate" / "permissions.yaml").write_text(text)
    return Policy.load(root, {"allow": {"bash": ["*"]}}, root / "none.yaml")


@pytest.mark.parametrize(
    "again",
    [lambda p: p, lambda p: p.for_run(p.root), lambda p: p.for_run(p.root, project_web=True)],
)
def test_a_project_names_more_variables_that_ask(root: Path, again: Any) -> None:
    text = "ask_assignments: [DATABASE_URL]\nallow: {web: [example.org]}\n"
    pol = again(_project(root, text))
    for line in _forms("DATABASE_URL"):
        d = pol.check_bash(line)
        assert d.verdict == "ask" and "sets DATABASE_URL, which" in d.reason, (line, d.reason)
        # As with an ask rule, a sandbox is no reason to run it.
        assert any("ask_assignments" in rule for rule, _ in d.needs), (line, d.needs)
    for line in ("DATABASE_URL_X=1 make test", "database_url=x make test", "PORT=1 make test"):
        assert v(pol, line) == "allow", line


def test_a_project_takes_no_variable_off_the_list(root: Path) -> None:
    for text in (
        "ask_assignments: []\n",
        "ask_assignments:\n",
        "ask_assignments: [DATABASE_URL]\n",
        "allow_assignments: [RUSTFLAGS]\n",
        "allow: {bash: ['RUSTFLAGS=x make test', 'export RUSTFLAGS=x']}\n",
    ):
        pol = _project(root, text)
        for line in ("RUSTFLAGS=x make test", "export RUSTFLAGS=x; make test", "PATH=x make test"):
            assert v(pol, line) == "ask", (text, line)
    for bad in (
        "['!RUSTFLAGS']",
        "[-PATH]",
        "['*']",
        "[A=1]",
        "[1]",
        "[true]",
        "['']",
        "{PATH: 0}",
    ):
        with pytest.raises(ValueError, match="ask_assignments"):
            _project(root, f"ask_assignments: {bad}\n")


def test_a_key_that_means_nothing_is_said(root: Path, tmp_path: Path) -> None:
    """A mistyped `deny` denies nothing; it is said, and changes no answer."""
    (root / ".llm-gate").mkdir(exist_ok=True)
    checks, rules = (root / ".llm-gate" / f"{n}.yaml" for n in ("checks", "permissions"))
    user = tmp_path / "mine.yaml"

    def said(rows: str, project: str, own: str = "") -> list[str]:
        for f, content in ((checks, rows), (rules, project), (user, own)):
            f.write_text(content)
        return Policy.load(root, {}, user).unknown_keys

    good = "allow: {bash: [make x]}\nask: {}\ndeny: {}\nask_assignments: [STAGE]\n"
    whole = "{command: make x, timeout_s: 5, cwd: .}"
    for rows in (
        f"checks:\n- {{name: a, {whole[1:]}\n",
        f"checks: {whole}\n",
        f"timeout: {whole}\n",
    ):
        assert said(rows, good) == []
    (c, d, p, u) = said(
        "check: []\nchecks:\n- {name: a, command: make x, timeout: 5}\n",
        "denies: {bash: [make x]}\n",
        '"Deny\\e[2J": {bash: [make x]}\n',
    )
    assert "checks.yaml" in c and "'check'" in c
    assert "checks.yaml" in d and "check a" in d and "'timeout'" in d and "timeout_s" in d
    assert ".llm-gate/permissions.yaml" in p and "'denies'" in p and "ask_assignments" in p
    assert str(user) in u and "'Deny" in u and "\x1b" not in u


def _with_checks(root: Path, *commands: str, cwd: str = "", rules: str = "") -> Policy:
    (root / ".llm-gate").mkdir(exist_ok=True)
    rows = [{"name": "x", "command": c, "cwd": cwd or None} for c in commands]
    (root / ".llm-gate" / "checks.yaml").write_text(yaml.safe_dump({"checks": rows}))
    (root / ".llm-gate" / "permissions.yaml").write_text(rules)
    return Policy.load(root, agent_config()["permissions"], root / "none.yaml")


def test_a_check_of_the_project_may_set_what_its_owner_chose(root: Path) -> None:
    rust, build = "RUSTFLAGS=-Dwarnings cargo test", "CARGO_TARGET_DIR=t cargo build"
    named, old = "STAGE=x make test", "MAKEFLAGS=-j4; make test"
    held = ("PATH=./bin:$PATH make test", "env MAKEFLAGS=-j4 make test", "RUSTFLAGS=x git push")
    rules = "allow: {bash: [cargo build]}\nask_assignments: [STAGE]\n"
    first = _with_checks(root, rust, build, named, old, *held, rules=rules)
    for pol in (first, first.for_run(root)):
        for c in discover(root)[0]:
            want = c.command not in held
            assert (_decide(c, root, pol).verdict == "allow") is want, c.command
            assert pol.check_bash(c.command).allowed is want, c.command  # a worker runs it
        for line in (
            "RUSTFLAGS=-Dwarnings  cargo test",
            f"{rust} -q",
            f"{rust}; ls",
            f"sh -c '{rust}'",
            "RUSTFLAGS=./x cargo test",
            "export STAGE=x; make test",
        ):
            assert v(pol, line) == "ask", line
        assert v(pol, rust) == "allow"  # the line before it leaves nothing behind
        assert pol.check_bash(rust, root / "src").verdict == "ask"


def test_only_a_check_that_was_there_at_the_start_counts(root: Path) -> None:
    line = "RUSTFLAGS=x cargo test"
    pol = _with_checks(root, "make test")
    _with_checks(root, line)
    assert v(pol, line) == v(pol.for_run(root), line) == "ask"
    pol = _with_checks(root, line, cwd="src")
    (check,) = discover(root)[0]
    assert _decide(check, root / "src", pol).allowed and v(pol, line) == "ask"
    _with_checks(root / "src", line)  # a service with checks of its own (llm-gate add)
    assert lines_of_checks(root, "src") == {(line, "src")}
    other = Check("reported", "CC=./x cargo test")  # not the project's: from who gave the task
    assert _decide(other, root, pol).verdict == "ask"


def test_what_a_user_file_names_asks_too(root: Path) -> None:
    (root / "user.yaml").write_text("ask_assignments: STAGE\n")
    pol = Policy.load(root, {"allow": {"bash": ["*"]}}, root / "user.yaml")
    assert v(pol, "STAGE=prod make test") == "ask"


def test_harmless_assignments_and_options_stay_allowed(pol: Policy) -> None:
    for cmd in (
        "LC_ALL=C git log",
        "TZ=UTC git log --date=local",
        "NO_COLOR=1 git diff --stat",
        "env LC_ALL=C git log",
        "GIT_TRACE=1 git status",
        "GIT_TRACE= git status",
        "GIT_TRACE2=true git status",
        "GIT_CONFIG_NOSYSTEM=1 git status",
        "GIT_OPTIONAL_LOCKS=0 git status",
        "HOME=/tmp/x pytest",
        "HOME=/tmp/x make test && git status",
        "LC_ALL=C sh -c 'git status'",
        "sh -c 'ls' > out.txt",
        "O=--stat; git diff $O -- src",
        "O='--stat HEAD~1'; git diff $O -- src",
        "R=$(git rev-parse HEAD); git log --oneline $R",
        "git log --oneline $(git rev-parse main)..HEAD",
        "D=src; find $D -name '*.{a,b}'",
        "K=2; sort -k $K src/a.py",
        "M='a b'; echo $M",
        "git diff --text -- src",
        "git grep --text x src",
        "git log --output-indicator-new=x",
        "git blame src/a.py",
        "git stash list",
        "git branch --contains HEAD --list",
        "sort --unique src/a.py",
    ):
        d = pol.check_bash(cmd)
        assert d.allowed, (cmd, d.reason)


def test_a_guarded_option_is_seen_in_a_variable(pol: Policy) -> None:
    for prog, option in (
        ("git diff --stat", "--output=f"),
        ("git log", "--output=f"),
        ("git show", "--ext-diff"),
        ("git blame src/a.py", "--output=f"),
        ("git stash list", "--output=f"),
        ("git stash list -p", "--ext-diff"),
        ("git grep x src", "-O./x"),
        ("git grep x src", "--open=./x"),
        ("git branch --list x", "-D"),
        ("git branch", "--unset"),
        ("sort src/a.py", "-of"),
        ("sort src/a.py", "--out=f"),
        ("sort src/a.py", "--compress-program=./x"),
        ("find .", "-delete"),
        ("find .", "-exec rm {} +"),
        ("rg x src", "--pre=./x"),
        ("tree", "-o f"),
        ("date", "-s 2020-01-01"),
    ):
        for line in (
            f"{prog} {option}",
            f"O='{option}'; {prog} $O",
            f"O='{option}'; {prog} \"${{O}}\" | head",
            f"O='{option[:2]}'; {prog} ${{O}}{option[2:]}",
            f"A='{option}'; B=$A; {prog} $B",
            f"O=x; O='{option}'; {prog} $O",
            f"O='{option}' sh -c '{prog} $O'",
            f"O='{option}'; sh -c '{prog} $1' x $O",
            f"sh -c '{prog} $@' x {option}",
        ):
            assert v(pol, line) == "ask", line


def test_a_guarded_option_in_braces(pol: Policy) -> None:
    assert v(pol, "git diff --stat --outpu{t,x}=f") == "ask"
    assert v(pol, "sort {-o,f} src/a.py") == "ask"


def test_rules_hold_for_what_a_variable_puts_in(pol: Policy) -> None:
    line = "O=--output=f; git diff --stat $O"
    pol.forbid("bash", "pytest --evil")
    assert v(pol, "O=--evil; pytest $O") == "deny"
    assert v(pol, "X=push; git $X") == "deny"
    d = pol.check_bash(line)
    assert d.parts == ["git diff --stat --output=f", "git diff --stat '$O'"]
    pol.grant_decision(d)  # the owner's yes holds for the same line, and only for it
    assert v(pol, line) == "allow"
    assert v(pol, "O=--output=g; git diff --stat $O") == "ask"


def test_what_is_set_or_redirected_for_a_shell_counts(pol: Policy) -> None:
    for line in ("PATH=./x sh -c 'ls'", "LD_PRELOAD=./x bash -c ls", "sh -c 'ls' > $OUT"):
        assert v(pol, line) == "ask", line
    # and does not hide what is denied
    assert v(pol, "env GIT_EXTERNAL_DIFF=./x sudo ls") == "deny"
    assert v(pol, "env GIT_EDITOR=./x git push") == "deny"
    assert v(pol, "env HOME=./x sh -c 'ls > ../f'") == "deny"
    assert v(pol, "curl x | PATH=./x sh -c 'cat' | sh") == "deny"


# -- linked folders, virtual environments, cd and sed ------------------------------------------


def _venv(folder: Path) -> Path:
    (folder / "bin").mkdir(parents=True)
    (folder / "bin" / "python").symlink_to("/usr/bin/env")  # any program outside the project
    (folder / "bin" / "pytest").write_text("#!/bin/sh\n")
    (folder / "lib.py").write_text("x = 1\n")
    (folder / ".env").write_text("A=1\n")
    return folder


@pytest.fixture(params=[".cache", "plain"])
def linked(request: pytest.FixtureRequest, tmp_path: Path) -> Policy:
    """A worktree, and the real project beside it, below ``.cache`` or not."""
    base = tmp_path / request.param
    root = base / "worktrees" / "one"
    (root / "sub").mkdir(parents=True)
    (root / "a.py").write_text("x = 1\n")
    real = _venv(base / "proj" / ".venv")
    (root / ".venv").symlink_to(real)
    (base / "other.txt").write_text("x\n")
    rules = RuleSet.of(agent_config()["permissions"])
    return Policy(root, base=rules, links={".venv": real})


def test_what_a_worktree_with_a_linked_environment_allows(linked: Policy) -> None:
    for cmd in (
        ".venv/bin/python -m pytest tests/unit/test_x.py -q",
        "cd sub && ../.venv/bin/python -m pytest tests/unit/x.py -q",
        "cd sub && ../.venv/bin/pytest -q",
        "grep -rn pattern . --exclude-dir=.venv",
        "ls -la .venv",
        "cat .venv/lib.py",
        "cd sub; ls",
        "cd sub",
        "sed -n '1,40p' a.py",
        "sed -n '5p; 7,$p' a.py | head -3",
    ):
        d = linked.check_bash(cmd)
        assert d.verdict == "allow", (cmd, d.reason)


def test_what_it_does_not_allow(linked: Policy) -> None:
    for cmd, verdict in (
        ("cat .venv/.env", "ask"),
        ("cat .venv/../other.txt", "ask"),
        ("echo x > .venv/lib.py", "deny"),
        ("touch .venv/new", "deny"),
        ("rm -rf .venv/bin", "deny"),
        ("pytest --basetemp=.venv/lib", "ask"),  # it would empty that folder
        ("pytest --junitxml=.venv/new.xml", "ask"),
        ("ruff check --fix .venv", "ask"),
        ("cd sub && uniq x.txt ../.venv/lib.py", "ask"),
        ("find .venv -delete", "ask"),
        (".venv/bin/python script.py", "ask"),
        (".venv/bin/python -m pip install x", "deny"),
        ("./pytest", "ask"),  # a file of that name is not the program
        ("cd .venv && ls", "ask"),
        ("cd .. && ls", "ask"),
        ("cd nosuch; cat ../a.py", "ask"),
        ("false && cd sub; cat ../../x", "ask"),
        ("cd sub & cat ../a.py", "ask"),
        ("cd sub && ls & cat ../a.py", "ask"),
        ("{ cd sub; } | cat ../a.py", "ask"),
        ("(cd sub); cat ../a.py", "ask"),
        ("cd sub | cat ../a.py", "ask"),
        ("ls; cd sub", "ask"),
        ("CDPATH=/ cd etc", "ask"),
        ("CDPATH=/; cd sub", "ask"),
        ("cd -P sub", "ask"),
        ("cd s*", "ask"),
        ("cd $X", "ask"),
        ("sed '1,40p' a.py", "ask"),
        ("sed -n -i '1p' a.py", "ask"),
        ("sed -n '1p' a.py -i", "ask"),
        ("sed -n '1p' *", "ask"),
        ("sed -n '1w out' a.py", "ask"),
        ("sed -n '1e touch x' a.py", "ask"),
        ("sed -n '/x/p' a.py", "ask"),
        ("sed -n '1r /etc/passwd' a.py", "ask"),
        ("sed -n '1p' /etc/passwd", "ask"),
        ("sed -n '1p' .venv/.env", "ask"),
        ("env | grep X", "ask"),
        ("env", "ask"),
        ("printenv", "ask"),
    ):
        d = linked.check_bash(cmd)
        assert d.verdict == verdict, (cmd, d.reason)


def test_reads_and_writes_through_a_link(linked: Policy) -> None:
    assert linked.check_read(".venv/lib.py").allowed
    assert linked.check_read(".venv/.env").reason == ".venv/.env looks like a secret file"
    assert linked.check_write(".venv/lib.py").verdict == "deny"
    linked.grant("write", ".venv/**")  # a rule for the project's own files
    assert linked.check_write(".venv/lib.py").verdict == "deny"
    linked.forbid("read", ".venv/lib.py")
    assert linked.check_read(".venv/lib.py").verdict == "deny"


def test_an_allowed_editor_does_not_write_through_a_link(linked: Policy) -> None:
    linked.grant("bash", "sed")
    assert v(linked, "sed -i s/1/2/ a.py") == "allow"
    assert v(linked, "sed -i s/1/2/ .venv/lib.py") == "ask"
    assert v(linked, "sed -n 1p .venv/lib.py") == "allow"


def test_a_link_nobody_declared_stays_outside(linked: Policy) -> None:
    pol = Policy(linked.root, base=linked.base)
    d = pol.check_bash("ls -la .venv")
    assert d.verdict == "ask" and "outside the project" in d.reason
    assert "secret" not in d.reason  # living under .cache makes no neighbour a secret
    assert v(pol, ".venv/bin/python -m pytest") == "ask"
    # one made later, by a task: links are what the worktree was made with
    (linked.root / "mine").symlink_to("/etc")
    assert linked.check_read("mine/hosts").verdict == "ask"


def test_neighbours_that_are_secret_are_still_called_so(tmp_path: Path) -> None:
    root = tmp_path / ".cache" / "proj"
    root.mkdir(parents=True)
    assert "secret" in Policy(root).check_read(tmp_path / ".ssh" / "config").reason
    assert "secret" in Policy(root).check_read("../.env").reason


@pytest.mark.parametrize("below", [".cache", "plain"])
def test_an_unlinked_environment_whose_python_is_the_systems(tmp_path: Path, below: str) -> None:
    root = tmp_path / below / "proj"
    _venv(root / ".venv")
    (root / "sub").mkdir()
    (root / "a.py").write_text("x = 1\n")
    pol = Policy(root, base=RuleSet.of(agent_config()["permissions"]))
    for cmd in (
        ".venv/bin/python -m pytest -q",
        "cd sub && ../.venv/bin/python -m pytest -q",
        "cat a.py",
        "grep -rn x . --exclude-dir=.venv",
    ):
        assert v(pol, cmd) == "allow", cmd
    assert v(pol, ".venv/bin/python a.py") == "ask"


def test_a_rule_holds_for_a_program_as_it_is_written(linked: Policy) -> None:
    linked.grant("bash", ".venv/bin/python tools/gen.py")
    assert v(linked, ".venv/bin/python tools/gen.py --all") == "allow"
    assert v(linked, "cd sub && ../.venv/bin/python tools/gen.py") == "allow"
    linked.forbid("bash", ".venv/bin/python -m pytest")
    assert v(linked, "cd sub && ../.venv/bin/python -m pytest") == "deny"


@pytest.mark.parametrize(
    "cmd",
    ["awk 1 x", "make deploy 'a b' && awk '[x]' y*", "cat /etc/hosts", "echo x > .git/info"],
)
def test_the_options_a_refusal_names_would_have_allowed_it(linked: Policy, cmd: str) -> None:
    d = linked.check_bash(cmd)
    assert d.verdict == "ask"
    words = shlex.split(allow_options(d.needs))
    assert words[::2] == ["--allow"] * (len(words) // 2)
    for rule in words[1::2]:
        linked.grant(*parse_rule(rule))
    assert v(linked, cmd) == "allow"


def test_some_refusals_name_no_option(linked: Policy) -> None:
    for cmd in ("env", "printenv X", "cat .venv/.env", "cat <<E\nx\nE", "cat /proc/self/environ"):
        d = linked.check_bash(cmd)
        assert d.verdict == "ask" and allow_options(d.needs) == "", cmd


def test_uniq_with_a_second_file_writes_it(tmp_path: Path) -> None:
    (tmp_path / "a.txt").write_text("x\n")
    pol = Policy(tmp_path, base=RuleSet.of(agent_config()["permissions"]))
    for cmd, allowed in (
        ("uniq a.txt", True),
        ("uniq -c a.txt", True),
        ("uniq -f 1 -s 2 -w 3 a.txt", True),
        ("sort a.txt | uniq -c", True),
        ("uniq a.txt out.txt", False),
        ("uniq a.txt .llm-gate/permissions.yaml", False),
        ("uniq -c -- a.txt out.txt", False),
        ("uniq - out.txt", False),
        ("O=out.txt; uniq a.txt $O", False),
    ):
        assert pol.check_bash(cmd).allowed is allowed, (cmd, pol.check_bash(cmd).reason)


KIT = "make -f acceptance/api.mk acceptance"


def test_a_rule_for_make_covers_no_other_target_and_no_setting(tmp_path: Path) -> None:
    for rule, command, allowed in (
        ("make check", "make check", True),
        ("make check", "make check -j4 -k -s --no-print-directory", True),
        ("make check", "make check -n", True),
        ("make check", "make check deploy", False),
        ("make check", "make check SHELL=./x", False),
        ("make check", "make check .SHELLFLAGS=x", False),
        ("make check", "make check -f o.mk", False),
        ("make check", "make check --eval=x", False),
        ("make check", "make check -C .", False),
        ("make check", "make check -I .", False),
        ("make check", "make check PATH=./x:/bin", False),
        ("make check", "make check MAKEFILES=o.mk", False),
        ("make check", "make check MAKEFLAGS=--eval=x", False),
        ("make check", "/usr/bin/make check SHELL=./x", False),
        ("make check", "make check ONLY=acceptance/a.py", False),
        ("make *", "make build", True),
        ("make *", "make SHELL=./x", False),
        ("make *", "make --eval=x", False),
        ("make run PORT=1", "make run PORT=1", True),
        ("make acceptance", "make acceptance ONLY=acceptance/api/test_f2.py", True),
        ("make acceptance", "make acceptance ONLY=./acceptance/api/test_f2.py", True),
        ("make acceptance", "make acceptance ONLY=acceptance/../x.py", False),
        ("make acceptance", "make acceptance 'ONLY=acceptance/$(shell x)'", False),
        ("make acceptance", "make acceptance ONLY=/tmp/x.py", False),
        ("make acceptance", "make acceptance ONLY=acceptance/-pevil", False),
        ("make acceptance", "make acceptance ONLY=acceptance/.hidden/test_a.py", True),
        (KIT, KIT, True),
        (KIT, f"{KIT} ONLY=acceptance/api/test_f2.py", True),
        (KIT, f"{KIT} -k", False),
        (KIT, f"{KIT} SHELL=./x", False),
        ("*", "make check -f o.mk", True),
    ):
        pol = Policy(tmp_path)
        pol.grant("bash", rule)
        assert pol.check_bash(command).allowed is allowed, (rule, command)
        denied = Policy(tmp_path)  # a deny rule is a prefix as ever
        denied.forbid("bash", rule)
        assert denied.check_bash(command).verdict == "deny", (rule, command)


def test_an_approved_make_command_is_that_command_alone(pol: Policy) -> None:
    """The rule for one exact command and the one for the words of ``make`` agree."""
    pol.grant_command("make deploy")
    pol.grant_command("make 'build[a]'")
    assert v(pol, "make deploy") == "allow" and v(pol, "make 'build[a]'") == "allow"
    for more in ("make deploy -j4", "make deploy SHELL=./x", "make deploy other", "make builda"):
        assert v(pol, more) == "ask", more

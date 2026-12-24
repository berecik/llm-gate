# SPDX-License-Identifier: AGPL-3.0-or-later
"""The cascade's parts: check discovery and running (through the permission
policy), ``claude -p`` as a child with a fake ``claude`` on a temporary PATH
(scripted verdicts, a usage limit, no login, garbage, a hang, the scrubbed
environment and the command line), the MCP worker tools, and the gate
settings shared by both engines (``gate_urls`` in order, ``token_file``)."""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, text, tools

from llm_gate.agent.cascade import Cascade, CascadeConfig, LocalWorker
from llm_gate.agent.checks import Check, discover, failure_report, run_check, run_checks
from llm_gate.agent.headless import Options, SetupError, build
from llm_gate.agent.permissions import Policy, RuleSet
from llm_gate.agent.settings import (
    GateSettings,
    NoGateError,
    Settings,
    agent_config,
    find_token,
)
from llm_gate.agent.supervisor import (
    ClaudeCli,
    Request,
    cli_argv,
    cli_env,
    find_verdict_json,
    parse_cli_output,
)
from llm_gate.gateway import local_tools
from llm_gate.gateway.server import Gateway

GOOD = "def add(a, b):\n    return a + b\n"
BAD = "def add(a, b):\n    return a - b\n"
CHECK = 'grep -q "return a + b" calc.py'
FIX = ("edit", {"path": "calc.py", "old_string": "a - b", "new_string": "a + b"})


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    monkeypatch.setenv("LLM_GATE_TOKEN", "t0ken")
    monkeypatch.setenv("LLM_GATE_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    for k, val in {
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
    }.items():
        monkeypatch.setenv(k, val)
    yield


def policy(root: Path) -> Policy:
    return Policy(root, base=RuleSet.of(agent_config()["permissions"]))


# -- checks ---------------------------------------------------------------------------------


def test_discovery_from_common_files(tmp_path: Path) -> None:
    def at(name: str, files: dict[str, str]) -> tuple[list[str], str]:
        d = tmp_path / name
        d.mkdir()
        for f, body in files.items():
            (d / f).parent.mkdir(parents=True, exist_ok=True)
            (d / f).write_text(body)
        found, src = discover(d)
        return [c.command for c in found], src

    assert at("mk1", {"Makefile": "lint:\n\truff .\ntest:\n\tpytest\nX := 1\n"}) == (
        ["make lint", "make test"],
        "Makefile",
    )
    assert at("mk2", {"Makefile": "check: lint test\ntest:\n\tpytest\n"}) == (
        ["make check"],
        "Makefile",
    )
    py = "[tool.ruff]\nline-length = 99\n[tool.mypy]\nfiles = ['src']\n"
    assert at("py", {"pyproject.toml": py, "tests/test_x.py": ""}) == (
        ["ruff check .", "mypy", "pytest -q"],
        "pyproject.toml",
    )
    venv = {"pyproject.toml": "[tool.pytest.ini_options]\n", ".venv/bin/pytest": ""}
    assert at("venv", venv) == ([".venv/bin/pytest -q"], "pyproject.toml")
    pkg = {"package.json": json.dumps({"scripts": {"lint": "eslint .", "test": "jest"}})}
    assert at("node", pkg) == (["npm run lint", "npm test"], "package.json")
    npm_default = json.dumps({"scripts": {"test": 'echo "Error: no test specified" && exit 1'}})
    assert at("node2", {"package.json": npm_default}) == ([], "none")
    assert at("rs", {"Cargo.toml": "[package]\n"}) == (["cargo test"], "Cargo.toml")
    assert at("go", {"go.mod": "module x\n"}) == (["go vet ./...", "go test ./..."], "go.mod")
    yml = "checks:\n  - name: t\n    command: make test\n    timeout_s: 5\n"
    assert at("own", {".llm-gate/checks.yaml": yml, "Makefile": "check:\n"}) == (
        ["make test"],
        ".llm-gate/checks.yaml",
    )
    assert at("map", {".llm-gate/checks.yaml": "lint: ruff check .\n"}) == (
        ["ruff check ."],
        ".llm-gate/checks.yaml",
    )


def test_checks_run_through_the_permission_policy(tmp_path: Path) -> None:
    (tmp_path / "calc.py").write_text(BAD)
    p = policy(tmp_path)
    ok = run_check(Check("ls", "ls calc.py"), tmp_path, p)
    assert ok.status == "pass" and "calc.py" in ok.output
    fail = run_check(Check("adds", CHECK), tmp_path, p)
    assert fail.status == "fail" and fail.exit_code == 1
    asked = run_check(Check("own", "python3 check.py"), tmp_path, p)
    assert asked.status == "refused" and "needs permission" in asked.output
    denied = run_check(Check("push", "git push"), tmp_path, p)
    assert denied.status == "refused" and "denied" in denied.output
    p.grant("bash", "sleep 5")
    slow = run_check(Check("slow", "sleep 5", timeout_s=0.5), tmp_path, p)
    assert slow.status == "timeout"
    report = failure_report(run_checks([Check("adds", CHECK)], tmp_path, p))
    assert "## adds: fail (exit 1)" in report and CHECK in report


# -- claude -p ------------------------------------------------------------------------------

FAKE_CLAUDE = r"""#!{python}
import json, os, sys, time
prompt = sys.stdin.read()
with open(os.environ["FAKE_CLAUDE_OUT"], "w") as f:
    json.dump({"argv": sys.argv, "env": dict(os.environ), "cwd": os.getcwd(),
               "prompt": prompt}, f)
mode = os.environ.get("FAKE_MODE", "approve")
usage = {"input_tokens": 10, "cache_read_input_tokens": 5, "output_tokens": 7}
def result(**kw):
    base = {"type": "result", "subtype": "success", "is_error": False, "usage": usage,
            "total_cost_usd": 0.0123, "session_id": "s"}
    base.update(kw)
    print(json.dumps(base))
if mode == "approve":
    result(result="", structured_output={"verdict": "approve"})
elif mode == "changes_text":
    result(result='Here:\n```json\n{"verdict": "changes", "changes": ["a.py: x"]}\n```')
elif mode == "limit":
    result(is_error=True, result="Claude AI usage limit reached|1767000000")
elif mode == "login":
    result(is_error=True, result="Not logged in · Please run /login")
elif mode == "plain_login":
    print("Invalid API key · Please run /login"); sys.exit(1)
elif mode == "garbage":
    print("I think it is fine.")
elif mode == "bad_verdict":
    result(result='{"verdict": "maybe"}')
elif mode == "edit":
    open("calc.py", "w").write("def add(a, b):\n    return a + b\n")
    result(result='{"verdict": "approve", "summary": "fixed"}')
elif mode == "hang":
    time.sleep(30)
"""


@pytest.fixture
def claude(tmp_path: Path) -> Path:
    d = tmp_path / "bin"
    d.mkdir()
    exe = d / "claude"
    exe.write_text(FAKE_CLAUDE.replace("{python}", sys.executable))
    exe.chmod(0o755)
    return exe


def run_cli(claude: Path, tmp_path: Path, mode: str, req: Request, **kw: Any) -> Any:
    environ = {
        "PATH": f"{claude.parent}{os.pathsep}/usr/bin{os.pathsep}/bin",
        "HOME": str(tmp_path),
        "FAKE_CLAUDE_OUT": str(tmp_path / "dump.json"),
        "FAKE_MODE": mode,
        # everything that must not reach the child
        "ANTHROPIC_API_KEY": "sk-should-not-pass",
        "ANTHROPIC_AUTH_TOKEN": "gate-token-should-not-pass",
        "ANTHROPIC_BASE_URL": "http://127.0.0.1:1",
        "ANTHROPIC_MODEL": "gate-code",
        "ANTHROPIC_DEFAULT_OPUS_MODEL": "gate-code",
        "LLM_GATE_TOKEN": "gate-token-should-not-pass",
        "LLM_GATE_URL": "http://127.0.0.1:1",
        "BLAZEN_GATEWAY_TOKEN": "legacy-should-not-pass",
        "OPENAI_API_KEY": "sk-openai",
        "CLAUDE_CODE_USE_BEDROCK": "1",
        "AWS_BEARER_TOKEN_BEDROCK": "aws",
        # the subscription's own login stays
        "CLAUDE_CODE_OAUTH_TOKEN": "oauth-subscription",
    }
    sup = ClaudeCli(command=str(claude), environ=environ, **kw)
    return sup.ask(req)


def test_cli_child_environment_and_command_line(claude: Path, tmp_path: Path) -> None:
    wt = tmp_path / "wt"
    wt.mkdir()
    v = run_cli(claude, tmp_path, "approve", Request("review", "do x", wt, "+a\n", model="fable"))
    assert v.outcome == "approve" and v.route == "subscription" and v.model == "fable"
    assert (v.tokens_in, v.tokens_out, v.usd, v.usd_notional) == (15, 7, 0.0, 0.0123)
    dump = json.loads((tmp_path / "dump.json").read_text())
    env = dump["env"]
    for k in env:
        assert not k.startswith(("ANTHROPIC_", "LLM_GATE_", "CLAUDE_CODE_USE_", "BLAZEN_")), k
    assert "OPENAI_API_KEY" not in env and "AWS_BEARER_TOKEN_BEDROCK" not in env
    assert env["CLAUDE_CODE_OAUTH_TOKEN"] == "oauth-subscription"
    assert all("should-not-pass" not in str(x) for x in dump["argv"])
    assert dump["cwd"] == str(wt)
    argv = dump["argv"][1:]
    assert argv[:3] == ["-p", "--output-format", "json"]
    assert argv[argv.index("--model") + 1] == "fable"
    assert argv[argv.index("--tools") + 1] == "Read,Glob,Grep"
    assert argv[argv.index("--permission-mode") + 1] == "dontAsk"
    assert "--restricted" in argv and "--strict-mcp-config" in argv
    assert "do x" in dump["prompt"] and "+a" in dump["prompt"]


def test_cli_fix_mode_may_edit_and_run_only_the_checks(claude: Path, tmp_path: Path) -> None:
    wt = tmp_path / "wt"
    wt.mkdir()
    (wt / "calc.py").write_text(BAD)
    req = Request("fix", "fix", wt, allow_edits=True, check_commands=["make test"])
    v = run_cli(claude, tmp_path, "edit", req)
    assert v.outcome == "approve" and v.summary == "fixed"
    assert (wt / "calc.py").read_text() == GOOD
    argv = cli_argv("claude", req, max_turns=5)
    assert argv[argv.index("--tools") + 1] == "Read,Glob,Grep,Edit,Write,Bash"
    allowed = argv[argv.index("--allowedTools") + 1].split(",")
    assert allowed == [
        "Read",
        "Glob",
        "Grep",
        "Edit",
        "Write",
        "Bash(make test)",
        "Bash(make test *)",
    ]
    ro = cli_argv("claude", Request("fix", "fix", wt, allow_edits=False), max_turns=5)
    assert ro[ro.index("--tools") + 1] == "Read,Glob,Grep"


@pytest.mark.parametrize(
    ("mode", "outcome"),
    [
        ("changes_text", "changes"),
        ("limit", "limit"),
        ("login", "auth"),
        ("plain_login", "auth"),
        ("garbage", "garbage"),
        ("bad_verdict", "garbage"),
    ],
)
def test_cli_outcomes(claude: Path, tmp_path: Path, mode: str, outcome: str) -> None:
    v = run_cli(claude, tmp_path, mode, Request("review", "t", tmp_path))
    assert v.outcome == outcome
    if outcome == "changes":
        assert v.changes == ["a.py: x"]
    assert v.available == (outcome == "changes")


def test_cli_hang_is_stopped(claude: Path, tmp_path: Path) -> None:
    v = run_cli(claude, tmp_path, "hang", Request("review", "t", tmp_path), timeout_s=1.0)
    assert v.outcome == "timeout" and not v.available


def test_cli_missing_executable(tmp_path: Path) -> None:
    v = ClaudeCli(command=str(tmp_path / "nope")).ask(Request("review", "t", tmp_path))
    assert v.outcome == "unavailable"


def test_parsing_is_robust() -> None:
    assert find_verdict_json('x {"a": 1} {"verdict": "approve"} {bad') == {"verdict": "approve"}
    assert find_verdict_json("nothing") is None
    assert parse_cli_output("", "", 1, "review").outcome == "error"
    assert parse_cli_output("not json", "", 0, "review").outcome == "garbage"
    plan = json.dumps({"type": "result", "result": '{"verdict": "plan", "steps": ["a"]}'})
    assert parse_cli_output(plan, "", 0, "plan").steps == ["a"]
    assert parse_cli_output(plan, "", 0, "review").outcome == "garbage"
    stream = json.dumps([{"type": "system"}, {"type": "result", "result": '{"verdict":"approve"}'}])
    assert parse_cli_output(stream, "", 0, "review").outcome == "approve"
    sub = json.dumps({"type": "result", "subtype": "error_max_turns", "result": ""})
    assert parse_cli_output(sub, "", 1, "review").outcome == "error"


def test_cli_env_keeps_ordinary_variables() -> None:
    env = cli_env({"PATH": "/bin", "HOME": "/h", "ANTHROPIC_API_KEY": "k", "LANG": "C"})
    assert env["PATH"] == "/bin" and env["LANG"] == "C" and "ANTHROPIC_API_KEY" not in env


def test_secrets_are_redacted_from_the_prompt(claude: Path, tmp_path: Path) -> None:
    secret = "sk-ant-api03-" + "A" * 40
    req = Request("review", "t", tmp_path, diff=f'+KEY = "{secret}"\n')
    run_cli(claude, tmp_path, "approve", req)
    assert secret not in json.loads((tmp_path / "dump.json").read_text())["prompt"]


# -- MCP worker tools ------------------------------------------------------------------------


def make_repo(root: Path) -> Path:
    root.mkdir(parents=True)
    (root / "calc.py").write_text(BAD)
    (root / ".llm-gate").mkdir()
    (root / ".llm-gate" / "checks.yaml").write_text(
        f"checks:\n  - name: adds\n    command: {json.dumps(CHECK)}\n"
    )
    for args in (["init", "-q", "-b", "main"], ["add", "-A"], ["commit", "-qm", "init"]):
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)
    return root


def settings_for(url: str) -> Settings:
    cfg = agent_config()
    cfg["gate_urls"] = [url]
    s = Settings.from_config(cfg, environ={"LLM_GATE_TOKEN": "t0ken"})
    s.url, s.token = url, "t0ken"
    return s


def _factories(url: str, tmp_path: Path) -> tuple[Any, Any]:
    def worker(**kw: Any) -> LocalWorker:
        return LocalWorker(
            settings_factory=lambda: settings_for(url), session_dir=tmp_path / "s", **kw
        )

    def cascade(repo: Path, cfg: CascadeConfig, **kw: Any) -> Cascade:
        w = worker(allow=(f"bash:{CHECK}",), knowledge_private=False)
        return Cascade(
            repo,
            cfg,
            worker=w,
            settings=settings_for(url),
            local_only=True,
            worktree_link=[],
            fix_baseline=True,  # as the tools' own factory does
            **kw,
        )

    return cascade, worker


def test_mcp_tools_are_not_advertised_by_default() -> None:
    gw = Gateway(router=None)
    tools_ = gw.mcp({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert tools_ is not None
    names = {t["name"] for t in tools_["result"]["tools"]}
    assert not names & local_tools.MCP_TOOL_NAMES
    call = gw.mcp(
        {
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {"name": "local_fix", "arguments": {"repo": "/", "failure": "x"}},
        }
    )
    assert call is not None and call["result"]["isError"]
    assert "unknown tool" in call["result"]["content"][0]["text"]


def test_mcp_tools_advertised_with_roots(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(local_tools, "config", lambda: CascadeConfig(mcp_roots=[str(tmp_path)]))
    gw = Gateway(router=None)
    res = gw.mcp({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    assert res is not None
    names = {t["name"] for t in res["result"]["tools"]}
    assert local_tools.MCP_TOOL_NAMES <= names


def test_mcp_refuses_paths_outside_the_roots_and_private_repos(tmp_path: Path) -> None:
    root = tmp_path / "allowed"
    repo = make_repo(root / "app")
    other = make_repo(tmp_path / "elsewhere")
    cfg = CascadeConfig(mcp_roots=[str(root)])
    with pytest.raises(local_tools.LocalToolError) as exc:
        local_tools.mcp_tool("local_fix", {"repo": str(other), "failure": "x"}, cfg=cfg)
    assert exc.value.status == 403 and "outside" in str(exc.value)
    link = root / "sneaky"
    link.symlink_to(other)
    with pytest.raises(local_tools.LocalToolError):
        local_tools.mcp_tool("local_fix", {"repo": str(link), "failure": "x"}, cfg=cfg)
    with pytest.raises(local_tools.LocalToolError) as exc:
        local_tools.mcp_tool("local_fix", {"repo": "app", "failure": "x"}, cfg=cfg)
    assert exc.value.status == 400
    private = CascadeConfig(mcp_roots=[str(root)], privacy_projects={str(repo): "client"})
    with pytest.raises(local_tools.LocalToolError) as exc:
        local_tools.mcp_tool("local_fix", {"repo": str(repo), "failure": "x"}, cfg=private)
    assert exc.value.status == 403 and "client" in str(exc.value)
    with pytest.raises(local_tools.LocalToolError):
        local_tools.mcp_tool(
            "local_generate", {"repo": str(repo), "spec": "x", "files": ["../x"]}, cfg=cfg
        )


def test_mcp_local_fix_returns_a_diff_and_leaves_the_tree_alone(tmp_path: Path) -> None:
    root = tmp_path / "allowed"
    repo = make_repo(root / "app")
    cfg = CascadeConfig(mcp_roots=[str(root)], checks_baseline=False)
    with FakeModel([tools(FIX), text("Fixed.")]) as fake:
        cascade, worker = _factories(fake.url, tmp_path)
        out = json.loads(
            local_tools.mcp_tool(
                "local_fix",
                {"repo": str(repo), "failure": "adds fails", "check": CHECK, "max_steps": 5},
                cfg=cfg,
                cascade_factory=cascade,
                worker_factory=worker,
            )
        )
    assert out["status"] == "ok" and out["applied"] is False
    assert "+    return a + b" in out["diff"]
    assert out["checks"][0]["status"] == "pass"
    assert {h["level"] for h in out["levels"]} <= {"0", "1"}
    assert (repo / "calc.py").read_text() == BAD
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=repo, capture_output=True, text=True, check=True
    ).stdout
    assert status == ""
    assert "adds fails" in fake.bodies[0]["messages"][-1]["content"]


def test_mcp_local_generate_never_escalates(tmp_path: Path) -> None:
    root = tmp_path / "allowed"
    repo = make_repo(root / "app")
    cfg = CascadeConfig(mcp_roots=[str(root)], checks_baseline=False, deep_model="", max_rounds=2)
    with FakeModel([text("no")] * 4) as fake:
        cascade, worker = _factories(fake.url, tmp_path)
        out = json.loads(
            local_tools.mcp_tool(
                "local_generate",
                {"repo": str(repo), "spec": "make add add"},
                cfg=cfg,
                cascade_factory=cascade,
                worker_factory=worker,
            )
        )
    assert out["status"] == "failed"
    assert out["chain_end"]["cut"]["kind"] in ("local_only", "rounds")
    assert all(h["level"] in ("0", "1") for h in out["levels"])


def test_mcp_local_prepare(tmp_path: Path) -> None:
    root = tmp_path / "allowed"
    repo = make_repo(root / "app")
    cfg = CascadeConfig(mcp_roots=[str(root)])
    answer = json.dumps(
        {"files": [{"path": "calc.py", "why": "defines add"}], "symbols": [{"name": "add"}]}
    )
    script = [
        tools(("write", {"path": "x.txt", "content": "no"})),
        tools(("read", {"path": "calc.py"})),
        text(answer),
    ]
    with FakeModel(script) as fake:
        _, worker = _factories(fake.url, tmp_path)
        out = json.loads(
            local_tools.mcp_tool(
                "local_prepare",
                {"repo": str(repo), "question": "where is add?"},
                cfg=cfg,
                worker_factory=worker,
            )
        )
    assert out["files"] == [{"path": "calc.py", "why": "defines add"}]
    assert out["symbols"] == [{"name": "add"}]
    assert not (repo / "x.txt").exists()  # read-only: the write was refused
    assert "not permitted" in fake.bodies[1]["messages"][-1]["content"]


def test_mcp_one_job_at_a_time(tmp_path: Path) -> None:
    root = tmp_path / "allowed"
    repo = make_repo(root / "app")
    cfg = CascadeConfig(mcp_roots=[str(root)])
    assert local_tools._JOB.acquire(blocking=False)
    try:
        with pytest.raises(local_tools.LocalToolError) as exc:
            local_tools.mcp_tool("local_fix", {"repo": str(repo), "failure": "x"}, cfg=cfg)
        assert exc.value.status == 409
    finally:
        local_tools._JOB.release()


# -- the gate settings shared by both engines ------------------------------------------------


class _Gate:
    def __init__(self, token: str) -> None:
        self.hits = 0
        state = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                return

            def do_GET(self) -> None:
                state.hits += 1
                ok = self.headers.get("Authorization") == f"Bearer {token}"
                body = json.dumps({"data": [{"id": "gate-code"}]} if ok else {}).encode()
                self.send_response(200 if ok else 401)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


def _dead() -> str:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return f"http://127.0.0.1:{port}"


def test_own_agent_tries_gate_urls_in_order_with_the_token_file(tmp_path: Path) -> None:
    wrong, good, later = _Gate("other"), _Gate("from-file"), _Gate("from-file")
    try:
        f = tmp_path / "gate.env"
        f.write_text("export LLM_GATE_TOKEN='from-file'\n")
        f.chmod(0o600)
        cfg = agent_config()
        cfg.update(gate_urls=[_dead(), wrong.url, good.url + "/v1/", later.url], token_file=str(f))
        s = Settings.from_config(cfg, environ={})
        assert s.token == "from-file" and s.url_source == "agent.yaml gate_urls"
        built = build(Options(cwd=tmp_path), tmp_path, interactive=False, settings=s)
        assert built.settings.url == good.url
        assert wrong.hits == 1 and good.hits == 1 and later.hits == 0
        s2 = Settings.from_config(
            {**cfg, "gate_urls": [_dead(), wrong.url]}, environ={"LLM_GATE_TOKEN": "x"}
        )
        with pytest.raises(SetupError) as exc:
            build(Options(cwd=tmp_path), tmp_path, interactive=False, settings=s2)
        assert "refused the token" in str(exc.value) and "x" not in str(exc.value).split()
        # LLM_GATE_URL wins and is not probed
        s3 = Settings.from_config(cfg, environ={"LLM_GATE_URL": later.url, "LLM_GATE_TOKEN": "t"})
        assert s3.urls == [later.url] and s3.url_source == "LLM_GATE_URL"
    finally:
        for g in (wrong, good, later):
            g.close()


def test_gate_settings_and_token() -> None:
    g = GateSettings.from_config({"gate_urls": "http://a:1"}, default_url=lambda: "http://d:2")
    assert g.gate_urls == ["http://a:1"]
    assert GateSettings.from_config({}, default_url=lambda: "http://d:2").gate_urls == [
        "http://d:2"
    ]
    assert find_token({"LLM_GATE_TOKEN": "a"}, g) == "a"
    with pytest.raises(ValueError):
        find_token({}, g)
    with pytest.raises(NoGateError):
        from llm_gate.agent.settings import probe_gates

        probe_gates([], "x", "t", 0.1)


def test_mcp_tools_report_a_local_model_that_does_not_answer(tmp_path: Path) -> None:
    root = tmp_path / "allowed"
    repo = make_repo(root / "app")
    cfg = CascadeConfig(mcp_roots=[str(root)], checks_baseline=False)
    from agent_fake import Reply

    with FakeModel(lambda body, i: Reply(status=404, message="unknown model")) as fake:
        cascade, worker = _factories(fake.url, tmp_path)
        out = json.loads(
            local_tools.mcp_tool(
                "local_fix",
                {"repo": str(repo), "failure": "adds fails"},
                cfg=cfg,
                cascade_factory=cascade,
                worker_factory=worker,
            )
        )
        assert out["status"] == "failed" and "no local level could run" in out["error"]
        assert out["diff"] == ""
        with pytest.raises(local_tools.LocalToolError) as exc:
            local_tools.mcp_tool(
                "local_prepare",
                {"repo": str(repo), "question": "where?"},
                cfg=cfg,
                worker_factory=worker,
            )
        assert exc.value.status == 503 and "cascade.models.fast" in str(exc.value)


def test_cli_output_as_claude_code_prints_it() -> None:
    """The shape a real ``claude -p --output-format json --json-schema`` run
    printed (trimmed): the resolved model and refused tool calls are kept."""
    out = json.dumps(
        {
            "type": "result",
            "subtype": "success",
            "is_error": False,
            "num_turns": 10,
            "stop_reason": "tool_use",
            "result": '{"verdict":"approve","summary":"Fixed the rounding."}',
            "structured_output": {"verdict": "approve", "summary": "Fixed the rounding."},
            "permission_denials": [
                {"tool_name": "Bash", "tool_use_id": "t1", "tool_input": {"command": "python -"}}
            ],
            "total_cost_usd": 0.129,
            "usage": {
                "input_tokens": 10,
                "cache_creation_input_tokens": 11936,
                "cache_read_input_tokens": 41130,
                "output_tokens": 1278,
            },
            "modelUsage": {"claude-model-x": {"inputTokens": 10, "outputTokens": 1278}},
        }
    )
    v = parse_cli_output(out, "", 0, "fix")
    assert v.outcome == "approve" and v.summary == "Fixed the rounding."
    assert v.model == "claude-model-x" and v.tokens_in == 53076 and v.tokens_out == 1278
    assert v.usd_notional == 0.129 and "1 tool call(s) refused" in v.detail and "Bash" in v.detail

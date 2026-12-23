# SPDX-License-Identifier: AGPL-3.0-or-later
"""The Claude Code launcher (``llm-gate code --claude``): the child's
environment, cloud keys removed, arguments passed through, the order gates are
tried in, the token's sources, the door check, the version warning,
``--check`` and ``--print-env`` — and that the token never shows up in output.

A fake gate runs on a loopback port and a fake ``claude`` (a Python script that
dumps its environment and arguments as JSON) sits on a temporary ``PATH``."""

from __future__ import annotations

import json
import logging
import os
import socket
import stat
import subprocess
import sys
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from llm_gate import config
from llm_gate.agent import launcher as la
from llm_gate.agent.settings import agent_config

TOKEN = "tok-UNIQUE-7f3a9c"
MAPPED = {"claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-5", "gate-code", "gate-code-fast"}


# -- fake gate ------------------------------------------------------------------------------


class FakeGate:
    """``GET /v1/models`` and ``POST /v1/messages`` like the gate's, with the
    token checked. ``mapped``: names the door resolves; ``answer_status``: the
    status of a real (non-empty) message request."""

    def __init__(self, *, token: str = TOKEN, mapped: set[str] | None = None) -> None:
        self.token = token
        self.mapped = MAPPED if mapped is None else mapped
        self.answer_status = 200
        self.requests: list[tuple[str, str, dict[str, Any]]] = []
        state = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a: Any) -> None:
                return

            def _send(self, status: int, obj: Any, headers: dict[str, str] | None = None) -> None:
                data = json.dumps(obj).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                for k, v in (headers or {}).items():
                    self.send_header(k, v)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _authorized(self) -> bool:
                if self.headers.get("Authorization") == f"Bearer {state.token}":
                    return True
                self._send(401, {"error": {"message": "missing or wrong bearer token"}})
                return False

            def do_GET(self) -> None:
                state.requests.append(("GET", self.path, {}))
                if not self._authorized():
                    return
                ids = ["gate-chat", "gate-code", "gate-code-fast"]
                self._send(200, {"object": "list", "data": [{"id": i} for i in ids]})

            def do_POST(self) -> None:
                n = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(n) or b"{}")
                state.requests.append(("POST", self.path, body))
                if not self._authorized():
                    return
                model = body.get("model")
                if model not in state.mapped:
                    err = {"type": "not_found_error", "message": f"model {model!r} not served"}
                    self._send(404, {"type": "error", "error": err})
                    return
                if not body.get("messages"):
                    err = {"type": "invalid_request_error", "message": "messages: non-empty"}
                    self._send(400, {"type": "error", "error": err})
                    return
                if state.answer_status != 200:
                    err = {"type": "overloaded_error", "message": "no upstream answered"}
                    self._send(state.answer_status, {"type": "error", "error": err})
                    return
                self._send(
                    200,
                    {
                        "type": "message",
                        "role": "assistant",
                        "model": "gate-code",
                        "content": [{"type": "text", "text": "OK"}],
                        "usage": {"input_tokens": 12, "output_tokens": 1},
                    },
                    {"X-LLM-Gate-Upstream": "box-a-coder"},
                )

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def messages(self) -> list[dict[str, Any]]:
        return [b for m, p, b in self.requests if m == "POST"]

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def gate() -> Iterator[FakeGate]:
    g = FakeGate()
    yield g
    g.close()


def _dead_url() -> str:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return f"http://127.0.0.1:{port}"


# -- fake claude ----------------------------------------------------------------------------


FAKE_CLAUDE = """#!{python}
import json, os, sys
if sys.argv[1:] == ["--version"]:
    print(os.environ.get("FAKE_CLAUDE_VERSION", "{tested}") + " (Claude Code)")
    sys.exit(0)
with open(os.environ["FAKE_CLAUDE_OUT"], "w") as f:
    json.dump({"argv": sys.argv, "env": dict(os.environ)}, f)
sys.exit(7)
"""


@pytest.fixture
def claude_bin(tmp_path: Path) -> Path:
    d = tmp_path / "bin"
    d.mkdir()
    script = d / "claude"
    script.write_text(
        FAKE_CLAUDE.replace("{python}", sys.executable).replace(
            "{tested}", la.TESTED_CLAUDE_VERSION
        )
    )
    script.chmod(0o755)
    return d


def _environ(claude_bin: Path, tmp_path: Path, **extra: str) -> dict[str, str]:
    e = {
        "PATH": f"{claude_bin}{os.pathsep}/usr/bin{os.pathsep}/bin",
        "HOME": str(tmp_path),
        "FAKE_CLAUDE_OUT": str(tmp_path / "dump.json"),
        "LLM_GATE_TOKEN": TOKEN,
    }
    e.update(extra)
    return e


def _loader(**agent: Any) -> Any:
    """agent.yaml as the launcher reads it: the given keys over the defaults."""

    def load() -> dict[str, Any]:
        base = agent_config()
        base.update(agent)
        return base

    return load


@pytest.fixture
def spawn(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run the child instead of exec'ing over the test process."""

    def run_child(path: str, argv: list[str], environ: dict[str, str]) -> int:
        return subprocess.run([path, *argv[1:]], env=environ, check=False).returncode

    monkeypatch.setattr(la, "_exec", run_child)


def _dump(tmp_path: Path) -> dict[str, Any]:
    data: dict[str, Any] = json.loads((tmp_path / "dump.json").read_text())
    return data


def _no_token(*texts: str) -> None:
    for t in texts:
        assert TOKEN not in t


# -- environment ----------------------------------------------------------------------------


def test_child_env_sets_gate_and_removes_cloud_credentials() -> None:
    environ = {
        "PATH": "/bin",
        "EDITOR": "vi",
        "ANTHROPIC_API_KEY": "paid-1",
        "OPENAI_API_KEY": "paid-2",
        "CHAT_GPT_KEY": "paid-3",
        "CLAUDE_CODE_OAUTH_TOKEN": "sub-1",
        "CLAUDE_CODE_USE_BEDROCK": "1",
        "CLAUDE_CODE_USE_SOMETHING_NEW": "1",
        "AWS_BEARER_TOKEN_BEDROCK": "paid-4",
        "ANTHROPIC_BASE_URL": "https://elsewhere.example",
        "ANTHROPIC_AUTH_TOKEN": "old",
    }
    out = la.child_env(
        environ, "http://127.0.0.1:9", TOKEN, {"main": "gate-code", "haiku": "gate-code-fast"}
    )
    assert out["ANTHROPIC_BASE_URL"] == "http://127.0.0.1:9"
    assert out["ANTHROPIC_AUTH_TOKEN"] == TOKEN
    assert out["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"
    assert out["ANTHROPIC_MODEL"] == "gate-code"
    assert out["ANTHROPIC_DEFAULT_HAIKU_MODEL"] == "gate-code-fast"
    assert out["ANTHROPIC_SMALL_FAST_MODEL"] == "gate-code-fast"
    assert out["EDITOR"] == "vi" and out["PATH"] == "/bin"
    for gone in (
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
        "CHAT_GPT_KEY",
        "CLAUDE_CODE_OAUTH_TOKEN",
        "CLAUDE_CODE_USE_BEDROCK",
        "CLAUDE_CODE_USE_SOMETHING_NEW",
        "AWS_BEARER_TOKEN_BEDROCK",
    ):
        assert gone not in out
    assert "paid" not in json.dumps(out)
    assert environ["ANTHROPIC_API_KEY"] == "paid-1"  # the caller's mapping is untouched


def test_launch_passes_arguments_through_and_builds_the_environment(
    gate: FakeGate, claude_bin: Path, tmp_path: Path, spawn: None, capsys: Any, caplog: Any
) -> None:
    caplog.set_level(logging.DEBUG)
    environ = _environ(
        claude_bin, tmp_path, ANTHROPIC_API_KEY="paid-key", OPENAI_API_KEY="paid-key2"
    )
    args = ["-p", "fix the bug; rm nothing", "--model", "opus", "--", "--check", "--gate"]
    code = la.run(
        ["--gate", gate.url, *args],
        environ,
        load=_loader(claude={"models": {"main": "gate-code", "haiku": "gate-code-fast"}}),
    )
    assert code == 7
    d = _dump(tmp_path)
    assert d["argv"][1:] == args
    e = d["env"]
    assert e["ANTHROPIC_BASE_URL"] == gate.url
    assert e["ANTHROPIC_AUTH_TOKEN"] == TOKEN
    assert e["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] == "1"
    assert e["ANTHROPIC_MODEL"] == "gate-code"
    assert e["ANTHROPIC_DEFAULT_HAIKU_MODEL"] == "gate-code-fast"
    assert "ANTHROPIC_API_KEY" not in e and "OPENAI_API_KEY" not in e
    assert "ANTHROPIC_DEFAULT_OPUS_MODEL" not in e  # roles not configured stay unset
    out = capsys.readouterr()
    _no_token(out.out, out.err, caplog.text)
    assert out.err == ""  # tested version: no warning


def test_real_exec_from_the_module(gate: FakeGate, claude_bin: Path, tmp_path: Path) -> None:
    environ = _environ(claude_bin, tmp_path, LLM_GATE_URL=gate.url)
    environ["LLM_GATE_CONFIG_ROOT"] = str(config.PACKAGE_DEFAULTS)
    environ["PYTHONPATH"] = os.pathsep.join(sys.path)
    done = subprocess.run(
        [sys.executable, "-m", "llm_gate.agent.launcher", "--claude", "--version-x", "a b"],
        env=environ,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert done.returncode == 7, done.stderr
    d = _dump(tmp_path)
    assert d["argv"][1:] == ["--version-x", "a b"]
    assert d["env"]["ANTHROPIC_AUTH_TOKEN"] == TOKEN
    _no_token(done.stdout, done.stderr)
    # the shipped defaults map nothing, so the probe names were asked for
    assert {b["model"] for b in gate.messages()} == set(la.PROBE_MODELS)


# -- finding the gate -----------------------------------------------------------------------


def test_gates_are_tried_in_order(claude_bin: Path, tmp_path: Path, spawn: None) -> None:
    wrong = FakeGate(token="another-token")
    good = FakeGate()
    later = FakeGate()
    try:
        dead = _dead_url()
        code = la.run(
            [],
            _environ(claude_bin, tmp_path),
            load=_loader(gate_urls=[dead, wrong.url + "/", good.url + "/v1", later.url]),
        )
        assert code == 7
        assert _dump(tmp_path)["env"]["ANTHROPIC_BASE_URL"] == good.url
        assert wrong.requests and good.requests and not later.requests
    finally:
        for g in (wrong, good, later):
            g.close()


def test_no_gate_answers_names_every_address(claude_bin: Path, tmp_path: Path, capsys: Any) -> None:
    wrong = FakeGate(token="another-token")
    try:
        dead = _dead_url()
        with pytest.raises(la.LaunchError) as exc:
            la.run([], _environ(claude_bin, tmp_path), load=_loader(gate_urls=[dead, wrong.url]))
        assert exc.value.code == la.EXIT_NO_GATE
        msg = str(exc.value)
        assert dead in msg and wrong.url in msg and "refused the token" in msg
        assert "agent.yaml gate_urls" in msg
        _no_token(msg)
    finally:
        wrong.close()


def test_gate_flag_and_env_win_over_config(
    gate: FakeGate, claude_bin: Path, tmp_path: Path
) -> None:
    s = la.Settings(gate_urls=["http://127.0.0.1:1"])
    assert la.candidate_urls(la.Options(gate=gate.url), {"LLM_GATE_URL": "http://x:2"}, s) == (
        [gate.url],
        "--gate",
    )
    assert la.candidate_urls(la.Options(), {"LLM_GATE_URL": "http://x:2/"}, s) == (
        ["http://x:2"],
        "LLM_GATE_URL",
    )
    assert la.candidate_urls(la.Options(), {}, s) == (
        ["http://127.0.0.1:1"],
        "agent.yaml gate_urls",
    )
    default = la.settings_from(_loader()())
    assert default.gate_urls == ["http://127.0.0.1:18100"]
    with pytest.raises(la.LaunchError):
        la.normalize_url("ftp://x")


# -- the token ------------------------------------------------------------------------------


def test_missing_token(claude_bin: Path, tmp_path: Path) -> None:
    environ = _environ(claude_bin, tmp_path)
    del environ["LLM_GATE_TOKEN"]
    with pytest.raises(la.LaunchError) as exc:
        la.run([], environ, load=_loader())
    assert exc.value.code == la.EXIT_USAGE
    assert "LLM_GATE_TOKEN" in str(exc.value) and "token_file" in str(exc.value)


def test_token_from_legacy_variable_and_from_file(tmp_path: Path) -> None:
    s = la.Settings()
    assert la.find_token({"BLAZEN_GATEWAY_TOKEN": TOKEN}, s) == TOKEN
    marker = tmp_path / "ran"
    f = tmp_path / "gate.env"
    f.write_text(f"# comment\nOTHER=$(touch {marker})\nexport LLM_GATE_TOKEN='{TOKEN}'\n")
    f.chmod(0o600)
    s = la.Settings(token_file=f)
    assert la.find_token({}, s) == TOKEN
    assert la.read_env_file(f)["OTHER"] == f"$(touch {marker})"  # data, not shell
    assert not marker.exists()
    assert la.find_token({"LLM_GATE_TOKEN": "from-env"}, s) == "from-env"  # env wins
    with pytest.raises(la.LaunchError) as exc:
        la.find_token({}, la.Settings(token_file=tmp_path / "missing.env"))
    assert "missing.env" in str(exc.value)


def test_group_readable_token_file_warns_without_the_token(tmp_path: Path, capsys: Any) -> None:
    f = tmp_path / "gate.env"
    f.write_text(f"BLAZEN_GATEWAY_TOKEN={TOKEN}\n")
    f.chmod(stat.S_IRUSR | stat.S_IWUSR | stat.S_IRGRP)
    assert la.find_token({}, la.Settings(token_file=f)) == TOKEN
    err = capsys.readouterr().err
    assert "chmod 600" in err
    _no_token(err)


# -- the door -------------------------------------------------------------------------------


def test_unmapped_door_says_which_key_to_set(claude_bin: Path, tmp_path: Path) -> None:
    g = FakeGate(mapped=set())
    try:
        with pytest.raises(la.LaunchError) as exc:
            la.run(["--gate", g.url], _environ(claude_bin, tmp_path), load=_loader())
        assert exc.value.code == la.EXIT_DOOR
        msg = str(exc.value)
        assert "gateway.anthropic.models" in msg and "claude.models in agent.yaml" in msg
        assert "gate-code-fast" in msg  # what the gate serves
        # the probe never had a model run: every request had an empty message list
        assert all(b["messages"] == [] for b in g.messages())
    finally:
        g.close()


def test_partly_mapped_door_warns(
    claude_bin: Path, tmp_path: Path, spawn: None, capsys: Any
) -> None:
    g = FakeGate(mapped={"gate-code"})
    try:
        models = {"main": "gate-code", "haiku": "small-model"}
        code = la.run(
            ["--gate", g.url],
            _environ(claude_bin, tmp_path),
            load=_loader(claude={"models": models}),
        )
        assert code == 7
        err = capsys.readouterr().err
        assert "small-model" in err and "gateway.anthropic.models" in err
    finally:
        g.close()


def test_unknown_model_role_is_refused() -> None:
    with pytest.raises(la.LaunchError) as exc:
        la.settings_from(_loader(claude={"models": {"tiny": "x"}})())
    assert "claude.models.tiny" in str(exc.value)


# -- version, --check, --print-env ----------------------------------------------------------


def test_version_warning(
    gate: FakeGate, claude_bin: Path, tmp_path: Path, spawn: None, capsys: Any
) -> None:
    environ = _environ(claude_bin, tmp_path, FAKE_CLAUDE_VERSION="9.9.9")
    assert la.run(["--gate", gate.url], environ, load=_loader()) == 7
    err = capsys.readouterr().err
    assert "9.9.9" in err and la.TESTED_CLAUDE_VERSION in err and "not support" in err
    assert la.version_warning(la.TESTED_CLAUDE_VERSION) is None
    assert la.version_warning(None) is not None


def test_check_reports_model_upstream_and_time(
    gate: FakeGate, claude_bin: Path, tmp_path: Path, capsys: Any, caplog: Any
) -> None:
    caplog.set_level(logging.DEBUG)
    code = la.run(
        ["--check", "--gate", gate.url],
        _environ(claude_bin, tmp_path),
        load=_loader(claude={"models": {"main": "gate-code"}}),
    )
    assert code == 0
    out = capsys.readouterr()
    assert "route OK in" in out.out and " s" in out.out
    assert "served:   gate-code" in out.out and "upstream: box-a-coder" in out.out
    assert not (tmp_path / "dump.json").exists()  # claude was not started
    sent = [b for b in gate.messages() if b["messages"]]
    assert len(sent) == 1 and sent[0]["max_tokens"] <= 16
    _no_token(out.out, out.err, caplog.text)


def test_check_failure(gate: FakeGate, claude_bin: Path, tmp_path: Path, capsys: Any) -> None:
    gate.answer_status = 503
    code = la.run(["--check", "--gate", gate.url], _environ(claude_bin, tmp_path), load=_loader())
    assert code == la.EXIT_CHECK_FAILED
    out = capsys.readouterr().out
    assert "route FAILED" in out and "503" in out and "no upstream answered" in out


def test_print_env_shows_names_never_values(claude_bin: Path, tmp_path: Path, capsys: Any) -> None:
    environ = _environ(claude_bin, tmp_path, ANTHROPIC_API_KEY="paid-secret-1")
    code = la.run(
        ["--print-env"], environ, load=_loader(claude={"models": {"haiku": "gate-code-fast"}})
    )
    assert code == 0
    out = capsys.readouterr()
    for name in (
        "ANTHROPIC_BASE_URL",
        "ANTHROPIC_AUTH_TOKEN",
        "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL",
        "ANTHROPIC_API_KEY",
    ):
        assert name in out.out
    assert "paid-secret-1" not in out.out and "gate-code-fast" not in out.out
    assert "127.0.0.1" not in out.out
    _no_token(out.out, out.err)


def test_main_reports_errors_without_the_token(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: Any
) -> None:
    monkeypatch.setenv("LLM_GATE_TOKEN", TOKEN)
    monkeypatch.setenv("LLM_GATE_URL", _dead_url())
    assert la.main(["--claude"]) == la.EXIT_NO_GATE
    out = capsys.readouterr()
    assert "no gate answered" in out.err
    _no_token(out.out, out.err)
    assert la.main(["--help"]) == 0
    assert "--print-env" in capsys.readouterr().out


def test_parse_args() -> None:
    o = la.parse_args(["--claude", "--gate=http://h:1", "--check"])
    assert (o.gate, o.check, o.claude_args) == ("http://h:1", True, [])
    o = la.parse_args(["--print-env", "--", "--check"])
    assert o.print_env and o.claude_args == ["--check"]
    o = la.parse_args(["-p", "--check"])  # the first foreign word ends our options
    assert not o.check and o.claude_args == ["-p", "--check"]
    with pytest.raises(la.LaunchError):
        la.parse_args(["--gate"])
    with pytest.raises(la.LaunchError):
        la.parse_args(["--check", "--print-env"])

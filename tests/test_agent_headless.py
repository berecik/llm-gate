# SPDX-License-Identifier: AGPL-3.0-or-later
"""Headless runs, sessions and the command wiring: the JSON result and its
exit codes, the diff (git and not), ``--worktree`` leaving the working tree
alone, session files (redacted, resumable, listed), and ``llm-gate code``
next to the unchanged gateway entry point."""

from __future__ import annotations

import io
import json
import subprocess
import sys
import tomllib
import types
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, Reply, text, tools

from llm_gate.agent import cli
from llm_gate.agent.headless import (
    EXIT_CODES,
    Options,
    _text_summary,
    exit_code,
    run_headless,
)
from llm_gate.agent.session import Session, close_open_calls, list_sessions, sessions_dir

REPO = Path(__file__).resolve().parents[1]
RESULT_KEYS = {
    "version",
    "session",
    "status",
    "stop_reason",
    "exit_code",
    "error",
    "final",
    "model",
    "project",
    "worktree",
    "files_changed",
    "diff",
    "commands",
    "refused",
    "refused_by_rule",
    "todos",
    "steps",
    "tokens",
    "tool_calls",
    "tool_errors",
    "wall_s",
}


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
    for k in ("http_proxy", "HTTP_PROXY"):
        monkeypatch.delenv(k, raising=False)
    yield


@pytest.fixture
def proj(tmp_path: Path) -> Path:
    r = tmp_path / "proj"
    r.mkdir()
    (r / "calc.py").write_text("def add(a, b):\n    return a + b\n")
    return r


def git_repo(root: Path) -> None:
    for args in (["init", "-q", "-b", "main"], ["add", "-A"], ["commit", "-qm", "init"]):
        subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def headless(
    fake: FakeModel, root: Path, task: str = "do it", **opts: Any
) -> tuple[int, dict[str, Any]]:
    import os

    os.environ["LLM_GATE_URL"] = fake.url
    try:
        out = io.StringIO()
        code = run_headless(Options(cwd=root, **opts), task, output="json", out=out)
    finally:
        del os.environ["LLM_GATE_URL"]
    return code, json.loads(out.getvalue())


EDIT = ("edit", {"path": "calc.py", "old_string": "a + b", "new_string": "b + a"})


# -- headless results ----------------------------------------------------------------------


def test_json_result_in_a_git_repo(proj: Path) -> None:
    git_repo(proj)
    script = [
        tools(EDIT, ("write", {"path": "new.txt", "content": "n\n"})),
        tools(("bash", {"command": "git status --short"})),
        text("Swapped the operands."),
    ]
    with FakeModel(script) as fake:
        code, res = headless(fake, proj)
    assert code == 0 and set(res) == RESULT_KEYS
    assert res["status"] == "ok" and res["stop_reason"] == "done"
    assert res["final"] == "Swapped the operands." and res["steps"] == 3
    assert res["files_changed"] == [
        {"path": "calc.py", "change": "modified"},
        {"path": "new.txt", "change": "added"},
    ]
    assert "-    return a + b" in res["diff"] and "+n" in res["diff"]
    assert res["commands"][0]["command"] == "git status --short"
    assert res["commands"][0]["exit_code"] == 0
    assert res["tokens"]["total"] == 330 and res["worktree"] is None
    assert res["tool_calls"] == {"edit": 1, "write": 1, "bash": 1}
    # the diff applies to the original state
    subprocess.run(["git", "stash", "-u", "-q"], cwd=proj, check=True)
    p = subprocess.run(
        ["git", "apply", "--check", "-"], cwd=proj, input=res["diff"], text=True, check=False
    )
    assert p.returncode == 0


def test_diff_outside_git_comes_from_the_agents_edits(proj: Path) -> None:
    with FakeModel([tools(EDIT), text("ok")]) as fake:
        code, res = headless(fake, proj)
    assert code == 0 and res["files_changed"] == [{"path": "calc.py", "change": "modified"}]
    assert "+    return b + a" in res["diff"]


def test_refusals_exit_3(proj: Path) -> None:
    script = [tools(("bash", {"command": "git push"})), text("could not push")]
    with FakeModel(script) as fake:
        code, res = headless(fake, proj)
    assert code == 3 == res["exit_code"] and res["status"] == "incomplete"
    assert res["refused"][0]["target"] == "git push"


def test_a_search_that_leaves_files_out_is_no_refusal(proj: Path) -> None:
    (proj / "vendor").mkdir()
    (proj / "vendor" / "secrets.rs").write_text("pub struct Secrets { token: String }\n")
    (proj / "secrets.yaml").write_text("k: v\n")
    script = [tools(("grep", {"pattern": "add|Secrets|k:"})), text("done")]
    with FakeModel(script) as fake:
        code, res = headless(fake, proj)
    assert code == 0 and res["refused"] == []


def test_allow_flag_lifts_a_refusal(proj: Path) -> None:
    script = [tools(("bash", {"command": "echo ok | xargs echo"})), text("done")]
    with FakeModel(script) as fake:
        code, res = headless(fake, proj, allow=("bash:echo ok", "bash:xargs echo"))
    # xargs still asks: it runs a command built from its input
    assert code == 3
    script = [tools(("bash", {"command": "wc -c calc.py"})), text("done")]
    with FakeModel(script) as fake:
        code, res = headless(fake, proj, deny=("bash:wc",))
    assert code == 3 and "session deny rule" in res["refused"][0]["reason"]


def test_step_limit_exit_4(proj: Path) -> None:
    def loop(body: dict[str, Any], n: int) -> Reply:
        return tools(("glob", {"pattern": "*"}))

    with FakeModel(loop) as fake:
        code, res = headless(fake, proj, max_steps=2)
    assert code == 4 and res["stop_reason"] == "max_steps" and res["steps"] == 2


def test_upstream_error_exit_1(proj: Path) -> None:
    with FakeModel([Reply(status=401)]) as fake:
        code, res = headless(fake, proj)
    assert code == 1 and res["status"] == "error" and "401" in res["error"]


def test_missing_token_exit_2(proj: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_GATE_TOKEN")
    with FakeModel([]) as fake:
        code, res = headless(fake, proj)
    assert code == 2 and res["stop_reason"] == "usage" and "LLM_GATE_TOKEN" in res["error"]


def test_bad_rule_exit_2(proj: Path) -> None:
    with FakeModel([]) as fake:
        code, _res = headless(fake, proj, allow=("net:x",))
    assert code == 2


def test_a_harmless_refusal_is_listed_and_explained(proj: Path) -> None:
    script = [tools(("bash", {"command": "curl -s https://example.invalid"})), text("Done.")]
    with FakeModel(script) as fake:
        code, res = headless(fake, proj)
    assert (code, res["status"], res["stop_reason"]) == (3, "incomplete", "done")
    assert [r["target"] for r in res["refused"]] == ["curl -s https://example.invalid"]
    said = io.StringIO()
    _text_summary(res, said)
    assert "the model said it is done" in said.getvalue()


def test_exit_code_table() -> None:
    assert exit_code("done", 0) == 0 and exit_code("done", 2) == 3
    assert [exit_code(r, 0) for r in ("max_steps", "time_limit", "context_full")] == [4, 5, 6]
    assert exit_code("interrupted", 0) == 130 and exit_code("weird", 0) == 1
    assert EXIT_CODES["usage"] == 2


# -- worktree ------------------------------------------------------------------------------


def test_worktree_leaves_the_working_tree_alone(proj: Path, tmp_path: Path) -> None:
    git_repo(proj)
    (proj / "wip.txt").write_text("uncommitted\n")  # the worktree starts from this state
    script = [
        tools(("read", {"path": "wip.txt"})),
        tools(EDIT, ("bash", {"command": "pwd"})),
        text("done"),
    ]
    with FakeModel(script) as fake:
        code, res = headless(fake, proj, worktree=True)
    assert code == 0
    assert "uncommitted" in fake.bodies[1]["messages"][-1]["content"]
    assert res["files_changed"] == [{"path": "calc.py", "change": "modified"}]
    assert "+    return b + a" in res["diff"]
    assert (proj / "calc.py").read_text() == "def add(a, b):\n    return a + b\n"
    wt = Path(res["worktree"]["path"])
    assert not wt.exists() and res["worktree"]["kept"] is False
    pwd = fake.bodies[2]["messages"][-1]["content"]
    assert pwd.splitlines()[0] == str(wt)  # commands ran in the worktree
    status = subprocess.run(
        ["git", "status", "--porcelain"], cwd=proj, capture_output=True, text=True, check=True
    ).stdout
    assert status.strip() == "?? wip.txt"
    listed = subprocess.run(
        ["git", "worktree", "list"], cwd=proj, capture_output=True, text=True, check=True
    ).stdout
    assert len(listed.strip().splitlines()) == 1
    p = subprocess.run(
        ["git", "apply", "--check", "-"], cwd=proj, input=res["diff"], text=True, check=False
    )
    assert p.returncode == 0


def test_a_new_file_does_not_say_that_a_person_wrote_it(proj: Path) -> None:
    git_repo(proj)
    new = {"path": "new.py", "content": "# Written by hand\nx = 1\n"}
    with FakeModel([tools(("write", new)), text("done")]) as fake:
        code, res = headless(fake, proj, worktree=True)
    assert code == 0 and "+x = 1" in res["diff"] and "Written by hand" not in res["diff"]
    assert res["notices"][0].startswith("new.py: an agent wrote this file")


def test_worktree_can_be_kept_and_writes_stay_inside(proj: Path) -> None:
    git_repo(proj)
    outside = proj / "calc.py"
    script = [tools(("write", {"path": str(outside), "content": "x"})), text("done")]
    with FakeModel(script) as fake:
        code, res = headless(fake, proj, worktree=True, keep_worktree=True)
    # the project itself is outside the worktree: writing there is denied
    assert code == 3 and res["refused"][0]["tool"] == "write"
    assert Path(res["worktree"]["path"]).is_dir()
    assert outside.read_text().startswith("def add")


def test_worktree_needs_git(proj: Path) -> None:
    with FakeModel([]) as fake:
        code, res = headless(fake, proj, worktree=True)
    assert code == 2 and "not a git repository" in res["error"]


# -- sessions ------------------------------------------------------------------------------


def test_session_file_is_redacted_and_resumable(proj: Path) -> None:
    secret = "API_KEY=abcdef0123456789abcdef"
    script = [tools(("bash", {"command": f"echo {secret}"})), text("printed it")]
    with FakeModel(script) as fake:
        code, res = headless(fake, proj)
        assert code == 0
        # the model saw the real output (it is local); the file did not keep it
        assert "abcdef0123456789abcdef" in fake.bodies[1]["messages"][-1]["content"]
    path = sessions_dir() / f"{res['session']}.jsonl"
    raw = path.read_text()
    assert "abcdef0123456789abcdef" not in raw and "[REDACTED]" in raw
    assert oct(path.stat().st_mode & 0o777) == "0o600"
    types_seen = [json.loads(ln)["type"] for ln in raw.splitlines()]
    assert types_seen[0] == "meta" and types_seen[-1] == "end"
    assert {"message", "tool", "usage"} <= set(types_seen)
    end = json.loads(raw.splitlines()[-1])
    assert end["stop_reason"] == "done" and end["tool_calls"] == {"bash": 1}

    with FakeModel([text("still here")]) as fake:
        _code, res2 = headless(fake, proj, task="and now?", resume=res["session"])
        msgs = fake.bodies[0]["messages"]
    assert res2["session"] == res["session"]
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "assistant", "user"]
    assert msgs[-1]["content"] == "and now?"


def test_continue_picks_the_last_session_of_this_project(proj: Path, tmp_path: Path) -> None:
    other = tmp_path / "other"
    other.mkdir()
    with FakeModel([text("one")]) as fake:
        _, first = headless(fake, proj, task="first")
    with FakeModel([text("two")]) as fake:
        headless(fake, other, task="elsewhere")
    with FakeModel([text("three")]) as fake:
        _, again = headless(fake, proj, task="again", resume="")
    assert again["session"] == first["session"]
    items = list_sessions()
    assert {i["prompt"] for i in items} == {"first", "elsewhere"}
    assert Session.open(first["session"][:-2]).id == first["session"]


def test_resume_unknown_session_exit_2(proj: Path) -> None:
    with FakeModel([]) as fake:
        code, res = headless(fake, proj, resume="20990101-000000-ffffff")
    assert code == 2 and "no session" in res["error"]


def test_close_open_calls() -> None:
    msgs = [
        {"role": "user", "content": "x"},
        {"role": "assistant", "tool_calls": [{"id": "a"}, {"id": "b"}]},
        {"role": "tool", "tool_call_id": "a", "content": "ok"},
        {"role": "user", "content": "y"},
    ]
    out = close_open_calls(msgs)
    assert [m.get("tool_call_id") for m in out if m["role"] == "tool"] == ["a", "b"]
    assert out[-1]["content"] == "y"


# -- command wiring ------------------------------------------------------------------------


def test_cli_headless_and_sessions(
    proj: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    with FakeModel([text("hello from the agent")]) as fake:
        monkeypatch.setenv("LLM_GATE_URL", fake.url)
        code = cli.main(["-p", "say hi", "-C", str(proj), "--output", "json"])
    out = json.loads(capsys.readouterr().out)
    assert code == 0 and out["final"] == "hello from the agent"
    with FakeModel([text("plain")]) as fake:
        monkeypatch.setenv("LLM_GATE_URL", fake.url)
        code = cli.main(["-p", "again", "-C", str(proj)])
    captured = capsys.readouterr()
    assert code == 0 and captured.out == "plain\n" and "[done]" in captured.err
    monkeypatch.chdir(proj)
    assert cli.main(["sessions"]) == 0
    assert "say hi" in capsys.readouterr().out
    assert cli.main(["sessions", "--all", "--json"]) == 0
    assert len(json.loads(capsys.readouterr().out)) == 2


def test_cli_usage_errors(proj: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert cli.main(["-p", "  ", "-C", str(proj)]) == 2
    assert cli.main(["--worktree", "-C", str(proj)]) == 2


def test_gateway_entry_point_dispatches_code(
    proj: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    from llm_gate.gateway import __main__ as gw

    monkeypatch.chdir(proj)
    assert gw.main(["code", "sessions"]) == 0
    assert "no sessions" in capsys.readouterr().out


def test_gateway_entry_point_unchanged_otherwise(monkeypatch: pytest.MonkeyPatch) -> None:
    from llm_gate.gateway import __main__ as gw

    monkeypatch.delenv("LLM_GATE_TOKEN")
    monkeypatch.setattr(sys, "argv", ["llm-gate"])
    assert gw.main() == 2  # the gateway's own fail-closed start, as before
    assert gw.main([]) == 2
    assert gw.main(["--anything"]) == 2  # extra arguments never meant "code"
    scripts = tomllib.loads((REPO / "pyproject.toml").read_text())["project"]["scripts"]
    assert scripts["llm-gate"] == "llm_gate.gateway.__main__:main"


def test_claude_flag_without_the_launcher(capsys: pytest.CaptureFixture[str]) -> None:
    import importlib.util

    if importlib.util.find_spec("llm_gate.agent.launcher") is not None:
        pytest.skip("reason: the launcher module is installed in this tree")
    assert cli.main(["--claude", "--check"]) == 2
    assert "launcher is not installed" in capsys.readouterr().err


def test_claude_flag_hands_over_the_rest(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[list[str]] = []
    fake = types.ModuleType("llm_gate.agent.launcher")
    fake.main = lambda argv: seen.append(list(argv)) or 7  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "llm_gate.agent.launcher", fake)
    assert cli.main(["--claude", "--check", "-x"]) == 7
    assert seen == [["--check", "-x"]]
    # a task that merely mentions the flag is not a launch
    assert cli._wants_claude(["-p", "--claude"]) is False


def test_python_dash_m_agent_help() -> None:
    p = subprocess.run(
        [sys.executable, "-m", "llm_gate.agent", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert p.returncode == 0 and "llm-gate code" in p.stdout and "--worktree" in p.stdout

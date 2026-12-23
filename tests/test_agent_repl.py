# SPDX-License-Identifier: AGPL-3.0-or-later
"""The terminal front end, driven by scripted input: a task with a
permission question, the slash commands, coloured diffs."""

from __future__ import annotations

import io
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, text, tools

from llm_gate.agent.headless import Options, build
from llm_gate.agent.repl import Repl, Style, TermEvents, colour_diff


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    monkeypatch.setenv("LLM_GATE_TOKEN", "t0ken")
    monkeypatch.setenv("LLM_GATE_STATE_DIR", str(tmp_path / "state"))
    yield


def scripted(lines: list[str]) -> Any:
    def reader(prompt: str) -> str:
        if not lines:
            raise EOFError
        item = lines.pop(0)
        if item == "^C":
            raise KeyboardInterrupt
        return item

    return reader


def session(fake: FakeModel, root: Path, lines: list[str], monkeypatch: Any) -> str:
    monkeypatch.setenv("LLM_GATE_URL", fake.url)
    out = io.StringIO()
    reader = scripted(lines)
    ev = TermEvents(out, colour=False, reader=reader)
    built = build(Options(cwd=root), root, interactive=True, events=ev)
    assert Repl(built, ev, reader=reader).loop() == 0
    return out.getvalue()


def test_task_with_a_permission_question(tmp_path: Path, monkeypatch: Any) -> None:
    (tmp_path / "a.py").write_text("x = 1\n")
    script = [
        tools(("edit", {"path": "a.py", "old_string": "x = 1", "new_string": "x = 2"})),
        tools(("bash", {"command": "curl --version"})),
        text("Changed x."),
    ]
    with FakeModel(script) as fake:
        out = session(fake, tmp_path, ["change x", "n", "/cost", "/quit"], monkeypatch)
    assert "● edit a.py" in out and "-x = 1" in out and "+x = 2" in out
    assert "bash needs your permission" in out and "curl --version" in out
    assert "not permitted — the owner said no" in out
    assert "Changed x." in out and "tokens: 300 in, 30 out" in out


def test_slash_commands(tmp_path: Path, monkeypatch: Any) -> None:
    lines = [
        "/help",
        "/model gate-code",
        "/permissions allow bash make build",
        "/permissions",
        "/compact",
        "/todo",
        "/resume",
        "/nope",
        "^C",
        "/quit",
    ]
    with FakeModel([]) as fake:
        out = session(fake, tmp_path, lines, monkeypatch)
    assert "/permissions allow KIND PAT" in out
    assert "model: gate-code (then gate-code-fast)" in out
    assert "allow bash 'make build' for this session" in out
    assert "session:\n  allow bash: make build" in out and "base:" in out
    assert "compacted 0 message(s)" in out and "(no task list)" in out
    assert "unknown command /nope" in out and "Ctrl-D or /quit" in out


def test_resume_inside_the_repl(tmp_path: Path, monkeypatch: Any) -> None:
    with FakeModel([text("first answer")]) as fake:
        session(fake, tmp_path, ["remember 42"], monkeypatch)
    from llm_gate.agent.session import list_sessions

    sid = list_sessions()[0]["id"]
    with FakeModel([text("it was 42")]) as fake:
        out = session(fake, tmp_path, ["/resume", f"/resume {sid}", "what number?"], monkeypatch)
        roles = [m["role"] for m in fake.bodies[0]["messages"]]
    assert sid in out and "resumed" in out
    assert roles == ["system", "user", "assistant", "user"]


def test_colour_diff() -> None:
    d = "--- a/x\n+++ b/x\n@@ -1 +1 @@\n-old\n+new\n ctx\n"
    plain = colour_diff(d, Style(False))
    assert plain == d.rstrip("\n")
    coloured = colour_diff(d, Style(True))
    assert "\033[32m+new\033[0m" in coloured and "\033[31m-old\033[0m" in coloured
    long = "".join(f"+{i}\n" for i in range(200))
    assert "more lines" in colour_diff(long, Style(False), max_lines=10)

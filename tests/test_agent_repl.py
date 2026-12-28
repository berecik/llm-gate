# SPDX-License-Identifier: AGPL-3.0-or-later
"""The terminal front end, driven by scripted input: a task with a
permission question, the slash commands, coloured diffs."""

from __future__ import annotations

import io
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, Reply, text, tools
from test_cascade import BAD, FIX, GOOD, by_model, make_repo

from llm_gate.agent.cascade import Cascade
from llm_gate.agent.headless import Options, build
from llm_gate.agent.permissions import Policy
from llm_gate.agent.repl import Repl, Style, TermEvents, colour_diff, session_rules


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


def session(
    fake: FakeModel, root: Path, lines: list[str], monkeypatch: Any, interactive: bool = True
) -> str:
    monkeypatch.setenv("LLM_GATE_URL", fake.url)
    out = io.StringIO()
    reader = scripted(lines)
    ev = TermEvents(out, colour=False, reader=reader)
    built = build(Options(cwd=root), root, interactive=True, events=ev)
    assert Repl(built, ev, reader=reader, interactive=interactive).loop() == 0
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


# -- /cascade ----------------------------------------------------------------------------


def _repo(tmp_path: Path, monkeypatch: Any) -> Path:
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", "/dev/null")
    for who in ("AUTHOR", "COMMITTER"):
        monkeypatch.setenv(f"GIT_{who}_NAME", "t")
        monkeypatch.setenv(f"GIT_{who}_EMAIL", "t@example.invalid")
    return make_repo(tmp_path / "proj")


def _fixes(*after: Reply) -> Any:
    return by_model(gate_code_fast=[tools(FIX), text("Fixed."), *after])


def test_cascade_applies_on_a_yes_and_the_conversation_goes_on(
    tmp_path: Path, monkeypatch: Any
) -> None:
    repo = _repo(tmp_path, monkeypatch)
    lines = [
        """/cascade --local-only don't break "add", fix it""",
        "y",
        "what now?",
        "and then?",
    ]
    with FakeModel(_fixes(text("Nothing more."), text("Done."))) as fake:
        out = session(fake, repo, lines, monkeypatch)
        first, last = fake.bodies[0], fake.bodies[-1]
    assert (repo / "calc.py").read_text() == GOOD
    assert "+    return a + b" in out and "[cascade " in out and "check adds: pass" in out
    assert "applied to the working tree" in out and "--apply" not in out
    # the task arrives with its quotes; the session's own conversation is separate
    assert """don't break "add", fix it""" in first["messages"][1]["content"]
    assert [m["role"] for m in last["messages"]] == [
        "system",
        "user",
        "assistant",
        "user",
    ]
    said, note = last["messages"][1]["content"].split("\n\n")
    assert said == "what now?" and "\n" not in note
    assert "ok, changes to calc.py: applied to the working tree" in note
    assert last["messages"][3]["content"] == "and then?"  # the note is given once


def test_cascade_applies_only_on_a_yes(tmp_path: Path, monkeypatch: Any) -> None:
    repo = _repo(tmp_path, monkeypatch)
    real, results = Cascade.run, []

    def run_once(self: Cascade, task: str) -> Any:  # its result is offered again and again
        results.append(results[0] if results else real(self, task))
        return results[-1]

    monkeypatch.setattr(Cascade, "run", run_once)
    answers = ["", "n", "a", "^C"]
    ask = "/cascade --local-only fix add"
    lines = [x for a in answers for x in (ask, a)] + [ask]  # the last one: end of the input
    with FakeModel(_fixes()) as fake:
        out = session(fake, repo, lines, monkeypatch)
    assert out.count("not applied (the user said no)") == len(results) == len(answers) + 1
    assert (repo / "calc.py").read_text() == BAD


def test_cascade_never_applies_without_a_terminal(tmp_path: Path, monkeypatch: Any) -> None:
    repo = _repo(tmp_path, monkeypatch)
    lines = ["/cascade --local-only fix add", "/todo", "yes"]
    with FakeModel(_fixes()) as fake:
        out = session(fake, repo, lines, monkeypatch, interactive=False)
    assert "standard input is not a terminal" in out and "Apply this diff" not in out
    assert "(no task list)" in out  # the next line is a command, not an answer
    assert (repo / "calc.py").read_text() == BAD


def test_a_failed_cascade_is_not_offered(tmp_path: Path, monkeypatch: Any) -> None:
    repo = _repo(tmp_path, monkeypatch)
    # the session's rules hold in the cascade: the check is refused, nothing can pass
    lines = ["/permissions deny bash grep", "/cascade --local-only fix add", "y"]
    with FakeModel(_fixes()) as fake:
        out = session(fake, repo, lines, monkeypatch)
    assert "check adds: refused" in out and "the cascade did not succeed" in out
    assert "Apply this diff" not in out and (repo / "calc.py").read_text() == BAD


def test_cascade_options_and_errors(tmp_path: Path, monkeypatch: Any) -> None:
    seen: list[tuple[Any, bool]] = []

    def fake_run(self: Cascade, task: str) -> Any:
        seen.append((self.plan, self.local_only))
        raise ValueError("no such luck")

    monkeypatch.setattr(Cascade, "run", fake_run)
    lines = [
        "/cascade x",
        "/cascade --plan x",
        "/cascade --plan --local-only x",
        "/cascade",
        "/cascade --plan",
        "/cascade --apply x",
        "/help",
    ]
    with FakeModel([]) as fake:
        out = session(fake, tmp_path, lines, monkeypatch)
    assert seen == [(None, False), (True, False), (True, True)]
    assert out.count("/cascade: no such luck") == 3
    assert "unknown option --apply" in out and out.count("usage: /cascade") == 3
    assert "/cascade [--plan] [--local-only] TASK\n" in out


def test_ctrl_c_stops_the_whole_cascade(tmp_path: Path, monkeypatch: Any) -> None:
    repo = _repo(tmp_path, monkeypatch)
    from llm_gate.agent.client import ChatClient

    calls = []

    def interrupted(self: ChatClient, *a: Any, **kw: Any) -> Any:
        calls.append(1)
        raise KeyboardInterrupt

    monkeypatch.setattr(ChatClient, "chat", interrupted)
    with FakeModel([]) as fake:
        out = session(fake, repo, ["/cascade --local-only fix add", "/todo"], monkeypatch)
    assert "cascade stopped; nothing applied" in out and "(no task list)" in out
    assert len(calls) == 1


def test_session_rules_for_the_worktree(tmp_path: Path) -> None:
    p = Policy(tmp_path)
    root = p.root
    p.grant("bash", "make build")
    p.grant("read", "/data/notes/**")
    p.grant("write", "/data/out.txt")  # would reach outside the worktree
    p.grant("write", f"{root}/.git/info/exclude")
    p.forbid("write", f"{root}/vendor/**")
    p.forbid("write", "docs/**")
    p.forbid("read", str(root))
    allow, deny = session_rules(p)
    assert set(allow) == {
        "bash:make build",
        "read:/data/notes/**",
        "write:.git/info/exclude",
    }
    assert set(deny) == {"write:vendor/**", "write:docs/**", "read:**"}

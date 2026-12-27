# SPDX-License-Identifier: AGPL-3.0-or-later
"""Requests that a model server refuses because of what is in them: a call that was cut off at
the length limit of an answer and is no JSON, and a conversation that is too long. The run goes
on, and when it cannot, the person reads what the server said."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from agent_fake import FakeModel, Reply, text, tools
from test_agent_loop import make_agent
from test_cascade import (  # noqa: F401 — autouse fixture
    FIX,
    _env,
    by_model,
    cascade,
    hops,
    make_repo,
)

from llm_gate.agent.loop import sound_calls
from llm_gate.agent.session import Session

UNREADABLE = "Failed to parse tool call arguments as JSON: missing closing quote"
CUT = '{"path": "big.yaml", "content": "openapi: 3.1.0\\npaths:'


def strict(script: Any) -> Any:
    """A model server that reads the arguments of all earlier calls, as llama.cpp does."""

    def answer(body: dict[str, Any], n: int) -> Reply:
        for m in body["messages"]:
            for call in m.get("tool_calls") or []:
                try:
                    json.loads(call["function"]["arguments"])
                except ValueError:
                    return Reply(status=500, message=UNREADABLE)
        reply: Reply = script(body, n) if callable(script) else script.pop(0)
        return reply

    return answer


def test_a_call_cut_at_the_length_limit_does_not_end_the_run(tmp_path: Path) -> None:
    write = ("write", {"path": "big.yaml", "content": "openapi: 3.1.0\n"})
    replies = [tools(("write", CUT), finish="length"), tools(write), text("Written in parts.")]
    with FakeModel(strict(replies)) as fake:
        agent = make_agent(fake, tmp_path)
        r = agent.run("write it")
    assert (r.stop_reason, r.final) == ("done", "Written in parts."), r
    told = next(m["content"] for m in agent.messages if m["role"] == "tool")
    assert "cut off at the limit of 8192 tokens" in told and "(big.yaml)" in told
    assert "smaller parts" in told and not (tmp_path / "big.yaml").read_text().endswith("paths:")


def test_broken_arguments_of_any_kind_are_kept_as_an_object() -> None:
    def kept(raw: Any) -> str:
        call = {"id": "a", "type": "function", "function": {"name": "x", "arguments": raw}}
        out: str = sound_calls({"role": "assistant", "tool_calls": [call]})["tool_calls"][0][
            "function"
        ]["arguments"]
        return out

    assert kept(CUT) == kept("") == kept("[1]") == kept("null") == "{}"
    assert kept('{"a": 1}') == '{"a": 1}' == kept('"{\\"a\\": 1}"') == kept({"a": 1})


def test_arguments_that_only_python_reads_are_not_kept() -> None:
    for raw in ('{"a": NaN}', '{"a": [-Infinity]}', '{"a": 1e999}', '{"a": "\\ud83d"}'):
        call = {"id": "a", "type": "function", "function": {"name": "x", "arguments": raw}}
        kept = sound_calls({"role": "assistant", "tool_calls": [call]})["tool_calls"][0]
        assert kept["function"]["arguments"] == "{}", raw
    pair = '{"a": "\\ud83d\\ude00"}'
    call = {"id": "a", "type": "function", "function": {"name": "x", "arguments": pair}}
    assert sound_calls({"role": "assistant", "tool_calls": [call]})["tool_calls"] == [call]


def test_a_rate_limit_is_no_full_context(tmp_path: Path) -> None:
    for status, said in (
        (429, "too many tokens"),
        (503, "no upstream answered for m (a: HTTP 429: too many tokens)"),
        (503, "too many tokens per minute"),
    ):
        with FakeModel([Reply(status=status, message=said) for _ in range(9)]) as fake:
            r = make_agent(fake, tmp_path).run("go")
        assert r.stop_reason == "upstream_error", (said, r)
    both = "no upstream answered (a: HTTP 429: too many tokens; b: HTTP 500: exceeds the context)"
    with FakeModel([Reply(status=503, message=both) for _ in range(9)]) as fake:
        assert make_agent(fake, tmp_path).run("go").stop_reason == "context_full"


def test_a_session_with_a_broken_call_can_be_resumed(tmp_path: Path) -> None:
    session = Session.create(tmp_path, "m", directory=tmp_path / "s")
    broken = {"id": "c1", "type": "function", "function": {"name": "write", "arguments": CUT}}
    session.append({"type": "message", "message": {"role": "user", "content": "go"}})
    session.append({"type": "message", "message": {"role": "assistant", "tool_calls": [broken]}})
    with FakeModel(strict([text("ok")])) as fake:
        agent = make_agent(fake, tmp_path)
        agent.resume(session)
        assert agent.run("go on").stop_reason == "done"


def test_an_answer_that_was_all_thinking_is_told_so(tmp_path: Path) -> None:
    with FakeModel([text("", finish="length"), text("ok")]) as fake:
        assert make_agent(fake, tmp_path).run("go").stop_reason == "done"
    assert "cut off at the limit" in fake.bodies[1]["messages"][-1]["content"]


def test_the_oldest_steps_of_a_long_session_are_left_out(tmp_path: Path) -> None:
    """Placeholders and short results add up: compaction alone does not get below the limit."""
    (tmp_path / "a.txt").write_text("x" * 200)
    calls = [tools(("read", {"path": "a.txt", "limit": n + 1})) for n in range(60)]
    with FakeModel(strict([*calls, text("ok")])) as fake:
        agent = make_agent(fake, tmp_path, context_tokens=6000, max_steps=100)
        r = agent.run("the task")
    assert r.stop_reason == "done", r
    first = fake.bodies[-1]["messages"][1]["content"]
    assert first.startswith("the task") and "earlier step(s) of this work were left out" in first
    ids = [c["id"] for m in agent.messages for c in m.get("tool_calls") or []]
    assert len(ids) == sum(m["role"] == "tool" for m in agent.messages) < 60


def test_a_context_error_quoted_by_the_gate_is_compacted_and_sent_again(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_text("x" * 5000)
    said = (
        "no upstream answered for m (a: HTTP 500: the request exceeds the available context size)"
    )
    replies = [*(tools(("read", {"path": "big.txt"})) for _ in range(3))]
    replies += [Reply(status=503, message=said), text("ok")]
    with FakeModel(replies) as fake:
        agent = make_agent(fake, tmp_path)
        assert agent.run("go").stop_reason == "done"
    assert {b["model"] for b in fake.bodies} == {agent.model}  # no other model was asked
    with FakeModel([Reply(status=503, message=said) for _ in range(9)]) as fake:
        r = make_agent(fake, tmp_path).run("go")
    assert r.stop_reason == "context_full" and "available context size" in r.error


def test_after_a_refusal_the_next_round_is_a_new_conversation(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")
    look = tools(("read", {"path": "calc.py"}))
    broken = Reply(status=500, message="slot is broken")
    with FakeModel(by_model(gate_code_fast=[look, broken, tools(FIX), text("ok")])) as fake:
        res = cascade(fake, repo, tmp_path).run("fix the sum").data
    assert res["status"] == "ok" and res["rounds"] == 2, res
    second = fake.bodies[2]["messages"]
    assert [m["role"] for m in second] == ["system", "user"]
    assert "fix the sum" in second[1]["content"] and "Another worker" in second[1]["content"]


def test_the_result_says_what_the_server_answered(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", checks="true")
    look = tools(("read", {"path": "calc.py"}))
    broken = [Reply(status=500, message="slot is broken")] * 3
    with FakeModel(by_model(gate_code_fast=[look, *broken])) as fake:
        res = cascade(fake, repo, tmp_path, deep_model="").run("fix the sum").data
    assert res["error"].endswith("without a change: gate answered 500: slot is broken"), res
    assert hops(res, "worker")[0]["verdict"] == "upstream_error"

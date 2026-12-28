# SPDX-License-Identifier: AGPL-3.0-or-later
"""A worker whose steps ran out is asked once more, without tools, for its last word: a wrong
test or a closed file that it found is then not lost. The round still ends by ``max_steps``."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, Reply, text, tools
from test_agent_loop import make_agent
from test_cascade import (  # noqa: F401 — _env is an autouse fixture
    _env,
    by_model,
    cascade,
    hops,
    make_repo,
)

from llm_gate.agent import loop
from llm_gate.agent.cascade import CLOSING
from llm_gate.agent.openings import not_open
from llm_gate.agent.testguard import wrong_tests

LOOK = tools(("read", {"path": "calc.py"}))
SAID = "Nothing is done.\nWRONG TEST: t/test_a.py::test_add — the specification says a - b"
CLAIM = "t/test_a.py::test_add — the specification says a - b"


def one_round(fake: FakeModel, tmp_path: Path, **kw: Any) -> Any:
    repo = make_repo(tmp_path / "proj")
    c = cascade(fake, repo, tmp_path, worker_max_steps=2, max_rounds=1, deep_model="", **kw)
    c.local_only = True
    return c


def test_the_last_word_reaches_the_readers(tmp_path: Path) -> None:
    heard: list[str] = []

    def gives_up(final: str) -> str:
        heard.append(final)
        return "the test is wrong" if wrong_tests(final) else ""

    with FakeModel(by_model(gate_code_fast=[LOOK, LOOK, text(SAID)])) as fake:
        c = one_round(fake, tmp_path)
        c.gives_up = gives_up
        res = c.run("fix add").data
    assert res["wrong_tests"] == [CLAIM] and res["final"] == SAID and heard == [SAID]
    assert res["chain_end"]["cut"] == {"kind": "not_open", "why": "the test is wrong"}
    # For everything else the steps ran out, and the closing turn is no step.
    assert res["worker_end"] == "max_steps" and res["steps"] == 2
    assert [h["verdict"] for h in hops(res, "worker")] == ["max_steps"]
    assert res["tokens"] == {"prompt": 300, "completion": 30, "total": 330}
    assert len(fake.bodies) == 3 and "tools" in fake.bodies[1]
    asked = fake.bodies[2]
    assert "tools" not in asked and asked["max_tokens"] == loop.CLOSING_TOKENS
    assert asked["model"] == fake.bodies[1]["model"]
    assert asked["messages"][-1] == {"role": "user", "content": CLOSING}
    assert fake.headers[2]["X-LLM-Gate-Cloud"] == "never"


def test_the_question_has_the_forms_that_are_read() -> None:
    assert len(wrong_tests(CLOSING)) == 1 and len(not_open(CLOSING)) == 1


NO_LAST_WORD = [
    tools(("write", {"path": "new.txt", "content": "x"}), text=SAID),
    text(f"{SAID}\n<tool_call>\n<function=read>\n</function>\n</tool_call>"),
    text(""),
    Reply(status=400, message="no"),
    text(SAID, cut=True),
]


@pytest.mark.parametrize("answer", NO_LAST_WORD)
def test_an_answer_that_is_no_last_word_is_dropped(tmp_path: Path, answer: Reply) -> None:
    with FakeModel([tools(("glob", {"pattern": "*"})), answer]) as fake:
        agent = make_agent(fake, tmp_path, max_steps=1)
        agent.closing = CLOSING
        r = agent.run("go")
        assert len(fake.bodies) == 2  # it was asked, once
    assert (r.stop_reason, r.final, r.steps) == ("max_steps", "", 1)
    assert agent.messages[-1]["role"] == "tool" and not (tmp_path / "new.txt").exists()


def test_no_usable_last_word_changes_nothing(tmp_path: Path) -> None:
    script = [LOOK, LOOK, NO_LAST_WORD[0], text("Next.")]
    with FakeModel(by_model(gate_code_fast=script)) as fake:
        c = one_round(fake, tmp_path)
        c.cfg.max_rounds = 2
        res = c.run("fix add").data
    first = hops(res, "worker")[0]
    assert first["verdict"] == "max_steps" and first["detail"] == ""
    assert res["wrong_tests"] == [] and res["final"] == "Next." and not res["diff"]
    # The next round goes on in the same session, which does not know of the question.
    assert len(fake.bodies) == 4
    assert CLOSING not in [m["content"] for m in fake.bodies[3]["messages"]]


def test_the_next_round_knows_the_last_word(tmp_path: Path) -> None:
    with FakeModel(by_model(gate_code_fast=[LOOK, LOOK, text(SAID), text("Next.")])) as fake:
        c = one_round(fake, tmp_path)
        c.cfg.max_rounds = 2
        res = c.run("fix add").data
    assert [m["content"] for m in fake.bodies[3]["messages"][-3:-1]] == [CLOSING, SAID]
    assert res["wrong_tests"] == [CLAIM]  # of any round


@pytest.mark.parametrize("why", ["done", "time_limit"])
def test_a_round_that_ends_otherwise_is_not_asked(tmp_path: Path, why: str) -> None:
    script = [LOOK, text("Done.")] if why == "done" else [LOOK, LOOK]
    with FakeModel(by_model(gate_code_fast=script)) as fake:
        c = one_round(fake, tmp_path, **({"worker_max_time_s": 0.001} if why != "done" else {}))
        res = c.run("fix add").data
    assert res["worker_end"] == why
    assert not any(CLOSING in str(m["content"]) for b in fake.bodies for m in b["messages"])


@pytest.mark.parametrize("left", ["its own", "the run's", "the job's"])
def test_the_last_word_has_little_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, left: str
) -> None:
    def slow(_body: dict[str, Any], n: int) -> Reply:
        if n:
            time.sleep(1.5)
        return text(SAID) if n else tools(("glob", {"pattern": "*.py"}))

    with FakeModel(slow) as fake:
        agent = make_agent(fake, tmp_path, max_steps=1)
        agent.closing = CLOSING
        if left == "its own":
            monkeypatch.setattr(loop, "CLOSING_S", 0.2)
        elif left == "the run's":
            agent.settings.limits.max_wall_s = 0.5
        else:
            agent.client.wait_until = time.monotonic() + 0.5
        began = time.monotonic()
        r = agent.run("go")
        took = time.monotonic() - began
    assert (r.stop_reason, r.final, r.steps) == ("max_steps", "", 1)
    assert took < 1.4 and agent.messages[-1]["role"] == "tool"


def test_a_long_conversation_is_shortened_for_the_question_only(tmp_path: Path) -> None:
    (tmp_path / "big.txt").write_text("a line of text\n" * 600)
    looks = [tools(("read", {"path": "big.txt"}))] * 4
    with FakeModel([*looks, text(SAID)]) as fake:
        agent = make_agent(fake, tmp_path, max_steps=4, context_tokens=12000, keep_tool_results=1)
        agent.closing = CLOSING
        r = agent.run("go")
    assert r.final == SAID and "[compacted" in str(fake.bodies[-1]["messages"])
    assert [m["content"] for m in agent.messages[-2:]] == [CLOSING, SAID]
    assert len(str(agent.messages)) > len(str(fake.bodies[-1]["messages"]))

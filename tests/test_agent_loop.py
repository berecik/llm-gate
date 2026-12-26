# SPDX-License-Identifier: AGPL-3.0-or-later
"""The agent loop against a fake OpenAI-compatible model server: tool calls
(parallel, malformed, unknown, written as text), the model fallback, a
stream cut mid-way, upstream errors, the step / time / context limits,
compaction, permissions in headless and interactive mode, Ctrl-C."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, Reply, text, tools

from llm_gate.agent.client import ChatClient, read_stream
from llm_gate.agent.loop import Agent, Events, text_tool_calls
from llm_gate.agent.permissions import Decision, Policy, RuleSet
from llm_gate.agent.session import Session
from llm_gate.agent.settings import Settings, agent_config
from llm_gate.agent.stubs import new_stub
from llm_gate.agent.tools import ToolContext, ToolResult


def make_settings(url: str, **limits: Any) -> Settings:
    cfg = agent_config()
    cfg["gate_urls"] = [url]
    cfg["limits"].update(limits)
    s = Settings.from_config(cfg)
    s.url = url
    s.token = "t0ken"
    return s


def make_agent(
    fake: FakeModel,
    root: Path,
    *,
    interactive: bool = False,
    events: Events | None = None,
    session: Session | None = None,
    clock: Any = None,
    **limits: Any,
) -> Agent:
    s = make_settings(fake.url, **limits)
    client = ChatClient(fake.url, s.token, first_byte_s=10, idle_s=5)
    policy = Policy(root, base=RuleSet.of(s.permissions))
    ctx = ToolContext(root, policy, s, client)
    kw: dict[str, Any] = {}
    if clock is not None:
        kw["clock"] = clock
    return Agent(
        s,
        client,
        ctx,
        system="You are a test agent.",
        session=session,
        events=events,
        interactive=interactive,
        **kw,
    )


@pytest.fixture
def root(tmp_path: Path) -> Path:
    r = tmp_path / "proj"
    r.mkdir()
    (r / "calc.py").write_text("def add(a, b):\n    return a + b\n")
    return r


class Recorder(Events):
    def __init__(self, answers: list[str] | None = None) -> None:
        self.texts: list[str] = []
        self.notices: list[str] = []
        self.asked: list[Decision] = []
        self.answers = answers or []
        self.ended: list[tuple[str, ToolResult]] = []

    def text(self, piece: str) -> None:
        self.texts.append(piece)

    def notice(self, message: str) -> None:
        self.notices.append(message)

    def ask(self, decision: Decision, tool: str, args: dict[str, Any]) -> str:
        self.asked.append(decision)
        return self.answers.pop(0) if self.answers else "no"

    def tool_end(
        self, name: str, args: dict[str, Any], result: ToolResult, decision: Decision
    ) -> None:
        self.ended.append((name, result))


def tool_msgs(agent: Agent) -> list[str]:
    return [str(m["content"]) for m in agent.messages if m["role"] == "tool"]


# -- the basic loop ------------------------------------------------------------------------


def test_plain_answer_is_done_and_streamed(root: Path) -> None:
    ev = Recorder()
    with FakeModel([text("All good here.")]) as fake:
        agent = make_agent(fake, root, events=ev)
        r = agent.run("hello")
    assert r.stop_reason == "done" and r.final == "All good here." and r.steps == 1
    assert len(ev.texts) == 2  # streamed in pieces
    body = fake.bodies[0]
    assert body["model"] == "gate-code-fast" and body["stream"] is True
    assert body["stream_options"] == {"include_usage": True}
    assert {t["function"]["name"] for t in body["tools"]} >= {"read", "edit", "bash", "todo"}
    assert fake.headers[0]["Authorization"] == "Bearer t0ken"
    assert agent.totals.prompt_tokens == 100 and not agent.totals.estimated


def test_tool_call_then_answer(root: Path) -> None:
    script = [tools(("read", {"path": "calc.py"})), text("It adds.")]
    with FakeModel(script) as fake:
        agent = make_agent(fake, root)
        r = agent.run("what does calc do")
    assert r.stop_reason == "done" and r.steps == 2
    assert "return a + b" in tool_msgs(agent)[0]
    # the second request carries the assistant tool call and its result
    msgs = fake.bodies[1]["messages"]
    assert msgs[-2]["tool_calls"][0]["function"]["name"] == "read"
    assert msgs[-1]["role"] == "tool" and msgs[-1]["tool_call_id"] == "call_0"


def test_parallel_tool_calls_run_in_order(root: Path) -> None:
    script = [
        tools(
            ("write", {"path": "a.txt", "content": "A\n"}),
            ("read", {"path": "a.txt"}),
            ("glob", {"pattern": "*.txt"}),
        ),
        text("done"),
    ]
    with FakeModel(script) as fake:
        agent = make_agent(fake, root)
        agent.run("go")
    out = tool_msgs(agent)
    assert out[0].startswith("Wrote a.txt") and "A" in out[1] and out[2] == "a.txt"
    ids = [m["tool_call_id"] for m in agent.messages if m["role"] == "tool"]
    assert ids == ["call_0", "call_1", "call_2"]


def test_tool_call_deltas_without_index(root: Path) -> None:
    script = [tools(("read", {"path": "calc.py"}), no_index=True), text("ok")]
    with FakeModel(script) as fake:
        agent = make_agent(fake, root)
        agent.run("go")
    assert "return a + b" in tool_msgs(agent)[0]


def test_malformed_arguments_get_a_recoverable_error(root: Path) -> None:
    script = [
        tools(("read", '{"path": "calc.py"')),
        tools(("read", {"path": "calc.py"})),
        text("ok"),
    ]
    with FakeModel(script) as fake:
        agent = make_agent(fake, root)
        r = agent.run("go")
    first, second = tool_msgs(agent)
    assert first.startswith("Error: the arguments of read are not a JSON object")
    assert '{"path": "…"}' in first
    assert "return a + b" in second and r.stop_reason == "done"
    assert agent.totals.tool_errors["read"] == 1 and agent.totals.tool_calls["read"] == 2


def test_unknown_tool_and_missing_argument(root: Path) -> None:
    script = [tools(("frobnicate", {}), ("edit", {"path": "calc.py"})), text("ok")]
    with FakeModel(script) as fake:
        agent = make_agent(fake, root)
        agent.run("go")
    a, b = tool_msgs(agent)
    assert "no tool named 'frobnicate'" in a and "read" in a
    assert "edit needs old_string, new_string" in b


def test_aliases_of_tools_and_arguments(root: Path) -> None:
    script = [tools(("read_file", {"file_path": "calc.py"})), text("ok")]
    with FakeModel(script) as fake:
        agent = make_agent(fake, root)
        agent.run("go")
    assert "return a + b" in tool_msgs(agent)[0]


def test_arguments_encoded_twice_are_accepted(root: Path) -> None:
    script = [tools(("read", json.dumps(json.dumps({"path": "calc.py"})))), text("ok")]
    with FakeModel(script) as fake:
        agent = make_agent(fake, root)
        agent.run("go")
    assert "return a + b" in tool_msgs(agent)[0]


def test_tool_calls_written_as_text(root: Path) -> None:
    call = '<tool_call>{"name": "read", "arguments": {"path": "calc.py"}}</tool_call>'
    with FakeModel([text("Reading. " + call), text("ok")]) as fake:
        agent = make_agent(fake, root)
        r = agent.run("go")
    assert "return a + b" in tool_msgs(agent)[0] and r.final == "ok"
    calls, rest = text_tool_calls("x " + call)
    assert calls[0].name == "read" and rest == "x"


def test_non_streamed_json_answer_is_read(root: Path) -> None:
    script = [Reply(calls=[("read", {"path": "calc.py"})], json_body=True), text("ok")]
    with FakeModel(script) as fake:
        agent = make_agent(fake, root)
        r = agent.run("go")
    assert r.stop_reason == "done" and "return a + b" in tool_msgs(agent)[0]


# -- upstream trouble ----------------------------------------------------------------------


def test_stream_cut_midway_is_asked_again(root: Path) -> None:
    ev = Recorder()
    script = [Reply(text="partial", cut=True), text("whole answer")]
    with FakeModel(script) as fake:
        agent = make_agent(fake, root, events=ev)
        r = agent.run("go")
    assert r.stop_reason == "done" and r.final == "whole answer"
    assert len(fake.bodies) == 2 and any("broke off" in n for n in ev.notices)
    # the broken attempt left nothing in the conversation
    assert [m["role"] for m in agent.messages] == ["system", "user", "assistant"]


def test_stream_cut_twice_stops_with_upstream_error(root: Path) -> None:
    script = [Reply(text="a", cut=True), Reply(error_event=True, text="b")]
    with FakeModel(script) as fake:
        agent = make_agent(fake, root)
        r = agent.run("go")
    assert r.stop_reason == "upstream_error" and "upstream broke off" in r.error


def test_unknown_model_falls_back(root: Path) -> None:
    ev = Recorder()
    with FakeModel([Reply(text="from the deep model", model="gate-code")]) as fake:
        agent = make_agent(fake, root, events=ev)
        r = agent.run("go")
        assert r.final == "from the deep model" and agent.model == "gate-code"
        assert [b["model"] for b in fake.bodies] == ["gate-code-fast", "gate-code"]


def test_no_upstream_503_falls_back_then_fails(root: Path) -> None:
    with FakeModel([Reply(status=503), Reply(status=503)]) as fake:
        agent = make_agent(fake, root)
        r = agent.run("go")
    assert r.stop_reason == "upstream_error" and "503" in r.error


def test_auth_error_does_not_fall_back(root: Path) -> None:
    with FakeModel([Reply(status=401)]) as fake:
        agent = make_agent(fake, root)
        r = agent.run("go")
        assert r.stop_reason == "upstream_error" and "401" in r.error and len(fake.bodies) == 1


def test_gate_not_reachable(root: Path) -> None:
    with FakeModel([]) as fake:
        url = fake.url
    s = make_settings(url)
    client = ChatClient(url, "t", connect_s=1)
    agent = Agent(s, client, ToolContext(root, Policy(root), s, client), system="x")
    r = agent.run("go")
    assert r.stop_reason == "upstream_error" and "did not answer" in r.error


def test_context_error_from_server_compacts_and_retries(root: Path) -> None:
    (root / "big.txt").write_text("x" * 5000)
    script = [
        tools(("read", {"path": "big.txt"})),
        tools(("read", {"path": "big.txt"})),
        tools(("read", {"path": "big.txt"})),
        Reply(status=400, message="the request exceeds the available context size"),
        text("ok"),
    ]
    with FakeModel(script) as fake:
        agent = make_agent(fake, root)
        r = agent.run("go")
    assert r.stop_reason == "done" and len(fake.bodies) == 5
    assert tool_msgs(agent)[0].startswith("[compacted")


def test_plain_400_is_not_retried(root: Path) -> None:
    with FakeModel([Reply(status=400, message="bad field")]) as fake:
        agent = make_agent(fake, root)
        r = agent.run("go")
        assert r.stop_reason == "upstream_error" and "bad field" in r.error
        assert len(fake.bodies) == 1


def test_read_stream_variants() -> None:
    lines = [
        b": keep-alive\n",
        b"data: not json\n",
        b'data: {"choices":[{"delta":{"reasoning_content":"hmm"}}]}\n',
        b'data: {"choices":[{"delta":{"content":"Hi"},"finish_reason":"stop"}]}\n',
    ]
    got: list[str] = []
    c = read_stream(iter(lines), on_reasoning=got.append)  # closed without [DONE]
    assert c.content == "Hi" and c.reasoning == "hmm" and got == ["hmm"]


# -- limits --------------------------------------------------------------------------------


def _looping(body: dict[str, Any], n: int) -> Reply:
    return tools(("glob", {"pattern": "*.py"}))


def test_step_limit(root: Path) -> None:
    with FakeModel(_looping) as fake:
        agent = make_agent(fake, root, max_steps=3)
        r = agent.run("go")
    assert r.stop_reason == "max_steps" and r.steps == 3 and len(fake.bodies) == 3


def test_time_limit(root: Path) -> None:
    t = iter([0.0, 0.0, 10.0, 99999.0, 99999.0, 99999.0])

    def clock() -> float:
        return next(t)

    with FakeModel(_looping) as fake:
        agent = make_agent(fake, root, clock=clock, max_wall_s=60)
        r = agent.run("go")
    assert r.stop_reason == "time_limit" and r.steps == 2


def test_compaction_keeps_recent_results(root: Path) -> None:
    (root / "big.txt").write_text("line\n" * 3000)
    n = {"i": 0}

    def respond(body: dict[str, Any], k: int) -> Reply:
        n["i"] += 1
        if n["i"] <= 5:
            return tools(("read", {"path": "big.txt"}))
        return text("done")

    ev = Recorder()
    with FakeModel(respond) as fake:
        agent = make_agent(
            fake, root, events=ev, context_tokens=20000, compact_at=0.5, keep_tool_results=2
        )
        r = agent.run("go")
    assert r.stop_reason == "done"
    contents = tool_msgs(agent)
    assert sum(c.startswith("[compacted") for c in contents) >= 2
    assert not contents[-1].startswith("[compacted") and not contents[-2].startswith("[compacted")
    assert any("compacted" in x for x in ev.notices)


def _long_session(root: Path, **limits: Any) -> tuple[int, list[int]]:
    """80 steps that write files and read them in turn, with the shipped limits:
    how often it compacted, and the steps at which a recent result or call was
    not whole."""
    steps, keep = 80, 6
    lost: list[int] = []

    def respond(body: dict[str, Any], k: int) -> Reply:
        got = [m["content"] for m in body["messages"] if m["role"] == "tool"]
        calls = [c for m in body["messages"] for c in m.get("tool_calls", [])]
        args = [json.loads(c["function"]["arguments"]) for c in calls]
        recent = [*got[-keep:], *(str(a) for a in args[-keep:])]
        lost.extend(k for x in recent if "[compacted" in x)
        if k >= steps:
            return text("done")
        if k % 2:
            return tools(("read", {"path": f"f{k - 1}.txt"}))
        return tools(("write", {"path": f"f{k}.txt", "content": f"line {k}\n" * 300}))

    ev = Recorder()
    with FakeModel(respond) as fake:
        agent = make_agent(fake, root, events=ev, max_steps=steps + 1, **limits)
        assert agent.run("go").stop_reason == "done"
    return sum("compacted" in x for x in ev.notices), lost


def test_a_long_session_is_compacted_rarely(root: Path) -> None:
    """What was written fills the context as well as what was read, and without a
    lower mark nearly every step had to compact again."""
    rarely, lost = _long_session(root)
    often, _ = _long_session(root, compact_to=0.75)
    assert (root / "f0.txt").read_text() == "line 0\n" * 300  # the call ran whole
    assert lost == [] and 1 <= rarely <= 10 and often >= 4 * rarely, (rarely, often)


def test_a_compacted_write_names_the_file_and_is_no_content(root: Path) -> None:
    """The bug: a model wrote the placeholder of its earlier call over the file."""
    body = "SECOND = 2\n" * 100
    sent: list[str] = []

    def respond(request: dict[str, Any], k: int) -> Reply:
        if k == 0:
            return tools(("write", {"file_path": "t.py", "content": body}))
        if k == 1:
            return tools(("bash", {"command": "echo " + "x" * 500}))
        if k < 5:
            return tools(("glob", {"pattern": "*.py"}))
        if k == 5:
            assert agent.compact(force=True)[0]
            calls = [c for m in agent.messages for c in m.get("tool_calls", [])]
            args = [json.loads(c["function"]["arguments"]) for c in calls]
            sent.extend((args[0]["content"], args[1]["command"]))
            return tools(
                ("write", {"path": "t.py", "content": sent[0]}), ("bash", {"command": sent[1]})
            )
        return text("done")

    with FakeModel(respond) as fake:
        agent = make_agent(fake, root)
        assert agent.run("go").stop_reason == "done"
    assert "read t.py" in sent[0] and "SECOND" not in sent[0]
    assert "began: echo xxx" in sent[1]  # which command it was
    write, bash = tool_msgs(agent)[-2:]
    assert write.startswith("Error: content holds a placeholder") and "Read the file" in write
    assert bash.startswith("Error: command holds a placeholder")  # not "not permitted"
    assert (root / "t.py").read_text() == body and not agent.refused


def test_an_old_long_reply_is_cut_with_a_known_placeholder(root: Path) -> None:
    with FakeModel([text("y" * 5000), text("ok")]) as fake:
        agent = make_agent(fake, root)
        agent.run("one")
        agent.run("two")
        before = agent._size()
        n, saved = agent.compact(force=True)
        assert n == 1 and before - agent._size() in (saved, saved - 1)  # "\n" is two in JSON
        reply = next(str(m["content"]) for m in agent.messages if m["role"] == "assistant")
        assert reply.startswith("y" * 1500 + "\n") and new_stub(reply)
        assert agent.compact(force=True) == (0, 0)


def test_context_full_stops(root: Path) -> None:
    with FakeModel([text("never")]) as fake:
        agent = make_agent(fake, root, context_tokens=50)
        r = agent.run("x" * 2000)
    assert r.stop_reason == "context_full" and not fake.bodies


def test_empty_reply_is_nudged_once(root: Path) -> None:
    with FakeModel([text(""), text("")]) as fake:
        agent = make_agent(fake, root)
        r = agent.run("go")
    assert r.stop_reason == "empty_reply"
    assert "Your last reply was empty" in fake.bodies[1]["messages"][-1]["content"]


def test_estimated_usage_when_server_sends_none(root: Path) -> None:
    raw = [
        json.dumps({"choices": [{"delta": {"content": "hey"}, "finish_reason": "stop"}]}),
        "[DONE]",
    ]
    with FakeModel([Reply(raw=raw)]) as fake:
        agent = make_agent(fake, root)
        agent.run("go")
    assert agent.totals.estimated and agent.totals.prompt_tokens > 0


# -- permissions in the loop ---------------------------------------------------------------


def test_headless_refuses_what_would_ask(root: Path) -> None:
    script = [tools(("bash", {"command": "curl -s https://example.invalid"})), text("could not")]
    with FakeModel(script) as fake:
        agent = make_agent(fake, root)
        r = agent.run("go")
    assert r.stop_reason == "done"
    assert tool_msgs(agent)[0].startswith("Error: not permitted")
    assert agent.refused[0]["tool"] == "bash" and "headless" in agent.refused[0]["reason"]


def test_a_refused_here_document_says_what_to_do(root: Path) -> None:
    line = "python -m pytest - <<'E'\nx = 1\nE"
    with FakeModel([tools(("bash", {"command": line})), text("ok")]) as fake:
        agent = make_agent(fake, root)
        agent.run("go")
    said = tool_msgs(agent)[0]
    assert said.startswith("Error: not permitted") and said.count("write tool") == 1
    assert "then run the command on the file" in said and len(agent.refused) == 1


def test_denied_command_is_refused_even_interactive(root: Path) -> None:
    ev = Recorder(["yes"])
    script = [tools(("bash", {"command": "git push origin main"})), text("ok")]
    with FakeModel(script) as fake:
        agent = make_agent(fake, root, interactive=True, events=ev)
        agent.run("go")
    assert not ev.asked and "git push" in agent.refused[0]["reason"]


def test_interactive_yes_always_no(root: Path) -> None:
    ev = Recorder(["yes", "always", "no"])
    cmd = "echo hi | xargs echo"
    script = [
        tools(("bash", {"command": cmd})),
        tools(("bash", {"command": "curl --version"})),
        tools(("bash", {"command": "curl --version"})),  # granted for the session now
        tools(("bash", {"command": "wget --version"})),
        text("ok"),
    ]
    with FakeModel(script) as fake:
        agent = make_agent(fake, root, interactive=True, events=ev)
        agent.run("go")
    out = tool_msgs(agent)
    assert "hi" in out[0]
    assert len(ev.asked) == 3  # the third call did not ask
    assert out[3].startswith("Error: not permitted — the owner said no")
    assert agent.refused[-1]["target"] == "wget --version"


def test_ctrl_c_leaves_a_valid_conversation(root: Path) -> None:
    class Interrupting(Recorder):
        def tool_start(self, name: str, args: dict[str, Any]) -> None:
            if args.get("path") == "b":
                raise KeyboardInterrupt

    script = [tools(("read", {"path": "calc.py"}), ("read", {"path": "b"})), text("x")]
    with FakeModel(script) as fake:
        agent = make_agent(fake, root, events=Interrupting())
        r = agent.run("go")
    assert r.stop_reason == "interrupted"
    tool_ids = [m["tool_call_id"] for m in agent.messages if m["role"] == "tool"]
    assert tool_ids == ["call_0", "call_1"]
    assert "interrupted" in str(agent.messages[-1]["content"])


def test_model_switch(root: Path) -> None:
    with FakeModel([text("ok")]) as fake:
        agent = make_agent(fake, root)
        agent.set_model("gate-code")
        agent.run("go")
    assert fake.bodies[0]["model"] == "gate-code"


@pytest.fixture(autouse=True)
def _no_proxy(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    for k in ("http_proxy", "HTTP_PROXY", "https_proxy", "HTTPS_PROXY"):
        monkeypatch.delenv(k, raising=False)
    yield

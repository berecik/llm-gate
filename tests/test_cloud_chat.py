# SPDX-License-Identifier: AGPL-3.0-or-later
"""Claude backend, cloud-aware routing, the gateway's chat path, mesh peer tokens."""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from types import SimpleNamespace
from typing import Any

import pytest

from llm_gate.gateway.server import (
    Gateway,
    GatewayError,
    make_handler,
    split_messages,
    token_ok,
)
from llm_gate.llm.anthropic_llm import (
    AnthropicError,
    AnthropicLlm,
)
from llm_gate.llm.localllm import LlmError
from llm_gate.llm.mesh_openai import MeshOpenAiLlm
from llm_gate.routing.model_router import ModelRouter, Task

# -- Claude backend --------------------------------------------------------------


class _Messages:
    def __init__(self, resp: Any = None, exc: Exception | None = None) -> None:
        self.resp, self.exc, self.calls = resp, exc, []

    def create(self, **kw: Any) -> Any:
        self.calls.append(kw)
        if self.exc:
            raise self.exc
        return self.resp


def _claude(resp: Any = None, exc: Exception | None = None) -> tuple[AnthropicLlm, _Messages]:
    msgs = _Messages(resp, exc)
    client = SimpleNamespace(beta=SimpleNamespace(messages=msgs))
    return AnthropicLlm(api_key="k", client=client), msgs


def _resp(*blocks: tuple[str, str], stop: str = "end_turn") -> Any:
    return SimpleNamespace(
        stop_reason=stop, content=[SimpleNamespace(type=t, text=x) for t, x in blocks]
    )


def test_claude_reads_only_text_blocks_and_sends_history_and_fallbacks():
    llm, msgs = _claude(
        _resp(("thinking", ""), ("text", "Bo światło "), ("text", "się rozprasza."))
    )
    out = llm.chat("Dlaczego niebo jest niebieskie?", system="persona", history=[("cześć", "hej")])
    assert out == "Bo światło się rozprasza."
    kw = msgs.calls[0]
    assert kw["model"] == "claude-opus-5-5" and kw["system"] == "persona"
    assert kw["messages"][0] == {"role": "user", "content": "cześć"}
    assert kw["messages"][-1]["content"] == "Dlaczego niebo jest niebieskie?"
    assert kw["fallbacks"] == "default"
    assert kw["betas"] == ["server-side-fallback-2026-07-01"]
    assert kw["output_config"] == {"effort": "low"}


def test_claude_refusal_and_errors_become_llm_errors():
    llm, _ = _claude(_resp(stop="refusal"))
    with pytest.raises(LlmError):
        llm.chat("x")
    llm, _ = _claude(exc=RuntimeError("overloaded"))
    with pytest.raises(AnthropicError):
        llm.chat("x")
    llm, _ = _claude(_resp(("text", "  ")))
    with pytest.raises(AnthropicError):
        llm.chat("x")


def test_claude_without_key_is_unavailable(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    llm = AnthropicLlm()
    assert not llm.available
    with pytest.raises(AnthropicError):
        llm.chat("x")


# -- router -----------------------------------------------------------------------


class _Fake:
    def __init__(self, answer: str | None, available: bool = True) -> None:
        self.answer, self.available, self.calls = answer, available, []

    def chat(self, user: str, *, system: str | None = None, history: Any = None) -> str:
        self.calls.append((user, system, history))
        if self.answer is None:
            raise LlmError("down")
        return self.answer

    def chat_stream(self, user: str, **kw: Any):
        yield self.chat(user, **kw)


def _router(backends: dict[str, Any], **routing: Any) -> ModelRouter:
    cfg = {
        "routing": {
            "tasks": {"command": ["local-s"], "open_qa": ["claude", "gpt-5.5", "local-s"]},
            "backends": {"hub-chat": {"cloud": True}},
            **routing,
        }
    }
    return ModelRouter(cfg, backends=backends)


def test_router_knows_cloud_backends_and_chat_task():
    r = _router({}, chat_task="open_qa")
    assert r.chat_task == "open_qa"
    assert r.is_cloud("claude") and r.is_cloud("gpt-5.5") and r.is_cloud("hub-chat")
    assert not r.is_cloud("local-s")


def test_router_builds_claude_from_the_key(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    r = ModelRouter({"routing": {"tasks": {"open_qa": ["claude"]}}})
    first = r.first(Task.OPEN_QA)
    assert first is not None and first[0] == "claude"
    assert isinstance(first[1], AnthropicLlm)
    monkeypatch.delenv("ANTHROPIC_API_KEY")
    assert ModelRouter({"routing": {"tasks": {"open_qa": ["claude"]}}}).first(Task.OPEN_QA) is None


# -- gateway ----------------------------------------------------------------------


def test_split_messages_pairs_history_and_keeps_the_last_user_turn():
    system, hist, user = split_messages(
        [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "a"},
            {"role": "assistant", "content": "b"},
            {"role": "user", "content": "c"},
        ]
    )
    assert (system, hist, user) == ("S", [("a", "b")], "c")
    with pytest.raises(GatewayError):
        split_messages([{"role": "assistant", "content": "x"}])
    with pytest.raises(GatewayError):
        split_messages([])


def test_gateway_maps_models_to_task_chains():
    local, claude = _Fake("lokalnie"), _Fake("z chmury")
    gw = Gateway(_router({"local-s": local, "claude": claude}))
    engine, resp = gw.complete(
        {"model": "gate-command", "messages": [{"role": "user", "content": "hej"}]}
    )
    assert engine == "local-s" and claude.calls == []
    engine, resp = gw.complete(
        {"model": "gate-chat", "messages": [{"role": "user", "content": "hej"}]}
    )
    assert engine == "claude"
    assert resp["choices"][0]["message"]["content"] == "z chmury"
    with pytest.raises(GatewayError) as e:
        gw.complete({"model": "gpt-4", "messages": [{"role": "user", "content": "x"}]})
    assert e.value.status == 404


def test_token_check_fails_closed():
    assert token_ok("Bearer s3cret", "s3cret")
    assert not token_ok("Bearer nope", "s3cret")
    assert not token_ok(None, "s3cret")
    assert not token_ok("Bearer ", "")


def test_gateway_over_http_requires_the_token_and_serves_a_mesh_client():
    gw = Gateway(_router({"local-s": _Fake("lokalnie"), "claude": _Fake("z chmury")}))
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(gw, "s3cret"))
    threading.Thread(target=srv.serve_forever, args=(0.01,), daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(f"{url}/v1/models", timeout=5)
        assert e.value.code == 401
        assert not MeshOpenAiLlm(url, model="gate-chat").available  # no token
        client = MeshOpenAiLlm(url, model="gate-chat", token="s3cret")
        assert client.available
        assert client.chat("hej", system="S", history=[("a", "b")]) == "z chmury"
        req = urllib.request.Request(
            f"{url}/v1/chat/completions",
            data=json.dumps({"model": "gate-chat", "messages": []}).encode(),
            headers={"Authorization": "Bearer s3cret", "Content-Type": "application/json"},
        )
        with pytest.raises(urllib.error.HTTPError) as e:
            urllib.request.urlopen(req, timeout=5)
        assert e.value.code == 400
    finally:
        srv.shutdown()

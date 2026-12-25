# SPDX-License-Identifier: AGPL-3.0-or-later
"""Attempts to misuse the gate, kept as tests: private passages reaching a
cloud model or an untrusted caller, web pages driving the tokenless port,
secrets surviving redaction, and money spent outside the ledger."""

from __future__ import annotations

import http.client
import json
import logging
import threading
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Self

import pytest

from llm_gate.gateway.server import Gateway, GatewayServer, make_handler, make_ollama_handler
from llm_gate.knowledge.chunker import Chunk
from llm_gate.knowledge.knowledge import Knowledge
from llm_gate.knowledge.secrets import redact
from llm_gate.knowledge.store import Store
from llm_gate.llm.anthropic_llm import AnthropicError, AnthropicLlm
from llm_gate.llm.localllm import LlmError
from llm_gate.llm.mesh_openai import MeshOpenAiError, MeshOpenAiLlm
from llm_gate.llm.openai import OpenAiClient, OpenAiError
from llm_gate.mesh import Mesh
from llm_gate.routing.cloud_budget import DAY, IDE, CloudBudget
from llm_gate.routing.model_router import ModelRouter, Task

PRIVATE_FACT = "Kod do furtki ogrodowej brzmi 4711 i zna go tylko sąsiad."
SHARED_FACT = "The garden gate service listens on port 9000 and logs to syslog."
TOKEN = "t" * 40
SHAREABLE = "s" * 40
PREVIOUS = "p" * 40


class _Backend:
    """A backend that records everything it is sent."""

    def __init__(self, answer: str | None) -> None:
        self.answer, self.available = answer, True
        self.seen: list[str] = []

    def chat(self, user: str, *, system: str | None = None, history: Any = None) -> str:
        self.seen.append(json.dumps([system, list(history or []), user], ensure_ascii=False))
        if self.answer is None:
            raise LlmError("down")
        return self.answer


class _NoEmbedder:
    def embed_query(self, _text: str) -> Any:
        raise RuntimeError("no worker")


def _knowledge(root: Path, *, notes: dict[str, Any] | None = None) -> Knowledge:
    """A real store: one private and one shareable passage, both indexed."""
    cfg = {
        "enabled": True,
        "sources": {
            "code": {"paths": [str(root / "code")], "private": False},
            "notes": {"paths": [str(root / "notes")], "private": True, **(notes or {})},
        },
    }
    k = Knowledge(cfg, store=Store(root / "rag"), embedder=_NoEmbedder(), root=root / "rag")
    if not k.store.sources():
        for src, text, private in (("code", SHARED_FACT, False), ("notes", PRIVATE_FACT, True)):
            p = str(root / src / "a.md")
            k.store.replace_file(src, p, 1.0, 1, [Chunk(src, p, 1, 2, "a", text, private)])
    return k


def _gateway(k: Any, cloud: _Backend, local: _Backend, **kw: Any) -> Gateway:
    chain = ["claude", "local-s"]
    router = ModelRouter(
        {"routing": {"tasks": {"code": chain, "open_qa": chain}}},
        backends={"claude": cloud, "local-s": local},
    )
    return Gateway(router, k, **kw)


def _ask(*turns: str, model: str = "gate-chat") -> dict[str, Any]:
    roles = ("user", "assistant")
    return {
        "model": model,
        "messages": [{"role": roles[i % 2], "content": t} for i, t in enumerate(turns)],
    }


@pytest.fixture
def serve() -> Iterator[Any]:
    servers: list[GatewayServer] = []

    def start(handler: Any, **kw: Any) -> int:
        srv = GatewayServer(("127.0.0.1", 0), handler, **kw)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return int(srv.server_address[1])

    yield start
    for srv in servers:
        srv.shutdown()
        srv.server_close()


def _call(
    port: int,
    path: str,
    body: Any = None,
    headers: dict[str, str] | None = None,
    source: str = "127.0.0.1",
) -> tuple[int, str]:
    """One request from ``source`` (any 127.x address is a different caller)."""
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10, source_address=(source, 0))
    data = body if isinstance(body, bytes) else json.dumps(body).encode() if body else None
    c.request("POST" if data else "GET", path, body=data, headers=headers or {})
    r = c.getresponse()
    out = r.status, r.read().decode()
    c.close()
    return out


# -- private passages -------------------------------------------------------------------


def test_a_private_answer_does_not_reach_the_cloud_in_the_next_turns_history(tmp_path):
    cloud, local = _Backend("Chmura."), _Backend(f"Z notatek: {PRIVATE_FACT}")
    gw = _gateway(_knowledge(tmp_path), cloud, local)
    _e, first = gw.complete(_ask("jaki jest kod do furtki ogrodowej"))
    said = first["choices"][0]["message"]["content"]
    assert first["x_engine"] == "local-s" and "4711" in said and cloud.seen == []
    # A shareable follow-up, with the client's own (re-wrapped) copy of the answer.
    follow = _ask("jaki jest kod do furtki ogrodowej", said.replace(" ", "\n", 1), "dziękuję")
    engine, _r = gw.complete(follow)
    assert engine == "local-s" and cloud.seen == []
    # An unrelated conversation still goes to the cloud first.
    assert gw.complete(_ask("hej", "Cześć.", "dziękuję"))[0] == "claude"


def test_a_source_made_private_stops_being_shared_at_once(tmp_path):
    k = _knowledge(tmp_path)
    assert [h.source for h in k.search("garden gate service", include_private=False)] == ["code"]
    k = _knowledge(tmp_path, notes={})
    k.cfg["sources"]["code"]["private"] = True  # the owner changes their mind
    k = Knowledge(k.cfg, store=k.store, embedder=_NoEmbedder(), root=k.root)
    assert k.search("garden gate service", include_private=False) == []
    hits = k.search("garden gate service")
    assert hits and all(h.private for h in hits)


def test_indexing_moves_the_stored_flag_with_the_configuration(tmp_path):
    (tmp_path / "code").mkdir()
    (tmp_path / "code" / "a.md").write_text(SHARED_FACT + "\n")
    cfg: dict[str, Any] = {
        "enabled": True,
        "sources": {"code": {"paths": [str(tmp_path / "code")], "private": False}},
    }
    store = Store(tmp_path / "rag")
    for private in (False, True, False):
        cfg["sources"]["code"]["private"] = private
        k = Knowledge(cfg, store=store, embedder=_NoEmbedder(), root=tmp_path / "rag")
        k.index(k.sources[0], embed=False)
        flags = {bool(r[0]) for r in store.db.execute("SELECT private FROM chunks")}
        assert flags == {private}


def test_a_source_switched_off_stops_answering(tmp_path):
    k = _knowledge(tmp_path, notes={"enabled": False})
    assert k.search("kod do furtki ogrodowej") == []
    k.cfg["sources"].pop("notes")
    k = Knowledge(k.cfg, store=k.store, embedder=_NoEmbedder(), root=k.root)
    assert k.search("kod do furtki ogrodowej") == []


def test_a_mesh_model_marked_cloud_never_gets_private_passages(tmp_path):
    mesh = Mesh(
        {
            "nodes": {
                "far": {
                    "host": "192.0.2.9",
                    "resources": {
                        "llm": {
                            "rented": {"kind": "openai", "url": "http://192.0.2.9", "cloud": True}
                        }
                    },
                }
            }
        }
    )
    rented, local = _Backend("x"), _Backend("Lokalnie.")
    router = ModelRouter(
        {"routing": {"tasks": {"open_qa": ["rented", "local-s"]}}},
        backends={"rented": rented, "local-s": local},
        mesh=mesh,
    )
    assert router.is_cloud("rented") and not router.is_cloud("local-s")
    assert [n for n, _b in router.route(Task.OPEN_QA, local_only=True)] == ["local-s"]
    Gateway(router, _knowledge(tmp_path)).complete(_ask("jaki jest kod do furtki ogrodowej"))
    assert rented.seen == []


def test_mcp_never_returns_private_passages_whatever_the_arguments(tmp_path):
    gw = _gateway(_knowledge(tmp_path), _Backend("c"), _Backend("l"))
    for extra in (
        {},
        {"include_private": True},
        {"sources": ["notes"]},
        {"sources": ["notes"], "include_private": True, "top_k": 20},
        {"path": "*"},
    ):
        r = gw.mcp(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "tools/call",
                "params": {
                    "name": "search_knowledge",
                    "arguments": {"query": "kod do furtki ogrodowej", **extra},
                },
            }
        )
        assert r is not None and "4711" not in json.dumps(r)
    status = gw.mcp(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/call", "params": {"name": "knowledge_status"}}
    )
    assert status is not None and "code" in json.dumps(status) and "notes" not in json.dumps(status)


# -- the shareable token and rotation ------------------------------------------------------


def test_the_shareable_token_never_yields_private_passages(tmp_path, serve):
    cloud, local = _Backend(None), _Backend("Odpowiedź.")
    gw = _gateway(_knowledge(tmp_path), cloud, local)
    port = serve(make_handler(gw, TOKEN, shareable_token=SHAREABLE))
    q = "kod do furtki ogrodowej"
    rag = {"query": q, "include_private": True}
    full, limited = ({"Authorization": f"Bearer {t}"} for t in (TOKEN, SHAREABLE))
    assert "4711" in _call(port, "/v1/rag/search", rag, full)[1]
    code, text = _call(port, "/v1/rag/search", rag, limited)
    assert code == 200 and "4711" not in text
    assert _call(port, "/v1/chat/completions", _ask(q), limited)[0] == 200
    assert "4711" not in "".join(local.seen + cloud.seen)
    assert _call(port, "/v1/chat/completions", _ask(q), full)[0] == 200
    assert "4711" in local.seen[-1]


def test_the_previous_token_works_during_a_rotation_and_is_reported(tmp_path, serve, caplog):
    gw = _gateway(None, _Backend("c"), _Backend("l"))
    port = serve(make_handler(gw, TOKEN, previous_token=PREVIOUS))
    with caplog.at_level(logging.INFO, logger="llm_gate.gateway"):
        for t, want in ((TOKEN, 200), (PREVIOUS, 200), ("x" * 40, 401), ("", 401)):
            assert _call(port, "/v1/models", headers={"Authorization": f"Bearer {t}"})[0] == want
    assert "previous token" in caplog.text and "401" in caplog.text
    assert not any(t in caplog.text for t in (TOKEN, PREVIOUS, "x" * 40))
    # Without one configured, an empty previous token matches nothing.
    port = serve(make_handler(gw, TOKEN))
    assert _call(port, "/v1/models", headers={"Authorization": "Bearer "})[0] == 401


# -- the tokenless port ---------------------------------------------------------------------


def _door(tmp_path: Path, serve: Any, **kw: Any) -> tuple[int, _Backend]:
    local = _Backend("Odpowiedź.")
    gw = _gateway(_knowledge(tmp_path), _Backend(None), local)
    handler = make_ollama_handler(gw, private_from=["127.0.0.1"], **kw)
    return serve(handler, allow_from=["127.0.0.1", "127.0.0.2"]), local


def test_the_tokenless_port_by_caller_address(tmp_path, serve):
    port, local = _door(tmp_path, serve)
    body = {**_ask("kod do furtki ogrodowej"), "stream": False}
    assert _call(port, "/api/chat", body)[0] == 200 and "4711" in local.seen[-1]
    # Allowed, not trusted: an answer, never a private passage; no header or field helps.
    forged = {"X-Forwarded-For": "127.0.0.1", "X-Real-IP": "127.0.0.1", "Forwarded": "for=[::1]"}
    sent = {**body, "include_private": True, "sources": ["notes"]}
    code, text = _call(port, "/api/chat", sent, forged, source="127.0.0.2")
    assert code == 200 and "4711" not in local.seen[-1] + text
    with pytest.raises((http.client.HTTPException, OSError)):  # outside allow_from: dropped
        _call(port, "/api/tags", source="127.0.0.3")


@pytest.mark.parametrize(
    "headers",
    [
        {"Host": "rebound.example.net:11500"},  # DNS rebinding: the page's own name
        {"Origin": "https://evil.example.net"},  # a cross-site "simple" POST
        {"Origin": "null"},
        {"Origin": "http://192.0.2.7"},
    ],
)
def test_a_web_page_cannot_use_the_tokenless_port(tmp_path, serve, headers):
    port, local = _door(tmp_path, serve)
    body = {**_ask("kod do furtki ogrodowej"), "stream": False}
    assert _call(port, "/api/chat", body, headers)[0] == 403
    assert _call(port, "/api/tags", headers=headers)[0] == 403
    assert local.seen == []


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Host": "192.168.1.5:11500"},
        {"Host": "[::1]:11500"},
        {"Host": "gpu-box:11500"},
        {"Host": "gpu-box.local"},
        {"Host": "llm.example.org"},
        {"Origin": "http://localhost:3000"},
        {"Origin": "vscode-file://vscode-app"},
        {"Origin": "https://llm.example.org"},
    ],
)
def test_normal_clients_keep_using_the_tokenless_port(tmp_path, serve, headers):
    port, _local = _door(tmp_path, serve, allow_hosts=["llm.example.org"])
    assert _call(port, "/api/tags", headers=headers)[0] == 200


def _head(port: int, path: str, headers: dict[str, str]) -> tuple[int, bytes]:
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
    try:
        c.request("HEAD", path, headers=headers)
        r = c.getresponse()
        return r.status, r.read()
    finally:
        c.close()


@pytest.mark.parametrize("path", ["/", "/api/tags", "/api/version", "/api/ps"])
def test_head_on_the_tokenless_port_follows_the_rule_of_get(tmp_path, serve, path):
    port, _local = _door(tmp_path, serve)
    assert _head(port, path, {}) == (200, b"")
    for bad in ({"Host": "rebound.example.net"}, {"Origin": "https://evil.example.net"}):
        assert _call(port, path, headers=bad)[0] == 403
        assert _head(port, path, bad) == (403, b"")


@pytest.mark.parametrize("path", ["/v1/models", "/mcp", "/v1/ask/1", "/v1/messages"])
def test_head_on_the_token_port_is_no_way_round_the_token(serve, path):
    port = serve(make_handler(_gateway(None, _Backend("c"), _Backend("l")), TOKEN))
    for headers in ({}, {"Origin": "https://evil.example.net"}):
        assert _call(port, path, headers=headers)[0] == 401
        assert _head(port, path, headers) == (501, b"")  # not offered to anyone


@pytest.mark.parametrize("raw", [b"[" * 100_000, b"\xff\xfe", b"[]", b'{"model": {}}'])
def test_malformed_bodies_get_an_answer_not_a_dropped_connection(tmp_path, serve, raw):
    port, _local = _door(tmp_path, serve)
    assert 400 <= _call(port, "/api/chat", raw)[0] < 500


def test_malformed_requests_on_the_token_port(serve):
    port = serve(make_handler(_gateway(None, _Backend("c"), _Backend("l")), TOKEN))
    h = {"Authorization": f"Bearer {TOKEN}"}
    rpc = {"jsonrpc": "2.0", "id": 1, "method": "tools/call"}
    for params in ([1], "x", {"name": "search_knowledge", "arguments": [1]}):
        code, text = _call(port, "/mcp", {**rpc, "params": params}, h)
        assert code == 200 and "-32602" in text
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=10)
    c.putrequest("POST", "/v1/chat/completions")
    c.putheader("Authorization", f"Bearer {TOKEN}")
    c.putheader("Content-Length", "abc")
    c.endheaders()
    assert c.getresponse().status == 400
    c.close()


# -- secrets ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "line",
    [
        "Authorization: Bearer {s}",
        'curl -H "Authorization: Bearer {s}" http://x',
        '{{"Authorization": "Bearer {s}"}}',
        "Authorization: Basic {s}",
        "use the bearer {s} here",
        "x-api-key: {s}",
        '"api-key": "{s}"',
        "llm-gate --token {s} --port 1",
        "postgres://app:{s}@db.example.org/main",
        "private-key = {s}",
    ],
)
def test_secrets_in_headers_flags_and_urls_are_redacted(line):
    secret = "aZ3kf9Qm27LxPw81Tb"
    assert secret not in redact(line.format(s=secret))


def test_redaction_leaves_prose_alone():
    for text in (
        "Every route needs the bearer token; bearer authentication is constant-time.",
        "See https://example.org:8443/docs/page@v2 and mail the team.",
        "Pass --token to the command, or --password from a file.",
        "The author: Jan Kowalski-Nowak wrote it.",
    ):
        assert redact(text) == text


def test_passages_stored_before_a_redaction_rule_are_cleaned_when_read(tmp_path):
    k = _knowledge(tmp_path)
    text = "deploy notes: postgres://app:hunter2secret@db/main"
    k.store.replace_file(
        "code", "/c/b.md", 1.0, 1, [Chunk("code", "/c/b.md", 1, 2, "b", text, False)]
    )
    hits = k.search("deploy notes postgres", include_private=False)
    assert hits and all("hunter2secret" not in h.text for h in hits)


def test_errors_never_carry_a_models_words(monkeypatch):
    odd = {"id": "1", "output_text": PRIVATE_FACT}
    with pytest.raises(OpenAiError) as e1:
        OpenAiClient("k", transport=lambda *_a: odd).chat("x")

    class _Resp:
        status = 200

        def __enter__(self) -> Self:
            return self

        def __exit__(self, *_a: object) -> None:
            return None

        def read(self, _most: int = -1) -> bytes:
            return json.dumps(odd).encode()

    monkeypatch.setattr("urllib.request.OpenerDirector.open", lambda *_a, **_k: _Resp())
    with pytest.raises(MeshOpenAiError) as e2:
        MeshOpenAiLlm("http://192.0.2.1").chat("x")
    assert "furtki" not in str(e1.value) + str(e2.value) and "output_text" in str(e1.value)


# -- money ---------------------------------------------------------------------------------------


def _budget(tmp_path: Path, **kw: Any) -> CloudBudget:
    kw = {"headroom_usd": 100.0, "monthly_usd": 100.0, "night_reserve_usd": 0.0, **kw}
    return CloudBudget(path=tmp_path / "spend.jsonl", clock=lambda: datetime(2026, 12, 5, 12), **kw)


def _claude(budget: Any, create: Any = None, stream: Any = None, **kw: Any) -> AnthropicLlm:
    msgs = SimpleNamespace(create=create, stream=stream)
    client = SimpleNamespace(beta=SimpleNamespace(messages=msgs))
    return AnthropicLlm("k", client=client, budget=budget, **kw)


def _reply(tokens_out: int = 8000) -> Any:
    return SimpleNamespace(
        stop_reason="end_turn",
        model="claude-opus-5-5",
        content=[SimpleNamespace(type="text", text="ok")],
        usage={"input_tokens": 100, "output_tokens": tokens_out},
    )


def test_concurrent_calls_cannot_pass_the_cap_together(tmp_path):
    """Twenty IDE requests at once, each up to $0.16, under a $1 daily cap."""
    budget = _budget(tmp_path, ide_daily_usd=1.0)
    gate, made = threading.Event(), []

    def create(**_kw: Any) -> Any:
        made.append(1)
        gate.wait(5)
        return _reply()

    outcomes: list[str] = []

    def one() -> None:
        # Its own budget object, as in another process: only the files are shared.
        b = _budget(tmp_path, ide_daily_usd=1.0)
        try:
            outcomes.append(_claude(b, create, max_tokens=8192, purpose=IDE).chat("pytanie"))
        except AnthropicError:
            outcomes.append("refused")

    threads = [threading.Thread(target=one) for _ in range(20)]
    for t in threads:
        t.start()
    while len(made) + len(outcomes) < 20:
        pass
    gate.set()
    for t in threads:
        t.join()
    assert outcomes.count("refused") == 20 - len(made) and made
    assert 0.5 < budget.today_spent(IDE) <= 1.0
    assert budget.held() == 0.0


def test_one_huge_request_is_refused_before_it_is_sent(tmp_path):
    sent: list[int] = []
    llm = _claude(_budget(tmp_path), lambda **_k: sent.append(1), purpose=IDE)
    with pytest.raises(AnthropicError):
        llm.chat("x" * 4_000_000)  # about $4 of input under a $1 cap
    assert sent == []


def test_an_abandoned_reservation_expires_and_a_failed_call_releases_its_own(tmp_path):
    b = _budget(tmp_path, ide_daily_usd=1.0)
    assert b.reserve(IDE, 0.9) and b.reserve(IDE, 0.9) is None
    assert b.reserve(DAY, 0.9)  # the IDE's cap is the IDE's own
    b.hold_ttl_s = 0.0
    assert b.reserve(IDE, 0.9)

    def boom(**_kw: Any) -> Any:
        raise RuntimeError("network")

    b2 = _budget(tmp_path / "b")
    with pytest.raises(AnthropicError):
        _claude(b2, boom).chat("x")
    assert b2.held() == 0.0


def test_no_ledger_no_paid_call(tmp_path):
    """A ledger that cannot be written means the spend could not be counted."""
    (tmp_path / "file").write_text("")
    b = CloudBudget(path=tmp_path / "file" / "spend.jsonl", headroom_usd=50, night_reserve_usd=0)
    sent: list[int] = []
    with pytest.raises(AnthropicError):
        _claude(b, lambda **_k: sent.append(1)).chat("x")
    assert sent == []


class _Stream:
    def __init__(self, fail: bool = False) -> None:
        self.fail = fail
        self.current_message_snapshot = SimpleNamespace(
            model="claude-opus-5-5", usage={"input_tokens": 5000, "output_tokens": 1}
        )

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_a: object) -> None:
        return None

    @property
    def text_stream(self) -> Iterator[str]:
        for _ in range(100):
            yield "słowo " * 50
        if self.fail:
            raise RuntimeError("reset")

    def get_final_message(self) -> Any:
        return _reply(9000)


@pytest.mark.parametrize("fail", [False, True])
def test_a_stream_the_client_leaves_or_that_breaks_is_still_charged(tmp_path, fail):
    b = _budget(tmp_path)
    it = _claude(b, stream=lambda **_k: _Stream(fail), max_tokens=8192).stream_text("x")
    if fail:
        with pytest.raises(AnthropicError):
            list(it)
    else:
        for _ in range(10):
            next(it)
        it.close()  # what the gateway does when the client goes away
    rows = [json.loads(x) for x in b.path.read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["input_tokens"] == 5000
    assert rows[0]["output_tokens"] >= (10 if not fail else 100) * 300 // 4
    assert b.held() == 0.0


def test_a_client_that_leaves_closes_the_paid_stream(tmp_path):
    closed: list[int] = []

    class _Paid(_Backend):
        def stream_text(self, user: str, **_kw: Any) -> Iterator[str]:
            try:
                while True:
                    yield "x"
            finally:
                closed.append(1)

    from llm_gate.gateway.server import _sse

    answer = _gateway(None, _Paid("x"), _Backend("l")).answer(_ask("x"), stream=True)
    lines = _sse(answer)
    next(lines), next(lines), next(lines)
    lines.close()  # type: ignore[attr-defined]
    assert closed == [1]


def test_an_unknown_model_is_charged_at_the_highest_price(tmp_path):
    b = _budget(tmp_path)
    usage = {"input_tokens": 1_000_000, "output_tokens": 0}
    dearest = max(b.price(m)["input"] for m in ("claude-opus-5-5", "claude-fable-5-2"))
    assert b.cost("claude-something-new", usage) >= dearest > b.cost("claude-opus-5-6", usage)


def test_openai_calls_are_recorded_without_using_up_claudes_allowance(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    ledger = tmp_path / "s.jsonl"
    cfg = {"routing": {"tasks": {"open_qa": ["gpt-5.5"]}}, "budget": {"ledger": str(ledger)}}
    first = ModelRouter(cfg).first(Task.OPEN_QA)
    assert first is not None
    client: Any = first[1]
    client._transport = lambda *_a: {
        "choices": [{"message": {"content": "ok"}}],
        "usage": {"prompt_tokens": 1200, "completion_tokens": 30},
    }
    assert client.chat("x") == "ok"
    row = json.loads(ledger.read_text())
    assert (row["purpose"], row["input_tokens"], row["output_tokens"]) == ("openai", 1200, 30)
    assert row["usd"] == 0.0 and row["unpriced"] is True

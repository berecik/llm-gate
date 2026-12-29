# SPDX-License-Identifier: AGPL-3.0-or-later
"""The routes of the batch door on a running gateway (gateway/batch_door.py). The provider
is the fake of ``test_batches.py``; nothing is sent."""

from __future__ import annotations

import http.client
import json
import logging
import socket
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

import pytest
import yaml
from test_batches import HEADERS, HOST, KEY, MODEL, SAID, FakeBatches, HttpError, body, line
from test_clients import OWNER, SHARED, TOKEN, entry, site, upstream, write
from test_cloud_fallback import ledger

from llm_gate.gateway import __main__ as gate_main
from llm_gate.gateway import clients as cl
from llm_gate.gateway.batch_check import BatchLimits
from llm_gate.gateway.batch_state import SUBMITTING, BatchState
from llm_gate.gateway.batches import BATCHES_PATH, Batches
from llm_gate.gateway.passthrough import CodeModel, Passthrough, Upstream
from llm_gate.gateway.private_work import PrivateAnswers, answer_text
from llm_gate.gateway.server import Gateway, GatewayServer, make_handler, make_ollama_handler
from llm_gate.routing.model_router import ModelRouter

__all__ = ["site", "upstream"]  # fixtures
ONE = f"{BATCHES_PATH}/msgbatch_1"
ROUTES = [
    ("POST", BATCHES_PATH),
    ("GET", ONE),
    ("GET", f"{ONE}/results"),
    ("POST", f"{ONE}/cancel"),
]


class Door:
    """A gateway with the door; ``on=False`` leaves it out, ``ollama`` is the other port."""

    def __init__(self, folder: Path, *, on: bool = True, ollama: bool = False) -> None:
        self.provider = FakeBatches()
        self.budget = ledger(folder, daily_caps={"night": 0.6}, night_reserve_usd=0.0)
        self.pt = pt = Passthrough({})
        pt.work.passages.add(SAID)
        batches = Batches(
            self.budget,
            BatchState(folder / "batches.json"),
            pt,
            BatchLimits(models=(MODEL,)),
            client=self.provider,
        )
        gateway = Gateway(ModelRouter({"routing": {"tasks": {}}}, backends={}), code=pt)
        handler: type[BaseHTTPRequestHandler] = (
            make_ollama_handler(gateway)
            if ollama
            else make_handler(
                gateway,
                OWNER,
                shareable_token=SHARED,
                clients=cl.Clients(cl.ClientUsage()),
                batches=batches if on else None,
            )
        )
        self.srv = GatewayServer(("127.0.0.1", 0), handler)
        threading.Thread(target=self.srv.serve_forever, args=(0.01,), daemon=True).start()

    def ask(
        self, method: str, path: str, body_: Any = None, token: str = SHARED, **headers: str
    ) -> tuple[int, dict[str, str], bytes]:
        conn = http.client.HTTPConnection("127.0.0.1", self.srv.server_address[1], timeout=10)
        try:
            data = None if body_ is None else json.dumps(body_).encode()
            conn.request(method, path, data, {"Authorization": f"Bearer {token}", **headers})
            r = conn.getresponse()
            return r.status, {k.lower(): v for k, v in r.getheaders()}, r.read()
        finally:
            conn.close()

    def submit(self, body_: Any = None, **changed: str) -> tuple[int, dict[str, str], bytes]:
        sent = HEADERS | {k.replace("_", "-"): v for k, v in changed.items()}
        return self.ask("POST", BATCHES_PATH, body() if body_ is None else body_, **sent)


@pytest.fixture
def make(site: Path, tmp_path: Path) -> Iterator[Any]:
    made: list[Door] = []

    def door(**kw: Any) -> Door:
        made.append(Door(tmp_path, **kw))
        return made[-1]

    yield door
    for d in made:
        d.srv.shutdown()
        d.srv.server_close()


def refusal(answer: tuple[int, dict[str, str], bytes]) -> tuple[int, str]:
    """Status and word of a refusal, which must have the shape that the SDK reads."""
    status, headers, raw = answer
    error = json.loads(raw)
    assert error["type"] == "error" and error["error"]["message"]
    assert headers["x-should-retry"] == "false"
    return status, headers["x-llm-gate-refused"]


@pytest.mark.parametrize("token", [OWNER, SHARED])
def test_a_batch_goes_through_the_door_and_the_provider_key_never_does(
    make: Any, token: str
) -> None:
    d = make()
    answers = [d.ask("POST", BATCHES_PATH + "?beta=true", body(), token, **HEADERS)]
    answers.append(d.ask("GET", ONE, token=token))
    answers.append(d.ask("POST", f"{ONE}/cancel", {}, token))
    d.provider.end("msgbatch_1", line())
    answers.append(d.ask("GET", ONE, token=token))
    url = json.loads(answers[-1][2])["results_url"]
    assert url == f"{ONE}/results"
    answers.append(d.ask("GET", url, token=token))
    assert [status for status, _, _ in answers] == [200] * 5
    assert json.loads(answers[-1][2]) == line()
    assert HOST not in str(answers)
    assert token not in str(d.provider.sent)


def test_every_route_is_unknown_while_the_door_is_off(make: Any) -> None:
    d = make(on=False)

    def answer(method: str, path: str) -> Any:
        status, headers, raw = d.ask(
            method, path, body() if method == "POST" else None, OWNER, **HEADERS
        )
        return status, {k: v for k, v in headers.items() if k != "date"}, raw

    for method, path in ROUTES:
        assert answer(method, path) == answer(method, "/v1/no-such-route")
        assert answer(method, path)[0] == 404
    assert d.provider.calls == []


@pytest.mark.parametrize(("method", "path"), ROUTES)
def test_a_named_client_is_refused_whatever_its_doors(
    make: Any, site: Path, method: str, path: str
) -> None:
    d = make()
    assert d.submit()[0] == 200
    write(site, laptop=entry(doors=list(cl.DOORS)))
    status, headers, _ = d.ask(method, path, body() if method == "POST" else None, TOKEN, **HEADERS)
    assert (status, headers["x-llm-gate-refused"]) == (404, "door")
    assert d.provider.calls == ["create"]


def test_the_ollama_port_has_no_such_door(make: Any) -> None:
    d = make(ollama=True)
    assert {d.ask(m, p, {} if m == "POST" else None)[0] for m, p in ROUTES} == {404}


@pytest.mark.parametrize(
    ("change", "answer"),
    [
        ({"X_LLM_Gate_Cloud": "never"}, (403, "cloud")),
        ({"body_": body(SAID)}, (403, "private")),
        ({"body_": body(tools=[])}, (400, "shape")),
        ({"body_": []}, (400, "shape")),
        ({"body_": body("a", "b", "c")}, (413, "too-large")),
        ({"Content_Length": str(5 * 1024 * 1024)}, (413, "too-large")),
        ({"X_LLM_Gate_Max_USD": "0.1"}, (429, "budget")),
    ],
    ids=["header", "private", "tools", "no object", "three requests", "5 MB", "money"],
)
def test_a_refused_submit_has_its_status_and_word(
    make: Any, change: dict[str, Any], answer: tuple[int, str]
) -> None:
    d = make()
    assert refusal(d.submit(**change)) == answer and d.provider.calls == []


def test_a_conflict_and_an_unknown_id_are_refusals_too(make: Any) -> None:
    d = make()
    assert refusal(d.ask("GET", ONE)) == (404, "not-found")
    assert refusal(d.ask("GET", BATCHES_PATH)) == (404, "not-found")
    assert refusal(d.ask("GET", f"{ONE}/other")) == (404, "not-found")
    d.submit()
    assert refusal(d.submit(body("Other notes."))) == (409, "key-reused")
    assert refusal(d.ask("GET", f"{ONE}/results")) == (409, "not-ended")


def test_the_sdk_may_repeat_a_look_that_failed_but_never_a_submit(make: Any) -> None:
    d = make()
    d.provider.fail["create"] = [HttpError(429)]
    assert refusal(d.submit()) == (502, "provider")
    d.submit()
    d.provider.fail["retrieve"] = [HttpError(529)]
    status, headers, _ = d.ask("GET", ONE)
    assert status == 502 and "x-should-retry" not in headers


def test_results_that_break_off_are_not_taken_for_all_of_them(make: Any) -> None:
    d = make()
    d.submit()
    d.provider.end("msgbatch_1", line())
    d.ask("GET", ONE)  # settled

    def broken(_: str) -> Iterator[dict[str, Any]]:
        yield line()
        raise HttpError(500)

    d.provider.results = broken
    with pytest.raises(http.client.IncompleteRead):
        d.ask("GET", f"{ONE}/results")


def raw(d: Door, *lines: str, data: bytes = b"") -> bytes:
    """What the gateway sends back for these very bytes, until it closes or says no more."""
    head = "\r\n".join([*lines, "Host: x", f"Authorization: Bearer {OWNER}", "", ""])
    with socket.create_connection(d.srv.server_address, timeout=2) as c:
        c.sendall(head.encode() + data)
        out = b""
        try:
            while chunk := c.recv(65536):
                out += chunk
        except TimeoutError:
            pass
    return out


@pytest.mark.parametrize("path", [BATCHES_PATH, "/mcp", "/v1/chat/completions", "/v1/messages"])
def test_a_number_too_long_to_read_is_a_bad_body(make: Any, path: str) -> None:
    data = b'{"requests": ' + b"9" * 5000 + b"}"
    answer = raw(make(), f"POST {path} HTTP/1.1", f"Content-Length: {len(data)}", data=data)
    assert answer.startswith(b"HTTP/1.1 400 ")


@pytest.mark.parametrize("head", [f"POST {ONE}/cancel", f"GET {ONE}"])
def test_a_body_nobody_reads_is_not_taken_for_a_request(make: Any, head: str) -> None:
    d = make()
    d.submit()
    inner = f"GET {ONE} HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer {OWNER}\r\n\r\n".encode()
    answer = raw(d, f"{head} HTTP/1.1", "Transfer-Encoding: chunked", data=inner)
    assert answer.count(b"HTTP/1.1 ") == 1 and answer.startswith(b"HTTP/1.1 200 ")


@pytest.mark.parametrize("tail", ["/", "//", "//cancel", "//results", "/msgbatch_1/cancel/x"])
def test_only_the_exact_route_submits(make: Any, tail: str) -> None:
    d = make()
    assert refusal(d.ask("POST", BATCHES_PATH + tail, body(), **HEADERS)) == (404, "not-found")
    assert d.provider.calls == []


@pytest.mark.parametrize("stream", [False, True])
def test_a_private_answer_of_a_coding_model_stays_without_any_cloud_model(
    make: Any, upstream: Any, stream: bool
) -> None:
    d = make()
    d.pt.work.passages = PrivateAnswers()  # it knows only what follows
    d.pt.models["coder"] = CodeModel("coder", (Upstream("box", (upstream.url,)),), rag_private=True)
    d.pt._context = lambda _q, _p: ("a private passage", 1, True)
    assert d.pt.cloud is None and not d.pt.open_gates
    chat = {"model": "coder", "x_rag": True, "stream": stream}
    chat["messages"] = [{"role": "user", "content": "How do the robots count?"}]
    status, _, answer = d.ask("POST", "/v1/chat/completions", chat, OWNER)
    assert status == 200
    said = answer_text(answer.splitlines(keepends=True))
    assert said
    assert refusal(d.submit(body(said))) == (403, "private") and d.provider.calls == []


def test_the_log_has_the_batch_and_no_text(make: Any, caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.DEBUG)
    d = make()
    d.submit()
    d.submit(body("Other notes."))
    d.provider.end("msgbatch_1", line())
    d.ask("GET", f"{ONE}/results")
    assert "msgbatch_1" in caplog.text and "key-reused" in caplog.text
    for secret in ("notes", "day-review", KEY, SHARED):
        assert secret not in caplog.text


# -- the configuration at the start ------------------------------------------------------------


def started(
    site: Path, monkeypatch: pytest.MonkeyPatch, setting: Any = None, **batch: Any
) -> tuple[int, Any]:
    """Start the gateway up to the point where it would listen: its exit code, and what the
    handler was given as ``batches``."""
    given: dict[str, Any] = {}

    def handler(*_: Any, **kw: Any) -> Any:
        given.update(kw)
        return BaseHTTPRequestHandler

    monkeypatch.setattr(gate_main, "make_handler", handler)
    monkeypatch.setenv("LLM_GATE_TOKEN", OWNER)
    # An address of a documentation network: it cannot be bound, so nothing listens.
    gateway = {"listen": ["192.0.2.1"], "batch": batch if setting is None else setting}
    (site / "llm.yaml").write_text(yaml.safe_dump({"gateway": gateway}))
    return gate_main.main([]), given.get("batches", "never asked")


def test_the_gateway_starts_with_the_door_off(site: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert started(site, monkeypatch) == (1, None)


def test_the_configuration_switches_the_door_on(
    site: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, batches = started(site, monkeypatch, enabled=True, models=[MODEL])
    assert batches.limits == BatchLimits(models=(MODEL,)) and batches.purposes == ("night",)


def test_a_gateway_that_cannot_listen_leaves_the_batches_alone(
    site: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    BatchState().begin(KEY, {}, ref="r", purpose="night", model=MODEL, requests=1, reserved_usd=1)
    assert started(site, monkeypatch, enabled=True, models=[MODEL])[0] == 1
    assert BatchState().batches()[0].state == SUBMITTING


def test_a_setting_that_is_no_mapping_stops_the_gateway(
    site: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    assert started(site, monkeypatch, True) == (2, "never asked")
    assert "gateway.batch must be a mapping" in caplog.text


def test_a_bad_setting_stops_the_gateway(
    site: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    code, batches = started(site, monkeypatch, enabled=True, models=["claude-none"])
    assert (code, batches) == (2, "never asked") and "gateway.batch.models" in caplog.text

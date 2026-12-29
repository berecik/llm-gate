# SPDX-License-Identifier: AGPL-3.0-or-later
"""May a batch leave the machine? Each request is asked what a single cloud call is asked."""

from __future__ import annotations

import http.client
from collections.abc import Callable
from email.message import Message
from pathlib import Path
from typing import Any

import pytest
from test_clients import OWNER, SHARED, TOKEN, Gate, entry, gate, site, upstream, write
from test_cloud_fallback import ledger, rows

from llm_gate.gateway.batch_check import BatchLimits, BatchRefused, CheckedBatch
from llm_gate.gateway.batch_privacy import check_leaving
from llm_gate.gateway.passthrough import CodeModel, Passthrough
from llm_gate.gateway.server import RETRIEVAL_TAIL_CHARS, content_text

__all__ = ["gate", "site", "upstream"]  # fixtures
MODEL = "claude-test-1"
LIMITS = BatchLimits(models=(MODEL,), max_requests=5)
SAID = "The warehouse robot counts every blue crate twice at night."


def query_of(content: Any) -> str:
    return content_text(content)[-RETRIEVAL_TAIL_CHARS:]


def headers(*words: str) -> Message:
    out = Message()
    for word in words:
        out["X-LLM-Gate-Cloud"] = word
    return out


def batch(*params: dict[str, Any]) -> dict[str, Any]:
    plain = {"model": MODEL, "max_tokens": 100}
    requests = [
        {
            "custom_id": f"r{n}",
            "params": plain | {"messages": [{"role": "user", "content": f"Question {n}"}]} | p,
        }
        for n, p in enumerate(params)
    ]
    return {"requests": requests, "shareable": [r["custom_id"] for r in requests]}


def user(content: Any) -> dict[str, Any]:
    return {"messages": [{"role": "user", "content": content}]}


def schema(**more: Any) -> dict[str, Any]:
    form = {"type": "json_schema", "schema": {"type": "object", **more}}
    return {"output_config": {"format": form}}


def leaving(pt: Passthrough, body: Any, *words: str, **kw: Any) -> CheckedBatch:
    kw = {"owner": True, "trusted": True} | kw
    return check_leaving(pt, headers(*(words or ("allow",))), body, LIMITS, query_of=query_of, **kw)


def refusal(pt: Passthrough, body: Any, *words: str, **kw: Any) -> BatchRefused:
    with pytest.raises(BatchRefused) as caught:
        leaving(pt, body, *words, **kw)
    return caught.value


def knows_weights(pt: Passthrough) -> None:
    pt.work.weights.add(SAID)


def knows_passages(pt: Passthrough) -> None:
    pt.work.passages.add(SAID)


def knows_code(pt: Passthrough) -> None:
    pt.work.code.add(SAID)


@pytest.mark.parametrize(
    ("known", "params"),
    [
        (knows_passages, schema(properties={SAID: {"type": "string"}})),
        (knows_weights, user(f"Summary. {SAID} Go on.")),
        (knows_passages, user([{"type": "text", "text": "Notes"}, {"type": "text", "text": SAID}])),
        (knows_code, {"system": SAID}),
        (
            knows_passages,
            {"system": [{"type": "text", "text": "Be brief."}, {"type": "text", "text": SAID}]},
        ),
        (knows_passages, schema(properties={"a": {"enum": ["yes", SAID]}})),
        (knows_passages, {"stop_sequences": [SAID]}),
    ],
)
def test_a_batch_with_one_private_quote_is_refused_whole(
    tmp_path: Path, known: Callable[[Passthrough], None], params: dict[str, Any]
) -> None:
    pt, budget = Passthrough({}), ledger(tmp_path)
    known(pt)
    refused = refusal(pt, batch({}, params, {}))
    assert (refused.status, refused.reason, refused.index) == (403, "private", 1)
    assert refused.message.startswith("requests.1: ") and "robot" not in refused.message
    assert rows(budget) == [] and budget.held() == 0


def test_a_batch_in_which_all_is_shareable_passes_untouched() -> None:
    pt = Passthrough({})
    knows_passages(pt)
    body = batch({}, {"system": "Be brief."}, schema(description="A word"))
    assert leaving(pt, body).requests == body["requests"]


def test_the_question_is_the_one_a_single_call_is_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    asked: list[tuple[str, bool]] = []

    def why_local(messages: Any, *, code: bool = False) -> str:
        asked.append((messages[-1]["content"], code))
        return ""

    pt = Passthrough({})
    monkeypatch.setattr(pt.work, "why_local", why_local)
    leaving(pt, batch({}, {}))
    assert asked == [("Question 0", True), ("Question 1", True)]


@pytest.mark.parametrize("words", [(), ("never",), ("ALLOW",), ("allow", "allow")])
def test_without_one_word_of_the_caller_nothing_leaves(words: tuple[str, ...]) -> None:
    with pytest.raises(BatchRefused) as caught:
        check_leaving(
            Passthrough({}),
            headers(*words),
            batch({}),
            LIMITS,
            owner=True,
            trusted=True,
            query_of=query_of,
        )
    assert (caught.value.status, caught.value.reason, caught.value.index) == (403, "cloud", None)


def test_a_request_that_is_not_declared_shareable_refuses_the_batch() -> None:
    body = batch({}, {})
    body["shareable"].remove("r1")
    refused = refusal(Passthrough({}), body)
    assert (refused.status, refused.reason, refused.index) == (403, "shareable", 1)


@pytest.mark.parametrize("trusted", [True, False])
def test_a_first_message_that_got_a_private_passage_stays(trusted: bool) -> None:
    model = CodeModel("m", (), rag_private=True)
    pt = Passthrough({"m": model}, context=lambda q, p: ("\n\nPASSAGE", 1, True))
    pt.prepare(user("Question 1"), model, rag=True, trusted=True, query_of=query_of)
    assert refusal(pt, batch({}, {}), trusted=trusted).index == 1


def test_the_question_leaves_the_memory_as_it_was() -> None:
    model = CodeModel("m", ())
    pt = Passthrough({"m": model})
    leaving(pt, batch({}))
    talk = [*user("Question 0")["messages"], {"role": "assistant", "content": "a"}]
    talk.append({"role": "user", "content": "b"})
    # Under way, and not remembered: still taken for private.
    assert pt.prepare({"messages": talk}, model, rag=False, trusted=True, query_of=query_of)[2]


def test_a_new_request_may_leave_while_a_model_with_private_weights_is_served() -> None:
    pt = Passthrough({"m": CodeModel("m", (), private_weights=True)})
    body = batch({"system": "Be brief.", **schema(description="A word")})
    assert leaving(pt, body)


class Unread:
    """Headers and a body that nobody may look at."""

    def __getattribute__(self, name: str) -> Any:
        raise AssertionError(f"read: {name}")


def test_a_caller_who_is_not_the_owner_is_refused_before_anything_is_read() -> None:
    unread: Any = Unread()
    with pytest.raises(BatchRefused) as caught:
        check_leaving(unread, unread, unread, unread, owner=False, trusted=True, query_of=unread)
    assert (caught.value.status, caught.value.reason) == (403, "owner")


@pytest.mark.parametrize(("token", "status"), [("wrong", 401), (TOKEN, 404), ("", 401)])
def test_the_gateway_answers_a_token_of_another_before_it_reads_the_body(
    site: Path, gate: Gate, token: str, status: int
) -> None:
    write(site, tablet=entry(doors=["chat", "messages", "rag", "notify", "ask", "mcp"]))
    assert token not in (OWNER, SHARED)
    conn = http.client.HTTPConnection("127.0.0.1", gate.srv.server_address[1], timeout=5)
    conn.putrequest("POST", "/v1/messages/batches")
    conn.putheader("Authorization", f"Bearer {token}")
    conn.putheader("Content-Length", "1000")
    conn.endheaders()  # and the body never comes
    assert conn.getresponse().status == status
    conn.close()

# SPDX-License-Identifier: AGPL-3.0-or-later
"""The check of a batch body: what is let through, and what is refused by name."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from typing import Any

import pytest

from llm_gate.gateway.batch_check import (
    REQUEST_OVERHEAD_TOKENS,
    SCHEMA_OVERHEAD_TOKENS,
    BatchLimits,
    BatchRefused,
    check_batch,
)

MODEL = "claude-test-1"
LIMITS = BatchLimits(models=(MODEL, "claude-test-2"), max_requests=3, max_tokens=1000)
Change = Callable[[dict[str, Any]], Any]


def request(name: str, **params: Any) -> dict[str, Any]:
    plain = {
        "model": MODEL,
        "max_tokens": 100,
        "messages": [{"role": "user", "content": "How was the day?"}],
    }
    return {"custom_id": name, "params": plain | params}


def batch(*requests: dict[str, Any]) -> dict[str, Any]:
    return {"requests": list(requests), "shareable": [r["custom_id"] for r in requests]}


def nightly() -> dict[str, Any]:
    """The body of a nightly review: one request with a system prompt in blocks and a schema."""
    return batch(
        request(
            "day-review",
            max_tokens=16000,
            system=[{"type": "text", "text": "You review a day."}, {"type": "text", "text": "Ż"}],
            messages=[{"role": "user", "content": [{"type": "text", "text": "The notes."}]}],
            thinking={"type": "adaptive"},
            output_config={
                "effort": "high",
                "format": {
                    "type": "json_schema",
                    "schema": {
                        "type": "object",
                        "properties": {"tools": {"type": "string"}},
                        "required": ["tools"],
                        "additionalProperties": False,
                    },
                },
            },
        )
    )


def refusal(body: Any, limits: BatchLimits = LIMITS) -> BatchRefused:
    with pytest.raises(BatchRefused) as caught:
        check_batch(body, limits)
    return caught.value


def param(name: str, value: Any) -> Change:
    return lambda body: body["requests"][1]["params"].update({name: value})


def message(**fields: Any) -> Change:
    return lambda body: body["requests"][1]["params"]["messages"][0].update(fields)


def item(name: str, value: Any) -> Change:
    return lambda body: body["requests"][1].update({name: value})


IMAGE = {"type": "image", "source": {"type": "url", "url": "https://example.org/a.png"}}
HOUR = {"type": "ephemeral", "ttl": "1h"}
USER = {"role": "user", "content": "a"}


@pytest.mark.parametrize(
    ("change", "status", "field"),
    [
        (param("tools", []), 400, "params.tools"),
        (param("stream", False), 400, "params.stream"),
        (param("metadata", {"user_id": "x"}), 400, "params.metadata"),
        (param("temperature", 0), 400, "params.temperature"),
        (message(content=[IMAGE]), 400, "params.messages.0.content.0.type"),
        (message(content=[]), 400, "params.messages.0.content"),
        (message(content=""), 400, "params.messages.0.content"),
        (message(role="assistant"), 400, "params.messages.0.role"),
        (message(name="x"), 400, "params.messages.0.name"),
        (param("messages", [USER, {"role": "assistant", "content": "b"}]), 400, "params.messages"),
        (param("messages", []), 400, "params.messages"),
        (param("system", [IMAGE]), 400, "params.system.0.type"),
        (param("system", None), 400, "params.system"),
        (
            param("system", [{"type": "text", "text": "a", "citations": []}]),
            400,
            "params.system.0.citations",
        ),
        (
            param("system", [{"type": "text", "text": "a", "cache_control": HOUR}]),
            400,
            "params.system.0.cache_control.ttl",
        ),
        (param("cache_control", HOUR), 400, "params.cache_control.ttl"),
        (param("max_tokens", 0), 400, "params.max_tokens"),
        (param("max_tokens", True), 400, "params.max_tokens"),
        (param("max_tokens", 10.0), 400, "params.max_tokens"),
        (param("max_tokens", 1001), 400, "params.max_tokens"),
        (param("stop_sequences", "END"), 400, "params.stop_sequences"),
        (param("thinking", {"type": "enabled", "budget_tokens": 9}), 400, "params.thinking.type"),
        (
            param("thinking", {"type": "adaptive", "display": "omitted"}),
            400,
            "params.thinking.display",
        ),
        (param("output_config", {"task_budget": {}}), 400, "params.output_config.task_budget"),
        (param("output_config", {"effort": "huge"}), 400, "params.output_config.effort"),
        (param("output_config", {"effort": ["low"]}), 400, "params.output_config.effort"),
        (
            param("output_config", {"format": {"type": "json_schema"}}),
            400,
            "params.output_config.format.schema",
        ),
        (
            param("output_config", {"format": {"type": "json_schema", "schema": {"a": 1e999}}}),
            400,
            "params.output_config",
        ),
        (message(content="\ud800"), 400, "params.messages"),
        (param("model", "claude-test-2"), 400, "params.model"),
        (param("model", ["x"]), 400, "params.model"),
        (item("custom_id", "one"), 400, "custom_id"),
        (item("custom_id", "two words"), 400, "custom_id"),
        (item("custom_id", "two\n"), 400, "custom_id"),
        (item("params", None), 400, "params"),
        (item("priority", 1), 400, "priority"),
        (lambda body: body["shareable"].remove("two"), 403, "custom_id"),
    ],
)
def test_one_bad_request_refuses_the_batch_and_names_its_index(
    change: Change, status: int, field: str
) -> None:
    body = batch(request("one"), request("two"), request("three"))
    change(body)
    refused = refusal(body)
    assert (refused.status, refused.index) == (status, 1)
    assert refused.message.startswith(f"requests.1.{field}: ")


@pytest.mark.parametrize(
    ("change", "status", "field"),
    [
        (lambda body: body.update(betas=["x"]), 400, "betas"),
        (lambda body: body.update(requests=[]), 400, "requests"),
        (lambda body: body.pop("requests"), 400, "requests"),
        (lambda body: body["requests"].extend([request("b"), request("c"), USER]), 413, "requests"),
        (lambda body: body.pop("shareable"), 403, "shareable"),
        (lambda body: body.update(shareable="one"), 403, "shareable"),
        (lambda body: body["shareable"].append("other"), 403, "shareable.1"),
        (lambda body: body["shareable"].append("one"), 403, "shareable.1"),
        (lambda body: body["shareable"].append({}), 403, "shareable.1"),
    ],
)
def test_a_fault_of_the_batch_itself_names_no_request(
    change: Change, status: int, field: str
) -> None:
    body = batch(request("one"))
    change(body)
    refused = refusal(body)
    assert (refused.status, refused.index) == (status, None)
    assert refused.message.startswith(f"{field}: ")


@pytest.mark.parametrize("body", [None, [], "text"])
def test_a_body_that_is_no_object_is_refused(body: Any) -> None:
    assert refusal(body).status == 400


def test_a_model_that_is_not_listed_is_not_found() -> None:
    refused = refusal(batch(request("one")), BatchLimits())
    assert (refused.status, refused.reason, refused.index) == (404, "model", 0)


def test_the_input_of_all_requests_together_has_a_ceiling() -> None:
    body = batch(request("one"), request("two"))
    size = check_batch(body, LIMITS).input_bytes
    assert check_batch(body, BatchLimits(models=(MODEL,), max_input_bytes=size))
    refused = refusal(body, BatchLimits(models=(MODEL,), max_input_bytes=size - 1))
    assert (refused.status, refused.reason, refused.index) == (413, "too-large", 1)


def test_a_refusal_never_repeats_what_was_sent() -> None:
    secret = "my secret words"
    for change in (param(secret, 1), param("model", secret), item("custom_id", secret)):
        body = batch(request("one"), request("two"))
        change(body)
        assert secret not in refusal(body).message


def test_the_nightly_body_passes_untouched_under_the_default_limits() -> None:
    body = nightly()
    before = copy.deepcopy(body)
    checked = check_batch(body, BatchLimits(models=(MODEL,)))
    assert json.dumps(checked.requests) == json.dumps(before["requests"])
    assert (body, checked.model) == (before, MODEL)


@pytest.mark.parametrize(
    "params",
    [
        {"system": "Be brief."},
        {"stop_sequences": ["END"]},
        {"cache_control": {"type": "ephemeral"}},
        {"output_config": {}},
        {"output_config": {"effort": "max"}},
    ],
)
def test_every_field_on_the_list_is_accepted(params: dict[str, Any]) -> None:
    body = batch(request("one", **params))
    assert check_batch(body, LIMITS).requests == body["requests"]


def test_the_worst_case_is_a_token_for_each_byte_and_all_of_max_tokens() -> None:
    first, second = request("one", system="Żółw"), request("two", max_tokens=50)
    checked = check_batch(batch(first, second), LIMITS)
    texts = [first["params"]["system"], first["params"]["messages"], second["params"]["messages"]]
    size = sum(len(json.dumps(t, ensure_ascii=False).encode()) for t in texts)
    assert checked.input_bytes == size
    assert checked.input_tokens == size + 2 * REQUEST_OVERHEAD_TOKENS
    assert (checked.cache_write_tokens, checked.output_tokens) == (0, 150)


def test_a_schema_adds_the_prompt_that_the_provider_writes_for_it() -> None:
    checked = check_batch(nightly(), BatchLimits(models=(MODEL,)))
    overhead = REQUEST_OVERHEAD_TOKENS + SCHEMA_OVERHEAD_TOKENS
    assert checked.input_tokens == checked.input_bytes + overhead


@pytest.mark.parametrize("where", ["request", "system", "message"])
def test_the_input_of_a_request_with_a_cache_mark_counts_as_cache_writes(where: str) -> None:
    mark = {"cache_control": {"type": "ephemeral"}}
    block = {"type": "text", "text": "a", **mark}
    params = {
        "request": mark,
        "system": {"system": [block]},
        "message": {"messages": [{"role": "user", "content": [block]}]},
    }[where]
    checked = check_batch(batch(request("one", **params)), LIMITS)
    assert checked.input_tokens == 0
    assert checked.cache_write_tokens == checked.input_bytes + REQUEST_OVERHEAD_TOKENS

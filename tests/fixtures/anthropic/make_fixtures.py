# SPDX-License-Identifier: AGPL-3.0-or-later
"""Regenerate the synthetic fixtures of ``tests/test_gateway_anthropic.py``.

Everything here is written by hand: the requests have the *shape* of what an
Anthropic-protocol coding agent sends (system blocks with cache_control, system
reminders, a mid-conversation system message, custom tools plus a deferred one,
adaptive thinking with display omitted, a tool_use / tool_result turn), and the
streams have the shape of a llama-server OpenAI stream (reasoning_content, then
content or tool-call deltas, a usage chunk, ``[DONE]``). No captured traffic.

The ``expected_anthropic_*.sse`` files are what the door produces for the two
streams; they are regression references. Run after a deliberate change to the
translation:  ``python tests/fixtures/anthropic/make_fixtures.py``
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from llm_gate.gateway.anthropic import StreamTranslator

HERE = Path(__file__).resolve().parent
MODEL = "claude-sonnet-5-6"
UPSTREAM_ID = "chatcmpl-synthetic0000000000000001"
TOOL_UPSTREAM_ID = "chatcmpl-synthetic0000000000000002"


def _tool(
    name: str, description: str, props: dict[str, Any], required: list[str]
) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "input_schema": {
            "type": "object",
            "properties": props,
            "required": required,
            "additionalProperties": False,
            "$schema": "https://json-schema.org/draft/2020-12/schema",
        },
    }


S = {"type": "string"}
TOOLS = [
    _tool(
        "Agent",
        "Start a helper agent for a self-contained sub-task and return its final "
        "report. Use it for wide searches that would fill the main context.",
        {"description": S, "prompt": S},
        ["description", "prompt"],
    ),
    _tool(
        "Bash",
        "Run a shell command in the project directory and return its output. "
        "Prefer the dedicated file tools for reading and editing files.",
        {"command": S, "timeout": {"type": "number"}, "description": S},
        ["command"],
    ),
    _tool(
        "Edit",
        "Replace an exact string in a file with another string. The old string "
        "must occur exactly once unless replace_all is set.",
        {
            "file_path": S,
            "old_string": S,
            "new_string": S,
            "replace_all": {"type": "boolean", "default": False},
        },
        ["file_path", "old_string", "new_string"],
    ),
    _tool(
        "Glob",
        "List files whose paths match a glob pattern, newest first.",
        {"pattern": S, "path": S},
        ["pattern"],
    ),
    _tool(
        "Grep",
        "Search file contents with a regular expression and return matching lines or file names.",
        {
            "pattern": S,
            "path": S,
            "glob": S,
            "output_mode": {"type": "string", "enum": ["content", "files_with_matches", "count"]},
        },
        ["pattern"],
    ),
    _tool(
        "Read",
        "Read a text file and return it with line numbers. Use offset and limit for long files.",
        {"file_path": S, "offset": {"type": "integer"}, "limit": {"type": "integer"}},
        ["file_path"],
    ),
    _tool(
        "Write",
        "Create or overwrite a file with the given content.",
        {"file_path": S, "content": S},
        ["file_path", "content"],
    ),
    _tool(
        "WebFetch",
        "Fetch a public web page and answer a question about it.",
        {"url": S, "prompt": S},
        ["url", "prompt"],
    ),
    _tool(
        "TodoWrite",
        "Keep a short task list for the current session up to date.",
        {
            "todos": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "content": S,
                        "status": {
                            "type": "string",
                            "enum": ["pending", "in_progress", "completed"],
                        },
                    },
                    "required": ["content", "status"],
                },
            }
        },
        ["todos"],
    ),
    _tool(
        "NotebookEdit",
        "Replace, insert or delete one cell of a Jupyter notebook.",
        {"notebook_path": S, "cell_id": S, "new_source": S},
        ["notebook_path", "new_source"],
    ),
    _tool(
        "AskUser",
        "Ask the user a short multiple-choice question and wait for the answer.",
        {"question": S, "options": {"type": "array", "items": S}},
        ["question", "options"],
    ),
    {
        "name": "DeferredToolPlaceholder",
        "description": "Loaded on demand by the client.",
        "input_schema": {"type": "object", "properties": {}},
        "defer_loading": True,
    },
]

REMINDER = (
    "<system-reminder>\nThis is a synthetic reminder block of the kind a coding agent puts "
    "before the user's words: project notes, the date, the state of a task list. It is long "
    "enough to make the request realistic for token estimates and carries no real data. "
    "{n}\n</system-reminder>"
)
SYSTEM = [
    {"type": "text", "text": "x-client-header: synthetic-coding-agent/1.0 (fixture)"},
    {
        "type": "text",
        "text": "You are a coding agent working in the user's repository.",
        "cache_control": {"type": "ephemeral"},
    },
    {
        "type": "text",
        "cache_control": {"type": "ephemeral"},
        "text": (
            "Follow the project's conventions. Read before you edit. Keep changes small. Run the "
            "tests after a change and report what you ran and what happened. " * 3
        ).strip(),
    },
]
ENVIRONMENT = (
    "# Environment\nWorking directory: /home/user/project\nPlatform: linux\nShell: bash\n"
    "Is a git repository: true\nToday's date: 2026-01-15"
)
PROMPT = "Read README.md and tell me what this project is."


def request(turn: int) -> dict[str, Any]:
    messages: list[dict[str, Any]] = [
        {
            "role": "user",
            "content": [
                *({"type": "text", "text": REMINDER.format(n=n)} for n in (1, 2, 3)),
                {"type": "text", "text": PROMPT, "cache_control": {"type": "ephemeral"}},
            ],
        },
        {"role": "system", "content": [{"type": "text", "text": ENVIRONMENT}]},
    ]
    if turn == 2:
        messages[1]["content"] = ENVIRONMENT  # a plain string this time: same translation
        messages += [
            {
                "role": "assistant",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "toolu_stub1",
                        "name": "Read",
                        "input": {"file_path": "/home/user/project/README.md"},
                    }
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "tool_use_id": "toolu_stub1",
                        "type": "tool_result",
                        "content": "1\t# demo\n2\tA tiny demo project.\n3\t",
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
            },
        ]
    return {
        "source": "synthetic (tests/fixtures/anthropic/make_fixtures.py)",
        "path": "/v1/messages?beta=true",
        "headers": {
            "x-api-key": "<gateway token>",
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        "body": {
            "model": MODEL,
            "messages": messages,
            "system": SYSTEM,
            "tools": TOOLS,
            "metadata": {"user_id": "synthetic"},
            "max_tokens": 128000,
            "thinking": {"type": "adaptive", "display": "omitted"},
            "context_management": {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]},
            "output_config": {"effort": "medium"},
            "stream": True,
        },
    }


def _chunk(
    uid: str,
    delta: dict[str, Any] | None,
    *,
    finish: str | None = None,
    usage: dict[str, Any] | None = None,
) -> bytes:
    d: dict[str, Any] = {
        "choices": [] if delta is None else [{"finish_reason": finish, "index": 0, "delta": delta}],
        "created": 1768470000,
        "id": uid,
        "model": "local-coder",
        "object": "chat.completion.chunk",
    }
    if usage:
        d["usage"] = usage
    return b"data: " + json.dumps(d, separators=(",", ":")).encode() + b"\n\n"


def _words(text: str) -> list[str]:
    parts = text.split(" ")
    return [parts[0]] + [" " + p for p in parts[1:]]


THINK_TEXT = (
    "The user greets me and asks nothing that needs a tool, so a short friendly "
    "reply is enough. I will answer in one or two sentences and offer help with "
    "the project."
)
ANSWER_TEXT = (
    "Hello! I am a coding assistant running on a local model behind the gateway. "
    "I can read files, search the code, run the tests and make small, careful "
    "edits. Tell me what you would like to work on in this project, and I will "
    "start by reading the relevant files before changing anything. If you want, "
    "I can first give you a short overview of the repository layout, the build "
    "and test commands, and anything that looks unfinished or broken."
)
TOOL_THINK = "The user is asking for the weather in Paris, so I should call get_weather."


def text_stream() -> bytes:
    out = _chunk(UPSTREAM_ID, {"role": "assistant", "content": None})
    for w in _words(THINK_TEXT):
        out += _chunk(UPSTREAM_ID, {"reasoning_content": w})
    out += _chunk(UPSTREAM_ID, {"content": "\n\n"})
    for w in _words(ANSWER_TEXT):
        out += _chunk(UPSTREAM_ID, {"content": w})
    out += _chunk(UPSTREAM_ID, {}, finish="stop")
    out += _chunk(
        UPSTREAM_ID,
        None,
        usage={
            "completion_tokens": 131,
            "prompt_tokens": 2100,
            "total_tokens": 2231,
            "prompt_tokens_details": {"cached_tokens": 1900},
        },
    )
    return out + b"data: [DONE]\n\n"


def tool_stream() -> bytes:
    uid = TOOL_UPSTREAM_ID
    out = _chunk(uid, {"role": "assistant", "content": None})
    for w in _words(TOOL_THINK):
        out += _chunk(uid, {"reasoning_content": w})
    out += _chunk(uid, {"content": "\n\n"})
    out += _chunk(
        uid,
        {
            "tool_calls": [
                {
                    "index": 0,
                    "id": "call_synthetic01",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{"},
                }
            ]
        },
    )
    for piece in ('"city":', ' "Paris', '"', "}"):
        out += _chunk(uid, {"tool_calls": [{"index": 0, "function": {"arguments": piece}}]})
    out += _chunk(uid, {}, finish="tool_calls")
    out += _chunk(
        uid,
        None,
        usage={
            "completion_tokens": 45,
            "prompt_tokens": 173,
            "total_tokens": 218,
            "prompt_tokens_details": {"cached_tokens": 0},
        },
    )
    return out + b"data: [DONE]\n\n"


def expected(stream: bytes, *, show_thinking: bool) -> bytes:
    tr = StreamTranslator(MODEL, show_thinking=show_thinking)
    out = b""
    for line in stream.splitlines(keepends=True):
        out += b"".join(tr.feed(line))
        if tr.done:
            break
    return out + b"".join(tr.finish())


def main() -> None:
    for turn in (1, 2):
        (HERE / f"claude_code_request_{turn}.json").write_text(
            json.dumps(request(turn), indent=1, ensure_ascii=False) + "\n"
        )
    text, tool = text_stream(), tool_stream()
    (HERE / "upstream_stream_text.sse").write_bytes(text)
    (HERE / "upstream_stream_tool.sse").write_bytes(tool)
    (HERE / "expected_anthropic_text.sse").write_bytes(expected(text, show_thinking=True))
    (HERE / "expected_anthropic_tool.sse").write_bytes(expected(tool, show_thinking=False))


if __name__ == "__main__":
    main()

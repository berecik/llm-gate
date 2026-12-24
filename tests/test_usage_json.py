# SPDX-License-Identifier: AGPL-3.0-or-later
"""A wrong command line still gives a program its result (``--output json``)."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import llm_gate
from llm_gate.agent import cli, new_cli
from llm_gate.agent.headless import has_flag, wants_json
from llm_gate.gateway.__main__ import main

SRC = str(Path(llm_gate.__file__).parents[1])
Capture = pytest.CaptureFixture[str]

ENTRY = {
    "headless": ["code", "-p", "x"],
    "cascade": ["code", "--cascade", "-p", "x"],
    "ladder": ["code", "--ladder", "-p", "x"],
    "new": ["new", "some-dir", "-p", "x"],
}
#: The fields that tell the results apart, as in the results of real runs.
KIND: dict[str, dict[str, Any]] = {
    "headless": {},
    "cascade": {"kind": "cascade"},
    "ladder": {"kind": "ladder", "schema": 1},
    "new": {"kind": "new", "schema": 1},
}


def run(argv: list[str]) -> int:
    """The exit code, whether argparse ended the command or the command itself."""
    try:
        return main(argv)
    except SystemExit as exc:
        assert isinstance(exc.code, int)
        return exc.code


def check(res: dict[str, Any], entry: str, needle: str) -> None:
    assert needle in res.pop("error")
    assert res == {
        "version": 1,
        "status": "error",
        "stop_reason": "usage",
        "exit_code": 2,
        **KIND[entry],
    }


WRONG = [
    *((e, ["--no-such-option"], "--no-such-option") for e in ENTRY),
    *((e, ["--max-usd", "lots"], "--max-usd") for e in ("headless", "cascade", "ladder")),
    ("new", ["--privacy", "secret"], "--privacy"),
    *((e, ["--model"], "--model") for e in ENTRY),
]


@pytest.mark.parametrize("asked", [["--output", "json"], ["--output=json"], ["--out", "json"]])
@pytest.mark.parametrize(("entry", "wrong", "needle"), WRONG)
def test_a_refused_command_line_gives_a_result(
    capsys: Capture, entry: str, wrong: list[str], needle: str, asked: list[str]
) -> None:
    for argv in ([*ENTRY[entry], *asked, *wrong], [*ENTRY[entry], *wrong, *asked]):
        assert run(argv) == 2
        got = capsys.readouterr()
        check(json.loads(got.out), entry, needle)
        assert "usage: llm-gate" in got.err and needle in got.err


@pytest.mark.parametrize("asked", [[], ["--output", "text"], ["--output", "jsn"]])
@pytest.mark.parametrize(("entry", "wrong", "needle"), WRONG)
def test_without_json_only_the_text(
    capsys: Capture, entry: str, wrong: list[str], needle: str, asked: list[str]
) -> None:
    assert run([*ENTRY[entry], *asked, *wrong]) == 2
    got = capsys.readouterr()
    assert got.out == "" and "usage: llm-gate" in got.err


@pytest.mark.parametrize("entry", ["headless", "cascade", "ladder"])
@pytest.mark.parametrize("value", ["nan", "-1"])
def test_a_strict_limit_gives_a_result(capsys: Capture, entry: str, value: str) -> None:
    argv = [*ENTRY[entry], "--max-usd", value]
    assert run([*argv, "--output", "json"]) == 2
    check(json.loads(capsys.readouterr().out), entry, "--max-usd")
    assert run(argv) == 2
    got = capsys.readouterr()
    assert got.out == "" and "--max-usd" in got.err


def test_a_deadline_that_is_no_time_gives_a_result(capsys: Capture) -> None:
    assert run([*ENTRY["ladder"], "--deadline", "25:00", "--output", "json"]) == 2
    check(json.loads(capsys.readouterr().out), "ladder", "--deadline")


@pytest.mark.parametrize(
    ("argv", "needle"),
    [
        (["-p", " "], "empty"),
        (["-p", "x", "--slot", "gpu"], "need --cascade or --ladder"),
        (["-p", "x", "--tasks", "f"], "needs --ladder"),
        (["--worktree"], "--worktree"),
    ],
)
def test_plain_options_that_do_not_fit(capsys: Capture, argv: list[str], needle: str) -> None:
    assert cli.main([*argv, "--output", "json"]) == 2
    got = capsys.readouterr()
    check(json.loads(got.out), "headless", needle)
    assert needle in got.err


def test_new_that_cannot_start(tmp_path: Path) -> None:
    """``new`` has no limits on its command line; this is its own refusal."""
    out = io.StringIO()
    assert new_cli.main([str(tmp_path), "--output", "json"], out=out) == 2
    check(json.loads(out.getvalue()), "new", "nobody can answer")
    with pytest.raises(SystemExit):
        new_cli.main(["--output", "json"], out=(out := io.StringIO()))
    check(json.loads(out.getvalue()), "new", "DIR")


@pytest.mark.parametrize("entry", ENTRY)
def test_bytes_that_are_no_text(entry: str) -> None:
    """In a process of its own, as a nightly caller starts it."""
    argv = [*ENTRY[entry], "--output", "json", b"--bad\xff"]
    env = {**os.environ, "PYTHONPATH": SRC, "PYTHONUTF8": "0", "PYTHONIOENCODING": "utf-8"}
    done = subprocess.run(
        [sys.executable, "-m", "llm_gate.gateway", *argv], env=env, capture_output=True, check=False
    )
    assert done.returncode == 2 and b"--bad" in done.stderr
    check(json.loads(done.stdout), entry, "--bad")


def test_help_is_no_error(capsys: Capture) -> None:
    assert run(["code", "--output", "json", "--help"]) == 0
    assert capsys.readouterr().out.startswith("usage:")


def test_reading_the_line_before_argparse() -> None:
    assert wants_json(["--output", "text", "--output=json"])
    assert wants_json(["--output", "json", "--output", "jsn"])
    for argv in (
        ["--output=json", "--output", "text"],
        ["-p", "--output json"],
        ["-p=--output", "x", "json"],
        ["--output"],
        ["--", "--output", "json"],
    ):
        assert not wants_json(argv)
    assert has_flag(["--lad"], "--ladder", "--la")
    assert not has_flag(["--", "--ladder"], "--ladder", "--la")
    assert not has_flag(["-p", "--ladder it", "--l"], "--ladder", "--la")

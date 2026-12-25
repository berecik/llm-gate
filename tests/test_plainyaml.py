# SPDX-License-Identifier: AGPL-3.0-or-later
"""YAML of a stranger: a few lines may not become gigabytes."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_gate.agent import plainyaml
from llm_gate.agent.checks import ChecksError, discover
from llm_gate.agent.plainyaml import MAX_CHARS, PlainYamlError, load

BOMB = "a0: &a0 [x, x, x, x, x, x, x, x, x, x]\n" + "".join(
    f"a{i}: &a{i} [{', '.join([f'*a{i - 1}'] * 10)}]\n" for i in range(1, 9)
)


def test_plain_data_is_read() -> None:
    assert load("a: [1, b]\nc: {d: 2026-01-01}\n")["a"] == [1, "b"]
    assert load("") is None and load("a: &unused 1") == {"a": 1}


@pytest.mark.parametrize(
    ("text", "said"),
    [
        (BOMB, "line 2 uses a YAML alias"),
        ("a: &a {b: 1}\nc:\n  <<: *a\n", "alias"),
        ("x" * (MAX_CHARS + 1), "more than"),
        ("[" * 50_000, "no YAML"),
        ("a: [", "no YAML"),
        ("a: 2026-13-45", "no YAML"),
        ("!!python/object/apply:os.getcwd []", "no YAML"),
    ],
)
def test_the_rest_is_refused(text: str, said: str) -> None:
    with pytest.raises(PlainYamlError, match=said):
        load(text)


def test_the_checks_of_a_project(tmp_path: Path) -> None:
    (tmp_path / ".llm-gate").mkdir()
    f = tmp_path / ".llm-gate" / "checks.yaml"
    f.write_text(f"{BOMB}checks:\n- {{command: make, name: *a8}}\n")
    with pytest.raises(ChecksError, match="alias"):
        discover(tmp_path)


def test_every_document_of_a_stream_is_read_and_none_with_an_alias() -> None:
    assert plainyaml.load_all("a: 1\n---\nb: 2\n") == [{"a": 1}, {"b": 2}]
    with pytest.raises(plainyaml.PlainYamlError):
        plainyaml.load_all("a: &x [1]\n---\nb: *x\nc: &y [2]\nd: *y\n")

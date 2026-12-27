# SPDX-License-Identifier: AGPL-3.0-or-later
"""How llm-gate reads the files of a worktree in which a worker's commands ran."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from llm_gate.agent import plainfile
from llm_gate.agent.artifacts import ignore_files
from llm_gate.agent.checks import ChecksError, discover
from llm_gate.agent.generate import docs_problems
from llm_gate.agent.handover import without_headers
from llm_gate.agent.prompt import project_instructions


@pytest.fixture
def root(tmp_path: Path) -> Path:
    (tmp_path / "other").mkdir()
    (tmp_path / "other" / "f.txt").write_text("of another project\n")
    at = tmp_path / "wt"
    (at / "d").mkdir(parents=True)
    (at / "d" / "f.txt").write_bytes(b"own\r\n")
    return at


def test_a_plain_file_is_read(root: Path) -> None:
    for name in ("d/f.txt", root / "d" / "f.txt", Path("d", "f.txt")):
        assert plainfile.read_text(root, name) == "own\n" and plainfile.is_file(root, name)
    assert plainfile.read_bytes(root, "d/f.txt") == b"own\r\n"
    with pytest.raises(FileNotFoundError):
        plainfile.read_text(root, "none")


def test_no_link_no_device_no_pipe_and_nothing_large(root: Path) -> None:
    (root / "file").symlink_to(root.parent / "other" / "f.txt")
    (root / "folder").symlink_to(root.parent / "other")
    (root / "inside").symlink_to("d/f.txt")
    (root / "zero").symlink_to("/dev/zero")
    os.mkfifo(root / "pipe")
    names = ("file", "folder/f.txt", "inside", "zero", "pipe", "d", "../other/f.txt", "", ".")
    for name in (*names, root.parent / "other" / "f.txt"):
        with pytest.raises(OSError):
            plainfile.read_bytes(root, name)
        assert plainfile.text(root, name) == "" and not plainfile.is_file(root, name), name
    assert plainfile.is_folder(root, "d") and plainfile.is_folder(root, "")
    assert not plainfile.is_folder(root, "folder")
    with pytest.raises(OSError, match="more than 3 bytes"):
        plainfile.read_bytes(root, "d/f.txt", 3)


def test_what_reads_a_worktree_follows_no_link(root: Path) -> None:
    other = root.parent / "other"
    (other / "Makefile").write_text("check:\n\ttrue\n")
    (other / "README.md").write_text("run `make check`\n")
    for name in ("Makefile", "README.md"):
        (root / name).symlink_to(other / name)
    assert discover(root) == ([], "none")
    assert any("README.md is missing" in x for x in docs_problems(root))
    assert without_headers(root, "HEAD", "README.md") == ("", [])
    (root / ".llm-gate").mkdir()
    (root / ".llm-gate" / "checks.yaml").symlink_to("/dev/zero")
    with pytest.raises(ChecksError):
        discover(root)
    (root / ".gitignore").symlink_to(other / "f.txt")
    with pytest.raises(OSError, match="is a link"):
        ignore_files(root, ["x"])
    assert (other / "f.txt").read_text() == "of another project\n"


def test_instructions_may_be_a_link_within_the_project(root: Path) -> None:
    (root / "AGENTS.md").write_text("the rules\n")
    (root / "CLAUDE.md").symlink_to("AGENTS.md")
    (root / "MORE.md").symlink_to(root.parent / "other" / "f.txt")
    (root / ".env").write_text("KEY=synthetic\n")
    (root / "KEYS.md").symlink_to(".env")
    names = ["CLAUDE.md", "MORE.md", "KEYS.md"]
    assert project_instructions(root, names, 999, links=False) == "## CLAUDE.md\n\nthe rules"
    assert "of another project" in project_instructions(root, names, 999)

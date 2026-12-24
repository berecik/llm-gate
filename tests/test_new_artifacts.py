# SPDX-License-Identifier: AGPL-3.0-or-later
"""What builds leave behind in a new project: compiled files and stale lock files."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import pytest

from llm_gate.agent import setup_run as sr
from llm_gate.agent.artifacts import (
    UV_LOCK,
    ignore_files,
    is_compiled,
    npm_unlocked,
    uv_packages,
    without_compiled,
)
from llm_gate.agent.workspace import _GIT_ID, git, snapshot, tree_diff
from llm_gate.eval import sandbox


def repo(root: Path, **content: bytes) -> Path:
    root.mkdir()
    git(root, "init", "-q", "-b", "main")
    for name, data in content.items():
        (root / name).write_bytes(data)
    git(root, "add", "-A")
    git(root, "commit", "--no-gpg-sign", "--allow-empty", "-q", "-m", "x", env=_GIT_ID)
    return root


@pytest.mark.parametrize(
    ("data", "compiled"),
    [
        (b"\x7fELF\x02\x01", True),
        (b"\xcf\xfa\xed\xfe\x07", True),
        (b"MZ\x90\x00\x03", True),
        (b"\xca\xfe\xba\xbe\x00", True),
        (b"MZ is how this text begins\n", False),
        (b"#!/bin/sh\nexec go run .\n", False),
        (b"\x89PNG\r\n\x1a\n\x00", False),
        (b"", False),
    ],
)
def test_is_compiled(data: bytes, compiled: bool) -> None:
    assert is_compiled(data) is compiled


def test_only_compiled_files_leave_the_change(tmp_path: Path) -> None:
    root = repo(tmp_path / "p", tool=b"\x7fELF\x00old", src=b"a\n", gone=b"\x7fELF\x00")
    before = snapshot(root)
    (root / "tool").write_bytes(b"\x7fELF\x00new")  # committed by an earlier version
    (root / "new prog").write_bytes(b"\x7fELF\x00")
    (root / "src").write_text("b\n")
    (root / "gone").unlink()
    diff, files = tree_diff(root, before, snapshot(root))
    git(root, "checkout", "-q", "--", ".")
    (root / "new prog").unlink()

    diff, files, added, changed = without_compiled(root, diff, files)
    assert (added, changed) == (["new prog"], ["tool"])
    assert sorted((f["path"], f["change"]) for f in files) == [
        ("gone", "deleted"),
        ("src", "modified"),
    ]
    assert "new prog" not in diff and "tool" not in diff
    assert git(root, "status", "--porcelain").stdout == ""  # nothing here was touched
    assert without_compiled(root, diff, files) == (diff, files, [], [])
    assert without_compiled(root, "no diff", files) == ("no diff", files, [], [])


def test_ignored_files_by_their_exact_name(tmp_path: Path) -> None:
    root = repo(tmp_path / "p")
    (root / ".gitignore").write_text("*.log")  # no line end
    names = ["links", "a b", "x[1]*"]
    ignore_files(root, names)
    for n in [*names, "x1y"]:
        (root / n).write_text("x")
    (root / "api" / "links").mkdir(parents=True)
    (root / "api" / "links" / "store.go").write_text("package links\n")
    seen = git(root, "ls-files", "-o", "--exclude-standard").stdout.splitlines()
    assert seen == [".gitignore", "api/links/store.go", "x1y"]
    # A package of that name later is source, not the program.
    (root / "links").unlink()
    (root / "links").mkdir()
    (root / "links" / "store.go").write_text("package links\n")
    assert "links/store.go" in git(root, "ls-files", "-o", "--exclude-standard").stdout


def test_npm_unlocked() -> None:
    lock = json.dumps(
        {"packages": {"": {"dependencies": {"a": "^1"}, "devDependencies": {"b": "^2"}}}}
    )

    def ask(**manifest: dict[str, str]) -> list[str]:
        return npm_unlocked(json.dumps({"scripts": {"x": "y"}, **manifest}), lock)

    assert ask(dependencies={"a": "^1"}, devDependencies={"b": "^2"}) == []
    assert ask(devDependencies={"a": "^1"}) == []  # moved, and one is gone
    assert ask(dependencies={"a": "^3", "c": "*"}) == ["a ^3", "c *"]
    assert npm_unlocked('{"dependencies": {"a": "1"}}', '{"lockfileVersion": 1}') == []


def test_uv_packages() -> None:
    lock = """
[[package]]
name = "me"
version = "1"
source = { editable = "." }
[[package]]
name = "x"
version = "2"
source = { registry = "https://pypi.example" }
"""
    assert uv_packages(lock) == {"x 2"} and uv_packages("") == set()


def has_uv() -> bool:
    return sandbox.available() and bool(shutil.which("uv", path=sr.SetupConfig().path()))


@pytest.mark.skipif(not has_uv(), reason="needs bubblewrap and uv in the sandbox's PATH")
def test_uv_itself_renews_the_lock_without_a_network(tmp_path: Path) -> None:
    root = repo(tmp_path / "p")
    manifest = '[project]\nname = "p"\nversion = "1"\nrequires-python = ">=3.8"\n'
    (root / "pyproject.toml").write_text(manifest)

    def lock() -> str:
        res = sr.run_offline(UV_LOCK, root, sr.SetupConfig(), time.monotonic() + 60)
        if "interpreter" in res.output and res.status == "failed":
            pytest.skip("no Python for uv in the sandbox")
        assert res.status == "ok", res.output
        return (root / "uv.lock").read_text()

    assert "virtual" in lock()
    build = '[build-system]\nrequires = ["hatchling"]\nbuild-backend = "hatchling.build"\n'
    (root / "pyproject.toml").write_text(manifest + build)
    assert "editable" in lock()


@pytest.mark.skipif(not shutil.which("go"), reason="needs go")
def test_what_go_build_leaves_is_a_compiled_file(tmp_path: Path) -> None:
    root = repo(tmp_path / "p", **{"go.mod": b"module links\n", "main.go": b"package main\n"})
    (root / "main.go").write_text("package main\n\nfunc main() {}\n")
    env = {"PATH": "/usr/local/bin:/usr/bin:/bin", "HOME": str(tmp_path), "GOTOOLCHAIN": "local"}
    r = subprocess.run(
        ["go", "build", "./..."], cwd=root, env=env, capture_output=True, text=True, check=False
    )
    if r.returncode:
        pytest.skip(f"go cannot build here: {r.stderr[-200:]}")
    assert is_compiled((root / "links").read_bytes())

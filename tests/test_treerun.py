# SPDX-License-Identifier: AGPL-3.0-or-later
"""The run of a command that owns folders, without ``llm-gate add`` around it."""

from __future__ import annotations

import math
import shutil
from pathlib import Path
from typing import Any

import pytest
from test_cascade import _env, make_repo  # noqa: F401 — autouse fixture
from test_new_project import git

from llm_gate.agent import owned
from llm_gate.agent.setup_run import SetupConfig, SetupResult
from llm_gate.agent.treerun import TreeError, TreeRun


def test_a_write_elsewhere_is_taken_back_without_a_module(tmp_path: Path) -> None:
    root = make_repo(tmp_path / "p")
    (root / "gen.sh").write_text("true\n")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "the script")
    (root / "calc.py").write_text("not committed\n")
    (g,) = owned.parse([{"id": "g", "command": "sh gen.sh", "owns": ["out"]}])
    g.approved = True
    foreign = ["calc.py", "new/planted.txt"]

    def writes(step: Any, at: Path, *_a: Any, **_kw: Any) -> SetupResult:
        for name in ("out/a.txt", *foreign):
            (at / name).parent.mkdir(parents=True, exist_ok=True)
            (at / name).write_text("generated\n")
        return SetupResult(step.command, step.cwd, "ok", 0)

    def there() -> dict[str, bytes]:
        found = (p for p in root.rglob("*") if ".git" not in p.relative_to(root).parts)
        return {str(p): p.read_bytes() if p.is_file() else b"" for p in found}

    run = TreeRun(
        root,
        tmp_path / "guard",
        SetupConfig(sandbox=False),
        commit="HEAD",
        deadline=math.inf,
        runner=writes,
    )
    row: dict[str, Any] = {"status": "failed"}
    kept: list[Any] = []
    before = there()
    with pytest.raises(
        TreeError, match=r"outside its folders \(out/\): calc.py, new/planted.txt"
    ) as e:
        run.run(g, run.guard_for(g), row, after_agents=True, keep=kept.append)
    assert str(e.value).endswith("All that it did was thrown away")
    assert (row["status"], row["files"], kept, there()) == ("wrote elsewhere", 0, [], before)

    # A lock file: what a person can do. (A generator may not own one.)
    foreign[:] = [*(f"x{n}" for n in range(6)), "z/Cargo.lock"]
    with pytest.raises(TreeError) as lock:
        run.run(g, run.guard_for(g), row, after_agents=True, keep=kept.append)
    said = str(lock.value)
    for x in (
        "rewrote z/Cargo.lock",
        "package",
        "may not own",
        "locked",
        "by hand",
        "owner_review",
    ):
        assert x in said, said
    assert "owns_files" not in said and there() == before

    foreign.clear()
    run.run(g, run.guard_for(g), row, after_agents=True, keep=kept.append)
    assert (row["status"], row["files"], [*kept[0]]) == ("ok", 1, ["out/a.txt"])


def test_scratch_is_left_alone_and_leads_nowhere(tmp_path: Path) -> None:
    root = make_repo(tmp_path / "p")
    (root / "gen.sh").write_text("true\n")
    (root / ".gitignore").write_text("build/\n")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "the script")
    (g,) = owned.parse(
        [{"id": "g", "command": "sh gen.sh", "owns": ["out"], "scratch": ["new/build"]}]
    )
    g.approved = True
    build = root / "new/build"

    def writes(step: Any, at: Path, *_a: Any, **_kw: Any) -> SetupResult:
        build.mkdir(parents=True, exist_ok=True)
        (build / "a.o").write_text("built\n")
        (build / "same").hardlink_to(build / "a.o")
        (root / "new/planted").write_text("x")
        return SetupResult(step.command, step.cwd, "ok", 0)

    run = TreeRun(root, tmp_path / "guard", SetupConfig(sandbox=False), commit="HEAD", deadline=math.inf, runner=writes)  # fmt: skip
    row: dict[str, Any] = {"status": "failed"}
    with pytest.raises(TreeError, match="outside its folders .*: new/planted. All"):
        run.run(g, run.guard_for(g), row, after_agents=True, keep=lambda _c: None)
    assert sorted(p.name for p in (root / "new").rglob("*")) == ["a.o", "build", "same"]
    # A hard link to a file elsewhere is cut; the build's own ones are not copied.
    (build / "calc").hardlink_to(root / "calc.py")
    inode = (build / "a.o").stat().st_ino
    run.guard_for(g)
    assert (root / "calc.py").stat().st_nlink == 1 and (build / "a.o").stat().st_ino == inode
    shutil.rmtree(build)
    build.symlink_to(root)
    with pytest.raises(TreeError, match="new/build is a link"):
        run.may_own(g, None)
    build.unlink()
    run.may_own(g, None)
    (root / ".gitignore").write_text("")
    with pytest.raises(TreeError, match="git does not ignore it"):
        run.may_own(g, None)

# SPDX-License-Identifier: AGPL-3.0-or-later
"""The run of a command that owns folders, without ``llm-gate add`` around it."""

from __future__ import annotations

import math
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
    with pytest.raises(TreeError, match=r"outside its folders \(out/\): calc.py, new/planted.txt"):
        run.run(g, run.guard_for(g), row, after_agents=True, keep=kept.append)
    assert (row["status"], row["files"], kept, there()) == ("wrote elsewhere", 0, [], before)

    foreign.clear()
    run.run(g, run.guard_for(g), row, after_agents=True, keep=kept.append)
    assert (row["status"], row["files"], [*kept[0]]) == ("ok", 1, ["out/a.txt"])

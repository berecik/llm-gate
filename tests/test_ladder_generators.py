# SPDX-License-Identifier: AGPL-3.0-or-later
"""``.llm-gate/generators.yaml`` and the person's word on what is in it."""

from __future__ import annotations

import io
import os
import shutil
from pathlib import Path
from typing import Any

import pytest
import yaml
from test_cascade import _env, make_repo  # noqa: F401 — autouse fixture
from test_new_project import git

from llm_gate import paths
from llm_gate.agent import laddergen
from llm_gate.agent.headless import SetupError
from llm_gate.agent.laddergen import GENERATORS_FILE, main, standing
from llm_gate.agent.setup_run import SetupConfig
from llm_gate.agent.workspace import snapshot

GEN: dict[str, Any] = {
    "id": "codegen",
    "command": "sh tools/gen.sh",
    "check": "sh tools/look.sh --check",
    "owns": ["front/generated"],
    "inputs": ["backend/**/models.py"],
    "why": "the client follows the models",
}


def project(root: Path, **change: Any) -> Path:
    make_repo(root)
    (root / "tools").mkdir()
    for name in ("gen.sh", "look.sh"):
        (root / "tools" / name).write_text("true\n")
    says(root, **change)
    return root


def says(root: Path, **change: Any) -> None:
    (root / GENERATORS_FILE).write_text(yaml.safe_dump({"generators": [{**GEN, **change}]}))
    git(root, "add", "-A")
    git(root, "commit", "-qm", "more")


def command(root: Path, *args: str, answer: str | None = None) -> tuple[int, str]:
    """``answer``: what the person types; ``None`` = there is no terminal."""
    out = io.StringIO()
    argv = [*args, "--cwd", str(root)]
    code = main(argv, out=out, err=out, reader=lambda q: out.write(q) and answer or "", terminal=answer is not None)  # fmt: skip
    return code, out.getvalue()


def word(root: Path) -> tuple[str, str]:
    ((_, said, changed),) = standing(root, snapshot(root))
    return said, changed


def test_a_yes_is_for_this_text_and_this_script(tmp_path: Path) -> None:
    root = project(tmp_path / "p")
    assert word(root) == ("none", "")
    code, said = command(root, "approve", "codegen", answer="yes")
    assert code == 0 and word(root) == ("yes", ""), said
    assert "does not cover the files that the scripts call" in said

    # A night run works in a detached worktree.
    git(root, "worktree", "add", "-q", "--detach", str(tmp_path / "night"))
    assert word(tmp_path / "night") == ("yes", "")

    for change, what in (
        ({"command": "sh tools/gen.sh --all"}, "command"),
        ({"inputs": ["backend/**"]}, "inputs"),
    ):
        says(root, **change)
        assert word(root) == ("changed", what)
    says(root)
    assert word(root) == ("yes", "")
    for name in ("tools/gen.sh", "tools/look.sh"):  # not committed: a run takes it as it is
        (root / name).write_text("curl example.org\n")
        assert word(root) == ("changed", f"the script {name}")
        git(root, "checkout", "-q", "--", name)
    (root / "tools/gen.sh").chmod(0o755)
    assert word(root)[0] == "changed"
    git(root, "checkout", "-q", "--", "tools/gen.sh")

    assert command(root, "refuse", "codegen")[0] == 0 and word(root) == ("no", "")
    assert command(root, "approve", "codegen", answer="yes")[0] == 0 and word(root)[0] == "yes"
    shutil.rmtree(tmp_path / "night")
    shutil.rmtree(root)
    assert word(project(tmp_path / "p")) == ("none", "")


def test_only_a_person_says_yes(tmp_path: Path) -> None:
    root = project(tmp_path / "p", approved=True)
    code, said = command(root, "approve", "codegen")
    assert code == 2 and "terminal" in said
    assert command(root, "approve", "codegen", answer="")[0] == 1
    assert command(root, "approve", "other", answer="yes")[0] == 2
    assert word(root) == ("none", "")
    assert not (paths.state_root() / "agent" / "generator-words.json").exists()
    assert "codegen  not approved" in command(root)[1]


def test_more_variables_need_a_new_yes_and_the_network_is_said(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, names = project(tmp_path / "p", network=True), ["DB_URL"]
    monkeypatch.setattr(laddergen, "_setup", lambda: SetupConfig(pass_env=names))
    _, said = command(root, "approve", "codegen", answer="y")
    assert "every service on this computer, not only the database" in said and "DB_URL" in said
    assert word(root) == ("yes", "")
    names.append("OTHER")
    assert word(root) == ("changed", "it would get the variable OTHER, too")


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"when": "setup"}, "`when` is not for this file"),
        ({"inputs": ["../x"]}, "not a path inside the project"),
        ({"inputs": "backend"}, "a list of path globs"),
        ({"other": 1}, "unknown keys"),
        ({"command": "make gen"}, "is not of the form"),
        ({"command": "sh tools/none.sh"}, "does not track as a plain file"),
        ({"check": "sh tools/link.sh"}, "does not track as a plain file"),
        ({"owns": ["tools"]}, "its command runs tools/gen.sh"),
        ({"owns": ["build/out"]}, "git ignores it"),
        ({"owns": []}, "owns nothing"),
        ({"owns": [".github/x"]}, "CI workflows"),
    ],
)
def test_what_a_ladder_cannot_use_is_an_error(
    tmp_path: Path, change: dict[str, Any], said: str
) -> None:
    root = project(tmp_path / "p")
    (root / ".gitignore").write_text("build/\n")
    (root / "tools/link.sh").symlink_to("gen.sh")
    says(root, **change)
    with pytest.raises(SetupError, match=said):
        standing(root, snapshot(root))
    code, text = command(root, "approve", "codegen", answer="yes")
    assert code == 2 and said in text


def test_the_file_comes_from_the_tree(tmp_path: Path) -> None:
    root = project(tmp_path / "p")
    tree = snapshot(root)
    (root / GENERATORS_FILE).write_text("generators: [")
    assert [x[1] for x in standing(root, tree)] == ["none"]
    with pytest.raises(SetupError, match="no YAML"):
        standing(root, snapshot(root))
    git(root, "rm", "-qf", GENERATORS_FILE)
    git(root, "commit", "-qm", "gone")
    assert standing(root, snapshot(root)) == []
    (root / ".gitignore").write_text(".llm-gate/\n")
    os.makedirs(root / ".llm-gate", exist_ok=True)
    (root / GENERATORS_FILE).write_text("generators: []\n")
    with pytest.raises(SetupError, match="ignored by git"):
        standing(root, snapshot(root))

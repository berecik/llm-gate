# SPDX-License-Identifier: AGPL-3.0-or-later
"""What is installed in a project is linked into the worktrees of its runs, git does not
show the links there, and an interpreter that the sandbox cannot reach is named."""

from __future__ import annotations

import subprocess
from pathlib import Path

import pytest
from agent_fake import FakeModel, text, tools
from test_cascade import FIX, _env, by_model, cascade, make_repo  # noqa: F401 — autouse fixture

from llm_gate.agent import setup_run as sr
from llm_gate.agent.settings import GateConfigError, Settings, agent_config
from llm_gate.agent.workspace import Worktree, git


def project(root: Path, ignore: str = ".venv/\nnode_modules/\n") -> Path:
    repo = make_repo(root, checks="ls .venv/bin/python web/node_modules/left")
    (repo / ".gitignore").write_text(ignore)
    (repo / "web").mkdir()
    (repo / "web" / "package.json").write_text("{}")
    (repo / "web" / "node_modules" / "left").mkdir(parents=True)
    bin_ = repo / ".venv" / "bin"
    bin_.mkdir(parents=True)
    (bin_ / "python").write_text("#!/bin/sh\n")
    (bin_ / "python").chmod(0o755)
    return repo


def test_the_cascade_links_what_is_installed(tmp_path: Path) -> None:
    repo = project(tmp_path / "proj")
    status = ("bash", {"command": "git status --short"})
    with FakeModel(by_model(gate_code_fast=[tools(FIX, status), text("Fixed.")])) as fake:
        run = cascade(fake, repo, tmp_path, checks_baseline=True, fix_baseline=False)
        run.worktree_link = None  # by the settings: auto
        res = run.run("fix add").data
        said = [m["content"] for m in fake.bodies[-1]["messages"]]
    assert res["status"] == "ok", res["error"]
    assert [f["path"] for f in res["files_changed"]] == ["calc.py"] and res["notices"] == []
    # neither the system prompt nor git itself speaks of the links
    assert "M calc.py" in said[-1] and "venv" not in said[-1] + said[0]
    assert "node_modules" not in said[-1]
    assert (repo / ".venv/bin/python").exists() and (repo / "web/node_modules/left").is_dir()


def test_the_owners_own_ignore_rules_stay(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    repo = project(tmp_path / "proj")
    (tmp_path / "own").write_text("*.swp")
    (tmp_path / "gitconfig").write_text(f"[core]\n\texcludesFile = {tmp_path / 'own'}\n")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", str(tmp_path / "gitconfig"))
    exclude = repo / ".git" / "info" / "exclude"
    before = exclude.read_text() if exclude.exists() else ""
    wt = Worktree.create(repo, "one", [".venv"])
    (wt.path / "x.swp").write_text("")
    (wt.path / "new.py").write_text("")
    assert git(wt.path, "status", "--short").stdout.split() == ["??", "new.py"]
    assert (exclude.read_text() if exclude.exists() else "") == before and wt.moved() == ""
    wt.remove()
    assert not list((repo / ".git").rglob("llm-gate-ignore"))
    # A file that the repository names itself counts: the links are then shown there.
    git(repo, "config", "core.excludesFile", str(tmp_path / "own"))
    wt = Worktree.create(repo, "two", [".venv"])
    assert ".venv" in git(wt.path, "status", "--short").stdout
    assert wt.diff()[1] == []
    wt.remove()


def test_what_auto_leaves_out(tmp_path: Path) -> None:
    repo = project(tmp_path / "proj", ".venv/\nnode_modules/\nbuild/\n")
    assert sr.worktree_links(repo, None) == ([".venv", "web/node_modules"], [])
    (repo / "build" / "app" / "node_modules").mkdir(parents=True)  # below an ignored folder
    other = repo / "other"
    (other / "node_modules").mkdir(parents=True)
    subprocess.run(["git", "init", "-q", str(other)], check=True)
    (other / "a.js").write_text("")
    site = repo / ".venv" / "lib" / "python3.12" / "site-packages"
    site.mkdir(parents=True)
    (site / "_own.pth").write_text(f"{repo}/src\n")
    links, said = sr.worktree_links(repo, None)
    assert links == ["web/node_modules"]
    assert len(said) == 1 and said[0].startswith(".venv is not in the worktree")
    assert sr.worktree_links(repo, [".venv"]) == ([".venv"], [])  # the owner's word
    assert sr.worktree_links(repo, []) == ([], [])
    assert sr.worktree_links(tmp_path, None) == ([], [])  # no repository


def test_the_setting() -> None:
    cfg = agent_config()
    assert Settings.from_config(cfg).worktree_link is None
    for given, read in (([], []), (None, []), ([".venv"], [".venv"]), ("auto", None)):
        cfg["worktree"] = {"link": given}
        assert Settings.from_config(cfg).worktree_link == read
    cfg["worktree"] = {"link": ".venv"}
    with pytest.raises(GateConfigError, match="worktree.link"):
        Settings.from_config(cfg)


# -- the interpreter of an environment ---------------------------------------------------------


@pytest.fixture
def uv_venv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    """A project whose environment was made from a Python in the home folder, and the
    folder with the Pythons."""
    home = tmp_path / "home"
    pythons = home / ".local" / "share" / "uv" / "python"
    real = pythons / "cpython-3.12.5" / "bin"
    real.mkdir(parents=True)
    (real / "python3.12").write_text("")
    root = home / "proj"
    (root / ".venv" / "bin").mkdir(parents=True)
    (root / ".venv" / "bin" / "python").symlink_to(real / "python3.12")
    monkeypatch.setenv("HOME", str(home))
    return root, pythons


@pytest.mark.parametrize("backend", ["sandbox-exec", "bwrap"])
def test_a_python_that_the_sandbox_cannot_read(
    uv_venv: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch, backend: str
) -> None:
    root, pythons = uv_venv
    monkeypatch.setattr(sr, "sandbox_backend", lambda: backend)
    why = sr.interpreter_problem(root, sr.SetupConfig())
    assert why.startswith(".venv/bin/python leads to ") and "new.setup.tool_dirs" in why
    assert f"add {pythons / 'cpython-3.12.5'} to" in why
    opened = sr.SetupConfig(tool_dirs=[str(pythons / "cpython-3.12.5")])
    assert sr.interpreter_problem(root, opened) == ""
    assert sr.interpreter_problem(root, sr.SetupConfig(sandbox=False)) == ""
    # uv leads there through a link of its own, which must be readable, too.
    (pythons / "cpython-3.12").symlink_to(pythons / "cpython-3.12.5")
    python = root / ".venv" / "bin" / "python"
    python.unlink()
    python.symlink_to(pythons / "cpython-3.12" / "bin" / "python3.12")
    assert f"add {pythons} to" in sr.interpreter_problem(root, opened)
    assert sr.interpreter_problem(root, sr.SetupConfig(tool_dirs=[str(pythons)])) == ""


def test_a_python_beside_the_home_folder_is_not_opened_for_it(
    uv_venv: tuple[Path, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    root, _ = uv_venv
    monkeypatch.setattr(sr, "sandbox_backend", lambda: "sandbox-exec")
    (Path.home() / "bin").mkdir()
    (Path.home() / "bin" / "python").write_text("")
    python = root / ".venv" / "bin" / "python"
    python.unlink()
    python.symlink_to(Path.home() / "bin" / "python")
    why = sr.interpreter_problem(root, sr.SetupConfig())
    assert why and "tool_dirs" not in why  # that would open the whole home folder


def test_a_python_of_the_system_is_fine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / ".venv" / "bin").mkdir(parents=True)
    (tmp_path / ".venv" / "bin" / "python").symlink_to("/usr/bin/env")
    for backend in ("sandbox-exec", "bwrap", ""):
        monkeypatch.setattr(sr, "sandbox_backend", lambda b=backend: b)
        assert sr.interpreter_problem(tmp_path, sr.SetupConfig()) == ""

# SPDX-License-Identifier: AGPL-3.0-or-later
"""What is installed in a project is linked into the worktrees of its runs, git does not
show the links there, and an interpreter that the sandbox cannot reach is named."""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
import yaml
from agent_fake import FakeModel, text, tools
from test_cascade import (
    FIX,
    _env,  # noqa: F401 — autouse fixture
    by_model,
    cascade,
    make_repo,
    settings_for,
)

from llm_gate.agent import cli, contained, jobs
from llm_gate.agent import setup_run as sr
from llm_gate.agent.checks import Check, run_check
from llm_gate.agent.job_cli import main as job_main
from llm_gate.agent.permissions import Policy
from llm_gate.agent.settings import GateConfigError, Settings, agent_config
from llm_gate.agent.webtools import WebJob
from llm_gate.agent.workspace import WorkspaceError, Worktree, git
from llm_gate.config import PACKAGE_DEFAULTS
from llm_gate.eval import sandbox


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


# -- --link: another choice for one run --------------------------------------------------------

RUNS = {"cascade": ["--cascade"], "ladder": ["--ladder"], "plain run": ["--worktree"]}
Run = Callable[..., tuple[dict[str, Any], set[str]]]


@pytest.fixture
def two_envs(tmp_path: Path) -> Path:
    """A project with ``.venv`` and ``sub/.venv`` whose only check fails."""
    repo = make_repo(tmp_path / "proj", checks="ls sub/.venv/missing")
    (repo / ".gitignore").write_text(".venv/\n")
    (repo / "sub").mkdir()
    (repo / "sub" / "a.py").write_text("")
    for env in (repo / ".venv", repo / "sub" / ".venv"):
        env.mkdir()
        (env / "marker").write_text("")
    return repo


@pytest.fixture
def run(
    two_envs: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> Iterator[Run]:
    """``run(setting, *options)``: the command line with ``worktree.link`` set so; its JSON
    result and which of the two environments its worktree had."""
    site = tmp_path / "site"
    site.mkdir()
    monkeypatch.setenv("LLM_GATE_CONFIG_ROOT", f"{PACKAGE_DEFAULTS}{os.pathsep}{site}")
    create = Worktree.create
    had: set[str] = set()

    def watched(*args: Any, **kw: Any) -> Worktree:
        wt = create(*args, **kw)
        had.update(e for e in (".venv", "sub/.venv") if (wt.path / e / "marker").exists())
        return wt

    monkeypatch.setattr(Worktree, "create", watched)

    def go(setting: Any, *options: str) -> tuple[dict[str, Any], set[str]]:
        config = {"worktree": {"link": setting}, "gate_wait_s": 0}
        (site / "agent.yaml").write_text(yaml.safe_dump(config))
        had.clear()
        cli.main(["-C", str(two_envs), "-p", "x", "--output", "json", *options])
        return json.loads(capsys.readouterr().out), set(had)

    with FakeModel(lambda body, idx: text("Done.")) as fake:
        monkeypatch.setenv("LLM_GATE_URL", fake.url)
        yield go


def test_a_configured_list_links_only_what_it_names(run: Run) -> None:
    assert run([".venv"], "--cascade")[1] == {".venv"}


@pytest.mark.parametrize("how", RUNS.values(), ids=RUNS)
def test_link_auto_replaces_a_configured_list(run: Run, how: list[str]) -> None:
    assert run([".venv"], *how, "--link", "auto")[1] == {".venv", "sub/.venv"}


@pytest.mark.parametrize("how", RUNS.values(), ids=RUNS)
def test_a_folder_given_with_link_is_the_only_one_linked(run: Run, how: list[str]) -> None:
    assert run([".venv"], *how, "--link", "sub/.venv/")[1] == {"sub/.venv"}


@pytest.mark.parametrize("how", RUNS.values(), ids=RUNS)
def test_link_none_links_nothing_where_the_setting_is_auto(run: Run, how: list[str]) -> None:
    assert run("auto", *how, "--link", "none")[1] == set()


def test_link_can_be_given_for_several_folders(run: Run) -> None:
    given = ("--link", ".venv", "--link", "sub/.venv")
    assert run([], "--cascade", *given)[1] == {".venv", "sub/.venv"}


@pytest.mark.parametrize(
    ("given", "why"),
    [
        (["auto", ".venv"], "stands alone"),
        ([".venv", "none"], "stands alone"),
        (["auto", "auto"], "stands alone"),
        (["/opt/env"], "not a folder below the project's root"),
        (["sub/../.venv"], "not a folder below the project's root"),
        (["."], "not a folder below the project's root"),
        ([""], "not a folder below the project's root"),
        ([".git/hooks"], "not a folder below the project's root"),
        (["out/.venv"], "leads out of the project"),
        (["api/.venv"], "there is no such folder"),
    ],
)
def test_a_link_that_cannot_be_meant_is_refused(
    two_envs: Path, tmp_path: Path, given: list[str], why: str
) -> None:
    (tmp_path / "elsewhere" / ".venv").mkdir(parents=True)
    (two_envs / "out").symlink_to(tmp_path / "elsewhere")
    with pytest.raises(WorkspaceError, match=f"^--link: .*{why}"):
        sr.links_given(two_envs, given)


@pytest.mark.parametrize("how", RUNS.values(), ids=RUNS)
def test_a_wrong_link_is_a_usage_error(run: Run, how: list[str]) -> None:
    res, _ = run("auto", *how, "--link", "auto", "--link", ".venv")
    assert (res["stop_reason"], res["exit_code"]) == ("usage", 2)
    assert res["error"] == "--link: auto and .venv: auto or none stands alone"


def test_a_linked_environment_may_itself_be_a_link(two_envs: Path, tmp_path: Path) -> None:
    (tmp_path / "env").mkdir()
    (two_envs / "sub" / "venv").symlink_to(tmp_path / "env")
    assert sr.links_given(two_envs, ["sub/venv"]) == ["sub/venv"]


def test_link_needs_a_run_in_a_worktree(run: Run) -> None:
    res, _ = run("auto", "--link", "auto")
    assert res["exit_code"] == 2 and "--link needs a run in a worktree" in res["error"]


def test_a_job_starts_with_the_link_option(
    run: Run, two_envs: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    kept: list[Any] = []
    monkeypatch.setattr(jobs, "_spawn", lambda job, alive: kept.append(job.data["options"]))
    run([".venv"], "--background", "--link", "sub/.venv")
    assert job_main(["start", "-C", str(two_envs), "--link", "sub/.venv", "--", "x"]) == 0
    assert [jobs._run_for(two_envs, o, 0.0).worktree_link for o in kept] == [["sub/.venv"]] * 2


def test_a_job_with_a_wrong_link_does_not_start(run: Run) -> None:
    res, _ = run("auto", "--background", "--link", "/opt/env")
    assert res["exit_code"] == 2 and res["error"].startswith("--link")


# -- the hint after a failed baseline ----------------------------------------------------------

HINT = (
    "installed but not linked into the worktree: sub/.venv, because worktree.link in agent.yaml "
    "names a list; --link auto links what is installed for this run"
)


@pytest.mark.parametrize("how", ["--cascade", "--ladder"])
def test_a_failed_baseline_names_what_the_configured_list_leaves_out(run: Run, how: str) -> None:
    res, _ = run([".venv"], how)
    assert res["stop_reason"] == "baseline_failed"
    assert res["notices"] == [HINT] and res["error"].endswith(HINT)


@pytest.mark.parametrize("how", ["--cascade", "--ladder"])
@pytest.mark.parametrize(
    ("setting", "options"),
    [
        ("auto", []),
        ([".venv", "sub/.venv"], []),
        ([".venv"], ["--link", "auto"]),
        ([".venv"], ["--link", ".venv"]),
        ([".venv"], ["--link", "none"]),
    ],
    ids=["auto", "a list with all", "--link auto", "--link FOLDER", "--link none"],
)
def test_a_failed_baseline_has_no_hint(
    run: Run, how: str, setting: Any, options: list[str]
) -> None:
    res, _ = run(setting, how, *options)
    assert res["stop_reason"] == "baseline_failed"
    assert res["notices"] == [] and "--link" not in res["error"]


def test_a_run_that_does_not_stop_at_its_baseline_has_no_hint(run: Run) -> None:
    res, _ = run([".venv"], "--cascade", "--fix-baseline", "--local-only")
    assert res["stop_reason"] != "baseline_failed"
    assert not any("--link" in n for n in res["notices"])


# -- folders that the project names ------------------------------------------------------------


NAMES = ".llm-gate/links.yaml"


@pytest.fixture
def named(two_envs: Path) -> Path:
    """``two_envs`` with a build that git ignores, named in the project's file."""
    (two_envs / ".gitignore").write_text(".venv/\nbuilt/\n")
    (two_envs / "sub" / "built").mkdir()
    (two_envs / "sub" / "built" / "x.js").write_text("as built\n")
    (two_envs / "kept").mkdir()
    (two_envs / "kept" / "a.py").write_text("")
    git(two_envs, "add", "kept/a.py")
    name(two_envs, "sub/built")
    return two_envs


def name(repo: Path, *folders: str) -> None:
    (repo / ".llm-gate").mkdir(exist_ok=True)
    (repo / NAMES).write_text(yaml.safe_dump({"links": list(folders)}))


@pytest.mark.parametrize("how", RUNS.values(), ids=RUNS)
def test_a_named_folder_is_linked_beside_what_is_installed(
    run: Run, named: Path, monkeypatch: pytest.MonkeyPatch, how: list[str]
) -> None:
    seen: list[list[str]] = []
    create = Worktree.create

    def watched(*args: Any, **kw: Any) -> Worktree:
        wt = create(*args, **kw)
        seen.append(wt.linked)
        assert (wt.path / "sub/built/x.js").read_text() == "as built\n"
        assert "built" not in git(wt.path, "status", "--short").stdout
        return wt

    monkeypatch.setattr(Worktree, "create", watched)
    run("auto", *how)
    assert seen[0] == [".venv", "sub/.venv", "sub/built"]


@pytest.mark.parametrize("given", [["--link", ".venv"], ["--link", "none"]], ids=["list", "none"])
def test_a_choice_for_one_run_leaves_the_named_folders_out(named: Path, given: list[str]) -> None:
    wanted = sr.links_wanted(sr.links_given(named, given[1:]), None)
    assert "sub/built" not in sr.worktree_links(named, wanted)[0]


def test_an_agent_cannot_write_into_a_named_folder(named: Path) -> None:
    wt = Worktree.create(named, "one", sr.worktree_links(named, None)[0])
    rules = Policy.load(wt.path, agent_config()["permissions"], Path("/none"), links=wt.targets)
    file = wt.path / "sub" / "built" / "x.js"
    assert (rules.check_read(file).verdict, rules.check_write(file).verdict) == ("allow", "deny")
    wt.remove()
    assert (named / "sub/built/x.js").read_text() == "as built\n"


@pytest.mark.skipif(not sandbox.available(), reason="bubblewrap is not installed")
def test_a_program_in_the_box_cannot_write_into_a_named_folder(named: Path) -> None:
    wt = Worktree.create(named, "one", sr.worktree_links(named, None)[0])
    rules = Policy.load(wt.path, agent_config()["permissions"], Path("/none"), links=wt.targets)
    contained.attach(rules, settings_for("http://127.0.0.1:9"), named, "contained", WebJob())
    rules.grant("bash", "sh *")
    (wt.path / "w.sh").write_text("cat sub/built/x.js; echo changed > sub/built/x.js")
    r = run_check(Check("w", "sh w.sh"), wt.path, rules)
    wt.remove()
    assert "as built" in r.output and "Read-only file system" in r.output, r.output
    assert (named / "sub/built/x.js").read_text() == "as built\n"


@pytest.mark.parametrize(
    ("folder", "why"),
    [
        ("/opt/built", "not a folder below the project's root"),
        ("sub/../sub/built", "not a folder below the project's root"),
        (".", "not a folder below the project's root"),
        (".git/hooks", "not a folder below the project's root"),
        (".llm-gate/built", "not a folder below the project's root"),
        ("linked", "is a link"),
        ("out/built", "out is a link"),
        ("kept", "git tracks files in it"),
        ("new", "git does not ignore"),
        ("sub/built/x.js", "is no folder"),
        ("private", "private/.env, a file for secrets"),
    ],
)
def test_a_folder_that_may_not_be_named_is_refused(
    named: Path, tmp_path: Path, folder: str, why: str
) -> None:
    (named / ".gitignore").write_text("built/\nlinked\nout\nprivate/\n")
    for d in (tmp_path / "elsewhere" / "built", named / "new", named / "private"):
        d.mkdir(parents=True)
    (named / "new" / "a.js").write_text("")
    (named / "private" / ".env").write_text("")
    (named / "linked").symlink_to(named / "sub" / "built")
    (named / "out").symlink_to(tmp_path / "elsewhere")
    name(named, folder)
    with pytest.raises(WorkspaceError) as exc:
        sr.worktree_links(named, None)
    assert str(exc.value).startswith(NAMES) and why in str(exc.value)


@pytest.mark.parametrize(
    ("content", "why"),
    [
        ("links: built", "a list of folders"),
        ("links: [1]", "a list of folders"),
        ("- built", "a mapping with the key links"),
        ("link: [built]", "unknown keys: link"),
        ("links: [", "no YAML"),
    ],
)
def test_a_file_of_names_that_cannot_be_read_is_refused(
    named: Path, content: str, why: str
) -> None:
    (named / NAMES).write_text(content)
    with pytest.raises(WorkspaceError, match=why):
        sr.worktree_links(named, None)


def test_a_file_of_names_behind_a_link_is_refused(named: Path, tmp_path: Path) -> None:
    (named / NAMES).rename(tmp_path / "links.yaml")
    (named / NAMES).symlink_to(tmp_path / "links.yaml")
    with pytest.raises(WorkspaceError, match="regular file"):
        sr.worktree_links(named, None)


@pytest.mark.parametrize("how", RUNS.values(), ids=RUNS)
def test_a_refused_name_stops_the_run_with_its_reason(
    run: Run, named: Path, how: list[str]
) -> None:
    name(named, "kept")
    res, had = run("auto", *how)
    assert res["exit_code"] != 0 and res["error"].startswith(f"{NAMES}: 'kept'") and not had


def test_a_named_folder_that_is_missing_is_a_notice(named: Path) -> None:
    name(named, "sub/built", "web/built")
    links, (said,) = sr.worktree_links(named, None)
    assert "sub/built" in links and "web/built" not in links
    assert said.startswith("web/built is not in the worktree") and NAMES in said


def test_a_folder_whose_own_ignore_file_hides_all_of_it_can_be_named(named: Path) -> None:
    """As some builds leave it: nothing in the project's file, `*` in the folder's own."""
    (named / "pkg").mkdir()
    (named / "pkg" / ".gitignore").write_text("*\n")
    name(named, "pkg")
    assert "pkg" in sr.worktree_links(named, None)[0]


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

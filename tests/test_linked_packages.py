# SPDX-License-Identifier: AGPL-3.0-or-later
"""A task's worktree has only links to what is installed in the project. A task that wrote
through one is not taken, and the person hears which folder it was."""

from __future__ import annotations

import os
import shutil
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, tools
from test_cascade import GOOD, _env, make_repo  # noqa: F401 — autouse fixture
from test_ladder import ladder, rules, split, statuses, task, write

from llm_gate.agent import ladder as ladder_module
from llm_gate.agent import setup_run as sr
from llm_gate.agent.cascade import NO_CHANGE_CLASS
from llm_gate.agent.checks import Check, run_check
from llm_gate.agent.linkmarks import changed, marks
from llm_gate.agent.permissions import Policy, RuleSet
from llm_gate.agent.settings import Settings, agent_config
from llm_gate.agent.spec import SetupStep
from llm_gate.agent.tools import ToolContext, all_tools
from llm_gate.eval import sandbox


def put(p: Path, content: str = "x\n") -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)


def same_size(at: Path) -> None:
    put(at / "left/lib/index.js", "y\n")


def reinstalled(at: Path) -> None:
    """As an installer does it: the same bytes and times in a new file."""
    old = at / "left/lib/index.js"
    times = old.stat()
    put(at / "new.js")
    os.utime(at / "new.js", ns=(times.st_atime_ns, times.st_mtime_ns))
    os.replace(at / "new.js", old)


@pytest.mark.parametrize(
    ("change", "said"),
    [
        (same_size, ["packages (left)"]),
        (reinstalled, ["packages (left)"]),
        (lambda at: put(at / "right/index.js"), ["packages (right)"]),
        (lambda at: (at / "left/lib/index.js").unlink(), ["packages (left)"]),
        (lambda at: os.rename(at, at.with_name("away")), ["packages (it is gone)"]),
        # what a tool can make again
        (lambda at: put(at / ".vite-temp/x.mjs"), []),
        (lambda at: put(at / "left/node_modules/.cache/x"), []),
        (lambda at: put(at / "left/__pycache__/a.pyc"), []),
        (lambda at: (at / "left/lib/index.js").read_text(), []),
    ],
)
def test_what_counts_as_a_change(
    tmp_path: Path, change: Callable[[Path], Any], said: list[str]
) -> None:
    at = tmp_path / "packages"
    put(at / "left/lib/index.js")
    before = marks({"packages": at})
    change(at)
    assert changed(before, marks({"packages": at})) == said


def test_folders_that_a_build_writes_all_the_time(tmp_path: Path) -> None:
    dart, target = tmp_path / ".dart_tool", tmp_path / "target"
    put(dart / "package_config.json")
    put(target / "CACHEDIR.TAG")
    links = {".dart_tool": dart, "target": target}
    before = marks(links)
    put(dart / "test/kernel.dill")
    put(target / "debug/x.o")
    assert changed(before, marks(links)) == []
    put(dart / "package_config.json", "other\n")
    assert changed(before, marks(links)) == [".dart_tool (package_config.json)"]


def project(tmp_path: Path) -> Path:
    repo = make_repo(tmp_path / "proj", GOOD)
    put(repo / ".gitignore", "node_modules/\n")
    put(repo / "web/package.json", "{}")
    put(repo / "web/node_modules/left/index.js")
    put(repo / "poison.sh", "echo y > web/node_modules/left/index.js\necho a > a.txt\n")
    put(
        repo / "cache.sh",
        "mkdir -p web/node_modules/.vite-temp\necho y > web/node_modules/.vite-temp/x\n"
        "echo b > b.txt\n",
    )
    return repo


def test_a_task_that_writes_into_the_packages_is_not_taken(tmp_path: Path) -> None:
    repo = project(tmp_path)
    script = rules(
        ("DO-a", tools(("bash", {"command": "sh poison.sh"}))),
        ("DO-b", tools(("bash", {"command": "sh cache.sh"}))),
    )
    allow = ("bash:sh poison.sh", "bash:sh cache.sh")
    with FakeModel(script) as fake:
        plan = split(task("a"), task("b"), task("c", depends_on=["a"]))
        lad = ladder(
            fake, repo, tmp_path, top=[plan], link=["web/node_modules"], allow=allow, max_repairs=1
        )
        res = lad.run("job").data
    assert statuses(res) == {"a": "failed", "b": "ok", "c": "skipped"}, res["error"]
    a, b, _ = res["tasks"]
    assert (a["no_change_class"], a["attempts"]) == ("links_changed", 1)
    assert a["links_changed"] == ["web/node_modules (left)"] and "a.txt" in a["diff"]
    assert "web/node_modules (left)" in a["error"] and "links_changed" not in b
    assert [f["path"] for f in res["files_changed"]] == ["b.txt"]
    assert [n for n in res["notices"] if "web/node_modules (left)" in n and "task a" in n]


@pytest.mark.parametrize("green", [True, False])
def test_the_folders_come_before_size_and_proof(tmp_path: Path, green: bool) -> None:
    """Nothing of such a task is taken. Where its own check was green there was nothing to take."""
    repo = project(tmp_path)
    put(
        repo / "own.sh",
        f"echo z >> web/node_modules/left/index.js\n{'true' if green else 'test -f a.txt'}\n",
    )
    own = task("a", check={"command": "sh own.sh"}, reproduce=True)
    with FakeModel(rules(("DO-a", write("a.txt", "a\nb\n")))) as fake:
        allow = ("bash:sh own.sh",)
        links = ["web/node_modules"]
        lad = ladder(fake, repo, tmp_path, link=links, allow=allow, max_task_lines=1)
        lad.tasks = ladder_module.read_tasks([own], 1)
        res = lad.run("").data
    (a,) = res["tasks"]
    want = ("no_change", "already_green", 0) if green else ("failed", "links_changed", 1)
    assert (a["status"], a["no_change_class"], a["attempts"]) == want, res["error"]
    assert "proof" not in a and [n for n in res["notices"] if "node_modules (left)" in n]


@pytest.mark.skipif(not sandbox.available(), reason="bubblewrap is not installed")
@pytest.mark.parametrize(("local_only", "looked"), [(True, False), (False, True)])
def test_the_sandbox_needs_no_mark_unless_claude_may_run_the_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, local_only: bool, looked: bool
) -> None:
    """Commands of a worker have the folders read-only there; Claude's, at level 2, run outside."""
    repo = project(tmp_path)
    seen: list[list[str]] = []

    def watched(links: Any) -> Any:
        seen.append(list(links))
        return marks(links)

    monkeypatch.setattr(ladder_module, "marks", watched)
    with FakeModel(rules(("DO-a", write("a.txt", "a\n")))) as fake:
        lad = ladder(fake, repo, tmp_path, link=["web/node_modules"], local_only=local_only)
        lad.worker.commands = "contained"
        lad.tasks = ladder_module.read_tasks([task("a")], 1)
        res = lad.run("").data
    assert statuses(res) == {"a": "ok"}, res["error"]
    assert seen == [["web/node_modules"] if looked else []] * 2


def test_the_class_has_words_and_stands_in_the_docs() -> None:
    assert "links_changed" in NO_CHANGE_CLASS
    doc = (Path(__file__).parents[1] / "docs" / "LADDER.md").read_text(encoding="utf-8")
    assert "| `links_changed` |" in doc


# -- uv may not install what is missing, behind the back of the worker ----------------------------

SAYS = "echo sync=${UV_NO_SYNC:-may}"


@pytest.mark.parametrize("links", [{}, {".venv": Path("/opt/venv")}], ids=["own", "linked"])
def test_uv_installs_nothing_through_a_link(
    tmp_path: Path, links: dict[str, Path], monkeypatch: pytest.MonkeyPatch
) -> None:
    """At the command level `rules`: a worker's line and a check."""
    monkeypatch.delenv("UV_NO_SYNC", raising=False)
    s = Settings.from_config(agent_config())
    policy = Policy(tmp_path, base=RuleSet.of(s.permissions), links=links)
    want = "sync=1" if links else "sync=may"
    ctx = ToolContext(tmp_path, policy, s)
    assert want in all_tools()["bash"].run({"command": SAYS}, ctx).text
    assert run_check(Check("x", SAYS), tmp_path, policy).output == want


@pytest.mark.parametrize("network", [True, False])
def test_a_generator_syncs_nothing_and_the_setup_does(tmp_path: Path, network: bool) -> None:
    def told(**kw: Any) -> bool:
        argv = sr.sandbox_argv(tmp_path, tmp_path, "x", sr.SetupConfig(), network=network, **kw)
        return "UV_NO_SYNC" in argv

    assert told(ro=[tmp_path / "venv"]) and not told()


@pytest.mark.skipif(not (sandbox.available() and shutil.which("uv")), reason="needs bwrap and uv")
def test_uv_run_starts_in_the_sandbox_of_a_generator(tmp_path: Path) -> None:
    """With a cache that it may only read, and a package in the manifest that is nowhere."""
    root, venv = tmp_path / "p", tmp_path / "main" / ".venv"
    root.mkdir()
    (venv / "bin").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("home = /usr/bin\n")
    (venv / "bin/python").symlink_to("/usr/bin/python3")
    (root / ".venv").symlink_to(venv)
    head = '[project]\nname = "p"\nversion = "0"\ndependencies = ["gone"]\n'
    (root / "pyproject.toml").write_text(f'{head}[tool.uv.sources]\ngone = {{path = "../gone"}}\n')
    for line, said in (("print(6 * 7)", "42"), ("import gone", "No module named 'gone'")):
        step, until = SetupStep(f'uv run python -c "{line}"'), time.monotonic() + 60
        cfg = sr.SetupConfig()
        r = sr.run_step(step, root, cfg, until, network=False, ro=[venv], after_agents=True)
        assert said in r.output, r.output


def test_a_formatter_syncs_nothing_and_the_lock_step_may(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sr, "sandbox_backend", lambda: "bwrap")
    seen: list[Any] = []
    monkeypatch.setattr(sr, "_execute", lambda _step, _cwd, argv, *_a: seen.append(argv))
    for kw in ({}, {"linked": True}):
        sr.run_offline("x", tmp_path, sr.SetupConfig(), 0, ro=[tmp_path], **kw)
    assert ["UV_NO_SYNC" in argv for argv in seen] == [False, True]

# SPDX-License-Identifier: AGPL-3.0-or-later
"""``move``, ``copy``, ``mkdir`` and ``delete`` of folders: what they do, what they
refuse, and that the diff of a run stays right, in a git repository and outside one."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from llm_gate.agent.cloud import stays_inside
from llm_gate.agent.permissions import Decision, Policy, RuleSet
from llm_gate.agent.settings import Settings, agent_config
from llm_gate.agent.tools import (
    ToolContext,
    ToolError,
    ToolResult,
    all_tools,
    missing_required,
    normalise_args,
    resolve_tool,
)
from llm_gate.agent.workspace import Tracker

TOOLS = all_tools()


@pytest.fixture
def ctx(tmp_path: Path) -> ToolContext:
    root = tmp_path / "proj"
    for name in ("pkg/a.py", "pkg/sub/b.py", "README.md", "acceptance/x.py", "conf/.env"):
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(f"{name}\n")
    s = Settings.from_config(agent_config())
    return ToolContext(root, Policy(root, base=RuleSet.of(s.permissions)), s)


def check(ctx: ToolContext, name: str, **args: Any) -> Decision:
    fn = TOOLS[name].check
    assert fn is not None
    try:
        return fn(normalise_args(args), ctx)
    except ToolError:
        return Decision("allow")  # as the loop does: the tool then says it itself


def call(ctx: ToolContext, name: str, **args: Any) -> ToolResult:
    d = check(ctx, name, **args)
    if not d.allowed:
        return ToolResult(f"{d.verdict}: {d.reason}", ok=False)
    try:
        return TOOLS[name].run(normalise_args(args), ctx)
    except ToolError as exc:
        return ToolResult(f"Error: {exc}", ok=False)


def files(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if not p.is_dir()}


# -- what they do --------------------------------------------------------------------------


def test_move_a_file_and_a_folder(ctx: ToolContext) -> None:
    r = call(ctx, "move", source="README.md", destination="docs/new/index.md")
    assert r.ok and r.changed == ["README.md", "docs/new/index.md"], r.text
    r = call(ctx, "move", source="pkg", destination="lib")
    assert r.ok and "(2 files)" in r.text and set(r.changed) >= {"pkg/a.py", "lib/sub/b.py"}
    assert not (ctx.root / "pkg").exists() and (ctx.root / "lib/sub/b.py").is_file()
    # A folder that is there, or a name with a slash at its end, takes it in.
    assert call(ctx, "move", source="lib/a.py", destination="docs").ok
    assert call(ctx, "move", source="lib/sub", destination="new/").ok
    assert files(ctx.root) >= {"docs/a.py", "new/sub/b.py", "docs/new/index.md"}


def test_copy_a_file_and_a_folder(ctx: ToolContext) -> None:
    (ctx.root / "pkg/run.sh").write_text("x")
    (ctx.root / "pkg/run.sh").chmod(0o755)
    (ctx.root / "pkg/link").symlink_to("a.py")
    (ctx.root / "pkg/empty").mkdir()
    r = call(ctx, "copy", source="pkg", destination="pkg2")
    assert r.ok, r.text
    new = ctx.root / "pkg2"
    assert (new / "sub/b.py").read_text() == "pkg/sub/b.py\n" and (new / "empty").is_dir()
    assert os.access(new / "run.sh", os.X_OK) and os.readlink(new / "link") == "a.py"
    assert files(ctx.root / "pkg") == files(new)


def test_what_is_there_is_not_overwritten(ctx: ToolContext) -> None:
    for name in ("move", "copy"):
        r = call(ctx, name, source="pkg/a.py", destination="README.md")
        assert not r.ok and "overwrite" in r.text
        r = call(ctx, name, source="pkg", destination="pkg/sub")
        assert not r.ok and "into itself" in r.text
        (ctx.root / "dest/pkg").mkdir(parents=True, exist_ok=True)
        r = call(ctx, name, source="pkg", destination="dest", overwrite=True)
        assert not r.ok and "exists already" in r.text
        assert "are the same" in call(ctx, name, source="pkg", destination=".").text
        assert "does not exist" in call(ctx, name, source="nope", destination="x").text
        assert "is a file" in call(ctx, name, source="pkg", destination="README.md/x").text
    assert (ctx.root / "README.md").read_text() == "README.md\n"
    assert call(ctx, "copy", source="pkg/a.py", destination="README.md", overwrite=True).ok
    assert (ctx.root / "README.md").read_text() == "pkg/a.py\n"
    ctx.policy.forbid("write", "README.md")
    r = call(ctx, "copy", source="pkg/a.py", destination="README.md", overwrite=True)
    assert r.text.startswith("deny")


def test_mkdir(ctx: ToolContext) -> None:
    assert call(ctx, "mkdir", path="a/b/c").ok and (ctx.root / "a/b/c").is_dir()
    assert "there already" in call(ctx, "mkdir", path="a/b").text
    assert "is a file" in call(ctx, "mkdir", path="README.md/x").text
    assert call(ctx, "mkdir", path="../out").text.startswith("deny")
    assert call(ctx, "mkdir", path=".llm-gate/x").text.startswith("deny")


def test_delete_folders(ctx: ToolContext) -> None:
    (ctx.root / "empty").mkdir()
    assert call(ctx, "delete", path="empty").ok and not (ctx.root / "empty").exists()
    r = call(ctx, "delete", path="pkg")
    assert not r.ok and "recursive" in r.text and (ctx.root / "pkg/a.py").exists()
    out = ctx.root.parent / "out"
    out.mkdir()
    (out / "mine.txt").write_text("x")
    (ctx.root / "pkg/link").symlink_to(out)
    assert call(ctx, "delete", path="pkg", recursive=True).ok
    assert not (ctx.root / "pkg").exists() and (out / "mine.txt").exists()
    for root in (".", str(ctx.root), "pkg/.."):
        assert call(ctx, "delete", path=root, recursive=True).text.startswith("deny"), root


def test_the_limits(ctx: ToolContext) -> None:
    tools = ctx.settings.tools
    for name in ("move", "copy", "delete"):
        tools[name] = {**tools[name], "max_files": 2}
        r = call(ctx, name, source="pkg", path="pkg", destination="x", recursive=True)
        assert not r.ok and "more than 2" in r.text, name
        tools[name]["max_files"] = 3
    tools["copy"]["max_bytes"] = 10
    assert "too big" in call(ctx, "copy", source="pkg", destination="x").text
    assert call(ctx, "move", source="pkg", destination="x").ok


def test_names_a_model_may_use(ctx: ToolContext) -> None:
    for alias, name in (("rename", "move"), ("mv", "move"), ("cp", "copy"), ("rmdir", "delete")):
        assert resolve_tool(TOOLS, alias) is TOOLS[name]
    args = normalise_args({"old_path": "a", "new_path": "b"})
    assert args == {"source": "a", "destination": "b"}
    assert missing_required(TOOLS["move"], {"path": "a"}) == ["source", "destination"]
    assert "source must be" in call(ctx, "move", source="", destination="x").text


# -- what they refuse ----------------------------------------------------------------------


@pytest.mark.parametrize("name", ["move", "copy"])
def test_nothing_leaves_or_enters_the_project(ctx: ToolContext, name: str) -> None:
    out = ctx.root.parent / "out"
    out.mkdir()
    (out / "mine.txt").write_text("x")
    (ctx.root / "dir").symlink_to(out)
    ctx.policy.grant("write", "/**")
    ctx.policy.grant("read", "/**")
    for a, b in (
        ("../out/mine.txt", "x"),
        ("dir/mine.txt", "x"),
        ("README.md", "../out/x"),
        ("README.md", "dir"),
        ("README.md", "dir/x"),
        (".", "x"),
        (".git/config", "x"),
        ("README.md", ".git/hooks/pre-commit"),
        ("README.md", "pkg/.git/config"),
        ("README.md", ".llm-gate/permissions.yaml"),
    ):
        assert check(ctx, name, source=a, destination=b).verdict == "deny", (a, b)
    assert files(out) == {"mine.txt"}


def test_a_folder_with_a_protected_file(ctx: ToolContext) -> None:
    ctx.policy.forbid("write", "acceptance/**")  # as the ladder does for protected files
    (ctx.root / "pkg/.git").mkdir()
    (ctx.root / "pkg/.git/config").write_text("x")
    for d in (
        check(ctx, "delete", path="acceptance", recursive=True),
        check(ctx, "move", source="acceptance", destination="old"),
        check(ctx, "move", source="pkg/a.py", destination="acceptance/x.py", overwrite=True),
        check(ctx, "copy", source="pkg/a.py", destination="acceptance"),
    ):
        assert d.verdict == "deny" and "acceptance/" in d.reason, d
    assert check(ctx, "copy", source="acceptance", destination="old").allowed  # only read
    for name in ("delete", "move"):
        d = check(ctx, name, path="pkg", source="pkg", destination="x", recursive=True)
        assert d.verdict == "deny" and "pkg/.git" in d.reason
    ctx.policy.project.add("ask", "write", "docs/**")
    assert check(ctx, "move", source="README.md", destination="docs/x.md").verdict == "ask"


@pytest.mark.parametrize("name", ["move", "copy"])
def test_a_secret_file_keeps_its_name(ctx: ToolContext, name: str) -> None:
    for a, b in (("conf/.env", "x.txt"), ("conf/.env", "README.md")):
        d = check(ctx, name, source=a, destination=b, overwrite=True)
        assert d.verdict != "allow", (a, b)
    d = check(ctx, name, source="conf/.env", destination="x.txt")
    assert d.verdict == "deny" and "plain name" in d.reason
    ctx.policy.grant("read", "**")
    assert check(ctx, name, source="conf/.env", destination="x.txt").verdict == "deny"
    assert check(ctx, name, source="conf", destination="conf2").allowed  # it still looks secret


def test_a_secret_file_is_read_by_a_copy(ctx: ToolContext) -> None:
    d = check(ctx, "copy", source="conf", destination="conf2")
    assert d.verdict == "ask" and d.kind == "read" and ".env" in d.reason


@pytest.mark.skipif(os.geteuid() == 0, reason="root reads everything")
def test_a_folder_that_cannot_be_read(ctx: ToolContext) -> None:
    (ctx.root / "pkg/sub").chmod(0)
    try:
        for name in ("delete", "move", "copy"):
            d = check(ctx, name, path="pkg", source="pkg", destination="x", recursive=True)
            assert d.verdict == "deny" and "cannot look" in d.reason
        assert ctx.policy.check_bash("git rm -r pkg").verdict == "ask"
    finally:
        (ctx.root / "pkg/sub").chmod(0o755)


def test_linked_folders_stay(tmp_path: Path, ctx: ToolContext) -> None:
    real = tmp_path / "venv"
    real.mkdir()
    (ctx.root / ".venv").symlink_to(real)
    ctx.policy = Policy(ctx.root, base=ctx.policy.base, links={".venv": real})
    assert check(ctx, "delete", path=".venv").verdict == "deny"
    assert check(ctx, "move", source=".venv", destination="x").verdict == "deny"


def test_the_session_stays_shareable_only_inside(ctx: ToolContext) -> None:
    def ok(tool: str, **args: str) -> bool:
        return stays_inside(tool, args, ctx.policy)

    assert ok("move", source="README.md", destination="x") and ok("mkdir", path="x")
    assert not ok("copy", source="conf/.env", destination="x")
    assert not ok("copy", source="README.md", destination="../x")
    assert not ok("copy", source="README.md")


# -- the diff of a run ---------------------------------------------------------------------


@pytest.mark.parametrize("in_git", [True, False])
def test_the_diff(ctx: ToolContext, in_git: bool) -> None:
    root = ctx.root
    (root / "logo.png").write_bytes(b"\x89PNG\0\1")
    (root / "gone").mkdir()
    (root / "gone/z.py").write_text("z\n")
    if in_git:
        for args in (["init", "-q"], ["add", "-A"]):
            subprocess.run(["git", *args], cwd=root, check=True)
    t = Tracker(root)
    t.start()
    assert t.git is in_git
    assert call(ctx, "edit", path="pkg/a.py", old_string="pkg", new_string="lib").ok
    assert call(ctx, "move", source="pkg", destination="lib").ok
    assert call(ctx, "copy", source="lib/sub/b.py", destination="c.py").ok
    assert call(ctx, "copy", source="logo.png", destination="img/logo.png").ok
    assert call(ctx, "move", source="README.md", destination="acceptance/x.py", overwrite=True).ok
    assert call(ctx, "delete", path="gone", recursive=True).ok
    assert call(ctx, "move", source="c.py", destination="d.py").ok  # c.py came and went
    diff, changed = t.result(ctx.originals)
    assert {(f["path"], f["change"]) for f in changed} == {
        ("pkg/a.py", "deleted"),
        ("pkg/sub/b.py", "deleted"),
        ("lib/a.py", "added"),
        ("lib/sub/b.py", "added"),
        ("d.py", "added"),
        ("img/logo.png", "added"),
        ("README.md", "deleted"),
        ("acceptance/x.py", "modified"),
        ("gone/z.py", "deleted"),
    }
    assert "+lib/a.py" in diff and "PNG" not in diff


def test_the_diff_outside_git_does_not_follow_links(ctx: ToolContext) -> None:
    out = ctx.root.parent / "outside.txt"
    out.write_text("not of this project\n")
    (ctx.root / "link").symlink_to(out)
    t = Tracker(ctx.root)
    t.start()
    assert call(ctx, "move", source="link", destination="link2").ok
    diff, changed = t.result(ctx.originals)
    assert [f["path"] for f in changed] == ["link", "link2"]
    assert "not of this project" not in diff and "a link to" in diff

# SPDX-License-Identifier: AGPL-3.0-or-later
"""Each of the agent's tools on its own: results, limits, and the errors a
weak model has to recover from."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel

from llm_gate.agent.client import ChatClient
from llm_gate.agent.permissions import Policy, RuleSet
from llm_gate.agent.settings import Settings, agent_config
from llm_gate.agent.stubs import call_stub, cut_mark, reply_stub, result_stub, stub_added
from llm_gate.agent.tools import (
    ToolContext,
    ToolError,
    ToolResult,
    all_tools,
    child_env,
    normalise_args,
    render_hits,
    resolve_tool,
)
from llm_gate.knowledge.secrets import REDACTED

TOOLS = all_tools()


@pytest.fixture
def ctx(tmp_path: Path) -> ToolContext:
    root = tmp_path / "proj"
    (root / "src").mkdir(parents=True)
    (root / "src" / "calc.py").write_text(
        "def add(a, b):\n    return a + b\n\n\ndef sub(a, b):\n    return a - b\n"
    )
    (root / "README.md").write_text("# demo\n")
    (root / "node_modules" / "x").mkdir(parents=True)
    (root / "node_modules" / "x" / "i.py").write_text("hidden = 1\n")
    s = Settings.from_config(agent_config())
    return ToolContext(root, Policy(root, base=RuleSet.of(s.permissions)), s)


def run(ctx: ToolContext, name: str, **args: Any) -> ToolResult:
    tool = TOOLS[name]
    try:
        return tool.run(normalise_args(args), ctx)
    except ToolError as exc:
        return ToolResult(f"Error: {exc}", ok=False)


# -- read ----------------------------------------------------------------------------------


def test_read_numbers_lines_and_pages(ctx: ToolContext) -> None:
    r = run(ctx, "read", path="src/calc.py")
    assert r.text.splitlines()[0] == "     1\tdef add(a, b):"
    r = run(ctx, "read", path="src/calc.py", offset=5, limit=1)
    assert r.text.startswith("     5\tdef sub") and "read again with offset=6" in r.text


def test_read_errors(ctx: ToolContext) -> None:
    assert "does not exist" in run(ctx, "read", path="nope.py").text
    assert "is a folder" in run(ctx, "read", path="src").text
    (ctx.root / "b.bin").write_bytes(b"\0\1\2")
    assert "binary" in run(ctx, "read", path="b.bin").text
    assert "past the end" in run(ctx, "read", path="README.md", offset=50).text
    assert "whole number" in run(ctx, "read", path="README.md", offset="x").text


def test_read_caps_long_files(ctx: ToolContext) -> None:
    ctx.settings.tools["read"]["max_lines"] = 10
    (ctx.root / "long.txt").write_text("".join(f"{i}\n" for i in range(100)))
    r = run(ctx, "read", path="long.txt")
    assert len(r.text.splitlines()) == 11 and "offset=11" in r.text


# -- glob / grep ---------------------------------------------------------------------------


def test_glob(ctx: ToolContext) -> None:
    assert run(ctx, "glob", pattern="*.py").text == "src/calc.py"  # node_modules skipped
    assert run(ctx, "glob", pattern="src/**/*.py").text == "src/calc.py"
    assert "no files match" in run(ctx, "glob", pattern="*.rs").text
    assert "is not a folder" in run(ctx, "glob", pattern="*", path="README.md").text


def test_glob_respects_gitignore(ctx: ToolContext) -> None:
    subprocess.run(["git", "init", "-q"], cwd=ctx.root, check=True)
    (ctx.root / ".gitignore").write_text("gen/\n")
    (ctx.root / "gen").mkdir()
    (ctx.root / "gen" / "out.py").write_text("x")
    assert run(ctx, "glob", pattern="*.py").text == "src/calc.py"


def test_grep(ctx: ToolContext) -> None:
    r = run(ctx, "grep", pattern=r"def \w+")
    assert r.text.splitlines() == ["src/calc.py:1: def add(a, b):", "src/calc.py:5: def sub(a, b):"]
    assert run(ctx, "grep", pattern="DEF ADD", ignore_case=True).text.startswith("src/calc.py:1")
    assert "no matches" in run(ctx, "grep", pattern="zzz").text
    assert run(ctx, "grep", pattern="return", glob="*.md").text.startswith("no matches")
    r = run(ctx, "grep", pattern="add(", path="src/calc.py")
    assert "literal" in r.text and "src/calc.py:1" in r.text


# -- edit / write --------------------------------------------------------------------------


def test_edit_replaces_once(ctx: ToolContext) -> None:
    r = run(ctx, "edit", path="src/calc.py", old_string="a + b", new_string="b + a")
    assert r.ok and "1 replacement" in r.text and "+    return b + a" in r.display
    assert "b + a" in (ctx.root / "src" / "calc.py").read_text()
    assert r.changed == ["src/calc.py"]
    assert ctx.originals[str(ctx.root / "src" / "calc.py")] is not None


def test_edit_not_unique_lists_matches(ctx: ToolContext) -> None:
    r = run(ctx, "edit", path="src/calc.py", old_string="(a, b):", new_string="(x, y):")
    assert not r.ok and "occurs 2 times" in r.text
    assert "line 1: def add(a, b):" in r.text and "line 5: def sub(a, b):" in r.text
    assert "replace_all" in r.text
    r = run(
        ctx,
        "edit",
        path="src/calc.py",
        old_string="(a, b):",
        new_string="(x, y):",
        replace_all=True,
    )
    assert r.ok and "2 replacements" in r.text


def test_edit_not_found_helps(ctx: ToolContext) -> None:
    r = run(ctx, "edit", path="src/calc.py", old_string="def add(a,b):", new_string="x")
    assert not r.ok and "not found" in r.text and "line 1: def add(a, b):" in r.text
    r = run(
        ctx, "edit", path="src/calc.py", old_string="def add(a, b):  return a + b", new_string="x"
    )
    assert "spaces and line breaks are ignored" in r.text


def test_edit_errors(ctx: ToolContext) -> None:
    assert "use write" in run(ctx, "edit", path="new.py", old_string="a", new_string="b").text
    assert "not empty" in run(ctx, "edit", path="README.md", old_string="", new_string="b").text
    assert "the same" in run(ctx, "edit", path="README.md", old_string="#", new_string="#").text


def test_write_creates_and_replaces(ctx: ToolContext) -> None:
    r = run(ctx, "write", path="pkg/new.py", content="x = 1\ny = 2\n")
    assert r.ok and "created, 2 lines" in r.text and (ctx.root / "pkg" / "new.py").exists()
    assert ctx.originals[str(ctx.root / "pkg" / "new.py")] is None
    r = run(ctx, "write", path="README.md", content="# new\n")
    assert "replaced" in r.text and "-# demo" in r.display
    assert "must be the whole file" in run(ctx, "write", path="a", content=None).text


# -- delete --------------------------------------------------------------------------------


def may_delete(ctx: ToolContext, path: str) -> str:
    check = TOOLS["delete"].check
    assert check is not None
    d = check({"path": path}, ctx)
    assert d.verdict == "allow" or d.kind == "write"
    return d.verdict


def test_delete(ctx: ToolContext) -> None:
    p = ctx.root / "src" / "calc.py"
    before = p.read_text()
    assert may_delete(ctx, "src/calc.py") == "allow"
    r = run(ctx, "delete", file_path="src/calc.py")
    assert r.ok and r.changed == ["src/calc.py"] and not p.exists()
    assert ctx.originals[str(p)] == before
    assert "nothing to delete" in run(ctx, "delete", path="src/calc.py").text
    (ctx.root / "src" / "b.py").write_text("x")
    assert "is a folder" in run(ctx, "delete", path="src").text and (ctx.root / "src").is_dir()
    assert resolve_tool(TOOLS, "delete_file") is TOOLS["delete"]


def test_delete_never_leaves_the_project(ctx: ToolContext, tmp_path: Path) -> None:
    out = tmp_path / "out"
    out.mkdir()
    (out / "mine.txt").write_text("x")
    (ctx.root / "dir").symlink_to(out)
    (ctx.root / "file").symlink_to(out / "mine.txt")
    (ctx.root / "inner").symlink_to(ctx.root / "README.md")
    ctx.policy.grant("write", "/**")  # a write rule cannot lift it
    ctx.policy.grant("write", "**")
    for path in ("../out/mine.txt", str(out / "mine.txt"), "dir/mine.txt"):
        assert may_delete(ctx, path) == "deny", path
    for path in ("dir", "file", "inner"):  # the link goes, what it leads to stays
        assert may_delete(ctx, path) == "allow", path
        assert run(ctx, "delete", path=path).ok and not (ctx.root / path).is_symlink()
    assert (out / "mine.txt").read_text() == "x" and (ctx.root / "README.md").is_file()
    for path in (".git/config", ".git", ".GIT/config", ".llm-gate/checks.yaml", "sub/.git/x"):
        assert may_delete(ctx, path) == "deny", path


STUBS = [
    result_stub("one\ntwo\n" * 90),
    call_stub("x = 1\n" * 90),
    call_stub("x = 1\n" * 90, "src/calc.py"),
    call_stub("x = 1\n" * 90, "d/" * 300),
    reply_stub("words " * 90),
    f"first line\n{cut_mark(4711)}\nlast line",
]


@pytest.mark.parametrize("stub", STUBS)
def test_a_placeholder_is_never_written(ctx: ToolContext, stub: str) -> None:
    calc = ctx.root / "src" / "calc.py"
    was = calc.read_text()
    for r in (
        run(ctx, "write", path="src/calc.py", content=stub),
        run(ctx, "write", path="src/calc.py", content=f"import os\n\n{stub}\n"),
        run(ctx, "write", path="new.py", content=stub[:-1]),  # not copied to its end
        run(ctx, "edit", path="src/calc.py", old_string="return a + b", new_string=stub),
        run(ctx, "edit", path="src/calc.py", old_string=stub, new_string="pass"),
        run(ctx, "bash", command=f"cat > src/calc.py <<'E'\n{stub}\nE"),
    ):
        assert not r.ok and "placeholder" in r.text and "read" in r.text.lower(), r.text
    assert calc.read_text() == was and not (ctx.root / "new.py").exists()
    assert not ctx.originals


def test_a_file_that_has_a_placeholder_can_be_mended(ctx: ToolContext) -> None:
    stub = STUBS[1]
    page = ctx.root / "page.md"
    page.write_text(f"It looks like this:\n{stub}\n")
    # What it quotes may stay ...
    assert run(ctx, "write", path="page.md", content=f"# Page\n{stub}\n").ok
    assert run(ctx, "edit", path="page.md", old_string=stub, new_string=f"> {stub}").ok
    # ... but not another one, nor nothing else.
    assert not run(ctx, "write", path="page.md", content=f"# Page\n{STUBS[0]}\n").ok
    assert not run(ctx, "write", path="page.md", content=f"{stub}\n").ok
    assert run(ctx, "edit", path="page.md", old_string=stub, new_string="gone").ok
    assert page.read_text() == "# Page\n> gone\n"


@pytest.mark.parametrize(
    "name", ["src/llm_gate/agent/stubs.py", "src/llm_gate/agent/loop.py", "docs/CODING-AGENT.md"]
)
def test_the_source_of_the_placeholders_can_be_edited(ctx: ToolContext, name: str) -> None:
    text = (Path(__file__).parents[1] / name).read_text(encoding="utf-8")
    assert "compact" in text
    assert run(ctx, "write", path="x.txt", content=text).ok
    line = next(ln for ln in text.splitlines() if "[compacted" in ln or "call_stub(" in ln)
    r = run(ctx, "edit", path="x.txt", old_string=line, new_string=f"{line} ", replace_all=True)
    assert r.ok, r.text
    assert run(ctx, "write", path="y.py", content='f"[compacted: {n} characters of an"\n').ok


def test_the_mark_of_a_redaction_is_never_written(ctx: ToolContext) -> None:
    calc = ctx.root / "src" / "calc.py"
    was = calc.read_text()
    for r in (
        run(ctx, "write", path="new.py", content=f"q = Q(author={REDACTED})\n"),
        run(ctx, "write", path="src/calc.py", content=f"{was}T = {REDACTED}\n"),
        run(ctx, "edit", path="src/calc.py", old_string="a + b", new_string=f"{REDACTED}"),
        run(ctx, "edit", path="src/calc.py", old_string=f"{REDACTED}", new_string="a"),
    ):
        assert not r.ok and f"{REDACTED}" in r.text and "read tool" in r.text, r.text
    assert calc.read_text() == was and not (ctx.root / "new.py").exists()
    for name, line in (
        ("s.env", f"PASSWORD={REDACTED}"),
        ("s.py", f'PASSWORD = "{REDACTED}"'),
        ("s.md", f"password: {REDACTED}"),
        ("s.py", f'URL = "postgres://u:{REDACTED}@h/db"'),
        ("s.js", f"return {REDACTED};"),
    ):
        assert not run(ctx, "write", path=name, content=f"{line}\n").ok, line
    # A file that speaks of it already goes on doing so, and can be mended.
    page = ctx.root / "page.md"
    page.write_text(f"shown as {REDACTED}\n")
    assert run(ctx, "write", path="page.md", content=f"# A\nshown as {REDACTED}\n").ok
    assert run(ctx, "edit", path="page.md", old_string="# A", new_string=f"# {REDACTED}").ok
    assert run(ctx, "edit", path="page.md", old_string=f"# {REDACTED}\n", new_string="").ok


def test_a_program_may_have_the_mark_as_its_own_text(ctx: ToolContext) -> None:
    for name, line in (
        ("log.py", f'MASK = "{REDACTED}"'),
        ("test_log.py", f"assert clean('x') == '{REDACTED}'"),
        ("log.ts", f"return `{REDACTED}`;"),
        ("log.py", f'print("shown as: {REDACTED} here")'),
        ("page.md", f"What it takes out is shown as `{REDACTED}`."),
        ("notes.md", f"It says {REDACTED} there."),
    ):
        assert run(ctx, "write", path=name, content=f"{line}\n").ok, line
        assert stub_added(f"--- /dev/null\n+++ b/{name}\n@@ -0,0 +1 @@\n+{line}\n") == "", line
    calc = "src/calc.py"
    assert run(ctx, "edit", path=calc, old_string="a + b", new_string=f'"{REDACTED}"').ok


def test_a_diff_that_adds_the_mark_of_a_redaction_is_known() -> None:
    head = "--- a/x.py\n+++ b/x.py\n@@ -1,2 +1,2 @@\n"
    assert stub_added(f"{head} a = 1\n-b = 2\n+b = {REDACTED}\n") == "x.py"
    assert stub_added(f"{head} a = 1\n-b = {REDACTED}\n+c = {REDACTED}\n") == ""
    assert stub_added(f"{head} a = '{REDACTED}'\n-b = 2\n+b = {REDACTED}\n") == ""
    # What the file has elsewhere counts as it does for `write`.
    bad = f"{head} a = 1\n-b = 2\n+b = {REDACTED}\n"
    assert stub_added(bad, lambda n: f"# {REDACTED}" if n == "x.py" else "") == ""


def test_write_ends_a_text_file_with_a_line_end(ctx: ToolContext) -> None:
    r = run(ctx, "write", path="a.py", content="x = 1")
    assert (ctx.root / "a.py").read_bytes() == b"x = 1\n"
    assert "1 lines" in r.text and "line end; one was added" in r.text
    r = run(ctx, "write", path="a.py", content="x = 2\n")
    assert (ctx.root / "a.py").read_bytes() == b"x = 2\n" and "added" not in r.text
    run(ctx, "write", path="w.txt", content="a\r\nb")
    assert (ctx.root / "w.txt").read_bytes() == b"a\r\nb\r\n"
    run(ctx, "write", path="empty", content="")
    assert (ctx.root / "empty").read_bytes() == b""
    # A file that has none keeps it so, and an edit changes only what it says.
    (ctx.root / "raw").write_bytes(b"a\nb")
    assert "added" not in run(ctx, "write", path="raw", content="a\nc").text
    assert (ctx.root / "raw").read_bytes() == b"a\nc"
    run(ctx, "edit", path="raw", old_string="a", new_string="b")
    assert (ctx.root / "raw").read_bytes() == b"b\nc"
    run(ctx, "edit", path="a.py", old_string="2\n", new_string="3")
    assert (ctx.root / "a.py").read_bytes() == b"x = 3"


def test_a_shortened_output_is_no_text_of_a_file(ctx: ToolContext) -> None:
    ctx.settings.tools["bash"]["output_chars"] = 300
    shown = run(ctx, "bash", command="seq 1 5000").text
    assert not run(ctx, "write", path="numbers.txt", content=shown).ok
    # What makes the mark, or speaks of it, has no number in it.
    for name in (
        "src/llm_gate/agent/stubs.py",
        "docs/CODING-AGENT.md",
        "tests/test_agent_tools.py",
    ):
        text = (Path(__file__).parents[1] / name).read_text(encoding="utf-8")
        assert "characters cut" in text and run(ctx, "write", path="x.txt", content=text).ok, name


def test_delete_follows_the_write_rules(ctx: ToolContext) -> None:
    ctx.policy.forbid("write", "acceptance/**")
    ctx.policy.project.add("ask", "write", "docs/**")
    assert may_delete(ctx, "acceptance/x.py") == "deny"
    assert may_delete(ctx, "docs/x.md") == "ask"
    ctx.policy.forbid("write", "**")  # a read-only run (a planner)
    assert may_delete(ctx, "README.md") == "deny"


# -- bash ----------------------------------------------------------------------------------


def test_bash_runs_in_the_root_with_exit_code(ctx: ToolContext) -> None:
    r = run(ctx, "bash", command="pwd; echo err >&2; exit 3")
    assert os.path.realpath(r.text.splitlines()[0]) == os.path.realpath(ctx.root)
    assert "err" in r.text and r.text.endswith("[exit code 3]") and not r.ok
    assert ctx.commands[-1]["exit_code"] == 3


def test_bash_cwd_is_pinned(ctx: ToolContext) -> None:
    run(ctx, "bash", command="cd src")
    r = run(ctx, "bash", command="pwd")
    assert os.path.realpath(r.text.splitlines()[0]) == os.path.realpath(ctx.root)


def test_bash_timeout_kills_the_group(ctx: ToolContext) -> None:
    r = run(ctx, "bash", command="sleep 30 & sleep 30", timeout=1)
    assert not r.ok and "timed out after 1 s" in r.text
    assert ctx.commands[-1]["exit_code"] is None


def test_bash_output_cap(ctx: ToolContext) -> None:
    ctx.settings.tools["bash"]["output_chars"] = 300
    r = run(ctx, "bash", command="seq 1 5000")
    assert "characters cut" in r.text and "5000" in r.text and len(r.text) < 500


def test_bash_hides_the_gate_token(ctx: ToolContext, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LLM_GATE_TOKEN", "sekrit-value")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-x")
    assert "LLM_GATE_TOKEN" not in child_env() and "ANTHROPIC_API_KEY" not in child_env()
    r = run(ctx, "bash", command="echo ${LLM_GATE_TOKEN:-none}")
    assert "sekrit" not in r.text and r.text.startswith("none")


def test_bash_bad_argument(ctx: ToolContext) -> None:
    assert "non-empty" in run(ctx, "bash", command="").text


# -- knowledge / todo ----------------------------------------------------------------------


def test_search_knowledge_through_the_gate(ctx: ToolContext) -> None:
    with FakeModel([]) as fake:
        ctx.client = ChatClient(fake.url, "tok")
        r = run(ctx, "search_knowledge", query="how to add", project="demo", top_k=3)
        assert fake.rag_bodies[0] == {
            "query": "how to add",
            "top_k": 3,
            "include_private": True,
            "project": "demo",
        }
    head, first, *_ = r.text.splitlines()
    assert head == "Searched project demo." and first == "[1] demo/src/calc.py:1-3 (add)"
    assert "return a + b" in r.text


def test_search_knowledge_gate_off_and_no_local_store(ctx: ToolContext) -> None:
    with FakeModel([]) as fake:
        fake.rag_status = 404
        ctx.client = ChatClient(fake.url, "tok")
        r = run(ctx, "search_knowledge", query="x")
    assert not r.ok and "not reachable" in r.text and "grep" in r.text


def test_search_knowledge_falls_back_to_the_local_store(
    ctx: ToolContext, monkeypatch: pytest.MonkeyPatch
) -> None:
    from llm_gate.agent import tools as tools_mod

    seen: list[Any] = []

    def local(body: dict[str, Any]) -> dict[str, Any]:
        seen.append(body)
        return {"data": [{"path": "/x/notes.md", "lines": [1, 2], "text": "local passage"}]}

    monkeypatch.setattr(tools_mod, "_local_search", local)
    ctx.client = None
    r = run(ctx, "search_knowledge", query="q")
    want = {"query": "q", "top_k": 6, "include_private": True, "project_path": str(ctx.root)}
    assert "local passage" in r.text and seen == [want]


def test_render_hits_caps() -> None:
    hits = [{"path": f"f{i}", "text": "x" * 100} for i in range(10)]
    out = render_hits(hits, 350)
    assert "[1] f0" in out and "more passages cut" in out
    assert render_hits([], 100).startswith("no passages")


def test_todo(ctx: ToolContext) -> None:
    r = run(
        ctx,
        "todo",
        items=[
            {"text": "write test", "status": "done"},
            {"content": "fix bug", "status": "in-progress"},
            "ship",
        ],
    )
    assert r.text.splitlines() == ["[x] write test", "[~] fix bug", "[ ] ship"]
    assert ctx.todos[1] == {"text": "fix bug", "status": "in_progress"}
    assert "status must be" in run(ctx, "todo", items=[{"text": "a", "status": "later"}]).text
    assert "must be a list" in run(ctx, "todo", items=5).text


def test_tool_name_resolution() -> None:
    assert resolve_tool(TOOLS, "read_file") is TOOLS["read"]
    assert resolve_tool(TOOLS, "functions.bash") is TOOLS["bash"]
    assert resolve_tool(TOOLS, "Str-Replace") is TOOLS["edit"]
    assert resolve_tool(TOOLS, "nope") is None
    assert "search_knowledge" not in all_tools(knowledge=False)


def test_schemas_are_small_and_valid() -> None:
    for t in TOOLS.values():
        s = t.schema()["function"]
        assert set(s["parameters"]["required"]) <= set(s["parameters"]["properties"])
        assert len(s["description"]) < 200


def test_bash_never_outlives_the_task(ctx: ToolContext) -> None:
    import time

    ctx.deadline = time.monotonic() + 1
    r = run(ctx, "bash", command="sleep 20", timeout=600)
    assert not r.ok and "timed out after 1 s" in r.text


def test_a_command_never_sees_the_gateways_other_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    from llm_gate.agent.tools import child_env

    hidden = (
        "LLM_GATE_TOKEN",
        "LLM_GATE_TOKEN_PREVIOUS",
        "LLM_GATE_TOKEN_SHAREABLE",
        "LLM_GATE_SOME_FUTURE_SECRET",
        "BLAZEN_GATEWAY_TOKEN",
        "ANTHROPIC_API_KEY",
    )
    for name in hidden:
        monkeypatch.setenv(name, "x")
    monkeypatch.setenv("LLM_GATE_STATE_DIR", "/somewhere")
    monkeypatch.setenv("MY_APP_KEY", "the project's own")
    env = child_env()
    assert not [n for n in hidden if n in env]
    assert env["LLM_GATE_STATE_DIR"] == "/somewhere"
    assert env["MY_APP_KEY"] == "the project's own"

# SPDX-License-Identifier: AGPL-3.0-or-later
"""The ``symbol`` tool: one function, method or class of a file by name, and the names in it."""

from __future__ import annotations

import pytest
from test_agent_tools import TOOLS, ctx, run  # noqa: F401 — a fixture
from test_focus import large

from llm_gate.agent.cloud import stays_inside
from llm_gate.agent.tools import ToolContext, resolve_tool

SHAPES = '''\
import os
\f

class Box:
    """A box."""

    @property
    def size(self):
        return 1

    @size.setter
    def size(self, v):
        def inner():
            return v

    async def open(self):
        return self


class Bag:
    def size(self):
        return 2


if os.name:
    def top(): return 3
'''


@pytest.fixture
def shapes(ctx: ToolContext) -> ToolContext:  # noqa: F811
    (ctx.root / "shapes.py").write_text(SHAPES)
    return ctx


def test_the_names_of_a_file_with_their_lines(shapes: ToolContext) -> None:
    lines = run(shapes, "read", path="shapes.py").text.splitlines()
    rows = [r.split("\t") for r in run(shapes, "symbol", path="shapes.py").text.splitlines()]
    assert [r[1] for r in rows] == [
        *("class Box", "method Box.size", "method Box.size", "function Box.size.inner"),
        *("method Box.open", "class Bag", "method Bag.size", "function top"),
    ]
    first, last = map(int, rows[1][0].split("-"))  # numbered as read does, a form feed or not
    assert "@property" in lines[first - 1] and "return 1" in lines[last - 1]


def test_one_of_a_large_file_without_the_rest(ctx: ToolContext) -> None:  # noqa: F811
    source = large()
    assert len(source.splitlines()) > 3000
    (ctx.root / "big.py").write_text(source)
    said = run(ctx, "symbol", path="big.py", symbol="work_300").text
    first = source.splitlines().index("def work_300(x):") + 1
    want = source.splitlines()[first - 1 : first + 6]
    assert said == "\n".join(f"{n:>6}\t{line}" for n, line in enumerate(want, first))
    ctx.settings.tools["read"]["max_lines"] = 3  # the cap of read
    said = run(ctx, "symbol", path="big.py", symbol="work_300").text
    assert f"4 more lines; see them with read, offset={first + 3}" in said
    assert "497 more names" in run(ctx, "symbol", path="big.py").text


@pytest.mark.parametrize(
    ("name", "said"),
    [
        ("open", "return self"),  # only one class has it
        ("Box.size", "@size.setter"),  # both of them
        ("size", "several: Box.size ("),
        ("Box.opne", "there is no Box.opne; the nearest names: Box.open ("),
        ("Bin.open", "the nearest names: Box.open ("),
    ],
)
def test_a_name_finds_one_or_its_neighbours(shapes: ToolContext, name: str, said: str) -> None:
    assert said in run(shapes, "symbol", path="shapes.py", symbol=name).text


def test_what_is_not_parsed_is_said_and_lines_are_offered(ctx: ToolContext) -> None:  # noqa: F811
    (ctx.root / "page.ts").write_text("const a = 1\nfunction open() {}\n")
    (ctx.root / "broken.py").write_text("def f(:\n")
    said = run(ctx, "symbol", path="page.ts", symbol="open").text
    assert "not Python" in said and "     2\tfunction open() {}" in said and "const" not in said
    assert "not Python" in run(ctx, "symbol", path="page.ts").text
    assert "cannot be parsed (line 1" in run(ctx, "symbol", path="broken.py", symbol="f").text


def test_it_may_open_what_read_may(ctx: ToolContext) -> None:  # noqa: F811
    (ctx.root / ".env").write_text("A=1\n")
    ctx.policy.forbid("read", "src/**")
    for path in (".env", "src/calc.py", "../x.py", "README.md"):
        args = {"path": path, "name": "add"}
        verdicts = [t.check(args, ctx).verdict for n in ("read", "symbol") if (t := TOOLS[n]).check]
        assert len(verdicts) == 2 and verdicts[0] == verdicts[1], path
    assert stays_inside("symbol", {"path": "README.md"}, ctx.policy)
    assert not stays_inside("symbol", {"path": "../x.py"}, ctx.policy)
    assert resolve_tool(TOOLS, "read_symbol") is TOOLS["symbol"]

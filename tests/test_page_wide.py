# SPDX-License-Identifier: AGPL-3.0-or-later
"""Queries of the whole page in the test of one feature (:mod:`llm_gate.agent.pagewide`)."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from llm_gate.agent.cascade import LocalWorker, WorkerRun
from llm_gate.agent.judgekit import _JS_SCREEN
from llm_gate.agent.pagewide import at_least_one, drawn_words, too_wide_words, wide_queries
from llm_gate.agent.replayed import Replayed
from llm_gate.agent.selecttext import all_options_read, chosen_option_read

HEAD = """\
const stub = () => Response.json([{ id: 1, name: "Ada", title: "Buy bread" }]);
test("f1 shows Kim", async () => {
"""


def page(line: str) -> str:
    return f"{HEAD}  {line}\n}});\n"


@pytest.mark.parametrize(
    ("line", "why"),
    [
        ('expect(await screen.findByText("Ada")).toBeTruthy();', "data"),
        ("await screen.findByText(/buy/i);", "common word"),
        ("await screen.findByText(/buy bread/i);", "data"),
        ("const row = screen.getByText(title);", "variable"),
        ('fireEvent.click(screen.getByRole("button", { name: /add/i }));', "common word"),
        ('screen.getByRole("button", { name: "Add" });', "common word"),
        ('screen.getByRole("combobox");', 'any "combobox"'),
        ("screen.getByLabelText(/title/i);", "common word"),
        ("expect(screen.queryAllByText(/overdue/i).length).toBe(0);", "nowhere"),
        ("if (screen.queryAllByText(/late/i).length > 0) throw new Error('x');", "nowhere"),
        ('if (document.querySelectorAll("input").length > 0) throw new Error("x");', "nowhere"),
        ('expect(document.querySelectorAll("li").length).toBe(2);', ""),
        # What only this feature says, or what may be there several times.
        ('await screen.findByText("A title is required");', ""),
        ('screen.getByRole("heading", { name: "Open" });', ""),
        ('screen.getByRole("main");', ""),
        ('await screen.findByText("Kim");', "common word"),
        ('expect((await screen.findAllByText("Ada")).length).toBeGreaterThan(0);', ""),
        ("if (screen.queryAllByText(/late/i).length === 0) throw new Error('x');", ""),
        ('within(form).getByRole("button", { name: /add/i });', ""),
        ('// screen.getByText("Ada")', ""),
    ],
)
def test_what_the_work_of_another_feature_can_break(line: str, why: str) -> None:
    found = wide_queries(page(line))
    assert [w.line for w in found] == ([3] if why else []) and (not why or why in found[0].why)
    if found:
        assert "line 3: `" in too_wide_words(found)


def test_the_example_for_the_writers_keeps_the_rule() -> None:
    assert wide_queries(_JS_SCREEN) == []


@pytest.mark.parametrize(
    ("markup", "drawn"),
    [
        ("<button aria-label={name} data-name={name} onClick={() => turn(name)} />", True),
        ('<button data-name="late"></button>', True),
        ('<button data-name="late">late</button>', False),
        ('<td data-name="Due">{due}</td>', False),  # a table that is a list on a phone
        ('<button data-other="late" />', False),
    ],
)
def test_a_word_that_only_the_stylesheet_draws(markup: str, drawn: bool) -> None:
    rule = ".x::after { content: attr(data-name); }"
    assert bool(drawn_words(f"+++ b/a.css\n+{rule}\n+++ b/a.tsx\n+  {markup}\n")) == drawn
    assert not drawn_words(f" {rule}\n+  {markup}\n")  # it was there before


@pytest.mark.parametrize(
    ("line", "mended"),
    [
        (
            'expect(await screen.findByText("Ada (x)")).toBeTruthy();',
            'expect((await screen.findAllByText("Ada (x)")).length).toBeGreaterThan(0);',
        ),
        (
            'expect(screen.getByRole("heading", { name: /open/i })).toBeInTheDocument();',
            'expect(screen.getAllByRole("heading", { name: /open/i }).length).toBeGreaterThan(0);',
        ),
        (
            'expect(screen.queryByText("Ada")).not.toBeNull();',
            'expect(screen.queryAllByText("Ada").length).toBeGreaterThan(0);',
        ),
        ('await screen.findByText("Ada");', 'await screen.findAllByText("Ada");'),
        # The element is used, or it has to be more than there, or to be gone.
        ('fireEvent.click(await screen.findByText("Ada"));', ""),
        ('const row = await screen.findByText("Ada");', ""),
        ('expect(screen.getByText("Ada").textContent).toBe("Ada");', ""),
        ('expect(screen.getByText("Ada")).toBeVisible();', ""),
        ('expect(screen.queryByText("Ada")).toBeNull();', ""),
        ('expect(screen.getByText("Ada")).not.toBeTruthy();', ""),
        ('expect(within(row).getByText("Ada")).toBeTruthy();', ""),
        ('expect(screen.findByText("Ada")).toBeTruthy();', ""),  # a promise is always true
    ],
)
def test_only_a_query_that_asks_whether_it_is_there_finds_several(line: str, mended: str) -> None:
    text = page(line)
    assert at_least_one(text, 3) == (text.replace(line, mended) if mended else "")
    assert at_least_one(text, 2) == ""


@pytest.mark.parametrize(
    ("line", "chosen"),
    [
        (
            '/ada/i.test(box("a").textContent ?? "")',
            'box("a").selectedOptions[0]?.textContent ?? "")',
        ),
        ("(el as HTMLSelectElement).textContent", "(el as HTMLSelectElement).selectedOptions[0]?."),
        ("one?.textContent", "one?.selectedOptions[0]?.textContent"),
        # What is chosen, and the text of what is no select, or may be none.
        ("one.selectedOptions[0].textContent", ""),
        ("Array.from(one.options).map((o) => o.textContent)", ""),
        ("row.textContent", ""),
        ("// one.textContent", ""),
    ],
)
def test_the_text_of_a_select_is_that_of_all_its_options(line: str, chosen: str) -> None:
    head = (
        "function box(title: string): HTMLSelectElement { return find(title); }\n"
        "const one = find() as HTMLSelectElement;\nconst row = find() as HTMLElement;\n"
    )
    assert bool(all_options_read(head + line)) == bool(chosen)
    assert chosen in (new := chosen_option_read(head + line)) and bool(new) == bool(chosen)


def test_a_model_that_goes_on_after_a_replay_hears_the_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    heard: list[str] = []

    def run(self: LocalWorker, root: Path, task: str, model: str, **kw: Any) -> WorkerRun:
        heard.append(task)
        return WorkerRun(model, "done")

    monkeypatch.setattr(LocalWorker, "run", run)
    diff = "--- /dev/null\n+++ b/a.txt\n@@ -0,0 +1 @@\n+one\n"
    worker = Replayed.of(LocalWorker(memory=False), diff, "I made it.")
    first = replace(worker, privacy="public").run(tmp_path, "the task", "m", resume=None)
    assert (first.final, first.stop_reason) == ("I made it.", "done") and not heard
    assert (tmp_path / "a.txt").read_text() == "one\n" and not worker.memory
    worker.run(tmp_path, "a check is red", "m", resume=None)
    assert heard[0].startswith("the task\n") and heard[0].endswith("a check is red")
    # A change that does not fit is no first round: a model does the task.
    Replayed.of(LocalWorker(), diff, "").run(tmp_path, "the task", "m", resume=None)
    assert heard[1] == "the task"

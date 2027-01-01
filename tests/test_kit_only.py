# SPDX-License-Identifier: AGPL-3.0-or-later
"""A page test finds things only through the test kit of its page (:mod:`llm_gate.agent.kitonly`):
the faults that such a test had before, and what its writer is told."""

from __future__ import annotations

import json
import re

import pytest

from llm_gate.agent.judgekit import Limits, file_problems
from llm_gate.agent.kitonly import (
    EXAMPLE,
    HELPERS,
    NOTES,
    Fault,
    calls_text,
    faults_text,
    kit_faults,
    mended,
)
from llm_gate.agent.pagejobs import EXAMPLE_NAMES
from llm_gate.agent.pagekit import page_kit
from llm_gate.agent.pagenames import PageNames, part_of, read_names
from llm_gate.agent.pagewide import wide_queries


def listed(text: str) -> PageNames:
    names, faults = read_names(text)
    assert names is not None, faults
    return names


#: A page with loans: b1 lists them, b2 marks what is late, b3 builds the filters.
NAMES = listed(
    json.dumps(
        {
            "version": 1,
            "page": "web",
            "regions": [
                {
                    "role": "region", "name": "Racks", "owner": "b1", "users": [], "shown": "start",
                    "controls": [], "row": {
                        "role": "listitem", "collection": "/racks", "key": "name", "controls": [
                            {"kind": "button", "name": "{name}", "owner": "b1", "shown": "start"},
                        ],
                    },
                },
                {
                    "role": "region", "name": "Loans", "owner": "b1", "users": ["b2", "b3"], "shown": "start",
                    "controls": [
                        {"kind": "text", "name": "No loans yet", "owner": "b1", "shown": "later"},
                        {"kind": "alert", "name": "", "owner": "b1", "shown": "later"},
                        {"kind": "button", "name": "Sort", "owner": "b3", "shown": "start"},
                    ],
                    "row": {
                        "role": "listitem", "collection": "/loans", "key": "title", "controls": [
                            {"kind": "combobox", "name": "Reader", "owner": "b1", "shown": "start"},
                            {"kind": "text", "name": "Late", "owner": "b2", "shown": "later"},
                        ],
                    },
                },
                {
                    "role": "region", "name": "Filters", "owner": "b3", "users": [], "shown": "start",
                    "controls": [{"kind": "switch", "name": "late", "owner": "b3", "shown": "start"}],
                },
            ],
            "said": [],
        }
    )
)  # fmt: skip
#: The service behind it; the page calls it under ``/api``.
ROUTES = {
    "collections": {"/api/racks": {}, "/api/loans": {}, "/api/old/notes": {}, "/api/notes": {}},
    "operations": [
        {"method": "GET", "path": "/api/loans"},
        {"method": "POST", "path": "/api/loans"},
        {"method": "PATCH", "path": "/api/loans/{loan_id}"},
    ],
}
HEAD = """\
import { expect, test } from "vitest";
import { api, choose, chosen, control, eventually, gone, open, press, region, row, rows } from "./kit/page";
"""


def in_test(line: str) -> str:
    return f'{HEAD}test("b2 marks what is late", async () => {{\n  {line}\n}});\n'


def b2(text: str) -> list[tuple[int, bool, str]]:
    return [(f.line, f.never, f.said) for f in kit_faults(text, NAMES, "b2", ["b3"], ROUTES)]


ATLAS = 'row("Loans", "Atlas")'


@pytest.mark.parametrize(
    ("line", "said"),
    [
        # The faults of tests that were written without the kit.
        ('expect(await screen.findByText("Ada")).toBeTruthy();', "goes past the kit"),
        ("expect(screen.queryAllByText(/late/i).length).toBe(0);", "goes past the kit"),
        ('if (document.querySelectorAll("li").length > 0) throw new Error("x");', "`control(…)` or"),
        (f'expect({ATLAS}.querySelector("select")).toBeTruthy();', "guesses how the page is made"),
        (f'expect(control({ATLAS}, "combobox", "Reader").textContent).toBe("Ada");',
         'Write `chosen(control(row("Loans", "Atlas"), "combobox", "Reader"))`'),
        (f'const who = control({ATLAS}, "combobox", "Reader") as HTMLSelectElement; expect(who.value).toBe("1");',
         "Write `chosen(who)`"),
        ('vi.stubGlobal("fetch", async () => Response.json([]));', "the kit is the service already"),
        ("globalThis.fetch = async () => Response.json([]);", "looks at the whole page"),
        (f"const it = await eventually(() => {ATLAS}).catch(() => null);", "hides what is wrong"),
        (f'expect({ATLAS}.textContent).not.toContain("Late");', "a later feature may show that word"),
        # What says nothing, or not what was meant.
        (f"await eventually(() => gone(() => {ATLAS}));", "`gone` only answers"),
        (f"expect(() => {ATLAS}).toThrow();", "a finder also throws when"),
        (f"eventually(() => {ATLAS});", "write `await eventually(…)`"),
        ('for (const x of ["Sort"]) press(control("Loans", "button", x));', "plain text"),
        ('const where = (x: string) => region(x + "s");', "plain text"),
        ("const row = 1;", "`row` is a helper of the kit"),
    ],
)  # fmt: skip
def test_what_goes_past_the_kit_is_sent_back(line: str, said: str) -> None:
    found = b2(in_test(line))
    assert any(said in x for _, _, x in found), found
    # A page can pass it: when its writer does not mend it, the feature still has a test.
    assert all(n == 4 and not never for n, never, _ in found), found


@pytest.mark.parametrize(
    ("line", "said"),
    [
        ('region("Shelves");', 'the page has no region "Shelves". Its regions: "Racks", "Loans"'),
        ('rows("Filters");', 'region "Filters" is built by b3, after b2'),
        ('press(control("Loans", "button", "Sort"));', 'button "Sort" is built by b3, after b2'),
        (
            'control("Loans", "text", "Late");',
            'write `control(row("Loans", TITLE), "text", "Late")`',
        ),
        (
            'control("Loans", "text", "late");',
            '"Loans" has no text "late". What is there: `control(',
        ),
        (
            'control("Racks", "alert");',
            '"Racks" has no alert. It is elsewhere: `control("Loans", "alert")`',
        ),
        (f'const it = await eventually(() => {ATLAS}); control(it, "alert");', "that is its place"),
        (
            'rows("Loans").map((r) => control(r, "text", "Overdue"));',
            'the page has no text "Overdue"',
        ),
        (f"expect({ATLAS}).toBeNull();", "`row` never gives null"),
        (f"expect(gone({ATLAS})).toBe(true);", f"`gone(() => {ATLAS})`"),
        ("fill(1, 2);", "`fill` is not imported"),
        # What the service says, and a value beside a word.
        (
            'api.answer("POST", "/api/loans", 409, { detail: "Lent" }); control("Loans", "text", "Lent");',
            'Write `expect(control("Loans", "alert").textContent).toContain("Lent")`',
        ),
        (
            f'expect(control({ATLAS}, "text", "Late").textContent).toBe("");',
            'this is "Late" itself and never `""`. That it is not there: `expect(gone(',
        ),
        (
            'expect(gone(() => control(row("Racks", "Hall"), "text", "Late"))).toBe(true);',
            'a row of "Racks" never has text "Late"',
        ),
        # The stand-in throws there.
        ('api.seed("/notes", []);', "the collections are: `/api/racks`, `/api/loans`"),
        ('api.sent("PUT", "/api/loans/1");', "no `/api/loans/1` for `api.sent`; for PUT there are"),
        ('api.sent("GET", "/api/loans");', "a GET sends nothing"),
    ],
)
def test_what_no_page_can_pass(line: str, said: str) -> None:
    found = b2(in_test(line))
    assert any(never and said in x for _, never, x in found), found


HALL = 'const hall = await eventually(() => row("Racks", "Hall")); '


@pytest.mark.parametrize(
    ("line", "right"),
    [
        ('fill(region("Loans"), "x");', 'fill(region("Loans"), "x");'),  # its import
        ('api.seed("/loans", []);', 'api.seed("/api/loans", []);'),
        ('api.rows("api/loans/");', 'api.rows("/api/loans");'),
        ("api.sent('PATCH', '/loans/{id}');", "api.sent('PATCH', \"/api/loans/{id}\");"),
        ('api.answer("GET", "/loans?a=1", 500);', 'api.answer("GET", "/api/loans?a=1", 500);'),
        (HALL + 'control(hall, "button", "Hall");', HALL + 'control(hall, "button", "{name}");'),
        (
            'for (const x of ["A"]) control(row("Racks", x), "button", x);',
            'for (const x of ["A"]) control(row("Racks", x), "button", "{name}");',
        ),
        (
            f'expect(control({ATLAS}, "text", "Late").textContent).toBe("2 days");',
            f'expect({ATLAS}.textContent).toContain("2 days");',
        ),
        # Nobody knows what these mean.
        ('api.seed("/notes", []);', ""),
        ('api.seed("/old/loans", []);', ""),
        (HALL + 'control(hall, "button", "Attic");', ""),
        ('control("Loans", "text", "Hall");', ""),
    ],
)
def test_what_can_only_mean_one_thing_is_mended(line: str, right: str) -> None:
    def look(text: str) -> list[Fault]:
        return kit_faults(text, NAMES, "b2", ["b3"], ROUTES)

    text, done = mended(in_test(line), look)
    if not right:
        assert (text, done) == (in_test(line), []) and look(text)
        return
    want = in_test(right).replace("{ api", "{ fill, api" if "fill(" in line else "{ api")
    assert text == want and len(done) == 1 and look(text) == []


SEED = 'api.seed("/api/loans", { title: "Atlas" }); '
OF_A_ROW = 'choose(control("Loans", "combobox", "Reader"), "Ada");'


@pytest.mark.parametrize(
    ("before", "sure"),
    [
        (f"{SEED}{ATLAS}; ", True),
        (
            'api.seed("/api/loans", [{ title: "Atlas" }, { title: "Birds" }]); ' + ATLAS + "; ",
            False,
        ),
        (f"{SEED}{SEED}{ATLAS}; ", False),
        (f'{SEED}{ATLAS}; row("Loans", "Birds"); ', False),
        (f"{SEED}{ATLAS}; row('Loans', name); ", False),
        (f'{SEED}{ATLAS}; fill(region("Loans"), "Birds"); ', False),
        (f"{ATLAS}; ", False),
        (
            f"}}); {SEED}{HEAD}test('b2 marks', () => {{ {ATLAS}; ",
            False,
        ),  # what holds it, nobody says
        (SEED, False),
    ],
)
def test_the_one_row_is_named_where_a_control_of_each_row_is_asked_of_the_region(
    before: str, sure: bool
) -> None:
    text = in_test(before + OF_A_ROW).replace("{ api", "{ fill, api")
    other = in_test('api.seed("/api/loans", { title: "Maps" });').removeprefix(HEAD)

    def look(x: str) -> list[Fault]:
        return kit_faults(x, NAMES, "b2", ["b3"], ROUTES)

    want = text.replace('control("Loans"', f"control({ATLAS}") if sure else text
    for more in ("", other):  # what another test has is nothing to this one
        assert mended(text + more, look)[0] == want + more
        assert bool(look(want + more)) != sure


def test_what_is_right_is_left() -> None:
    good = in_test(
        f"""\
api.seed("/api/loans", [{{ title: "Atlas" }}, {{ title: "it's (late" }}]);
  api.answer("PATCH", "/api/loans/7", 409, {{ detail: "Lent" }});
  expect(api.sent("PATCH", "/api/loans/{{id}}")).toEqual([]);
  await open();
  press(control(await eventually(() => row("Racks", "Hall")), "button", "{{name}}"));
  const atlas = await eventually(() => {ATLAS}); // screen.getByText("Ada")
  expect(control(atlas, "text", "Late").textContent).toBe("Late");
  for (const title of ["Birds", "Maps"]) expect(gone(() => row("Loans", title))).toBe(true);
  await eventually(() => expect(gone(() => control({ATLAS}, "text", "Late"))).toBe(true));
  expect(rows("Loans").map((r) => chosen(control(r, "combobox", "Reader")))).toEqual(["Ada"]);
  expect(region("Loans").textContent).toContain("Atlas");
  expect(gone(() => control("Loans", "alert"))).toBe(true);"""
    )
    assert b2(good) == []
    # The same feature after the filters.
    assert kit_faults(in_test('control("Loans", "button", "Sort");'), NAMES, "b2", []) == []


def test_the_imports() -> None:
    def said(line: str) -> list[tuple[bool, str]]:
        return [(never, x) for _, never, x in b2(f"{line}\n")]

    for line in (
        'import { screen, within } from "@testing-library/react";',
        'import App from "../../web/src/App";',
        'import { place } from "./kit/find";',
        'const { default: App } = await import("../../web/src/App.tsx");',
        'import * as kit from "./kit/page";',
        'import { row as line } from "./kit/page";',
        'import { expect, test, vi } from "vitest";',
    ):
        assert [never for never, _ in said(line)] == [False], line
    ((never, why),) = said('import { rows, findRow } from "./kit/page";')
    assert never and "the kit has no `findRow`; it has open, reload, region" in why


def test_the_example_keeps_the_rules_and_the_notes_name_every_helper() -> None:
    assert kit_faults(EXAMPLE, listed(EXAMPLE_NAMES), "w2", []) == []
    assert file_problems("accept_hello.tsx", EXAMPLE, Limits(), feature="hello") == []
    assert wide_queries(EXAMPLE) == []
    page = page_kit({}, {})["page.tsx"]
    has = set(re.findall(r"^export (?:async )?(?:function|const) (\w+)", page, re.MULTILINE))
    has |= {"control", "gone", "region", "row", "rows"}
    assert set(HELPERS) == has
    assert all(re.search(rf"\b{name}\b", NOTES) for name in HELPERS)


def test_the_names_for_the_writer_of_a_test() -> None:
    text = calls_text(NAMES, "b2", ["b3"], "names.json", ["/api/racks", "/api/loans"])
    assert "take as the path: `/api/racks`, `/api/loans`" in text
    assert '`row("Loans", TITLE)`, `rows("Loans")`: TITLE is the title of one of /loans' in text
    assert (
        '`control(row("Loans", TITLE), "text", "Late")`, comes later, built by this feature' in text
    )
    assert '`control(row("Racks", NAME), "button", "{name}")`, whose name is what the row' in text
    assert "Sort" not in text and "Filters" not in text and "b3 come" in text
    assert text.index('region("Loans")') < text.index('region("Racks")')  # its own first
    many = NAMES.regions[1:2] * 200
    long = calls_text(PageNames("web", many, ()), "b2", [], "names.json")
    assert len(long) < 7500 and "more: read names.json" in long
    # Whoever builds it hears that the name is data.
    assert 'button "{name}" (its name is the name itself)' in part_of(NAMES, "b1")


def test_the_lines_that_go_back() -> None:
    found = kit_faults(HEAD + 'control("Loans", "text", "x");\n' * 20, NAMES, "b2", [])
    text = faults_text(found)
    assert text.count("\n- ") == 12 and text.endswith("… and 8 more")

# SPDX-License-Identifier: AGPL-3.0-or-later
"""Whose fault a red test of vitest is: the test's own, or that of the page. The outputs are in
the form in which vitest 5 prints them, with made-up files."""

from __future__ import annotations

import pytest

from llm_gate.agent.generate import count_tests
from llm_gate.agent.judgekit import run_problem

TEST = "../../acceptance/shop/accept_f1.tsx"
KIT = "../../acceptance/shop/kit"
DOM = "node_modules/@testing-library/dom/dist"
RULE = "⎯" * 24
OWN = "a test fails by a mistake of its own: "


def printed(*failures: str, ran: bool = True, name: str = "f1 a") -> str:
    """The whole output of a run in which each of ``failures`` is one failed test."""
    n = len(failures)
    tests = f"{n} failed ({n})" if ran else "no tests"
    head = f" FAIL  {TEST} > {name}" if ran else f" FAIL  {TEST} [ {TEST} ]"
    parts = [f"{head}\n{f.strip()}\n\n{RULE}[{i}/{n}]⎯\n" for i, f in enumerate(failures, 1)]
    return f"""
 RUN  v5.1.2 /work/apps/shop

 ❯ {TEST} ({f"{n} tests | {n} failed" if ran else "0 test"}) 34ms

 Test Files  1 failed (1)
      Tests  {tests}
   Duration  557ms (environment 72%, setup 13%)

stderr | {TEST} > {name}
TypeError: said by the page on its console
 ❯ {TEST}:1:1

⎯⎯⎯⎯⎯⎯⎯ Failed {"Tests" if ran else "Suites"} {n} ⎯⎯⎯⎯⎯⎯⎯

""" + "\n".join(parts)


def problem(output: str) -> str:
    return run_problem(output, *count_tests(output))


NO_VALUE = f"""
TypeError: Cannot read properties of undefined (reading 'length')
 ❯ {TEST}:6:12
      4|   await open();
      5|   const x: any = undefined;
      6|   expect(x.length).toBe(1);
       |            ^
      7| }});
"""
NO_ARRAY = f"""
TypeError: items.map is not a function
 ❯ textsOf {TEST}:3:32
      2| import {{ open }} from "./kit/page";
      3| const textsOf = (items: any) => items.map((x: any) => x.textContent);
       |                                       ^
 ❯ {TEST}:6:10
"""
WAITED = f"""
TypeError: document.querySelectorAll(...).map is not a function

Ignored nodes: comments, script, style
\x1b[36m<html>\x1b[39m
  \x1b[36m<body />\x1b[39m
\x1b[36m</html>\x1b[39m
 ❯ {TEST}:5:74
      5|   await eventually(() => expect((document.querySelectorAll("li") as an…
       |                                                                          ^
 ❯ seen.timeout {KIT}/page.tsx:107:22
 ❯ checkCallback {DOM}/wait-for.js:124:77
"""
NO_NAME = f"""
ReferenceError: missing is not defined
 ❯ {TEST}:5:10
      5|   expect(missing).toBe(1);
       |          ^
"""
KIT_ERROR = f"""
KitError: no region "Shelves" in names.json; the names are: "Books"
 ❯ place {KIT}/find.ts:59:11
     59|     throw new KitError(`no region "${{where}}" in names.json; the names …
       |           ^
 ❯ region {KIT}/find.ts:95:54
 ❯ {TEST}:5:3
"""
STANDIN = f"""
Error: seed: /nothing is no collection
 ❯ Object.seed {KIT}/standin.mjs:274:35
    274|       if (!store.has(path)) throw new StandinError(`seed: ${{path}} is n…
       |                                   ^
 ❯ {TEST}:4:7
"""
BAD_PATTERN = f"""
SyntaxError: Invalid regular expression: /(/: Unterminated group
 ❯ {TEST}:4:3
"""


@pytest.mark.parametrize(
    "failure", [NO_VALUE, NO_ARRAY, WAITED, NO_NAME, KIT_ERROR, STANDIN, BAD_PATTERN]
)
def test_an_error_of_the_test_itself(failure: str) -> None:
    first = failure.strip().splitlines()[0]
    assert problem(printed(failure)) == OWN + first


ASSERTION = f"""
AssertionError: expected 'ReferenceError: a' to be 'TypeError: x.map is not a function' // Object.is equality

Expected: "TypeError: x.map is not a function"
Received: "ReferenceError: a"

 ❯ {TEST}:4:31
      4|   expect(said).toBe("TypeError: x.map is not a function");
       |                ^
"""
PAGE_THROWS = f"""
TypeError: Cannot read properties of undefined (reading 'map')
 ❯ List src/List.tsx:3:12
      3|   return items.map(String);
       |                ^
 ❯ renderWithHooks node_modules/react-dom/cjs/react-dom-client.development.js:8030:22
 ❯ {TEST}:5:3
"""
PAGE_ERROR = f"""
PageError: alert in "Books" is not on the page; of its names there are: combobox "Rack"
 ❯ one {KIT}/find.ts:42:21
 ❯ control {KIT}/find.ts:148:10
 ❯ {TEST}:5:3
"""
NO_NETWORK = f"""
TypeError: Failed to fetch
 ❯ fetch {KIT}/standin.mjs:260:28
 ❯ load src/App.tsx:9:20
"""
NOT_BUILT = """
Error: not built yet: apps/shop/src/App
 ❯ ../../ llm-gate-not-built:apps/shop/src/App::1:7
"""
NO_EXPORT = f"""
TypeError: total is not a function
 ❯ {TEST}:5:4
      4|   const {{ total }} = await import("../../apps/shop/src/cart");
      5|   expect(total([])).toBe(0);
       |          ^
"""
NO_JSON = f"""
SyntaxError: Unexpected end of JSON input
 ❯ {TEST}:5:20
      5|   const said = JSON.parse(run("list").stdout);
       |                     ^
"""
PAGE_UNREAD = """
Error: Transform failed with 1 error:

[PARSE_ERROR] Unexpected token
   ╭─[ apps/shop/src/App.tsx:4:14 ]

  Plugin: vite:oxc
  File: /work/apps/shop/src/App.tsx
 ❯ transformWithOxc node_modules/vite/dist/node/chunks/node.js:18371:19
"""


@pytest.mark.parametrize(
    "failure",
    [
        ASSERTION, PAGE_THROWS, PAGE_ERROR, NO_NETWORK, NOT_BUILT, NO_EXPORT, NO_JSON, PAGE_UNREAD,
        NO_EXPORT.replace("total is", "cart.total is"),
    ],
)  # fmt: skip
def test_a_failure_that_the_build_can_mend(failure: str) -> None:
    assert problem(printed(failure)) == ""


UNRESOLVED = """
Error: Failed to resolve import "../../src/App" from "acceptance/shop/accept_f1.tsx". Does the file exist?
  Plugin: vite:import-analysis
  File: /work/acceptance/shop/accept_f1.tsx:3:18
  2  |  import { App } from "../../src/App";
     |                      ^
 ❯ TransformPluginContext.error node_modules/vite/dist/node/chunks/node.js:20125:14
"""


#: As versions with esbuild say it, and the plugin of React.
OLDER = """
Error: Transform failed with 1 error:
/work/acceptance/shop/accept_f1.tsx:4:14: ERROR: Unexpected ";"
  Plugin: vite:esbuild
  File: /work/acceptance/shop/accept_f1.tsx:4:14
"""
OF_REACT = """
SyntaxError: /work/acceptance/shop/accept_f1.tsx: Unexpected token (4:14)
  Plugin: vite:react-babel
  File: /work/acceptance/shop/accept_f1.tsx:4:14
 ❯ constructor node_modules/@babel/parser/lib/index.js:365:19
"""


def test_a_page_that_is_not_there_is_no_mistake() -> None:
    said = problem(printed(UNRESOLVED, ran=False))
    assert said == "it cannot be loaded, or no test in it runs"  # as before


@pytest.mark.parametrize(
    ("failure", "why"),
    [
        (PAGE_UNREAD.replace("apps/shop/src/App.tsx", "acceptance/shop/accept_f1.tsx"),
         "Error: Transform failed with 1 error: [PARSE_ERROR] Unexpected token"),
        (OLDER, 'ERROR: Unexpected ";"'),
        (OF_REACT, "Unexpected token (4:14)"),
        (NO_VALUE, "TypeError: Cannot read properties of undefined"),  # outside of every test
    ],
)  # fmt: skip
def test_a_test_file_that_cannot_be_loaded(failure: str, why: str) -> None:
    said = problem(printed(failure, ran=False))
    assert said.startswith(OWN) and why in said, said


@pytest.mark.parametrize("failures", [(ASSERTION, NO_NAME), (NO_NAME, ASSERTION)])
def test_of_two_failures_the_own_mistake_is_told(failures: tuple[str, str]) -> None:
    """A build mends the other one, and never this one."""
    assert problem(printed(*failures)) == OWN + "ReferenceError: missing is not defined"


def test_an_error_after_the_test_went_on() -> None:
    late = f"\n⎯⎯⎯⎯⎯ Uncaught Exception ⎯⎯⎯⎯⎯\n{NO_NAME.lstrip()}\n"
    assert problem(printed(ASSERTION) + late) == OWN + "ReferenceError: missing is not defined"
    page = late.replace(TEST, "src/App.tsx")
    assert problem(printed(ASSERTION) + page) == ""


def test_colours_and_tests_that_fail_alike() -> None:
    said = printed(NO_NAME).replace(" FAIL  ", f" FAIL  {TEST} > f1 b\n FAIL  ")
    said = said.replace(" FAIL ", "\x1b[41m\x1b[1m FAIL \x1b[22m\x1b[49m")
    said = said.replace("ReferenceError", "\x1b[31m\x1b[1mReferenceError\x1b[22m")
    said = said.replace(" ❯ ", "\x1b[36m \x1b[2m❯\x1b[22m ")
    assert problem(said) == OWN + "ReferenceError: missing is not defined"

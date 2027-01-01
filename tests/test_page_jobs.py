# SPDX-License-Identifier: AGPL-3.0-or-later
"""``new.page_kit``: the names of a page and the rules of its filters are written by a model and
checked before any test of the page, then llm-gate writes the kit. The model and the packages of
the page are stand-ins."""

from __future__ import annotations

import copy
import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest
import yaml
from agent_fake import FakeModel, Reply
from test_cascade import _env  # noqa: F401 — autouse fixture
from test_ladder import rules
from test_new_kit import API, F2, PAGE, T2, VITEST, WEB, asked, generator, needs_node, one, venv
from test_new_project import files, git
from test_node_kit import package, tool
from test_page_place import PACKAGES
from test_page_standin import OVERDUE
from tiny_service import CONTRACT

from llm_gate.agent import generate
from llm_gate.agent import setup_run as sr
from llm_gate.agent.generate import NewConfig, Stage, StageError, stages_done
from llm_gate.agent.newjudge import NewGenerator
from llm_gate.agent.pagechecks import problems
from llm_gate.agent.pagejobs import (
    EXAMPLE_FEATURES,
    EXAMPLE_NAMES,
    EXAMPLE_RULES,
    PageKit,
    needs_rules,
    rules_job,
)
from llm_gate.agent.pagekit import routes_of
from llm_gate.agent.pagenames import read_names
from llm_gate.agent.pagerules import rules_problems
from llm_gate.agent.spec import ProjectSpec, Service, parse_spec

KIT = "acceptance/web/kit/"
NAMES, RULES, F1 = f"{KIT}names.json", f"{KIT}rules.json", "acceptance/web/accept_f1.tsx"
LIST: dict[str, Any] = {
    "version": 1,
    "page": "web",
    "regions": [
        {
            "role": "region",
            "name": "Books",
            "owner": "f1",
            "users": [],
            "shown": "start",
            "controls": [{"kind": "text", "name": "No books", "owner": "f1", "shown": "later"}],
            "row": {"role": "listitem", "collection": "/books", "key": "title", "controls": []},
        }
    ],
    "said": [
        {"feature": "f1", "word": "Atlas", "as": "data"},
        {"feature": "f1", "word": "Books", "as": "region"},
    ],
}
SPEC: dict[str, Any] = {
    "name": "books",
    "summary": "Keeps books.",
    "services": [WEB, API],
    "contracts": [{"path": "contracts/api.yaml", "provider": "api", "consumers": ["web"]}],
    "features": [
        {"id": "f1", "text": "a page", "acceptance": ['the page shows "Atlas" under "Books"']},
        {"id": "f2", "text": "lists them", "acceptance": ["GET /books answers 200"]},
    ],
    "setup": [
        {"command": "uv init --bare", "cwd": "api", "why": "x"},
        {"command": "npm create vite", "cwd": "web", "why": "x"},
    ],
}
#: Without the filter that is told only in words.
PLAIN = copy.deepcopy(CONTRACT)
PLAIN["paths"]["/books"]["get"]["parameters"].pop()
CONTRACTS, OFF = "Write the contracts between the services", "off"


def contract(data: Any) -> tuple[str, Reply]:
    text = yaml.safe_dump(data, sort_keys=False, default_flow_style=True, width=4000)
    return CONTRACTS, files(**{"contracts/api.yaml": text})


def gives(name: str, *data: Any) -> tuple[str, Callable[[], Reply]]:
    """The file ``name``: the first of ``data``, then the next one; the last one stays."""
    left = [x if isinstance(x, str) else json.dumps(x) for x in data]
    return one(name), lambda: files(**{name: left.pop(0) if len(left) > 1 else left[0]})


TESTS = ((one(F1), files(**{F1: PAGE})), (one(F2), files(**{F2: T2})))


def with_packages(*names: str) -> Any:
    def setup(step: Any, root: Path, cfg: Any, deadline: float) -> sr.SetupResult:
        app = root / step.cwd
        app.mkdir(parents=True, exist_ok=True)
        if step.cwd == "api":
            (app / "pyproject.toml").write_text('[project]\nname = "api"\nversion = "0"\n')
            venv(app, "pytest 9.0.0")
        else:
            (app / "src").mkdir()
            (app / "src/App.tsx").write_text("export default () => null;\n")
            manifest = {"name": "web", "devDependencies": dict.fromkeys(names, "1")}
            (app / "package.json").write_text(json.dumps(manifest))
            for n in names:
                package(app, n)
            tool(app, "vitest", VITEST)
        return sr.SetupResult(step.command, step.cwd, "ok", 0)

    return setup


@pytest.fixture(autouse=True)
def _judge_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(generate, "STAGES", ("init", "setup", "judge"))


def maker(
    fake: FakeModel, tmp_path: Path, mode: str = "auto", have: Any = PACKAGES, **kw: Any
) -> NewGenerator:
    cfg = NewConfig(
        judge_review=False,
        page_kit=mode,
        repair_tests="local",
        setup=sr.SetupConfig(sandbox=False),
    )
    spec: ProjectSpec = kw.pop("spec", None) or parse_spec(SPEC)
    return generator(fake, tmp_path, spec, cfg=cfg, setup_runner=with_packages(*have), **kw)


def jobs(fake: FakeModel) -> list[str]:
    """The file that each task asks for."""
    first = [x for x in asked(fake) if x.startswith("Write")]
    return [
        x.removeprefix("Write ONE file, ").partition(":")[0] if "ONE" in x else x[:39]
        for x in first
    ]


def told(fake: FakeModel, name: str) -> list[str]:
    """The tasks for the file ``name``."""
    out = [b["messages"][-1] for b in fake.bodies if len(b["messages"]) == 2]
    return [str(m["content"]) for m in out if str(m["content"]).startswith(one(name))]


# -- the requests ------------------------------------------------------------------------------------


def test_the_examples_of_the_requests_are_right() -> None:
    names, faults = read_names(EXAMPLE_NAMES)
    assert names is not None and not faults
    spec = ProjectSpec("shop", services=[Service("shop")], features=list(EXAMPLE_FEATURES))
    assert problems(names, spec, ["w1", "w2"], {"/items": ["id", "title"]}) == []

    def query(name: str, **schema: Any) -> dict[str, Any]:
        return {"name": name, "in": "query", "schema": schema}

    text, flag = {"type": "string"}, {"type": "boolean"}
    item = {"id": {"type": "integer"}, "title": text, "due_date": text, "done": flag}
    rows = {"type": "array", "items": {"type": "object", "properties": item}}
    answer = {"200": {"description": "x", "content": {"application/json": {"schema": rows}}}}
    status = query("status", type="string", enum=["open", "done", "any"])
    params = [query("overdue", **flag), status, query("from", **text), query("q", **text)]
    get: dict[str, Any] = {"parameters": params, "responses": answer}
    data = {"paths": {"/items": {"get": get}}}
    assert rules_problems(json.loads(EXAMPLE_RULES), routes_of(data)) == []

    assert needs_rules(data) and needs_rules(CONTRACT) and not needs_rules(PLAIN)
    get["parameters"] = [query("limit", type="integer")]
    assert not needs_rules(data)  # order and paging may stay open
    get["parameters"] = [*params, query("limit", type="integer")]
    job = rules_job(PageKit(Service("shop"), [], "api.yaml", data), spec)
    asks = job.text([])
    assert "- GET /items: status, one of open, done, any\n" in asks
    assert "- GET /items: limit, any value (integer); it may be left out" in asks
    assert job.problems("{") and "no JSON" in job.problems('{"a": "\\ud800"}')[0]


def test_the_setting() -> None:
    assert NewConfig().page_kit == NewConfig.from_config({"page_kit": False}).page_kit == OFF
    assert NewConfig.from_config({"page_kit": "auto"}).page_kit == "auto"
    for bad in (True, "on", None):
        with pytest.raises(ValueError, match=r"new\.page_kit"):
            NewConfig.from_config({"page_kit": bad})


# -- the judge stage --------------------------------------------------------------------------------


@needs_node
def test_without_a_kit_nothing_changes(tmp_path: Path) -> None:
    page = (one(F1), files(**{F1: PAGE}))
    with FakeModel(rules(contract(CONTRACT), page, TESTS[1])) as fake:
        g = maker(fake, tmp_path, OFF)
        r = g.run().data
        assert r["error"] == "", r["error"]
        assert jobs(fake) == [CONTRACTS[:39], F1, F2]
        assert "jest-dom (toBe" not in "".join(told(fake, F1))
    assert g.judge_parts() == 3
    judge = git(g.root, "show", "--name-only", "--format=", "HEAD").split()
    assert [n for n in judge if n.startswith("acceptance/web")] == [
        "acceptance/web.mk", F1, "acceptance/web/smoke.mjs", "acceptance/web/vitest.config.mjs",
    ]  # fmt: skip
    assert F1 in g.acceptance_files()


@needs_node
def test_a_bad_list_and_bad_rules_go_back(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wrong = copy.deepcopy(LIST)
    wrong["page"], wrong["regions"][0]["row"]["key"] = "api", "titel"
    half = copy.deepcopy(OVERDUE)
    del half["rules"]["GET /books"]["overdue"]["false"]  # type: ignore[attr-defined]
    steps = rules(
        contract(CONTRACT), gives(NAMES, wrong, LIST), gives(RULES, half, OVERDUE), *TESTS
    )
    seen: list[tuple[int, float]] = []
    with FakeModel(steps) as fake:
        g = maker(fake, tmp_path)
        need = g.need_judge_time

        def look(left: str) -> None:
            seen.append((g.judge_parts(), g.stage_deadline))
            need(left)

        monkeypatch.setattr(g, "need_judge_time", look)
        r = g.run().data
        assert r["error"] == "", r["error"]
        assert jobs(fake) == [CONTRACTS[:39], NAMES, NAMES, RULES, RULES, F1, F2]
        names, again = told(fake, NAMES)
        assert '- f1: "Atlas"' in names and "- /books: id (integer), title (string)" in names
        assert 'such a control has the name "{title}"' in names and "a region of its own" in names
        assert "this is wrong" not in names and "this is wrong" in again
        assert '- "page" is "api"; it must be "web"' in again
        assert '"/books" has no field "titel"' in again
        first, second = told(fake, RULES)
        assert "- GET /books: overdue, one of true, false" in first and "this is wrong" not in first
        assert '- GET /books: "overdue" has no rule for "false"' in second
        assert "jest-dom (toBe" in told(fake, F1)[0]
    # The contracts, the names, the rules and two features. Whether rules are needed is known
    # only when the contract is there: the time of the stage follows it.
    assert [n for n, _ in seen] == [4, *[5] * 6] and g.judge_parts() == 5
    assert seen[1][1] - seen[0][1] == pytest.approx(g.cfg.judge_feature_s)
    root = g.root
    assert json.loads((root / NAMES).read_text()) == LIST
    assert json.loads((root / RULES).read_text()) == OVERDUE
    routes = json.loads((root / KIT / "routes.json").read_text())
    assert not [h for h in routes["holes"] if h["kind"] == "filter"]
    # All of it is in the commit of the judge, and closed for builders.
    judge = git(root, "show", "--name-only", "--format=%s", "HEAD").split("\n")
    assert judge[0] == "llm-gate new: judge" and git(root, "status", "--porcelain") == ""
    there = {p.relative_to(root).as_posix() for p in (root / KIT).iterdir()}
    assert there <= set(judge) and {NAMES, RULES, f"{KIT}page.tsx", f"{KIT}setup.ts"} <= there
    assert "acceptance/**" in g.protected()
    assert set(g.acceptance_files()).isdisjoint(there) and F1 in g.acceptance_files()
    # Who builds the page knows the names as well; the service behind it has none.
    page, service = (g.feature_job(p) for p in g.all_parts())
    assert '- region "Books" (role region, there when the page opens): you build it' in page
    assert "The names on the page" not in service


@needs_node
def test_a_capital_letter_does_not_cost_a_try(tmp_path: Path) -> None:
    near = copy.deepcopy(LIST)
    near["regions"][0]["name"] = near["said"][1]["word"] = "books"
    with FakeModel(rules(contract(PLAIN), gives(NAMES, near), *TESTS)) as fake:
        g = maker(fake, tmp_path)
        r = g.run().data
        assert r["error"] == "" and jobs(fake) == [CONTRACTS[:39], NAMES, F1, F2], r["error"]
    assert json.loads(git(g.root, "show", f"HEAD:{NAMES}")) == LIST


@needs_node
def test_the_stage_stops_and_a_resumed_run_keeps_what_is_good(tmp_path: Path) -> None:
    said: list[str] = []
    bad = {**LIST, "said": LIST["said"][:1]}
    problem = 'f1 says "Books": "said" does not tell what it is'
    with FakeModel(rules(contract(CONTRACT), gives(NAMES, bad), *TESTS)) as fake:
        g = maker(fake, tmp_path)
        r = g.run().data
        assert jobs(fake) == [CONTRACTS[:39], NAMES, NAMES, NAMES]
        assert f"no usable {NAMES} after 3 tries" in r["error"] and problem in r["error"]
        assert stages_done(g.root) == ["init", "setup"]
        assert not (g.root / KIT / "setup.ts").exists()

        # The list that is there goes back; the rules are bad three times.
        fake.bodies.clear()
        fake.script = rules(gives(NAMES, LIST), gives(RULES, "{}"), *TESTS)
        r = maker(fake, tmp_path, approved=[]).run().data
        assert jobs(fake) == [NAMES, RULES, RULES, RULES]
        assert problem in told(fake, NAMES)[0]
        assert f"no usable {RULES} after 3 tries" in r["error"], r["error"]
        assert 'must be an object with "version": 1' in r["error"]

        # The person mends the rules: nobody is asked for either file.
        fake.bodies.clear()
        (g.root / RULES).write_text(json.dumps(OVERDUE))
        r = maker(fake, tmp_path, approved=[], say=said.append).run().data
        assert r["error"] == "" and jobs(fake) == [F1, F2], r["error"]
    assert "      judge: the names on the page web … there already" in said
    assert json.loads((g.root / NAMES).read_text()) == LIST
    assert (g.root / KIT / "setup.ts").is_file()


@needs_node
def test_who_gets_no_kit(tmp_path: Path) -> None:
    two = {**SPEC, "contracts": [*SPEC["contracts"], {**SPEC["contracts"][0], "path": "b.json"}]}
    apart = [{**WEB, "depends_on": []}, API]
    alone = {**SPEC, "services": apart, "contracts": [{"path": "a.yaml", "provider": "api"}]}
    shown = {**SPEC, "features": SPEC["features"][1:]}
    cases: list[tuple[Any, Any, int]] = [
        (SPEC, PACKAGES, 1),
        (two, PACKAGES, 0),
        (alone, PACKAGES, 0),
        (shown, PACKAGES, 0),
        (SPEC, ("vitest", "react", "jsdom"), 0),
        (SPEC, (*PACKAGES[:4], "x"), 0),
    ]
    with FakeModel([]) as fake:
        for n, (data, have, kits) in enumerate(cases):
            g = maker(fake, tmp_path / str(n), spec=parse_spec(data))
            g.root.mkdir(parents=True)
            for step in parse_spec(SPEC).setup:
                with_packages(*have)(step, g.root, None, 0)
            assert len(g.page_kits()) == kits, (data, have)
            assert any("more than one interface" in x for x in g.notices) == (data is two)


@needs_node
def test_a_worker_that_fails_uses_up_a_try_and_a_dispute_never_opens_the_kit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The test imports the kit, and what a failing test imports may be corrected elsewhere."""
    test = PAGE.replace('from "vitest";\n', 'from "vitest";\nimport { open } from "./kit/page";\n')
    steps = rules(contract(PLAIN), gives(NAMES, LIST), (one(F1), files(**{F1: test})), TESTS[1])
    with FakeModel(steps) as fake:
        g = maker(fake, tmp_path)
        take, left = g.take_only, ["no answer"]

        def once(res: Any, names: list[str], *rest: Any) -> None:
            if names == [NAMES] and left:
                raise StageError(left.pop())
            take(res, names, *rest)

        monkeypatch.setattr(g, "take_only", once)
        r = g.run().data
        # A contract without such a filter: nobody is asked for rules.
        assert r["error"] == "" and jobs(fake)[1:] == [NAMES, NAMES, F1, F2], r["error"]
        assert "- no answer" in told(fake, NAMES)[1]
        assert g.judge_parts() == 4 and not (g.root / RULES).exists()

        page, before = f"{KIT}page.tsx", (g.root / KIT / "page.tsx").read_text()
        g.red = f" FAIL  ../{F1} > f1 shows the notes\n"
        fake.bodies.clear()
        fake.script = rules(("You are the judge, not the builder", files(**{page: "// mine\n"})))
        why = g.dispute(Stage("accept"), {("accept_f1.tsx", "f1 shows the notes")})
        job = str(fake.bodies[0]["messages"][-1]["content"])
        refusal = str(fake.bodies[1]["messages"][-1]["content"])
    assert (
        f"You may change only these files, and of the tests in them only the failing ones: {F1}."
        in job
    )
    assert why == "the judge keeps them all" and f"deny rule '{page}'" in refusal, (why, refusal)
    assert (g.root / page).read_text() == before and git(g.root, "status", "--porcelain") == ""
    # And when a change of it came through all the same, it is not taken.
    res = {"files_changed": [{"path": page, "change": "modified"}], "diff": ""}
    said, _ = g.repair_problem(res, g.acceptance_files(), {F1}, set())
    assert said == f"it changes files that no failing test uses: {page}"


# -- the tests of a page with a kit ------------------------------------------------------------------

#: Another feature of the page, built after f1.
MORE: dict[str, Any] = copy.deepcopy(SPEC)
MORE["features"].append({"id": "f3", "text": "sorts", "acceptance": ['"Sort" sorts them']})
SORTED = copy.deepcopy(LIST)
SORTED["regions"][0]["users"] = ["f3"]
SORTED["regions"][0]["controls"].append(
    {"kind": "button", "name": "Sort", "owner": "f3", "shown": "start"}
)
SORTED["said"].append({"feature": "f3", "word": "Sort", "as": "control"})
F3 = "acceptance/web/accept_f3.tsx"
KIT_TEST = """\
// feature f1
import { expect, test } from "vitest";
import { control, eventually, open, press, row } from "./kit/page";
test("f1 shows the notes", async () => {
  await open();
  await eventually(() => row("Books", "Atlas"));
  LINE
  expect(1).toBe(2);
});
"""
PAST = KIT_TEST.replace("LINE", 'document.querySelector("li");')
EARLY = KIT_TEST.replace("LINE", 'press(control("Books", "button", "Sort"));')
CLEAN = KIT_TEST.replace("  LINE\n", "")


@needs_node
def test_the_writer_of_a_test_is_told_of_the_kit_alone(tmp_path: Path) -> None:
    third = (one(F3), files(**{F3: PAGE.replace("f1", "f3")}))
    steps = rules(contract(PLAIN), gives(NAMES, SORTED), gives(F1, EARLY, CLEAN), TESTS[1], third)
    with FakeModel(steps) as fake:
        g = maker(fake, tmp_path, spec=parse_spec(MORE))
        r = g.run().data
        assert r["error"] == "" and jobs(fake)[1:] == [NAMES, F1, F1, F2, F3], r["error"]
        (first, again), (last,) = told(fake, F1), told(fake, F3)
        api = told(fake, F2)[0]
    assert '`row("Books", TITLE)`' in first and "f3 come later" in first and "Sort" not in first
    assert 'from "./kit/page"' in first and "Only `./kit/page`, and `expect`" in first
    for other in ("screen.", "stubGlobal", "within(", "what is installed. No test runner"):
        assert other not in first, other
    # A name of a later feature goes back, with its line.
    assert 'line 7: `control("Books", "button", "Sort")`: button "Sort" is built by f3' in again
    assert '`control("Books", "button", "Sort")`' in last  # its own test may use it
    assert "kit/page" not in api
    # So do the reviewer and the builders hear of it.
    page = g.all_parts()[0]
    assert '`row("Books", TITLE)`' in g.review_spec(page) and "./kit/page" in g.feature_job(page)
    assert plain_text(g, F1) == CLEAN and not any("kit" in x for x in g.notices)


def plain_text(g: NewGenerator, name: str) -> str:
    return (g.root / name).read_text("utf-8")


@needs_node
def test_a_test_that_stays_past_the_kit_is_taken_and_one_that_cannot_pass_is_not(
    tmp_path: Path,
) -> None:
    steps = rules(
        contract(PLAIN), gives(NAMES, SORTED), gives(F1, PAST), TESTS[1], (one(F3), files())
    )
    with FakeModel(steps) as fake:
        g = maker(fake, tmp_path / "a", spec=parse_spec(MORE))
        g.run()
        assert jobs(fake)[2:4] == [F1, F1]
        assert "line 7: `document.querySelector" in told(fake, F1)[1]
    assert plain_text(g, F1) == PAST  # the feature can still be built
    assert any(x.startswith(f"{F1}: line 7: `document") for x in g.notices)

    # A correction may not go that way either, and not use what is not there yet.
    assert g.asks_whole_page(F1, PAST, PAST) == ""
    for new, why in ((PAST, "line 7: `document"), (EARLY, "is built by f3")):
        assert why in g.asks_whole_page(F1, new, CLEAN)

    # A kit from before, which no test was to use alone: its tests are judged as they were.
    kit = g.root / KIT / "page.tsx"
    kit.write_text(kit.read_text().replace("export function chosen(", "function one("))
    assert g.past_kit(F1, PAST) is None and g.asks_whole_page(F1, PAST) == ""

    steps = rules(
        contract(PLAIN), gives(NAMES, SORTED), gives(F1, EARLY), TESTS[1], (one(F3), files())
    )
    with FakeModel(steps) as fake:
        g = maker(fake, tmp_path / "b", spec=parse_spec(MORE))
        g.run()
        assert jobs(fake)[2:4] == [F1, F1]
    assert not (g.root / F1).exists() and "is built by f3" in g.dropped[F1]


@needs_node
def test_a_page_test_is_mended_and_may_go_back_twice(tmp_path: Path) -> None:
    """While its faults change: the same ones again end it (the test above)."""
    unread = KIT_TEST.replace("LINE", 'press(control("Books", "button", "Nope"));')
    # `chosen` is not imported, and the path has no /api: nobody is asked for that.
    small = KIT_TEST.replace("LINE", "chosen(it);").replace(
        "  await open", "  api.rows('books/');\n  await open"
    )
    third = (one(F3), files(**{F3: PAGE.replace("f1", "f3")}))
    said: list[str] = []
    steps = rules(
        contract(PLAIN), gives(NAMES, SORTED), gives(F1, EARLY, unread, small), TESTS[1], third
    )
    with FakeModel(steps) as fake:
        g = maker(fake, tmp_path, spec=parse_spec(MORE), say=said.append)
        r = g.run().data
        assert r["error"] == "" and jobs(fake)[1:] == [NAMES, F1, F1, F1, F2, F3], r["error"]
    text = plain_text(g, F1)
    assert "import { chosen, api, control," in text and 'api.rows("/books")' in text
    (line,) = [x for x in said if "feature f1 … llm-gate mended" in x]
    assert '`"/books"`' in line and "`chosen`" in line


@needs_node
def test_who_uses_a_region_is_built_after_its_owner(tmp_path: Path) -> None:
    turned = copy.deepcopy(SORTED)
    turned["regions"][0].update(owner="f3", users=["f1"])
    third = (one(F3), files(**{F3: PAGE.replace("f1", "f3")}))
    first = (one(F1), files(**{F1: EARLY}))  # f3 comes before it now
    with FakeModel(rules(contract(PLAIN), gives(NAMES, turned), first, TESTS[1], third)) as fake:
        g = maker(fake, tmp_path, spec=parse_spec(MORE))
        r = g.run().data
        assert r["error"] == "" and jobs(fake)[1:] == [NAMES, F1, F2, F3], r["error"]
    built = [t.id for t in g.tasks_for(g.all_parts(), [], False)]
    assert built == ["f2", "f3", "f1"]
    (g.root / F3).unlink()  # without a test it is not built, nor is what stands in its region
    assert g.untested() == ["f3"] and g.waiting() == ["f1"]


#: f3 gives each book a reader, and the list has the choice beside the books.
OWNED: dict[str, Any] = copy.deepcopy(SPEC)
OWNED["features"].append({"id": "f3", "text": "Change the reader of a book.", "acceptance": []})
BESIDE = copy.deepcopy(LIST)
BESIDE["regions"][0]["users"] = ["f3"]
BESIDE["regions"][0]["controls"].append(
    {"kind": "combobox", "name": "Reader", "owner": "f3", "shown": "start"}
)
READER = """\
// feature f3
import { expect, test } from "vitest";
import { api, chosen, control, open, row } from "./kit/page";
test("f3 a reader is chosen", async () => {
  api.seed("/books", [{ title: "Atlas" }]);
  await open();
  row("Books", "Atlas");
  expect(chosen(control(WHERE, "combobox", "Reader"))).toBe("Ada");
});
"""
IN_ROW, OF_REGION = (READER.replace("WHERE", x) for x in ('row("Books", "Atlas")', '"Books"'))


@needs_node
def test_a_control_of_each_row_is_put_into_the_row_before_the_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The list and the test are from before that was looked for. No model is asked."""
    first, third = (one(F1), files(**{F1: CLEAN})), (one(F3), files(**{F3: IN_ROW}))
    steps = rules(contract(PLAIN), gives(NAMES, BESIDE), first, TESTS[1], third)
    with FakeModel(steps) as fake:
        g = maker(fake, tmp_path, spec=parse_spec(OWNED))
        g.run()
    monkeypatch.setattr(g, "proves_nothing", lambda *_: "")  # the stand-in for vitest knows no f3
    listed = plain_text(g, NAMES)
    assert json.loads(listed)["regions"][0]["row"]["controls"][0]["name"] == "Reader"

    def before(test: str) -> Stage:
        (g.root / NAMES).write_text(json.dumps(BESIDE, indent=2, ensure_ascii=False) + "\n")
        (g.root / F3).write_text(test)
        git(g.root, "add", "-A")
        git(g.root, "commit", "-qm", "as it was")
        g.notices.clear()
        return Stage("build")

    two = OF_REGION.replace('{ title: "Atlas" }', '{ title: "Atlas" }, { title: "Maps" }')
    g.put_into_rows(stage := before(two))  # which row is meant?
    assert plain_text(g, F3) == two and "Delete that test and let" in "".join(g.notices)
    assert json.loads(plain_text(g, NAMES)) == BESIDE and not stage.repairs

    stage = before(OF_REGION)
    g.put_into_rows(stage)
    g.put_into_rows(stage)
    assert (plain_text(g, NAMES), plain_text(g, F3)) == (listed, IN_ROW)
    assert [(x["test"], x["verdict"]) for x in stage.repairs] == [
        ("f3 a reader is chosen", "corrected")
    ]
    assert git(g.root, "status", "--porcelain") == "" and len(g.notices) == 1, g.notices

    # A judge's correction that asks the region is mended as a new test is.
    (g.root / F3).write_text(IN_ROW.replace("Ada", "Bo"))
    git(g.root, "commit", "-qam", "another test")
    old = g.acceptance_files()
    (g.root / F3).write_text(OF_REGION)
    diff = git(g.root, "diff") + "\n"
    git(g.root, "checkout", "-q", "--", F3)
    better = g.better_repair(diff, old)
    assert (
        '+  expect(chosen(control(row("Books", "Atlas"), "combobox", "Reader"))).toBe("Ada");'
        in (better)
    )
    assert g.better_repair(better, old) == ""

# SPDX-License-Identifier: AGPL-3.0-or-later
"""``new.repair_tests``: a judge of its own looks at failing acceptance tests, and
what llm-gate takes of its correction (docs/NEW-PROJECT.md §4). Fake models only."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, text, tools
from test_cascade import FakeSup, _env  # noqa: F401 — autouse fixture
from test_new_project import (  # noqa: F401 — _quick_git is an autouse fixture
    CLI_ACCEPTANCE,
    CLI_BUILT,
    CLI_JUDGE,
    DOCS,
    FIXTURES,
    README,
    REPAIR,
    _quick_git,
    built_once,
    by_rules,
    by_stage,
    cli,
    files,
    generator,
    git,
    script,
    spec_of,
    stop_at,
)

from llm_gate.agent.generate import (
    Generator,
    NewConfig,
    docs_problems,
    repair_lines,
    repair_mode,
    stages_done,
    written_anew,
)
from llm_gate.agent.setup_run import SetupConfig
from llm_gate.agent.supervisor import Verdict
from llm_gate.agent.testguard import (
    failing_tests,
    read_tests,
    used_by,
    verdicts,
    weakened,
    wrong_tests,
)
from llm_gate.agent.workspace import WorkspaceError

DISPUTE = "You are the judge, not the builder"
TEST = "acceptance/test_acceptance.py"
F2 = "test_f2_missing_file"
#: Contradicts the specification, which says `no such file`.
WRONG = CLI_ACCEPTANCE.replace('"no such file", r.stderr', '"No Such File", r.stderr')
SAID = f"WRONG TEST: {TEST}::{F2} — the specification says prints `no such file`"
WHY = f"TEST {TEST}::{F2} — corrected — prints `no such file` on standard error"


def answer(content: str, final: str = WHY, path: str = TEST) -> Any:
    """The judge writes ``content`` and ends with ``final``."""
    return tools(("write", {"path": path, "content": content})), final


def run(
    tmp_path: Path,
    mode: str,
    reply: Any = None,
    *,
    acceptance: str = WRONG,
    built: str = CLI_BUILT,
    accept: Any = None,
    more: dict[str, str] | None = None,
    **kw: Any,
) -> tuple[dict[str, Any], Path, list[str]]:
    """The generation from its ``accept`` stage on: what is before that is built once for each
    ``acceptance``, ``built`` and ``more``. The result, the project and what the models were
    asked. (The test of the option is one run from start to end.)"""
    judge = {**CLI_JUDGE, TEST: acceptance, **(more or {})}
    first, final = reply or (text("never"), "")
    never = text("never")
    rest = script(never, never, (DISPUTE, first), (REPAIR, accept or text(SAID)))

    def build(at: Path) -> None:
        with FakeModel(script(files(**judge), files(**{"wordtool.py": built}))) as fake:
            stop_at(generator(fake, at, spec_of("cli-tool")), "accept").run()
        assert stages_done(at / "work" / "p")[-1] == "build"

    root, _ = built_once(tmp_path, (__file__, built, *judge.items()), build)

    def pick(body: dict[str, Any], idx: int) -> Any:
        asked = [str(m["content"]) for m in body["messages"] if m["role"] == "user"]
        if body["messages"][-1]["role"] == "tool" and DISPUTE in asked[-1]:
            return text(final)
        if callable(first) and DISPUTE in asked[-1]:
            return first(body, idx)
        return rest(body, idx)

    spec = replace(spec_of("cli-tool"), privacy=kw.pop("privacy", "private"))
    if spec.privacy != "private":
        own = root / ".llm-gate/project.yaml"
        own.write_text(own.read_text().replace("privacy: private", f"privacy: {spec.privacy}"))
        git(root, "commit", "-qam", "another class")
    names = ("repair_max_tests", "repair_max_lines", "accept_repairs")
    limits = {k: kw.pop(k) for k in names if k in kw}
    cfg = NewConfig(repair_tests=mode, setup=SetupConfig(sandbox=False), **limits)
    rules = kw.pop("commands", "") == "rules"
    with FakeModel(pick) as fake:
        if rules:  # without the sandbox that a new project has by default
            kw["worker"] = by_rules(fake, tmp_path)
        r = generator(fake, tmp_path, spec, cfg=cfg, **kw).run().data
        asked = [str(b["messages"][-1]["content"]) for b in fake.bodies]
    return r, root, asked


def disputes(asked: list[str]) -> int:
    return sum(DISPUTE in a for a in asked)


# -- off ---------------------------------------------------------------------------------------


def test_off_is_the_default_and_asks_no_judge(tmp_path: Path) -> None:
    r, root, asked = run(tmp_path, "off")
    accept = r["stages"][4]
    assert (accept["status"], accept["repairs"], disputes(asked)) == ("failed", [], 0)
    assert len(accept["runs"]) == 1 and stages_done(root)[-1] == "build"
    assert "no acceptance test was corrected" not in r["error"]
    assert f"the worker says an acceptance test is wrong: {TEST}::{F2} — the spec" in r["error"]
    assert "; see --repair-tests" in r["error"]
    assert "corrected" not in git(root, "log", "--format=%s")


def test_the_setting_and_its_option(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert NewConfig().repair_tests == NewConfig.from_config({"repair_tests": False}).repair_tests
    assert repair_mode("local") == "local"
    for bad in (True, "on", None):
        with pytest.raises(ValueError, match=r"new\.repair_tests"):
            repair_mode(bad)
    args = ("--spec", str(FIXTURES / "cli-tool.yaml"), "--repair-tests")
    judge = {**CLI_JUDGE, TEST: WRONG}
    fixed = files(**{TEST: CLI_ACCEPTANCE})
    steps = script(files(**judge), files(**{"wordtool.py": CLI_BUILT}), (DISPUTE, fixed))
    with FakeModel(steps) as fake:
        code, out = cli(fake, tmp_path, *args, "local")
    assert code == 3 and "was corrected by a local model" in out, out
    with pytest.raises(SystemExit):
        cli(fake, tmp_path, *args, "always")


# -- a correction is taken ---------------------------------------------------------------------


def test_a_wrong_test_is_corrected_in_a_commit_of_its_own(tmp_path: Path) -> None:
    r, root, asked = run(tmp_path, "local", answer(CLI_ACCEPTANCE))
    assert r["error"] == "" and (r["status"], r["exit_code"]) == ("unreviewed", 3), r
    accept = r["stages"][4]
    assert accept["status"] == "unreviewed" and "local model corrected" in accept["detail"]
    (row,) = accept["repairs"]
    assert (row["test"], row["file"], row["verdict"]) == (F2, TEST, "corrected")
    assert "prints `no such file`" in row["reason"]
    assert any(F2 in n and "was corrected by a local model" in n for n in r["notices"])
    subjects = git(root, "log", "--format=%s").splitlines()
    assert subjects[1:3] == [
        "llm-gate new: accept",
        "llm-gate new: acceptance tests corrected",
    ]
    assert git(root, "show", "--format=", "--name-only", "HEAD~2").split() == [TEST]
    assert (root / TEST).read_text() == CLI_ACCEPTANCE
    # The judge read what the builder said; one ladder, one judge, no more.
    (job,) = [a for a in asked if DISPUTE in a]
    assert SAID.removeprefix("WRONG TEST: ") in job and "no such file" in job
    assert [x["kind"] for x in accept["runs"]] == ["ladder", "cascade"]


def test_what_is_left_after_a_correction_gets_one_more_round(tmp_path: Path) -> None:
    broken = CLI_BUILT.replace("print(len(", "print(1 + len(")

    def mend() -> Any:
        return files(**{"wordtool.py": CLI_BUILT})

    r, root, asked = run(tmp_path, "local", answer(CLI_ACCEPTANCE), built=broken, accept=mend)
    assert r["error"] == "" and disputes(asked) == 1, r
    accept = r["stages"][4]
    assert [x["kind"] for x in accept["runs"]] == ["ladder", "cascade", "ladder"]
    assert {x["test"]: x["verdict"] for x in accept["repairs"]} == {
        "test_f1_counts": "kept",
        F2: "corrected",
    }
    assert accept["status"] == "unreviewed"
    assert (root / "wordtool.py").read_text() == CLI_BUILT


def test_no_ladder_is_left_and_the_judge_is_still_asked(tmp_path: Path) -> None:
    r, _, _ = run(tmp_path, "local", answer(CLI_ACCEPTANCE), accept_repairs=0)
    assert r["error"] == "" and [x["kind"] for x in r["stages"][4]["runs"]] == ["cascade"]


def test_a_correction_stays_and_a_resumed_run_still_names_it(tmp_path: Path) -> None:
    broken = CLI_BUILT.replace("print(len(", "print(1 + len(")
    r, root, _ = run(tmp_path, "local", answer(CLI_ACCEPTANCE), built=broken)
    assert by_stage(r)["accept"] == "failed" and (root / TEST).read_text() == CLI_ACCEPTANCE
    assert git(root, "status", "--porcelain") == ""
    mend = files(**{"wordtool.py": CLI_BUILT})
    with FakeModel(script(text("no"), text("no"), (REPAIR, mend))) as fake:
        again = generator(fake, tmp_path, spec_of("cli-tool")).run().data
    accept = again["stages"][4]
    assert again["error"] == "" and accept["status"] == "unreviewed", again
    assert accept["repairs"] == [] and "local model corrected" in accept["detail"]


def test_a_correction_that_cannot_be_committed_is_undone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no(*_a: Any) -> str:
        raise WorkspaceError("no commit today")

    monkeypatch.setattr(Generator, "commit_repair", no)
    r, root, _ = run(tmp_path, "local", answer(CLI_ACCEPTANCE))
    assert "no acceptance test was corrected: no commit today" in r["error"]
    assert (root / TEST).read_text() == WRONG and git(root, "status", "--porcelain") == ""


# -- … or not ----------------------------------------------------------------------------------

BODY = '        r = run("missing.txt")\n'
ASSERTS = '        self.assertIn("No Such File", r.stderr)\n'
BAD: dict[str, tuple[str, str]] = {
    "skip": (WRONG.replace(BODY, '        self.skipTest("x")\n' + BODY), "leaves tests out"),
    "deleted": (WRONG[: WRONG.index("    def test_f2")], "a test is gone or renamed"),
    "fewer assertions": (WRONG.replace(ASSERTS, ""), "fewer assertions"),
    "always true": (WRONG.replace(ASSERTS, "        assert True\n"), "cannot fail"),
    "commented out": (
        WRONG.replace(ASSERTS, "        #" + ASSERTS.strip() + "\n"),
        "commented out",
    ),
    "a way out": (WRONG.replace(BODY, BODY + "        return\n"), "new way past"),
    "another test": (WRONG.replace('"one two three"', '"one two  three"'), "does not fail, but"),
    "a tautology": (
        WRONG.replace("r.returncode, 2", "len(r.args), 3").replace(
            '"No Such File", r.stderr', '"missing", str(r.args)'
        ),
        "where nothing is built, these tests do not fail any more",
    ),
    "too long": (WRONG + "# more\n" * 61, "61 lines"),
}


@pytest.mark.parametrize("how", [k for k in BAD if k not in ("a tautology", "too long")])
def test_what_weakens_a_test_is_named(how: str) -> None:
    content, why = BAD[how]
    assert why in "; ".join(weakened(TEST, WRONG, content, {F2}).problems)


@pytest.mark.parametrize("how", ["skip", "deleted", "a tautology", "too long"])
def test_a_correction_that_weakens_is_thrown_away(tmp_path: Path, how: str) -> None:
    content, why = BAD[how]
    assert content != WRONG
    r, root, asked = run(tmp_path, "local", answer(content))
    assert by_stage(r)["accept"] == "failed" and r["exit_code"] == 1
    assert "the acceptance tests fail; " in r["error"], r["error"]
    assert "no acceptance test was corrected: " in r["error"] and why in r["error"], r["error"]
    # The judge hears why, and tries once more.
    first, again = [a for a in asked if DISPUTE in a]
    assert "was thrown away" not in first and why in again.split("was thrown away")[1]
    assert content.splitlines()[-1] in again and (root / TEST).read_text() == WRONG
    assert git(root, "status", "--porcelain") == "" and stages_done(root)[-1] == "build"
    assert "corrected" not in git(root, "log", "--format=%s")
    assert "corrected" not in {x["verdict"] for x in r["stages"][4]["repairs"]}


def test_the_judge_may_write_nothing_but_the_failing_tests(tmp_path: Path) -> None:
    writes = ["wordtool.py", "Makefile", "new.py", "smoke/test_smoke.py", ".llm-gate/checks.yaml"]
    first = tools(*(("write", {"path": p, "content": "x = 1\n"}) for p in writes))
    r, root, _ = run(tmp_path, "local", (first, "done"))
    refused = {Path(c["target"]).name for c in r["refused"] if c["task"] == "the disputed tests"}
    assert refused == {Path(p).name for p in writes}, r["refused"]
    assert "the judge keeps them all" in r["error"]
    assert (root / "wordtool.py").read_text() == CLI_BUILT


def test_a_file_no_failing_test_uses_cannot_change(tmp_path: Path) -> None:
    """Written by a command, which the refusal of a write does not see. In a sandbox the file
    is read-only, so this is about `rules`."""
    other = "acceptance/other.py"
    # Only once the judge has corrected the test, so no earlier stage sees it.
    late = f"\tgrep -q 'No Such' {TEST} || echo '# more' >> {other}\n"
    make = CLI_JUDGE["Makefile"].replace("smoke:\n", f"smoke:\n{late}")
    first = tools(
        ("write", {"path": TEST, "content": CLI_ACCEPTANCE}), ("bash", {"command": "make smoke"})
    )
    more = {other: "X = 1\n", "Makefile": make}
    r, root, _ = run(tmp_path, "local", (first, WHY), more=more, commands="rules")
    assert f"files that no failing test uses: {other}" in r["error"], r["error"]
    assert (root / other).read_text() == "X = 1\n"


def test_the_judge_keeps_the_tests(tmp_path: Path) -> None:
    kept = f"TEST {TEST}::{F2} — kept — the product must print it"
    r, _, _ = run(tmp_path, "local", (text(kept), ""))
    (row,) = r["stages"][4]["repairs"]
    assert (row["verdict"], row["reason"]) == ("kept", "kept: the product must print it")
    assert "the judge keeps them all" in r["error"] and "must print it" in r["error"]


def test_the_number_of_corrected_tests_is_bounded(tmp_path: Path) -> None:
    r, _, _ = run(tmp_path, "local", answer(CLI_ACCEPTANCE), repair_max_tests=0)
    assert "new.repair_max_tests is 0" in r["error"]


def test_a_second_correction_is_taken_after_the_first_was_thrown_away(tmp_path: Path) -> None:
    said: list[str] = []

    def reply(body: dict[str, Any], idx: int) -> Any:
        said.append(str(body["messages"][-1]["content"]))
        return files(**{TEST: CLI_ACCEPTANCE if len(said) > 1 else BAD["too long"][0]})

    r, root, _ = run(tmp_path, "local", (reply, WHY))
    assert r["error"] == "" and (root / TEST).read_text() == CLI_ACCEPTANCE, r["error"]
    assert "61 lines" in said[1] and "at most 60 lines" in said[0]
    assert [x["verdict"] for x in r["stages"][4]["repairs"]] == ["refused", "corrected"]


def test_the_lines_of_a_correction_grow_with_the_tests_it_is_for(tmp_path: Path) -> None:
    assert NewConfig.from_config({"repair_max_lines": 20}).repair_max_lines == 20
    cap = NewConfig().repair_max_lines
    assert [repair_lines(cap, n) for n in (1, 2, 4, 40)] == [60, 90, 150, 150]
    assert repair_lines(20, 4) == 20
    old = "".join(f"line {n}\n" for n in range(100))
    kept = "".join(f"line {n}\n" for n in range(60)) + "x\n" * 40
    assert not written_anew("a.ts", old, kept)
    assert "60 of its 100 lines" in written_anew("a.ts", old, old[: old.index("line 40\n")])
    r, _, _ = run(tmp_path, "local", answer(CLI_ACCEPTANCE), repair_max_lines=1)
    assert "it changes 2 lines" in r["error"] and "new.repair_max_lines is 1" in r["error"]


# -- a helper ----------------------------------------------------------------------------------

HELPER = "acceptance/helpers.py"
HELPED = WRONG.replace("import pathlib", "import helpers, pathlib").replace(
    '"No Such File", r.stderr', '"no such file", helpers.said(r)'
)
SAYS = "def said(r):\n    return r.stderr{}\n"


@pytest.mark.parametrize("empty", [False, True])
def test_a_helper_can_be_corrected_but_not_emptied(tmp_path: Path, empty: bool) -> None:
    new = "def said(r):\n    r.returncode = 2\n    return 'no such file'\n"
    # The order of the two assertions lets an emptied helper hide the exit code.
    lines = HELPED.replace("self.assertEqual(r.returncode, 2)", "text = helpers.said(r)").replace(
        "helpers.said(r))", "text)\n        self.assertEqual(r.returncode, 2)"
    )
    r, root, _ = run(
        tmp_path,
        "local",
        answer(new if empty else SAYS.format(""), path=HELPER),
        acceptance=lines,
        more={HELPER: SAYS.format(".upper()")},
    )
    if empty:
        assert "do not fail any more" in r["error"] and F2 in r["error"], r
    else:
        assert r["error"] == "", r
        assert (root / HELPER).read_text() == SAYS.format("")
        assert any("a helper of acceptance tests" in n for n in r["notices"])


# -- supervised --------------------------------------------------------------------------------


def test_supervised_without_claude_takes_nothing(tmp_path: Path) -> None:
    sups = {"2": [FakeSup([])], "3": [FakeSup([Verdict("approve")] * 3)]}
    r, _, asked = run(tmp_path, "supervised", answer(CLI_ACCEPTANCE), supervisors=sups)
    assert by_stage(r)["accept"] == "failed" and disputes(asked) == 0
    assert "Claude may not be asked (the class private)" in r["error"]
    assert not sups["3"][0].calls and r["stages"][4]["repairs"] == []


@pytest.mark.parametrize("word", ["approve", "budget"])
def test_supervised_needs_the_word_of_claude(tmp_path: Path, word: str) -> None:
    def says(req: Any) -> Verdict:
        if req.mode != "review" or DISPUTE not in req.task:
            return Verdict("error", detail="not now")
        assert "no such file" in req.diff
        return Verdict(word)

    sups = {"2": [FakeSup([says] * 9)], "3": [FakeSup([says] * 9)]}
    r, root, _ = run(
        tmp_path,
        "supervised",
        answer(CLI_ACCEPTANCE),
        privacy="shareable",
        confirmed=True,
        supervisors=sups,
    )
    (row,) = r["stages"][4]["repairs"]
    if word == "approve":
        assert r["error"] == "" and row["verdict"] == "corrected", r
        assert any("approved by Claude" in n for n in r["notices"])
        assert r["stages"][4]["status"] == "ok"
    else:
        assert "Claude did not approve the change" in r["error"], r["error"]
        assert row["verdict"] == "refused" and (root / TEST).read_text() == WRONG


# -- the parts ---------------------------------------------------------------------------------

JS = """\
import test from "node:test";
import { get } from "./http.mjs";
test("f1: adds", async () => {
  const r = await get("/a)");
  assert.equal(r.status, 201); // it's (
});
test('f2: lists', () => { assert.ok(get("/")); });
"""
GO = """\
package acceptance

func TestF1Add(t *testing.T) {
\tif got := get("/}"); got != 201 {
\t\tt.Errorf("got %d", got)
\t}
}

func TestF2List(t *testing.T) { check(t, "/") }
"""


@pytest.mark.parametrize(
    ("name", "text", "old", "new", "why"),
    [
        ("a.test.mjs", JS, "201", "200", ""),
        ("a.test.mjs", JS, 'test("f1', 'test.skip("f1', "leaves tests out"),
        ("a.test.mjs", JS, 'test("f1', 'test.only("f1', "leaves tests out"),
        ("a.test.mjs", JS, "  assert.equal", "  // assert.equal", "commented out"),
        ("a.test.mjs", JS, "r.status, 201", "true, true", "cannot fail"),
        ("a.test.mjs", JS, "  const r", "  return;\n  const r", "new way past"),
        ("a.test.mjs", JS, 'get("/"))', 'get("/x"))', "f2: lists does not fail, but"),
        ("a.test.mjs", JS, "f1: adds", "f1: add", "gone or renamed"),
        ("a_test.go", GO, "201", "200", ""),
        ("a_test.go", GO, "\tif got", '\tt.Skip("x")\n\tif got', "leaves tests out"),
        ("a_test.go", GO, "\tif got", "\treturn\n\tif got", "new way past"),
        ("a_test.go", GO, '\t\tt.Errorf("got %d", got)\n', "", "fewer assertions"),
        ("a_test.go", GO, "got != 201", "got != 201 && false", "cannot fail"),
        ("a.py", "def test_a():\n    assert f() == 1\n", "== 1", "== 2", ""),
        ("a.py", "def test_a():\n    assert f() == 1\n", "f() == 1", "f() == f()", "cannot fail"),
        ("a.py", "def test_a():\n    assert f() == 1\n", "== 1", "== 1 or True", "cannot fail"),
        ("a.py", "def test_a():\n    assert f() == 1\n", "assert f() == 1", "pass", "fewer"),
        (
            "a.py",
            "import pytest\n@pytest.mark.parametrize('x', [1, 2])\ndef test_a(x): assert f(x)\n",
            "[1, 2]",
            "[1]",
            "decorators",
        ),
        ("a.rs", "fn a() {}", "a", "b", "cannot read tests in .rs"),
    ],
)
def test_weakened(name: str, text: str, old: str, new: str, why: str) -> None:
    assert old in text
    failing = {"f1: adds", "TestF1Add", "test_a"}
    got = weakened(name, text, text.replace(old, new, 1), failing)
    assert why in "; ".join(got.problems) if why else got.problems == [], got
    if not why:
        assert len(got.tests) == 1 and not got.shared


def test_failing_tests_of_each_runner() -> None:
    py = "def test_f1_a(x):\n    assert x\ndef test_f2_b():\n    assert y\n"
    here = {"acceptance/a.test.mjs": JS, "acceptance/a_test.go": GO, "acceptance/test_a.py": py}

    def names(output: str) -> dict[str, bool]:
        return {t: itself for (_, t), itself in failing_tests(output, here).items()}

    assert names("FAILED ../acceptance/test_a.py::test_f1_a[x - 1] - assert 0") == {
        "test_f1_a": True
    }
    assert names("ERROR acceptance/test_a.py::test_f2_b - OSError") == {"test_f2_b": False}
    assert names("ERROR acceptance/test_a.py") == {}
    assert names("FAIL: test_f1_a (test_a.T.test_f1_a)\nERROR: test_f2_b (test_a.T)") == {
        "test_f1_a": True,
        "test_f2_b": True,
    }
    assert names("--- FAIL: TestF1Add (0.02s)\n--- PASS: TestF2List (0s)") == {"TestF1Add": True}
    assert names("not ok 1 - f1: adds\nok 2 - f2: lists") == {"f1: adds": True}
    assert names("\x1b[31m✖ f1: adds \x1b[90m(3.21ms)\x1b[39m\n✔ f2: lists (1ms)") == {
        "f1: adds": True
    }
    assert names("FAILED other/test_b.py::test_f1_a") == {}


def test_used_by_follows_imports() -> None:
    here = {
        "acceptance/test_a.py": "from acceptance._http import get\n",
        "acceptance/_http.py": "import wire\n",
        "acceptance/wire.py": "",
        "acceptance/conftest.py": "",
        "acceptance/test_b.py": "",
        "acceptance/a.test.mjs": JS,
        "acceptance/http.mjs": "",
    }
    assert used_by(here, ["acceptance/test_a.py"]) == {
        f"acceptance/{n}.py" for n in ("test_a", "_http", "wire", "conftest")
    }
    assert used_by(here, ["acceptance/a.test.mjs"]) == {
        "acceptance/a.test.mjs",
        "acceptance/http.mjs",
    }


def test_what_the_agents_say_is_read() -> None:
    said = "x\n- WRONG TEST: `acceptance/a.py::test_f1` - it says `ul`\nWRONG TEST: nothing\n"
    assert wrong_tests(said) == ["acceptance/a.py::test_f1 — it says `ul`"]
    got = verdicts("**TEST acceptance/a.py::test_f1 — corrected — 'a list'**\nTEST x — kept")
    assert list(got) == [("a.py", "test_f1")] and "a list" in got["a.py", "test_f1"]


# -- the documentation -------------------------------------------------------------------------


def test_docs_get_one_repair_with_the_exact_problem(tmp_path: Path) -> None:
    told: list[str] = []
    bad = README + "\nInstall with `make install`, test with `make test`.\n"
    good = script(files(**CLI_JUDGE), files(**{"wordtool.py": CLI_BUILT}))

    def pick(body: dict[str, Any], idx: int) -> Any:
        said = str(body["messages"][-1]["content"])
        if DOCS in said:
            told.append(said)
            if len(told) == 1:
                return files(**{"README.md": README, "AGENTS.md": bad})
        return good(body, idx)

    with FakeModel(pick) as fake:
        r = generator(fake, tmp_path, spec_of("cli-tool")).run().data
    assert r["error"] == "" and len(told) == 2, r
    assert "AGENTS.md names make targets that do not exist: install, test" in told[1]


def test_docs_may_say_that_a_target_does_not_exist(tmp_path: Path) -> None:
    (tmp_path / "Makefile").write_text(CLI_JUDGE["Makefile"])
    (tmp_path / "README.md").write_text(README)
    (tmp_path / "AGENTS.md").write_text(
        README + "There is no `make test` and no\n`make install` target; do not invent them.\n"
    )
    assert docs_problems(tmp_path) == []
    (tmp_path / "AGENTS.md").write_text(README + "There is no `make test`. Use `make unit`.\n")
    assert docs_problems(tmp_path) == ["AGENTS.md names make targets that do not exist: unit"]


def test_a_syntax_error_is_an_answer_and_no_crash() -> None:
    good, broken = "def test_a():\n    assert x\n", "def test_a(:\n"
    with pytest.raises(ValueError, match="line 1"):
        read_tests("t.py", broken)
    for pair in ((good, broken), (broken, good)):
        assert "cannot be read" in weakened("t.py", *pair, {"test_a"}).problems[0]
    files = {"a/t.py": broken, "a/u.py": good}
    assert failing_tests("FAILED a/t.py::test_a\nFAILED a/u.py::test_a", files) == {
        ("a/u.py", "test_a"): True
    }
    assert used_by(files, ["a/t.py"]) == {"a/t.py"}

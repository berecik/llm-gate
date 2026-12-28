# SPDX-License-Identifier: AGPL-3.0-or-later
"""The second look at an acceptance test: what a reviewer's answer is worth, and what happens
to a test in which it finds something."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest
import test_judge_kit as kit
from agent_fake import FakeModel, Reply, text
from test_add_module import add, make_project
from test_cascade import _env  # noqa: F401 — autouse fixture
from test_ladder import rules
from test_new_project import git, reply, settings_for

from llm_gate.agent.cascade import LocalWorker
from llm_gate.agent.generate import NewConfig
from llm_gate.agent.judgereview import Findings, assertions, read_review, review_text

SPEC = (
    "The feature f1: greets\nIt must be so:\n- it prints hello and the name\n- it ends with code 0"
)
TEST = """\
# feature f1
def test_f1():
    assert "hello Ada" in out
    assert out.count("\\n") == 3
    assert code == 0
"""


def row(line: int, sentence: str | None, why: str = "") -> dict[str, Any]:
    return {
        "line": line,
        "code": TEST.splitlines()[line - 1].strip(),
        "sentence": sentence,
        "why": why,
    }


def said(*rows: dict[str, Any], against: Any = ()) -> str:
    return "Here:\n" + json.dumps({"assertions": list(rows), "contradictions": list(against)})


GOOD = [row(3, "it prints hello and the name"), row(5, "It ends with code 0.")]


def test_only_what_the_specification_does_not_hold_is_found() -> None:
    assert not read_review(said(*GOOD), TEST, SPEC)
    found = read_review(said(*GOOD, row(4, None, "three lines")), TEST, SPEC)
    assert found.unbacked == ['line 4: `assert out.count("\\n") == 3` (three lines)']
    assert found.may_go == 1 and not found.against
    # A sentence that the reviewer made up backs nothing.
    found = read_review(said(row(4, "the output has exactly three lines")), TEST, SPEC)
    assert "a sentence that is not there" in found.unbacked[0]
    # An assertion that the reviewer made up is nobody's.
    other = {"line": 3, "code": "assert colour == 'red'", "sentence": None, "why": "x"}
    assert not read_review(said(*GOOD, other), TEST, SPEC)


def test_contradictions_need_lines_and_a_reason() -> None:
    two = {"lines": [3, 4], "why": "one line cannot be three"}
    found = read_review(
        said(*GOOD, against=[two, {"lines": [], "why": "x"}, {"lines": [99]}]), TEST, SPEC
    )
    assert found.against == ["lines 3, 4: one line cannot be three"] and found.may_go == 2


def test_contradictions_come_first() -> None:
    found = Findings(unbacked=["a", "b"], against=["c"])
    assert [x.rpartition(": ")[2] for x in found.lines()] == ["c", "a", "b"]
    assert "a step that cannot happen" in " ".join(review_text("t.py", TEST, SPEC).split())


@pytest.mark.parametrize(
    "answer", ["Nothing to do.", "{}", '{"assertions": []}', '{"assertions": 3}']
)
def test_an_answer_that_is_no_review(answer: str) -> None:
    with pytest.raises(ValueError, match="assertion"):
        read_review(answer, TEST, SPEC)


def test_assertions_are_counted() -> None:
    assert assertions(TEST) == 3
    js = (
        'import assert from "node:assert";\n// expect(x)\nassert.equal(1, 2);\nexpect(a).toBe(1);\n'
    )
    assert assertions(js) == 2


def test_the_settings() -> None:
    c = NewConfig.from_config({"judge_review": False, "judge_review_s": 9})
    assert (c.judge_review, c.judge_review_s) == (False, 9)
    assert (NewConfig().judge_review, NewConfig().judge_review_s) == (True, 300)
    with pytest.raises(ValueError, match=r"new\.judge_review"):
        NewConfig.from_config({"judge_review": "yes"})


# -- in the judge stage ----------------------------------------------------------------------------

CHECKED = kit.test_of("f1")
REVIEW = "Review an acceptance test."


def lines_of(test: str) -> list[str]:
    return [x.strip() for x in test.splitlines() if x.strip().startswith("assert")]


def verdict(test: str, *bad: str, against: str = "") -> Any:
    """Every assertion is backed by the feature's own words, but for ``bad``. ``against``: a
    contradiction on the first line."""
    feature = kit.SPEC["features"]["f2" in test]
    rows = [
        {
            "line": 1,
            "code": code,
            "sentence": None if any(b in code for b in bad) else feature["text"],
            "why": "nobody asked for it" if any(b in code for b in bad) else "",
        }
        for code in lines_of(test)
    ]
    two = [{"lines": [1], "why": against}] if against else []
    return text(json.dumps({"assertions": rows, "contradictions": two}))


def with_extra(test: str) -> str:
    return test.rstrip("\n") + '\n    assert "colour" == "red"\n'


def build(
    tmp_path: Path, writer: Any, reviews: list[Any], *argv: str
) -> tuple[Any, Any, Any, Path]:
    root = make_project(tmp_path / "p")
    script = rules(
        ("You split a job into tasks", reply()),
        (f"{REVIEW}", lambda: reviews.pop(0) if reviews else text("no idea")),
        ("That is not usable", text("still no idea")),
        kit.SILENT,
        (kit.task(kit.F1), writer),
        (kit.task(kit.F2), kit.one(kit.F2, kit.test_of("f2"))),
        ("Build the features of a new module", kit.files(**kit.BUILT)),
        ("Write apps/table/README.md", kit.files(**kit.README)),
    )
    with FakeModel(script) as fake:
        _, r = add(
            fake, root, tmp_path, "--allow-setup", *argv, spec=kit.SPEC, setup_runner=kit.setup
        )
        asked = kit.tasks(fake)
        seen = [
            b for b in fake.bodies
            if b["messages"][-1]["role"] == "user" and REVIEW in str(b["messages"][-1]["content"])
        ]  # fmt: skip
    return r, asked, seen, root


def judge(r: dict[str, Any]) -> dict[str, Any]:
    return next(dict(s) for s in r["stages"] if s["name"] == "judge")


def test_what_is_not_in_the_specification_goes_back_once(tmp_path: Path) -> None:
    bad = with_extra(CHECKED)
    writer = kit.in_turn(kit.one(kit.F1, bad), kit.one(kit.F1, CHECKED))
    reviews = [verdict(bad, "colour"), verdict(CHECKED), verdict(kit.test_of("f2"))]
    r, asked, seen, root = build(tmp_path, writer, reviews)
    assert r["error"] == "", r
    assert "colour" not in git(root, "show", f"add/table:{kit.F1}")
    again = [a for a in asked if "A reviewer compared" in a]
    assert len(again) == 1
    assert "nobody asked for it" in again[0]
    assert not any("may ask for more" in n for n in r["notices"]), r["notices"]
    assert [bool(x["found"]) for x in judge(r)["reviews"]] == [True, False, False]
    # The reviewer sees one feature and one file, and has nothing to act with.
    first = str(seen[0]["messages"][-1]["content"])
    assert kit.SPEC["features"][0]["text"] in first
    assert kit.SPEC["features"][1]["text"] not in first


def test_a_test_that_stays_as_it_is_is_named(tmp_path: Path) -> None:
    bad = with_extra(CHECKED)
    writer = kit.in_turn(kit.one(kit.F1, bad), text("The reviewer is wrong."))
    r, asked, _, root = build(
        tmp_path, writer, [verdict(bad, "colour"), verdict(kit.test_of("f2"))]
    )
    assert "colour" in git(root, "show", f"add/table:{kit.F1}")
    assert sum("A reviewer compared" in a for a in asked) == 1
    (n,) = [n for n in r["notices"] if "may ask for more" in n]
    assert kit.F1 in n and "colour" in n


def test_a_rewrite_that_loses_more_is_not_taken(tmp_path: Path) -> None:
    bad = with_extra(CHECKED.rstrip("\n") + '\n    assert "a" == "b"\n    assert "c" == "d"\n')
    writer = kit.in_turn(kit.one(kit.F1, bad), kit.one(kit.F1, CHECKED))
    r, _, _, root = build(tmp_path, writer, [verdict(bad, "colour"), verdict(kit.test_of("f2"))])
    assert '"c" == "d"' in git(root, "show", f"add/table:{kit.F1}")
    assert any("was not taken" in n and "lost 3 assertions" in n for n in r["notices"]), r[
        "notices"
    ]


def test_a_reviewer_without_an_answer_stops_nothing(tmp_path: Path) -> None:
    r, asked, seen, _ = build(tmp_path, kit.one(kit.F1, CHECKED), [])
    assert r["error"] == "" and len(asked) == 2 and len(seen) == 2, r
    assert sum("was not compared with the specification" in n for n in r["notices"]) == 2


def test_an_extra_test_file_is_dropped(tmp_path: Path) -> None:
    root = make_project(tmp_path / "p", **{"acceptance/table/test_f9.py": kit.test_of("f9")})
    script = kit.script(kit.one(kit.F1, CHECKED), kit.one(kit.F2, kit.test_of("f2")))
    with FakeModel(script) as fake:
        _, r = add(fake, root, tmp_path, "--allow-setup", spec=kit.SPEC, setup_runner=kit.setup)
    assert any("for no feature of the specification" in n for n in r["notices"]), r
    names = git(root, "ls-tree", "-r", "--name-only", "add/table", "acceptance")
    assert "test_f9.py" not in names and kit.F1 in names


def test_no_answer_is_no_review() -> None:
    # Also of a test in which no assertion is known: it was not looked at.
    with pytest.raises(ValueError, match="no answer"):
        read_review("", "def test_f1(): ...", SPEC)


def test_the_time_of_a_review_holds_in_the_middle_of_an_answer(tmp_path: Path) -> None:
    def late() -> Any:
        time.sleep(4)
        return verdict(CHECKED)

    root = make_project(tmp_path / "p")
    script = rules(
        ("You split a job into tasks", reply()),
        (REVIEW, late),
        (kit.task(kit.F1), kit.one(kit.F1, CHECKED)),
        (kit.task(kit.F2), kit.one(kit.F2, kit.test_of("f2"))),
        ("Build the features of a new module", kit.files(**kit.BUILT)),
        ("Write apps/table/README.md", kit.files(**kit.README)),
    )
    with FakeModel(script) as fake:
        _, r = add(
            fake, root, tmp_path, "--allow-setup",
            spec=kit.SPEC, setup_runner=kit.setup, raw={"judge_review_s": 1.5},
        )  # fmt: skip
    assert r["error"] == "", r
    first = judge(r)["reviews"][0]
    assert first["found"] == [] and first["error"] == "its time was used up"
    assert any("was not compared" in n and "time was used up" in n for n in r["notices"])


def test_only_a_worker_that_may_do_nothing_is_cut_in_an_answer(tmp_path: Path) -> None:
    def slow(_b: Any, _n: int) -> Any:
        time.sleep(1.2)
        return text("said")

    with FakeModel(slow) as fake:
        s = settings_for(fake.url)
        for deny, reason, final in (
            (("read:**", "write:**", "bash:*"), "time_limit", ""),
            (("write:**",), "done", "said"),
        ):
            worker = LocalWorker(lambda: s, session_dir=tmp_path / "s", deny=deny)
            began = time.monotonic()
            wr = worker.run(tmp_path, "x", "gate-code", resume=None, max_steps=2, max_time=0.3)
            assert (wr.stop_reason, wr.final) == (reason, final), wr
            assert (time.monotonic() - began < 1.1) is (reason == "time_limit")


# -- a contradiction, and a writer that answers nothing --------------------------------------------

CLASH = "hello cannot be both there and gone"
OTHER = kit.test_of("f2")


def compared(asked: list[str]) -> list[str]:
    return [a for a in asked if "A reviewer compared" in a]


def in_question(r: dict[str, Any]) -> list[str]:
    return [n for n in r["notices"] if "may ask for more" in n]


def test_a_contradiction_that_stays_gets_one_more_rewrite(tmp_path: Path) -> None:
    drafts = [CHECKED + f"# draft {n}\n" for n in range(4)]
    writer = kit.in_turn(*(kit.one(kit.F1, d) for d in drafts))
    reviews = [verdict(d, "returncode", against=CLASH) for d in drafts[:3]] + [verdict(OTHER)]
    r, asked, _, root = build(tmp_path, writer, reviews)
    assert r["error"] == "", r
    first, second = compared(asked)
    assert first.index(CLASH) < first.index("nobody asked for it")
    assert "asked for once already" in second and "asked for once already" not in first
    assert git(root, "show", f"add/table:{kit.F1}") == drafts[2]
    (n,) = in_question(r)
    assert n.index(CLASH) < n.index("nobody asked for it")
    assert len(judge(r)["runs"]) == 4 and not reviews  # three for f1, one for f2


def test_a_contradiction_that_the_second_rewrite_mends(tmp_path: Path) -> None:
    drafts = [CHECKED + f"# draft {n}\n" for n in range(3)]
    writer = kit.in_turn(*(kit.one(kit.F1, d) for d in drafts))
    reviews = [*(verdict(d, against=CLASH) for d in drafts[:2]), verdict(CHECKED), verdict(OTHER)]
    r, asked, _, _ = build(tmp_path, writer, reviews)
    assert r["error"] == "" and len(compared(asked)) == 2 and not in_question(r), r


def test_what_is_only_not_asked_for_gets_no_second_rewrite(tmp_path: Path) -> None:
    drafts = [with_extra(CHECKED) + f"# draft {n}\n" for n in range(3)]
    writer = kit.in_turn(*(kit.one(kit.F1, d) for d in drafts))
    # The contradiction is gone, the other finding is not.
    first, second = verdict(drafts[0], "colour", against=CLASH), verdict(drafts[1], "colour")
    r, asked, _, _ = build(tmp_path, writer, [first, second, verdict(OTHER)])
    assert len(compared(asked)) == 1 and len(in_question(r)) == 1, r["notices"]


def test_a_rewrite_that_is_empty_is_asked_for_once_more(tmp_path: Path) -> None:
    bad = with_extra(CHECKED)
    writer = kit.in_turn(kit.one(kit.F1, bad), Reply(), kit.one(kit.F1, CHECKED))
    reviews = [verdict(bad, "colour"), verdict(CHECKED), verdict(OTHER)]
    r, asked, _, root = build(tmp_path, writer, reviews)
    assert r["error"] == "" and not in_question(r), r
    first, second = compared(asked)
    assert first == second
    assert git(root, "show", f"add/table:{kit.F1}") == CHECKED
    assert len(judge(r)["runs"]) == 4


def test_a_rewrite_that_is_empty_twice_leaves_the_test(tmp_path: Path) -> None:
    bad = with_extra(CHECKED)
    writer = kit.in_turn(kit.one(kit.F1, bad), Reply(), Reply())
    r, asked, _, root = build(tmp_path, writer, [verdict(bad, "colour"), verdict(OTHER)])
    assert judge(r)["status"] != "failed" and len(compared(asked)) == 2, r
    assert git(root, "show", f"add/table:{kit.F1}") == bad
    (n,) = in_question(r)
    assert "its writer answered nothing, twice" in n

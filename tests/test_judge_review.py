# SPDX-License-Identifier: AGPL-3.0-or-later
"""The second look at an acceptance test: what a reviewer's answer is worth, and what happens
to a test in which it finds something."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import test_judge_kit as kit
from agent_fake import FakeModel, Reply, text, tools
from test_add_module import add, make_project
from test_cascade import _env  # noqa: F401 — autouse fixture
from test_judge_kit import judge_only  # noqa: F401 — a fixture
from test_new_project import git, settings_for

from llm_gate.agent.cascade import LocalWorker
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


def test_an_answer_that_is_no_review() -> None:
    for answer in ("Nothing to do.", "{}", '{"assertions": []}', '{"assertions": 3}'):
        with pytest.raises(ValueError, match="assertion"):
            read_review(answer, TEST, SPEC)
    # Also of a test in which no assertion is known: it was not looked at.
    with pytest.raises(ValueError, match="no answer"):
        read_review("", "def test_f1(): ...", SPEC)


def test_assertions_are_counted() -> None:
    assert assertions(TEST) == 3
    js = (
        'import assert from "node:assert";\n// expect(x)\nassert.equal(1, 2);\nexpect(a).toBe(1);\n'
    )
    assert assertions(js) == 2


# -- in the judge stage ----------------------------------------------------------------------------

CHECKED = {f"f{n}": kit.test_of(f"f{n}") for n in range(11)}
REVIEW = "Review an acceptance test."
CLASH = "hello cannot be both there and gone"


def verdict(test: str, *bad: str, against: str = "") -> Any:
    """Every assertion is backed by the feature's own words, but for ``bad``. ``against``: a
    contradiction on the first line."""
    fid = test.split()[2]  # of the comment `# feature f1`
    rows = [
        {
            "line": 1,
            "code": code,
            "sentence": None if any(b in code for b in bad) else f"does what {fid} says",
            "why": "nobody asked for it" if any(b in code for b in bad) else "",
        }
        for code in (x.strip() for x in test.splitlines())
        if code.startswith("assert")
    ]
    two = [{"lines": [1], "why": against}] if against else []
    return text(json.dumps({"assertions": rows, "contradictions": two}))


def with_extra(test: str, *more: str) -> str:
    return (
        test.rstrip("\n")
        + "".join(f"\n    assert {x}" for x in ('"colour" == "red"', *more))
        + "\n"
    )


def drafts(fid: str, *, extra: bool = False) -> list[str]:
    test = with_extra(CHECKED[fid]) if extra else CHECKED[fid]
    return [f"{test}# draft {n}\n" for n in range(4)]


def judge(r: dict[str, Any]) -> dict[str, Any]:
    return next(dict(s) for s in r["stages"] if s["name"] == "judge")


@dataclass
class Case:
    """The test of one feature: what its writer and its reviewer answer, and what becomes of it."""

    writes: list[Any]  # a text = that file
    says: list[Any]
    back: int  # how often it went back to its writer
    kept: str
    notice: tuple[str, ...] = ()  # what the person is told; () = nothing


@pytest.mark.usefixtures("judge_only")
def test_what_becomes_of_a_test_that_was_reviewed(tmp_path: Path) -> None:
    bad = {fid: with_extra(test) for fid, test in CHECKED.items()}
    more = with_extra(CHECKED["f3"], '"a" == "b"', '"c" == "d"')
    clash, mends, half = drafts("f4"), drafts("f5"), drafts("f6", extra=True)
    clash10, skips = drafts("f10"), f"import pytest\n{CHECKED['f10']}    pytest.skip()\n"
    asks, colour = "may ask for more", "colour"
    cases = {
        # What is not in the specification goes back once.
        "f1": Case(
            [bad["f1"], CHECKED["f1"]],
            [verdict(bad["f1"], colour), verdict(CHECKED["f1"])],
            back=1, kept=CHECKED["f1"],
        ),
        # A test that stays as it is is named.
        "f2": Case(
            [bad["f2"], text("The reviewer is wrong.")], [verdict(bad["f2"], colour)],
            back=1, kept=bad["f2"], notice=(asks, colour),
        ),
        # A rewrite that loses more than what was in question is not taken.
        "f3": Case(
            [more, CHECKED["f3"]], [verdict(more, colour)],
            back=1, kept=more, notice=(asks, "was not taken", "lost 3 assertions"),
        ),
        # A contradiction that stays gets one more rewrite, and no third.
        "f4": Case(
            clash, [verdict(d, "returncode", against=CLASH) for d in clash[:3]],
            back=2, kept=clash[2], notice=(asks, CLASH, "nobody asked for it"),
        ),
        # The second rewrite mends it.
        "f5": Case(
            mends, [*(verdict(d, against=CLASH) for d in mends[:2]), verdict(mends[2])],
            back=2, kept=mends[2],
        ),
        # The contradiction is gone, the other finding is not: that gets no second rewrite.
        "f6": Case(
            half, [verdict(half[0], colour, against=CLASH), verdict(half[1], colour)],
            back=1, kept=half[1], notice=(asks, colour),
        ),
        # A rewrite that is empty is asked for once more.
        "f7": Case(
            [bad["f7"], Reply(), CHECKED["f7"]],
            [verdict(bad["f7"], colour), verdict(CHECKED["f7"])],
            back=2, kept=CHECKED["f7"],
        ),
        "f8": Case(
            [bad["f8"], Reply(), Reply()], [verdict(bad["f8"], colour)],
            back=2, kept=bad["f8"], notice=(asks, "its writer answered nothing, twice"),
        ),
        # A rewrite that breaks a rule is not taken, and the next one is told why.
        "f10": Case(
            [clash10[0], skips, clash10[1]], [verdict(clash10[0], against=CLASH), verdict(clash10[1])],
            back=2, kept=clash10[1],
        ),
        # A reviewer without an answer stops nothing.
        "f0": Case(
            [CHECKED["f0"]], [text("no idea")],
            back=0, kept=CHECKED["f0"], notice=("was not compared with the specification",),
        ),
    }  # fmt: skip
    writers = kit.answers(
        **{
            fid: kit.in_turn(
                *(kit.one(kit.file_of(fid), w) if isinstance(w, str) else w for w in c.writes)
            )
            for fid, c in cases.items()
        }
    )
    seen: list[str] = []

    def pick(body: dict[str, Any], n: int) -> Any:
        last = body["messages"][-1]
        said = str(last["content"]) if last["role"] == "user" else ""
        if "That is not usable" in said:
            return text("still no idea")
        if REVIEW not in said:
            return writers(body, n)
        seen.append(said)
        (fid,) = (x for x in cases if kit.file_of(x) in said)
        return cases[fid].says.pop(0)

    # A test file for no feature is dropped.
    root = make_project(tmp_path / "p", **{kit.file_of("f9"): CHECKED["f9"]})
    with FakeModel(pick) as fake:
        _, r = add(
            fake, root, tmp_path, "--allow-setup",
            spec=kit.spec_of(*cases), setup_runner=kit.setup,
        )  # fmt: skip
        asked = kit.tasks(fake)
    assert r["error"] == "", r
    compared: dict[str, list[str]] = {}
    for fid, c in cases.items():
        name = kit.file_of(fid)
        assert git(root, "show", f"add/table:{name}") == c.kept, fid
        compared[fid] = [a for a in asked if kit.task(name) in a and "A reviewer compared" in a]
        assert len(compared[fid]) == c.back and not c.says, fid
        notices = [n for n in r["notices"] if name in n]
        assert len(notices) == bool(c.notice), (fid, notices)
        assert all(x in n for n in notices for x in c.notice), (fid, notices)
    assert len(judge(r)["runs"]) == sum(1 + c.back for c in cases.values())
    found = [bool(x["found"]) for x in judge(r)["reviews"] if x["file"] == kit.file_of("f1")]
    assert found == [True, False]
    assert "nobody asked for it" in compared["f1"][0]
    # The reviewer sees one feature and one file, and has nothing to act with.
    assert "does what f1 says" in seen[0] and "does what f2 says" not in seen[0]
    # Contradictions come first, and the second time it is said that it is the second.
    first, second = compared["f4"]
    assert first.index(CLASH) < first.index("nobody asked for it")
    assert "asked for once already" in second and "asked for once already" not in first
    first, second = compared["f10"]
    assert "was not taken" not in first and "was not taken: " in second
    assert "leaves a test out" in second.split("was not taken: ")[1]
    (n,) = [n for n in r["notices"] if kit.file_of("f4") in n]
    assert n.index(CLASH) < n.index("nobody asked for it")
    assert compared["f7"][0] == compared["f7"][1]
    assert any("for no feature of the specification" in n for n in r["notices"]), r
    names = git(root, "ls-tree", "-r", "--name-only", "add/table", "acceptance")
    assert kit.file_of("f9") not in names


@pytest.mark.usefixtures("judge_only")
def test_a_reviewer_that_was_cut_off_gives_its_answer_next(tmp_path: Path) -> None:
    """It has nothing to call: offered tools, a model spent its second step on one of them, and
    the test stayed without a review."""
    seen: list[dict[str, Any]] = []

    def pick(body: dict[str, Any], n: int) -> Any:
        if REVIEW not in str(body["messages"]):
            return writer(body, n)
        seen.append(body)
        if len(seen) == 1:
            return Reply(finish="length")
        return tools(("bash", {"command": "ls"})) if "tools" in body else verdict(CHECKED["f1"])

    root = make_project(tmp_path / "p")
    writer = kit.answers(f1=kit.one(kit.F1, CHECKED["f1"]))
    with FakeModel(pick) as fake:
        _, r = add(
            fake, root, tmp_path, "--allow-setup", spec=kit.spec_of("f1"), setup_runner=kit.setup
        )
    assert r["error"] == "", r
    (first,) = judge(r)["reviews"]
    assert first["error"] == "" and len(seen) == 2
    assert "call one tool" not in seen[1]["messages"][-1]["content"]


@pytest.mark.usefixtures("judge_only")
def test_the_time_of_a_review_holds_in_the_middle_of_an_answer(tmp_path: Path) -> None:
    def late(_b: Any, _n: int) -> Any:
        time.sleep(3)
        return verdict(CHECKED["f1"])

    def pick(body: dict[str, Any], n: int) -> Any:
        return (late if REVIEW in str(body["messages"][-1]["content"]) else writer)(body, n)

    root = make_project(tmp_path / "p")
    writer = kit.answers(f1=kit.one(kit.F1, CHECKED["f1"]))
    with FakeModel(pick) as fake:
        _, r = add(
            fake, root, tmp_path, "--allow-setup",
            spec=kit.spec_of("f1"), setup_runner=kit.setup, raw={"judge_review_s": 1.5},
        )  # fmt: skip
    assert r["error"] == "", r
    (first,) = judge(r)["reviews"]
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

# SPDX-License-Identifier: AGPL-3.0-or-later
"""The end of a ladder whose change wants a review that Claude may not make: a local model
reviews it (docs/LADDER.md §3)."""

from __future__ import annotations

import json
import shlex
import sys
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, Reply, text, tools
from test_cascade import (  # noqa: F401 — _env is an autouse fixture
    BAD,
    CHECK,
    FIX,
    GOOD,
    _env,
    make_repo,
)
from test_ladder import ladder, statuses, sup, task, worktrees, write
from test_ladder_night import git, go

from llm_gate.agent.cascade import CascadeConfig
from llm_gate.agent.cascade_cli import applied_words
from llm_gate.agent.localreview import read_review
from llm_gate.agent.settings import agent_config
from llm_gate.agent.supervisor import PROMPT_CHARS, Verdict

PYTEST = f"{shlex.quote(sys.executable)} -m pytest -q -p no:cacheprovider"
QUESTION = "Review a change to a program."
OBJECTION = "a.txt: it says first, the task asks for second"
NOT_ALLOWED = "checks pass; review wanted but not allowed"
ACCEPTED = "checks pass; reviewed by a local model"
OBJECTED = "checks pass; a local model objects to the change"
CLAIM = "All of it is done, trust me."
FIRST, SECOND = write("a.txt", "first\n"), write("a.txt", "second\n")


def answer(verdict: str, *objections: str, done: str = "") -> str:
    row = {"sentence": "DO-a", "done": done or ("yes" if verdict == "accept" else "no")}
    return json.dumps({"sentences": [row], "verdict": verdict, "objections": objections})


ACCEPT, OBJECT = answer("accept"), answer("object", OBJECTION)


def asked(body: dict[str, Any]) -> list[str]:
    return [str(m["content"]) for m in body["messages"] if m["role"] == "user"]


def is_review(body: dict[str, Any]) -> bool:
    return asked(body)[0].startswith(QUESTION)


def run(
    tmp_path: Path,
    reviews: list[str | Reply],
    *,
    change: Reply = FIRST,
    mended: Reply = SECOND,
    why: str = "local_only",
    content: str = GOOD,
    checks: str = CHECK,
    top: list[Any] | None = None,
    served: list[str] | None = None,
    protected: str = "",
    fields: dict[str, Any] | None = None,
    limits: dict[str, int] | None = None,
    **cascade: Any,
) -> tuple[dict[str, Any], list[dict[str, Any]], list[str], FakeModel]:
    """One task that the planner calls high-risk, so that a review is wanted. The result, the
    requests of the reviewer, the first prompt of each worker, and the model."""
    repo = make_repo(tmp_path / "proj", content, checks=checks)
    if protected:
        (repo / ".llm-gate" / "protected.yaml").write_text(protected)
        git(repo, "add", "-A")
        git(repo, "commit", "-qm", "rules")
    left = list(reviews)

    def script(body: dict[str, Any], idx: int) -> Reply:
        if is_review(body):
            nxt = left.pop(0) if left else "no more answers"
            return nxt if isinstance(nxt, Reply) else text(nxt)
        if body["messages"][-1]["role"] != "user":
            return text(CLAIM)
        return mended if OBJECTION in asked(body)[-1] else change

    if why == "private":
        cascade["privacy_projects"] = {str(repo): "private"}
    given = {"risk": "high", **(fields or {})}
    with FakeModel(script) as fake:
        fake.served = served
        lad = ladder(
            fake,
            repo,
            tmp_path,
            top=top,
            cascade=cascade,
            local_only=why == "local_only",
            allow=("bash:*",),
            **(limits or {}),
        )
        res = go(lad, tmp_path, [task("a", **given)], branch="night")
    assert worktrees(repo) == 1 and not left
    if why != "cloud":
        assert sup(lad, "2").calls == sup(lad, "3").calls == []
    reviewed = [b for b in fake.bodies if is_review(b)]
    works = [b for b in fake.bodies if not is_review(b) and b["messages"][-1]["role"] == "user"]
    return res, reviewed, [asked(b)[-1] for b in works], fake


def end(res: dict[str, Any]) -> tuple[Any, ...]:
    return res["status"], res["exit_code"], res["stop_reason"]


# -- accept ------------------------------------------------------------------------------------


@pytest.mark.parametrize("why", ["local_only", "private"])
def test_an_accepted_change_stays_unreviewed_and_says_who_looked(tmp_path: Path, why: str) -> None:
    res, reviews, works, _ = run(tmp_path, [ACCEPT], why=why)
    assert end(res) == ("unreviewed", 3, ACCEPTED)
    assert res["review"] == {
        "wanted": ["the planner calls task a high-risk"],
        "done": True,
        "by": "local",
        "level": "1",
        "verdict": "accept",
        "objections": [],
        "sentences": [{"sentence": "DO-a", "done": "yes", "line": ""}],
    }
    assert res["chain_end"]["cut"]["kind"] == ("local_only" if why == "local_only" else "privacy")
    assert (len(reviews), len(works), res["replans"]) == (1, 1, 0)


def test_the_reviewer_sees_the_task_and_the_change_and_not_the_workers_conversation(
    tmp_path: Path,
) -> None:
    new = "from calc import add\n\n\ndef test_sum():\n    assert add(1, 2) == 3\n"
    change = tools(("write", {"path": "test_new.py", "content": new}), FIX)
    res, (body,), _, _ = run(
        tmp_path, [ACCEPT], change=change, content=BAD, checks=PYTEST, fields={"reproduce": True}
    )
    (prompt,) = asked(body)
    for part in ("DO-a", "+    return a + b", "- test_new.py (added)", CLAIM):
        assert part in prompt
    assert "title a: proved, these fail there: test_new.py::test_sum" in prompt
    assert [m["role"] for m in body["messages"]].count("assistant") == 0
    assert "This task mends a fault" not in json.dumps(body)  # what the worker was told
    assert res["review"]["done"]


def test_the_review_is_counted_as_a_local_call(tmp_path: Path) -> None:
    reply = text(ACCEPT, usage={"prompt_tokens": 70, "completion_tokens": 7, "total_tokens": 77})
    res, _, _, _ = run(tmp_path, [reply])
    (hop,) = [h for h in res["levels"] if h["role"] == "review"]
    assert (hop["level"], hop["route"], hop["verdict"]) == ("1", "local", "accept")
    assert (hop["tokens_in"], hop["tokens_out"], hop["usd"]) == (70, 7, 0.0)
    assert res["by_level"]["1"]["hops"] == 2 and res["supervisor_calls"] == 0
    assert res["tokens"]["prompt"] == res["by_level"]["1"]["tokens_in"]


@pytest.mark.parametrize(
    ("served", "level"), [(["deep", "gate-code-fast"], "1b"), (["gate-code-fast"], "1")]
)
def test_the_highest_local_level_that_answers_is_asked(
    tmp_path: Path, served: list[str], level: str
) -> None:
    res, (body,), _, _ = run(tmp_path, [ACCEPT], served=served, deep_model="deep")
    assert res["review"]["level"] == level
    assert body["model"] == ("deep" if level == "1b" else "gate-code-fast")


# -- object ------------------------------------------------------------------------------------


def test_objections_go_back_to_the_worker_and_the_mended_change_is_taken(tmp_path: Path) -> None:
    res, reviews, works, _ = run(tmp_path, [OBJECT, ACCEPT])
    assert end(res) == ("unreviewed", 3, ACCEPTED) and res["review"]["verdict"] == "accept"
    assert (len(reviews), len(works), res["replans"]) == (2, 2, 1)
    assert OBJECTION in works[1] and "DO-a" in works[1]
    assert "+second" in res["diff"] and "first" not in res["diff"]
    assert "+second" in asked(reviews[1])[0] and OBJECTION not in asked(reviews[1])[0]
    assert res["branch"]["tasks"] == ["a", "replan-1"]


@pytest.mark.parametrize(
    ("later", "rounds"),
    [
        pytest.param([answer("object", OBJECTION.upper() + ".")], 1, id="the same again"),
        pytest.param(
            [answer("object", "b"), answer("object", "c")], 2, id="new ones, to the bound"
        ),
        pytest.param([answer("object", "b", OBJECTION), ACCEPT], 2, id="one new, then accepted"),
    ],
)
def test_only_new_objections_go_back_again_and_not_for_ever(
    tmp_path: Path, later: list[str | Reply], rounds: int
) -> None:
    res, reviews, works, _ = run(tmp_path, [OBJECT, *later])
    last = json.loads(str(later[-1]))
    want = ACCEPTED if last["verdict"] == "accept" else OBJECTED
    assert end(res) == ("unreviewed", 3, want) and res["error"] == ""
    assert res["review"]["objections"] == last["objections"]
    assert [n for n in res["notices"] if "the local reviewer objects" in n] == [
        f"the local reviewer objects: {x}" for x in last["objections"]
    ]
    assert (res["replans"], len(works), len(reviews)) == (rounds, rounds + 1, len(later) + 1)


@pytest.mark.parametrize("off", ["max_replans", "max_local_review_rounds"])
def test_without_a_round_left_the_objections_are_only_reported(tmp_path: Path, off: str) -> None:
    res, _, works, _ = run(tmp_path, [OBJECT], limits={off: 0})
    assert end(res) == ("unreviewed", 3, OBJECTED) and len(works) == 1 and res["replans"] == 0


@pytest.mark.parametrize(
    "mended",
    [
        pytest.param(write("calc.py", BAD), id="red checks"),
        pytest.param(tools(("bash", {"command": "rm a.txt"})), id="all taken back"),
    ],
)
def test_a_correction_that_is_not_taken_leaves_the_change_as_it_was(
    tmp_path: Path, mended: Reply
) -> None:
    res, reviews, _, _ = run(tmp_path, [OBJECT], mended=mended, max_rounds=1)
    assert end(res) == ("unreviewed", 3, OBJECTED) and res["error"] == ""
    assert statuses(res) == {"a": "ok", "replan-1": "failed"} and len(reviews) == 1
    assert "+first" in res["diff"] and "calc.py" not in res["diff"]
    assert res["review"]["objections"] == [OBJECTION] and res["branch"]["tasks"] == ["a"]
    assert any("was not done, and the change is as it was" in n for n in res["notices"])


def test_a_correction_may_delete_what_the_change_added_to_protected_tests(tmp_path: Path) -> None:
    extra = ("write", {"path": "tests/test_more.py", "content": "def test_x():\n    assert 1\n"})
    res, _, works, _ = run(
        tmp_path,
        [OBJECT, ACCEPT],
        change=tools(("write", {"path": "a.txt", "content": "first\n"}), extra),
        mended=tools(("bash", {"command": "rm tests/test_more.py"})),
        protected='append_only: ["tests/**"]\n',
    )
    assert end(res) == ("unreviewed", 3, ACCEPTED)
    assert [f["path"] for f in res["files_changed"]] == ["a.txt"]
    assert "you may alter and delete" in works[1] and "alter and delete" not in works[0]


def test_a_correction_must_keep_the_test_that_shows_the_fault(tmp_path: Path) -> None:
    shows = "from calc import add\n\n\ndef test_sum():\n    assert add(1, 2) == 3\n"
    blind = shows.replace("add(1, 2) == 3", "add(1, 0) == 1")
    res, _, _, _ = run(
        tmp_path,
        [OBJECT],
        change=tools(("write", {"path": "test_new.py", "content": shows}), FIX),
        mended=write("test_new.py", blind),
        content=BAD,
        checks=PYTEST,
        fields={"reproduce": True},
    )
    assert end(res) == ("unreviewed", 3, OBJECTED)
    assert res["tasks"][1]["proof"]["status"] == "not_red" and "add(1, 2) == 3" in res["diff"]


# -- no review ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("reviews", "why"),
    [
        pytest.param(["Looks good.", "Really."], "cannot be read", id="unreadable twice"),
        pytest.param([Reply(status=404, message="gone")], "gone", id="no model"),
    ],
)
def test_without_an_answer_the_ladder_ends_as_before(
    tmp_path: Path, reviews: list[str | Reply], why: str
) -> None:
    res, _, works, _ = run(tmp_path, reviews)
    assert end(res) == ("unreviewed", 3, NOT_ALLOWED) and len(works) == 1
    assert res["review"]["done"] is False and why in res["review"]["why"]


def test_an_unreadable_answer_is_asked_for_once_more(tmp_path: Path) -> None:
    res, reviews, _, _ = run(tmp_path, ["Looks good.", ACCEPT])
    assert res["review"]["verdict"] == "accept"
    assert "That is not usable" in asked(reviews[1])[-1]


def test_a_change_too_long_for_one_question_is_not_reviewed(tmp_path: Path) -> None:
    big = write("a.txt", "a long line of text\n" * (PROMPT_CHARS // 15))
    res, reviews, _, _ = run(tmp_path, [], change=big)
    assert end(res) == ("unreviewed", 3, NOT_ALLOWED) and not reviews
    assert "too long" in res["review"]["why"]


def test_a_review_that_claude_may_make_is_not_asked_of_a_local_model(tmp_path: Path) -> None:
    res, reviews, _, _ = run(tmp_path, [], why="cloud", top=[Verdict("approve")])
    assert end(res) == ("ok", 0, "approved by the reviewer") and not reviews
    assert res["review"] == {"wanted": ["the planner calls task a high-risk"], "done": True}


def test_no_review_is_made_that_nothing_wants(tmp_path: Path) -> None:
    res, reviews, _, _ = run(tmp_path, [], fields={"risk": "low"})
    assert res["status"] == "ok" and not reviews
    assert res["review"] == {"wanted": [], "done": False}


@pytest.mark.parametrize("off", ["review_local", "review_enabled"])
def test_switched_off_no_local_model_is_asked(tmp_path: Path, off: str) -> None:
    res, reviews, _, _ = run(tmp_path, [], **{off: False})
    assert not reviews and not res["review"]["done"] and "why" not in res["review"]
    if off == "review_local":
        assert end(res) == ("unreviewed", 3, NOT_ALLOWED)


def test_the_setting_is_read_and_on_by_default() -> None:
    cfg = agent_config()["cascade"]
    assert CascadeConfig.from_config(cfg).review_local is True
    cfg["review"]["local"] = False
    assert CascadeConfig.from_config(cfg).review_local is False


# -- the answer, and what is said of it --------------------------------------------------------


@pytest.mark.parametrize(
    ("reply", "why"),
    [
        ("", "no answer"),
        (json.dumps({"verdict": "accept"}), "sentences"),
        (json.dumps({"verdict": "approve"}), "neither"),
        (answer("accept", done="maybe"), "done"),
        (answer("object"), "no objection"),
        (answer("accept", OBJECTION), "there is an objection"),
        (answer("accept", done="partly"), "not done"),
    ],
)
def test_an_answer_that_does_not_fit_or_contradicts_itself_is_refused(reply: str, why: str) -> None:
    with pytest.raises(ValueError, match=why):
        read_review(reply)


def test_an_objection_is_one_line_with_prose_around_the_answer() -> None:
    got = read_review(
        f"Here it is:\n```json\n{answer('object', 'a.py:  one' + chr(10) + 'two')}\n```"
    )
    assert (got.verdict, got.objections) == ("object", ["a.py: one two"])


def test_an_applied_change_names_the_local_verdict() -> None:
    review = {"wanted": ["size"], "done": True, "by": "local", "verdict": "object"}
    said = applied_words({"applied_without_review": True, "review": review})
    assert "without review" in said and "a local model objects to it" in said

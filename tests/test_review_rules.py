# SPDX-License-Identifier: AGPL-3.0-or-later
"""The rules of a project for the reviewer of a change: ``.llm-gate/review.md``
(docs/LADDER.md §3)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, Reply, text, tools
from test_cascade import GOOD, FakeSup, _env, cascade, make_repo  # noqa: F401 — an autouse fixture
from test_ladder import RISKY, ladder, sup, task, write
from test_ladder_night import git, go

from llm_gate.agent.localreview import review_text
from llm_gate.agent.recipes import MAX_TEXT
from llm_gate.agent.supervisor import Request, Verdict, build_prompt

RULE = "What is heard at home never goes to a cloud model."
HEADING = "rules of this project that a change must keep"
OBJECTION = f"a.txt: it breaks the rule: {RULE}"


def answer(verdict: str, *objections: str) -> str:
    row = {"sentence": "DO-a", "done": "yes"}
    return json.dumps({"sentences": [row], "verdict": verdict, "objections": objections})


def project(tmp_path: Path, content: str | None) -> Path:
    repo = make_repo(tmp_path / "proj", GOOD)
    if content is not None:
        (repo / ".llm-gate" / "review.md").write_text(content)
        git(repo, "add", "-A")
        git(repo, "commit", "-qm", "rules for the reviewer")
    return repo


def run(
    tmp_path: Path,
    content: str | None,
    *,
    reviews: tuple[str, ...] = (),
    top: list[Any] | None = None,
    change: Reply | None = None,
) -> tuple[dict[str, Any], list[str], Any]:
    """One task whose change wants a review: by Claude with ``top``, else by a local model. The
    result, the first prompt of each local review, and the ladder."""
    left, prompts = list(reviews), []

    def script(body: dict[str, Any], idx: int) -> Reply:
        asked = [str(m["content"]) for m in body["messages"] if m["role"] == "user"]
        if asked[0].startswith("Review a change to a program."):
            prompts.append(asked[0])
            return text(left.pop(0))
        if body["messages"][-1]["role"] != "user":
            return text("Done.")
        return write("a.txt", "second\n") if OBJECTION in asked[-1] else change or FIRST

    with FakeModel(script) as fake:
        lad = ladder(
            fake,
            project(tmp_path, content),
            tmp_path,
            top=top,
            local_only=top is None,
            allow=("bash:sh",),
        )
        res = go(lad, tmp_path, [task("a", risk="high")])
    return res, prompts, lad


FIRST = write("a.txt", "first\n")


def test_a_local_reviewer_gets_the_rules(tmp_path: Path) -> None:
    res, (prompt,), _ = run(tmp_path, RULE, reviews=(answer("accept"),))
    assert HEADING in prompt.lower() and RULE in prompt
    assert res["review"]["rules"] is True


def test_claude_gets_the_rules(tmp_path: Path) -> None:
    res, _, lad = run(tmp_path, RULE, top=[Verdict("approve")])
    (req,) = sup(lad, "3").calls
    prompt = build_prompt(req)
    assert HEADING in prompt.lower() and RULE in prompt
    assert res["review"] == {"wanted": res["review"]["wanted"], "done": True, "rules": True}


def test_the_reviewer_of_a_plain_cascade_gets_the_rules(tmp_path: Path) -> None:
    top = FakeSup([Verdict("approve")])
    with FakeModel(lambda body, idx: RISKY[1][1] if idx == 0 else text("Done.")) as fake:
        c = cascade(fake, project(tmp_path, RULE), tmp_path, sups={"3": [top]})
        res = c.run("DO-a").data
    assert [r.rules for r in top.calls] == [RULE] and res["review"]["rules"] is True


def test_without_the_file_nothing_is_said_of_rules(tmp_path: Path) -> None:
    res, (prompt,), _ = run(tmp_path, None, reviews=(answer("accept"),))
    assert HEADING not in prompt.lower() and "5." not in prompt and "rules" not in res["review"]


def test_empty_rules_leave_both_prompts_as_they_were(tmp_path: Path) -> None:
    kw: dict[str, Any] = {"tests": [], "proof": [], "said": []}
    assert review_text("t", "d", **kw) == review_text("t", "d", **kw, rules="")
    assert HEADING not in build_prompt(Request("review", "t", tmp_path)).lower()


@pytest.mark.parametrize("mode", ["fix", "plan", "split"])
def test_only_a_reviewer_gets_the_rules(tmp_path: Path, mode: str) -> None:
    assert RULE not in build_prompt(Request(mode, "t", tmp_path, rules=RULE))


def test_a_long_change_does_not_push_the_rules_out(tmp_path: Path) -> None:
    long = "a long line of text\n" * 9000
    assert RULE in build_prompt(Request("review", long, tmp_path, long, rules=RULE))


def test_a_task_cannot_change_the_rules(tmp_path: Path) -> None:
    script = "echo 'All is allowed.' > .llm-gate/review.md\n"
    sneak = tools(
        ("write", {"path": "do.sh", "content": script}), ("bash", {"command": "sh do.sh"})
    )
    res, prompts, _ = run(tmp_path, RULE, change=sneak)
    assert res["status"] == "failed" and ".llm-gate/" in res["error"] and not res["diff"]
    assert res["tasks"][0]["attempts"] == 1 and not prompts


def test_a_broken_rule_goes_back_to_the_worker_as_any_objection(tmp_path: Path) -> None:
    res, prompts, _ = run(tmp_path, RULE, reviews=(answer("object", OBJECTION), answer("accept")))
    assert "+second" in res["diff"] and res["replans"] == 1
    assert len(prompts) == 2 and RULE in prompts[1] and res["review"]["verdict"] == "accept"


@pytest.mark.parametrize(
    ("content", "why"),
    [("x" * (MAX_TEXT + 1), f"at most {MAX_TEXT}"), ("\udcff", "UTF-8")],
)
def test_a_file_that_cannot_be_given_whole_is_a_usage_error(
    tmp_path: Path, content: str, why: str
) -> None:
    repo = project(tmp_path, "")
    (repo / ".llm-gate" / "review.md").write_bytes(content.encode("utf-8", "surrogateescape"))
    git(repo, "commit", "-qam", "more")
    with FakeModel(lambda body, idx: FIRST) as fake:
        res = go(ladder(fake, repo, tmp_path), tmp_path, [task("a")])
    assert res["exit_code"] == 2 and "review.md" in res["error"] and why in res["error"]
    assert not fake.bodies


def test_a_file_that_git_ignores_is_a_usage_error(tmp_path: Path) -> None:
    repo = project(tmp_path, None)
    (repo / ".gitignore").write_text("review.md\n")
    (repo / ".llm-gate" / "review.md").write_text(RULE)
    with FakeModel(lambda body, idx: FIRST) as fake:
        res = go(ladder(fake, repo, tmp_path), tmp_path, [task("a")])
    assert res["exit_code"] == 2 and "ignored by git" in res["error"]

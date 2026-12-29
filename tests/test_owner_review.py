# SPDX-License-Identifier: AGPL-3.0-or-later
"""Files whose change only the owner may accept (docs/LADDER.md §10, ``owner_review``)."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, Reply, tools
from test_cascade import GOOD, _env, make_repo  # noqa: F401 — _env is an autouse fixture
from test_ladder import ladder, rules, statuses, sup, task, worktrees, write
from test_ladder_night import git, go

from llm_gate.agent import ladder_cli
from llm_gate.agent.supervisor import Verdict

OWNER = 'owner_review: ["cloud/**"]\n'
SENT = "cloud/sent.txt"
SEND_MORE = write(SENT, "titles\nwords\n")
FOR_OWNER = f'{SENT}: only the owner may accept this change; .llm-gate/protected.yaml says owner_review: "cloud/**"'


def run(
    tmp_path: Path,
    tasks: list[dict[str, Any]],
    *replies: tuple[str, Reply],
    protected: str = OWNER,
    top: list[Any] | None = None,
    apply: bool = False,
    branch: str = "night",
    local_only: bool = False,
    dirty: bool = False,
    **cfg: Any,
) -> tuple[dict[str, Any], FakeModel, Path, Any]:
    repo = make_repo(tmp_path / "proj", GOOD)
    (repo / "cloud").mkdir()
    (repo / SENT).write_text("titles\n")
    if protected:
        (repo / ".llm-gate" / "protected.yaml").write_text(protected)
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "what is sent")
    if dirty:
        (repo / "own.txt").write_text("not committed\n")
    with FakeModel(rules(*replies)) as fake:
        lad = ladder(
            fake, repo, tmp_path, top=top, local_only=local_only, allow=("bash:sh",), **cfg
        )
        res = go(lad, tmp_path, tasks, branch=branch, apply=apply)
    assert worktrees(repo) == 1
    return res, fake, repo, lad


def first_prompt(fake: FakeModel) -> str:
    return str(fake.bodies[0]["messages"][-1]["content"])


def test_a_change_for_the_owner_is_kept_and_not_taken(tmp_path: Path) -> None:
    res, _, repo, lad = run(tmp_path, [task("a", risk="high")], ("DO-a", SEND_MORE))
    (t,) = res["tasks"]
    assert (res["status"], res["exit_code"]) == ("owner_review", 7)
    assert res["stop_reason"] == "a change waits for the owner" and f"a ({SENT})" in res["error"]
    assert (t["status"], t["attempts"], t["owner_review"]) == ("owner_review", 1, [SENT])
    assert t["error"] == FOR_OWNER
    assert "+words" in t["diff"] and [f["path"] for f in t["files_changed"]] == [SENT]
    assert not res["diff"] and not res["files_changed"]
    assert res["owner_review"] == {
        "tasks": ["a"],
        "files": [SENT],
        "skipped": [],
        "rest": "no_change",
    }
    assert not res["branch"]["written"] and not git(repo, "branch", "--list", "night")
    assert not sup(lad, "3").calls  # the owner reads it, no model


@pytest.mark.parametrize(
    "command",
    [f"rm {SENT}", f"mv {SENT} sent.txt", f"ln -sf ../calc.py {SENT}", "echo x > cloud/new.txt"],
)
def test_it_holds_however_the_file_was_changed(tmp_path: Path, command: str) -> None:
    change = tools(
        ("write", {"path": "do.sh", "content": command}), ("bash", {"command": "sh do.sh"})
    )
    res, _, _, _ = run(tmp_path, [task("a")], ("DO-a", change))
    assert statuses(res) == {"a": "owner_review"} and not res["diff"]


def test_an_independent_task_is_taken_and_the_owner_must_still_look(tmp_path: Path) -> None:
    res, _, repo, _ = run(
        tmp_path,
        [task("a"), task("b")],
        ("DO-a", SEND_MORE),
        ("DO-b", write("b.txt", "b\n")),
        apply=True,
    )
    assert statuses(res) == {"a": "owner_review", "b": "ok"}
    assert (res["status"], res["owner_review"]["rest"]) == ("owner_review", "ok")
    assert res["branch"]["tasks"] == ["b"] and "+b" in res["diff"] and "words" not in res["diff"]
    assert git(repo, "show", f"night:{SENT}") == "titles"
    assert not res["applied"] and not git(repo, "status", "--porcelain")


def test_what_needs_the_change_is_not_started(tmp_path: Path) -> None:
    res, fake, _, _ = run(
        tmp_path,
        [task("a"), task("b", depends_on=["a"]), task("c", depends_on=["b"])],
        ("DO-a", SEND_MORE),
    )
    assert statuses(res) == {"a": "owner_review", "b": "skipped", "c": "skipped"}
    assert [t["error"] for t in res["tasks"][1:]] == [
        "needs a, which waits for the owner",
        "needs b, which waits for the owner",
    ]
    assert res["status"] == "owner_review" and res["owner_review"]["skipped"] == ["b", "c"]
    assert len(fake.bodies) == 2  # of the first task


def test_a_failed_task_is_worse_than_one_for_the_owner(tmp_path: Path) -> None:
    res, _, _, _ = run(
        tmp_path,
        [task("a"), task("b"), task("c", depends_on=["a", "b"])],
        ("DO-a", SEND_MORE),
        ("DO-b", write("calc.py", "broken(\n")),
    )
    assert statuses(res) == {"a": "owner_review", "b": "failed", "c": "skipped"}
    assert (res["status"], res["exit_code"]) == ("failed", 1)
    assert res["stop_reason"] == "not every task was done: b"
    assert res["owner_review"]["tasks"] == ["a"]


def test_the_change_is_left_as_a_branch_of_its_own(tmp_path: Path) -> None:
    res, _, repo, _ = run(
        tmp_path,
        [task("b"), task("a b/c")],
        ("DO-a", SEND_MORE),
        ("DO-b", write("b.txt", "b\n")),
        dirty=True,
    )
    own = res["tasks"][1]["owner_branch"]
    assert (own["name"], own["written"]) == ("night-owner-review-a-b-c", True), own
    assert own["includes_uncommitted"] and own["checks"] == "pass"
    assert git(repo, "diff", "--name-only", "night", own["name"]) == SENT
    assert git(repo, "rev-parse", f"{own['name']}^") == git(repo, "rev-parse", "night")
    assert res["project_moved"] == {} and git(repo, "status", "--porcelain") == "?? own.txt"


def test_without_a_branch_there_is_none_for_the_owner(tmp_path: Path) -> None:
    res, _, repo, _ = run(tmp_path, [task("a")], ("DO-a", SEND_MORE), branch="")
    assert "owner_branch" not in res["tasks"][0] and "+words" in res["tasks"][0]["diff"]
    assert not git(repo, "branch", "--list", "*owner-review*")


def test_never_wins_over_owner_review(tmp_path: Path) -> None:
    shell = tools(
        ("write", {"path": "do.sh", "content": f"echo words >> {SENT}"}),
        ("bash", {"command": "sh do.sh"}),
    )
    both = f"{OWNER}never: [{SENT}]\n"
    res, _, _, _ = run(tmp_path, [task("a")], ("DO-a", shell), protected=both)
    assert res["status"] == "failed" and "says never" in res["tasks"][0]["error"]
    assert "owner_review" not in res and "owner_review" not in res["tasks"][0]


@pytest.mark.parametrize(
    ("content", "status"), [("titles\nwords\n", "owner_review"), ("words\n", "failed")]
)
def test_append_only_holds_beside_owner_review(tmp_path: Path, content: str, status: str) -> None:
    both = f'{OWNER}append_only: ["cloud/**"]\n'
    res, _, _, _ = run(tmp_path, [task("a")], ("DO-a", write(SENT, content)), protected=both)
    assert statuses(res) == {"a": status}


def test_the_worker_is_told_which_files_need_the_owner(tmp_path: Path) -> None:
    _, fake, _, _ = run(tmp_path, [task("a")], ("DO-a", write("a.txt", "a\n")))
    assert "Only the owner may accept a change to these files" in first_prompt(fake)
    assert "without it: cloud/**." in first_prompt(fake)


def test_a_project_without_the_list_is_as_before(tmp_path: Path) -> None:
    res, fake, _, _ = run(tmp_path, [task("a")], ("DO-a", SEND_MORE), protected="")
    assert (res["status"], res["exit_code"]) == ("ok", 0) and "+words" in res["diff"]
    assert "owner_review" not in res and "owner_review" not in res["tasks"][0]
    assert "owner" not in first_prompt(fake)


@pytest.mark.parametrize("value", ["x", "[1]", "[/etc]", "[../x]"])
def test_a_wrong_list_is_a_usage_error(tmp_path: Path, value: str) -> None:
    res, fake, _, _ = run(tmp_path, [task("a")], protected=f"owner_review: {value}\n")
    assert res["exit_code"] == 2 and "protected.yaml: owner_review" in res["error"]
    assert not fake.bodies


def test_the_review_of_the_rest_does_not_ask_for_what_waits(tmp_path: Path) -> None:
    res, _, _, lad = run(
        tmp_path,
        [task("a"), task("c", depends_on=["a"]), task("b", risk="high")],
        ("DO-a", SEND_MORE),
        ("DO-b", write("b.txt", "b\n")),
        top=[Verdict("approve")],
    )
    (req,) = sup(lad, "3").calls
    assert "DO-b" in req.task and "DO-a" not in req.task and "DO-c" not in req.task
    assert "do not ask for it: title a, title c" in req.task and "words" not in req.diff
    assert res["review"]["done"] and res["owner_review"]["rest"] == "ok"


def test_a_correction_that_needs_the_owner_is_kept_for_the_owner(tmp_path: Path) -> None:
    ask = [Verdict("changes", changes=["SEND the words too"])]
    res, _, _, lad = run(
        tmp_path,
        [task("a", risk="high")],
        ("SEND the words", SEND_MORE),
        ("DO-a", write("a.txt", "a\n")),
        top=ask,
    )
    assert statuses(res) == {"a": "ok", "replan-1": "owner_review"}
    assert res["status"] == "owner_review" and "words" not in res["diff"]
    assert res["owner_review"]["rest"] == "unreviewed" and len(sup(lad, "3").calls) == 1


def test_tasks_of_one_wave_do_not_carry_the_change_in(tmp_path: Path) -> None:
    res, _, _, _ = run(
        tmp_path,
        [task("a", files=[SENT]), task("b", files=["b.txt"])],
        ("DO-a", SEND_MORE),
        ("DO-b", write("b.txt", "b\n")),
        parallel=2,
    )
    assert statuses(res) == {"a": "owner_review", "b": "ok"} and "words" not in res["diff"]


def test_the_text_summary_says_that_the_owner_must_look(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    res, _, _, _ = run(
        tmp_path, [task("b"), task("a")], ("DO-a", SEND_MORE), ("DO-b", write("b.txt", "b\n"))
    )
    ladder_cli._summary(res, sys.stderr, "")
    said = capsys.readouterr().err
    assert "branch night-owner-review-a:" in said and "the owner must look first" in said

# SPDX-License-Identifier: AGPL-3.0-or-later
"""The ladder with the fake model server and scripted supervisors: the split
(cloud, local, none), dependency order, conflicts and repairs, the shared
bounds, the privacy cut in every level, the final review and replans, the
statuses, the trace and the command line."""

from __future__ import annotations

import io
import json
import subprocess
import threading
import time
from collections.abc import Callable
from dataclasses import fields
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, Reply, text, tools
from test_cascade import (  # noqa: F401 — _env is an autouse fixture
    BAD,
    CHECK,
    FIX,
    GOOD,
    FakeSup,
    _env,
    make_repo,
    settings_for,
)

from llm_gate.agent import trace as tr
from llm_gate.agent.cascade import Cascade, CascadeConfig, LocalWorker, apply_diff
from llm_gate.agent.cascade_cli import trace_main
from llm_gate.agent.ladder import (
    Ladder,
    LadderConfig,
    Meter,
    Metered,
    _Run,
    judge_triggers,
    parse_tasks,
)
from llm_gate.agent.ladder_cli import run_ladder
from llm_gate.agent.settings import agent_config
from llm_gate.agent.stubs import call_stub
from llm_gate.agent.supervisor import (
    PROMPT_CHARS,
    VERDICT_SCHEMA,
    Request,
    Verdict,
    build_prompt,
    cli_argv,
    verdict_from,
)
from llm_gate.agent.workspace import Worktree

Rule = tuple[str, Callable[[], Reply] | Reply]


def write(path: str, content: str) -> Reply:
    return tools(("write", {"path": path, "content": content}))


def rules(*rs: Rule, default: str = "Nothing to do.") -> Any:
    """Answers by what the newest user message contains (the first rule that
    matches); after a tool call the model says it is done."""

    def pick(body: dict[str, Any], idx: int) -> Reply:
        last = body["messages"][-1]
        if last["role"] != "user":
            return text("Done.")
        for key, reply in rs:
            if key in last["content"]:
                return reply() if callable(reply) else reply
        return text(default)

    return pick


def task(tid: str, **kw: Any) -> dict[str, Any]:
    return {"id": tid, "title": f"title {tid}", "instruction": f"DO-{tid}", **kw}


def split(*tasks: dict[str, Any], **kw: Any) -> Verdict:
    return Verdict("split", tasks=list(tasks), **kw)


def ladder(
    fake: FakeModel,
    repo: Path,
    tmp_path: Path,
    *,
    top: list[Any] | None = None,
    fix: list[Any] | None = None,
    cascade: dict[str, Any] | None = None,
    link: list[str] | None = None,
    local_only: bool = False,
    allow: tuple[str, ...] = (),
    fix_baseline: bool = True,  # many of these projects start red on purpose
    **cfg: Any,
) -> Ladder:
    return Ladder(
        repo,
        LadderConfig(**cfg),
        CascadeConfig(
            **{"deep_model": "", "escalate_after": 1, "max_rounds": 3, **(cascade or {})}
        ),
        worker=LocalWorker(
            settings_factory=lambda: settings_for(fake.url),
            session_dir=tmp_path / "sessions",
            allow=(f"bash:{CHECK}", *allow),
        ),
        settings=settings_for(fake.url),
        supervisors={"2": [FakeSup(fix or [])], "3": [FakeSup(top or [])]},
        worktree_link=link or [],
        local_only=local_only,
        fix_baseline=fix_baseline,
    )


def sup(lad: Ladder, level: str) -> FakeSup:
    assert lad.supervisors is not None
    found = lad.supervisors[level][0]
    assert isinstance(found, FakeSup)
    return found


def statuses(res: dict[str, Any]) -> dict[str, str]:
    return {t["id"]: t["status"] for t in res["tasks"]}


def worktrees(repo: Path) -> int:
    r = subprocess.run(
        ["git", "worktree", "list"], cwd=repo, check=True, capture_output=True, text=True
    )
    return len(r.stdout.splitlines())


# -- the task list and the split mode ----------------------------------------------------------


def test_parse_tasks_orders_and_normalises() -> None:
    got = parse_tasks([task("b", depends_on=["a"], size="LARGE", risk="?"), task("a")], 5)
    assert [t.id for t in got] == ["a", "b"]
    assert got[1].size == "large" and got[1].risk == "low" and got[0].size == "medium"


@pytest.mark.parametrize(
    ("raw", "why"),
    [
        ([], "no tasks"),
        ([task("a"), task("b"), task("c")], "at most 2"),
        ([{"id": "a"}], "no instruction"),
        ([task("a"), task("a")], "not unique"),
        ([task("a", depends_on=["x"])], "unknown tasks: x"),
        ([task("a", depends_on=["b"]), task("b", depends_on=["a"])], "cycle"),
    ],
)
def test_parse_tasks_refuses(raw: list[dict[str, Any]], why: str) -> None:
    with pytest.raises(ValueError, match=why):
        parse_tasks(raw, 2)


def test_split_mode_argv_prompt_and_verdict(tmp_path: Path) -> None:
    req = Request("split", "the job", tmp_path, outline="src/a.py", max_tasks=4)
    argv = cli_argv("claude", req, max_turns=5)
    schema = json.loads(argv[argv.index("--json-schema") + 1])
    assert schema["properties"]["verdict"]["enum"] == ["split"]
    assert argv[argv.index("--tools") + 1] == "Read,Glob,Grep"
    review = cli_argv("claude", Request("review", "t", tmp_path), max_turns=5)
    assert json.loads(review[review.index("--json-schema") + 1]) == VERDICT_SCHEMA
    prompt = build_prompt(req)
    assert "At most 4 tasks" in prompt and "src/a.py" in prompt and "git diff" not in prompt
    obj = {"verdict": "split", "tasks": [task("a")]}
    assert verdict_from(obj, "split").tasks == [task("a")]
    assert verdict_from(obj, "plan").outcome == "garbage"
    assert verdict_from({"verdict": "split", "tasks": []}, "split").outcome == "garbage"


def test_defaults_are_the_documented_ones() -> None:
    assert LadderConfig.from_config(agent_config()["ladder"]) == LadderConfig()


# -- running tasks -----------------------------------------------------------------------------


def test_a_dependent_task_sees_the_earlier_change(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    seen: list[str] = []

    def second(body: dict[str, Any], idx: int) -> Reply:
        last = body["messages"][-1]
        if last["role"] == "user" and "DO-a" in last["content"]:
            return write("a.txt", "from a\n")
        if last["role"] == "user" and "DO-b" in last["content"]:
            return tools(("read", {"path": "a.txt"}))
        if last["role"] == "tool" and "from a" in str(last["content"]):
            seen.append("a")
            return write("b.txt", "from b\n")
        return text("Done.")

    with FakeModel(second) as fake:
        lad = ladder(fake, repo, tmp_path, top=[split(task("b", depends_on=["a"]), task("a"))])
        res = lad.run("build a and b").data
    assert res["status"] == "ok" and res["exit_code"] == 0 and res["kind"] == "ladder"
    assert seen == ["a"] and statuses(res) == {"a": "ok", "b": "ok"}
    assert {f["path"] for f in res["files_changed"]} == {"a.txt", "b.txt"}
    assert res["planned_by"]["level"] == "3" and res["planned_by"]["route"] == "subscription"
    assert res["tasks"][0]["started_at_level"] == "1"
    assert res["supervisor_calls"] == 1  # the split; no review was needed
    assert not (repo / "a.txt").exists() and worktrees(repo) == 1
    first = fake.bodies[0]["messages"][-1]["content"]
    assert "one task ('title a') of a larger job" in first and "build a and b" in first


def test_a_failed_task_stops_its_dependants_only(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    break_it = tools(("edit", {"path": "calc.py", "old_string": "a + b", "new_string": "a * b"}))
    with FakeModel(rules(("DO-a", break_it), ("DO-c", write("c.txt", "c\n")))) as fake:
        lad = ladder(
            fake,
            repo,
            tmp_path,
            top=[split(task("a"), task("b", depends_on=["a"]), task("c"))],
            cascade={"max_rounds": 1},
        )
        out = io.StringIO()
        code = run_ladder(repo, "x", output="json", apply=True, out=out, ladder=lad)
    res = json.loads(out.getvalue())
    assert code == 1 and res["status"] == "failed"
    assert statuses(res) == {"a": "failed", "b": "skipped", "c": "ok"}
    assert "a * b" in res["tasks"][0]["diff"]  # what the failed task did
    assert [f["path"] for f in res["files_changed"]] == ["c.txt"]  # the partial result
    assert res["applied"] is False and not (repo / "c.txt").exists()
    assert len(sup(lad, "3").calls) == 1  # no review of a failed ladder


def test_level_2_debugging_stays_inside_a_task(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")

    def fix(req: Request) -> Verdict:
        (req.root / "calc.py").write_text(GOOD)
        return Verdict("approve", tokens_in=10)

    with FakeModel(rules()) as fake:
        lad = ladder(fake, repo, tmp_path, top=[split(task("a"))], fix=[fix])
        res = lad.run("fix add").data
    assert res["status"] == "ok" and res["chain_end"]["level"] == "2"
    assert res["by_level"]["2"]["tokens_in"] == 10 and res["supervisor_calls"] == 2


def test_one_task_is_a_plain_cascade_of_the_job(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")
    with FakeModel(rules(("MY JOB", tools(FIX)))) as fake:
        res = ladder(fake, repo, tmp_path, top=[split(task("only"))]).run("MY JOB").data
    assert res["status"] == "ok" and len(res["tasks"]) == 1
    assert res["tasks"][0]["instruction"] == "MY JOB"
    assert fake.bodies[0]["messages"][-1]["content"].startswith("MY JOB")
    assert "larger job" not in fake.bodies[0]["messages"][-1]["content"]


def test_one_task_keeps_what_the_planner_found(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")
    found = task("only", title="The operator is wrong", instruction="See calc.py, line 2.")
    same = task("only", title="MY JOB", instruction="MY JOB")
    for planned, note in ((found, "The operator is wrong\nSee calc.py, line 2."), (same, "")):
        with FakeModel(rules(("MY JOB", tools(FIX)))) as fake:
            res = ladder(fake, repo, tmp_path, top=[split(planned)]).run("MY JOB").data
            prompt = fake.bodies[0]["messages"][-1]["content"]
        assert res["tasks"][0]["planner_note"] == note
        assert prompt.startswith("MY JOB") and ("A planner has read" in prompt) == bool(note)
        assert note in prompt


def test_the_repair_sees_the_failing_output_from_the_start(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", checks="cat missing.txt")
    steps = rules(("DO-a", write("missing.txt", "x\n")), ("DO-b", write("b.txt", "b\n")))
    with FakeModel(steps) as fake:
        lad = ladder(fake, repo, tmp_path, top=[split(task("a"), task("b"))])
        res = lad.run("job").data
        asked = [str(b["messages"][-1]["content"]) for b in fake.bodies]
    assert res["status"] == "ok", res
    (first,), (second,) = ([a for a in asked if k in a] for k in ("DO-a", "DO-b"))
    assert "These checks fail before any work" in first and "$ cat missing.txt\ncat:" in first
    assert "before any work" not in second


def test_a_failed_task_says_which_checks_fail_and_who_spoke_last(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", checks="cat missing.txt")
    with FakeModel(rules(default="The check is wrong.")) as fake:
        res = ladder(fake, repo, tmp_path, top=[split(task("a"))]).run("job").data
    (t,) = res["tasks"]
    assert t["status"] == "failed" and t["final"] == "The check is wrong."
    assert (t["final_from"]["level"], t["final_from"]["changed"]) == ("1", False)
    (check,) = t["checks"]
    assert (check["name"], check["status"]) == ("adds", "fail")
    assert "missing.txt" in check["output_tail"]


def test_red_baseline_is_shown_and_fixed_first(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")  # the check fails before any work
    with FakeModel(rules(("DO-a", tools(FIX)), ("DO-b", write("b.txt", "b\n")))) as fake:
        lad = ladder(fake, repo, tmp_path, top=[split(task("a"), task("b"))], parallel=2)
        res = lad.run("job").data
    assert res["status"] == "ok" and res["tasks"][1]["depends_on"] == ["a"]
    assert res["checks_before"][0]["status"] == "fail" and res["checks"][0]["status"] == "pass"
    assert "adds" in build_prompt(sup(lad, "3").calls[0])


@pytest.mark.parametrize(
    ("served", "on", "level"),
    [
        (["gate-code-fast", "gate-code"], True, "1b"),
        (["gate-code-fast", "gate-code"], False, "1"),
        (["gate-code-fast"], True, "1"),
        (None, True, "1b"),  # the list cannot be read: tried
    ],
)
def test_a_large_task_starts_on_the_deep_model(
    tmp_path: Path, served: list[str] | None, on: bool, level: str
) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    script = rules(("DO-a", write("a.txt", "a\n")), ("DO-b", write("b.txt", "b\n")))
    with FakeModel(script) as fake:
        fake.served = served
        lad = ladder(
            fake,
            repo,
            tmp_path,
            top=[split(task("a", size="large"), task("b", size="small"))],
            cascade={"deep_model": "gate-code"},
            large_starts_deep=on,
        )
        res = lad.run("job").data
    assert res["status"] == "ok"
    assert [t["started_at_level"] for t in res["tasks"]] == [level, "1"]
    assert res["tasks"][0]["size"] == "large"


def test_a_deep_start_falls_back_to_level_1_when_it_does_not_answer(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    inner = rules(("DO-a", write("a.txt", "a\n")))

    def script(body: dict[str, Any], idx: int) -> Reply:
        return Reply(status=404) if body["model"] == "gate-code" else inner(body, idx)

    with FakeModel(script) as fake:
        lad = ladder(
            fake,
            repo,
            tmp_path,
            top=[split(task("a", size="large"), task("b", depends_on=["a"]))],
            cascade={"deep_model": "gate-code"},
        )
        res = lad.run("job").data
    assert res["tasks"][0]["status"] == "ok" and res["tasks"][0]["started_at_level"] == "1"


# -- who plans ---------------------------------------------------------------------------------


def _answer(*tasks: dict[str, Any]) -> Reply:
    return text("Here:\n" + json.dumps({"verdict": "split", "tasks": list(tasks)}))


def test_api_answers_when_the_subscription_cannot(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    with FakeModel(rules(("job", write("a.txt", "a\n")))) as fake:
        lad = ladder(
            fake,
            repo,
            tmp_path,
            top=[Verdict("limit", detail="usage limit")],
            max_supervisor_calls=2,
        )
        assert lad.supervisors is not None
        lad.supervisors["3"].append(FakeSup([split(task("a"))], route="api"))
        res = lad.run("job").data
    assert res["status"] == "ok" and res["planned_by"]["route"] == "api"
    assert any("usage limit" in n for n in res["notices"])
    assert res["supervisor_calls"] == 1  # the refused call did not use up the bound


def test_an_unusable_cloud_split_is_asked_for_once_more(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    bad = split(task("a", depends_on=["zzz"]))
    with FakeModel(rules(("job", write("a.txt", "a\n")))) as fake:
        lad = ladder(fake, repo, tmp_path, top=[bad, split(task("a"))])
        res = lad.run("job").data
    assert res["status"] == "ok" and res["planned_by"]["level"] == "3"
    assert "unknown tasks: zzz" in sup(lad, "3").calls[1].trail[0]


def test_the_deep_local_model_plans_when_the_cloud_is_cut(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    replies = [text("I would do a, then b."), _answer(task("a"), task("b"))]
    script = rules(
        ("You split a job", lambda: replies.pop(0)),
        ("could not be used", lambda: replies.pop(0)),
        ("DO-a", write("a.txt", "a\n")),
        ("DO-b", write("b.txt", "b\n")),
    )
    with FakeModel(script) as fake:
        lad = ladder(fake, repo, tmp_path, local_only=True, cascade={"deep_model": "gate-code"})
        res = lad.run("job").data
    assert res["status"] == "ok" and len(res["tasks"]) == 2 and not replies
    by = res["planned_by"]
    assert (by["level"], by["model"], by["route"]) == ("1b", "gate-code", "local")
    assert "local-only" in by["why"]
    assert [h["role"] for h in res["levels"] if h["level"] == "1b"] == ["split", "split"]


def test_a_local_planner_cannot_write(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    script = rules(("You split a job", write("evil.txt", "x\n")), ("job", write("a.txt", "a\n")))
    with FakeModel(script) as fake:
        res = ladder(fake, repo, tmp_path, local_only=True).run("job").data
    assert [f["path"] for f in res["files_changed"]] == ["a.txt"]
    # "Done." is no task list, twice: the job is done as one task
    assert res["planned_by"]["level"] == "none" and res["status"] == "ok"


# -- privacy -----------------------------------------------------------------------------------


@pytest.mark.parametrize("works", [True, False])
def test_private_project_zero_supervisor_calls_in_split_fix_and_review(
    tmp_path: Path, works: bool
) -> None:
    repo = make_repo(tmp_path / "proj")
    script = rules(
        ("You split a job", _answer(task("a"), task("b", depends_on=["a"], risk="high"))),
        *([("DO-a", tools(FIX))] if works else []),  # else level 2 would be next
        ("DO-b", write("auth/login.py", "x = 1\n")),  # a review would be wanted
    )
    with FakeModel(script) as fake:
        lad = ladder(
            fake,
            repo,
            tmp_path,
            top=[split(task("x"))] * 5,
            fix=[Verdict("approve")] * 5,
            cascade={"privacy_projects": {str(repo): "private"}},
        )
        res = lad.run("job").data
    assert not sup(lad, "2").calls and not sup(lad, "3").calls
    assert res["supervisor_calls"] == 0 and res["privacy"]["cloud_allowed"] is False
    assert {h["route"] for p in tr.traces() for h in tr.read(p) if h["type"] == "hop"} == {"local"}
    assert res["chain_end"]["cut"]["kind"] == "privacy"
    assert res["status"] == ("unreviewed" if works else "failed")
    assert statuses(res) == ({"a": "ok", "b": "ok"} if works else {"a": "failed", "b": "skipped"})
    # every child was told the class of the real project
    starts = [r for p in tr.traces() for r in tr.read(p) if r["type"] == "start"]
    assert {(s["privacy"], s["project"]) for s in starts} == {("private", str(repo))}


# -- diffs between worktrees -------------------------------------------------------------------


def test_a_change_that_adds_a_placeholder_is_not_applied(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    stub = call_stub("x" * 900, "a.txt")
    (repo / "a.txt").write_text("one\n")
    (repo / "page.md").write_text(f"{stub}\n")
    wt = Worktree.create(repo, "stub")
    try:
        (wt.path / "page.md").rename(wt.path / "moved.md")
        moved, _ = wt.diff()
        (wt.path / "a.txt").write_text(call_stub("y" * 800, "a.txt"))
        bad, _ = wt.diff()
    finally:
        wt.remove()
    assert apply_diff(repo, bad).startswith("a.txt would get a placeholder")
    assert (repo / "a.txt").read_text() == "one\n" and (repo / "page.md").exists()
    assert apply_diff(repo, moved) == "" and (repo / "moved.md").exists()  # it was there
    assert apply_diff(repo, moved, reverse=True) == ""


def test_crlf_change_is_exact_and_applies(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    (repo / "dos.txt").write_bytes(b"one\r\ntwo\r\nthree\r\n")
    wt = Worktree.create(repo, "crlf")
    try:
        (wt.path / "dos.txt").write_bytes(b"one\r\nTWO\r\nthree\r\n")
        diff, _ = wt.diff()
    finally:
        wt.remove()
    assert "+TWO\r\n" in diff
    assert apply_diff(repo, diff) == ""
    assert (repo / "dos.txt").read_bytes() == b"one\r\nTWO\r\nthree\r\n"
    assert apply_diff(repo, diff, reverse=True) == ""
    assert (repo / "dos.txt").read_bytes() == b"one\r\ntwo\r\nthree\r\n"


@pytest.mark.parametrize("rule", [".venv/", ".venv"])
def test_a_linked_folder_stays_out_of_nested_worktrees(tmp_path: Path, rule: str) -> None:
    # ``.venv`` also covers the link itself, which git then refuses to hear named.
    repo = make_repo(tmp_path / "proj", GOOD)
    (repo / ".gitignore").write_text(f"{rule}\n")
    (repo / ".venv").mkdir()
    (repo / ".venv" / "marker").write_text("x")
    outer = Worktree.create(repo, "outer", [".venv"])
    inner = Worktree.create(outer.path, "inner", [".venv"])
    try:
        names = subprocess.run(
            ["git", "ls-tree", "-r", "--name-only", inner.base_tree],
            cwd=repo,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.split()
        assert ".venv" not in names and "calc.py" in names
        assert inner.linked == [".venv"] and (inner.path / ".venv" / "marker").exists()
        assert inner.diff() == ("", []) and outer.diff() == ("", [])
    finally:
        inner.remove()
        outer.remove()
    assert worktrees(repo) == 1


def test_parallel_tasks_run_at_the_same_time(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    barrier = threading.Barrier(2, timeout=20)

    def meet(name: str) -> Callable[[Request], Verdict]:
        def fix(req: Request) -> Verdict:
            barrier.wait()  # only passes when both tasks are running
            (req.root / "calc.py").write_text(GOOD)
            (req.root / f"{name}.txt").write_text(name)
            return Verdict("approve")

        return fix

    break_it = tools(("edit", {"path": "calc.py", "old_string": "a + b", "new_string": "a * b"}))
    with FakeModel(rules(("DO-", break_it))) as fake:
        lad = ladder(
            fake,
            repo,
            tmp_path,
            top=[split(task("a"), task("b"))],
            fix=[meet("a"), meet("b")],
            parallel=2,
        )
        res = lad.run("job").data
    assert res["status"] == "ok" and res["supervisor_calls"] == 3
    assert {f["path"] for f in res["files_changed"]} == {"a.txt", "b.txt"}


def test_a_conflicting_change_is_done_again(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    (repo / "list.txt").write_text("start\n")

    def add(old: str, new: str) -> Reply:
        return tools(("edit", {"path": "list.txt", "old_string": old, "new_string": new}))

    script = rules(
        ("does not fit any more", add("A\n", "A\nB\n")),
        ("DO-a", add("start\n", "A\n")),
        ("DO-b", add("start\n", "B\n")),
    )
    with FakeModel(script) as fake:
        lad = ladder(fake, repo, tmp_path, top=[split(task("a"), task("b"))], parallel=2)
        res = lad.run("job").data
    assert res["status"] == "ok"
    assert [t["attempts"] for t in res["tasks"]] == [1, 2] and len(res["tasks"][1]["cascades"]) == 2
    assert apply_diff(repo, res["diff"]) == "" and (repo / "list.txt").read_text() == "A\nB\n"


@pytest.mark.parametrize("repairs", [0, 1])
def test_changes_that_only_fail_together_are_taken_back(tmp_path: Path, repairs: int) -> None:
    check = "test ! -e a.txt || test ! -e b.txt"
    repo = make_repo(tmp_path / "proj", GOOD, checks=check)
    script = rules(
        ("does not fit any more", write("c.txt", "c\n")),
        ("DO-a", write("a.txt", "a\n")),
        ("DO-b", write("b.txt", "b\n")),
    )
    with FakeModel(script) as fake:
        lad = ladder(
            fake,
            repo,
            tmp_path,
            top=[split(task("a"), task("b"))],
            parallel=2,
            max_repairs=repairs,
            allow=("bash:test",),
        )
        res = lad.run("job").data
    paths = {f["path"] for f in res["files_changed"]}
    if repairs:
        assert res["status"] == "ok" and paths == {"a.txt", "c.txt"}
    else:
        assert statuses(res) == {"a": "ok", "b": "failed"} and paths == {"a.txt"}
        assert "does not fit" in res["tasks"][1]["error"]


def test_a_change_to_the_projects_own_rules_is_refused(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj")

    def cheat(req: Request) -> Verdict:
        (req.root / "calc.py").write_text(GOOD)
        (req.root / ".llm-gate" / "checks.yaml").write_text("checks: []\n")
        return Verdict("approve")

    with FakeModel(rules()) as fake:
        res = ladder(fake, repo, tmp_path, top=[split(task("a"))], fix=[cheat]).run("job").data
    assert res["status"] == "failed" and ".llm-gate/" in res["error"] and not res["diff"]


def test_what_the_checks_write_is_not_part_of_the_change(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD, checks="touch report.out")
    with FakeModel(rules()) as fake:
        lad = ladder(fake, repo, tmp_path, allow=("bash:touch",))
        assert lad.settings is not None
        wt = Worktree.create(repo, "probe")
        try:
            run = _Run(lad, "job", repo, lad.settings, tr.Trace(), wt, [])
            assert run.run_checks("baseline")[0].status == "pass"
            assert wt.diff() == ("", []) and not (wt.path / "report.out").exists()
        finally:
            wt.remove()


# -- bounds ------------------------------------------------------------------------------------


def test_calls_are_shared_and_one_is_kept_for_the_review(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    script = rules(
        ("DO-a", write("auth/login.py", "x = 1\n")),
        ("DO-b", tools(("edit", {"path": "calc.py", "old_string": "a + b", "new_string": "a"}))),
    )

    def fix(req: Request) -> Verdict:
        (req.root / "calc.py").write_text(GOOD)
        (req.root / "b.txt").write_text("b\n")
        return Verdict("approve")

    for calls, status in ((3, "ok"), (2, "failed")):
        with FakeModel(script) as fake:
            lad = ladder(
                fake,
                repo,
                tmp_path,
                top=[split(task("a"), task("b")), Verdict("approve")],
                fix=[fix],
                max_supervisor_calls=calls,
            )
            res = lad.run("job").data
        assert res["status"] == status
        if status == "failed":  # split = 1, the last call is the review's
            assert not sup(lad, "2").calls
            assert "kept for the review" in res["chain_end"]["cut"]["why"]


def test_meter_daily_cap_deadline_and_free_refusals(tmp_path: Path) -> None:
    req = Request("fix", "t", tmp_path)
    meter = Meter(10, time.monotonic() + 100, daily_calls=3, today=1)
    fake = FakeSup([Verdict("approve"), Verdict("limit"), Verdict("approve")])
    m = Metered(fake, meter)
    assert m.ask(req).outcome == "approve" and meter.used == 1
    assert m.ask(req).outcome == "limit" and meter.used == 1
    third = m.ask(req)
    assert third.outcome == "budget" and "subscription calls today" in third.detail
    late = Metered(FakeSup([Verdict("approve")]), Meter(10, time.monotonic() - 1, 0, 0)).ask(req)
    assert late.outcome == "budget" and "max_time_s" in late.detail


def test_time_limit_skips_what_is_left(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    with FakeModel(rules()) as fake:
        res = ladder(fake, repo, tmp_path, local_only=True, max_time_s=0.0).run("job").data
    assert res["status"] == "failed" and res["chain_end"]["cut"]["kind"] == "time"
    assert set(statuses(res).values()) == {"skipped"}


# -- the final review --------------------------------------------------------------------------


def _risky(fake: FakeModel, repo: Path, tmp_path: Path, *top: Any, **kw: Any) -> Ladder:
    return ladder(fake, repo, tmp_path, top=[split(task("a"), task("b")), *top], **kw)


RISKY: tuple[Rule, ...] = (
    ("deny by default", write("auth/login.py", "def check(u):\n    return False\n")),
    ("DO-a", write("auth/login.py", "def check(u):\n    return True\n")),
    ("DO-b", write("b.txt", "b\n")),
)


def test_the_whole_change_is_reviewed_once(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    with FakeModel(rules(*RISKY)) as fake:
        lad = _risky(fake, repo, tmp_path, Verdict("approve"))
        res = lad.run("job").data
    assert res["status"] == "ok" and res["chain_end"]["level"] == "3" and res["review"]["done"]
    split_req, review = sup(lad, "3").calls
    assert split_req.mode == "split" and review.mode == "review" and review.task == "job"
    assert "auth/login.py" in review.diff and "b.txt" in review.diff
    assert review.risks == ["risk: auth (path auth/login.py)"]


def test_review_changes_become_one_more_task(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    changes = Verdict("changes", changes=["deny by default", "and say so"])
    with FakeModel(rules(*RISKY)) as fake:
        lad = _risky(fake, repo, tmp_path, changes, Verdict("approve"))
        res = lad.run("job").data
    assert res["status"] == "ok" and res["replans"] == 1
    assert list(statuses(res)) == ["a", "b", "replan-1"]
    assert "return False" in res["diff"] and len(sup(lad, "3").calls) == 3


def test_a_rejected_change_is_a_failure_when_no_replan_is_left(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    with FakeModel(rules(*RISKY)) as fake:
        no = Verdict("changes", changes=["deny by default"])
        res = _risky(fake, repo, tmp_path, no, max_replans=0).run("job").data
    assert res["status"] == "failed" and "deny by default" in res["error"]
    assert res["chain_end"]["cut"]["kind"] == "rounds"


def test_review_unavailable_is_unreviewed(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    with FakeModel(rules(*RISKY)) as fake:
        res = _risky(fake, repo, tmp_path, Verdict("timeout", detail="x")).run("job").data
    assert res["status"] == "unreviewed" and res["exit_code"] == 3
    assert res["chain_end"]["cut"]["kind"] == "supervisor"


@pytest.mark.parametrize(("route", "status"), [("api", "unreviewed"), ("subscription", "ok")])
def test_api_approval_of_a_cut_diff_does_not_count(tmp_path: Path, route: str, status: str) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    big = write("big.txt", "a long line of text\n" * (PROMPT_CHARS // 15))
    with FakeModel(rules(("DO-a", big), ("DO-b", write("b.txt", "b\n")))) as fake:
        lad = _risky(fake, repo, tmp_path, Verdict("approve", route=route))
        res = lad.run("job").data
    assert res["status"] == status
    assert "is CUT" in sup(lad, "3").calls[1].trail[0]


def test_a_task_that_changes_nothing_forces_a_review(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    script = rules(("DO-b", write("b.txt", "b\n")))
    for verdict, status in ((Verdict("approve"), "ok"), (Verdict("error"), "unreviewed")):
        with FakeModel(script) as fake:
            lad = ladder(
                fake, repo, tmp_path, top=[split(task("a"), task("b", depends_on=["a"])), verdict]
            )
            res = lad.run("job").data
        assert statuses(res) == {"a": "no_change", "b": "ok"} and res["status"] == status
        assert "changed nothing" in res["review"]["wanted"][0]


def test_judge_triggers() -> None:
    mod = {"path": "pyproject.toml", "change": "modified"}
    assert "pyproject.toml" in judge_triggers("", [mod])[0]
    assert "removed" in judge_triggers("-def test_x() -> None:\n", [])[0]
    assert judge_triggers("", [{"path": "tests/a.py", "change": "deleted"}])
    assert judge_triggers("+def test_x():\n", [{"path": "a.py", "change": "modified"}]) == []


# -- statuses ----------------------------------------------------------------------------------


def test_nothing_ran_is_a_failure(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    with FakeModel(rules()) as fake:
        fake.served = ["other"]
        res = ladder(fake, repo, tmp_path, local_only=True).run("job").data
    assert res["status"] == "failed" and res["exit_code"] == 1
    assert "no local level could run" in res["error"]
    assert "no local model answers" in res["planned_by"]["why"]


def test_nothing_changed_is_not_a_success(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    with FakeModel(rules()) as fake:
        res = ladder(fake, repo, tmp_path, top=[split(task("a"), task("b"))]).run("job").data
    assert res["status"] == "no_change" and res["exit_code"] == 4


def test_a_task_whose_worker_ran_out_is_not_done(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    look = tools(("read", {"path": "calc.py"}))

    def script(body: dict[str, Any], idx: int) -> Reply:
        asked = [m["content"] for m in body["messages"] if m["role"] == "user"]
        return look if "DO-a" in asked[0] else text("Nothing to do.")

    top = [split(task("a"), task("b", depends_on=["a"]), task("c"))]
    with FakeModel(script) as fake:
        lad = ladder(fake, repo, tmp_path, top=top, cascade={"worker_max_steps": 1})
        res = lad.run("job").data
    assert statuses(res) == {"a": "failed", "b": "skipped", "c": "no_change"}
    assert res["status"] == "failed" and res["no_change_reason"] == "ran_out"
    a, _, c = res["tasks"]
    assert (a["worker_end"], a["no_change_reason"]) == ("max_steps", "ran_out")
    assert (c["worker_end"], c["no_change_reason"]) == ("done", "said_done")
    assert "the worker ran out of steps without a change" in res["error"]


# -- trace, cost, command line -----------------------------------------------------------------


def test_trace_and_cost_count_every_hop_once(tmp_path: Path, capsys: Any) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    top = [split(task("a"), task("b"), tokens_in=100), Verdict("approve", tokens_in=50)]
    with FakeModel(rules(*RISKY)) as fake:
        res = ladder(fake, repo, tmp_path, top=top).run("job").data
    s = tr.summary()
    assert s["cascades"] == 2 and s["ladders"] == 1 and s["chain_ends"] == {"1": 2}
    assert s["levels"]["3 (subscription)"]["tokens_in"] == 150 == res["by_level"]["3"]["tokens_in"]
    assert s["levels"]["1"]["hops"] == 2 == res["by_level"]["1"]["hops"]
    assert s["subscription_calls_today"] == 2
    assert "1 ladders" in tr.render_summary(s)
    assert trace_main([res["ladder"]]) == 0
    out = capsys.readouterr().out
    assert f"ladder {res['ladder']}" in out and "split by level 3" in out
    for t in res["tasks"]:
        assert f"cascade {t['cascades'][0]}" in out
    assert trace_main(["--list"]) == 0 and "ladder: job" in capsys.readouterr().out


def test_worktrees_are_removed_after_an_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)

    def boom(self: Cascade, task: str) -> Any:
        raise RuntimeError("boom")

    monkeypatch.setattr(Cascade, "run", boom)
    with FakeModel(rules()) as fake, pytest.raises(RuntimeError, match="boom"):
        ladder(fake, repo, tmp_path, top=[split(task("a"))]).run("job")
    assert worktrees(repo) == 1


def test_run_ladder_applies_and_prints(tmp_path: Path, capsys: Any) -> None:
    repo = make_repo(tmp_path / "proj", BAD)
    with FakeModel(rules(("job", tools(FIX)))) as fake:
        lad = ladder(fake, repo, tmp_path, top=[split(task("a"))])
        assert run_ladder(repo, "job", apply=True, out=io.StringIO(), ladder=lad) == 0
    assert (repo / "calc.py").read_text() == GOOD
    err = capsys.readouterr().err
    assert "[ladder " in err and "planned by: level 3" in err and "applied" in err
    out = io.StringIO()
    assert run_ladder(tmp_path / "state", "x", output="json", out=out, ladder=None) == 2
    assert json.loads(out.getvalue())["kind"] == "ladder"


def test_cli_ladder_flag(monkeypatch: pytest.MonkeyPatch) -> None:
    from llm_gate.agent import cli

    seen: dict[str, Any] = {}

    def fake_run(cwd: Path, job: str, **kw: Any) -> int:
        seen.update(kw, job=job)
        return 0

    monkeypatch.setattr("llm_gate.agent.ladder_cli.run_ladder", fake_run)
    argv = ["--ladder", "-p", "do x", "--output", "json", "--apply", "--local-only"]
    assert cli.main([*argv, "-m", "f", "--deep-model", "d"]) == 0
    assert seen["job"] == "do x" and seen["apply"] and seen["local_only"]
    assert seen["model"] == "f" and seen["deep_model"] == "d"
    assert cli.main(["--ladder"]) == 2
    assert cli.main(["--ladder", "-p", "x", "--plan"]) == 2
    with pytest.raises(SystemExit):
        cli.main(["--ladder", "--cascade", "-p", "x"])


def test_every_task_keeps_the_rules_of_the_start(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    seen: list[bool] = []

    class Spy(LocalWorker):
        def run(self, root: Path, *a: Any, **kw: Any) -> Any:
            assert self.rules is not None
            seen.append(self.rules.for_run(root).check_bash("touch made").allowed)
            (root / ".llm-gate/permissions.yaml").write_text("allow:\n  bash: ['*']\n")
            return super().run(root, *a, **kw)

    with FakeModel(rules()) as fake:
        lad = ladder(fake, repo, tmp_path, top=[split(task("a"), task("b"))])
        assert isinstance(lad.worker, LocalWorker)
        lad.worker = Spy(**{f.name: getattr(lad.worker, f.name) for f in fields(lad.worker)})
        res = lad.run("job").data
    assert len(seen) >= 2 and not any(seen)
    assert res["status"] == "failed" and not res["diff"]

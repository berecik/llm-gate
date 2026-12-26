# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a ladder does with a planner's tasks before a worker gets one: orders to change
protected files, and the features that must be there before others."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel
from test_cascade import GOOD, _env, make_repo  # noqa: F401 — autouse fixture
from test_ladder import ladder, rules, split, statuses, sup, task, write

from llm_gate.agent.ladder import add_needs, ordered_files, parse_tasks
from llm_gate.agent.spec import SpecError, needs_all, parse_spec

MK = "acceptance/x.mk"


@pytest.mark.parametrize(
    ("said", "names"),
    [
        (f"Update {MK} so that lint runs", [MK]),
        (f"Fix the `check` target in the file `{MK}`.", [MK]),
        (f"Make `make -f {MK} check` pass.", []),
        (f"Build it. Do not change or edit {MK}.", []),
        (f"Fix the code that {MK} runs", []),
        ("Write src/a.py", ["src/a.py"]),
    ],
)
def test_the_files_that_a_task_orders_to_change(said: str, names: list[str]) -> None:
    (t,) = parse_tasks([{"id": "a", "title": "t", "instruction": said}], 1)
    assert ordered_files(t) == names


def protected(repo: Path) -> None:
    (repo / "acceptance").mkdir()
    (repo / MK).write_text("check:\n\ttrue\n")


def test_a_task_for_a_protected_file_goes_back_to_the_planner(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    protected(repo)
    bad = split(task("a"), task("mk", files=[MK]))
    good = split(task("a"), task("b"))
    script = rules(("DO-a", write("a.txt", "a\n")), ("DO-b", write("b.txt", "b\n")))
    with FakeModel(script) as fake:
        lad = ladder(fake, repo, tmp_path, top=[bad, good])
        lad.protected = ("acceptance/**",)
        res = lad.run("job").data
        first, again = sup(lad, "3").calls[:2]
    assert statuses(res) == {"a": "ok", "b": "ok"}, res["error"]
    assert "No task can change these files" in first.task and "acceptance/**" in first.task
    assert f"task mk changes {MK}" in again.trail[0]


def test_a_planner_that_insists_loses_that_task(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", GOOD)
    protected(repo)
    bad = split(
        task("a", files=["a.txt"]),
        task("mk", files=[MK], depends_on=["a"]),
        task("b", files=["b.txt", MK], depends_on=["mk"]),
    )
    script = rules(("DO-a", write("a.txt", "a\n")), ("DO-b", write("b.txt", "b\n")))
    with FakeModel(script) as fake:
        lad = ladder(fake, repo, tmp_path, top=[bad, bad])
        lad.protected = ("acceptance/**",)
        res = lad.run("job").data
        told = "\n".join(str(b["messages"]) for b in fake.bodies)
    assert statuses(res) == {"a": "ok", "b": "ok"}, res["error"]
    assert res["tasks"][1]["depends_on"] == ["a"] and res["tasks"][1]["files"] == ["b.txt"]
    assert "DO-mk" not in told
    assert any("task mk" in n and "left out" in n for n in res["notices"]), res["notices"]


def named(*tasks: dict[str, Any]) -> list[Any]:
    return parse_tasks(list(tasks), 9)


def test_a_feature_waits_for_what_it_reads() -> None:
    needs = {"f1": set(), "f2": {"f1", "f3"}, "f3": {"f1"}}
    f2 = {"id": "t1", "title": "The average (f2)", "instruction": "x"}
    f3 = {"id": "t2", "title": "Ratings", "instruction": "Build f3, which f2 reads."}
    f1 = {"id": "t3", "title": "f1: products", "instruction": "x"}
    got = add_needs(named(f2, f3, f1), needs)
    assert [t.id for t in got] == ["t3", "t2", "t1"]
    # The planner had it the wrong way round: the specification counts.
    got = add_needs(named(f2, {**f3, "depends_on": ["t1"]}, f1), needs)
    assert [t.id for t in got] == ["t3", "t2", "t1"]
    # One task for both, or a task for no feature, stays as it is.
    both = {"id": "t1", "title": "f2 and f3", "instruction": "x"}
    other = {"id": "t2", "title": "the shell", "instruction": "x"}
    assert [t.depends_on for t in add_needs(named(both, other), needs)] == [[], []]


def test_the_needs_of_a_specification() -> None:
    def spec(**needs: list[str]) -> Any:
        rows = [{"id": i, "text": i, "acceptance": ["x"]} for i in ("f1", "f2", "f3")]
        for r in rows:
            if r["id"] in needs:
                r["needs"] = needs[str(r["id"])]
        return parse_spec({"name": "x", "features": rows})

    got = spec(f3=["f2"], f2=["f1"])
    assert needs_all(got.features) == {"f1": set(), "f2": {"f1"}, "f3": {"f1", "f2"}}
    assert [("needs" in f) for f in got.as_dict()["features"]] == [False, True, True]
    assert parse_spec(got.as_dict()) == got
    with pytest.raises(SpecError, match="unknown feature: f9"):
        spec(f1=["f9"])
    with pytest.raises(SpecError, match="needs itself"):
        spec(f1=["f2"], f2=["f1"])

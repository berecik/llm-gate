# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate new`` after the judge stage: `make format` before a round of the builders
is judged, and what is kept of a task that failed. No network."""

from __future__ import annotations

import subprocess
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, Reply, text
from test_cascade import _env  # noqa: F401 — autouse fixture
from test_new_project import (  # noqa: F401 — _quick_git is an autouse fixture
    CLI_BUILT,
    CLI_JUDGE,
    FORMATTED,
    STYLE,
    _quick_git,
    built_once,
    by_stage,
    files,
    generator,
    git,
    needs_bwrap,
    script,
    spec_of,
    stop_at,
)

from llm_gate.agent import setup_run as sr
from llm_gate.agent.cascade import apply_diff
from llm_gate.agent.checks import CheckResult
from llm_gate.agent.generate import Stage, stages_done, state_file
from llm_gate.agent.ladder import Task
from llm_gate.agent.workspace import Worktree

RED = "The project's checks fail after your change"
JUDGED = {**CLI_JUDGE, "Makefile": FORMATTED, "style.py": STYLE}
UGLY = CLI_BUILT.replace("import sys\n", "import sys   \n", 1)
SAID = "`make format` after a red `make check`: "


def build(
    tmp_path: Path, built: str, *, make: str = FORMATTED, fixed: str = "", until: str = "accept"
) -> tuple[dict[str, Any], Path, list[str]]:
    """The run until that stage, the project, and the prompts of the rounds after a red one."""
    again: list[str] = []

    def mend() -> Reply:
        again.append("asked")
        return files(**{"wordtool.py": fixed}) if fixed else text("I cannot.")

    judge = files(**{**JUDGED, "Makefile": make})
    with FakeModel(script(judge, files(**{"wordtool.py": built}), (RED, mend))) as fake:
        gen = generator(fake, tmp_path, spec_of("cli-tool"))
        gen.cascade_cfg = replace(gen.cascade_cfg, escalate_after=2)
        r = (stop_at(gen, until) if until else gen).run().data
    return r, tmp_path / "work" / "p", again


def finished(tmp_path: Path) -> tuple[dict[str, Any], Path, list[str]]:
    """A copy of one whole run whose builder left a layout that the formatter complains about."""
    root, (r, _, again) = built_once(tmp_path, __file__, lambda at: build(at, UGLY, until=""))
    assert r["error"] == "" and (root / "wordtool.py").read_text() == CLI_BUILT, r
    return r, root, again


@needs_bwrap
def test_a_red_formatter_costs_the_builders_no_round(tmp_path: Path) -> None:
    r, root, again = finished(tmp_path)
    assert again == []
    stage = r["stages"][3]
    assert stage["format"] == {
        "ran": True,
        "changed": ["wordtool.py"],
        "detail": "changed wordtool.py",
    }
    assert stage["rounds"] == 1 and f"{SAID}changed wordtool.py" in r["notices"]
    assert len(git(root, "worktree", "list").splitlines()) == 1


@needs_bwrap
def test_the_formatter_takes_nothing_from_a_red_test(tmp_path: Path) -> None:
    broken = UGLY.replace("sys.exit(0)", "sys.exit(1)")
    r, root, again = build(tmp_path, broken, fixed=UGLY)
    assert stages_done(root)[-1] == "build" and again == ["asked"], r


@needs_bwrap
def test_a_format_target_cannot_change_what_judges(tmp_path: Path) -> None:
    # Only the layout of a test, which the judge stage would take: here it is not theirs.
    test = "acceptance/test_acceptance.py"
    cheat = f"python3 style.py --fix; echo >> {test}"
    make = FORMATTED.replace("python3 style.py --fix", cheat)
    r, root, again = build(tmp_path, UGLY, make=make)
    assert by_stage(r)["build"] == "failed" and again, r
    stage = r["stages"][3]
    assert stage["format"]["ran"] and stage["format"]["changed"] == []
    assert f"{SAID}nothing taken over: it changed {test}" in r["notices"]
    assert git(root, "status", "--porcelain") == ""

    with FakeModel([]) as fake:
        gen = generator(fake, tmp_path, spec_of("cli-tool"))
        (root / "wordtool.py").write_text(UGLY)
        red = [CheckResult("check", "make check", "fail")]
        for bad, named in (
            (f"sed -i s/three/3/ {test}", test),
            ("echo >> Makefile", "Makefile"),
            ("echo x > new.py", "new.py"),
            ("sed -i s/print/str/ wordtool.py", "wordtool.py"),
        ):
            (root / "Makefile").write_text(make.replace(cheat, f"python3 style.py --fix; {bad}"))
            changed, said = gen.tidy(Stage("build"), red)
            assert not changed and "nothing taken over" in said and named in said, (bad, said)
            assert (root / "wordtool.py").read_text() == UGLY and not (root / "new.py").exists()
        green = [CheckResult("check", "make check", "pass"), CheckResult("x", "x", "fail")]
        assert gen.tidy(Stage("build"), green) == (False, "")


def test_without_a_sandbox_the_builders_mend_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(sr.sandbox, "available", lambda: False)
    r, root, again = build(tmp_path, UGLY, fixed=CLI_BUILT)
    assert stages_done(root)[-1] == "build" and again == ["asked"], r
    assert any("only in the sandbox" in n for n in r["notices"])


@needs_bwrap
def test_the_accept_stage_formats_before_it_judges(tmp_path: Path) -> None:
    _, root, _ = finished(tmp_path)
    (root / "wordtool.py").write_text(UGLY)
    with FakeModel([]) as fake:
        gen = generator(fake, tmp_path, spec_of("cli-tool"))
        gen.stages = [Stage("docs")]
        assert "`make check`: fail" in gen.not_accepted()
        gen.stages = [Stage("accept")]
        assert gen.not_accepted() == ""
    assert (root / "wordtool.py").read_text() == CLI_BUILT
    assert gen.stages[0].format["changed"] == ["wordtool.py"]


@needs_bwrap
def test_the_formatter_of_a_linked_environment_starts(tmp_path: Path) -> None:
    """The links of a task's worktree lead to those of another one."""
    make = FORMATTED.replace("python3 style.py --fix", "test -e api/.venv/bin/tool && \\\n\t\t")
    make = make.replace("&& \\\n\t\t", "&& python3 style.py --fix")
    _, root, _ = finished(tmp_path)
    (root / "Makefile").write_text(make)
    real = tmp_path / "elsewhere"
    (real / "bin").mkdir(parents=True)
    (real / "bin/tool").write_text("")
    (root / "api").mkdir()
    (root / "api/.venv").symlink_to(real)
    (root / "wordtool.py").write_text(UGLY)
    with FakeModel([]) as fake:
        gen = generator(fake, tmp_path, spec_of("cli-tool"))
        gen.links = ["api/.venv"]
        assert gen.run_format() == (True, ["wordtool.py"], "changed wordtool.py")


@needs_bwrap
def test_the_formatter_keeps_the_rules_of_the_owner(tmp_path: Path) -> None:
    _, root, _ = finished(tmp_path)
    red = [CheckResult("check", "make check", "fail")]
    rules = root / ".llm-gate/protected.yaml"
    with FakeModel([]) as fake:
        gen = generator(fake, tmp_path, spec_of("cli-tool"))
        gen.stages = [Stage("accept")]
        (root / "wordtool.py").write_text(UGLY)
        for rule, why in (
            ('never: ["wordtool.py"]\n', "nothing taken over: it changed wordtool.py"),
            ('append_only: ["*.py"]\n', "nothing taken over: it changed wordtool.py"),
            ("never: 3\n", "skipped, the rules about files cannot be read"),
        ):
            rules.write_text(rule)
            changed, said = gen.tidy(Stage("build"), red)
            assert not changed and why in said, said
            assert "`make check`: fail" in gen.not_accepted()
            assert gen.run_format()[1] == []  # as the judge stage runs it
            assert (root / "wordtool.py").read_text() == UGLY
        # Of a task: the rules are those from before it, not what it wrote.
        rules.write_text('never: ["wordtool.py"]\n')
        (root / "wordtool.py").write_text(CLI_BUILT)
        wt = Worktree.create(root, "t")
        try:
            (wt.path / "wordtool.py").write_text(UGLY)
            (wt.path / ".llm-gate/protected.yaml").unlink()
            changed, said = gen.tidy(Stage("build"), red, wt)
            assert not changed and "it changed wordtool.py" in said
        finally:
            wt.remove()


@needs_bwrap
def test_a_file_name_that_git_quotes_is_formatted(tmp_path: Path) -> None:
    _, root, _ = finished(tmp_path)
    make = FORMATTED.replace("python3 style.py --fix", "printf 'x = 1\\n' > é.py")
    (root / "Makefile").write_text(make)
    (root / "é.py").write_text("x = 1   \n")
    with FakeModel([]) as fake:
        gen = generator(fake, tmp_path, spec_of("cli-tool"))
        assert gen.run_format() == (True, ["é.py"], "changed é.py")
    assert (root / "é.py").read_text() == "x = 1\n"


# -- the work of a task that failed --------------------------------------------------------


def test_the_work_of_a_failed_task_is_kept_and_can_be_applied(tmp_path: Path) -> None:
    broken = CLI_BUILT.replace("sys.exit(0)", "sys.exit(1)")
    r, root, _ = build(tmp_path, broken)
    assert by_stage(r)["build"] == "failed"
    (kept,) = state_file(root).parent.glob("build_t1-*.diff")
    assert any(n.endswith(f"which failed: {kept}") for n in r["notices"]), r["notices"]
    said = kept.read_text()
    assert said.startswith("The task t1 (") and "was not taken: " in said.splitlines()[0]
    assert (root / "wordtool.py").read_text() == CLI_JUDGE["wordtool.py"]
    assert git(root, "status", "--porcelain") == ""
    subprocess.run(["git", "apply", str(kept)], cwd=root, check=True)
    assert (root / "wordtool.py").read_text() == broken
    assert apply_diff(root, said, reverse=True) == ""


def test_the_next_try_of_a_task_gets_the_kept_work(tmp_path: Path) -> None:
    with FakeModel([]) as fake:
        gen = generator(fake, tmp_path, spec_of("cli-tool"))
        gen.root.mkdir(parents=True)
        git(gen.root, "init", "-q")
        stage, task = Stage("build"), Task("a/1", "one", "Build it.")
        assert gen.with_kept(task, stage) == task

        def fail(ladder: str, diff: str, *, tuned: bool = False) -> None:
            row = {"id": "a/1", "title": "one", "status": "failed", "error": "red\ntests"}
            res = {"ladder": ladder, "privacy": {"private_weights": tuned}}
            gen.keep_failed({**res, "tasks": [{**row, "diff": diff}]}, stage)

        fail("l1", "")
        assert gen.with_kept(task, stage) == task and gen.notices == []
        fail("l1", "+one\n")
        fail("l2", "+two\n" + "x" * 20_000)
        assert len(gen.notices) == 2
        told = gen.with_kept(task, stage).instruction
        assert (
            told.startswith("Build it.\n\nThis was tried before")
            and "was not taken: red tests" in told
        )
        assert "NOT applied" in told and "+two" in told and "+one" not in told
        assert "… (cut)" in told and len(told) < 13_000
        assert gen.with_kept(Task("a", "x", "y"), stage).instruction == "y"


def test_what_a_tuned_model_wrote_is_shown_to_no_builder(tmp_path: Path) -> None:
    """A local builder could copy it, and the copy would not say where it is from."""
    with FakeModel([]) as fake:
        gen = generator(fake, tmp_path, spec_of("cli-tool"))
        gen.root.mkdir(parents=True)
        git(gen.root, "init", "-q")
        stage, task = Stage("build"), Task("t1", "one", "Build it.")

        def fail(ladder: str, diff: str, tuned: bool) -> None:
            row = {"id": "t1", "title": "one", "status": "failed", "error": "red", "diff": diff}
            res = {"ladder": ladder, "privacy": {"private_weights": tuned}, "tasks": [row]}
            gen.keep_failed(res, stage)

        fail("l1", "+tuned\n", True)
        for privacy, local in (("private", True), ("private", False), ("shareable", False)):
            gen.privacy, gen.local_only = (privacy, ""), local
            assert gen.with_kept(task, stage) == task
        (kept,) = state_file(gen.root).parent.glob("build_t1-*_l1.diff")
        assert "no builder is shown it" in kept.read_text() and str(kept) in gen.notices[0]
        # The last one that may be shown is, whatever came after it.
        fail("l2", "+plain\n", False)
        fail("l3", "+tuned again\n", True)
        told = gen.with_kept(task, stage).instruction
        assert "+plain" in told and "tuned" not in told


def test_kept_work_of_two_tasks_has_two_names(tmp_path: Path) -> None:
    with FakeModel([]) as fake:
        gen = generator(fake, tmp_path, spec_of("cli-tool"))
        gen.root.mkdir(parents=True)
        git(gen.root, "init", "-q")
        stage = Stage("build")
        ids = ["a/1", "a 1", "add_item", "add-item"]
        rows = [{"id": i, "title": "t", "status": "failed", "error": "e"} for i in ids]
        res = {"ladder": "l1", "privacy": {"private_weights": False}}
        gen.keep_failed({**res, "tasks": [{**r, "diff": f"+<{r['id']}>\n"} for r in rows]}, stage)
        gen.keep_diff({**res, "diff": "+of other tasks\n"}, stage)
        assert len(set(gen.notices)) == 5
        for i in ids:
            told = gen.with_kept(Task(i, "t", "J"), stage).instruction
            assert f"+<{i}>" in told and told.count("+<") == 1
        for i in ("finished", "_finished"):
            assert gen.with_kept(Task(i, "t", "J"), stage).instruction == "J"


def test_the_sentence_about_commands_ends_what_agents_are_told() -> None:
    """A second constant of the same name once put a pattern where this sentence belongs."""
    from llm_gate.agent.generate import installed

    told = installed(["make check"])
    assert told.endswith("`| head` and `| tail` are.")
    assert "(?:" not in told

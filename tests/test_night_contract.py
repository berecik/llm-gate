# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a nightly caller reads from ``llm-gate code --ladder --tasks F --output json``.

Such a caller is another program: it starts the command with the options in :func:`argv`,
in a detached worktree, and reads the fields in the literals below. **If a test here fails,
a caller breaks**: tell the callers first, then change the literal. New fields are welcome
(:func:`pick` does not see them); a removed or renamed field, or a new status word, is not.
"""

from __future__ import annotations

import ast
import inspect
import io
import json
import subprocess
from collections.abc import Callable
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, tools
from test_cascade import BAD, CHECK, FIX, GOOD, _env, make_repo  # noqa: F401 — autouse fixture
from test_ladder import rules, task, write

from llm_gate.agent import cli, laddergen
from llm_gate.agent import ladder as ladder_module
from llm_gate.agent.cascade import CASCADE_EXIT
from llm_gate.agent.setup_run import SetupResult
from llm_gate.config import PACKAGE_DEFAULTS
from llm_gate.slots import Slots

#: Every word that ``tasks[].status`` may be. Adding one needs a note to the callers first.
TASK_STATUS = {"ok", "no_change", "failed", "dropped", "skipped", "owner_review"}
#: Every ``status`` of the whole run with its exit codes. The same holds here.
RUN_STATUS = {
    "ok": {0},
    "failed": {1},
    "error": {1, 2},  # 2 = bad options, configuration or tasks file; 1 = nobody expected it
    "unreviewed": {3},
    "no_change": {4},
    "busy": {5},
    "owner_review": {7},  # only with the list of that name in .llm-gate/protected.yaml
    "interrupted": {130},
}
SCHEMA = {"schema": 1, "version": 1, "kind": "ladder"}  # `schema` is the ladder's own version
NO_CLAUDE = {
    "subscription": {"calls": 0, "usd_notional": 0.0},
    "api": {"calls": 0, "usd": 0.0, "usd_unsettled": 0.0},
}
LIMITS = ("--max-task-files", "5", "--max-task-lines", "1")
CHECKS_PASS = [{"name": "adds", "status": "pass"}]  # the name is from .llm-gate/checks.yaml

BREAK = tools(("edit", {"path": "calc.py", "old_string": "a + b", "new_string": "a * b"}))
TOUCH = tools(("bash", {"command": "sh touch.sh"}))  # past the file tools, which know the rules
SCRIPT = rules(
    ("DO-good", write("a.txt", "a\n")),
    ("DO-bad", write("a.txt", "broken\n")),
    ("DO-break", BREAK),
    ("DO-protected", TOUCH),
    ("DO-mend", tools(FIX)),
    default="Nothing has to change.",  # DO-nothing
)


def argv(tasks: Path) -> list[str]:
    """The caller's command line, option by option."""
    deadline = (datetime.now() + timedelta(hours=2)).strftime("%H:%M")
    return [
        *("--ladder", "-p", "Tonight's proposals", "--tasks", str(tasks)),
        *("--branch", "night/one", "--deadline", deadline, "--purpose", "nightly"),
        *("--max-usd", "0", "--output", "json", "--slot", "gpu"),
        *("--allow", f"bash:{CHECK}", "--allow", "bash:sh touch.sh"),
    ]


def pick(got: Any, want: Any) -> Any:
    """``got`` cut down to the fields that ``want`` names; ``str`` stands for any text."""
    if isinstance(want, dict) and isinstance(got, dict):
        return {k: pick(got[k], v) if k in got else "<missing>" for k, v in want.items()}
    if isinstance(want, list) and isinstance(got, list) and len(got) == len(want):
        return [pick(g, w) for g, w in zip(got, want, strict=True)]
    return str if want is str and isinstance(got, str) and got else got


@pytest.fixture
def night(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any) -> Any:
    """``night(tasks, content)``: one run through the command line → exit code, JSON, the
    number of model calls. The project is private, so Claude is never asked."""
    worktree, site, tasks_file = (tmp_path / n for n in ("night", "site", "tasks.json"))
    site.mkdir()
    cascade = {
        "purposes": {"nightly": {"subscription_daily_calls": 0}},  # without a line: exit 2
        "privacy": {"projects": {str(worktree): "private"}},
        "models": {"deep": ""},
        "max_rounds": 1,
        "slot_wait_s": 0,  # the default is 600: so long a caller waits for "busy"
    }
    (site / "agent.yaml").write_text(json.dumps({"cascade": cascade}))
    monkeypatch.setenv("LLM_GATE_CONFIG_ROOT", f"{PACKAGE_DEFAULTS}:{site}")
    monkeypatch.setenv("LLM_GATE_SLOT_DIR", str(tmp_path / "slots"))
    monkeypatch.setattr(
        "llm_gate.agent.supervisor.run_child", lambda *_a, **_k: pytest.fail("Claude was called")
    )

    def run(
        tasks: Any,
        content: str = GOOD,
        *more: str,
        prepare: Callable[[Path], None] = lambda _repo: None,
    ) -> tuple[int, dict[str, Any], int]:
        repo = make_repo(tmp_path / "proj", content)
        prepare(repo)
        (repo / ".llm-gate" / "protected.yaml").write_text('never: ["frozen.txt"]\n')
        (repo / "frozen.txt").write_text("frozen\n")
        (repo / "touch.sh").write_text("echo x >> frozen.txt\n")
        for args in (
            ["add", "-A"],
            ["commit", "-qm", "rules"],
            ["worktree", "add", "-q", "--detach", str(worktree)],
        ):
            subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)
        tasks_file.write_text(tasks if isinstance(tasks, str) else json.dumps(tasks))
        monkeypatch.chdir(worktree)
        with FakeModel(SCRIPT) as fake:
            monkeypatch.setenv("LLM_GATE_URL", fake.url)
            code = cli.main([*argv(tasks_file), *more])
        return code, json.loads(capsys.readouterr().out), len(fake.bodies)

    return run


def test_one_night_with_three_tasks(night: Any) -> None:
    code, got, _ = night([task("good"), task("nothing"), task("break")])
    want = {
        **SCHEMA,
        "status": "failed",  # one task failed; what the others did is on the branch
        "exit_code": 1,
        "error": str,
        "tasks": [
            {"id": "good", "title": "title good", "status": "ok", "error": ""},
            {"id": "nothing", "title": "title nothing", "status": "no_change", "error": ""},
            {"id": "break", "title": "title break", "status": "failed", "error": str},
        ],
        "checks": CHECKS_PASS,  # on the result, without the failed task's change
        "cost_by_route": NO_CLAUDE,
        "branch": {"name": "night/one", "written": True, "tasks": ["good"]},
        "applied": False,
    }
    assert pick(got, want) == want
    assert code == 1


@pytest.mark.parametrize(
    ("tids", "status", "code", "each"),
    [
        (["good"], "ok", 0, ["ok"]),
        (["nothing"], "no_change", 4, ["no_change"]),
        # "changed nothing" beside a change wants a review, and nobody may be asked
        (["good", "nothing"], "unreviewed", 3, ["ok", "no_change"]),
        (["protected"], "failed", 1, ["failed"]),
    ],
)
def test_the_exit_code_says_the_status(
    night: Any, tids: list[str], status: str, code: int, each: list[str]
) -> None:
    exit_code, got, _ = night([task(t) for t in tids])
    want = {
        **SCHEMA,
        "status": status,
        "exit_code": code,
        "tasks": [{"id": t, "status": s} for t, s in zip(tids, each, strict=True)],
        "checks": CHECKS_PASS,
        "cost_by_route": NO_CLAUDE,
    }
    assert pick(got, want) == want
    assert exit_code == code
    if tids == ["protected"]:  # .llm-gate/protected.yaml holds, also against the shell
        assert 'never: "frozen.txt"' in got["tasks"][0]["error"]
        assert got["branch"]["written"] is False


def size(files: int, added: int, removed: int) -> dict[str, int]:
    return {"files": files, "added": added, "removed": removed}


@pytest.mark.parametrize(
    ("content", "status", "code", "row"),
    [
        (
            BAD,  # the project's check is red, and it is the task's own: the run goes on
            "ok",
            0,
            {"no_change_class": "", "check": {"before": "red"}, "stat": size(1, 1, 1)},
        ),
        (
            GOOD,
            "no_change",
            4,
            {
                "no_change_class": "already_green",
                "check": {"before": "green"},
                "stat": size(0, 0, 0),
            },
        ),
    ],
)
def test_a_task_with_a_check_of_its_own(
    night: Any, content: str, status: str, code: int, row: dict[str, Any]
) -> None:
    exit_code, got, calls = night([task("mend", check={"command": CHECK})], content)
    row = {**row, "check": {"command": CHECK, **row["check"], "after": "green"}}
    want = {**SCHEMA, "status": status, "tasks": [{"id": "mend", "status": status, **row}]}
    assert pick(got, want) == want
    assert exit_code == code and bool(calls) is (content == BAD)


def test_a_change_over_the_limit_of_size(night: Any) -> None:
    code, got, _ = night([task("mend")], GOOD.replace("a + b", "a + b  # a - b"), *LIMITS)
    row = {"status": "failed", "no_change_class": "too_big", "stat": size(1, 1, 1), "error": str}
    want = {**SCHEMA, "status": "failed", "tasks": [{"id": "mend", **row}]}
    assert pick(got, want) == want and code == 1


def test_a_project_that_is_red_before_any_work_gets_no_task(night: Any) -> None:
    code, got, calls = night([task("good")], "def add(a, b):\n    return a - b\n")
    want = {
        **SCHEMA,
        "status": "failed",
        "stop_reason": "baseline_failed",
        "exit_code": 1,
        "error": str,
        "tasks": [],
        "checks": [{"name": "adds", "status": "fail"}],
        "cost_by_route": NO_CLAUDE,
    }
    assert pick(got, want) == want
    assert (code, calls) == (1, 0)


def generator(monkeypatch: pytest.MonkeyPatch, *, yes: bool = True) -> Callable[[Path], None]:
    """The project has a code generator, which makes ``out/a.txt`` of ``a.txt``."""

    def ran(step: Any, root: Path, *_a: Any, **_kw: Any) -> SetupResult:
        source = root / "a.txt"
        if "--check" not in step.command and source.exists():
            if "broken" in source.read_text():
                return SetupResult(step.command, step.cwd, "failed", 1, output="SyntaxError")
            (root / "out/a.txt").write_text("generated\n" * 9)
        return SetupResult(step.command, step.cwd, "ok", 0)

    monkeypatch.setattr("llm_gate.agent.ladder_cli.run_step", ran)
    monkeypatch.setattr("llm_gate.agent.setup_run.sandbox_backend", lambda: "bwrap")
    entry = {"id": "codegen", "command": "sh gen.sh", "check": "sh gen.sh --check"}
    entry |= {"owns": ["out"], "inputs": ["a.txt"]}

    def prepare(repo: Path) -> None:
        (repo / "gen.sh").write_text("true\n")
        (repo / "out").mkdir()
        (repo / "out/a.txt").write_text("generated\n")
        file = repo / ".llm-gate/generators.yaml"
        file.write_text(json.dumps({"generators": [entry]}))
        if yes:
            said = ["approve", "codegen", "--cwd", str(repo)]
            answer = laddergen.main(said, out=io.StringIO(), reader=lambda _q: "yes", terminal=True)
            assert answer == 0

    return prepare


@pytest.mark.parametrize(
    ("tid", "status", "row"),
    [
        (
            "good",
            "ok",
            # `stat` is without what was generated
            {"generators": [{"id": "codegen", "status": "ok"}], "stat": size(1, 1, 0)},
        ),
        (
            "bad",
            "failed",
            {
                "generators": [{"id": "codegen", "status": "failed"}],
                "no_change_class": "generator_failed",
            },
        ),
    ],
)
def test_a_project_with_a_code_generator(
    night: Any, monkeypatch: pytest.MonkeyPatch, tid: str, status: str, row: dict[str, Any]
) -> None:
    code, got, _ = night([task(tid)], prepare=generator(monkeypatch))
    want = {**SCHEMA, "status": status, "tasks": [{"id": tid, "status": status, **row}]}
    assert pick(got, want) == want and code == (status == "failed")


def test_a_generator_without_a_yes_is_exit_2_without_tasks(
    night: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, got, calls = night([task("good")], prepare=generator(monkeypatch, yes=False))
    want = short("error", "usage", 2)
    assert pick(got, want) == want
    assert (code, calls) == (2, 0) and "codegen" in got["error"]
    assert not {"tasks", "checks", "cost_by_route"} & got.keys()


def short(status: str, stop_reason: str, code: int) -> dict[str, Any]:
    """The whole result of a run that did not begin."""
    end = {"status": status, "stop_reason": stop_reason, "exit_code": code, "error": str}
    return {**SCHEMA, **end}


def test_a_busy_slot_is_exit_5_without_tasks(night: Any) -> None:
    assert Slots().take("gpu", "trainer") is not None
    code, got, calls = night([task("good")])
    want = short("busy", "busy", 5)
    assert pick(got, want) == want
    assert (code, calls) == (5, 0)
    assert not {"tasks", "checks", "cost_by_route"} & got.keys()


@pytest.mark.parametrize("tasks", ["{nope", [], [{"title": "no instruction"}]])
def test_an_unreadable_tasks_file_is_exit_2_without_tasks(night: Any, tasks: Any) -> None:
    code, got, calls = night(tasks)
    want = short("error", "usage", 2)
    assert pick(got, want) == want
    assert (code, calls) == (2, 0) and "tasks.json" in got["error"]
    assert not {"tasks", "checks", "cost_by_route"} & got.keys()


def words(node: ast.AST | None) -> set[str]:
    """The texts that an expression may be, not those it looks at (``x if a == "b"``)."""
    if isinstance(node, ast.IfExp):
        return words(node.body) | words(node.orelse)
    return {node.value} if isinstance(node, ast.Constant) and isinstance(node.value, str) else set()


def test_no_new_status_word() -> None:
    """The words are written where they are set, so the source is read for them."""
    # `o.status = res["status"]` is one of DONE; OWNER is set by its name
    found = {*ladder_module.DONE, ladder_module.OWNER}
    for node in ast.walk(ast.parse(inspect.getsource(ladder_module))):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "_Outcome":
            found |= words(node.args[1]) if len(node.args) > 1 else set()
        if isinstance(node, ast.Assign):
            to, value = node.targets[0], node.value
            pairs = (
                zip(to.elts, value.elts, strict=False)
                if isinstance(to, ast.Tuple) and isinstance(value, ast.Tuple)
                else [(to, value)]
            )
            for t, v in pairs:
                if isinstance(t, ast.Attribute) and t.attr == "status":
                    found |= words(v)
    assert found == TASK_STATUS
    usage = {"error": {CASCADE_EXIT["usage"]}}  # "usage" is a reason; its status is "error"
    codes = {k: {v} | usage.get(k, set()) for k, v in CASCADE_EXIT.items() if k != "usage"}
    assert codes == RUN_STATUS

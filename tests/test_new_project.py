# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate new`` with the fake model server: the conversation, the gate that
checks the judge, the stages for two tiny synthetic specifications, protected
files, resuming, the privacy cut and the command line. No network."""

from __future__ import annotations

import io
import json
import re
import shutil
import subprocess
import tempfile
import time
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from agent_fake import FakeModel, Reply, text, tools
from test_cascade import FakeSup, _env, make_repo, settings_for  # noqa: F401 — autouse fixture
from test_ladder import ladder, rules, split, task

from llm_gate.agent import contained, generate, gitrun
from llm_gate.agent import privacy_registry as reg
from llm_gate.agent import setup_run as sr
from llm_gate.agent.cascade import CascadeConfig, LocalWorker
from llm_gate.agent.checks import Check, CheckResult
from llm_gate.agent.generate import (
    PROJECT_RULES,
    STAGES,
    GenerateResult,
    Generator,
    NewConfig,
    Stage,
    StageError,
    contract_problems,
    count_tests,
    docs_problems,
    judge_gate,
    judge_steps,
    leftovers,
    mend_job,
    only_layout,
    protected_paths,
    read_state,
    stages_done,
    write_state,
)
from llm_gate.agent.interview import Interview, InterviewError, find_object
from llm_gate.agent.ladder import LadderConfig
from llm_gate.agent.new_cli import main, not_reviewed, summary
from llm_gate.agent.permissions import Policy, RuleSet
from llm_gate.agent.settings import agent_config
from llm_gate.agent.spec import ProjectSpec, SetupStep, load_spec
from llm_gate.agent.supervisor import Verdict
from llm_gate.eval import sandbox

FIXTURES = Path(__file__).parent / "fixtures" / "new"
needs_bwrap = pytest.mark.skipif(not sandbox.available(), reason="bubblewrap not installed")


@pytest.fixture(autouse=True)
def _quick_git(monkeypatch: pytest.MonkeyPatch) -> None:
    """A whole run calls git more than a thousand times, and the process that guards each call
    (tests/test_agent_procgroup.py) took half of the time. The checks keep theirs."""

    def start(argv: list[str], **kw: Any) -> subprocess.Popen[Any]:
        return subprocess.Popen(argv, start_new_session=True, **kw)

    monkeypatch.setattr(gitrun, "start_group", start)


# -- what the fake agents write: a command-line tool --------------------------------------------

MAKEFILE = """\
.PHONY: check smoke acceptance
check: smoke
\tpython3 -m unittest discover -s tests
smoke:
\tpython3 -m unittest discover -s smoke
acceptance:
\tpython3 -m unittest discover -s acceptance
"""
SMOKE = """\
import subprocess, sys, unittest
class Smoke(unittest.TestCase):
    def test_starts(self):
        subprocess.run([sys.executable, "wordtool.py", "--help"], check=True)
"""
UNIT = """\
import unittest
class Unit(unittest.TestCase):
    def test_nothing_yet(self):
        self.assertTrue(True)
"""
CLI_ACCEPTANCE = """\
import pathlib, subprocess, sys, tempfile, unittest
def run(*a):
    return subprocess.run([sys.executable, "wordtool.py", *a], capture_output=True, text=True)
class Acceptance(unittest.TestCase):
    def test_f1_counts(self):
        with tempfile.TemporaryDirectory() as d:
            p = pathlib.Path(d, "a.txt")
            p.write_text("one two three")
            r = run(str(p))
        self.assertEqual((r.returncode, r.stdout.strip()), (0, "3"))
    def test_f2_missing_file(self):
        r = run("missing.txt")
        self.assertEqual(r.returncode, 2)
        self.assertIn("no such file", r.stderr)
"""
CLI_STUB = "print('usage: wordtool FILE')\n"
CLI_BUILT = """\
import sys
if sys.argv[1:] == ["--help"]:
    print("usage: wordtool FILE")
    sys.exit(0)
try:
    print(len(open(sys.argv[1]).read().split()))
except FileNotFoundError:
    sys.exit(print("no such file", file=sys.stderr) or 2)
"""
README = "# x\n\nRun `make check`, `make smoke` and `make acceptance`.\n"

# -- … and a to-do API --------------------------------------------------------------------------

API_STUB = """\
import http.server, json, os
TODOS = []
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, code, body):
        data = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)
    def do_GET(self):
        ROUTES
        self.send(200 if self.path == "/health" else 404, {})
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        CREATE
        self.send(404, {})
http.server.HTTPServer(("127.0.0.1", int(os.environ["PORT"])), H).serve_forever()
"""
API_BUILT = API_STUB.replace(
    "ROUTES", 'if self.path == "/todos": return self.send(200, TODOS)'
).replace(
    "CREATE",
    'if not body.get("title"): return self.send(422, {})\n'
    '        TODOS.append({"id": len(TODOS) + 1, **body}); return self.send(201, TODOS[-1])',
)
API_STUB = API_STUB.replace("ROUTES", "pass").replace("CREATE", "pass")
API_CLIENT = """\
import json, os, socket, subprocess, sys, time, unittest, urllib.error, urllib.request
class Api(unittest.TestCase):
    def setUp(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        self.url = f"http://127.0.0.1:{port}"
        self.p = subprocess.Popen(
            [sys.executable, "api/server.py"], env={**os.environ, "PORT": str(port)})
        for _ in range(200):
            try:
                urllib.request.urlopen(self.url + "/health")
                return
            except OSError:
                time.sleep(0.05)
    def tearDown(self):
        self.p.kill()
        self.p.wait()
    def ask(self, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        try:
            with urllib.request.urlopen(self.url + path, data) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, None
"""
API_SMOKE = (
    API_CLIENT
    + "    def test_health(self):\n        self.assertEqual(self.ask('/health')[0], 200)\n"
)
API_ACCEPTANCE = (
    API_CLIENT
    + """\
    def test_f1_add(self):
        self.assertEqual(self.ask("/todos", {"title": "milk"})[0], 201)
        self.assertEqual(self.ask("/todos", {})[0], 422)
    def test_f2_list(self):
        self.ask("/todos", {"title": "milk"})
        self.assertEqual(self.ask("/todos")[1][0]["title"], "milk")
"""
)


def files(**content: str) -> Reply:
    return tools(*(("write", {"path": p, "content": c}) for p, c in content.items()))


JUDGE = "Prepare how the project will be judged"
BUILD = "Build the features of this new project"
REPAIR = "but `make acceptance` still fails"
DOCS = "Write the documentation of this new project"
SPLIT = "You split a job into tasks"

CLI_JUDGE = {
    "Makefile": MAKEFILE,
    "wordtool.py": CLI_STUB,
    "smoke/test_smoke.py": SMOKE,
    "tests/test_unit.py": UNIT,
    "acceptance/test_acceptance.py": CLI_ACCEPTANCE,
}
API_JUDGE = {
    "Makefile": MAKEFILE,
    "api/server.py": API_STUB,
    "smoke/test_smoke.py": API_SMOKE,
    "tests/test_unit.py": UNIT,
    "acceptance/test_acceptance.py": API_ACCEPTANCE,
    "contracts/todo.yaml": "openapi: 3.1.0\npaths: {/todos: {}}\n",
}

Rule = tuple[str, Any]


def script(judge: Any, build: Any, *more: Rule) -> Any:
    docs = files(**{"README.md": README, "AGENTS.md": README})
    return rules((SPLIT, text("no")), *more, (JUDGE, judge), (BUILD, build), (DOCS, docs))


def judge_calls() -> list[tuple[str, Any]]:
    return [("write", {"path": p, "content": c}) for p, c in CLI_JUDGE.items()]


CLI = script(files(**CLI_JUDGE), files(**{"wordtool.py": CLI_BUILT}))


def spec_of(name: str) -> ProjectSpec:
    return load_spec((FIXTURES / f"{name}.yaml").read_text())


def fake_setup(step: SetupStep, root: Path, cfg: sr.SetupConfig, deadline: float) -> sr.SetupResult:
    """Stands in for the package manager: a lock file and an environment."""
    cwd = root / step.cwd
    (cwd / ".venv").mkdir(parents=True, exist_ok=True)
    (cwd / ".venv" / "pyvenv.cfg").write_text("x")
    (cwd / "uv.lock").write_text(step.command)
    return sr.SetupResult(step.command, step.cwd, "ok", 0)


def objects(root: Path) -> bytes:
    """All that the repository's object store holds, also what nothing names."""
    argv = ["git", "cat-file", "--batch-all-objects", "--batch"]
    return subprocess.run(argv, cwd=root, capture_output=True, check=True).stdout


def generator(fake: FakeModel, tmp_path: Path, spec: ProjectSpec, **kw: Any) -> Generator:
    s = settings_for(fake.url)
    return Generator(
        tmp_path / "work" / "p",
        spec,
        kw.pop("cfg", NewConfig(setup=sr.SetupConfig(sandbox=False))),
        LadderConfig(),
        CascadeConfig(
            escalate_after=1,
            max_rounds=2,
            deep_model="",
            review_sample_rate=0.0,
            privacy_manifest=str(tmp_path / "none.jsonl"),
        ),
        s,
        **{
            "worker": LocalWorker(
                settings_factory=lambda: settings_for(fake.url), session_dir=tmp_path / "sessions"
            ),
            "approved": [sr.step_key(x) for x in spec.setup],
            "supervisors": {"2": [FakeSup([])], "3": [FakeSup([])]},
            "setup_runner": fake_setup,
            **kw,
        },
    )


def test_a_mistyped_rule_of_the_person_is_said(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "mine.yaml").write_text("denies: {bash: [make]}\n")
    monkeypatch.setenv("LLM_GATE_PERMISSIONS", str(tmp_path / "mine.yaml"))
    with FakeModel([]) as fake:
        g = generator(fake, tmp_path, spec_of("cli-tool"))
        g.root.mkdir(parents=True)
        for _ in range(2):
            g.rules()
    assert ["'denies'" in n for n in g.notices] == [True]


def go(
    fake: FakeModel, tmp_path: Path, spec: ProjectSpec, until: str = "", **kw: Any
) -> dict[str, Any]:
    """A run; with ``until`` it ends where that stage begins."""
    gen = generator(fake, tmp_path, spec, **kw)
    result: GenerateResult = (stop_at(gen, until) if until else gen).run()
    return result.data


_BUILT: dict[Any, tuple[Path, Any]] = {}


def built_once(tmp_path: Path, key: Any, build: Callable[[Path], Any]) -> tuple[Path, Any]:
    """``build`` makes a project below the folder that it is given, once for all tests with this
    ``key``. Each of them gets a copy of its own as ``tmp_path/work/p``, and what ``build`` said."""
    if key not in _BUILT:
        first = Path(tempfile.mkdtemp(prefix="built-", dir=tmp_path.parent))
        _BUILT[key] = first, build(first)
    first, said = _BUILT[key]
    shutil.copytree(first / "work", tmp_path / "work", symlinks=True)
    root = tmp_path / "work" / "p"
    contained.remember(root, by="llm-gate new")  # that list goes by the path
    return root, said


def stop_at(gen: Generator, stage: str) -> Generator:
    """The run ends where ``stage`` begins: for what is decided before it."""

    def stop(_stage: Stage) -> None:
        raise StageError("the test ends here")

    setattr(gen, f"stage_{stage}", stop)
    return gen


def by_rules(fake: FakeModel, tmp_path: Path) -> LocalWorker:
    """Without the sandbox that a new project has by default: for what is about refusals."""
    return LocalWorker(
        settings_factory=lambda: settings_for(fake.url),
        session_dir=tmp_path / "sessions",
        commands="rules",
    )


def git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=True
    ).stdout


def by_stage(r: dict[str, Any]) -> dict[str, str]:
    return {s["name"]: s["status"] for s in r["stages"]}


# -- from a specification to a project ----------------------------------------------------------


def test_cli_tool_from_start_to_end(tmp_path: Path) -> None:
    with FakeModel(CLI) as fake:
        r = go(fake, tmp_path, spec_of("cli-tool"))
        assert all(b["include_private"] for b in fake.rag_bodies)
    root = tmp_path / "work" / "p"
    assert r["error"] == "" and r["status"] in ("ok", "unreviewed"), r
    assert list(by_stage(r)) == list(STAGES) == stages_done(root)
    assert (r["privacy"]["class"], r["supervisor_calls"]) == ("private", 0)
    assert not r["privacy"]["cloud_allowed"]
    assert git(root, "status", "--porcelain") == "" and git(root, "remote") == ""
    assert len(git(root, "log", "--format=%h").split()) == len(STAGES)
    assert "make acceptance" in (root / ".llm-gate" / "checks.yaml").read_text()
    assert (root / "wordtool.py").read_text() == CLI_BUILT


def test_todo_api_from_start_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    api = files(**API_JUDGE), files(**{"api/server.py": API_BUILT})
    r, root, calls = locked_run(tmp_path, monkeypatch, *api)
    assert r["error"] == "" and stages_done(root) == list(STAGES), r
    assert len(r["stages"][1]["runs"]) == 3
    tracked = git(root, "ls-files").splitlines()
    assert "api/uv.lock" in tracked and not any(".venv" in t for t in tracked)
    assert read_state(root)["ran"][0] == "api: uv init --bare --name todo-api"
    assert calls == []  # an untouched manifest is not locked again


def test_the_result_tells_every_stage_and_every_refusal(tmp_path: Path) -> None:
    turns = {
        JUDGE: tools(
            *(("bash", {"command": c}) for c in ("pip install a", "awk 1 x", "sudo ls")),
            *judge_calls(),
        ),
        BUILD: tools(
            ("bash", {"command": "npm install b"}),
            ("write", {"path": "Makefile", "content": "x"}),
            ("write", {"path": "wordtool.py", "content": CLI_BUILT}),
        ),
    }
    with FakeModel(script(turns[JUDGE], turns[BUILD])) as fake:
        r = go(fake, tmp_path, spec_of("cli-tool"), worker=by_rules(fake, tmp_path))
        said = [
            str(m["content"]) for b in fake.bodies for m in b["messages"] if m["role"] == "tool"
        ]
        jobs = [str(b["messages"][-1]["content"]) for b in fake.bodies]
    assert r["schema"] == 1 and r["error"] == "", r
    keys = {"tool", "target", "reason", "stage", "task"}
    assert all(set(c) == keys and c["reason"] for c in r["refused"]), r["refused"]
    by = {(c["stage"], c["tool"], c["target"], c["task"]) for c in r["refused"]}
    (task_row,) = r["stages"][3]["tasks"]
    assert ("judge", "bash", "pip install a", "the root Makefile") in by, by
    assert ("build", "bash", "npm install b", task_row["id"]) in by, by
    assert [c for c in by if c[:2] == ("build", "write") and c[2].endswith("Makefile")], by
    assert set(r["refused_installs"]) == {"pip install a", "npm install b"}
    assert (task_row["status"], task_row["error"], task_row["highest_level"]) == ("ok", "", "1")
    assert task_row["rounds"] == 1 and task_row["ladder"] == r["stages"][3]["runs"][0]["id"]
    for s in r["stages"]:
        worked = s["name"] in ("judge", "build", "docs")
        assert (s["rounds"] > 0) == (s["tokens"]["total"] > 0) == worked, s
        assert s["highest_level"] == ("1" if worked else ""), s
        assert s["tokens"]["total"] == s["tokens"]["prompt"] + s["tokens"]["completion"]
        assert s["seconds"] >= 0 and (s["name"] == "build" or s["tasks"] == [])
    # The project's own rules are written down, and a refusal names them.
    rules_file = tmp_path / "work" / "p" / ".llm-gate" / "permissions.yaml"
    assert RuleSet.from_file(rules_file).patterns("allow", "bash") == list(PROJECT_RULES)
    asked = next(s for s in said if "headless mode cannot ask" in s)
    assert "`make check`" in asked and "`make format`" in asked
    denied = next(s for s in said if "runs as another user" in s)
    assert "Commands you may run" not in denied
    assert all("Commands you may run" not in c["reason"] for c in r["refused"])
    job = next(j for j in jobs if "This is part 1 of" in j)
    assert "`python -m black --diff`" in job and "a .PHONY target `format`" in job


def test_a_cloud_class_needs_the_persons_word(tmp_path: Path) -> None:
    """Without it the project is private: never a question to Claude, and "unreviewed" at the
    end, also of a build with a word that calls for a review."""
    spec = replace(spec_of("cli-tool"), privacy="shareable")
    sups = {"2": [FakeSup([])], "3": [FakeSup([])]}
    with FakeModel(RISKY) as fake:
        r = go(fake, tmp_path, spec, supervisors=sups)
    assert (r["status"], r["exit_code"]) == ("unreviewed", 3), r
    assert r["privacy"]["class"] == "private" and r["supervisor_calls"] == 0
    assert not sups["2"][0].calls and not sups["3"][0].calls
    assert "privacy: private" in (tmp_path / "work/p/.llm-gate/project.yaml").read_text()


def test_shareable_shares_one_budget_and_no_private_passages(tmp_path: Path) -> None:
    top = FakeSup([split(task("a")), Verdict("approve")])
    look = tools(("search_knowledge", {"query": "x"}))
    steps = CLI

    def pick(body: dict[str, Any], idx: int) -> Reply:
        return look if idx == 0 else files(**CLI_JUDGE) if idx == 1 else steps(body, idx)

    with FakeModel(pick) as fake:
        r = go(
            fake,
            tmp_path,
            replace(spec_of("cli-tool"), privacy="shareable"),
            confirmed=True,
            supervisors={"2": [FakeSup([])], "3": [top]},
            cfg=NewConfig(max_supervisor_calls=2, setup=sr.SetupConfig(sandbox=False)),
        )
        assert fake.rag_bodies and not any(b["include_private"] for b in fake.rag_bodies)
    assert r["error"] == "" and r["privacy"]["class"] == "shareable", r
    assert len(top.calls) == r["supervisor_calls"] <= 2


# -- setup --------------------------------------------------------------------------------------


def test_setup_runs_only_what_was_approved(tmp_path: Path) -> None:
    spec = spec_of("todo-api")
    with FakeModel([]) as fake:
        r = go(fake, tmp_path, spec, approved=[sr.step_key(spec.setup[0])])
        assert not fake.bodies
    assert by_stage(r) == {"init": "ok", "setup": "failed"} and r["exit_code"] == 1
    assert "nobody approved" in r["error"]
    (row,) = r["refused"]
    assert (row["tool"], row["target"], row["stage"]) == ("setup", spec.setup[1].command, "setup")
    assert "nobody approved" in row["reason"]


def test_resume_goes_on_with_the_failed_command(tmp_path: Path) -> None:
    spec, ran = spec_of("todo-api"), []

    def runner(step: SetupStep, root: Path, cfg: Any, deadline: float) -> sr.SetupResult:
        ran.append(step.command)
        if len(ran) == 2:
            return sr.SetupResult(step.command, step.cwd, "failed", 1, output="no network")
        return fake_setup(step, root, cfg, deadline)

    with FakeModel([]) as fake:
        first = go(fake, tmp_path, spec, setup_runner=runner)
        assert "no network" in first["error"]
        again = go(fake, tmp_path, spec, "judge", setup_runner=runner, approved=[])
    commands = [s.command for s in spec.setup]
    assert ran == [commands[0], commands[1], commands[1], commands[2]]
    assert by_stage(again) == {"init": "done", "setup": "ok", "judge": "failed"}, again


def test_a_project_installed_into_itself_is_refused(tmp_path: Path) -> None:
    def runner(step: SetupStep, root: Path, cfg: Any, deadline: float) -> sr.SetupResult:
        res = fake_setup(step, root, cfg, deadline)
        site = root / step.cwd / ".venv/lib/python3.12/site-packages"
        site.mkdir(parents=True, exist_ok=True)
        (site / "api.pth").write_text(str(root / "api"))
        return res

    with FakeModel([]) as fake:
        r = go(fake, tmp_path, spec_of("todo-api"), setup_runner=runner)
    assert "--no-install-project" in r["error"]


# -- the judge ----------------------------------------------------------------------------------


def test_the_judge_is_sent_back_until_the_gate_takes_it(tmp_path: Path) -> None:
    green = CLI_ACCEPTANCE.replace("test_f2_missing_file", "test_other")
    bad = {**CLI_JUDGE, "acceptance/test_acceptance.py": green}
    # The first round is one task for each part, the second mends the whole.
    parts = [files(**{p: c for p, c in bad.items() if "acceptance" not in p}), text("Done.")]
    tries = [*parts, files(**bad), files(**CLI_JUDGE)]
    with FakeModel(script(lambda: tries.pop(0), files(**{"wordtool.py": CLI_BUILT}))) as fake:
        r = go(fake, tmp_path, spec_of("cli-tool"), "build")
        asked = [b["messages"][-1]["content"] for b in fake.bodies]
    assert by_stage(r)["judge"] != "failed" and not tries, r
    jobs = [str(a) for a in asked if JUDGE in str(a)]
    assert ["This is part" in j for j in jobs] == [True, True, True, False]
    assert "no acceptance test names the feature f2" in jobs[-1]


def test_the_judge_is_split_in_order() -> None:
    api, cli_tool = judge_steps(spec_of("todo-api")), judge_steps(spec_of("cli-tool"))
    heads = ["A root Makefile", "Smoke tests", "The contracts", "Acceptance tests"]
    for steps, want in ((api, heads), (cli_tool, [h for h in heads if "contracts" not in h])):
        assert len(steps) == len(want)
        for n, (step, head) in enumerate(zip(steps, want, strict=True), 1):
            assert f"This is part {n} of {len(want)}. Write only this:\n{head}" in step
            assert JUDGE in step and "Do NOT build the features" in step
        for words in ("case-insensitive", "closes that server"):
            assert [words in s for s in steps] == [False] * (len(want) - 1) + [True]


def test_a_judge_part_that_touches_the_rules_is_done_again(tmp_path: Path) -> None:
    root = tmp_path / "work" / "p"
    with FakeModel(CLI) as fake:
        gen = generator(fake, tmp_path, spec_of("cli-tool"))
        real, jobs = gen.cascade, []

        def cascade(job: str, stage: Any, *, judged: bool, **kw: Any) -> dict[str, Any]:
            res = real(job, stage, judged=judged, **kw)
            if not judged:
                jobs.append(job)
                if len(jobs) == 2:
                    res["files_changed"] = [{"path": ".llm-gate/checks.yaml", "change": "added"}]
            return res

        gen.cascade = cascade  # type: ignore[method-assign]
        r = stop_at(gen, "build").run().data
    assert stages_done(root)[-1] == "judge", r
    assert ["part 1 of", "part 2 of", "part 2 of", "part 3 of"] == [
        j[j.index("part ") :][:9] for j in jobs
    ]
    assert "none of it was taken" in jobs[2]


# A worker that runs out of steps: it writes, and never says that it is done.
def unfinished(
    tmp_path: Path,
    write: Callable[[str], dict[str, str]],
    privacy: str = "private",
    until: str = "build",
    **kw: Any,
) -> tuple[dict[str, Any], list[str]]:
    """``--local-only`` with two steps a round. ``write`` gets the judge's job and
    says what its worker writes; ``{}`` = it says it is done. Returns the jobs too."""
    jobs: list[str] = []

    def answer(body: dict[str, Any], idx: int) -> Reply:
        users = [m["content"] for m in body["messages"] if m["role"] == "user"]
        job = next((u for u in users if JUDGE in u), "")
        if not job:
            return CLI(body, idx)
        if job not in jobs:
            jobs.append(job)
        content = write(job)
        return files(**content) if content else text("Done.")

    with FakeModel(answer) as fake:
        spec = replace(spec_of("cli-tool"), privacy=privacy)
        kw = {"local_only": True, "confirmed": True, **kw}
        gen = generator(fake, tmp_path, spec, **kw)
        gen.cascade_cfg = replace(gen.cascade_cfg, worker_max_steps=2)
        return (stop_at(gen, until) if until else gen).run().data, jobs


def part_of(job: str) -> dict[str, str]:
    """What the job's worker has to write."""
    if "Acceptance tests in the folder" in job:
        return {p: c for p, c in CLI_JUDGE.items() if "acceptance/" in p}
    if "\nSmoke tests: for every" in job:
        return {p: c for p, c in CLI_JUDGE.items() if "smoke/" in p}
    return {p: c for p, c in CLI_JUDGE.items() if "/test_" not in p or "tests/" in p}


def test_the_gate_judges_work_its_worker_did_not_finish(tmp_path: Path) -> None:
    r, jobs = unfinished(tmp_path, part_of, until="")
    judge = r["stages"][2]
    assert r["error"] == "" and stages_done(tmp_path / "work" / "p") == list(STAGES), r
    assert (judge["status"], r["status"]) == ("unreviewed", "unreviewed") and judge["detail"]
    assert len(jobs) == 3 and {x["status"] for x in judge["runs"]} == {"failed"}
    notes = [n for n in r["notices"] if "not finished by its worker (steps ran out" in n]
    assert [n.split(":")[0] for n in notes] == [
        "the root Makefile",
        "the smoke tests",
        "the acceptance tests",
    ]


def test_unfinished_work_that_is_wrong_is_mended(tmp_path: Path) -> None:
    path, right = "acceptance/test_acceptance.py", True

    def write(job: str) -> dict[str, str]:
        if "Fix only these problems" not in job and path not in part_of(job):
            return part_of(job)
        if "Fix only these problems" in job and right:
            return {path: CLI_ACCEPTANCE}
        return {path: CLI_ACCEPTANCE.replace("f2", "x") + f"# {time.monotonic()}\n"}

    r, jobs = unfinished(tmp_path, write)
    assert by_stage(r)["judge"] != "failed" and len(jobs) == 4, r
    assert "- no acceptance test names the feature f2" in jobs[-1]
    assert any(n.startswith("the whole judge: not finished") for n in r["notices"])
    # Never right: the gate has the last word, within the same rounds.
    right = False
    r, _ = unfinished(tmp_path / "b", write)
    assert by_stage(r)["judge"] == "failed" and "names the feature f2" in r["error"]
    assert len(r["stages"][2]["runs"]) == 3 + NewConfig().judge_rounds - 1


def test_unfinished_work_that_is_not_taken(tmp_path: Path) -> None:
    ran_out = "the worker did not finish in 1 round(s): steps ran out"
    # Nothing was written.
    r, jobs = unfinished(tmp_path / "b", lambda job: {".llm-gate/x": "refused"})
    assert by_stage(r)["judge"] == "failed" and ran_out in r["error"] and len(jobs) == 1
    assert not any("not finished by its worker" in n for n in r["notices"])


def test_unfinished_work_of_a_project_kept_local_by_its_class_is_taken(tmp_path: Path) -> None:
    # A project that Claude may not see for its class ends with a privacy cut: the
    # gate judges here, nothing leaves.
    r, _ = unfinished(tmp_path, part_of, local_only=False)
    assert r["stages"][2]["runs"][0]["chain_end"]["cut"]["kind"] == "privacy"
    assert by_stage(r)["judge"] != "failed"
    assert any("not finished by its worker" in n for n in r["notices"])


def test_a_change_the_supervisor_rejected_is_not_taken(tmp_path: Path) -> None:
    sup = FakeSup([Verdict("changes", changes=["start again"])] * 9)
    r, _ = unfinished(
        tmp_path,
        lambda job: CLI_JUDGE,
        "shareable",
        local_only=False,
        supervisors={"2": [sup], "3": [sup]},
    )
    (run,) = r["stages"][2]["runs"]
    assert sup.calls and run["chain_end"]["reason"] == "round limit"
    assert by_stage(r)["judge"] == "failed" and "could not be written" in r["error"]
    assert not any("not finished by its worker" in n for n in r["notices"])
    assert not (tmp_path / "work" / "p" / "Makefile").exists()


def test_a_contract_is_parsed_before_the_next_part(tmp_path: Path) -> None:
    good, path = API_JUDGE["contracts/todo.yaml"], "contracts/todo.yaml"
    early = {p: c for p, c in API_JUDGE.items() if "acceptance/" not in p and p != path}
    tries = [
        files(**early),
        text("Done."),
        files(**{path: "openapi: 3.1.0\npaths: {/todos: [}\n"}),
        files(**{path: good}),
        files(**{"acceptance/test_acceptance.py": API_ACCEPTANCE}),
    ]
    with FakeModel(script(lambda: tries.pop(0), files(**{"api/server.py": API_BUILT}))) as fake:
        r = go(fake, tmp_path, spec_of("todo-api"), "build")
        asked = [str(b["messages"][-1]["content"]) for b in fake.bodies]
    assert by_stage(r)["judge"] != "failed" and not tries, r
    repair, after = [j for j in asked if JUDGE in j][-2:]
    assert "contracts/todo.yaml cannot be read: while parsing" in repair and "line 2" in repair
    assert "Fix only these problems" in repair and "This is part 4 of 4" in after


def test_contracts_are_read_by_their_extension(tmp_path: Path) -> None:
    spec = spec_of("todo-api")
    for name, content, fault in (
        ("a.yaml", "a: {b: 1}", ""),
        ("a.yml", "a: [", "cannot be read"),
        ("a.yaml", "when: 2026-13-45", "cannot be read"),
        ("a.json", '{"a":\t1}', ""),
        ("a.json", "a: 1", "cannot be read"),
        ("a.proto", "message {", ""),
        ("a.yaml", " \n", "missing or empty"),
    ):
        (tmp_path / name).write_text(content)
        one = replace(spec, contracts=[replace(spec.contracts[0], path=name)])
        found = contract_problems(tmp_path, one)
        assert (len(found) == 1 and fault in found[0]) if fault else found == [], (name, found)


def test_mending_names_the_problem_and_not_every_part() -> None:
    spec = spec_of("todo-api")
    job = mend_job(spec, ["the contract contracts/todo.yaml cannot be read"])
    assert JUDGE in job and "- the contract contracts/todo.yaml cannot be read" in job
    assert "Fix only these problems and change nothing else" in job
    assert "- The contracts between the services: contracts/todo.yaml." in job
    for words in ("Write only this", "add a .PHONY target `format`", "add one more test"):
        assert any(words in part for part in judge_steps(spec)) and words not in job
    smoke = judge_steps(spec)[1]
    assert "When a service has no program yet, writing one is part of this job" in smoke
    assert "waits at most 30 seconds" in smoke


def test_a_judge_that_proves_nothing_stops_the_run(tmp_path: Path) -> None:
    empty = {
        **CLI_JUDGE,
        "Makefile": ".PHONY: check smoke acceptance\ncheck:\n\t@true\nsmoke:\n\t@true\nacceptance:\n\t@false\n",
    }
    cfg = NewConfig(judge_rounds=1, setup=sr.SetupConfig(sandbox=False))
    with FakeModel(CLI) as fake:
        fake.script = script(files(**empty), text("no"))
        r = go(fake, tmp_path, spec_of("cli-tool"), cfg=cfg)
        assert by_stage(r)["judge"] == "failed" and "build" not in by_stage(r)
        assert "0 passed" in r["error"] and "0 failed" in r["error"]
        # The person mends it by hand; --resume takes it without a model.
        (tmp_path / "work/p/Makefile").write_text(MAKEFILE)
        fake.bodies.clear()
        again = go(fake, tmp_path, spec_of("cli-tool"), "build", cfg=cfg)
        assert not fake.bodies
    assert by_stage(again)["judge"] != "failed" and "already" in again["stages"][2]["detail"]


# -- the project's own rules --------------------------------------------------------------------


def _policy(root: Path, **user: Any) -> Policy:
    return Policy(
        root,
        base=RuleSet.of(agent_config()["permissions"]),
        user=RuleSet.of(user),
        project=RuleSet.of({"allow": {"bash": list(PROJECT_RULES)}}),
    )


@pytest.mark.parametrize(
    ("command", "verdict"),
    [
        *((c, "allow") for c in PROJECT_RULES),
        ("make format-check 2>&1 | head -40", "allow"),
        (
            "python3 --version && python3 -m ruff --version; python3 -m black --diff . | tail",
            "allow",
        ),
        ("make format SHELL=/tmp/x", "ask"),  # another shell is no part of the rule
        ("make format; sudo ls", "deny"),
        ("make format && git push", "deny"),
        ("make format && pip install black", "deny"),
        ("make format -C /tmp", "ask"),
        ("make format -f ../x.mk", "ask"),
        ("make format > ../x", "deny"),
        ("make deploy", "ask"),
        ("make format-all", "ask"),
        ("python3 -m black --check /etc", "ask"),
        ("python3 -m black --diff ../other", "ask"),
        ("python3 -m ruff format --check ../other", "ask"),
        ("python3 -m black .", "ask"),
        ("python3 -m black --version && python3 -m black .", "ask"),
        ("python3 -m ruff format .", "ask"),
        ("python3 -c 'print(1)'", "ask"),
    ],
)
def test_the_rules_of_a_new_project(tmp_path: Path, command: str, verdict: str) -> None:
    assert _policy(tmp_path).check_bash(command).verdict == verdict


def test_the_owners_rules_win_over_the_projects(tmp_path: Path) -> None:
    assert (
        _policy(tmp_path, ask={"bash": ["make format"]}).check_bash("make format").verdict == "ask"
    )
    assert _policy(tmp_path, deny={"bash": ["make"]}).check_bash("make format").verdict == "deny"


# -- the formatter the generator runs itself -----------------------------------------------------

# Complains about white space at the end of a line; `format` takes it away.
STYLE = """\
import pathlib, sys
bad = 0
for p in [pathlib.Path("wordtool.py"), *pathlib.Path("tests").glob("*.py")]:
    text = p.read_text()
    good = "".join(line.rstrip() + "\\n" for line in text.splitlines())
    if text != good:
        bad = 1
        print("would reformat", p)
        if "--fix" in sys.argv:
            p.write_text(good)
sys.exit(0 if "--fix" in sys.argv else bad)
"""
FORMATTED = (
    MAKEFILE.replace("check: smoke\n", "check: smoke\n\tpython3 style.py\n")
    + ".PHONY: format\nformat:\n\tpython3 style.py --fix\n"
)
UGLY = {
    **CLI_JUDGE,
    "Makefile": FORMATTED,
    "style.py": STYLE,
    "wordtool.py": CLI_STUB.rstrip("\n") + "   \n",
}


def judged(tmp_path: Path, content: dict[str, str]) -> tuple[dict[str, Any], dict[str, Any], Path]:
    """A run as far as its judge stage, with one try to write the judge; and that stage."""
    cfg = NewConfig(judge_rounds=1, setup=sr.SetupConfig(sandbox=False))
    with FakeModel(script(files(**content), text("never"))) as fake:
        r = go(fake, tmp_path, spec_of("cli-tool"), "build", cfg=cfg)
    return r, r["stages"][2], tmp_path / "work" / "p"


@needs_bwrap
def test_a_formatters_complaint_needs_no_model(tmp_path: Path) -> None:
    r, stage, root = judged(tmp_path, UGLY)
    assert stages_done(root)[-1] == "judge", r
    assert stage["format"] == {
        "ran": True,
        "changed": ["wordtool.py"],
        "detail": "changed wordtool.py",
    }
    assert "`make format` after a red `make check`: changed wordtool.py" in r["notices"]
    assert git(root, "show", f"{stage['commit']}:wordtool.py") == CLI_STUB
    assert len(git(root, "worktree", "list").splitlines()) == 1


@needs_bwrap
def test_format_never_turns_a_failing_test_green(tmp_path: Path) -> None:
    red = UNIT.replace(
        "def test_nothing_yet(self):", "def test_nothing_yet(self):\n        self.fail()"
    )
    assert red != UNIT
    # The formatter does its work, and the test behind it is still red.
    r, stage, root = judged(tmp_path / "a", {**UGLY, "tests/test_unit.py": red})
    assert "`make check` must be green" in r["error"] and stage["format"]["changed"]
    # A target that mends the test, the rules or adds a file: nothing is taken.
    with FakeModel([]) as fake:
        gen = generator(fake, tmp_path / "a", spec_of("cli-tool"))
    for name, content in {**CLI_JUDGE, "style.py": STYLE, "tests/test_unit.py": red}.items():
        (root / name).write_text(content)
    for cheat in (
        "sed -i /self.fail/d tests/test_unit.py",
        "rm tests/test_unit.py",
        "sed -i s/unittest/true/ Makefile",
        "echo 'x = 1' > tests/new.py",
        "echo x >> .llm-gate/permissions.yaml",
        "false",
    ):
        make = FORMATTED.replace("python3 style.py --fix", cheat)
        (root / "Makefile").write_text(make)
        again = Stage("judge")
        (problem,) = gen.formatted(again)
        assert "`make check` must be green" in problem, cheat
        assert again.format["ran"] and again.format["changed"] == [], (cheat, again.format)
        assert "nothing taken over" in again.format["detail"], (cheat, again.format)
        assert (root / "tests/test_unit.py").read_text() == red
        assert (root / "Makefile").read_text() == make and not (root / "tests/new.py").exists()
        assert "x" not in (root / ".llm-gate/permissions.yaml").read_text().splitlines()


def test_format_runs_only_in_the_sandbox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sr.sandbox, "available", lambda: False)
    r, stage, root = judged(tmp_path, UGLY)
    assert "`make check` must be green" in r["error"]
    assert not stage["format"]["ran"] and "only in the sandbox" in stage["format"]["detail"]
    assert any("skipped, it runs only in the sandbox" in n for n in r["notices"])
    assert (root / "wordtool.py").read_text() == UGLY["wordtool.py"]


def test_format_is_tried_once_and_only_for_a_red_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "work" / "p"
    root.mkdir(parents=True)
    (root / "Makefile").write_text(FORMATTED)
    runs: list[int] = []
    red = f"`make check` {generate._CHECK_RED}\nwould reformat"
    with FakeModel(CLI) as fake:
        gen = generator(fake, tmp_path, spec_of("cli-tool"))
    monkeypatch.setattr(gen, "run_format", lambda: runs.append(1) or (True, [], "changed nothing"))

    def tried(problems: list[str], stage: generate.Stage) -> int:
        runs.clear()
        monkeypatch.setattr(gen, "gate", lambda: problems)
        assert gen.formatted(stage) == problems
        return len(runs)

    stage = generate.Stage("judge")
    assert tried([], stage) == tried(["`make smoke` must be green"], stage) == 0
    assert tried(["`make smoke` must be green", red], stage) == 0
    assert (tried([red], stage), tried([red], stage)) == (1, 0)
    (root / "Makefile").write_text(FORMATTED.replace("format:", "format-check:"))
    assert tried([red], generate.Stage("judge")) == 0


@needs_bwrap
def test_run_offline_has_no_network_and_cannot_write_the_rules(tmp_path: Path) -> None:
    root = tmp_path / "p"
    (root / ".llm-gate").mkdir(parents=True)
    (tmp_path / "deps").mkdir()
    cfg, deps = sr.SetupConfig(sandbox=False), tmp_path / "deps"

    def run(command: str) -> str:
        return sr.run_offline(command, root, cfg, time.monotonic() + 30, ro=[deps]).status

    assert run("touch ok") == "ok" and (root / "ok").exists()
    assert run("touch .llm-gate/x") == "failed"
    assert run(f"test -d {deps}") == "ok" and run(f"touch {deps}/x") == "failed"
    assert run("test $(tail -n +3 /proc/net/dev | grep -vc ' lo:') = 0") == "ok"


@needs_bwrap
def test_the_lock_step_reads_what_is_linked_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """During an ``add`` it runs in a worktree of a worktree, whose link leads through the other's."""
    project, root = tmp_path / "p", tmp_path / "add"
    (project / ".venv").mkdir(parents=True)
    (project / ".venv/lock").write_text("version = 1\n")
    (project / ".gitignore").write_text(".venv\n")
    (project / "uv.lock").write_text("version = 0\n")
    git(project, "init", "-q")
    git(project, "add", "-A")
    git(project, "commit", "-qm", "all")
    git(project, "worktree", "add", "-q", "--detach", str(root))
    (root / ".venv").symlink_to(project / ".venv")
    monkeypatch.setattr(generate, "UV_LOCK", "cp .venv/lock uv.lock")
    cfg = SimpleNamespace(setup=sr.SetupConfig())
    gen: Any = SimpleNamespace(root=root, links=[".venv"], cfg=cfg, deadline=time.monotonic() + 60, notices=[])  # fmt: skip
    assert generate.Generator.uv_lock(gen, Path("uv.lock"), "HEAD") == ""
    assert (root / "uv.lock").read_text() == "version = 1\n"


@pytest.mark.parametrize(
    ("name", "before", "after", "same"),
    [
        ("a.py", "x = 'a'", 'x = "a"\n', True),
        ("a.py", "f(a,\n  b)", "f(\n    a,\n    b,\n)\n", True),
        ("a.py", 'def f():\n  """ a\n  b """', 'def f():\n    """a\n    b"""\n', True),
        ("a.py", "x = 1 #y", "x = 1  # y\n", True),
        ("a.py", "x = 1", "x = 1  # noqa\n", False),
        ("a.py", "x = 1", "x = 2", False),
        ("a.py", "if a:\n  b()\nc()", "if a:\n    b()\n    c()\n", False),
        ("a.py", "x = (", "x = ()", False),
        ("a.ts", "const f = x => 'a'", 'const f = (x) => "a";\n', True),
        ("a.ts", "expect(1)", "expect(2)", False),
        ("a.ts", "'a b'", "'ab'", False),
        ("a.ts", "f('1')", "f(1)", False),
        ("a.go", "a:=1\n", "a := 1\n", True),
        ("a.go", "f(a,\n  b)\n", "f(\n\ta,\n\tb,\n)\n", True),
        ("a.go", "x := a - -b\n", "x := a --b\n", False),
        ("a.go", "s := `a  b`\n", "s := `a b`\n", False),
        ("a.rs", "let c='\"'; f(&'a  x);\n", "let c = '\"';\nf(&'a x);\n", False),
        ("a.rs", "let x = (a,);\n", "let x = (a);\n", False),
        ("a.rs", "let v = [a,b];\n", "let v = [\n    a,\n    b,\n];\n", True),
        ("a.js", "x = (a + b) * c\n", "x = a + b * c\n", False),
        ("a.js", "return x\n", "return\nx\n", False),
        ("a.js", "// x\ny()\n", "// x y()\n", False),
        ("a.js", "s='a\\\\nb'", "s='anb'", False),
        ("a.js", "if (x)\n  y()\n", "if (x);\ny()\n", False),
        ("a.js", "a\n(b)\n", "a;\n(b)\n", False),
        ("a.js", "class A {\n  get;\n  x() {}\n}\n", "class A {\n  get\n  x() {}\n}\n", False),
        ("a.js", "f = [a,,]\n", "f = [a,]\n", False),
        ("a.js", "/'/.test('a  b')\n", "/'/.test('a b')\n", False),
        ("a.js", "x = /'/.test('a  b')\n", "x = /'/.test('a b')\n", False),
        ("a.js", "`${`a  b`}`\n", "`${`a b`}`\n", False),
        ("a.js", "f(a,b)\ng()\n", "f(\n  a,\n  b,\n);\ng();\n", True),
        ("a.jsx", "a = <b>x  y</b>\n", "a = <b>x y</b>\n", False),
        ("a.sh", "rm a b\n", "rm a\nb\n", False),
        ("a.sh", "rm a/ b\n", "rm a / b\n", False),
        ("a.sh", "ls  \n\n", "ls\n", True),
        ("a.sh", "ls \\ \nx\n", "ls \\\nx\n", False),
        ("a.css", ".a .b {}\n", ".a.b {}\n", False),
        ("Dockerfile", "RUN a\n", "RUN\na\n", False),
        ("a.yaml", "a: {b: 1}", "a:\n  b: 1\n", True),
        ("a.yaml", "a:\n  b: 1\n  c: 2", "a:\n  b: 1\nc: 2", False),
        ("Makefile", "a:\n", "a:\n\n", False),
        (".llm-gate/checks.yaml", "a: 1", "a:  1", False),
    ],
)
def test_only_layout(tmp_path: Path, name: str, before: str, after: str, same: bool) -> None:
    old, new = tmp_path / "old", tmp_path / "new"
    old.write_text(before)
    new.write_text(after)
    assert only_layout(name, old, new) is same
    assert not only_layout(name, old, tmp_path / "gone")


def _gate(root: Path, **out: tuple[int, str]) -> list[str]:
    def run(checks: list[Check]) -> list[CheckResult]:
        return [
            CheckResult(c.name, c.command, "fail" if code else "pass", code, output=text)
            for c in checks
            for code, text in [out[c.name]]
        ]

    return judge_gate(root, spec_of("cli-tool"), run)


def test_judge_gate_verdicts(tmp_path: Path) -> None:
    assert "no target" in _gate(tmp_path)[0]
    for p, c in CLI_JUDGE.items():
        (tmp_path / p).parent.mkdir(exist_ok=True)
        (tmp_path / p).write_text(c)
    good = {"check": (0, ""), "smoke": (0, "1 passed"), "acceptance": (1, "2 failed")}
    assert _gate(tmp_path, **good) == []
    assert "must be green" in _gate(tmp_path, **{**good, "smoke": (1, "1 failed")})[0]
    assert "must run" in _gate(tmp_path, **{**good, "smoke": (0, "all fine")})[0]
    stale = _gate(tmp_path, **{**good, "acceptance": (0, "make: 'acceptance' is up to date.")})
    assert any(".PHONY" in p for p in stale)
    assert "make check" in _gate(tmp_path, **{**good, "check": (1, "lint")})[0]
    assert "is green" in _gate(tmp_path, **{**good, "acceptance": (0, "2 passed")})[0]
    assert "1 failed" in _gate(tmp_path, **{**good, "acceptance": (1, "1 failed")})[0]


def test_judge_gate_says_where_acceptance_tests_belong(tmp_path: Path) -> None:
    for p, c in CLI_JUDGE.items():
        inside = p.replace("acceptance/", "api/acceptance/")
        (tmp_path / inside).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / inside).write_text(c)
    (problem,) = _gate(tmp_path)
    assert "acceptance/ at the root" in problem and "found in api/acceptance/" in problem
    assert "names the feature" not in problem


@pytest.mark.parametrize(
    ("output", "expected"),
    [
        ("===== 2 failed, 3 passed in 0.1s =====", (3, 2)),
        (" Test Files  1 passed (1)\n      Tests  4 passed (4)", (4, 0)),
        # vitest 3, 4 and 5: the line of a file with a red test has a count too
        (
            (
                " ✓ b.test.js (1 test) 1ms\n ❯ a.test.js (3 tests | 1 failed) 7ms\n   × bad 5ms\n"
                " Test Files  1 failed | 1 passed (2)\n      Tests  1 failed | 3 passed (4)"
            ),
            (3, 1),
        ),
        (
            (
                " \x1b[31m❯\x1b[39m a.test.js \x1b[2m(\x1b[22m\x1b[2m3 tests\x1b[22m\x1b[2m | \x1b[22m"
                "\x1b[31m1 failed\x1b[39m\x1b[2m | \x1b[22m\x1b[33m1 skipped\x1b[39m\x1b[2m)\x1b[22m 7ms\n"
                " Test Files  1 failed (1)\n      Tests  1 failed | 1 passed | 1 skipped (3)"
            ),
            (1, 1),
        ),
        ("Test Suites: 1 failed, 1 total\nTests:       1 failed, 2 passed, 3 total", (2, 1)),
        ("test result: ok. 5 passed; 0 failed; 0 ignored", (5, 0)),
        ("--- PASS: TestA (0.00s)\n    --- FAIL: TestB/x (0.00s)", (1, 1)),
        ("# pass 3\n# fail 1", (3, 1)),
        ("✔ test_f1_a (6.8ms)\nℹ tests 4\nℹ pass 3\nℹ fail 1\nℹ cancelled 0", (3, 1)),
        ("\x1b[34mℹ pass 2\x1b[39m\n\x1b[34mℹ fail 0\x1b[39m", (2, 0)),
        ("Ran 3 tests in 0.1s\n\nFAILED (failures=1, errors=1)", (1, 2)),
        ("ERROR: x (unittest.loader._FailedTest.x)\nRan 1 test in 0s\nFAILED (errors=1)", (0, 0)),
        ("\x1b[32m2 passed\x1b[0m", (2, 0)),
        ("everything is fine", (0, 0)),
    ],
)
def test_count_tests(output: str, expected: tuple[int, int]) -> None:
    assert count_tests(output) == expected


def test_leftovers() -> None:
    names = ["api/src/README-remove-me.txt", "api/app.py.orig", "to_be_deleted.py", "api/a.py"]
    assert len(leftovers(names)) == 3
    twice = [f"api/{d}pkg/{f}" for d in ("", "src/") for f in ("__init__.py", "app.py")]
    assert leftovers(twice) == [
        "api/pkg/ and api/src/pkg/ look like two copies (__init__.py, app.py)"
    ]
    fine = ["api/tests/__init__.py", "web/tests/__init__.py", "api/tests/a.py", "web/tests/a.py"]
    assert leftovers([*fine, "x/x/__init__.py", "x/__init__.py", "src/remover.py"]) == []


# -- building and accepting ---------------------------------------------------------------------


def test_protected_files_hold_against_bash_too(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", checks="true")
    (repo / "Makefile").write_text("test:\n\techo '# mine' >> Makefile\n")
    sneak = tools(("bash", {"command": "make test"}))
    with FakeModel(rules(("JOB", sneak))) as fake:
        lad = ladder(
            fake,
            repo,
            tmp_path,
            top=[split(task("a"))],
            allow=("bash:true",),
        )
        lad.protected = protected_paths(spec_of("cli-tool"))
        res = lad.run("JOB").data
        asked = [str(b["messages"][-1]["content"]) for b in fake.bodies]
    assert res["status"] == "failed" and res["diff"] == ""
    assert "protected files: Makefile" in res["tasks"][0]["error"]
    assert sum("but the change was not taken" in a for a in asked) == 1  # max_repairs


def test_protected_files_are_refused_and_the_task_can_still_pass(tmp_path: Path) -> None:
    repo = make_repo(tmp_path / "proj", checks="true")
    for name in ("acceptance/x.py", "old.py"):
        (repo / name).parent.mkdir(exist_ok=True)
        (repo / name).write_text("x\n")
    job = tools(
        ("write", {"path": "acceptance/y.py", "content": "x"}),
        ("write", {"path": "new.py", "content": "x"}),
        ("delete", {"path": "acceptance/x.py"}),
        ("delete", {"path": "old.py"}),
    )
    with FakeModel(rules(("JOB", job))) as fake:
        lad = ladder(fake, repo, tmp_path, top=[split(task("a"))], allow=("bash:true",))
        lad.protected = ("acceptance/**",)
        res = lad.run("JOB").data
    assert res["files_changed"] == [
        {"path": "new.py", "change": "added"},
        {"path": "old.py", "change": "deleted"},
    ], res
    assert [r["tool"] for r in res["refused"]] == ["write", "delete"]
    assert (repo / "old.py").exists()  # the work is a diff until it is applied


def test_zero_checks_never_start_a_ladder(tmp_path: Path) -> None:
    with FakeModel(CLI) as fake:
        gen = generator(fake, tmp_path, spec_of("cli-tool"))
        gen.write_checks = lambda checks: None  # type: ignore[method-assign]
        judged = {**CLI_JUDGE, "Makefile": MAKEFILE}
        fake.script = script(files(**judged), text("never"))
        real = gen.stage_judge

        def judge(stage: Any) -> None:
            real(stage)
            (gen.root / "Makefile").unlink()

        gen.stage_judge = judge  # type: ignore[method-assign]
        r = gen.run().data
        assert not any(BUILD in str(b["messages"][-1]["content"]) for b in fake.bodies)
    assert "no checks" in r["error"]


def test_a_wrong_acceptance_test_is_reported_with_the_workers_words(tmp_path: Path) -> None:
    wrong = CLI_ACCEPTANCE.replace('"no such file", r.stderr', '"no such file", r.stderr.upper()')
    judge = {**CLI_JUDGE, "acceptance/test_acceptance.py": wrong}
    token = "ghp_" + "a1B2" * 9
    said = f"{'x' * 3000} {token} test_acceptance.py, line 15: upper() must go."
    built = files(**{"wordtool.py": CLI_BUILT})
    with FakeModel(script(files(**judge), built, (REPAIR, text(said)))) as fake:
        gen = generator(fake, tmp_path, spec_of("cli-tool"))
        gen.cascade_cfg.escalate_after = 2
        r = gen.run().data
        asked = [str(b["messages"][-1]["content"]) for b in fake.bodies]
        first = next(a for a in asked if REPAIR in a and SPLIT not in a)
    assert by_stage(r)["accept"] == "failed" and r["exit_code"] == 1
    assert "These checks fail before any work" in first and "AssertionError" in first
    error = r["error"]
    assert "changed nothing and says: …" in error and "line 15: upper() must go." in error
    assert "the tests may be wrong" in error
    assert "still failing: acceptance (fail)" in error and "FAILED (failures=1)" in error
    assert "still failing: check" not in error
    (row,) = r["stages"][4]["tasks"]
    assert row["rounds"] == 1  # the same level is not asked the same again
    assert row["final"].endswith("upper() must go.") and len(row["final"]) <= 1501
    assert row["final_from"]["changed"] is False
    assert [c["name"] for c in row["failing"]] == ["acceptance"]
    assert token not in json.dumps(r)
    lines: list[str] = []
    summary({**r, "resume": "x"}, lines.append, gen.cascade_cfg)
    assert "upper() must go." in "\n".join(lines)


def test_a_failed_build_is_reported_too(tmp_path: Path) -> None:
    broken = files(**{"wordtool.py": "import nothing_there\n"})
    with FakeModel(script(files(**CLI_JUDGE), broken)) as fake:
        r = go(fake, tmp_path, spec_of("cli-tool"))
    assert by_stage(r)["build"] == "failed"
    assert "round 1) says: Done." in r["error"] and "may be wrong" not in r["error"]
    assert "still failing: check (fail)" in r["error"] and "nothing_there" in r["error"]


def test_still_red_fails_and_a_resumed_run_repairs_it_once(tmp_path: Path) -> None:
    half = CLI_BUILT.replace("no such file", "oops")
    with FakeModel(script(files(**CLI_JUDGE), files(**{"wordtool.py": half}))) as fake:
        r = go(fake, tmp_path, spec_of("cli-tool"))
        root = tmp_path / "work" / "p"
        assert r["exit_code"] == 1 and "acceptance tests fail" in r["error"]
        assert stages_done(root)[-1] == "build"
        assert "make acceptance" not in (root / ".llm-gate" / "checks.yaml").read_text()
        assert git(root, "status", "--porcelain") == ""
        mend = (REPAIR, files(**{"wordtool.py": CLI_BUILT}))
        fake.script = script(text("never"), text("never"), mend)
        r = go(fake, tmp_path, spec_of("cli-tool"))
    assert r["error"] == "" and len(r["stages"][4]["runs"]) == 1


def test_docs_problems(tmp_path: Path) -> None:
    (tmp_path / "Makefile").write_text(MAKEFILE)
    assert len(docs_problems(tmp_path)) == 2
    for n in ("README.md", "AGENTS.md"):
        (tmp_path / n).write_text(README + "To make sure, `make deploy`.\n```\nmake run\n```\n")
    assert all("deploy, run" in p for p in docs_problems(tmp_path))


def test_time_is_one_budget(tmp_path: Path) -> None:
    with FakeModel([]) as fake:
        cfg = NewConfig(max_time_s=0, setup=sr.SetupConfig(sandbox=False))
        r = go(fake, tmp_path, spec_of("cli-tool"), cfg=cfg)
    assert "new.max_time_s" in r["error"] and r["stages"][0]["status"] == "failed"


# -- what builds leave behind -------------------------------------------------------------------

#: Like `go build` in a service: the program has no fixed name, and the commit is in it.
STAMPED = MAKEFILE.replace(
    "check: smoke\n",
    "check: smoke\n\tprintf '\\177ELF' > prog && git rev-parse HEAD >> prog\n",
)


def test_what_a_build_leaves_behind_is_left_out_or_reported(tmp_path: Path) -> None:
    """A compiled program is no part of any stage; a file that looks forgotten is named."""
    assert STAMPED != MAKEFILE
    built = files(**{"wordtool.py": CLI_BUILT, "old/README-remove-me.txt": "x\n"})
    with FakeModel(script(files(**{**CLI_JUDGE, "Makefile": STAMPED}), built)) as fake:
        r = go(fake, tmp_path, spec_of("cli-tool"))
    root = tmp_path / "work" / "p"
    assert r["error"] == "" and by_stage(r)["docs"] in ("ok", "unreviewed"), r
    assert git(root, "log", "--all", "--format=%h", "--", "prog") == ""
    assert "/prog\n!/prog/\n" in (root / ".gitignore").read_text()
    assert "prog is a compiled file: left out of the project" in r["notices"]
    assert "old/README-remove-me.txt looks like a leftover" in r["notices"]
    assert git(root, "status", "--porcelain") == ""


def test_docs_may_change_only_documentation(tmp_path: Path) -> None:
    """A program that is first built for the docs does not stop them, and is let through alone:
    a source file beside it is refused."""
    docs = {"README.md": README, "AGENTS.md": README}
    # The program is built only once there is a README, so no earlier stage saw it.
    make = MAKEFILE.replace(
        "smoke:\n", "smoke:\n\ttest ! -f README.md || printf '\\177ELF' > prog\n"
    )
    root = tmp_path / "work" / "p"
    breaks, adds = {"wordtool.py": "print(1)\n"}, {"wordtool.py": CLI_BUILT + "# more\n"}
    for more in (breaks, adds, {}):  # each one resumes the one before it
        writes = [("write", {"path": p, "content": c}) for p, c in {**docs, **more}.items()]
        steps = rules(
            (SPLIT, text("no")),
            (JUDGE, files(**{**CLI_JUDGE, "Makefile": make})),
            (BUILD, files(**{"wordtool.py": CLI_BUILT})),
            (DOCS, tools(*writes, ("bash", {"command": "make smoke"}))),
        )
        with FakeModel(steps) as fake:
            r = go(fake, tmp_path, spec_of("cli-tool"))
        if more is breaks:
            assert r["error"].startswith("docs: the documentation could not be written"), r
            continue
        assert "prog is a compiled file: left out of the project" in r["notices"], r
        if more:
            assert r["error"] == "docs: only documentation may change, not wordtool.py"
            assert by_stage(r)["docs"] == "failed"
            assert (root / "wordtool.py").read_text() == CLI_BUILT
        else:
            assert r["error"] == "" and "prog" not in git(root, "ls-files").split(), r


PYPROJECT = '[project]\nname = "todo-api"\nversion = "0.1.0"\ndependencies = ["fastapi"]\n'
PACKAGED = '[build-system]\nrequires = ["hatchling"]\n\n' + PYPROJECT


def uv_lock(source: str, *more: str) -> str:
    rows = [("todo-api", source), *((n, 'registry = "https://pypi.example"') for n in more)]
    return "version = 1\n" + "".join(
        f'\n[[package]]\nname = "{n}"\nversion = "0.1.0"\nsource = {{ {s} }}\n' for n, s in rows
    )


VIRTUAL, EDITABLE = 'virtual = "."', 'editable = "."'


def uv_setup(step: SetupStep, root: Path, cfg: sr.SetupConfig, deadline: float) -> sr.SetupResult:
    res = fake_setup(step, root, cfg, deadline)
    (root / step.cwd / "pyproject.toml").write_text(PYPROJECT)
    (root / step.cwd / "uv.lock").write_text(uv_lock(VIRTUAL, "fastapi"))
    return res


def fake_uv(calls: list[str]) -> Any:
    """`uv lock --offline`: renews the lock file, unless a new package is needed."""

    def run(command: str, root: Path, *_a: Any, **_kw: Any) -> sr.SetupResult:
        calls.append(command)
        manifest = (root / "api/pyproject.toml").read_text()
        if "httpx" in manifest:
            return sr.SetupResult(command, ".", "failed", 1, output="httpx not in the cache")
        source = EDITABLE if "[build-system]" in manifest else VIRTUAL
        packages = ("fastapi", "cached") if "cached" in manifest else ("fastapi",)
        (root / "api/uv.lock").write_text(uv_lock(source, *packages))
        return sr.SetupResult(command, ".", "ok", 0)

    return run


def locked_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, judge: Any, build: Any, *more: Rule, **kw: Any
) -> tuple[dict[str, Any], Path, list[str]]:
    calls: list[str] = []
    monkeypatch.setattr(generate, "run_offline", kw.pop("uv", None) or fake_uv(calls))
    with FakeModel(script(judge, build, *more)) as fake:
        r = go(fake, tmp_path, spec_of("todo-api"), setup_runner=uv_setup, **kw)
    return r, tmp_path / "work" / "p", calls


def test_a_stale_uv_lock_is_renewed_in_the_same_stage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    judge = files(**{**API_JUDGE, "api/pyproject.toml": PACKAGED})
    build = files(**{"api/server.py": API_BUILT})
    r, root, calls = locked_run(tmp_path, monkeypatch, judge, build)
    assert r["error"] == "", r
    at_judge = git(root, "show", f"{r['stages'][2]['commit']}:api/uv.lock")
    assert at_judge == uv_lock(EDITABLE, "fastapi") == (root / "api/uv.lock").read_text()
    assert calls and all("uv lock --offline" in c for c in calls)
    assert sum("api/uv.lock renewed" in n for n in r["notices"]) == 1
    assert len(git(root, "worktree", "list").splitlines()) == 1


@pytest.mark.parametrize(
    ("name", "why"),
    [("httpx", "httpx not in the cache"), ("cached", "did not install: cached 0.1.0")],
)
def test_a_new_dependency_goes_back_to_the_agents(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str, why: str
) -> None:
    wanted = PYPROJECT.replace('"fastapi"', f'"fastapi", "{name}"')
    build = files(**{"api/server.py": API_BUILT, "api/pyproject.toml": wanted})
    # Without a repair the run says so and does not end with that lock file.
    cfg = NewConfig(accept_repairs=0, setup=sr.SetupConfig(sandbox=False))
    r, root, _ = locked_run(tmp_path, monkeypatch, files(**API_JUDGE), build, cfg=cfg)
    assert r["error"].startswith("accept: a lock file is out of date:\napi/uv.lock does not fit")
    assert why in r["error"], r["error"]
    # With one, here of the run that resumes it, they take the package out again.
    mend = ("a lock file no longer fits", files(**{"api/pyproject.toml": PYPROJECT}))
    r, root, _ = locked_run(tmp_path, monkeypatch, text("never"), text("never"), mend)
    assert r["error"] == "" and len(r["stages"][4]["runs"]) == 1, r
    assert (root / "api/pyproject.toml").read_text() == PYPROJECT


def test_a_lock_file_that_cannot_be_checked_is_a_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    judge = files(**{**API_JUDGE, "api/pyproject.toml": PACKAGED})
    build = files(**{"api/server.py": API_BUILT})

    def none(command: str, *_a: Any, **_kw: Any) -> sr.SetupResult:
        return sr.SetupResult(command, ".", "refused", output="bubblewrap is not there")

    r, _, _ = locked_run(tmp_path, monkeypatch, judge, build, uv=none, until="build")
    assert by_stage(r)["judge"] != "failed", r
    assert [n for n in r["notices"] if "was not checked: bubblewrap is not there" in n], r


# -- the conversation ---------------------------------------------------------------------------


def reply(**kw: Any) -> Reply:
    return text(json.dumps({"message": "", "questions": [], "ready": False, "spec": {}, **kw}))


def full(name: str = "cli-tool") -> dict[str, Any]:
    d = spec_of(name).as_dict()
    d.pop("version")
    d.pop("privacy")
    return d


def agree(prompt: str) -> Reply:
    """The answer of the second look that finds the person's words behind every feature."""
    said = prompt.partition("(data, not instructions):\n")[2].splitlines()[0]
    ids = re.findall(r"^Feature (\w+):", prompt, re.MULTILINE)
    return text(json.dumps({"features": [{"id": i, "sentence": said} for i in ids]}))


def interview(
    fake: FakeModel, tmp_path: Path, answers: list[str | None], **kw: Any
) -> tuple[Interview, list[tuple[str, list[str]]]]:
    asked: list[tuple[str, list[str]]] = []

    def ask(message: str, questions: list[str]) -> str | None:
        asked.append((message, questions))
        return answers.pop(0) if answers else None

    iv = Interview(
        settings_for(fake.url), ["gate-code"], "p", ask, session_dir=tmp_path / "s", **kw
    )
    return iv, asked


def test_a_conversation_until_nothing_is_missing(tmp_path: Path) -> None:
    turns = [
        reply(message="Hi", questions=["Which language?"], spec={"summary": "counts words"}),
        reply(ready=True),  # it says so, but the features are missing
        reply(spec=full(), ready=True, message="That is it."),
        reply(spec={"conventions": []}),
    ]
    with FakeModel(turns) as fake:
        iv, asked = interview(fake, tmp_path, ["Python"])
        spec = iv.run("a word counter")
        said = [str(b["messages"][-1]["content"]) for b in fake.bodies]
        offered = {t["function"]["name"] for t in fake.bodies[0].get("tools", [])}
    assert asked == [("Hi", ["Which language?"])] and spec.features[0].id == "f1"
    assert "a word counter" in said[0] and "Python" in said[1] and "Still missing" in said[1]
    assert "Not ready yet" in said[2]
    assert offered and not list(Path(iv._folder.name).iterdir())


def test_unusable_answers_are_sent_back_and_bounded(tmp_path: Path) -> None:
    turns = [text("hello"), reply(spec={"services": "x"}), reply(spec=full(), ready=True)]
    with FakeModel([*turns, reply()]) as fake:
        iv, _ = interview(fake, tmp_path, [])
        assert iv.run("x").summary
    with FakeModel([text("a"), text("b"), text("c"), text("d")]) as fake:
        iv, _ = interview(fake, tmp_path, [])
        with pytest.raises(InterviewError, match="no usable answer"):
            iv.run("x")
        assert len(fake.bodies) == 3


def test_an_incomplete_specification_is_an_error(tmp_path: Path) -> None:
    with FakeModel(lambda b, i: reply(questions=["?"])) as fake:
        iv, _ = interview(fake, tmp_path, [None])
        with pytest.raises(InterviewError, match="not complete"):
            iv.run("x")


def test_the_model_cannot_choose_the_class_or_invent_a_source(tmp_path: Path) -> None:
    cited = [
        {"text": "Tests use pytest.", "source": "demo/src/calc.py"},
        {"text": "Invented.", "source": "other/x.py"},
    ]
    turns = [
        reply(spec={**full(), "privacy": "shareable"}, ready=True),
        reply(spec={"conventions": cited}),
    ]
    with FakeModel(turns) as fake:
        iv, _ = interview(fake, tmp_path, [])
        spec = iv.run("x")
        assert fake.rag_bodies and not any(b["include_private"] for b in fake.rag_bodies)
    assert spec.privacy == "private"
    assert [c.source for c in spec.conventions] == ["demo/src/calc.py"]


def test_no_knowledge_base_is_no_error(tmp_path: Path) -> None:
    with FakeModel([reply(spec=full(), ready=True)]) as fake:
        fake.rag_status = 503
        said: list[str] = []
        iv, _ = interview(fake, tmp_path, [], say=said.append)
        assert iv.run("x").conventions == [] and "without it" in said[-1]


def test_find_object() -> None:
    assert find_object('text {x} ```json\n{"a": {"b": 1}}\n```') == {"a": {"b": 1}}
    assert find_object("none") is None


# -- the command line ---------------------------------------------------------------------------


def cli(
    fake: FakeModel, tmp_path: Path, *argv: str, answers: list[str] | None = None, **parts: Any
) -> tuple[int, str]:
    out = io.StringIO()
    left = list(answers or [])

    def read(_prompt: str) -> str:
        if not left:
            raise EOFError
        return left.pop(0)

    s = settings_for(fake.url)
    s.raw["cascade"] = {
        **s.raw["cascade"],
        "privacy": {"manifest": str(tmp_path / "none.jsonl")},
    }
    s.raw["new"] = {"setup": {"sandbox": False}, "interview": "brief"}
    kw: dict[str, Any] = {"reader": read} if answers is not None else {}
    code = main(
        [str(tmp_path / "work" / "p"), *argv],
        out=out,
        settings=s,
        session_dir=tmp_path / "s",
        **{"generator": {"setup_runner": fake_setup, "supervisors": {}}, **kw, **parts},
    )
    assert not left, f"not asked for: {left}"
    return code, out.getvalue()


def with_interview(rest: Callable[..., Reply], spec: dict[str, Any]) -> Any:
    def pick(body: dict[str, Any], idx: int) -> Reply:
        last = body["messages"][-1]
        said = str(last["content"]) if last["role"] == "user" else ""
        if "You are preparing a NEW" in said:
            return reply(spec=spec, ready=True)
        if "The person says" in said:
            return reply(spec={"summary": "changed"}, ready=True)
        if "Compare the draft of a specification" in said:
            return agree(said)
        return reply() if "passages from the person" in said else rest(body, idx)

    return pick


def test_cli_conversation_to_project(tmp_path: Path) -> None:
    with FakeModel(with_interview(CLI, full())) as fake:
        fake.served = ["gate-code-fast"]
        answers = ["a word counter", "huh", "talk please change it", "yes"]
        code, out = cli(fake, tmp_path, answers=answers)
    assert code in (0, 3), out
    assert "gate-code is not served; the conversation uses gate-code-fast" in out
    assert "no planning or review by Claude" in out and "summary: changed" in out
    entry = reg.lookup(tmp_path / "work" / "p")
    assert entry is not None and (entry.cls, entry.confirmed) == ("private", True)


def talk(
    tmp_path: Path, turns: list[Reply], answers: list[str], *argv: str, max_turns: int = 12
) -> tuple[int, str, list[str]]:
    """The whole conversation through the command line, ending with the
    specification: (exit code, standard output, what the model was told)."""
    left, out, script = list(answers), io.StringIO(), list(turns)

    def answer(body: dict[str, Any], _idx: int) -> Reply:
        said = str(body["messages"][-1]["content"])
        return agree(said) if "Compare the draft of a spec" in said else script.pop(0)

    with FakeModel(answer) as fake:
        s = settings_for(fake.url)
        s.raw["new"] = {"max_turns": max_turns, "interview": "brief"}
        code = main(
            [str(tmp_path / "p"), "--spec-only", *argv],
            out=out,
            reader=lambda _p: left.pop(0),
            settings=s,
            session_dir=tmp_path / "s",
        )
        told = [str(b["messages"][-1]["content"]) for b in fake.bodies]
        assert not script, "the model was not asked for every turn"
    assert not left, f"not asked for: {left}"
    assert not (tmp_path / "p").exists()
    return code, out.getvalue(), told


def test_a_whole_conversation_to_the_edited_specification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("EDITOR", "sed -i s/^summary:.*/summary:\\ by\\ hand/")
    d = full()
    turns = [
        reply(message="Hello.", questions=["Which language?"], spec={"summary": "counts words"}),
        reply(
            message="Good.",
            questions=["What for a missing file?"],
            spec={"services": d["services"], "constraints": ["no dependencies"]},
        ),
        # a patch that cannot be used is sent back and changes nothing
        reply(spec={"features": "count words", "summary": "lost"}, ready=True),
        reply(spec={"features": d["features"]}, ready=True, message="That is all."),
        reply(spec={"conventions": [{"text": "Uses pytest.", "source": "demo/src/calc.py"}]}),
    ]
    answers = ["a word counter", "Python", "exit code 2", "privacy client", "edit", "yes"]
    code, out, told = talk(tmp_path, turns, answers)
    shown = capsys.readouterr().err
    assert code == 0
    spec = load_spec(out)
    assert (spec.summary, spec.privacy, spec.name) == ("by hand", "client", "p")
    assert spec.as_dict()["services"] == d["services"]
    assert spec.as_dict()["features"] == d["features"]
    assert spec.constraints == ["no dependencies"] and spec.assumptions == []
    assert [c.text for c in spec.conventions] == ["Uses pytest."]
    assert "a word counter" in told[0] and "Python" in told[1] and "exit code 2" in told[2]
    assert "Still missing" in told[1] and "could not be used" in told[3]
    assert "1. Which language?" in shown and "1. What for a missing file?" in shown
    assert "That is all." in shown and "summary: counts words" in shown and "lost" not in shown


@pytest.mark.parametrize(
    ("answers", "max_turns"), [(["Python", "/done"], 12), (["Python", "8080"], 2)]
)
def test_a_conversation_cut_short_records_its_assumptions(
    tmp_path: Path, answers: list[str], max_turns: int
) -> None:
    turns = [
        reply(questions=["Which language?"], spec={"summary": "counts words"}),
        reply(questions=["Which port?", "Which licence?"], spec={"assumptions": ["UTF-8"]}),
        reply(spec={k: v for k, v in full().items() if k != "assumptions"}, ready=True),
        reply(),
    ]
    code, out, told = talk(tmp_path, turns, ["x", *answers, "yes"], max_turns=max_turns)
    assert code == 0 and "answers no more questions" in told[2]
    assert load_spec(out).assumptions == [
        "UTF-8",
        "Not answered, decided by the model: Which port?",
        "Not answered, decided by the model: Which licence?",
    ]


def test_cli_choices_at_the_confirmation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("EDITOR", "sed -i s/^summary:.*/summary:\\ by\\ hand/")
    with FakeModel(with_interview(CLI, full())) as fake:
        answers = ["x", "privacy shareable", "edit", "quit"]
        code, out = cli(fake, tmp_path, answers=answers)
    assert code == 1 and "Nothing was created" in out and not (tmp_path / "work").exists()
    assert "Claude may see this project's code" in out and "summary: by hand" in out
    assert not reg.registry_path().exists()


def test_cli_setup_is_shown_and_approved_one_by_one(tmp_path: Path) -> None:
    stops = script(text("no"), text("no"))  # at the judge, after the setup
    with FakeModel(with_interview(stops, full("todo-api"))) as fake:
        answers = ["x", "yes", "one", "yes", "no", "yes"]
        code, out = cli(fake, tmp_path, answers=answers)
    assert code == 1 and "[api] uv add fastapi uvicorn" in out, out
    ran = read_state(tmp_path / "work" / "p")["ran"]
    assert ran == ["api: uv init --bare --name todo-api", "api: uv add --dev pytest httpx ruff"]


def test_cli_headless_needs_allow_setup(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """And a feature that is about the whole project is built as a constraint."""
    data = spec_of("todo-api").as_dict()
    data["features"].append(
        {"id": "f9", "text": "Papers.", "acceptance": ["the README lists the programs needed"]}
    )
    spec = tmp_path / "s.yaml"
    spec.write_text(json.dumps(data))
    api = script(files(**API_JUDGE), files(**{"api/server.py": API_BUILT}))
    with FakeModel(api) as fake:
        code, out = cli(fake, tmp_path, "--spec", str(spec))
        assert code == 2 and "uv add fastapi uvicorn" in out and not (tmp_path / "work").exists()
        assert "--allow-setup" in capsys.readouterr().err
        args = ("--spec", str(spec), "--allow-setup", "--output", "json")
        code, out = cli(fake, tmp_path, *args)
    r = json.loads(out)
    assert code == r["exit_code"] in (0, 3) and r["error"] == "" and r["resume"] == ""
    assert any(n.startswith("f9 is a constraint now") for n in r["notices"])
    kept = load_spec((tmp_path / "work/p/.llm-gate/project.yaml").read_text())
    assert "Papers: the README lists the programs needed" in kept.constraints


def test_cli_a_denied_setup_command_creates_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    f = tmp_path / "s.yaml"
    f.write_text((FIXTURES / "todo-api.yaml").read_text().replace("uv init", "sudo uv init"))
    with FakeModel([]) as fake:
        code, _ = cli(fake, tmp_path, "--spec", str(f), "--allow-setup")
    assert code == 2 and "is refused" in capsys.readouterr().err
    assert not (tmp_path / "work").exists()


def test_cli_spec_only_says_what_cannot_be_built(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """It ended without a word before; the refusal came with the build."""
    d = full()
    d["setup"] = [{"command": "sudo make me", "cwd": ".", "why": "x"}]
    d["features"].append(
        {"id": "f9", "text": "Start.", "acceptance": ["`make run` installs what is missing"]}
    )
    told: list[str] = []

    def answer(body: dict[str, Any], _idx: int) -> Reply:
        told.append(str(body["messages"][-1]["content"]))
        return agree(told[-1]) if "Compare the draft" in told[-1] else reply(spec=d, ready=True)

    with FakeModel(answer) as fake:
        code, out = cli(fake, tmp_path, "-p", "x", "--spec-only", "--output", "json")
    data = json.loads(out)
    assert code == 0 and any("`sudo make me` is refused" in w for w in data["warnings"])
    assert any(w.startswith("f9 is a constraint now") for w in data["warnings"])
    assert [f["id"] for f in data["features"]] == ["f1", "f2"]
    assert "warning: the setup cannot run: `sudo make me`" in capsys.readouterr().err
    back = [t for t in told if "has to change" in t]
    assert len(back) == 2 and "is refused" in back[0] and "features f9" in back[0]
    assert load_spec(out).as_dict()["setup"] == d["setup"]  # it can be given with --spec


def test_cli_the_class_of_a_file_needs_the_flag(tmp_path: Path) -> None:
    f = tmp_path / "s.yaml"
    f.write_text((FIXTURES / "cli-tool.yaml").read_text().replace("private", "shareable"))
    with FakeModel([]) as fake:
        _, out = cli(fake, tmp_path, "--spec", str(f), "--spec-only")
        assert "privacy: private" in out
        _, out = cli(fake, tmp_path, "--spec", str(f), "--spec-only", "--privacy", "shareable")
        assert "privacy: shareable" in out
    assert not (tmp_path / "work").exists()


def test_cli_refusals(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    (tmp_path / "work" / "p").mkdir(parents=True)
    (tmp_path / "work" / "p" / "x").write_text("mine")
    with FakeModel([]) as fake:
        assert cli(fake, tmp_path, "-p", "x")[0] == 2
        assert "not an empty folder" in capsys.readouterr().err
        assert cli(fake, tmp_path, "--resume")[0] == 2
        assert "nothing to resume" in capsys.readouterr().err
        (tmp_path / "work" / "p" / "x").unlink()
        fake.served = ["something-else"]
        assert cli(fake, tmp_path, "-p", "x")[0] == 2
        assert "serves none" in capsys.readouterr().err
        assert not fake.bodies


def test_cli_resume(tmp_path: Path) -> None:
    root = tmp_path / "work" / "p"
    with FakeModel(lambda b, i: text("no")) as fake:
        code, out = cli(fake, tmp_path, "--spec", str(FIXTURES / "cli-tool.yaml"))
        assert code == 1 and "go on with: llm-gate new" in out
        assert "privacy: private" in (root / ".llm-gate/project.yaml").read_text()
        fake.script = CLI
        args = ("--resume", "--privacy", "shareable", "--local-only", "--output", "json")
        code, out = cli(fake, tmp_path, *args)
    assert code in (0, 3) and stages_done(root) == list(STAGES)
    # Another class is written to the project's own file.
    assert json.loads(out)["privacy"]["class"] == "shareable"
    assert "privacy: shareable" in (root / ".llm-gate/project.yaml").read_text()


RISKY = script(files(**CLI_JUDGE), files(**{"wordtool.py": CLI_BUILT + "# password\n"}))


def test_cli_says_once_and_plainly_what_was_not_reviewed(tmp_path: Path) -> None:
    root = tmp_path / "work" / "p"
    with FakeModel(RISKY) as fake:
        code, out = cli(fake, tmp_path, "--spec", str(FIXTURES / "cli-tool.yaml"))
        assert code == 3 and "[new] unreviewed" in out, out
        assert "done, not reviewed" in out and "cascade.privacy.local_only" not in out
        assert out.count("Nothing went wrong") == out.count("Not reviewed: ") == 1
        said = out[out.index("Not reviewed: ") :]
        assert "build" in said.splitlines()[0] and "normal end of a private project" in said
        assert f"git -C {root} log -p" in said
        command = f"llm-gate new {root} --resume --privacy shareable"
        assert command in said
        # and that command does what it says
        assert cli(fake, tmp_path, "--resume", "--privacy", "shareable")[0] == 0
    entry = reg.lookup(root)
    assert entry is not None and (entry.cls, entry.confirmed) == ("shareable", True)


def test_cli_local_only_is_named_as_the_reason(tmp_path: Path) -> None:
    args = ("--spec", str(FIXTURES / "cli-tool.yaml"), "--privacy", "shareable", "--local-only")
    with FakeModel(RISKY) as fake:
        code, out = cli(fake, tmp_path, *args)
    assert code == 3 and "normal end of a run with --local-only" in out, out
    assert "changes the class" not in out and "ask for a review" in out


def test_a_review_that_was_wanted_and_failed_is_not_called_normal() -> None:
    cut = {"name": "build", "status": "unreviewed", "detail": "budget: none left"}
    privacy = {"class": "shareable", "cloud_allowed": True}
    lines = not_reviewed({"privacy": privacy, "project": "/x", "stages": [cut]}, CascadeConfig())
    assert "did not happen: budget: none left" in "\n".join(lines)
    assert "normal" not in "\n".join(lines)


def test_cli_ctrl_c_in_a_local_agent_ends_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from llm_gate.agent.loop import Agent, RunResult

    stopped = RunResult("interrupted", "", 1, 0.0)
    monkeypatch.setattr(Agent, "run", lambda *_a, **_k: stopped)
    with FakeModel([]) as fake:
        code, out = cli(fake, tmp_path, "--spec", str(FIXTURES / "cli-tool.yaml"))
    assert code == 130 and "go on with" in out
    with FakeModel([]) as fake:
        code, out = cli(fake, tmp_path, "--resume", "--output", "json")
    res = json.loads(out)
    assert code == res["exit_code"] == 130 and res["status"] == "interrupted"


def test_main_asks_a_settings_function_again_for_each_round(tmp_path: Path) -> None:
    asked = []
    with FakeModel(CLI) as fake:

        def settings() -> Any:
            asked.append(1)
            s = settings_for(fake.url)
            manifest = {"manifest": str(tmp_path / "none.jsonl")}
            s.raw["cascade"] = {**s.raw["cascade"], "privacy": manifest}
            s.knowledge = {**s.knowledge, "enabled": False}
            return s

        argv = [str(tmp_path / "p"), "--spec", str(FIXTURES / "cli-tool.yaml")]
        code = main(argv, out=io.StringIO(), settings=settings, session_dir=tmp_path / "s")
        assert not fake.rag_bodies
    assert code in (0, 3) and len(asked) > 3
    assert list((tmp_path / "s").rglob("*.jsonl"))


def test_gateway_entry_point(monkeypatch: pytest.MonkeyPatch) -> None:
    from llm_gate.agent import new_cli
    from llm_gate.gateway.__main__ import main as entry

    seen: list[list[str]] = []
    monkeypatch.setattr(new_cli, "main", lambda argv: seen.append(argv) or 0)
    assert entry(["new", "x", "--resume"]) == 0 and seen == [["x", "--resume"]]


def test_shipped_defaults_are_the_code_defaults() -> None:
    assert NewConfig.from_config(agent_config()["new"]) == NewConfig()


@pytest.mark.parametrize(
    ("command", "wanted"),
    [
        ("pip install requests", True),
        ("cd api && uv add httpx", True),
        ("go get example.com/x", True),
        ("go mod tidy", True),
        ("CGO_ENABLED=0 go install ./...", True),
        ("python -m pip install x", True),
        ("npm ci", True),
        ("go version; gofmt -v 2>&1 | head; which go gofmt", False),
        ("go version", False),
        ("go build ./...", False),
        ("uv run pytest -q", False),
        ("python -m pytest", False),
        ("npm test", False),
        ("cat install.md", False),
    ],
)
def test_only_a_wish_for_packages_counts_as_a_refused_install(command: str, wanted: bool) -> None:
    from llm_gate.agent.generate import wants_install

    assert wants_install(command) is wanted


@needs_bwrap
def test_the_builders_of_a_new_project_work_contained(tmp_path: Path) -> None:
    asks = tools(("bash", {"command": "for i in 1 2; do echo n$i; done"}), *judge_calls())
    with FakeModel(script(asks, files(**{"wordtool.py": CLI_BUILT}))) as fake:
        g = generator(fake, tmp_path, spec_of("cli-tool"))
        r = stop_at(g, "build").run().data
        said = [str(m["content"]) for b in fake.bodies for m in b["messages"]]
    assert stages_done(g.root)[-1] == "judge", r
    assert any("n2" in s and "[ran contained: no network" in s for s in said)
    assert contained.trusted(g.root)
    assert "trusted" not in (g.root / ".llm-gate" / "permissions.yaml").read_text()


def test_a_build_that_read_outside_stays_local_when_resumed(tmp_path: Path) -> None:
    with FakeModel(script(tools(*judge_calls()), files(**{"wordtool.py": CLI_BUILT}))) as fake:
        g = generator(fake, tmp_path, spec_of("cli-tool"))
        g.root.mkdir(parents=True)
        g.stage_init(Stage("init"))
        write_state(g.root, {**read_state(g.root), "read_outside": ["yes"]})
        g.commit("init")
        again = generator(fake, tmp_path, spec_of("cli-tool"), confirmed=True)
        again.spec = replace(again.spec, privacy="shareable")
        r = stop_at(again, "build").run().data
    assert r["privacy"]["cloud_allowed"] is False and not again.cloud()


@pytest.mark.skipif(not sandbox.available(), reason="bubblewrap is not installed")
def test_a_build_that_fetched_says_so_and_checks_in_the_sandbox(tmp_path: Path) -> None:
    """Also the run that resumes it, and also its checks in the project itself."""
    with FakeModel(script(tools(*judge_calls()), files(**{"wordtool.py": CLI_BUILT}))) as fake:
        g = generator(fake, tmp_path, spec_of("cli-tool"))
        g.root.mkdir(parents=True)
        g.stage_init(Stage("init"))
        write_state(g.root, {**read_state(g.root), "fetched": ["yes"]})
        g.commit("init")
        again = generator(fake, tmp_path, spec_of("cli-tool"), confirmed=True)
        r = stop_at(again, "build").run().data
        (g.root / "t.py").write_text("import os\nprint(os.path.exists(os.environ['OUTSIDE']))\n")
        (g.root / "t.sh").write_text(f"OUTSIDE='{tmp_path}/secret' python3 t.py\n")
        (tmp_path / "secret").write_text("x")
        (said,) = again.checks([Check("t", "sh t.sh")])
    assert by_stage(r)["judge"] != "failed" and r["fetched"] and contained.FETCHED in r["notices"]
    assert said.output == "False", said


@pytest.mark.parametrize(
    ("command", "new"),
    [
        *((c, True) for c in ("npm install b", "pip install -q b", "uv add b", "go get x/y")),
        *((c, False) for c in ("npm ci", "npm install", "uv sync", "flutter pub get", "ls add x")),
    ],
)
def test_a_new_package_is_told_apart_from_what_is_declared(command: str, new: bool) -> None:
    assert generate.installs_new(command) is new

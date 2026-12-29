# SPDX-License-Identifier: AGPL-3.0-or-later
"""The judge of a module that llm-gate writes for the most part (:mod:`llm_gate.agent.judgekit`):
the templates, the limits of a test file, and the stage with the fake model server."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, Reply, tools
from test_add_module import PROJECT, add, make_project
from test_cascade import _env  # noqa: F401 — autouse fixture
from test_ladder import rules
from test_new_project import files, git, reply

from llm_gate.agent import generate
from llm_gate.agent import setup_run as sr
from llm_gate.agent.addmodule import AddGenerator
from llm_gate.agent.generate import NewConfig, count_tests
from llm_gate.agent.judgekit import (
    HEADER,
    Kit,
    Limits,
    Names,
    file_problems,
    importable,
    kit_for,
    live_example,
    package_name,
    run_problem,
)
from llm_gate.agent.livestart import Start, find_start
from llm_gate.agent.spec import SetupStep
from llm_gate.agent.stubs import call_stub


def venv(folder: Path, *packages: str) -> None:
    """An environment as uv leaves it, whose Python is the one of these tests."""
    site = folder / ".venv/lib/python3.12/site-packages"
    site.mkdir(parents=True)
    (folder / ".venv/bin").mkdir()
    (folder / ".venv/pyvenv.cfg").write_text("home = /usr/bin\nversion_info = 3.12.4\n")
    python = folder / ".venv/bin/python"
    python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
    python.chmod(0o755)
    for p in packages:
        name, version = p.split()
        (site / name).mkdir()
        (site / f"{name}-{version}.dist-info").mkdir()


def write(root: Path, kit: Kit, makefile: str = "acceptance/table.mk") -> None:
    for name, text in {makefile: kit.makefile, **kit.files, **kit.skeleton}.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text)


def make(root: Path, *args: str) -> tuple[int, str]:
    r = subprocess.run(
        ["make", "-f", "acceptance/table.mk", *args],
        check=False,
        cwd=root,
        capture_output=True,
        text=True,
    )
    return r.returncode, r.stdout + r.stderr


def python_kit(root: Path, *packages: str, kind: str = "cli", key: str = "") -> Kit:
    (root / "apps/table").mkdir(parents=True)
    (root / "apps/table/pyproject.toml").write_text('[project]\nname = "table"\nversion = "0"\n')
    venv(root / "apps/table", "pytest 9.0.0", *packages)
    kit = kit_for(root, "apps/table", "table", kind, key)
    assert kit is not None
    return kit


# -- the templates --------------------------------------------------------------------------------


@pytest.mark.parametrize(("kind", "key"), [("cli", ""), ("cli", "API_URL"), ("library", "")])
def test_the_targets_for_python_run(tmp_path: Path, kind: str, key: str) -> None:
    kit = python_kit(tmp_path, kind=kind, key=key)
    write(tmp_path, kit)
    code, out = make(tmp_path, "check")
    assert code == 0 and count_tests(out) == (2, 0) and "no unit tests" in out, out
    # The example of the task is itself a test that runs and fails now.
    for name in ("hello", "other"):
        (tmp_path / kit.test_file(name)).write_text(kit.example)
    code, out = make(tmp_path, "acceptance")
    assert code != 0 and count_tests(out) == (0, 2), out
    code, out = make(tmp_path, "acceptance", f"ONLY={kit.test_file('hello')}")
    assert code != 0 and count_tests(out) == (0, 1), out
    known = importable(tmp_path, "apps/table")
    assert file_problems("t.py", kit.example, Limits(), names=known, feature="hello") == []
    # The project's own pytest does not collect them.
    r = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
        check=False,
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert "no tests ran" in r.stdout, r.stdout
    (tmp_path / "apps/table/tests").mkdir()
    (tmp_path / "apps/table/tests/test_a.py").write_text("def test_a():\n    assert 0\n")
    assert make(tmp_path, "check")[0] != 0


def test_only_installed_tools_are_in_the_makefile(tmp_path: Path) -> None:
    plain = python_kit(tmp_path / "a").makefile
    assert "lint" not in plain and "format" not in plain and "black" not in plain
    more = python_kit(tmp_path / "b", "ruff 0.12.0").makefile
    assert "check: smoke unit format-check lint\n" in more and "\nformat:\n" in more
    assert plain.startswith(HEADER) and len(plain.splitlines()) < 40


def test_a_package_hides_nothing_that_is_installed(tmp_path: Path) -> None:
    venv(tmp_path / "apps/x", "rich 14.0.0")
    names = {n: package_name(tmp_path, "apps/x", n) for n in ("json", "rich", "my-tool", "class")}
    assert names == {
        "json": "json_app",
        "rich": "rich_app",
        "my-tool": "my_tool",
        "class": "class_app",
    }


@pytest.mark.parametrize(
    ("program", "manifest", "text"),
    [
        ("node", "package.json", '{"name": "table", "type": "module"}'),
        ("go", "go.mod", "module example.org/table\n\ngo 1.22\n"),
        ("cargo", "Cargo.toml", '[package]\nname = "table"\nversion = "0.1.0"\nedition = "2021"\n'),
    ],
)
def test_the_targets_for_other_languages_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, program: str, manifest: str, text: str
) -> None:
    if shutil.which(program) is None:
        pytest.skip(f"{program} is not installed")
    monkeypatch.setenv("GOCACHE", str(tmp_path / "go-cache"))
    (tmp_path / "apps/table").mkdir(parents=True)
    (tmp_path / "apps/table" / manifest).write_text(text)
    kit = kit_for(tmp_path, "apps/table", "table", "cli")
    assert kit is not None
    write(tmp_path, kit)
    code, out = make(tmp_path, "check")
    assert code == 0 and count_tests(out) == (1, 0), out
    good, broken = kit.test_file("hello"), kit.test_file("broken")
    (tmp_path / good).write_text(kit.example)
    assert file_problems(good, kit.example, Limits(), feature="hello") == []
    code, out = make(tmp_path, "acceptance", f"ONLY={good}")
    counts = count_tests(out)
    assert code != 0 and counts == (0, 1) and run_problem(out, *counts) == "", out
    (tmp_path / broken).write_text("( {")
    code, out = make(tmp_path, "acceptance", f"ONLY={broken}")
    assert code != 0 and "cannot be loaded" in run_problem(out, *count_tests(out)), out
    assert "hello" in make(tmp_path, "acceptance")[1]


def test_a_node_module_with_sources_is_imported_inside_the_test(tmp_path: Path) -> None:
    if shutil.which("node") is None:
        pytest.skip("node is not installed")
    app = tmp_path / "apps/table"
    (app / "src").mkdir(parents=True)
    (app / "package.json").write_text('{"name": "table", "type": "module"}')
    (app / "src/index.js").write_text("export const a = 1;\n")
    kit = kit_for(tmp_path, "apps/table", "table", "web")
    assert kit is not None and kit.skeleton == {}
    write(tmp_path, kit)
    (tmp_path / kit.test_file("hello")).write_text(kit.example)
    code, out = make(tmp_path, "acceptance")
    counts = count_tests(out)
    assert code != 0 and counts == (0, 1) and run_problem(out, *counts) == "", out
    (app / "src/hello.js").write_text("export const hello = (n) => `hello ${n}`;\n")
    assert make(tmp_path, "acceptance")[0] == 0


def test_no_template_where_the_runner_is_not_known(tmp_path: Path) -> None:
    app = tmp_path / "apps/a"
    app.mkdir(parents=True)
    assert kit_for(tmp_path, "apps/a", "a", "cli") is None
    (app / "pubspec.yaml").write_text("name: a\n")
    assert kit_for(tmp_path, "apps/a", "a", "mobile") is None
    (app / "package.json").write_text("{}")
    (app / "node_modules/jest").mkdir(parents=True)
    assert kit_for(tmp_path, "apps/a", "a", "web") is None
    assert kit_for(tmp_path, "apps/$(x)", "a", "cli") is None


# -- the limits -----------------------------------------------------------------------------------

GOOD = "import json\n\n\ndef test_f1_a():\n    assert json.loads('1') == 2\n"


@pytest.mark.parametrize(
    ("text", "said"),
    [
        (GOOD, ""),
        (GOOD + "# x\n" * 200, "205 lines; at most 120"),
        (GOOD + "".join(f"def test_f1_{n}(): assert 0\n" for n in range(6)), "7 tests; at most 6"),
        (
            "import pytest\n" + GOOD.replace("def ", "@pytest.mark.xfail\ndef "),
            "`xfail` leaves a test out",
        ),
        ("import pytest\npytestmark = pytest.mark.skipif(True)\n" + GOOD, "`skipif`"),
        ("from pytest import skip\n" + GOOD, "`skip` leaves"),
        ("import unittest\nunittest.main()\n" + GOOD, "a test runner of its own"),
        (GOOD + "if __name__ == '__main__':\n    test_f1_a()\n", "`__name__`"),
        ("def test_f1():\n    try:\n        x()\n    except OSError:\n        pass\n", "catches"),
        ("def h():\n    try:\n        x()\n    except Exception:\n        pass\n" + GOOD, "every"),
        ("def h():\n    try:\n        x()\n    except OSError:\n        pass\n" + GOOD, ""),
        ("import requests\n" + GOOD, "imports requests, which is not installed"),
        ("import requests\n" + GOOD, "the standard library; pytest; table"),
        ("from main import app\n" + GOOD, "talks to the service over its interface"),
        ("import sys\nsys.path.insert(0, 'api')\n" + GOOD, "it uses `sys.path`"),
        ("from .own import run\n" + GOOD, "a file of its own"),
        ("U = 'https://api.host.io/x'\n" + GOOD, "api.host.io"),
        ("U = f'http://127.0.0.1:{p}', 'http://{h}/', 'https://example.com'\n" + GOOD, ""),
        ("def main():\n    pass\n", "finds no test"),
        ("def test_other():\n    assert 0\n", "has no `f1` in it"),
        ("def test_f1(:\n", "cannot be read"),
        ("def test_f1():\n    nonlocal x\n    assert x\n", "cannot be read"),
        ("X = {'skip': 1}\ndef skip(): pass\nskip()\n" + GOOD, ""),
    ],
)
def test_the_rules_of_a_python_test(text: str, said: str) -> None:
    found = file_problems(
        "acceptance/a/test_f1.py",
        text,
        Limits(),
        names=Names(frozenset({"table"}), frozenset({"pytest"}), frozenset({"main"})),
        feature="f1",
    )
    assert bool(found) == bool(said) and said in "\n".join(found), found


@pytest.mark.parametrize(
    ("name", "text", "said"),
    [
        ("a.mjs", 'test("f1 a", () => { run({ todo: 1 }); });', ""),
        ("a.mjs", 'test.skip("f1 a", () => {});', "leaves a test out"),
        ("a.mjs", 'test("f1 a", { todo: true }, () => {});', "leaves a test out"),
        ("a.mjs", 'test("f1 a", () => { try { x(); } catch { } });', "catches"),
        ("a.mjs", 'test("f1 a", () => {});\nprocess.exit(0);', "process.exit"),
        ("a_test.go", "func Test_f1_a(t *testing.T) {\n\tt.Skip()\n}\n", "leaves a test out"),
        ("a_test.go", "func Test_f1_a(t *testing.T) {\n\tt.Fatal()\n}\n", ""),
        ("a.rs", "#[test]\n#[ignore]\nfn f1_a() {}\n", "leaves a test out"),
        ("a.rs", "#[test]\nfn f1_a() { assert!(false) }\n", ""),
    ],
)
def test_the_rules_of_other_tests(name: str, text: str, said: str) -> None:
    found = file_problems(name, text, Limits(), feature="f1")
    assert bool(found) == bool(said) and said in "\n".join(found), found


def test_a_mistake_of_the_test_is_no_failure_that_counts() -> None:
    own = "E   AttributeError: 'CompletedProcess' object has no attribute 'exit_code'\n1 failed in 0.1s"
    assert "mistake of its own" in run_problem(own, 0, 1)
    missing = "E   AttributeError: module 'table' has no attribute 'show'\n1 failed in 0.1s"
    assert run_problem(missing, 0, 1) == ""
    assert "prove nothing" in run_problem("2 passed", 2, 0)


# -- the stage ------------------------------------------------------------------------------------

F1, F2 = "acceptance/table/test_f1.py", "acceptance/table/test_f2.py"
SPEC: dict[str, Any] = {
    "summary": "prints the notes as a table",
    "module": {
        "id": "table",
        "path": "apps/table",
        "kind": "cli",
        "stack": "Python",
        "role": "prints",
    },
    "features": [
        {"id": "f1", "text": "prints a header", "acceptance": ["the first line is id title"]},
        {"id": "f2", "text": "refuses unknown options", "acceptance": ["exit code 2"]},
    ],
    "setup": [{"command": "uv init --bare", "cwd": "apps/table", "why": "the project file"}],
}
TEST = """\
# feature {id}
import subprocess
import sys


def test_{id}_works():
    r = subprocess.run([sys.executable, "-m", "table", "{id}"], capture_output=True, text=True)
    assert (r.returncode, r.stdout) == (0, "{id}\\n")
"""
BUILT = {
    "apps/table/table/__main__.py": "import sys\n\nprint(sys.argv[1])\n",
    "apps/table/tests/test_unit.py": "def test_unit():\n    assert True\n",
}
README = {"apps/table/README.md": "# table\n\n`make -f acceptance/table.mk check`\n"}


def test_of(fid: str) -> str:
    return TEST.format(id=fid)


test_of.__test__ = False  # type: ignore[attr-defined]
MARKED = (
    test_of("f2")
    .replace("import sys\n", "import sys\n\nimport pytest\n")
    .replace("def ", "@pytest.mark.xfail\ndef ")
)


def setup(step: SetupStep, root: Path, cfg: sr.SetupConfig, deadline: float) -> sr.SetupResult:
    app = root / step.cwd
    app.mkdir(parents=True)
    (app / "pyproject.toml").write_text('[project]\nname = "table"\nversion = "0"\n')
    venv(app, "pytest 9.0.0")
    return sr.SetupResult(step.command, step.cwd, "ok", 0)


def task(name: str) -> str:
    return f"Write ONE file, {name}:"


#: A worker that answered nothing is asked once more in the same job, and says nothing again.
SILENT = ("Your last reply was empty", Reply())


def script(f1: Any, f2: Any) -> Any:
    return rules(
        SILENT,
        ("You split a job into tasks", reply()),
        (task(F1), f1),
        (task(F2), f2),
        ("Build the features of a new module", files(**BUILT)),
        ("Write apps/table/README.md", files(**README)),
    )


@pytest.fixture
def judge_only(monkeypatch: pytest.MonkeyPatch) -> None:
    """The run ends well after the stage that these tests are about: no build, no README."""
    monkeypatch.setattr(generate, "STAGES", generate.STAGES[:3])


def file_of(fid: str) -> str:
    return f"acceptance/table/test_{fid}.py"


def spec_of(*ids: str) -> dict[str, Any]:
    """SPEC with a feature for each id: one run of the stage then has many cases."""
    rows = [{"id": i, "text": f"does what {i} says", "acceptance": [f"it says {i}"]} for i in ids]
    return {**SPEC, "features": rows}


def answers(**by_feature: Any) -> Any:
    """The writer of each test."""
    writers = [(task(file_of(fid)), answer) for fid, answer in by_feature.items()]
    return rules(SILENT, ("You split a job into tasks", reply()), *writers)


def one(name: str, text: str) -> Reply:
    return files(**{name: text})


def in_turn(*replies: Reply) -> Any:
    left = list(replies)
    return lambda: left.pop(0)


def run(
    fake: FakeModel, root: Path, tmp_path: Path, *argv: str, **kw: Any
) -> tuple[int, dict[str, Any]]:
    given = () if "--resume" in argv else ("--allow-setup",)
    spec = None if "--resume" in argv else SPEC
    return add(fake, root, tmp_path, *given, *argv, spec=spec, setup_runner=setup, **kw)


def tasks(fake: FakeModel) -> list[str]:
    """The first message of every worker that was asked for a test file."""
    out = []
    for b in fake.bodies:
        last = b["messages"][-1]
        if last["role"] == "user" and "Write ONE file, " in str(last["content"]):
            out.append(str(last["content"]))
    return out


def longer(fid: str, lines: int, more: str = "") -> str:
    text = test_of(fid) + more
    return text + "# more\n" * (lines - len(text.splitlines()))


def test_a_bad_file_goes_back_once_and_is_then_dropped(tmp_path: Path) -> None:
    """Whatever is wrong with it, the other features keep their tests."""
    bad = {
        "f1": (longer("f1", 168), "it has 168 lines; at most 120"),
        "f2": (MARKED, "`xfail` leaves a test out"),
        "f3": (
            test_of("f3") + "\n\nif __name__ == '__main__':\n    test_f3_works()\n",
            "`__name__`",
        ),
        "f4": ("def test_f4():\n    assert True\n", "prove nothing"),
        "f5": (test_of("f5").replace("r.returncode", "r.exit_code"), "a mistake of its own"),
        # A little too long would do, but not with another fault.
        "f6": (longer("f6", 123, "\n\nprint(__name__)\n"), "`__name__`"),
    }
    silent, look = "its writer answered nothing, twice", tools(("bash", {"command": "ls"}))
    steps = answers(
        **{fid: one(file_of(fid), text) for fid, (text, _) in bad.items()},
        f7=in_turn(Reply(), Reply()),
        f8=in_turn(one(file_of("f8"), longer("f8", 168)), Reply(), Reply()),
        f9=one(file_of("f9"), test_of("f9")),
    )

    def pick(body: dict[str, Any], n: int) -> Reply:
        first = next(str(m["content"]) for m in body["messages"] if m["role"] == "user")
        return look if task(file_of("f0")) in first else steps(body, n)  # it never comes to an end

    root, spec = make_project(tmp_path / "p"), spec_of("f0", *bad, "f7", "f8", "f9")
    with FakeModel(pick) as fake:
        code, r = add(
            fake, root, tmp_path, "--allow-setup", "--local-only", spec=spec, setup_runner=setup
        )
        asked = tasks(fake)
    assert code == 1 and r["error"].startswith("judge:"), r
    tree = Path(r["branch"]["worktree"])

    def of(fid: str) -> list[str]:
        return [t for t in asked if task(file_of(fid)) in t]

    for fid, (_, said) in bad.items():
        first, again = of(fid)
        assert "this is wrong" not in first and said in again, fid
        assert any(n.startswith("dropped (kept as ") and said in n for n in r["notices"]), fid
        assert not (tree / file_of(fid)).exists(), fid
    said_of = {fid: said for fid, (_, said) in bad.items()}
    said_of |= {"f0": "test_f0.py was not written", "f7": silent, "f8": silent}
    for fid, said in said_of.items():
        (line,) = [x for x in r["error"].splitlines() if f"feature {fid} has no accept" in x]
        why = r["error"].partition(line)[2].partition(" has no acceptance test")[0]
        assert said in line + why, (fid, r["error"])
        assert not (tree / file_of(fid)).exists(), fid
    assert (len(of("f7")), len(of("f8"))) == (2, 3)
    assert not any("; 120 asked" in n for n in r["notices"]), r["notices"]
    assert "feature f9" not in r["error"] and (tree / file_of("f9")).read_text() == test_of("f9")


@pytest.mark.usefixtures("judge_only")
def test_a_file_that_ends_well_is_taken(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    name = {fid: file_of(fid) for fid in ("f1", "f2", "f3", "f4", "f5")}
    good = {fid: test_of(fid) for fid in name}
    good |= {"f1": longer("f1", 123), "f2": longer("f2", 150)}  # they stay a little too long
    more = {
        "acceptance/table/conftest.py": "x = 1\n",
        "acceptance/table/runner.py": "x = 1\n",
        "acceptance/table.mk": "check:\n\ttrue\n",
        "apps/table/table/own.py": "x = 1\n",
    }
    steps = answers(
        f1=one(name["f1"], good["f1"]),
        f2=one(name["f2"], good["f2"]),
        f3=in_turn(one(name["f3"], longer("f3", 139)), one(name["f3"], good["f3"])),
        f4=in_turn(Reply(), one(name["f4"], good["f4"])),
        f5=files(**{name["f5"]: good["f5"], **more}),
    )
    root = make_project(tmp_path / "p")
    with FakeModel(steps) as fake:
        _, r = add(fake, root, tmp_path, "--allow-setup", spec=spec_of(*name), setup_runner=setup)
        asked = tasks(fake)
    assert r["error"] == "", r
    assert {fid: git(root, "show", f"add/table:{n}") for fid, n in name.items()} == good
    by = {fid: [t for t in asked if task(n) in t] for fid, n in name.items()}
    assert [len(x) for x in by.values()] == [2, 2, 2, 2, 1]
    assert len(r["stages"][2]["runs"]) == 9  # both jobs of a silent writer are counted
    for fid, lines in (("f1", 123), ("f2", 150)):  # it went back once in any case
        assert f"it has {lines} lines; at most 120" in by[fid][1]
        assert r["notices"].count(f"{name[fid]} has {lines} lines; 120 asked") == 1, r["notices"]
    assert by["f4"][0] == by["f4"][1]
    assert "its writer answered nothing; asked once more" in capsys.readouterr().err
    assert "def test_hello_greets_by_name" in by["f5"][0]  # the example of a module by itself
    # A worker changes its one file only.
    refused = " ".join(c["target"] for c in r["refused"] if c["stage"] == "judge")
    assert "table.mk" in refused and "conftest.py" in refused and "own.py" in refused
    names = git(root, "ls-tree", "-r", "--name-only", "add/table").split()
    assert "acceptance/table/runner.py" not in names and "apps/table/table/own.py" not in names
    assert git(root, "show", "add/table:acceptance/table.mk").startswith(HEADER)


@pytest.mark.usefixtures("judge_only")
def test_the_writer_of_a_test_reads_what_a_fitting_recipe_says_of_tests(tmp_path: Path) -> None:
    recipe = (
        "---\nname: {0}\nkind: {0}\napplies_when: {1}\ntesting: Take the {0} fixture.\n"
        "traps: [a trap]\n---\nThe body.\n"
    )
    cli = recipe.format("cli", "{stack: [python]}")
    web = recipe.format("web", "{files: ['apps/api/*']}")  # fits the project, not the module
    own = {f".llm-gate/recipes/{n}.md": x for n, x in (("cli", cli), ("web", web))}
    root = make_project(tmp_path / "p", **own)
    with FakeModel(script(one(F1, test_of("f1")), one(F2, test_of("f2")))) as fake:
        _, r = run(fake, root, tmp_path)
        jobs = tasks(fake)
    assert r["error"] == "" and {"cli", "web"} <= {x["name"] for x in r["recipes"]}, r
    assert len(jobs) == 2
    for job in jobs:
        assert "Take the cli fixture." in job and "Take the web" not in job
        assert "a trap" not in job and "The body." not in job


@pytest.mark.usefixtures("judge_only")
def test_a_stage_whose_time_is_used_up_goes_on_with_what_is_good(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = make_project(tmp_path / "p")
    real = AddGenerator.write_test

    def slow(self: AddGenerator, *args: Any) -> None:
        real(self, *args)
        self.stage_deadline = 0.0

    monkeypatch.setattr(AddGenerator, "write_test", slow)
    with FakeModel(script(one(F1, test_of("f1")), one(F2, test_of("f2")))) as fake:
        code, r = run(fake, root, tmp_path)
        assert code == 1 and "has used up its 70 minutes" in r["error"], r
        assert "2 × new.judge_review_s 300" in r["error"]
        assert "Not written or not good yet: feature f2" in r["error"] and "--resume" in r["error"]
        tree = Path(r["branch"]["worktree"])
        assert (tree / F1).read_text() == test_of("f1")
        monkeypatch.setattr(AddGenerator, "write_test", real)
        fake.bodies.clear()
        fake.script = script(one(F1, "never\n"), one(F2, test_of("f2")))
        _, r = run(fake, root, tmp_path, "--resume")
        asked = tasks(fake)
    assert r["error"] == "" and len(asked) == 1 and task(F2) in asked[0], r
    assert "judge: feature f1 … test is there, fails as it should" in capsys.readouterr().err
    assert git(root, "show", f"add/table:{F1}") == test_of("f1")


def test_the_makefile_of_somebody_else_stays(tmp_path: Path) -> None:
    root = make_project(tmp_path / "p")
    with FakeModel(script(one(F1, test_of("f1")), one(F2, "x = 1\n"))) as fake:
        code, r = run(fake, root, tmp_path)
        assert code == 1 and "feature f2 has no acceptance test" in r["error"], r
        tree = Path(r["branch"]["worktree"])
        own = "# mine\n" + (tree / "acceptance/table.mk").read_text()
        (tree / "acceptance/table.mk").write_text(own)
        (tree / F2).write_text(test_of("f2"))
        _, r = run(fake, root, tmp_path, "--resume")
    assert r["error"] == "" and any("not llm-gate's own" in n for n in r["notices"]), r
    assert git(root, "show", "add/table:acceptance/table.mk") == own


# -- the live test --------------------------------------------------------------------------------

LIVE = "acceptance/table/test_f1_live.py"
WITH_API: dict[str, Any] = {**SPEC, "module": {**SPEC["module"], "depends_on": ["api"]}}
NO_PACKAGES = {"apps/api/pyproject.toml": '[project]\nname = "api"\ndependencies = []\n'}
TALKS = """\
import json, os, sys, urllib.request

if len(sys.argv) > 1 and sys.argv[1] == "live":
    data = json.dumps({"user": "a", "password": "b"}).encode()
    with urllib.request.urlopen(os.environ["API_URL"] + "/login", data) as r:
        print(json.loads(r.read())["token"])
else:
    print(sys.argv[1])
"""


def live_test(root: Path) -> str:
    """What a worker makes of the example that it is given."""
    kit = kit_for(root, "apps/table", "table", "cli", "API_URL")
    start = find_start(root, "apps/api", "api", alone=False)
    assert kit is not None and isinstance(start, Start)
    text = live_example(kit, start.cwd, start.python(), start.javascript())
    text = text.replace('"table", "hello"', '"table", "live"').replace("hello Ada", "t1")
    return text.replace("feature hello", "feature f1").replace("test_hello", "test_f1")


def with_live(live: Any) -> Any:
    """The builders write a makefile for the judge too."""
    steps = script(one(F1, test_of("f1")), one(F2, test_of("f2")))
    build = files(
        **BUILT | {"apps/table/table/__main__.py": TALKS},
        **{"acceptance/table.mk": "check:\n\ttrue\n"},
    )
    more = rules((task(LIVE), live), ("Build the features of a new module", build))

    def pick(body: dict[str, Any], n: int) -> Reply:
        said = str(body["messages"][-1]["content"])
        mine = task(LIVE) in said or "Build the features of a new module" in said
        return more(body, n) if mine else steps(body, n)

    return pick


def with_api(fake: FakeModel, root: Path, tmp_path: Path) -> dict[str, Any]:
    return add(fake, root, tmp_path, "--allow-setup", spec=WITH_API, setup_runner=setup)[1]


@pytest.mark.usefixtures("judge_only")
def test_no_live_task_when_the_service_cannot_start_here(tmp_path: Path) -> None:
    root = make_project(tmp_path / "p")  # its api needs fastapi, which is not installed
    with FakeModel(script(one(F1, test_of("f1")), one(F2, test_of("f2")))) as fake:
        r = with_api(fake, root, tmp_path)
        asked = tasks(fake)
    assert r["error"] == "" and len(asked) == 2, r
    (note,) = [n for n in r["notices"] if n.startswith("no live test for f1")]
    assert "does not know how to start api here (fastapi, pyjwt not installed in" in note
    assert "contracts/api.yaml" in asked[0] and '"API_URL": url' in asked[0]


def test_a_whole_run_with_a_small_task_for_each_feature_and_a_live_test(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root = make_project(tmp_path / "p", **NO_PACKAGES)
    copy = make_project(tmp_path / "copy", **NO_PACKAGES)
    python_kit(copy)
    good = live_test(copy)
    with FakeModel(with_live(one(LIVE, good))) as fake:
        r = with_api(fake, root, tmp_path)
        asked, everything = tasks(fake), "\n".join(str(b["messages"]) for b in fake.bodies)
    assert r["error"] == "" and r["status"] in ("ok", "unreviewed"), r
    names = [t.split("\n")[0].split(":")[0] for t in asked]
    assert names == [task(f)[:-1] for f in (F1, F2, LIVE)]
    judge = r["stages"][2]
    assert len(judge["runs"]) == 3  # no model for the makefile, the smoke test or the program
    assert "the module's makefile" not in everything
    first, second, live = asked
    assert "prints a header" in first and "refuses unknown options" not in first
    for fact in (
        "targets of the root Makefile: check",
        "apps/table/pyproject.toml, apps/table/table/__init__.py",
        "`uv init --bare` in apps/table/",
        "(Python 3.12.4): pytest 9.0.0",
        "At most 120 lines",
        f"make -f acceptance/table.mk acceptance ONLY={F1}",
    ):
        assert fact in first, fact
    assert f"tests of other features are there ({F1})" in second
    assert "`PORT=<port> python3 server.py`" in live
    assert 'command = [sys.executable, "server.py"]' in live and 'cwd="apps/api"' in live
    assert "API_SECRET" in live and "Never imitate the service" in " ".join(live.split())
    said = capsys.readouterr().err
    assert "judge: feature f1 … test written, fails as it should" in said, said

    def shown(name: str) -> str:
        return git(root, "show", f"add/table:{name}")

    assert shown(F1) == test_of("f1") and shown("Makefile").startswith(PROJECT["Makefile"])
    # It was red before the build, and is green in `accept` against the real service.
    assert shown(LIVE) == good
    assert not [n for n in r["notices"] if "live" in n], r["notices"]
    # The builders cannot change the makefile that judges them.
    assert [c for c in r["refused"] if c["stage"] == "build" and "table.mk" in c["target"]], r
    assert shown("acceptance/table.mk").startswith(HEADER)
    assert "The unit tests go into apps/table/tests/test_*.py" in everything


@pytest.mark.usefixtures("judge_only")
@pytest.mark.parametrize("deadline", [False, True])
def test_a_dropped_live_test_is_a_notice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, deadline: bool
) -> None:
    root = make_project(tmp_path / "p", **NO_PACKAGES)
    fake_api = "# feature f1\nfrom server import H\n\n\ndef test_f1_live():\n    assert not H\n"
    if deadline:
        real = AddGenerator.write_test

        def slow(self: AddGenerator, part: Any, *args: Any) -> None:
            self.stage_deadline = 0.0 if part.live else self.stage_deadline
            real(self, part, *args)

        monkeypatch.setattr(AddGenerator, "write_test", slow)
    with FakeModel(with_live(one(LIVE, fake_api))) as fake:
        r = with_api(fake, root, tmp_path)
        asked = [t for t in tasks(fake) if task(LIVE) in t]
    assert r["error"] == "" and len(asked) == (0 if deadline else 2), r
    if not deadline:
        assert "imports server, the code of another service" in asked[1]
    assert any(n.startswith("no live test for f1: ") for n in r["notices"]), r["notices"]
    assert LIVE not in git(root, "ls-tree", "-r", "--name-only", "add/table")


def test_a_live_test_whose_service_does_not_start_is_not_taken(tmp_path: Path) -> None:
    root = make_project(tmp_path, **NO_PACKAGES)
    kit = python_kit(root)
    write(root, kit)
    broken = live_test(root).replace('"server.py"]', '"gone.py"]')
    (root / LIVE).write_text(broken)
    _, out = make(root, "acceptance", f"ONLY={LIVE}")
    assert "does not start" in run_problem(out, *count_tests(out)), out


APP = "from fastapi import FastAPI\n\napp = FastAPI()\n"
API = '[project]\nname = "api"\ndependencies = ["fastapi>=0.1", "uvicorn[standard]"]\n'


@pytest.mark.parametrize(
    ("content", "installed", "said"),
    [
        ({"api/main.py": APP, "api/pyproject.toml": API}, [], "fastapi, uvicorn not installed"),
        ({"api/main.py": APP}, ["fastapi 1"], "uvicorn not installed"),
        (
            {"api/main.py": APP, "api/pyproject.toml": API},
            ["fastapi 1", "uvicorn 1"],
            ".venv/bin/python -m uvicorn main:app --host 127.0.0.1 --port <port>",
        ),
        (
            {"api/src/shop/web.py": APP, "api/pyproject.toml": API},
            ["fastapi 1", "uvicorn 1"],
            "uvicorn shop.web:app --host 127.0.0.1 --port <port> --app-dir src",
        ),
        ({"api/main.py": "print(1)\n"}, [], "no command that starts it is known"),
        ({"Makefile": "run-api:\n\t./x --port $(PORT)\n"}, [], "PORT=<port> make run-api PORT="),
        ({"Makefile": "run-api:\n\t./x\n"}, [], "does not take the port from PORT"),
        ({"Makefile": "check:\n\ttrue\n"}, [], "no command that starts it is known"),
        ({"api/package.json": '{"scripts": {"test": "x"}}'}, [], "has no script"),
        (
            {
                "api/package.json": '{"scripts": {"start": "node a"}, "dependencies": {"express": "5"}}'
            },
            [],
            "express not installed",
        ),
    ],
)
def test_how_a_service_starts(
    tmp_path: Path, content: dict[str, str], installed: list[str], said: str
) -> None:
    (tmp_path / "api").mkdir()
    for name, text in content.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    if installed:
        venv(tmp_path / "api", *installed)
    got = find_start(tmp_path, "api", "api", alone=False)
    assert said in (got if isinstance(got, str) else got.shown()), got


def test_the_live_example_for_node_works(tmp_path: Path) -> None:
    if shutil.which("node") is None or shutil.which("npm") is None:
        pytest.skip("node is not installed")
    server = (
        'require("http").createServer((q, r) => r.end("hello Ada\\n")).listen(process.env.PORT);\n'
    )
    for name, text in {
        "api/package.json": '{"scripts": {"start": "node server.js"}}',
        "api/server.js": server,
        "apps/table/package.json": '{"name": "table", "type": "module"}',
    }.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    kit = kit_for(tmp_path, "apps/table", "table", "cli", "API_URL")
    start = find_start(tmp_path, "api", "api", alone=False)
    assert kit is not None and isinstance(start, Start), start
    write(tmp_path, kit)
    text = live_example(kit, start.cwd, start.python(), start.javascript())
    (tmp_path / kit.test_file("hello_live")).write_text(text)
    assert file_problems("a.mjs", text, Limits(), feature="hello") == []
    code, out = make(tmp_path, "acceptance")
    counts = count_tests(out)
    assert code != 0 and counts == (0, 1) and run_problem(out, *counts) == "", out
    main = "process.stdout.write(await (await fetch(process.env.API_URL)).text());\n"
    (tmp_path / "apps/table/main.mjs").write_text(main)
    code, out = make(tmp_path, "acceptance")
    assert code == 0 and count_tests(out) == (1, 0), out


# -- what the setup made already ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("made", "project", "package"),
    [
        ({}, "shopctl", "shopctl"),  # uv init --bare --name shopctl
        ({"src/shopctl/__init__.py": "def main(): print(1)\n"}, "shopctl", "shopctl"),
        ({"shopctl/__init__.py": "", "shopctl/__main__.py": "print(1)\n"}, "tool", "shopctl"),
        ({"main.py": "print('Hello from shopctl!')\n"}, "shopctl", "main"),
    ],
)
@pytest.mark.parametrize("below", ["", "shopctl/"])  # `uv init shopctl` in the module's folder
def test_the_package_is_the_one_that_the_setup_made(
    tmp_path: Path, made: dict[str, str], project: str, package: str, below: str
) -> None:
    home = tmp_path / "cli" / below
    for name, text in {"pyproject.toml": f'[project]\nname = "{project}"\n', **made}.items():
        (home / name).parent.mkdir(parents=True, exist_ok=True)
        (home / name).write_text(text)
    venv(home, "pytest 9.0.0")
    kit = kit_for(tmp_path, "cli", "cli", "cli")
    assert kit is not None and f'"-m", "{package}"' in kit.start and f'"{package}"' in kit.example
    write(tmp_path, kit, "acceptance/table.mk")
    code, out = make(tmp_path, "check")
    assert code == 0, out
    (tmp_path / kit.test_file("hello")).write_text(kit.example)
    code, out = make(tmp_path, "acceptance")
    assert code != 0 and count_tests(out) == (0, 1) and "No module named" not in out, out
    # A second look, as with --resume, finds the same.
    again = kit_for(tmp_path, "cli", "cli", "cli")
    assert again is not None and again.start == kit.start and not again.skeleton
    assert package in importable(tmp_path, "cli").own


# -- where no template fits -----------------------------------------------------------------------


def test_a_model_written_judge_keeps_the_limits_too(tmp_path: Path) -> None:
    from test_add_module import JUDGE
    from test_add_module import SPEC as MOBILE

    root = make_project(tmp_path / "p")
    live, stats = (f"acceptance/mobile/accept_{n}.py" for n in ("live", "stats"))
    extra = JUDGE[live].replace("test_f1_live_round_trip", "test_statistics")
    wrong = {**JUDGE, live: JUDGE[live] + "# more\n" * 130, stats: extra}
    with FakeModel(rules(("Prepare how the module will be judged", files(**wrong)))) as fake:
        code, r = add(fake, root, tmp_path, "--allow-setup", spec=MOBILE)
        told = "\n".join(str(b["messages"]) for b in fake.bodies)
    assert code == 1 and r["error"].startswith("judge:"), r
    assert "What is there (looked up for you" in told
    # One is too long, and nobody asked for a page of statistics.
    for name, said in ((live, "at most 120"), (stats, "for no feature of the specification")):
        dropped = [n for n in r["notices"] if n.startswith("dropped") and name in n]
        assert any(said in n for n in dropped), r["notices"]
        assert said in told


def test_the_settings() -> None:
    given = {"judge_base_s": 60, "judge_feature_s": 30, "judge_test_lines": 50}
    c = NewConfig.from_config({**given, "judge_review": False, "judge_review_s": 9})
    assert (c.judge_base_s, c.judge_feature_s, c.judge_test_lines, c.judge_tests) == (60, 30, 50, 6)
    assert (c.judge_review, c.judge_review_s) == (False, 9) and NewConfig().judge_review
    for key, bad in (("judge_feature_s", "long"), ("judge_review", "yes")):
        with pytest.raises(ValueError, match=rf"new\.{key}"):
            NewConfig.from_config({key: bad})


@pytest.mark.parametrize("name", ["test_a.py", "a.test.js", "a.rs"])
def test_a_placeholder_is_no_test_file(name: str) -> None:
    (found,) = file_problems(name, call_stub("x" * 900, name), Limits(), feature="a")
    assert "placeholder" in found and "write the whole file" in found


def test_a_rust_module_in_a_folder_with_a_space(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`cargo` ran in the root of such a project, and what was red there was green."""
    root, tests = tmp_path / "my project", "acceptance/table/tests"
    (root / "table").mkdir(parents=True)
    (root / "table/Cargo.toml").write_text('[package]\nname = "table"\nversion = "0.1.0"\n')
    cargo = tmp_path / "bin/cargo"
    cargo.parent.mkdir()
    cargo.write_text('#!/bin/sh\necho "cargo in $PWD"\nexit 1\n')
    cargo.chmod(0o755)
    monkeypatch.setenv("PATH", f"{cargo.parent}:{os.environ['PATH']}")
    kit = kit_for(root, "table", "table", "cli")
    assert kit is not None
    write(root, kit)
    code, out = make(root, "acceptance")
    assert code == 0 and "no acceptance tests in acceptance/table/" in out
    (root / tests / "test_a.rs").write_text("")
    code, out = make(root, "acceptance")
    assert code != 0 and f"cargo in {root}/acceptance/table" in out

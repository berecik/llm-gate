# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate add`` when what is red is not the module's: generators that own single files, a
cause that lies where nobody in the run may write, patches that a plan leaves out, and what is
left to do in other services."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any

import pytest
import yaml
from agent_fake import FakeModel, text, tools
from test_add_generators import MARK, Tree, script, spec_with
from test_add_lost_runs import stage
from test_add_module import (
    BUILT,
    JUDGE,
    MODULE_README,
    PROJECT,
    SERVER,
    SPEC,
    _quick_git,  # noqa: F401 — autouse fixture
    add,
    make_project,
)
from test_cascade import _env  # noqa: F401 — autouse fixture
from test_ladder import rules
from test_new_project import files, git, reply

from llm_gate.agent import add_cli, openings, owned
from llm_gate.agent.ladder import Task, left_out
from llm_gate.agent.modulespec import module_problems, parse_module
from llm_gate.agent.projectmap import inspect_project
from llm_gate.agent.spec import SpecError

WEB = "apps/web/generated"
GEN: dict[str, Any] = {"id": "codegen", "command": "python3 tools/gen.py", "owns": [WEB]}
BRIDGE = "apps/web/src/bridge.rs"
SECOND = {"id": "bridge", "command": "python3 tools/bridge.py", "owns_files": [BRIDGE]}
MEND = "but its checks still fail"
#: Red as soon as the bridge does not know what the generated folder says; as a compiler says it.
FITS = (
    "test:\n\t@cmp -s generated/a.txt src/bridge.rs || (echo 'error[E0063]: missing field'; "
    "echo '  --> src/bridge.rs:42:16'; exit 1)\n"
)


def untested(r: dict[str, Any]) -> list[str]:
    return [n for n in r["notices"] if "which belongs to the service web" in n]


def asked(fake: FakeModel, what: str) -> int:
    """How many workers were given this job; a planner is none."""
    last = [str(b["messages"][-1]["content"]) for b in fake.bodies]
    return sum(what in x and "You split a job into tasks" not in x for x in last)


# -- single files --------------------------------------------------------------------------------


def test_a_generator_may_own_single_files(tmp_path: Path) -> None:
    m = inspect_project(make_project(tmp_path / "p"))
    spec = parse_module(spec_with({**GEN, **SECOND, "owns": [WEB]}, SECOND | {"id": "b2"}), m)
    g, alone = spec.generators
    assert (g.owns, g.owns_files) == ([WEB], [BRIDGE]) and alone.owns == []
    assert g.owner_of(BRIDGE) and g.owner_of(f"{WEB}/x") and not g.owner_of(f"{BRIDGE}/x")
    assert not g.owner_of("apps/web/src/other.rs")
    assert "owns_files" not in owned.TreeGenerator("a", "b", ".", ["c"]).row()
    assert parse_module(yaml.safe_load(spec.to_yaml()), m) == spec
    # Two commands for one service are fine; for one file they are not.
    assert BRIDGE in "; ".join(module_problems(spec, m, list(PROJECT)))
    two = parse_module(spec_with(GEN, SECOND), m)
    assert module_problems(two, m, list(PROJECT)) == []


@pytest.mark.parametrize("path", ["../x.rs", "/etc/x.rs", ".git/config", "a/*.rs", "a/b/", " "])
def test_a_file_that_cannot_be_read_as_one(path: str) -> None:
    with pytest.raises(SpecError):
        owned.parse([{**SECOND, "owns_files": [path]}])


@pytest.mark.parametrize(
    "path",
    [
        *("README.md", ".env", "deploy/.ssh/x", "acceptance/mobile/a.py", ".github/x.yml"),
        *("Makefile", "apps/web/package.json", "Cargo.toml", "Cargo.lock", ".gitignore"),
        *("tests/conftest.py", "pyproject.toml", "apps/web/pnpm-lock.yaml", ".gitattributes"),
        *("apps/mobile", "apps/mobile/README.md", "apps/api/server.py", "apps"),
        *("vitest.config.ts", "tsconfig.base.json", "eslint.config.js", ".flake8", "noxfile.py"),
        *("sub/sitecustomize.py", "pytest.py", "x.pth", "build.rs", "manage.py", ".pnpmfile.cjs"),
        *(".gitlab-ci.yml", ".circleci/config.yml", "Jenkinsfile", "lefthook.yml", "Makefile.am"),
        *("CMakeLists.txt", "build.gradle.kts", "go.work", "requirements-dev.txt", "compose.yaml"),
        *("deploy/Dockerfile.prod", "docs/AGENTS.md", "\uff2dakefile", "tools/bridge.py"),
        *("vite.config.prod.ts", "tailwind.config.js", "src/setupTests.ts", "jest.setup.js"),
        *("karma.conf.js", "cypress.json", "phpunit.xml", ".oxlintrc.json", "buildspec.yml"),
        *("Taskfile.dist.yml", "gulpfile.js", "Gruntfile.js", "meson.build", "BUILD", "WORKSPACE"),
        *("configure", "ios/Podfile", "fastlane/Fastfile", "artisan", "Procfile", "uv.toml"),
        *("Pipfile", "pylintrc", "sub/AGENTS.override.md", "copilot-instructions.md"),
    ],
)
def test_files_that_no_command_may_own(tmp_path: Path, path: str) -> None:
    m = inspect_project(make_project(tmp_path / "p"))
    data = {**SPEC, "generators": [{**SECOND, "owns_files": [path]}]}
    assert path in "; ".join(module_problems(parse_module(data, m), m, list(PROJECT)))


def test_a_generator_owns_no_script_that_one_of_them_runs(tmp_path: Path) -> None:
    m = inspect_project(make_project(tmp_path / "p"))
    other = {"id": "o", "command": "python3 tools/o.py", "check": "sh ci/see.sh", "owns": ["gen"]}
    for more in (
        {"owns_files": ["tools/o.py"]},
        {"owns": ["tools"]},
        {"owns_files": ["ci/see.sh"]},
    ):
        spec = parse_module(spec_with({"id": "a", "command": "python3 a.py", **more}, other), m)
        assert "the generator o's command runs" in "; ".join(
            module_problems(spec, m, list(PROJECT))
        )


def test_the_person_is_warned_about_scripts_and_tests() -> None:
    assert owned.steering(["src/a.rs", "docs/x.json"]) == ""
    for name in ("deploy/run.sh", "tests/test_a.py", "src/a.test.ts", "bin/start"):
        assert name in owned.steering([name])


def test_what_is_at_the_place_of_a_file_counts(tmp_path: Path) -> None:
    root = make_project(tmp_path / "p")
    (root / "link.rs").symlink_to(tmp_path / "away.rs")
    (root / "sub" / ".git").mkdir(parents=True)
    said = {
        "link.rs": "goes through a link",
        "sub/a.rs": "in another repository",
        "apps/web": "is a folder",
        "apps/web/new.rs": "",
        "apps/web/src/api.ts": "",
    }
    for path, why in said.items():
        got = owned.file_problem(root, path)
        assert why in got and bool(got) == bool(why), (path, got)


@pytest.mark.parametrize(
    ("more", "said"),
    [
        ({".llm-gate/protected.yaml": f"never: [{BRIDGE}]\n"}, "protected.yaml"),
        ({".llm-gate/permissions.yaml": f"deny: {{write: [{BRIDGE}]}}\n"}, "permission rules"),
    ],
)
def test_a_file_the_owner_closed_stays_closed(
    tmp_path: Path, more: dict[str, str], said: str
) -> None:
    root = make_project(tmp_path / "p", **more)
    with FakeModel([]) as fake:
        code, r = add(fake, root, tmp_path, "--plan-only", spec=spec_with(SECOND))
    assert code == 2 and said in r["error"] and BRIDGE in r["error"], r


def test_the_person_reads_which_files() -> None:
    (g,) = owned.parse([SECOND])
    said = "\n".join(owned.shown(g, "apps/mobile", sandbox=True))
    assert f"replace each of these single files as a whole: {BRIDGE}" in said
    assert "rewrite everything in the new module's folder apps/mobile/" in said


def run(
    tmp_path: Path, write: Any, *gens: dict[str, Any], fake_script: Any = None, **more: str
) -> tuple[Path, dict[str, Any], FakeModel]:
    root = make_project(tmp_path / "p", **more)
    argv = ("--allow-setup", "--allow-generators", "all")
    with FakeModel(fake_script or script()) as fake:
        spec = spec_with(*(gens or (GEN,)))
        _, r = add(fake, root, tmp_path, *argv, spec=spec, tree_runner=Tree(write))
    return root, r, fake


START = {f"{WEB}/a.txt": "old\n", BRIDGE: "old\n", "apps/web/Makefile": FITS}


def test_a_second_generator_in_the_same_service_keeps_it_whole(tmp_path: Path) -> None:
    def write(root: Path, n: int) -> None:
        # The odd calls are the first command, the even ones the second.
        (root / (f"{WEB}/a.txt" if n % 2 else BRIDGE)).write_text(f"{MARK}new\n")

    root, r, _ = run(tmp_path, write, GEN, SECOND, **START)
    assert r["error"] == "" and untested(r) == [], r  # its tests ran, and are green
    assert git(root, "show", f"add/mobile:{BRIDGE}").endswith("new\n")
    assert [g["id"] for g in r["generators"]] == ["codegen", "bridge"]


@pytest.mark.parametrize("how", ["beside", "link", "folder", "mode"])
def test_only_that_file_and_only_as_a_file(tmp_path: Path, how: str) -> None:
    def write(root: Path, _n: int) -> None:
        p = root / BRIDGE
        if how == "beside":
            p.with_name("api.ts").write_text("x\n")
        elif how == "mode":
            p.chmod(0o755)
        else:
            p.unlink()
            p.symlink_to("api.ts") if how == "link" else p.mkdir()

    _, r, _ = run(tmp_path, write, SECOND, **START)
    assert stage(r, "setup")["status"] == "failed", r
    assert ("api.ts" if how == "beside" else BRIDGE) in r["error"]
    at = Path(r["branch"]["worktree"])
    assert (at / BRIDGE).read_text() == "old\n" and not (at / BRIDGE).is_symlink()
    assert not (at / BRIDGE).stat().st_mode & 0o111
    assert (at / "apps/web/src/api.ts").read_text() == PROJECT["apps/web/src/api.ts"]


# -- which files a check blames ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("output", "found"),
    [
        ("error[E0063]: missing field\n  --> src/a.rs:4275:16\n   |\n", ["src/a.rs"]),
        ("warning: unused\n  --> src/w.rs:1:1\nerror: x\n --> src/a.rs:1:2\n", ["src/a.rs"]),
        ("src/a.ts(3,4): error TS2741: Property 'x' is missing", ["src/a.ts"]),
        ("src/a.ts:3:4: warning: old\nsrc/b.c:3:4: error: no", ["src/b.c"]),
        ("FAILED tests/test_a.py::test_x - assert 1 == 2", ["tests/test_a.py"]),
        (" FAIL  src/a.test.tsx > shows it\n ❯ src/a.test.tsx:3:5\n", ["src/a.test.tsx"]),
        ("\x1b[31m FAIL \x1b[0m src/a.test.tsx [ src/a.test.tsx ]", ["src/a.test.tsx"]),
        ('  File "app/models.py", line 3, in f', ["app/models.py"]),
        ("make: *** [Makefile:2: test] Error 1\nit is red: see README.md\nat 12:30:10", []),
    ],
)
def test_the_places_in_the_output_of_a_check(output: str, found: list[str]) -> None:
    assert openings.named_places(output) == found


def test_a_name_is_found_or_nothing_is_said(tmp_path: Path) -> None:
    have = ["front/core/src/a.rs", "front/x/b.rs", "front/y/b.rs"]
    for n in have:
        (tmp_path / n).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / n).write_text("")

    def of(*places: str, cwd: str = "front") -> list[str]:
        out = "\n".join(f"error: x\n --> {p}:1:1" for p in places)
        return openings.blamed(out, cwd, tmp_path, have)

    assert of("src/a.rs", cwd="front/core") == have[:1] == of("front/core/src/a.rs")
    assert of("src/a.rs") == have[:1]  # a workspace: only one ends like this
    assert of("b.rs") == [] and of("src/a.rs", "gone.rs") == []  # it cannot be told
    assert of("src/a.rs", "/usr/lib/x.rs", "node_modules/y/z.rs") == have[:1]
    assert of(str(tmp_path / have[1])) == have[1:2]


def test_the_words_of_a_worker_and_the_entry() -> None:
    said = f"I looked.\n{openings.NOT_OPEN_FORM}\n- NOT OPEN: `a/b.py` — it has no route\nNOT OPEN: c.py"
    assert openings.not_open(said) == [("<file>", "<what has to change in it, and why>")] + [
        ("a/b.py", "it has no route"),
        ("c.py", ""),
    ]
    pid, entry = openings.patch_entry(["p1", "p3"], ["a: b.py"], "api", "it's", "why")
    assert pid == "p2" and yaml.safe_load(entry)[0]["files"] == ["a: b.py"]


# -- nobody may write there ----------------------------------------------------------------------


def later(new: str = "new\n") -> Any:
    """The generator changes its folder only after the build."""

    def write(root: Path, n: int) -> None:
        (root / WEB / "a.txt").write_text("old\n" if n == 1 else new)

    return write


def test_no_agent_is_asked_about_a_file_that_is_closed(tmp_path: Path) -> None:
    root, r, fake = run(tmp_path, later(), **START)
    error = r["error"]
    assert stage(r, "accept")["status"] == "failed" and not asked(fake, MEND), r
    assert f"The cause is in {BRIDGE}" in error and "`make test (in apps/web/)`" in error
    assert f"owns_files: [{BRIDGE}]" in error and str(tmp_path / "spec.yaml") in error
    assert "service: web" in error and "id: p1" in error
    # The command is whole: with the entry in the file, it goes on and gets through.
    command = error.rpartition("its id): ")[2].splitlines()[0]
    argv = shlex.split(command)
    assert argv[:3] == ["llm-gate", "add", str(root)] and "--resume" in argv
    assert argv[argv.index("--allow-patches") + 1] == "p1"
    assert "--allow-generators" not in argv and "--allow-setup" not in argv
    entry = yaml.safe_load("- id: p1" + error.partition("- id: p1")[2].partition("\nThen run")[0])
    spec = {**spec_with(GEN), "patches": entry}
    with FakeModel(script(None, (MEND, files(**{BRIDGE: "new\n"})))) as fake:
        given = [a for a in argv[3:] if a != "--spec" and a != str(tmp_path / "spec.yaml")]
        _, r = add(fake, root, tmp_path, *given, spec=spec, tree_runner=Tree(lambda *_: None))
        assert asked(fake, MEND) == 1
    assert r["error"] == "", r
    assert git(root, "show", f"add/mobile:{BRIDGE}") == "new\n"


def test_a_generator_that_is_added_after_the_stop_runs(tmp_path: Path) -> None:
    root, r, _ = run(tmp_path, later(), **START)
    assert r["error"]

    late = {**SECOND, "when": "after_build"}

    def write(at: Path, _n: int) -> None:
        name = BRIDGE if tree.calls[-1][0] == late["command"] else f"{WEB}/a.txt"
        (at / name).write_text("new\n")

    tree = Tree(write)
    with FakeModel(script()) as fake:
        argv = ("--resume", "--allow-generators", "bridge")
        _, r = add(fake, root, tmp_path, *argv, spec=spec_with(GEN, late), tree_runner=tree)
        assert not asked(fake, MEND)
    # What did not change keeps its word, and the new id is approved by its flag.
    assert r["error"] == "" and [g["status"] for g in r["generators"]] == ["approved"] * 2, r
    assert git(root, "show", f"add/mobile:{BRIDGE}") == "new\n"


def api(smoke: str) -> dict[str, str]:
    return {
        "apps/api/Makefile": f"smoke:\n\t@{smoke}\n",
        "apps/api/routes.py": "ROUTES = []\n",
        "apps/api/test_try.py": "x = 1\n",
    }


def with_patch(
    tmp_path: Path, said: str, mend: Any, raw: dict[str, Any] | None = None
) -> tuple[dict[str, Any], FakeModel]:
    # Green until the client is built.
    word = "! grep -q 'def notes' ../mobile/client.py 2>/dev/null"
    smoke = f"{word} || (echo '{said}'; exit 1)"
    root = make_project(tmp_path / "p", **api(smoke))
    built = {"apps/mobile/client.py": BUILT, "apps/api/server.py": SERVER.replace('""', '"app"')}
    turns = rules(
        ("You split a job into tasks", reply()),
        (MEND, mend),
        *_steps(built),
    )
    argv = ("--allow-setup", "--allow-patches", "all", "--allow", "bash:make smoke")
    with FakeModel(turns) as fake:
        _, r = add(fake, root, tmp_path, *argv, spec=SPEC, raw=raw)
    return r, fake


def _steps(built: dict[str, str]) -> list[Any]:
    return [
        ("Prepare how the module will be judged", files(**JUDGE)),
        ("Build the features of a new module", files(**built)),
        ("Write apps/mobile/README.md", files(**{"apps/mobile/README.md": MODULE_README})),
    ]


def test_the_word_of_a_worker_ends_the_mending(tmp_path: Path) -> None:
    claim = "NOT OPEN: apps/api/routes.py — it has no route for the notes"
    r, fake = with_patch(tmp_path, "404 for /notes", text(f"I looked.\n{claim}"))
    assert stage(r, "accept")["status"] == "failed", r
    assert asked(fake, MEND) == 1  # one round
    assert "The cause is in apps/api/routes.py" in r["error"]
    assert "change: it has no route for the notes" in r["error"] and "id: p2" in r["error"]
    assert "--allow-patches p2" in r["error"] and "'bash:make smoke'" in r["error"]
    said = [str(b["messages"][-1]["content"]) for b in fake.bodies]
    (prompt,) = [x for x in said if MEND in x and "You split a job" not in x]
    assert "What is open to you:\n- everything in apps/mobile/" in prompt
    assert "the files of the approved changes: apps/api/server.py" in prompt


def test_a_word_about_an_open_or_missing_file_ends_nothing(tmp_path: Path) -> None:
    named = ("apps/api/server.py", "apps/api/gone.py", "acceptance/mobile.mk")
    r, _ = with_patch(tmp_path, "404", text("\n".join(f"NOT OPEN: {f} — no" for f in named)))
    assert "The cause is in" not in r["error"] and r["error"], r
    assert "entry under `patches` in" in r["error"]  # it is said that one may be missing


def test_a_compiler_names_the_cause_and_a_failed_test_does_not(tmp_path: Path) -> None:
    r, fake = with_patch(tmp_path / "a", "routes.py:1:1: error: no notes", text("no"))
    assert not asked(fake, MEND) and "The cause is in apps/api/routes.py" in r["error"], r
    r, fake = with_patch(tmp_path / "b", "FAILED test_try.py::test_a - 404", text("no"))
    assert asked(fake, MEND) and "The cause is in" not in r["error"], r


# -- what a plan leaves out ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("words", "left"),
    [
        ("Change a/b.rs so that it fits.", False),
        ("The policy (a/b.rs) is left to llm-gate because cargo is not allowed.", True),
        ("Do not touch a/b.rs.", True),
        ("Do not touch a/b.rs. Later: extend a/b.rs", False),
        ("Change a/b.rsx and x/a/b.rs", True),
        ("Build it.", True),
    ],
)
def test_which_patches_a_plan_has(words: str, left: bool) -> None:
    must = [Task("p3", "the approved change p3", "x", files=["a/b.rs"])]
    assert bool(left_out(must, [Task("t1", "t", words)])) is left
    assert left_out(must, [Task("t1", "t", words, files=["./a/b.rs"])]) == []


def split_answer(*ids: str) -> Any:
    rows = [{"id": i, "title": f"part {i}", "instruction": f"DO-{i}"} for i in ids]
    return text(json.dumps({"verdict": "split", "tasks": rows}))


def test_a_patch_the_planner_leaves_out_is_a_task(tmp_path: Path) -> None:
    root = make_project(tmp_path / "p")
    # A task that is done already, and one for the app: no word about the patch.
    plan = split_answer("t0", "t1")
    patched = SERVER.replace('ALLOWED = ""', 'ALLOWED = "app"')
    first = _steps({"apps/mobile/client.py": BUILT})
    turns = rules(
        ("no task makes these changes", plan),
        ("You split a job into tasks", plan),
        first[0],
        ("allow the origin of the app\nIn: apps/api", files(**{"apps/api/server.py": patched})),
        ("DO-t0", text("It is there.")),
        ("DO-t1", files(**{"apps/mobile/client.py": BUILT})),
        first[2],
    )
    with FakeModel(turns) as fake:
        argv = ("--allow-setup", "--allow-patches", "p1")
        _, r = add(fake, root, tmp_path, *argv, spec=SPEC)
        assert asked(fake, "no task makes these changes") == 1
    assert r["error"] == "" and r["patches"][0]["status"] == "applied", r
    assert any("the plan left out the approved change p1" in n for n in r["notices"])


# -- afterwards ----------------------------------------------------------------------------------


def test_what_is_left_in_another_service_is_a_command(tmp_path: Path) -> None:
    more = {"Makefile": "check:\n\ttrue\ntest-web:\n\ttrue\n"}
    root, r, _ = run(tmp_path, later(), **{**START, "apps/web/Makefile": "", **more})
    assert r["error"] == "", r
    (n,) = untested(r)
    assert "--allow 'bash:make test-web'" in n and "were not run" in n
    (row,) = r["follow_ups"]
    argv = shlex.split(row["command"])
    assert argv[:4] == ["llm-gate", "code", "-C", str(root)] and row["service"] == "web"
    task = argv[argv.index("-p") + 1]
    assert f"the generated code of web changed with module mobile: {WEB}/" in task
    assert "`make test-web`" in task and "do not change generated folders" in task
    assert argv[argv.index("--allow") + 1] == "bash:make test-web"
    said: list[str] = []
    add_cli.summary({**r, "resume": ""}, said.append)
    assert any("for the tests of web: llm-gate code" in x for x in said)


@pytest.mark.parametrize("offered", [False, True])
def test_the_plan_says_so_before(tmp_path: Path, offered: bool) -> None:
    root = make_project(tmp_path / "p", **{"apps/web/src/a.test.ts": "x\n"})
    spec = spec_with(GEN)
    if offered:
        spec["patches"] = [
            {**SPEC["patches"][0], "service": "web", "files": ["apps/web/src/a.test.ts"]}
        ]
    with FakeModel([]) as fake:
        _, r = add(fake, root, tmp_path, "--plan-only", spec=spec)
    assert any("expect a follow-up" in n for n in r["notices"]) is not offered, r


# -- going on ------------------------------------------------------------------------------------


def stopped(tmp_path: Path, root: Path, *argv: str) -> dict[str, Any]:
    with FakeModel([]) as fake:
        _, r = add(fake, root, tmp_path, "--allow-setup", *argv, spec=SPEC)
    assert r["error"].startswith("judge:"), r
    return dict(r)


def test_the_command_to_go_on_is_whole(tmp_path: Path) -> None:
    root = make_project(tmp_path / "p")
    given = ("--allow-patches", "p1", "--branch", "x/notes", "--local-only", "--deep-model", "")
    argv = shlex.split(stopped(tmp_path, root, *given)["resume"])
    assert argv[:6] == ["llm-gate", "add", str(root), "--resume", "--branch", "x/notes"]
    args = add_cli.parser().parse_args(argv[2:])
    # The word on patches and commands is kept in the state, so no flag says it again.
    assert args.spec == tmp_path / "spec.yaml" and args.allow_patches == ""
    assert args.local_only and not args.allow_setup and args.deep_model == "" and not args.apply


def test_the_file_takes_the_place_of_the_kept_one(tmp_path: Path) -> None:
    root = make_project(tmp_path / "p")
    stopped(tmp_path, root)
    with FakeModel([]) as fake:
        _, r = add(fake, root, tmp_path, "--resume", spec={**SPEC, "summary": "another summary"})
    assert r["error"].startswith("judge:"), r
    assert "another summary" in git(root, "show", "add/mobile:.llm-gate/modules/mobile.yaml")


def test_a_file_that_cannot_take_the_place_of_the_kept_one(tmp_path: Path) -> None:
    root = make_project(tmp_path / "p")
    p = Path(stopped(tmp_path, root)["branch"]["worktree"]) / ".llm-gate/modules/mobile.yaml"
    new = {**SPEC, "summary": "another summary"}

    def refused(spec: dict[str, Any], said: str) -> str:
        with FakeModel([]) as fake:
            code, r = add(fake, root, tmp_path, "--resume", spec=spec)
            assert not fake.bodies
        assert code == 2 and said in r["error"], r
        return str(r["error"])

    refused({**new, "module": {**SPEC["module"], "id": "other"}}, "cannot change")
    p.write_text(p.read_text().replace("notes on the phone", "edited on the branch"))
    refused(new, "two specifications differ")
    with FakeModel([]) as fake:
        add(fake, root, tmp_path, "--resume")  # commits the edit
    error = refused(SPEC, "without --spec")
    assert "edited on the branch" in p.read_text()
    assert str(p) in error and str(tmp_path / "spec.yaml") in error and "copy it over" in error


def test_a_change_that_does_not_help_keeps_the_word(tmp_path: Path) -> None:
    claim = "NOT OPEN: apps/api/routes.py — no route"
    more = tools(("write", {"path": "apps/mobile/note.txt", "content": "x\n"}), text=claim)
    r, fake = with_patch(tmp_path, "404", more)
    assert r["error"] and "`patches` in" in r["error"], r
    assert asked(fake, MEND) == 1

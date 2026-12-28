# SPDX-License-Identifier: AGPL-3.0-or-later
"""The one form that the command of a generator may have, and that it runs the script which the
person had: named from the project's root, tracked at the commit of the run, and unchanged."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from agent_fake import FakeModel
from test_add_generators import GEN, Tree, names, script, spec_with
from test_add_module import (
    BUILT,
    JUDGE,
    MODULE_README,
    SPEC,
    _quick_git,  # noqa: F401 — autouse fixture
    add,
    make_project,
)
from test_add_resume import editor, failing, go, in_setup
from test_cascade import _env  # noqa: F401 — autouse fixture
from test_ladder import rules
from test_new_project import files, git, reply

from llm_gate.agent import owned, starts
from llm_gate.agent import recipes as rec
from llm_gate.agent.addmodule import AddGenerator
from llm_gate.agent.modulespec import agents_write, generator_problems, parse_module
from llm_gate.agent.projectmap import inspect_project
from llm_gate.agent.spec import SetupStep
from llm_gate.agent.words import GENERATOR, act_of

API = "apps/api/server.py"
ALL = ("--allow-setup", "--allow-generators", "all")
PLACES = {
    "apps/mobile": "is in apps/mobile/, which agents write",
    "acceptance/mobile": "belongs to the module's tests",
    "acceptance/mobile.mk": "belongs to the module's tests",
    "contracts/new.yaml": "is a contract that an agent writes",
}
TRACKED = {
    **dict.fromkeys(("tools/x.sh", "tools/y.js", "tools/run", "backend/manage.py"), "x"),
    **dict.fromkeys(("Makefile", "package.json", "Cargo.toml", "cmd/gen/main.go"), ""),
}
#: Folder | line. Each could start what agents of the run wrote, or nobody can tell.
REFUSED = """\
|python3 -m apps.mobile.gen
|env PYTHONPATH=apps python3 -m mobile
|coverage run -m apps.mobile.gen
|pytest
|PYTHONWARNINGS=error::apps.mobile.x.W python3 tools/gen.py
|PYTHONBREAKPOINT=apps.mobile.x python3 tools/gen.py
|PYTHONUSERBASE=apps/mobile python3 tools/gen.py
|PYTHONINSPECT=1 python3 tools/gen.py
|PYTHONPYCACHEPREFIX=apps/mobile/pc python3 tools/gen.py
|DJANGO_SETTINGS_MODULE=apps.mobile.settings python3 tools/gen.py
|pip install -e apps/mobile
|uv pip install apps/mobile
|UV_CONFIG_FILE=apps/mobile/uv.toml uv run gen
|UV_PROJECT_ENVIRONMENT=apps/mobile/venv uv run gen
|UV_WITH=./apps/mobile uv run gen
|PIP_REQUIREMENT=apps/mobile/r.txt pip install
|node apps/mobile
|tsx --tsconfig apps/mobile/tsconfig.json tools/y.js
|deno run --config=apps/mobile/deno.json tools/y.js
|bun run --filter mobile gen
|npx vite build apps/mobile
|NPM_CONFIG_PREFIX=apps/mobile npm run gen
|npm_config_workspace=mobile npm run gen
|npm_config_workspaces=true npm run gen
|INIT_CWD=apps/mobile npm run gen
|npm run gen -w=apps/mobile
|pnpm run gen --filter mobile
|yarn workspaces foreach run gen
|make gen
|MAKEFILES=acceptance/mobile.mk make gen
|CC=apps/mobile/x make gen
|cmake -P apps/mobile/x
|cargo run -p mobile
|CARGO_BUILD_RUSTC_WRAPPER=apps/mobile/x cargo run
|go run ./...
|GOFLAGS=-toolexec=x go run ./cmd/gen
|GOENV=apps/mobile/env go run ./cmd/gen
|dart run build_runner build
apps/mobile|flutter pub run build_runner build
apps/mobile|flutter_rust_bridge_codegen generate
|fvm flutter pub run mobile:gen
|bash --rcfile apps/mobile/rc -i -c true
|HOME=apps/mobile bash -ic true
|ZDOTDIR=apps/mobile zsh -c true
|XDG_CONFIG_HOME=apps/mobile git status
|xargs -a apps/mobile/cmds env
|fish apps/mobile/gen
|bash5 apps/mobile/gen
|pwsh -File apps/mobile/gen.ps1
|sudo -u x sh apps/mobile/x
|watch sh apps/mobile/x
|flock l sh apps/mobile/x
|parallel sh ::: apps/mobile/x
|strace sh apps/mobile/x
|taskset 1 apps/mobile/gen
|direnv exec . apps/mobile/gen
|systemd-run --user apps/mobile/gen
|git -c alias.x='!sh apps/mobile/gen' x
|GIT_SSH=x git fetch
|docker run -v .:/w x sh /w/apps/mobile/gen
|find apps/mobile -execdir sh {} ;
|tar --use-compress-program=apps/mobile/gen -xf x
|rsync -e apps/mobile/gen a b
|sed -f apps/mobile/x.sed -i y
|protoc --plugin=protoc-gen-x=apps/mobile/gen x.proto
|buf generate --template apps/mobile/buf.gen.yaml
apps/mobile|sqlc generate
|lua5.4 apps/mobile/gen
|php8.3 apps/mobile/gen
|ruby3.2 apps/mobile/gen
|perl5.38 apps/mobile/gen
|node22 apps/mobile/gen
|bundle exec rake -f apps/mobile/r
|rake -r ./apps/mobile/x gen
|just --set x y gen
|task mobile:gen
|./gradlew gen
|gradle -p apps/mobile gen
|mvn -f apps/mobile/pom.xml
|bazel run //apps/mobile:gen
|java -cp apps gen
|CLASSPATH=apps java mobile.Gen
|perl -MX tools/x.sh
|ruby -rx tools/x.sh
|php -z apps/mobile/x tools/x.sh
|awk -f tools/x.sh -v x=y
|gawk -itools/x -f tools/x.sh
|tools/run apps/mobile/gen
|./tools/run
|~/x
|.venv/bin/python apps/mobile/gen
|/usr/bin/python3 apps/mobile/gen
|//proc/self/cwd/apps/mobile/gen
|/./proc/self/cwd/apps/mobile/gen
|/usr/../proc/self/cwd/apps/mobile/gen
|sh //proc/self/cwd/apps/mobile/gen
|.venv/bin/../../apps/mobile/gen
|node_modules/x
|uvx --from apps/mobile gen
|PYTHONPATH=:apps/mobile python3 tools/gen.py
|.venv/bin/acme gen
|weird gen -o apps/mobile/client.ts
|oapi-codegen -o apps/mobile/api.gen.go a.yaml
|npx openapi-typescript contracts/a.yaml -o apps/mobile/api.ts
apps/mobile|dart run build_runner build --delete-conflicting-outputs
|protoc --python_out=apps/mobile proto/x.proto
|python3 -m runpy apps/mobile/gen
|python3 apps/mobile
|python3 -X importtime apps/mobile/gen
|python3 -- apps/mobile/gen.py
|python3 ./a/../apps/mobile/gen.py
|python3 Apps/Mobile/gen.py
|python3 -
apps/mobile|python3 ../../tools/gen.py
apps/mobile|bash ../../tools/x.sh
|node --test-reporter ./apps/mobile/x tools/y.js
|node -r=./apps/mobile/x.js tools/y.js
|node tools
|bash -c 'cat apps/mobile/x > tools/gen.py; python3 tools/gen.py'
|bash -ic true
|go generate example.com/shop/...
|cargo build
|xargs -a apps/mobile/args npx
|python3 tools/gen.py > apps/mobile/x
|python3 tools/gen.py && sh apps/mobile/x
|python3 tools/gen.py $(sh apps/mobile/x)
|python3 tools/gen.py <(sh apps/mobile/x)
|python3 tools/gen.py ${X:-x}
|'python3' tools/gen.py
|python3 'tools/gen.py'
|python3 $X
|sh
|sh gen.sh
|gen.sh
|python3.12 tools/gen.py
|Python3 Tools/Gen.py
|sh apps/mobile
|python3 acceptance/mobile/gen.py
|sh acceptance/mobile.mk
|python3 contracts/new.yaml
|python3 -c 'x'
|python3 -m tools.gen
|node -e x
"""
#: Folder, line, and what is started; ROOT = the worktree.
ACCEPTED = [
    (".", "python3 tools/gen.py", "python3 ROOT/tools/gen.py"),
    (".", "python tools/gen.py --all", "python ROOT/tools/gen.py --all"),
    (".", "sh tools/x.sh apps/mobile/x.sh", "sh ROOT/tools/x.sh apps/mobile/x.sh"),
    (".", "bash ./tools//x.sh", "bash ROOT/tools/x.sh"),
    (".", "node tools/y.js -o apps/mobile/a.ts", "node ROOT/tools/y.js -o apps/mobile/a.ts"),
    (".", "./tools/start --all", "ROOT/tools/start --all"),
    (".", "tools/start", "ROOT/tools/start"),
    ("apps/mobile", "sh tools/x.sh 'a  b' \"$PWD\" *.x", "sh ROOT/tools/x.sh 'a  b' \"$PWD\" *.x"),
    ("backend", "python backend/manage.py migrate a", "python ROOT/backend/manage.py migrate a"),
    (".", "sh tools/x.sh 'a && b; $(c)' -c", "sh ROOT/tools/x.sh 'a && b; $(c)' -c"),
]


def commit(root: Path) -> None:
    git(root, "add", "-A")
    git(root, "-c", "user.name=a", "-c", "user.email=a@example.org", "commit", "-qm", "x")


_ONCE: list[owned.Tracked] = []


@pytest.fixture
def tracked(tmp_path_factory: pytest.TempPathFactory) -> owned.Tracked:
    """One project for all of them; git has its identity from a fixture of each test."""
    if _ONCE:
        return _ONCE[0]
    root = make_project(tmp_path_factory.mktemp("starts") / "p", **TRACKED)
    start = root / "tools/start"
    start.write_text("#!/bin/sh\n")
    start.chmod(0o755)
    (root / "tools/link.sh").symlink_to("x.sh")
    (root / "linked").symlink_to("tools")
    commit(root)
    (root / "tools/late.sh").write_text("added, and in no commit")
    git(root, "add", "tools/late.sh")
    _ONCE.append(owned.Tracked(root, "HEAD"))
    return _ONCE[0]


def why(tracked: owned.Tracked, command: str, cwd: str = ".") -> str:
    step = SetupStep(command, cwd)
    return owned.agents_code(step, PLACES) or tracked.missing(step)


@pytest.mark.parametrize("row", REFUSED.splitlines())
def test_every_other_line_is_refused(tracked: owned.Tracked, row: str) -> None:
    cwd, _, command = row.partition("|")
    said = why(tracked, command, cwd or ".")
    assert said
    if owned.script_of(command):
        assert "which" in said or "A generator must be code that you have already" in said
    else:
        assert "Put the command in a script, commit it, and name the script" in said
        assert said.endswith(f"The script's line: {command}")


@pytest.mark.parametrize(("cwd", "command", "line"), ACCEPTED)
def test_a_script_of_the_person_is_started_by_its_place(
    tracked: owned.Tracked, cwd: str, command: str, line: str
) -> None:
    assert why(tracked, command, cwd) == ""
    assert starts.read(command).line(tracked.root) == line.replace("ROOT", str(tracked.root))


@pytest.mark.parametrize(
    ("command", "cwd", "said"),
    [
        ("sh tools/none.sh", ".", "git does not track"),
        ("sh tools/late.sh", ".", "git does not track"),
        ("sh tools/link.sh", ".", "git does not track"),
        ("sh linked/x.sh", ".", "git does not track"),
        ("sh tools", ".", "git does not track"),
        ("./tools/run", ".", "not executable in git"),
        ("sh tools/x.sh", "linked", "goes through a link"),
        ("sh tools/x.sh", "linked/sub", "goes through a link"),
    ],
)
def test_the_script_is_a_plain_file_of_the_commit(
    tracked: owned.Tracked, command: str, cwd: str, said: str
) -> None:
    assert said in why(tracked, command, cwd)


def test_a_link_of_today_counts_as_well(tmp_path: Path) -> None:
    root = make_project(tmp_path / "p", **TRACKED)
    seen = owned.Tracked(root, "HEAD")
    assert not seen.changed("tools/x.sh")
    (root / "tools/x.sh").write_text("y")
    assert seen.changed("tools/x.sh")
    (root / "tools").rename(root / "away")
    (root / "tools").symlink_to("away")
    assert "goes through a link (tools)" in seen.missing(SetupStep("sh tools/y.js"))
    assert "goes through a link (tools)" in seen.missing(SetupStep("sh backend/manage.py", "tools"))


def test_the_module_its_tests_its_contract_and_a_patch_are_alike(tmp_path: Path) -> None:
    m = inspect_project(make_project(tmp_path / "p"))
    row = {"path": "contracts/mobile.py", "provider": "mobile", "consumers": []}
    data = spec_with({"id": "g", "owns": ["front/generated"], "command": "sh x/y.sh"})
    patch = {"id": "p1", "service": "api", "files": [API], "change": "x", "reason": "y"}
    for place in ("apps/mobile/g.py", "acceptance/mobile/g.py", "contracts/mobile.py", API):
        for key in ("command", "check"):
            gen = {**data["generators"][0], key: f"python3 {place}"}
            one = {**data, "generators": [gen], "contracts": [row], "patches": [patch]}
            said = "; ".join(generator_problems(parse_module(one, m), []))
            assert f"its command runs {place}, a file that" in said, said


def test_the_question_says_when_agents_code_may_run(tmp_path: Path) -> None:
    m = inspect_project(make_project(tmp_path / "p"))

    def said(**more: Any) -> str:
        spec = parse_module(spec_with({**GEN, "when": ["setup"], **more}), m)
        g, places = spec.generators[0], agents_write(spec, [])
        return owned.runs_agents_code(g, spec.path, places=places)

    assert said() == ""
    assert "what is in apps/mobile" in said(cwd="apps/mobile")
    assert "what is in apps/mobile" in said(command="python3 tools/gen.py apps/mobile/a")
    assert "After the build this command" in said(when=["after_build"])
    assert "After the build its check" in said(check="python3 tools/gen.py --check")


def test_spaces_count_in_a_folder_and_not_in_a_line() -> None:
    def act(**more: Any) -> str:
        return act_of(GENERATOR, {**GEN, "cwd": ".", **more})

    assert act(command="sh  a") == act(command="sh a") and act(check="sh  a") == act(check="sh a")
    assert act(cwd="a  b") != act(cwd="a b")


# -- a run ----------------------------------------------------------------------------------------

WRITES = """\
import pathlib
p = pathlib.Path("front/generated/x.txt")
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text("# generated by AGENT CODE\\n")
"""


@pytest.mark.parametrize(
    ("command", "judge", "build"),
    [
        ("python3 acceptance/mobile/gen.py", {"acceptance/mobile/gen.py": WRITES}, {}),
        ("python3 apps/mobile/gen.py", {}, {"apps/mobile/gen.py": WRITES}),
        ("python3 tools/later.py", {}, {"tools/later.py": WRITES}),
    ],
)
def test_no_script_of_an_agent_runs_under_an_earlier_yes(
    tmp_path: Path, command: str, judge: dict[str, str], build: dict[str, str]
) -> None:
    root = make_project(tmp_path / "p")
    answers = rules(
        ("You split a job into tasks", reply()),
        ("Prepare how the module will be judged", files(**{**JUDGE, **judge})),
        ("Build the features of a new module", files(**{"apps/mobile/client.py": BUILT, **build})),
        ("Write apps/mobile/README.md", files(**{"apps/mobile/README.md": MODULE_README})),
    )
    gen = {"id": "g", "command": command, "owns": ["front/generated"], "when": ["after_build"]}
    argv = ("--allow-setup", "--allow-generators", "g")
    with FakeModel(answers) as fake:
        code, r = add(fake, root, tmp_path, *argv, spec=spec_with(gen))
        assert not fake.bodies
    assert code == 2 and "A generator must be code that you have already" in r["error"], r
    assert git(root, "branch", "--list", "add/mobile") == ""


def test_the_folder_does_not_change_which_script_runs(tmp_path: Path) -> None:
    """The real runner, in the module's folder, where an agent has a file of the same name."""
    mine = (
        "import os, pathlib, sys\n"
        "p = pathlib.Path(sys.argv[1])\n"
        "p.parent.mkdir(parents=True, exist_ok=True)\n"
        "p.write_text('# generated by me in ' + os.path.basename(os.getcwd()))\n"
    )
    root = make_project(tmp_path / "p", **{"tools/gen.py": mine})
    line = "python3 tools/gen.py ../../front/generated/x.txt"
    gen = {**GEN, "command": line, "cwd": "apps/mobile", "when": ["after_build"]}
    decoy = files(**{"apps/mobile/client.py": BUILT, "apps/mobile/tools/gen.py": WRITES})
    with FakeModel(script(decoy)) as fake:
        _, r = add(fake, root, tmp_path, *ALL, spec=spec_with(gen))
    assert r["error"] == "" and "apps/mobile/tools/gen.py" in names(root), r
    assert git(root, "show", "add/mobile:front/generated/x.txt") == "# generated by me in mobile"
    assert r["generators"][0]["command"] == line


def broken_script(monkeypatch: pytest.MonkeyPatch, stage: str, how: list[str]) -> None:
    """Each time before ``stage``, `tools/gen.py` is changed as the one word in ``how`` says."""
    real = getattr(AddGenerator, stage)

    def after(self: AddGenerator) -> Any:
        at = self.root / "tools/gen.py"
        if how == ["link"]:
            at.unlink()
            at.symlink_to("other.py")
        else:
            at.write_text(WRITES)
        if how == ["committed"]:  # as the commit of a patch
            commit(self.root)
        return real(self)

    monkeypatch.setattr(AddGenerator, stage, after)


def test_a_script_that_was_changed_does_not_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, tree = make_project(tmp_path / "p"), Tree()
    now: list[str] = []
    broken_script(monkeypatch, "after_build", now)
    spec: dict[str, Any] = {"spec": spec_with({**GEN, "when": ["after_build"]})}
    with FakeModel(script()) as fake:
        for how in ("link", "written", "committed"):
            now[:] = [how]
            argv = ALL if how == "link" else ("--resume",)
            code, r = add(fake, root, tmp_path, *argv, tree_runner=tree, **spec)
            assert code == 1 and tree.calls == [], (how, r)
            want = "goes through a link" if how == "link" else "the generator's script was changed"
            assert want in r["error"], (how, r)
            spec = {}
            git(Path(r["branch"]["worktree"]), "checkout", "-q", "HEAD", "--", "tools/gen.py")


def test_a_check_whose_script_was_changed_does_not_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, tree = make_project(tmp_path / "p"), Tree()
    broken_script(monkeypatch, "not_current", ["written"])
    gen = {**GEN, "command": "python3 tools/other.py", "check": "python3 tools/gen.py --check"}
    with FakeModel(script()) as fake:
        spec = spec_with({**gen, "when": ["after_build"]})
        code, r = add(fake, root, tmp_path, *ALL, spec=spec, tree_runner=tree)
    assert code == 1 and [c for c, _ in tree.calls if "gen.py" in c] == [], r
    assert "the generator's script was changed" in r["error"], r


def test_a_generator_does_not_change_the_script_of_the_next(tmp_path: Path) -> None:
    root = make_project(tmp_path / "p")

    def write(at: Path, _n: int) -> None:
        (at / "tools/other.py").write_text(WRITES)

    other = {"id": "o", "command": "python3 tools/other.py", "owns": ["other/generated"]}
    tree = Tree(write)
    with FakeModel([]) as fake:
        code, r = add(fake, root, tmp_path, *ALL, spec=spec_with(GEN, other), tree_runner=tree)
    assert code == 1 and "changed files outside its folders" in r["error"], r
    assert len(tree.calls) == 1
    at = Path(r["branch"]["worktree"])
    assert (at / "tools/other.py").read_text() == git(root, "show", "HEAD:tools/other.py")


def test_an_edit_on_resume_is_held_against_the_commit_of_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """A script that the project got after the run began is not in its worktree."""
    setup = [{"command": "git init -q apps/mobile", "cwd": "."}]
    root, _ = in_setup(tmp_path, spec_with(), "--allow-generators", "codegen")
    (root / "tools/late.py").write_text("x")
    commit(root)
    kw: dict[str, Any] = {"setup_runner": failing}
    late = spec_with({**GEN, "command": "sh tools/late.py"})
    code, r, _ = go(root, tmp_path, spec=late, **kw)
    assert code == 2 and "tools/late.py, which git does not track" in r["error"], r
    capsys.readouterr()
    editor(tmp_path, monkeypatch, "python3 tools/gen.py", "sh tools/late.py")
    answers = ["edit", "no", "quit"]
    with pytest.raises(json.JSONDecodeError):
        go(root, tmp_path, spec=spec_with(setup=setup), answers=answers, **kw)
    assert "tools/late.py, which git does not track" in capsys.readouterr().err


# -- a draft --------------------------------------------------------------------------------------

LINE = "npx openapi-typescript contracts/api.yaml -o front/generated/api.ts"


@pytest.mark.parametrize("mended", [False, True])
def test_a_draft_never_proposes_another_form(tmp_path: Path, mended: bool) -> None:
    root = make_project(tmp_path / "p")
    bad = spec_with({**GEN, "command": LINE}, {**GEN, "id": "o", "owns": ["other/generated"]})
    left = {"generators": bad["generators"][1:]} if mended else {}
    turns = [reply(notes=[]), reply(spec=bad, ready=True), reply(spec=left, ready=True), reply()]
    with FakeModel(turns) as fake:
        code, r = add(fake, root, tmp_path, "-p", "an app", "--plan-only")
        last = [str(b["messages"][-1]["content"]) for b in fake.bodies]
        (told,) = [x for x in last if x.startswith("Before the specification can be used")]
    assert code == 0 and [g["id"] for g in r["generators"]] == ["o"], r
    assert "npx is none of sh, bash" in told
    note = [n for n in r["notices"] if "commit a script with this line" in n]
    assert len(note) == (0 if mended else 1) and all(n.endswith(LINE) for n in note)


def test_a_recipe_with_another_form_gives_the_line_for_a_script(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = [{"command": LINE, "owns": ["front/api"]}, {**GEN, "owns": ["front/x"]}]
    head = yaml.safe_dump({"name": "acme", "kind": "mobile", "generators": rows})
    root = make_project(
        tmp_path / "p",
        **{".llm-gate/recipes/acme.md": f"---\n{head}applies_when: {{files: ['*']}}\n---\nText.\n"},
    )
    recipe = rec.load(root).get("acme")
    assert recipe is not None
    ready, script_first = recipe.text().split(
        "Commands that the person has to put in a script first"
    )
    assert "tools/gen.py" in ready and LINE not in ready and LINE in script_first
    with FakeModel([]) as fake:
        _, r = add(fake, root, tmp_path, "--plan-only", spec={**SPEC, "patches": []})
    assert [bool(p["advice"]) for p in r["proposals"]] == [True, False]
    assert f"commit it, and name the script: sh tools/gen.sh. The script's line: {LINE}" in (
        capsys.readouterr().err
    )


def test_the_shipped_recipes_propose_only_scripts() -> None:
    folder = Path(rec.__file__).parent.parent / "defaults/recipes"
    for f in sorted(folder.glob("*.md")):
        assert all(g.is_script for g in rec.parse(f.read_text()).generators), f


@pytest.mark.parametrize("keyboard", [False, True])
def test_a_generator_that_a_model_drafts_is_never_approved_unseen(
    tmp_path: Path, keyboard: bool
) -> None:
    root = make_project(tmp_path / "p")
    argv = ("--allow-setup", "--allow-generators", "all")
    kw: dict[str, Any] = {"answers": []} if keyboard else {}
    with FakeModel([]) as fake:
        code, r = add(fake, root, tmp_path, "-p", "an app", *argv, **kw)
        assert not fake.bodies
    assert code == 2 and "must be seen first" in r["error"] and "--spec-only" in r["error"], r

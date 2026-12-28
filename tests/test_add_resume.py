# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate add --resume`` with a specification that is another one by now: what is judged by
old words, a yes that was given for something else, and an edit that would be lost."""

from __future__ import annotations

import copy
import io
import json
import shlex
from pathlib import Path
from typing import Any

import pytest
import yaml
from agent_fake import FakeModel
from test_add_generators import Tree, script, spec_with
from test_add_module import SPEC, _quick_git, add, make_project  # noqa: F401 — autouse fixture
from test_add_openings import BRIDGE, GEN, START, WEB, later, run, stopped
from test_cascade import _env  # noqa: F401 — autouse fixture
from test_new_project import git

from llm_gate.agent import new_cli
from llm_gate.agent import setup_run as sr
from llm_gate.agent.generate import state_file

KEPT = ".llm-gate/modules/mobile.yaml"


def go(
    root: Path, tmp_path: Path, *argv: str, **kw: Any
) -> tuple[int, dict[str, Any], list[dict[str, Any]]]:
    with FakeModel(kw.pop("script", None) or []) as fake:
        code, r = add(fake, root, tmp_path, "--resume", *argv, **kw)
        return code, dict(r), list(fake.bodies)


# -- what is made already ------------------------------------------------------------------------


def test_what_stages_used_already_does_not_change(tmp_path: Path) -> None:
    """One run whose build is done; each refusal leaves it as it was."""
    root, r, _ = run(tmp_path, later(), **START)
    # The printed command approves nothing again.
    assert r["error"].startswith("accept:") and r["error"].endswith("--allow-patches p1"), r
    flags = {"--allow-generators", "--allow-setup", "--allow-patches"}
    assert not flags & set(shlex.split(r["resume"])), r["resume"]
    head, p = git(root, "rev-parse", "add/mobile"), Path(r["branch"]["worktree"]) / KEPT
    base, tree = spec_with(GEN), Tree(lambda *_: None)

    def refused(*said: str, argv: tuple[str, ...] = (), **more: Any) -> str:
        spec = {**base, **more} if more else None
        code, r, bodies = go(root, tmp_path, *argv, spec=spec, tree_runner=tree)
        assert code == 2 and not bodies and tree.calls == [], r
        assert all(x in r["error"] for x in said), (said, r["error"])
        assert git(root, "rev-parse", "add/mobile") == head
        return str(r["error"])

    feature = {**base["features"][0], "acceptance": ["deleting a note asks for a PIN first"]}
    cases: dict[str, tuple[list[Any], str]] = {
        "features": ([feature, *base["features"][1:]], "judge"),
        "constraints": (["no new package"], "judge"),
        "setup": ([{"cwd": ".", "command": "git init -q apps/mobile"}], "setup"),
    }
    for part, (value, by) in cases.items():
        said = refused(
            f"the stage {by} ", "without --resume", argv=("--allow-setup",), **{part: value}
        )
        assert said.startswith(f"{part} in the specification changed after"), said

    # `all` is no answer to what is new, and a new one is named.
    other = spec_with({**GEN, "id": "codegen2", "command": "python3 tools/other.py"})["generators"]
    for flag in ("--allow-generators", "--allow-patches"):
        said = refused(argv=(flag, "all"), generators=other)
        assert said == f"{flag} all: with --resume, name the ids"
    refused("generator codegen2 is new", "tools/other.py", generators=other)
    refused("patch p9 is new", patches=[{**SPEC["patches"][0], "id": "p9"}])

    # A flag is no yes to a generator that is another one by now.
    changed = {**GEN, "command": "python3 tools/other.py", "owns_files": [BRIDGE]}
    argv = ("--allow-generators", "codegen")
    refused(
        "tools/gen.py", "tools/other.py", argv=argv, generators=spec_with(changed)["generators"]
    )

    # An edit on the branch counts as well: with the state of an older llm-gate, which had no
    # marks, and when it is committed (that run began with the first commit).
    state, was = state_file(p.parents[2]).with_name("add.json"), p.read_text()
    rows = json.loads(state.read_text())
    assert {"init", "setup", "judge", "build"} <= set(rows.pop("read"))
    state.write_text(json.dumps(rows))
    wanted = SPEC["features"][0]["acceptance"][0]
    assert wanted in was
    p.write_text(was.replace(wanted, "asks for a PIN first"))
    assert refused().startswith("features in the specification changed")
    state.write_text(json.dumps({k: v for k, v in rows.items() if k != "taken"}))
    commit(p)
    head = git(root, "rev-parse", "add/mobile")
    assert refused().startswith("features in the specification changed")


def test_tests_that_were_begun_for_other_features_are_put_aside(tmp_path: Path) -> None:
    root = make_project(tmp_path / "p")
    at = Path(stopped(tmp_path, root)["branch"]["worktree"])
    (at / "acceptance/mobile").mkdir(parents=True, exist_ok=True)
    (at / "acceptance/mobile/accept_old.py").write_text("x = 1\n")
    new = copy.deepcopy(SPEC)
    new["features"][0]["acceptance"] = ["deleting a note asks for a PIN first"]
    _, r, _ = go(root, tmp_path, spec=new)
    assert not (at / "acceptance/mobile/accept_old.py").exists()
    (said,) = [n for n in r["notices"] if "put aside" in n]
    aside = Path(said.rsplit(": ", 1)[1])
    assert (aside / "acceptance/mobile/accept_old.py").read_text() == "x = 1\n"


# -- a yes is for one thing ----------------------------------------------------------------------


def test_a_flag_is_no_yes_to_changed_setup_commands(tmp_path: Path) -> None:
    root, ran = make_project(tmp_path / "p"), list[str]()

    def failing(step: Any, *_a: Any) -> sr.SetupResult:
        ran.append(step.command)
        return sr.SetupResult(step.command, step.cwd, "failed", 1)

    with FakeModel([]) as fake:
        add(fake, root, tmp_path, "--allow-setup", spec=SPEC, setup_runner=failing)
    before = list(ran)
    assert before
    new = {**SPEC, "setup": [{"cwd": ".", "command": "git init --bare apps/mobile"}]}
    code, r, _ = go(root, tmp_path, "--allow-setup", spec=new, setup_runner=failing)
    assert code == 2 and "--bare" in r["error"] and before[0] in r["error"], r
    assert ran == before


def test_a_run_of_another_command_does_not_count(tmp_path: Path) -> None:
    """The old command had changed nothing after the build. The new one, approved, must run."""
    root, r, _ = run(tmp_path, later(), **START)
    assert r["error"].startswith("accept:"), r
    new = spec_with({**GEN, "command": "python3 tools/other.py"})

    def write(at: Path, _n: int) -> None:
        (at / WEB / "a.txt").write_text("old\n")

    tree = Tree(write)
    _, r, _ = go(root, tmp_path, spec=new, tree_runner=tree, answers=["yes"], script=script())
    assert "python3 tools/other.py" in [c for c, _ in tree.calls], r
    assert "of" not in json.dumps([list(x) for g in r["generators"] for x in g.get("runs", [])])


# -- the same rules as at the start --------------------------------------------------------------


def test_a_patch_is_checked_when_the_run_goes_on(tmp_path: Path) -> None:
    root = make_project(tmp_path / "p", **{"apps/api/.env.prod": "x\n"})
    stopped(tmp_path, root)
    (p1,) = SPEC["patches"]
    for file in ("acceptance/mobile/accept_live.py", "apps/api/.env.prod", "apps/mobile/x.py"):
        new = {**SPEC, "patches": [{**p1, "id": "p7", "files": [file]}]}
        code, r, bodies = go(root, tmp_path, "--allow-patches", "p7", spec=new)
        assert code == 2 and file in r["error"] and not bodies, r
    # A flag is no yes to a patch that is another one by now.
    new = {**SPEC, "patches": [{**p1, "change": "something else"}]}
    code, r, _ = go(root, tmp_path, "--allow-patches", "p1", spec=new)
    assert code == 2 and "something else" in r["error"], r
    assert p1["change"] in r["error"] and "patch p1" in r["error"]


# -- files that a patch cannot open --------------------------------------------------------------


@pytest.mark.parametrize(
    ("whys", "how"),
    [
        (
            {
                ".github/workflows/ci.yml": "CI workflows",
                "apps/web/vite.config.ts": "decides what is built",
            },
            "llm-gate does not propose",
        ),
        (
            {"tools/x.yaml": "protected.yaml", "tools/log.yaml": "protected.yaml"},
            "cannot be opened by a patch",
        ),
    ],
)
def test_nothing_is_proposed_for_a_file_no_patch_opens(
    tmp_path: Path, whys: dict[str, str], how: str
) -> None:
    said = "; ".join(f"echo '{f}:1:1: error: no'" for f in whys)
    red = f"test:\n\t@cmp -s generated/a.txt src/bridge.rs || ({said}; exit 1)\n"
    rules = "never: [tools/x.yaml]\nappend_only: [tools/log.yaml]\n"
    more = {**START, "apps/web/Makefile": red, ".llm-gate/protected.yaml": rules}
    _, r, _ = run(tmp_path, later(), **more, **dict.fromkeys(whys, "a\n"))
    (line,) = [x for x in r["error"].splitlines() if how in x]
    rows = line.partition(f"{how}")[2].split("; ")
    assert len(rows) == 2 and all(
        f in x and why in x for x, (f, why) in zip(rows, whys.items(), strict=True)
    ), line
    assert "owns_files" not in r["error"] and "- id:" not in r["error"]
    assert "--allow-patches" not in r["error"]


# -- decisions of one run ------------------------------------------------------------------------


def failing(step: Any, *_a: Any) -> sr.SetupResult:
    return sr.SetupResult(step.command, step.cwd, "failed", 1)


def in_setup(tmp_path: Path, spec: dict[str, Any], *argv: str) -> tuple[Path, Path]:
    """A run that stopped at its setup command: the project, and the kept specification."""
    root = make_project(tmp_path / "p", **START)
    with FakeModel([]) as fake:
        kw: dict[str, Any] = {"setup_runner": failing, "tree_runner": Tree(lambda *_: None)}
        _, r = add(fake, root, tmp_path, "--allow-setup", *argv, spec=spec, **kw)
    assert r["error"].startswith("setup:"), r
    return root, Path(r["branch"]["worktree"]) / KEPT


def editor(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, old: str, new: str) -> None:
    p = tmp_path / "editor.py"
    p.write_text(
        "import pathlib, sys\np = pathlib.Path(sys.argv[1])\nt = p.read_text()\n"
        f"assert {old!r} in t\np.write_text(t.replace({old!r}, {new!r}))\n"
    )
    monkeypatch.setenv("EDITOR", f"python3 {p}")
    monkeypatch.delenv("VISUAL", raising=False)


def commit(kept: Path) -> None:
    at = kept.parents[2]
    git(at, "add", "-f", KEPT)
    git(at, "-c", "user.name=a", "-c", "user.email=a@example.org", "commit", "-qm", "x")


def test_a_no_of_this_run_wins_over_every_flag(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    both = {**spec_with(GEN), "patches": SPEC["patches"]}
    argv = ("--allow-generators", "codegen", "--allow-patches", "p1")
    root, _ = in_setup(tmp_path, both, *argv)
    new = {
        **spec_with({**GEN, "command": "python3 tools/other.py"}),
        "patches": [{**SPEC["patches"][0], "change": "something else"}],
        "setup": [{"cwd": ".", "command": "git init -q apps/mobile"}],
    }
    editor(tmp_path, monkeypatch, "git init -q", "git init --quiet")
    tree = Tree(lambda *_: None)
    kw: dict[str, Any] = {"tree_runner": tree, "setup_runner": failing}
    answers = ["no", "no", "edit", "all"]
    _, r, _ = go(root, tmp_path, *argv, spec=new, answers=answers, **kw)
    assert r["error"].startswith("setup:") and tree.calls == [], r
    assert [p["status"] for p in r["patches"]] == ["refused"]
    assert [g["status"] for g in r["generators"]] == ["refused"]


@pytest.mark.parametrize("path", ["apps/other", "apps/api"])
def test_the_folder_stays_whoever_changes_it(tmp_path: Path, path: str) -> None:
    root, kept = in_setup(tmp_path, spec_with(GEN), "--allow-generators", "codegen")
    d = yaml.safe_load(kept.read_text())
    d["module"]["path"] = path
    kept.write_text(yaml.safe_dump(d))
    for committed in (False, True):
        if committed:
            commit(kept)
        tree = Tree(lambda *_: None)
        argv = ("--allow-generators", "codegen")
        code, r, _ = go(root, tmp_path, *argv, tree_runner=tree, setup_runner=failing)
        assert code == 2 and "folder of the module cannot change" in r["error"], r
        assert tree.calls == []


def test_an_edit_in_the_conversation_is_not_lost(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, kept = in_setup(tmp_path, SPEC)
    editor(tmp_path, monkeypatch, "an added note is listed", "it is listed at once")
    new = {**SPEC, "setup": [{"cwd": ".", "command": "git init -q apps/mobile"}]}
    kw: dict[str, Any] = {"setup_runner": failing}
    _, r, _ = go(root, tmp_path, spec=new, answers=["no", "edit", "all"], **kw)
    assert r["error"].startswith("setup:") and "at once" in kept.read_text(), r
    command, _, note = r["resume"].partition("  # ")
    assert "--spec" not in command and "you edited the specification" in note
    code, r, _ = go(root, tmp_path, spec=new, **kw)  # the file all the same
    assert code == 2 and "two specifications differ" in r["error"], r
    assert "at once" in kept.read_text()


def test_a_late_difference_is_shown(tmp_path: Path) -> None:
    long = "allow the origin " + "x" * 3000
    old, new, more = new_cli._apart(long + " of the app", long + " of everybody")
    assert "of the app" in old and "everybody" in new and "characters" in old
    assert len(old) < 800 and new_cli._apart("a", "b") == ('"a"', '"b"', 0)
    assert more == 0
    assert new_cli._apart(long, long + " more")[1].count("more") == 1


def test_a_name_does_not_steer_the_terminal(capsys: pytest.CaptureFixture[str]) -> None:
    new_cli._usage("acceptance/\x1b]0;x\x07\x9b2J\u202e.py", "text", io.StringIO())
    said = capsys.readouterr().err
    assert "acceptance/" in said and not any(c in said for c in "\x1b\x07\x9b\u202e")
    out = io.StringIO()
    new_cli.Terminal(out, lambda _p: "yes").choose("run \x1b[2J? > ")
    assert "\x1b" not in out.getvalue()


def test_the_contracts_count_from_the_first_stage_on(tmp_path: Path) -> None:
    root, kept = in_setup(tmp_path, SPEC)
    d = yaml.safe_load(kept.read_text())
    row = {"path": "apps/api/server.py", "provider": "api", "consumers": ["mobile"]}
    assert d["contracts"] != [row]
    d["contracts"] = [row]
    kept.write_text(yaml.safe_dump(d))
    code, r, _ = go(root, tmp_path, setup_runner=failing)
    assert code == 2 and "contracts in the specification changed after the stage init" in r["error"]

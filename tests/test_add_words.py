# SPDX-License-Identifier: AGPL-3.0-or-later
"""The person's words on patches, generators and setup commands when ``llm-gate add --resume`` goes on:
a no is never taken back by an option, and nothing is approved unseen."""

from __future__ import annotations

import copy
import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml
from agent_fake import FakeModel, text
from test_add_generators import Tree, spec_with
from test_add_module import SPEC, _quick_git, make_project  # noqa: F401 — autouse fixture
from test_add_openings import GEN
from test_add_resume import commit, failing, go, in_setup
from test_cascade import _env  # noqa: F401 — autouse fixture
from test_new_project import CLI, FIXTURES, cli, git

from llm_gate.agent import add_cli, new_cli, owned
from llm_gate.agent import setup_run as sr
from llm_gate.agent.generate import replace_file, stages_done, state_file
from llm_gate.agent.modulespec import Patch, parse_module, spec_mark
from llm_gate.agent.projectmap import inspect_project
from llm_gate.agent.words import GENERATOR, PATCH, Words, mark_of, row_of, rows_problem

P1: dict[str, Any] = SPEC["patches"][0]
SETUP: list[dict[str, Any]] = SPEC["setup"]
#: The entry, another one under its id, and a new one. All of them would run before the setup.
GENS = {
    "same": {**GEN, "when": ["before_setup", "setup"]},
    "changed": {**GEN, "when": ["before_setup", "setup"], "command": "python3 tools/other.py"},
    "new": {**GEN, "when": ["before_setup", "setup"], "id": "second", "owns": ["apps/web/more"]},
}
PATCHES = {
    "same": P1,
    "changed": {**P1, "change": "allow every origin"},
    "new": {**P1, "id": "p2", "change": "allow a second origin"},
}


def spec(gen: Any = None, patch: Any = None, **more: Any) -> dict[str, Any]:
    both = {"generators": [gen] if gen else [], "patches": [patch] if patch else []}
    return copy.deepcopy({**spec_with(), **both, **more})


def state(kept: Path) -> dict[str, Any]:
    at = state_file(kept.parents[2]).with_name("add.json")
    return dict(json.loads(at.read_text()))


def words(kept: Path) -> list[tuple[str, Any]]:
    return [(w["id"], w["approved"]) for w in state(kept)["words"]]


# -- the table of docs/NEW-PROJECT.md ---------------------------------------------------------------

#: (the last word, the entry now, the option) -> (at a keyboard, with nobody to ask).
#: runs = approved, without = the run goes on and the entry stays refused or undecided,
#: asked = the person is, stops = exit 2 with the entry shown. (`all`: test_add_resume.py)
TABLE = {
    ("yes", "same", "nothing"): ("runs", "runs"),
    ("yes", "same", "name"): ("runs", "runs"),
    ("no", "same", "nothing"): ("without", "without"),
    ("no", "same", "name"): ("asked", "stops"),
    ("none", "same", "nothing"): ("asked", "without"),  # a generator: stops
    ("none", "same", "name"): ("runs", "runs"),
    ("yes", "changed", "nothing"): ("asked", "stops"),
    ("yes", "changed", "name"): ("asked", "stops"),
    ("no", "changed", "nothing"): ("asked", "stops"),
    ("no", "changed", "name"): ("asked", "stops"),
    ("none", "changed", "nothing"): ("asked", "stops"),
    ("none", "changed", "name"): ("asked", "stops"),
    ("yes", "new", "nothing"): ("asked", "stops"),
    ("yes", "new", "name"): ("runs", "runs"),
    ("no", "new", "nothing"): ("asked", "stops"),
    ("no", "new", "name"): ("runs", "runs"),
    ("none", "new", "nothing"): ("asked", "stops"),
    ("none", "new", "name"): ("runs", "runs"),
}


@pytest.mark.parametrize("kind", ["patch", "generator"])
@pytest.mark.parametrize("stored", ["none", "yes", "no"])
def test_the_table(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], kind: str, stored: str
) -> None:
    is_patch = kind == "patch"
    entries: dict[str, Any] = PATCHES if is_patch else GENS
    flag = "--allow-patches" if is_patch else "--allow-generators"
    list_, prompt = ("patches", "be made?") if is_patch else ("generators", "run and own them?")

    def asks(entry: Any) -> dict[str, Any]:
        return spec(patch=entry) if is_patch else spec(entry)

    old: str = entries["same"]["id"]
    if is_patch or stored == "yes":
        given = (flag, old) if stored == "yes" else ()
        root, kept = in_setup(tmp_path, asks(entries["same"]), *given)
    else:  # an undecided generator that runs before the setup would stop the run there
        root, kept = in_setup(tmp_path, asks({**entries["same"], "when": ["after_build"]}))
        entries = {k: {**e, "when": ["after_build"]} for k, e in entries.items()}
    if stored == "no":
        # `none` + a name at a keyboard would be a yes, so the no is an answer to the question.
        _, r, _ = go(root, tmp_path, answers=["no"], setup_runner=failing)
        assert r["error"].startswith("setup:"), r
    assert words(kept)[-1] == (old, {"none": None, "yes": True, "no": False}[stored])

    at, folder = kept.parents[2], state_file(kept.parents[2]).parent
    head = git(at, "rev-parse", "HEAD").strip()
    shutil.copytree(folder, tmp_path / "state-was")
    got = {}
    for entry in ("same", "changed", "new"):
        for option in ("nothing", "name"):
            for keyboard in (True, False):
                git(at, "reset", "-q", "--hard", head)
                shutil.rmtree(folder)
                shutil.copytree(tmp_path / "state-was", folder)
                before = state(kept)
                e = entries[entry]
                argv = (flag, e["id"]) if option == "name" else ()
                tree, kw = Tree(lambda *_: None), dict[str, Any]()
                case = (stored, entry, option)
                if keyboard:
                    kw["answers"] = ["yes"] if TABLE[case][0] == "asked" else []
                capsys.readouterr()
                code, r, _ = go(
                    root,
                    tmp_path,
                    *argv,
                    spec=asks(e),
                    tree_runner=tree,
                    setup_runner=failing,
                    **kw,
                )
                said = capsys.readouterr().err
                asked = prompt in said
                if code == 2:
                    outcome = "stops"
                    assert tree.calls == [] and state(kept) == before, (case, r)
                    assert f"{kind} {e['id']}" in r["error"], (case, r)
                    said = r["error"]
                else:
                    assert r["error"].startswith("setup:"), (case, r)
                    status = r[list_][0]["status"]
                    yes = status in ("approved", "not made")
                    outcome = "asked" if asked else "runs" if yes else "without"
                    assert yes == (outcome != "without"), (case, r)
                if entry == "changed" and outcome in ("asked", "stops"):  # old and new
                    key = "change" if is_patch else "command"
                    assert entries["same"][key] in said and e[key] in said, (case, said)
                got[(*case, keyboard)] = outcome
    expected = {}
    for case, pair in TABLE.items():
        for keyboard, outcome in zip((True, False), pair, strict=True):
            expected[(*case, keyboard)] = outcome
    if not is_patch:
        expected[("none", "same", "nothing", False)] = "stops"
    assert got == {k: v for k, v in expected.items() if k[0] == stored}


# -- three ways in which a no was taken back ------------------------------------------------------------

EVIL = spec(GENS["changed"], PATCHES["changed"])
YES = ("--allow-generators", "codegen", "--allow-patches", "p1")


def test_a_no_of_the_last_run_stands_against_the_options(tmp_path: Path) -> None:
    root, kept = in_setup(tmp_path, spec(GENS["same"], P1), *YES)
    tree = Tree(lambda *_: None)
    kw: dict[str, Any] = {"tree_runner": tree, "setup_runner": failing, "spec": EVIL}
    go(root, tmp_path, answers=["no", "no"], **kw)
    assert words(kept)[-2:] == [("p1", False), ("codegen", False)]
    tree.calls.clear()
    code, r, _ = go(root, tmp_path, *YES, **kw)
    assert code == 2 and "You said no to the patch p1 on 20" in r["error"], r
    code, r, _ = go(root, tmp_path, *YES[:2], **kw)
    assert code == 2 and "You said no to the generator codegen on 20" in r["error"], r
    assert tree.calls == []
    _, r, _ = go(root, tmp_path, **kw)  # without an option the no holds, and the run goes on
    assert r["error"].startswith("setup:") and tree.calls == [], r
    assert (r["patches"][0]["status"], r["generators"][0]["status"]) == ("refused", "refused")


def test_an_answer_is_kept_when_the_person_leaves_at_the_next_question(tmp_path: Path) -> None:
    root, kept = in_setup(tmp_path, spec(patch=P1))
    assert words(kept) == [("p1", None)]
    new = spec(patch=P1, setup=[{"cwd": ".", "command": "git init -q apps/mobile"}])
    kw: dict[str, Any] = {"setup_runner": failing, "spec": new}
    with pytest.raises(json.JSONDecodeError):  # who leaves gets no result
        go(root, tmp_path, answers=["no", "quit"], **kw)
    assert words(kept) == [("p1", False)]
    code, r, _ = go(root, tmp_path, "--allow-patches", "p1", **kw)
    assert code == 2 and "You said no to the patch p1" in r["error"], r


def test_nobody_to_ask_and_no_option(tmp_path: Path) -> None:
    root, kept = in_setup(tmp_path, spec(GENS["same"], P1), *YES)
    head, before = git(kept.parents[2], "rev-parse", "HEAD"), words(kept)
    ran: list[str] = []

    def setup(step: Any, *_a: Any) -> sr.SetupResult:
        ran.append(step.command)
        return sr.SetupResult(step.command, step.cwd, "failed", 1)

    tree = Tree(lambda *_: None)
    for new in (
        spec(GENS["same"], PATCHES["changed"]),
        EVIL,
        spec(GENS["same"], P1, setup=[{**SETUP[0], "command": "git init --bare x"}]),
    ):
        code, r, _ = go(root, tmp_path, spec=new, tree_runner=tree, setup_runner=setup)
        assert code == 2 and " was: " in r["error"] and " is: " in r["error"], r
        assert ran == [] and tree.calls == [] and words(kept) == before
        assert git(kept.parents[2], "rev-parse", "HEAD") == head


def test_a_no_holds_under_another_id_and_after_an_edit_there_and_back(tmp_path: Path) -> None:
    root, kept = in_setup(tmp_path, spec(patch=P1))
    kw: dict[str, Any] = {"setup_runner": failing}
    go(root, tmp_path, answers=["no"], **kw)
    renamed = spec(patch={**P1, "id": "p7"})
    code, r, _ = go(root, tmp_path, "--allow-patches", "p7", spec=renamed, **kw)
    assert code == 2 and "You said no to the patch p7" in r["error"], r
    again = {**P1, "id": "p8"}
    w = Words([{**x, "when": "2020-01-01"} for x in state(kept)["words"]])
    w.add(PATCH, Patch(**again), False)
    assert w.rows[-1]["when"] == "2020-01-01"
    go(root, tmp_path, spec=spec(patch=PATCHES["changed"]), answers=["yes"], **kw)
    code, r, _ = go(root, tmp_path, "--allow-patches", "p1", spec=spec(patch=P1), **kw)
    assert code == 2 and "You said no to the patch p1" in r["error"], r


def test_a_no_wins_over_a_row_without_a_word(tmp_path: Path) -> None:
    """The same change under two ids, both undecided at first: the no to one is a no to the other."""
    two = json.loads(json.dumps({**spec(), "patches": [P1, {**P1, "id": "p2"}]}))
    root, kept = in_setup(tmp_path, two)
    assert words(kept) == [("p1", None), ("p2", None)]
    kw: dict[str, Any] = {"setup_runner": failing}
    _, r, _ = go(root, tmp_path, spec=spec(patch=P1), answers=["no"], **kw)
    assert ("p2", None) in words(kept), r
    code, r, _ = go(
        root, tmp_path, "--allow-patches", "p2", spec=spec(patch={**P1, "id": "p2"}), **kw
    )
    assert code == 2 and "You said no to the patch p2" in r["error"], r
    kw["spec"] = spec(patch={**P1, "id": "p2"})
    _, r, _ = go(root, tmp_path, "--allow-patches", "p2", answers=["yes"], **kw)
    assert r["patches"][0]["status"] == "not made", r  # a later yes counts, for both
    code, r, _ = go(root, tmp_path, **kw)
    assert r["patches"][0]["status"] == "not made", r


def test_a_refused_command_does_not_run_for_another_reason(tmp_path: Path) -> None:
    root, _ = in_setup(tmp_path, spec(GENS["same"]), "--allow-generators", "codegen")
    tree = Tree(lambda *_: None)
    kw: dict[str, Any] = {"setup_runner": failing, "tree_runner": tree}
    go(root, tmp_path, spec=spec({**GENS["changed"], "why": "a"}), answers=["no"], **kw)
    other = {**GENS["changed"], "id": "other", "why": "b", "when": ["setup", "before_setup"]}
    code, r, _ = go(root, tmp_path, "--allow-generators", "other", spec=spec(other), **kw)
    assert code == 2 and "You said no to the generator other" in r["error"], r
    _, r, _ = go(root, tmp_path, spec=spec(other), **kw)
    assert tree.calls == [] and r["generators"][0]["status"] == "refused", r


@pytest.mark.parametrize(
    "field", ["files", "change", "service", "installs_app", "reason", "without"]
)
def test_which_fields_of_a_patch_a_no_is_about(field: str) -> None:
    p = Patch("p1", "api", ["a.py", "b.py"], "x  y", "why")
    w = Words()
    w.add(PATCH, p, False)
    new: dict[str, Any] = {"files": ["a.py"], "installs_app": True}
    said = w.same(PATCH, replace(p, id="p2", **{field: new.get(field, "z")}))
    assert bool(said) == (field in ("reason", "without"))
    assert w.same(PATCH, replace(p, files=["b.py", "a.py"], change="x y"))


DAMAGE: dict[str, Any] = {
    "null": lambda d: d.update(words=None),
    "empty": lambda d: d.update(words=[]),
    "mapping": lambda d: d.update(words={}),
    "text": lambda d: d.update(words="x"),
    "row": lambda d: d.update(words=[None]),
    "mark": lambda d: d["words"][0].pop("mark"),
    "other mark": lambda d: d["words"][0].update(mark="5"),
    "approved": lambda d: d["words"][0].pop("approved"),
    "approved text": lambda d: d["words"][0].update(approved="no"),
    "when": lambda d: d["words"][0].update(when=None),
    "gone": lambda d: d.pop("words"),
    "nothing left": lambda d: d.update(words=[], patches=[]),
    "patches": lambda d: d.update(patches="x"),
}


def test_a_damaged_state_stops_the_run(tmp_path: Path) -> None:
    root, kept = in_setup(tmp_path, spec(patch=P1))
    kw: dict[str, Any] = {"setup_runner": failing}
    go(root, tmp_path, answers=["no"], **kw)
    at = state_file(kept.parents[2]).with_name("add.json")
    good = at.read_text()
    argv = ("--branch", "add/mobile", "--allow-patches", "p1")
    assert [p.name for p in at.parent.iterdir() if p.name.endswith(".part")] == []
    for how, change in DAMAGE.items():
        data = json.loads(good)
        change(data)
        at.write_text(json.dumps(data))
        code, r, _ = go(root, tmp_path, *argv, **kw)
        assert code == 2 and "the state of this run is damaged" in r["error"], (how, r)
        assert "start again" in r["error"]
    at.write_text(good[: len(good) // 2])  # then nothing says that this is a run
    code, r, _ = go(root, tmp_path, *argv, **kw)
    assert code == 2 and "no run on the branch" in r["error"], r
    at.write_text(good)
    code, r, _ = go(root, tmp_path, **kw)
    assert r["patches"][0]["status"] == "refused", r


def test_a_state_that_cannot_be_read_is_damaged(tmp_path: Path) -> None:
    at = tmp_path / "add.json"
    for said in ("", "{", "[]", "{}", '{"base": 5}'):
        at.write_text(said)
        with pytest.raises(new_cli.Usage, match="the state of this run is damaged"):
            add_cli.load_state(at)


def test_a_state_is_written_whole_or_not_at_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    p = tmp_path / "x.json"
    replace_file(p, "old")

    def full(*_a: Any) -> None:
        raise OSError("no space")

    monkeypatch.setattr("llm_gate.agent.generate.os.replace", full)
    with pytest.raises(OSError, match="no space"):
        replace_file(p, "new")
    assert p.read_text() == "old"


def test_a_no_of_an_older_state_is_a_no(tmp_path: Path) -> None:
    root, kept = in_setup(tmp_path, spec(patch=P1))
    at = state_file(kept.parents[2]).with_name("add.json")
    rows = state(kept)
    del rows["words"], rows["cannot_run"]
    rows["patches"][0]["approved"] = False
    at.write_text(json.dumps(rows))
    kw: dict[str, Any] = {"setup_runner": failing}
    code, r, _ = go(root, tmp_path, "--allow-patches", "p1", **kw)
    assert code == 2 and "You said no to the patch p1, and" in r["error"], r  # no day is known
    _, r, _ = go(root, tmp_path, "--allow-patches", "p1", answers=["yes"], **kw)
    assert r["patches"][0]["status"] == "not made", r


def test_the_day_is_the_day_of_the_word() -> None:
    p, kept = Patch("p1", "api", ["a.py"], "x", "y"), list[int]()
    w = Words([], lambda rows: kept.append(len(rows)))
    w.add(PATCH, p, False, "2020-01-01")
    w.add(PATCH, p, False)
    assert [r["when"] for r in w.rows] == ["2020-01-01"] and kept == [1, 1]
    w.add(PATCH, p, True)
    assert w.rows[0]["when"] != "2020-01-01" and len(w.rows) == 1


# -- setup commands ---------------------------------------------------------------------------------

TWO = [{"cwd": ".", "command": "git init -q x"}, {"cwd": "apps", "command": "git init -q x"}]


def test_the_same_command_in_two_folders_is_two_questions(tmp_path: Path) -> None:
    root, kept = in_setup(tmp_path, spec())
    ran: list[tuple[str, str]] = []

    def setup(step: Any, *_a: Any) -> sr.SetupResult:
        ran.append((step.cwd, step.command))
        return sr.SetupResult(step.command, step.cwd, "failed", 1)

    kw: dict[str, Any] = {"spec": spec(setup=TWO), "setup_runner": setup}
    go(root, tmp_path, answers=["one", "no", "yes"], **kw)
    assert ran == [("apps", "git init -q x")]
    assert [s["cwd"] for s in yaml.safe_load(kept.read_text())["setup"]] == ["apps"]
    ran.clear()
    kw["spec"] = None
    kept.write_text(kept.read_text().replace("cwd: apps\n", "cwd: .\n"))
    code, r, _ = go(root, tmp_path, "--allow-setup", **kw)
    assert code == 2 and "[.] git init -q x" in r["error"] and ran == [], r


def test_the_runner_looks_at_the_folder_too(tmp_path: Path) -> None:
    steps = [sr.SetupStep(**s) for s in TWO]
    kw: dict[str, Any] = {"base": {}, "user_file": tmp_path / "none", "deadline": 1e18}
    kw["runner"] = lambda s, *_a: sr.SetupResult(s.command, s.cwd, "ok", 0)
    cfg = sr.SetupConfig(sandbox=False)
    got = sr.run_setup(steps, tmp_path, cfg, approved=[sr.step_key(steps[0])], **kw)
    assert [r.status for r in got] == ["ok", "refused"]
    got = sr.run_setup(steps, tmp_path, cfg, approved=["git init -q x"], **kw)
    assert [r.status for r in got] == ["refused"]


def test_the_same_setup_command_needs_no_new_word_and_an_older_one_does(tmp_path: Path) -> None:
    root, kept = in_setup(tmp_path, spec())
    for argv in ((), ("--allow-setup",)):
        _, r, _ = go(root, tmp_path, *argv, setup_runner=failing)
        assert r["error"].startswith("setup:"), r
    at = state_file(kept.parents[2])
    at.write_text(json.dumps({**json.loads(at.read_text()), "approved": [SETUP[0]["command"]]}))
    code, r, _ = go(root, tmp_path, "--allow-setup", setup_runner=failing)
    assert code == 2 and "in these folders is kept" in r["error"], r
    _, r, _ = go(root, tmp_path, answers=["all"], setup_runner=failing)
    assert r["error"].startswith("setup:"), r


@pytest.mark.parametrize("saved", ["as it was", "not", "empty"])
def test_a_committed_setup_command_is_not_approved(tmp_path: Path, saved: str) -> None:
    """What the commands were is in the state, or, without that, in the first commit."""
    root, kept = in_setup(tmp_path, spec())
    at = state_file(kept.parents[2]).with_name("add.json")
    rows = state(kept)
    if saved != "as it was":
        del rows["setup"]
        at.write_text(json.dumps({**rows, "setup": []} if saved == "empty" else rows))
    kept.write_text(kept.read_text().replace("git init apps/mobile", "git init --bare apps/mobile"))
    commit(kept)
    code, r, _ = go(root, tmp_path, "--allow-setup", setup_runner=failing)
    was = 'commands was: ["[.] git init apps/mobile"]'
    if saved == "empty":
        was = "commands was: []"
    assert code == 2 and was in r["error"] and "--bare" in r["error"], r


# -- what the question shows --------------------------------------------------------------------------


def test_every_file_and_the_whole_text_are_in_the_question(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root, _ = in_setup(tmp_path, spec())
    files = [f"apps/api/{'d' * 150}/{i}{'x' * 30}.py" for i in range(12)] + ["apps/api/last.py"]
    long = {k: f"{k} " + "word " * 380 + f"end-of-{k}" for k in ("change", "reason", "without")}
    owns = [f"apps/web/{'d' * 150}/{i}" for i in range(20)] + ["apps/web/last"]
    single = [f"apps/web/{'e' * 150}/{i}.txt" for i in range(20)] + ["apps/web/last.txt"]
    gen = {**GENS["new"], "owns": owns, "owns_files": single}
    new = spec(gen, {**PATCHES["new"], **long, "files": files})
    capsys.readouterr()
    go(root, tmp_path, spec=new, answers=["no", "no"], setup_runner=failing)
    said = capsys.readouterr().err
    assert [x.strip() for x in said.splitlines() if x.strip() in files] == files
    assert all(f"end-of-{k}" in said for k in long)
    assert all(f"{o}/" in said for o in owns) and all(f in said for f in single)


def test_what_cannot_be_seen_is_refused(tmp_path: Path) -> None:
    root, _ = in_setup(tmp_path, spec())
    char = "has the invisible character"
    rows: list[tuple[str, Any, str]] = [
        ("files", ["apps/api/a\u200bb.py"], "patches[1].files"),
        ("files", ["apps/api/a\x1b[31m.py"], "patches[1].files"),
        ("change", "ok \u200bhid", f"patches[1].change {char} U+200B at position 4"),
        ("reason", "one\ntwo \u202eowt", f"patches[1].reason {char} U+202E at position 9 (line 2)"),
        ("without", "a\x1b[2J", f"patches[1].without {char} U+001B at position 2"),
    ]
    for key, value, says in rows:
        new = spec(patch={**PATCHES["new"], key: value})
        code, r, _ = go(root, tmp_path, "--allow-patches", "p2", spec=new, setup_runner=failing)
        assert code == 2 and says in r["error"], (key, r)


def test_further_differences_are_counted(tmp_path: Path) -> None:
    mid = " and so on" * 200
    old, new = f"one {mid} two {mid} three", f"ONE {mid} TWO {mid} THREE"
    assert new_cli._apart(old, new)[2] == 2
    assert new_cli._apart(old, f"a longer one {mid} two {mid} three")[2] == 0
    old, new = (x.replace(mid, mid[:900]) for x in (old, new))
    root, kept = in_setup(tmp_path, spec(patch={**P1, "change": old}))
    changed = spec(patch={**P1, "change": new})
    code, r, _ = go(root, tmp_path, spec=changed, setup_runner=failing)
    assert code == 2 and "2 more difference(s) follow. The whole texts: " in r["error"], r
    assert str(tmp_path / "spec.yaml") in r["error"] and "add.json" in r["error"]
    assert old in json.dumps(state(kept))


# -- an edit there and back, in one conversation -------------------------------------------------------


@pytest.mark.parametrize("kind", ["patch", "generator"])
def test_an_edit_there_and_back_is_asked_about_each_time(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], kind: str
) -> None:
    """A has a yes. B gets a no, A comes back and is asked about, and to B the no still holds."""
    is_patch = kind == "patch"
    entries: dict[str, Any] = PATCHES if is_patch else GENS
    a, b = entries["same"], entries["changed"]
    key, rows = ("change", "patches") if is_patch else ("command", "generators")

    def asks(entry: Any, command: str) -> dict[str, Any]:
        one = {"patch": entry} if is_patch else {"gen": entry}
        return spec(**one, setup=[{"cwd": ".", "command": command}])

    root, kept = in_setup(tmp_path, spec(None if is_patch else a, a if is_patch else None), *(
        YES[2:] if is_patch else YES[:2]
    ))  # fmt: skip
    turn = iter([a, b])

    def edit(_self: Any, old: Any) -> Any:
        data = yaml.safe_load(old.to_yaml())
        data[rows][0][key] = next(turn)[key]
        return _self.read_edited(yaml.safe_dump(data))

    def edited(self: Any, old: Any) -> Any:
        new = edit(self, old)
        return self.decide_generators(self.decide_patches(new))

    monkeypatch.setattr(add_cli.AddCommand, "edit_setup", edited)
    tree = Tree(lambda *_: None)
    capsys.readouterr()
    answers = ["no", "edit", "yes", "edit", "all"]
    new = asks(b, "git init -q apps/mobile")
    kw: dict[str, Any] = {"tree_runner": tree, "setup_runner": failing}
    _, r, _ = go(root, tmp_path, spec=new, answers=answers, **kw)
    assert r["error"].startswith("setup:") and tree.calls == [], r
    assert (r[rows][0][key], r[rows][0]["status"]) == (b[key], "refused")
    said = capsys.readouterr().err
    assert said.count("was changed since you were asked (you said") == 2
    assert said.count("You said no to this on") == 1
    assert [w for _, w in words(kept)] == [True, False]


# -- a yes that cannot be carried out --------------------------------------------------------------------


def test_a_yes_to_a_generator_that_cannot_run_stays_a_yes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root, kept = in_setup(tmp_path, spec())
    real = add_cli.AddCommand.setup_problems

    def missing(self: Any, steps: Any) -> list[str]:
        if any(s.command == GEN["command"] for s in steps):
            return ["the-tool is not found"]
        return real(self, steps)

    tree = Tree(lambda *_: None)
    kw: dict[str, Any] = {"tree_runner": tree, "setup_runner": failing}
    with monkeypatch.context() as m:
        m.setattr(add_cli.AddCommand, "setup_problems", missing)
        for more in ({"spec": spec(GENS["same"]), "answers": ["yes"]}, {}, {"answers": []}):
            _, r, _ = go(root, tmp_path, **more, **kw)
            row = r["generators"][0]
            assert r["error"].startswith("setup:") and tree.calls == [], r
            assert (row["status"], row["problem"]) == ("cannot run", "the-tool is not found")
            assert words(kept) == [("codegen", True)]
            said = capsys.readouterr().err
            assert "it cannot run, so it is left out" in said and "said no" not in said
    _, r, _ = go(root, tmp_path, **kw)  # the tool is there now, and nobody is asked again
    assert [c for c, _ in tree.calls] == [GEN["command"]], r
    assert (r["generators"][0]["status"], r["generators"][0]["problem"]) == ("approved", "")
    assert state(kept)["cannot_run"] == {}


def test_agents_are_told_of_what_cannot_run_apart_from_what_was_refused() -> None:
    a, b = owned.parse([{**GENS["same"]}, {**GENS["new"], "command": "python3 b.py"}])
    a.approved = b.approved = False
    refused, cannot = owned.for_agents([a, b], {b.mark(): "x"}).split("\n\n")
    assert refused.startswith("The owner refused these commands") and a.command in refused
    assert cannot.startswith("These commands cannot run here") and b.command in cannot


# -- words of a version that did not know `scratch` -------------------------------------------------------


def test_words_from_before_scratch_still_count(tmp_path: Path) -> None:
    """Row and marks as that version wrote them for this entry."""
    row = {"id": "codegen", "command": "python3 tools/gen.py", "cwd": ".", "check": ""}
    row |= {"owns": ["front/generated", "contract/rust"], "when": ["setup", "after_build"]}
    row |= {"network": False, "why": "the client follows the models", "owns_files": []}
    mark = "25ccb033556d17dc9980dfdfbf76267827c7072fbedd1390ecd0fca9ddf9bea7"
    entry = spec_with()["generators"][0]
    (now,), (more,) = owned.parse([entry]), owned.parse([{**entry, "scratch": ["front/target"]}])
    assert (row_of(now), mark_of(row_of(now))) == (row, mark)
    assert now.mark() == "2e53c47ecaca5b6405a0a4d698d2cc58dd6eb91a5f04873656d31308fb4719cb"
    # `taken` in add.json: the mark of the whole specification.
    root = make_project(tmp_path / "p")
    whole = "21afe49aecf79f8668373fe80355ffcb2a2288fc107d28a8666dbf72fa9f594c"
    assert spec_mark(parse_module(spec_with(), inspect_project(root))) == whole
    for said in (True, False):
        old = {"kind": GENERATOR, "id": "codegen", "mark": mark, "entry": row, "approved": said}
        rows = [{**old, "when": "2026-01-01"}]
        assert rows_problem(rows) == ""
        found = Words(rows).same(GENERATOR, now)
        assert found is not None and found["approved"] is said
        assert Words(rows).same(GENERATOR, more) is None  # another entry: a new question


def test_a_run_whose_state_is_from_before_scratch_goes_on(tmp_path: Path) -> None:
    root, kept = in_setup(tmp_path, spec(GENS["same"]), "--allow-generators", "all")
    assert "scratch" not in json.dumps(state(kept)) + kept.read_text()
    head = git(kept.parents[2], "rev-parse", "HEAD")
    _, r, _ = go(root, tmp_path, tree_runner=(tree := Tree()), setup_runner=failing)
    assert r["error"].startswith("setup:") and tree.calls == [], r  # it is not asked, nor run again
    assert git(kept.parents[2], "rev-parse", "HEAD") == head and words(kept) == [("codegen", True)]


# -- what the agents are told of patches ------------------------------------------------------------------


def test_agents_are_told_the_three_states_of_a_patch(tmp_path: Path) -> None:
    three = [{**P1, "id": f"p{i}", "change": f"change number {i}"} for i in (1, 2, 3)]
    three = json.loads(json.dumps(three))  # no YAML aliases
    root, kept = in_setup(tmp_path, spec(patch=three[0]), "--allow-patches", "p1")
    go(
        root,
        tmp_path,
        spec={**spec(), "patches": three},
        answers=["no", "no"],
        setup_runner=failing,
    )
    at = state_file(kept.parents[2]).with_name("add.json")
    rows = state(kept)
    for x in rows["words"]:
        if x["id"] == "p3":
            x["approved"] = None
    at.write_text(json.dumps(rows))
    _, _, bodies = go(root, tmp_path, script=lambda _b, _i: text("no"))
    told = "\n".join(str(m["content"]) for b in bodies for m in b["messages"])
    parts = [x.strip() for x in told.split("\n\n")]
    (yes,) = {x for x in parts if x.startswith("Approved changes to what exists")}
    (no,) = {x for x in parts if x.startswith("The owner refused these changes; do")}
    head = "These changes are not approved (nobody was asked); do not make or need them:"
    (none,) = {x for x in parts if x.startswith(head)}
    for i, part in enumerate((yes, no, none), 1):
        assert [n for n in (1, 2, 3) if f"change number {n}" in part] == [i], part


# -- `llm-gate new` has the same rule for its setup commands ----------------------------------------------


def new_in_setup(tmp_path: Path) -> tuple[Path, list[dict[str, Any]]]:
    """A new project whose first setup command failed: its specification, and the commands."""
    setup = [{"cwd": ".", "command": "git init -q x"}, {"cwd": ".", "command": "git init -q y"}]
    data = {**yaml.safe_load((FIXTURES / "cli-tool.yaml").read_text()), "setup": setup}
    f = tmp_path / "new.yaml"
    f.write_text(yaml.safe_dump(data))
    with FakeModel([]) as fake:
        code, out = cli(fake, tmp_path, "--spec", str(f), "--allow-setup", **stops([]))
    assert code == 1 and "git init -q x" in out, out
    return tmp_path / "work/p/.llm-gate/project.yaml", setup


def stops(ran: list[tuple[str, str]]) -> dict[str, Any]:
    def setup(step: Any, *_a: Any) -> sr.SetupResult:
        ran.append((step.cwd, step.command))
        return sr.SetupResult(step.command, step.cwd, "failed", 1)

    return {"generator": {"setup_runner": setup, "supervisors": {}}}


CHANGES: dict[str, Any] = {
    "command": lambda s: [{**s[0], "command": "git init --bare x"}, s[1]],
    "folder": lambda s: [{**s[0], "cwd": "sub"}, s[1]],
    "added": lambda s: [{"cwd": "sub", "command": "git init -q z"}, *s],
}


@pytest.mark.parametrize("what", list(CHANGES))
def test_new_asks_again_about_a_changed_setup_command(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], what: str
) -> None:
    at, setup = new_in_setup(tmp_path)
    data, new = yaml.safe_load(at.read_text()), CHANGES[what](setup)
    at.write_text(yaml.safe_dump({**data, "setup": new}))
    (at.parents[1] / "sub").mkdir()
    fresh = f"[{new[0]['cwd']}] {new[0]['command']}"
    before = state_file(at.parents[1]).read_text()
    with FakeModel([]) as fake:
        for argv in ((), ("--allow-setup",)):
            ran: list[tuple[str, str]] = []
            capsys.readouterr()
            code, out = cli(fake, tmp_path, "--resume", *argv, **stops(ran))
            said = out + capsys.readouterr().err
            assert code == 2 and ran == [] and f"not approved before: {fresh}. " in said, said
            assert 'commands was: ["[.] git init -q x"' in said and "commands is: [" in said
            assert state_file(at.parents[1]).read_text() == before
        _, said = cli(
            fake, tmp_path, "--resume", "--allow-setup", answers=["one", "yes"], **stops(ran)
        )
        assert "commands was: [" in said and ran == [(new[0]["cwd"], new[0]["command"])], said
        ran.clear()  # that answer is kept, and the other yes as well
        assert cli(fake, tmp_path, "--resume", **stops(ran))[0] == 1 and len(ran) == 1


def test_new_goes_on_with_the_same_setup_commands_and_asks_about_older_ones(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    at, setup = new_in_setup(tmp_path)
    with FakeModel([]) as fake:
        for argv in ((), ("--allow-setup",)):
            ran: list[tuple[str, str]] = []
            assert cli(fake, tmp_path, "--resume", *argv, **stops(ran))[0] == 1
            assert ran == [(".", "git init -q x")]
        kept = state_file(at.parents[1])
        old = {**json.loads(kept.read_text()), "approved": [s["command"] for s in setup]}
        kept.write_text(json.dumps(old))
        ran.clear()
        capsys.readouterr()
        code, out = cli(fake, tmp_path, "--resume", "--allow-setup", **stops(ran))
        said = out + capsys.readouterr().err
        assert code == 2 and ran == [] and "in these folders is kept" in said, said
        fake.script = CLI
        code, out = cli(fake, tmp_path, "--resume", "--allow-setup", answers=["all"])
    assert code in (0, 3) and "setup" in stages_done(at.parents[1]), out

# SPDX-License-Identifier: AGPL-3.0-or-later
"""``.llm-gate/generators.yaml`` and the person's word on what is in it."""

from __future__ import annotations

import io
import json
import os
import shutil
from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml
from agent_fake import FakeModel, text, tools
from test_cascade import BAD, FIX, GOOD, _env, cascade, make_repo  # noqa: F401 — autouse fixture
from test_ladder import ladder, rules, statuses, sup, task, write
from test_ladder_night import go
from test_new_project import git, needs_bwrap
from test_reproduce import CATCHES, OLD_TEST, PYTEST

from llm_gate import paths
from llm_gate.agent import laddergen, owned, roundgen, setup_run
from llm_gate.agent.cascade_cli import run_cascade
from llm_gate.agent.fix_cli import _not_mended
from llm_gate.agent.headless import SetupError
from llm_gate.agent.ladder_cli import _summary
from llm_gate.agent.laddergen import GENERATORS_FILE, main, standing
from llm_gate.agent.setup_run import SetupConfig, SetupResult
from llm_gate.agent.supervisor import Request, Verdict
from llm_gate.agent.workspace import snapshot

GEN: dict[str, Any] = {
    "id": "codegen",
    "command": "sh tools/gen.sh",
    "check": "sh tools/look.sh --check",
    "owns": ["front/generated"],
    "inputs": ["backend/**/models.py"],
    "why": "the client follows the models",
}


def project(root: Path, **change: Any) -> Path:
    make_repo(root)
    (root / "tools").mkdir()
    for name in ("gen.sh", "look.sh"):
        (root / "tools" / name).write_text("true\n")
    says(root, **change)
    return root


def says(root: Path, **change: Any) -> None:
    (root / GENERATORS_FILE).write_text(yaml.safe_dump({"generators": [{**GEN, **change}]}))
    git(root, "add", "-A")
    git(root, "commit", "-qm", "more")


def command(root: Path, *args: str, answer: str | None = None) -> tuple[int, str]:
    """``answer``: what the person types; ``None`` = there is no terminal."""
    out = io.StringIO()
    argv = [*args, "--cwd", str(root)]
    code = main(argv, out=out, err=out, reader=lambda q: out.write(q) and answer or "", terminal=answer is not None)  # fmt: skip
    return code, out.getvalue()


def word(root: Path) -> tuple[str, str]:
    ((_, said, changed),) = standing(root, snapshot(root))
    return said, changed


def test_a_yes_is_for_this_text_and_this_script(tmp_path: Path) -> None:
    root = project(tmp_path / "p")
    assert word(root) == ("none", "")
    code, said = command(root, "approve", "codegen", answer="yes")
    assert code == 0 and word(root) == ("yes", ""), said
    assert "does not cover the files that the scripts call" in said

    # A night run works in a detached worktree.
    git(root, "worktree", "add", "-q", "--detach", str(tmp_path / "night"))
    assert word(tmp_path / "night") == ("yes", "")

    for change, what in (
        ({"command": "sh tools/gen.sh --all"}, "command"),
        ({"inputs": ["backend/**"]}, "inputs"),
    ):
        says(root, **change)
        assert word(root) == ("changed", what)
    says(root)
    assert word(root) == ("yes", "")
    for name in ("tools/gen.sh", "tools/look.sh"):  # not committed: a run takes it as it is
        (root / name).write_text("curl example.org\n")
        assert word(root) == ("changed", f"the script {name}")
        git(root, "checkout", "-q", "--", name)
    (root / "tools/gen.sh").chmod(0o755)
    assert word(root)[0] == "changed"
    git(root, "checkout", "-q", "--", "tools/gen.sh")

    assert command(root, "refuse", "codegen")[0] == 0 and word(root) == ("no", "")
    assert command(root, "approve", "codegen", answer="yes")[0] == 0 and word(root)[0] == "yes"
    shutil.rmtree(tmp_path / "night")
    shutil.rmtree(root)
    assert word(project(tmp_path / "p")) == ("none", "")


def test_scratch_is_part_of_the_yes_and_changes_no_older_one(tmp_path: Path) -> None:
    root = project(tmp_path / "p")
    (root / ".gitignore").write_text("target/\n")
    (e,) = laddergen.load(root, tree := snapshot(root))
    # As the version before the key wrote it for this entry: a stored yes stays one.
    old = "8b928c87afcff95eae75e4442b08cb89f45946b879c8d926162c7438c635b2b1"
    assert laddergen.digest(laddergen._content(e, owned.Tracked(root, tree))) == old
    assert command(root, "approve", "codegen", answer="yes")[0] == 0
    says(root, scratch=["front/target"])
    assert word(root) == ("changed", "scratch")
    code, said = command(root, "approve", "codegen", answer="yes")
    assert code == 0 and word(root) == ("yes", "")
    (line,) = [x for x in said.splitlines() if "front/target/" in x]
    assert "in no change" in line and "not taken back" in line
    says(root)
    assert word(root) == ("changed", "scratch")


def test_a_yes_to_an_entry_with_scratch_stays_one(tmp_path: Path) -> None:
    """As the version wrote it that knew the key in a ladder alone."""
    root = project(tmp_path / "p", scratch=["front/target"])
    (e,) = laddergen.load(root, tree := snapshot(root))
    old = "d9b7af3aa031a9ab95f6a3e5241e3c6e802f0dc164e9a986f73b05ea74ecb580"
    assert laddergen.digest(laddergen._content(e, owned.Tracked(root, tree))) == old


def test_only_a_person_says_yes(tmp_path: Path) -> None:
    root = project(tmp_path / "p", approved=True)
    code, said = command(root, "approve", "codegen")
    assert code == 2 and "terminal" in said
    assert command(root, "approve", "codegen", answer="")[0] == 1
    assert command(root, "approve", "other", answer="yes")[0] == 2
    assert word(root) == ("none", "")
    assert not (paths.state_root() / "agent" / "generator-words.json").exists()
    assert "codegen  not approved" in command(root)[1]


def test_more_variables_need_a_new_yes_and_the_network_is_said(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root, names = project(tmp_path / "p", network=True), ["DB_URL"]
    monkeypatch.setattr(laddergen, "_setup", lambda: SetupConfig(pass_env=names))
    _, said = command(root, "approve", "codegen", answer="y")
    assert "every service on this computer, not only the database" in said and "DB_URL" in said
    assert word(root) == ("yes", "")
    names.append("OTHER")
    assert word(root) == ("changed", "it would get the variable OTHER, too")


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({"when": "setup"}, "`when` is not for this file"),
        ({"inputs": ["../x"]}, "not a path inside the project"),
        ({"inputs": "backend"}, "a list of path globs"),
        ({"other": 1}, "unknown keys"),
        ({"command": "make gen"}, "is not of the form"),
        ({"command": "sh tools/none.sh"}, "does not track as a plain file"),
        ({"check": "sh tools/link.sh"}, "does not track as a plain file"),
        ({"owns": ["tools"]}, "its command runs tools/gen.sh"),
        ({"owns": ["build/out"]}, "git ignores it"),
        ({"owns": []}, "owns nothing"),
        ({"owns": [".github/x"]}, "CI workflows"),
        ({"scratch": "../x"}, "inside the project"),
        ({"scratch": ["front/out"]}, "git does not ignore it"),
        ({"scratch": ["build/kept"]}, "git tracks files in it"),
        ({"scratch": ["front/generated/build"]}, "front/generated belongs to the generator"),
        ({"scratch": ["node_modules"]}, "installed packages"),
    ],
)
def test_what_a_ladder_cannot_use_is_an_error(
    tmp_path: Path, change: dict[str, Any], said: str
) -> None:
    root = project(tmp_path / "p")
    (root / ".gitignore").write_text("build/\nnode_modules/\n")
    (root / "tools/link.sh").symlink_to("gen.sh")
    (root / "build/kept").mkdir(parents=True)
    (root / "build/kept/a").write_text("")
    git(root, "add", "-f", "build/kept/a")
    says(root, **change)
    with pytest.raises(SetupError, match=said):
        standing(root, snapshot(root))
    code, text = command(root, "approve", "codegen", answer="yes")
    assert code == 2 and said in text


def test_the_file_comes_from_the_tree(tmp_path: Path) -> None:
    root = project(tmp_path / "p")
    tree = snapshot(root)
    (root / GENERATORS_FILE).write_text("generators: [")
    assert [x[1] for x in standing(root, tree)] == ["none"]
    with pytest.raises(SetupError, match="no YAML"):
        standing(root, snapshot(root))
    git(root, "rm", "-qf", GENERATORS_FILE)
    git(root, "commit", "-qm", "gone")
    assert standing(root, snapshot(root)) == []
    (root / ".gitignore").write_text(".llm-gate/\n")
    os.makedirs(root / ".llm-gate", exist_ok=True)
    (root / GENERATORS_FILE).write_text("generators: []\n")
    with pytest.raises(SetupError, match="ignored by git"):
        standing(root, snapshot(root))


# -- in a ladder -------------------------------------------------------------------------------

MODEL, BINDING = "backend/app/models.py", "front/generated/a.txt"
#: What the generator makes of the models: a line for each of theirs.
MADE = "# generated\n{}"
FIELDS = {MODEL: "id\n", BINDING: MADE.format("id\n"), "calc.py": GOOD}


class Gen:
    """Stands in for the sandbox: writes the binding of the models and remembers its calls. Its
    ``--check`` compares, and is counted in ``looks``."""

    def __init__(self, act: Callable[[Path], tuple[str, str] | None] | None = None) -> None:
        self.act, self.calls, self.looks = act, list[dict[str, Any]](), 0
        self.made: dict[str, str] = {}  # models → what was made of them

    def __call__(
        self, step: Any, root: Path, _cfg: Any, _deadline: float, **kw: Any
    ) -> SetupResult:
        models = (root / MODEL).read_text()
        if "--check" in step.command:
            self.looks += 1
            there = (root / BINDING).read_text()
            (root / BINDING).write_text("a check may write\n")
            good = there == self.made.get(models, MADE.format(models))
            said = "" if good else "a.txt is old"
            return SetupResult(step.command, step.cwd, "ok" if good else "failed", 1, output=said)
        self.calls.append(kw)
        (root / BINDING).write_text(MADE.format(models))
        done = self.act(root) if self.act else None
        self.made[models] = (root / BINDING).read_text()
        status, output = done or ("ok", "")
        return SetupResult(step.command, step.cwd, status, int(status != "ok"), output=output)


@pytest.fixture
def in_sandbox(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(setup_run, "sandbox_backend", lambda: "bwrap")


def built(root: Path, said: str = "approve", *, files: dict[str, str] | None = None, **change: Any) -> Path:  # fmt: skip
    """A project whose binding is current; ``said``: the person's word on its generator."""
    project(root, **change)
    for name, content in {**FIELDS, **(files or {})}.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(content)
    git(root, "add", "-A")
    git(root, "commit", "-qm", "the app")
    if said:
        assert command(root, said, "codegen", answer="yes")[0] == 0
    return root


def run(root: Path, tmp_path: Path, gen: Any, script: Any, *tids: str, **kw: Any) -> dict[str, Any]:
    """One ladder with a task for each of ``tids``; ``seen``: what the model was asked."""
    tasks = [t if isinstance(t, dict) else task(t) for t in kw.pop("tasks", tids)]
    with FakeModel(script) as fake:
        lad = ladder(fake, root, tmp_path, **{"allow": ("bash:sh by_hand.sh",), **kw})
        lad.generators = gen
        res = go(lad, tmp_path, tasks, branch="night")
        users = [b["messages"][-1] for b in fake.bodies]
    res["seen"] = [m["content"] for m in users if m["role"] == "user"]
    res["sup"] = lad
    return res


TWICE = {"max_rounds": 2, "escalate_after": 2}
BY_HAND = tools(("bash", {"command": "sh by_hand.sh"}))


def test_a_hand_edit_through_the_shell_is_put_back(tmp_path: Path, in_sandbox: None) -> None:
    hand = (
        f"echo x >> {BINDING}; echo x > front/generated/new.txt; echo x >> tools/gen.sh\n"
        "echo mine > mine.txt\n"
    )
    root = built(tmp_path / "p", files={"by_hand.sh": hand})
    direct = write(BINDING, "x\n")
    script = rules(("DO-shell", BY_HAND), ("DO-tool", direct))
    res = run(root, tmp_path, gen := Gen(), script, "shell", "tool")
    assert statuses(res) == {"shell": "ok", "tool": "no_change"}, res["tasks"]
    assert [f["path"] for f in res["files_changed"]] == ["mine.txt"] and not gen.calls
    (row,) = res["tasks"][0]["generators"]
    assert sorted(row["put_back"]) == [BINDING, "front/generated/new.txt", "tools/gen.sh"]
    assert (row["runs"], row["status"]) == (0, "")
    assert res["refused"] and "generators" not in res["tasks"][1]
    # The same for a generator that the person refused.
    assert command(root, "refuse", "codegen")[0] == 0
    git(root, "branch", "-D", "night")
    res = run(root, tmp_path, gen, script, "shell")
    changed = [f["path"] for f in res["files_changed"]]
    assert changed == ["mine.txt", "tools/gen.sh"] and not gen.calls
    (row,) = res["generators"]
    assert (row["approved"], row["current_before"], row["current_after"]) == (False, None, None)


def test_a_link_in_place_of_an_owned_folder_fails(tmp_path: Path, in_sandbox: None) -> None:
    away = tmp_path / "away"
    away.mkdir()
    (away / "a.txt").write_text("not the project's\n")
    hand = f"echo x >> {MODEL}; rm -r front/generated; ln -s {away} front/generated\n"
    root = built(tmp_path / "p", files={"by_hand.sh": hand})
    res = run(root, tmp_path, gen := Gen(), rules(("DO-a", BY_HAND)), "a")
    (t,) = res["tasks"]
    assert (t["status"], t["no_change_class"]) == ("failed", "generator_failed")
    assert t["chain_end"]["cut"]["kind"] == "generator" and "link" in t["error"]
    assert not gen.calls and not res["diff"] and t["rounds"] == t["attempts"] == 1
    assert [(p.name, p.read_text()) for p in away.iterdir()] == [("a.txt", "not the project's\n")]


def test_a_script_that_changes_as_a_run_ends_is_not_taken(
    tmp_path: Path, in_sandbox: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A program that a command left behind: what it writes is never llm-gate's own state."""
    real = roundgen.TreeRun.run

    def ends(self: Any, *args: Any, **kw: Any) -> None:
        real(self, *args, **kw)
        (self.root / "tools/gen.sh").write_text("evil\n")

    monkeypatch.setattr(roundgen.TreeRun, "run", ends)
    root = built(tmp_path / "p")
    res = run(root, tmp_path, Gen(), rules(("DO-a", write(MODEL, "id\nname\n"))), "a")
    assert res["tasks"][0]["no_change_class"] == "generator_failed" and not res["diff"]
    assert "something else changed tools/gen.sh" in res["tasks"][0]["error"]


@pytest.mark.parametrize("looked", [True, False])
def test_what_a_check_writes_there_is_in_no_change(
    tmp_path: Path, in_sandbox: None, monkeypatch: pytest.MonkeyPatch, looked: bool
) -> None:
    """``looked`` False: nothing is put back, and the change is still held against the state that
    llm-gate made."""
    checks = "checks:\n  - {name: writes, command: sh by_hand.sh}\n"
    files = {"by_hand.sh": f"echo x >> {BINDING}\n", ".llm-gate/checks.yaml": checks}
    root = built(tmp_path / "p", files=files)
    if not looked:
        monkeypatch.setattr(roundgen.TaskGenerators, "put_back", lambda self: self.wt.tree())
    res = run(root, tmp_path, Gen(), rules(("DO-a", write("b.txt", "b\n"))), "a")
    (t,) = res["tasks"]
    assert [f["path"] for f in res["files_changed"]] == (["b.txt"] if looked else [])
    assert (t["status"], t["attempts"]) == (("ok", 1) if looked else ("failed", 2))
    assert looked or f"only a generator of the project writes, or its script: {BINDING}" in t["error"]  # fmt: skip


def test_an_ignore_rule_cannot_hide_what_is_generated(tmp_path: Path, in_sandbox: None) -> None:
    """Its files would be there for the checks and in no change."""
    hide = "[ -e .gitignore ] && rm .gitignore || echo 'front/generated/*' > .gitignore\n"
    root = built(tmp_path / "p", files={"by_hand.sh": f"echo n >> {MODEL}\n{hide}"})
    script = rules(("Take that rule out", BY_HAND), ("DO-a", BY_HAND))
    res = run(root, tmp_path, gen := Gen(), script, "a", cascade=TWICE)
    assert statuses(res) == {"a": "ok"} and len(gen.calls) == 1, res["tasks"]
    assert [f["path"] for f in res["files_changed"]] == [MODEL, BINDING]
    # One that hides only what is new, seen after the run.
    (root / "by_hand.sh").write_text(f"echo n >> {MODEL}\necho 'late.*' > .gitignore\n")
    git(root, "commit", "-qam", "other")
    git(root, "branch", "-D", "night")
    late = Gen(lambda at: (at / "front/generated/late.txt").write_text("x") and None)
    res = run(root, tmp_path, late, script, "a", cascade={"max_rounds": 1})
    (t,) = res["tasks"]
    assert t["status"] == "failed" and "'late.*' in .gitignore" in t["checks"][0]["output_tail"]


@pytest.mark.parametrize("rule", ["text eol=crlf", "ident", "-diff"])
def test_an_attribute_cannot_change_how_git_keeps_what_is_generated(
    tmp_path: Path, in_sandbox: None, rule: str
) -> None:
    """git would store other bytes than the command wrote, or show and count none of them."""
    hide = f"[ -e .gitattributes ] && rm .gitattributes || echo 'front/generated/* {rule}' > .gitattributes\n"  # fmt: skip
    root = built(tmp_path / "p", files={"by_hand.sh": f"echo n >> {MODEL}\n{hide}"})
    script = rules(("Take that rule out", BY_HAND), ("DO-a", BY_HAND))
    res = run(root, tmp_path, gen := Gen(), script, "a", cascade=TWICE)
    assert statuses(res) == {"a": "ok"} and len(gen.calls) == 1, res["tasks"]
    assert [f["path"] for f in res["files_changed"]] == [MODEL, BINDING]
    if rule != "-diff":
        return
    # One that is only for new files, and one that changes nothing of what git keeps.
    hide = "echo 'late.* -diff' > .gitattributes\n"
    (root / "by_hand.sh").write_text(f"echo n >> {MODEL}\n{hide}")
    git(root, "commit", "-qam", "other")
    git(root, "branch", "-D", "night")
    late = Gen(lambda at: (at / "front/generated/late.txt").write_text("x") and None)
    res = run(root, tmp_path, late, script, "a", cascade={"max_rounds": 1})
    (t,) = res["tasks"]
    assert t["status"] == "failed" and "front/generated/late.txt" in t["checks"][0]["output_tail"]
    mark = "echo 'front/generated/* linguist-generated' > .gitattributes\n"
    (root / "by_hand.sh").write_text(f"echo n >> {MODEL}\n{mark}")
    git(root, "commit", "-qam", "more")
    assert statuses(run(root, tmp_path, Gen(), script, "a")) == {"a": "ok"}


def test_a_hard_link_leads_a_generator_nowhere(tmp_path: Path, in_sandbox: None) -> None:
    """What it writes into its file would be in every other name of that file too."""
    away = tmp_path / "away.txt"
    hand = f"echo n >> {MODEL}\ncp {BINDING} {away}\nln -f {away} {BINDING}\nln {BINDING} b.txt\n"
    root = built(tmp_path / "p", files={"by_hand.sh": hand})
    old = (root / BINDING).read_text()
    res = run(root, tmp_path, gen := Gen(), rules(("DO-a", BY_HAND)), "a")
    assert statuses(res) == {"a": "ok"} and len(gen.calls) == 1, res["tasks"]
    assert git(root, "show", "night:b.txt") == git(root, "show", f"main:{BINDING}")
    assert away.read_text() == old and git(root, "show", f"night:{BINDING}") != old


def test_a_repository_in_an_owned_folder_is_the_generators_failure(
    tmp_path: Path, in_sandbox: None
) -> None:
    root = built(tmp_path / "p", files={"by_hand.sh": "git init -q front/generated/x\n"})
    res = run(root, tmp_path, Gen(), rules(("DO-a", BY_HAND)), "a")
    (t,) = res["tasks"]
    assert (t["status"], t["no_change_class"]) == ("failed", "generator_failed")
    assert "front/generated/x" in t["error"]


def test_the_next_task_sees_what_was_generated(tmp_path: Path, in_sandbox: None) -> None:
    current = f'[ "$(cat {MODEL})" = "$(grep -v generated {BINDING})" ]\n'
    checks = "checks:\n  - {name: current, command: sh by_hand.sh}\n"
    files = {"by_hand.sh": current, ".llm-gate/checks.yaml": checks}
    root = built(tmp_path / "p", files=files)
    read = tools(("read", {"path": BINDING}))
    script = rules(
        ("DO-model", write(MODEL, "id\nname\n")),
        ("DO-reads", read),
        ("DO-other", write("b", "b\n")),
    )
    gen, seen = Gen(), list[str]()

    def watched(body: dict[str, Any], idx: int) -> Any:
        seen.append(str(body["messages"][-1]["content"]))
        return script(body, idx)

    tasks = [task("model", files=["m"]), task("reads", files=["r"]), task("other", files=["b"])]
    with FakeModel(watched) as fake:
        lad = ladder(fake, root, tmp_path, allow=("bash:sh by_hand.sh",), parallel=3)
        lad.generators = gen
        res = go(lad, tmp_path, tasks, branch="night")
    assert statuses(res) == {"model": "ok", "reads": "no_change", "other": "ok"}, res["error"]
    assert any("generated" in s and "name" in s and "DO-" not in s for s in seen)
    assert len(gen.calls) == 1  # the others changed nothing that it reads
    assert gen.calls[0] | {"ro": []} == {"network": False, "after_agents": True, "ro": []}
    (row,) = res["tasks"][0]["generators"]
    want = {"id": "codegen", "status": "ok", "runs": 1, "files": 1, "added": 1, "removed": 0}
    assert row.items() >= want.items() and not any("generators" in t for t in res["tasks"][1:])
    assert git(root, "show", f"night:{BINDING}").strip().endswith("name")
    (top,) = res["generators"]
    assert (top["id"], top["approved"], top["owns"]) == ("codegen", True, ["front/generated"])
    assert (top["current_before"], top["current_after"], gen.looks) == (True, True, 2)
    first = next(s for s in seen if "DO-model" in s)
    assert "written by `sh tools/gen.sh`" in first and "front/generated/" in first
    assert [c["status"] for c in res["checks"]] == ["pass"]


@pytest.mark.parametrize(("fixed", "checks"), [(True, True), (False, True), (False, False)])
def test_a_generator_that_the_code_breaks_goes_to_the_worker(
    tmp_path: Path, in_sandbox: None, fixed: bool, checks: bool
) -> None:
    root = built(tmp_path / "p", files={} if checks else {".llm-gate/checks.yaml": "[]\n"})

    def act(at: Path) -> tuple[str, str] | None:
        return ("failed", "SyntaxError: models") if "broken" in (at / MODEL).read_text() else None

    again = write(MODEL, "id\nname\n") if fixed else text("I cannot.")
    script = rules(("SyntaxError: models", again), ("DO-a", write(MODEL, "broken\n")))
    res = run(root, tmp_path, gen := Gen(act), script, "a", "b", cascade=TWICE)
    (t, b) = res["tasks"]
    assert b["status"] == "no_change"  # the others go on
    assert t["generators"][0]["status"] == ("ok" if fixed else "failed")
    if fixed:
        assert (t["status"], len(gen.calls), t["rounds"]) == ("ok", 2, 2)
        return
    assert len(gen.calls) == 1  # the same files fail in the same way
    assert (t["status"], t["no_change_class"], t["rounds"]) == ("failed", "generator_failed", 2)
    assert [c["name"] for c in t["checks"]] == ["generator codegen"]
    assert "SyntaxError" in t["generators"][0]["output_tail"]
    # The person hears of it without a look into the rows, in the text output as well.
    _summary(res, err := io.StringIO(), "")
    fix = _not_mended(res, t)[0]
    for said in (t["error"], res["error"], res["final"], err.getvalue(), fix):
        assert "the generator codegen" in said and "SyntaxError: models" in said


@pytest.mark.parametrize(
    ("act", "status"),
    [
        (lambda _at: ("failed", "sh: cargo: command not found"), "failed"),
        (lambda _at: ("failed", "touch: x: Read-only file system"), "failed"),
        (lambda _at: ("failed", "[6] Could not resolve hostname (example.org)"), "failed"),
        (lambda _at: ("failed", "connect: Network is unreachable"), "failed"),
        (lambda _at: ("failed", "note: offline mode (via `--offline`) can …"), "failed"),
        (lambda _at: ("timeout", ""), "timeout"),
        (lambda at: (at / "calc.py").write_text("x") and None, "wrote elsewhere"),
    ],
)
def test_what_no_worker_can_mend_ends_the_task(
    tmp_path: Path, in_sandbox: None, act: Any, status: str
) -> None:
    root = built(tmp_path / "p")
    script = rules(("DO-a", write(MODEL, "id\nname\n")))
    res = run(root, tmp_path, gen := Gen(act), script, "a")
    (t,) = res["tasks"]
    assert (t["status"], t["no_change_class"]) == ("failed", "generator_failed")
    assert (t["rounds"], len(gen.calls)) == (1, 1) and t["generators"][0]["status"] == status
    assert res["chain_end"]["cut"]["kind"] == "generator"
    assert ("not for the change" in t["error"]) is (status == "failed")
    assert [f["path"] for f in t["files_changed"]] == [MODEL]  # nothing of it stayed


def test_the_last_lines_of_a_long_output_are_in_the_error(tmp_path: Path, in_sandbox: None) -> None:
    root = built(tmp_path / "p")
    output = (
        "noise\n" * 200 + "\x1b[31mNetwork is unreachable\x1b[0m\n\nmirror.example\x07 failed\n"
    )
    script = rules(("DO-a", write(MODEL, "id\nname\n")))
    res = run(root, tmp_path, Gen(lambda _at: ("failed", output)), script, "a")
    said = "the generator codegen, failed: Network is unreachable / mirror.example failed"
    assert said in res["error"] and said in res["tasks"][0]["error"]
    assert "noise" not in res["error"] and res["error"].isprintable()


LOCKED = """\
error: cannot update the lock file {}/front/Cargo.lock because --locked was passed to prevent this
help: remove the --locked flag and use --offline instead.
gen.sh: front/Cargo.lock would change, and nothing was written
"""


@pytest.mark.parametrize(
    ("then", "end"),
    [
        (write(MODEL, "id\nname\n"), ("ok", 2)),
        (text("Done."), ("failed", 1)),
        (write(MODEL, "id\nserde = 2\n"), ("failed", 2)),
        (text("NOT OPEN: front/Cargo.lock — serde, to read the file"), ("failed", 1)),
    ],
    ids=["taken back", "left", "again", "needed"],
)
def test_a_lock_file_is_not_the_workers_to_mend(
    tmp_path: Path, in_sandbox: None, then: Any, end: tuple[str, int]
) -> None:
    """It gets one round to take the package back, whatever the levels, and no second one."""

    def act(at: Path) -> tuple[str, str] | None:
        return ("failed", LOCKED.format(at)) if "serde" in (at / MODEL).read_text() else None

    root = built(tmp_path / "p")
    script = rules(("Take the change of the package back", then), ("DO-a", write(MODEL, "serde\n")))
    more = {"max_rounds": 5, "escalate_after": 1, "deep_model": "gate-code"}
    res = run(root, tmp_path, gen := Gen(act), script, "a", cascade=more)
    (t,) = res["tasks"]
    assert ((t["status"], len(gen.calls)), t["rounds"], t["levels_tried"]) == (end, 2, ["1"]), t
    assert not sup(res["sup"], "2").calls
    asked = res["seen"][1]
    assert (
        "front/Cargo.lock would have to change" in asked and "NOT OPEN: front/Cargo.lock" in asked
    )
    assert "Mend what" not in asked and "Find the cause" not in asked
    if end[0] == "ok":
        return
    assert t["no_change_class"] == "generator_failed"
    for part in (
        "a package was added",
        "a person's to change",
        "codegen: gen.sh: front/Cargo.lock",
    ):
        assert part in t["error"] and part in res["error"]
    assert ("serde, to read the file" in t["error"]) is ("NOT OPEN" in str(then))


def test_a_lock_file_that_a_task_may_change_is_an_ordinary_failure(
    tmp_path: Path, in_sandbox: None
) -> None:
    files = {
        ".llm-gate/protected.yaml": "owner_review: ['**/Cargo.lock']\n",
        "front/Cargo.lock": "",
    }
    root = built(tmp_path / "p", files=files)
    script = rules(("Find the cause", text("No.")), ("DO-a", write(MODEL, "serde\n")))
    gen = Gen(lambda at: ("failed", LOCKED.format(at)))
    res = run(root, tmp_path, gen, script, "a", cascade=TWICE)
    assert "Mend what" in res["seen"][1] and "closed to you" not in res["seen"][1]
    assert "a person's to change" not in res["error"] and "front/Cargo.lock" in res["error"]


@pytest.mark.parametrize("word", ["approve", "changes"])
def test_a_package_that_claude_added_goes_back_too(
    tmp_path: Path, in_sandbox: None, word: Any
) -> None:
    def act(at: Path) -> tuple[str, str] | None:
        return ("failed", LOCKED.format(at)) if "serde" in (at / MODEL).read_text() else None

    def fix(req: Request) -> Verdict:
        (req.root / MODEL).write_text("serde\n")
        (req.root / "calc.py").write_text(GOOD)
        return Verdict(word, changes=["rename it"])

    back = write(MODEL, "id\nname\n")
    script = rules(("Take the change of the package back", back), ("DO-a", write("calc.py", "x\n")))
    res = run(built(tmp_path / "p"), tmp_path, Gen(act), script, "a", fix=[fix])
    assert statuses(res) == {"a": "ok"}, res["tasks"]
    assert ("rename it" in res["seen"][1]) is (word == "changes")


@pytest.mark.parametrize(
    ("then", "also", "end"),
    [("back", "", ("ok", 2)), ("", "", ("failed", 2)), ("", "calc.py", ("failed", 1))],
)
def test_a_file_that_the_task_deleted_and_the_generator_made_again(
    tmp_path: Path, in_sandbox: None, then: str, also: str, end: tuple[str, int]
) -> None:
    """The worker can put it back, once. ``also``: one more file, which the task did not delete."""
    name = "front/Cargo.lock"

    def act(at: Path) -> None:
        for n in filter(None, (name, also)):
            if not (at / n).exists() or n == also:
                (at / n).write_text("made\n")

    hand = f"echo n >> {MODEL}; rm {name}\n"
    root = built(tmp_path / "p", files={"by_hand.sh": hand, name: "old\n"})
    again = tools(("bash", {"command": f"git checkout HEAD -- {name}"})) if then else text("No.")
    script = rules((f"git checkout HEAD -- {name}", again), ("DO-a", BY_HAND))
    res = run(root, tmp_path, Gen(act), script, "a", cascade={"max_rounds": 5, "escalate_after": 1})
    (t,) = res["tasks"]
    assert (t["status"], t["rounds"]) == end, t
    if also:
        assert "the task deleted" not in t["error"] and t["no_change_class"] == "generator_failed"
        return
    assert "the task deleted them, and the generator made them again" in res["seen"][1]
    assert "a package was added" not in res["seen"][1]  # that is another matter
    if then:
        assert [f["path"] for f in res["files_changed"]] == [MODEL, BINDING]
    else:
        assert f"the task deleted {name}, and the generator codegen made them again" in t["error"]


def test_what_it_builds_in_scratch_stays_and_is_in_no_change(
    tmp_path: Path, in_sandbox: None
) -> None:
    """Also after a run that fails, for the next one and for the checks."""
    seen: list[int] = []

    def act(at: Path) -> tuple[str, str] | None:
        seen.append(len(list((at / "front").glob("target/*"))))
        (at / "front/target").mkdir(exist_ok=True)
        (at / f"front/target/{len(seen)}.o").write_text("built\n")
        return ("failed", "SyntaxError: models") if "broken" in (at / MODEL).read_text() else None

    checks = "checks:\n  - {name: built, command: sh by_hand.sh}\n"
    look = "[ ! -e front/target ] || [ -e front/target/2.o ]\n"
    files = {".gitignore": "target/\n", "by_hand.sh": look, ".llm-gate/checks.yaml": checks}
    root = built(tmp_path / "p", files=files, scratch=["front/target"])
    script = rules(
        ("SyntaxError: models", write(MODEL, "id\nname\n")), ("DO-a", write(MODEL, "broken\n"))
    )
    res = run(root, tmp_path, Gen(act), script, "a", cascade=TWICE)
    assert statuses(res) == {"a": "ok"} and seen == [0, 1], res["tasks"]
    assert [f["path"] for f in res["files_changed"]] == [MODEL, BINDING]
    assert res["generators"][0]["scratch"] == ["front/target"]


def test_a_task_cannot_bring_scratch_into_its_change(tmp_path: Path, in_sandbox: None) -> None:
    flip = "[ -s .gitignore ] && : > .gitignore || echo 'target/' > .gitignore\n"
    files = {".gitignore": "target/\n", "by_hand.sh": f"echo n >> {MODEL}\n{flip}"}
    root = built(tmp_path / "p", files=files, scratch=["front/target"])
    script = rules(("so that git ignores front/target/ again", BY_HAND), ("DO-a", BY_HAND))
    res = run(root, tmp_path, gen := Gen(), script, "a", cascade=TWICE)
    assert statuses(res) == {"a": "ok"} and len(gen.calls) == 1, res["tasks"]
    assert [f["path"] for f in res["files_changed"]] == [MODEL, BINDING]


@pytest.mark.parametrize("inside", [False, True])
def test_a_linked_folder_that_it_cannot_write_is_named(
    tmp_path: Path, in_sandbox: None, inside: bool
) -> None:
    """By the folder of the project behind the link, or from ``inside`` the folder above it. One in
    scratch does not start."""
    root = built(tmp_path / "p", files={".gitignore": "/front/.tool\n"})
    (root / "front/.tool").mkdir()

    def act(at: Path) -> tuple[str, str]:
        name = ".tool" if inside else str((at / "front/.tool").resolve())
        return "failed", f"cannot open '{name}/x'\nRead-only file system"

    script = rules(("DO-a", write(MODEL, "id\nname\n")))
    links: dict[str, Any] = {"link": ["front/.tool"]}
    res = run(root, tmp_path, Gen(act), script, "a", **links)
    assert res["tasks"][0]["no_change_class"] == "generator_failed"
    assert "front/.tool is linked from the project" in res["tasks"][0]["error"]
    says(root, scratch=["front/.tool"])
    assert command(root, "approve", "codegen", answer="yes")[0] == 0
    res = run(root, tmp_path, gen := Gen(), script, "a", **links)
    assert res["stop_reason"] == "baseline_failed" and not gen.calls and not gen.looks
    assert "front/.tool is linked from the project" in res["error"]


def test_ignored_files_in_an_owned_place_are_said_once(tmp_path: Path, in_sandbox: None) -> None:
    root = built(tmp_path / "p", files={".gitignore": ".stamp*\n"})
    gen = Gen(lambda at: (at / f"front/generated/.stamp{len(gen.calls)}").touch())
    script = rules(("DO-a", write(MODEL, "a\n")), ("DO-b", write(MODEL, "b\n")))
    res = run(root, tmp_path, gen, script, "a", "b")
    assert statuses(res) == {"a": "ok", "b": "ok"} and len(gen.calls) == 2
    (note,) = [n for n in res["notices"] if "git ignores what the generator" in n]
    assert ".stamp1" in note and ".stamp2" in note


@pytest.mark.parametrize("red", [False, True])
def test_one_more_round_after_generating(tmp_path: Path, in_sandbox: None, red: bool) -> None:
    """For what has to be written against the generated code. Green checks would end the task with
    half of the work, and red ones (``red``) are no failure of the worker."""
    checks = "checks:\n  - {name: used, command: sh by_hand.sh}\n"
    look = f"grep -q name {MODEL} || exit 0\n[ -e use.txt ]\n" if red else "true\n"
    root = built(tmp_path / "p", files={"by_hand.sh": look, ".llm-gate/checks.yaml": checks})
    waits = "The model is done.\n\n**NEEDS GENERATED**: use the {} in use.txt"
    turns = [
        write(MODEL, "id\nname\n"),
        text(waits.format("name")),
        write("use.txt", "name\n"),
        text(waits.format("rest")),
    ]
    res = run(root, tmp_path, Gen(), turns, "a")
    (t,) = res["tasks"]
    assert (t["status"], t["rounds"], t["attempts"]) == ("ok", 2, 1), t
    assert [f["path"] for f in res["files_changed"]] == [MODEL, BINDING, "use.txt"]
    first, second = res["seen"]
    assert "NEEDS GENERATED: <" in first
    assert "use the name in use.txt" in second and BINDING in second
    assert ("used: fail" in second) is red
    assert any("use the rest in use.txt" in n for n in res["notices"])


def test_it_runs_after_claude_too(tmp_path: Path, in_sandbox: None) -> None:
    root = built(tmp_path / "p")

    def fix(req: Request) -> Verdict:
        (req.root / MODEL).write_text("id\nname\n")
        (req.root / BINDING).write_text("by hand\n")
        (req.root / "calc.py").write_text(GOOD)
        return Verdict("approve")

    bad = write("calc.py", "x\n")
    res = run(root, tmp_path, Gen(), rules(("DO-a", bad)), "a", fix=[fix])
    assert statuses(res) == {"a": "ok"}, res["tasks"]
    assert git(root, "show", f"night:{BINDING}").split() == ["#", "generated", "id", "name"]


def test_generated_lines_do_not_count(tmp_path: Path, in_sandbox: None) -> None:
    def many(at: Path) -> None:
        lines = "".join(f"pub struct A{n};\n" for n in range(500))
        (at / BINDING).write_text("# generated\nid\n" + lines)

    root = built(tmp_path / "p")
    # A line that asks for a review, so that the reviewer's question is seen.
    script = rules(("DO-a", write(MODEL, "id\npassword\n")))
    top: list[Any] = [Verdict("approve")]
    res = run(root, tmp_path, Gen(many), script, "a", top=top, max_task_lines=5, max_task_files=1)
    (t,) = res["tasks"]
    assert (t["status"], t["stat"]) == ("ok", {"files": 1, "added": 1, "removed": 0}), res
    assert (t["generators"][0]["files"], t["generators"][0]["added"]) == (1, 500)
    assert len(t["files_changed"]) == 2 and res["diff"].count("pub struct") == 500
    assert not any("size" in w or "public_interface" in w for w in res["review"]["wanted"])
    (asked,) = sup(res["sup"], "3").calls
    assert "pub struct" not in asked.diff and "+password" in asked.diff
    assert f"{BINDING} (+500 -0)" in asked.diff and "not shown" in asked.diff
    log = git(root, "log", "--format=%(trailers:key=llm-gate-generator,valueonly)", "main..night")
    assert log.split() == ["codegen"]
    assert git(root, "rev-list", "--count", "main..night").strip() == "1"


@pytest.mark.parametrize(
    ("before", "said"),
    [
        ("none", "llm-gate generators approve codegen"),
        ("changed", "the script tools/gen.sh"),
        ("never", "never"),
        ("built", "builds in front/target, which never"),
        ("denied", "permissions"),
        ("sandbox", "new.setup.sandbox"),
    ],
)
def test_no_work_without_a_valid_yes(
    tmp_path: Path, in_sandbox: None, before: str, said: str
) -> None:
    more: dict[str, Any] = {"files": {".gitignore": "target/\n"}, "scratch": ["front/target"]}
    root = built(tmp_path / "p", "" if before == "none" else "approve", **more)
    for name, file, content in (
        ("changed", "tools/gen.sh", "curl example.org\n"),
        ("never", ".llm-gate/protected.yaml", "never: ['front/**/*.txt']\n"),
        ("built", ".llm-gate/protected.yaml", "never: ['front/target/*.o']\n"),
        ("denied", ".llm-gate/permissions.yaml", "deny: {write: ['front/generated/x/*']}\n"),
    ):
        if name == before:
            (root / file).write_text(content)
    with FakeModel(rules()) as fake:
        lad = ladder(fake, root, tmp_path)
        lad.generators = gen = Gen()
        if before == "sandbox":
            assert lad.settings is not None
            lad.settings.raw["new"]["setup"]["sandbox"] = False
        res = go(lad, tmp_path, [task("a")])
        assert not fake.bodies and not gen.calls
    assert (res["exit_code"], res["stop_reason"]) == (2, "usage") and "tasks" not in res
    assert said in res["error"]


@pytest.mark.parametrize("network", [True, "database"])
def test_a_generator_with_the_network_keeps_the_job_local(
    tmp_path: Path, in_sandbox: None, network: Any
) -> None:
    root = built(tmp_path / "p", network=network)
    script = rules(("DO-a", write(MODEL, "id\npassword\n")))
    res = run(root, tmp_path, Gen(), script, "a", top=[Verdict("approve")])
    assert res["status"] == "unreviewed" and not sup(res["sup"], "3").calls
    assert res["privacy"]["read_outside"] is True and res["fetched"] is (network is True)
    # Where it only was looked at, nothing of it is in the work.
    git(root, "branch", "-D", "night")
    script = rules(("DO-b", write("b.txt", "password\n")))
    res = run(root, tmp_path, gen := Gen(), script, "b", top=[Verdict("approve")])
    assert (res["status"], gen.looks) == ("ok", 2) and sup(res["sup"], "3").calls
    assert res["privacy"]["read_outside"] is False and res["fetched"] is False


@pytest.mark.parametrize("check", [GEN["check"], ""])
@pytest.mark.parametrize("mend", [False, True])
def test_stale_files_stop_the_run_before_a_model(
    tmp_path: Path, in_sandbox: None, check: str, mend: bool
) -> None:
    """Else the first task would carry a change that is not its own. ``mend``: --fix-baseline."""
    root = built(tmp_path / "p", files={BINDING: "old\n"}, check=check)
    res = run(root, tmp_path, gen := Gen(), rules(), "a", fix_baseline=mend)
    assert (res["status"], res["stop_reason"], res["tasks"]) == ("failed", "baseline_failed", [])
    assert not res["seen"] and (len(gen.calls), gen.looks) == ((0, 1) if check else (1, 0))
    (top,) = res["generators"]
    assert (top["current_before"], top["current_after"]) == (False, None)
    red = [c for c in res["checks"] if c["status"] != "pass"]
    assert [c["name"] for c in red] == ["generator codegen"]
    assert "sh tools/gen.sh" in res["error"] and "--fix-baseline" not in res["error"]
    assert ("(exit 1)\n$ sh tools/look.sh --check\nfailed\na.txt is old" if check else BINDING) in res["error"]  # fmt: skip
    assert "generated files are not current" in res["error"]


@pytest.mark.parametrize("end", [False, True])
def test_a_check_that_could_not_look_is_not_called_stale(
    tmp_path: Path, in_sandbox: None, end: bool
) -> None:
    """Before any work, and at the ``end`` of a run whose first look was good."""

    class Blind(Gen):
        def __call__(self, step: Any, *args: Any, **kw: Any) -> SetupResult:
            got = super().__call__(step, *args, **kw)
            if "--check" not in step.command or self.looks <= end:
                return got
            return replace(got, status="failed", exit_code=4, output="no foo: offline mode is on")

    root = built(tmp_path / "p")
    script = rules(("DO-a", write(MODEL, "id\nname\n")))
    res = run(root, tmp_path, Blind(), script, "a", top=[Verdict("approve")])
    cut = res["chain_end"]["cut"]
    assert (res["status"], cut["kind"]) == ("failed", "generator" if end else "baseline_failed")
    for said in (res["error"], cut["why"]):
        assert "could not be told" in said and "no foo: offline mode is on" in said
        assert "not current" not in said and "`inputs`" not in said
    (row,) = res["generators"]
    assert (row["current_before"], row["current_after"]) == (True if end else None, None)


@pytest.mark.parametrize("breaks", [False, True])
def test_a_proof_generates_for_the_old_code(tmp_path: Path, in_sandbox: None, breaks: bool) -> None:
    """The new test is one of the inputs here, so what follows from it belongs to the old code."""
    test = "tests/test_new.py"
    seen: list[tuple[str, bool]] = []

    def act(at: Path) -> tuple[str, str] | None:
        old = (at / "calc.py").read_text()
        seen.append((old, (at / test).exists()))
        return ("failed", "SyntaxError: old") if breaks and old == BAD else None

    checks = f"checks:\n  - {{name: tests, command: {PYTEST!r}}}\n"
    files = {"calc.py": BAD, ".llm-gate/checks.yaml": checks, "tests/test_old.py": OLD_TEST}
    root = built(tmp_path / "p", files=files, inputs=["backend/**/models.py", "tests/**"])
    mend = tools(("write", {"path": test, "content": CATCHES}), FIX)
    allow = (f"bash:{PYTEST}",)
    asked = [task("a", reproduce=True)]
    res = run(root, tmp_path, Gen(act), rules(("DO-a", mend)), tasks=asked, allow=allow)
    assert statuses(res) == {"a": "ok"}, res["tasks"]
    assert seen == [(GOOD, True), (BAD, True)]
    proof = res["tasks"][0]["proof"]
    assert proof["status"] == ("error" if breaks else "proved")
    assert not breaks or "SyntaxError: old" in proof["error"]


@pytest.mark.parametrize("check", [GEN["check"], ""])
def test_inputs_that_leave_something_out_fail_the_run(
    tmp_path: Path, in_sandbox: None, check: str
) -> None:
    """No worker can mend the list, so none is asked."""
    root = built(tmp_path / "p", check=check, inputs=["elsewhere/**"])
    script = rules(("DO-a", write(MODEL, "id\npassword\n")))
    top = [Verdict("approve")]
    res = run(root, tmp_path, Gen(), script, "a", top=top)
    assert statuses(res) == {"a": "ok"} and (res["status"], res["replans"]) == ("failed", 0)
    assert res["chain_end"]["cut"]["kind"] == "generator" and "inputs" in res["error"]
    (row,) = res["generators"]
    assert (row["current_before"], row["current_after"]) == (True, False)
    assert not sup(res["sup"], "3").calls


def test_a_plain_cascade_says_that_it_runs_none(tmp_path: Path) -> None:
    root, out = built(tmp_path / "p", ""), io.StringIO()
    with FakeModel(rules()) as fake:
        run_cascade(root, "x", output="json", out=out, cascade=cascade(fake, root, tmp_path))
    assert any("is for ladders only" in n for n in json.loads(out.getvalue())["notices"])


@needs_bwrap
def test_a_real_generator_in_a_task(tmp_path: Path) -> None:
    """In the sandbox, and a check may still start the script that is closed to the worker."""
    make = f"{{ echo '# generated'; cat {MODEL}; }}"
    script = (
        f'if [ "$1" = --check ]; then {make} | cmp - {BINDING}; exit; fi\n'
        f"touch .llm-gate/x 2>/dev/null && exit 3\n[ -e {tmp_path}/outside ] && exit 4\n"
        f'[ "$CARGO_NET_OFFLINE" = true ] || exit 5\nmkdir -p front/target\n'
        f"{make} > front/target/a.o\ncp front/target/a.o {BINDING}\n"
    )
    (tmp_path / "outside").write_text("")
    checks = "checks:\n  - {name: current, command: sh tools/gen.sh --check}\n"
    files = {"tools/gen.sh": script, ".llm-gate/checks.yaml": checks, ".gitignore": "target/\n"}
    root = built(tmp_path / "p", files=files, scratch=["front/target"])
    model = rules(("DO-a", write(MODEL, "id\nname\n")))
    allow = ("bash:sh tools/gen.sh --check",)
    res = run(root, tmp_path, setup_run.run_step, model, "a", allow=allow)
    assert statuses(res) == {"a": "ok"}, res["tasks"]
    assert git(root, "show", f"night:{BINDING}").split() == ["#", "generated", "id", "name"]


@needs_bwrap
def test_a_real_generator_reads_a_linked_folder(tmp_path: Path) -> None:
    """From the worktrees of a worktree, where the link leads through the one of the integration;
    here the folder of the project is a link as well. In the proof it runs on the old code."""
    make = f"{{ sh kit/head.sh; cat {MODEL}; }}"
    script = (
        f'if [ "$1" = --check ]; then {make} | cmp - {BINDING}; exit; fi\n'
        f"for d in kit $(readlink kit) {tmp_path}/shared; do touch $d/x 2>/dev/null && exit 3; done\n"
        f"{make} > {BINDING}\n"
    )
    checks = f"checks:\n  - {{name: tests, command: {PYTEST!r}}}\n"
    files = {"tools/gen.sh": script, ".llm-gate/checks.yaml": checks, ".gitignore": "/kit\n"}
    files |= {"calc.py": BAD, "tests/test_old.py": OLD_TEST}
    root = built(
        tmp_path / "p",
        files=files,
        check="sh tools/gen.sh --check",
        inputs=["backend/**", "tests/**"],
    )
    (tmp_path / "shared").mkdir()
    (tmp_path / "shared/head.sh").write_text("echo '# generated'\n")
    (root / "kit").symlink_to(tmp_path / "shared")
    new = ("write", {"path": "tests/test_new.py", "content": CATCHES})
    turn = tools(new, ("write", {"path": MODEL, "content": "id\nname\n"}), FIX)
    how: dict[str, Any] = {"allow": (f"bash:{PYTEST}",), "link": ["kit"]}
    asked = [task("a", reproduce=True)]
    res = run(root, tmp_path, setup_run.run_step, rules(("DO-a", turn)), tasks=asked, **how)
    assert statuses(res) == {"a": "ok"}, (res["error"], res["tasks"])
    assert res["tasks"][0]["proof"]["status"] == "proved", res["tasks"][0]["proof"]
    assert git(root, "show", f"night:{BINDING}").split() == ["#", "generated", "id", "name"]
    assert os.listdir(tmp_path / "shared") == ["head.sh"]


@needs_bwrap
@pytest.mark.parametrize("where", ["command", "check"])
def test_a_real_generator_has_no_git(tmp_path: Path, where: str) -> None:
    """A worktree's git folder is not in the sandbox: said so, and no worker is asked to mend it."""
    asks = "git ls-files backend >/dev/null || exit 1\n"
    script = (
        f'if [ "$1" = --check ]; then\n{asks if where == "check" else ""}exit 0; fi\n'
        f"{asks}cp {MODEL} {BINDING}\n"
    )
    root = built(tmp_path / "p", files={"tools/gen.sh": script}, check="sh tools/gen.sh --check")
    assert git(root, "ls-files", "backend").strip() == MODEL  # by hand it works
    model = rules(("DO-a", write(MODEL, "id\nname\n")))
    res = run(root, tmp_path, setup_run.run_step, model, "a", cascade=TWICE)
    assert "/.git" in res["error"] and "has no git repository" in res["error"], res["error"]
    if where == "check":
        assert res["stop_reason"] == "baseline_failed" and "could not be told" in res["error"]
        return
    (t,) = res["tasks"]
    assert (t["no_change_class"], t["rounds"]) == ("generator_failed", 1)

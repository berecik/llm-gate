# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate add``: what must not end a run for good. A wrong acceptance test is judged and
corrected, a build that is done is not built again, and a project can be worked on after a
module was added. Fake models only."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import test_judge_kit as kit
import yaml
from agent_fake import FakeModel, text, tools
from test_add_generators import Tree, spec_with
from test_add_module import (
    ACCEPT,
    BUILT,
    JUDGE,
    MODULE_README,
    SERVER,
    SPEC,
    _quick_git,  # noqa: F401 — autouse fixture
    add,
    make_project,
)
from test_cascade import _env, settings_for  # noqa: F401 — autouse fixture
from test_ladder import rules
from test_new_project import files, git, reply

from llm_gate.agent import setup_run as sr
from llm_gate.agent.cascade import Cascade, CascadeConfig, LocalWorker
from llm_gate.agent.permissions import Policy
from llm_gate.agent.rulesfile import with_rules
from llm_gate.agent.spec import SetupStep

DISPUTE = "You are the judge, not the builder"
MEND = "but its checks still fail"
BUILD = "Build the features of a new module"
TEST = "acceptance/mobile/accept_live.py"
NAME = "test_f1_live_round_trip"
#: Contradicts the specification: the note that was added is `milk`.
WRONG = ACCEPT.replace('["milk"]', '["Milk"]')
SAID = f"WRONG TEST: {TEST}::{NAME} — the specification says that an added note is listed"
WHY = f"TEST {TEST}::{NAME} — corrected — an added note is listed"


def script(
    *, accept: str = WRONG, fixed: str = ACCEPT, build: Any = None, says: str = SAID, end: str = WHY
) -> Any:
    """The builders write the client and end with ``says``; the judge writes ``fixed``."""
    steps = rules(
        ("You split a job into tasks", reply()),
        ("Prepare how the module will be judged", files(**{**JUDGE, TEST: accept})),
        (DISPUTE, files(**{TEST: fixed})),
        (MEND, text(says)),
        (BUILD, build or files(**{"apps/mobile/client.py": BUILT})),
        ("Write apps/mobile/README.md", files(**{"apps/mobile/README.md": MODULE_README})),
    )

    def pick(body: dict[str, Any], n: int) -> Any:
        asked = [str(m["content"]) for m in body["messages"] if m["role"] == "user"][-1]
        if body["messages"][-1]["role"] == "tool":
            if DISPUTE in asked:
                return text(end)
            if BUILD in asked:
                return text(says)
        return steps(body, n)

    return pick


def asked(fake: FakeModel, words: str) -> list[str]:
    """The tasks with these words, without the question how to split them."""
    last = [b["messages"][-1] for b in fake.bodies]
    said = [str(m["content"]) for m in last if m["role"] == "user"]
    return [x for x in said if words in x and "You split a job" not in x]


def stage(r: dict[str, Any], name: str) -> dict[str, Any]:
    return next(s for s in r["stages"] if s["name"] == name)


# -- a wrong acceptance test ----------------------------------------------------------------------


def test_a_test_that_is_kept_goes_to_the_builders_once(tmp_path: Path) -> None:
    root = make_project(tmp_path / "p")
    kept = WHY.replace("corrected", "kept")
    with FakeModel(script(fixed=WRONG, end=kept)) as fake:
        code, r = add(fake, root, tmp_path, "--allow-setup", "--repair-tests", "local", spec=SPEC)
        jobs, ladders = asked(fake, DISPUTE), asked(fake, MEND)
    assert code == 1 and r["error"].startswith("accept:"), r
    assert len(jobs) == 1 and ladders
    assert [x["verdict"] for x in stage(r, "accept")["repairs"]] == ["kept"]
    assert any("a builder calls these acceptance tests wrong" in n for n in r["notices"])


def test_a_builders_word_is_kept_until_somebody_may_judge_it(tmp_path: Path) -> None:
    root = make_project(tmp_path / "p")
    with FakeModel(script()) as fake:
        code, r = add(fake, root, tmp_path, "--allow-setup", spec=SPEC)
        assert code == 1 and "says an acceptance test is wrong" in r["error"], r
        assert "see --repair-tests" in r["error"]
        argv = ("--resume", "--local-only", "--repair-tests")
        code, r = add(fake, root, tmp_path, *argv, "supervised")
        assert code == 1 and "Claude may not be asked (--local-only)" in r["error"], r
        assert not asked(fake, DISPUTE)
        fake.bodies.clear()
        _, r = add(fake, root, tmp_path, *argv, "local")
        jobs, ladders = asked(fake, DISPUTE), asked(fake, MEND)
    assert r["error"] == "" and r["status"] == "unreviewed", r
    (job,) = jobs
    assert not ladders  # the test was corrected before anybody bent the module to it
    assert "an added note is listed" in job and "the features of the new module" in job.lower()
    assert SAID.removeprefix("WRONG TEST: ") in job and "Milk" in job
    (row,) = stage(r, "accept")["repairs"]
    assert (row["test"], row["file"], row["verdict"]) == (NAME, TEST, "corrected")
    assert git(root, "show", f"add/mobile:{TEST}") == ACCEPT
    assert any(NAME in n and "was corrected by a local model" in n for n in r["notices"])


def test_a_build_that_stops_at_a_wrong_test_is_done_again(tmp_path: Path) -> None:
    """The first builder changes nothing and names the test; the second one builds."""
    root = make_project(tmp_path / "p")
    replies = script()
    fixed: list[int] = []

    def pick(body: dict[str, Any], n: int) -> Any:
        said = "\n".join(str(m["content"]) for m in body["messages"])
        if DISPUTE in said:
            fixed.append(n)
        if BUILD in said and not fixed:
            broken = files(**{"apps/mobile/tests/test_unit.py": "x = (\n"})
            return broken if body["messages"][-1]["role"] == "user" else text(SAID)
        return replies(body, n)

    with FakeModel(pick) as fake:
        _, r = add(fake, root, tmp_path, "--allow-setup", "--repair-tests", "local", spec=SPEC)
        (job,) = asked(fake, DISPUTE)
    assert r["error"] == "", r
    assert "are not built yet" in job
    assert [x["verdict"] for x in stage(r, "build")["repairs"]] == ["corrected"]
    assert [x["kind"] for x in stage(r, "build")["runs"]] == ["ladder", "cascade", "ladder"]


# -- a build that is done -------------------------------------------------------------------------

GENERATED = ("--allow-setup", "--allow-generators", "all")
GOOD = {"accept": ACCEPT, "says": "Done."}


class Broken(Tree):
    """The generator fails after the build, with ``said``, while ``down``."""

    def __init__(self, said: str) -> None:
        super().__init__()
        self.said, self.down = said, True

    def __call__(self, step: SetupStep, root: Path, *a: Any, **kw: Any) -> sr.SetupResult:
        if kw["after_agents"] and self.down and "--check" not in step.command:
            return sr.SetupResult(step.command, step.cwd, "failed", 1, output=self.said)
        return super().__call__(step, root, *a, **kw)


def test_the_features_are_built_again_only_when_they_are_not_built(tmp_path: Path) -> None:
    root = make_project(tmp_path / "p")
    tree = Broken('connection to server on socket "/run/.s.PGSQL.5432" failed')
    with FakeModel(script(**GOOD)) as fake:

        def again(*argv: str) -> dict[str, Any]:
            fake.bodies.clear()
            return dict(add(fake, root, tmp_path, "--resume", *argv, tree_runner=tree)[1])

        code, r = add(fake, root, tmp_path, *GENERATED, spec=spec_with(), tree_runner=tree)
        assert code == 1 and r["error"].startswith("build: the generator codegen"), r
        assert "The features are built" in r["error"]
        assert "--resume runs only the generator and the checks again" in r["error"]
        # Still down: said again, and no model is asked.
        r = again()
        assert r["exit_code"] == 1 and "The features are built" in r["error"], r
        assert not fake.bodies
        # The files are gone.
        git(Path(r["branch"]["worktree"]), "checkout", "-q", "HEAD", "--", "apps/mobile")
        assert "The features are built" in again()["error"] and asked(fake, BUILD)
        # A patch is new.
        patched = {
            "apps/mobile/client.py": BUILT,
            "apps/api/server.py": SERVER.replace('""', '"app"'),
        }
        fake.script = script(**GOOD, build=files(**patched))
        spec = tmp_path / "spec.yaml"
        spec.write_text(yaml.safe_dump({**spec_with(), "patches": SPEC["patches"]}))
        r = again("--spec", str(spec), "--allow-patches", "p1")
        assert "The features are built" in r["error"] and asked(fake, BUILD), r
        tree.down = False
        r = again()
        assert not asked(fake, BUILD) and not asked(fake, MEND)
    assert r["error"] == "" and r["patches"][0]["status"] == "applied", r
    assert "built by the run before" in stage(r, "build")["detail"]
    assert git(root, "show", "add/mobile:apps/mobile/client.py").strip() == BUILT.strip()


def test_what_the_code_did_to_the_generator_goes_to_the_agents(tmp_path: Path) -> None:
    root, tree = make_project(tmp_path / "p"), Broken("client.py: a field has no type")
    steps = script(**GOOD)

    def pick(body: dict[str, Any], n: int) -> Any:
        last = body["messages"][-1]
        if last["role"] == "user" and MEND in str(last["content"]):
            tree.down = False
            return files(**{"apps/mobile/client.py": BUILT + "# typed\n"})
        return steps(body, n)

    with FakeModel(pick) as fake:
        code, _ = add(fake, root, tmp_path, *GENERATED, spec=spec_with(), tree_runner=tree)
        assert code == 1
        fake.bodies.clear()
        _, r = add(fake, root, tmp_path, "--resume", tree_runner=tree)
        (job,) = asked(fake, MEND)
        assert not asked(fake, BUILD) and "a field has no type" in job
    assert r["error"] == "", r


# -- the project afterwards -----------------------------------------------------------------------

MAKE = "make -f acceptance/table.mk"


def with_a_module(tmp_path: Path, **more: str) -> tuple[Path, dict[str, Any]]:
    """A project whose one environment is at its root, with the module `table` taken over."""
    root = make_project(tmp_path / "p", **more)
    kit.venv(root, "pytest 9.0.0")

    def setup(step: SetupStep, at: Path, cfg: Any, deadline: float) -> sr.SetupResult:
        (at / step.cwd).mkdir(parents=True)
        (at / step.cwd / "pyproject.toml").write_text('[project]\nname = "table"\nversion = "0"\n')
        return sr.SetupResult(step.command, step.cwd, "ok", 0)

    steps = kit.script(kit.one(kit.F1, kit.test_of("f1")), kit.one(kit.F2, kit.test_of("f2")))
    with FakeModel(steps) as fake:
        _, r = add(
            fake, root, tmp_path, "--allow-setup", "--apply", spec=kit.SPEC, setup_runner=setup
        )
    assert r["error"] == "" and r["applied"], r
    return root, r


RULES = ".llm-gate/permissions.yaml"
MINE = "# mine\nallow:\n  bash:\n    - make deploy  # by hand\ndeny:\n  read: [x]\n"


def test_the_checks_of_a_module_run_in_later_runs(tmp_path: Path) -> None:
    root, r = with_a_module(tmp_path, **{RULES: MINE})
    now = (root / RULES).read_text()
    assert [x for x in now.splitlines() if x in MINE.splitlines()] == MINE.splitlines()
    # Other programs look for these lines: docs/NEW-PROJECT.md §9 promises them.
    marker, makefile = "# llm-gate add: the checks of the module table", root / "Makefile"
    assert [x.strip() for x in now.splitlines() if "llm-gate add" in x] == [marker] * 2
    assert [x for x in makefile.read_text().splitlines() if "llm-gate add" in x] == [
        "# >>> llm-gate add: table >>>",
        "# <<< llm-gate add: table <<<",
    ]
    kept = r["permissions"]
    commands = [f"{MAKE} {t}" for t in ("check", "smoke", "acceptance")]
    assert kept["written"] and kept["rules"] == {
        "allow: bash": commands,
        "deny: write": ["acceptance/table.mk"],
    }
    rules_of = Policy.load(root, {}, tmp_path / "none.yaml")
    said = {
        c: rules_of.check_bash(c).verdict for c in (*commands, f"{MAKE} format", "make -f x.mk")
    }
    assert said == {
        **dict.fromkeys(commands, "allow"),
        f"{MAKE} format": "ask",
        "make -f x.mk": "ask",
    }
    assert rules_of.check_write("acceptance/table.mk").verdict == "deny"
    # A cascade works in a worktree, where the environment at the root is a link.
    fix = tools(("write", {"path": "apps/table/more.txt", "content": "x\n"}))
    with FakeModel([fix, text("Done.")]) as fake:
        s = settings_for(fake.url)
        s.permissions = {"allow": {"bash": ["make check"]}}
        res = (
            Cascade(
                root,
                CascadeConfig(deep_model="", privacy_manifest=str(tmp_path / "none.jsonl")),
                worker=LocalWorker(settings_factory=lambda: s, session_dir=tmp_path / "c"),
                settings=s,
                local_only=True,
            )
            .run("add a file")
            .data
        )
    assert res["status"] in ("ok", "unreviewed"), res["error"]
    ran = {c["command"]: c["status"] for c in res["checks"]}
    assert ran.items() >= dict.fromkeys(commands[1:], "pass").items(), ran
    # The next module starts without --allow.
    with FakeModel([]) as fake:
        _, r = add(fake, root, tmp_path, "--allow-setup", spec=SPEC)
    assert [stage(r, x)["status"] for x in ("init", "setup")] == ["ok", "ok"], r


@pytest.mark.parametrize("own", ["flow", "ignored"])
def test_rules_that_cannot_be_added_are_for_the_owner(tmp_path: Path, own: str) -> None:
    text_ = "allow: {bash: [make deploy]}\n" if own == "flow" else MINE
    more = {RULES: text_}
    if own == "ignored":
        more[".gitignore"] = f"{RULES}\n.env\n.venv/\n__pycache__/\n"
    root = make_project(tmp_path / "p", **more)
    with FakeModel(script(**GOOD)) as fake:
        _, r = add(fake, root, tmp_path, "--allow-setup", "--apply", spec=SPEC)
    assert r["error"] == "" and r["applied"], r
    assert (root / RULES).read_text() == text_ and not r["permissions"]["written"]
    said = "make -f acceptance/mobile.mk check"
    assert any("add them yourself" in n and said in n for n in r["notices"]), r["notices"]


@pytest.mark.parametrize(
    "old",
    [
        "",
        "allow:\n  read:\n  - a\n",
        "# c\ndeny:\n  bash:\n  - x\nask:\n  bash:\n    - y\n",
        "allow:\n",
    ],
)
def test_rules_are_put_into_any_plain_file(old: str) -> None:
    new = {("allow", "bash"): ["make x"], ("deny", "write"): ["x.mk"]}
    got = with_rules(old, new, "note")
    if old == "allow:\n":  # no mapping: left alone
        assert got is None
        return
    assert got is not None and with_rules(got, new, "note") == got
    data = yaml.safe_load(got)
    assert data["allow"]["bash"] == ["make x"] and data["deny"]["write"] == ["x.mk"]
    assert all(line in got.splitlines() for line in old.splitlines())

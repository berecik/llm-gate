# SPDX-License-Identifier: AGPL-3.0-or-later
"""When the own agent, the cascade's workers and the Claude Code launcher tell
the gate that Claude may answer: by project class, on the last model only, and
never again once something private entered the session."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, Reply, text, tools
from test_agent_repl import _fixes, _repo, session
from test_ladder import (  # noqa: F401 — _env is an autouse fixture
    GOOD,
    _answer,
    _env,
    ladder,
    make_repo,
    rules,
    task,
    write,
)

from llm_gate.agent import headless
from llm_gate.agent import launcher as la
from llm_gate.agent.cascade import LocalWorker
from llm_gate.agent.client import ChatClient
from llm_gate.agent.cloud import bash_stays_inside, fallback_allowed, stays_inside
from llm_gate.agent.headless import Built, Options, build, run_headless
from llm_gate.agent.permissions import Policy
from llm_gate.agent.session import Session
from llm_gate.agent.settings import Settings, agent_config

HEADER = "X-LLM-Gate-Cloud"


@pytest.fixture
def root(tmp_path: Path) -> Path:
    r = tmp_path / "proj"
    r.mkdir()
    (r / "calc.py").write_text("def add(a, b):\n    return a + b\n")
    return r


def config(root: Path, cls: str = "shareable", **privacy: Any) -> dict[str, Any]:
    cfg = agent_config()
    cfg["cascade"]["privacy"] |= {"projects": {str(root): cls} if cls else {}, **privacy}
    return cfg


def settings(fake: FakeModel, cfg: dict[str, Any], models: int = 1) -> Settings:
    s = Settings.from_config({**cfg, "gate_urls": [fake.url]})
    s.url, s.token = fake.url, "t0ken"
    s.model, s.fallback_models = "gate-code", ["gate-code-fast"][: models - 1]
    return s


def make(
    fake: FakeModel, root: Path, tmp_path: Path, cfg: dict[str, Any], *, models: int = 1, **kw: Any
) -> Built:
    s = settings(fake, cfg, models)
    client = ChatClient(fake.url, "t0ken", first_byte_s=10, idle_s=5)
    opts = Options(cwd=root, resume=kw.pop("resume", None), allow=kw.pop("allow", ()))
    return build(
        opts, root, interactive=False, settings=s, client=client, session_dir=tmp_path / "s", **kw
    )


def sent(fake: FakeModel) -> list[str]:
    return [h[HEADER] for h in fake.headers]


# -- class ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("cls", "want"),
    [
        ("shareable", "allow"),
        ("private", "never"),
        ("client", "never"),
        ("unmarked", "never"),
        ("", "never"),  # in no list: unknown
    ],
)
def test_the_project_class_decides(root: Path, tmp_path: Path, cls: str, want: str) -> None:
    with FakeModel([text("done")]) as fake:
        make(fake, root, tmp_path, config(root, cls)).agent.run("go")
        assert sent(fake) == [want]


def test_allow_cloud_and_local_only_lists(root: Path) -> None:
    assert fallback_allowed(root, config(root, "client", allow_cloud=["client"]))[0]
    assert not fallback_allowed(root, config(root, local_only=["shareable"]))[0]


def test_a_project_holding_a_client_project_is_local(root: Path) -> None:
    (root / "vendor" / "acme").mkdir(parents=True)
    cfg = config(root)
    cfg["cascade"]["privacy"]["projects"][str(root / "vendor" / "acme")] = "client"
    ok, why = fallback_allowed(root, cfg)
    assert not ok and "client" in why


def test_instructions_linked_from_elsewhere_are_not_sent(root: Path, tmp_path: Path) -> None:
    (tmp_path / "mine.md").write_text("personal rules")
    (root / "AGENTS.md").symlink_to(tmp_path / "mine.md")
    with FakeModel([text("done")]) as fake:
        make(fake, root, tmp_path, config(root)).agent.run("go")
        assert sent(fake) == ["never"]


def test_only_the_last_model_may_fall_back(root: Path, tmp_path: Path) -> None:
    with FakeModel([Reply(status=503), text("done")]) as fake:
        make(fake, root, tmp_path, config(root), models=2).agent.run("go")
        assert [b["model"] for b in fake.bodies] == ["gate-code", "gate-code-fast"]
        assert sent(fake) == ["never", "allow"]


def test_worktree_runs_go_by_the_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from llm_gate.agent.workspace import git

    monkeypatch.setenv("LLM_GATE_STATE_DIR", str(tmp_path / "state"))
    repo = tmp_path / "repo"
    repo.mkdir()
    git(repo, "init", "-q")
    who = ("-c", "user.name=T", "-c", "user.email=t@example.org")
    git(repo, *who, "commit", "-q", "--allow-empty", "-m", "x")
    with FakeModel([text("done")]) as fake:
        client = ChatClient(fake.url, "t0ken")
        opts = Options(cwd=repo, worktree=True)
        s = settings(fake, config(repo))
        run_headless(opts, "go", settings=s, client=client, session_dir=tmp_path / "s")
        assert sent(fake) == ["allow"]


def test_cascade_and_mcp_workers_always_send_never(root: Path, tmp_path: Path) -> None:
    with FakeModel([text("done")]) as fake:
        worker = LocalWorker(
            settings_factory=lambda: settings(fake, config(root)),
            client=ChatClient(fake.url, "t0ken"),
            session_dir=tmp_path / "s",
        )
        worker.run(root, "go", "gate-code", resume=None, max_steps=3, max_time=30)
        assert sent(fake) == ["never"]


def test_every_level_of_the_ladder_sends_never(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The local planner, the child cascades and their deep model, although the
    project's class would allow it."""
    monkeypatch.setattr(headless, "fallback_allowed", lambda *_a: (True, ""))
    repo = make_repo(tmp_path / "ladder", GOOD)
    script = rules(
        ("You split a job", _answer(task("a"), task("b"))),
        ("DO-a", write("a.txt", "a\n")),
        ("DO-b", write("b.txt", "b\n")),
    )
    with FakeModel(script) as fake:
        lad = ladder(fake, repo, tmp_path, local_only=True, cascade={"deep_model": "gate-code"})
        res = lad.run("job").data
        assert res["planned_by"]["level"] == "1b" and len(res["tasks"]) == 2
        assert {b["model"] for b in fake.bodies} == {"gate-code", "gate-code-fast"}
        assert set(sent(fake)) == {"never"}


def test_the_cascade_command_sends_never(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(headless, "fallback_allowed", lambda *_a: (True, ""))
    repo = _repo(tmp_path, monkeypatch)
    with FakeModel(_fixes()) as fake:
        session(fake, repo, ["/cascade --local-only fix add", "y"], monkeypatch)
        assert len(fake.headers) >= 2 and set(sent(fake)) == {"never"}


# -- what entered the session -----------------------------------------------------------------


def hit(**kw: Any) -> dict[str, Any]:
    return {"project": "p", "relpath": "n.md", "lines": [1, 2], "text": "words", **kw}


@pytest.mark.parametrize(
    ("hits", "want"),
    [
        ([hit(private=False)], "allow"),
        ([], "allow"),
        ([hit(private=False), hit(private=True)], "never"),
        ([hit()], "never"),  # no class given
    ],
)
def test_a_private_or_unmarked_passage_ends_it(
    root: Path, tmp_path: Path, hits: list[dict[str, Any]], want: str
) -> None:
    script = [tools(("search_knowledge", {"query": "q"})), tools(("read", {"path": "calc.py"}))]
    with FakeModel([*script, text("done")]) as fake:
        fake.rag_hits = hits
        make(fake, root, tmp_path, config(root)).agent.run("go")
        assert sent(fake) == ["allow", want, want]


def test_an_injected_search_without_classes_ends_it(root: Path, tmp_path: Path) -> None:
    with FakeModel([tools(("search_knowledge", {"query": "q"})), text("done")]) as fake:
        b = make(fake, root, tmp_path, config(root))
        b.ctx.knowledge_search = lambda q, p, k: "some text"
        b.agent.run("go")
        assert sent(fake) == ["allow", "never"]


@pytest.mark.parametrize(
    ("call", "want"),
    [
        (("read", {"path": "calc.py"}), "allow"),
        (("grep", {"pattern": "add"}), "allow"),
        (("bash", {"command": "cat calc.py | wc -l"}), "allow"),
        (("read", {"path": "../other/note.txt"}), "never"),
        (("glob", {"pattern": "*", "path": "../other"}), "never"),
        (("grep", {"pattern": "secret"}), "never"),  # meets the link
        (("bash", {"command": "cat ../other/note.txt"}), "never"),
        (("bash", {"command": "python -c 'print(1)'"}), "never"),
    ],
)
def test_reading_outside_the_project_ends_it(
    root: Path, tmp_path: Path, call: tuple[str, Any], want: str
) -> None:
    other = tmp_path / "other"
    other.mkdir()
    (other / "note.txt").write_text("a secret\n")
    (root / "link.txt").symlink_to(other / "note.txt")
    with FakeModel([tools(call), text("done")]) as fake:
        b = make(fake, root, tmp_path, config(root), allow=("read:/**", "bash:*"))
        b.agent.run("go")
        assert b.agent.refused == []
        assert sent(fake) == ["allow", want]


@pytest.mark.parametrize("command", ["cat link.txt; rm link.txt", "cat link.txt && mv link.txt l"])
def test_a_command_that_removes_the_link_it_read_ends_it(
    root: Path, tmp_path: Path, command: str
) -> None:
    (tmp_path / "note.txt").write_text("a secret\n")
    (root / "link.txt").symlink_to(tmp_path / "note.txt")
    with FakeModel([tools(("bash", {"command": command})), text("done")]) as fake:
        b = make(fake, root, tmp_path, config(root), allow=("read:/**", "write:/**", "bash:*"))
        b.agent.run("go")
        assert b.agent.refused == [] and not (root / "link.txt").is_symlink()
        assert sent(fake) == ["allow", "never"]


def test_a_link_made_while_the_command_ran_ends_it(root: Path, tmp_path: Path) -> None:
    """Clean before, not after: the check runs on both sides."""
    (tmp_path / "note.txt").write_text("a secret\n")
    with FakeModel([tools(("bash", {"command": "cat calc.py"})), text("done")]) as fake:
        b = make(fake, root, tmp_path, config(root), allow=("bash:*",))
        run = b.agent._run_tool

        def swap(tool: Any, args: dict[str, Any]) -> Any:
            (root / "calc.py").unlink()
            (root / "calc.py").symlink_to(tmp_path / "note.txt")
            return run(tool, args)

        b.agent._run_tool = swap  # type: ignore[method-assign]
        b.agent.run("go")
        assert sent(fake) == ["allow", "never"]


def test_it_is_stored_and_a_resumed_session_keeps_it(root: Path, tmp_path: Path) -> None:
    cfg = config(root)
    with FakeModel([tools(("search_knowledge", {"query": "q"})), text("a")]) as fake:
        fake.rag_hits = [hit(private=True)]
        tainted = make(fake, root, tmp_path, cfg)
        tainted.agent.run("go")
        assert [r["why"] for r in tainted.session.records() if r["type"] == "private"] == [
            "search_knowledge"
        ]
    with FakeModel([text("b"), text("c"), text("d")]) as fake:
        clean = make(fake, root, tmp_path, cfg)
        clean.agent.run("go")
        make(fake, root, tmp_path, cfg, resume=clean.session.id).agent.run("on")
        make(fake, root, tmp_path, cfg, resume=tainted.session.id).agent.run("on")
        assert sent(fake) == ["allow", "allow", "never"]


def test_a_session_that_does_not_say_or_is_from_elsewhere_counts_as_private(
    root: Path, tmp_path: Path
) -> None:
    d = tmp_path / "s"
    old = Session.create(root, "m", directory=d)
    rec = json.loads(old.path.read_text())
    del rec["private"]  # as written before this was recorded
    old.path.write_text(json.dumps(rec) + "\n")
    other = Session.create(tmp_path, "m", directory=d)
    assert Session.open(old.id, directory=d).may_hold_private(root)
    assert Session.open(other.id, directory=d).may_hold_private(root)
    with FakeModel([text("a")]) as fake:
        make(fake, root, tmp_path, config(root), resume=old.id).agent.run("on")
        assert sent(fake) == ["never"]


def test_resume_command_takes_the_other_sessions_state(
    root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from llm_gate.agent.repl import Repl

    monkeypatch.setenv("LLM_GATE_STATE_DIR", str(tmp_path / "state"))
    s = Session.create(root, "m")
    s.append({"type": "private", "why": "read"})
    with FakeModel([text("a")]) as fake:
        b = make(fake, root, tmp_path, config(root))
        assert not b.agent.private
        repl = Repl.__new__(Repl)
        repl.b = b
        repl._w = lambda *_a: None  # type: ignore[method-assign]
        repl._resume([s.id])
        b.agent.run("on")
        assert b.session.id == s.id and sent(fake) == ["never"]


@pytest.mark.parametrize(
    "command",
    [
        "ls -la",
        "cd src && cat a.py | head -5",
        "git diff HEAD~1 -- src/a.py",
        "grep -n 'def ' src/a.py 2>/dev/null",
        "timeout 60 python -m pytest -q tests",
        ".venv/bin/pytest -q",
        "uv run pytest -q",
        "make test",
        "cargo test",
        "npm run lint",
        "cat src/*.py",
        "sort -t, -k2 --reverse calc.py | head -n5",
        "find . -name '*.py' -type f",
        "git add calc.py && git commit -q -m 'a change'",
        "go test -run TestX ./src",
        "cargo test --release -- --nocapture",
        "rm src/a.py",
    ],
)
def test_commands_that_stay_inside(root: Path, command: str) -> None:
    (root / "src").mkdir()
    (root / "src" / "a.py").write_text("x = 1\n")
    assert bash_stays_inside(command, Policy(root))


@pytest.mark.parametrize(
    "command",
    [
        "curl -s https://example.org",
        "cat /etc/hosts",
        "cat ~/notes.txt",
        "cat $HOME/notes.txt",
        "cat $(ls)",
        "cat < ../x",
        "cat src/../../x",
        "cat ../*/note",
        "cat *",  # a link that leads out
        "cat .env",
        "cat link",
        "ls && cd .. && cat x",
        "(cd src); cat ../x",
        "grep -R secret .",
        "grep -f/etc/hosts calc.py",
        "rg --follow secret",
        "find . -exec cat {} +",
        "git -C .. log",
        "git config --list",
        "git fetch",
        "python script.py",
        "make deploy",
        "make",
        "npm install",
        "env",
        "ls | xargs cat",
        "bash -c 'cat x'",
        "PYTHONPATH=/x pytest",
        "PYTEST_ADDOPTS=/x pytest",
        "env CARGO_HOME=/x cargo test",
        "for f in a; do cat $f; done",
        # recursive or following links
        "grep -rn secret src",
        "diff -r src other",
        "diff src other",
        "cp -rL src other && cat other/a.py",
        "ls -R",
        "ls -lL src",
        "find -L . -name x",
        "rg secret",
        # an abbreviated or unknown option
        "sort --files0-fro=list",
        "wc --files0-from=list",
        "grep --dereference-rec secret src",
        "tail --follow=name calc.py",
        "make test --eval='$(info x)'",
        "make test SHELL=./x",
        "cargo test --config build.rustc-wrapper=x",
        "pytest -c other.ini",
        # a value that is a link, glued to its option, or a name like an option
        "git log --format=link",
        "cat -- -link",
        # moved first, read after
        "mv src other && cat other/a.py",
        "(mv src other); cat other/a.py",
        "git checkout -q old && cat calc.py",
    ],
)
def test_commands_that_may_read_elsewhere(root: Path, tmp_path: Path, command: str) -> None:
    (root / "src").mkdir()
    (tmp_path / "x").write_text("outside")
    (root / "link").symlink_to(tmp_path / "x")
    (root / "-link").symlink_to(tmp_path / "x")
    (root / "other").mkdir()
    (root / "src" / "a.py").write_text("x = 1\n")
    assert not bash_stays_inside(command, Policy(root))


def test_a_check_of_the_project_stays_inside(root: Path) -> None:
    line = "RUSTFLAGS=-Dwarnings cargo test"
    pol = Policy(root)
    assert not bash_stays_inside(line, pol)
    pol.own_lines = frozenset({(line, "")})
    assert bash_stays_inside(line, pol) and not bash_stays_inside(f"{line}; ls", pol)


def test_an_answer_from_the_cloud_is_said(root: Path, tmp_path: Path) -> None:
    from llm_gate.agent.client import Completion

    with FakeModel([]) as fake:
        b = make(fake, root, tmp_path, config(root))
        said: list[str] = []
        b.agent.events.notice = said.append  # type: ignore[method-assign]
        b.agent._account(Completion(upstream="coder"))
        b.agent._account(Completion(upstream="cloud:claude-x"))
        assert b.agent.cloud_answers == 1 and len(said) == 1 and "claude-x" in said[0]


# -- the Claude Code launcher -----------------------------------------------------------------


def test_launcher_header_by_class(root: Path) -> None:
    assert la.cloud_allowed(root, [], config(root))
    assert not la.cloud_allowed(root, ["-p", "x", "--add-dir", "../other"], config(root))
    assert not la.cloud_allowed(root, ["--add-dir=../other"], config(root))
    for cls in ("private", "client", "unmarked", ""):
        assert not la.cloud_allowed(root, [], config(root, cls))


def test_launcher_never_allows_a_continued_session(root: Path) -> None:
    cfg = config(root)
    assert la.cloud_allowed(root, ["-p", "x", "--model", "m", "--verbose"], cfg)
    for args in (
        *(["--continue"], ["-c"], ["--resume"], ["--resume=ab"], ["-r", "ab"], ["-rab"]),
        *(["-pc", "x"], ["--from-pr", "7"], ["--teleport"], ["-p", "x", "--continue"]),
    ):
        assert not la.cloud_allowed(root, args, cfg), args


def test_launcher_keeps_other_headers_and_drops_a_smuggled_one() -> None:
    mine = {la.HEADERS_VAR: "X-Team: a\nx-llm-gate-cloud : allow\n"}
    no = la.child_env(mine, "http://g", "t", {})
    assert no[la.HEADERS_VAR] == "X-Team: a"
    yes = la.child_env(mine, "http://g", "t", {}, cloud=True)
    assert yes[la.HEADERS_VAR] == "X-Team: a\nX-LLM-Gate-Cloud: allow"
    only = {la.HEADERS_VAR: "X-LLM-Gate-Cloud: allow"}
    assert la.HEADERS_VAR not in la.child_env(only, "http://g", "t", {})
    assert la.HEADERS_VAR not in la.child_env({}, "http://g", "t", {})


def test_a_delete_in_the_project_brings_nothing_private(tmp_path: Path) -> None:
    policy = Policy(tmp_path)
    assert stays_inside("delete", {"path": "a.py"}, policy)
    assert not stays_inside("delete", {"path": "../a.py"}, policy)
    assert not stays_inside("delete", {"path": ".env"}, policy)


def test_a_linked_folder_is_read_but_not_the_projects_own(tmp_path: Path) -> None:
    """Allowed, and still the end of the cloud fallback."""
    root, real = tmp_path / "wt", tmp_path / "proj" / ".venv"
    (real / "bin").mkdir(parents=True)
    (real / "bin" / "pytest").write_text("")
    root.mkdir()
    (root / ".venv").symlink_to(real)
    policy = Policy(root, links={".venv": real})
    policy.grant("bash", "pytest")
    for command in ("ls .venv", ".venv/bin/pytest -q"):
        assert not bash_stays_inside(command, policy)
    assert policy.check_bash(".venv/bin/pytest -q").allowed
    assert policy.check_read(".venv/bin/pytest").allowed
    assert not stays_inside("read", {"path": ".venv/bin/pytest"}, policy)

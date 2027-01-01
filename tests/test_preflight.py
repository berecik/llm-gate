# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate code --check``: would a ladder start here? It looks, and changes nothing."""

from __future__ import annotations

import io
import json
import shutil
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, text
from test_cascade import CHECK, GOOD, _env, make_repo  # noqa: F401 — autouse fixture
from test_ladder import task

from llm_gate.agent import cli, laddergen, setup_run
from llm_gate.agent.cascade import CASCADE_EXIT
from llm_gate.agent.headless import EXIT_CODES
from llm_gate.agent.preflight import NOT_READY
from llm_gate.config import PACKAGE_DEFAULTS
from llm_gate.slots import Slots

ALLOW = ("--allow", f"bash:{CHECK}")
Look = Callable[..., tuple[int, dict[str, Any]]]


def git(repo: Path, *args: str, code: int = 0) -> None:
    r = subprocess.run(["git", *args], cwd=repo, capture_output=True, check=False)
    assert r.returncode == code, r.stderr


def everything(*roots: Path) -> dict[str, tuple[int, int]]:
    """Every file and folder, with what a write would change."""
    found = [p for r in roots for p in (r, *r.rglob("*")) if p.exists()]
    return {str(p): (p.lstat().st_mtime_ns, p.lstat().st_size) for p in found}


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    return make_repo(tmp_path / "proj", GOOD)


@pytest.fixture
def fake() -> Iterator[FakeModel]:
    with FakeModel(lambda _body, _idx: text("nobody asks")) as model:
        model.served = ["fast", "deep"]
        yield model


@pytest.fixture
def look(
    repo: Path, fake: FakeModel, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> Look:
    """``look(*options)``: the command line → exit code and JSON. No model is ever asked and
    nothing is written."""
    site = tmp_path / "site"
    site.mkdir()
    models = {"fast": "fast", "deep": "deep"}
    (site / "agent.yaml").write_text(json.dumps({"cascade": {"models": models}}))
    monkeypatch.setenv("LLM_GATE_CONFIG_ROOT", f"{PACKAGE_DEFAULTS}:{site}")
    monkeypatch.setenv("LLM_GATE_SLOT_DIR", str(tmp_path / "slots"))
    monkeypatch.setenv("LLM_GATE_URL", fake.url)

    def run(*options: str) -> tuple[int, dict[str, Any]]:
        before = everything(tmp_path)
        code = cli.main(["--check", "-C", str(repo), "--output", "json", *ALLOW, *options])
        assert everything(tmp_path) == before and fake.bodies == []
        got = json.loads(capsys.readouterr().out)
        assert (got["kind"], got["schema"], got["exit_code"]) == ("preflight", 1, code)
        return code, got

    return run


def rows(got: dict[str, Any]) -> dict[str, str]:
    return {i["item"]: i["status"] for i in got["items"]}


def detail(got: dict[str, Any], item: str) -> str:
    return next(str(i["detail"]) for i in got["items"] if i["item"] == item)


def write_tasks(tmp_path: Path, *tasks: dict[str, Any]) -> str:
    (tmp_path / "tasks.json").write_text(json.dumps(list(tasks)))
    return str(tmp_path / "tasks.json")


def test_all_is_well(look: Look, tmp_path: Path, repo: Path) -> None:
    (repo / ".llm-gate" / "protected.yaml").write_text("never: [frozen.txt]\n")
    focus = [{"file": "calc.py", "symbol": "add"}]
    file = write_tasks(tmp_path, task("a", focus=focus))
    options = ("--ladder", "--tasks", file, "--slot", "gpu", "--branch", "night/x")
    code, got = look(*options, "--deadline", "06:00", "-p", "the intent")
    assert (code, got["status"], got["error"]) == (0, "ok", "")
    assert rows(got) == dict.fromkeys(
        ["settings", "gate", "slot", "worktree", "links", "permissions.yaml", "checks.yaml"]
        + ["check adds", "protected.yaml", "tasks", "branch", "deadline"],
        "ok",
    )


def test_the_exit_code_is_its_own() -> None:
    assert NOT_READY not in {*CASCADE_EXIT.values(), *EXIT_CODES.values(), 75}


def test_the_text_has_a_line_for_each_item(look: Look, repo: Path, capsys: Any) -> None:
    write(".llm-gate/checks.yaml", "{adds: sh odd.sh}\n")(repo)
    assert cli.main(["--check", "-C", str(repo)]) == NOT_READY
    out = capsys.readouterr().out.splitlines()
    assert len(out) == len(look()[1]["items"])
    assert any(x.startswith("FAIL    check adds: sh odd.sh: ") and "--allow" in x for x in out)


def write(name: str, content: str) -> Callable[[Path], None]:
    def do(repo: Path) -> None:
        (repo / name).parent.mkdir(exist_ok=True)
        (repo / name).write_text(content)

    return do


def ignored(name: str) -> Callable[[Path], None]:
    def do(repo: Path) -> None:
        write(f".llm-gate/{name}", "never: []\n")(repo)
        write(".gitignore", ".llm-gate/\n")(repo)

    return do


def conflict(repo: Path) -> None:
    git(repo, "checkout", "-qb", "other")
    write("calc.py", "x = 1\n")(repo)
    git(repo, "commit", "-qam", "other")
    git(repo, "checkout", "-q", "main")
    write("calc.py", "x = 2\n")(repo)
    git(repo, "commit", "-qam", "main")
    git(repo, "merge", "-q", "other", code=1)


@pytest.mark.parametrize(
    ("spoil", "item", "why"),
    [
        (write(".llm-gate/checks.yaml", "checks: 3\n"), "checks.yaml", "a list or a mapping"),
        (write(".llm-gate/permissions.yaml", "allow: 3\n"), "permissions.yaml", "allow"),
        (write(".llm-gate/protected.yaml", "nevr: []\n"), "protected.yaml", "unknown keys: nevr"),
        (ignored("protected.yaml"), "protected.yaml", "ignored by git"),
        (ignored("permissions.yaml"), "permissions.yaml", "ignored by git"),
        (write(".llm-gate/review.md", "x" * 5000), "review.md", "at most"),
        (write(".llm-gate/links.yaml", "links: [../x]\n"), "links", "not a folder below"),
        (conflict, "worktree", "calc.py"),
    ],
    ids=lambda x: x if isinstance(x, str) else "",
)
def test_a_project_that_would_stop_a_run(
    look: Look, repo: Path, spoil: Callable[[Path], None], item: str, why: str
) -> None:
    spoil(repo)
    code, got = look()
    assert (code, got["status"]) == (NOT_READY, "not_ready")
    assert rows(got)[item] == "fail" and why in detail(got, item)
    assert item in got["error"]


def generator(repo: Path, answer: str = "", **change: Any) -> None:
    """A project with one generator; ``answer``: what the person says to it."""
    write("tools/gen.sh", change.pop("script", "true\n"))(repo)
    entry = {"id": "codegen", "command": "sh tools/gen.sh", "owns": ["out"], **change}
    write(".llm-gate/generators.yaml", json.dumps({"generators": [entry]}))(repo)
    if answer:
        said = [answer, "codegen", "--cwd", str(repo)]
        out = io.StringIO()
        code = laddergen.main(said, out=out, err=out, reader=lambda _q: "yes", terminal=True)
        assert code == 0, out.getvalue()


WELL = {"check": "sh tools/gen.sh --check", "inputs": ["calc.py"]}


@pytest.fixture
def sandbox(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(setup_run, "sandbox_backend", lambda: "bwrap")
    monkeypatch.setattr(setup_run, "database_sockets", list)


@pytest.mark.usefixtures("sandbox")
def test_a_generator_without_a_yes(look: Look, repo: Path) -> None:
    """And the same one with a yes, or a no; an uncommitted change counts, as in a run."""
    generator(repo, **WELL)
    code, got = look()
    assert (code, rows(got)["generators.yaml"]) == (NOT_READY, "ok")
    assert rows(got)["generator codegen"] == "fail"
    assert "llm-gate generators approve codegen" in detail(got, "generator codegen")
    generator(repo, "approve", **WELL)
    code, got = look()
    assert (code, rows(got)["generator codegen"]) == (0, "ok")
    assert detail(got, "generator codegen").startswith("approved on 2")
    write("tools/gen.sh", "false\n")(repo)
    code, got = look()
    assert code == NOT_READY and "the script tools/gen.sh" in detail(got, "generator codegen")
    generator(repo, "refuse", **WELL)
    code, got = look()
    assert code == 0 and "it does not run" in detail(got, "generator codegen")


@pytest.mark.usefixtures("sandbox")
@pytest.mark.parametrize(
    ("spoil", "change", "item", "status", "why"),
    [
        (write(".llm-gate/generators.yaml", "generators: ["), {}, "", "fail", "no YAML"),
        (ignored("other.yaml"), {}, "", "fail", "ignored by git"),
        (write(".gitignore", "out/\n"), {}, "codegen", "fail", "git ignores it"),
        (write(".llm-gate/protected.yaml", "never: [out/x]\n"), {}, "codegen", "fail", "never"),
        (write("out/a", "by hand\n"), {}, "codegen", "warn", "do not look generated"),
        (None, {"network": True}, "codegen", "warn", "with the network"),
        (None, {"network": "database"}, "codegen", "warn", "no socket"),
        (None, {"check": "", "inputs": []}, "codegen", "warn", "`check`"),
        (None, {"command": "node tools/gen.sh"}, "codegen", "fail", "node is not"),
        (
            None,
            {"script": "# git log\nfor f in $(git ls-files); do :; done\n"},
            "codegen",
            "warn",
            "tools/gen.sh calls git",
        ),
        (None, {"script": "# git log\ncat .git/x; echo legit log\n"}, "codegen", "ok", ""),
    ],
    ids=lambda x: x if isinstance(x, str) else "",
)
def test_a_generator_that_would_stop_a_run_or_surprise(
    look: Look,
    repo: Path,
    monkeypatch: pytest.MonkeyPatch,
    spoil: Callable[[Path], None] | None,
    change: dict[str, Any],
    item: str,
    status: str,
    why: str,
) -> None:
    generator(repo, "approve", **{**WELL, **change})
    if spoil:
        spoil(repo)
        git(repo, "add", "-A")
    if "node" in str(change):
        monkeypatch.setattr(setup_run, "missing_programs", lambda _steps, _cfg: ["node"])
    code, got = look()
    item = f"generator {item}" if item else "generators.yaml"
    assert (rows(got)[item], code) == (status, NOT_READY if status == "fail" else 0), got["items"]
    assert why in detail(got, item)


@pytest.mark.usefixtures("sandbox")
def test_an_empty_package_cache_is_said(look: Look, repo: Path) -> None:
    """Of what the project locks and the script names, when the generator is offline and nothing is
    installed here."""
    calls = {**WELL, "script": "npm run api\n(cd x && cargo build)\n"}
    write(".gitignore", "node_modules/\n")(repo)
    write("app/package-lock.json", "{}")(repo)
    write("Cargo.lock", '[[package]]\nname = "own"\n')(repo)
    generator(repo, "approve", **calls)
    code, got = look()
    said = detail(got, "generator codegen")
    assert (code, rows(got)["generator codegen"]) == (0, "warn")
    assert "it may need" in said and "npm" in said and "npm ci" in said and "LADDER.md" in said
    assert "cargo" not in said  # its only package is the project's own
    write("Cargo.lock", '[[package]]\nname = "x"\nsource = "registry+x"\n')(repo)
    (repo / "app/node_modules").mkdir()
    cargo = setup_run.cache_dir() / "cargo"
    cargo.mkdir(parents=True)
    said = detail(look()[1], "generator codegen")
    assert "cargo fetch" in said and "npm" not in said
    (cargo / "registry").mkdir()
    assert rows(look()[1])["generator codegen"] == "ok"
    (cargo / "registry").rmdir()
    generator(repo, "approve", **calls, network=True)
    assert "cache" not in detail(look()[1], "generator codegen")


@pytest.mark.usefixtures("sandbox")
def test_a_package_manager_that_nothing_points_to_is_not_named(look: Look, repo: Path) -> None:
    write(".gitignore", "target/\n")(repo)
    write("app/pubspec.lock", "packages: {}\n")(repo)
    write("core/Cargo.lock", '[[package]]\nname = "x"\nsource = "registry+x"\n')(repo)
    quiet = {**WELL, "script": "# dart run x\necho 'go on'\n", "inputs": ["app/**", "core/**"]}
    generator(repo, "approve", **quiet)
    assert rows(look()[1])["generator codegen"] == "ok"
    # It builds beside that lock file: its script may call the tool through another program.
    generator(repo, "approve", **quiet, scratch=["core/target"])
    said = detail(look()[1], "generator codegen")
    assert "cargo fetch" in said and "dart pub" not in said


@pytest.mark.usefixtures("sandbox")
def test_what_a_generator_or_a_check_may_not_write(look: Look, repo: Path) -> None:
    """A folder that is linked, and at `contained` the generator's own places for the checks."""
    write(".gitignore", "/tool\n/node_modules\n")(repo)
    for name in ("tool", "node_modules"):
        (repo / name).mkdir()
    generator(repo, "approve", **WELL)
    links = ("--link", "tool", "--link", "node_modules")
    code, got = look(*links)
    assert (code, rows(got)["generator codegen"]) == (0, "warn")
    said = detail(got, "generator codegen")
    assert "tool is linked" in said and "may fail" in said and "node_modules" not in said
    assert "generated places" not in rows(got)
    code, got = look("--commands", "contained")
    assert (code, rows(got)["generated places"]) == (0, "warn")
    assert "read-only" in detail(got, "generated places")
    generator(repo, "approve", **WELL, scratch=["tool"])
    assert look()[0] == 0
    code, got = look(*links)
    assert code == NOT_READY and "tool is linked" in detail(got, "generator codegen")


@pytest.mark.usefixtures("sandbox")
def test_a_generator_needs_the_sandbox(
    look: Look, repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    generator(repo, "approve", **WELL)
    monkeypatch.setattr(setup_run, "sandbox_backend", lambda: "")
    code, got = look()
    assert (code, rows(got)["generator codegen"]) == (NOT_READY, "fail")
    assert "bubblewrap" in detail(got, "generator codegen")


@pytest.mark.parametrize("bare", [True, False])
def test_no_repository_to_work_in(look: Look, repo: Path, bare: bool) -> None:
    shutil.rmtree(repo)
    repo.mkdir()
    if bare:
        git(repo, "init", "-q", "--bare")
    code, got = look()
    assert code == NOT_READY and rows(got)["worktree"] == "fail"
    assert rows(got)["checks.yaml"] == "skipped"


def test_what_nobody_reads_or_would_miss_is_a_warning(look: Look, repo: Path) -> None:
    write(".llm-gate/checks.yaml", f"checks: [{{name: adds, command: '{CHECK}', timeout: 3}}]\n")(
        repo
    )
    write(".llm-gate/permissions.yaml", "alow: {}\n")(repo)
    code, got = look("--deep-model", "gone")
    assert code == 0 and got["status"] == "ok"
    assert {k for k, v in rows(got).items() if v == "warn"} == {
        "gate",
        "checks.yaml",
        "permissions.yaml",
    }
    assert "gone" in detail(got, "gate") and "'timeout' is not known" in detail(got, "checks.yaml")
    assert "'alow' is not known" in detail(got, "permissions.yaml")


def test_a_gate_without_the_models_or_away(
    look: Look, fake: FakeModel, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake.served = ["other"]
    code, got = look()
    assert (code, rows(got)["gate"]) == (NOT_READY, "fail")
    assert "fast" in detail(got, "gate") and "other" in detail(got, "gate")
    monkeypatch.setenv("LLM_GATE_URL", "http://127.0.0.1:9")
    code, got = look()  # at once: gate_wait_s is not waited for
    assert (code, rows(got)["gate"]) == (NOT_READY, "fail")


def test_a_held_slot_is_seen_and_not_taken(look: Look) -> None:
    lease = Slots().take("gpu", "trainer")
    assert lease is not None
    code, got = look("--slot", "gpu", "--slot-wait", "60")
    assert (code, rows(got)["slot"]) == (0, "warn") and "trainer" in detail(got, "slot")
    assert look("--slot", "gpu", "--slot-wait", "0")[0] == NOT_READY  # such a run ends "busy"
    assert Slots().holds(lease)


@pytest.mark.parametrize(
    ("bad", "why"),
    [
        ({"id": "a"}, "no instruction"),
        (task("a", focus=[{"file": "calc.py"}]), "either symbol or lines"),
        (task("a", check={"command": ""}), "check needs a command"),
        (task("a", focus=[{"file": "gone.py", "lines": "1-2"}]), "no file of the project"),
        (task("a", focus=[{"file": "keep.py", "lines": "1-2"}]), "is protected"),
    ],
)
def test_tasks_that_a_run_refuses(
    look: Look, repo: Path, tmp_path: Path, bad: dict[str, Any], why: str
) -> None:
    write(".llm-gate/protected.yaml", "never: [keep.py]\n")(repo)
    write("keep.py", "x\n")(repo)
    code, got = look("--tasks", write_tasks(tmp_path, bad))
    assert (code, rows(got)["tasks"]) == (NOT_READY, "fail") and why in detail(got, "tasks")


def test_the_check_of_a_task_has_a_line_of_its_own(look: Look, repo: Path, tmp_path: Path) -> None:
    write("out/x", "x\n")(repo)
    write(".gitignore", "out/\n")(repo)
    file = write_tasks(
        tmp_path,
        task("a", check={"command": "sh odd.sh"}),
        task("b", check={"command": CHECK}),
        task("c", check={"command": CHECK, "cwd": "out"}),
    )
    code, got = look("--ladder", "--tasks", file)
    assert (code, rows(got)["tasks"]) == (NOT_READY, "ok")
    assert [rows(got)[f"check of {t}"] for t in "abc"] == ["fail", "ok", "fail"]
    assert "--allow 'bash:sh odd.sh'" in detail(got, "check of a")
    assert look("--tasks", file, "--allow", "bash:sh odd.sh")[1]["error"].startswith("check of c")


@pytest.mark.parametrize(
    ("own", "projects", "like"),
    [
        ({"command": "make -C api test"}, "make test", False),
        ({"command": "make -C api test"}, "{command: make test, cwd: api}", True),
        ({"command": "cd api && make test"}, "{command: make -k test, cwd: api}", True),
        ({"command": "make -f Makefile test"}, "make test", False),  # the same: no warning
        ({"command": "make lint"}, "make test", False),
        ({"command": "pytest tests/a.py"}, ".venv/bin/python -m pytest -q", False),
        ({"command": "pytest"}, ".venv/bin/python -m pytest -q", True),
        ({"command": "python manage.py test"}, "CI=1 uv run scripts/manage.py test", True),
    ],
)
def test_a_check_that_looks_like_one_of_the_projects(
    look: Look, repo: Path, tmp_path: Path, own: dict[str, str], projects: str, like: bool
) -> None:
    write("Makefile", "test:\n")(repo)
    write("api/Makefile", "test:\n")(repo)
    write(".llm-gate/checks.yaml", f"checks: {{all: {projects}}}\n")(repo)
    git(repo, "add", "-A")
    file = write_tasks(tmp_path, task("a", check=own))
    _, got = look("--tasks", file, "--allow", f"bash:{own['command']}")
    assert rows(got)["check of a"] == ("warn" if like else "ok"), detail(got, "check of a")
    assert ("the project's check all" in detail(got, "check of a")) is like


def test_options_that_a_run_refuses(look: Look) -> None:
    code, got = look("--branch", "main", "--deadline", "25:00")
    assert code == NOT_READY
    assert (rows(got)["branch"], rows(got)["deadline"]) == ("fail", "fail")
    for bad in (("--link", "nowhere"), ("--max-task-files", "0"), ("--max-task-lines", "-1")):
        code, got = look(*bad)
        assert code == NOT_READY and rows(got) == {"settings": "fail"}
    assert look("--max-task-files", "3", "--max-task-lines", "9")[0] == 0


@pytest.mark.parametrize("options", [["--cascade"], ["-p", "x"], ["--background"], ["--nope"]])
def test_a_line_that_cannot_be_meant_is_a_usage_error(
    repo: Path, capsys: Any, options: list[str]
) -> None:
    line = ["--check", "-C", str(repo), "--output", "json", *options]
    try:
        code = cli.main(line)
    except SystemExit as exc:
        code = int(str(exc.code))
    got = json.loads(capsys.readouterr().out)
    assert (code, got["status"], got["stop_reason"]) == (2, "error", "usage")
    assert options == ["--background"] or got["kind"] == "preflight"

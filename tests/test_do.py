# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate do``: the command line, the folder and its rules, asking, the dry run, what
the summary says, and undo with its limits."""

from __future__ import annotations

import io
import json
import os
import stat
import subprocess
import sys
import time
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, Reply, text, tools

import llm_gate
from llm_gate.agent import do_cli
from llm_gate.agent.do_cli import DoConfig, refused_folder, rules_for, split_line
from llm_gate.agent.journal import Journal, journals_dir, prune
from llm_gate.agent.session import new_id
from llm_gate.agent.settings import Settings, agent_config
from llm_gate.agent.tools import Tool, ToolContext, ToolResult
from llm_gate.gateway.__main__ import main as llm_gate_main

SRC = str(Path(llm_gate.__file__).parents[1])
Capture = pytest.CaptureFixture[str]


@pytest.fixture(autouse=True)
def _env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    home = tmp_path / "home"
    home.mkdir()
    for k, v in {
        "HOME": str(home),
        "LLM_GATE_TOKEN": "t0ken",
        "LLM_GATE_STATE_DIR": str(tmp_path / "state"),
        "LLM_GATE_PERMISSIONS": str(tmp_path / "permissions.yaml"),
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "t",
        "GIT_AUTHOR_EMAIL": "t@example.invalid",
        "GIT_COMMITTER_NAME": "t",
        "GIT_COMMITTER_EMAIL": "t@example.invalid",
    }.items():
        monkeypatch.setenv(k, v)
    yield


@pytest.fixture
def folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    d = tmp_path / "work"
    d.mkdir()
    for n in ("one.txt", "two.txt", "data.csv"):
        (d / n).write_text(f"{n}\n")
    monkeypatch.chdir(d)
    return d


@dataclass
class Got:
    code: int
    out: str
    err: str
    bodies: list[dict[str, Any]]

    @property
    def json(self) -> dict[str, Any]:
        out = json.loads(self.out)
        assert isinstance(out, dict)
        return out


def do(
    script: list[Reply] | Any,
    *argv: str,
    answers: list[str] | None = None,
    terminal: bool | None = None,
) -> Got:
    """Run the command against a fake model. ``answers``: a terminal with a person."""
    out, err = io.StringIO(), io.StringIO()
    left = list(answers or [])

    def reader(prompt: str) -> str:
        out.write(prompt)
        if not left:
            raise EOFError
        answer = left.pop(0)
        if answer == "^C":
            raise KeyboardInterrupt
        return answer

    at = answers is not None if terminal is None else terminal
    with FakeModel(script) as fake:
        os.environ["LLM_GATE_URL"] = fake.url
        try:
            code = do_cli.main(list(argv), out=out, err=err, reader=reader, terminal=at)
        finally:
            del os.environ["LLM_GATE_URL"]
    assert not left, f"never asked: {left}"
    return Got(code, out.getvalue(), err.getvalue(), fake.bodies)


def undo(*argv: str) -> Got:
    return do([], *argv, "--undo") if not argv or argv[0] == "-C" else do([], "--undo", *argv)


def move(a: str, b: str, **kw: Any) -> tuple[str, dict[str, Any]]:
    return "move", {"source": a, "destination": b, **kw}


def write(path: str, content: str = "new\n") -> tuple[str, dict[str, Any]]:
    return "write", {"path": path, "content": content}


def bash(command: str) -> tuple[str, dict[str, Any]]:
    return "bash", {"command": command}


def tree(root: Path) -> dict[str, str]:
    out = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root).as_posix()
        if ".git" in p.parts:
            continue
        if p.is_symlink():
            out[rel] = f"-> {os.readlink(p)}"
        else:
            out[rel] = "/" if p.is_dir() else p.read_bytes().decode("latin-1")
    return out


def git(root: Path, *args: str) -> None:
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


# -- the command line --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("argv", "options", "words"),
    [
        (["rename", "every", "txt"], [], ["rename", "every", "txt"]),
        (["-n", "look", "--verbose", "-m", "x"], ["-n"], ["look", "--verbose", "-m", "x"]),
        (["-m", "big", "go"], ["-m", "big"], ["go"]),
        (["-mbig", "go"], ["-mbig"], ["go"]),
        (["-nm", "big", "go"], ["-nm", "big"], ["go"]),
        (["--out", "json", "go"], ["--out", "json"], ["go"]),
        (["--output=json", "go"], ["--output=json"], ["go"]),
        (["--max-time", "5", "-C", "d", "a", "-n"], ["--max-time", "5", "-C", "d"], ["a", "-n"]),
        (["-v", "--", "-n", "is text"], ["-v"], ["-n", "is text"]),
        (["-n", "-"], ["-n"], ["-"]),
        (["--undo", "2026"], ["--undo"], ["2026"]),
        (["-m"], ["-m"], []),
    ],
)
def test_options_end_at_the_first_word(
    argv: list[str], options: list[str], words: list[str]
) -> None:
    assert split_line(argv) == (options, words)


def test_the_words_are_the_task(folder: Path) -> None:
    got = do([text("Three files.")], "what", "is", "here", "--verbose", "?")
    assert (got.code, got.out) == (0, "Three files.\n")
    system, user = got.bodies[0]["messages"]
    assert user["content"] == "what is here --verbose ?"
    assert "small job from the shell" in system["content"] and str(folder) in system["content"]
    assert "nothing was changed" in got.err and "[done] 1 steps" in got.err


def test_the_task_from_standard_input(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("sys.stdin", io.StringIO("list\nthe files\n"))
    got = do([text("ok")], "-")
    assert got.bodies[0]["messages"][1]["content"] == "list\nthe files\n"


def test_without_a_task(folder: Path) -> None:
    got = do([text("ok")], answers=["count them"])
    assert got.code == 0 and got.bodies[0]["messages"][1]["content"] == "count them"
    got = do([])
    assert got.code == 2 and "no task" in got.err and not got.bodies
    assert do([], answers=[""]).code == 2
    assert do([], answers=[]).code == 2  # end of input
    assert do([], answers=["^C"]).code == 130


def test_help_needs_no_token(monkeypatch: pytest.MonkeyPatch, capsys: Capture) -> None:
    monkeypatch.delenv("LLM_GATE_TOKEN")
    with pytest.raises(SystemExit) as stop:
        llm_gate_main(["do", "--help"])
    said = capsys.readouterr().out
    assert stop.value.code == 0 and "llm-gate do" in said and "--undo" in said


def test_no_token(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LLM_GATE_TOKEN")
    got = do([], "look")
    assert got.code == 2 and "LLM_GATE_TOKEN" in got.err


@pytest.mark.parametrize(
    ("argv", "needle"),
    [
        (["--no-such-option", "go"], "--no-such-option"),
        (["--max-steps", "many", "go"], "--max-steps"),
        (["--max-steps", "-1", "go"], "--max-steps"),
        (["--max-time", "nan", "go"], "--max-time"),
        (["-y", "go"], "--allow"),
        (["--allow", "write:/x", "go"], "nothing is written outside"),
        (["--allow", "nonsense", "go"], "KIND:PATTERN"),
        (["-n", "--allow", "bash:make", "go"], "--dry-run"),
        (["--undo", "a", "b"], "--undo"),
        ([], "no task"),
        (["-C", "/", "go"], "whole system"),
    ],
)
def test_a_usage_error_is_a_result(
    folder: Path, capsys: Capture, argv: list[str], needle: str
) -> None:
    try:
        code = llm_gate_main(["do", "--output", "json", *argv])
    except SystemExit as exc:
        code = int(exc.code or 0)
    res = json.loads(capsys.readouterr().out)
    assert code == 2 and needle in res.pop("error")
    head = {"version": 1, "kind": "do", "status": "error", "stop_reason": "usage"}
    assert res == {**head, "exit_code": 2}


def test_both_entry_points(folder: Path) -> None:
    env = {**os.environ, "PYTHONPATH": SRC, "LLM_GATE_URL": "http://127.0.0.1:9"}
    for module, words in (("llm_gate.agent", ["do", "-y", "x"]), ("llm_gate.gateway", ["do"])):
        done = subprocess.run(
            [sys.executable, "-m", module, *words],
            env=env,
            cwd=folder,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            check=False,
        )
        assert done.returncode == 2 and done.stderr.startswith("llm-gate do: "), done.stderr


# -- the folder --------------------------------------------------------------------------------


def test_folders_no_job_runs_in(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    home = tmp_path / "home"
    names = (".ssh", ".gnupg", ".config/app", ".aws", "photos", "repo/.git/hooks", "p/.llm-gate")
    for n in names:
        (home / n).mkdir(parents=True)
    (tmp_path / "state/agent").mkdir(parents=True)
    for here in (False, True):
        for bad in (Path("/"), tmp_path, tmp_path / "state/agent"):
            assert refused_folder(bad, here=here), bad
        for n in names:
            assert bool(refused_folder(home / n, here=here)) == (n != "photos"), n
    assert "--here" in refused_folder(home, here=False) and not refused_folder(home, here=True)
    assert "not a folder" in refused_folder(tmp_path / "nothing", here=False)
    (tmp_path / "link").symlink_to(home / ".ssh")
    got = do([], "-C", str(tmp_path / "link"), "go")
    assert got.code == 2 and "settings and keys" in got.err


def test_in_the_home_folder_hidden_files_stay(tmp_path: Path) -> None:
    home = tmp_path / "home"
    (home / ".config").mkdir()
    (home / ".config/x").write_text("k")
    script = [
        tools(
            write(".bashrc"),
            write(".ssh/authorized_keys"),
            bash("echo x >> .profile"),
            ("read", {"path": ".config/x"}),
            bash("cat .config/x"),
            move("a.txt", ".hidden"),
            write("notes.txt"),
        ),
        text("ok"),
    ]
    (home / "a.txt").write_text("a")
    assert do([], "-C", str(home), "go").code == 2
    got = do(script, "-C", str(home), "--here", "--output", "json", "go")
    assert got.code == 3 and len(got.json["refused"]) == 6
    assert set(tree(home)) == {".config", ".config/x", "a.txt", "notes.txt"}


def test_the_folder_is_the_current_one_in_a_repository(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo = tmp_path / "repo"
    for n in ("photos/2024/a.txt", "photos/2023/b.txt", "top.txt"):
        (repo / n).parent.mkdir(parents=True, exist_ok=True)
        (repo / n).write_text(n)
    git(repo, "init", "-q")
    git(repo, "add", "-A")
    git(repo, "commit", "-qm", "x")
    monkeypatch.chdir(repo / "photos/2024")
    script = [
        tools(
            write("../2023/b.txt"),
            write("../../top.txt"),
            move("a.txt", "../2023/a.txt"),
            bash("rm ../2023/b.txt"),
            bash("git add -A"),
            bash("git status"),
            write("new.txt"),
        ),
        text("ok"),
    ]
    before = tree(repo)
    got = do(script, "--output", "json", "go")
    res = got.json
    assert got.code == 3 and len(res["refused"]) == 6
    assert tree(repo) == {**before, "photos/2024/new.txt": "new\n"}
    assert res["project"] == str(repo / "photos/2024")
    assert res["files_changed"] == [{"path": "new.txt", "change": "added"}]
    assert any("git commands ask" in n for n in res["notices"])
    staged = subprocess.run(
        ["git", "diff", "--cached", "--name-only"], cwd=repo, capture_output=True, check=True
    )
    assert staged.stdout == b""


def test_the_rules_of_the_repository_hold_below_its_top(tmp_path: Path) -> None:
    repo, sub = tmp_path / "repo", tmp_path / "repo/photos"
    sub.mkdir(parents=True)
    git(repo, "init", "-q")
    (repo / ".llm-gate").mkdir()
    (repo / ".llm-gate/permissions.yaml").write_text(
        "allow:\n  bash: [make thumbs]\n  write: ['photos/**']\n"
        "ask:\n  write: [photos/slow/**]\n"
        "deny:\n  bash: [wc]\n  write: [photos/originals/**, '**/*.raw']\n"
    )
    (tmp_path / "permissions.yaml").write_text(f"allow:\n  write: ['{tmp_path}/**']\n")
    s = Settings.from_config(agent_config())
    policy, notes = rules_for(sub, s, dry_run=False)
    said = {
        n: policy.check_write(n).verdict
        for n in ("a.txt", "originals/a", "x/y.raw", "slow/a", "../a.txt", ".llm-gate/x")
    }
    assert said == {
        "a.txt": "allow",
        "originals/a": "deny",
        "x/y.raw": "deny",
        "slow/a": "ask",
        "../a.txt": "deny",
        ".llm-gate/x": "deny",
    }
    ran = {c: policy.check_bash(c).verdict for c in ("wc a", "make thumbs", "git log", "ls")}
    assert ran == {"wc a": "deny", "make thumbs": "ask", "git log": "ask", "ls": "allow"}
    assert len(notes) == 2 and "does not count" in notes[0]
    # at the top git runs as in `llm-gate code`
    top, notes = rules_for(repo, s, dry_run=False)
    assert top.check_bash("git log").allowed and len(notes) == 1
    dry, _ = rules_for(sub, s, dry_run=True)
    assert not dry.check_bash("git log").allowed and dry.check_bash("ls").allowed
    (sub / ".llm-gate").symlink_to(repo / ".llm-gate")
    with pytest.raises(ValueError, match="through a link"):
        rules_for(sub, s, dry_run=False)


# -- asking ------------------------------------------------------------------------------------


def test_nobody_to_ask(folder: Path) -> None:
    got = do([tools(bash("mv one.txt x.txt")), text("could not")], "go")
    assert got.code == 3 and got.out == "could not\n"
    assert "refused bash: mv one.txt x.txt" in got.err and (folder / "one.txt").exists()


def test_a_person_is_asked(folder: Path) -> None:
    script = [
        tools(bash("mv one.txt x.txt")),
        tools(bash("mv two.txt y.txt")),
        tools(bash("sudo ls")),  # a deny is no question
        text("done"),
    ]
    got = do(script, "go", answers=["y", "n"])
    assert got.code == 3
    assert (folder / "x.txt").exists() and (folder / "two.txt").exists()
    assert got.out.count("Allow? [y]es once / [a]lways this session / [N]o") == 2
    assert "● bash mv one.txt x.txt" in got.out and "done" in got.out and got.err == ""
    assert "commands, which undo does not take back 1: `mv one.txt x.txt`" in got.out
    assert "llm-gate do --undo" not in got.out


def test_ctrl_c_at_a_question(folder: Path) -> None:
    got = do([tools(write("a.txt"), bash("make x"), write("b.txt"))], "go", answers=["^C"])
    assert got.code == 130 and "added 1: a.txt" in got.out and "[interrupted]" in got.out
    assert undo().code == 0 and not (folder / "a.txt").exists()


def test_an_allowed_program_is_not_asked_about(folder: Path) -> None:
    script = [tools(bash("touch t.txt")), text("ok")]
    got = do(script, "--allow", "bash:touch", "go")
    assert got.code == 0 and (folder / "t.txt").exists()
    assert "not by the file tools (a command, or somebody meanwhile) 1: added t.txt" in got.err


# -- the dry run -------------------------------------------------------------------------------


@pytest.mark.parametrize("person", [False, True])
def test_a_dry_run_changes_nothing(folder: Path, tmp_path: Path, person: bool) -> None:
    # Neither the user's rules nor an answer open it.
    (tmp_path / "permissions.yaml").write_text(
        f"allow:\n  bash: ['*', mv, 'find . -delete']\n  write: ['**', '{tmp_path}/**']\n"
    )
    (folder / "sub").mkdir()
    calls = [
        write("one.txt"),
        ("edit", {"path": "one.txt", "old_string": "one", "new_string": "1"}),
        move("one.txt", "One.txt"),
        ("copy", {"source": "one.txt", "destination": "c.txt"}),
        ("mkdir", {"path": "d"}),
        ("delete", {"path": "two.txt"}),
        ("delete", {"path": "sub", "recursive": True}),
        *(
            bash(c)
            for c in (
                "mv one.txt x",
                "echo x > one.txt",
                "touch t",
                "find . -delete",
                "sort -o one.txt two.txt",
                'python -c \'open("p", "w")\'',
                "git init",
                "make test",
                "ls && rm one.txt",
            )
        ),
    ]
    before = tree(folder)
    script = [tools(*calls), tools(bash("ls -la"), bash("wc -l *.txt")), text("I would …")]
    got = do(script, "-n", "--output", "json", "go") if not person else None
    if got is None:
        got = do(script, "-n", "go", answers=[])
        assert "Allow?" not in got.out and "dry run: nothing was changed" in got.out
    else:
        assert got.json["dry_run"] and len(got.json["refused"]) == len(calls)
        assert [c["command"] for c in got.json["commands"]] == ["ls -la", "wc -l *.txt"]
        assert got.json["files_changed"] == [] and got.json["undo"] is None
    assert got.code == 3 and tree(folder) == before
    assert "DRY RUN" in got.bodies[0]["messages"][0]["content"]
    assert not journals_dir().exists()


# -- the summary -------------------------------------------------------------------------------

BIG = [
    tools(
        move("one.txt", "One.txt"),
        move("two.txt", "sub/"),
        ("edit", {"path": "data.csv", "old_string": "data", "new_string": "DATA"}),
        write("made.txt"),
        write("tmp.txt"),
    ),
    tools(
        ("delete", {"path": "tmp.txt"}),
        ("delete", {"path": "old", "recursive": True}),
        ("copy", {"source": "pics", "destination": "pics2"}),
        ("mkdir", {"path": "empty/deep"}),
        ("edit", {"path": "One.txt", "old_string": "one", "new_string": "1"}),
        move("made.txt", "fresh.txt"),
    ),
    text("All done."),
]


def fill(root: Path) -> None:
    for n in ("old/a.txt", "old/deep/b.txt", "pics/p.jpg", "pics/q/r.jpg"):
        (root / n).parent.mkdir(parents=True, exist_ok=True)
        (root / n).write_bytes(b"\x00\xff" + n.encode())
    (root / "old/link").symlink_to("a.txt")
    (root / "sub").mkdir()


def test_the_summary_is_what_happened(folder: Path) -> None:
    fill(folder)
    got = do(list(BIG), "go", answers=[])
    assert got.code == 0
    for line in (
        "moved 2: one.txt → One.txt, two.txt → sub/two.txt",
        "added 4: empty/deep/, fresh.txt, pics2/p.jpg, pics2/q/r.jpg",
        "changed 2: One.txt, data.csv",
        "deleted 3: old/a.txt, old/deep/b.txt, old/link",
        "undo: llm-gate do --undo",
    ):
        assert f"\n{line}\n" in got.out, got.out
    assert "+DATA" not in got.out and "not by the file tools" not in got.out
    assert got.out.count("●") == 11 and "All done." in got.out


def test_the_summary_for_a_program(folder: Path) -> None:
    fill(folder)
    got = do([*BIG[:2], tools(bash("touch t")), BIG[2]], "--output", "json", "go")
    res = got.json
    assert {"path": "One.txt", "change": "moved", "from": "one.txt"} in res["files_changed"]
    assert {"path": "old/a.txt", "change": "deleted"} in res["files_changed"]
    assert res["kind"] == "do" and res["not_by_tools"] == [] and "+DATA" in res["diff"]
    assert res["undo"] == {"id": res["session"], "too_large": [], "commands": []}


def test_verbose_shows_the_diff_and_many_names_are_cut(folder: Path) -> None:
    script = [tools(*(write(f"n{i:02}.txt") for i in range(25))), text("ok")]
    got = do(script, "-v", "go", answers=[])
    assert "added 25: n00.txt" in got.out and "n19.txt … and 5 more" in got.out
    assert "+++ b/n24.txt" in got.out


def test_too_many_files_to_compare(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(do_cli, "MAX_ENTRIES", 2)
    got = do([tools(write("a")), text("ok")], "go")
    assert got.code == 0 and "added 1: a" in got.err and "is not listed" in got.err


# -- undo --------------------------------------------------------------------------------------


def test_undo_takes_all_of_it_back(folder: Path) -> None:
    fill(folder)
    (folder / "old").chmod(0o750)
    (folder / "data.csv").chmod(0o640)
    os.utime(folder / "data.csv", (1e9, 1e9))
    before = tree(folder)
    assert do(list(BIG), "go").code == 0
    assert tree(folder) != before
    got = undo()
    assert got.code == 0, got.err + got.out
    assert tree(folder) == before
    assert stat.S_IMODE((folder / "old").stat().st_mode) == 0o750
    info = (folder / "data.csv").stat()
    assert stat.S_IMODE(info.st_mode) == 0o640 and info.st_mtime == 1e9
    assert "moved back 3" in got.out and "restored" in got.out and "removed" in got.out
    again = undo()
    assert again.code == 2 and "no run in" in again.err


def test_undo_of_replaced_files_and_folders(folder: Path) -> None:
    (folder / "d").mkdir()
    (folder / "d/x").write_text("x")
    script = [
        tools(
            move("one.txt", "two.txt", overwrite=True),
            ("copy", {"source": "data.csv", "destination": "two.txt", "overwrite": True}),
            move("d", "e"),
            write("e/x", "changed"),
            move("e", "f/g"),
            write("one.txt", "another"),
        ),
        text("ok"),
    ]
    before = tree(folder)
    assert do(script, "go").code == 0
    assert undo().code == 0 and tree(folder) == before


def test_undo_refuses_after_a_change(folder: Path) -> None:
    script = [tools(move("one.txt", "One.txt"), write("a.txt"), write("b.txt")), text("ok")]
    do(script, "go")
    (folder / "One.txt").write_text("work of a person")
    (folder / "one.txt").write_text("another file of that name")
    now = tree(folder)
    got = undo()
    assert got.code == 1 and "One.txt" in got.err and "one.txt" in got.err
    assert "a.txt" not in got.err and tree(folder) == now
    res = do([], "--output", "json", "--undo").json
    assert res["status"] == "error" and res["exit_code"] == 1 and "One.txt" in res["error"]
    # back as the run left it: now it works
    (folder / "One.txt").write_text("one.txt\n")
    (folder / "one.txt").unlink()
    assert undo().code == 0 and set(tree(folder)) == {"one.txt", "two.txt", "data.csv"}


def test_undo_through_a_link_that_appeared(folder: Path, tmp_path: Path) -> None:
    do([tools(write("d/a.txt")), text("ok")], "go")
    (tmp_path / "other").mkdir()
    (folder / "d").rename(tmp_path / "other/d")
    (folder / "d").symlink_to(tmp_path / "other/d")
    got = undo()
    assert got.code == 1 and (tmp_path / "other/d/a.txt").exists()


def test_undo_says_what_a_command_did(folder: Path) -> None:
    allow = ("--allow", "bash:sed", "--allow", "bash:rm", "--allow", "bash:mv")
    script = [
        tools(write("script.sh"), write("keep.txt"), bash("rm script.sh"), bash("mv one.txt 1")),
        text("ok"),
    ]
    do(script, *allow, "go")
    got = undo()
    assert got.code == 3 and "removed 1: keep.txt" in got.out
    assert "not taken back — what this command may have changed: mv one.txt 1" in got.out
    assert (folder / "1").exists()
    # one that touched the same file after the tool did
    do([tools(write("z.txt"), bash("sed -i s/new/old/ z.txt")), text("ok")], *allow, "go")
    got = undo()
    assert got.code == 1 and "z.txt" in got.err and (folder / "z.txt").read_text() == "old\n"


def test_undo_never_goes_back_to_an_earlier_run_silently(folder: Path) -> None:
    do([tools(write("a.txt")), text("ok")], "first")
    do([tools(bash("touch t")), text("ok")], "--allow", "bash:touch", "second")
    got = undo()
    assert got.code == 3 and "the file tools changed nothing" in got.out and "touch t" in got.out
    assert (folder / "a.txt").exists()
    assert undo().code == 0 and not (folder / "a.txt").exists()
    # a run that only looked is none of them
    do([tools(write("b.txt")), text("ok")], "third")
    do([tools(bash("ls"), ("read", {"path": "b.txt"})), text("ok")], "fourth")
    assert undo().code == 0 and not (folder / "b.txt").exists()


def test_undo_by_id_and_by_folder(folder: Path, tmp_path: Path) -> None:
    first = do([tools(write("a.txt")), text("ok")], "--output", "json", "go").json["undo"]["id"]
    do([tools(write("b.txt")), text("ok")], "go")
    (tmp_path / "elsewhere").mkdir()
    assert undo("-C", str(tmp_path / "elsewhere")).code == 2
    assert undo("nonsense").code == 2
    assert undo(first).code == 0
    assert not (folder / "a.txt").exists() and (folder / "b.txt").exists()
    got = undo(first)
    assert got.code == 1 and "already" in got.err


def test_what_is_too_large_is_named(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (folder / "big.bin").write_bytes(b"\0" * 400)
    config = agent_config()
    config["do"]["undo"]["max_mb"] = 0.0003
    monkeypatch.setattr("llm_gate.agent.settings.agent_config", lambda: config)
    script = [
        tools(
            ("delete", {"path": "big.bin"}), ("delete", {"path": "one.txt"}), move("two.txt", "2")
        ),
        text("ok"),
    ]
    got = do(script, "go")
    assert "too large to keep for undo 1: big.bin" in got.err
    got = undo()
    assert got.code == 3 and "big.bin: its original was too large" in got.out
    assert set(tree(folder)) == {"one.txt", "two.txt", "data.csv"}


def test_a_run_that_was_killed(folder: Path) -> None:
    do([tools(write("a.txt"), move("one.txt", "1")), text("ok")], "go")
    file = next(journals_dir().iterdir()) / "journal.jsonl"
    lines = file.read_text().splitlines()
    assert json.loads(lines[-2]) | {"after": 0} == {"type": "done", "n": 2, "after": 0}
    file.write_text("\n".join(lines[:-2]) + '\n{"type": "do')
    got = undo()
    assert got.code == 1 and "killed in the middle" in got.err
    (folder / "1").rename(folder / "one.txt")  # it had not begun
    assert undo().code == 0 and set(tree(folder)) == {"one.txt", "two.txt", "data.csv"}


def test_a_journal_cannot_lead_out_of_its_folder(folder: Path, tmp_path: Path) -> None:
    run = do([tools(write("a.txt")), text("ok")], "--output", "json", "go").json["undo"]["id"]
    (tmp_path / "victim").write_text("x")
    file = journals_dir() / run / "journal.jsonl"
    file.write_text(file.read_text().replace('"a.txt"', '"../victim"'))
    got = undo(run)
    assert got.code == 2 and "leaves the folder" in got.err and (tmp_path / "victim").exists()


def test_the_journal_is_for_its_owner_alone(folder: Path) -> None:
    (folder / ".env").write_text("KEY=1\n")
    script = [tools(("delete", {"path": ".env"})), text("ok")]
    got = do(script, "go", "with", "password=hunter2hunter2")
    assert got.code == 0, got.err
    run = next(journals_dir().iterdir())
    for p in (journals_dir(), run, run / "files"):
        assert stat.S_IMODE(p.stat().st_mode) == 0o700, p
    files = [p for p in run.rglob("*") if p.is_file()]
    assert len(files) == 2 and all(stat.S_IMODE(p.stat().st_mode) == 0o600 for p in files)
    assert "hunter2" not in (run / "journal.jsonl").read_text()
    assert undo().code == 0 and (folder / ".env").read_text() == "KEY=1\n"


def test_old_journals_go(folder: Path, tmp_path: Path) -> None:
    d = tmp_path / "journals"
    for i in range(5):
        (d / f"20260101-00000{i}-abcdef").mkdir(parents=True)
    (d / "something else").mkdir()
    old = time.time() - 3 * 86400
    os.utime(d / "20260101-000003-abcdef", (old, old))
    prune(3, 2, directory=d)
    left = sorted(p.name for p in d.iterdir())
    assert left == ["20260101-000002-abcdef", "20260101-000004-abcdef", "something else"]
    prune(0, 0, directory=d)
    assert [p.name for p in d.iterdir()] == ["something else"]


def test_a_journal_that_cannot_be_written_stops_the_change(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def full(*a: Any) -> None:
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("llm_gate.agent.journal.Journal._write", full)
    got = do([tools(("delete", {"path": "one.txt"})), text("ok")], "go")
    assert (folder / "one.txt").exists() and "nothing was changed" in got.err
    assert "nothing was changed; tell the owner" in got.bodies[1]["messages"][-1]["content"]


def test_names_that_are_no_text(folder: Path) -> None:
    odd = os.fsdecode(b"odd\xff\n.txt")
    (folder / odd).write_text("x")
    before = tree(folder)
    got = do([tools(move("*", "x")), tools(("delete", {"path": odd})), text("ok")], "go")
    assert "deleted 1: 'odd\\udcff\\n.txt'" in got.err
    assert undo().code == 0 and tree(folder) == before


def test_a_download_is_kept_too(folder: Path) -> None:
    s = Settings.from_config(agent_config())
    policy, _ = rules_for(folder, s, dry_run=False)

    def run(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
        (ctx.root / args["path"]).write_text("from the internet")
        return ToolResult("ok")

    journal = Journal(folder, new_id())
    tool = journal.wrap({"download": Tool("download", "", {}, [], run)})["download"]
    tool.run({"path": "one.txt", "url": "https://example.org/x"}, ToolContext(folder, policy, s))
    assert journal.net().modified == ["one.txt"] and journal.finish([], [])
    assert undo().code == 0 and (folder / "one.txt").read_text() == "one.txt\n"


# -- settings and privacy ----------------------------------------------------------------------


def test_the_settings(folder: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert DoConfig.from_config(agent_config()["do"]) == DoConfig()
    for bad in ({"max_steps": -1}, {"cloud": "yes"}, {"undo": {"max_mb": "x"}}, {"undo": 3}, 5):
        with pytest.raises(ValueError, match="do"):
            DoConfig.from_config(bad)
    config = agent_config()
    config["do"] |= {"model": "small", "max_steps": 1, "undo": {"keep_runs": 0}}
    monkeypatch.setattr("llm_gate.agent.settings.agent_config", lambda: config)
    got = do([tools(write("a.txt"))], "go")
    assert got.code == 4 and got.bodies[0]["model"] == "small"
    assert not journals_dir().exists() and undo().code == 2
    got = do([tools(bash("ls")), text("ok")], "-m", "big", "--max-steps", "2", "go")
    assert got.code == 0 and got.bodies[0]["model"] == "big"


def test_no_knowledge_and_no_claude_unless_asked_for(
    folder: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    config = agent_config()
    config["fallback_models"] = []
    config["cascade"]["privacy"]["projects"] = {str(folder): "shareable"}
    monkeypatch.setattr("llm_gate.agent.settings.agent_config", lambda: config)

    def run() -> tuple[bool, bool]:
        with FakeModel([text("ok")]) as fake:
            monkeypatch.setenv("LLM_GATE_URL", fake.url)
            assert do_cli.main(["go"], out=io.StringIO(), err=io.StringIO(), terminal=False) == 0
            names = [t["function"]["name"] for t in fake.bodies[0]["tools"]]
            cloud = {k.lower(): v for k, v in fake.headers[0].items()}.get("x-llm-gate-cloud")
        return "search_knowledge" in names, cloud == "allow"

    assert run() == (False, False)
    config["do"] |= {"knowledge": True, "cloud": True}
    assert run() == (True, True)
    config["knowledge"]["enabled"] = False
    assert run() == (False, True)


def test_a_name_that_only_another_case_answers_for_is_not_there(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """On a disk that takes ``notes.txt`` for ``NOTES.TXT`` the old name of a move that
    only changes the case still answers; the journal must not take it for a file."""
    from llm_gate.agent import journal

    new = tmp_path / "NOTES.TXT"
    new.write_text("a")
    old = tmp_path / "notes.txt"
    os.link(new, old)  # what such a disk shows: both names, one file
    assert journal.mark(old).startswith("file:")  # two real entries: both are there
    real = os.listdir
    monkeypatch.setattr(journal.os, "listdir", lambda d: [n for n in real(d) if n != "notes.txt"])
    assert journal.mark(old) == "none"
    assert journal.mark(new).startswith("file:")
    assert journal.mark(tmp_path / "1234") == "none"

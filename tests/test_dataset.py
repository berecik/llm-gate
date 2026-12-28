# SPDX-License-Identifier: AGPL-3.0-or-later
"""The training dataset: selection, cleaning, example types, gates, versions.

Synthetic git repositories stand in for the owner's projects, one of them held
out, one a client's; a scripted fake stands in for the local model. Nothing
here talks to a network or a real gate."""

from __future__ import annotations

import json
import os
import subprocess
import threading
from collections.abc import Mapping
from datetime import UTC, datetime
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any

import pytest

from llm_gate.dataset import (
    build,
    clean,
    cli,
    commits,
    complete,
    dedup,
    heldout,
    localmodel,
    qa,
    transcripts,
)
from llm_gate.dataset.example import Example, from_json
from llm_gate.dataset.localmodel import LocalModel, NotNow
from llm_gate.dataset.settings import DatasetConfig, config_from
from llm_gate.dataset.sources import ai_coauthored, clean_message, select
from llm_gate.eval import agent, languages
from llm_gate.eval.agent import ModelError, RepoTools
from llm_gate.eval.cloud import CloudGateway
from llm_gate.eval.lock import build_lock, load_lock, write_lock
from llm_gate.eval.repos import RepoSpec

OWNER = "owner@example.org"
CUTOFF = "2025-06-15T00:00:00+00:00"

CALC_V1 = '''"""Small calculator."""

from helpers import clamp_value


def add(a, b):
    """Add two numbers."""
    total = a + b
    if total < 0:
        total = 0
    return total


def scale(values, factor):
    """Scale and clamp every value."""
    out = []
    for v in values:
        out.append(clamp_value(v * factor))
    return out
'''
CALC_V2 = CALC_V1.replace("        total = 0\n", "        raise ValueError(total)\n")
HELPERS = '''def clamp_value(value):
    """Keep a value between zero and one hundred."""
    if value < 0:
        return 0
    if value > 100:
        return 100
    return value
'''
SECRET_SAUCE = '''def ripple_merge(left, right):
    """Merge two ordered runs, the held-out way."""
    merged = []
    while left and right:
        source = left if left[0] <= right[0] else right
        merged.append(source.pop(0))
    merged.extend(left)
    merged.extend(right)
    return merged
'''
LATE = '''def after_the_cutoff(rows):
    """Only exists after the cut-off."""
    seen = {}
    for row in rows:
        key = row["late_key"]
        seen.setdefault(key, []).append(row)
    ordered = sorted(seen.items())
    return [group for _, group in ordered]
'''


def git(repo: Path, *args: str, date: str = "2025-06-01T12:00:00+00:00", who: str = OWNER) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "o",
        "GIT_AUTHOR_EMAIL": who,
        "GIT_COMMITTER_NAME": "o",
        "GIT_COMMITTER_EMAIL": who,
        "GIT_AUTHOR_DATE": date,
        "GIT_COMMITTER_DATE": date,
        "GIT_CONFIG_GLOBAL": "/dev/null",
        "GIT_CONFIG_SYSTEM": "/dev/null",
    }
    argv = ["git", "-C", str(repo), *args]
    return subprocess.run(argv, check=True, env=env, capture_output=True, text=True).stdout.strip()


def commit(repo: Path, files: Mapping[str, str], message: str, date: str, who: str = OWNER) -> str:
    if not (repo / ".git").exists():
        repo.mkdir(parents=True, exist_ok=True)
        git(repo, "init", "-q", "-b", "main")
    for rel, text in files.items():
        p = repo / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
    git(repo, "add", "-A")
    git(repo, "commit", "-q", "-m", message, date=date, who=who)
    return git(repo, "rev-parse", "HEAD")


def row(pid: str, path: Path, **more: Any) -> dict[str, Any]:
    return {
        "id": pid,
        "host": "gpu-box",
        "path": str(path),
        "rel": path.name,
        "class": "own",
        "confidence": "high",
        "canonical": True,
        "dup_of": None,
        "dup_group": None,
        "train": "yes",
        "git": {"owner_emails": [OWNER], "owner_share": 1.0},
        **more,
    }


class World:
    """A manifest, a lock and the repositories they describe."""

    def __init__(self, tmp: Path) -> None:
        self.tmp = tmp
        self.app = tmp / "calc"
        d = "2025-06-0{}T12:00:00+00:00"
        commit(self.app, {"calc.py": CALC_V1, "helpers.py": HELPERS}, "start", d.format(1))
        self.edit = commit(
            self.app,
            {"calc.py": CALC_V2},
            "Refuse a negative total instead of hiding it\n\nCo-Authored-By: Claude <x@y.example>",
            d.format(3),
        )
        self.late = self._commit_late()
        self.held = tmp / "sauce"
        commit(self.held, {"merge.py": SECRET_SAUCE}, "the held-out project", d.format(2))
        self.client = tmp / "bigclient"
        commit(self.client, {"x.py": HELPERS}, "work for a client", d.format(2))
        self.rows = [
            row("dev:calc", self.app),
            row("dev:sauce", self.held),
            row("dev:bigclient", self.client, **{"class": "client", "train": "no"}),
        ]
        self.cfg = self.config()

    def _commit_late(self) -> str:
        date = "2025-06-20T12:00:00+00:00"
        return commit(self.app, {"late.py": LATE}, "Group rows by their late key", date)

    def add_early(self, files: Mapping[str, str], message: str, date: str) -> None:
        """A commit from before the cut-off, put under the late one: dates stay in order."""
        git(self.app, "reset", "-q", "--hard", f"{self.late}~1")
        commit(self.app, files, message, date)
        self.late = self._commit_late()

    def config(self, **more: Any) -> DatasetConfig:
        manifest = self.tmp / "manifest.jsonl"
        manifest.write_text("".join(json.dumps(r) + "\n" for r in self.rows))
        lock = self.tmp / "heldout.lock.json"
        write_lock(
            lock,
            build_lock(
                self.rows,
                manifest.read_bytes(),
                cutoff=CUTOFF,
                held_out={"dev:sauce": "test"},
                now=datetime(2025, 7, 1, tzinfo=UTC),
            ),
        )
        limits = {"completion_min_lines": 3, "val_repo_share": 0.0} | more.pop("limits", {})
        return config_from(
            {
                "manifest": str(manifest),
                "lock": str(lock),
                "cache": str(self.tmp / "cache"),
                "limits": limits,
                **more,
            }
        )


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> World:
    monkeypatch.setenv("LLM_GATE_DATASET_DIR", str(tmp_path / "datasets"))
    monkeypatch.setenv("LLM_GATE_HOST", "gpu-box")
    return World(tmp_path)


def all_examples(path: Path) -> list[Example]:
    return [e for s in build.SPLITS for e in build.read_split(path / f"{s}.jsonl")]


# -- selection --------------------------------------------------------------------
def test_selection_takes_only_what_the_manifest_and_the_lock_allow(world: World) -> None:
    sel = select(world.rows, load_lock(world.cfg.lock), world.cfg)
    assert [p.id for p in sel.projects] == ["dev:calc"]
    assert sel.skipped == {"train: no (client)": 1, "held out by the lock": 1}


def test_a_project_a_client_has_a_copy_of_is_left_out(world: World) -> None:
    world.rows[0]["dup_group"] = 7
    world.rows[2]["dup_group"] = 7
    sel = select(world.rows, load_lock(world.cfg.lock), world.cfg)
    assert not sel.projects
    assert sel.skipped["a copy of it belongs to a denied class"] == 1


def test_a_class_can_be_included_but_only_the_owners_part_of_it(world: World) -> None:
    other = "colleague@example.org"
    theirs = LATE.replace("after_the_cutoff", "by_a_colleague")
    commit(
        world.client, {"y.py": theirs}, "Colleague adds a grouping", "2025-06-03T12:00:00Z", other
    )
    mine_ = CALC_V1.replace("def add", "def owner_add")
    sha = commit(world.client, {"z.py": mine_}, "Add the adder for them", "2025-06-04T12:00:00Z")
    world.rows[2]["git"] = {"owner_emails": [OWNER], "owner_share": 0.99}
    base = build.build(world.cfg, "v1")
    cfg = world.config(include_classes=["client"], deny_classes=["unknown"])
    path = build.build(cfg, "v2", since="v1")
    new = [e for e in all_examples(path) if e.project == "dev:bigclient"]
    assert [e.origin["commit"] for e in new if e.kind == "commit"] == [sha]
    assert "owner_add" in {e.origin.get("symbol") for e in new}
    assert "by_a_colleague" not in "".join(e.target() for e in new)
    assert not [e for e in all_examples(base) if e.project == "dev:bigclient"]
    diff = json.loads((path / "changes-since-v1.json").read_text())
    assert diff["projects_added"] == ["dev:bigclient"] and not diff["removed"]
    with pytest.raises(ValueError, match="both included and denied"):
        world.config(include_classes=["client"])


def test_passages_for_questions_are_the_owners(world: World) -> None:
    p = select(world.rows, load_lock(world.cfg.lock), world.cfg).projects[0]
    files = {"calc.py": CALC_V1}
    assert qa.passages(p, files) and not qa.passages(p, files, lambda *_: False)


def test_a_laptop_project_is_read_from_a_recorded_copy_only(world: World) -> None:
    world.rows[0]["host"] = "laptop"
    lock = load_lock(world.cfg.lock)
    # the path exists here too, but nothing says it is the same project
    assert not select(world.rows, lock, world.cfg).projects
    world.rows[0]["dup_group"] = 7
    twin = row("box:calc", world.app, canonical=False, dup_group=7, dup_of="dev:calc")
    world.rows.append(twin | {"dup_kind": "shares-root-commit"})
    assert not select(world.rows, lock, world.cfg).projects
    world.rows[-1]["dup_kind"] = "exact-tree"
    assert [p.root for p in select(world.rows, lock, world.cfg).projects] == [world.app]


# -- cleaning -----------------------------------------------------------------------
@pytest.mark.parametrize(
    "path",
    [
        "node_modules/a/index.js",
        "firmware/.pio-core/packages/sdk/main.c",
        "app/migrations/0001_initial.py",
        "Cargo.lock",
        "static/app.min.js",
        "lib/model.g.dart",
        "windows/runner/main.cpp",
        "notes.ipynb",
        "dump.sql.gz",
        "deploy/.env",
    ],
)
def test_files_that_nobody_wrote_or_nobody_may_read_are_skipped(path: str) -> None:
    assert clean.skip_file(path)


def test_ordinary_files_are_not_skipped() -> None:
    for path in ("src/app.py", "Makefile", ".github/workflows/ci.yml", "bin/deploy", "a/b.rs"):
        assert clean.skip_file(path) == ""
    assert clean.script_language("#!/usr/bin/env bash\necho") == "shell"
    assert clean.script_language("#!/usr/bin/python3 -u\n") == "python"
    assert clean.script_language("plain text") == ""


def test_secret_shapes_hit_and_code_that_reads_a_secret_does_not() -> None:
    fake = "a8Kd02" + "mZq71LxP"  # split so that no scanner takes this file for a leak
    assert clean.secret_hits(f'api_key = "{fake}"')
    assert clean.secret_hits(f"export SERVICE_TOKEN={fake}")
    assert clean.secret_hits("postgres://admin:" + "hunter22" + "@db/app")
    assert clean.secret_hits("sk-ant-" + "x" * 30)
    uuid = "3f2b8c1e-9a4d-" + "4e7f-8b21-" + "6c0d5e9a7f13"
    assert clean.secret_hits(f"final _keySecret = TextController(\n  text: '{uuid}',\n);")
    assert clean.secret_hits("password: Input(value: 'correct" + "horse')")
    assert clean.secret_hits("it stopped at the login, my pin is 48" + "15")
    assert clean.secret_hits("hasło to kot" + "ek77")
    for text in (
        "# pin the version to 1.2.3",
        "PIN = 17  # the LED",
        'token = os.environ.get("SERVICE_TOKEN")',
        "password: str = Field(min_length=8)",
        'api_key = "your-api-key-123"',
        "export TOKEN=$(cat token-file-1)",
        "postgres://user:${PASSWORD}@db/app",
        '<input type="password" name="password">',
        'token_kind = "refresh"',
    ):
        assert clean.secret_hits(text) == [], text


def test_personal_data_gets_a_stand_in_or_is_reported() -> None:
    text = clean.scrub("Write to jan.kowalski@firm.example.pl or +48 601 602 603.")
    assert "kowalski" not in text and "601" not in text
    assert clean.personal_hits(text) == []
    assert clean.personal_hits("PL61 1090 1014 0000 0712 1981 2874") == ["bank-account"]
    assert clean.personal_hits("id 44051401359") == ["national-id"]
    assert clean.scrub("git@example.com:a/b") == "git@example.com:a/b"


# -- commits ---------------------------------------------------------------------
def test_edits_replay_to_the_new_text() -> None:
    long = "".join(f"line {i}\n" for i in range(60)) + "same\nsame\n"
    for before, after, count in (
        (long, long.replace("line 5\n", "line five\nand more\n").replace("line 40\n", ""), 2),
        ("a\nx\nb\nx\nc\n", "a\nx\nb\ny\nc\n", 1),  # between repeated lines: more context
    ):
        steps = commits.edits(before, after)
        assert steps and len(steps) == count
        text = before
        for old, new in steps:
            assert text.count(old) == 1
            text = text.replace(old, new, 1)
        assert text == after


def test_long_files_are_shown_around_the_change_within_the_view_limits() -> None:
    before = "".join(f"value_{i} = {'x' * 90}\n" for i in range(1000))
    after = before.replace("value_500 =", "renamed =")
    shown = commits.windows(before, after)
    assert shown[0][0] <= 501 <= shown[-1][1] and shown[0][0] > 400
    assert all(len(commits.view(before, s, e)) <= agent.TOOL_OUTPUT_LIMIT for s, e in shown)


def test_a_commit_example_works_in_the_harness_tools_and_a_completion_hides_the_body(
    world: World, tmp_path: Path
) -> None:
    examples = all_examples(build.build(world.cfg, "v1"))
    ex = next(e for e in examples if e.kind == "commit")
    assert ex.origin["commit"] == world.edit and ex.origin["ai_coauthored"] is True
    assert "Co-Authored-By" not in ex.text()
    root = tmp_path / "work"
    root.mkdir()
    (root / "calc.py").write_text(CALC_V1)
    tools = RepoTools(root, RepoSpec("dev:calc", "calc", ""))
    answers = {m["tool_call_id"]: m["content"] for m in ex.messages if m["role"] == "tool"}
    offered = {t["function"]["name"] for t in ex.tools}
    for m in ex.messages:
        for c in m.get("tool_calls") or ():
            name, args = c["function"]["name"], c["function"]["arguments"]
            assert name in offered
            result = tools.call(name, args)
            if name != "finish":
                assert result == answers[c["id"]]
    assert (root / "calc.py").read_text() == CALC_V2 and tools.finished
    # looking is context, changing is the target
    weights = [m["weight"] for m in ex.messages if m["role"] == "assistant"]
    assert weights == [0, 1, 1]

    scale = next(e for e in examples if e.origin.get("symbol") == "scale")
    ask = scale.messages[0]["content"]
    assert scale.kind == "completion"
    assert "<MASKED: implement this body>" in ask and "out.append(" not in ask
    assert "helpers.py: def clamp_value(value):" in ask
    assert "out.append(clamp_value(v * factor))" in scale.target()


def test_run_tests_is_described_for_the_commits_language(world: World) -> None:
    for name, text in (("a.rs", "fn main() {}\n"), ("a.py", "x = 1\n")):
        world.add_early({name: text}, f"Add the file {name} here", "2025-06-05T12:00:00+00:00")
    notes = {
        e.language: t["function"]["description"]
        for e in all_examples(build.build(world.cfg, "v1"))
        for t in e.tools
        if t["function"]["name"] == "run_tests"
    }
    assert notes["rust"] == languages.BY_NAME["rust"].run_tests_note
    assert notes["python"] == languages.PYTHON.run_tests_note


def test_ai_coauthored_commits_can_be_excluded(world: World) -> None:
    path = build.build(world.config(ai_coauthored="exclude"), "strict")
    assert not [e for e in all_examples(path) if e.kind == "commit"]


def test_messages_lose_their_trailers() -> None:
    message = "Fix it\n\nCo-Authored-By: Claude <a@b.example>\nSigned-off-by: O <o@example.org>"
    assert clean_message(message) == "Fix it"
    assert ai_coauthored(message, ("claude",)) and not ai_coauthored("claude did it", ("claude",))


# -- completions ---------------------------------------------------------------------
RUST = """use std::fmt;

/// Adds.
pub fn add(a: i64, b: i64) -> i64 {
    let total = a + b;
    if total < 0 {
        return 0;
    }
    total
}

impl Thing {
    fn run(&self) {
        self.a();
        self.b();
        self.c();
    }
}
"""


def test_brace_languages_are_cut_at_their_braces() -> None:
    found = {f.name: f for f in complete.functions("src/lib.rs", RUST)}
    assert set(found) == {"add", "Thing.run"}
    masked = complete.mask(RUST, found["add"])
    assert "    // <MASKED: implement this body>\n}" in masked
    assert "let total" not in masked and "self.a();" in masked
    assert found["add"].source.startswith("pub fn add") and found["add"].source.endswith("}")


# -- the held-out gate -----------------------------------------------------------------
def test_no_held_out_commit_or_content_is_in_a_dataset(world: World) -> None:
    path = build.build(world.cfg, "v1")
    examples = all_examples(path)
    assert examples
    text = "\n".join(json.dumps(from_json(e.to_json(1.0)).messages) for e in examples)
    shas = [world.late, git(world.held, "rev-parse", "HEAD")]
    assert not any(sha[:7] in text for sha in shas)
    assert "ripple_merge" not in text and "after_the_cutoff" not in text
    gates = json.loads((path / "version.json").read_text())["gates"]
    assert gates["passed"] and gates["held_out"]["commits_indexed"] == 2


def history_out_of_order(world: World, shape: str) -> list[str]:
    """Commits on top of ``world``'s history, whose last one is after the cut-off.
    Returns the commits that may be trained on, oldest first."""
    may = [world.edit]
    if shape == "merged":  # the late commit is only the second parent of the merge
        git(world.app, "reset", "-q", "--hard", world.edit)
        side = {"side.py": HELPERS.replace("clamp_value", "side_value")}
        may.append(commit(world.app, side, "Add the side helper module", "2025-06-04T12:00:00Z"))
        merge = ("merge", "-q", "--no-ff", "-m", "merge", world.late)
        git(world.app, *merge, date="2025-06-09T12:00:00Z")
    top = {"calc.py": CALC_V2.replace("def scale", "def scale_on_top")}
    day = 21 if shape == "in order" else 10
    commit(world.app, top, "Rename the scale function", f"2025-06-{day}T12:00:00Z")
    return may


HISTORIES = pytest.mark.parametrize("shape", ["in order", "on top", "merged"])


@HISTORIES
def test_functions_come_from_a_state_with_nothing_late_in_its_history(
    world: World, shape: str
) -> None:
    may = history_out_of_order(world, shape)
    found = [e for e in all_examples(build.build(world.cfg, "v1")) if e.kind == "completion"]
    assert {e.origin["rev"] for e in found} == {may[-1]}
    symbols = {e.origin["symbol"] for e in found}
    assert "add" in symbols and not symbols & {"after_the_cutoff", "scale_on_top"}


@HISTORIES
def test_a_commit_with_a_late_ancestor_is_no_example(world: World, shape: str) -> None:
    may = history_out_of_order(world, shape)
    project = select(world.rows, load_lock(world.cfg.lock), world.cfg).projects[0]
    mined = build.mine_project(project, load_lock(world.cfg.lock), world.cfg, lambda _: None)
    assert [c.sha for c in mined.commits][1:] == may  # the first one is the root
    assert {e.origin["commit"] for e in mined.examples if e.kind == "commit"} <= set(may)


@HISTORIES
def test_the_gate_knows_late_content_under_an_early_looking_commit(
    world: World, shape: str
) -> None:
    may = history_out_of_order(world, shape)
    held = build.checks_for(world.cfg).held_out
    top = git(world.app, "rev-parse", "HEAD")
    assert held.hits([LATE]) == ["content"]
    assert held.commits >= {world.late, top}
    assert not held.hits([CALC_V2, *may])


def test_a_copied_held_out_file_and_the_name_of_a_client_project_are_caught(world: World) -> None:
    copied = SECRET_SAUCE.replace("    ", "  ")  # another indentation, the same lines
    named = HELPERS + "\n# copied for BigClient_api\n"
    for name, content, message, day in (
        ("borrowed.py", copied, "Borrow the merge from the other project", 10),
        ("helpers.py", named, "Prepare the helper for the other job", 11),
    ):
        world.add_early({name: content}, message, f"2025-06-{day}T12:00:00+00:00")
    path = build.build(world.cfg, "v1")
    text = "".join(e.text() for e in all_examples(path))
    assert text and "ripple_merge" not in text and "bigclient" not in text.lower()
    dropped = json.loads((path / "version.json").read_text())["candidates"]["dropped"]["commit"]
    assert dropped["held-out material (content)"] == 1
    assert dropped["names a project that is not trained on"] == 1


@pytest.mark.parametrize("leak", ["content", "commit", "secret"])
def test_the_gate_fails_on_a_planted_leak(world: World, leak: str) -> None:
    path = build.build(world.cfg, "v1")
    plant = {
        "content": SECRET_SAUCE,
        "commit": f"see {world.late[:10]}",
        "secret": 'token = "' + "a8Kd02" + 'mZq71LxP"',
    }[leak]
    bad = all_examples(path)[0]
    bad.messages[0]["content"] += "\n" + plant
    with (path / "train.jsonl").open("a") as f:
        f.write(json.dumps(bad.to_json(3.5)) + "\n")
    result = build.verify(path, build.checks_for(world.cfg), ())
    assert not result["passed"]
    assert result["secrets"]["passed"] is (leak != "secret")
    assert result["held_out"]["passed"] is (leak == "secret")


def test_a_failed_gate_leaves_no_version(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[int] = []

    def scan(command: Any, examples: Any) -> set[str]:
        calls.append(1)
        return set() if len(calls) == 1 else {next(iter(examples)).id}

    monkeypatch.setattr(build, "scan", scan)
    with pytest.raises(build.GateError, match="external scanner"):
        build.build(world.cfg, "v1")
    assert list(world.cfg.datasets.iterdir()) == []


def test_an_unreadable_held_out_repository_stops_the_build(world: World) -> None:
    world.held.rename(world.tmp / "elsewhere")
    with pytest.raises(FileNotFoundError, match="heldout_sources"):
        build.build(world.cfg, "v1")
    cfg = world.config(heldout_sources={"dev:sauce": str(world.tmp / "elsewhere")})
    assert build.build(cfg, "v1").is_dir()


def test_windows_ignore_the_viewers_line_numbers() -> None:
    numbered = commits.view(SECRET_SAUCE, 1, 99)
    assert heldout.windows(SECRET_SAUCE) <= heldout.windows(numbered)


# -- questions -----------------------------------------------------------------------
class FakeGate:
    """Stands in for the gate: answers by a function of the prompt."""

    def __init__(self, reply: Any) -> None:
        self.reply = reply
        self.prompts: list[str] = []

    def chat(self, body: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
        prompt = body["messages"][0]["content"]
        self.prompts.append(prompt)
        choice = {"message": {"content": self.reply(prompt)}, "finish_reason": "stop"}
        return {"choices": [choice]}, {}


GOOD = {
    "question": "What does the calculator do with a negative total?",
    "query": "negative total add",
    "answer": "`add` in `calc.py` computes `a + b` and raises `ValueError` when the `total` is "
    "below zero.",
}


def writer(world: World, gate: FakeGate) -> Any:
    allowed = frozenset({"local"})
    return lambda model: LocalModel(gate, model, world.tmp / "answers", allowed=allowed)  # type: ignore[arg-type]


def test_questions_are_checked_and_answers_cached(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(qa, "MIN_PASSAGE_CHARS", 50)

    def reply(prompt: str) -> str:
        if prompt.startswith("Passage from"):
            return "yes"
        return json.dumps(GOOD) if "file `calc.py`" in prompt else '{"skip": true}'

    cfg = world.config(qa={"model": "local", "max_examples": 5})
    gate = FakeGate(reply)
    ex = next(
        e
        for e in all_examples(build.build(cfg, "v1", ask=writer(world, gate)))
        if e.kind == "question"
    )
    assert [m["role"] for m in ex.messages] == ["system", "user", "assistant", "tool", "assistant"]
    assert "[dev] calc/calc.py" in ex.messages[3]["content"]
    assert ex.target() == GOOD["answer"] and ex.origin["generated_by"] == "local"
    asked = len(gate.prompts)
    build.build(cfg, "v2", ask=writer(world, gate))
    assert len(gate.prompts) == asked  # every answer came from the cache


@pytest.mark.parametrize(
    ("change", "why"),
    [
        ({"question": "What does this function do with a total?"}, "cannot see"),
        ({"answer": GOOD["answer"].replace("calc.py", "other.py")}, "does not name the file"),
        ({"answer": GOOD["answer"] + " See `lib/ghost.py`, or lib/ghost.py."}, "not exist"),
        ({"answer": GOOD["answer"] + " It calls `frobnicate`."}, "symbol"),
        ({"answer": GOOD["answer"] + " The limit is 4096."}, "number"),
    ],
)
def test_wrong_answers_are_dropped(change: dict[str, str], why: str) -> None:
    p = qa.Passage("calc.py", "python", "1-20", CALC_V2)
    d = GOOD | change
    assert qa.problems(GOOD["question"], GOOD["answer"], p, {"calc.py": CALC_V2}) == ""
    assert why in qa.problems(d["question"], d["answer"], p, {"calc.py": CALC_V2})


def test_the_model_must_be_local_and_yields_to_games(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="not one of the local models"):
        LocalModel(None, "cloud-model", tmp_path, allowed=frozenset({"local"}))
    gate = FakeGate(lambda _: "x")
    m = LocalModel(gate, "local", tmp_path, allowed=frozenset({"local"}), busy=lambda: "a game")  # type: ignore[arg-type]
    with pytest.raises(NotNow):
        m.ask("anything")
    assert gate.prompts == []


def test_an_outage_stops_the_build_but_a_refused_prompt_does_not(tmp_path: Path) -> None:
    def gate(*errors: str) -> Any:
        left = list(errors)

        def reply(_: str) -> str:
            if left:
                raise ModelError(left.pop(0))
            return "x"

        return LocalModel(
            FakeGate(reply),  # type: ignore[arg-type]
            "local",
            tmp_path,
            allowed=frozenset({"local"}),
            retry_s=(0, 0),
        )

    assert gate("gateway unreachable: refused", "HTTP 503: busy").ask("a restart") == "x"
    assert gate("HTTP 400: prompt too long").ask("one bad prompt") == ""
    with pytest.raises(NotNow):
        gate(*["gateway unreachable: refused"] * 3).ask("down")
    with pytest.raises(NotNow):
        gate(*["HTTP 401: token"] * 3).ask("no access")


def test_every_request_forbids_the_cloud(world: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """Over HTTP, as the command sends them: writer, checker, judge and retries."""
    seen: list[tuple[str, list[str] | None]] = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = body["messages"][0]["content"]
            kind = (
                "judge"
                if prompt.startswith("A developer wrote")
                else "check"
                if prompt.startswith("Passage from")
                else "write"
            )
            first = kind not in {k for k, _ in seen}
            seen.append((kind, self.headers.get_all("X-LLM-Gate-Cloud")))
            reply = json.dumps(GOOD) if kind == "write" else "yes"
            choice = {"message": {"content": reply}, "finish_reason": "stop"}
            data = json.dumps({"choices": [choice]}).encode()
            self.send_response(503 if first else 200)  # each kind is retried once
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_: Any) -> None:
            pass

    monkeypatch.setattr(qa, "MIN_PASSAGE_CHARS", 50)
    monkeypatch.setattr(localmodel.time, "sleep", lambda _: None)
    monkeypatch.setenv("LLM_GATE_TOKEN", "test")
    monkeypatch.setenv("LLM_GATE_EVAL_MODELS", "local")
    logs = world.tmp / "logs"
    session(
        logs / "a.jsonl",
        ("user", "2025-06-03T11:00:00Z", "please make add refuse negative totals from now on"),
        ("assistant", "2025-06-03T11:59:30Z", COMMIT_CALL),
        cwd=world.app,
    )
    site = world.tmp / "site.yaml"
    raw = {
        "manifest": str(world.cfg.manifest),
        "lock": str(world.cfg.lock),
        "cache": str(world.tmp / "cache"),
        "sessions": [str(logs)],
        "session_judge": "local",
        "qa": {"model": "local", "max_examples": 5},
    }
    site.write_text(json.dumps(raw))
    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{server.server_port}"
        argv = ["build", "--config", str(site), "--name", "v1", "--gateway", url]
        assert cli.main(argv) == 0
    finally:
        server.shutdown()
        server.server_close()
    kinds = [k for k, _ in seen]
    assert all(kinds.count(k) >= 2 for k in ("write", "check", "judge"))
    assert all(sent == ["never"] for _, sent in seen)


def test_a_client_that_allows_the_cloud_is_refused(tmp_path: Path) -> None:
    gate = CloudGateway("http://127.0.0.1:1", token="test", max_usd=1.0)
    with pytest.raises(ValueError, match="must not allow a cloud model"):
        LocalModel(gate, "local", tmp_path, allowed=frozenset({"local"})).ask("anything")


# -- session logs ----------------------------------------------------------------------
def session(path: Path, *events: tuple[str, str, Any], cwd: Path | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        for role, when, content in events:
            d = {"type": role, "timestamp": when, "message": {"role": role, "content": content}}
            if cwd is not None:
                d["cwd"] = str(cwd)
            f.write(json.dumps(d) + "\n")


COMMIT_CALL = [{"type": "tool_use", "name": "Bash", "input": {"command": "git commit -am x"}}]


def test_a_request_is_paired_with_the_commit_it_led_to(world: World) -> None:
    logs = world.tmp / "logs"
    request = "please make add refuse negative totals, hiding them cost me an hour"
    session(
        logs / "a.jsonl",
        ("user", "2025-06-03T11:00:00Z", request),
        ("assistant", "2025-06-03T11:01:00Z", [{"type": "text", "text": "SECRET PLAN OF MINE"}]),
        ("assistant", "2025-06-03T11:59:30Z", COMMIT_CALL),
        ("user", "2025-06-20T11:00:00Z", "group the rows by late key as we discussed today"),
        ("assistant", "2025-06-20T11:59:30Z", COMMIT_CALL),
        cwd=world.app,
    )
    path = build.build(world.config(sessions=[str(logs)]), "v1")
    examples = all_examples(path)
    (ex,) = [e for e in examples if e.kind == "transcript"]
    assert request in ex.messages[1]["content"]
    assert "raise ValueError(total)" in ex.target()
    assert "SECRET PLAN" not in ex.target()
    # the same change is not learned a second time from the bare commit
    assert not [e for e in examples if e.kind == "commit"]
    assert "late key" not in "".join(e.text() for e in examples)


@pytest.mark.parametrize(
    "request_text",
    ["now do for add what we did in bigclient yesterday", "do it like in the sauce project please"],
)
def test_requests_that_name_other_projects_are_dropped(world: World, request_text: str) -> None:
    logs = world.tmp / "logs"
    session(
        logs / "a.jsonl",
        ("user", "2025-06-03T11:00:00Z", request_text),
        ("assistant", "2025-06-03T11:59:30Z", COMMIT_CALL),
        cwd=world.app,
    )
    path = build.build(world.config(sessions=[str(logs)]), "v1")
    assert not [e for e in all_examples(path) if e.kind == "transcript"]


def test_a_short_reply_keeps_what_it_answers_as_context(tmp_path: Path) -> None:
    session(
        tmp_path / "a.jsonl",
        ("assistant", "2025-06-03T10:00:00Z", [{"type": "text", "text": "One or two?"}]),
        ("user", "2025-06-03T11:00:00Z", "two"),
        ("user", "2025-06-03T11:00:01Z", "<task-notification>x</task-notification>"),
    )
    turns = transcripts.read_session(tmp_path / "a.jsonl").turns
    assert [t.text for t in turns] == ["two"]
    messages = transcripts._request(turns)
    assert [m["role"] for m in messages] == ["user", "assistant", "user"]
    assert messages[1]["weight"] == 0 and messages[1]["content"] == "One or two?"


# -- duplicates, split, versions --------------------------------------------------------
def test_near_duplicates_keep_the_first() -> None:
    a = " ".join(f"word{i} = compute({i})" for i in range(80))
    b = a.replace("word7 ", "other ")
    c = " ".join(f"thing{i} -> {i * 7}" for i in range(80))
    assert dedup.near_duplicates([a, b, c], 0.8) == {1: 0}
    assert dedup.near_duplicates([], 0.8) == {}


def test_the_newest_part_of_a_long_history_is_validation(world: World) -> None:
    for i in range(20):
        body = "\n".join(f"    step_{i}_{k} = {k} * {i}" for k in range(5))
        world.add_early(
            {f"mod{i}.py": f"def job_{i}(x):\n{body}\n    return x\n"},
            f"Add the job number {i} to the set",
            f"2025-06-04T{i:02d}:00:00+00:00",
        )
    path = build.build(world.cfg, "v1")
    train = build.read_split(path / "train.jsonl")
    val = build.read_split(path / "validation.jsonl")
    assert val and max(e.time for e in train) < min(e.time for e in val)
    assert {e.kind for e in val} == {"commit", "completion"}


def test_the_same_inputs_give_the_same_files_and_changes_are_listed(world: World) -> None:
    a = build.build(world.cfg, "v1")
    b = build.build(world.config(cache=str(world.tmp / "other-cache")), "v2", since="v1")
    assert (a / "train.jsonl").read_bytes() == (b / "train.jsonl").read_bytes()
    diff = json.loads((b / "changes-since-v1.json").read_text())
    assert not diff["added"] and not diff["removed"] and not diff["projects_changed"]
    world.add_early(
        {"helpers.py": HELPERS.replace("100", "255")},
        "Clamp to the full byte range instead",
        "2025-06-12T12:00:00+00:00",
    )
    c = build.build(world.cfg, "v3", since="v1")
    diff = json.loads((c / "changes-since-v1.json").read_text())
    assert diff["projects_changed"] == ["dev:calc"]
    assert diff["added_by_kind"]["commit"] == 1 and diff["examples_kept"] >= 1
    with pytest.raises(FileExistsError):
        build.build(world.cfg, "v1")


def test_cli_builds_verifies_and_samples(
    world: World, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    site = world.tmp / "site.yaml"
    raw = {"manifest": str(world.cfg.manifest), "lock": str(world.cfg.lock)}
    site.write_text(json.dumps(raw | {"cache": str(world.tmp / "cache")}))
    config = ["--config", str(site)]
    assert cli.main(["plan", *config]) == 0
    assert cli.main(["build", *config, "--name", "v1"]) == 0
    assert cli.main(["build", *config, "--name", "v1"]) == 1  # never overwritten
    assert cli.main(["verify", *config, "--name", "v1"]) == 0
    out = world.tmp / "read.txt"
    assert cli.main(["sample", *config, "--name", "v1", "--out", str(out)]) == 0
    assert "(target)" in out.read_text()
    card = (world.cfg.datasets / "v1" / "DATA-CARD.md").read_text()
    assert "Held-out material: **passed**" in card and "dev:calc" in card
    assert OWNER not in card + (world.cfg.datasets / "v1" / "version.json").read_text()
    capsys.readouterr()

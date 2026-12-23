# SPDX-License-Identifier: AGPL-3.0-or-later
"""The dataset builder's privacy rules: whose session it is, what a project
declares about itself, what the local model is shown, names that are hard to
search for, and who can read the files."""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from test_dataset import (
    CALC_V2,
    COMMIT_CALL,
    GOOD,
    HELPERS,
    FakeGate,
    World,
    all_examples,
    commit,
    git,
    row,
    session,
    writer,
)

from llm_gate.agent import cascade, privacy_registry
from llm_gate.dataset import build, clean, cli, private, qa
from llm_gate.dataset.localmodel import LocalModel
from llm_gate.dataset.settings import UsageError
from llm_gate.dataset.sources import load_rows, select
from llm_gate.eval.lock import load_lock
from llm_gate.gateway.passthrough import CodeModel, Passthrough

ASK = "please make add refuse negative totals from now on"


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[World]:
    monkeypatch.setenv("LLM_GATE_DATASET_DIR", str(tmp_path / "datasets"))
    monkeypatch.setenv("LLM_GATE_HOST", "gpu-box")
    monkeypatch.setenv("LLM_GATE_STATE_DIR", str(tmp_path / "state"))
    old = os.umask(0o022)
    yield World(tmp_path)
    os.umask(old)


def dropped(path: Path) -> dict[str, dict[str, int]]:
    out: dict[str, dict[str, int]] = json.loads((path / "version.json").read_text())["candidates"]
    return out["dropped"]  # type: ignore[return-value]


def transcripts_of(path: Path) -> list[Any]:
    return [e for e in all_examples(path) if e.kind == "transcript"]


# -- 1: a session belongs to the project it ran in -------------------------------------
def log(world: World, cwd: Path | None, ask: str = ASK) -> Any:
    session(
        world.tmp / "logs" / "a.jsonl",
        ("user", "2025-06-03T11:00:00Z", ask),
        ("assistant", "2025-06-03T11:59:30Z", COMMIT_CALL),
        cwd=cwd,
    )
    return world.config(sessions=[str(world.tmp / "logs")])


def test_a_request_typed_elsewhere_is_not_used(world: World) -> None:
    said: list[str] = []
    path = build.build(log(world, world.client), "v1", say=said.append)
    assert not transcripts_of(path)
    why = "working directory in no project with usable commits"
    assert dropped(path)["session"] == {why: 2}
    assert f"session records dropped: 2 — {why}" in said
    assert f"* 2 — {why}" in (path / "DATA-CARD.md").read_text()


def test_a_session_without_a_working_directory_is_not_used(world: World) -> None:
    path = build.build(log(world, None), "v1")
    assert not transcripts_of(path)
    assert dropped(path)["session"] == {"no working directory recorded": 2}


def test_links_are_followed_and_a_similar_name_is_not_inside(world: World) -> None:
    (world.app / "sub").mkdir()
    link = world.tmp / "link"
    link.symlink_to(world.app / "sub")
    assert len(transcripts_of(build.build(log(world, link), "v1"))) == 1
    out = world.app / "out"
    out.symlink_to(world.client)  # looks inside, is not
    for i, cwd in enumerate((out, world.tmp / "calc-client", Path("calc"))):
        assert not transcripts_of(build.build(log(world, cwd), f"w{i}"))


def test_a_repository_inside_a_project_is_another_one(world: World) -> None:
    inner = world.app / "inner"
    commit(inner, {"x.py": HELPERS}, "something else", "2025-06-02T12:00:00Z")
    assert not transcripts_of(build.build(log(world, inner), "v1"))
    tree = world.app / "trees" / "one"
    git(world.app, "worktree", "add", "-q", "--detach", str(tree))
    assert len(transcripts_of(build.build(log(world, tree), "v2"))) == 1


def test_a_session_that_moves_keeps_the_projects_apart(world: World) -> None:
    at = "2025-06-03T{}Z"
    events = [
        (world.client, "assistant", at.format("10:59:00"), [{"type": "text", "text": "PLAN X"}]),
        (world.client, "user", at.format("11:00:00"), "a wish about the other work, in detail"),
        (world.app, "user", at.format("11:01:00"), ASK),
        (world.app, "assistant", at.format("11:59:30"), COMMIT_CALL),
    ]
    p = world.tmp / "logs" / "a.jsonl"
    p.parent.mkdir()
    lines = [
        {"type": r, "timestamp": t, "cwd": str(d), "message": {"role": r, "content": c}}
        for d, r, t, c in events
    ]
    p.write_text("".join(json.dumps(x) + "\n" for x in lines))
    (ex,) = transcripts_of(build.build(world.config(sessions=[str(p.parent)]), "v1"))
    assert ASK in ex.text() and "other work" not in ex.text() and "PLAN X" not in ex.text()


def test_the_time_window_still_applies(world: World) -> None:
    session(
        world.tmp / "logs" / "a.jsonl",
        ("user", "2025-06-03T10:00:00Z", ASK),
        ("assistant", "2025-06-03T11:00:00Z", COMMIT_CALL),
        cwd=world.app,
    )
    path = build.build(world.config(sessions=[str(world.tmp / "logs")]), "v1")
    assert not transcripts_of(path)
    assert sum(dropped(path)["session"].values()) == 2


# -- 2: the project's own class --------------------------------------------------------
def declare(project: Path, cls: str) -> None:
    (project / ".llm-gate").mkdir(parents=True, exist_ok=True)
    (project / ".llm-gate" / "project.yaml").write_text(f"privacy: {cls}\n")


def chosen(world: World, **more: Any) -> tuple[list[str], dict[str, int]]:
    cfg = world.config(**more)
    sel = select(load_rows(cfg), load_lock(cfg.lock), cfg)
    return [p.id for p in sel.projects], dict(sel.skipped)


@pytest.mark.parametrize("cls", ["private", "client"])
@pytest.mark.parametrize("how", ["file", "registry"])
def test_a_project_that_declares_itself_local_is_left_out(world: World, cls: str, how: str) -> None:
    assert chosen(world)[0] == ["dev:calc"]
    if how == "file":
        declare(world.app, cls)
    else:
        privacy_registry.record(world.app, cls, confirmed=False)
    ids, why = chosen(world)
    assert ids == [] and why[f"declared {cls} outside the manifest"] == 1
    deny = ["unknown"]
    for other in {"private", "client"} - {cls}:
        assert "dev:calc" not in chosen(world, include_classes=[other], deny_classes=deny)[0]
    assert "dev:calc" in chosen(world, include_classes=[cls], deny_classes=deny)[0]


def test_a_declaration_never_lets_a_project_in(world: World) -> None:
    world.rows[0]["train"] = "no"
    declare(world.app, "private")
    declare(world.client, "shareable")
    assert chosen(world, include_classes=["private"])[0] == []
    privacy_registry.record(world.client, "shareable", confirmed=True)
    assert chosen(world)[0] == []


def test_the_more_local_of_private_and_client_counts(world: World) -> None:
    world.rows[0]["rag"] = "private"
    declare(world.app, "private")
    assert chosen(world)[0] == ["dev:calc"]  # they agree; the manifest's `train: yes` holds
    declare(world.app, "client")
    assert chosen(world)[0] == []


def test_a_client_declaration_counts_for_copies_and_names(world: World) -> None:
    twin = world.tmp / "othername"
    commit(twin, {"x.py": HELPERS}, "a copy", "2025-06-02T12:00:00Z")
    world.rows.append(row("dev:othername", twin, train="no", dup_group=7))
    world.rows[0]["dup_group"] = 7
    assert chosen(world)[0] == ["dev:calc"]
    declare(twin, "client")
    ids, why = chosen(world)
    assert ids == [] and why["a copy of it belongs to a denied class"] == 1
    cfg = world.config()
    assert "othername" in build.deny_terms(load_rows(cfg), cfg)


def test_allowing_the_cloud_does_not_change_what_a_project_is(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    raw = {"cascade": {"privacy": {"allow_cloud": ["client", "private"], "local_only": []}}}
    monkeypatch.setattr("llm_gate.agent.settings.agent_config", lambda: raw)
    declare(world.app, "client")
    assert chosen(world)[0] == []


def test_the_builder_and_the_cascade_give_one_answer(world: World) -> None:
    declare(world.app, "private")
    cc = cascade.CascadeConfig(privacy_manifest=str(world.cfg.manifest))
    assert cascade.classify_project(world.app, cc)[0] == "private"
    assert {r["id"]: r["class"] for r in load_rows(world.cfg)}["dev:calc"] == "private"


def test_a_local_folder_inside_a_project_is_not_read(world: World) -> None:
    inner = HELPERS.replace("clamp_value", "inner_clamp")
    commit(world.app, {"inner/x.py": inner}, "Add the inner part here", "2025-06-04T12:00:00Z")
    assert "inner_clamp" in "".join(e.text() for e in all_examples(build.build(world.cfg, "v1")))
    declare(world.app / "inner", "client")
    assert "inner_clamp" not in "".join(
        e.text() for e in all_examples(build.build(world.cfg, "v2"))
    )


# -- 3: no retrieval -------------------------------------------------------------------
class BodyGate(FakeGate):
    def __init__(self, reply: Any, headers: dict[str, str] | None = None, **extra: Any) -> None:
        super().__init__(reply)
        self.bodies: list[dict[str, Any]] = []
        self.headers, self.extra = headers or {}, extra

    def chat(self, body: Any) -> tuple[dict[str, Any], dict[str, str]]:
        self.bodies.append(dict(body))
        resp, _ = super().chat(body)
        return resp | self.extra, self.headers


def test_every_request_switches_retrieval_off(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(qa, "MIN_PASSAGE_CHARS", 50)
    gate = BodyGate(lambda p: json.dumps(GOOD) if p.startswith("Below") else "yes")
    log(world, world.app)
    cfg = world.config(
        sessions=[str(world.tmp / "logs")], session_judge="local", qa={"model": "local"}
    )
    build.build(cfg, "v1", ask=writer(world, gate))
    starts = {b["messages"][0]["content"].split()[0] for b in gate.bodies}
    assert starts == {"Below", "Passage", "A"}  # writer, second look, judge
    pt = Passthrough({})
    eager = CodeModel("local", (), rag="first")
    for body in gate.bodies:
        assert body["x_rag"] is False
        assert not pt.wants_rag(eager, True, body)  # a `+rag` name, on by default


def test_an_answer_with_passages_is_refused(tmp_path: Path) -> None:
    allowed = frozenset({"local", "gate-rag"})
    for n, gate in enumerate(
        (BodyGate(str, {"x-llm-gate-passages": "2"}), BodyGate(str, x_engine="some-engine"))
    ):
        m = LocalModel(gate, "local", tmp_path / str(n), allowed=allowed)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="passages"):
            m.ask("anything")
        assert not (tmp_path / str(n)).exists()
    with pytest.raises(ValueError, match="conversation model"):
        LocalModel(None, "gate-rag", tmp_path, allowed=allowed)


def test_answers_cached_before_retrieval_was_off_are_not_reused(tmp_path: Path) -> None:
    import hashlib

    key = hashlib.sha256(b"local\x00900\x00a prompt").hexdigest()
    old = tmp_path / key[:2] / f"{key}.json"
    old.parent.mkdir()
    old.write_text('{"answer": "old"}')
    m = LocalModel(FakeGate(lambda _: "new"), "local", tmp_path, allowed=frozenset({"local"}))  # type: ignore[arg-type]
    assert m.ask("a prompt") == "new"


# -- 4: checks before the model --------------------------------------------------------
@pytest.mark.parametrize(
    ("line", "why"),
    [
        ('    api_key = "a8Kd02' + 'mZq71LxP"', "secret-shaped"),
        ("    # as in bigclient", "names a project"),
        ("    # account PL61 1090 1014 0000 0712 1981 2874", "personal data"),
    ],
)
def test_the_model_never_sees_a_passage_that_fails(
    world: World, monkeypatch: pytest.MonkeyPatch, line: str, why: str
) -> None:
    monkeypatch.setattr(qa, "MIN_PASSAGE_CHARS", 50)
    bad = CALC_V2.replace("    total = a + b\n", f"{line}\n    total = a + b\n")
    commit(world.app, {"calc.py": bad}, "Change the adder once more", "2025-06-05T12:00:00Z")
    gate = FakeGate(lambda _: '{"skip": true}')
    path = build.build(world.config(qa={"model": "local"}), "v1", ask=writer(world, gate))
    assert gate.prompts and not any(line.strip() in p for p in gate.prompts)
    found = [
        n for r, n in dropped(path)["question"].items() if r.startswith("not sent") and why in r
    ]
    assert found == [1]


def test_the_external_scanner_runs_before_the_model(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(qa, "MIN_PASSAGE_CHARS", 50)
    monkeypatch.setattr(
        build, "scan_texts", lambda _c, texts: {k for k, t in texts.items() if "def add" in t}
    )
    gate = FakeGate(lambda _: '{"skip": true}')
    path = build.build(world.config(qa={"model": "local"}), "v1", ask=writer(world, gate))
    assert gate.prompts and not any("def add" in p for p in gate.prompts)
    assert dropped(path)["question"]["not sent to the model: secret (external scanner)"] == 1


def test_the_judge_never_sees_material_that_fails(world: World) -> None:
    gate = FakeGate(lambda _: "yes")
    account = "PL61 1090 1014 0000 0712 1981 2874"
    log(world, world.app, f"{ASK}, the account is {account}")
    cfg = world.config(sessions=[str(world.tmp / "logs")], session_judge="local")
    path = build.build(cfg, "v1", ask=writer(world, gate))
    assert gate.prompts == [] and not transcripts_of(path)
    assert dropped(path)["transcript"] == {"not sent to the model: personal data (bank-account)": 1}


# -- 5: names that are hard to search for ----------------------------------------------
@pytest.mark.parametrize("name", ["acme", "backend", "calc", "ledgers"])
def test_a_name_that_cannot_be_searched_for_stops_the_build(world: World, name: str) -> None:
    world.rows[2]["path"], world.rows[2]["rel"] = f"/work/zeta/{name}", f"zeta/{name}"
    generic = ["ledgers"]
    with pytest.raises(UsageError, match=re.escape(f"{name} (dev:bigclient)")):
        build.build(world.config(generic_names=generic), "v1")
    assert not world.cfg.datasets.exists()
    for term in (f"word:{name}", f"path:zeta/{name}", f"path:{name}", name):
        cfg = world.config(generic_names=generic, deny_terms=[term])
        assert term in build.deny_terms(load_rows(cfg), cfg)
    for term in ("word:other", f"path:other/{name}"):
        cfg = world.config(generic_names=generic, deny_terms=[term])
        with pytest.raises(UsageError):
            build.deny_terms(load_rows(cfg), cfg)


def test_the_command_says_which_names(world: World, capsys: pytest.CaptureFixture[str]) -> None:
    world.rows[2]["rel"] = "zeta/web"
    cfg = world.config()
    site = world.tmp / "site.yaml"
    raw = {"manifest": str(cfg.manifest), "lock": str(cfg.lock), "cache": str(cfg.cache)}
    site.write_text(json.dumps(raw))
    for argv in (["plan"], ["build", "--name", "v1"], ["verify", "--name", "v1"]):
        assert cli.main([argv[0], "--config", str(site), *argv[1:]]) == 2
        assert "web (dev:bigclient)" in capsys.readouterr().err
    site.write_text(json.dumps(raw | {"deny_terms": ["word:"]}))
    assert cli.main(["plan", "--config", str(site)]) == 2


@pytest.mark.parametrize(
    ("term", "hits", "misses"),
    [
        ("word:acme", ["for Acme.", "acme_api", "x/acme/y"], ["acmeology", "placme"]),
        (
            "path:web",
            ["src/web/a.py", "cd web/", r"c:\web", "host/web.git", "in x/web."],
            ["a web page", "x/website", "my-web/x", "x/web-app", "x/web.py"],
        ),
        (
            "path:zeta/web",
            ["~/zeta/web/a", "see zeta/web.", r"Zeta\web"],
            ["src/web/a", "zeta web", "beta-zeta/web", "zeta/website"],
        ),
        ("acme", ["acmeapi", "Acme"], ["placme"]),
    ],
)
def test_forms_of_a_deny_term(term: str, hits: list[str], misses: list[str]) -> None:
    p = clean.deny_regex((term,))
    assert p is not None
    assert [t for t in hits if not p.search(t)] == []
    assert [t for t in misses if p.search(t)] == []


# -- 6: who can read the files ---------------------------------------------------------
def wide(*roots: Path) -> list[Path]:
    found = [q for r in roots for q in (r, *r.rglob("*"))]
    assert found
    return [q for q in found if q.stat().st_mode & 0o077]


def test_everything_written_is_for_the_owner_only(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(qa, "MIN_PASSAGE_CHARS", 50)
    gate = FakeGate(lambda p: json.dumps(GOOD) if p.startswith("Below") else "yes")
    cfg = world.config(qa={"model": "local"})

    def ask(model: str) -> LocalModel:
        return LocalModel(
            gate,  # type: ignore[arg-type]
            model,
            cfg.cache / "answers",
            allowed=frozenset({"local"}),
        )

    build.build(cfg, "v1", ask=ask)
    build.build(cfg, "v2", ask=ask, since="v1")
    assert list(cfg.cache.glob("answers/*/*.json")) and list(cfg.cache.glob("projects/*"))
    assert wide(cfg.datasets, cfg.cache) == []

    # what an older build left is narrowed, once, and nothing else is touched
    other = cfg.cache / "not-ours.txt"
    other.write_text("x")
    for q in (cfg.datasets, cfg.cache, *cfg.datasets.rglob("*"), *cfg.cache.rglob("*")):
        q.chmod(0o755 if q.is_dir() else 0o644)
    said: list[str] = []
    build.build(cfg, "v3", ask=ask, say=said.append)
    assert wide(cfg.datasets, cfg.cache) == [other]
    assert len([s for s in said if "open to other users" in s]) == 1
    build.build(cfg, "v4", ask=ask, say=said.append)
    assert len([s for s in said if "open to other users" in s]) == 1


def test_a_sample_is_for_the_owner_only(world: World, caplog: pytest.LogCaptureFixture) -> None:
    build.build(world.cfg, "v1")
    site = world.tmp / "site.yaml"
    raw = {"manifest": str(world.cfg.manifest), "lock": str(world.cfg.lock)}
    site.write_text(json.dumps(raw))
    out = world.tmp / "read.txt"
    argv = ["sample", "--config", str(site), "--name", "v1", "--out", str(out)]
    assert cli.main(argv) == 0
    assert out.stat().st_mode & 0o777 == 0o600 and not caplog.records
    out.chmod(0o644)
    assert cli.main(argv) == 0
    assert out.stat().st_mode & 0o777 == 0o600
    assert len(caplog.records) == 1
    parent = world.tmp.stat().st_mode
    private.make_dir(world.tmp / "a" / "b")
    assert wide(world.tmp / "a") == [] and world.tmp.stat().st_mode == parent

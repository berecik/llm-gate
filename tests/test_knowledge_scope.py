# SPDX-License-Identifier: AGPL-3.0-or-later
"""The agent's knowledge search looks in the project it works in: which indexed project a
folder is, through the gate and in the local store, and what the model is told."""

from __future__ import annotations

import json
import subprocess
import threading
from collections.abc import Callable, Iterator
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, text, tools

from llm_gate.agent import tools as tools_mod
from llm_gate.agent.client import ChatClient
from llm_gate.agent.gitplaces import main_checkout
from llm_gate.agent.headless import Options, build
from llm_gate.agent.permissions import Policy
from llm_gate.agent.settings import GateConfigError, Settings, agent_config
from llm_gate.agent.tools import ToolContext, all_tools
from llm_gate.agent.workspace import Worktree
from llm_gate.gateway.server import Gateway, GatewayError, make_handler
from llm_gate.knowledge.knowledge import Knowledge
from llm_gate.knowledge.sources import projects_containing
from llm_gate.routing.model_router import ModelRouter

FULL, SHAREABLE = "f" * 40, "s" * 40
WIDER = 'project "*" searches all projects'


class _NoEmbedder:
    available = False

    def embed_query(self, text: str) -> None:
        return None


def _write(folder: Path, word: str) -> Path:
    folder.mkdir(parents=True)
    (folder / "notes.md").write_text(f"# Deploy\nHow the deploy of {word} works.\n")
    return folder


@pytest.fixture
def disk(tmp_path: Path) -> Path:
    """alpha, beta (children of dev), solo (a root), listed (in a manifest), diary (private)."""
    for name in ("dev/alpha", "dev/beta", "solo-folder", "listed-folder", "home/diary"):
        _write(tmp_path / name, name.rpartition("/")[2])
    (tmp_path / "dev" / "empty").mkdir()
    return tmp_path


@pytest.fixture
def knowledge(disk: Path) -> Knowledge:
    line = {"id": "listed", "path": str(disk / "listed-folder"), "rag": "yes", "origin": "own"}
    (disk / "manifest.jsonl").write_text(json.dumps(line) + "\n")
    sources = {
        "dev": {"paths": [str(disk / "dev")], "project_from": "children"},
        "solo": {"paths": [str(disk / "solo-folder")], "project_from": "root", "project": "solo"},
        "archive": {"manifest": str(disk / "manifest.jsonl")},
        "home": {"paths": [str(disk / "home")], "project_from": "children", "private": True},
    }
    cfg = {"enabled": True, "sources": sources}
    k = Knowledge(cfg, embedder=_NoEmbedder(), root=disk / "rag")
    for src in k.sources:
        k.index(src, embed=False)
    return k


@pytest.fixture
def gate(knowledge: Knowledge) -> Iterator[str]:
    gw = Gateway(ModelRouter({"routing": {"tasks": {}}}), knowledge)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(gw, FULL, shareable_token=SHAREABLE))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


Search = Callable[..., tuple[str, ToolContext]]


@pytest.fixture(params=["gate", "store"])
def search(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> Search:
    """One call of the tool, through the gate and straight from the local store."""
    if request.param == "gate":
        client: ChatClient | None = ChatClient(request.getfixturevalue("gate"), FULL)
    else:
        client, k = None, request.getfixturevalue("knowledge")
        monkeypatch.setattr("llm_gate.config.load", lambda name: {"enabled": True})
        monkeypatch.setattr("llm_gate.knowledge.knowledge.Knowledge", lambda: k)

    def call(
        root: Path, *, real: Path | None = None, cfg: dict[str, Any] | None = None, **args: Any
    ) -> tuple[str, ToolContext]:
        ctx = _context(root, client, real, **(cfg or {}))
        return _call(ctx, **args), ctx

    return call


def _context(
    root: Path, client: ChatClient | None, project: Path | None = None, **knowledge: Any
) -> ToolContext:
    c = agent_config()
    c["knowledge"].update(knowledge)
    return ToolContext(root, Policy(root), Settings.from_config(c), client, project=project)


def _call(ctx: ToolContext, **args: Any) -> str:
    return all_tools()["search_knowledge"].run({"query": "deploy", **args}, ctx).text


def _head(said: str) -> str:
    return said.splitlines()[0]


def _git(at: Path, *args: str) -> None:
    who = ("-c", "user.name=t", "-c", "user.email=t@example.com")
    subprocess.run(["git", *who, *args], cwd=at, check=True, capture_output=True)


def _repo(at: Path) -> Path:
    _git(at, "init", "-q")
    _git(at, "add", ".")
    _git(at, "commit", "-qm", "x")
    return at


# -- which project -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("folder", "name"),
    [
        ("dev/alpha", "alpha"),
        ("solo-folder", "solo"),
        ("listed-folder", "listed"),
        ("home/diary", "diary"),
    ],
)
def test_the_current_project_by_default(search: Search, disk: Path, folder: str, name: str) -> None:
    said, _ = search(disk / folder)
    assert _head(said) == f"Searched the current project ({name})."
    assert said.count("How the deploy of") == 1 and f"deploy of {folder.split('/')[-1]}" in said


def test_a_folder_inside_a_project_and_the_nearest_project(disk: Path) -> None:
    inner = _write(disk / "dev" / "alpha" / "inner", "inner")
    sources = {
        "dev": {"paths": [str(disk / "dev")], "project_from": "children"},
        "deep": {"paths": [str(inner)], "project_from": "root"},
        "twin": {"paths": [str(disk / "dev" / "beta")], "project_from": "root", "project": "b2"},
        "off": {"paths": [str(inner / "x")], "project_from": "root", "enabled": False},
    }
    k = Knowledge({"enabled": True, "sources": sources}, embedder=_NoEmbedder(), root=disk / "rag2")
    for src in k.sources:
        k.index(src, embed=False)
    assert k.projects_at(str(disk / "dev" / "alpha" / "docs")) == ["alpha"]
    assert k.projects_at(str(inner / "x")) == ["inner"]
    # Two names for one folder: the one that its passages were stored under.
    beta = disk / "dev" / "beta"
    assert projects_containing(k.sources, beta) == ["beta", "b2"]
    assert k.projects_at(str(beta)) == ["b2"]
    assert k.projects_at(str(disk / "dev")) == []
    assert k.projects_at(str(disk / "dev" / "alphabet")) == []
    (disk / "link").symlink_to(disk / "dev" / "alpha")
    assert k.projects_at(str(disk / "link")) == ["alpha"]
    assert k.projects_at("/\0") == k.projects_at("/x", "\ud800") == []


def test_a_worktree_is_its_repository(search: Search, disk: Path) -> None:
    alpha = _repo(disk / "dev" / "alpha")
    tree = disk / "elsewhere" / "tree"
    _git(alpha, "worktree", "add", "-q", "--detach", str(tree))
    assert _head(search(tree)[0]) == "Searched the current project (alpha)."
    # A run in a worktree of its own is told the project it is for.
    assert _head(search(disk / "elsewhere", real=alpha)[0]).endswith("(alpha).")


def test_main_checkout(disk: Path) -> None:
    alpha = _repo(disk / "dev" / "alpha")
    tree = disk / "tree"
    _git(alpha, "worktree", "add", "-q", "--detach", str(tree))
    assert main_checkout(tree) == (alpha, "alpha")
    assert main_checkout(tree / "sub") == (alpha / "sub", "alpha")
    assert main_checkout(alpha / "sub") == (alpha / "sub", "alpha")
    assert main_checkout(disk / "solo-folder") == (disk / "solo-folder", "solo-folder")
    beta = _repo(disk / "dev" / "beta")
    _git(alpha, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(beta), "sub")
    assert main_checkout(alpha / "sub") == (alpha / "sub", "sub")
    (tree / ".git").write_text("nonsense")
    assert main_checkout(tree) == (tree, "tree")


def test_a_forged_worktree_does_not_search_another_project(search: Search, disk: Path) -> None:
    alpha = _repo(disk / "dev" / "alpha")
    bad = disk / "unpacked"
    (bad / "g").mkdir(parents=True)
    (bad / ".git").write_text("gitdir: g")
    (bad / "g" / "HEAD").write_text("ref: refs/heads/main\n")
    (bad / "g" / "gitdir").write_text("../.git")
    (bad / "g" / "commondir").write_text("../../dev/alpha/.git")
    assert main_checkout(bad) == (bad, "unpacked")
    assert "(alpha)" not in _head(search(bad)[0])
    # Nor by a note that the real repository has about another folder.
    _git(alpha, "worktree", "add", "-q", "--detach", str(disk / "tree"))
    (bad / ".git").write_text((disk / "tree" / ".git").read_text())
    assert main_checkout(bad) == (bad, "unpacked")
    (bad / ".git").unlink()
    (bad / ".git").symlink_to(disk / "tree" / ".git")
    assert main_checkout(bad) == (bad, "unpacked")


def test_the_builder_passes_the_real_project_on(disk: Path, tmp_path: Path) -> None:
    alpha = _repo(disk / "dev" / "alpha")
    wt = Worktree.create(alpha, "scope-test")
    try:
        with FakeModel([tools(("search_knowledge", {"query": "q"})), text("ok")]) as fake:
            c = agent_config()
            c["model"] = "m"
            built = build(
                Options(wt.path),
                wt.path,
                interactive=False,
                settings=Settings.from_config(c),
                client=ChatClient(fake.url, "t"),
                session_dir=tmp_path / "sessions",
                project=alpha,
            )
            built.agent.run("go")
            assert built.ctx.project == alpha
            assert fake.rag_bodies[0]["project_path"] == str(alpha)
    finally:
        wt.remove()


# -- everything, another project, nothing ----------------------------------------------------


def test_a_star_searches_everything_and_a_name_that_project(search: Search, disk: Path) -> None:
    alpha = disk / "dev" / "alpha"
    said, _ = search(alpha, project="*")
    assert _head(said) == "Searched all projects."
    assert said.count("How the deploy of") == 5
    said, _ = search(alpha, project="beta")
    assert _head(said) == "Searched project beta." and said.count("How the deploy of") == 1


@pytest.mark.parametrize("folder", ["dev/empty", "stranger", "dev"])
def test_an_unknown_project_searches_everything_and_says_so(
    search: Search, disk: Path, folder: str
) -> None:
    (disk / folder).mkdir(exist_ok=True)
    said, _ = search(disk / folder)
    name = folder.rpartition("/")[2]
    assert _head(said) == f"Project {name} is not in the knowledge base; searched all projects."
    assert said.count("How the deploy of") == 5


def test_scope_all_is_as_before(search: Search, disk: Path) -> None:
    said, _ = search(disk / "dev" / "alpha", cfg={"scope": "all"})
    assert _head(said) == "Searched all projects." and said.count("How the deploy of") == 5
    with FakeModel([]) as fake:
        ctx = _context(disk, ChatClient(fake.url, "t"), scope="all")
        _call(ctx)
        assert fake.rag_bodies == [{"query": "deploy", "top_k": 6, "include_private": True}]
    described = all_tools(scope="all")["search_knowledge"].description
    assert "Searches all projects unless" in described


def test_a_scope_that_is_none(disk: Path) -> None:
    with pytest.raises(GateConfigError, match=r"knowledge\.scope is 'projcet'"):
        _context(disk, None, scope="projcet")


def test_nothing_in_the_project_names_the_wider_search(search: Search, disk: Path) -> None:
    said, ctx = search(disk / "dev" / "alpha", query="beta")
    assert _head(said) == "Searched the current project (alpha)."
    assert "no passages found" in said and said.endswith(WIDER) and not ctx.private_seen
    assert search(disk / "dev" / "alpha", query="beta", project="solo")[0].endswith(WIDER)
    assert WIDER not in search(disk / "dev" / "alpha", query="zebra", project="*")[0]


# -- a gate elsewhere ------------------------------------------------------------------------


def test_a_gate_on_another_machine_goes_by_the_name(
    gate: str, knowledge: Knowledge, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    here = _repo(_write(tmp_path / "laptop" / "Alpha", "x"))
    ctx = _context(here, ChatClient(gate, FULL))
    # On this machine a folder that only has the name of a project is another project.
    assert _head(_call(ctx)).startswith("Project Alpha is not in the knowledge base;")
    monkeypatch.setattr(tools_mod, "own_address", lambda host: False)
    assert _head(_call(ctx)) == "Searched the current project (alpha)."
    # Two projects that the name fits: none.
    _write(tmp_path / "dev" / "ALPHA", "y")
    knowledge.index(knowledge.sources[0], embed=False)
    assert _head(_call(ctx)).startswith("Project Alpha is not in the knowledge base;")


def test_a_gate_that_does_not_know_scopes(disk: Path) -> None:
    with FakeModel([]) as fake:
        fake.rag_scope = None
        said = _call(_context(disk, ChatClient(fake.url, "t")))
    assert _head(said) == "The gate cannot tell the current project; searched all projects."


def test_the_door_checks_the_fields(knowledge: Knowledge, disk: Path) -> None:
    gw = Gateway(ModelRouter({"routing": {"tasks": {}}}), knowledge)
    for bad in ({"project_path": 1}, {"project_path": "a/b"}, {"project_path": "/" + "x" * 5000}):
        with pytest.raises(GatewayError):
            gw.rag_search({"query": "deploy", **bad})
    at = {"query": "deploy", "project_path": str(disk / "dev" / "alpha")}
    assert gw.rag_search(at)["scope"] == ["alpha"]
    named = gw.rag_search({**at, "project": "beta"})
    assert "scope" not in named and {h["project"] for h in named["data"]} == {"beta"}
    assert "scope" not in gw.rag_search({"query": "deploy"})


# -- privacy ---------------------------------------------------------------------------------


def test_only_a_private_passage_closes_the_session(search: Search, disk: Path) -> None:
    alpha = disk / "dev" / "alpha"
    assert not search(alpha)[1].private_seen
    assert search(alpha, project="*")[1].private_seen
    assert search(disk / "home" / "diary")[1].private_seen


def test_a_private_project_is_not_named_to_who_may_not_see_it(gate: str, disk: Path) -> None:
    diary = disk / "home" / "diary"
    for token, cfg in ((SHAREABLE, {}), (FULL, {"include_private": False})):
        ctx = _context(diary, ChatClient(gate, token), **cfg)
        said = _call(ctx)
        assert _head(said).startswith("Project diary is not in the knowledge base")
        assert "deploy of diary" not in said and said.count("How the deploy of") == 4
        assert not ctx.private_seen
    assert "or only with private passages" in _head(said)

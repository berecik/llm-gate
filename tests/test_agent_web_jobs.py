# SPDX-License-Identifier: AGPL-3.0-or-later
"""The internet tools in work that is spread over several agents and folders: the
class of the real project reaches every worktree, whatever the layout of the
repository; what one step has read closes the web for the next; the caps of a job;
and the workers of an MCP client."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel, Reply, text, tools
from test_agent_web import settings
from test_cascade import FakeSup, _env  # noqa: F401 — _env is an autouse fixture
from test_ladder import split, task
from web_fake import Site, client, html

from llm_gate.agent import webtools
from llm_gate.agent.cascade import Cascade, CascadeConfig, LocalWorker
from llm_gate.agent.headless import Options, build
from llm_gate.agent.ladder import Ladder, LadderConfig
from llm_gate.agent.permissions import Policy
from llm_gate.agent.settings import Settings
from llm_gate.agent.tools import ToolContext, ToolError
from llm_gate.agent.webtools import WebJob, WebSettings, closed_for, open_web
from llm_gate.agent.workspace import Worktree
from llm_gate.gateway import local_tools


@pytest.fixture
def site(monkeypatch: pytest.MonkeyPatch) -> Iterator[Site]:
    with Site({"/": html("public")}) as s:

        def make(**kw: Any) -> Any:
            return client(
                s.port, **{k: v for k, v in kw.items() if k not in ("ports", "own_hosts")}
            )

        monkeypatch.setattr(webtools, "WebClient", make)
        yield s


def git(cwd: Path, *args: str) -> None:
    who = ("-c", "user.name=t", "-c", "user.email=t@example.org")
    subprocess.run(["git", *who, *args], cwd=cwd, check=True, capture_output=True)


def main_tree(tmp: Path, *init: str) -> Path:
    root = tmp / "main"
    root.mkdir()
    git(root, "init", "-q", *init)
    (root / "a.txt").write_text("a\n")
    git(root, "add", "-A")
    git(root, "commit", "-qm", "x")
    return root


def plain(tmp: Path) -> Path:
    return main_tree(tmp)


def linked(tmp: Path) -> Path:
    git(main_tree(tmp), "worktree", "add", "-q", str(tmp / "linked"))
    return tmp / "linked"


def separate(tmp: Path) -> Path:
    return main_tree(tmp, f"--separate-git-dir={tmp / 'store'}")


def of_a_bare_one(tmp: Path) -> Path:
    git(tmp, "clone", "-q", "--bare", str(main_tree(tmp)), str(tmp / "bare"))
    git(tmp / "bare", "worktree", "add", "-q", str(tmp / "tree"))
    return tmp / "tree"


LAYOUTS = [plain, linked, separate, of_a_bare_one]


def private(url: str, project: Path, cls: str = "private", **web: Any) -> Settings:
    return settings(url, cascade={"projects": {str(project): cls}}, **web)


def fetching(site: Site, then: str = "Done.") -> Callable[[dict[str, Any], int], Reply]:
    """Every agent asks for the page once."""

    def reply(body: dict[str, Any], n: int) -> Reply:
        if body["messages"][-1]["role"] == "user":
            return tools(("web_fetch", {"url": site.url()}))
        return text(then)

    return reply


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("cls", ["private", "shareable"])
def test_a_cascade_has_the_class_of_its_project(
    tmp_path: Path, site: Site, layout: Callable[[Path], Path], cls: str
) -> None:
    project = layout(tmp_path)
    with FakeModel(fetching(site)) as fake:

        def fresh() -> Settings:
            return private(fake.url, project, cls)

        r = Cascade(
            project,
            CascadeConfig(privacy_projects={str(project): cls}, deep_model=""),
            worker=LocalWorker(fresh, session_dir=tmp_path / "s"),
            settings=fresh(),
            local_only=True,
        ).run("look it up")
    assert len(site.seen) == (0 if cls == "private" else 1), r.data["error"]
    assert bool(r.data["refused"]) is (cls == "private")


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("local_split", [False, True])
def test_a_ladder_has_the_class_of_its_project(
    tmp_path: Path, site: Site, layout: Callable[[Path], Path], local_split: bool
) -> None:
    project = layout(tmp_path)
    plan = json.dumps({"verdict": "split", "tasks": [task("a"), task("b")]})
    with FakeModel(fetching(site, plan if local_split else "Done.")) as fake:

        def fresh() -> Settings:
            return private(fake.url, project)

        cfg = CascadeConfig(
            privacy_projects={str(project): "private"},
            # the class alone must close it, also where Claude may see the project
            privacy_allow_cloud=[] if local_split else ["private"],
            deep_model="",
        )
        Ladder(
            project,
            LadderConfig(),
            cfg,
            worker=LocalWorker(fresh, session_dir=tmp_path / "s"),
            settings=fresh(),
            local_only=local_split,
            supervisors={"2": [FakeSup([])], "3": [FakeSup([split(task("a"), task("b"))])]},
        ).run("look it up")
        assert len(fake.bodies) >= 4
    assert site.seen == []


@pytest.mark.parametrize("layout", LAYOUTS)
def test_a_worktree_alone_tells_its_project_or_is_closed(
    tmp_path: Path, layout: Callable[[Path], Path]
) -> None:
    project = layout(tmp_path)
    s = private("http://127.0.0.1:1", project)
    assert "private" in closed_for(project, project, s, WebSettings())
    first = Worktree.create(project, "one")
    second = Worktree.create(first.path, "two")
    try:
        for wt in (first.path, second.path):
            why = closed_for(wt, wt, s, WebSettings())
            # git does not say where the main tree of a separate git directory is
            assert ("could not be read" if layout is separate else "private") in why
            assert "private" in closed_for(project, wt, s, WebSettings())
            free = private("http://127.0.0.1:1", project, "shareable")
            assert closed_for(project, wt, free, WebSettings()) == ""
    finally:
        second.remove()
        first.remove()


def test_every_tree_of_the_repository_counts(tmp_path: Path) -> None:
    linked(tmp_path)
    s = private("http://127.0.0.1:1", tmp_path / "linked")
    assert "private" in closed_for(tmp_path / "main", tmp_path / "main", s, WebSettings())
    (tmp_path / "main/.git/worktrees/linked/gitdir").unlink()
    why = closed_for(tmp_path / "main", tmp_path / "main", s, WebSettings())
    assert "could not be read" in why


def test_a_submodule_belongs_to_the_project_around_it(tmp_path: Path) -> None:
    lib = main_tree(tmp_path)
    app = tmp_path / "app"
    app.mkdir()
    git(app, "init", "-q")
    git(app, "-c", "protocol.file.allow=always", "submodule", "add", "-q", str(lib), "lib")
    wt = Worktree.create(app / "lib", "w")
    try:
        s = private("http://127.0.0.1:1", app)
        assert "private" in closed_for(wt.path, wt.path, s, WebSettings())
    finally:
        wt.remove()


def test_the_class_that_was_decided_holds(tmp_path: Path) -> None:
    root = plain(tmp_path)
    s = settings()
    w = open_web(s, root, root, privacy="client")
    assert w is not None and "class is client" in w.closed
    w = open_web(s, root, root, privacy="shareable")
    assert w is not None and w.closed == ""


# -- what one step has read ----------------------------------------------------------------


def test_what_one_task_read_closes_the_web_for_the_next(tmp_path: Path, site: Site) -> None:
    project = plain(tmp_path)
    (tmp_path / "notes.txt").write_text("private\n")

    def reply(body: dict[str, Any], n: int) -> Reply:
        last = body["messages"][-1]
        if last["role"] == "user" and "DO-a" in last["content"]:
            return tools(
                ("web_fetch", {"url": site.url()}), ("read", {"path": str(tmp_path / "notes.txt")})
            )
        if last["role"] == "user":
            return tools(("web_fetch", {"url": site.url()}))
        return text("Done.")

    with FakeModel(reply) as fake:

        def fresh() -> Settings:
            return settings(fake.url)

        lad = Ladder(
            project,
            LadderConfig(),
            CascadeConfig(deep_model=""),
            worker=LocalWorker(
                fresh, session_dir=tmp_path / "s", allow=(f"read:{tmp_path}/notes.txt",)
            ),
            settings=fresh(),
            supervisors={"2": [FakeSup([])], "3": [FakeSup([split(task("a"), task("b"))])]},
        )
        lad.run("two things")
        said = json.dumps([b["messages"] for b in fake.bodies])
    assert len(site.seen) == 1  # before the read, not after it
    assert "an earlier step of this job has read something private (by read)" in said
    assert lad.worker.web.material == "read"
    # A run of its own starts open: docs/CODING-AGENT.md §11.
    assert LocalWorker().web.material == ""


def test_the_caps_of_a_job(tmp_path: Path, site: Site) -> None:
    root = plain(tmp_path)
    job = WebJob()
    s = settings(max_job_requests=3, max_fetches=2)
    for _ in range(2):
        w = open_web(s, root, root, job=job)
        assert w is not None
        w.start_run()
        for _ in range(2):
            if job.requests < 3:
                w.spend("fetches")
        w.note("web_fetch", "x", 200, 600_000)
    with pytest.raises(ToolError, match="this job has used its 3 web requests"):
        w.spend("downloads")
    s = settings(max_job_mb=1)
    w = open_web(s, root, root, job=job)
    assert w is not None and job.received == 1_200_000
    with pytest.raises(ToolError, match="this job has received its 1 MB"):
        w.bytes_left()
    alone = open_web(s, root, root)
    assert alone is not None and alone.bytes_left() == 200_000_000


# -- the workers of an MCP client ----------------------------------------------------------


@pytest.mark.parametrize("on", [False, True])
def test_mcp_workers_have_no_web_unless_told(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on: bool
) -> None:
    root = plain(tmp_path)
    made: list[LocalWorker] = []

    class Seen(LocalWorker):
        def run(self, *a: Any, **kw: Any) -> Any:
            made.append(self)
            raise RuntimeError("enough")

    monkeypatch.setattr(local_tools, "LocalWorker", Seen)
    cfg = CascadeConfig(mcp_roots=[str(tmp_path)], checks_baseline=False, deep_model="")
    for name, args in (
        ("local_generate", {"spec": "x"}),
        ("local_fix", {"failure": "x"}),
        ("local_prepare", {"question": "x"}),
    ):
        try:
            local_tools.mcp_tool(name, {"repo": str(root), **args}, cfg=cfg, worker_factory=Seen)
        except RuntimeError:
            pass
    assert len(made) == 3 and all(w.web.mcp for w in made)
    with FakeModel([text("ok")]) as fake:
        s = settings(fake.url, mcp_workers=on)
        b = build(Options(root), root, interactive=False, settings=s, web_job=made[0].web)
        b.agent.run("go")
        offered = {t["function"]["name"] for t in fake.bodies[0]["tools"]}
    assert ("web_fetch" in offered) is on


def test_a_session_of_its_own_has_no_job(tmp_path: Path) -> None:
    root = plain(tmp_path)
    w = open_web(settings(), root, root)
    assert w is not None and w.job is None
    w.close_job("read")  # nothing to close
    ctx = ToolContext(root, Policy(root), settings(), web=w)
    assert w.why_not(ctx) == ("", "")

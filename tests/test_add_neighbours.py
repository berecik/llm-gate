# SPDX-License-Identifier: AGPL-3.0-or-later
"""The services beside a new module. A generator writes in the folder of one: do its tests still
pass? The module changes another one: does it still run? Their own make targets say so (`test`;
`e2e` or `smoke`), when they have one and a rule allows it."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from agent_fake import FakeModel
from test_add_generators import Tree, script, spec_with
from test_add_lost_runs import stage
from test_add_module import (
    BUILT,
    SERVER,
    SPEC,
    _quick_git,  # noqa: F401 — autouse fixture
    add,
    make_project,
)
from test_add_openings import untested
from test_cascade import _env  # noqa: F401 — autouse fixture
from test_new_project import files

from llm_gate.agent import generate
from llm_gate.agent.checks import Check, CheckResult

GEN = {"id": "codegen", "command": "python3 tools/gen.py", "owns": ["apps/web/generated"]}
FILE = "apps/web/generated/a.txt"
#: Red as soon as the file says something else than the first commit.
SAME = "test:\n\tgrep -q old generated/a.txt\n"
E2E = "e2e:\n\tgrep -q {word} server.py\n"
ALLOW = ("--allow", "bash:make e2e")
FINE = SERVER + "# the app may ask\n"


def build(
    tmp_path: Path, *argv: str, texts: tuple[str, ...] = ("old\n",), web: str = "", api: str = ""
) -> tuple[dict[str, Any], Tree, FakeModel]:
    """A module with a generator that writes ``texts`` into `web`, one after the other, and with a
    change to `api`, which is made when it is approved. ``web``, ``api``: their makefiles."""
    left = list(texts)

    def write(root: Path, _n: int) -> None:
        (root / FILE).write_text(left.pop(0) if len(left) > 1 else left[0])

    makes = {f"apps/{s}/Makefile": text for s, text in (("web", web), ("api", api)) if text}
    root, tree = make_project(tmp_path / "p", **{FILE: "old\n", **makes}), Tree(write)
    made = {"apps/mobile/client.py": BUILT}
    if "--allow-patches" in argv:
        made["apps/api/server.py"] = FINE
    argv = ("--allow-setup", "--allow-generators", "all", *argv)
    spec = spec_with(GEN, patches=SPEC["patches"])
    with FakeModel(script(files(**made))) as fake:
        _, r = add(fake, root, tmp_path, *argv, spec=spec, tree_runner=tree)
    return r, tree, fake


PATCH = ("--allow-patches", "p1")


def unproved(r: dict[str, Any]) -> list[str]:
    return [n for n in r["notices"] if "nothing proves that the running service" in n]


def test_nothing_is_said_of_services_that_did_not_change(tmp_path: Path) -> None:
    """The change is not approved, and the generator writes what was there."""
    r, _, _ = build(tmp_path)
    assert r["error"] == "" and untested(r) == [] and unproved(r) == [], r


def test_nothing_is_said_of_services_whose_checks_stay_green(tmp_path: Path) -> None:
    api = E2E.format(word="ALLOWED") + "test:\n\ttrue\n"
    r, _, fake = build(tmp_path, *PATCH, *ALLOW, texts=("old, and more\n",), web=SAME, api=api)
    assert r["error"] == "" and untested(r) == [] and unproved(r) == [], r
    # The builders may run the tests of the service that they change.
    jobs = [str(b["messages"]) for b in fake.bodies if "Build the features" in str(b)]
    assert jobs and any("cd apps/api && make test" in j for j in jobs)


@pytest.mark.parametrize(
    ("web", "why_web", "api", "argv", "why_api"),
    [
        ("", "llm-gate knows no command for them", "", ALLOW, "no make target"),
        (
            *("test:\n\tfalse\n", "was not green before the generator ran"),
            *(E2E.format(word="ALLOWED"), (), "no rule allows"),
        ),
        (
            *("", "llm-gate knows no command for them"),
            *(E2E.format(word="nowhere"), ALLOW, "failed before anything was built"),
        ),
    ],
)
def test_what_was_not_run_or_proves_nothing_is_said(
    tmp_path: Path, web: str, why_web: str, api: str, argv: tuple[str, ...], why_api: str
) -> None:
    r, _, _ = build(tmp_path, *PATCH, *argv, texts=("new\n",), web=web, api=api)
    assert r["error"] == "", r
    (n,) = untested(r)
    assert why_web in n and "codegen rewrote apps/web/generated/" in n and "were not run" in n
    (n,) = unproved(r)
    assert why_api in n and "the module changes api" in n


def test_red_after_green_fails_the_setup(tmp_path: Path) -> None:
    r, tree, _ = build(tmp_path, texts=("new\n",), web=SAME)
    assert stage(r, "setup")["status"] == "failed" and len(tree.calls) == 1, r
    assert "`make test (in apps/web/)` was green before the generator codegen" in r["error"]


def test_red_after_the_build_fails_the_run(tmp_path: Path) -> None:
    r, _, _ = build(tmp_path, texts=("old, and more\n", "new\n"), web=SAME)
    assert stage(r, "accept")["status"] == "failed", r
    assert "a service in which a generator wrote fails its own tests" in r["error"]


def test_the_time_limit_is_a_setting(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Also for a run that goes on after the person has raised it. A service with a
    `checks.yaml` has its limits there."""
    limits: list[tuple[str, float]] = []
    real = generate.run_checks

    def looked(checks: list[Check], *args: Any, **kw: Any) -> list[CheckResult]:
        limits.extend((c.name, c.timeout_s) for c in checks if c.name.startswith("web "))
        return real(checks, *args, **kw)

    monkeypatch.setattr(generate, "run_checks", looked)
    own = {"apps/web/.llm-gate/checks.yaml": "t: {command: make t, timeout_s: 7}\n"}

    def write(root: Path, _n: int) -> None:
        (root / FILE).write_text("new\n")

    for makefile, more, first, then in (
        (SAME, {}, ("web test", 600.0), ("web test", 1234.0)),
        (SAME.replace("test:", "t:"), own, ("web t", 7.0), ("web t", 7.0)),
    ):
        at, tree = tmp_path / str(len(more)), Tree(write)
        root = make_project(at / "p", **{FILE: "old\n", "apps/web/Makefile": makefile, **more})
        argv = ("--allow-setup", "--allow-generators", "all", "--allow", "bash:make t")
        with FakeModel(script()) as fake:
            _, r = add(fake, root, at, *argv, spec=spec_with(GEN), tree_runner=tree)
            assert "was green before the generator" in r["error"], r
            assert set(limits) == {first}
            limits.clear()
            raw = {"neighbour_test_s": 1234}
            add(fake, root, at, "--resume", *argv[3:], tree_runner=tree, raw=raw)
        assert set(limits) == {then}
        limits.clear()


def test_a_service_that_the_module_broke_stops_the_run(tmp_path: Path) -> None:
    broken = E2E.format(word="ALLOWED").replace("grep", "! grep -q 'may ask' server.py && grep")
    r, _, fake = build(tmp_path, *PATCH, *ALLOW, api=broken)
    assert stage(r, "accept")["status"] == "failed", r
    assert "was green before the module was built" in r["error"] and "make e2e" in r["error"]
    # The repair is told what is wrong, not that generated files are old.
    assert "a service that the module changes does not run" in r["error"]
    assert "was green before" in "\n".join(str(b["messages"]) for b in fake.bodies)

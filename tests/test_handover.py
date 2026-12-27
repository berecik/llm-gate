# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a module leaves for the person who merges it: how it is installed, a first README, true
headers; and the targets of a makefile, which much of that is read from."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any

import pytest
import test_judge_kit as kit
from agent_fake import FakeModel
from test_add_module import add, make_project
from test_cascade import _env, make_repo  # noqa: F401 — autouse fixture
from test_new_project import files, git

from llm_gate.agent import owned
from llm_gate.agent.checks import _MAKE_TARGET
from llm_gate.agent.docsclaims import doubtful_counts
from llm_gate.agent.handover import (
    clean_new_files,
    install_steps,
    make_section,
    root_readme,
    without_headers,
)
from llm_gate.agent.livestart import find_start
from llm_gate.agent.setup_run import SetupResult
from llm_gate.agent.spec import SetupStep


def put(root: Path, **texts: str) -> None:
    for name, content in texts.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(content)


# -- targets -----------------------------------------------------------------------------------


def test_the_targets_of_a_makefile() -> None:
    text = (
        "FLAGS := a b\nX ::= y\nPORT ?= 1\nexport CI := 1\n.PHONY: e2e\n# a b: c\n"
        "e2e-backend e2e-api: e2e\n\tcurl http://x: y\nall check :: a\n$(BIN) install: all\n"
        "%.o x/y.txt: z\n$(foreach a,b c,d): q\nLIST = one \\\ntwo: three\nlast:"
    )
    assert _MAKE_TARGET.findall(text) == [
        *(".PHONY", "e2e-backend", "e2e-api", "all", "check", "install", "last"),
    ]
    assert _MAKE_TARGET.double(text, "check") and not _MAKE_TARGET.double(text, "install")


def test_a_service_starts_by_one_of_several_names(tmp_path: Path) -> None:
    put(tmp_path, **{"Makefile": "run-web run-api: x\n\tserve $(PORT)\n", "api/x.txt": ""})
    start = find_start(tmp_path, "api", "api", alone=False)
    assert not isinstance(start, str) and "run-api" in start.shown(), start


# -- the installation --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("names", "setup", "lines"),
    [
        (["package-lock.json"], ["npm create vite", "npm install"], ["cd m && npm ci"]),
        (["uv.lock"], ["uv sync --no-install-project"], ["cd m && uv sync --no-install-project"]),
        (["uv.lock"], ["uv add x"], ["cd m && uv sync --locked"]),
        (["pubspec.lock"], ["dart pub get"], ["cd m && dart pub get"]),
        (
            ["a/yarn.lock", "b/uv.lock"],
            [],
            ["cd m/a && yarn install", "cd m/b && uv sync --locked"],
        ),
        (["main.py"], ["npm install x"], []),
    ],
)
def test_how_a_module_is_installed(
    tmp_path: Path, names: list[str], setup: list[str], lines: list[str]
) -> None:
    root = make_repo(tmp_path / "p", "")
    put(root, **{f"m/{n}": "" for n in names}, **{"other/uv.lock": ""})
    steps = install_steps(root, "m", [SetupStep(c, "m") for c in setup])
    assert [s.line for s in steps] == lines


def test_the_section_says_what_to_run(tmp_path: Path) -> None:
    root = make_repo(tmp_path / "p", "")
    put(root, **{"m/package-lock.json": "", "acceptance/m.mk": "check:\n\t@echo checked\n"})
    (root / "m/node_modules").mkdir()
    steps = install_steps(root, "m", [])
    section = make_section("m", "acceptance/m.mk", "check", steps, install=True)
    (root / "Makefile").write_text(f"check:\ninstall:\n\techo own\n{section}\n")

    def make(*args: str) -> tuple[int, str]:
        r = subprocess.run(["make", *args], cwd=root, capture_output=True, text=True, check=False)
        return r.returncode, r.stdout + r.stderr

    assert make("check")[0] == 0 and "checked" in make("check")[1]
    (root / "m/node_modules").rmdir()
    code, said = make("check")
    assert code and "The packages of m are not installed. Run: make install-m" in said
    assert make("-n", "install")[1].splitlines() == ["cd m && npm ci", "echo own"]


def with_lock(step: SetupStep, root: Path, cfg: Any, deadline: float) -> SetupResult:
    out = kit.setup(step, root, cfg, deadline)
    (root / step.cwd / "uv.lock").write_text("")
    return out


def table(tmp_path: Path, setup: Any = with_lock, **more: Any) -> tuple[dict[str, Any], Path]:
    root = make_project(tmp_path / "p", **more.pop("project", {}))
    if more.get("bare"):
        git(root, "rm", "-q", "README.md")
        git(root, "commit", "-qm", "no README")
    built = more.get("built", kit.BUILT)
    script = kit.rules(
        ("You split a job into tasks", kit.reply()),
        (kit.task(kit.F1), kit.one(kit.F1, kit.test_of("f1"))),
        (kit.task(kit.F2), kit.one(kit.F2, kit.test_of("f2"))),
        ("Build the features of a new module", files(**built)),
        ("Write apps/table/README.md", files(**more.get("readme", kit.README))),
    )
    with FakeModel(script) as fake:
        _, r = add(fake, root, tmp_path, "--allow-setup", spec=kit.SPEC, setup_runner=setup)
    return r, root


OWN = ".PHONY: check install\ncheck:\n\tpython3 -m unittest discover -s tests\n"


def test_the_merge_says_what_to_install(tmp_path: Path) -> None:
    r, root = table(tmp_path, project={"Makefile": f"{OWN}install:\n\ttrue\n"})
    assert r["error"] == "", r
    made = git(root, "show", "add/table:Makefile")
    assert "check: check-table" in made and "install: install-table" in made
    assert "cd apps/table && uv sync --locked" in made and "test -d apps/table/.venv" in made
    said = "after the merge run: `make install-table` (cd apps/table && uv sync --locked)"
    assert said in r["notices"], r["notices"]


def test_without_an_install_target_or_a_lock_file(tmp_path: Path) -> None:
    r, root = table(tmp_path, kit.setup)
    assert r["error"] == "", r
    assert "install" not in git(root, "show", "add/table:Makefile")
    assert any("found no lock file that says how" in n for n in r["notices"]), r["notices"]


# -- the README --------------------------------------------------------------------------------


def test_a_readme_of_facts(tmp_path: Path) -> None:
    put(tmp_path, **{"api/README.md": "x"})
    text = root_readme(
        tmp_path,
        "shop",
        ["install", "db-up", "test", "check", "run-api", "deploy", "testimony"],
        [("api", "api", "Python"), ("web", "web", ""), ("all", ".", "x")],
    )
    assert "- Install: `make install`\n- Database: `make db-up`\n" in text
    assert "- Test: `make test`, `make check`\n- Run: `make run-api`\n" in text
    assert "deploy" not in text and "testimony" not in text and "- all" not in text
    assert "- api (Python) in `api/`: [api/README.md](api/README.md)\n- web in `web/`\n" in text


def test_a_project_without_a_readme_gets_one(tmp_path: Path) -> None:
    r, root = table(tmp_path, bare=True)
    assert r["error"] == "", r
    text = git(root, "show", "add/table:README.md")
    assert text.startswith("# p\n") and "`make check`" in text and "`apps/api/`" in text
    assert "[apps/table/README.md](apps/table/README.md)" in text
    assert any("had no README.md" in n for n in r["notices"])
    assert not any("does not exist" in n for n in r["notices"]), r["notices"]


def test_a_readme_that_is_there_only_gets_its_section(tmp_path: Path) -> None:
    _, root = table(tmp_path)
    old, new = (git(root, "show", f"{b}:README.md") for b in ("main", "add/table"))
    assert new.startswith(old) and "## Commands" not in new


# -- who wrote it? -----------------------------------------------------------------------------

THEIRS = "// Created once by scaffolder. Yours from now on.\nexport {};\n"


@pytest.mark.parametrize(
    ("name", "content", "left"),
    [
        ("m/README.md", "<!-- Written by hand. -->\n\n# m\n", "# m\n"),
        ("m/a.ts", THEIRS, "export {};\n"),
        (
            "m/a.py",
            "#!/usr/bin/env python3\n# written by hand\nx = 1\n",
            "#!/usr/bin/env python3\nx = 1\n",
        ),
        ("m/a.css", "/*\n * Written by hand\n */\n", "/*\n */\n"),
        ("m/b.ts", "/** Created once by scaffolder. Yours from now on. */\nx;\n", "x;\n"),
        # Not copied, a tool that may have run, no comment, further down, no known kind of file
        ("m/a.ts", "// Created once by me.\n", None),
        ("m/a.ts", "// Generated by a tool.\n", None),
        ("m/README.md", "This was written by hand.\n", None),
        ("m/a.py", "a = 1\n" * 6 + "# written by hand\n", None),
        ("m/a.css", "/* Written by hand\n * Written by hand */\n", None),
        ("m/a.txt", "# written by hand\n", None),
    ],
)
def test_a_header_that_cannot_be_true(
    tmp_path: Path, name: str, content: str, left: str | None
) -> None:
    root = make_repo(tmp_path / "p", "")
    put(root, **{"web/x.ts": THEIRS, "web/y.ts": "// Generated by a tool.\n"})
    git(root, "add", "-A")
    git(root, "commit", "-qm", "theirs")
    put(root, **{name: content})
    text, gone = without_headers(root, "HEAD", name)
    assert bool(gone) is (left is not None), gone
    if left is not None:
        assert text == left
        # What the file said before the agents came is not theirs.
        assert without_headers(root, "HEAD", name, content)[1] == []


def test_false_headers_are_taken_out_of_a_run(tmp_path: Path) -> None:
    main = "apps/table/table/__main__.py"
    built = {**kit.BUILT, main: "# Written by hand\n" + kit.BUILT[main]}
    readme = {k: f"<!-- Written by hand -->\n{v}" for k, v in kit.README.items()}
    r, root = table(tmp_path, built=built, readme=readme)
    assert r["error"] == "", r
    assert git(root, "show", f"add/table:{main}") == kit.BUILT[main]
    assert git(root, "show", "add/table:apps/table/README.md").startswith("# table")
    assert sum("an agent wrote this file" in n for n in r["notices"]) == 2, r["notices"]


NOTES = "# Shop\n\nThis app was created by scaffolder.\n\n- one\n- two\n"


@pytest.mark.parametrize(
    ("now", "left"),
    [
        # Written anew: neither the old line nor one that is reworded stays.
        (
            "# Shop\n\nThis app was created by scaffolder.\n\nShows prices.\n\nRun it.\n\nTest it.\n",
            False,
        ),
        ("<!-- Created by scaffolder -->\n# Prices\n\nShows them.\n", False),
        # Only added to: what the file said before stays.
        (NOTES + "- three\n", True),
        # About something else than the file itself.
        ("# Prices\n\nEach label is a row that was created by the API.\n", True),
    ],
)
def test_a_document_that_was_written_anew(tmp_path: Path, now: str, left: bool) -> None:
    root = make_repo(tmp_path / "p", "")
    put(root, **{"m/README.md": now})
    text, gone = without_headers(root, "HEAD", "m/README.md", NOTES, prose=True)
    assert ("created by" in text.lower() if left else gone != []) and bool(gone) is not left
    assert text.startswith("#")
    # Not the stage that writes documents: as it was.
    assert without_headers(root, "HEAD", "m/README.md", NOTES)[1] == []


@pytest.mark.parametrize(
    ("name", "text", "told"),
    [
        ("a.py", "# Copyright 2020 A. Person. Written by hand\nx = 1\n", True),
        ("a.py", "# SPDX-License-Identifier: MIT, written by hand\n", True),
        ("a.ts", "/* Written by hand, MIT licence */\nexport {}\n", True),
        ("a.go", "// Code generated by x; DO NOT EDIT. Not made by hand.\npackage a\n", True),
        ("a.py", "# type: ignore  # made by hand\nx = 1\n", True),
        ("a.py", "# -*- coding: latin-1 -*- made by hand\nx = 1\n", True),
        ("a.py", 'T = """\n# made by hand\nkey=1\n"""\n', True),
        ("a.py", "import os\n# Written by hand\n", True),
        ("a.ts", "/* x */ go();\n// Written by hand\n", True),
        ("a.py", "# Written by a person, based on another file\nx = 1\n", True),
        ("a.py", "# Made by hand. Credits: A. Person\nx = 1\n", True),
        ("a.yaml", "# This list is maintained by hand: add new hosts here\na: 1\n", False),
        ("a.yaml", "# never edited by hand\na: 1\n", False),
    ],
)
def test_a_line_that_says_more_stays(tmp_path: Path, name: str, text: str, told: bool) -> None:
    root = make_repo(tmp_path / "p", "")
    put(root, **{name: text})
    said = clean_new_files(root, "HEAD", [{"path": name, "change": "added"}])
    assert (root / name).read_text() == text
    assert ["llm-gate left them" in x for x in said] == [True] * told


def test_the_comment_at_the_top_is_cleaned_below_a_shebang(tmp_path: Path) -> None:
    root = make_repo(tmp_path / "p", "")
    put(
        root,
        **{"a.py": "#!/usr/bin/env python3\n# -*- coding: utf-8 -*-\n# Written by hand\nx = 1\n"},
    )
    clean_new_files(root, "HEAD", [{"path": "a.py", "change": "added"}])
    want = "#!/usr/bin/env python3\n# -*- coding: utf-8 -*-\nx = 1\n"
    assert (root / "a.py").read_text() == want


def test_only_new_files_are_cleaned(tmp_path: Path) -> None:
    root = make_repo(tmp_path / "p", "")
    put(root, **{"new.py": "# Written by hand\nx = 1\n", "old.py": "# Written by hand\n"})
    rows = [{"path": "new.py", "change": "added"}, {"path": "old.py", "change": "modified"}]
    (said,) = clean_new_files(root, "HEAD", rows)
    assert said.startswith("new.py: an agent wrote this file")
    assert (root / "new.py").read_text() == "x = 1\n"
    assert (root / "old.py").read_text() == "# Written by hand\n"


def test_no_link_is_followed_to_look_at_a_file(tmp_path: Path) -> None:
    """A worker's command may leave one, to a file outside the project."""
    root = make_repo(tmp_path / "p", "")
    away = tmp_path / "away"
    away.mkdir()
    was = "# Written by hand\n# generated by x\nIt has two fields: `a`, `b`, `c`.\n"
    (away / "a.py").write_text(was)
    (root / "a.py").symlink_to(away / "a.py")
    (root / "sub").symlink_to(away)
    for name in ("a.py", "sub/a.py"):
        assert clean_new_files(root, "HEAD", [{"path": name, "change": "added"}]) == []
        assert doubtful_counts(root, name) == [] and not owned.marked(root, name)
    assert (away / "a.py").read_text() == was
    put(root, **{"b.py": was})
    assert owned.marked(root, "b.py") and doubtful_counts(root, "b.py")

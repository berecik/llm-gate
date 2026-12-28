# SPDX-License-Identifier: AGPL-3.0-or-later
"""Where the kit of a page is written, when a page can have one, and what the settings of its
acceptance run gain by it. The packages are stand-ins; ``test_page_helpers.py`` has the run with
real ones."""

from __future__ import annotations

import json
import posixpath
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
from test_node_kit import VITE, package
from test_page_helpers import NAMES
from test_page_standin import OVERDUE
from tiny_service import CONTRACT

from llm_gate.agent.judgekit import kit_for
from llm_gate.agent.pagekit import page_kit, routes_of
from llm_gate.agent.pageplace import app_path, kit_at, kit_fits

PACKAGES = ("vitest", "vite", "react", "@testing-library/react", "jsdom")
needs_node = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


def module(root: Path, path: str, *names: str) -> Path:
    folder = root / path
    (folder / "src").mkdir(parents=True)
    manifest = {"name": "page", "devDependencies": dict.fromkeys(names, "1")}
    (folder / "package.json").write_text(json.dumps(manifest))
    for n in names:
        package(folder, n, VITE if n == "vite" else "")
    return folder


def write(root: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(text, encoding="utf-8")


@pytest.mark.parametrize(
    ("path", "app"),
    [
        ("web", "../../../web/src/App"),
        ("apps/shop", "../../../apps/shop/src/App"),
        (".", "../../../src/App"),
    ],
)
def test_the_page_as_the_kit_imports_it(path: str, app: str) -> None:
    assert app_path(path, "web") == app
    files = kit_at(path, "web", NAMES, CONTRACT)
    assert f'export {{ default as App }} from "{app}";' in files["acceptance/web/kit/entry.ts"]
    there = posixpath.normpath(f"acceptance/web/kit/{app}")
    assert there == posixpath.normpath(f"{path}/src/App")
    names = page_kit(NAMES, routes_of(CONTRACT))
    assert set(files) == {f"acceptance/web/kit/{n}" for n in names}


def test_the_rules_are_written_and_known_to_the_routes() -> None:
    at = "acceptance/web/kit/"
    routes = routes_of(CONTRACT)
    (hole,) = (h for h in routes["holes"] if h["kind"] == "filter")
    with pytest.raises(ValueError, match="rule"):
        kit_at("web", "web", NAMES, CONTRACT, {"version": 1, "rules": {"GET /gone": {}}})
    files = kit_at("web", "web", NAMES, CONTRACT, OVERDUE)
    assert json.loads(files[at + "rules.json"]) == OVERDUE
    assert hole not in json.loads(files[at + "routes.json"])["holes"]


@pytest.mark.parametrize(
    ("names", "fits"),
    [
        (PACKAGES, True),
        ((*PACKAGES[:4], "happy-dom"), True),
        (PACKAGES[:4], False),  # no DOM
        (PACKAGES[1:], False),  # no vitest
        (("vitest", "jsdom", "@testing-library/react"), False),
        (("vitest", "jsdom", "react"), False),
        (("vitest", "jsdom", "vue", "@testing-library/vue"), False),
        ((*PACKAGES, "jest"), False),
        ((), False),
    ],
)
def test_which_packages_a_kit_needs(tmp_path: Path, names: tuple[str, ...], fits: bool) -> None:
    module(tmp_path, "web", *names)
    assert kit_fits(tmp_path, "web", "web", CONTRACT) is fits


def test_what_else_a_kit_needs(tmp_path: Path) -> None:
    folder = module(tmp_path, "web", *PACKAGES)
    path = {"/x": {"parameters": []}}
    for contract in (None, [], {}, {"paths": {}}, {"paths": path}):  # no operation
        assert not kit_fits(tmp_path, "web", "web", contract)
    assert not kit_fits(tmp_path, "gone", "web", CONTRACT)
    # Tests from before the names stay as they are; with the names they are tests of the kit.
    write(tmp_path, {"acceptance/web/accept_f1.tsx": ""})
    assert not kit_fits(tmp_path, "web", "web", CONTRACT)
    assert kit_fits(tmp_path, "web", "other", CONTRACT)
    write(tmp_path, {"acceptance/web/kit/names.json": "{}"})
    assert kit_fits(tmp_path, "web", "web", CONTRACT)
    shutil.rmtree(folder / "node_modules/jsdom")  # named, and not installed
    assert not kit_fits(tmp_path, "web", "web", CONTRACT)


#: The settings as one text, functions too.
SHOW = """\
const c = (await import(process.argv[1])).default;
const late = { test: { setupFiles: ["./late.ts"] } };
c.plugins.find((p) => p.name === "llm-gate-settings").config.handler(late);
const plain = (k, v) => (typeof v === "function" ? String(v) : v);
console.log(JSON.stringify({ c, late }, plain, 1));
"""


@needs_node
@pytest.mark.parametrize("path", ["web", "."])
@pytest.mark.parametrize("matchers", [True, False])
def test_only_a_kit_that_is_there_changes_the_settings(
    tmp_path: Path, path: str, matchers: bool
) -> None:
    folder = module(tmp_path, path, *PACKAGES)
    own = 'export default { test: { environment: "jsdom", setupFiles: ["src/setup.ts"] } };\n'
    write(folder, {"vitest.config.mjs": own})
    jest_dom = folder / "node_modules/@testing-library/jest-dom"
    if matchers:
        package(folder, "@testing-library/jest-dom")
        write(jest_dom, {"dist/vitest.mjs": ""})
    kit = kit_for(tmp_path, path, "web", "cli", role="page")
    assert kit is not None
    write(tmp_path, dict(kit.files))
    file = tmp_path / "acceptance/web/vitest.config.mjs"

    def settings() -> str:
        r = subprocess.run(
            ["node", "--input-type=module", "-e", SHOW, str(file)],
            capture_output=True, text=True, check=False,
        )  # fmt: skip
        assert r.returncode == 0, r.stderr
        return r.stdout

    def setup(said: str) -> list[Any]:
        data = json.loads(said)
        return [data["c"]["test"]["setupFiles"], data["late"]["test"]["setupFiles"]]

    # The same file as it was before there were kits: byte for byte the same settings.
    text = file.read_text("utf-8")
    line = next(x for x in text.splitlines(keepends=True) if x.startswith("const kit = "))
    before = text.replace(line, "").replace(
        "[kit, matchers].filter((f) => existsSync(f)).slice(0, 1)",
        "existsSync(matchers) ? [matchers] : []",
    )
    assert before.count("matchers") == 3 and "kit/" not in before
    without = settings()
    file.write_text(before, encoding="utf-8")
    assert settings() == without
    file.write_text(text, encoding="utf-8")
    usual = [str(jest_dom / "dist/vitest.mjs")] if matchers else []
    assert setup(without) == [usual, usual]

    # With one, its setup is the only one, also when a plugin of the module adds another.
    write(tmp_path, kit_at(path, "web", NAMES, CONTRACT))
    there = [str(tmp_path / "acceptance/web/kit/setup.ts")]
    assert setup(settings()) == [there, there]
    # Whoever makes the files again gets the same ones: the settings look for themselves.
    again = kit_for(tmp_path, path, "web", "cli", role="page")
    assert again is not None and again.files == kit.files

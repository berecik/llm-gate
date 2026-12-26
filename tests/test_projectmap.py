# SPDX-License-Identifier: AGPL-3.0-or-later
"""The services of an existing project: its own, not those of the code it holds a copy of."""

from __future__ import annotations

import subprocess
from pathlib import Path

from test_cascade import _env  # noqa: F401 — autouse fixture

from llm_gate.agent.projectmap import inspect_project

REACT = '{"dependencies": {"react": "19"}}'


def services(root: Path, files: dict[str, str]) -> list[tuple[str, str]]:
    for name, content in files.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        (root / name).write_text(content)
    subprocess.run(["git", "init", "-q", str(root)], check=True)
    return [(s.id, s.path) for s in inspect_project(root).services]


OWN = {
    "backend/requirements.txt": "django\n",
    "backend/manage.py": "",
    "engine/Cargo.toml": "[package]\n",
    "web/package.json": REACT,
    "phone/pubspec.yaml": "dependencies: {flutter: {sdk: flutter}}\n",
}
IDS = [("backend", "backend"), ("engine", "engine"), ("phone", "phone"), ("web", "web")]


def test_copies_of_other_projects_are_no_services(tmp_path: Path) -> None:
    copied = {
        "vendor/lib/pyproject.toml": "[project]\ndependencies = ['flask']\n",
        "engine/third_party/x/Cargo.toml": "[package]\n",
        "web/node_modules/y/package.json": REACT,
        ".gitmodules": '[submodule "s"]\n\tpath = libs/s\n\turl = https://example.invalid/s\n',
        "libs/s/package.json": REACT,  # copied in, without its own .git
    }
    assert services(tmp_path, {**OWN, **copied}) == IDS


def test_a_root_without_a_manifest_or_code_of_its_own_is_no_service(tmp_path: Path) -> None:
    assert services(tmp_path / "a", {**OWN, "README.md": "x", "tool.py": ""}) == IDS
    # requirements for all of them, but no code there
    assert services(tmp_path / "b", {**OWN, "requirements.txt": "django\n"}) == IDS
    vendored = {"requirements.txt": "django\n", "vendor/x/a.py": ""}
    assert services(tmp_path / "c", {**OWN, **vendored}) == IDS


def test_a_root_that_is_a_service_stays_one(tmp_path: Path) -> None:
    root = {"requirements.txt": "django\n", "manage.py": "", "web/package.json": REACT}
    assert services(tmp_path / "a", root) == [("app", "."), ("web", "web")]
    assert services(tmp_path / "b", {"pyproject.toml": "", "vendor/x/setup.py": ""}) == [
        ("app", ".")
    ]

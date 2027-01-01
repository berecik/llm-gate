# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate add`` for an app of a Django project. Django is not installed for these tests: a
small stand-in does what `manage.py test` does with labels, patterns, INSTALLED_APPS and the
test database, as far as the kit counts on it."""

from __future__ import annotations

import copy
import json
import shutil
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import yaml
from agent_fake import FakeModel
from test_add_module import add, make_project
from test_cascade import _env, settings_for  # noqa: F401 — autouse fixture
from test_judge_kit import (
    in_turn,
    judge_only,  # noqa: F401 — a fixture
    make,
    one,
    task,
    tasks,
    venv,
    write,
)
from test_ladder import rules
from test_new_project import files, git, reply

from llm_gate.agent import djangoapp
from llm_gate.agent.addmodule import AddGenerator
from llm_gate.agent.cascade import CascadeConfig
from llm_gate.agent.checks import Check, ChecksError, discover, run_check
from llm_gate.agent.generate import NewConfig, StageError, count_tests
from llm_gate.agent.headless import SetupError
from llm_gate.agent.judgekit import (
    HEADER,
    Kit,
    Limits,
    database_problem,
    django_home,
    django_package,
    file_problems,
    how_it_fails,
    importable,
    kit_for,
    run_problem,
    says_django,
)
from llm_gate.agent.ladder import LadderConfig
from llm_gate.agent.modulespec import module_problems, parse_module
from llm_gate.agent.permissions import Policy
from llm_gate.agent.projectmap import inspect_project
from llm_gate.agent.spec import SpecError

STAND_IN = {
    "__init__.py": "",
    "apps.py": "class AppConfig:\n    pass\n",
    "db/__init__.py": """\
import types

from config import settings

POSTGRES = "django.db.backends.postgresql"


class Connection:
    def __init__(self, alias, given):
        self.settings_dict = {"ENGINE": POSTGRES, "NAME": "shop", "TEST": {}, **given}
        self.creation = types.SimpleNamespace(_get_test_db_name=self.name)

    def name(self):
        return self.settings_dict["TEST"].get("NAME") or "test_" + self.settings_dict["NAME"]

    def ensure_connection(self):
        pass


given = getattr(settings, "DATABASES", {"default": {}})
connections = {alias: Connection(alias, row) for alias, row in given.items()}
connection = connections["default"]
""",
    "db/models.py": """\
from config import settings


class Model:
    def __init_subclass__(cls):
        app = cls.__module__.rpartition(".")[0]
        if app not in settings.INSTALLED_APPS:
            raise RuntimeError(f"Model class {cls} isn't in an application in INSTALLED_APPS.")
""",
    "test.py": """\
import types
import unittest


class SimpleTestCase(unittest.TestCase):
    databases = set()

    class client:
        @staticmethod
        def get(path, data=None):
            return types.SimpleNamespace(status_code=404)


class TestCase(SimpleTestCase):
    databases = {"default"}
""",
    "runner.py": """\
import argparse
import importlib
import os
import sys
import unittest

REFUSED = 'connection to server at "localhost", port 5432 failed: Connection refused'


def cases(suite):
    for t in suite:
        yield from cases(t) if isinstance(t, unittest.TestSuite) else [t]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("command")
    p.add_argument("labels", nargs="*")
    p.add_argument("--noinput", action="store_true")
    p.add_argument("--pattern", default="test*.py")
    p.add_argument("--testrunner", default="")
    a = p.parse_args()
    if a.testrunner:
        module, _, name = a.testrunner.rpartition(".")
        sys.exit(bool(getattr(importlib.import_module(module), name)().run_tests(a.labels)))
    for app in importlib.import_module("config.settings").INSTALLED_APPS:
        importlib.import_module(app)
    loader, tests = unittest.TestLoader(), []
    for label in a.labels:
        if os.path.isfile(label):
            raise RuntimeError("One of the test labels is a path to a file")
        if not os.path.exists(label):
            found = list(cases(loader.loadTestsFromName(label)))
            if found:
                tests += found
                continue
            label = os.path.dirname(importlib.import_module(label).__file__)
        top = os.path.abspath(label)
        while os.path.exists(os.path.join(top, "__init__.py")):
            top = os.path.dirname(top)
        tests += cases(loader.discover(label, a.pattern, top))
        loader._top_level_dir = None
    print(f"Found {len(tests)} test(s).")
    if os.environ.get("NO_TEST_DATABASE") and any(getattr(t, "databases", 0) for t in tests):
        print(f"django.db.utils.OperationalError: {REFUSED}")
        sys.exit(1)
    r = unittest.TextTestRunner().run(unittest.TestSuite(tests))
    sys.exit(bool(r.failures or r.errors))
""",
}
MANAGE = """\
import pathlib
import sys

top = pathlib.Path(__file__).resolve().parent
sys.path += [str(p) for v in (top, top.parent) for p in v.glob(".venv/lib/*/site-packages")]

from django.runner import main

main()
"""
SETTINGS = 'INSTALLED_APPS = [\n    "shop",\n]\n'
SHOP = "import unittest\nclass T(unittest.TestCase):\n    def test_a(self):\n        pass\n"
BACKEND = {
    "Makefile": "check:\n\tpython3 backend/manage.py test shop\n",
    "backend/manage.py": MANAGE,
    "backend/requirements.txt": "django\n",
    "backend/config/__init__.py": "",
    "backend/config/settings.py": SETTINGS,
    "backend/shop/__init__.py": "",
    "backend/shop/tests.py": SHOP,
}


def stand_in(folder: Path, *packages: str) -> None:
    venv(folder, "django 5.2", *packages)
    for name, text in STAND_IN.items():
        p = folder / ".venv/lib/python3.12/site-packages/django" / name
        p.parent.mkdir(exist_ok=True)
        p.write_text(text)


def project(root: Path, **more: str) -> Path:
    make_project(root, **{**BACKEND, **more})
    stand_in(root)  # one for all of the project, at its root
    return root


def kit_of(root: Path, path: str = "backend/reviews", stack: str = "Django") -> Kit:
    home = django_home(root, path, stack)
    kit = kit_for(root, path, "table", "backend", stack=stack, django=home)
    assert kit is not None and kit.django == "backend"
    return kit


# -- where the runner is --------------------------------------------------------------------------


def test_the_manage_py_of_the_module(tmp_path: Path) -> None:
    root = project(tmp_path / "p")
    assert django_home(root, "backend/reviews", "Django") == "backend"
    assert django_home(root, "backend/apps/reviews", "Python", inside=True) == "backend"
    assert django_home(root, "backend/reviews", "Python") == ""
    assert django_home(root, "apps/reviews", "Django") == ""
    # Beside the project nothing of it can be imported, whatever the module says.
    assert django_home(root, "apps/reviews", "Python, pytest; reads the Django API") == ""
    (root / "own").mkdir()
    (root / "own/manage.py").touch()
    assert django_home(root, "own", "Python") == "own"
    assert django_package("backend/apps/reviews", "backend") == "apps.reviews"
    assert django_package("reviews", ".") == "reviews" and django_package("own", "own") == ""
    with pytest.raises(ValueError, match="'product_reviews'"):
        django_package("backend/product-reviews", "backend")


@pytest.mark.parametrize(
    ("stack", "yes"),
    [
        ("Django", True),
        ("Python, Django 5, PostgreSQL", True),
        ("Python with django-ninja and Django", True),
        ("Python, pytest; reads the Django API", False),
        ("Python, Django API client", False),
        ("React for the Django API", False),
    ],
)
def test_a_stack_that_is_django(stack: str, yes: bool) -> None:
    assert says_django(stack) == yes


def test_a_module_that_only_talks_to_django_gets_pytest(tmp_path: Path) -> None:
    root = make_project(tmp_path / "p", **BACKEND)
    stand_in(root, "pytest 9.0.0")
    stack = "Python, pytest; reads the Django API"
    home = django_home(root, "apps/reviews", stack)
    kit = kit_for(root, "apps/reviews", "reviews", "cli", stack=stack, django=home)
    assert kit is not None and kit.name == "pytest"


def test_no_django_kit_without_django(tmp_path: Path) -> None:
    root = make_project(tmp_path / "p", **BACKEND)
    venv(root, "pytest 9.0.0")
    assert (
        kit_for(root, "backend/reviews", "r", "backend", stack="Django", django="backend") is None
    )


@pytest.mark.parametrize("stack", ["Python, pytest", ""])
def test_the_environment_of_a_folder_above_counts(tmp_path: Path, stack: str) -> None:
    """An empty folder is a Python module when its stack says so."""
    venv(tmp_path / "services", "pytest 9.0.0")
    kit = kit_for(tmp_path, "services/x/table", "table", "cli", stack=stack)
    assert (kit is not None) == bool(stack)
    if kit:
        assert '"$(CURDIR)/services/.venv/bin/python"' in kit.makefile
        write(tmp_path, kit)
        code, out = make(tmp_path, "check")
        assert code == 0 and count_tests(out) == (2, 0), out
    (tmp_path / "services/x/table").mkdir(parents=True, exist_ok=True)
    (tmp_path / "services/x/table/go.mod").write_text("module x\n")
    if not kit:
        assert kit_for(tmp_path, "services/x/table", "table", "library", stack="Python") is None


# -- the template ---------------------------------------------------------------------------------


def test_the_targets_for_django_run(tmp_path: Path) -> None:
    root = project(tmp_path / "p")
    kit = kit_of(root)
    write(root, kit)
    assert "backend/reviews/migrations/__init__.py" in kit.skeleton
    assert 'name = "reviews"' in (root / "backend/reviews/apps.py").read_text()
    code, out = make(root, "check")
    assert code == 0 and count_tests(out) == (3, 0), out
    good = kit.test_file("hello")
    (root / good).write_text(kit.example)
    names = importable(root, "backend/reviews", ["apps/api"], django="backend", package="reviews")
    assert file_problems(good, kit.example, Limits(), names=names, feature="hello") == []
    code, out = make(root, "acceptance", f"ONLY={good}")
    counts = count_tests(out)
    assert code != 0 and counts == (0, 2), out
    assert run_problem(out, *counts, kit.package) == ""
    assert how_it_fails(out, kit.package) == "reviews.models is not built yet"
    (root / kit.test_file("a-b")).write_text(kit.example)  # a name that unittest can import
    assert count_tests(make(root, "acceptance")[1]) == (0, 4)
    # The app's own tests, and a red one.
    (root / "backend/reviews/tests.py").write_text(SHOP.replace("pass", "assert 0"))
    assert make(root, "unit")[0] != 0


LAUNCHER = """\
import pathlib
import runpy
import sys

top = pathlib.Path(__file__).resolve().parent.parent
sys.path[:] = [p for p in sys.path if pathlib.Path(p).resolve() != top / "scripts"] + [str(top)]
runpy.run_path(str(top / "manage.py"), run_name="__main__")
"""


@pytest.mark.parametrize(
    ("check", "there", "script"),
    [
        ("", "", "manage.py"),
        ("", "scripts", "scripts/manage.py"),
        ("python tools/manage.py test", "tools", "tools/manage.py"),
        ("python manage.py test", "scripts", "manage.py"),  # the project's word counts more
        ("python gone/manage.py test", "scripts", "scripts/manage.py"),
        ("python shop/manage.py test", "shop", "manage.py"),  # … of another project
    ],
)
def test_the_tests_start_as_the_project_starts_them(
    tmp_path: Path, check: str, there: str, script: str
) -> None:
    more = {f"backend/{there}/manage.py": LAUNCHER} if there else {}
    root = project(tmp_path / "p", **more, **{"backend/shop/a/__init__.py": ""})
    if check:
        row = {"name": "t", "command": check, "cwd": "backend"}
        (root / ".llm-gate").mkdir(exist_ok=True)
        (root / ".llm-gate/checks.yaml").write_text(yaml.safe_dump({"checks": [row]}))
    kit = kit_of(root)
    assert f"$(PY) backend/{script} test " in kit.makefile and f"`{script} test`" in kit.name
    if there == "scripts":
        write(root, kit)
        code, out = make(root, "check")
        assert code == 0 and count_tests(out) == (3, 0), out


def test_what_a_django_test_may_import(tmp_path: Path) -> None:
    root = project(tmp_path / "p")
    write(root, kit_of(root))
    names = importable(root, "backend/reviews", ["apps/api"], django="backend", package="reviews")

    def found(line: str) -> str:
        text = f"{line}\n\n\ndef test_f1():\n    assert 0\n"
        return "\n".join(file_problems("test_f1.py", text, Limits(), names=names, feature="f1"))

    assert found("from shop.models import Item") == found("import reviews.models") == ""
    assert "not installed" in found("import apps") and "another service" in found("import server")


@pytest.mark.parametrize(
    ("top", "body", "said"),
    [
        ("from reviews.models import Review", "Review()", "imports reviews.models, which is not"),
        ("", "from reviews.models import Review", ""),
        ("", "from shop.gone import x", ""),
        ("import nowhere", "pass", "cannot be loaded, or no test"),
        ("", "nmae", "mistake of its own: NameError"),
        ("", "'a'.jsn()", "mistake of its own: AttributeError"),
        ("", "pass", "prove nothing"),
    ],
)
def test_which_failures_count(tmp_path: Path, top: str, body: str, said: str) -> None:
    root = project(tmp_path / "p")
    kit = kit_of(root)
    write(root, kit)
    text = f"from django.test import TestCase\n{top}\n\n\nclass T(TestCase):\n    def test_f1(self):\n        {body}\n"
    (root / kit.test_file("f1")).write_text(text)
    _, out = make(root, "acceptance")
    why = run_problem(out, *count_tests(out), kit.package)
    assert bool(why) == bool(said) and said in why, out


def test_pytest_says_the_same_about_an_import_at_the_top() -> None:
    out = "E   ModuleNotFoundError: No module named 'table.show'\n1 error in 0.1s"
    assert "imports table.show, which is not built yet" in run_problem(out, 0, 0, "table")
    assert "no test in it runs" in run_problem(out, 0, 0, "tab")
    failed = out.replace("error", "failed")
    assert run_problem(failed, 0, 1, "table") == ""
    assert how_it_fails(failed, "table") == "table.show is not built yet"
    assert how_it_fails("E   assert 1 == 2", "table") == "what they ask for is not there"


@pytest.mark.parametrize(
    ("line", "down"),
    [
        ('psycopg.OperationalError: connection failed: connection to server at "::1"', True),
        ('django.db.utils.OperationalError: (2002, "Can\'t connect to MySQL server")', True),
        ("kombu.exceptions.OperationalError: [Errno 111] Connection refused", False),
        ("OperationalError: connection refused", False),
        ("sqlite3.OperationalError: unable to open database file", True),
        ("django.core.exceptions.ImproperlyConfigured: Error loading psycopg2 module", True),
        ("django.core.exceptions.ImproperlyConfigured: The SECRET_KEY is empty", False),
        ("Got an error creating the test database: permission denied to create database", True),
        ("Got an error recreating the test database: it is being accessed by other users", True),
        ('Got an error creating the test database: database "test_x" already exists', False),
        ("django.db.utils.OperationalError: no such table: reviews_review", False),
        ('django.db.utils.ProgrammingError: relation "reviews" does not exist', False),
        ("ConnectionRefusedError: [Errno 111] Connection refused", False),
    ],
)
def test_a_database_that_does_not_answer(line: str, down: bool) -> None:
    assert bool(database_problem(f"Traceback\n{line}\n")) == down


# -- INSTALLED_APPS -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (SETTINGS, 'INSTALLED_APPS = [\n    "shop",\n    "reviews",\n]\n'),
        ('INSTALLED_APPS = ["ż", "b"]\n', 'INSTALLED_APPS = ["ż", "b", "reviews"]\n'),
        ("INSTALLED_APPS = ('a',)", "INSTALLED_APPS = ('a', 'reviews',)"),
        ("INSTALLED_APPS = []\n", 'INSTALLED_APPS = ["reviews"]\n'),
        ("INSTALLED_APPS = ()\n", 'INSTALLED_APPS = ("reviews",)\n'),
        (
            "INSTALLED_APPS = [\n  'a',  # one, two\n  'b'  # last\n]\nX = 1\n",
            "INSTALLED_APPS = [\n  'a',  # one, two\n  'b',  # last\n  'reviews',\n]\nX = 1\n",
        ),
        (
            "INSTALLED_APPS = [\r\n  'a',\r\n]\r\n",
            "INSTALLED_APPS = [\r\n  'a',\r\n  'reviews',\r\n]\r\n",
        ),
        ("INSTALLED_APPS: list[str] = ['a']\n", "INSTALLED_APPS: list[str] = ['a', 'reviews']\n"),
        (
            "INSTALLED_APPS = ['a']\nif 'a' in INSTALLED_APPS:\n    X = 1\n",
            "INSTALLED_APPS = ['a', 'reviews']\nif 'a' in INSTALLED_APPS:\n    X = 1\n",
        ),
        ("INSTALLED_APPS = ['reviews.apps.X']\n", "INSTALLED_APPS = ['reviews.apps.X']\n"),
        ("INSTALLED_APPS = find()\n", None),
        ("X = ['a']\n", None),
        ("MINE = ['a']\nINSTALLED_APPS = MINE\n", None),
        ("MINE = ['a']\nINSTALLED_APPS = ['b'] + MINE\n", None),
        ("MINE = ['a']\nINSTALLED_APPS = [*MINE, 'b']\n", None),
        ("INSTALLED_APPS = ['a']\nINSTALLED_APPS = ['b']\n", None),
        ("INSTALLED_APPS = ['a']\nINSTALLED_APPS += ['b']\n", None),
        ("if X:\n    INSTALLED_APPS = ['a']\nelse:\n    INSTALLED_APPS = ['b']\n", None),
        ("INSTALLED_APPS = ['a']\nif X:\n    INSTALLED_APPS.append('b')\n", None),
        ("INSTALLED_APPS = ['a']\nfrom .local import *\n", None),
        ("INSTALLED_APPS = ['a']\nALL = INSTALLED_APPS\n", None),
        ("INSTALLED_APPS = [\n", None),
    ],
)
def test_the_line_in_installed_apps(old: str, new: str | None) -> None:
    got = djangoapp.with_app(old.encode(), "reviews")
    assert got == (None if new is None else new.encode())


def test_the_reason_is_said() -> None:
    said = djangoapp.why_not(b"INSTALLED_APPS = ['a']\nINSTALLED_APPS += ['b']\n", "reviews")
    assert "in another place too" in said and djangoapp.why_not(SETTINGS.encode(), "reviews") == ""


# -- the specification ----------------------------------------------------------------------------

SPEC: dict[str, Any] = {
    "summary": "reviews of products",
    "module": {
        "id": "reviews",
        "path": "backend/reviews",
        "inside": "backend",
        "kind": "backend",
        "stack": "Python, Django",
        "role": "keeps reviews",
    },
    "features": [{"id": "f1", "text": "a review has stars", "acceptance": ["5 are kept"]}],
    "patches": [
        {
            "id": "p1",
            "service": "backend",
            "files": ["backend/config/settings.py"],
            "change": "add reviews to INSTALLED_APPS",
            "reason": "Django finds it only then",
            "installs_app": True,
        }
    ],
}


@pytest.mark.parametrize(
    ("change", "said"),
    [
        ({}, ""),
        ({"path": ""}, ""),
        ({"inside": ""}, "is inside an existing service. If the module is an app of that Django"),
        ({"inside": "shop"}, "no service 'shop' (it has: "),
        ({"path": "apps/reviews"}, "is not in backend/, the folder of backend"),
        ({"path": "backend/shop"}, "is there already"),
        ({"inside": "api", "path": "apps/api/reviews"}, "Only an app of a Django project"),
        ({"inside": "", "path": "apps/api/reviews"}, "is inside an existing service"),
        ({"path": "backend/node_modules/reviews"}, "is in node_modules/: installed packages"),
        ({"path": "backend/.venv/reviews"}, "is in .venv/: installed packages"),
        ({"path": "backend/.hidden/reviews"}, "is in the hidden folder .hidden/"),
        ({"path": "backend/shop/migrations/reviews"}, "is in the migrations of an app"),
        ({"path": "backend/product-reviews"}, "none can be called 'product-reviews'"),
        ({"path": "backend/my reviews"}, "none can be called 'my reviews'"),
        ({"path": "backend/tool/reviews"}, "has a pyproject.toml of its own"),
    ],
)
def test_a_module_inside_a_service(tmp_path: Path, change: dict[str, str], said: str) -> None:
    root = project(tmp_path / "p", **{"backend/tool/pyproject.toml": ""})
    m = inspect_project(root)
    names = git(root, "ls-files").split()
    plan = {**SPEC, "module": {**SPEC["module"], **change}, "patches": []}
    spec = parse_module(plan, m)
    found = "; ".join(module_problems(spec, m, names))
    assert bool(found) == bool(said) and said in found, found
    assert parse_module(spec.as_dict(), m) == spec
    if not change.get("inside", "x"):
        assert "`inside: api`" not in found
    elif not said:
        assert (spec.path, spec.port) == ("backend/reviews", None)
        again = [*names, ".llm-gate/modules/reviews.yaml"]
        assert "was added before" in " ".join(module_problems(spec, m, again))
        hostile = {"command": "x", "owns": ["backend"]}
        spec = parse_module({**SPEC, "generators": [hostile]}, m)
        assert "holds the new module" in " ".join(module_problems(spec, m, names))


def test_the_host_is_the_innermost_service(tmp_path: Path) -> None:
    root = project(tmp_path / "p")
    m, names = inspect_project(root), git(root, "ls-files").split()
    m.services.append(replace(m.services[1], id="tool", path="backend/tool"))
    module = {**SPEC["module"], "path": "backend/tool/reviews"}
    spec = parse_module({**SPEC, "module": module}, m)
    assert "is in the service tool, not in backend itself" in " ".join(
        module_problems(spec, m, names)
    )


@pytest.mark.parametrize(
    ("change", "module", "said"),
    [
        ({}, {}, ""),
        ({"files": ["backend/config/settings.py", "backend/config/x.py"]}, {}, "exactly the one"),
        ({"files": ["backend/config/gone.py"]}, {}, "exactly the one settings file"),
        ({"files": ["backend/requirements.txt"]}, {}, "exactly the one settings file"),
        ({}, {"inside": "", "path": "apps/reviews"}, "only for an app of a Django project"),
    ],
)
def test_which_patch_can_have_installs_app(
    tmp_path: Path, change: dict[str, Any], module: dict[str, str], said: str
) -> None:
    root = project(tmp_path / "p")
    m, names = inspect_project(root), git(root, "ls-files").split()
    plan = {**SPEC, "module": {**SPEC["module"], **module}}
    plan["patches"] = [{**SPEC["patches"][0], **change}]
    found = "; ".join(module_problems(parse_module(plan, m), m, names))
    assert bool(found) == bool(said) and said in found, found
    plan["patches"] = [SPEC["patches"][0], {**SPEC["patches"][0], "id": "p2"}]
    assert "only one can have" in " ".join(module_problems(parse_module(plan, m), m, names))
    with pytest.raises(SpecError, match="must be true or false"):
        parse_module({**plan, "patches": [{**SPEC["patches"][0], "installs_app": "yes"}]}, m)


# -- nothing is written elsewhere -----------------------------------------------------------------


@pytest.mark.parametrize("inside", ["backend", ""])
def test_a_folder_behind_a_link_is_refused(tmp_path: Path, inside: str) -> None:
    root, elsewhere = project(tmp_path / "p"), tmp_path / "elsewhere"
    elsewhere.mkdir()
    base = "backend" if inside else "apps"
    (root / base / "link").symlink_to(elsewhere)
    git(root, "add", "-A")
    git(root, "commit", "-qm", "a link")
    module = {**SPEC["module"], "path": f"{base}/link/reviews", "inside": inside}
    with FakeModel([]) as fake:
        plan = {**SPEC, "module": module, "patches": []}
        code, r = add(fake, root, tmp_path, spec=plan)
    assert code == 2 and f"goes through a link ({base}/link)" in r["error"], r
    assert not list(elsewhere.iterdir())


@pytest.mark.parametrize("link", ["backend/reviews", "backend/reviews/apps.py", "acceptance"])
def test_llm_gate_writes_through_no_link(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, link: str
) -> None:
    """The look at the moment of writing: here the link comes after all the others."""
    root, elsewhere = project(tmp_path / "p"), tmp_path / "elsewhere"
    elsewhere.mkdir()
    real = AddGenerator.stage_judge

    def linked(self: AddGenerator, stage: Any) -> None:
        (self.root / link).parent.mkdir(exist_ok=True)
        (self.root / link).symlink_to(elsewhere / "x")
        real(self, stage)

    monkeypatch.setattr(AddGenerator, "stage_judge", linked)
    with FakeModel([]) as fake:
        code, r = add(fake, root, tmp_path, "--allow-patches", "p1", spec=SPEC)
    assert code == 1 and f"it goes through a link ({link})" in r["error"], r
    assert not list(elsewhere.iterdir()) and not fake.bodies


def test_a_run_looks_at_the_folder_again(tmp_path: Path) -> None:
    """Whoever starts the generator without the command's own look."""
    root = project(tmp_path / "p")
    m = inspect_project(root)
    module = {**SPEC["module"], "path": "backend/node_modules/reviews"}
    spec = parse_module({**SPEC, "module": module}, m)
    with FakeModel([]) as fake, pytest.raises(SetupError, match="is in node_modules/"):
        s = settings_for(fake.url)
        given = (NewConfig(), LadderConfig(), CascadeConfig(), s)
        AddGenerator(root, spec, *given, project=root, branch="add/x", map=m).run()
    assert "add/x" not in git(root, "branch")


@pytest.mark.parametrize("ignored", [True, False])
def test_a_folder_that_holds_something_is_refused(tmp_path: Path, ignored: bool) -> None:
    root = project(tmp_path / "p")
    (root / "backend/reviews").mkdir()
    (root / "backend/reviews" / (".env" if ignored else "a.py")).touch()
    with FakeModel([]) as fake:
        code, r = add(fake, root, tmp_path, "--allow-dirty", spec=SPEC)
    assert code == 2 and "backend/reviews is there already" in r["error"], r


# -- the stage ------------------------------------------------------------------------------------

F1 = "acceptance/reviews/test_f1.py"
TEST = """\
# feature f1
from django.test import TestCase


class F1(TestCase):
    def test_f1_keeps_the_stars(self):
        from reviews.models import Review

        self.assertEqual(Review(5).stars, 5)
"""
TOP = TEST.replace("        from reviews.models import Review\n\n", "").replace(
    "import TestCase\n", "import TestCase\nfrom reviews.models import Review\n"
)
MODEL = """\
from django.db import models


class Review(models.Model):
    def __init__(self, stars):
        self.stars = stars
"""
BUILT = {
    "backend/reviews/models.py": MODEL,
    "backend/reviews/tests/__init__.py": "",
    "backend/reviews/tests/test_unit.py": SHOP,
}
README = {"backend/reviews/README.md": "# reviews\n\n`make -f acceptance/reviews.mk check`\n"}


def script(test: Any, **built: str) -> Any:
    return rules(
        ("You split a job into tasks", reply()),
        (task(F1), test),
        ("Build the features of a new module", files(**{**BUILT, **built})),
        ("Write backend/reviews/README.md", files(**README)),
    )


@pytest.fixture
def stopped_at_build(monkeypatch: pytest.MonkeyPatch) -> None:
    """A run that can be resumed after its judge stage, without the time of a build."""

    def stop(self: AddGenerator, stage: Any) -> None:
        raise StageError("nothing is built here")

    monkeypatch.setattr(AddGenerator, "stage_build", stop)


def shown(root: Path, name: str) -> str:
    return git(root, "show", f"add/reviews:{name}")


def test_an_app_from_start_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    root = project(tmp_path / "p")
    with FakeModel(script(one(F1, TEST), **{"backend/shop/tests.py": "x = 1\n"})) as fake:
        _, r = add(fake, root, tmp_path, "--allow-patches", "p1", spec=SPEC)
        (asked,) = tasks(fake)
        told = "\n".join(str(b["messages"]) for b in fake.bodies)
    assert r["error"] == "", r
    assert "from reviews.models import" in asked and "backend/shop/tests.py" in asked
    assert "the line in INSTALLED_APPS of backend/config/settings.py is there already" in told
    said = capsys.readouterr().err
    assert (
        'llm-gate itself adds "reviews" to INSTALLED_APPS in backend/config/settings.py before '
        "the tests are written\n  approved"
    ) in said
    assert "test written, fails as it should (reviews.models is not built yet)" in said, said
    assert shown(root, "acceptance/reviews.mk").startswith(HEADER)
    assert shown(root, "backend/config/settings.py") == SETTINGS.replace("]", '    "reviews",\n]')
    assert shown(root, "backend/reviews/models.py") == MODEL and "class ReviewsConfig" in shown(
        root, "backend/reviews/apps.py"
    )
    assert r["patches"][0]["status"] == "applied"
    # The rest of the service is as closed as every other.
    assert [c for c in r["refused"] if c["target"].endswith("shop/tests.py")], r["refused"]
    assert shown(root, "backend/shop/tests.py") == SHOP
    # It came with the judge, whose tests were proven with it.
    log = git(root, "log", "--format=%s", "add/reviews", "--", "backend/config/settings.py")
    assert log.splitlines()[0].endswith(": judge"), log


def test_a_patch_without_a_yes_is_not_made(tmp_path: Path) -> None:
    root = project(tmp_path / "p")
    with FakeModel(script(one(F1, TEST))) as fake:
        code, r = add(fake, root, tmp_path, spec=SPEC)
    assert code == 1 and "isn't in an application in INSTALLED_APPS" in r["error"], r
    assert any("was not added to INSTALLED_APPS: no approved change" in n for n in r["notices"])
    tree = Path(r["branch"]["worktree"])
    assert (tree / "backend/config/settings.py").read_text() == SETTINGS


def test_words_alone_are_no_order_to_write(tmp_path: Path) -> None:
    root = project(tmp_path / "p")
    words = (
        "add reviews to INSTALLED_APPS",
        "do not touch INSTALLED_APPS; include reviews.urls",
        "add rest_framework to INSTALLED_APPS, the app needs it",
    )
    one_patch = SPEC["patches"][0]
    patches = [
        {**copy.deepcopy(one_patch), "id": f"p{n}", "change": change, "installs_app": False}
        for n, change in enumerate(words)
    ]
    with FakeModel(script(one(F1, "x = 1\n"))) as fake:
        given = ("--allow-patches", "p0,p1,p2")
        _, r = add(fake, root, tmp_path, *given, spec={**SPEC, "patches": patches})
    assert r["error"].startswith("judge:"), r
    assert any("no approved change has `installs_app`" in n for n in r["notices"]), r["notices"]
    tree = Path(r["branch"]["worktree"])
    assert (tree / "backend/config/settings.py").read_text() == SETTINGS


def test_a_list_that_is_put_together_is_left_to_the_builders(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    settings = SETTINGS + "INSTALLED_APPS += []\n"
    root = project(tmp_path / "p", **{"backend/config/settings.py": settings})
    with FakeModel(script(one(F1, "x = 1\n"))) as fake:
        _, r = add(fake, root, tmp_path, "--allow-patches", "p1", spec=SPEC)
    assert "llm-gate cannot safely add 'reviews' to INSTALLED_APPS" in capsys.readouterr().err
    assert any("cannot be done safely (it uses or changes" in n for n in r["notices"]), r
    tree = Path(r["branch"]["worktree"])
    assert (tree / "backend/config/settings.py").read_text() == settings


def edit_plan(tree: Path, old: str, new: str) -> None:
    spec = tree / ".llm-gate/modules/reviews.yaml"
    assert old in spec.read_text()
    spec.write_text(spec.read_text().replace(old, new))


@pytest.mark.usefixtures("stopped_at_build")
@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("add reviews to INSTALLED_APPS", "add it to INSTALLED_APPS"),
        ("installs_app: true", "installs_app: false"),  # the same words
        ("", ""),  # the same patch, and the person's yes is gone
    ],
)
def test_a_yes_that_is_taken_back(tmp_path: Path, old: str, new: str) -> None:
    root = project(tmp_path / "p")
    with FakeModel(script(one(F1, "x = 1\n"))) as fake:
        _, r = add(fake, root, tmp_path, "--allow-patches", "p1", spec=SPEC)
        assert r["error"].startswith("judge:"), r
        tree = Path(r["branch"]["worktree"])
        settings = tree / "backend/config/settings.py"
        assert '"reviews"' in settings.read_text()
        if old:
            edit_plan(tree, old, new)
        else:
            (state,) = (root / ".git/worktrees").glob("*/llm-gate/add.json")
            said = json.loads(state.read_text())
            said["patches"][0]["approved"] = said["words"][0]["approved"] = False
            state.write_text(json.dumps(said))
        fake.script = script(one(F1, TEST))
        _, r = add(fake, root, tmp_path, "--resume", answers=["no"] if old else None)
        assert r["error"].startswith("build:") and settings.read_text() == SETTINGS, r


def test_the_way_on_has_the_rules_of_the_person_and_looks_at_the_plan_again(
    tmp_path: Path,
) -> None:
    root = project(tmp_path / "p")
    rules_given = ("bash:make it", "bash:tool --token=abcdefghijkl")
    flags = [x for r in rules_given for x in ("--allow", r)]
    with FakeModel(script(one(F1, "x = 1\n"))) as fake:
        _, r = add(fake, root, tmp_path, "--allow-patches", "p1", *flags, spec=SPEC)
        head = f"llm-gate add {root} --resume --branch add/reviews --spec {tmp_path / 'spec.yaml'}"
        head += " --allow 'bash:make it'"
        assert r["resume"] == f"{head}  # and the --allow with a secret in it", r
        edit_plan(Path(r["branch"]["worktree"]), "- backend/config/settings.py", "- backend/x.py")
        code, r = add(fake, root, tmp_path, "--resume")
    assert code == 2 and "exactly the one settings file" in r["error"], r


def test_after_the_judge_only_the_patch_of_the_line_is_fixed(tmp_path: Path) -> None:
    root = project(tmp_path / "p")
    other = {
        **copy.deepcopy(SPEC["patches"][0]),
        "id": "p2",
        "change": "set the page size",
        "installs_app": False,
    }
    plan = {**SPEC, "patches": [*SPEC["patches"], other]}
    red = {"backend/reviews/tests/test_unit.py": SHOP.replace("pass", "assert 0")}
    with FakeModel(script(one(F1, TEST), **red)) as fake:
        _, r = add(fake, root, tmp_path, "--allow-patches", "p1,p2", spec=plan)
        assert r["error"].startswith("build:"), r
        tree = Path(r["branch"]["worktree"])
        edited = tree / ".llm-gate/modules/reviews.yaml"
        before = edited.read_text()
        for old, new in (
            ("add reviews to", "add it to"),
            ("installs_app: true", "installs_app: false"),
        ):
            edit_plan(tree, old, new)
            code, r = add(fake, root, tmp_path, "--resume")
            assert code == 2 and "the approved patch p1 was changed" in r["error"], r
            edited.write_text(before)
        edit_plan(tree, "set the page size", "set another page size")  # it only shares the file
        code, r = add(fake, root, tmp_path, "--resume", answers=["no"])
    assert code == 1 and r["error"].startswith("build:"), r  # it went on, and is red as before


@pytest.mark.usefixtures("judge_only")
def test_no_model_is_asked_without_a_database(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = project(tmp_path / "p")
    monkeypatch.setenv("NO_TEST_DATABASE", "1")
    with FakeModel(script(one(F1, TEST))) as fake:
        code, r = add(fake, root, tmp_path, "--allow-patches", "p1", spec=SPEC)
        assert code == 1 and not fake.bodies, r
        assert "Connection refused" in r["error"] and "Start the database" in r["error"]
        assert (Path(r["branch"]["worktree"]) / "backend/config/settings.py").exists()
        monkeypatch.delenv("NO_TEST_DATABASE")
        _, r = add(fake, root, tmp_path, "--resume")
    assert r["error"] == "", r


def test_a_project_that_does_not_load_is_said_at_once(tmp_path: Path) -> None:
    """And no password of an address in what it prints reaches anybody."""
    more = "import sys\nif 'check' not in sys.argv[0:0] and 'llm_gate' in str(sys.argv):\n"
    more += (
        "    raise ValueError('cannot use postgres://u:pw@db/x, nor key ' + 'made-up-value-1')\n"
    )
    root = project(tmp_path / "p", **{"backend/config/settings.py": SETTINGS + more})
    (root / ".env").write_text("API_SECRET=made-up-value-1\n")
    with FakeModel(script(one(F1, TEST))) as fake:
        code, r = add(fake, root, tmp_path, "--allow-patches", "p1", spec=SPEC)
        assert code == 1 and not fake.bodies, r
    assert "No model was asked" in r["error"] and "postgres://u:[REDACTED]@db/x" in r["error"]
    (state,) = (root / ".git/worktrees").glob("*/llm-gate/add.json")
    for text in (json.dumps(r), state.read_text()):
        assert "u:pw@" not in text and "made-up-value-1" not in text


@pytest.mark.parametrize(
    ("databases", "said"),
    [
        ("{'default': {'NAME': 'shop', 'TEST': {'NAME': 'shop'}}}", "would be 'shop', which is"),
        (
            "{'default': {'NAME': 'a'}, 'old': {'NAME': 'test_a'}}",
            "the test database of 'default' would be 'test_a', which is the real database of 'old'",
        ),
        ("{'default': {'NAME': 7, 'TEST': {}}}", ""),  # not known, and no name was chosen
        ("{'default': {'NAME': 'a', 'TEST': {'NAME': 'b'}}}", ""),
        ("{'default': {'NAME': 'a'}, 'r': {'NAME': 'a', 'TEST': {'MIRROR': 'default'}}}", ""),
        ("{'default': {'NAME': 'a', 'TEST': {'NAME': ':memory:'}}}", ""),
    ],
)
def test_no_test_runs_on_a_real_database(tmp_path: Path, databases: str, said: str) -> None:
    text = f"{SETTINGS}DATABASES = {databases}\n"
    root = project(tmp_path / "p", **{"backend/config/settings.py": text})
    write(root, kit_of(root))
    (root / "backend/reviews/tests.py").write_text(SHOP)
    for target in ("smoke", "unit", "acceptance", "check"):
        code, out = make(root, target)
        assert (said in out and code != 0 and "Found" not in out) if said else code == 0, out


def test_a_test_name_that_django_cannot_tell(tmp_path: Path) -> None:
    text = SETTINGS + "DATABASES = {'default': {'NAME': 'a', 'TEST': {'NAME': 'b'}}}\n"
    root = project(tmp_path / "p", **{"backend/config/settings.py": text})
    write(root, kit_of(root))
    db = root / ".venv/lib/python3.12/site-packages/django/db/__init__.py"
    db.write_text(db.read_text().replace("_get_test_db_name=", "gone="))
    code, out = make(root, "smoke")
    assert code != 0 and "is not known, and DATABASES['default']['TEST']['NAME'] is set" in out


def test_a_real_test_database_stops_the_run(tmp_path: Path) -> None:
    text = SETTINGS + "DATABASES = {'default': {'NAME': 'shop', 'TEST': {'NAME': 'shop'}}}\n"
    root = project(tmp_path / "p", **{"backend/config/settings.py": text})
    with FakeModel(script(one(F1, TEST))) as fake:
        code, r = add(fake, root, tmp_path, "--allow-patches", "p1", spec=SPEC)
    assert code == 1 and not fake.bodies, r
    assert "which is the real database of 'default'" in r["error"], r
    assert "Change that in the settings, commit it and start again" in r["error"]


def test_what_prepares_a_class_is_named(tmp_path: Path) -> None:
    root = project(tmp_path / "p")
    kit = kit_of(root)
    write(root, kit)
    text = TEST.replace(
        "def test_f1_keeps_the_stars(self)", "@classmethod\n    def setUpClass(cls)"
    )
    text = text.replace("self.assertEqual", "cls().assertEqual")
    (root / kit.test_file("f1")).write_text(text + "\n    def test_f1(self):\n        pass\n")
    _, out = make(root, "acceptance")
    why = run_problem(out, *count_tests(out), kit.package)
    assert "setUpTestData" in why and "needs reviews.models, which is not built yet" in why, out
    assert "cannot be loaded" not in why


def test_what_is_wrong_with_a_django_test_goes_back_with_the_reason(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    root, inside = project(tmp_path / "p"), "from reviews.models import Review\n"
    database = TEST.replace(
        inside,
        "import sqlite3\n        raise sqlite3.OperationalError('unable to open database file')\n",
    )
    secret = TEST.replace(inside, "print('postgres://u:pw@db/x')\n")
    names = {fid: F1.replace("f1", fid) for fid in ("f1", "f2", "f3")}
    good = {fid: TEST.replace("f1", fid) for fid in names}
    writers = {
        "f1": in_turn(one(names["f1"], TOP), one(names["f1"], good["f1"])),
        "f2": in_turn(one(names["f2"], database.replace("f1", "f2")), one(names["f2"], good["f2"])),
        "f3": one(names["f3"], secret.replace("f1", "f3")),
    }
    rows = [{"id": fid, "text": "has stars", "acceptance": ["5 are kept"]} for fid in names]
    spec = {**SPEC, "features": rows}
    with FakeModel(rules(*((task(names[fid]), w) for fid, w in writers.items()))) as fake:
        code, r = add(fake, root, tmp_path, "--allow-patches", "p1", spec=spec)
        asked = tasks(fake)
    said = capsys.readouterr().err
    assert code == 1 and len(asked) == 6, r
    tree = Path(r["branch"]["worktree"])
    for fid in ("f1", "f2"):  # mended, and taken
        assert (tree / names[fid]).read_text() == good[fid]
        assert f"feature {fid}" not in r["error"], r
    assert "it imports reviews.models, which is not built yet, outside of its tests" in asked[1]
    assert f"not good yet: {F1}: it cannot be" in said
    assert "the test database did not answer this test: sqlite3.Operational" in asked[3]
    # No password that a dropped test prints is shown.
    assert "mistake of its own: NameError" in r["error"]
    assert "postgres://u:[REDACTED]@db/x" in r["error"]
    (state,) = (root / ".git/worktrees").glob("*/llm-gate/add.json")
    for shown_text in (json.dumps(r), state.read_text(), said, asked[5]):
        assert "u:pw@" not in shown_text


PYTEST = '#!/bin/sh\necho "in $(basename $PWD)"\nexit $(cat ../code)\n'


@pytest.mark.parametrize("folder", ["", "backend/"])
def test_the_checks_of_the_service_where_the_project_has_none(
    tmp_path: Path, folder: str, request: pytest.FixtureRequest
) -> None:
    """Its own `.venv/bin/pytest` needs no more permission than one at the root does."""
    if not folder:  # a check in a folder of its own is followed to the end of the run
        request.getfixturevalue("judge_only")
    own = {
        "Makefile": "all:\n\ttrue\n",
        f"{folder}pyproject.toml": "[tool.pytest.ini_options]\n",
        f"{folder}tests/test_a.py": SHOP,
        "code": "3\n",
    }
    root = project(tmp_path / "p", **own)
    stand_in(root / "backend")
    tool = root / folder / ".venv/bin/pytest"
    tool.write_text(PYTEST if folder else PYTEST.replace("../code", "code"))
    tool.chmod(0o755)
    with FakeModel(script(one(F1, TEST))) as fake:
        code, r = add(fake, root, tmp_path, "--allow-patches", "p1", spec=SPEC)
        where = " (in backend/)" if folder else ""
        assert code == 1 and f"`.venv/bin/pytest -q{where}`: fail\nin " in r["error"], r
        assert not folder or "in backend" in r["error"].splitlines()[-1]
        (root / "code").write_text("0\n")
        git(root, "commit", "-qam", "green")
        _, r = add(fake, root, tmp_path, "--allow-patches", "p1", spec=SPEC)
    assert r["error"] == "", r
    checks = yaml.safe_load(shown(root, ".llm-gate/checks.yaml"))["checks"]
    assert checks[0].get("cwd", "") == folder.strip("/"), checks


def test_a_check_in_a_folder(tmp_path: Path) -> None:
    root = tmp_path / "p"
    (root / "sub/.venv/bin").mkdir(parents=True)
    (root / ".llm-gate").mkdir()
    tool = root / "sub/.venv/bin/pytest"
    tool.write_text("#!/bin/sh\nbasename $PWD\n")
    tool.chmod(0o755)
    shutil.copytree(root / "sub/.venv", root / "other/.venv")
    (root / "link").symlink_to(root / "sub")
    policy = Policy.load(root, {"allow": {"bash": ["pytest"]}}, tmp_path / "none.yaml")

    def ran(command: str, cwd: str) -> tuple[str, str]:
        r = run_check(Check("c", command, 9, cwd), root, policy)
        return r.status, r.output

    assert ran(".venv/bin/pytest", "sub") == ("pass", "sub")
    assert ran("../other/.venv/bin/pytest", "sub")[0] == "refused"
    assert ran("sub/.venv/bin/pytest", "")[0] == "refused"  # as before
    assert ran(".venv/bin/pytest; touch x", "sub")[0] == "refused"
    assert ran(".venv/bin/pytest", "link")[0] == ran(".venv/bin/pytest", "gone")[0] == "error"
    tool.unlink()
    for bad in ("../x", "/etc", "3"):
        (root / ".llm-gate/checks.yaml").write_text(f"checks: [{{command: a, cwd: {bad}}}]\n")
        with pytest.raises(ChecksError, match="cwd must be a folder of the project"):
            discover(root)


# -- what a stopped run says ----------------------------------------------------------------------


def test_a_stopped_run_keeps_its_reasons(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = project(tmp_path / "p")
    real = AddGenerator.drop_test

    def stop(self: AddGenerator, *args: Any) -> None:
        real(self, *args)
        raise KeyboardInterrupt

    monkeypatch.setattr(AddGenerator, "drop_test", stop)
    with FakeModel(script(one(F1, TEST.replace("def test_f1", "def test_x")))) as fake:
        code, r = add(fake, root, tmp_path, "--allow-patches", "p1", spec=SPEC)
    assert (code, r["status"]) == (130, "interrupted")
    why = "breaks the rules: - the name of the test 'test_x_keeps_the_stars' has no `f1` in it"
    assert any(n.startswith("dropped (kept as ") and "has no `f1`" in n for n in r["notices"]), r
    assert f"judge: {F1} is dropped: {F1} {why}" in capsys.readouterr().err
    (state,) = (root / ".git/worktrees").glob("*/llm-gate/add.json")
    assert json.loads(state.read_text())["notices"] == r["notices"]

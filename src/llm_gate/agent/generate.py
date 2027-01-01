# SPDX-License-Identifier: AGPL-3.0-or-later
"""Building a new project from its specification (``llm-gate new``). See
docs/NEW-PROJECT.md.

No templates: the setup commands the person approved create the services with
each stack's own project generator, and agents write the rest. The judge comes
first and is not theirs to change. Six stages, one commit each in the *new*
repository (never pushed); ``--resume`` goes on after the last one:

1. **init** — the repository and the specification.
2. **setup** — the approved commands (:mod:`.setup_run`).
3. **judge** — cascades write ``make check``, smoke tests, the contracts and
   acceptance tests, one after the other (:func:`judge_steps`); :func:`judge_gate`
   takes them only when the smoke tests ran and are green and the acceptance
   tests ran and are red.
4. **build** — a ladder (:mod:`.ladder`) builds the features. It may not touch
   the contracts, the acceptance tests, the lock files or the root Makefile.
5. **accept** — the acceptance tests become checks; what is red gets one more
   ladder. With ``new.repair_tests`` (off by default) a judge of its own then
   looks once whether a failing test contradicts the specification
   (:meth:`Generator.dispute`, :mod:`.testguard`).
6. **docs** — README and AGENTS.md, then every check once more.
"""

from __future__ import annotations

import ast
import hashlib
import io
import itertools
import json
import math
import os
import re
import secrets
import shlex
import shutil
import subprocess
import threading
import time
import tokenize
from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from llm_gate.agent import contained, plainfile, plainyaml, privacy_registry, setup_env
from llm_gate.agent import recipes as rec
from llm_gate.agent.artifacts import (
    MANIFESTS,
    UV_LOCK,
    ignore_files,
    npm_unlocked,
    uv_packages,
    without_compiled,
)
from llm_gate.agent.cascade import (
    CASCADE_EXIT,
    RAN_OUT,
    Cascade,
    CascadeConfig,
    LocalWorker,
    Parent,
    _diff_lines,
    apply_diff,
    classify_project,
    cloud_allowed,
)
from llm_gate.agent.checks import (
    _MAKE_TARGET,
    CHECKS_FILE,
    DEFAULT_TIMEOUT_S,
    Check,
    CheckResult,
    ChecksError,
    discover,
    run_checks,
)
from llm_gate.agent.copyacts import acts_on_copy
from llm_gate.agent.docsclaims import doubtful_counts, false_claims
from llm_gate.agent.headless import SetupError
from llm_gate.agent.judgekit import _JS_KINDS, Facts, page_taken, runner_names
from llm_gate.agent.ladder import Ladder, LadderConfig, Rules, Task, _plain
from llm_gate.agent.pagewide import too_wide_words, wide_queries
from llm_gate.agent.permissions import Policy, merge_by_rule, parse_rule, path_matches
from llm_gate.agent.replayed import Replayed
from llm_gate.agent.settings import Settings, user_permissions_file
from llm_gate.agent.setup_run import (
    INSTALLERS,
    Runner,
    SetupConfig,
    dependency_dirs,
    drop_nested_repos,
    run_offline,
    run_setup,
    run_step,
    stale_sources,
    through_links,
)
from llm_gate.agent.spec import SPEC_FILE, ProjectSpec, Service, decided, needs_all
from llm_gate.agent.supervisor import Supervisor
from llm_gate.agent.testguard import (
    WRONG_TEST_FORM,
    Change,
    failing_tests,
    used_by,
    verdicts,
    weakened,
)
from llm_gate.agent.topics import INTERVIEWS
from llm_gate.agent.trace import LEVELS
from llm_gate.agent.treerun import passed_in_files
from llm_gate.agent.workspace import (
    _GIT_ID,
    WorkspaceError,
    Worktree,
    git,
    snapshot,
    tree_diff,
)
from llm_gate.knowledge.secrets import redact
from llm_gate.limits import amount, count

STAGES = ("init", "setup", "judge", "build", "accept", "docs")
RESULT_VERSION = 1
#: Version of the generator's JSON result (docs/NEW-PROJECT.md §6 lists its stable fields).
NEW_SCHEMA = 1
_TRAILER = "llm-gate-stage"
_CHECK_TIMEOUT_S = 900
#: Characters of a test run that are read for its counts.
_GATE_OUTPUT = 200_000
_USABLE = ("ok", "unreviewed")
_MEND = "the whole judge"
_CONTRACTS = "the contracts"
#: Characters of a worker's last reply, and of each failing check, in the result.
_FOUND_CHARS = 1500
#: Claims about tests that nobody judged, each with a notice of its own.
_UNHEARD = 10
_THROWN_CHARS = 12_000  # of a refused correction that its judge sees again
#: Who may correct a wrong acceptance test (``new.repair_tests``).
REPAIRS = ("off", "local", "supervised")
_DISPUTE = "the disputed tests"
#: Does a page get a list of its names and a test kit (``new.page_kit``, :mod:`.pagejobs`)?
PAGE_KITS = ("off", "auto")
#: Changed lines of one correction, added and removed.
_REPAIR_LINES = 60  # of a correction for one test, and …
_REPAIR_MORE = 30  # … this many more for each other test it is for
#: In the commit of a correction: who allowed it.
_REPAIR_TRAILER = "llm-gate-repair"
#: In a kept change (:meth:`Generator.keep_failed`) that no builder is shown. A local one
#: could copy it into a change that no longer says so, and Claude may see that one.
_TUNED = "A model with private_weights worked on it: it is for you, and no builder is shown it."
_FORMAT_LOCK = threading.Lock()  # of ``Stage.format``: the tasks of a ladder run side by side
_KEPT_CHARS = 12_000  # of such a change, for the next try

LOCKFILES = (
    ("uv.lock", "poetry.lock", "Pipfile.lock", "pdm.lock", "requirements.lock")
    + ("package-lock.json", "npm-shrinkwrap.json", "pnpm-lock.yaml", "yarn.lock")
    + ("bun.lock", "bun.lockb", "Cargo.lock", "go.sum", "Gemfile.lock", "composer.lock")
    + ("gradle.lockfile", "packages.lock.json", "pubspec.lock")
)

GITIGNORE = """\
# written by llm-gate new
.venv/
node_modules/
__pycache__/
.pytest_cache/
.mypy_cache/
.ruff_cache/
target/
dist/
.next/
.nuxt/
.svelte-kit/
.gradle/
*.egg-info/
*.tsbuildinfo
*.class
*.o
coverage/
.coverage
.env
.env.local
*.sqlite3
*.db
*.log
"""


def repair_mode(value: Any) -> str:
    """``off`` without quotes is ``false`` in YAML."""
    mode = "off" if value is False else value
    if mode not in REPAIRS:
        raise ValueError(f"new.repair_tests: {value!r} is not one of {', '.join(REPAIRS)}")
    return str(mode)


def page_kit_mode(value: Any) -> str:
    """``off`` without quotes is ``false`` in YAML."""
    mode = "off" if value is False else value
    if mode not in PAGE_KITS:
        raise ValueError(f"new.page_kit: {value!r} is not one of {', '.join(PAGE_KITS)}")
    return str(mode)


def interview_mode(value: Any) -> str:
    if value not in INTERVIEWS:
        raise ValueError(f"new.interview: {value!r} is not one of {', '.join(INTERVIEWS)}")
    return str(value)


def _flag(value: Any, where: str) -> bool:
    if value is True or value is False:
        return bool(value)
    raise ValueError(f"{where} is true or false, not {value!r}")


@dataclass
class NewConfig:
    max_turns: int = 12
    max_time_s: float = 21600.0
    max_supervisor_calls: int = 12
    judge_rounds: int = 3
    judge_base_s: float = 1800.0
    judge_feature_s: float = 900.0
    judge_test_lines: int = 120
    judge_tests: int = 6
    judge_review: bool = True
    judge_review_s: float = 300.0
    accept_repairs: int = 1
    service_repair_s: float = 900.0
    neighbour_test_s: float = DEFAULT_TIMEOUT_S
    repair_tests: str = "off"
    repair_max_tests: int = 3
    repair_max_lines: int = 150
    page_kit: str = "off"
    interview: str = "adaptive"
    setup: SetupConfig = field(default_factory=SetupConfig)

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None) -> NewConfig:
        c = dict(cfg or {})
        return cls(
            max_turns=max(1, count(c.get("max_turns", cls.max_turns), "new.max_turns")),
            max_time_s=amount(c.get("max_time_s", cls.max_time_s), "new.max_time_s"),
            max_supervisor_calls=count(
                c.get("max_supervisor_calls", cls.max_supervisor_calls), "new.max_supervisor_calls"
            ),
            judge_rounds=max(1, count(c.get("judge_rounds", cls.judge_rounds), "new.judge_rounds")),
            judge_base_s=amount(c.get("judge_base_s", cls.judge_base_s), "new.judge_base_s"),
            judge_feature_s=amount(
                c.get("judge_feature_s", cls.judge_feature_s), "new.judge_feature_s"
            ),
            judge_test_lines=max(
                1, count(c.get("judge_test_lines", cls.judge_test_lines), "new.judge_test_lines")
            ),
            judge_tests=max(1, count(c.get("judge_tests", cls.judge_tests), "new.judge_tests")),
            judge_review=_flag(c.get("judge_review", cls.judge_review), "new.judge_review"),
            judge_review_s=amount(
                c.get("judge_review_s", cls.judge_review_s), "new.judge_review_s"
            ),
            accept_repairs=count(c.get("accept_repairs", cls.accept_repairs), "new.accept_repairs"),
            service_repair_s=amount(
                c.get("service_repair_s", cls.service_repair_s), "new.service_repair_s"
            ),
            neighbour_test_s=amount(
                c.get("neighbour_test_s", cls.neighbour_test_s), "new.neighbour_test_s"
            ),
            repair_tests=repair_mode(c.get("repair_tests", cls.repair_tests)),
            repair_max_tests=count(
                c.get("repair_max_tests", cls.repair_max_tests), "new.repair_max_tests"
            ),
            repair_max_lines=count(
                c.get("repair_max_lines", cls.repair_max_lines), "new.repair_max_lines"
            ),
            page_kit=page_kit_mode(c.get("page_kit", cls.page_kit)),
            interview=interview_mode(c.get("interview", cls.interview)),
            setup=SetupConfig.from_config(c.get("setup")),
        )


class StageError(Exception):
    """A stage could not be finished. What earlier stages did is committed."""


# -- did tests run? --------------------------------------------------------------------------

_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_COUNT = re.compile(r"(\d+) (passed|failed)\b")
# node --test: "# pass 3" (tap) or "ℹ pass 3" (spec, the default of newer
# versions); to Unicode, and so to \w, that sign is a letter.
_TAP = re.compile(r"^[\Wℹ]*(pass|fail) (\d+)$")
_FILES = re.compile(r"^\W*(Test Files|Test Suites|Snapshots)\b")
# vitest, for a file with a red test: "❯ a.test.ts (3 tests | 1 failed) 7ms". Its summary has them.
_IN_FILE = re.compile(r"\(\d+ tests?(?: \| \d+ [^()|]+)+\)")
_UNITTEST = re.compile(r"^Ran (\d+) tests? in", re.MULTILINE)
_UNITTEST_BAD = re.compile(r"\b(?:failures|errors)=(\d+)")


def count_tests(output: str) -> tuple[int, int]:
    """(passed, failed) tests from the runners' own summaries: pytest, vitest,
    jest, playwright, cargo, ``go test -v``, ``node --test``, unittest. A runner
    not known here counts nothing, so its result is not believed."""
    text = _ANSI.sub("", output)
    passed = failed = 0
    for line in text.splitlines():
        if _FILES.search(line):
            continue
        for n, word in _COUNT.findall(_IN_FILE.sub("", line)):
            passed += int(n) if word == "passed" else 0
            failed += int(n) if word == "failed" else 0
        if m := _TAP.match(line):
            passed += int(m[2]) if m[1] == "pass" else 0
            failed += int(m[2]) if m[1] == "fail" else 0
        passed += line.lstrip().startswith("--- PASS:")
        failed += line.lstrip().startswith("--- FAIL:")
    if "_FailedTest" not in text:  # a module that could not be imported ran nothing
        ran = sum(int(n) for n in _UNITTEST.findall(text))
        bad = sum(int(n) for n in _UNITTEST_BAD.findall(text)) if ran else 0
        passed, failed = passed + max(0, ran - bad), failed + bad
    return passed, failed


@dataclass(frozen=True)
class Place:
    """Where a judge is: its makefile, its acceptance tests, and what its checks are
    called. A module of an existing project has one of its own (:mod:`.addmodule`)."""

    makefile: str = "Makefile"
    tests: str = "acceptance"
    make: str = "make"
    label: str = ""  # behind the names of the checks

    def _check(self, target: str) -> Check:
        name = f"{self.label}-{target}" if self.label else target
        return Check(name, f"{self.make} {target}", _CHECK_TIMEOUT_S)

    @property
    def smoke(self) -> Check:
        return self._check("smoke")

    @property
    def check(self) -> Check:
        return self._check("check")

    @property
    def acceptance(self) -> Check:
        return self._check("acceptance")

    @property
    def format(self) -> str:
        return f"{self.make} format"

    def all(self) -> list[Check]:
        return [self.check, self.smoke, self.acceptance]


ROOT_PLACE = Place()
#: The targets of a new project that are not its judge's (`make run`), where llm-gate wrote the
#: root Makefile, which hands them on. The builders write it (:mod:`.newjudge`).
PROJECT_MK = "project.mk"
SMOKE, CHECK, ACCEPTANCE = ROOT_PLACE.smoke, ROOT_PLACE.check, ROOT_PLACE.acceptance
FORMAT = ROOT_PLACE.format
_FORMAT_TIMEOUT_S = 300.0
_CHECK_RED = "must be green before the features are built:"
#: What a generated project's own rules allow: prefixes, like every rule. They
#: lift no deny. No ``make *``: later targets (a deployment) are not meant.
PROJECT_RULES = (
    SMOKE.command,
    ACCEPTANCE.command,
    FORMAT,
    "make format-check",
    "python --version",
    *(f"python -m {tool} --version" for tool in ("ruff", "black", "mypy", "flake8", "pytest")),
    "python -m ruff check",
    "python -m ruff format --check",
    "python -m ruff format --diff",
    "python -m black --check",
    "python -m black --diff",
)


def contract_problems(root: Path, spec: ProjectSpec) -> list[str]:
    """The contracts that are missing, empty or cannot be parsed."""
    out = []
    for c in spec.contracts:
        p = root / c.path
        if not plainfile.text(root, c.path).strip():
            out.append(f"the contract {c.path} is missing or empty")
        elif p.suffix in (".yaml", ".yml", ".json"):
            try:
                text = plainfile.read_text(root, c.path)
                json.loads(text) if p.suffix == ".json" else yaml.safe_load(text)
            except (yaml.YAMLError, ValueError) as exc:  # ValueError: JSON, UTF-8, a date
                out.append(f"the contract {c.path} cannot be read: {str(exc)[:300]}")
    return out


def unnamed_features(spec: ProjectSpec, tests: str) -> list[str]:
    return [
        f"no acceptance test names the feature {f.id} (put the id into the test's name)"
        for f in spec.features
        if not re.search(rf"(?<![A-Za-z0-9]){re.escape(f.id)}(?![A-Za-z0-9])", tests)
    ]


_TEST_FILE = re.compile(
    r"(?:^|/)(?:test_[^/]*\.py|accept_[^/]*|[^/]*(?:_test|[.-](?:test|spec))\.\w+)$"
    r"|(?:^|/)(?:tests?|__tests__|acceptance|e2e)/[^/]*\.(?:py|[cm]?[jt]sx?|go|rs|dart)$"
)


def tests_naming(root: Path, spec: ProjectSpec, fid: str, but: str = "") -> list[str]:
    """The test files anywhere in the project that name a feature, for whoever looks for its
    test in the wrong place. ``but``: the folder where it was looked for already."""
    one = replace(spec, features=[f for f in spec.features if f.id == fid])
    r = git(root, "ls-files", "-coz", "--exclude-standard", check=False)
    out = []
    for n in sorted(set(r.stdout.split("\0"))):
        p = root / n
        if not n or (but and n.startswith(f"{but}/")) or not _TEST_FILE.search(n):
            continue
        read = plainfile.is_file(root, n)
        text = plainfile.text(root, n, limit=1_000_000)
        if read and not unnamed_features(one, f"{p.name}\n{text}"):
            out.append(n)
    return out[:3]


_RUNNERS = r"(?:pytest|vitest|jest|mocha|playwright|@playwright/test)"
#: What says that no test ran because its file or the test runner is not there. A test that
#: names a file of the product in such a line is as red as it should be.
_NOT_THERE = re.compile(
    rf"(?:^|[\s/'\"‘]){_RUNNERS}['\"’]?: (?:command )?not found"
    rf"|(?:^|[\s/'\"‘]){_RUNNERS}['\"’]?: No such file or directory"
    rf"|No module named '?{_RUNNERS}\b"
    rf"|Cannot find (?:module|package) '(?:{_RUNNERS}|@testing-library/[\w-]+)'"
    r"|Cannot find module '[^']*/acceptance/[^']*'"
    r"|Could not find '[^']*acceptance/[^']*'"
    r"|(?:can't open file|file or directory not found:) '?\S*acceptance/\S*"
    r"|No test files found",
    re.MULTILINE,
)


def not_there(output: str) -> list[str]:
    """The lines of a test run that name a missing test file or runner."""
    lines = (x.strip()[:300] for x in output.splitlines() if _NOT_THERE.search(x))
    return list(dict.fromkeys(lines))[:5]


def judge_gate(
    root: Path,
    spec: ProjectSpec,
    run: Callable[[list[Check]], list[CheckResult]],
    place: Place = ROOT_PLACE,
) -> list[str]:
    """What is wrong with the judge, before anything is built; ``[]`` = good."""
    text = plainfile.text(root, place.makefile)
    targets = set(_MAKE_TARGET.findall(text))
    if gone := [t for t in ("check", "smoke", "acceptance") if t not in targets]:
        which = "the root Makefile" if place is ROOT_PLACE else place.makefile
        return [f"{which} has no target {', '.join(gone)}"]
    out = contract_problems(root, spec)
    tests = "\n".join(
        plainfile.text(root, p, limit=1_000_000)
        for p in sorted((root / place.tests).rglob("*"))
        if "__pycache__" not in p.parts
    )
    if not tests.strip() and place is not ROOT_PLACE:
        return [*out, f"the folder {place.tests}/ holds no acceptance test"]
    if not tests.strip():
        # A worker that puts them into a service's folder is told where, not what to name.
        there = sorted(
            f"{p.relative_to(root)}/"
            for p in root.glob("*/acceptance")
            if p.is_dir() and not p.is_symlink()
        )
        found = f" (move the tests found in {', '.join(there)})" if there else ""
        where = (
            "the folder acceptance/ at the root of the project holds no test: the acceptance "
            f"tests of every service belong there, not into a service's folder{found}"
        )
        return [*out, where]
    for f in spec.features:
        for problem in unnamed_features(replace(spec, features=[f]), tests):
            found = ", ".join(tests_naming(root, spec, f.id, place.tests))
            out.append(
                problem + (f"; a test outside of {place.tests}/ does: {found}" if found else "")
            )
    if out:
        return out
    check, smoke, acceptance = run(place.all())
    for r in (check, smoke, acceptance):
        if "is up to date" in r.output and r.ok:
            out.append(f"`{r.command}` ran nothing: declare the target .PHONY in the Makefile")
        if r.status in ("refused", "error", "timeout"):
            out.append(f"`{r.command}`: {r.status}\n{r.output[-1500:]}")
    if out:
        return out
    passed, failed = count_tests(smoke.output)
    need = max(1, len(spec.services))
    if not smoke.ok or failed:
        out.append(f"`{smoke.command}` must be green:\n{smoke.output[-3000:]}")
    elif passed < need:
        out.append(
            f"`{smoke.command}` shows {passed} passed test(s); at least {need} must run (one for each "
            "service), and the test runner's own summary must be in the output"
        )
    if not check.ok:
        out.append(f"`{check.command}` {_CHECK_RED}\n{check.output[-3000:]}")
    passed, failed = count_tests(acceptance.output)
    if acceptance.ok:
        out.append(
            f"`{acceptance.command}` is green although nothing is built yet: its tests prove nothing, "
            "or make hides their exit code"
        )
    elif gone := not_there(acceptance.output):
        out.append(
            f"`{acceptance.command}` is red because a test file or the test runner is not there, "
            "which says nothing about a feature:\n" + "\n".join(gone)
        )
    elif failed < len(spec.features):
        out.append(
            f"`{acceptance.command}` shows {failed} failed test(s), {passed} passed; every one of the "
            f"{len(spec.features)} features needs a test that runs and fails now. A test file that "
            f"cannot be loaded does not count:\n{acceptance.output[-3000:]}"
        )
    return out


# -- what the agents are told ----------------------------------------------------------------


def describe(spec: ProjectSpec) -> str:
    """The specification as the agents read it, of a project or of a module of one."""
    d = {**spec.as_dict(), "assumptions": decided(spec.assumptions)}
    d = {k: v for k, v in d.items() if v and k not in _NOT_SHOWN}
    return yaml.safe_dump(d, sort_keys=False, allow_unicode=True, width=100)


#: Keys of a specification that say nothing about what is to be built. The last two are
#: those of a module alone.
_NOT_SHOWN = ("version", "privacy", "setup", "generators", "derived")


def installed(commands: Iterable[str]) -> str:
    """What every agent is told about packages and the commands it may run."""
    listed = ", ".join(f"`{c}`" for c in commands)
    return f"{_NOTHING_NEW}{listed}{_ONE_LINE}"


_NOTHING_NEW = (
    "All dependencies are installed already, and nothing can be installed now. If you need "
    "something that is not there, do without it or say so in your final reply.\n"
    ".venv and node_modules may be links to a shared folder: never change what is in them, and "
    "use the tools in them directly (`.venv/bin/python -m pytest`, `npm test`), not commands "
    "that synchronise first (`uv run` needs --no-sync).\n"
    "Nobody can be asked for permission. Besides tools that only read (`ls`, `cat`, `grep`, "
    "`git diff`), these commands run: "
)
_ONE_LINE = (
    ". python3 counts as python. Every command of a line must be allowed; `| head` and "
    "`| tail` are."
)
_INSTALLED = installed((CHECK.command, *PROJECT_RULES))


def _judge_parts(spec: ProjectSpec) -> list[tuple[str, str]]:
    """(short name, what to write), in the order it is written."""
    ids = ", ".join(f.id for f in spec.features)
    contracts = ", ".join(c.path for c in spec.contracts)
    parts = [
        (
            "the root Makefile",
            """\
A root Makefile with the targets `check` (formatters in check mode, linters, type checkers, \
the unit tests and the smoke tests of every service), `smoke` and `acceptance`, all three \
declared .PHONY (folders have the same names). No target may hide an exit code or cut a test \
runner's summary. Put into `check` only tools that are installed: see which with their \
`--version`. If it has a formatter in check mode, add a .PHONY target `format` that lets the \
same formatter rewrite the same files and does nothing else; both leave .llm-gate/ out. Run \
`make format` when the formatter complains.""",
        ),
        (
            "the smoke tests",
            """\
Smoke tests: for every service at least one real test that it starts (or loads) and answers. \
`make check` and `make smoke` must pass once they are written. Change the generated code \
only as far as that needs. When a service has no program yet, writing one is part of this \
job: the smallest program that starts and answers its health path (a command-line tool: \
prints its help), and no feature. A test that starts a service waits at most 30 seconds for \
it to answer, time to compile it included, and fails at once when its process has ended: the \
tests are run many times, also on a busy machine.""",
        ),
        (_CONTRACTS, f"The contracts between the services: {contracts}."),
        (
            "the acceptance tests",
            f"""\
Acceptance tests in the folder acceptance/ at the root of the project (for every service: \
never in a service's own folder), run by `make acceptance` only, never by `make \
check`. They look at the project from outside: they start the real program or services on a \
free port, use only commands and requests, and stop them again. They must not import the \
project's code, so that they can load now. Cover every line of `acceptance` in the \
specification. Every test's name holds the id of its feature ({ids}), for example \
`test_{spec.features[0].id}_...`. They must run and FAIL now, because nothing is built, and \
fail fast: at most 30 seconds of waiting for a service, time to compile it included, none \
when its process has ended. \
HTTP header names are case-insensitive: compare them that way. If the tests read HTTP answers \
through helpers, add one more test, of the helpers alone, that passes now: it starts a tiny \
server of its own, gets the status, a header and the body back through them, and closes that \
server also when it fails: with a server left open the test run never ends.""",
        ),
    ]
    return [p for p in parts if contracts or p[0] != _CONTRACTS]


def _judge_text(spec: ProjectSpec, what: str) -> str:
    return f"""\
This is a new project. Its services were just created with their stacks' own generators; no \
feature exists yet. Prepare how the project will be judged. Do NOT build the features.

The specification:
{describe(spec)}
{what}

Later agents build against these files and cannot change them, so they must say exactly what \
is expected: names, paths, status codes, the command that starts each service.

{_INSTALLED}"""


def mend_job(spec: ProjectSpec, problems: list[str]) -> str:
    """What the gate found, and only that. With the instructions of every part a
    local model mended the one problem and then wrote all parts again."""
    contracts = ", ".join(c.path for c in spec.contracts)
    wrong = "\n".join(f"- {p}" for p in problems)
    between = f"- The contracts between the services: {contracts}.\n" if contracts else ""
    return _judge_text(
        spec,
        f"""\
Other agents have written these files already, and this is wrong:
{wrong}

Fix only these problems and change nothing else: the files were written by earlier parts and \
are otherwise right. Do not rewrite, extend or tidy them. A part that is missing \
and not named above is not yours to write. When the problems are gone, stop.

What the parts are, so that a fix keeps to it:
- The root Makefile: `check` (formatters, linters, type checkers, unit and smoke tests), \
`smoke` and `acceptance`, all .PHONY. No target hides an exit code or a test runner's summary.
- The smoke tests: for every service at least one real test that it starts and answers. \
`make check` and `make smoke` pass now.
{between}- The acceptance tests in acceptance/, run by `make acceptance` only: they look at the \
project from outside and do not import its code, every test's name holds the id of its \
feature, and they run and FAIL now, because nothing is built.""",
    )


def judge_steps(spec: ProjectSpec) -> list[str]:
    """The judge as small tasks in order, each for an agent of its own. In one
    task a local model ran out of steps before anything could be checked."""
    parts = _judge_parts(spec)
    out = []
    for n, (_, part) in enumerate(parts):
        what = f"This is part {n + 1} of {len(parts)}. Write only this:\n{part}"
        if n:
            before = ", ".join(name for name, _ in parts[:n])
            what += (
                f"\n\nOther agents have written these parts: {before}. Read them first and "
                "change them only where they are wrong."
            )
        if n + 1 < len(parts):
            what += (
                "\n\nOther agents write the rest after you: "
                + ", ".join(name for name, _ in parts[n + 1 :])
                + ". Until then a target that runs tests which are not there yet may fail."
            )
        out.append(_judge_text(spec, what))
    return out


_IF_WRONG = f"""\
- An acceptance test can be wrong itself: it contradicts the specification, or itself. Do not \
bend the project to such a test. Do the rest of your work, then stop and end your final answer \
with one line for each such test, exactly in this form:
{WRONG_TEST_FORM}
"""


def build_job(spec: ProjectSpec) -> str:
    return f"""\
Build the features of this new project. The services exist, but do nothing yet.

The specification:
{describe(spec)}
- The root Makefile, the contracts and the tests in acceptance/ are given. Build to them and \
do not change them. `make acceptance` shows what is still missing; it is red until all is done.
- Every feature needs unit tests of its own, run by `make check`, which must stay green.
- Under `conventions` is how the owner usually builds; follow it where it fits.
{_IF_WRONG}
{_INSTALLED}"""


def accept_job(spec: ProjectSpec) -> str:
    return f"""\
The features of this new project are built, but `make acceptance` still fails. Find out why \
and fix the project. The tests in acceptance/, the contracts and the root Makefile are given: \
do not change them.
{_IF_WRONG}
The specification:
{describe(spec)}
{_INSTALLED}"""


def dispute_job(
    spec: ProjectSpec,
    bad: Iterable[tuple[str, str]],
    allowed: Iterable[str],
    output: str,
    said: str,
    place: Place = ROOT_PLACE,
    commands: str = "",
    *,
    built: bool = True,
    limits: str = "",
    clash: str = "",
) -> str:
    """``clash``: what to say in place of the state of the project, when the tests fail only
    together with a work that is not taken yet."""
    contracts = ", ".join(c.path for c in spec.contracts)
    more = f" and the contracts ({contracts})" if contracts else ""
    whole = "this new project" if place is ROOT_PLACE else "the new module"
    state = (
        f"The features of {whole} are built, and these acceptance tests fail:"
        if built
        else f"The features of {whole} are not built yet, so all its acceptance tests fail. Those "
        "who were to build them stopped, because they say that these tests are wrong:"
    )
    return f"""\
{clash or state}
{chr(10).join(f"- {f}::{t}" for f, t in bad)}

You are the judge, not the builder. For each of them decide from the specification{more} alone \
whether the test or the product is wrong. The product is no evidence: that it behaves in some \
way does not make that way right.
- Change a test only when it contradicts the specification or itself, and change only what is \
wrong in it. When the product is wrong, or you are not sure, keep the test as it is.
- A query over the whole page that also finds what another feature needs is a fault of the test: \
look for the control inside its form or row. Before you keep a test, check that it can pass \
together with the other acceptance tests, on one page.
- Never weaken a test to match the product. Never delete, rename, add or skip a test, and never \
take an assertion out.
- You may change only these files, and of the tests in them only the failing ones: \
{", ".join(allowed)}. Product code, the Makefile, the contracts and .llm-gate/ are not yours.
- What the builders say is the word of a party. It may be wrong.
{limits}
End your final answer with one line for each of the tests, exactly in this form:
TEST <file>::<name of the test> — kept or corrected — <the sentence of the specification that decides>

The specification:
{describe(spec)}
What the builders say:
{said or "nothing"}

The end of the output of `{place.acceptance.command}`:
{output}

{commands or _INSTALLED}"""


def thrown_away(why: str, diff: str) -> str:
    """For the judge of :func:`dispute_job` whose correction was not taken."""
    return (
        f"\n\nYour last correction was thrown away, all of it: {why[:1500]}\n"
        "The files are as they were before it. Write a correction that this cannot be said of: "
        "only what is wrong, in as few lines as you can. Where a test is right after all, keep "
        f"it and say so in its line. That correction was:\n{diff[:_THROWN_CHARS]}"
    )


def repair_lines(most: int, tests: int) -> int:
    """The lines that a correction for so many failing tests may change; ``most``:
    ``new.repair_max_lines``. A test guard looks at what a line says. This is about a change
    that a person can still read, and that is not a new test in place of the old one."""
    return min(most, _REPAIR_LINES + _REPAIR_MORE * max(0, tests - 1))


def written_anew(name: str, old: str, new: str) -> str:
    """Why a long change is a new file and no correction; ``""`` = most of the file stayed."""
    had = Counter(x.strip() for x in old.splitlines() if x.strip())
    gone = (had - Counter(x.strip() for x in new.splitlines())).total()
    if 2 * gone <= had.total():
        return ""
    return f"it writes {name} anew: {gone} of its {had.total()} lines are gone"


def lock_job(spec: ProjectSpec, problem: str) -> str:
    return f"""\
The features of this new project are built and its tests pass, but a lock file no longer fits \
its manifest, so the project cannot be installed from it:
{problem}

Mend the manifest and what depends on it. The lock files, the tests in acceptance/, the \
contracts and the root Makefile are given: do not change them.

The specification:
{describe(spec)}
{_INSTALLED}"""


def docs_job(spec: ProjectSpec) -> str:
    return f"""\
Write the documentation of this new project; change nothing else. Read the code first and \
describe what is there, not what was planned.
- README.md: what it is, what it needs, how to install, start and use it, the folders.
- AGENTS.md: rules for coding agents: the layout, the commands (`make check`, `make smoke`, \
`make acceptance`), the conventions of the code, and that the contracts, acceptance/ and \
.llm-gate/ are changed only when the owner asks.
Name only make targets and commands that exist.

The specification it was built from:
{describe(spec)}"""


def docs_problems(root: Path) -> list[str]:
    out = []
    texts = [plainfile.text(root, n) for n in ("Makefile", PROJECT_MK)]
    targets = {t for x in texts for t in _MAKE_TARGET.findall(x)}
    for name in ("README.md", "AGENTS.md"):
        text = plainfile.text(root, name)
        if "make check" not in text:
            out.append(f"{name} is missing or does not name `make check`")
        code = "\n".join(re.findall(r"```.*?```", text, re.DOTALL))
        # "There is no `make test`" is true, and good to know.
        named = re.findall(r"(?<!\b[Nn]o\s)`make ([a-z][\w.-]*)", text)
        named += re.findall(r"^\s*(?:\$ )?make ([a-z][\w.-]*)", code, re.MULTILINE)
        if gone := sorted(set(named) - targets):
            out.append(f"{name} names make targets that do not exist: {', '.join(gone)}")
    return out


_LEFTOVER = re.compile(
    r"(remove|delete)[-_ ]?(me|this)\b|to[-_ ]?be[-_ ]?(removed|deleted)|\.(orig|rej|bak)$",
    re.IGNORECASE,
)


def leftovers(names: list[str]) -> list[str]:
    """What in a project's file list looks forgotten: files whose name asks to
    be removed, and a folder that is there twice, once deeper (``api/pkg`` and
    ``api/src/pkg``), with at least two files of the same name."""
    out = [f"{n} looks like a leftover" for n in names if _LEFTOVER.search(Path(n).name)]
    folders: dict[Path, set[str]] = {}
    for n in names:
        folders.setdefault(Path(n).parent, set()).add(Path(n).name)
    for a, b in itertools.permutations(sorted(folders), 2):
        if a.name and a.name == b.name and a.parent in b.parent.parents:
            same = folders[a] & folders[b]
            if len(same) > 1:
                out.append(f"{a}/ and {b}/ look like two copies ({', '.join(sorted(same)[:5])})")
    return out


# -- did a formatter only format? ------------------------------------------------------------

_QUOTED = r""""(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'"""
_JS_STRINGS = (
    # A regular expression, where one can begin, then the strings.
    r"(?:^|(?<=[(,=:\[!&|?{;>])|(?<=\breturn))[ \t]*/(?![/*])"
    r"(?:\\.|\[(?:\\.|[^\]\\\n])*\]|[^/\\\[\n])+/\w*"
    rf"|{_QUOTED}|`(?:\\.|[^`\\])*`"
)
#: Languages whose tokens are compared, with their strings. In any other (shell, CSS,
#: Markdown, …) a space between two words may mean something: see :func:`_meaning`.
_STRINGS = {
    ".go": rf"{_QUOTED}|`[^`]*`",
    ".rs": r"""b?r(#*)".*?"\1|"(?:\\.|[^"\\])*"|'(?:\\[^'\n]+|\\'|[^'\\\n])'""",
    **dict.fromkeys((".js", ".mjs", ".cjs", ".ts", ".mts", ".cts"), _JS_STRINGS),
}
# Comments, new lines, words, and the operators that are not two operators side by side.
_REST = (
    r"|//[^\n]*|/\*.*?\*/|\n|[\w$]+|>>>=|===|!==|\*\*=|&&=|\|\|=|\?\?=|<<=|>>=|>>>|&\^=|\.\.[.=]"
    r"|[-+*/%&|^!=<>:]=|\+\+|--|&&|\|\||<<|>>|\*\*|::|\?\?|\?\.|->|=>|<-|&\^|\.\.|[^\w\s]"
)
_TOKENS = {k: re.compile(v + _REST, re.DOTALL | re.MULTILINE) for k, v in _STRINGS.items()}
#: Before a ``;`` at the end of a line, or first on the line after it: words with which the
#: line would go on without it.
_JS_OPEN = frozenset(
    re.findall(
        r"\w+",
        "else do get set static async abstract declare type interface namespace module public "
        "private protected readonly accessor override in of instanceof as satisfies",
    )
)
_DOCUMENTED = (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)


def _python_meaning(text: str) -> tuple[str, list[str]]:
    """The syntax tree (white space in docstrings does not count) and the comments."""
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, _DOCUMENTED) and node.body and isinstance(node.body[0], ast.Expr):
            doc = node.body[0].value
            if isinstance(doc, ast.Constant) and isinstance(doc.value, str):
                doc.value = " ".join(doc.value.split())
    found = tokenize.generate_tokens(io.StringIO(text).readline)
    comments = [t.string.lstrip("# ").rstrip() for t in found if t.type == tokenize.COMMENT]
    return ast.dump(tree), comments


def _meaning(name: str, text: str) -> Any:
    suffix = Path(name).suffix
    if suffix in (".py", ".pyi"):
        return _python_meaning(text)
    if suffix in (".yaml", ".yml", ".json"):
        return repr(plainyaml.load_all(text))  # no aliases: they would be expanded
    if suffix in _TOKENS and not (suffix not in (".go", ".rs") and re.search(r"</|/>", text)):
        return _tokens(suffix, text)
    # Any other language, and JSX: its lines, without blanks at their ends.
    lines = [t if t.rstrip().endswith("\\") else t.rstrip() for t in text.split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    return lines


def _tokens(suffix: str, text: str) -> list[str]:
    """The tokens of a program. New lines and brackets count, but for what never means
    anything: a line that is broken directly inside ``()`` or ``[]``, and the comma after
    the last of several. Of JavaScript also the quotes of a plain string, the parentheses
    of an arrow function's only parameter, and a semicolon where the line ends without it."""
    script = suffix not in (".go", ".rs")
    out: list[str] = []
    opened: list[int] = []  # where in ``out`` the brackets around this token are
    heads = ("if", "for", "while", "with")
    head = False  # was the last ")" that of ``if (…)``? A ";" after it is its body.

    def end_line(following: str) -> None:
        """Drop the ``;`` that ends ``out`` when the line ends there without it too."""
        inside = bool(opened) and out[opened[-1]] != "{"
        if not script or inside or len(out) < 2 or out[-1] != ";" or head:
            return
        goes_on = following and following != "}" and not re.match(r"[^\W\d]", following)
        ends = re.fullmatch(r"\w+|[\"'`)\]].*", out[-2]) and out[-2] not in _JS_OPEN
        if ends and not goes_on and following not in _JS_OPEN:
            out.pop()

    broken = False  # does a new line come before this token?
    for m in _TOKENS[suffix].finditer(text):
        t = m[0].strip(" \t")
        if t == "\n":
            broken = True
            continue
        if t.startswith(("//", "/*")):
            t = "\n".join(line.strip() for line in t.split("\n"))
        elif script and t[0] in "\"'" and len(t) > 1 and not re.search(r"[\"'\\]", t[1:-1]):
            t = f'"{t[1:-1]}"'
        elif script and t[0] == "`" and re.search(r"\$\{[^}]*`$", t):
            raise ValueError("a template inside a template is not read")
        if broken:
            end_line(t)
        inside = bool(opened) and out[opened[-1]] in ("(", "[")
        if t in (")", "]", "}") and opened:
            start = opened.pop()
            lone = suffix == ".rs" and t == ")"  # (a,) is a tuple there, (a) is not
            if out[-1] == "," and len(out) - start > 2 and out[-2] != "," and not lone:
                out.pop()
            head = t == ")" and start > 0 and out[start - 1] in heads
        elif t != ";":
            head = False
        if broken and out and not inside:
            out.append("\n")
        broken = False
        arrow = script and t == "=>" and len(out) > 2 and (out[-3], out[-1]) == ("(", ")")
        if arrow and re.fullmatch(r"[^\W\d]\w*", out[-2]):
            out[-3:] = [out[-2]]
        if t in ("(", "[", "{"):
            opened.append(len(out))
        out.append(t)
    end_line("")
    return out


def only_layout(name: str, before: Path, after: Path) -> bool:
    """Whether a changed file says the same as before. The project's `format`
    target is written by an agent, so it could just as well mend a test."""
    makefile = Path(name).name in ("Makefile", "GNUmakefile", "makefile") or name.endswith(".mk")
    if makefile or name.startswith(".llm-gate/"):
        return False
    if not all(p.is_file() and not p.is_symlink() for p in (before, after)):
        return False
    if before.stat().st_mode != after.stat().st_mode:
        return False
    try:
        old, new = (plainfile.read_text(p.parent, p.name) for p in (before, after))
        return bool(_meaning(name, old) == _meaning(name, new))
    except (OSError, ValueError, SyntaxError, tokenize.TokenError, yaml.YAMLError, RecursionError):
        return False


# -- what the workers found ------------------------------------------------------------------


def _end_of(text: str) -> str:
    text = redact(text).strip()
    return text if len(text) <= _FOUND_CHARS else f"…{text[-_FOUND_CHARS:]}"


def _failing(checks: list[dict[str, Any]]) -> list[dict[str, str]]:
    return [
        {
            "name": c["name"],
            "status": c["status"],
            "output_tail": _end_of(c.get("output_tail") or c.get("output") or ""),
        }
        for c in checks
        if c["status"] != "pass"
    ]


def findings(res: Mapping[str, Any], hint: str = "") -> str:
    """What a failed ladder leaves for the person: its worker's last reply, the
    tests it calls wrong (``hint``: what can be done about them) and the checks
    that still fail."""
    tasks = [t for t in res["tasks"] if t["final"] or t["checks"]]
    bad = next((t for t in tasks if t["status"] in ("failed", "dropped")), None)
    task = bad or next((t for t in reversed(tasks) if t["final"]), None)
    failing = _failing(bad["checks"] if bad else res["checks"])
    out = []
    if task and task["final"]:
        by = task["final_from"]
        did = "says" if by["changed"] else "changed nothing and says"
        out.append(
            f"the worker (task {task['id']}, level {by['level']}, round {by['round']}) {did}: "
            f"{_end_of(task['final'])}"
        )
        if failing and not by["changed"]:
            out.append("So the tests may be wrong, not the code: read what it says first.")
    out += [
        f"the worker says an acceptance test is wrong: {_end_of(line)}{hint}"
        for line in dict.fromkeys(x for t in tasks for x in t.get("wrong_tests") or [])
    ]
    out += [f"still failing: {c['name']} ({c['status']})\n{c['output_tail']}" for c in failing]
    return "\n".join(out)


# -- the generator ---------------------------------------------------------------------------


def named_test(line: str) -> tuple[str, str]:
    """The file and the test of a line of :func:`.testguard.wrong_tests`."""
    file, _, name = line.partition(" — ")[0].partition("::")
    return file, name.rpartition("::")[2].rpartition(" > ")[2]


def highest_level(used: Iterable[str]) -> str:
    return max((x for x in used if x in LEVELS), key=LEVELS.index, default="")


@dataclass
class Stage:
    name: str
    status: str = "ok"  # ok | unreviewed | failed | done (in an earlier run)
    seconds: float = 0.0
    detail: str = ""
    commit: str = ""
    rounds: int = 0
    highest_level: str = ""  # "" = no agent ran
    tokens: dict[str, int] = field(
        default_factory=lambda: {"prompt": 0, "completion": 0, "total": 0}
    )
    tasks: list[dict[str, Any]] = field(default_factory=list)  # of its ladders
    runs: list[dict[str, Any]] = field(default_factory=list)
    # llm-gate's own `make format`: {} = not tried, else ran, changed, detail.
    format: dict[str, Any] = field(default_factory=dict)
    # Disputed acceptance tests: test, file, verdict (kept | corrected | refused | widened), reason.
    repairs: list[dict[str, str]] = field(default_factory=list)
    # The second look at each acceptance test: file, model, found, left, error.
    reviews: list[dict[str, Any]] = field(default_factory=list)

    def add(self, res: Mapping[str, Any]) -> None:
        """Count one cascade or ladder."""
        self.rounds += int(res["rounds"])
        self.highest_level = highest_level([self.highest_level, *res["by_level"]])
        for row in res["by_level"].values():
            self.tokens["prompt"] += int(row["tokens_in"])
            self.tokens["completion"] += int(row["tokens_out"])
        self.tokens["total"] = self.tokens["prompt"] + self.tokens["completion"]
        self.tasks += [
            {
                "id": t["id"],
                "title": t["title"],
                "status": t["status"],
                "error": t["error"],
                "rounds": t["rounds"],
                "highest_level": highest_level(t["by_level"]),
                "ladder": res["ladder"],
                "final": _end_of(t["final"]),
                "final_from": t["final_from"],
                "failing": _failing(t["checks"]),
            }
            for t in res.get("tasks") or []
        ]


@dataclass
class GenerateResult:
    data: dict[str, Any]

    @property
    def status(self) -> str:
        return str(self.data["status"])

    @property
    def exit_code(self) -> int:
        return int(self.data["exit_code"])


def protected_paths(spec: ProjectSpec) -> tuple[str, ...]:
    # GNU make reads the other two spellings before "Makefile".
    return (
        *("Makefile", "GNUmakefile", "makefile", "acceptance/**"),
        *(c.path for c in spec.contracts),
        *(f"**/{name}" for name in LOCKFILES),
        *runner_names([".", *(s.path for s in spec.services)]),
    )


def state_file(root: Path) -> Path:
    """What a resumed run must know and the project need not: the commands the
    person approved, and which of them have run."""
    git_dir = root / ".git"
    if git_dir.is_file():  # a worktree has a folder of its own in the repository's
        git_dir = Path(git(root, "rev-parse", "--absolute-git-dir").stdout.rstrip("\n"))
    return git_dir / "llm-gate" / "new.json"


#: ``claims``: the tests that builders called wrong, for the stage after them. ``wrote``: the
#: makefiles that are llm-gate's own (:mod:`.newjudge`); what stands in one proves nothing.
#: ``read_outside``: not empty = no cloud model sees this work any more (:mod:`.contained`).
#: ``fetched``: not empty = its files may hold what a command fetched.
#: ``pass_env``: the variables that the person was told of when they approved ``approved``.
_STATE_KEYS = ("approved", "pass_env", "ran", "claims", "wrote", "read_outside", "fetched")


def read_state(root: Path) -> dict[str, list[str]]:
    try:
        data = json.loads(state_file(root).read_text(encoding="utf-8"))
        return {k: [str(x) for x in data.get(k) or []] for k in _STATE_KEYS}
    except (OSError, ValueError, AttributeError, TypeError):
        return {k: [] for k in _STATE_KEYS}


def replace_file(p: Path, text: str) -> None:
    """All of it or nothing: who reads the file never finds half of it."""
    part = p.with_name(f"{p.name}.{os.getpid()}.part")
    part.write_text(text, encoding="utf-8")
    os.replace(part, p)


def write_state(root: Path, state: dict[str, list[str]]) -> None:
    p = state_file(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    replace_file(p, json.dumps(state, ensure_ascii=False, indent=2))


def stages_done(root: Path, since: str = "") -> list[str]:
    """``since``: a commit; only what came after it counts."""
    if not (root / ".git").exists():
        return []
    fmt = f"--format=%(trailers:key={_TRAILER},valueonly)"
    r = git(root, "log", fmt, f"{since}..HEAD" if since else "HEAD", check=False)
    found = set(r.stdout.split())
    return [s for s in STAGES if s in found]


#: What an installer is told when it fetches something: `go version` or `uv run
#: pytest` in a refused line is no wish for a package.
_FETCHES = re.compile(
    r"\b(install|add|get|sync|ci|download|update|upgrade|tidy|vendor|fetch|restore|i)\b"
)


def wants_install(command: str) -> bool:
    """Does a refused command ask an installer for packages, in any of its parts?"""
    for part in re.split(r"[;&|\n]+", command):
        words = part.split()
        while words and "=" in words[0] and not words[0].startswith("-"):
            words = words[1:]  # VAR=value in front
        if words and Path(words[0]).name in INSTALLERS and _FETCHES.search(" ".join(words[1:])):
            return True
    return False


def installs_new(command: str) -> bool:
    """Does it name a package to install, not only fetch what the project declares?"""
    for part in re.split(r"[;&|\n]+", command):
        words = [w for w in part.split() if not w.startswith("-")]
        at = next((i for i, w in enumerate(words) if w in ("install", "i", "add", "get")), 0)
        if at and words[at + 1 :] and words[at - 1] != "pub" and wants_install(part):
            return True
    return False


def stage_commit(root: Path, name: str, since: str = "") -> str:
    """The commit of a finished stage; ``""`` when there is none."""
    where = f"{since}..HEAD" if since else "HEAD"
    r = git(root, "log", "-1", "--format=%H", f"--grep=^{_TRAILER}: {name}$", where, check=False)
    return r.stdout.strip()


@dataclass
class Generator:
    """Builds ``spec`` in ``root``. ``approved`` are (:func:`.step_key`) the setup commands the
    person allowed; ``supervisors`` and ``setup_runner`` replace the real ones
    in tests."""

    root: Path
    spec: ProjectSpec
    cfg: NewConfig
    ladder_cfg: LadderConfig
    cascade_cfg: CascadeConfig
    settings: Settings
    worker: LocalWorker = field(default_factory=LocalWorker)
    approved: list[str] = field(default_factory=list)
    confirmed: bool = False  # the person chose ``spec.privacy``
    local_only: bool = False
    say: Callable[[str], None] = lambda _t: None
    supervisors: dict[str, list[Supervisor]] | None = None
    setup_runner: Runner = run_step
    #: The recipes that fit; judge and builders read them (docs/RECIPES.md).
    recipes: list[rec.Recipe] = field(default_factory=list)

    kind = "new"
    #: Where the judge is; the commit after which a stage counts as this run's.
    place = ROOT_PLACE
    base = ""
    not_yours = "the change touched .llm-gate/"
    leaves: tuple[str, ...] = ()  # patterns of files that will be ignored, but are not yet
    outdated = ""  # what the check of a generator said last (:mod:`.addmodule`)
    outdated_what = "generated files are not current"

    def __post_init__(self) -> None:
        self.root = Path(os.path.realpath(self.root))
        self.started = time.monotonic()
        self.deadline = self.started + self.cfg.max_time_s
        self.stage_deadline = math.inf  # of the judge stage, while it runs
        self.calls_left = self.cfg.max_supervisor_calls
        #: The checks passed where the tasks work, and no ladder has failed since.
        self.tried_in_a_task = False
        self.stages: list[Stage] = []
        self.notices: list[str] = []
        self.refused: list[dict[str, Any]] = []
        self.refused_installs: list[str] = []
        self.by_rule: list[dict[str, Any]] = []
        self.privacy = ("private", "not decided yet")
        self.links: list[str] = []
        self._rules: Policy | None = None
        self._lock_commit = ""
        self.red = ""  # what `make acceptance` said last
        self.claims: list[str] = []  # the tests that the builders call wrong
        self.judged: set[tuple[str, str]] = set()  # tests that a dispute decided: file, name
        self.unheard: list[str] = []  # the claims of this run that no dispute was about
        # Of the same tests as in `judged`, by the file's name alone: why a dispute came to no
        # verdict, and how many disputes ended with a correction that was thrown away.
        self.no_verdict: dict[tuple[str, str], str] = {}
        self.thrown: Counter[tuple[str, str]] = Counter()
        # Those whose last dispute corrected their file.
        self.was_corrected: set[tuple[str, str]] = set()

    # -- the run -------------------------------------------------------------------------
    def run(self) -> GenerateResult:
        done = stages_done(self.root, self.base)
        self.classify(done)
        if isinstance(self.worker, LocalWorker):
            # What an earlier run read or fetched is in the files that this one goes on with.
            state, web = read_state(self.root), self.worker.web
            web.read_outside = web.read_outside or bool(state["read_outside"])
            web.fetched = web.fetched or bool(state["fetched"])
        self.claims = read_state(self.root)["claims"] if done else []
        allow = tuple(f"bash:{c.command}" for c in self.place.all())
        # Code written after private passages could reach Claude in a diff.
        private = False if cloud_allowed(self.privacy[0], self.cascade_cfg) else None
        self.worker = replace(
            self.worker, allow=(*self.worker.allow, *allow), knowledge_private=private
        )
        error = ""
        for name in STAGES:
            if name in done:
                self.stages.append(Stage(name, "done"))
                continue
            stage = Stage(name)
            self.stages.append(stage)
            self.say(f"[{STAGES.index(name) + 1}/{len(STAGES)}] {name} …")
            t0 = time.monotonic()
            try:
                if self.remaining() <= 0:
                    raise StageError(f"new.max_time_s {self.cfg.max_time_s:g} reached")
                self.links = self.linked()
                getattr(self, f"stage_{name}")(stage)
                stage.commit = self.commit(name)
            except (
                *(StageError, SetupError, WorkspaceError, ChecksError),
                *(OSError, ValueError, subprocess.SubprocessError),
            ) as exc:
                stage.status, stage.detail = "failed", str(exc)
                error = self.clean(f"{name}: {exc}")
            # Both may quote the output of a program, which may print an address with its password.
            stage.detail = self.clean(stage.detail)
            stage.seconds = round(time.monotonic() - t0, 2)
            if stage.status == "unreviewed" and not self.cloud():
                self.say("      done, not reviewed")  # the summary says why, once
            else:
                self.say(f"      {stage.status}" + (f": {stage.detail}" if stage.detail else ""))
            if error:
                break
        return self.result(error)

    def clean(self, what: Any) -> Any:
        """What the person reads, or the state of the run keeps, without secrets. A message of
        ours that has `secret: NAME` would lose the name: write it in other words."""
        if isinstance(what, dict):
            return {k: self.clean(v) for k, v in what.items()}
        if isinstance(what, list):
            return [self.clean(v) for v in what]
        return redact(what) if isinstance(what, str) else what

    def noticed(self) -> list[str]:
        return list(self.clean(self.notices))

    def classify(self, done: list[str]) -> None:
        """Decide the privacy class, and write it down for a project that no list knows."""
        if "init" not in done or self.confirmed:
            # Before anything else: an unlisted project may reach the cloud.
            if not self.confirmed and cloud_allowed(self.spec.privacy, self.cascade_cfg):
                self.spec = replace(self.spec, privacy="private")
            privacy_registry.record(self.root, self.spec.privacy, confirmed=self.confirmed)
        self.privacy = classify_project(self.root, self.cascade_cfg)

    # -- what each agent is told; a module of an existing project says it otherwise ------
    def advice(self) -> str:
        text = rec.for_model(self.recipes)
        return f"\n\nAbout the stack:\n{text}" if text else ""

    def judged_now(self) -> list[Service]:
        """The services whose tests a model writes just now."""
        return self.spec.services

    def testing(self, services: Iterable[Service]) -> str:
        """What the recipes that fit the stack of ``services`` say to the writer of tests."""
        stack = " ".join(f"{s.stack} {s.role}" for s in services)
        text = rec.for_tests(rec.Catalog(self.recipes).select(stack=stack))
        return f"\n\n{text}" if text else ""

    def judge_jobs(self) -> list[tuple[str, str]]:
        names = [name for name, _ in _judge_parts(self.spec)]
        return list(zip(names, judge_steps(self.spec), strict=True))

    def mend_text(self, problems: list[str]) -> str:
        return mend_job(self.spec, problems)

    def build_text(self) -> str:
        return build_job(self.spec)

    def accept_text(self) -> str:
        return accept_job(self.spec)

    def lock_text(self, stale: str) -> str:
        return lock_job(self.spec, stale)

    def commands_text(self) -> str:
        return _INSTALLED

    def protected(self) -> tuple[str, ...]:
        """What the builders may not change."""
        return protected_paths(self.spec)

    def owners(self) -> Mapping[str, str]:
        """Globs of :meth:`protected` → who writes there instead."""
        return {}

    def outside(self, files: Iterable[Mapping[str, str]]) -> list[str]:
        """The changed files that this run may not change at all."""
        return []

    # -- when the cause of a red check is where nobody may write (:mod:`.addmodule`) -----
    def hopeless(self, problem: str) -> str:
        """Why no agent can mend ``problem``, for the person; ``""`` = one may try."""
        return ""

    def gives_up(self, final: str) -> str:
        """Does a worker's last reply say that the cause is in a file that is not open?"""
        return ""

    def gave_up(self) -> str:
        """The same after a ladder, for the person."""
        return ""

    def may_be_closed(self) -> str:
        """For the person, when agents have looked in vain: what may be missing."""
        return ""

    def mend_limit(self) -> float:
        """Seconds for the next ladder of ``accept``."""
        return math.inf

    def must_change(self) -> list[Task]:
        """What a planner may not leave out, each as the task that is added when it does."""
        return []

    def cloud(self) -> bool:
        """May Claude see this work? Not after a command that could read outside it."""
        if getattr(getattr(self.worker, "web", None), "read_outside", False):
            return False
        return not self.local_only and cloud_allowed(self.privacy[0], self.cascade_cfg)

    def remaining(self) -> float:
        return min(self.deadline, self.stage_deadline) - time.monotonic()

    def passed_names(self) -> list[str]:
        """The variables of the person's shell that a command of this run gets."""
        return list(self.cfg.setup.passed()) if self.spec.setup else []

    def result(self, error: str) -> GenerateResult:
        unreviewed = any(s.status == "unreviewed" for s in self.stages)
        status = "failed" if error else "unreviewed" if unreviewed else "ok"
        cls, why = self.privacy
        fetched = bool(getattr(getattr(self.worker, "web", None), "fetched", False))
        if fetched and contained.FETCHED not in self.notices:
            self.notices.append(contained.FETCHED)
        self.notices += [
            f"a builder calls an acceptance test wrong, and {self.unjudged(x)}: {_end_of(x)}"
            for x in self.unheard[:_UNHEARD]
        ]
        if (more := len(self.unheard) - _UNHEARD) > 0:
            self.notices.append(f"builders called acceptance tests wrong {more} more times")
        self.unheard = []
        if self._rules is not None and self._rules.box is not None:
            self._rules.box.drop()
        return GenerateResult(
            {
                "version": RESULT_VERSION,
                "schema": NEW_SCHEMA,
                "kind": self.kind,
                "status": status,
                "exit_code": CASCADE_EXIT[status],
                "error": error,
                "project": str(self.root),
                "name": self.spec.name,
                "privacy": {
                    "class": cls,
                    "source": why,
                    "cloud_allowed": self.cloud(),
                },
                "fetched": fetched,
                "stages": self.clean([vars(s) for s in self.stages]),
                "supervisor_calls": self.cfg.max_supervisor_calls - self.calls_left,
                "refused": self.refused,
                "refused_by_rule": self.by_rule,
                "refused_installs": self.refused_installs,
                "pass_env": self.passed_names(),
                "notices": self.noticed(),
                "recipes": [r.row() for r in self.recipes],
                "wall_s": round(time.monotonic() - self.started, 2),
            }
        )

    # -- shared pieces -------------------------------------------------------------------
    def commit(self, name: str) -> str:
        git(self.root, "add", "-A")
        message = f"llm-gate new: {name}\n\n{_TRAILER}: {name}"
        args = ("commit", "--no-gpg-sign", "--allow-empty", "-q", "-m", message)
        git(self.root, *args, env=_GIT_ID)
        return git(self.root, "rev-parse", "--short", "HEAD").stdout.strip()

    def rules(self) -> Policy:
        """The project's rules, read once: after the first stage wrote them, and before
        any program of the project ran in this run."""
        if self._rules is None:
            try:
                self._rules = Policy.load(
                    self.root, self.settings.permissions, user_permissions_file()
                )
            except ValueError as exc:
                raise SetupError(f"permissions: {exc}") from exc
            self.notices += self._rules.unknown_keys
            self.settle_commands(self._rules, self.root)
        self.start_of_packages(self._rules)
        return self._rules

    def start_of_packages(self, rules: Policy) -> None:
        """The approved commands of the stage ``setup`` wrote the lock files, before any agent
        ran: from its commit is told which packages a worker's command sees."""
        if rules.box is not None and not self._lock_commit:
            self._lock_commit = stage_commit(self.root, "setup", self.base)
            rules.box.base = self._lock_commit or rules.box.base

    def settle_commands(self, rules: Policy, project: Path) -> None:
        """How far the workers' commands go (:mod:`.contained`), once for all stages."""
        if not isinstance(self.worker, LocalWorker):
            return
        try:
            said = contained.attach(
                rules, self.settings, project, self.worker.commands, self.worker.web
            )
        except ValueError as exc:
            raise SetupError(str(exc)) from exc
        if said:
            self.notices.append(said)

    def ruled(self) -> LocalWorker:
        if not isinstance(self.worker, LocalWorker):  # somebody's own
            return self.worker
        return replace(self.worker, rules=self.rules())

    def linked(self) -> list[str]:
        """The folders that the worktrees of the agents get as links."""
        return dependency_dirs(self.root)

    def targets(self) -> dict[str, Path]:
        """The folders of installed packages that are links here → where they lead."""
        return {}

    def checks(
        self, checks: list[Check], *, grant: bool = True, allow: Iterable[str] = ()
    ) -> list[CheckResult]:
        """Run checks in the project; files they leave behind are taken out.
        ``grant``: they are llm-gate's own, so no rule has to name them. ``allow``: rules
        that the person gave for this run (``--allow``)."""
        policy = self.rules().for_run(self.root, links=self.targets())
        for c in checks if grant else ():
            policy.grant("bash", c.command)
        for text in allow:
            policy.grant(*parse_rule(text))
        before = snapshot(self.root)
        res = run_checks(
            checks, self.root, policy, output_chars=_GATE_OUTPUT, deadline=self.deadline
        )
        left, _ = tree_diff(self.root, before, snapshot(self.root))
        if err := apply_diff(self.root, left, reverse=True):
            raise WorkspaceError(f"cannot take back what the checks wrote: {err}")
        return res

    def cascade(
        self,
        job: str,
        stage: Stage,
        *,
        judged: bool,
        task: str = "",
        deny: tuple[str, ...] = (),
        local_only: bool = False,
        review: bool = False,
        limit_s: float = math.inf,
    ) -> dict[str, Any]:
        """One cascade on the project. ``judged: False`` = the checks it is
        there to write do not exist yet, so none are looked for. ``task`` names
        the job in the result. ``deny``: rules for this one alone. ``review``:
        any change is reviewed, not only a large or a risky one. ``limit_s``: its time."""
        parent = Parent("new", stage.name, self.root, self.privacy, (), "none")
        c = self.cascade_cfg
        if review:
            c = replace(c, review_enabled=True, review_lines=1)
        worker = self.ruled()
        if deny:
            worker = replace(worker, deny=(*worker.deny, *deny))
        res = (
            Cascade(
                self.root,
                replace(
                    c,
                    max_supervisor_calls=min(c.max_supervisor_calls, self.calls_left),
                    max_time_s=max(1.0, min(c.max_time_s, self.remaining(), limit_s)),
                ),
                worker=worker,
                settings=self.settings,
                local_only=self.local_only or local_only,
                plan=False,
                supervisors=self.supervisors,
                worktree_link=self.links,
                parent=None if judged else parent,
                start_level="1b",
            )
            .run(job)
            .data
        )
        self.account(res, stage, task)
        self.drop_compiled(res)
        return res

    def ladder(
        self,
        job: str,
        stage: Stage,
        *,
        red: bool = False,
        tasks: list[Task] | None = None,
        limit_s: float = math.inf,
        gives_up: Callable[[str], str] | None = None,
        contradicts: Callable[[Worktree, str, list[CheckResult]], str] | None = None,
        objects: Callable[[Worktree], str] | None = None,
        refuses: Callable[[str, list[dict[str, str]]], str] | None = None,
        again: tuple[str, str] | None = None,
    ) -> dict[str, Any]:
        """``red``: the checks fail now, and making them pass is the job. ``tasks``: the split,
        so that no planner is asked. ``limit_s``: its time. ``gives_up`` and
        ``contradicts`` and ``objects``: as in Cascade; ``refuses``: as in Ladder. ``again``: a change and the last
        words about it, which stand for the first round (:class:`.Replayed`)."""
        if not discover(self.root)[0]:
            raise StageError("the project has no checks, so nothing could judge the work")
        c, worker = self.ladder_cfg, self.ruled()
        if again:
            worker = Replayed.of(worker, *again)

        def tidy(wt: Worktree, results: list[CheckResult], until: float) -> tuple[bool, str]:
            return self.tidy(stage, results, wt, until)

        res = (
            Ladder(
                self.root,
                replace(
                    c,
                    max_supervisor_calls=min(c.max_supervisor_calls, self.calls_left),
                    max_time_s=max(1.0, min(c.max_time_s, self.remaining(), limit_s)),
                    reproduce=False,  # it builds, and has a judge of its own
                    max_task_files=None,
                    max_task_lines=None,
                ),
                replace(self.cascade_cfg, review_local=False),  # for the same reason
                worker=worker,
                settings=self.settings,
                local_only=self.local_only,
                supervisors=self.supervisors,
                worktree_link=self.links,
                protected=self.protected(),
                owners=self.owners(),
                needs=needs_all(self.spec.features),
                tasks=None if tasks is None else [self.with_kept(t, stage) for t in tasks],
                fix_baseline=red,
                try_checks=not self.tried_in_a_task,
                climb_unchanged=red,
                tidy=tidy,
                gives_up=self.gives_up if red else gives_up,
                contradicts=contradicts,
                objects=objects,
                refuses=refuses,
                must=[] if red or tasks is not None else self.must_change(),
            )
            .run(job)
            .data
        )
        # Each piece of a build is a ladder: tried for the first, and again after a red one.
        self.tried_in_a_task = res["status"] in (*_USABLE, "no_change")
        self.account(res, stage)
        self.drop_compiled(res)
        if res["status"] == "failed" and res["diff"] and tasks is None:
            self.keep_diff(res, stage)
        self.keep_failed(res, stage)
        return res

    def keep_diff(self, res: Mapping[str, Any], stage: Stage) -> None:
        kept = self.kept_file(stage, "", res)
        kept.write_text(res["diff"], encoding="utf-8")
        self.notices.append(f"the work of the finished tasks, not applied: {kept}")

    def kept_file(self, stage: Stage, what: str, res: Mapping[str, Any]) -> Path:
        """A name of its own for each ladder: a later try replaces nothing. And for each
        task: ``a/1`` is not ``a 1``. ``what``: the task; "" = the finished ones."""
        part = "_finished"  # no task's: those have no "_"
        if what:
            digest = hashlib.sha256(what.encode("utf-8", "replace")).hexdigest()[:8]
            part = f"{re.sub(r'[^A-Za-z0-9.-]', '-', what)[:80]}-{digest}"
        name = f"{stage.name}_{part}_{res['ladder']}.diff"
        kept = state_file(self.root).with_name(name)
        kept.parent.mkdir(parents=True, exist_ok=True)
        return kept

    def keep_failed(self, res: Mapping[str, Any], stage: Stage) -> None:
        """The change of a task that failed is in no diff of the ladder, and its worktree is
        gone. It may be all but done, so it is kept beside the state of the run."""
        for t in res["tasks"]:
            if not str(t["diff"]).strip():
                continue
            kept = self.kept_file(stage, t["id"], res)
            why = " ".join(self.clean(str(t["error"] or t["status"])).split())
            head = [f"The task {t['id']} ({t['title']}) was not taken: {why}"]
            head += [_TUNED] if res["privacy"]["private_weights"] else []
            text = "\n".join([*head, "`git apply` takes this file as it is.", "", t["diff"]])
            kept.write_text(text, encoding="utf-8")
            self.notices.append(f"the work of the task {t['id']}, which {t['status']}: {kept}")

    def with_kept(self, task: Task, stage: Stage) -> Task:
        """``task`` with the last change that was not taken for it, in this run or the one
        before ``--resume``. Never one that a model with ``private_weights`` worked on."""
        name = self.kept_file(stage, task.id, {"ladder": "*"}).name
        found = sorted(state_file(self.root).parent.glob(name), key=lambda p: p.stat().st_mtime)
        texts = (p.read_text(encoding="utf-8", errors="replace") for p in reversed(found))
        text = next((t for t in texts if _TUNED not in t), "")
        if not text:
            return task
        said = redact(text)
        cut = "\n… (cut)" if len(said) > _KEPT_CHARS else ""
        note = (
            "This was tried before, and the change was not taken. It is NOT applied here. Use what "
            f"is right in it:\n{said[:_KEPT_CHARS]}{cut}"
        )
        return replace(task, instruction=f"{task.instruction}\n\n{note}")

    def refuse(self, stage: Stage, call: Mapping[str, Any], task: str = "") -> None:
        row = {k: str(call.get(k) or "") for k in ("tool", "target", "reason")}
        self.refused.append({**row, "stage": stage.name, "task": str(call.get("task") or task)})

    def account(self, res: dict[str, Any], stage: Stage, task: str = "") -> None:
        stage.add(res)
        lines = [x for t in res.get("tasks") or [] for x in self.clean(t.get("wrong_tests") or [])]
        self.unheard += [x for x in lines if x not in self.unheard]
        said = [x for x in dict.fromkeys(lines) if x not in self.claims]
        if said:
            self.claims += said
            write_state(self.root, {**read_state(self.root), "claims": self.claims})
        if res["privacy"].get("read_outside"):
            write_state(self.root, {**read_state(self.root), "read_outside": ["yes"]})
        if res.get("fetched"):
            write_state(self.root, {**read_state(self.root), "fetched": ["yes"]})
        self.calls_left -= int(res["supervisor_calls"])
        self.notices += [n for n in res["notices"] if n not in self.notices]
        self.by_rule = merge_by_rule([*self.by_rule, *res["refused_by_rule"]])
        for r in res["refused"]:
            self.refuse(stage, r, task)
            target = str(r.get("target") or "")
            install = r.get("tool") == "bash" and wants_install(target)
            if install and target not in self.refused_installs:
                self.refused_installs.append(target)
        for ran in res["commands"]:  # in a sandbox: its worktree had them, the project has not
            what = str(ran.get("command") or "")
            if ran.get("ran") and installs_new(what) and what not in self.refused_installs:
                self.refused_installs.append(self.clean(what))
        kind = str(res["kind"])
        stage.runs.append(
            {
                "kind": kind,
                "id": res[kind],
                **{
                    k: res[k]
                    for k in ("status", "error", "chain_end", "by_level", "rounds")
                    + ("supervisor_calls", "cost", "wall_s")
                },
            }
        )
        if res["status"] == "unreviewed":
            stage.status = "unreviewed"
            stage.detail = str(((res["chain_end"] or {}).get("cut") or {}).get("why") or "")

    def take(self, res: dict[str, Any]) -> None:
        if err := apply_diff(self.root, res["diff"]):
            raise StageError(f"the change cannot be applied: {err}")
        ignore_files(self.root, res["compiled"])

    def drop_compiled(self, res: dict[str, Any]) -> None:
        """Take compiled files out of a change: `make check` or an agent built
        them. Go stamps the commit into a program, so a committed one would
        differ after every stage."""
        res["diff"], res["files_changed"], added, changed = without_compiled(
            self.root, res["diff"], res["files_changed"]
        )
        res["compiled"] = added
        notes = [f"{n} is a compiled file: left out of the project" for n in added]
        notes += [f"{n} is a compiled file in the repository: not updated" for n in changed]
        self.notices += [n for n in notes if n not in self.notices]

    def relock(self) -> list[str]:
        """What is wrong with the lock files whose manifest (or which themselves)
        changed after the setup. A ``uv.lock`` is renewed when that needs no
        network and no new package; nothing else is installed or fetched."""
        base = stage_commit(self.root, "setup", self.base)
        diff = git(self.root, "diff", "--name-only", "-z", base, snapshot(self.root)).stdout
        changed = [Path(n) for n in diff.split("\0") if n]
        names = git(self.root, "ls-files", "-coz", "--exclude-standard").stdout.split("\0")
        out = []
        for lock in sorted({Path(n) for n in names if Path(n).name in MANIFESTS}):
            manifest = MANIFESTS[lock.name]
            touched = [p for p in changed if p.name == manifest and lock.parent in p.parents]
            if not plainfile.is_file(self.root, lock) or not (touched or lock in changed):
                continue
            if lock.name == "uv.lock":
                why = self.uv_lock(lock, base)
            elif manifest == "package.json" and lock.suffix == ".json":
                why = self.npm_lock(lock)
            else:
                note = f"{lock.parent / manifest} changed after the setup; whether {lock} still "
                note += "fits it was not checked"
                self.notices += [note] if note not in self.notices else []
                continue
            if why:
                out.append(
                    f"{lock} does not fit {lock.parent / manifest} any more: {why}\nNothing can "
                    f"be installed now: undo what was changed in {manifest} about dependencies, "
                    "the build system or the project's name and version"
                )
        return out

    def npm_lock(self, lock: Path) -> str:
        try:
            new = npm_unlocked(
                plainfile.read_text(self.root, lock.with_name("package.json")),
                plainfile.read_text(self.root, lock),
            )
        except (OSError, ValueError, AttributeError) as exc:
            return f"it cannot be read: {exc}"
        return f"not in the lock file: {', '.join(new)}" if new else ""

    def uv_lock(self, lock: Path, base: str) -> str:
        """Renew it in a copy, in the sandbox without a network."""
        tree = Worktree.create(self.root, f"lock-{secrets.token_hex(6)}", self.links)
        try:
            links = through_links(tree.path, tree.linked, tree.targets.values())
            command = f"cd {shlex.quote(str(lock.parent))} && {{ {UV_LOCK}; }}"
            res = run_offline(command, tree.path, self.cfg.setup, self.deadline, ro=links)
            if res.status not in ("ok", "failed") or res.exit_code == 127:
                note = f"whether {lock} still fits its pyproject.toml was not checked: "
                note += res.output[-300:] or res.status
                self.notices += [note] if note not in self.notices else []
                return ""
            if res.status == "failed":
                return f"`uv lock --offline` fails\n{res.output[-1500:]}"
            if not plainfile.is_file(tree.path, lock):
                return "`uv lock` left no lock file"
            text = plainfile.read_text(tree.path, lock)
            first = git(
                self.root, "cat-file", "blob", f"{base}:{lock.as_posix()}", check=False
            ).stdout
            if new := sorted(uv_packages(text) - uv_packages(first)):
                return f"it would need packages that the setup did not install: {', '.join(new)}"
            if text != plainfile.read_text(self.root, lock):
                (self.root / lock).write_text(text, encoding="utf-8")
                self.notices.append(f"{lock} renewed: its pyproject.toml changed after the setup")
            return ""
        finally:
            tree.remove()

    def write_checks(self, checks: list[Check]) -> None:
        rows = [c.row() for c in checks]
        head = "# What judges every change. Agents cannot edit this folder.\n"
        text = head + yaml.safe_dump({"checks": rows}, sort_keys=False)
        (self.root / CHECKS_FILE).write_text(text, encoding="utf-8")

    # -- the stages ----------------------------------------------------------------------
    def stage_init(self, stage: Stage) -> None:
        own = self.root / ".llm-gate"
        own.mkdir(parents=True, exist_ok=True)
        if not (self.root / ".git").exists():
            git(self.root, "init", "-q", "-b", "main")
            contained.remember(self.root, by="llm-gate new")
        write_state(self.root, {"approved": self.approved, "ran": []})
        (self.root / ".gitignore").write_text(GITIGNORE, encoding="utf-8")
        (self.root / SPEC_FILE).write_text(self.spec.to_yaml(), encoding="utf-8")
        rules = {"allow": {"bash": list(PROJECT_RULES)}}
        (own / "permissions.yaml").write_text(yaml.safe_dump(rules), encoding="utf-8")
        self.rules()

    def stage_setup(self, stage: Stage) -> None:
        state = read_state(self.root)
        names = list(self.cfg.setup.passed())
        if setup_env.added(names, state["pass_env"]):
            state["approved"] = []  # those were said to commands that get less
        state["approved"] = list(dict.fromkeys([*state["approved"], *self.approved]))
        state["pass_env"] = names
        write_state(self.root, state)
        # The same command may be there twice (one per service): keep the folder.
        keys = [f"{s.cwd}: {s.command}" for s in self.spec.setup]
        todo = [s for s, k in zip(self.spec.setup, keys, strict=True) if k not in state["ran"]]

        def ran(step: Any) -> None:
            state["ran"].append(f"{step.cwd}: {step.command}")
            write_state(self.root, state)

        results = run_setup(
            todo,
            self.root,
            self.cfg.setup,
            approved=state["approved"],
            base=self.settings.permissions,
            user_file=user_permissions_file(),
            deadline=self.deadline,
            runner=self.setup_runner,
            done=ran,
        )
        stage.runs = [r.as_dict() for r in results]
        for r in results:
            if r.status == "refused":
                self.refuse(stage, {"tool": "setup", "target": r.command, "reason": r.output})
        if results and results[-1].status != "ok":
            r = results[-1]
            raise StageError(f"`{r.command}` in {r.cwd}: {r.status}\n{r.output[-2000:]}")
        for where in self.drop_repositories():
            self.notices.append(f"a generator started its own git repository in {where}; removed")
        if found := self.passed_in_files():
            raise StageError(
                f"the setup commands wrote a secret, in this place: {found}. Nothing of this stage is "
                "committed. Change the command, or take the value out of the file"
            )
        self.links = self.linked()
        if stale := stale_sources(self.root, self.links):
            raise StageError(
                "the project itself is installed into its dependencies, so tests in a worktree "
                f"would run the old code: {', '.join(stale[:5])}. Install the dependencies only "
                "(for example `uv sync --no-install-project`, no npm workspaces)"
            )
        names = git(self.root, "ls-files", "-co", "--exclude-standard").stdout.splitlines()
        if self.spec.setup and not any(Path(n).name in LOCKFILES for n in names):
            self.notices.append("setup left no lock file: the dependencies' versions are not fixed")

    def passed_in_files(self, before: str = "HEAD", among: Iterable[str] | None = None) -> str:
        """The files that hold a value of ``new.setup.pass_env``, or are named or linked so: of
        those that git would take now and, with ``among``, that are named there. What the same
        file held in ``before`` is no news. Nothing is put into git for this."""
        passed = self.cfg.setup.passed()
        return passed_in_files(self.root, passed, before, among, self.leaves)

    def drop_repositories(self) -> list[str]:
        return drop_nested_repos(self.root)

    def stage_judge(self, stage: Stage) -> None:
        self.stage_deadline = time.monotonic() + self.judge_time()
        try:
            there = plainfile.is_file(self.root, self.place.makefile)
            problems = self.formatted(stage) if there else []
            if there and not problems:
                stage.detail = "the judge was there already"
            else:
                self.write_judge(stage, problems)
        finally:
            self.stage_deadline = math.inf
        self.write_checks([self.place.check, self.place.smoke])

    def judge_parts(self) -> int:
        """How many pieces of it models write, a feature's tests as one: its time."""
        return len(self.judge_jobs()) - 1 + len(self.spec.features)

    def judge_reviews(self) -> int:
        """How many of the tests a second model looks at (``llm-gate add`` only)."""
        return 0

    def judge_time(self) -> float:
        c = self.cfg
        writing = self.judge_parts() * c.judge_feature_s
        return c.judge_base_s + writing + self.judge_reviews() * c.judge_review_s

    def need_judge_time(self, left: str) -> None:
        """Stop the stage before the next model starts when its time is used up."""
        if self.stage_deadline <= time.monotonic() < self.deadline:
            c, n = self.cfg, self.judge_reviews()
            looks = f" + {n} × new.judge_review_s {c.judge_review_s:g}" if n else ""
            raise StageError(
                f"the judge stage has used up its {self.judge_time() / 60:g} minutes "
                f"(new.judge_base_s {c.judge_base_s:g} + {self.judge_parts()} × "
                f"new.judge_feature_s {c.judge_feature_s:g}{looks}). Not written or not good yet: {left}. "
                "What is written is kept, uncommitted; --resume goes on with the rest and gives "
                "the stage the same time again"
            )

    def facts(self) -> str:
        """What a worker of the judge would otherwise look for with its first steps."""
        folders = [s.path for s in self.spec.services]
        return Facts(self.root, folders, self.setup_ran()).text()

    def setup_ran(self) -> list[str]:
        return read_state(self.root)["ran"]

    def gate(self) -> list[str]:
        return judge_gate(self.root, self.spec, self.checks, self.place) or self.relock()

    def formatted(self, stage: Stage) -> list[str]:
        """The gate. When a red `make check` is all that is wrong and the
        project has a `format` target, that runs once and the gate looks again:
        no model is needed to add a blank line."""
        problems = self.gate()
        if (
            stage.format
            or len(problems) != 1
            or not problems[0].startswith(f"`{self.place.check.command}` {_CHECK_RED}")
            or not self.has_format(self.root)
        ):
            return problems
        try:
            ran, changed, detail = self.run_format()
        except (WorkspaceError, OSError, ValueError, subprocess.SubprocessError) as exc:
            ran, changed, detail = False, [], f"failed: {exc}"
        stage.format = {"ran": ran, "changed": changed, "detail": detail}
        said = f"`{self.place.format}` after a red `{self.place.check.command}`: {detail}"
        self.notices.append(said)
        self.say(f"      {said}")
        return self.gate() if changed else problems

    def has_format(self, root: Path) -> bool:
        text = plainfile.text(root, self.place.makefile)
        return "format" in _MAKE_TARGET.findall(text)

    def checked(self, checks: list[Check], stage: Stage) -> list[CheckResult]:
        """:meth:`checks`, once more when `make check` was red and :meth:`tidy` helped."""
        res = self.checks(checks)
        changed, said = self.tidy(stage, res)
        if said:
            self.notices += [said] if said not in self.notices else []
            self.say(f"      {said}")
        return self.checks(checks) if changed else res

    def tidy(
        self,
        stage: Stage,
        results: list[CheckResult],
        wt: Worktree | None = None,
        until: float = math.inf,
    ) -> tuple[bool, str]:
        """After the judge stage: when `make check` is among the red ``results``, run `make
        format` as :meth:`formatted` does, on the project or on the worktree ``wt`` of a
        task. What the builders may not change it may not either. (changed, what to tell)"""
        red = any(r.command == self.place.check.command and r.status == "fail" for r in results)
        root = self.root if wt is None else wt.path
        if not red or self.remaining() <= 0 or not self.has_format(root):
            return False, ""
        try:
            ran, changed, detail = self.run_format(wt, until, self.protected())
        except (WorkspaceError, OSError, ValueError, subprocess.SubprocessError) as exc:
            ran, changed, detail = False, [], f"failed: {exc}"
        with _FORMAT_LOCK:
            names = sorted({*stage.format.get("changed", ()), *changed})
            ran = ran or bool(stage.format.get("ran"))
            stage.format = {"ran": ran, "changed": names, "detail": detail}
        # A file that a formatter cannot read is what the red check says already.
        if detail.startswith(("changed nothing", "failed", "timeout")):
            return False, ""
        said = f"`{self.place.format}` after a red `{self.place.check.command}`: {detail}"
        return bool(changed), said

    def run_format(
        self, wt: Worktree | None = None, until: float = math.inf, closed: Iterable[str] = ()
    ) -> tuple[bool, list[str], str]:
        """(ran, files changed, what happened). It runs in a copy, in the
        sandbox without a network; only pure layout changes are taken over.
        ``wt``: there, not in the project. ``closed``: globs of files it may not change;
        the owner's own rules (:class:`.ladder.Rules`) hold always, and a file where
        lines may only be added is closed too."""
        root, names = (self.root, self.links) if wt is None else (wt.path, wt.linked)
        links = [(root / d).resolve() for d in names]
        tree = Worktree.create(root, f"format-{secrets.token_hex(6)}", names)
        try:
            try:  # as they were before a task could write there
                rules = Rules.load(self.root, root, (tree if wt is None else wt).base_tree)
            except SetupError as exc:
                return False, [], f"skipped, the rules about files cannot be read: {exc}"
            closed = (*closed, *rules.never, *rules.append_only)
            for d, real in tree.targets.items():  # the sandbox has only the last of a chain
                (tree.path / d).unlink()
                (tree.path / d).symlink_to(real, target_is_directory=real.is_dir())
            deadline = min(self.deadline, until, time.monotonic() + _FORMAT_TIMEOUT_S)
            setup, line = self.cfg.setup, self.place.format
            res = run_offline(line, tree.path, setup, deadline, ro=links, linked=bool(links))
            if res.status == "refused":
                return False, [], f"skipped, it runs only in the sandbox: {res.output}"
            if res.status != "ok":
                return True, [], f"{res.status}, nothing taken over: {res.output[-300:]}"
            diff, files = tree.diff()
            files = [{**f, "path": _plain(f["path"])} for f in files]
            names = [f["path"] for f in files]
            foreign = self.outside(files)
            foreign += [
                n
                for n in names
                if n not in foreign
                and any(path_matches(g, tree.path / n, tree.path) for g in closed)
            ]
            if foreign:
                return True, [], f"nothing taken over: it changed {', '.join(foreign[:5])}"
            if other := [n for n in names if not only_layout(n, root / n, tree.path / n)]:
                why = f"it changed more than the layout of {', '.join(other[:5])}"
                return True, [], f"nothing taken over: {why}"
            if err := apply_diff(root, diff):
                return True, [], f"its change cannot be applied: {err}"
            return True, names, f"changed {', '.join(names)}" if names else "changed nothing"
        finally:
            tree.remove()

    def ran_out(self, res: Mapping[str, Any]) -> str:
        """Did this judge cascade fail only because its worker ran out of steps or time?
        ``""``, or which. Not when Claude was asked."""
        end = res["chain_end"]
        cut = end["cut"] or {}
        # A run kept local, by its options or by the project's class: nothing leaves
        # when the gate judges. Not a budget cut, a missing supervisor, a lost gate or slot.
        local = cut.get("kind") in ("local_only", "privacy")
        bounds = local or end["reason"] in ("round limit", "time limit")
        stop = next((h["verdict"] for h in reversed(res["levels"]) if h["role"] == "worker"), "")
        if res["status"] != "failed" or res["supervisor_calls"] or not bounds:
            return ""
        return RAN_OUT.get(stop, "")

    def unfinished(self, res: Mapping[str, Any], stage: Stage, part: str) -> bool:
        """Did its worker run out (:meth:`ran_out`) and leave a change? Then the gate
        decides, not the worker's last word."""
        why = self.ran_out(res)
        if not why or not res["diff"].strip():
            return False
        cut = res["chain_end"]["cut"] or {}
        note = (
            f"{part}: not finished by its worker ({why}, {res['rounds']} round(s)); "
            "its work was taken as it is and judged by the gate"
        )
        self.notices.append(note)
        self.say(f"      {note}")
        stage.status = "unreviewed"
        stage.detail = stage.detail or str(cut.get("why") or "")
        return True

    def judge_part(self, name: str, job: str, stage: Stage) -> bool:
        """One cascade of the judge; False = its change was not taken."""
        testing = "" if name == _CONTRACTS else self.testing(self.judged_now())
        job += f"{self.advice()}{testing}\n\n{self.facts()}"
        res = self.cascade(job, stage, judged=False, task=name)
        rules = any(f["path"].startswith(".llm-gate/") for f in res["files_changed"])
        rules = rules or bool(self.outside(res["files_changed"]))
        # A change of the rules alone is asked for again, without it.
        status = res["rules_changed"].get("status", res["status"])
        if status not in (*_USABLE, "no_change") and (
            rules or not self.unfinished(res, stage, name)
        ):
            raise StageError(f"the judge could not be written: {res['error']}")
        if rules:
            return False
        self.take(res)
        return True

    def write_judge(self, stage: Stage, problems: list[str]) -> None:
        """The first round writes the parts one by one; a later one mends what
        the gate found. A resumed run does the parts again unless the last one is
        there. A contract that cannot be read is mended before the next part."""
        steps = self.judge_left()
        for _ in range(self.cfg.judge_rounds):
            if self.deadline <= time.monotonic():
                break
            if not steps:
                problems = problems or self.gate()
            taken = True
            for name, job in list(steps) or [(_MEND, self.mend_text(problems))]:
                if steps and problems:
                    job += "\n\nSome of it is there already, but this is wrong:\n" + "\n".join(
                        f"- {p}" for p in problems
                    )
                self.need_judge_time(", ".join(n for n, _ in steps) or "; ".join(problems)[:1500])
                taken = self.judge_part(name, job, stage)
                if not taken:
                    note = f"{self.not_yours}, so none of it was taken"
                    problems = [note, *(p for p in problems if p != note)]
                    break
                steps = steps[1:]
                self.hold_to_limits(name, stage)
                if name == _CONTRACTS and (bad := contract_problems(self.root, self.spec)):
                    # Once; what is still wrong then, the gate reports.
                    self.judge_part(name, self.mend_text(bad), stage)
            if not taken:
                continue
            problems = self.formatted(stage)
            if not problems:
                return
        raise self.not_good(problems)

    def judge_left(self) -> list[tuple[str, str]]:
        """The parts that nobody has written yet."""
        return [] if any((self.root / self.place.tests).glob("*")) else self.judge_jobs()

    def hold_to_limits(self, name: str, stage: Stage) -> None:
        """A look at what the part ``name`` left, before the next one."""

    def not_good(self, problems: list[str]) -> StageError:
        return StageError(
            "the judge is not good enough to build on (its files are left uncommitted; mend them "
            "and use --resume):\n" + "\n".join(f"- {p}" for p in problems)
        )

    def build_ladder(self, stage: Stage) -> dict[str, Any]:
        """The ladder of the features. When it fails and its workers call acceptance tests
        wrong, those are judged, and after a correction the ladder runs once more."""
        res = self.build_once(stage)
        if res["status"] not in _USABLE and (said := self.called_wrong()):
            (r,) = self.checks([self.place.acceptance])
            self.red = r.output
            if not self.dispute(stage, said, built=False):
                stage.status, stage.detail = "ok", ""
                res = self.build_once(stage)
        if res["status"] not in _USABLE:
            raise StageError(self.why(res))
        return res

    def build_once(self, stage: Stage) -> dict[str, Any]:
        return self.ladder(self.build_text() + self.advice(), stage)

    def stage_build(self, stage: Stage) -> None:
        self.take(self.build_ladder(stage))
        names = git(self.root, "ls-files", "-coz", "--exclude-standard").stdout.split("\0")
        self.notices += leftovers(sorted(n for n in names if plainfile.is_file(self.root, n)))[:10]
        self.relock()  # what it cannot mend is the next stage's to repair

    def why(self, res: dict[str, Any]) -> str:
        out = str(res["error"] or res["stop_reason"])
        if self.refused_installs:
            out += (
                "; agents wanted to install packages: "
                + ", ".join(self.refused_installs[:5])
                + " (install them in the project yourself, then use --resume)"
            )
        hint = "; see --repair-tests" if self.cfg.repair_tests == "off" else ""
        return f"{out}\n{findings(res, hint)}".rstrip()

    def stage_accept(self, stage: Stage) -> None:
        checks_file = self.root / CHECKS_FILE
        before = plainfile.read_text(self.root, CHECKS_FILE)
        disputed = self.cfg.repair_tests == "off"
        try:
            self.write_checks(self.place.all())
            left = self.cfg.accept_repairs
            while (problem := self.not_accepted()) or (stale := "\n".join(self.relock())):
                # A builder's word starts the dispute before another ladder works on a test
                # that nothing can pass. Tests that are kept go to that ladder.
                if problem and (said := self.called_wrong()) and not self.dispute(stage, said):
                    continue
                what = "the acceptance tests fail" if problem else "a lock file is out of date"
                what = self.outdated_what if self.outdated else what
                if problem and (why := self.hopeless(problem)):
                    raise StageError(f"{what}:\n{why}")
                if left <= 0:
                    error = f"{what}:\n{problem or stale}{self.may_be_closed()}"
                else:
                    left -= 1
                    stage.status, stage.detail = "ok", ""
                    job = self.accept_text() if problem else self.lock_text(stale)
                    res = self.ladder(job, stage, red=True, limit_s=self.mend_limit())
                    if res["status"] in _USABLE:
                        self.take(res)
                        continue
                    if why := self.gave_up():
                        raise StageError(f"{what}:\n{why}")
                    more = (
                        f"\n{self.outdated}" if self.outdated else "" if problem else f"\n{stale}"
                    )
                    error = f"{what}; {self.why(res)}{more}"
                if disputed or not problem:
                    raise StageError(error)
                disputed = True
                if why := self.dispute(stage):
                    raise StageError(f"{error}\nno acceptance test was corrected: {why}")
                # What is still red then is the product's, and nobody could mend it so far.
                left = max(left, min(1, self.cfg.accept_repairs))
        except BaseException:
            checks_file.write_text(before, encoding="utf-8")
            raise
        if self.corrected_locally():
            stage.status = "unreviewed"
            stage.detail = stage.detail or (
                "a local model corrected acceptance tests, and nobody reviewed that"
            )

    # -- is the test wrong? --------------------------------------------------------------
    def called_wrong(self) -> set[tuple[str, str]]:
        """The tests that a builder called wrong (``WRONG TEST``) and nobody judged yet: the
        file's name without its folder, and the test. None while nobody may correct one."""
        if self.cfg.repair_tests == "off":
            return set()
        out = set()
        for line in self.claims:
            file, name = named_test(line)
            out.add((Path(file).name, name))
        return out - {(Path(f).name, t) for f, t in self.judged}

    def dispute(
        self, stage: Stage, said: set[tuple[str, str]] | None = None, *, built: bool = True
    ) -> str:
        """Ask a judge, not the builder, whether the failing acceptance tests or the
        product is wrong, and take its correction when it weakens nothing. ``""``,
        or why no test was corrected. ``said``: only these, as :meth:`called_wrong` has
        them; then the answer is a notice too, for the run goes on without it."""
        nobody = self.no_judge()
        why = nobody or self.settled(stage, said, built)
        if said:
            self.heard(said)
            self.judged |= {x for x in said if self.thrown[x] != 1}
            if nobody:
                self.no_verdict |= dict.fromkeys(said, f"nobody judged that: {nobody}")
            if why:
                names = ", ".join(f"{f}::{t}" for f, t in sorted(said)[:5])
                who = "a new piece fails" if self.clash_text() else "a builder calls"
                wrong = "" if self.clash_text() else " wrong"
                note = f"{who} these acceptance tests{wrong}: {names}. Not corrected: "
                self.notices.append(note + _end_of(why))
        return why

    def no_judge(self) -> str:
        """Why nobody may judge a test now; ``""`` = somebody may."""
        mode = self.cfg.repair_tests
        if mode == "supervised" and not self.cloud():
            kept = "--local-only" if self.local_only else f"the class {self.privacy[0]}"
            return f"new.repair_tests is `supervised`, and Claude may not be asked ({kept})"
        if mode == "supervised" and self.calls_left <= 0:
            return "new.repair_tests is `supervised`, and new.max_supervisor_calls is reached"
        if self.remaining() <= 0:
            return "no time is left"
        return ""

    def settled(self, stage: Stage, said: set[tuple[str, str]] | None, built: bool) -> str:
        try:
            return self.disputed(stage, self.cfg.repair_tests, said, built)
        except (
            *(SetupError, WorkspaceError, ChecksError),
            *(OSError, ValueError, subprocess.SubprocessError),
        ) as exc:
            return str(exc)

    def disputed(
        self, stage: Stage, mode: str, claimed: set[tuple[str, str]] | None, built: bool
    ) -> str:
        files = self.acceptance_files()
        failing = failing_tests(self.red, files)
        if not failing:
            run = self.place.acceptance.command
            return f"the output of `{run}` names no failing test that llm-gate can read"
        judged = {(Path(f).name, t) for f, t in self.judged}
        bad = {
            (f, t)
            for f, t in failing
            if (claimed is None or (Path(f).name, t) in claimed) and (Path(f).name, t) not in judged
        }
        if not bad:
            if claimed is None:
                return "all that fail were held against the specification already"
            return "they do not fail, or are no tests of the project"
        self.judged |= bad
        self.heard(bad)
        allowed = used_by(files, {f for f, _ in bad})
        # An early refusal; the change itself is looked at in repair_problem(). `*` is
        # every file at the top, a new one too.
        names = git(self.root, "ls-files", "-coz", "--exclude-standard").stdout.split("\0")
        folders = sorted({n.split("/")[0] for n in names if "/" in n} - {"acceptance"})
        other = sorted(n for n in names if n.startswith("acceptance/") and n not in allowed)
        keep = dict.fromkeys(
            ["*", *(f"{d}/**" for d in folders), *other]
            + [p for p in self.protected() if p != "acceptance/**"]
        )
        self.say("      the failing acceptance tests are held against the specification")
        limits = (
            f"- A correction may change at most {repair_lines(self.cfg.repair_max_lines, len(bad))} "
            "lines, added and removed ones together, and at most "
            f"{self.cfg.repair_max_tests} tests and helpers. It may bring no new `if`, `return` or `try` into a test: a choice belongs in a "
            "helper. Anything else is thrown away, all of it.\n"
        )
        job = dispute_job(
            self.spec,
            sorted(bad),
            sorted(allowed),
            redact(self.red)[-6000:],
            "\n".join(_end_of(x) for x in self.claims_about(bad)[-10:]),
            self.place,
            self.commands_text(),
            built=built,
            limits=limits,
            clash=self.clash_text(),
        )

        def rows(verdict: str, changed: Iterable[tuple[str, str]], reason: str = "") -> None:
            changed = set(changed)
            for f, t in sorted({*bad, *changed}):
                own = said.get((Path(f).name, t), "")
                stage.repairs.append(
                    {
                        "test": t,
                        "file": f,
                        "verdict": verdict if (f, t) in changed else "kept",
                        "reason": _end_of((reason if (f, t) in changed else "") or own),
                    }
                )

        refused = ""  # why the first correction was not taken
        while True:
            res = self.cascade(
                job,
                stage,
                judged=False,
                task=_DISPUTE,
                deny=tuple(f"write:{p}" for p in self.dispute_closed(keep)),
                local_only=mode == "local",
                review=mode == "supervised",
            )
            said = verdicts(redact(res["final"]))
            if res["status"] == "no_change":
                rows("kept", ())
                answers = [(f, t, said.get((Path(f).name, t), "")) for f, t in sorted(bad)]
                why = "; ".join(f"{t}: {x}" for _, t, x in answers if x)
                # Who only gives up after a refusal has not said that the test is right.
                silent = {
                    (f, t)
                    for f, t, x in answers
                    if not x.startswith("kept") and (refused or (Path(f).name, t) in self.thrown)
                }
                self.held(bad - silent)
                lost = f"its correction was thrown away: {_end_of(refused)}" if refused else ""
                self.not_held(silent, lost)
                if silent:
                    before = refused or "a correction was thrown away before"
                    return f"{before}; the judge wrote no other one, and kept nothing"
                return "the judge keeps them all" + (f" ({_end_of(why)})" if why else "")
            if res["status"] not in _USABLE:
                why = f"the judge did not come to an end: {res['error']}"
                lost = f"its correction was thrown away: {_end_of(refused)}" if refused else why
                self.not_held(bad, lost)
                return why
            if res["diff"].strip() and (better := self.better_repair(res["diff"], files)):
                res["diff"] = better
            problem, changed = self.repair_problem(res, files, allowed, set(bad))
            again = bool(problem) and not refused and not self.no_judge()
            if not problem and mode == "supervised" and not res["review"]["done"]:
                cut = ((res["chain_end"] or {}).get("cut") or {}).get("why") or "no answer"
                problem = f"Claude did not approve the change: {cut}"
            if not problem:
                break
            rows("refused", changed or bad, problem)
            self.notices.append(f"a correction of acceptance tests was thrown away: {problem}")
            if not again:
                self.not_held(bad, f"its correction was thrown away: {_end_of(problem)}")
                return problem
            refused = problem
            job += thrown_away(problem, redact(res["diff"]))
            self.say("      the correction was thrown away, and the judge is told why")
        if err := apply_diff(self.root, res["diff"]):
            return f"the change cannot be applied: {err}"
        try:
            where = self.commit_repair(sorted({f["path"] for f in res["files_changed"]}), mode)
        except BaseException:  # else --resume would take it without a word
            apply_diff(self.root, res["diff"], reverse=True)
            raise
        rows("corrected", changed)
        self.held(bad)
        self.was_corrected |= {(Path(f).name, t) for f, t in bad}
        for f, t in sorted(changed):
            own = said.get((Path(f).name, t)) or "the judge gave no reason"
            by = "a local model" if mode == "local" else "a local model, approved by Claude"
            name = f"the acceptance test {f}::{t}" if t else f"{f}, a helper of acceptance tests,"
            self.notices.append(f"{name} was corrected by {by} (commit {where}): {_end_of(own)}")
        return ""

    def not_held(self, tests: Iterable[tuple[str, str]], why: str) -> None:
        """A dispute ended without a verdict on these tests. The next claim about them is
        judged; after a second such dispute none is."""
        for f, t in tests:
            key = (Path(f).name, t)
            self.thrown[key] += 1
            self.no_verdict[key] = why or self.no_verdict[key]
            if self.thrown[key] == 1:
                self.judged = {x for x in self.judged if (Path(x[0]).name, x[1]) != key}

    def held(self, tests: Iterable[tuple[str, str]]) -> None:
        for key in ((Path(f).name, t) for f, t in tests):
            self.thrown.pop(key, None)
            self.no_verdict.pop(key, None)
            self.was_corrected.discard(key)

    def unjudged(self, claim: str) -> str:
        """What became of a claim that no judge decided."""
        file, name = named_test(claim)
        key = (Path(file).name, name)
        since = " since it was corrected" if key in self.was_corrected else ""
        return self.no_verdict.get(key, f"nobody judged that{since}")

    def heard(self, tests: Iterable[tuple[str, str]]) -> None:
        """What was said of these tests has its answer."""
        names = {(Path(f).name, t) for f, t in tests}
        self.unheard = [
            x for x in self.unheard if (Path((of := named_test(x))[0]).name, of[1]) not in names
        ]

    def claims_about(self, bad: Iterable[tuple[str, str]]) -> list[str]:
        """What was said of these tests; all that was said when nothing names one of them."""
        names = {(Path(f).name, t) for f, t in bad}
        said = [(x, named_test(x)) for x in self.claims]
        return [x for x, (f, t) in said if (Path(f).name, t) in names] or self.claims

    def clash_text(self) -> str:
        """What the judge of a dispute hears first when the tests fail only together with a work
        that is not taken yet; ``""`` = they fail in the project as it is."""
        return ""

    def clashes_still(self, texts: Mapping[str, str]) -> str:
        """Why the corrected files do not settle such a clash; ``""`` = they do, or there is
        none."""
        return ""

    def dispute_closed(self, keep: Iterable[str]) -> Iterable[str]:
        """What the judge of a dispute is refused at once."""
        return keep

    def acceptance_files(self) -> dict[str, str]:
        """What git knows below ``acceptance/``, as text; other files are left out."""
        out = {}
        for n in git(self.root, "ls-files", "-z", "--", self.place.tests).stdout.split("\0"):
            try:
                if n:
                    out[n] = plainfile.read_bytes(self.root, n, 1_000_000).decode("utf-8")
            except (OSError, UnicodeDecodeError):
                continue
        return out

    def repair_problem(
        self,
        res: Mapping[str, Any],
        files: Mapping[str, str],
        allowed: set[str],
        bad: set[tuple[str, str]],
    ) -> tuple[str, list[tuple[str, str]]]:
        """Why a correction may not be taken (``""`` = it may), and what it changed:
        (file, test), without a test for what is outside of them."""
        touched = res["files_changed"]
        if other := [f["path"] for f in touched if f["path"] not in allowed]:
            what = "it changes files that no failing test uses"
            return f"{what}: {', '.join(other[:5])}", []
        if gone := [f["path"] for f in touched if f["change"] != "modified"]:
            return f"it adds or deletes files: {', '.join(gone[:5])}", []
        lines = sum(map(len, _diff_lines(res["diff"])))
        if lines > (most := repair_lines(self.cfg.repair_max_lines, len(bad))):
            limit = f"new.repair_max_lines is {self.cfg.repair_max_lines}"
            return (
                f"it changes {lines} lines; {most} are the most for {len(bad)} tests ({limit})",
                [],
            )
        tree = Worktree.create(self.root, f"repair-{secrets.token_hex(6)}", self.links)
        try:
            if err := apply_diff(tree.path, res["diff"]):
                return f"it cannot be applied: {err}", []
            new = dict(files)
            changes: dict[str, Change] = {}
            for name in (f["path"] for f in touched):
                was, now = self.root / name, tree.path / name
                if now.is_symlink() or now.stat().st_mode != was.stat().st_mode:
                    return f"it changes the kind or the mode of {name}", []
                new[name] = plainfile.read_bytes(tree.path, name).decode("utf-8")
                if lines > _REPAIR_LINES and (why := written_anew(name, files[name], new[name])):
                    return why, []
                failing = {t for f, t in bad if f == name}
                changes[name] = weakened(name, files[name], new[name], failing)
                if name.endswith(_JS_KINDS):  # no program can pass it: the same fault again
                    said = page_taken(new[name]) or acts_on_copy(new[name])
                    changes[name].problems += [f"{name}, {said}"] if said else []
                    if wide := self.asks_whole_page(name, new[name], files[name]):
                        changes[name].problems.append(f"{name}: {wide}")
            changed = [(n, t) for n, c in changes.items() for t in c.tests]
            shared = [(n, "") for n, c in changes.items() if c.shared]
            every = [*changed, *shared]
            found = [p for c in changes.values() for p in c.problems]
            # A feature that had no test before is not this correction's doing.
            had = unnamed_features(self.spec, "\n".join(files.values()))
            now = unnamed_features(self.spec, "\n".join(new.values()))
            found += [x for x in now if x not in had]
            if found:
                return "; ".join(found[:5]), every
            if len(every) > self.cfg.repair_max_tests:
                limit = f"new.repair_max_tests is {self.cfg.repair_max_tests}"
                return f"it changes {len(every)} tests and helpers; {limit}", every
            why = self.proves_nothing(tree, files, new, changed, bool(shared))
            return why or self.clashes_still({n: new[n] for n in changes}), every
        finally:
            tree.remove()

    def better_repair(self, diff: str, files: Mapping[str, str]) -> str:
        """A correction with what llm-gate can mend in it itself; ``""`` = there is no such thing.
        ``files``: the tests before it."""
        return ""

    def asks_whole_page(self, name: str, text: str, before: str = "") -> str:
        """What to say of the queries in a page test that another feature can break
        (:mod:`.pagewide`). ``before``: only of those that this text did not have."""
        known = {w.query for w in wide_queries(before)}
        wide = [w for w in wide_queries(text) if w.query not in known]
        return too_wide_words(wide) if wide else ""

    def proves_nothing(
        self,
        tree: Worktree,
        old: Mapping[str, str],
        new: Mapping[str, str],
        changed: list[tuple[str, str]],
        shared: bool,
    ) -> str:
        """Run the acceptance tests where nothing is built: the judge's own commit, in
        ``tree``. A corrected test must fail there. When a helper changed, so must
        every test that failed there before."""
        commit = stage_commit(self.root, "judge", self.base)
        if not commit:
            return "the commit of the judge is not there to try it on"
        git(tree.path, "read-tree", "-u", "--reset", commit)
        policy = self.rules().for_run(tree.path, links=tree.targets, returns_diff=True)
        policy.grant("bash", self.place.acceptance.command)

        def failing(files: Mapping[str, str]) -> set[tuple[str, str]]:
            for name, text in files.items():
                p = tree.path / name
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(text.encode("utf-8"))
            # Python would take a compiled file of the same second and size for the new one.
            for cache in list((tree.path / self.place.tests).rglob("__pycache__")):
                shutil.rmtree(cache, ignore_errors=True)
            (r,) = run_checks(
                [self.place.acceptance],
                tree.path,
                policy,
                output_chars=_GATE_OUTPUT,
                deadline=self.deadline,
            )
            if r.status not in ("pass", "fail"):
                raise WorkspaceError(
                    f"`{r.command}` where nothing is built: {r.status}\n{r.output[-500:]}"
                )
            return {k for k, itself in failing_tests(r.output, files).items() if itself}

        must = set(changed) | (failing(old) if shared else set())
        if passes := sorted(must - failing(new)):
            names = ", ".join(f"{f}::{t}" for f, t in passes[:5])
            return f"where nothing is built, these tests do not fail any more: {names}"
        return ""

    def commit_repair(self, files: list[str], mode: str, why: str = "") -> str:
        """A commit of its own, with nothing else in it."""
        git(self.root, "add", "--", *files)
        said = f"{why}\n\n" if why else ""
        message = f"llm-gate new: acceptance tests corrected\n\n{said}{_REPAIR_TRAILER}: {mode}"
        git(self.root, "commit", "--no-gpg-sign", "-q", "-m", message, env=_GIT_ID)
        return git(self.root, "rev-parse", "--short", "HEAD").stdout.strip()

    def corrected_locally(self) -> bool:
        """Did a local model alone correct a test, in this run or an earlier one?"""
        where = f"{self.base}..HEAD" if self.base else "HEAD"
        grep = f"--grep=^{_REPAIR_TRAILER}: local$"
        r = git(self.root, "log", "-1", "--format=%H", grep, where)
        return bool(r.stdout.strip())

    def not_accepted(self) -> str:
        stage = self.stages[-1] if self.stages else Stage("accept")
        accept = stage.name == "accept"
        checks = self.place.all()
        res = self.checked(checks, stage) if accept else self.checks(checks)
        self.red = res[-1].output
        if bad := [r for r in res if not r.ok]:
            return "\n".join(f"`{r.command}`: {r.status}\n{r.output[-2000:]}" for r in bad)
        passed, _ = count_tests(res[-1].output)
        if passed < len(self.spec.features):
            return f"`{res[-1].command}` shows only {passed} passed test(s)"
        return ""

    def unproved(self, stage: Stage, wrong: Mapping[str, list[str]]) -> None:
        """What a document still names that is not there: for the person, who can cross it out
        or build it. llm-gate rewrites no prose."""
        if not wrong:
            return
        for name, claims in wrong.items():
            self.notices.append(f"{name} names what does not exist: {'; '.join(claims[:20])}")
        stage.status = "unreviewed"
        stage.detail = stage.detail or "the documentation names what does not exist (see notices)"

    def stage_docs(self, stage: Stage) -> None:
        problems: list[str] = []
        wrong: dict[str, list[str]] = {}
        for _ in range(2):
            job = f"{docs_job(self.spec)}\n\n{self.facts()}"
            if problems:
                job += "\n\nThis was wrong:\n" + "\n".join(f"- {p}" for p in problems)
            stage.status, stage.detail = "ok", ""
            res = self.cascade(job, stage, judged=True)
            status = res["rules_changed"].get("status", res["status"])
            if status not in (*_USABLE, "no_change"):
                raise StageError(f"the documentation could not be written: {res['error']}")
            other = [
                f["path"]
                for f in res["files_changed"]
                if not (f["path"].endswith(".md") or f["path"].startswith("docs/"))
                or f["path"].startswith(("acceptance/", ".llm-gate/"))
            ]
            if other:
                problems = hard = [f"only documentation may change, not {', '.join(other[:5])}"]
                continue
            self.take(res)
            hard = docs_problems(self.root)
            names = ("README.md", "AGENTS.md")
            wrong = {n: said for n in names if (said := false_claims(self.root, n))}
            problems = [*hard, *(f"{n}: {x}" for n, said in wrong.items() for x in said)]
            if not problems:
                break
        if hard:
            raise StageError("; ".join(hard))
        self.unproved(stage, wrong)
        self.notices += [
            x for n in ("README.md", "AGENTS.md") for x in doubtful_counts(self.root, n)
        ]
        if problem := self.not_accepted():
            raise StageError(f"the finished project does not pass its checks:\n{problem}")


__all__ = [
    "NEW_SCHEMA",
    "PROJECT_MK",
    "PROJECT_RULES",
    "REPAIRS",
    "ROOT_PLACE",
    "STAGES",
    "GenerateResult",
    "Generator",
    "NewConfig",
    "Place",
    "Stage",
    "StageError",
    "count_tests",
    "docs_problems",
    "highest_level",
    "installed",
    "judge_gate",
    "only_layout",
    "protected_paths",
    "read_state",
    "stages_done",
]

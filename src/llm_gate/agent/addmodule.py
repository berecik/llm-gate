# SPDX-License-Identifier: AGPL-3.0-or-later
"""Building a new module into an existing project (``llm-gate add``). See
docs/NEW-PROJECT.md §9.

The stages are those of a new project (:mod:`.generate`). What differs:

* All work happens on a branch, in a git worktree of llm-gate's own. The owner's working
  tree, index and other branches are not touched; what else changed there during the run
  fails it, as in a ladder with ``--branch``.
* The judge of the module is ``acceptance/<id>.mk`` and ``acceptance/<id>/``. The project's
  own checks run beside it at every step and must stay green. Where a :class:`.Kit` fits what
  is installed, llm-gate writes the makefile, the smoke test and the smallest program, and a
  model writes one short test file for each feature (:meth:`AddGenerator.write_judge`).
* Everything outside the module's folder is closed to the agents, but for the files of
  patches that the person approved, one by one.
* A generator that the person approved writes the folders it owns (:mod:`.owned`): no agent
  may write there, and it may write nowhere else.
* Files that all share (the Makefile, the example environment, README, AGENTS.md) are
  changed by code, not by a model: one marked section each.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import secrets
import shlex
import shutil
import subprocess
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import unquote

import yaml

from llm_gate import paths
from llm_gate.agent import djangoapp, owned, plainfile, privacy_registry, setup_env, starts
from llm_gate.agent.branches import check_branch, identity
from llm_gate.agent.cascade import LocalWorker, classify_project, cloud_allowed
from llm_gate.agent.checks import (
    _MAKE_TARGET,
    CHECKS_FILE,
    Check,
    CheckResult,
    ChecksError,
    _decide,
    _from_file,
    discover,
)
from llm_gate.agent.docsclaims import doubtful_counts, false_claims
from llm_gate.agent.generate import (
    _CONTRACTS,
    _IF_WRONG,
    _TRAILER,
    _USABLE,
    PROJECT_RULES,
    GenerateResult,
    Place,
    Stage,
    StageError,
    _end_of,
    contract_problems,
    installed,
    judge_gate,
    leftovers,
    read_state,
    replace_file,
    stage_commit,
    stages_done,
    state_file,
    unnamed_features,
    write_state,
)
from llm_gate.agent.gitrun import filtered
from llm_gate.agent.handover import (
    Install,
    clean_file,
    has_readme,
    install_steps,
    make_section,
    root_readme,
)
from llm_gate.agent.headless import SetupError
from llm_gate.agent.judgekit import (
    HEADER,
    Facts,
    Kit,
    database_problem,
    django_home,
    kit_for,
    live_example,
    node_scripts,
    own_database,
    runner_names,
    slug,
)
from llm_gate.agent.kitjudge import KitJudge, NoReply, TestPart, closed_paths
from llm_gate.agent.ladder import Rules as Protected
from llm_gate.agent.ladder import Task
from llm_gate.agent.livestart import Start, find_start
from llm_gate.agent.modulespec import (
    MODULES,
    READS,
    ModuleSpec,
    Patch,
    agents_write,
    contract_text,
    link_in,
    map_file,
    marks,
    patch_problem,
    path_problem,
    spec_file,
    spec_mark,
)
from llm_gate.agent.openings import NOT_OPEN_FORM, blamed, not_open, patch_entry
from llm_gate.agent.permissions import Policy, lines_of_checks, parse_rule, path_matches
from llm_gate.agent.projectmap import Found, ProjectMap, env_key, is_example_env
from llm_gate.agent.rulesfile import Rules, with_rules
from llm_gate.agent.settings import parse_env, user_permissions_file
from llm_gate.agent.setup_env import URL_PASSWORD, searchable
from llm_gate.agent.setup_run import (
    LINKS_FILE,
    SetupResult,
    dependency_dirs,
    drop_nested_repos,
    named_links,
    refusal,
    run_setup,
    run_step,
    stale_sources,
    step_key,
)
from llm_gate.agent.spec import Feature, SetupStep, decided
from llm_gate.agent.testguard import read_tests, readable
from llm_gate.agent.treeguard import Guard, blobs, entries, is_folder, put, scan, unreadable
from llm_gate.agent.webtext import one_line
from llm_gate.agent.words import GENERATOR, PATCH, Words
from llm_gate.agent.workspace import (
    STATUS,
    WorkspaceError,
    Worktree,
    file_at,
    git,
    nested_repositories,
    shared_state,
    snapshot,
    tree_diff,
)
from llm_gate.knowledge.secrets import REDACTED, TOKEN_PATTERNS

RULES_FILE = ".llm-gate/permissions.yaml"
#: Of the rules of a new project those that only look; no target of the owner's Makefile.
_LOOKING = tuple(r for r in PROJECT_RULES if r.startswith("python "))
_IGNORE = (".venv/", "node_modules/", ".dart_tool/", "__pycache__/", "build/", "dist/") + (
    ".env",
    ".env.local",
    "coverage/",
    "*.log",
)
#: What the build of a package leaves, beside dist/ and build/.
_BUILDS = {
    "next": ".next/",
    "nuxt": ".nuxt/",
    "@sveltejs/kit": ".svelte-kit/",
    "typescript": "*.tsbuildinfo",
}
#: Whole values that are no secret although their key is named like one.
_NOT_OURS = (".git", ".hg", ".svn", ".jj", ".venv", "venv", "node_modules", ".dart_tool") + (
    *(".tox", ".nox", "site-packages", "__pycache__", "target", "vendor"),
)
_MAX_ENV = 300_000  # characters
_MAX_FOLDERS = 20_000
_MAKEFILE = "the module's makefile"
#: Lines of a makefile that a model wrote.
_MAKEFILE_LINES = 60
#: What the limits hold for, beside what :mod:`.testguard` can read; no data files.
_CODE = (".rs", ".dart", ".java", ".kt", ".rb", ".php", ".sh")
#: A command that failed for what is around it, not for the code that it reads: no agent
#: can mend that.
_AROUND = re.compile(
    r"connection (?:refused|failed|timed out)|could(?: not|n't) connect|can(?:not|'t) connect"
    r"|operation not permitted|permission denied|command not found|no space left"
    r"|name or service not known|(?:temporary failure in )?name resolution|\.s\.PGSQL\."
    r"|authentication failed|access denied",
    re.IGNORECASE,
)
#: In the commit of what a generator wrote: which one.
_GENERATOR_TRAILER = "llm-gate-generator"
#: In a commit that takes back all that a generator wrote before it.
_UNDONE_TRAILER = "llm-gate-takes-back"


# -- marked sections -------------------------------------------------------------------------


def with_section(text: str, name: str, body: str, *, comment: str = "#") -> str:
    """``text`` with one marked section; an older one of the same name is replaced, all
    else stays byte for byte."""
    end = " -->" if comment == "<!--" else ""
    first = f"{comment} >>> llm-gate add: {name} >>>{end}"
    last = f"{comment} <<< llm-gate add: {name} <<<{end}"
    block = f"{first}\n{body.rstrip()}\n{last}\n"
    old = re.compile(rf"^{re.escape(first)}\n.*?^{re.escape(last)}\n?", re.DOTALL | re.MULTILINE)
    if old.search(text):
        return old.sub(lambda _m: block, text, count=1)
    gap = "" if not text else "\n" if text.endswith("\n") else "\n\n"
    return f"{text}{gap}{block}"


# -- secrets do not travel -------------------------------------------------------------------


def env_files(project: Path) -> tuple[list[Path], bool]:
    """The environment files of the project by their names, wherever they are but in folders
    of installed packages and of version control; and whether that was all of them."""
    out: list[Path] = []
    for n, (folder, dirs, names) in enumerate(os.walk(project)):
        if n >= _MAX_FOLDERS:
            return out, False
        dirs[:] = sorted(d for d in dirs if d not in _NOT_OURS)
        if "pyvenv.cfg" in names:  # an environment of Python with another name
            dirs[:] = []
            continue
        out += [
            Path(folder) / x
            for x in sorted(names)
            if (x.startswith(".env") or x.endswith(".env")) and not is_example_env(x)
        ]
    return out, True


def secret_values(
    project: Path, secret: set[str], notices: list[str] | None = None
) -> dict[str, str]:
    """value -> its key, from the project's real environment files. The values are compared
    here and go nowhere: not to a model, not into a message; so a file that is a link is read
    as well. ``notices`` hears what was not looked at."""
    out: dict[str, str] = {}
    missed: list[str] = []

    def add(value: str, key: str) -> None:
        if searchable(value):
            out.setdefault(value, key)

    files, whole = env_files(project)
    for p in files:
        try:
            if not p.is_file():
                continue
            with p.open(encoding="utf-8", errors="replace") as f:
                text = f.read(_MAX_ENV + 1)
        except OSError:
            missed.append(p.relative_to(project).as_posix())
            continue
        if len(text) > _MAX_ENV:
            missed.append(p.relative_to(project).as_posix())
        for key, value in parse_env(text).items():
            # `KEY=value # a remark`: with it, and without
            for v in dict.fromkeys((value, re.sub(r"""(["']?)\s+#.*$""", r"\1", value))):
                v = v[1:-1] if len(v) > 1 and v[0] == v[-1] and v[0] in "'\"" else v
                if m := URL_PASSWORD.match(v):  # whatever the key is called
                    add(m[1], key)
                    add(unquote(m[1]), key)
                if key in secret or env_key(key)["secret"]:
                    add(v, key)
    if notices is not None and (missed or not whole):
        more = "" if whole else " and folders beyond the first " + str(_MAX_FOLDERS)
        notices.append(
            f"not all environment files were read for secrets, namely not these: {', '.join(missed[:5])}{more}"
        )
    return out


def leaks(root: Path, spec: ModuleSpec, values: Mapping[str, str]) -> list[str]:
    """Secrets in the files of a client module, which everybody who has the app can read."""
    if not spec.client:
        return []
    out = []
    names = git(root, "ls-files", "-coz", "--exclude-standard", "--", spec.path).stdout.split("\0")
    for n in sorted({x for x in names if x}):
        p = root / n
        if not plainfile.is_file(root, n) or p.stat().st_size > 2_000_000:
            continue
        name = PurePosixPath(n).name
        if (name == ".env" or name.startswith(".env.")) and not is_example_env(n):
            out.append(f"{n}: an environment file is part of a client; ship public values only")
        text = plainfile.text(root, n)
        if name == "pubspec.yaml" and re.search(r"^\s*-\s*[\"']?\S*\.env\b", text, re.MULTILINE):
            out.append(f"{n} bundles an environment file into the app")
        out += [
            f"{n} holds the value of the secret {key}" for v, key in values.items() if v in text
        ]
        for e in spec.env:
            given = rf"\b{re.escape(e.name)}\s*[:=]\s*[\"']?[^\s\"',;]{{4,}}"
            if not e.public and is_example_env(n) and re.search(given, text):
                out.append(f"{n} gives a value for the secret {e.name}")
    return list(dict.fromkeys(out))


# -- what is not the module's ----------------------------------------------------------------


def kept_files(project: Path, root: Path, tree: str, files: Iterable[str]) -> list[str]:
    """Those of ``files`` that ``.llm-gate/protected.yaml`` keeps from every change, or from
    all but new lines: what replaces a file, or mends a line of it, is neither."""
    files = list(files)
    rules = Protected.load(project, root, tree) if files else Protected()
    globs = (*rules.never, *rules.append_only)
    return [f for f in files if any(path_matches(g, root / f, root) for g in globs)]


def _through(link: str) -> str:
    return f"goes through a link ({link}), so it may lead out of the project" if link else ""


def written_services(
    m: ProjectMap, generators: Iterable[owned.TreeGenerator], module: str
) -> dict[str, dict[str, list[str]]]:
    """Service → generator → what it owns there; a folder ends with a slash. The project's root
    is no service here: its checks run anyway."""
    out: dict[str, dict[str, list[str]]] = {}
    near = sorted(m.services, key=lambda s: -len(s.path))
    for g in generators:
        for o, shown in (*((o, f"{o}/") for o in g.owns), *((f, f) for f in g.owns_files)):
            s = next((s for s in near if s.path != "." and owned.overlap(o, s.path)), None)
            if s and s.id != module:
                out.setdefault(s.id, {}).setdefault(g.id, []).append(shown)
    return out


# -- the generator ---------------------------------------------------------------------------


def branch_worktree(project: Path, branch: str) -> Path | None:
    """llm-gate's own worktree of ``branch``, kept from a run that did not end well."""
    return next((p for p, b in kept_runs(project) if b == branch), None)


def kept_runs(project: Path) -> list[tuple[Path, str]]:
    """(worktree, branch) of the runs in ``project`` that can be resumed."""
    base = (paths.state_root() / "agent" / "worktrees").resolve()
    out = []
    at = None
    for line in git(project, "worktree", "list", "--porcelain").stdout.splitlines():
        if line.startswith("worktree "):
            at = Path(line.removeprefix("worktree "))
        elif line.startswith("branch refs/heads/") and at is not None:
            ours = at.resolve().parent == base and at.name.startswith("add-")
            if ours and (at / ".git").is_file() and _state(at):
                out.append((at, line.removeprefix("branch refs/heads/")))
    return out


def _state_path(root: Path) -> Path:
    return state_file(root).with_name("add.json")


def _state(root: Path) -> dict[str, Any]:
    try:
        data = json.loads(_state_path(root).read_text(encoding="utf-8"))
        return data if isinstance(data, dict) and data.get("base") else {}
    except (OSError, ValueError, WorkspaceError):
        return {}


def save_state(root: Path, state: Mapping[str, Any]) -> None:
    p = _state_path(root)
    p.parent.mkdir(parents=True, exist_ok=True)
    replace_file(p, json.dumps({**_state(root), **state}))


def _is_run_of(key: str, gid: str) -> bool:
    """Is this mark of a command that has run (see :meth:`AddGenerator.run_trees`) one of the
    generator ``gid``?"""
    head, _, row = key.partition(": ")
    if not head.startswith("generator "):
        return False
    try:
        return bool(json.loads(row)["id"] == gid)
    except (ValueError, KeyError, TypeError):
        return False


@dataclass
class AddGenerator(KitJudge):
    """Builds ``spec`` into ``project`` on ``branch``. ``root`` is set by :meth:`open`."""

    project: Path = Path(".")
    branch: str = ""
    map: ProjectMap = field(default_factory=ProjectMap)
    allow: tuple[str, ...] = ()  # rules for this run, as of --allow
    resume: bool = False
    #: Runs a generator or its check; ``network``, ``ro`` and ``databases`` as for
    #: :func:`.run_step`, the last one only when it is true.
    tree_runner: Callable[..., SetupResult] = run_step
    #: The recipes that the model which wrote the plan was given (:meth:`.Recipe.row`).
    recipes_given: list[dict[str, Any]] = field(default_factory=list)
    #: The command that goes on with this run, with these ids of patches approved as well.
    again: Callable[[list[str]], str] | None = None
    #: Approved generators that cannot run here: their mark, and why. They are left out of this
    #: run (``approved`` is false), and the person's yes is kept.
    cannot_run: dict[str, str] = field(default_factory=dict)
    taken: str = ""  # the mark of the specification that the person gave as a file
    spec_at: str = ""  # the file that the person changes for that; "" = the one on the branch

    leaves = _IGNORE  # :meth:`ignore` writes it down after the setup commands
    kind = "add"
    not_yours = "the change touched files that are not the module's"

    def __post_init__(self) -> None:
        super().__post_init__()
        if not isinstance(self.spec, ModuleSpec):
            raise TypeError("a ModuleSpec is needed")
        self.module: ModuleSpec = self.spec
        mk = f"acceptance/{self.module.id}.mk"
        self.place = Place(mk, f"acceptance/{self.module.id}", f"make -f {mk}", self.module.id)
        self.existing: list[Check] = []
        self.of_project: list[str] = []  # folders that the project names (:func:`.named_links`)
        self.opened: list[str] = []  # what the agents of this stage may change
        self.before: dict[str, str] = {}
        self.shared: list[str] = []  # files of all that got a marked section
        self.made: list[str] = []  # those that llm-gate wrote as a whole
        self.values: dict[str, str] = {}
        self.runs: list[dict[str, Any]] = []  # of the generators, also in earlier runs
        self.current: dict[str, bool] = {}  # what their checks said last
        #: Since the last commit of a stage: files that llm-gate itself wrote, and the
        #: generators that ran.
        self.own_writes: set[str] = set()
        self.wrote: set[str] = set()
        self.kit: Kit | None = None  # None = a model writes the makefile
        self.starts: list[Start] = []  # of the services it uses; [] = no live test is asked for
        self.lasting: dict[str, Any] = {}  # the rules that the project keeps (:meth:`keep_rules`)
        self.live_asked = False  # was a missing live test given back already?
        #: Why the last generator failed: "around" = not for the code, "code" = maybe, "" = else
        self.tree_fault = ""
        #: The test file that has one more round when only its types are wrong, and that round.
        self.once_more: tuple[str, Callable[[str], bool]] | None = None
        self.untyped = False  # look at a test without its types
        self.last_said = ""  # what was wrong after that round
        #: Red tries and tests of other services in the last look: the service, whether a
        #: generator wrote there, where it ran, and what it said.
        self.red_services: list[tuple[Found, bool, str, CheckResult]] = []
        self.named: list[
            tuple[str, str]
        ] = []  # files that are not open, as a worker said: file, why

    # -- the branch ----------------------------------------------------------------------
    def open(self) -> None:
        """Make the branch and its worktree, or find those of a run to resume."""
        if raw := filtered(self.project):
            raise SetupError(
                f"a git filter rewrites {', '.join(raw[:3])} when they are committed, and llm-gate "
                "runs no filter: a branch made here would hold them wrongly"
            )
        path = self.module.path
        if why := path_problem(path) or _through(link_in(self.project, path)):
            raise SetupError(f"module.path: {path} {why}")
        named, _ = named_links(self.project)  # what is missing the command has said
        if home := next((d for d in named if owned.within(path, d)), ""):
            raise SetupError(
                f"module.path: {path} is in {home}, which {LINKS_FILE} names: that is linked for "
                "reading only"
            )
        self.before = shared_state(self.project)
        if self.resume:
            kept = branch_worktree(self.project, self.branch)
            if kept is None:
                raise SetupError(f"no run on the branch {self.branch!r} is kept")
            self.root = kept
            state = _state(kept)
            self.of_project = list(state.get("of_project") or [])  # what the run has linked so far
            self.base = str(state["base"])
            self.runs = list(state.get("generator_runs") or [])
            self.recover()
            self.drop_generated(state.get("generators") or [])
            self.save(self.decisions())
            names = list(self.cfg.setup.passed())
            more = {"approved": self.approved, "pass_env": names}
            write_state(self.root, {**read_state(self.root), **more})
            self.commit_spec()
        else:
            check_branch(self.project, self.branch, False)
            base = paths.state_root() / "agent" / "worktrees"
            base.mkdir(parents=True, exist_ok=True)
            name = re.sub(r"[^A-Za-z0-9_-]+", "-", self.branch)[:40]
            self.root = base / f"add-{name}-{secrets.token_hex(4)}"
            head = git(self.project, "rev-parse", "HEAD").stdout.strip()
            args = ("worktree", "add", "-q", "--no-track", "-b", self.branch)
            git(self.project, *args, str(self.root), head)
            self.root = self.root.resolve()
            state = {
                "base": head,
                "project": str(self.project),
                **self.decisions(),
            }
            self.save(state)
        state = _state(self.root)
        self.runs = list(state.get("generator_runs") or [])
        self.base = str(state["base"])
        rows: Any = state.get("checks") or []
        self.existing = [Check(**row) for row in rows]
        for d in dependency_dirs(self.project):  # what is installed, as every worktree has it
            here = self.root / d
            if here.parent.is_dir() and not here.exists() and not here.is_symlink():
                here.symlink_to(self.project / d, target_is_directory=True)
        self.link_named(named)
        self.values = secret_values(self.project, self.map.secret_keys(), self.notices)
        self.values = {**setup_env.searched(self.cfg.setup.passed()), **self.values}

    def link_named(self, named: list[str]) -> None:
        """Link the folders that the project names, and take away a link of an earlier run to
        one that it names no more: it would become a part of the branch."""
        for d in set(self.of_project) - {*named}:
            here = self.root / d
            if here.is_symlink() and os.readlink(here) == str(self.project / d):
                here.unlink()
        self.of_project = named
        self.save({"of_project": named})
        for d in named:
            here = self.root / d
            if link_in(self.root, d):
                continue  # it is there, or in a folder that is a link
            if here.exists():
                self.notices.append(f"{d} is not linked: the branch has a folder of its own there")
                continue
            here.parent.mkdir(parents=True, exist_ok=True)
            here.symlink_to(self.project / d, target_is_directory=True)

    def linked(self) -> list[str]:
        mine = [d for d in self.of_project if (self.root / d).is_symlink()]
        return list(dict.fromkeys([*super().linked(), *mine]))

    def commit_spec(self) -> None:
        """The person may have changed the specification of a kept run: that is no change of
        the stage that goes on."""
        name = spec_file(self.module.id)
        git(self.root, "read-tree", "HEAD")
        git(self.root, "add", "-f", "--", name)
        if git(self.root, "diff", "--cached", "--quiet", check=False).returncode == 0:
            return
        message = f"llm-gate add {self.module.id}: the specification was changed"
        args = ("commit", "--no-gpg-sign", "-q", "-m", message)
        git(self.root, *args, env=identity(self.project, "add"))

    def decisions(self) -> dict[str, Any]:
        """The person's word, for a run that goes on with this one."""
        before = _state(self.root).get("taken") or "" if self.resume else spec_mark(self.module)
        return {
            "taken": self.taken or before,
            "setup": [[s.cwd, s.command] for s in self.module.setup],
            "patches": [asdict(p) for p in self.module.patches],
            "generators": [asdict(g) for g in self.module.generators],
            "path": self.module.path,
            "words": self.words(),
            "cannot_run": self.cannot_run,
            "recipes_given": self.recipes_given,
        }

    def words(self) -> list[dict[str, Any]]:
        """Those that are kept, and what is said in this specification."""
        words = Words(list(_state(self.root).get("words") or []))
        for kind, mine in ((PATCH, self.module.patches), (GENERATOR, self.module.generators)):
            for e in mine:
                yes = isinstance(e, owned.TreeGenerator) and e.mark() in self.cannot_run
                word, had = yes or e.approved, words.same(kind, e)
                if had is None or had["approved"] != word or not words.has(kind, e):
                    gets = isinstance(e, owned.TreeGenerator) and e.passed
                    names = list(self.cfg.setup.passed()) if gets else []
                    words.add(kind, e, word, pass_env=names)
        return words.rows

    def save(self, state: Mapping[str, Any]) -> None:
        save_state(self.root, state)

    def rules(self) -> Policy:
        """The rules of the owner's project, also those that git does not know."""
        if self._rules is None:
            base, user = self.settings.permissions, user_permissions_file()
            try:
                self._rules = Policy.load(self.project, base, user)
            except ValueError as exc:
                raise SetupError(f"permissions: {exc}") from exc
            for s in self.map.services:  # those of one service are the owner's, too
                self._rules.own_lines |= lines_of_checks(self.project, s.path)
            self.settle_commands(self._rules, self.project)
        self.start_of_packages(self._rules)
        return self._rules

    def classify(self, done: list[str]) -> None:
        """The class of the real project counts for its worktree, in this run and, should
        the worktree be kept, for whoever works in it later."""
        self.privacy = classify_project(self.project, self.cascade_cfg)
        cls = self.privacy[0]
        here = {**self.cascade_cfg.privacy_projects, str(self.root): cls}
        self.cascade_cfg = replace(self.cascade_cfg, privacy_projects=here)
        if not cloud_allowed(cls, self.cascade_cfg):
            privacy_registry.record(self.root, cls, confirmed=False)
        more = [f"bash:{c}" for c in (*_LOOKING, self.place.format)]
        self.worker = replace(self.worker, allow=(*self.worker.allow, *more, *self.allow))

    def run(self) -> GenerateResult:
        self.open()
        try:
            res = super().run()
        except BaseException:
            self.keep_notices()
            if self.settle(failed=True):
                self.say(f"The branch {self.branch} and its worktree {self.root} are kept.")
            raise
        if moved := self.moved():
            res.data["error"] = "; ".join(x for x in (res.data["error"], moved) if x)
            res.data["status"], res.data["exit_code"] = "failed", 1
        if res.data["error"]:
            self.keep_notices()
        written = self.settle(failed=bool(res.data["error"]))
        res.data["branch"]["worktree"] = str(self.root) if self.root.exists() else ""
        res.data["branch"]["written"] = written
        return res

    def clean(self, what: Any) -> Any:
        """Also without the values of the project's own environment files."""
        what = super().clean(what)
        if isinstance(what, str):
            for value in sorted(self.values, key=len, reverse=True):
                what = what.replace(value, REDACTED)
        return what

    def own_file(self, name: str) -> Path:
        """Where llm-gate itself writes the file ``name``: in the worktree, through no link."""
        p = self.root / name
        why = _through(link_in(self.root, name))
        if why or not p.resolve().is_relative_to(self.root.resolve()):
            raise StageError(f"llm-gate does not write {name}: it {why or 'is outside'}")
        return p

    def keep_notices(self) -> None:
        """What was noticed so far, beside the state of a run that did not end well."""
        with contextlib.suppress(OSError, WorkspaceError, subprocess.SubprocessError):
            self.save({"notices": self.noticed()})

    def moved(self) -> str:
        """As in a ladder with ``--branch``: the owner's repository is what it was, but for
        this branch."""
        watched = Worktree(self.project, self.root, "", [], self.before)
        out = watched.moved(but=self.branch)
        self.notices += watched.notices
        return out

    def settle(self, *, failed: bool) -> bool:
        """Keep the worktree of a run to resume. Of one that finished no stage nothing
        stays, not even the branch; then ``False``."""
        written = git(self.root, "rev-parse", "HEAD").stdout.strip() != self.base
        if not failed or not written:
            self.close()
        if not written:
            git(self.project, "branch", "-D", "-q", self.branch, check=False)
        return written

    def close(self) -> None:
        r = git(self.project, "worktree", "remove", "--force", str(self.root), check=False)
        if r.returncode != 0 and self.root.exists():
            shutil.rmtree(self.root, ignore_errors=True)
            git(self.project, "worktree", "prune", check=False)

    def commit(self, name: str) -> str:
        """Everything but the linked folders of installed packages; what is in
        ``.llm-gate/`` also where the project ignores that folder. A file that the stage
        may not change fails it, however it came there."""
        # What the stage has made its work of; a run that goes on holds it against the
        # specification of then.
        self.save({"read": {**(_state(self.root).get("read") or {}), name: marks(self.module)}})
        links = [d for d in self.links if (self.root / d).is_symlink()]
        own = [n for n in (MODULES, CHECKS_FILE) if (self.root / n).exists()]
        own += [RULES_FILE] if RULES_FILE in self.own_writes else []
        if own:
            git(self.root, "add", "-f", "--", *own)
            tree = git(self.root, "write-tree").stdout.strip()
        else:
            tree = "HEAD"
        tree = snapshot(self.root, exclude=links, base=tree)
        if other := self.not_of_stage(name, self.changes("HEAD", tree)):
            raise StageError(
                f"the stage {name} would commit files that it may not change: "
                f"{', '.join(other[:5])}. Look at them in {self.root}, and take them back there "
                "before --resume"
            )
        git(self.root, "read-tree", tree)
        self.own_writes, self.wrote = set(), set()
        message = f"llm-gate add {self.module.id}: {name}\n\n{_TRAILER}: {name}"
        args = ("commit", "--no-gpg-sign", "--allow-empty", "-q", "-m", message)
        git(self.root, *args, env=identity(self.project, "add"))
        return git(self.root, "rev-parse", "--short", "HEAD").stdout.strip()

    def not_of_stage(self, stage: str, names: Iterable[str]) -> list[str]:
        """Those of these files that ``stage`` may not change. A look of its own at what is
        about to be committed, whatever the stage itself looked at before."""
        m = self.module
        may = {f"{m.path}/", *self.own_writes}
        if stage == "init":
            may = {spec_file(m.id), map_file(m.id)}
            may |= {c.path for c in m.contracts if m.derived and c.provider != m.id}
        elif stage == "judge":
            may |= set(self.judge_opened())
        elif stage in ("build", "accept"):
            may |= set(self.build_opened())
        ran = [g for g in m.generators if g.approved and g.id in self.wrote]
        folders = [o.rstrip("/") for o in may]
        return [
            n
            for n in names
            if not any(n == o or n.startswith(f"{o}/") for o in folders)
            and not any(g.owner_of(n) for g in ran)
        ]

    def result(self, error: str) -> GenerateResult:
        more = [*self.untested(), *([] if error else self.after_merge())]
        self.notices += [n for n in more if n not in self.notices]
        res = super().result(error)
        head = git(self.root, "rev-parse", "HEAD").stdout.strip()
        files = git(self.root, "diff", "--name-only", "-z", self.base, head).stdout.split("\0")
        changed = {f for f in files if f}
        res.data.update(
            {
                "project": str(self.project),
                "name": self.module.id,
                "branch": {
                    "name": self.branch,
                    "base": self.base,
                    "commit": head,
                    "files": len(changed),
                },
                "plan": self.module.as_dict(),
                "patches": [self.patch_row(p, changed) for p in self.module.patches],
                "generators": [self.generator_row(g) for g in self.module.generators],
                "follow_ups": self.follow_ups(),
                "recipes_given": self.recipes_given,
                "shared": self.shared,
                "permissions": self.lasting,
                "map": self.map.as_dict(),
                "applied": False,
            }
        )
        return res

    def passed_names(self) -> list[str]:
        gets = any(g.passed and g.approved for g in self.module.generators)
        return list(self.cfg.setup.passed()) if self.module.setup or gets else []

    def patch_row(self, p: Patch, changed: set[str]) -> dict[str, Any]:
        status = "not made" if p.approved else p.status
        if p.approved and any(n == f or n.startswith(f"{f}/") for f in p.files for n in changed):
            status = "applied"
        row = {k: v for k, v in asdict(p).items() if k != "approved"}
        return {**row, "status": status}

    def generator_row(self, g: owned.TreeGenerator) -> dict[str, Any]:
        runs = [
            {k: v for k, v in r.items() if k not in ("generator", "of")}
            for r in self.runs
            if r["generator"] == g.id
        ]
        return {
            **g.row(),
            "status": "cannot run" if g.mark() in self.cannot_run else g.status,
            "problem": self.cannot_run.get(g.mark(), ""),
            "runs": runs,
            "files_changed": sum(r["files"] for r in runs if r["status"] == "ok"),
            "current": self.current.get(g.id),
        }

    # -- what belongs to whom ------------------------------------------------------------
    def owners(self) -> Mapping[str, str]:
        return owned.owners(self.module.generators)

    def ruled(self) -> LocalWorker:
        """No agent of any stage writes in an owned folder. This is the early refusal; the
        change itself is looked at in :meth:`outside`."""
        worker = super().ruled()
        if not isinstance(worker, LocalWorker):
            return worker
        worker = replace(worker, deny=(*worker.deny, *(f"write:{o}" for o in self.owners())))
        if not (command := self.types_command()) or self.stages[-1].name != "judge":
            return worker
        # A rule is a prefix, so the second one keeps this to exactly these words.
        return replace(
            worker,
            allow=(*worker.allow, f"bash:{command}"),
            deny=(*worker.deny, f"bash:{command} *"),
        )

    def types_command(self) -> str:
        """What holds the tests' own types against the module's; ``""`` = nothing does."""
        return f"{self.place.make} {self.kit.types}" if self.kit and self.kit.types else ""

    def protected(self) -> tuple[str, ...]:
        base = git(self.root, "ls-tree", "-r", "-z", "--name-only", self.base).stdout.split("\0")
        opened = self.build_opened()
        closed = closed_paths([n for n in base if n], opened)
        more = [c.path for c in self.module.contracts if c.path not in opened]
        locks = [p for p in super().protected() if p.startswith("**/")]
        locks += runner_names([self.module.path])
        own = ("acceptance/**", ".llm-gate/**", *self.owners())
        return tuple(dict.fromkeys((*own, *closed, *more, *locks)))

    def build_opened(self) -> list[str]:
        return [f"{self.module.path}/", *(f for p in self.approved_patches() for f in p.files)]

    def approved_patches(self) -> list[Patch]:
        return [p for p in self.module.patches if p.approved]

    def judge_opened(self) -> list[str]:
        m = self.module
        return [f"{m.path}/", self.place.makefile, f"{self.place.tests}/", *m.provided()]

    def dispute_closed(self, keep: Iterable[str]) -> Iterable[str]:
        """Only other tests. The live test loads the module, and what Python compiles then
        would count as a change of a closed folder; :meth:`repair_problem` looks at the rest."""
        return [p for p in keep if p.startswith("acceptance/")]

    def outside(self, files: Iterable[Mapping[str, str]]) -> list[str]:
        """What this stage may not change, however it was changed."""
        opened = [o.rstrip("/") for o in self.opened]
        names = [f["path"] for f in files]
        generated = {n: w for n in names if (w := self.owner_note(n))}
        self.not_yours = "; ".join([type(self).not_yours, *dict.fromkeys(generated.values())])
        return [
            n
            for n in names
            if n in generated or not any(n == o or n.startswith(f"{o}/") for o in opened)
        ]

    def owner_note(self, name: str) -> str:
        """Who writes the file ``name`` instead of an agent; ``""`` = no generator."""
        return owned.note_of(name, self.owners())

    def take(self, res: dict[str, Any]) -> None:
        if other := self.outside(res["files_changed"]):
            notes = "".join(f"; {w}" for w in dict.fromkeys(map(self.owner_note, other)) if w)
            raise StageError(
                f"a change of files that this stage may not touch: {', '.join(other[:5])}{notes}"
            )
        super().take(res)
        if res["compiled"]:  # named in the project's .gitignore
            self.own_writes.add(".gitignore")
        if (stage := self.stages[-1].name) in ("build", "accept"):  # a build round has ended
            # What the agents did stays in the worktree, whatever fails from here on.
            mark = {"stage": stage, "of": self.asked_for(), "own": sorted(self.own_writes)}
            self.save({"built": {**mark, "trees": True}})
            self.after_build()

    def asked_for(self) -> str:
        """What the builders were asked to build, as one mark: another one is built anew."""
        m = self.module
        rows = [m.path, m.constraints, *map(asdict, m.features), *map(asdict, m.contracts)]
        said = json.dumps([rows, [asdict(p) for p in self.approved_patches()]], sort_keys=True)
        return hashlib.sha256(said.encode("utf-8")).hexdigest()

    def after_build(self) -> None:
        """The generators that follow a build round. When one fails, the features are not
        lost: ``built`` in the state of the run says that they are there."""
        try:
            self.run_trees("after_build")
        except StageError as exc:
            more = {
                "around": "It failed for what is around it, not for the code: mend that, and "
                "--resume runs only the generator and the checks again",
                "code": "--resume runs the generator and the checks again first; only what is "
                "red then goes to the agents",
            }.get(self.tree_fault, "--resume runs the generator and the checks again")
            said = "The features are built, and their code is kept in the worktree"
            raise StageError(f"{exc}\n{said}. {more}") from exc
        built = _state(self.root).get("built") or {}
        self.save({"built": {**built, "trees": False}})

    def built_before(self) -> str | None:
        """Of a build stage that goes on: ``None`` = the features are still to be built.
        Else they are there, from the last run; then the generators and the checks run, and
        this is what is red, ``""`` = nothing."""
        built = _state(self.root).get("built") or {}
        if built.get("stage") != "build" or built.get("of") != self.asked_for():
            return None
        links = [d for d in self.links if (self.root / d).is_symlink()]
        there = self.changes("HEAD", snapshot(self.root, exclude=links))
        folders = [o.rstrip("/") for o in self.build_opened()]
        if not any(n == o or n.startswith(f"{o}/") for n in there for o in folders):
            return None  # somebody took it out of the worktree
        self.say("      the features are built already: the generators and the checks run")
        self.own_writes |= set(built["own"])
        wrong, self.red_services = [], []
        if built["trees"]:
            try:
                self.after_build()
            except StageError as exc:
                if self.tree_fault != "code":
                    raise
                wrong.append(str(exc))
        checks = self.checked([self.place.check, self.place.smoke], self.stages[-1])
        wrong += [f"`{r.command}`: {r.status}\n{r.output[-2000:]}" for r in checks if not r.ok]
        wrong += self.own_checks() + leaks(self.root, self.module, self.values)
        wrong += self.module_secrets("HEAD")
        return "\n".join(wrong) or self.not_current()

    # -- commands that own folders -------------------------------------------------------
    def need_word(self, *when: str) -> None:
        """A generator that nobody said yes or no to stops the first stage that needs it.
        One that the person refused is left out."""
        for g in self.module.generators:
            if g.approved is None and set(when) & set(g.when):
                raise StageError(
                    f"the generator {g.id} needs your approval and nobody gave it: "
                    f"`{g.command}`, which may rewrite everything in {g.folders}. Approve it with "
                    "--allow-generators, or answer the question"
                )

    def targets(self) -> dict[str, Path]:
        """Only the links that :meth:`open` made: with them the rules know a program of the
        project's ``.venv`` as they do in the worktree of an agent."""
        return {
            d: (self.root / d).resolve()
            for d in dict.fromkeys([*dependency_dirs(self.project), *self.of_project])
            if (self.root / d).is_symlink()
            and os.readlink(self.root / d) == str(self.project / d)
            and not link_in(self.root, str(PurePosixPath(d).parent))
        }

    def tree_step(
        self, g: owned.TreeGenerator, step: SetupStep, *, network: bool, after_agents: bool
    ) -> SetupResult:
        """One of its command lines, as a setup command runs; what the project has
        installed can be read, for a generator that is part of it. Only through the links
        that :meth:`open` made: an agent may have made another one, to anywhere.
        ``after_agents``: see :func:`.run_step`. The script is started by its place in the
        worktree, and only when it is the one of the commit that the run began with."""
        ro = list(self.targets().values())
        user = user_permissions_file()
        line = self.script_line(g, step)

        def runner(s: SetupStep, root: Path, cfg: Any, deadline: float) -> SetupResult:
            if why := refusal(line, root, self.settings.permissions, user, s.cwd):
                return SetupResult(s.command, s.cwd, "refused", output=why)
            kw: dict[str, Any] = {"network": network, "ro": ro, "after_agents": after_agents}
            if g.databases:
                kw["databases"] = True
            r = self.tree_runner(replace(s, command=line), root, cfg, deadline, **kw)
            return replace(r, command=s.command)

        (r,) = run_setup(
            [step],
            self.root,
            self.cfg.setup,
            approved=[step_key(s) for s in g.steps()] if g.approved else [],
            base=self.settings.permissions,
            user_file=user,
            deadline=self.deadline,
            runner=runner,
        )
        return r

    def script_line(self, g: owned.TreeGenerator, step: SetupStep) -> str:
        """How the script of ``step`` is started now. :class:`StageError` when it is not the
        person's any more: a yes was for the code that they had."""
        self.tree_fault = ""
        tracked = owned.Tracked(self.root, self.base)
        places = agents_write(self.module, tracked.files)
        if why := owned.agents_code(step, places) or tracked.missing(step):
            raise StageError(f"the generator {g.id} did not run: `{step.command}` {why}")
        script = starts.read(step.command)
        if tracked.changed(script.file):
            raise StageError(
                f"the generator's script was changed: {script.file} is not as in the commit that "
                f"the run began with, so the generator {g.id} did not run. Put it back (git checkout "
                f"{self.base[:12]} -- {script.file} in {self.root}), or commit your change and start "
                "a new run"
            )
        return script.line(self.root)

    def run_trees(self, when: str) -> None:
        """Every approved generator of this moment, in order. In the setup each runs once,
        also when the stage is resumed."""
        for g in self.module.generators:
            if not g.approved or when not in g.when:
                continue
            key = f"generator {when}: {json.dumps(g.row(), sort_keys=True)}"
            if when == "after_build":
                self.run_tree(g, when)
            elif key not in read_state(self.root)["ran"]:
                self.run_tree(g, when)
                state = read_state(self.root)
                write_state(self.root, {**state, "ran": [*state["ran"], key]})

    def run_tree(self, g: owned.TreeGenerator, when: str) -> None:
        """Run it, look where it wrote, and commit that. A change anywhere else, also one that
        git does not show, or a run that fails, is taken back whole and fails the stage."""
        for o in g.owns:
            if why := owned.place_problem(self.root, o, self.rules()):
                raise StageError(f"the generator {g.id} may not own {o}: it {why}")
        if kept := kept_files(self.project, self.root, self.base, g.owns_files):
            raise StageError(
                f"the generator {g.id} may not own {kept[0]}: .llm-gate/protected.yaml keeps it"
            )
        for f in g.owns_files:
            if why := owned.file_problem(self.root, f, self.rules()):
                raise StageError(f"the generator {g.id} may not own {f}: it {why}")
        self.say(f"      generator {g.id} …")
        row: dict[str, Any] = {
            "generator": g.id,
            "of": g.mark(),
            "when": when,
            "status": "failed",
            "seconds": 0.0,
        }
        row.update({"files": 0, "commit": ""})
        inside = [*g.owns, self.module.path]
        guard = self.guard(f"the generator {g.id}", inside, files=g.owns_files)
        try:
            self.ran_tree(g, when, guard, row)
        except BaseException as exc:
            row.update({"status": "failed" if row["status"] == "ok" else row["status"]})
            row.update({"files": 0, "commit": ""})
            more = self.take_back(guard)
            if more and isinstance(exc, Exception):
                raise StageError(f"{exc}{more}") from exc
            raise
        finally:
            self.runs.append(row)
            self.save({"generator_runs": self.runs})
        self.wrote.add(g.id)
        guard.clear()

    def ran_tree(
        self, g: owned.TreeGenerator, when: str, guard: Guard, row: dict[str, Any]
    ) -> None:
        links = [d for d in self.links if (self.root / d).is_symlink()]
        nested = set(nested_repositories(self.root, guard.before, links))
        late = when == "after_build"
        network = g.online or (not late and not g.databases)
        r = self.tree_step(g, g.step(), network=network, after_agents=late)
        row.update({"status": r.status, "seconds": r.seconds})
        now, wrong = scan(self.root), []
        self.tree_fault = ""
        if r.status != "ok":
            around = r.status != "failed" or r.exit_code == 127 or _AROUND.search(r.output)
            self.tree_fault = "around" if around or database_problem(r.output) else "code"
            if r.status == "refused":
                call = {"tool": "generator", "target": r.command, "reason": r.output}
                self.refuse(self.stages[-1], call)
            wrong.append(
                f"the generator {g.id}, `{r.command}` in {r.cwd}: {r.status}\n{r.output[-2000:]}"
            )

        def bad(what: str, names: list[str]) -> None:
            if names:
                self.tree_fault = ""
                row["status"] = "wrote elsewhere"
                wrong.append(
                    f"the generator {g.id} {what}: {', '.join(names[:5])}. All that it did was "
                    "thrown away"
                )

        bad(
            f"changed files outside its folders ({g.folders}) and {self.module.path}/",
            guard.foreign(now, [g.cwd]),
        )
        if wrong:
            raise StageError("\n".join(wrong))
        closed = [n for n in guard.changed(now) if n in now and unreadable(now[n])]
        bad("left what cannot be read, or is neither file nor folder", closed)
        if not wrong:
            for n in sorted(set(nested_repositories(self.root, guard.before, links)) - nested):
                self.drop_repository(n)
                self.notices.append(f"the generator {g.id} started a repository in {n}: removed")
            if not late:
                self.ignore()
            now = scan(self.root)
        files = [n for n in guard.changed(now) if n in now and not is_folder(now[n])]
        mine = [n for n in files if g.owner_of(n)]
        bad("wrote files for secrets, namely these", [n for n in mine if owned.new_secret(n)])
        if wrong:
            raise StageError("\n".join(wrong))
        # Before git has a copy of it.
        if found := self.passed_in_files(guard.before, files):
            row["status"] = "wrote elsewhere"
            raise StageError(f"the generator {g.id} wrote a secret, in this place: {found}")
        after = snapshot(self.root, exclude=links, base=guard.before)
        changes = self.changes(guard.before, after)
        bad("changed files that are not its own", [n for n in changes if not guard.may_write(n)])
        places = [*guard.inside, *guard.files]
        bad("wrote a secret, in this place", self.secrets_in(guard.before, after, places))
        if wrong:
            raise StageError("\n".join(wrong))
        row["files"] = len(changes)
        row["commit"] = self.commit_tree(g, changes) if changes else ""
        known = {*entries(self.root, guard.before), *entries(self.root, after)}
        if unseen := [n for n in mine if n not in known]:
            more = f" and {len(unseen) - 5} more" if len(unseen) > 5 else ""
            note = (
                f"git ignores what the generator {g.id} wrote in {', '.join(unseen[:5])}{more}: it "
                "is not committed, and not there for the agents"
            )
            self.notices += [note] if note not in self.notices else []

    def drop_repository(self, name: str) -> None:
        for p in (self.root / name).iterdir():
            if p.name.casefold() == ".git":
                shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()

    # -- the way back --------------------------------------------------------------------
    def guard_folder(self) -> Path:
        return state_file(self.root).with_name("guard")

    def guard(
        self, what: str, inside: list[str], *, files: Iterable[str] = (), **extra: Any
    ) -> Guard:
        """The worktree as it is before ``what`` runs. It is written down first, so that a run
        which is killed in the middle can be taken back by the next one."""
        links = [d for d in self.links if (self.root / d).is_symlink()]
        before = snapshot(self.root, exclude=links)
        folder = self.guard_folder()
        return Guard.start(self.root, folder, what, before, inside, extra, files=list(files))

    def take_back(self, guard: Guard, skip: Iterable[str] = ()) -> str:
        """Put everything back; ``""``, or what is not as it was, as the end of a message.
        While a file outside is not, the guard stays, and no run goes on."""
        try:
            lost = guard.restore(skip)
            if "ran" in guard.extra:
                write_state(self.root, {**read_state(self.root), "ran": guard.extra["ran"]})
        except (OSError, ValueError, WorkspaceError, subprocess.SubprocessError) as exc:
            return f"\nNot all of it could be taken back: {exc}. --resume tries that again first"
        inside = [n for n in lost if guard.may_write(n)]
        if inside:
            self.notices.append(
                f"files that git ignores, changed or deleted by {guard.what}, could not be put "
                f"back: {', '.join(inside[:5])}"
            )
        outside = [n for n in lost if n not in inside]
        if there := [n for n in outside if os.path.lexists(self.root / n)]:
            return (
                "\ngit does not have these files and llm-gate had no copy, so they are as "
                f"{guard.what} left them: {', '.join(there[:5])}. Delete them in {self.root} before "
                "--resume"
            )
        guard.clear()
        if outside:
            return f"\nThese files, which git ignores, are gone: {', '.join(outside[:5])}"
        return ""

    def recover(self) -> None:
        """Take back what a command did whose run was killed. Nothing of it is taken over."""
        guard = Guard.left(self.root, self.guard_folder())
        if guard is None:
            return
        self.say(f"The last run was stopped while {guard.what} ran: what it did is taken back.")
        head = git(self.root, "rev-parse", "HEAD").stdout.strip()
        # The person may have changed the specification since.
        more = self.take_back(guard, skip=[spec_file(self.module.id)])
        if (self.guard_folder() / "guard.json").exists():
            raise SetupError(
                f"what {guard.what} did in a run that was stopped is there still.{more}"
            )
        if git(self.root, "rev-parse", "HEAD").stdout.strip() != head:
            # Its commit is not on the branch any more.
            made = git(self.root, "rev-list", f"{self.base}..HEAD").stdout.split()
            self.runs = [
                r
                for r in self.runs
                if not r["commit"] or any(c.startswith(r["commit"]) for c in made)
            ]
            self.save({"generator_runs": self.runs})
        self.notices.append(f"the last run was stopped while {guard.what} ran; taken back{more}")

    def drop_generated(self, before: list[dict[str, Any]]) -> None:
        """Take back the commits of generators that the person does not want any more, or
        that are not the ones they said yes to. ``before``: those of the last run."""
        # A run of an older llm-gate knows no `owns_files`.
        old = {r["id"]: {"owns_files": [], **r, "approved": None} for r in before}
        good = {
            g.id
            for g in self.module.generators
            if g.approved and old.get(g.id) == {**asdict(g), "approved": None}
        }
        same = {g.id: g.mark() for g in self.module.generators if g.id in good}
        for r in self.runs:  # an older llm-gate did not say of which command a run was
            r.setdefault("of", same.get(r["generator"], ""))
        fields = [
            f"%(trailers:key={k},valueonly,separator=%x2C)"
            for k in (_GENERATOR_TRAILER, _UNDONE_TRAILER)
        ]
        form = "--format=" + "%x09".join(["%H", *fields])
        todo: dict[str, list[str]] = {}
        undone: set[str] = set()
        for line in git(self.root, "log", form, f"{self.base}..HEAD").stdout.splitlines():
            sha, by, back = line.split("\t")  # the newest first
            undone |= {back} if back else set()
            if by and by not in good | undone:
                todo.setdefault(by, []).append(sha)
        for gid, commits in todo.items():
            self.revert(gid, commits)
        self.still_runs()

    def revert(self, gid: str, commits: list[str]) -> None:
        links = [d for d in self.linked() if (self.root / d).is_symlink()]
        guard = Guard.start(
            self.root,
            self.guard_folder(),
            f"the way back of the generator {gid}",
            snapshot(self.root, exclude=links),
            [],
        )
        head, disk = entries(self.root, "HEAD"), entries(self.root, guard.before)
        want: dict[str, tuple[str, str] | None] = {}
        other = []
        for c in commits:
            for name, (old, new) in self.diff_rows(f"{c}^", c).items():
                if want.get(name, head.get(name)) != new or disk.get(name) != head.get(name):
                    other.append(name)
                want[name] = old
        if other:
            guard.clear()
            raise SetupError(
                f"the generator {gid} is not approved any more, but what it wrote cannot be taken "
                f"back: {', '.join(sorted(set(other))[:5])} changed since. Approve it, or start again "
                f"without --resume (git branch -D {self.branch} after removing {self.root})"
            )
        put(self.root, want)
        rows = [f"{x[0]} {x[1]}\t{n}" if x else f"0 {'0' * 40}\t{n}" for n, x in want.items()]
        text = f"takes back generated by {gid}\n\n{_UNDONE_TRAILER}: {gid}"
        self.commit_rows(rows, text)
        for r in self.runs:
            if r["generator"] == gid and r["commit"]:
                r["status"] = "taken back"
        self.save({"generator_runs": self.runs})
        state = read_state(self.root)
        ran = [k for k in state["ran"] if not _is_run_of(k, gid)]
        write_state(self.root, {**state, "ran": ran})
        guard.clear()
        self.notices.append(f"the generator {gid} is not approved any more: its commits are undone")

    def has_run(self, g: owned.TreeGenerator) -> bool:
        """Well, and as it is defined now?"""
        return any(r["status"] == "ok" and r.get("of") == g.mark() for r in self.runs)

    def still_runs(self) -> None:
        """An approved generator that is another one than before must have a stage left."""
        done = stages_done(self.root, self.base)
        for g in self.module.generators:
            left = ("setup" not in done and set(g.when) - {"after_build"}) or (
                "accept" not in done and "after_build" in g.when
            )
            if g.approved and not left and not self.has_run(g):
                raise SetupError(
                    f"the generator {g.id} was changed or approved after the last stage that would "
                    "run it: take it out of the specification, or start again without --resume"
                )

    # -- what changed --------------------------------------------------------------------
    def diff_rows(
        self, before: str, after: str
    ) -> dict[str, tuple[tuple[str, str] | None, tuple[str, str] | None]]:
        """path -> (mode, object) before and after; ``None`` = it is not there"""
        raw = git(self.root, "diff-tree", "-r", "-z", "--no-renames", before, after).stdout
        cells = raw.split("\0")
        out = {}
        for meta, name in zip(cells[::2], cells[1::2], strict=False):
            old_mode, mode, old, new, _ = meta.lstrip(":").split()
            out[name] = (
                (old_mode, old) if old_mode.strip("0") else None,
                (mode, new) if mode.strip("0") else None,
            )
        return out

    def changes(self, before: str, after: str) -> dict[str, str]:
        """path -> its line for ``git update-index --index-info``"""
        return {
            n: f"{new[0]} {new[1]}\t{n}" if new else f"0 {'0' * 40}\t{n}"
            for n, (_, new) in self.diff_rows(before, after).items()
        }

    def secrets_in(
        self, before: str, after: str, folders: Iterable[str], *, shapes: bool = True
    ) -> list[str]:
        """The files in ``folders``, or named there, that got a secret between two trees: a value of the
        project's environment files, or (``shapes``) what is a credential by its form. With
        the name of the key, never with the value. What the same file held before is no news."""
        named = set(folders)
        heads = tuple(f"{f}/" for f in named)
        rows = [
            (n, old, new)
            for n, (old, new) in self.diff_rows(before, after).items()
            if (n in named or n.startswith(heads)) and new and new[0] != "160000"
        ]
        olds = [old[1] for _, old, _ in rows if old and old[0] != "160000"]
        was = blobs(self.root, olds)
        out = []
        for (n, old, _), data in zip(
            rows, blobs(self.root, [new[1] for _, _, new in rows]), strict=True
        ):
            first = next(was) if old and old[0] != "160000" else b""
            for value, key in self.values.items():
                v = value.encode("utf-8", "surrogateescape")
                if v in data and v not in first:
                    out.append(f"{n} holds the value of the secret {key}")
            text, past = (x.decode("utf-8", "replace") for x in (data, first))
            if shapes and any(m[0] not in past for p in TOKEN_PATTERNS for m in p.finditer(text)):
                out.append(f"{n} holds what looks like a key or a token")
        return out

    def module_secrets(self, since: str) -> list[str]:
        """Secrets in the module's folder, whatever its kind. Values of the project's own are
        looked for in all of it, forms only in what came after ``since``: the judge may have
        made up a token for a test."""
        links = [d for d in self.links if (self.root / d).is_symlink()]
        now, here = snapshot(self.root, exclude=links), [self.module.path]
        found = self.secrets_in(self.base, now, here, shapes=False)
        return list(dict.fromkeys([*found, *self.secrets_in(since, now, here)]))

    def commit_tree(self, g: owned.TreeGenerator, changes: Mapping[str, str]) -> str:
        """What the generator changed and nothing else: work of the stage that is not
        committed yet stays so."""
        text = f"generated by {g.id}\n\n{_GENERATOR_TRAILER}: {g.id}"
        return self.commit_rows(changes.values(), text)

    def commit_rows(self, rows: Iterable[str], text: str) -> str:
        # Removals first: a folder may stand where a file was.
        rows = sorted(rows, key=lambda row: not row.startswith("0 "))
        stdin = b"".join(os.fsencode(row) + b"\0" for row in rows)
        git(self.root, "read-tree", "HEAD")
        git(self.root, "update-index", "--add", "--replace", "-z", "--index-info", stdin=stdin)
        message = f"llm-gate add {self.module.id}: {text}"
        args = ("commit", "--no-gpg-sign", "--allow-empty", "-q", "-m", message)
        git(self.root, *args, env=identity(self.project, "add"))
        return git(self.root, "rev-parse", "--short", "HEAD").stdout.strip()

    def not_current(self) -> str:
        """The generators whose own check says that their folders are not current. What a
        check writes is taken back, wherever it is."""
        out = []
        for g in self.module.generators:
            if not (g.approved and g.check):
                continue
            inside, what = [*g.owns, self.module.path], f"the check of the generator {g.id}"
            guard = self.guard(what, inside, files=g.owns_files)
            more = ""
            try:
                step = SetupStep(g.check, g.cwd)
                r = self.tree_step(g, step, network=g.online, after_agents=True)
            finally:
                more = self.take_back(guard)
            if more:
                raise StageError(
                    f"the check of the generator {g.id}, `{g.check}`, wrote files.{more}"
                )
            self.current[g.id] = r.status == "ok"
            if r.status != "ok":
                out.append(
                    f"the check of the generator {g.id}, `{g.check}`: {r.status}\n"
                    f"{r.output[-2000:]}\nOnly `{g.command}` writes {g.folders}, and llm-gate runs "
                    f"it: change {self.module.path}/ so that it fits, not those files"
                )
        return "\n".join(out)

    # -- the checks ----------------------------------------------------------------------
    def own_checks(self) -> list[str]:
        """The project's own checks that are not green. By its own rules and those that the
        person gave with ``--allow``, as for the builders: nothing else allows them."""
        if not self.existing:
            return []
        return [
            f"the project's own check `{r.command}`: {r.status}\n{r.output[-2500:]}"
            for r in self.checks(self.existing, grant=False, allow=self.allow)
            if not r.ok
        ]

    def host_checks(self) -> list[Check]:
        """Where the project has no checks: those of the service that the module is a part of,
        run in its folder."""
        host = self.map.service(self.module.inside) if self.module.inside else None
        if host is None or host.path == ".":
            return []
        return [
            replace(c, cwd=str(PurePosixPath(host.path) / c.cwd))
            for c in discover(self.root, host.path)[0]
        ]

    def gate(self) -> list[str]:
        if gone := self.parts_missing():
            return gone
        out = judge_gate(self.root, self.spec, self.checks, self.place)
        if out:
            return out
        if self.kit is None and self.starts and not self.live_test():
            said = "no acceptance test has the word `live` in its name"
            if self.live_asked or self.cfg.judge_rounds < 2:
                self.no_live(f"{said}, and it was asked for")
            else:
                self.live_asked = True
                out.append(f"{said}. {self.live_text(self.module.features[0])}")
        out += leaks(self.root, self.module, self.values)
        hint = "\nIt was green before the module's judge was written."
        if self.kit is None:
            hint = (
                f"\nIt was green before. If it collects the tests in {self.place.tests}/ as well, give "
                "their files a name that its test runner does not look for (accept_api.py, not "
                "test_api.py) and name them in the command of the makefile."
            )
        out += [f"{x}{hint}" for x in self.own_checks()]
        return out or self.relock()

    def live_test(self) -> bool:
        """By the word in a name or title; what the test does is not known by that."""
        at = ("ls-files", "-coz", "--exclude-standard", "--", self.place.tests)
        for n in git(self.root, *at).stdout.split("\0"):
            p = self.root / n
            if not n or p.suffix == ".pyc" or not plainfile.is_file(self.root, n):
                continue
            text = plainfile.text(self.root, n)
            if re.search(r"(?<![a-z])live(?![a-z])|Live(?![a-z])", text):
                return True
        return False

    def write_checks(self, checks: list[Check]) -> None:
        """The project's checks and the module's in one file. The owner's file keeps its text
        where a section behind it says the same as writing it anew."""
        text = plainfile.text(self.root, "Makefile")
        by = re.search(rf"^(\w+): check-{re.escape(self.module.id)}$", text, re.MULTILINE)
        wired = by is not None and any(c.command == f"make {by[1]}" for c in self.existing)
        more = [c for c in checks if not (wired and c == self.place.check)]
        rows = [c.row() for c in more]
        p = self.own_file(CHECKS_FILE)
        p.parent.mkdir(exist_ok=True)
        self.own_writes.add(CHECKS_FILE)
        whole = [*self.existing, *more]
        old = git(self.root, "cat-file", "blob", f"{self.base}:{CHECKS_FILE}", check=False)
        if old.returncode == 0:
            for indent in ("", "  "):
                body = yaml.safe_dump(rows, sort_keys=False)
                body = "".join(f"{indent}{line}\n" for line in body.splitlines())
                text = with_section(old.stdout, self.module.id, body)
                p.write_text(text, encoding="utf-8")
                try:
                    if _from_file(p) == whole:
                        return
                except ValueError:
                    continue
            note = f"{CHECKS_FILE} was written anew: a section at its end would not have been read"
            self.notices += [note] if note not in self.notices else []
        everything = [c.row() for c in whole]
        head = "# What judges every change. Agents cannot edit this folder.\n"
        text = head + yaml.safe_dump({"checks": everything}, sort_keys=False)
        p.write_text(text, encoding="utf-8")

    def uv_lock(self, lock: Path, base: str) -> str:
        old = plainfile.read_bytes(self.root, lock)
        out = super().uv_lock(lock, base)
        if plainfile.read_bytes(self.root, lock) != old:
            self.own_writes.add(lock.as_posix())
        return out

    def share(self, name: str, body: str, *, comment: str = "#", make: bool = False) -> bool:
        """One marked section in a file that is there (``make``: or a new one)."""
        p = self.root / name
        there = plainfile.is_file(self.root, name)
        if not there and (not make or os.path.lexists(p)):
            return False
        old = plainfile.read_bytes(self.root, name).decode("utf-8") if there else ""
        p.write_bytes(with_section(old, self.module.id, body, comment=comment).encode("utf-8"))
        self.shared += [name] if name not in self.shared else []
        self.own_writes.add(name)
        return True

    # -- the stages ----------------------------------------------------------------------
    def stage_init(self, stage: Stage) -> None:
        write_state(self.root, {"approved": self.approved, "ran": []})
        self.rules()
        self.existing = discover(self.root)[0] or self.host_checks()
        self.save({"checks": [asdict(c) for c in self.existing]})
        if not self.existing:
            self.notices.append(
                "the project has no checks of its own (docs/CASCADE.md §1), so nothing can show "
                "that the rest of it still works"
            )
        if red := self.own_checks():
            raise StageError(
                "the project's checks must pass before anything is added. They run in a git "
                "worktree, without files that git ignores (.env); a check that is refused needs "
                "--allow:\n" + "\n".join(red)
            )
        if stale := stale_sources(self.project, dependency_dirs(self.project)):
            self.notices.append(
                f"the project is installed into its own environment ({', '.join(stale[:3])}): its "
                "checks here run the code of your working tree, not that of the branch"
            )
        own = self.own_file(MODULES)
        own.mkdir(parents=True, exist_ok=True)
        (self.root / spec_file(self.module.id)).write_text(self.spec.to_yaml(), encoding="utf-8")
        (self.root / map_file(self.module.id)).write_text(
            "# What llm-gate found in the project before it added this module.\n"
            + self.map.to_yaml(),
            encoding="utf-8",
        )
        if self.module.derived:
            for c in self.module.contracts:
                p = self.own_file(c.path)
                if c.provider != self.module.id and not p.exists():
                    p.parent.mkdir(parents=True, exist_ok=True)
                    p.write_text(contract_text(c.provider, self.module.derived), encoding="utf-8")
                    self.notices.append(f"{c.path} is derived from the code of {c.provider}")
                    break

    def stage_setup(self, stage: Stage) -> None:
        self.need_word("before_setup", "setup")
        self.try_neighbours()
        self.run_trees("before_setup")
        self.guarded_setup(stage)
        links = [d for d in self.links if (self.root / d).is_symlink()]
        self.ignore()
        before = git(self.root, "rev-parse", "HEAD^{tree}").stdout.strip()
        _, files = tree_diff(self.root, before, snapshot(self.root, exclude=links))
        path = self.module.path
        if other := [f["path"] for f in files if not f["path"].startswith(f"{path}/")]:
            raise StageError(
                f"the setup commands changed files outside {path}/: {', '.join(other[:5])} (a "
                "workspace of the package manager?). Use commands that keep to the module's folder, "
                "or put a code generator in a script, commit it, and list that under `generators`"
            )
        self.run_trees("setup")
        self.links = self.linked()
        # What a patch may still mend is asked again in `accept`.
        patched = {p.service for p in self.approved_patches()}
        if red := self.neighbours_broken(but=patched):
            raise StageError(self.hopeless(red) or red)

    def guarded_setup(self, stage: Stage) -> None:
        """The setup commands. What git does not show counts as well. When they wrote outside
        the module's folder, all that they did now is taken back, and they run again with
        --resume; else what a failed one did in that folder stays, for the next try."""
        ran = read_state(self.root)["ran"]
        guard = self.guard("the setup commands", [self.module.path], ran=ran)
        try:
            super().stage_setup(stage)
        except BaseException as exc:
            # A later try would take the file into git, and agents would read it.
            if found := self.passed_in_files():
                more = self.take_back(guard)
                if isinstance(exc, Exception):
                    said = str(exc) if found in str(exc) else f"{exc}\n{found}"
                    raise StageError(f"{said}\nAll that they did was taken back{more}") from exc
                raise
            self.setup_ended(guard, exc)
            raise
        self.setup_ended(guard, None)

    def setup_ended(self, guard: Guard, failed: BaseException | None) -> None:
        path = self.module.path
        cwds = [s.cwd for s in self.spec.setup]
        foreign = guard.foreign(scan(self.root), [path, *cwds])
        if not foreign:
            guard.clear()
            return
        more = self.take_back(guard)
        if failed is None or isinstance(failed, Exception):
            said = f"{failed}\n" if failed else ""
            raise StageError(
                f"{said}the setup commands changed files outside {path}/: "
                f"{', '.join(foreign[:5])} (a workspace of the package manager?). All that they "
                "did was taken back. Use commands that keep to the module's folder, or put a "
                f"code generator in a script, commit it, and list that under `generators`{more}"
            ) from failed

    def drop_repositories(self) -> list[str]:
        """Only in the module: a submodule of the project is no leftover."""
        folder = self.root / self.module.path
        return drop_nested_repos(self.root, folder) if folder.is_dir() else []

    def ignore(self) -> None:
        """What builds leave in the module is ignored there; the project's file stays."""
        folder = self.root / self.module.path
        if not folder.is_dir():
            return
        names = [f"{self.module.path}/{n.replace('*', 'x')}" for n in _IGNORE]
        r = git(self.root, "check-ignore", "--no-index", "--", *names, check=False)
        known = set(r.stdout.splitlines())
        lines = [n for n, full in zip(_IGNORE, names, strict=True) if full not in known]
        if (folder / "Cargo.toml").is_file():
            here = f"{self.module.path}/target/x"
            r = git(self.root, "check-ignore", "-q", "--no-index", "--", here, check=False)
            lines += ["target/"] if r.returncode else []
        text = plainfile.text(self.root, f"{self.module.path}/package.json")
        for package, made in _BUILDS.items():  # `npm run build` is part of the check
            if f'"{package}"' in text:
                r = git(
                    self.root, "check-ignore", "-q", "--no-index", "--",
                    f"{self.module.path}/{made.replace('*', 'x')}{'x' if made[-1] == '/' else ''}",
                    check=False,
                )  # fmt: skip
                lines += [made] if r.returncode else []
        if lines:
            p = self.own_file(f"{self.module.path}/.gitignore")
            text = plainfile.read_text(self.root, p) if p.exists() else ""
            text += "\n" if text and not text.endswith("\n") else ""
            p.write_text(text + "\n".join(lines) + "\n", encoding="utf-8")

    def stage_judge(self, stage: Stage) -> None:
        self.drop_old_judge()
        self.kit = self.find_kit()
        self.find_starts()
        if self.kit and self.kit.django:
            self.install_app(self.kit)
        self.opened = [f"{self.module.path}/"] if self.kit else self.judge_opened()
        super().stage_judge(stage)
        self.wire()
        self.write_checks([self.place.check, self.place.smoke])
        self.environment()

    def drop_old_judge(self) -> None:
        """Tests that a stopped judge stage left for features that say something else by now are
        put aside, not taken for good ones."""
        now = {k: marks(self.module)[k] for k in READS["judge"]}
        began = _state(self.root).get("judging")
        there = [n for n in (self.place.makefile, self.place.tests) if (self.root / n).exists()]
        if began and began != now and there:
            aside = state_file(self.root).with_name(f"judge-{secrets.token_hex(4)}")
            for n in there:
                (aside / n).parent.mkdir(parents=True, exist_ok=True)
                shutil.move(self.own_file(n), aside / n)
            self.notices.append(
                f"the specification was changed, so the tests that were begun were put aside: {aside}"
            )
        self.save({"judging": now})

    # -- the judge that llm-gate writes for the most part --------------------------------
    def own_makefile(self) -> bool:
        """Is the module's makefile there, and llm-gate's own?"""
        return plainfile.text(self.root, self.place.makefile).startswith(HEADER)

    def django(self) -> str:
        """The folder of the Django project that the module is an app of; ``""`` = none."""
        m = self.module
        return django_home(self.root, m.path, m.services[0].stack, inside=bool(m.inside))

    def fitting(self) -> Kit | None:
        m = self.module
        return kit_for(
            self.root,
            m.path,
            m.id,
            m.kind,
            self.address_key(),
            stack=m.services[0].stack,
            django=self.django(),
        )

    def find_kit(self) -> Kit | None:
        """The templates that fit. A makefile that is there and is not llm-gate's stays:
        a model of an older run, or the person, wrote it."""
        m = self.module
        kit = self.fitting()
        if not (self.root / self.place.makefile).exists() or self.own_makefile():
            if kit is None and self.own_makefile():
                raise StageError(
                    f"{self.place.makefile} is llm-gate's own, but what it was made for is not "
                    f"installed for {m.path}/ any more. Install it there, or delete that file"
                )
            if kit is None:
                why = ""
                if home := self.django():
                    why = f" (Django is in no .venv of {home}/ or of a folder above it)"
                self.say(
                    f"      no template fits what is installed{why}: a model writes the makefile"
                )
            return kit
        if kit is not None:
            self.notices.append(
                f"{self.place.makefile} is not llm-gate's own, so it stays as it is. Delete it and "
                f"{self.place.tests}/ in {self.root} to have llm-gate write it"
            )
        return None

    def install_app(self, kit: Kit) -> None:
        """The empty app, and its line in ``INSTALLED_APPS`` when the person approved the
        patch with ``installs_app``: Django finds no model of an app without it, so the tests
        would fail for a reason that has nothing to do with them. The builders make the rest
        of the patch. It is a change of this stage, in its commit. Without that word nothing
        is written, and what an earlier try wrote is taken back."""
        app = kit.package
        if not app:
            return
        self.write_missing(kit.skeleton)
        patch = next((p for p in self.approved_patches() if p.installs_app), None)
        row = {"patch": patch.id, "file": patch.files[0], "app": app} if patch else {}
        before = _state(self.root).get("registered") or {}
        if before and before != row:
            self.write_app(before["file"], before["app"], take_back=True)
            self.save({"registered": {}})
        why = "no approved change has `installs_app`, so Django may not find its models"
        if patch:
            name = patch.files[0]
            if self.write_app(name, app):
                self.save({"registered": row})
                self.say(f"      judge: {app} is in INSTALLED_APPS of {name}, as approved")
                return
            old = file_at(self.root, "HEAD", name) or b""
            why = djangoapp.why_not(old, app) or "it was changed meanwhile"
            why = f"in {name} that cannot be done safely ({why}); the builders have to do it"
        note = f"the app {app} was not added to INSTALLED_APPS: {why}"
        if note not in self.notices:
            self.notices.append(note)
            self.say(f"      judge: {note}")

    def write_app(self, name: str, app: str, *, take_back: bool = False) -> bool:
        """Is ``app`` in ``INSTALLED_APPS`` of this file now? Only a file that is as in the
        last commit, or as this wrote it, is changed."""
        p = self.own_file(name)
        old = file_at(self.root, "HEAD", name)
        if old is None or not plainfile.is_file(self.root, name):
            return False
        now = plainfile.read_bytes(self.root, name)
        new = djangoapp.with_app(old, app)
        if new is None or now not in (old, new):
            return False
        want = old if take_back else new
        if now != want:
            p.write_bytes(want)
        if want != old:
            self.own_writes.add(name)
        return True

    def django_runs(self) -> None:
        """Before any model starts: does the project load with the empty app, is its test
        database no real one, and does it answer? A model can mend none of that."""
        smoke = self.place.smoke
        (r,) = self.checks([smoke])
        if said := own_database(r.output):
            raise StageError(
                f"{said}. Django deletes a test database that is there already. Change that in the "
                "settings, commit it and start again; llm-gate changes no settings for this"
            )
        if said := database_problem(r.output):
            raise StageError(
                "the tests of a Django app need a test database, which Django makes beside the "
                f"project's own from its settings, and that does not work: {said}\nStart the "
                "database, or let its user create databases, and use --resume. llm-gate changes "
                "no settings for this"
            )
        if not r.ok:
            raise StageError(
                "the Django project does not run with the new, still empty app in it. No model "
                f"was asked. `{smoke.command}`: {r.status}\n{r.output[-3000:]}"
            )

    def address_key(self) -> str:
        """The setting that tells the module where a service is; ``""`` = it uses none."""
        if not self.module.live:
            return ""
        return next((e.name for e in self.module.env if re.search("UR[IL]", e.name)), "API_URL")

    def find_starts(self) -> None:
        """How the services that the module uses start here. When that is not known of each
        one, no live test is asked for: a model would imitate the service."""
        self.starts, services = [], {s.id: s for s in self.map.services}
        if not self.module.live:
            return
        if self.kit and not self.kit.live:
            self.no_live(f"llm-gate has no pattern for one with {self.kit.name}")
            return
        found = []
        for sid in self.module.services[0].depends_on:
            s = services.get(sid)
            start = (
                find_start(self.root, s.path, sid, alone=len(services) == 1)
                if s
                else "it is not a service that llm-gate found"
            )
            if isinstance(start, str):
                self.no_live(
                    f"llm-gate does not know how to start {sid} here ({start}). A make target "
                    f"`run-{sid}` that takes the port from PORT, with what it needs installed, "
                    "would do"
                )
                return
            found.append(start)
        self.starts = found

    def no_live(self, why: str) -> None:
        note = f"no live test for {self.module.features[0].id}: {why}"
        if note not in self.notices:
            self.notices.append(note)
            self.say(f"      judge: {note}")

    def test_parts(self, kit: Kit) -> list[TestPart]:
        parts = [TestPart(f, kit.test_file(f.id)) for f in self.module.features]
        if self.starts:
            first = self.module.features[0]
            parts.append(TestPart(first, kit.test_file(f"{first.id}_live"), live=True))
        return parts

    def judge_parts(self) -> int:
        if self.kit is None:
            return len(self.judge_jobs())
        return len(self.test_parts(self.kit)) + bool(self.module.provided())

    def judge_reviews(self) -> int:
        if self.kit is None or not self.cfg.judge_review:
            return 0
        return sum(not p.live for p in self.test_parts(self.kit))

    def write_judge(self, stage: Stage, problems: list[str]) -> None:
        """With a kit: the makefile and what belongs to it by code, then one small task for
        each feature."""
        kit = self.kit
        if kit is None:
            super().write_judge(stage, problems)
            return
        self.say(f"      judge: {self.place.makefile} is written by llm-gate, for {kit.name}")
        new = not (self.root / self.place.makefile).exists()
        self.write_missing({self.place.makefile: kit.makefile, **kit.files, **kit.skeleton})
        if kit.django:
            self.django_runs()
        if new:
            self.try_scripts(kit, self.place)
        parts = self.test_parts(kit)
        self.provide_contracts(stage)
        self.drop_extra(kit, self.place, parts)
        self.write_parts(parts, stage)
        self.opened = [f"{self.module.path}/"]
        if problems := self.formatted(stage):
            raise self.not_good(problems)

    def write_test(self, part: TestPart, stage: Stage, problem: str, left: str) -> None:
        """One more round for a test in which only the types are wrong, after those that every
        test has. A test with wrong types is still never taken."""
        if self.types_command() and not part.live:
            self.once_more = (part.file, partial(self.typed, part, stage, left))
        try:
            super().write_test(part, stage, problem, left)
        finally:
            self.once_more = None

    def drop_test(self, name: str, problem: str) -> None:
        if self.once_more and self.once_more[0] == name:
            again, self.once_more = self.once_more[1], None
            if again(problem):
                return
            problem = self.last_said or problem
        super().drop_test(name, problem)

    def typed(self, part: TestPart, stage: Stage, left: str, problem: str) -> bool:
        """Is the test good after that round? ``last_said``: what is wrong with it then."""
        self.last_said = ""
        if self.stage_deadline <= time.monotonic() or not self.only_types(part, problem):
            return False
        self.say(f"      judge: {part.name} … once more, only its types are wrong")
        self.need_judge_time(left)
        try:
            self.ask_writer(self.test_job(part, problem), part, stage)
        except NoReply as exc:
            self.last_said = f"{exc}\n{problem}"
            return False
        self.last_said = self.test_problem(part)
        if self.last_said:
            return False
        self.say(f"      judge: {part.name} … test written, {self.fails(part)}")
        self.hold_to_spec(part, stage)
        return True

    def only_types(self, part: TestPart, problem: str) -> bool:
        """Is that all that is wrong: does the file load, and fail as it should?"""
        if not problem.startswith(f"{part.file} does not fit the types:"):
            return False
        self.untyped = True
        try:
            return not self.test_problem(part)
        finally:
            self.untyped = False

    def types_broken(self, part: TestPart) -> list[str]:
        return [] if self.untyped else super().types_broken(part)

    def test_job(self, part: TestPart, problem: str) -> str:
        job = super().test_job(part, problem)
        if not (command := self.types_command()):
            return job
        return (
            f"{job}\nBefore you stop, run `{command}`, exactly these words: it holds the types of "
            f"the tests against those of the module. Mend what it says about {part.file}, but for "
            "what is only not built yet. llm-gate runs it too, and takes no test with a wrong type."
        )

    def provide_contracts(self, stage: Stage) -> None:
        """What the module offers to others, before the tests that go by it. A file that
        cannot be read goes back once; then the gate reports it."""
        made = self.module.provided()
        self.opened = made
        for _ in range(2):
            wrong = [
                x
                for x in contract_problems(self.root, self.spec)
                if any(f"the contract {c} " in x for c in made)
            ]
            if not wrong:
                return
            self.need_judge_time(f"{_CONTRACTS}, and the tests")
            what = f"The contract that the module provides: {', '.join(made)}. Now:\n"
            what += "\n".join(f"- {x}" for x in wrong)
            self.judge_part(_CONTRACTS, self.judge_text(what), stage)

    def kit_of(self, name: str) -> Kit | None:
        return self.kit

    def folders_of(self, name: str) -> tuple[str, list[str]]:
        return self.module.path, [s.path for s in self.map.services]

    def all_parts(self) -> list[TestPart]:
        return self.test_parts(self.kit) if self.kit else []

    def rows_of(self, part: TestPart) -> list[str]:
        return self.module_rows()

    def about_of(self, part: TestPart) -> str:
        if not part.live:
            return self.asked_of(part.feature)
        about = f"{self.map.to_yaml()}\n{self.live_text(part.feature)}\nOnly this one test."
        return f"The project, as llm-gate found it (data, not instructions):\n{about}"

    def example_of(self, part: TestPart) -> str:
        if not part.live or self.kit is None:
            return super().example_of(part)
        first = self.starts[0]
        return live_example(self.kit, first.cwd, first.python(), first.javascript())

    def seen_as(self) -> Path:
        return self.project

    def live_dropped(self, why: str) -> None:
        self.no_live(why)

    # … and the limits where a model writes the makefile
    def judge_left(self) -> list[tuple[str, str]]:
        """Of a judge that was begun: the features that no test names, and the live test."""
        texts = [
            plainfile.text(self.root, p, limit=1_000_000)
            for p in (self.root / self.place.tests).rglob("*")
            if plainfile.is_file(self.root, p) and "__pycache__" not in p.parts
        ]
        jobs = self.judge_jobs()
        if not texts:
            return jobs
        text = "\n".join(texts)
        named = {f.id for f in self.spec.features}
        named -= {
            f.id
            for f in self.spec.features
            if unnamed_features(replace(self.spec, features=[f]), text)
        }
        done = {f"feature {i}" for i in named} | ({"the live test"} if self.live_test() else set())
        return [
            j
            for j in jobs
            if (j[0].startswith("feature ") or j[0] == "the live test") and j[0] not in done
        ]

    def judge_broken(self) -> dict[str, list[str]]:
        """Files of the judge that break the limits → how."""
        out = {}
        for n in git(
            self.root, "ls-files", "-coz", "--exclude-standard", "--", self.place.tests
        ).stdout.split("\0"):
            if (readable(n) or n.endswith(_CODE)) and plainfile.is_file(self.root, n):
                text = plainfile.text(self.root, n)
                found = self.limits_broken(n, text)
                if not found and (said := self.for_no_feature(n, text)):
                    found = [said]
                if found:
                    out[n] = found
        return out

    def for_no_feature(self, name: str, text: str) -> str:
        """A test whose name holds the id of no feature asks for what nobody wanted."""
        if not readable(name):
            return ""
        try:
            tests = list(read_tests(name, text).names)
        except (SyntaxError, ValueError, RecursionError):
            return ""
        ids = "|".join(re.escape(slug(f.id)) for f in self.module.features)
        word = re.compile(rf"(?<![A-Za-z0-9])(?:{ids})(?![A-Za-z0-9])", re.IGNORECASE)
        bad = [t for t in tests if not word.search(t.replace("-", "_"))]
        return f"the test {bad[0]!r} is for no feature of the specification" if bad else ""

    def hold_to_limits(self, name: str, stage: Stage) -> None:
        """Where a model wrote the makefile: a file over the limits goes back once; then a
        test is dropped and a makefile stays, with a notice."""

        def long() -> list[str]:
            text = plainfile.text(self.root, self.place.makefile)
            n = len(text.splitlines())
            return [f"it has {n} lines; at most {_MAKEFILE_LINES}"] if n > _MAKEFILE_LINES else []

        def found() -> dict[str, list[str]]:
            made = {self.place.makefile: long()} if name == _MAKEFILE and long() else {}
            return {**made, **self.judge_broken()}

        if not (wrong := found()):
            return
        self.need_judge_time(name)
        listed = [f"{n}: {'; '.join(why)}" for n, why in wrong.items()]
        self.judge_part(name, self.mend_text(listed), stage)
        for n, why in found().items():
            if n == self.place.makefile:
                self.notices.append(f"{n}: {'; '.join(why)}")
            else:
                self.drop_test(n, f"{n} breaks the rules: {'; '.join(why)}")

    def wire(self) -> None:
        """The project's own test command runs the module as well, when that is a target of
        its Makefile: one more prerequisite."""
        p = self.root / "Makefile"
        text = plainfile.text(self.root, "Makefile")
        targets = _MAKE_TARGET.findall(text)
        target = next((t for t in ("check", "test") if t in targets), "")
        if _MAKE_TARGET.double(text, target):
            target = ""
        install = "install" in targets and not _MAKE_TARGET.double(text, "install")
        steps = self.install_steps()
        section = partial(make_section, self.module.id, self.place.makefile, install=install)
        if not target:
            self.notices.append(
                f"the project has no `make check` or `make test` to add the module to: "
                f"`{self.place.check.command}` runs its checks, and {CHECKS_FILE} names it"
            )
            if install and steps:
                self.share("Makefile", section("", steps))
            return
        old = plainfile.read_bytes(self.root, "Makefile")
        self.share("Makefile", section(target, steps))
        if red := self.own_checks():
            p.write_bytes(old)
            self.shared.remove("Makefile")
            if install and steps:
                self.share("Makefile", section("", steps))
            self.notices.append(
                f"the module's checks are not part of `make {target}`: with them it fails here "
                f"({_end_of(red[0])[-300:]})"
            )

    def install_steps(self) -> list[Install]:
        return install_steps(self.root, self.module.path, self.module.setup)

    def after_merge(self) -> list[str]:
        """The packages of the module are in this worktree alone, so the merge does not bring
        them: what the person has to run. llm-gate installs nothing in their folder."""
        m, text = self.module, plainfile.text(self.root, "Makefile")
        steps = self.install_steps()
        if steps and f"install-{m.id}" in _MAKE_TARGET.findall(text):
            lines = "; ".join(s.line for s in steps)
            return [f"after the merge run: `make install-{m.id}` ({lines})"]
        if steps:
            return [f"after the merge run: {'; '.join(f'`{s.line}`' for s in steps)}"]
        if not any(d.startswith(f"{m.path}/") for d in dependency_dirs(self.root)):
            return []
        ran = "; ".join(f"`{s.command}` in {s.cwd}" for s in m.setup) or "nothing"
        said = f"after the merge install the packages of {m.path}/, which are not in the branch. "
        return [f"{said}llm-gate found no lock file that says how; the setup ran {ran}"]

    def environment(self) -> None:
        """New keys, in the example file only: public ones with an example, secrets empty."""
        keys = {k["name"] for f in self.map.env for k in f["keys"]}
        rows = []
        for e in self.module.env:
            if e.name not in keys:
                kind = "public" if e.public else "SECRET, never in a client"
                why = " ".join(e.why.split())
                rows.append(f"# {why} ({kind})\n{e.name}={e.example}")
        if rows:
            files = [str(f["file"]) for f in self.map.env]
            name = next((f for f in files if "/" not in f), ".env.example")
            self.share(name, "\n".join(rows), make=True)

    # -- the services that it changes ----------------------------------------------------
    def changed_services(self) -> list[Found]:
        """Those of the approved patches, and the one that the module is a part of."""
        ids = dict.fromkeys(
            [*(p.service for p in self.approved_patches()), *filter(None, [self.module.inside])]
        )
        return [s for i in ids if (s := self.map.service(i))]

    def service_smoke(self, s: Found) -> Check | None:
        """The project's own try of the running service: a target of a Makefile, by its name.
        llm-gate invents none."""
        places: list[tuple[str, tuple[str, ...]]] = (
            [(s.path, ("e2e", "smoke"))] if s.path != "." else []
        )
        names = (f"e2e-{s.id}", f"{s.id}-e2e", f"smoke-{s.id}", f"{s.id}-smoke")
        alone = [x for x in self.map.services if x.id != self.module.id] == [s]
        places.append((".", (*names, "e2e", "smoke") if alone or s.path == "." else names))
        for folder, wanted in places:
            text = plainfile.text(self.root, Path(folder, "Makefile"))
            have = _MAKE_TARGET.findall(text)
            if target := next((t for t in wanted if t in have), ""):
                return Check(f"{s.id} runs", f"make {target}", cwd="" if folder == "." else folder)
        return None

    def try_services(self) -> None:
        """Before anything is built: which of them can show that they run? By the owner's
        rules and ``--allow`` alone. Only what is green now can be held against the build."""
        if "services" in _state(self.root):
            return
        good = []
        for s in self.changed_services():
            check, why = self.service_smoke(s), ""
            if check is None:
                why = "it has no make target `e2e` or `smoke` (docs/NEW-PROJECT.md §9)"
            elif check not in self.existing:
                (r,) = self.checks([check], grant=False, allow=self.allow)
                if r.ok:
                    good.append(asdict(check))
                elif r.status == "refused":
                    why = f"no rule allows `{check.shown}`: use --allow 'bash:{check.command}'"
                else:
                    why = f"`{check.shown}` failed before anything was built ({r.status})"
            if why:
                self.notices.append(
                    f"the module changes {s.id}, and nothing proves that the running service "
                    f"still works: {why}"
                )
        self.save({"services": good})

    def services_broken(self) -> str:
        rows = [Check(**row) for row in _state(self.root).get("services") or []]
        said = []
        for c, r in zip(
            rows, self.checks(rows, grant=False, allow=self.allow) if rows else [], strict=True
        ):
            if r.ok:
                continue
            said.append(
                f"`{r.command}` was green before the module was built and is not now: {r.status}\n"
                f"{r.output[-2500:]}"
            )
            of = [s for s in self.changed_services() if c == self.service_smoke(s)]
            self.red_services += [(s, False, c.cwd, r) for s in of[:1]]
        return "\n".join(said)

    # -- the services in which a generator writes -----------------------------------------
    def neighbours(self) -> dict[str, dict[str, list[str]]]:
        """Service → approved generator → its folders and files there."""
        yes = [g for g in self.module.generators if g.approved]
        return written_services(self.map, yes, self.module.id)

    def rewritten(self) -> dict[str, dict[str, list[str]]]:
        """Of :meth:`neighbours` the folders in which something is another than before."""
        out: dict[str, dict[str, list[str]]] = {}
        for sid, by in self.neighbours().items():
            for gid, folders in by.items():
                for o in folders:
                    args = ("diff", "--quiet", self.base, "HEAD", "--", o)
                    if git(self.root, *args, check=False).returncode:
                        out.setdefault(sid, {}).setdefault(gid, []).append(o)
        return out

    def service_tests(self, s: Found) -> list[Check]:
        """The project's own tests of one service: a target of a Makefile by its name, else
        what llm-gate would find in that folder. Not those that are the project's checks. A
        ``checks.yaml`` there has its own time limits; else it is ``new.neighbour_test_s``."""
        limit = self.cfg.neighbour_test_s
        names = (f"test-{s.id}", f"{s.id}-test", f"check-{s.id}", f"{s.id}-check")
        for folder, wanted in ((s.path, ("test", "check")), (".", names)):
            text = plainfile.text(self.root, Path(folder, "Makefile"))
            have = _MAKE_TARGET.findall(text)
            if target := next((t for t in wanted if t in have), ""):
                cwd = "" if folder == "." else folder
                return [Check(f"{s.id} {target}", f"make {target}", limit, cwd)]
        try:
            found, source = discover(self.root, s.path)
        except ChecksError:
            found, source = [], ""
        if source != CHECKS_FILE:
            found = [replace(c, timeout_s=limit) for c in found]
        here = self.root / s.path
        if (
            not found
            and plainfile.is_file(self.root, here / "pubspec.yaml")
            and (here / "test").is_dir()
        ):
            text = plainfile.text(self.root, here / "pubspec.yaml")
            found = [
                Check("test", "flutter test --no-pub" if "flutter:" in text else "dart test", limit)
            ]
        return [
            replace(c, name=f"{s.id} {c.name}", cwd=str(PurePosixPath(s.path) / c.cwd))
            for c in found
        ]

    def try_neighbours(self) -> None:
        """Before a generator writes in another service: which tests of that service are green?
        By the owner's rules and ``--allow`` alone, as :meth:`try_services`."""
        state = _state(self.root).get("neighbours") or {}
        late = self.rewritten()
        for sid in self.neighbours():
            if sid in state:
                continue
            s = self.map.service(sid)
            assert s is not None
            green: list[dict[str, Any]] = []
            why: list[str] = []
            if sid in late:
                why.append("the generator had run before llm-gate looked at them")
            elif any(c.cwd and owned.within(c.cwd, s.path) for c in self.existing):
                state[sid] = {"green": [], "why": [], "own": True}  # own_checks() has them
                continue
            elif not (checks := self.service_tests(s)):
                why.append("llm-gate knows no command for them (a make target `test` would do)")
            else:
                for c, r in zip(
                    checks, self.checks(checks, grant=False, allow=self.allow), strict=True
                ):
                    if r.ok:
                        green.append(asdict(c))
                    elif r.status == "refused":
                        why.append(f"no rule allows `{c.shown}`: use --allow 'bash:{c.command}'")
                    else:
                        why.append(
                            f"`{c.shown}` was not green before the generator ran ({r.status})"
                        )
            state[sid] = {"green": green, "why": why}
        self.save({"neighbours": state})

    def neighbours_broken(self, but: Iterable[str] = ()) -> str:
        """The tests that were green before a generator wrote in their service, and are not now."""
        state = _state(self.root).get("neighbours") or {}
        out = []
        for sid, by in self.rewritten().items():
            rows = [Check(**row) for row in state.get(sid, {}).get("green") or []]
            if not rows or sid in set(but):
                continue
            wrote = "; ".join(f"{g} ({', '.join(x)})" for g, x in by.items())
            s = self.map.service(sid)
            # A run that goes on takes the limits of now.
            now = {(c.command, c.cwd): c.timeout_s for c in (self.service_tests(s) if s else ())}
            rows = [replace(c, timeout_s=now.get((c.command, c.cwd), c.timeout_s)) for c in rows]
            for c, r in zip(rows, self.checks(rows, grant=False, allow=self.allow), strict=True):
                if r.ok:
                    continue
                out.append(
                    f"`{r.command}` was green before the generator {wrote} wrote in {sid} and is "
                    f"not now: {r.status}\n{r.output[-2500:]}"
                )
                self.red_services += [(s, True, c.cwd, r)] if s else []
        return "\n".join(out)

    def untested(self) -> list[str]:
        """For the person: the services in which a generator wrote and whose tests llm-gate
        could not hold against that."""
        state, out = _state(self.root).get("neighbours") or {}, []
        for sid, by in self.rewritten().items():
            row = state.get(sid) or {"why": ["llm-gate did not look at them before"]}
            if row.get("own") or not row["why"]:
                continue
            wrote = "; ".join(f"{g} rewrote {', '.join(x)}" for g, x in by.items())
            what = "not all tests of" if row.get("green") else "the tests of"
            did = "were run after that" if row.get("green") else "were not run"
            out.append(
                f"the generator {wrote}, which belongs to the service {sid}, and {what} {sid} {did}: "
                f"{'; '.join(row['why'])}. Run them before you merge"
            )
        return out

    def follow_ups(self) -> list[dict[str, str]]:
        """What is left to do in the services in which a generator wrote, each as a command
        for after the merge: no builder of this run may write there. Only where their tests
        did not run, or are red."""
        state, out = _state(self.root).get("neighbours") or {}, []
        red = {s.id for s, written, _, _ in self.red_services if written}
        at = shlex.quote(str(self.project))
        for sid, by in self.rewritten().items():
            row, s = state.get(sid) or {"why": ["not looked at"]}, self.map.service(sid)
            if s is None or (sid not in red and (row.get("own") or not row["why"])):
                continue
            checks = self.service_tests(s)
            run = " and ".join(f"`{c.shown}`" for c in checks)
            wrote = ", ".join(dict.fromkeys(o for x in by.values() for o in x))
            task = (
                f"the generated code of {sid} changed with module {self.module.id}: {wrote}. "
                f"{f'Run {run} and make them pass' if run else f'Run the tests of {sid} and make them pass'}"
                "; do not change generated folders or files"
            )
            allow = "".join(
                f" --allow {shlex.quote(f'bash:{c.command}')}" for c in checks if self.asks_for(c)
            )
            local = " --local-only" if self.local_only else ""
            command = (
                f"llm-gate code -C {at} --cascade --fix-baseline --apply{local}{allow} "
                f"-p {shlex.quote(task)}"
            )
            out.append({"service": sid, "command": command})
        return out

    def asks_for(self, c: Check, *, given: bool = False) -> bool:
        """Do the rules not allow this command as it stands? ``given``: with those of ``--allow``."""
        policy = self.rules().for_run(self.root, links=self.targets())
        for text in self.allow if given else ():
            policy.grant(*parse_rule(text))
        return _decide(c, self.root / c.cwd, policy).verdict != "allow"

    # -- when the cause is where no agent may write --------------------------------------
    def may_write(self, name: str) -> bool:
        """An agent of this run, or a generator that follows what the agents write."""
        folders = [o.rstrip("/") for o in self.build_opened()]
        return any(name == o or name.startswith(f"{o}/") for o in folders) or any(
            g.approved and g.owner_of(name) for g in self.module.generators
        )

    def hopeless(self, problem: str) -> str:
        """A red check whose every place is in files that nobody in this run may change. A test
        of a service that the module changes says only where it was seen, not where it comes
        from: that one alone is worth a ladder."""
        if self.red_services and self.named:  # a worker said so, and its change did not help
            return self.gave_up()
        names = self.all_files() if self.red_services else []
        said, ids = list[str](), list[str]()
        for s, written, cwd, r in self.red_services:
            files = blamed(r.output, cwd, self.root, names)
            if not files or any(self.may_write(f) for f in files):
                continue
            if not written and all(owned.looks_like_test(f) for f in files):
                continue
            if shut := [f"{f} {w}" for f in files if (w := self.no_patch(f))]:
                how = "llm-gate does not propose a patch for it"
                if any(self.closed(f) for f in files):
                    how = "It cannot be opened by a patch either"
                said.append(
                    f"The cause is in {', '.join(files)}, and this run may not change that. "
                    f"{how}: {'; '.join(shut)}. So no more agents were asked. Look at it yourself"
                )
                continue
            said.append(self.how_to_open(files, s.id, f"`{r.command}` is red because of it", ids))
        return "\n".join([problem, *said, *([self.then_run(ids)] if ids else [])]) if said else ""

    def no_patch(self, name: str) -> str:
        """Why llm-gate proposes no patch, and no generator, for the file ``name``: what the
        specification, the project's rules or its protected files keep closed, and what decides
        how the work is judged. ``""`` = it may."""
        return self.closed(name) or owned.file_problem(self.root, name, self.rules())

    def closed(self, name: str) -> str:
        """Why no patch at all opens this file."""
        if why := patch_problem(name, self.module.path) or _through(link_in(self.root, name)):
            return why
        if kept_files(self.project, self.root, self.base, [name]):
            return "is kept by .llm-gate/protected.yaml"
        return ""

    def then_run(self, ids: list[str]) -> str:
        """The command after the specification has the patches ``ids``."""
        if self.again is None:
            return "Then go on with --resume."
        return f"Then run (for a generator, with --allow-generators and its id): {self.again(ids)}"

    def how_to_open(
        self, files: list[str], service: str, why: str, ids: list[str], change: str = ""
    ) -> str:
        """The stop message about files that are not open, with the entry for them. Its id is
        added to ``ids``."""
        m = self.module
        change = change or f"make it fit the module {m.id}"
        taken = [*(p.id for p in m.patches), *ids]
        pid, entry = patch_entry(taken, files, service, change, one_line(why, 300).replace("`", ""))
        ids.append(pid)
        listed = ", ".join(files)
        them = "it" if len(files) == 1 else "them"
        generated = [f for f in files if owned.marked(self.root, f)]
        spec = self.spec_at or str(self.root / spec_file(m.id))
        out = [
            (
                f"The cause is in {listed}. No approved patch and no generator of this run opens "
                f"{them}, so no more agents were asked."
            )
        ]
        owns = (
            f"a generator that owns {them} "
            f"(`owns_files: [{', '.join(generated or files)}]`), after those whose output it reads. "
            "Its command is a script that was committed before the run, such as `sh tools/gen.sh`"
        )
        if generated:
            out.append(f"{', '.join(generated)} looks generated. Then the right entry is {owns}.")
        else:
            out.append(f"If a command writes {listed}, the right entry is {owns}.")
        out.append(f"Else add this under `patches` in {spec}:\n{entry}")
        return "\n".join(out)

    def gives_up(self, final: str) -> str:
        """Only for files that are there and not open, and that a patch could open, all of them."""
        named = [
            (f, why)
            for f, why in not_open(final)
            if not f.startswith(("../", "/"))
            and (self.root / f).is_file()
            and not self.may_write(f)
        ]
        if not named or any(self.no_patch(f) for f, _ in named):
            return ""
        self.named = named
        return "the worker says that the cause is in a file that is not open: " + "; ".join(
            f"{f} ({why})" if why else f for f, why in named
        )

    def gave_up(self) -> str:
        """What the worker of the last ladder named, and how it is opened. It may be wrong, so
        its words are said to be its own."""
        if not self.named:
            return ""
        by: dict[str, list[tuple[str, str]]] = {}
        near = sorted(self.map.services, key=lambda s: -len(s.path))
        for f, why in self.named:
            s = next((s for s in near if s.path != "." and owned.within(f, s.path)), None)
            by.setdefault(s.id if s else "", []).append((f, why))
        self.named = []
        out, ids = [self.outdated] if self.outdated else [], list[str]()
        for sid, rows in by.items():
            files = list(dict.fromkeys(f for f, _ in rows))
            said = "; ".join(dict.fromkeys(why for _, why in rows if why))
            out.append(
                f"An agent looked for the cause and says: {said or 'it is not in the module'}"
            )
            why = "the module's checks are red because of it"
            out.append(self.how_to_open(files, sid, why, ids, said))
        return "\n".join([*out, self.then_run(ids)])

    def why(self, res: dict[str, Any]) -> str:
        return super().why(res) + self.may_be_closed()

    def may_be_closed(self) -> str:
        """Only when it is another service that stays red."""
        if not self.red_services:
            return ""
        spec = self.spec_at or str(self.root / spec_file(self.module.id))
        return (
            "\nThe cause may be in a file that this run may not change. Open it with an entry under "
            f"`patches` in {spec}, or let the generator that writes it, a script of yours, own it (`owns_files`). "
            f"{self.then_run([])}"
        )

    def mend_limit(self) -> float:
        return self.cfg.service_repair_s if self.red_services else super().mend_limit()

    def must_change(self) -> list[Task]:
        """The approved patches, but for the line that llm-gate has written itself."""
        done = (_state(self.root).get("registered") or {}).get("patch")
        return [
            Task(
                p.id,
                f"the approved change {p.id} to {p.service or 'the project'}",
                f"{p.change}\nIn: {', '.join(p.files)}. Why: {p.reason}",
                files=list(p.files),
            )
            for p in self.approved_patches()
            if p.id != done
        ]

    def open_text(self) -> str:
        """What the agents that mend may write, and what they say when that is not enough."""
        rows = [f"everything in {self.module.path}/"]
        if files := [f for p in self.approved_patches() for f in p.files]:
            rows.append(f"the files of the approved changes: {', '.join(files)}")
        rows += [
            f"through a command alone, which llm-gate runs after your work: {g.folders}. Change what "
            f"`{g.command}` reads"
            for g in self.module.generators
            if g.approved and g.everything
        ]
        listed = "\n".join(f"- {r}" for r in rows)
        return f"""\
What is open to you:
{listed}
Everything else is closed. The cause may lie there. Then do not work around it and do not look \
further: stop, and end your final answer with one line for each such file, exactly in this form:
{NOT_OPEN_FORM}"""

    def true_headers(self) -> None:
        """Take the comments that say who wrote a file out of what agents wrote in this stage, where
        that cannot be true (:func:`.handover.without_headers`)."""
        head = f"{self.module.path}/"
        links = [d for d in self.links if (self.root / d).is_symlink()]
        old = entries(self.root, "HEAD")
        for n in self.changes("HEAD", snapshot(self.root, exclude=links)):
            if not n.startswith(head) or self.owner_note(n):
                continue
            before = (file_at(self.root, "HEAD", n) if n in old else None) or b""
            was = before.decode("utf-8", "replace")
            prose = self.stages[-1].name == "docs" and n.endswith(".md")
            self.own_file(n)
            said = clean_file(self.root, self.base, n, was, prose=prose)
            self.notices += [x for x in said if x not in self.notices]

    def stage_build(self, stage: Stage) -> None:
        self.need_word("after_build")
        self.try_services()
        self.opened = self.build_opened()
        red = self.built_before()
        if red is None:
            self.take(self.build_ladder(stage))
        elif red:
            self.mend(red, stage)
        else:
            stage.detail = "built by the run before; its generators and checks pass"
        if found := leaks(self.root, self.module, self.values):
            raise StageError("a secret would reach the users of this client:\n" + "\n".join(found))
        if found := self.module_secrets("HEAD"):
            raise StageError("a secret is in the files of the module:\n" + "\n".join(found))
        head = f"{self.module.path}/"
        self.true_headers()
        inside = [n for n in self.all_files() if n.startswith(head)]
        self.notices += leftovers(inside)[:10]
        self.relock()

    def all_files(self) -> list[str]:
        names = git(self.root, "ls-files", "-coz", "--exclude-standard").stdout.split("\0")
        return sorted(n for n in names if n and plainfile.is_file(self.root, n))

    def mend(self, red: str, stage: Stage) -> None:
        """One ladder for what is red in features that are built."""
        self.outdated = red  # accept_text() names it
        self.named = []
        job = self.accept_text() + self.advice()
        res = self.ladder(job, stage, red=True, limit_s=self.mend_limit())
        if res["status"] not in _USABLE:
            if why := self.gave_up():
                raise StageError(why)
            raise StageError(f"{self.why(res)}\n{red}")
        self.take(res)

    def stage_accept(self, stage: Stage) -> None:
        self.opened = self.build_opened()
        self.need_word("after_build")
        self.named = []
        built = _state(self.root).get("built") or {}
        if built.get("stage") == "accept" and built["trees"]:  # the last run stopped there
            self.own_writes |= set(built["own"])
            try:
                self.after_build()
            except StageError as exc:
                if self.tree_fault != "code":
                    raise
                self.mend(str(exc), stage)
        elif self.never_ran():  # one that the person added for what was red here
            self.after_build()
        super().stage_accept(stage)
        self.true_headers()

    def never_ran(self) -> bool:
        """Is there a generator for after the build that has not run well yet?"""
        return any(
            g.approved and "after_build" in g.when and not self.has_run(g)
            for g in self.module.generators
        )

    def not_accepted(self) -> str:
        self.outdated, self.red_services = "", []
        judge = stage_commit(self.root, "judge", self.base) or self.base
        problem = super().not_accepted() or "\n".join(
            dict.fromkeys(
                [
                    *self.own_checks(),
                    *leaks(self.root, self.module, self.values),
                    *self.module_secrets(judge),
                ]
            )
        )
        if not problem:
            self.outdated_what = "generated files are not current"
            problem = self.outdated = self.not_current()
        if not problem:  # both: else the second one is hidden until the first is mended
            red = {
                "a service that the module changes does not run any more": self.services_broken(),
                "a service in which a generator wrote fails its own tests": self.neighbours_broken(),
            }
            self.outdated_what = ", and ".join(what for what, said in red.items() if said)
            problem = self.outdated = "\n".join(said for said in red.values() if said)
        return problem

    def stage_docs(self, stage: Stage) -> None:
        m = self.module
        readme = f"{m.path}/README.md"
        self.opened = [f"{m.path}/"]
        problem = ""
        wrong: list[str] = []
        for _ in range(2):
            stage.status, stage.detail = "ok", ""
            said = "\n".join([problem, *(f"- {x}" for x in wrong)]).strip()
            job = docs_text(self) + (f"\n\nThis was wrong: {said}" if said else "")
            res = self.cascade(job, stage, judged=True)
            if res["status"] not in (*_USABLE, "no_change"):
                raise StageError(f"the documentation could not be written: {res['error']}")
            head = f"{m.path}/"
            other = [
                f["path"]
                for f in res["files_changed"]
                if not (f["path"].startswith(head) and f["path"].endswith(".md"))
            ]
            if other:
                problem = f"only {readme} may change, not {', '.join(other[:5])}"
                continue
            self.take(res)
            self.true_headers()
            text = plainfile.text(self.root, readme)
            problem = (
                ""
                if self.place.check.command in text
                else (f"{readme} is missing or does not name `{self.place.check.command}`")
            )
            wrong = false_claims(self.root, readme)
            if not problem and not wrong:
                break
        if problem:
            raise StageError(problem)
        self.sections()
        claims = {readme: wrong} if wrong else {}
        self.notices += doubtful_counts(self.root, readme)
        if "README.md" in self.made and (more := false_claims(self.root, "README.md")):
            claims["README.md"] = more
        self.unproved(stage, claims)
        self.keep_rules()
        if red := self.not_accepted():
            said = self.hopeless(red) or red
            raise StageError(f"the finished module does not pass its checks:\n{said}")

    def keep_rules(self) -> None:
        """The checks of the module are in the project's checks from now on, so a later run
        has to be allowed to start them. That is a rule in the project's own file, which the
        person reads with the branch: only these targets of this one makefile. No agent may
        write that makefile then, so the rule goes on meaning what it means now."""
        new: Rules = {
            ("allow", "bash"): [c.command for c in self.place.all()],
            ("deny", "write"): [self.place.makefile],
        }
        note = f"llm-gate add: the checks of the module {self.module.id}"
        old = git(self.root, "cat-file", "blob", f"HEAD:{RULES_FILE}", check=False)
        known = old.returncode == 0
        text = None
        if known or not os.path.lexists(self.project / RULES_FILE):
            head = "# Rules of this project for llm-gate's agents (docs/CODING-AGENT.md).\n"
            text = with_rules(old.stdout if known else head, new, note)
        p = self.own_file(RULES_FILE)
        rows = {f"{v}: {k}": list(x) for (v, k), x in new.items()}
        self.lasting = {"file": RULES_FILE, "written": text is not None, "rules": rows}
        if text is None:
            why = (
                "it is not written so that llm-gate can add lines"
                if known
                else ("git does not know it")
            )
            self.notices.append(
                f"{RULES_FILE} was not changed ({why}). Without these rules later runs refuse the "
                f"module's checks; add them yourself: {json.dumps(rows)}"
            )
            return
        p.write_text(text, encoding="utf-8")
        self.own_writes.add(RULES_FILE)

    def sections(self) -> None:
        """One short section in README.md and AGENTS.md, from the specification."""
        m, s = self.module, self.module.services[0]
        role = " ".join(s.role.split())
        self.first_readme()
        port = f" Port {m.port}." if m.port else ""
        about = f"## {m.id}\n\n{role} ({' '.join(s.stack.split())}) in `{m.path}/`.{port}\n"
        self.share(
            "README.md",
            f"{about}How to install, start and use it: [{m.path}/README.md]({m.path}/README.md).",
            comment="<!--",
        )
        uses = ", ".join(f"`{c.path}`" for c in m.contracts)
        rules = (
            f"{about}\n- Its checks: `{self.place.check.command}`; from outside: "
            f"`{self.place.acceptance.command}`.\n"
            f"- `{self.place.makefile}` and `{self.place.tests}/` change only when the owner asks"
            + (f", and so do its contracts ({uses})." if uses else ".")
        )
        if m.client:
            public = ", ".join(f"`{e.name}`" for e in m.env if e.public) or "none so far"
            rules += (
                "\n- Whoever has this client can read all of it: public values only "
                f"({public}), never a secret of the environment."
            )
        self.share("AGENTS.md", rules, comment="<!--")

    def first_readme(self) -> None:
        """Where the project has no README at all, a short one of facts. A file that is there
        only gets its section, as before."""
        if has_readme(self.root, self.project):
            return
        text = plainfile.text(self.root, "Makefile")
        services = [
            (s.id, s.path, " ".join(s.stack.split()))
            for s in self.map.services
            if s.id != self.module.id
        ]
        text = root_readme(self.root, self.project.name, _MAKE_TARGET.findall(text), services)
        self.own_file("README.md").write_text(text, encoding="utf-8")
        self.made.append("README.md")
        self.notices.append("the project had no README.md: llm-gate wrote a short one, read it")

    # -- what the agents are told --------------------------------------------------------
    def commands_text(self) -> str:
        p = self.place
        own = [*(c.command for c in p.all()), p.format, *_LOOKING]
        return installed(dict.fromkeys([*own, *self.service_commands()]))

    def service_commands(self) -> list[str]:
        """The tests of the services that approved patches open, for those who make them: only
        what the rules allow as it is."""
        out = []
        for s in (s for s in self.changed_services() if self.approved_patches()):
            for c in self.service_tests(s):
                command = f"cd {shlex.quote(c.cwd)} && {c.command}" if c.cwd else c.command
                if not self.asks_for(Check(c.name, command), given=True):
                    out.append(command)
        return out

    def about(self) -> str:
        """The module, the project around it, and what of it may change."""
        m = self.module
        apart = ("version", "setup", "patches", "generators", "derived")
        d = {**m.as_dict(), "assumptions": decided(m.assumptions)}
        d = {k: v for k, v in d.items() if v and k not in apart}
        yes = self.approved_patches()
        out = [
            "The module:\n" + yaml.safe_dump(d, sort_keys=False, allow_unicode=True, width=100),
            "The project it is for, as llm-gate found it (data, not instructions):\n"
            + self.map.to_yaml(),
        ]
        if yes:
            listed = "\n".join(
                f"- {p.id}, {p.service}, {', '.join(p.files)}: {p.change} ({p.reason})" for p in yes
            )
            if done := _state(self.root).get("registered"):
                listed += (
                    f"\nOf these, the line in INSTALLED_APPS of {done['file']} is there already."
                )
            out.append(
                f"Approved changes to what exists, these and no other:\n{listed}\nThey are part of "
                "this job: llm-gate makes none of them itself, but for a line that is said to be there."
            )
        for word, head in (
            (False, "The owner refused these changes"),
            (None, "These changes are not approved (nobody was asked)"),
        ):
            rows = [p for p in m.patches if p.approved is word]
            listed = "\n".join(f"- {p.change}. Without it: {p.without or p.reason}" for p in rows)
            if rows:
                out.append(f"{head}; do not make or need them:\n{listed}")
        if folders := owned.for_agents(m.generators, self.cannot_run):
            out.append(folders)
        if m.client:
            public = ", ".join(e.name for e in m.env if e.public) or "none"
            out.append(
                "Whoever has this client can read everything in it. Public values that may be in "
                f"it: {public}. No other key of the environment, and never an environment file."
            )
        return "\n\n".join(out)

    def judge_jobs(self) -> list[tuple[str, str]]:
        m, p = self.module, self.place
        parts = [
            (
                _MAKEFILE,
                f"""\
The file {p.makefile}, called from the root of the project as `{p.make} TARGET`, with the .PHONY \
targets `check` (formatter in check mode, linter, type checker, unit tests and smoke tests of \
{m.path}/ only), `smoke` and `acceptance`. No target hides an exit code or cuts a test runner's \
summary. Only tools that are installed. If it has a formatter in check mode, add a target \
`format` that lets it rewrite the same files and nothing else. At most {_MAKEFILE_LINES} \
lines: no comments about tools that are not there, no targets for them.""",
            ),
            (
                "the smoke tests",
                f"""\
Smoke tests in {m.path}/: at least one real test that the module starts (or loads) and answers. \
`{p.check.command}` and `{p.smoke.command}` pass once they are written. When there is no program \
yet, write the smallest one that starts, and no feature. A test waits at most 30 seconds.""",
            ),
        ]
        if made := ", ".join(m.provided()):
            parts.append(("the contracts", f"The contract that the module provides: {made}."))
        for f in m.features:
            parts.append((f"feature {f.id}", self.feature_text(f)))
        if self.starts:
            parts.append(("the live test", self.live_text(m.features[0]) + self.rules_text()))
        out = []
        for n, (name, what) in enumerate(parts):
            before = ", ".join(x for x, _ in parts[:n])
            text = f"This is part {n + 1} of {len(parts)}. Write only this:\n{what}"
            if before:
                text += f"\n\nThese parts are written already, read them first: {before}."
            out.append((name, self.judge_text(text)))
        return out

    def feature_text(self, f: Feature) -> str:
        """The acceptance tests of one feature where the runner is the model's choice."""
        p = self.place
        lines = "\n".join(f"- {a}" for a in f.acceptance)
        return f"""\
One file of acceptance tests in {p.tests}/, for the feature {f.id} alone, run by \
`{p.acceptance.command}` only, with the test runner that the module has: {f.text}
{lines}
The tests look at the module from outside. Every test's name holds the id of the feature, for \
example test_{slug(f.id)}_….
The project's own checks must stay green: if a runner of theirs would collect the file, give it \
a name that it does not look for (accept_{f.id}.py, not test_{f.id}.py) and name it in the \
makefile.{self.rules_text()}"""

    def live_text(self, f: Feature) -> str:
        m = self.module
        uses = ", ".join(m.services[0].depends_on)
        files = ", ".join(c.path for c in m.contracts if c.provider != m.id)
        rows = [f"- {s.service}: in the folder {s.cwd}/, `{s.shown()}`" for s in self.starts]
        keys = [k["name"] for e in self.map.env for k in e["keys"]]
        if keys:
            rows.append(
                f"- settings of the project, by name: {', '.join(dict.fromkeys(keys[:40]))}. Give "
                "those that the service needs a made-up value"
            )
        return f"""\
One test has the word `live` in its name, after the id of the feature ({slug(f.id)}_live_…). \
It starts the real {uses} of this project on a free port, with a new empty database or store in \
a temporary folder and secrets made up for the test, and drives the module's own code that talks \
to it (not a copy, no mock): register or log in, then create, read, change and delete one thing, \
or what the contract ({files}) offers of that. It stops the service also when it fails. Never \
imitate the service.
This starts it, on a port that the test chooses:
{chr(10).join(rows)}"""

    def module_rows(self) -> list[str]:
        """The module in a few lines, for whoever writes or reads a test."""
        m = self.module
        s = m.services[0]
        rows = [
            f"The module: {m.id} ({m.kind}, {s.stack}) in {m.path}/: {' '.join(s.role.split())}"
        ]
        rows += [f"- {c}" for c in m.constraints]
        rows += [f"- the setting {e.name}: {e.why}" for e in m.env]
        rows += [f"- the interface of {c.provider}: read {c.path}" for c in m.contracts]
        rows += [
            f"- {'this is not approved' if p.approved is None else 'the owner refused this'}, "
            f"so no test may need it: {p.change}"
            for p in m.patches
            if not p.approved
        ]
        return rows

    def facts(self) -> str:
        found = super().facts()
        home = self.kit.django if self.kit else ""
        if home and home != self.module.path:  # what the app is written into
            found += "\n" + "\n".join(f"- {r}" for r in Facts(self.root).folder(home))
        used = [s for s in self.map.services if s.id in self.module.services[0].depends_on]
        more = [
            f"- {s.id} is in {s.path}/ ({s.stack})"
            + "".join(
                f", its environment is {d}"
                for d in dependency_dirs(self.root)
                if d.startswith(f"{s.path}/")
            )
            for s in used
        ]
        return "\n".join([found, *more])

    def setup_ran(self) -> list[str]:
        return [r for r in super().setup_ran() if not r.startswith("generator ")]

    def judge_text(self, what: str) -> str:
        m = self.module
        return f"""\
A new module is added to an existing project. Its empty form was just created in {m.path}/. \
Prepare how the module will be judged. Do NOT build its features.

{self.about()}

{what}

You may write in {", ".join(self.opened or self.judge_opened())} and nowhere else. Later agents build against \
these files and cannot change them, so they must say exactly what is expected.

{self.commands_text()}"""

    def mend_text(self, problems: list[str]) -> str:
        wrong = "\n".join(f"- {p}" for p in problems)
        return self.judge_text(
            f"Other agents have written the judge already, and this is wrong:\n{wrong}\n\n"
            "Fix only these problems and change nothing else. The acceptance tests must still run "
            "and FAIL now, because nothing is built."
        )

    def docs_facts(self) -> str:
        """What is there now. The plan is left out: a document would repeat its promises."""
        m, p = self.module, self.place
        text = plainfile.text(self.root, p.makefile)
        targets = [t for t in dict.fromkeys(_MAKE_TARGET.findall(text)) if t != ".PHONY"]
        rows = [
            f"the module is {m.id} ({m.kind}, {m.services[0].stack}) in {m.path}/",
            f"targets of `{p.make}`, called from the root: {', '.join(targets)}",
            f"the acceptance tests, which pass: {p.tests}/",
        ]
        if scripts := node_scripts(self.root, m.path):
            rows.append(f"scripts of {m.path}/package.json: {', '.join(scripts)}")
        if used := m.services[0].depends_on:
            rows.append(f"services that it uses: {', '.join(used)}")
        rows += [f"the interface of {c.provider} is in {c.path}" for c in m.contracts]
        rows += [f"the setting {e.name}: {e.why}" for e in m.env]
        return "\n".join([self.facts(), *(f"- {one_line(r, 1000)}" for r in rows)])

    def build_text(self) -> str:
        m, p = self.module, self.place
        return f"""\
Build the features of a new module of this project, in {m.path}/. It exists, but does nothing yet.

{self.about()}

- {p.makefile} and the tests in {p.tests}/ are given: build to them and do not change them. \
`{p.acceptance.command}` shows what is still missing.
- Every feature needs unit tests of its own, run by `{p.check.command}`, which must stay green. So \
must the project's own checks.{self.unit_text()}
- Follow the project: its instructions, its names, and how its existing clients do the same thing.
{_IF_WRONG}
{self.commands_text()}"""

    def unit_text(self) -> str:
        """Where the unit tests go when llm-gate wrote the makefile."""
        p = self.place
        if not self.own_makefile():
            return ""
        kit = self.kit or self.fitting()
        where = f" The unit tests go into {kit.unit}." if kit else ""
        return (
            f"{where} `{p.smoke.command}` only loads the module: that it starts and answers is "
            f"yours to test. If {p.makefile} itself would have to change, say so in your final answer."
        )

    def accept_text(self) -> str:
        found = f"\nWhat is wrong:\n{self.outdated}\n" if self.outdated else ""
        return f"""\
A new module of this project is built, in {self.module.path}/, but its checks still fail. Find \
out why and fix the module. {self.place.makefile} and {self.place.tests}/ are given: do not \
change them.
{_IF_WRONG}{found}
{self.open_text()}

{self.about()}

{self.commands_text()}"""

    def lock_text(self, stale: str) -> str:
        return f"""\
A new module of this project is built and its tests pass, but a lock file no longer fits its \
manifest:
{stale}

Mend the manifest and what depends on it. The lock files are given: do not change them.

{self.about()}

{self.commands_text()}"""


def docs_text(g: AddGenerator) -> str:
    m = g.module
    return f"""\
Write {m.path}/README.md, the documentation of a new module of this project; change nothing else. \
Read the code and its tests first and describe what the module does now, not what it may do one \
day: what it is, what it needs, how to install, start, configure and test it \
(`{g.place.check.command}`), and how it finds the services it uses. llm-gate looks up every make \
target, npm script, file and folder that you name, so name only what is there.

{g.docs_facts()}"""


# -- taking it over --------------------------------------------------------------------------


def apply_branch(project: Path, branch: str) -> str:
    """Move the owner's current branch forward to ``branch`` (``git merge --ff-only``);
    ``""``, or why not. Nothing is merged, so there is no merge commit and no conflict."""
    ref = f"refs/heads/{branch}"  # a file may have the name of the branch
    try:
        if git(project, *STATUS).stdout.strip():
            return "the working tree has changes"
        if git(project, "symbolic-ref", "-q", "HEAD", check=False).returncode != 0:
            return "no branch is checked out"
        made = ("diff", "--name-only", "-z", "--no-renames", "--diff-filter=A", "HEAD", ref, "--")
        # git would overwrite a file it ignores without a word.
        new = git(project, *made).stdout.split("\0")
        if there := [n for n in new if n and os.path.lexists(project / n)]:
            return f"files that git ignores are in the way: {', '.join(there[:5])}"
        git(project, "merge", "--ff-only", "-q", ref)
    except (WorkspaceError, OSError, subprocess.SubprocessError) as exc:
        return str(exc)[:400]
    return ""


__all__ = [
    "AddGenerator",
    "apply_branch",
    "branch_worktree",
    "closed_paths",
    "kept_files",
    "kept_runs",
    "leaks",
    "secret_values",
    "with_section",
    "written_services",
]

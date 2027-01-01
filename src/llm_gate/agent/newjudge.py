# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate new`` with a judge that llm-gate writes itself (docs/NEW-PROJECT.md §4): a
makefile for each service from the templates of :mod:`.judgekit`, a root ``Makefile`` that runs
them all, and one small test file for each feature, in the service whose tests show it. The build
then follows the features, one task each, with that file as what the task has to turn green.

A service that no template fits gets its part from a model, as every service did before. When that
is so for all of them, or when the project has a judge from before, :class:`.Generator` does
everything.
"""

from __future__ import annotations

import json
import math
import re
import secrets
import subprocess
import time
from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property, partial
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from llm_gate.agent import kitonly, plainfile
from llm_gate.agent.blocked import _existing, claims_now, files_at, files_now, told_back
from llm_gate.agent.cascade import LocalWorker, apply_diff
from llm_gate.agent.checks import (
    _MAKE_TARGET,
    BASELINE_FAILED,
    Check,
    CheckResult,
    run_checks,
)
from llm_gate.agent.clash import Clash, clashes
from llm_gate.agent.copyacts import acts_on_copy
from llm_gate.agent.fixedtests import (
    REQUESTS,
    TOGETHER,
    FixedTest,
    _read,
    requests_test,
    together_test,
)
from llm_gate.agent.generate import (
    _CONTRACTS,
    _GATE_OUTPUT,
    _IF_WRONG,
    _INSTALLED,
    _TUNED,
    _USABLE,
    PROJECT_MK,
    Place,
    Stage,
    StageError,
    contract_problems,
    count_tests,
    highest_level,
    judge_gate,
    named_test,
    read_state,
    stage_commit,
    state_file,
    unnamed_features,
    write_state,
)
from llm_gate.agent.judgekit import (
    _JS_KINDS,
    HEADER,
    SETTINGS,
    Facts,
    Kit,
    django_home,
    kit_for,
    page_taken,
    run_problem,
    slug,
)
from llm_gate.agent.kitjudge import _ONE_TEST_S, KitJudge, TestPart, in_short
from llm_gate.agent.ladder import Task, _plain, in_order
from llm_gate.agent.oldtests import holds_tests, lost_names, unproved
from llm_gate.agent.owned import within
from llm_gate.agent.pagechecks import for_each_row
from llm_gate.agent.pagejobs import (
    TRIES,
    FileJob,
    PageKit,
    listed,
    names_job,
    needs_rules,
    read_rules,
    rules_job,
)
from llm_gate.agent.pagemend import into_rows
from llm_gate.agent.pagenames import NAMES_FILE, PageNames, after, part_of, read_names
from llm_gate.agent.pageplace import kit_at, kit_fits, kit_folder
from llm_gate.agent.pagewide import at_least_one, drawn_words, wide_queries
from llm_gate.agent.proof import is_test_file
from llm_gate.agent.selecttext import all_options_read, chosen_option_read
from llm_gate.agent.spec import Contract, Feature, ProjectSpec, Service, decided, needs_all
from llm_gate.agent.specwords import for_a_test, make_names
from llm_gate.agent.startcheck import START_FILE, STARTS, script, start_check
from llm_gate.agent.testguard import failing_tests, read_tests, weakened, wrong_tests
from llm_gate.agent.topics import kind_of
from llm_gate.agent.webtext import one_line
from llm_gate.agent.workspace import _GIT_ID, WorkspaceError, Worktree, file_at, git
from llm_gate.knowledge.secrets import redact

#: Of a task that belongs to no feature; :meth:`NewGenerator.what_is_missing` mends it.
_ALL_BUILT = "The features of this new project are built."
#: The targets that every service has for the judge; the last two only with a formatter.
_JUDGE_TARGETS = ("check", "smoke", "unit", "acceptance")
_LAYOUT_TARGETS = ("format", "format-check")
#: Lines of a contract; a longer one goes back once.
_CONTRACT_LINES = 200
#: Stands for a contract that is not written yet.
_SOME_CONTRACT: dict[str, Any] = {"paths": {"/": {"get": {}}}}
#: The commit of one piece of the build: the stage, the piece, and what came of its review.
_PART_TRAILER = "llm-gate-part"
_PIECE_TRAILER = "llm-gate-piece"
_REVIEW_TRAILER = "llm-gate-review"
_PART = "a part of the build"
#: Queries that a worker is told of after a round; the time for all unit tests of a service.
_TOLD = 4
_UNIT_S = 900.0
#: Works thrown away for a piece that are looked at again; how much of a work a judge is shown.
_KEPT_TRIES = 3
#: So often in a run a judge is asked about the test that the builder of one piece calls wrong.
_DISPUTES = 2
_WORK_CHARS = 12_000
_REVIEWED, _NOT_WANTED, _MISSING = "done", "not wanted", "missing"
#: A rule for the target ``{}``, for `grep -E` and for Python alike.
_RULE = "^{}( [^=:]*)?:([^=]|$)"


# -- which service a feature belongs to --------------------------------------------------------

_SERVER = re.compile(
    r"fastapi|django|flask|starlette|litestar|aiohttp|http\.server|express|fastify|nestjs|\bnest\b|\bkoa\b|"
    r"hono|\bgin\b|\bchi\b|\becho\b|fiber|axum|actix|rocket|net/http",
    re.IGNORECASE,
)


def role_of(s: Service) -> str:
    """``http`` (asked over its address), ``page`` (looked at), ``library`` or ``cli``."""
    if _SERVER.search(s.stack):
        return "http"
    kind = kind_of(s.stack)
    if kind in ("web", "mobile"):
        return "page"
    if kind not in ("library", "cli"):
        kind = kind_of(f"{s.stack} {s.role}")
    return {"backend": "http", "library": "library", "web": "page"}.get(kind, "cli")


_WORDS = {
    "http": re.compile(
        r"\b(?:GET|POST|PUT|PATCH|DELETE|HEAD)\s+/|\b(?:answers?|returns?|status|responds?"
        r"(?: with)?)\s+[1-5](?:\d\d|xx)\b|\b(?:endpoint|header|database|restart)\b"
    ),
    "page": re.compile(
        r"\b(?:page|screen|click\w*|tick\w*|typ(?:es?|ing)|form|button|heading|picker|picks?|"
        r"picking|choos\w+|select\w*|shows?|shown|displays?|render\w*|browser|dialog|menu|"
        r"submit\w*|pixels?|layout|colou?r)\b",
        re.IGNORECASE,
    ),
    "cli": re.compile(
        r"\b(?:prints?|exit(?:s| code| status)|stdout|stderr|command|option|argument|terminal)\b",
        re.IGNORECASE,
    ),
    "library": re.compile(r"\b(?:import\w*|function|call(?:s|ed)?|raises?|class)\b", re.IGNORECASE),
}
#: Who is seen first: of two services that fit as well, the test goes to the one a person sees.
_SEEN = ("page", "cli", "http", "library")


def service_for(f: Feature, services: list[Service]) -> str:
    """The id of the service whose tests show the feature: what the specification says, else
    the one that most of its acceptance lines talk about. When that is even, the one that a person
    sees, which is a page before all others."""
    known = {s.id for s in services}
    if f.service in known:
        return f.service
    lines = f.acceptance or [f.text]
    points: dict[str, int] = {}
    for s in services:
        name = re.compile(rf"(?<![\w/]){re.escape(s.id)}(?![\w-])", re.IGNORECASE)
        words = _WORDS[role_of(s)]
        # What a page asks for is said as a request too: its own words weigh more.
        points[s.id] = sum(
            (3 if role_of(s) == "page" else 2) * bool(words.search(x)) + bool(name.search(x))
            for x in lines
        )
    best = max(points.values())
    return min(
        (s for s in services if points[s.id] == best), key=lambda s: _SEEN.index(role_of(s))
    ).id


def _texts(spec: ProjectSpec) -> str:
    """All that the specification says in words. A question that nobody answered says nothing."""
    rows = [spec.summary, *spec.constraints, *decided(spec.assumptions)]
    rows += [s.role for s in spec.services]
    rows += [x for f in spec.features for x in (f.text, *f.acceptance)]
    return "\n".join(rows)


_SETTING = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b")
_ENDS = (
    *(("_PORT", "port"), ("_HOST", "host"), ("_DIR", "dir"), ("_FOLDER", "dir")),
    *((e, "file") for e in ("_DB", "_DATABASE", "_FILE", "_PATH")),
)


def settings_of(spec: ProjectSpec) -> dict[str, str]:
    """What a service gets in a test: three names that are always the same, and those of the
    specification whose ending says what they hold."""
    out = {"PORT": "port", "HOST": "host", "DATA_DIR": "dir"}
    for name in _SETTING.findall(_texts(spec)):
        if kind := next((k for e, k in _ENDS if name.endswith(e)), ""):
            out.setdefault(name, kind)
    return out


def wanted_targets(spec: ProjectSpec) -> list[str]:
    """The make targets that the specification names (:func:`.specwords.make_names`) and that
    are not the judge's: the builders write them."""
    own = {*_JUDGE_TARGETS, *_LAYOUT_TARGETS}
    return [t for t in make_names(_texts(spec)) if t not in own]


# -- what llm-gate writes ----------------------------------------------------------------------

_ROOT = """\
{header}
# Each service has a makefile of its own in acceptance/; these targets run all of them.
# One file of the acceptance tests: make acceptance ONLY=acceptance/SERVICE/FILE
# Everything else that `make` can do here is in project.mk.
SERVICES := {services}
ONE = $(if $(filter 1,$(words $(ONLY))),$(word 2,$(subst /, ,$(patsubst ./%,%,$(ONLY)))))
ASKED = $(if $(filter undefined,$(origin ONLY)),{shown},$(or $(filter $(ONE),$(SERVICES)),\
	$(error ONLY is a file of a service of this project, acceptance/SERVICE/FILE, not "$(ONLY)")))
EACH = @rc=0; for s in $(1); do echo "== $$s"; \\
	$(MAKE) --no-print-directory -f acceptance/$$s.mk $@ || rc=1; done; exit $$rc

.PHONY: {phony}
"""


def root_makefile(
    services: Mapping[str, Iterable[str]], wanted: Iterable[str], shown: Iterable[str] | None = None
) -> str:
    """``services``: id → the targets of its makefile. ``wanted``: those that are handed on
    although a folder may have the same name. ``shown``: the services that have acceptance
    tests; None = all."""
    has = {s: set(t) for s, t in services.items()}
    rules = []
    for t in (*_JUDGE_TARGETS, *_LAYOUT_TARGETS):
        there = [s for s in has if t in has[s] or t in ("check", "smoke", "acceptance")]
        if not there:
            continue
        which = "$(ASKED)" if t == "acceptance" else " ".join(there)
        rules.append((t, f"\t$(call EACH,{which})"))
    on = f"\t@$(MAKE) --no-print-directory -f {PROJECT_MK} $@"
    rules += [(t, on) for t in wanted]
    head = _ROOT.format(
        header=HEADER,
        services=" ".join(has),
        shown="$(SERVICES)" if shown is None else " ".join(s for s in has if s in set(shown)),
        phony=" ".join(t for t, _ in rules),
    )
    return (
        head
        + "".join(f"\n{t}:\n{body}\n" for t, body in [*rules, (".DEFAULT", on)])
        + "\nMakefile: ;\n"
    )


_ROUTE = re.compile(r"\b(GET|POST|PUT|PATCH|DELETE)\s+(/[^\s?,;`'\"]*)")
_STATUS = re.compile(r"\b(?:answers?|returns?|status|with)\s+([1-5]\d\d)\b")


def derived_contract(c: Contract, features: Iterable[Feature]) -> str:
    """The least that can stand in a contract nobody could write: the requests that the
    specification names and the statuses it gives for them."""
    paths: dict[str, dict[str, Any]] = {}
    for line in (x for f in features for x in f.acceptance):
        found = list(_ROUTE.finditer(line))
        for n, m in enumerate(found):
            end = found[n + 1].start() if n + 1 < len(found) else len(line)
            said = _STATUS.search(line[m.end() : end])
            path = re.sub(r"/\d+(?=/|$)", "/{id}", m[2].rstrip(".:)"))
            answers = paths.setdefault(path, {}).setdefault(m[1].lower(), {"responses": {}})
            answers["responses"].setdefault(said[1] if said else "default", {"description": line})
    data = {
        "openapi": "3.1.0",
        "info": {"title": c.provider or PurePosixPath(c.path).stem, "version": "1"},
        "paths": paths,
    }
    if c.path.endswith(".json"):
        return json.dumps(data, indent=2, ensure_ascii=False) + "\n"
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True, width=100)


# -- the generator -----------------------------------------------------------------------------


@dataclass
class _Tries:
    """What the passes over one piece left, for the error."""

    levels: list[str] = field(default_factory=list)  # one row for each pass
    kept: list[str] = field(default_factory=list)  # the files with its work


@dataclass
class _Widened:
    """Tests of earlier pieces that have to find at least one element now, no longer only one; or
    the piece's own test (``own``), which has to read the chosen option of a select."""

    texts: dict[str, str] = field(default_factory=dict)  # file → how it has to be
    tests: list[tuple[str, str]] = field(default_factory=list)  # file, test
    rows: list[str] = field(default_factory=list)  # one line for each query
    own: bool = False


@dataclass
class _Clash:
    """The work of a piece that is good but for tests of earlier pieces, which are judged with it."""

    piece: Task
    work: str  # as a diff
    checks: list[Check]  # those tests


class NewGenerator(KitJudge):
    """:class:`.Generator` with the judge and the split described above."""

    what = "a new project"
    outdated_what = "a make target that the specification names is not there"

    def __post_init__(self) -> None:
        super().__post_init__()
        self.by_model: Service | None = None  # the service whose judge a model writes just now
        self.repaired: Counter[str] = Counter()  # piece → the disputes that its builder had
        self.looked_first: set[str] = set()  # the pieces whose test was judged before that
        self.committed: set[str] = set()  # the pieces that this run built
        self.not_widened: set[str] = set()  # tests of pieces for which :meth:`widened` found no way
        self.clash: _Clash | None = None  # what the dispute that runs now is about
        self.clashed: set[str] = set()  # files of earlier tests that had such a dispute
        self.otherwise: list[str] = []  # unit tests that the work looked at last has turned round
        self.green: list[Check] = []  # the tests that were green when the build began
        self.goes_on = False  # the judge stage of this run ends although some tests are missing

    # -- what is there, once the setup has run -------------------------------------------
    @cached_property
    def kits(self) -> dict[str, Kit | None]:
        """Service → its templates. None where a model writes the makefile, or did."""
        spec, out = self.spec, {}
        settings = settings_of(spec)
        for s in spec.services:
            role, mk = role_of(s), self.root / self.place_for(s.id).makefile
            kit = kit_for(
                self.root,
                s.path,
                s.id,
                "library" if role == "library" else "cli",
                self.key_of(s) if role == "cli" else "",
                stack=s.stack,
                django=django_home(self.root, s.path, s.stack),
                role=role if role in ("http", "page") else "other",
                settings=settings,
            )
            if mk.is_file():
                own = self.is_own(self.place_for(s.id).makefile)
                if own and kit is None:
                    raise StageError(
                        f"acceptance/{s.id}.mk is llm-gate's own, but what it was made for is not "
                        f"installed for {s.path}/ any more. Install it there, or delete that file"
                    )
                kit = kit if own else None
            out[s.id] = kit
        return out

    @cached_property
    def old(self) -> bool:
        """Does :class:`.Generator` do everything? It does where the root Makefile is not
        llm-gate's (a model wrote it, in an older run too, or the setup left it), and where no
        template fits any service."""
        if (self.root / "Makefile").is_symlink() or (self.root / "Makefile").exists():
            return not self.is_own("Makefile")
        return not any(self.kits.values())

    def is_own(self, name: str) -> bool:
        """Did llm-gate write this makefile? The state of the run says it: the first line of
        a file can be copied."""
        return name in read_state(self.root)["wrote"]

    def now_own(self, name: str) -> None:
        state = read_state(self.root)
        if name not in state["wrote"]:
            write_state(self.root, {**state, "wrote": [*state["wrote"], name]})

    @cached_property
    def shown_by(self) -> dict[str, str]:
        """Feature → the service whose tests show it."""
        return {f.id: service_for(f, self.spec.services) for f in self.spec.features}

    def key_of(self, s: Service) -> str:
        """The setting that tells a program where the service is that it uses."""
        if not s.depends_on:
            return ""
        named = [n for n in _SETTING.findall(_texts(self.spec)) if n.endswith("_URL")]
        return named[0] if named else f"{slug(s.depends_on[0]).upper()}_URL"

    def service(self, sid: str) -> Service:
        return next(s for s in self.spec.services if s.id == sid)

    def without_kit(self) -> list[Service]:
        return [s for s in self.spec.services if self.kits[s.id] is None]

    @staticmethod
    def place_for(sid: str) -> Place:
        mk = f"acceptance/{sid}.mk"
        return Place(mk, f"acceptance/{sid}", f"make -f {mk}", sid)

    # -- what a file of the judge belongs to ---------------------------------------------
    def owner(self, name: str) -> Service:
        return self.service(PurePosixPath(name).parts[1])

    def kit_of(self, name: str) -> Kit | None:
        s = self.owner(name)
        return self.with_page_kit(s, self.kits[s.id])

    def place_of(self, name: str) -> Place:
        return self.place_for(self.owner(name).id)

    def folders_of(self, name: str) -> tuple[str, list[str]]:
        own = self.owner(name)
        return own.path, [s.path for s in self.spec.services if s is not own]

    def one_test(self, name: str) -> str:
        return f"{self.place.acceptance.command} ONLY={name}"

    def tested(self, part: TestPart) -> Service:
        return self.owner(part.file)

    def judged_now(self) -> list[Service]:
        return [self.by_model] if self.by_model else super().judged_now()

    def all_parts(self) -> list[TestPart]:
        return [
            TestPart(f, kit.test_file(f.id))
            for f in self.spec.features
            if (kit := self.kits[self.shown_by[f.id]])
        ]

    def rows_of(self, part: TestPart) -> list[str]:
        s = self.owner(part.file)
        rows = [f"What is tested: {s.id} ({s.stack}) in {s.path}/: {one_line(s.role, 500)}"]
        rows += [f"- {c}" for c in self.spec.constraints if for_a_test(c)]
        rows += [f"- the interface of {c.provider}: read {c.path}" for c in self.contracts_of(s)]
        if plainfile.is_file(self.root, f"{kit_folder(s.id)}/setup.ts"):
            rows.append(
                "- the matchers of jest-dom (toBeInTheDocument, toBeVisible, …) are not loaded: use "
                "those of vitest alone"
            )
        if names := self.names_of(s):
            fid, file = part.feature.id, f"{kit_folder(s.id)}/{NAMES_FILE}"
            paths = list(self.routes_at(s).get("collections", ()))
            rows.append(kitonly.calls_text(names, fid, self.later_than(fid, names), file, paths))
        return rows

    # -- the test kit of a page, where it has one
    def names_of(self, s: Service) -> PageNames | None:
        """The names on the page ``s``, when its tests are to use its test kit alone. A kit from
        before that was so has not all the helpers, and its tests stay as they were."""
        folder = kit_folder(s.id)
        if "export function chosen(" not in plainfile.text(self.root, f"{folder}/page.tsx"):
            return None
        return read_names(plainfile.text(self.root, f"{folder}/{NAMES_FILE}"))[0]

    def routes_at(self, s: Service) -> dict[str, Any]:
        """What the stand-in of the page ``s`` answers; {} = that cannot be read."""
        text = plainfile.text(self.root, f"{kit_folder(s.id)}/routes.json")
        try:
            data = json.loads(text)
        except ValueError:
            return {}
        return data if isinstance(data, dict) else {}

    def with_page_kit(self, s: Service, kit: Kit | None) -> Kit | None:
        if kit is None or not self.names_of(s):
            return kit
        return replace(
            kit,
            start=kitonly.START,
            notes=kitonly.NOTES,
            imports=kitonly.IMPORTS,
            example=kitonly.EXAMPLE,
        )

    def page_needs(self) -> dict[str, set[str]]:
        """What is built before a feature: those that it needs, and those that own a part of the
        page which it uses by the list of the names."""
        needs = {f: set(n) for f, n in needs_all(self.spec.features).items()}
        for s in self.spec.services:
            if names := self.names_of(s):
                for f, owners in after(names).items():
                    if f in needs:
                        needs[f] |= owners & needs.keys()
        return needs

    def later_than(self, feature: str, names: PageNames) -> set[str]:
        """The features of this page that are built after ``feature``."""
        ids = {f for f, s in self.shown_by.items() if s == names.page}
        needs = self.page_needs()
        tasks = [
            Task(id=f.id, title="", instruction="", depends_on=sorted(needs[f.id] & ids))
            for f in self.spec.features
            if f.id in ids
        ]
        order = [t.id for t in in_order(tasks)]
        return set(order[order.index(feature) + 1 :])

    def past_kit(self, name: str, text: str) -> list[kitonly.Fault] | None:
        part = next((p for p in self.all_parts() if p.file == name), None)
        if part is None or not (names := self.names_of(s := self.owner(name))):
            return None
        fid = part.feature.id
        later = self.later_than(fid, names)
        return kitonly.kit_faults(text, names, fid, later, self.routes_at(s))

    def better_test(self, name: str, text: str) -> tuple[str, list[str]]:
        return kitonly.mended(text, lambda x: self.past_kit(name, x) or [])

    def better_repair(self, diff: str, files: Mapping[str, str]) -> str:
        tree = Worktree.create(self.root, f"repair-{secrets.token_hex(6)}", self.links)
        mended = False
        try:
            if apply_diff(tree.path, diff):
                return ""  # that is told by whoever looks at it
            for name, was in files.items():
                now = plainfile.text(tree.path, name)
                if now == was or not name.endswith(_JS_KINDS):
                    continue
                old = {(f.code, f.why) for f in self.past_kit(name, was) or ()}

                def look(text: str, name: str = name, old: set[Any] = old) -> list[kitonly.Fault]:
                    found = self.past_kit(name, text) or []
                    return [f for f in found if (f.code, f.why) not in old]

                text, done = kitonly.mended(now, look)
                if done:
                    mended = True
                    (tree.path / name).write_text(text, encoding="utf-8")
                    self.say(
                        f"      llm-gate mended what has one right answer in {name}: {'; '.join(done)}"
                    )
            return tree.diff()[0] if mended else ""
        finally:
            tree.remove()

    def contracts_of(self, s: Service) -> list[Contract]:
        """Those that a service gives or uses."""
        return [c for c in self.spec.contracts if s.id in (c.provider, *c.consumers)]

    def facts_of(self, part: TestPart) -> str:
        s = self.owner(part.file)
        ran = [r for r in self.setup_ran() if r.startswith(f"{s.path}: ")]
        return Facts(self.root, [s.path], ran).text()

    # -- the judge -----------------------------------------------------------------------
    def stage_judge(self, stage: Stage) -> None:
        names = ", ".join(s.id for s in self.without_kit())
        if self.old and (self.root / "Makefile").is_file():
            note = (
                "the project has a root Makefile that llm-gate did not write (a command of the "
                "setup left it, or a model wrote it in an earlier run), so a model writes the whole "
                "judge. For llm-gate's own templates delete that file before this stage"
            )
            self.notices.append(note)
            self.say(f"      judge: {note}")
        elif names:
            note = (
                f"no template of llm-gate fits what is installed for {names} (no test runner that "
                "it knows, or more than one manifest), or a model wrote its makefile before: a "
                "model writes that part of the judge"
            )
            self.notices.append(note)
            self.say(f"      judge: {note}")
        super().stage_judge(stage)

    def judge_parts(self) -> int:
        if self.old:
            return super().judge_parts()
        models = sum(len(self.jobs_for(s)) for s in self.without_kit())
        kits = sum(1 + needs_rules(k.contract) for k in self.page_kits())
        return len(self.all_parts()) + bool(self.spec.contracts) + kits + models

    def judge_reviews(self) -> int:
        return 0 if self.old or not self.cfg.judge_review else len(self.all_parts())

    def write_root(self) -> None:
        """The root Makefile, for what the makefiles of the services have now."""
        has = {}
        for s in self.spec.services:
            text = plainfile.text(self.root, self.place_for(s.id).makefile)
            has[s.id] = _MAKE_TARGET.findall(text)
        shown = {*self.shown_by.values(), *(s.id for s in self.without_kit())}
        shown |= {t.service for t in self.fixed_tests()}
        text = root_makefile(has, wanted_targets(self.spec), shown)
        p = self.own_file("Makefile")
        self.now_own("Makefile")
        p.write_text(text, encoding="utf-8")

    def write_judge(self, stage: Stage, problems: list[str]) -> None:
        """The makefiles and what belongs to them by code, then the contracts and the kits of
        the pages, then one small task for each feature."""
        if self.old:
            super().write_judge(stage, problems)
            return
        self.write_root()  # first: it says to a resumed run whose judge this is
        for sid, kit in self.kits.items():
            if kit is None:
                continue
            place = self.place_for(sid)
            self.say(f"      judge: {place.makefile} is written by llm-gate, for {kit.name}")
            if new := not (self.root / place.makefile).exists():
                self.now_own(place.makefile)
            self.write_missing({place.makefile: kit.makefile, **kit.files, **kit.skeleton})
            if new:
                self.try_scripts(kit, place)
        self.write_root()
        if self.by_feature() and any(t in STARTS for t in wanted_targets(self.spec)):
            self.write_missing({START_FILE: script()})
        self.tell_services()
        time_before = self.judge_time()
        self.provide_contracts(stage)
        # Only now it is known which jobs a page has: the stage gets the time of those.
        self.stage_deadline += self.judge_time() - time_before
        self.write_page_kits(stage)
        self.write_fixed()
        self.write_root()  # again: it runs the tests of those services that have some
        parts = self.all_parts()
        for sid, kit in self.kits.items():
            if kit is not None:
                self.drop_extra(kit, self.place_for(sid), parts)
        self.write_parts(parts, stage)
        self.write_by_model(stage)
        gone = self.untested()
        self.goes_on = 0 < len(gone) < len(parts)
        if problems := self.formatted(stage):
            raise self.not_good([*(self.parts_missing() if self.goes_on else ()), *problems])
        if gone:
            stage.detail = f"no test for {', '.join(gone)}; the other features are built first"
            wait = f", nor {', '.join(later)} that need them" if (later := self.waiting()) else ""
            self.say(
                f"      judge: no test for {', '.join(gone)}: not built now{wait}; --resume asks for "
                "the tests first"
            )

    def tell_services(self) -> None:
        """Where the features are tested, when llm-gate had to choose that."""
        chosen = [f.id for f in self.spec.features if not f.service]
        if len(self.spec.services) > 1 and chosen:
            rows = ", ".join(f"{fid} in {self.shown_by[fid]}" for fid in chosen)
            note = f"llm-gate chose the service whose tests show a feature: {rows}"
            self.notices.append(f"{note} (`service` in the specification decides it)")
            self.say(f"      judge: {note}")

    # -- the tests that belong to no feature
    @cached_property
    def fixed(self) -> tuple[list[FixedTest], list[str]]:
        """What llm-gate can ask of the services beside the features, and what it cannot.
        The contracts must be there."""
        spec, text = self.spec, _texts(self.spec)
        over_http = [s for s in spec.services if role_of(s) == "http"]
        found: list[FixedTest | str] = []

        def lines(s: Service) -> list[str]:
            only = len(over_http) == 1
            shown = [f for f in spec.features if only or self.shown_by[f.id] == s.id]
            return [x for f in shown for x in f.acceptance]

        for s in over_http:
            found.append(requests_test(self.root, spec, s, self.kits[s.id], lines(s)))
        for page in (s for s in spec.services if role_of(s) == "page"):
            behind = [s for s in over_http if s.id in page.depends_on]
            behind = behind or (over_http if len(over_http) == 1 else [])
            for s in behind[:1]:
                kit = self.kits[s.id]
                found.append(together_test(self.root, spec, page, s, kit, lines(s), text))
            for s in behind[1:]:
                found.append(f"no test shows that {page.id} and {s.id} fit together")
        tests: dict[str, FixedTest] = {}
        notes = [x for x in found if isinstance(x, str)]
        for t in (x for x in found if isinstance(x, FixedTest)):
            if t.file in tests:  # a second page of the same service
                notes.append(f"no test shows that {t.title}")
            else:
                tests[t.file] = t
        return list(tests.values()), notes

    def fixed_tests(self) -> list[FixedTest]:
        """Those that this project has; one from before has none."""
        names = (f"acceptance/*/{n}.json" for n in (REQUESTS, TOGETHER))
        if self.old or not any(any(self.root.glob(n)) for n in names):
            return []  # what they ask is not looked for yet: the contracts may not be there
        return [t for t in self.fixed[0] if plainfile.is_file(self.root, t.file)]

    def write_fixed(self) -> None:
        """One that does not fail as it should now would prove nothing, or stay red for
        ever: it is left out, and a notice says so."""
        tests, notes = self.fixed
        for t in tests:
            if (self.root / t.file).is_file():
                continue
            self.write_missing(t.files)
            (r,) = self.checks([Check(t.title, self.one_test(t.file), _ONE_TEST_S)])
            kit = self.kits[t.service]
            assert kit is not None
            why = run_problem(r.output, *count_tests(r.output), kit.package)
            if not why:
                self.say(f"      judge: {t.file} is written by llm-gate: {t.title}")
                continue
            for name in t.files:
                (self.root / name).unlink(missing_ok=True)
            notes = [*notes, f"left out, {t.title}: {in_short(self.clean(why))}"]
        self.notices += [n for n in notes if n not in self.notices]
        for n in notes:
            self.say(f"      judge: {n}")

    def drop_extra(self, kit: Kit, place: Place, parts: list[TestPart]) -> None:
        for t in self.fixed_tests():
            feature = Feature(t.id, t.title)
            parts = [*parts, TestPart(feature, t.file)]
        super().drop_extra(kit, place, parts)

    def acceptance_files(self) -> dict[str, str]:
        """No model corrects a test that llm-gate wrote, or the kit of a page."""
        own, files = {n for t in self.fixed_tests() for n in t.files}, super().acceptance_files()
        kits = [f"{kit_folder(s.id)}/" for s in self.spec.services]
        closed = tuple(k for k in kits if f"{k}{NAMES_FILE}" in files)
        return {n: x for n, x in files.items() if n not in own and not n.startswith(closed)}

    def gate(self) -> list[str]:
        if self.old or not (gone := self.parts_missing()):
            return super().gate()
        if not self.goes_on:
            return gone
        without = self.untested()
        tested = [f for f in self.spec.features if f.id not in without]
        spec = replace(self.spec, features=tested)
        return judge_gate(self.root, spec, self.checks, self.place) or self.relock()

    def untested(self) -> list[str]:
        """The features that have no test file, where each must have one of its own."""
        parts = self.all_parts() if self.by_feature() else []
        return [p.feature.id for p in parts if not plainfile.is_file(self.root, p.file)]

    def waiting(self) -> list[str]:
        """The features with a test that need one without, or a part of the page that it owns."""
        gone, needs = set(self.untested()), self.page_needs()
        late, before = set(gone), set[str]()
        while late != before:
            before = set(late)
            late |= {f for f in needs if needs[f] & late}
        return [f for f in needs if f in late - gone]

    def write_late(self, stage: Stage) -> None:
        """A resumed build: first the tests that the judge stage ended without. Only what is
        committed counts as there: an interrupted run may have left a file nobody looked at."""
        if self.goes_on or not self.by_feature():  # this run has tried it just now
            return
        known = set(git(self.root, "ls-files", "-z").stdout.split("\0"))
        parts = [p for p in self.all_parts() if p.file not in known]
        if not parts:
            return
        self.stage_deadline = time.monotonic() + self.judge_time()
        try:
            self.write_parts(parts, stage)
        finally:
            self.stage_deadline = math.inf
        if new := [p.file for p in parts if plainfile.is_file(self.root, p.file)]:
            git(self.root, "add", "--", *new)
            message = "llm-gate new: acceptance tests that were missing"
            git(self.root, "commit", "--no-gpg-sign", "-q", "-m", message, "--", *new, env=_GIT_ID)

    # -- the contracts
    def provide_contracts(self, stage: Stage) -> None:
        """The interfaces, before the tests that go by them, as one small task. When it fails
        twice, llm-gate writes down what the specification itself says of them."""
        paths = [c.path for c in self.spec.contracts]
        for _ in range(2):
            if not (wrong := self.contracts_wrong()):
                return
            self.need_judge_time(f"{_CONTRACTS}, and the tests")
            job = f"{self.contract_text(wrong)}\n\n{self.facts()}"
            try:
                res = self.cascade(
                    job,
                    stage,
                    judged=False,
                    task=_CONTRACTS,
                    deny=self.only(*paths),
                    limit_s=self.cfg.judge_feature_s,
                )
                self.take_only(res, paths, _CONTRACTS, stage, _CONTRACTS)
            except StageError as exc:
                self.notices.append(str(exc))
        bad = "\n".join(contract_problems(self.root, self.spec))
        for c in self.spec.contracts:
            if f"the contract {c.path} " in bad:
                p = self.own_file(c.path)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(derived_contract(c, self.spec.features), encoding="utf-8")
                self.notices.append(
                    f"no model wrote a usable {c.path}: llm-gate put down the requests and "
                    "statuses that the specification names, and nothing about their bodies"
                )
        self.notices += self.too_long()

    def contracts_wrong(self) -> list[str]:
        return contract_problems(self.root, self.spec) + self.too_long()

    def too_long(self) -> list[str]:
        out = []
        for c in self.spec.contracts:
            n = len(plainfile.text(self.root, c.path).splitlines())
            if n > _CONTRACT_LINES:
                out.append(f"the contract {c.path} has {n} lines; at most {_CONTRACT_LINES}")
        return out

    def contract_text(self, wrong: list[str]) -> str:
        rows = [
            f"- {c.path}: what {c.provider or 'the service'} offers"
            + (f" to {', '.join(c.consumers)}" if c.consumers else "")
            for c in self.spec.contracts
        ]
        features = "\n\n".join(self.asked_of(f) for f in self.spec.features)
        return f"""\
Write the contracts between the services of a new project, and no other file:
{chr(10).join(rows)}

Now:
{chr(10).join(f"- {w}" for w in wrong)}

The form: OpenAPI 3.1 for an HTTP interface. Each path with its methods, parameters, the fields of \
the request and of each answer with their types, and every status that is named below. At most \
{_CONTRACT_LINES} lines: use `components` for what comes twice; no examples, no descriptions longer \
than a line. Write the file in parts when it is long. Add nothing that is not asked for.

{chr(10).join(f"- {c}" for c in self.spec.constraints)}

{features}

When the files are written, stop."""

    # -- the names and the test kit of a page (`new.page_kit`)
    def page_kits(self) -> list[PageKit]:
        """The pages that get one. While its contract is not written, a page counts whose
        packages fit."""
        out: list[PageKit] = []
        if self.old or self.cfg.page_kit == "off":
            return out
        for s in self.spec.services:
            shown = [f for f in self.spec.features if self.shown_by[f.id] == s.id]
            behind = self.behind(s)
            if role_of(s) != "page" or self.kits[s.id] is None or not shown or not behind:
                continue
            if len(behind) > 1:  # the kit has one stand-in, for one contract
                note = f"{s.id} uses more than one interface, so it gets no test kit"
                self.notices += [note] if note not in self.notices else []
                continue
            at = behind[0].path
            contract = _read(self.root, at) or _SOME_CONTRACT
            if kit_fits(self.root, s.path, s.id, contract):
                out.append(PageKit(s, shown, at, contract))
        return out

    def behind(self, page: Service) -> list[Contract]:
        """The interfaces over HTTP that a page uses."""
        return [
            c
            for c in self.spec.contracts
            if c.provider != page.id
            and (page.id in c.consumers or c.provider in page.depends_on)
            and c.path.endswith((".yaml", ".yml", ".json"))
        ]

    def write_page_kits(self, stage: Stage) -> None:
        """A model writes the names and the rules, llm-gate the rest of the kit. There is none
        with names that somebody guessed: the stage stops when no list is good."""
        for kit in self.page_kits():
            page = kit.page
            names = json.loads(self.checked_file(names_job(kit, self.spec), stage))
            rules = None
            if needs_rules(kit.contract):
                rules = read_rules(self.checked_file(rules_job(kit, self.spec), stage))
            for name, text in kit_at(page.path, page.id, names, kit.contract, rules).items():
                p = self.own_file(name)
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(text, encoding="utf-8")
            self.say(f"      judge: {kit_folder(page.id)}/ is written by llm-gate")

    def checked_file(self, job: FileJob, stage: Stage) -> str:
        """The text of the file of ``job``, once nothing is wrong with it. One that is there
        and good stays; else a model gets :data:`TRIES` tries, each with what was wrong.
        What llm-gate can mend itself is mended in the file first."""

        def look(failed: str = "") -> list[str]:
            if plainfile.is_file(self.root, job.file):
                text = plainfile.text(self.root, job.file)
                if (better := job.mend(text)) != text:
                    self.own_file(job.file).write_text(better, encoding="utf-8")
                    self.say(f"      judge: {job.name} … llm-gate mended what has one right answer")
                found = job.problems(better)
                return [str(self.clean(x)) for x in found]
            return [failed or f"{job.file} was not written"]

        there = plainfile.is_file(self.root, job.file)
        wrong = look() if there else []
        if there and not wrong:
            self.say(f"      judge: {job.name} … there already")
            return plainfile.text(self.root, job.file)
        for _ in range(TRIES):
            self.need_judge_time(f"{job.name}, and the tests")
            failed = ""
            try:
                res = self.cascade(
                    job.text(wrong),
                    stage,
                    judged=False,
                    task=job.name,
                    deny=self.only(job.file),
                    limit_s=self.cfg.judge_feature_s,
                )
                self.take_only(res, [job.file], job.name, stage, job.name)
            except StageError as exc:
                failed = self.clean(str(exc))
            if not (wrong := look(failed)):
                self.say(f"      judge: {job.name} … written")
                return plainfile.text(self.root, job.file)
            self.say(f"      judge: {job.name} … not good yet: {in_short(wrong[0])}")
        raise StageError(
            f"{job.name}: no usable {job.file} after {TRIES} tries. It is left uncommitted; mend it, "
            f"or let --resume ask again:\n{listed(wrong)}"
        )

    # -- a service without a template
    def jobs_for(self, s: Service) -> list[tuple[str, str]]:
        """What a model writes for it: short name → the task."""
        p = self.place_for(s.id)
        jobs = [
            (
                f"the makefile of {s.id}",
                f"""\
The file {p.makefile}, called from the root of the project as `{p.make} TARGET`, with the .PHONY \
targets `check` (formatter in check mode, linter, type checker, unit tests and smoke tests of \
{s.path}/ only), `smoke` and `acceptance` (the tests in {p.tests}/). No target hides an exit code \
or cuts a test runner's summary. Only tools that are installed.""",
            ),
            (
                f"the smoke tests of {s.id}",
                f"""\
Smoke tests in {s.path}/: at least one real test that {s.id} starts (or loads) and answers. \
`{p.check.command}` and `{p.smoke.command}` pass once they are written. When there is no program \
yet, write the smallest one that starts, and no feature. A test waits at most 30 seconds.""",
            ),
        ]
        for f in self.spec.features:
            if self.shown_by[f.id] == s.id:
                jobs.append(
                    (
                        f"feature {f.id}",
                        f"""\
One file of acceptance tests in {p.tests}/, run by `{p.acceptance.command}`, for this feature alone.
{self.asked_of(f)}
The tests look at {s.id} from outside. Every test's name holds the id of the feature, for example \
test_{slug(f.id)}_….{self.rules_text()}""",
                    )
                )
        return jobs

    def jobs_left(self, s: Service) -> list[tuple[str, str]]:
        """Without what an earlier run wrote."""
        folder = self.root / self.place_for(s.id).tests
        text = "\n".join(
            plainfile.text(self.root, p)
            for p in sorted(folder.rglob("*"))
            if "__pycache__" not in p.parts
        )
        there = {
            f"feature {f.id}"
            for f in self.spec.features
            if not unnamed_features(replace(self.spec, features=[f]), text)
        }
        jobs = self.jobs_for(s)
        if there:
            there |= {name for name, _ in jobs[:2]}
        elif (self.root / self.place_for(s.id).makefile).is_file():
            there.add(jobs[0][0])
        return [j for j in jobs if j[0] not in there]

    def write_by_model(self, stage: Stage) -> None:
        """The parts of the services without a template; what the gate says goes back."""
        services = self.without_kit()
        for s in services:
            self.by_model = s
            left = self.jobs_left(s)
            for n, (name, job) in enumerate(left):
                self.need_judge_time(", ".join(x for x, _ in left[n:]))
                if not self.judge_part(name, self.model_text(s, job), stage):
                    self.notices.append(f"{name}: it changed files that are not its own; not taken")
            self.write_root()
        for _ in range(self.cfg.judge_rounds - 1 if services else 0):
            if not (problems := self.formatted(stage)):
                break
            self.need_judge_time("; ".join(problems)[:1500])
            wrong = "\n".join(f"- {p}" for p in problems)
            job = f"Other agents wrote this already, and this is wrong:\n{wrong}\n\nFix only that."
            for s in services:
                self.by_model = s
                self.judge_part(f"the judge of {s.id}", self.model_text(s, job), stage)
            self.write_root()
        self.by_model = None

    def outside(self, files: Iterable[Mapping[str, str]]) -> list[str]:
        """While a model writes the judge of one service: what is llm-gate's or another's."""
        s = self.by_model
        if s is None:
            return super().outside(files)
        p = self.place_for(s.id)
        closed = {"Makefile", *(c.path for c in self.spec.contracts)}
        folders = [f"{x.path}/" for x in self.spec.services if x is not s and x.path != "."]
        return [
            n
            for n in (f["path"] for f in files)
            if n in closed
            or (n.startswith("acceptance/") and n != p.makefile and not n.startswith(f"{p.tests}/"))
            or n.startswith(tuple(folders))
        ]

    def model_text(self, s: Service, what: str) -> str:
        p = self.place_for(s.id)
        rows = [f"The service: {s.id} ({s.stack}) in {s.path}/: {one_line(s.role, 500)}"]
        rows += [f"- {c}" for c in self.spec.constraints]
        rows += [f"- the interface of {c.provider}: read {c.path}" for c in self.contracts_of(s)]
        return f"""\
This is a new project. Its services were just created; no feature exists yet. Prepare how the \
service {s.id} will be judged. Do NOT build its features.

{chr(10).join(rows)}

{what}

You may write {p.makefile}, in {p.tests}/ and in {s.path}/, and nowhere else. The acceptance tests \
must run and FAIL now, because nothing is built. Later agents build against these files and \
cannot change them.

{installed_here(p)}"""

    # -- the build ----------------------------------------------------------------------
    def ruled(self) -> LocalWorker:
        worker = super().ruled()
        if not isinstance(worker, LocalWorker):
            return worker
        if self.by_model:
            p = self.place_for(self.by_model.id)
            more = [f"bash:{x}" for x in (*(c.command for c in p.all()), p.format)]
        else:
            more = [f"bash:{c.command}" for c in self.start_checks()]
        return replace(worker, allow=(*worker.allow, *more))

    def targets_checks(self) -> list[Check]:
        """Are the targets there that the specification names? For that the file is read: `make`,
        also with ``-n``, would run what is in it. The one that starts the project is started."""
        rows = [
            Check(f"target {t}", f"grep -nE '{_RULE.format(t)}' {PROJECT_MK}", 60)
            for t in wanted_targets(self.spec)
        ]
        return [*rows, *self.start_checks()]

    def start_checks(self) -> list[Check]:
        """None where a model wrote a part of the judge, or where it is from before the script."""
        if not plainfile.is_file(self.root, START_FILE) or not self.by_feature():
            return []
        stays = any(role_of(s) in ("http", "page") for s in self.spec.services)
        wanted = [t for t in wanted_targets(self.spec) if t in STARTS]
        return [start_check(t, may_end=not stays) for t in wanted]

    def targets_missing(self) -> str:
        wanted = wanted_targets(self.spec)
        if self.old or not wanted:
            return ""
        text = plainfile.text(self.root, PROJECT_MK)
        phony = {
            x for row in re.findall(r"^\.PHONY\s*:(.*)$", text, re.MULTILINE) for x in row.split()
        }
        gone = [t for t in wanted if not re.search(_RULE.format(t), text, re.MULTILINE)]
        out = [f"{PROJECT_MK} has no line that begins with `{t}:`" for t in gone]
        for t in wanted:
            if t not in phony and t not in gone and (self.root / t).exists():
                out.append(
                    f"`make {t}` does nothing: {t} is a file or folder too; list it in .PHONY"
                )
        return "\n".join(out)

    def ways(self) -> str:
        """What the builders must keep to so that the tests reach what they build."""
        rows = []
        for s in self.spec.services:
            if not (kit := self.with_page_kit(s, self.kits[s.id])):
                continue
            rows.append(f"- {s.id}: the tests reach it so: {kit.start}.")
            if role_of(s) == "http" and not kit.django:
                names = ", ".join(f"{k} ({SETTINGS[v]})" for k, v in settings_of(self.spec).items())
                rows.append(
                    f"  So that command starts {s.id}, listens on HOST and PORT and keeps all data "
                    f"where these settings say: {names}. Without them it takes the project's own "
                    "defaults"
                )
            if role_of(s) == "cli" and (key := self.key_of(s)):
                rows.append(f"  The setting {key} tells it where {s.depends_on[0]} is")
            rows.append(f"  Its unit tests go into {kit.unit}")
        rows.append(
            "- The root Makefile is llm-gate's and has the targets check, smoke, unit and "
            f"acceptance. Every other target (run, stop, …) goes into the file {PROJECT_MK} at the "
            "root, where `make NAME` finds it; recipes start at the root of the project"
        )
        for t in self.fixed_tests():
            rows.append(f"- When all features are built this must hold too: {t.told}")
        return "\n".join(rows)

    def red_parts(self) -> list[TestPart]:
        """The features whose own test is not green now, and that can be built: they have
        one, and so has all that they need."""
        later = {*self.untested(), *self.waiting()}
        parts = [p for p in self.all_parts() if p.feature.id not in later]
        asked = [Check(p.name, self.one_test(p.file), _ONE_TEST_S) for p in parts]
        res = self.checks(asked)
        self.green += [c for c, r in zip(asked, res, strict=True) if r.ok]
        return [p for p, r in zip(parts, res, strict=True) if not r.ok]

    def red_fixed(self) -> list[FixedTest]:
        tests = self.fixed_tests()
        asked = [Check(t.title, self.one_test(t.file), _ONE_TEST_S) for t in tests]
        res = self.checks(asked)
        self.green += [c for c, r in zip(asked, res, strict=True) if r.ok]
        return [t for t, r in zip(tests, res, strict=True) if not r.ok]

    def tasks_left(self) -> list[Task]:
        """What is not built yet: nothing is, when all tests are green and no target is
        missing. What belongs to the whole project waits until every feature has a test.
        What is green already is remembered: no piece may break it."""
        self.green = []
        if self.untested():
            return self.tasks_for(self.red_parts(), [], False)
        # A builder of a feature may have written the targets, and nobody has started them.
        targets = self.targets_missing() or not all(r.ok for r in self.checks(self.start_checks()))
        return self.tasks_for(self.red_parts(), self.red_fixed(), bool(targets))

    def by_feature(self) -> bool:
        """Has every feature a test file of its own that can be run alone?"""
        return not self.old and not self.without_kit()

    def tasks_for(self, red: list[TestPart], fixed: list[FixedTest], targets: bool) -> list[Task]:
        """One task for each of these features: what others use first (the services that a
        service depends on), then as they stand, each behind those that it needs. Then what
        belongs to no feature."""
        depth: dict[str, int] = {}

        def deep(sid: str, seen: tuple[str, ...] = ()) -> int:
            if sid not in depth:
                below = [d for d in self.service(sid).depends_on if d not in (*seen, sid)]
                depth[sid] = max((deep(d, (*seen, sid)) + 1 for d in below), default=0)
            return depth[sid]

        ids, needs = {p.feature.id for p in red}, self.page_needs()
        tasks = [
            Task(
                id=p.feature.id,
                title=f"{p.feature.id}: {one_line(p.feature.text, 90)}",
                instruction=self.feature_job(p),
                # By way of one that is built already, too.
                depends_on=sorted(needs[p.feature.id] & ids),
                checks=[Check(p.name, self.one_test(p.file), _ONE_TEST_S)],
            )
            for p in sorted(red, key=lambda p: deep(self.shown_by[p.feature.id]))
        ]
        tasks += [
            Task(
                id=t.id,
                title=t.title,
                instruction=self.fixed_job(t),
                checks=[Check(t.title, self.one_test(t.file), _ONE_TEST_S)],
            )
            for t in fixed
        ]
        if targets:
            tasks.append(
                Task(
                    id=PROJECT_MK,
                    title="how the project is run",
                    instruction=self.targets_job(),
                    # What is not built does not start, and that is no fault of the target.
                    depends_on=[p.feature.id for p in red] if self.start_checks() else [],
                    checks=self.targets_checks(),
                )
            )
        return in_order(tasks)

    def around(self) -> str:
        """The project in short, for a task that builds one feature of it."""
        s = self.spec
        rows = [f"The project {s.name}: {s.summary}", "Its services:"]
        rows += [f"- {x.id} in {x.path}/ ({x.stack}): {x.role}" for x in s.services]
        rows += [f"- {c.path}: the interface of {c.provider}; keep to it" for c in s.contracts]
        for title, lines in (
            ("What must or must not be:", s.constraints),
            ("What was decided:", decided(s.assumptions)),
            ("How the owner usually builds, where it fits:", [c.text for c in s.conventions]),
        ):
            rows += [title, *(f"- {x}" for x in lines)] if lines else []
        return "\n".join(rows)

    def feature_job(self, part: TestPart) -> str:
        f, s = part.feature, self.owner(part.file)
        behind = named = shown = ""
        if role_of(s) == "page":
            shown = (
                "- What a person reads on the page is text in its element. Hide nothing from a test: "
                "no word that only the stylesheet draws, nothing hidden from screen readers for it.\n"
            )
        if names := read_names(plainfile.text(self.root, f"{kit_folder(s.id)}/{NAMES_FILE}"))[0]:
            named = part_of(names, f.id)
        if named:
            named = (
                "\nThe names on the page were fixed before anything was built. Keep to them; where "
                f"the test of this feature needs more or something else, the test counts:\n{named}\n"
            )
        if role_of(s) == "page" and s.depends_on:
            behind = (
                f"\n- In that test the service behind {s.id} is replaced. So look whether "
                f"{', '.join(s.depends_on)} really answers what this feature asks for; if not, "
                "build that too, with a unit test."
            )
        return f"""\
Build ONE feature of this new project, {f.id}, and no other.

{self.asked_of(f)}

- Its test is {part.file}. `{self.one_test(part.file)}` is red now and must be green at the end. \
`make check` must stay green.{behind}
- The feature needs unit tests of its own, run by `make check`, in new files.
- In a test look for a control inside its form or row, never page-wide: other features add more \
controls with similar names.
- The unit tests that are there belong to other features. Change one only when it fails because its \
query finds your work too, and then only narrow that query to its form or row. llm-gate runs the \
changed test on the code before your work as well.
- The root Makefile, the contracts and everything in acceptance/ are given: do not change them.
{shown}{_IF_WRONG}{named}
{self.around()}

{self.ways()}

{_INSTALLED}{self.advice()}"""

    def fixed_job(self, t: FixedTest) -> str:
        return f"""\
{_ALL_BUILT} See to it that this holds as well, and build nothing \
else: {t.title}.

- {t.told}.
- `{self.one_test(t.file)}` must be green at the end, and `make check` must stay green. Run it first; \
when it is green already, change nothing and say so.
- Mend the cause where all such requests pass, not one request alone.
- A unit test that is there may say the opposite of this. Then change in it only what this makes \
wrong, with as many assertions as before; leave every other test as it is.
- The root Makefile, the contracts and everything in acceptance/ are given: do not change them.
{_IF_WRONG}
{self.around()}

{self.ways()}

{_INSTALLED}{self.advice()}"""

    def targets_job(self) -> str:
        names = ", ".join(f"`make {t}`" for t in wanted_targets(self.spec))
        said = [x for x in _texts(self.spec).splitlines() if make_names(x)]
        tried = "Only the names are looked up in the file. Nobody runs the targets, so read what they start."
        if starts := self.start_checks():
            tried = f"""\
The names are looked up in the file, and what starts the project is really started: \
{", ".join(f"`{c.command}`" for c in starts)} runs `make` from the root of a fresh copy of the project for a few \
seconds, with PORT set to a free port. It must not end with an error{"" if "--may-end" in starts[0].command else ", nor end at once"}. Run that yourself.
- Each line of a recipe starts at the root of the project, and after a `cd` every path counts from \
the new folder: `cd api && .venv/bin/python …`, not `cd api && api/.venv/bin/python …`.
- The packages are installed there and there may be no network: install only what is missing.
- You cannot try the other targets, so read what they start."""
        return f"""\
Write the file {PROJECT_MK} at the root of this new project with the targets behind {names}, all \
.PHONY, each in a line of its own that begins with its name (`run:`), and what they need. {_ALL_BUILT} What the specification \
says about them:
{chr(10).join(f"- {x}" for x in said)}

- {tried}
- A target that runs tests calls `$(MAKE) check acceptance`.
- The root Makefile and everything in acceptance/ are given: do not change them.

{self.around()}

{self.ways()}

{_INSTALLED}{self.advice()}"""

    def build_text(self) -> str:
        if self.old:
            return super().build_text()
        return f"{super().build_text()}\n\n{self.ways()}"

    def build_once(self, stage: Stage) -> dict[str, Any]:
        """With a test for each feature the split is known, and no planner is asked. Each task
        is a piece with a ladder and a commit of its own. One that stays red is left out with
        those that need it, and the others are built. When one was built after it, what is left is
        tried once more: a test may need more than the specification says. ``--resume`` goes on
        with the rest."""
        if not self.by_feature():
            return super().build_once(stage)
        self.put_into_rows(stage)
        tasks = self.tasks_left()
        if not tasks:
            stage.detail = "every feature is built already"
        built: list[Task] = []
        red: dict[str, tuple[dict[str, Any], str]] = {}  # failed → the last ladder, and why
        skipped: dict[str, str] = {}
        tries = {t.id: _Tries() for t in tasks}
        for again in (False, True):
            helped = False  # was a piece committed after another one went red?
            for t in [t for t in tasks if not again or t.id in red or t.id in skipped]:
                if gone := [d for d in t.depends_on if d in red or d in skipped]:
                    skipped[t.id] = f"needs {', '.join(gone)}"
                    continue
                if self.remaining() <= 0:
                    if t.id not in red:
                        skipped[t.id] = f"new.max_time_s {self.cfg.max_time_s:g} reached"
                    continue
                if t.id in red:
                    self.say(f"      build: {t.id} is tried again after the others")
                skipped.pop(t.id, None)
                res, why = self.build_piece(
                    self.what_is_missing(t, tasks, built), built, stage, tries[t.id]
                )
                if why and self.red_baseline(res):
                    raise StageError("\n".join([*(x for _, x in red.values()), why]))
                if why:
                    red[t.id] = res, why
                    continue
                red.pop(t.id, None)
                self.commit_piece(t, res)
                built.append(t)
                self.committed.add(t.id)
                helped = helped or bool(red)
                self.say(f"      build: {t.id} is done and committed")
            if not helped:
                break
        if not red and not skipped:
            return {"status": "ok", "diff": "", "compiled": []}
        failed = [red[t.id] for t in tasks if t.id in red]
        rows = [why for _, why in failed]
        rows += [f"the piece {x} was not started: {why}" for x, why in skipped.items()]
        rows += [self.time_said()] if self.remaining() <= 0 else []
        rows += [f"built and committed: {', '.join(t.id for t in built)}"] if built else []
        first = next(t.id for t in tasks if t.id in (red or skipped))
        error = "\n".join([*rows, f"--resume goes on with {first}"])
        if not failed:
            raise StageError(error)
        return {**failed[0][0], "error": error}

    def put_into_rows(self, stage: Stage) -> None:
        """The names of a page from before llm-gate looked for a control of each row that stands
        beside the rows (:func:`.for_each_row`): no page can pass a test that looks for it there.
        The list and those tests are changed together, without a model, when each test can only
        mean one row, and nothing that uses the control is built."""
        for s in self.spec.services:
            names = self.names_of(s)
            features = [f for f in self.spec.features if self.shown_by[f.id] == s.id]
            if names is None or not (found := for_each_row(names, features)):
                continue
            said = [f"{p.told} is one for each row ({words})" for p, words in found]
            try:
                why = self.changed_names(
                    s, features, {p.control.owner for p, _ in found}, said, stage
                )
            except (WorkspaceError, OSError, ValueError, subprocess.SubprocessError) as exc:
                why = str(exc)
            if why:
                note = f"{kit_folder(s.id)}/{NAMES_FILE}: {'; '.join(said)}. It stays there: {why}"
                self.notices += [note] if note not in self.notices else []

    def changed_names(
        self, s: Service, features: list[Feature], owners: set[str], said: list[str], stage: Stage
    ) -> str:
        """The change of :meth:`put_into_rows` for one page; why it is not made, or ``""``."""
        parts = [p for p in self.all_parts() if plainfile.is_file(self.root, p.file)]
        mine = [p for p in parts if p.feature.id in owners]
        if built := [p.name for p in mine if self.checks([self.check_of(p)])[0].ok]:
            return f"{', '.join(built)} is built with it"
        at = f"{kit_folder(s.id)}/{NAMES_FILE}"
        text = into_rows(plainfile.text(self.root, at), features)
        names, _ = read_names(text)
        if names is None or for_each_row(names, features):
            return "the row has a control of that name already"
        new, tests = {at: text}, list[tuple[str, str]]()
        for p in parts:
            if self.owner(p.file) != s:
                continue
            was, fid = plainfile.text(self.root, p.file), p.feature.id
            later = self.later_than(fid, names)
            look = partial(
                kitonly.kit_faults, names=names, feature=fid, later=later, routes=self.routes_at(s)
            )
            better, _ = kitonly.mended(was, look)
            old = {(f.code, f.why) for f in self.past_kit(p.file, was) or ()}
            if left := [f for f in look(better) if (f.code, f.why) not in old]:
                return f"{p.file}, {left[0].said}. Delete that test and let --resume have it written again"
            if better != was:
                new[p.file] = better
                changed = set(weakened(p.file, was, better, set()).tests)
                tests += [(p.file, n) for n in read_tests(p.file, better).tests if n in changed]
        tree = Worktree.create(self.root, f"repair-{secrets.token_hex(6)}", self.links)
        try:
            files = self.acceptance_files()
            if tests and (why := self.proves_nothing(tree, files, {**files, **new}, tests, False)):
                return why
        finally:
            tree.remove()
        for name, content in new.items():
            self.own_file(name).write_text(content, encoding="utf-8")
        why = "Each row has its own, so it is looked for in the row now:\n\n"
        why += "\n".join(f"- {x}" for x in said)
        where = self.commit_repair(sorted(new), "names", redact(why))
        reason = "it looked beside the rows for what each row has"
        stage.repairs += [
            {"test": n, "file": f, "verdict": "corrected", "reason": reason} for f, n in tests
        ]
        what = ", ".join(sorted(new))
        self.notices.append(
            f"{what} changed by llm-gate, without a model (commit {where}): {'; '.join(said)}"
        )
        self.say(f"      build: {what}: {'; '.join(said)}; put right without a model")
        return ""

    def check_of(self, part: TestPart) -> Check:
        return Check(part.name, self.one_test(part.file), _ONE_TEST_S)

    def time_said(self) -> str:
        """Where the time of this run went, when it is over."""
        before = {s.name: s.seconds for s in self.stages if s.seconds >= 60}
        rest = self.cfg.max_time_s - sum(before.values())
        spent = [f"{name} {s / 60:.0f} min" for name, s in {**before, "build": rest}.items()]
        return f"its time went to: {', '.join(spent)}; --resume gives the rest the whole time again"

    def what_is_missing(self, t: Task, tasks: list[Task], built: list[Task]) -> Task:
        """``t`` with the features that are not built when it starts. What belongs to no feature
        is built all the same, but it may not look for them, nor build them."""
        there, features = {x.id for x in built}, {f.id for f in self.spec.features}
        gone = [x.id for x in tasks if x.id in features - there]
        if not gone:
            return t
        said = (
            "Of the features of this new project these are not built, and they are no part of "
            f"this task: {', '.join(gone)}. The others are built."
        )
        return replace(t, instruction=t.instruction.replace(_ALL_BUILT, said))

    def red_baseline(self, res: Mapping[str, Any]) -> str:
        """What to say when the ladder ended at checks that were red before any work, and no
        piece of this run can have broken them; ``""`` = it is the piece's own matter. When they
        are red only where a task works, no piece has: they pass on what was committed."""
        if res["stop_reason"] != BASELINE_FAILED:
            return ""
        cut = res["chain_end"]["cut"]
        only_there = cut.get("where") == "task"
        if self.committed and not only_there:
            return ""
        bad = [r for r in res["baseline"] if r["status"] != "pass"]
        shown = [f"## {r['name']}: {r['status']}\n{r['output_tail'].strip()}" for r in bad]
        head = (
            "the project's checks do not pass before any work. This is not a fault of a piece, "
            "so the build stops here. Mend the checks, then use --resume:"
        )
        if only_there:
            head = (
                f"{cut['why']}. This is not a fault of a piece, so the build stops here, and no "
                "higher level is tried. Then use --resume:"
            )
        return "\n".join([head, *shown])

    def build_piece(
        self, t: Task, built: list[Task], stage: Stage, tries: _Tries
    ) -> tuple[dict[str, Any], str]:
        """The ladder of one piece, and why it is red; ``""`` = it is done. A red one is built
        again from the state before it, by the next higher level that a task can start at.
        When its builder calls its own test wrong and that may be judged, the try ends there and
        the test is judged first, :data:`_DISPUTES` times at most and each test once: a corrected one
        gets the same try again. That counts for a test that fails now; of one that passes the
        builder is told so, and the try goes on."""
        job = (
            f"One piece of the build of the new project {self.spec.name}, and no other: "
            f"{t.title}. The other pieces are built on their own."
        )
        # What it depends on is built. The tests of the pieces before it must stay green, those
        # of an earlier run too; they are run once its own is green.
        before = [*self.green, *(c for x in built for c in x.checks)]
        others = [replace(c, after=True) for c in before if c not in t.checks]
        checks = [*t.checks, *others]
        piece = replace(t, depends_on=[], checks=checks)
        levels: list[str] = []

        passing: set[tuple[str, str]] = set()  # called wrong, and green when that was last said
        wide: list[str] = []  # tests of this piece whose query found several elements just now
        broken: list[CheckResult] = []  # all that is red now, when only earlier pieces' tests are
        older = _Widened()  # what only the tests of earlier pieces need for this work
        forbid = False  # only earlier tests are red, and they leave no room for this work
        # The work that goes through all checks once more, or for the first time in this run.
        again = self.kept_work(t, others, stage)

        def contradicts(wt: Worktree, final: str, results: list[CheckResult]) -> str:
            nonlocal older, forbid
            green = []
            ran = {r.command for r in results}
            waits = [c.command for c in others if c.command not in ran]
            for file, name, fails in claims_now(wt.path, final, results):
                if any(x.endswith(f"/{file.lstrip('./')}") for x in waits):
                    continue  # nobody has looked
                key = _named(f"{file}::{name}")
                if fails is False:
                    passing.add(key)
                    green.append(f"{file}::{name}")
                else:
                    passing.discard(key)
            red, names = [r for r in results if not r.ok], {c.command for c in others}
            broken[:] = red if all(r.command in names for r in red) else []
            # First: a test that cannot be mended so is said to the worker in other words.
            older = self.widened(t, wt, results, others)
            wide[:], told = self.too_wide(t, wt, results)
            told = [*self.lost(wt.path, self.failing_units(red)), *told]
            if wide and not (ends and self.own_claims(t, wide)):
                told.insert(
                    0, f"{wide[0]}. That test stays: make what you added differ from the rest"
                )
            if not older.texts:
                older = self.chosen_read(t, wt.diff()[0], results)
            forbid = not older.texts and self.no_room(broken)
            return "\n\n".join([*([told_back(wt.path, green, results)] if green else []), *told])

        def gives_up(final: str) -> str:
            if older.texts:
                return (
                    f"the test of {t.id} reads all options of a select as the chosen one"
                    if older.own
                    else "a query in the test of an earlier piece finds more than one element"
                )
            if forbid:  # another round would only hide the new work from them
                return "tests of earlier pieces leave no room for this work"
            if not ends:
                return ""
            if self.own_claims(t, wide):
                return f"a query in the test of {t.id} finds more than one element"
            wrong = self.own_claims(t, wrong_tests(final)) - passing
            return f"the worker calls the test of {t.id} wrong" if wrong else ""

        def objects(wt: Worktree) -> str:
            diff, changed = wt.diff()
            if not diff.strip():
                return ""
            drawn = drawn_words(diff)
            if drawn and judge and not self.no_judge():
                drawn += (
                    ". A test of an earlier piece may be red then, because it wants the word once "
                    "or nowhere on the page. Leave that so: llm-gate has the test judged"
                )
            return "\n\n".join(x for x in (self.old_tests_spoiled(diff, changed, t), drawn) if x)

        def refuses(diff: str, files: list[dict[str, str]]) -> str:
            return self.old_tests_spoiled(diff, files, t)

        self.judge_first(t, stage)
        while True:
            judge = self.cfg.repair_tests != "off" and self.repaired[t.id] < _DISPUTES
            ends = judge and not self.no_judge()
            wide.clear()
            broken.clear()
            self.otherwise = []
            older, forbid = _Widened(), False
            res = self.ladder(
                job,
                stage,
                tasks=[piece],
                gives_up=gives_up,
                contradicts=contradicts,
                objects=objects,
                refuses=refuses,
                again=again,
            )
            again = None
            if why := self.red_baseline(res):
                self.say("      build: the project's checks do not pass before any work")
                return res, why
            # Who built it: a review of the whole change is no try at a higher level.
            level = highest_level(x for o in res["tasks"] for x in o["by_level"])
            levels.append(level or "none")
            if res["status"] in (*_USABLE, "no_change"):
                if len(levels) > 1:
                    self.say(f"      build: {t.id} is green at level {level}")
                self.notices += [
                    f"{x}, a unit test, says something else since {t.id}: its builder changed it, for "
                    "the test that llm-gate wrote asks for the opposite. Look at it"
                    for x in self.clean(self.otherwise)
                ]
                if drawn := drawn_words(res["diff"]):
                    self.notices.append(f"{t.id}: {drawn}. Its builder was told, and left it")
                return res, ""
            if older.texts and (work := res["tasks"][0]["diff"]):
                self.take_widened(t, older, stage)
                again = work, self.without_claims(res["tasks"][0]["final"], older.tests)
                levels.pop()  # no level failed
                continue
            if res["diff"].strip():  # the look at the whole change failed it, not its task
                self.keep_diff(res, stage)
            files = [self.kept_file(stage, x, res) for x in ("", *(o["id"] for o in res["tasks"]))]
            tries.kept += [str(f) for f in files if f.is_file()]
            lines = self.clean([x for o in res["tasks"] for x in o["wrong_tests"]])
            untrue = {x for x in lines if _named(x) in passing}
            lines = [x for x in lines if x not in untrue]
            # Nor after the build, where the test is red again because the change was not taken.
            self.claims = [x for x in self.claims if x not in untrue]
            self.unheard = [x for x in self.unheard if x not in untrue]
            if ends:  # what llm-gate saw itself is a claim like that of a builder
                seen = self.clean(wide)
                lines += [x for x in seen if x not in lines]
                self.claims += [x for x in seen if x not in self.claims]
            wrong = self.own_claims(t, lines)
            if wrong and judge:
                self.repaired[t.id] += 1
                if self.test_corrected(t, wrong, stage):
                    self.say(
                        f"      build: the test of {t.id} was corrected, {t.id} is built again"
                    )
                    levels.pop()  # the test was red, not the level
                    continue
            elif wrong and self.cfg.repair_tests != "off":
                asked = (
                    f"nobody judged that while it was built: a judge was asked {_DISPUTES} times"
                )
                for key in wrong:
                    self.no_verdict.setdefault(key, f"{asked}, the most in one run")
            work = res["tasks"][0]["diff"] if res["tasks"] else ""
            if broken and work and self.settled_with(t, work, others, broken, stage):
                final = self.without_claims(res["tasks"][0]["final"], self.all_tests(broken))
                again = work, final
                levels.pop()  # no level failed
                continue
            if forbid and work and self.remaining() > 0:
                # They were kept, or nobody came to a verdict. The level has rounds left.
                self.say(f"      build: those tests stay, {t.id} goes on at level {level}")
                again = work, res["tasks"][0]["final"]
                levels.pop()
                continue
            higher = "" if piece.start_level else self.level_above(level, res)
            cut = (res["chain_end"] or {}).get("cut") or {}
            if (
                not higher
                and ends
                and wrong
                and cut.get("kind") == "not_open"
                and self.remaining() > 0
            ):
                # Only the claim ended this try, and it was not upheld. The level has rounds left.
                self.say(f"      build: the test of {t.id} stays, {t.id} goes on at level {level}")
                levels.pop()
                continue
            if not higher:
                break
            self.say(f"      build: {t.id} is red at level {level}, built again at level {higher}")
            piece = replace(piece, start_level=higher)
        still = "still red" if len(levels) > 1 else "red"
        self.say(f"      build: {t.id} is {still} at level {levels[-1]}")
        tries.levels.append(", ".join(levels))
        tried = "; again after the others: ".join(tries.levels)
        return res, "\n".join(
            [
                *self.first_of_all(t),
                f"the piece {t.id} is not done (levels tried: {tried}): "
                + str(res["error"] or res["stop_reason"]),
                f"its test: {'; '.join(f'`{c.command}`' for c in t.checks)}",
                f"its work, not applied: {', '.join(tries.kept)}"
                if tries.kept
                else "it left no change",
            ]
        )

    def first_of_all(self, t: Task) -> list[str]:
        """What the error of a red piece begins with: its test was called wrong, and there is no
        verdict on that. No level could have made it green then."""
        names = self.own_claims(t, self.claims)
        lost = [x for x in self.claims if _named(x) in names or _named(x) in self.no_verdict]
        lost += [x for x in self.unheard if _named(x) in self.was_corrected and x not in lost]
        lost = [x for x in lost if self.of_own_test(t, x)]
        if self.cfg.repair_tests == "off":
            return [
                f"its builder calls this test wrong ({x}). new.repair_tests is `off`; with "
                "--repair-tests local (or supervised) a judge looks at the test"
                for x in {_named(x): x for x in lost}.values()
            ]
        said: dict[str, str] = {}  # one line for each reason, with the last claim
        for x in lost:
            said[self.unjudged(x)] = x
        return [
            f"the acceptance test of {t.id} is called wrong, and {why} ({one_line(x, 400)})"
            for why, x in said.items()
        ]

    def judge_first(self, t: Task, stage: Stage) -> None:
        """A test that takes the page apart (:func:`.page_taken`) or acts on a copy of it
        (:func:`.acts_on_copy`) passes with no program. One can be there from before that was
        looked for: it is judged before a builder tries, once."""
        lines = []
        for c in t.checks:
            file = c.command.partition(" ONLY=")[2]
            if not file.endswith(_JS_KINDS) or not plainfile.is_file(self.root, file):
                continue
            text = plainfile.text(self.root, file)
            if why := page_taken(text) or acts_on_copy(text):
                lines += [f"{file}::{name} — {why}" for name in read_tests(file, text).tests]
        if t.id in self.looked_first or not (wrong := self.own_claims(t, lines)):
            return
        if self.cfg.repair_tests == "off" or self.no_judge():
            file, _, why = lines[0].partition(" — ")
            note = f"no program may be able to pass {file.partition('::')[0]}: {why}"
            self.notices += [note] if note not in self.notices else []
            return
        self.looked_first.add(t.id)
        self.claims += [x for x in lines if x not in self.claims]
        if self.test_corrected(t, wrong, stage):
            # The builder has not seen that test yet, and may call it wrong, once.
            files = {PurePosixPath(x.partition("::")[0]).name for x in lines}
            self.judged = {x for x in self.judged if PurePosixPath(x[0]).name not in files}
            self.claims = [x for x in self.claims if _named(x)[0] not in files]
            self.say(f"      build: the test of {t.id} was corrected before {t.id} is built")

    def too_wide(
        self, t: Task, wt: Worktree, results: list[CheckResult]
    ) -> tuple[list[str], list[str]]:
        """The queries that wanted one element and found several after a round. In the test of
        this piece: as :func:`.wrong_tests` has its lines, for the judge. In the test of another
        piece, or in a unit test that was there before: what the worker is told."""
        own: list[str] = []
        told: list[str] = []
        found = [(r, c) for r in results if not r.ok for c in clashes(r.output)]
        if not found:
            return own, told
        now, before = files_now(wt.path), files_at(wt.path, wt.base_tree)
        mine = {c.command.partition(" ONLY=")[2] for c in t.checks} - {""}

        def places(c: Clash) -> list[tuple[str, int]]:
            every = [*c.frames, *((f, 0) for f, _ in c.tests)]
            return [(at, n) for f, n in every if (at := _existing(f, now, ()))]

        for r, c in found:
            at = places(c)
            what = f"{c.says}" + (f" ({c.elements})" if c.elements else "")
            if hit := next((x for x in at if x[0] in mine), None):
                file, line = hit
                why = f"its query{f' in line {line}' if line else ''} is too wide for this page: {what}"
                names = [n for f, n in c.tests if _existing(f, now, ()) == file]
                if "characters cut] …" in r.output:  # the others may have the same reason
                    texts = {file: plainfile.text(wt.path, file)}
                    names += [n for _, n in failing_tests(r.output, texts) if n not in names]
                own += [x for n in names if (x := f"{file}::{n} — {why}") not in own]
                continue
            other = next((x for x in at if x[0].startswith("acceptance/")), None)
            hit = other or next((x for x in at if x[0] in before), None)
            if hit is None:
                continue  # in a test of its own, which it can read and change
            file, line = hit
            place = f"{file}:{line}" if line else file
            if other:
                said = (
                    f"You broke {r.name}: its test {place} looks for one element and finds several "
                    f"now. {what}. "
                )
                mends = self.may_widen(file) and at_least_one(plainfile.text(wt.path, file), line)
                said += (
                    "Leave it so when what you added is right: that query only asks whether it is "
                    "on the page, and llm-gate mends it as soon as all your own checks are green"
                    if mends
                    else "Leave it so when what you added is right, and hide nothing from that test: "
                    "llm-gate has it judged as soon as all your own checks are green"
                    if self.forbids(plainfile.text(wt.path, file)) and self.may_settle([r])
                    else "That test is given: name what you added so that it finds one"
                )
            else:
                source = plainfile.text(wt.path, file).splitlines()[line - 1 : line] if line else []
                query = f" `{one_line(source[0], 200)}`" if source else ""
                said = (
                    f"The query in {place}{query} is too wide: it was green before your work and "
                    f"finds several elements now. {what}. You may narrow this query to its form or "
                    "row (`within(form).getBy…`), and change nothing else in that test"
                )
            if not any(x.startswith(said.partition(". ")[0]) for x in told):
                told.append(said)
        if len(told) > _TOLD:
            told[_TOLD:] = [f"The same holds for {len(told) - _TOLD} more queries"]
        return own, told

    def old_tests_spoiled(self, diff: str, files: list[dict[str, str]], t: Task) -> str:
        """Why a piece's change of unit tests that earlier pieces brought is not kept
        (:mod:`.oldtests`). A file that is as the setup left it is nobody's test yet. A test that
        llm-gate wrote is there to find what was built wrong, and a unit test may say just that:
        its piece may turn such a test round, and a notice names it."""
        judge = stage_commit(self.root, "judge", self.base)
        before = {}
        for f in files:
            name = _plain(f["path"])
            if f["change"] == "added" or name.startswith("acceptance/"):
                continue
            text = plainfile.text(self.root, name)
            left = file_at(self.root, judge, name) if judge else None
            if holds_tests(name, text) and left != plainfile.read_bytes(self.root, name):
                before[name] = text
        if not before:
            return ""
        units = [
            Check(f"unit tests of {s.id}", f"{self.place_for(s.id).make} unit", _UNIT_S)
            for s in self.spec.services
            if s.path == "." or any(within(n, s.path) for n in before)
        ]
        if not units:
            return ""

        def runs(work: str, names: Mapping[str, str]) -> CheckResult:
            return self.tried(units, work, names)

        trees: list[Worktree] = []
        try:
            tree = Worktree.create(self.root, f"units-{secrets.token_hex(6)}", self.links)
            trees.append(tree)
            if err := apply_diff(tree.path, diff):
                return f"it cannot be applied: {err}"
            after = {
                n: plainfile.text(tree.path, n) for n in before if plainfile.is_file(tree.path, n)
            }
            mends = t.id in {x.id for x in self.fixed_tests()}
            self.otherwise = []
            told = self.otherwise if mends else None
            why = unproved(before, after, partial(runs, diff), partial(runs, ""), told)
            return "\n".join(
                [*(self.lost(tree.path, before) if why else ()), *([why] if why else ())]
            )
        except (WorkspaceError, OSError, subprocess.SubprocessError) as exc:
            return f"nobody could look at the changed tests ({', '.join(before)}): {exc}"
        finally:
            for tree in trees:
                tree.remove()

    def failing_units(self, red: list[CheckResult]) -> dict[str, str]:
        """The unit tests of the project, as they are before this work, that fail in these runs."""
        if not red:
            return {}
        texts = {
            n: plainfile.text(self.root, n)
            for n in files_now(self.root)
            if n.endswith(_JS_KINDS) and not n.startswith("acceptance/") and is_test_file(n)
        }
        found = {f for r in red for f, _ in failing_tests(r.output, texts)}
        return {n: x for n, x in texts.items() if n in found}

    def lost(self, now: Path, tests: Mapping[str, str]) -> list[str]:
        """What to say of names that these tests take from a module, and that the work in ``now``
        does not export there any more: no query was too wide, and nothing in the test changes."""
        was, there = partial(plainfile.text, self.root), partial(plainfile.text, now)
        return [
            f"{file} does not export {name} any more, and {test} uses it: there it is undefined now, "
            "so its query finds other things. That test is right. Export the name there again "
            f"(`export {{ {name} }} from …` when it has moved), and leave the test as it was"
            for test, text in tests.items()
            if test.endswith(_JS_KINDS)
            for file, name in lost_names(test, text, was, there)
        ]

    def tried(self, checks: list[Check], work: str, files: Mapping[str, str]) -> CheckResult:
        """``checks`` on the project with the change ``work`` and these files, in a worktree of
        their own: the worst result, with the output of all."""
        tree = Worktree.create(self.root, f"units-{secrets.token_hex(6)}", self.links)
        try:
            if work and (err := apply_diff(tree.path, work)):
                raise WorkspaceError(f"it cannot be applied: {err}")
            for name, text in files.items():
                (tree.path / name).write_text(text, encoding="utf-8")
            policy = self.rules().for_run(tree.path, links=tree.targets, returns_diff=True)
            for c in checks:
                policy.grant("bash", c.command)
            res = run_checks(
                checks, tree.path, policy, output_chars=_GATE_OUTPUT, deadline=self.deadline
            )
            bad = [r for r in res if not r.ok]
            worst = next((r for r in bad if r.status != "fail"), (bad or res)[0])
            return replace(worst, output="\n".join(r.output for r in res))
        finally:
            tree.remove()

    # -- a test of an earlier piece that finds too much ----------------------------------------
    def may_widen(self, file: str) -> bool:
        return self.cfg.repair_tests == "local" and file not in self.not_widened

    def widened(
        self, t: Task, wt: Worktree, results: list[CheckResult], others: list[Check]
    ) -> _Widened:
        """What to do when the work in ``wt`` is good, and all that is red are tests of earlier
        pieces with a query for one element that finds several now. A query that only asks whether
        something is on the page may find several (:func:`.at_least_one`). No model has a say, and
        nothing else in the test changes. It is held to three runs: the changed test is green with
        the work and on the code before it, and red where nothing is built."""
        out = _Widened()
        red = {r.command: r for r in results if not r.ok}
        checks = {c.command: c for c in others if c.command in red}
        files = {x: x.partition(" ONLY=")[2] for x in red}
        if not red or red.keys() - checks.keys() or self.remaining() <= 0:
            return out
        if not all(f.endswith(_JS_KINDS) and self.may_widen(f) for f in files.values()):
            return out
        work, why = wt.diff()[0], ""
        try:
            for command, file in files.items():
                was = text = plainfile.text(self.root, file)
                names, ran = set[str](), red[command]
                while not ran.ok:
                    at = [(c, c.frames[0]) for c in clashes(ran.output) if c.frames]
                    now = text
                    for c, (f, line) in at:
                        if _existing(f, [file], ()) and (mended := at_least_one(now, line)):
                            query = one_line(now.splitlines()[line - 1], 160)
                            out.rows.append(f"{file}:{line} `{query}`: {c.says}")
                            now = mended
                            names |= {n for x, n in c.tests if _existing(x, [file], ())}
                    if ran.status != "fail" or now == text:
                        why = "it is red for another reason too, or uses the element it finds"
                        break
                    text = now
                    ran = self.tried([checks[command]], work, {file: text})
                why = why or "; ".join(weakened(file, was, text, names).problems)
                if why:
                    break
                out.texts[file] = text
                out.tests += [(file, n) for n in sorted(names)]
            if not why and not self.tried(list(checks.values()), "", out.texts).ok:
                why = "the changed test is not green on the code before this work"
            why = why or self.red_unbuilt(out)
        except (WorkspaceError, OSError, ValueError, subprocess.SubprocessError) as exc:
            why = str(exc)
        if not why:
            return out
        self.not_widened |= set(files.values())
        self.say(f"      build: {', '.join(files.values())} stays as it is: {in_short(why)}")
        return _Widened()

    def chosen_read(self, t: Task, work: str, results: list[CheckResult]) -> _Widened:
        """What to do when the test of this piece takes the text of a whole select for the chosen
        option (:mod:`.selecttext`): no page can pass that. No model has a say here either. The
        changed test is green with the work, and red on the code before it and where nothing is
        built."""
        out = _Widened(own=True)
        by_command = {r.command: r for r in results if not r.ok}
        for c in t.checks:
            file, red = c.command.partition(" ONLY=")[2], by_command.get(c.command)
            if not red or not file.endswith(_JS_KINDS) or not self.may_widen(file):
                continue
            was = plainfile.text(self.root, file)
            if not (now := chosen_option_read(was)) or self.remaining() <= 0:
                continue
            bad = [n for f, n in failing_tests(red.output, {file: was}) if f == file]
            try:
                if not bad or weakened(file, was, now, bad).problems:
                    continue
                if not self.tried([c], work, {file: now}).ok:
                    continue  # for another reason too, or the work is no good yet
                found = _Widened(
                    {file: now}, [(file, n) for n in bad], [all_options_read(was)], True
                )
                why = self.red_unbuilt(found)
                if not why and self.tried([c], "", {file: now}).ok:
                    why = "the changed test is green without this work"
            except (WorkspaceError, OSError, ValueError, subprocess.SubprocessError) as exc:
                why = str(exc)
            if not why:
                return found
            self.not_widened.add(file)
            self.say(f"      build: {file} stays as it is: {in_short(why)}")
        return out

    def kept_work(self, t: Task, others: list[Check], stage: Stage) -> tuple[str, str] | None:
        """The last work that was thrown away for this piece, when its own test, the project's
        checks and the tests of the pieces before it pass with it now: what kept it out was no
        fault of it, and may be mended since. It goes through all checks and rules again, and no
        model writes it a second time."""
        name = self.kept_file(stage, t.id, {"ladder": "*"}).name
        found = sorted(state_file(self.root).parent.glob(name), key=lambda p: p.stat().st_mtime)
        for p in reversed(found[-_KEPT_TRIES:]):
            if self.remaining() <= 0:
                return None
            head, mark, rest = p.read_text(encoding="utf-8", errors="replace").partition(
                "diff --git "
            )
            if not mark or _TUNED in head:
                continue
            work = mark + rest
            try:
                ran = self.tried(t.checks, work, {})
                mend = _Widened() if ran.ok else self.chosen_read(t, work, [ran])
                if (
                    not (ran.ok or mend.texts)
                    or not self.tried([self.place.check, *others], work, {}).ok
                ):
                    continue
            except (WorkspaceError, OSError, subprocess.SubprocessError):
                continue  # the project has gone on, and it does not fit any more
            if mend.texts:
                self.take_widened(t, mend, stage)
            self.say(
                f"      build: the work of {t.id} that was thrown away before is checked again"
            )
            return work, ""
        return None

    # -- a test of an earlier piece that forbids the new work ----------------------------------
    def all_tests(self, red: Iterable[CheckResult]) -> set[tuple[str, str]]:
        """The acceptance tests that fail in these runs."""
        files = self.acceptance_files()
        return {x for r in red for x in failing_tests(r.output, files)}

    def may_settle(self, red: list[CheckResult]) -> bool:
        """Can a judge still look at the tests that are red in these runs?"""
        files = {r.command.partition(" ONLY=")[2] for r in red}
        if self.cfg.repair_tests == "off" or self.no_judge() or files & self.clashed:
            return False
        # Else one of them is no model's to correct.
        return not files - {f for f, _ in self.all_tests(red)}

    def no_room(self, red: list[CheckResult]) -> bool:
        """Do these tests of earlier pieces, all that is red, forbid what is new? One is in a file
        that wants a common word nowhere on the page, and any other finds a second element where it
        wants one. A worker can only hide its work from the first kind, so the judge comes before
        another round (:meth:`settled_with`). Where only a second element is found, another name
        may do, and the worker tries that."""
        if not red or not self.may_settle(red):
            return False
        files, found = self.acceptance_files(), self.all_tests(red)
        many = {
            (_existing(f, [*files], ()), n)
            for r in red
            for c in clashes(r.output)
            for f, n in c.tests
        }
        nowhere = {f for f in {f for f, _ in found} if self.forbids(files[f])}
        return bool(nowhere) and all((f, n) in many or f in nowhere for f, n in found)

    @staticmethod
    def forbids(text: str) -> bool:
        """Does a test in this file want a common word nowhere on the page?"""
        return any(w.why.endswith("nowhere") for w in wide_queries(text))

    def settled_with(
        self, t: Task, work: str, others: list[Check], red: list[CheckResult], stage: Stage
    ) -> bool:
        """All that is red are tests of earlier pieces, and each was green before this work: it
        breaks them, or they ask for more than the specification (a word that is nowhere on the
        page). A judge holds them against it, once for each file, and hears of the work. Was one
        corrected? A correction is green with the work and on the code before it, and red where
        nothing is built."""
        if not self.may_settle(red):
            return False
        files = {r.command.partition(" ONLY=")[2] for r in red}
        failing = self.all_tests(red)
        said = {(PurePosixPath(f).name, n) for f, n in failing if f in files}
        self.clashed |= files
        self.red = "\n".join(r.output for r in red)
        commands = {r.command for r in red}
        self.clash = _Clash(t, work, [c for c in others if c.command in commands])
        self.say(f"      build: the work of {t.id} is red only in tests of earlier pieces")
        before = stage.status, stage.detail
        try:
            why = self.dispute(stage, said, built=True)
        finally:
            self.clash = None
            stage.status, stage.detail = before
        if not why:
            self.say(f"      build: they were corrected; the work of {t.id} is checked again")
        return not why

    def clash_text(self) -> str:
        if not (c := self.clash):
            return ""
        return f"""\
The project is built in pieces, and the piece {c.piece.id} is new: {self.about_piece(c.piece.id)}
Its work passes its own test and the project's checks, but these acceptance tests of earlier pieces \
fail with it. They were green before. The work is NOT in the files that you see, so the tests pass \
there; the output below is that of the project with the work. Decide for each: does the work break \
what the earlier feature asks for? Then keep the test. Or does the test ask for more than the \
specification, so that no page could have both features (a word or a kind of control that is \
nowhere on the whole page, although the new feature has to show it)? Then correct the test: look \
only in the row, form or part that it is about. Reach that from an element that the test finds already, with the \
same query: `within((await screen.findByText("Milk")).closest("li") as HTMLElement)`; a new query of the whole page \
is thrown away. The corrected test is run with the work and without \
it, and has to be green both times.

The work, as a diff:
{redact(c.work)[:_WORK_CHARS]}

The tests that fail with it:"""

    def about_piece(self, pid: str) -> str:
        f = next((f for f in self.spec.features if f.id == pid), None)
        return self.asked_of(f) if f else "it belongs to no feature"

    def clashes_still(self, texts: Mapping[str, str]) -> str:
        if not (c := self.clash):
            return ""
        for work, where in ((c.work, "with the new work"), ("", "on the code before that work")):
            ran = self.tried(c.checks, work, texts)
            if not ran.ok:
                return f"the corrected tests are not green {where}: {ran.output[-1000:]}"
        return ""

    def red_unbuilt(self, found: _Widened) -> str:
        tree = Worktree.create(self.root, f"repair-{secrets.token_hex(6)}", self.links)
        try:
            files = self.acceptance_files()
            new = {**files, **found.texts}
            return self.proves_nothing(tree, files, new, found.tests, False)
        finally:
            tree.remove()

    def take_widened(self, t: Task, found: _Widened, stage: Stage) -> None:
        for name, text in found.texts.items():
            self.own_file(name).write_text(text, encoding="utf-8")
        why = (
            f"The work of {t.id} is good, and these queries for one element find several now.\n"
            "They ask only whether it is on the page, so at least one is enough:\n\n"
        )
        verdict, reason = "widened", f"at least one element is enough since {t.id}"
        said = f"{reason}, where it wanted exactly one"
        if found.own:
            why = f"No page could pass the test of {t.id}:\n\n"
            verdict, reason = "corrected", "it read all options of a select as the chosen one"
            said = f"{reason}, and reads the chosen one now"
        why += "\n".join(f"- {x}" for x in found.rows)
        mode = "chosen" if found.own else verdict
        where = self.commit_repair(sorted(found.texts), mode, redact(why))
        stage.repairs += [
            {"test": n, "file": f, "verdict": verdict, "reason": reason} for f, n in found.tests
        ]
        self.notices += [
            f"the acceptance test {f}::{n} was changed by llm-gate, without a model (commit {where}): "
            + said
            for f, n in found.tests
        ]
        gone = {_named(f"{f}::{n}") for f, n in found.tests}
        self.claims = [x for x in self.claims if _named(x) not in gone]
        self.unheard = [x for x in self.unheard if _named(x) not in gone]
        what = f"may find several elements now, as {t.id} shows one more"
        what = "reads the chosen option of a select now" if found.own else what
        self.say(
            f"      build: {', '.join(found.texts)} {what}; the work of {t.id} is checked again"
        )

    @staticmethod
    def without_claims(final: str, tests: Iterable[tuple[str, str]]) -> str:
        """``final`` without what it says against these tests."""
        gone = {_named(f"{f}::{n}") for f, n in tests}
        rows = final.splitlines()
        return "\n".join(x for x in rows if not any(_named(c) in gone for c in wrong_tests(x)))

    def of_own_test(self, t: Task, line: str) -> bool:
        file = named_test(line)[0].lstrip("./")
        own = [c.command.partition(" ONLY=")[2] for c in t.checks if " ONLY=" in c.command]
        return any(f"/{x}".endswith(f"/{file}") for x in own)

    def own_claims(self, t: Task, lines: Iterable[str]) -> set[tuple[str, str]]:
        """The tests in the file of this piece that ``WRONG TEST`` lines name and nobody judged
        yet, as :meth:`called_wrong` has them. Not those of another piece."""
        out = {_named(x) for x in lines if self.of_own_test(t, x)}
        return out - {(PurePosixPath(f).name, name) for f, name in self.judged}

    def test_corrected(self, t: Task, wrong: set[tuple[str, str]], stage: Stage) -> bool:
        """The existing dispute, about the test of this piece alone."""
        (r,) = self.checks(t.checks[:1])
        self.red = r.output
        before = stage.status, stage.detail
        why = self.dispute(stage, wrong, built=False)
        stage.status, stage.detail = before  # `accept` says who corrected a test
        return not why

    def level_above(self, level: str, res: Mapping[str, Any]) -> str:
        """Where a task that ended red at ``level`` can start again. A task can start on the
        deep local model at most; from there its cascade climbs to Claude as it always does,
        where it may. A gate that is away is no failure of a level."""
        c, cut = self.cascade_cfg, (res["chain_end"] or {}).get("cut") or {}
        deep = c.deep_model and c.deep_model != c.fast_model
        ok = level == "1" and deep and cut.get("kind") != "gate" and self.remaining() > 0
        return "1b" if ok else ""

    def commit_piece(self, t: Task, res: dict[str, Any]) -> None:
        """Also one that changed nothing: the commit says that it was looked at."""
        self.take(res)
        review = _MISSING if res["status"] == "unreviewed" else _NOT_WANTED
        review = _REVIEWED if res["review"]["done"] else review
        message = (
            f"llm-gate new: {_PART}: {t.id}\n\n{_PART_TRAILER}: build\n"
            f"{_PIECE_TRAILER}: {t.id}\n{_REVIEW_TRAILER}: {review}"
        )
        git(self.root, "add", "-A")
        args = ("commit", "--no-gpg-sign", "--allow-empty", "-q", "-m", message)
        git(self.root, *args, env=_GIT_ID)

    def stage_build(self, stage: Stage) -> None:
        """A feature without a test fails the stage, but only after the others are built."""
        self.write_late(stage)
        gone = "\n".join(self.parts_missing()) if self.untested() else ""
        if gone:
            if later := self.waiting():
                gone += f"\nnot built before that: {', '.join(later)}"
            gone += "\n--resume writes the missing tests first, then it builds the rest"
        try:
            super().stage_build(stage)
        except StageError as exc:
            if not gone:
                raise
            raise StageError(f"{exc}\n{gone}") from exc
        if gone:
            raise StageError(gone)
        if names := self.not_reviewed():
            stage.status = "unreviewed"
            stage.detail = stage.detail or f"built without a review: {', '.join(names)}"

    def not_reviewed(self) -> list[str]:
        """The pieces whose review was wanted and is missing, and the features that no commit
        of a piece names: nobody knows who built those."""
        keys = (_PIECE_TRAILER, _REVIEW_TRAILER)
        fmt = "%x09".join(f"%(trailers:key={k},valueonly,separator=)" for k in keys)
        r = git(self.root, "log", f"--format={fmt}", f"--grep=^{_PART_TRAILER}: build$")
        rows = [x.partition("\t") for x in r.stdout.splitlines()]
        known = {piece for piece, _, _ in rows}
        out = [f.id for f in self.spec.features if self.by_feature() and f.id not in known]
        # A commit of an older version has neither trailer, and was never reviewed.
        out += [p or _PART for p, _, how in rows if how not in (_REVIEWED, _NOT_WANTED)]
        return list(dict.fromkeys(out))

    # -- after the build -----------------------------------------------------------------
    def not_accepted(self) -> str:
        self.outdated = ""
        if problem := super().not_accepted():
            return problem
        self.outdated = self.targets_missing()
        return self.outdated

    def accept_text(self) -> str:
        text = super().accept_text()
        if self.old:
            return text
        found = f"\n\nWhat is wrong:\n{self.outdated}" if self.outdated else ""
        return f"{text}\n\n{self.ways()}{found}"

    def facts(self) -> str:
        found = super().facts()
        if not plainfile.is_file(self.root, PROJECT_MK):
            return found
        text = plainfile.text(self.root, PROJECT_MK)
        targets = [t for t in dict.fromkeys(_MAKE_TARGET.findall(text)) if t != ".PHONY"]
        return f"{found}\n- more targets of `make`, in {PROJECT_MK}: {', '.join(targets)}"


def _named(line: str) -> tuple[str, str]:
    """The test of a ``WRONG TEST`` line, as :meth:`NewGenerator.own_claims` has it."""
    file, name = named_test(line)
    return PurePosixPath(file).name, name


def installed_here(p: Place) -> str:
    """What an agent is told that writes the judge of one service."""
    commands = [c.command for c in p.all()]
    return _INSTALLED.replace(
        "these commands run: ", f"these commands run: `{'`, `'.join(commands)}`, "
    )


__all__ = [
    "NewGenerator",
    "derived_contract",
    "role_of",
    "root_makefile",
    "service_for",
    "settings_of",
    "wanted_targets",
]

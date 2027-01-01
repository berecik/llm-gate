# SPDX-License-Identifier: AGPL-3.0-or-later
"""The ladder: one job split over several levels of agents.

``llm-gate code --ladder -p JOB``, above the cascade (:mod:`.cascade`). See
docs/LADDER.md.

* **Split.** The planner (level 3, or a local model when the cloud is cut)
  splits the job into tasks with dependencies.
* **Run.** Each task is one :class:`~.cascade.Cascade` in its own worktree,
  which starts from the integration worktree: the project plus the changes of
  the finished tasks. Tasks run in waves of up to ``ladder.parallel``; the
  changes of a wave are applied after all of it has ended, in task order.
* **Integrate.** The full checks run on the integration worktree, then level 3
  reviews the whole change when a review trigger fires. What it asks for
  becomes one more task, at most ``ladder.max_replans`` times. Where Claude may not be asked,
  a local model reviews (:mod:`.localreview`), at most ``ladder.max_local_review_rounds`` tasks
  come of it, and the result stays ``unreviewed``.

A caller may bring its own tasks (:func:`read_tasks`; then nobody splits), ask
for the result as a branch (:func:`check_branch`) and set a deadline. A project
may declare files that no task changes (:class:`Rules`).

Time and supervisor calls are bounded for the whole ladder (:class:`Meter`);
the privacy class is decided once, on the real project, and handed to every
task (:class:`~.cascade.Parent`).
"""

from __future__ import annotations

import http.client
import math
import os
import posixpath
import random
import re
import socket
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from itertools import takewhile
from pathlib import Path
from typing import Any

import yaml

from llm_gate.agent import blocked as blocking
from llm_gate.agent import branches, contained, plainfile
from llm_gate.agent import trace as traces
from llm_gate.agent.allowance import NOT_A_CALL, purpose_refusal, routes
from llm_gate.agent.branches import check_branch
from llm_gate.agent.cascade import (
    CASCADE_EXIT,
    PRIVATE_WEIGHTS_CUT,
    Cascade,
    CascadeConfig,
    LocalWorker,
    Parent,
    WorkerRun,
    apply_diff,
    changes_prompt,
    classify_project,
    cloud_allowed,
    consult,
    fix_prompt,
    gpu_round,
    levels_tried,
    private_among,
    review_triggers,
    served_models,
)
from llm_gate.agent.checks import (
    BASELINE_FAILED,
    Check,
    CheckResult,
    ChecksError,
    all_pass,
    baseline_cut,
    baseline_report,
    discover,
    failure_report,
    not_run,
    read_check,
    run_checks,
    task_baseline_cut,
    the_projects,
)
from llm_gate.agent.client import ChatClient, GateAway, GateError
from llm_gate.agent.focus import Focus, closed, read_focus, show_focus
from llm_gate.agent.gitrun import run_git
from llm_gate.agent.headless import (
    RESULT_SCHEMA_VERSION,
    SetupError,
    client_options,
    load_settings,
)
from llm_gate.agent.linkmarks import changed, marks
from llm_gate.agent.localreview import read_review, review_text
from llm_gate.agent.permissions import path_matches, refused_by_rule
from llm_gate.agent.procgroup import all_stopped, run_group
from llm_gate.agent.proof import Proof, is_test_file, prove
from llm_gate.agent.reviewrules import review_rules, tracked_text
from llm_gate.agent.roundgen import Generators, TaskGenerators
from llm_gate.agent.session import new_id
from llm_gate.agent.settings import NoGateError, Settings
from llm_gate.agent.setup_run import (
    Links,
    SetupResult,
    links_wanted,
    unlinked_hint,
    worktree_links,
)
from llm_gate.agent.supervisor import (
    PROMPT_CHARS,
    Request,
    Supervisor,
    Verdict,
    build_prompt,
    find_verdict_json,
    prompt_is_cut,
    run_child,
    verdict_from,
)
from llm_gate.agent.trace import LEVELS, Trace, read, subscription_calls_today
from llm_gate.agent.webtext import one_line
from llm_gate.agent.webtools import known_values, without_values
from llm_gate.agent.workspace import (
    Diff,
    WorkspaceError,
    Worktree,
    find_root,
    git,
    is_repo,
    snapshot,
    tree_diff,
)
from llm_gate.knowledge.secrets import redact
from llm_gate.limits import amount, count
from llm_gate.slots import Held, SlotBusy

#: Version of the ladder's JSON result (docs/LADDER.md §6 lists its stable fields).
LADDER_SCHEMA = 1
#: The project's own rules about files (:class:`Rules`).
PROTECTED_FILE = ".llm-gate/protected.yaml"
#: Task statuses after which the tasks that depend on it may start.
DONE = ("ok", "no_change")
#: Of a task: its change is there, not taken, and for the owner alone to accept
#: (:attr:`Rules.owner_review`). Of a ladder: that is all that keeps it from its end.
OWNER = "owner_review"
#: Characters of the split prompt for a local planner (a smaller window).
_LOCAL_SPLIT_CHARS = 24000
_JOB_CONTEXT_CHARS = 2000
_PLANNER_NOTE_CHARS = 4000
#: Why a change was not taken that is green alone (:meth:`_Run.take`).
_RED_TOGETHER = "the checks fail with both changes"
#: What the worker of a task with ``reproduce`` is told at the start.
_REPRODUCE = (
    "This task mends a fault, so show the fault first: write a test, in a new test file, that "
    "fails on the code as it is now, and only then mend the code. The test is run on the old code "
    "too: there it must get as far as its assertion and fail, so it may use only what is there "
    "now. If you find that nothing is wrong, change nothing and say so."
)
#: Why a change is not taken, by the status of its proof, and what a test has to do instead.
_UNPROVED = {
    "not_red": "your new test ({files}) passes on the code as it was, so it does not show the "
    "fault. Write a test that fails before your change and passes after it",
    "no_new_tests": "it adds no new file with a test, so nothing shows the fault. Write a test, in "
    "a new test file, that fails before your change and passes after it",
    "cannot_run": "your new test ({files}) cannot run on the code as it was: it stops at an "
    "import, a fixture or a build that needs your change, so it does not show the fault. Write a "
    "test that uses only what was there before, fails at its assertion there and passes after "
    "your change",
    "red_elsewhere": "with your new test files on the code as it was, something else fails (an "
    "old test, a linter or a type checker) and not your new test ({files}), so it does not show "
    "the fault. Write a test that itself fails before your change and passes after it",
}
_OR_NOTHING = "; or, if you are sure that nothing is wrong, change nothing and say so."
#: Why a change is not taken that does not keep ``append_only``.
_ONLY_ADD = "it deletes files, or removes or alters lines, where it may only add"
#: The ``no_change_class`` of a task made of a review's objections that was refused only for that.
_OLD_LINES = "old_lines_kept"
#: Files that decide what the checks check.
_JUDGE = re.compile(
    r"(^|/)(Makefile|pyproject\.toml|package\.json|Cargo\.toml|go\.mod|setup\.cfg|tox\.ini|"
    r"\.?pytest\.ini|conftest\.py|\.?mypy\.ini|\.?ruff\.toml)$"
)
_TEST_FILE = re.compile(r"(^|/)(tests?/|test_[^/]*$|[^/]*[_.]test\.[^/]*$)")


@dataclass
class LadderConfig:
    max_tasks: int = 8
    parallel: int = 1
    max_replans: int = 1
    max_local_review_rounds: int = 2
    max_repairs: int = 1
    max_supervisor_calls: int = 8
    max_time_s: float = 14400.0
    deadline_grace_s: float = 120.0
    outline_files: int = 300
    focus_chars: int = 12000
    large_starts_deep: bool = True
    climb_no_change: bool = True
    reproduce: bool = False
    max_task_files: int | None = None  # None = no limit
    max_task_lines: int | None = None

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None) -> LadderConfig:
        c = dict(cfg or {})
        d = cls()
        return cls(
            max_tasks=max(1, count(c.get("max_tasks", d.max_tasks), "ladder.max_tasks")),
            parallel=max(1, count(c.get("parallel", d.parallel), "ladder.parallel")),
            max_replans=count(c.get("max_replans", d.max_replans), "ladder.max_replans"),
            max_local_review_rounds=count(
                c.get("max_local_review_rounds", d.max_local_review_rounds),
                "ladder.max_local_review_rounds",
            ),
            max_repairs=count(c.get("max_repairs", d.max_repairs), "ladder.max_repairs"),
            max_supervisor_calls=count(
                c.get("max_supervisor_calls", d.max_supervisor_calls), "ladder.max_supervisor_calls"
            ),
            max_time_s=amount(c.get("max_time_s", d.max_time_s), "ladder.max_time_s"),
            deadline_grace_s=amount(
                c.get("deadline_grace_s", d.deadline_grace_s), "ladder.deadline_grace_s"
            ),
            outline_files=int(c.get("outline_files", d.outline_files)),
            focus_chars=count(c.get("focus_chars", d.focus_chars), "ladder.focus_chars"),
            large_starts_deep=bool(c.get("large_starts_deep", d.large_starts_deep)),
            climb_no_change=bool(c.get("climb_no_change", d.climb_no_change)),
            reproduce=bool(c.get("reproduce", d.reproduce)),
            max_task_files=size_limit(c.get("max_task_files"), "ladder.max_task_files"),
            max_task_lines=size_limit(c.get("max_task_lines"), "ladder.max_task_lines"),
        )


def size_limit(value: Any, name: str) -> int | None:
    """A limit for the change of one task; ``None`` = none."""
    if value is None:
        return None
    if not (n := count(value, name)):
        raise ValueError(f"{name}: {value!r} would allow no change; leave it out for no limit")
    return n


# -- tasks -----------------------------------------------------------------------------------


@dataclass
class Task:
    id: str
    title: str
    instruction: str
    files: list[str] = field(default_factory=list)  # expected, not enforced
    depends_on: list[str] = field(default_factory=list)
    size: str = "medium"  # small | medium | large
    risk: str = "low"  # low | medium | high
    start_level: str = ""  # "" = by the size
    planner_note: str = ""  # the planner's own words, when the instruction is the job's
    #: Only for tasks that llm-gate makes itself: what this one must turn green, beside the
    #: project's checks. From then on it holds for the tasks after it and for the whole change.
    checks: list[Check] = field(default_factory=list)
    #: Take its change only with a new test that fails without it; None = ``ladder.reproduce``.
    reproduce: bool | None = None
    #: Only by the caller's word: ``append_only`` does not hold for test files.
    may_change_tests: bool = False
    #: Only by the caller's word: the places in the code that the task is about.
    focus: list[Focus] = field(default_factory=list)
    #: Only by the caller's word: a command that is red before the task and green after it, or
    #: there is nothing to do. Like ``checks`` it holds from then on.
    check: Check | None = None
    #: Only for tasks that the ladder makes of a review's objections: whose they are, ``cloud`` or
    #: ``local``. Where ``append_only`` holds, such a task may alter what this ladder added.
    from_review: str = ""


def _texts(v: Any) -> list[str]:
    return [str(x).strip() for x in v if str(x).strip()] if isinstance(v, list) else []


def parse_tasks(
    raw: list[dict[str, Any]], max_tasks: int, *, by_caller: bool = False
) -> list[Task]:
    """A planner's task list, checked and in dependency order (else in the
    planner's order); :class:`ValueError` says what is wrong with it. ``by_caller``: it is a
    caller's, who may also allow a change of the tests, name the places in the code and bring a
    check."""
    if not raw:
        raise ValueError("no tasks")
    if len(raw) > max_tasks:
        raise ValueError(f"{len(raw)} tasks; at most {max_tasks} are allowed")
    tasks: list[Task] = []
    for i, r in enumerate(raw, 1):
        text = str(r.get("instruction") or "").strip()
        if not text:
            raise ValueError(f"task {i} has no instruction")
        size, risk = str(r.get("size") or "").lower(), str(r.get("risk") or "").lower()
        tid = str(r.get("id") or f"t{i}").strip()[:40]
        try:
            focus = read_focus(r.get("focus", [])) if by_caller else []
            check = (
                read_check(r["check"], f"check of {tid}") if by_caller and "check" in r else None
            )
        except ValueError as exc:
            raise ValueError(f"task {i}: {exc}") from exc
        tasks.append(
            Task(
                id=tid,
                title=(str(r.get("title") or "").strip() or text.splitlines()[0])[:120],
                instruction=text,
                files=_texts(r.get("files")),
                depends_on=_texts(r.get("depends_on")),
                size=size if size in ("small", "medium", "large") else "medium",
                risk=risk if risk in ("low", "medium", "high") else "low",
                reproduce=r["reproduce"] if isinstance(r.get("reproduce"), bool) else None,
                may_change_tests=by_caller and r.get("may_change_tests") is True,
                focus=focus,
                check=check,
            )
        )
    ids = [t.id for t in tasks]
    if len(set(ids)) != len(ids):
        raise ValueError("task ids are not unique")
    for t in tasks:
        if unknown := [d for d in t.depends_on if d not in ids]:
            raise ValueError(f"task {t.id} depends on unknown tasks: {', '.join(unknown)}")
    return in_order(tasks)


def in_order(tasks: list[Task]) -> list[Task]:
    """Each task behind those that it depends on, else as they came."""
    out: list[Task] = []
    while len(out) < len(tasks):
        placed = {t.id for t in out}
        nxt = next(
            (t for t in tasks if t.id not in placed and placed.issuperset(t.depends_on)), None
        )
        if nxt is None:
            raise ValueError("the dependencies have a cycle")
        out.append(nxt)
    return out


def add_needs(tasks: list[Task], needs: Mapping[str, Collection[str]]) -> list[Task]:
    """``needs``: a feature → all features that must be there before it. A task for one gets
    the tasks for those as dependencies, whatever its planner said. What a task is for is read
    from its id and title, else it is the first feature that its instruction names."""
    if not any(needs.values()):
        return tasks
    ids = "|".join(re.escape(f) for f in sorted(needs, key=len, reverse=True))
    word = re.compile(rf"(?<![A-Za-z0-9])({ids})(?![A-Za-z0-9])", re.IGNORECASE)

    def features(t: Task) -> set[str]:
        named = word.findall(f"{t.id} {t.title}") or word.findall(t.instruction)[:1]
        return {x.lower() for x in named}

    of = {t.id: features(t) for t in tasks}
    by = {t.id: t for t in tasks}

    def waits(t: Task, other: str) -> bool:
        return any(d == other or waits(by[d], other) for d in t.depends_on)

    for t in tasks:
        want = {n for f in of[t.id] for n in needs.get(f, ())}
        for o in tasks:
            if not of[o.id] & want or of[o.id] & of[t.id] or waits(t, o.id):
                continue
            if waits(o, t.id):  # the planner had it the wrong way round
                if t.id not in o.depends_on:
                    continue
                o.depends_on.remove(t.id)
                if waits(o, t.id):
                    o.depends_on.append(t.id)
                    continue
            t.depends_on.append(o.id)
    return in_order(tasks)


#: An order to change a file, in the words of a task. Only a verb right before the name
#: counts: "make acceptance/x.mk pass" is about something else.
_ORDER = re.compile(
    r"\b(?:change|edit|modify|update|fix|add|extend|rewrite|adjust|write|create|delete|remove"
    r"|correct|amend)(?:\s+(?:the|a|an|in|of|to|file|files|line|makefile|targets?|tests?|rule"
    r"|`[\w-]+`))*\s+[`'\"]?([\w.@-]*[/.][\w./@-]*\w)",
    re.IGNORECASE,
)
_NOT = re.compile(r"\b(?:not|never|without|don't|cannot)\s+(?:\w+,?\s+){0,3}$", re.IGNORECASE)


def ordered_files(t: Task) -> list[str]:
    """The files that a task says it changes: its list, and orders in its words."""
    said = f"{t.title}\n{t.instruction}"
    found = [m[1] for m in _ORDER.finditer(said) if not _NOT.search(said[: m.start()][-40:])]
    return list(dict.fromkeys([*t.files, *found]))


def left_out(must: Iterable[Task], tasks: list[Task]) -> list[Task]:
    """Those of ``must`` with a file that no task of a planner takes: in its list, or named in
    its words other than as one to leave alone ("is left to llm-gate")."""

    def takes(t: Task, name: str) -> bool:
        if any(f"{posixpath.normpath(f)}/".startswith(f"{name}/") for f in t.files):
            return True
        word = re.compile(rf"(?<![\w./-]){re.escape(name)}(?![\w-]|\.\w)")
        for said in re.split(r"(?<=[.!?;])\s+|\n", f"{t.title}\n{t.instruction}"):
            m = None if re.search(r"\b(?:left|leave|leaves)\b", said) else word.search(said)
            if m and not _NOT.search(said[: m.start()][-40:]):
                return True
        return False

    return [m for m in must if not all(any(takes(t, f) for t in tasks) for f in m.files)]


def _free(tid: str, taken: Collection[str]) -> str:
    return tid if tid not in taken else _free(f"{tid}-more", taken)


_TASK_KEYS = (
    "id",
    "title",
    "instruction",
    "files",
    "depends_on",
    "size",
    "risk",
    "reproduce",
    "may_change_tests",
    "focus",
    "check",
)


def read_tasks(raw: Any, max_tasks: int) -> list[Task]:
    """A caller's task list, in the planner's schema. A planner's slips are
    mended by :func:`parse_tasks`; here nobody would notice that a dependency
    or a risk was dropped, so what does not fit is a :class:`ValueError`."""
    if not isinstance(raw, list):
        raise ValueError("the tasks must be a JSON list")  # noqa: TRY004 — a usage error
    for i, r in enumerate(raw, 1):
        if not isinstance(r, dict):
            raise ValueError(f"task {i} is not an object")  # noqa: TRY004
        if unknown := [str(k) for k in r if k not in _TASK_KEYS]:
            raise ValueError(
                f"task {i} has unknown fields: {', '.join(unknown)} (known: {', '.join(_TASK_KEYS)})"
            )
        for k in ("id", "title", "instruction", "size", "risk"):
            if not isinstance(r.get(k, ""), str):
                raise ValueError(f"task {i}: {k} must be a string")  # noqa: TRY004
        for k in ("reproduce", "may_change_tests"):
            if not isinstance(r.get(k, False), bool):
                raise ValueError(f"task {i}: {k} must be true or false")  # noqa: TRY004
        for k in ("files", "depends_on"):
            v = r.get(k, [])
            if not isinstance(v, list) or not all(isinstance(x, str) for x in v):
                raise ValueError(f"task {i}: {k} must be a list of strings")
        for k, known in (
            ("size", ("small", "medium", "large")),
            ("risk", ("low", "medium", "high")),
        ):
            if k in r and r[k] not in known:
                raise ValueError(f"task {i}: {k} must be one of {', '.join(known)}")
        tid = str(r.get("id") or "").strip()
        if len(tid) > 40 or not tid.isprintable() or tid.startswith("replan-"):
            raise ValueError(
                f"task {i}: an id has at most 40 printable characters and does not start "
                "with 'replan-'"
            )
    if len(raw) > max_tasks:
        raise ValueError(f"{len(raw)} tasks; at most {max_tasks} are allowed (ladder.max_tasks)")
    return parse_tasks(raw, max_tasks, by_caller=True)


def single_task(job: str, planned: Task | None = None) -> Task:
    """The whole job as one task: a plain cascade. ``planned`` is the planner's
    one task: its words go along with the job, not instead of it."""
    t = Task("t1", job.strip().splitlines()[0][:120], job.strip())
    if planned is None:
        return t
    note = planned.instruction
    if not note.startswith(planned.title):
        note = f"{planned.title}\n{note}"
    if planned.instruction == t.instruction:
        note = ""
    return replace(t, size=planned.size, risk=planned.risk, planner_note=note[:_PLANNER_NOTE_CHARS])


def task_prompt(
    task: Task, tasks: list[Task], job: str, done: list[Task], note: str = "", focus: str = ""
) -> str:
    """``focus``: the code that the task is about (:func:`~.focus.show_focus`)."""
    out = [task.instruction]
    if len(tasks) > 1:
        out.append(
            f"This is one task ({task.title!r}) of a larger job. Do only this task; the others "
            f"are done separately. The whole job, for context:\n{job.strip()[:_JOB_CONTEXT_CHARS]}"
        )
        if done:
            out.append("Already done here:\n" + "\n".join(f"- {t.title}" for t in done))
    if task.planner_note:
        out.append(
            "A planner has read the project and says this about the job. It may be wrong; what "
            f"is asked for is above:\n{task.planner_note}"
        )
    if task.files:
        out.append("Files expected to change: " + ", ".join(task.files))
    if note:
        out.append(note)
    if focus:
        out.append(focus)
    return "\n\n".join(out)


def judge_triggers(diff: str, files: list[dict[str, str]]) -> list[str]:
    """Review triggers of a change to what judges it: the checks'
    configuration, or tests taken out."""
    out = []
    if hit := next((f["path"] for f in files if _JUDGE.search(f["path"])), None):
        out.append(f"checks: their configuration changed ({hit})")
    gone = next(
        (f["path"] for f in files if f["change"] == "deleted" and _TEST_FILE.search(f["path"])), ""
    )
    if gone or re.search(r"^-\s*(async )?def test_", diff, re.MULTILINE):
        out.append(f"checks: tests were removed or renamed{f' ({gone})' if gone else ''}")
    return out


# -- files a project protects ------------------------------------------------------------------


@dataclass(frozen=True)
class Rules:
    """``.llm-gate/protected.yaml``: ``never`` = no task changes, adds or
    deletes a matching file; ``append_only`` = a task may add files and lines,
    and may not delete a file or take away or alter a line; ``owner_review`` = a
    task may change it, and only the owner may accept that."""

    never: tuple[str, ...] = ()
    append_only: tuple[str, ...] = ()
    owner_review: tuple[str, ...] = ()

    @classmethod
    def load(cls, project: Path, root: Path, tree: str) -> Rules:
        """From ``tree``, the state every task starts from (never from a
        worktree a task can write to); :class:`SetupError` when malformed."""
        text = tracked_text(project, root, tree, PROTECTED_FILE)
        return cls() if text is None else cls.of(text)

    @classmethod
    def of(cls, text: str) -> Rules:
        known = ("never", "append_only", "owner_review")
        try:
            data = yaml.safe_load(text)
        except (yaml.YAMLError, ValueError, RecursionError) as exc:
            raise SetupError(f"{PROTECTED_FILE}: {exc}") from exc
        data = {} if data is None else data
        if not isinstance(data, dict):
            raise SetupError(f"{PROTECTED_FILE}: a mapping with {', '.join(known)} is needed")
        if unknown := [str(k) for k in data if k not in known]:
            raise SetupError(f"{PROTECTED_FILE}: unknown keys: {', '.join(unknown)}")
        return cls(*(cls._globs(data, k) for k in known))

    @staticmethod
    def _globs(data: dict[Any, Any], key: str) -> tuple[str, ...]:
        v = data.get(key)
        v = [] if v is None else v
        if not isinstance(v, list) or not all(isinstance(x, str) and x.strip() for x in v):
            raise SetupError(f"{PROTECTED_FILE}: {key} must be a list of path globs")
        for x in v:  # these would silently protect nothing
            if x.strip()[0] in "/~!" or ".." in x.strip().split("/"):
                raise SetupError(f"{PROTECTED_FILE}: {key}: {x!r} is not a path inside the project")
        return tuple(x.strip() for x in v)


def _plain(name: str) -> str:
    """A path as it is: git quotes one with special or non-ASCII characters."""
    if not (len(name) > 1 and name[0] == name[-1] == '"'):
        return name
    raw = name[1:-1].encode("utf-8").decode("unicode_escape").encode("latin-1")
    return raw.decode("utf-8", "surrogateescape")


def _only_adds(old: bytes, new: bytes) -> bool:
    """Every line of ``old`` is still in ``new``, unchanged and in order."""
    if b"\0" in old or b"\0" in new:
        return old == new
    lines = iter(new.removesuffix(b"\n").split(b"\n"))
    return not old or all(line in lines for line in old.removesuffix(b"\n").split(b"\n"))


def _said(objections: Iterable[str]) -> set[str]:
    """The objections of one review, to tell them from those of another: their words alone."""
    return {" ".join(re.findall(r"\w+", x.casefold())) for x in objections}


# -- shared bounds ---------------------------------------------------------------------------


class Meter:
    """The supervisor calls and the time of one ladder, shared by all its
    levels (thread-safe). One call is kept back for the review.

    At ``deadline`` nothing new starts; what runs then is stopped ``grace``
    seconds later. ``reason`` says which limit it was.

    The subscription calls of the day are counted from local midnight on. What
    other runs do is not seen here: :func:`~.allowance.start_call` looks at
    every trace before a call is made."""

    def __init__(
        self,
        max_calls: int,
        deadline: float,
        daily_calls: int,
        today: int,
        *,
        grace: float = 0.0,
        reason: str = "ladder.max_time_s reached",
        purpose: str = "",
        purpose_calls: int | None = None,  # the purpose's own daily bound; None = none
        purpose_today: int = 0,
    ) -> None:
        self.max_calls = max_calls
        self.deadline = deadline
        self.stop_at = deadline + grace
        self.reason = reason
        self.daily_calls = daily_calls
        self.used = 0
        self._subscription = today
        self.purpose, self.purpose_calls = purpose, purpose_calls
        self._for_purpose = purpose_today
        self._day = traces.start_of_today()
        self._lock = threading.Lock()

    def remaining(self) -> float:
        """Until nothing new may start."""
        return self.deadline - time.monotonic()

    def left(self) -> float:
        """Until what still runs is stopped."""
        return self.stop_at - time.monotonic()

    def stop(self, reason: str) -> None:
        """Nothing new starts, and what runs has no time left."""
        self.reason = reason
        self.deadline = self.stop_at = min(self.deadline, time.monotonic())

    def take(self, route: str, mode: str) -> str:
        """Book one call; ``""``, or why it may not be made."""
        with self._lock:
            if (day := traces.start_of_today()) != self._day:
                self._day, self._subscription, self._for_purpose = day, 0, 0
            limit = self.max_calls - (0 if mode == "review" else 1)
            if self.used >= limit:
                kept = "" if mode == "review" else ", one kept for the review"
                return f"ladder.max_supervisor_calls {self.max_calls} reached{kept}"
            if self.remaining() <= 0:
                return self.reason
            if route == "subscription":
                if self.daily_calls and self._subscription >= self.daily_calls:
                    return (
                        f"{self.daily_calls} subscription calls today "
                        "(cascade.supervisor.subscription_daily_calls)"
                    )
                if self.purpose_calls is not None and self._for_purpose >= self.purpose_calls:
                    return purpose_refusal(self.purpose, self.purpose_calls)
                self._subscription += 1
                self._for_purpose += 1
            self.used += 1
            return ""

    def give_back(self, route: str = "") -> None:
        """A booked call did no work."""
        with self._lock:
            self.used -= 1
            if route == "subscription":
                self._subscription = max(0, self._subscription - 1)
                self._for_purpose = max(0, self._for_purpose - 1)


@dataclass
class Metered:
    """A supervisor behind the ladder's shared :class:`Meter`."""

    inner: Supervisor
    meter: Meter

    @property
    def route(self) -> str:
        return self.inner.route

    @route.setter
    def route(self, value: str) -> None:
        self.inner.route = value

    def ask(self, req: Request) -> Verdict:
        if why := self.meter.take(self.route, req.mode):
            return Verdict("budget", route=self.route, model=req.model, detail=why)
        sup: Any = self.inner
        if hasattr(sup, "timeout_s"):
            sup = replace(sup, timeout_s=max(1.0, min(sup.timeout_s, self.meter.left())))
        if getattr(sup, "runner", None) is run_child:
            sup = replace(sup, runner=run_group)
        v: Verdict = sup.ask(req)
        if v.outcome in NOT_A_CALL:
            # The plan's limit is no call on the day's account, but it is reached:
            # this ladder counts it, so that it does not ask on and on.
            self.meter.give_back("" if v.outcome == "limit" else self.route)
        return v


class _Alarm:
    """Ends the model calls that are still open at a point in time: a model
    that keeps on writing would not notice the agent's own time limit."""

    def __init__(self, at: float) -> None:
        self.at = at
        self._open: list[socket.socket] = []
        self._lock = threading.Lock()
        self._timer = threading.Timer(min(max(0.0, self.left()), threading.TIMEOUT_MAX), self._ring)
        self._timer.daemon = True

    def left(self) -> float:
        return self.at - time.monotonic()

    def check(self) -> None:
        if self.left() <= 0:
            raise GateError("the ladder's time is over")

    def start(self) -> None:
        self._timer.start()

    def cancel(self) -> None:
        self._timer.cancel()

    def ring(self) -> None:
        """End them now."""
        self.at = min(self.at, time.monotonic())
        self._ring()

    def watch(self, sock: socket.socket) -> None:
        with self._lock:
            self._open = [s for s in self._open if s.fileno() != -1]
            self._open.append(sock)
        if self.left() <= 0:
            self._ring()

    def _ring(self) -> None:
        with self._lock:
            for s in self._open:
                try:
                    socket.socket.shutdown(s, socket.SHUT_RDWR)
                except OSError:
                    pass
            self._open = []


class _TimedClient(ChatClient):
    """The gate's client; its connections end with the :class:`_Alarm`."""

    alarm: _Alarm

    def check_time(self) -> None:
        self.alarm.check()

    def _connect(self, timeout: float) -> tuple[http.client.HTTPConnection, str]:
        self.alarm.check()
        conn, prefix = super()._connect(timeout)
        plain = conn.connect

        def connect() -> None:
            plain()
            self.alarm.watch(conn.sock)

        conn.connect = connect  # type: ignore[method-assign]
        return conn, prefix


@dataclass
class _TimedWorker(LocalWorker):
    """A :class:`LocalWorker` that stops at the alarm, in the middle of an
    answer when it has to."""

    alarm: _Alarm | None = None

    def run(
        self,
        root: Path,
        task: str,
        model: str,
        *,
        resume: str | None,
        max_steps: int,
        max_time: float,
    ) -> WorkerRun:
        assert self.alarm is not None
        worker = LocalWorker(
            **{k: getattr(self, k) for k in LocalWorker.__dataclass_fields__ if k != "client"}
        )
        s = self.settings_factory()
        if s.token:  # without one the worker itself says what is missing
            s.model, s.fallback_models = model, []
            self.bound_wait(s)
            began = time.monotonic()
            try:
                s.find_gate(check=self.alarm.check)
            except NoGateError:
                pass
            except GateError as exc:
                gone = "gate_unreachable" if isinstance(exc, GateAway) else "upstream_error"
                waited = round(time.monotonic() - began, 2)
                return WorkerRun(model, gone, error=str(exc), seconds=waited, gate_wait_s=waited)
            else:
                client = _TimedClient(s.url, s.token, **client_options(s))
                client.alarm = self.alarm
                worker.client = client
        return worker.run(
            root,
            task,
            model,
            resume=resume,
            max_steps=max_steps,
            max_time=min(max_time, max(1.0, self.alarm.left())),
        )


def _timed(worker: LocalWorker, alarm: _Alarm) -> LocalWorker:
    if type(worker) is not LocalWorker or worker.client is not None:
        return worker  # somebody's own worker or client
    return _TimedWorker(**{k: getattr(worker, k) for k in worker.__dataclass_fields__}, alarm=alarm)


# -- the ladder ------------------------------------------------------------------------------


@dataclass
class LadderResult:
    data: dict[str, Any]

    @property
    def status(self) -> str:
        return str(self.data["status"])

    @property
    def exit_code(self) -> int:
        return int(self.data["exit_code"])


@dataclass
class Ladder:
    """One job over ``project``. ``supervisors`` replaces the built ones
    (tests), as in :class:`~.cascade.Cascade`."""

    project: Path
    cfg: LadderConfig
    cascade_cfg: CascadeConfig
    worker: LocalWorker = field(default_factory=LocalWorker)
    settings: Settings | None = None
    local_only: bool = False
    supervisors: dict[str, list[Supervisor]] | None = None
    trace_dir: Path | None = None
    rng: Callable[[], float] = random.random
    worktree_link: Links = None  # None = by the setting
    keep_worktree: bool = False
    slot: Held | None = None  # the GPU slot the local work runs under
    protected: tuple[str, ...] = ()  # path globs no task may change (contracts, the judge)
    #: Some of these globs → who writes there instead, for the message.
    owners: Mapping[str, str] = field(default_factory=dict)
    #: The features of the job → those that must be built before them (:func:`add_needs`).
    needs: Mapping[str, Collection[str]] = field(default_factory=dict)
    tasks: list[Task] | None = None  # the caller's own (read_tasks): nobody splits
    branch: str = ""  # leave the result as this branch
    branch_force: bool = False
    #: Only for a result that is ok or unreviewed, not for the part that was done.
    branch_if_good: bool = False
    deadline: float | None = None  # Unix time; the earlier of it and max_time_s counts
    #: Ctrl-C ends the run with a result (status ``interrupted``), not an exception.
    result_on_interrupt: bool = False
    #: Work although the checks fail before any work: making them pass is the job.
    fix_baseline: bool = False
    #: Try the checks once in an unchanged worktree of a task, before the first one.
    try_checks: bool = True
    climb_unchanged: bool = False  # for every task, as in Cascade
    #: As in Cascade, for every task; called from several threads.
    tidy: Callable[[Worktree, list[CheckResult], float], tuple[bool, str]] | None = None
    gives_up: Callable[[str], str] | None = None  # as in Cascade, for every task
    #: As in Cascade, for every task; called from several threads.
    contradicts: Callable[[Worktree, str, list[CheckResult]], str] | None = None
    #: As in Cascade, for every task; called from several threads.
    objects: Callable[[Worktree], str] | None = None
    #: Asked about the change of a task whose checks pass, as a diff and its files: why it is
    #: not taken; ``""`` = it is. As for a protected file, the task is done once more then.
    refuses: Callable[[str, list[dict[str, str]]], str] | None = None
    #: What the job asks for and a planner may not leave out: each of these files is in one of
    #: its tasks, else the plan goes back once, and then this very task is added.
    must: list[Task] = field(default_factory=list)
    #: What runs the generators of ``.llm-gate/generators.yaml`` (:func:`.run_step`). ``None`` = the
    #: file is not read: ``llm-gate new`` and ``add`` have generators of their own.
    generators: Callable[..., SetupResult] | None = None
    say: Callable[[str], None] | None = None  # as in Cascade, also of every task
    on_start: Callable[[str, Worktree], None] | None = None

    def run(self, job: str) -> LadderResult:
        """``job`` may be empty when the caller brings the ``tasks``."""
        project = find_root(self.project)
        if self.tasks is not None and not self.tasks:
            raise SetupError("no tasks")
        if self.branch and is_repo(project):  # else Worktree.create says so
            check_branch(project, self.branch, self.branch_force)
        s = self.settings or load_settings()
        trace = Trace(directory=self.trace_dir, say=self.say)
        wanted = links_wanted(self.worktree_link, s.worktree_link)
        link, unlinked = worktree_links(project, wanted)
        wt = Worktree.create(project, f"ladder-{trace.id}", link)
        wt.unlinked = unlinked
        try:
            if self.on_start is not None:
                self.on_start(trace.id, wt)
            return _Run(self, job, project, s, trace, wt, link).run()
        except WorkspaceError as exc:
            if wt.broken:
                raise WorkspaceError(f"{exc}; the worktree was kept") from exc
            raise
        finally:
            if not self.keep_worktree and not wt.broken:  # else the work is only there
                wt.remove()


#: Of a task, not shown in the result.
_OWN_FIELDS = (
    *("start_level", "checks", "reproduce", "may_change_tests", "focus", "check"),
    "from_review",
)


@dataclass
class _Outcome:
    """What became of one task, over all its attempts."""

    task: Task
    status: str = "skipped"  # ok | no_change | owner_review | failed | dropped | skipped
    error: str = ""
    results: list[dict[str, Any]] = field(default_factory=list)
    diff: str = ""  # the last attempt's change
    files: list[dict[str, str]] = field(default_factory=list)
    tree: str = ""  # the integration state with this change (for the branch)
    refused: str = ""  # an earlier attempt's change was not taken: its no_change_class
    proof: Proof | None = None  # of the last change that was looked at
    unproved: bool = False  # it ended for want of a proof
    blocked_by: list[dict[str, Any]] = field(default_factory=list)  # it ended for these tests
    owner_files: list[str] = field(default_factory=list)  # why it is for the owner
    owner_tree: str = ""  # the integration state with that change, which was not taken
    owner_branch: dict[str, Any] | None = None
    focus: list[dict[str, str]] = field(default_factory=list)  # what the worker was given
    already_green: bool = False  # its own check passed before any work
    too_big: bool = False  # it ended for the size of its change
    old_lines: bool = False  # made of a review's objections, it ended for altering older lines
    #: Made of a review's objections: the `append_only` files where its last change takes away or
    #: alters lines, all of them added by this ladder.
    own_lines: list[str] = field(default_factory=list)
    stat: dict[str, int] = field(default_factory=dict)  # of the last change
    check: dict[str, str] = field(default_factory=dict)  # what its own check said
    links: list[str] = field(default_factory=list)  # it ended for writing into these
    generators: list[dict[str, Any]] = field(default_factory=list)  # what they did
    no_generator: bool = False  # it ended because one failed or could not run
    #: Of the last change, what no generator wrote: the diff and its files; ``None`` = all of it.
    by_hand: tuple[str, list[dict[str, str]]] | None = None

    @property
    def own(self) -> tuple[str, list[dict[str, str]]]:
        return (self.diff, self.files) if self.by_hand is None else self.by_hand

    def as_dict(self) -> dict[str, Any]:
        last = self.results[-1] if self.results else {}
        started = [
            h["level"]
            for h in (self.results[0]["levels"] if self.results else [])
            if h.get("role") == "worker" and h.get("verdict") != "unavailable"
        ]
        return {
            **{k: v for k, v in asdict(self.task).items() if k not in _OWN_FIELDS},
            "status": self.status,
            "error": self.error,
            "started_at_level": started[0] if started else "",
            "chain_end": last.get("chain_end"),
            "attempts": len(self.results),
            "cascades": [r["cascade"] for r in self.results],
            "worker_end": last.get("worker_end", ""),
            "no_change_reason": last.get("no_change_reason", ""),
            "no_change_class": self.no_change_class(last),
            "levels_tried": levels_tried(h for r in self.results for h in r["levels"]),
            "rounds": sum(r["rounds"] for r in self.results),
            "by_level": _merge_levels(r["by_level"] for r in self.results),
            "files_changed": self.files,
            "stat": self.stat,
            "final": last.get("final", ""),
            "final_from": last.get("final_from"),
            "wrong_tests": list(
                dict.fromkeys(x for r in self.results for x in r.get("wrong_tests") or [])
            ),
            # in the task's own worktree; the ladder's are those of the whole result
            "checks": baseline_report([CheckResult(**c) for c in last.get("checks", [])]),
            # a change that is part of the result is in the ladder's own diff
            "diff": self.diff if self.status in ("failed", "dropped", OWNER) else "",
            **({"proof": self.proof.to_dict()} if self.proof else {}),
            **({"blocked_by": self.blocked_by} if self.blocked_by else {}),
            **({"links_changed": self.links} if self.links else {}),
            **({"generators": self.generators} if self.generators else {}),
            **({"tests_changed": self.tests_changed()} if self.task.may_change_tests else {}),
            **({"from_review": self.task.from_review} if self.task.from_review else {}),
            **({"own_lines_changed": self.own_lines} if self.own_lines else {}),
            **({"owner_review": self.owner_files} if self.owner_files else {}),
            **({"owner_branch": self.owner_branch} if self.owner_branch else {}),
            **({"focus": self.focus} if self.focus else {}),
            **({"check": self.check} if self.check else {}),
        }

    def tests_changed(self) -> list[str]:
        """The test files of the last change that were there before it."""
        names = [_plain(f["path"]) for f in self.own[1] if f["change"] != "added"]
        return [n for n in names if is_test_file(n)]

    def no_change_class(self, last: Mapping[str, Any]) -> str:
        """The last cascade's; when a change was there and was not taken, that counts."""
        if self.links:
            return "links_changed"
        if self.blocked_by:
            return "blocked_by_test"
        if self.no_generator:
            return "generator_failed"
        if self.unproved:
            return "not_reproduced"
        if self.already_green:
            return "already_green"
        if self.too_big:
            return "too_big"
        if self.old_lines:
            return _OLD_LINES
        said = str(last.get("no_change_class", ""))
        return self.refused if self.refused and said and said != "out_of_steps" else said


@dataclass
class _Attempt:
    """One cascade of a task: its result, or why it could not run."""

    result: dict[str, Any] | None
    error: str
    late: bool  # the ladder's time limit ended it
    blocked_by: list[dict[str, Any]] = field(default_factory=list)  # existing tests ended it
    already_green: bool = False  # its own check passed: there was nothing to run
    links: list[str] = field(default_factory=list)  # linked folders that changed meanwhile
    made: TaskGenerators | None = None  # the generators of the project, as this try left them


class _Run:
    """The state of one ladder run."""

    def __init__(
        self,
        ladder: Ladder,
        job: str,
        project: Path,
        s: Settings,
        trace: Trace,
        wt: Worktree,
        link: list[str],
    ) -> None:
        self.ladder, self.project, self.s = ladder, project, s
        self.intent = job.strip()
        self.job = job if self.intent else "; ".join(t.title for t in ladder.tasks or [])
        self.trace, self.wt, self.link = trace, wt, link
        self.cfg, self.ccfg = ladder.cfg, ladder.cascade_cfg
        self.started = time.monotonic()
        self.snapshot_commit = git(wt.path, "rev-parse", "HEAD").stdout.strip()
        self.base = Cascade(
            project,
            self.ccfg,
            worker=ladder.worker,
            settings=s,
            supervisors=ladder.supervisors,
        )
        self.policy = self.base._policy(wt, s)
        self.guarded = self.policy.protected_state()
        self.rules_changed = ""  # why, at the end (:meth:`finish`)
        self.change: tuple[str, list[dict[str, str]]] = ("", [])
        try:
            self.checks, self.checks_source = discover(wt.path)
        except ChecksError as exc:
            raise SetupError(str(exc)) from exc
        self.rules = Rules.load(project, wt.path, wt.base_tree)
        self.protected = (*ladder.protected, *self.rules.never)
        #: The own check of a task → the project's that it is in another spelling. Said once,
        #: before any work: it depends on the files that are there.
        self.spelled: dict[tuple[str, str], tuple[str, str]] = {}
        for t in ladder.tasks or []:
            if t.check and (same := the_projects(t.check, self.checks, wt.path)):
                self.spelled[t.check.key] = same.key
            for f in t.focus:
                if why := self.no_focus(f.file):
                    raise SetupError(f"task {t.id}: focus: {why}")
            if t.check and (kept := not_run(t.check, wt.path, self.policy)):
                raise SetupError(f"task {t.id}: check: {t.check.shown}: {kept.output}")
        self.generators: Generators | None = None
        if ladder.generators is not None:
            self.generators = Generators.load(
                project,
                wt.base_tree,
                s,
                self.policy,
                {"never": self.protected, "append_only": self.rules.append_only},
                ladder.generators,
                ladder.worker.web,
                self.rules.owner_review,
            )
        self.review_rules = review_rules(project, wt.path, wt.base_tree)
        self.ruled = False  # a reviewer who had them answered
        self.held: set[str] = set()  # tasks whose change waits for the owner, and what needs them
        self.rest = ""  # the status without them
        self.privacy = classify_project(project, self.ccfg)
        self.cloud = not ladder.local_only and cloud_allowed(self.privacy[0], self.ccfg)
        limit, why = self.cfg.max_time_s, f"ladder.max_time_s {self.cfg.max_time_s:g} reached"
        if ladder.deadline is not None and (left := ladder.deadline - time.time()) < limit:
            limit = left
            why = f"the deadline {time.strftime('%H:%M', time.localtime(ladder.deadline))} reached"
        self.meter = Meter(
            self.cfg.max_supervisor_calls,
            self.started + limit,
            self.ccfg.subscription_daily_calls,
            subscription_calls_today(ladder.trace_dir),
            grace=self.cfg.deadline_grace_s,
            reason=why,
            purpose=self.ccfg.purpose,
            purpose_calls=self.ccfg.purpose_daily_calls,
            purpose_today=subscription_calls_today(ladder.trace_dir, self.ccfg.purpose),
        )
        self.alarm = _Alarm(self.meter.stop_at)
        self.worker = _timed(ladder.worker, self.alarm)
        if isinstance(self.worker, LocalWorker):
            self.worker = replace(self.worker, rules=self.policy)
        self.seen_stale: dict[str, dict[str, CheckResult | None]] = {}  # tree → :meth:`stale`
        self.served: list[str] | None = None
        self.gate_away: GateAway | None = None
        try:
            self.served = served_models(
                s,
                models=[m for m in (self.ccfg.deep_model, self.ccfg.fast_model) if m],
                wait_s=min(s.gate.gate_wait_s, max(0.0, self.meter.remaining())),
            )
        except GateAway as exc:
            self.gate_away = exc
        self.tuned = private_among(self.served, [self.ccfg.deep_model, self.ccfg.fast_model])
        self.tasks: list[Task] = []
        self.before: list[CheckResult] = []
        self.broken: list[CheckResult] = []  # of these, what no task has as its own check
        #: The project's checks (:attr:`Check.key`) that failed before any work and that a task
        #: has as its own: nobody else is held to them before that task is done.
        self.awaited: set[tuple[str, str]] = set()
        self.looked: dict[str, CheckResult] = {}  # task id → its own check before the work
        self.last: list[CheckResult] = []
        self.outcomes: list[_Outcome] = []
        self.given: dict[str, list[dict[str, str]]] = {}  # task id → its focus, as last shown
        self.planned_by = {"level": "none", "model": "", "route": "", "why": ""}
        self.running: list[Task] = []
        self.notices: list[str] = [*self.base.said]
        self.trail: list[str] = []
        self.refused: list[dict[str, Any]] = []  # by the local planner
        self.wanted: list[str] = []
        self.reviewed = False
        self.local: dict[str, Any] = {}  # what a local review adds to the result's `review`
        self.said: set[str] = set()  # what local reviewers objected to so far (:func:`_said`)
        self.old_files = blocking.files_at(wt.path, wt.base_tree)
        self.replans = 0
        self.not_started: list[str] = []  # tasks the time limit kept from starting
        self.dropped: list[str] = []  # tasks it stopped
        self.final_checks = "unknown"  # on the tree of the result

    def no_focus(self, name: str) -> str:
        """Why no task can be about this file; ``""`` = one can. The worker is shown it
        without asking, so it is one that ``read`` may open without asking, never a secret one."""

        def there() -> bool:
            entry = git(self.wt.path, "ls-tree", "-z", self.wt.base_tree, "--", name).stdout
            return entry.startswith("100")  # else none, a folder, a link or a submodule

        protected = bool(self.matching(self.protected, [name]))
        return closed(name, self.policy, protected=protected, there=there)

    # -- shared pieces -------------------------------------------------------------------
    def may_ask(self) -> bool:
        """May Claude see this job? Not once a model with private weights worked on it, or a
        command could read outside the project."""
        return self.cloud and not self.tuned and not self.base.read_outside()

    def supervisors(self, level: str) -> list[Supervisor]:
        """The cascade's supervisors behind the shared meter; none at all when
        the project may not reach the cloud. (Every supervisor of a ladder
        comes from here: the place for a budget purpose of its own.)"""
        if not self.may_ask():
            return []
        return [Metered(x, self.meter) for x in self.base._supervisors(level)]

    def ask(self, req: Request) -> Verdict:
        v, _ = consult(
            self.supervisors("3"),
            req,
            "3",
            cfg=self.ccfg,
            trace=self.trace,
            notices=self.notices,
        )
        return v

    def cloud_cut(self) -> dict[str, str]:
        if self.ladder.local_only:
            return {"kind": "local_only", "why": "a local-only run (--local-only)"}
        if self.cloud:
            why = PRIVATE_WEIGHTS_CUT if self.tuned else contained.LOCAL_FROM_NOW
            return {"kind": "privacy", "why": why}
        cls, why = self.privacy
        return {
            "kind": "privacy",
            "why": f"project class {cls!r} ({why}) stays on the local levels "
            "(cascade.privacy.local_only)",
        }

    def time_cut(self) -> dict[str, Any] | None:
        if self.meter.remaining() > 0:
            return None
        return {
            "kind": "time",
            "why": self.meter.reason,
            "not_started": self.not_started,
            "dropped": self.dropped,
        }

    def own_check(self, task: Task) -> Check | None:
        """The caller's check of a task. When the project has the same command, that is it,
        with its name and its time."""
        own = task.check
        key = self.spelled.get(own.key, own.key) if own else None
        return next((c for c in self.checks if c.key == key), own)

    def asked(self, task: Task | None = None, *, whole: bool = False) -> list[Check]:
        """The project's checks, those of the tasks that are done, and those of ``task``.
        ``whole``: also what is still :attr:`awaited`."""
        tasks = [o.task for o in self.outcomes if o.status in DONE] + ([task] if task else [])
        own = {c.key: c for t in tasks if (c := self.own_check(t))}
        away = set() if whole else self.awaited - own.keys()
        out = [c for c in self.checks if c.key not in away]
        out += [c for t in tasks for c in t.checks if c not in self.checks]
        known = {c.key for c in out}
        return out + [c for k, c in own.items() if k not in known]

    def run_checks(
        self, role: str, *, timed: bool = True, task: Task | None = None
    ) -> list[CheckResult]:
        """The checks on the integration worktree. Files the checks themselves
        leave behind are taken out again: they are no part of the change.
        ``timed=False``: only their own ``timeout_s`` bounds them (the last
        word on a result is worth having after the deadline too), and all are run.
        ``task``: with its own ones."""
        checks = self.asked(task, whole=not timed)
        if not checks:
            return []
        root, linked = self.wt.path, self.wt.linked
        t0 = time.monotonic()
        before = snapshot(root, exclude=linked)
        res = run_checks(
            checks,
            root,
            self.policy,
            output_chars=self.ccfg.checks_output_chars,
            deadline=self.meter.stop_at if timed else None,
        )
        left, _ = tree_diff(root, before, snapshot(root, exclude=linked))
        if err := apply_diff(root, left, reverse=True):
            raise WorkspaceError(f"cannot take back what the checks wrote: {err}")
        self.trace.hop(
            level="0",
            role=role,
            verdict="pass" if all_pass(res) else "fail",
            seconds=round(time.monotonic() - t0, 2),
            detail=", ".join(f"{r.name}:{r.status}" for r in res),
        )
        return res

    def closed_worker(self) -> LocalWorker:
        """The worker of a task: an early refusal of what no task may write. The change itself
        is looked at in :meth:`integrate`."""
        closed = (*self.protected, *(self.generators.closed if self.generators else ()))
        deny = (*self.worker.deny, *(f"write:{p}" for p in closed))
        return replace(self.worker, deny=deny) if closed else self.worker

    def parent(self, task: str, checks: Iterable[Check]) -> Parent:
        """What a cascade in this run is told about it."""
        return Parent(
            self.trace.id,
            task,
            self.project,
            self.privacy,
            tuple(checks),
            self.checks_source,
            self.tuned,
        )

    def red_in_a_task(self) -> list[CheckResult]:
        """The project's checks, which pass in the ladder's worktree, once more where the tasks
        work; ``[]`` = they pass there too. That worktree is made from this one, so its links and
        its sandbox are others, and a fault in them would look like one of every worker."""
        checks = [c for c in self.checks if c.key not in self.awaited]
        if not (checks and self.ladder.try_checks) or self.meter.remaining() <= 0:
            return []
        t0 = time.monotonic()
        try:
            res = self.try_in_a_task(checks)
        except (SetupError, OSError, ValueError, WorkspaceError, subprocess.SubprocessError) as exc:
            why = f"{type(exc).__name__}: {exc}"[:400]
            self.notices.append(f"the checks could not be tried in the worktree of a task: {why}")
            return []
        self.trace.hop(
            level="0",
            role="baseline",
            verdict="pass" if all_pass(res) else "fail",
            seconds=round(time.monotonic() - t0, 2),
            detail="in a task's worktree: " + ", ".join(f"{r.name}:{r.status}" for r in res),
        )
        return [] if all_pass(res) or self.meter.remaining() <= 0 else res

    def like_a_task(self, checks: list[Check]) -> Cascade:
        """What makes a worktree of the kind that a task gets, from the integration state."""
        return Cascade(
            self.wt.path,
            self.ccfg,
            worker=self.closed_worker(),
            settings=self.s,
            worktree_link=self.link,
            parent=self.parent("", checks),
        )

    def try_in_a_task(self, checks: list[Check]) -> list[CheckResult]:
        """``checks`` on the integration state, in a worktree of the kind that a task gets."""
        return self.like_a_task(checks).try_checks(checks, self.meter.stop_at)

    def stale(self, *, end: bool = False) -> list[CheckResult]:
        """The generators of the project whose files are not current in the integration state; a
        state is looked at once. At the ``end`` the ladder's own time does not bound it, as for the
        last checks."""
        made = self.generators
        if made is None or not made.active or (self.meter.remaining() <= 0 and not end):
            return []
        tree = self.wt.tree()
        if tree not in self.seen_stale:
            until = math.inf if end else self.meter.stop_at
            try:
                wt = self.like_a_task([])._worktree(self.wt.path, self.s, new_id())
                try:
                    found = made.stale(wt, until, self.trace)
                finally:
                    wt.remove()
            except (OSError, ValueError, WorkspaceError, subprocess.SubprocessError) as exc:
                why = f"{type(exc).__name__}: {exc}"[:400]
                self.notices.append(f"nobody could look whether generated files are current: {why}")
                return []
            if self.meter.remaining() <= 0 and not end:
                return []  # it had no time: that says nothing
            self.seen_stale[tree] = found
        found = self.seen_stale[tree]
        now = made.after if end else made.before
        now.update({k: None if r and r.status == "error" else not r for k, r in found.items()})
        return [r for r in found.values() if r]

    def look_before(self, task: Task) -> _Attempt | None:
        """The caller's check of ``task`` before its first try. ``None`` = it is red, so there is
        something to do; else the end of the task, without a model."""
        check = self.own_check(task)
        if check is None or task.id in self.looked:
            return None
        t0 = time.monotonic()
        try:
            (res,) = self.try_in_a_task([check])
        except (SetupError, OSError, ValueError, WorkspaceError, subprocess.SubprocessError) as exc:
            return _Attempt(None, f"{type(exc).__name__}: {exc}"[:400], self.meter.left() <= 0)
        self.trace.hop(
            level="0",
            role="check",
            verdict="pass" if res.ok else "fail",
            seconds=round(time.monotonic() - t0, 2),
            detail=f"{task.id}, before the work: {res.status}",
        )
        if res.ok:
            self.looked[task.id] = res
            end = one_line(" ".join(redact(res.output).splitlines()[-3:])[-300:], 300)
            self.notices.append(
                f"task {task.id}: its check `{check.command}` passed before any work. Either it is "
                "done already, or the check does not really run here: a tool that fails and still "
                f"exits 0 looks the same. It printed {f'at the end: {end}' if end else 'nothing'}"
            )
            return _Attempt(None, "", False, already_green=True)
        if self.meter.left() <= 0:  # it had no time: that says nothing
            return _Attempt(None, f"stopped: {self.meter.reason}", True)
        if res.status in ("refused", "error"):
            return _Attempt(None, f"the task's own check: {res.output}"[:600], False)
        self.looked[task.id] = res
        return None

    def check_row(self, o: _Outcome) -> dict[str, str]:
        """What the caller's check of a task said, for the result; ``""`` = it did not run."""
        if not (o.task.check and (check := self.own_check(o.task))):
            return {}

        def word(ok: bool) -> str:
            return "green" if ok else "red"

        was = self.looked.get(o.task.id)
        rows = o.results[-1]["checks"] if o.results else []
        after = next((word(r["status"] == "pass") for r in rows if r["command"] == check.shown), "")
        before = word(was.ok) if was else ""
        after = before if o.already_green else after
        return {"command": o.task.check.command, "before": before, "after": after}

    # -- split ---------------------------------------------------------------------------
    def split(self) -> list[Task]:
        if self.ladder.tasks is not None:  # their dependencies are the caller's word
            self.planned_by = {"level": "caller", "model": "", "route": "", "why": ""}
            return [replace(t, depends_on=list(t.depends_on)) for t in self.ladder.tasks]
        if self.meter.remaining() <= 0:
            self.planned_by = {"level": "none", "model": "", "route": "", "why": self.meter.reason}
            return [single_task(self.job)]
        closed = ""
        if self.protected:
            closed = f"\n\nNo task can change these files, so give none that would: {', '.join(self.protected[:60])}."
        for e in self.generators.all if self.generators else ():
            when = "llm-gate runs it after each task that changes what it reads"
            how = when if e.gen.approved else "it does not run here"
            closed += (
                f"\n\nOnly the command `{e.gen.command}` writes these files, and {how}: "
                f"{e.gen.folders}. Give no task that would change one by hand."
            )
        req = Request(
            "split",
            self.job + closed,
            self.wt.path,
            checks=self.before,
            model=self.ccfg.level3_model,
            outline=self.outline(),
            max_tasks=self.cfg.max_tasks,
        )
        tasks, why = self.split_cloud(req) if self.may_ask() else (None, self.cloud_cut()["why"])
        if tasks is None:
            tasks, why = self.split_local(req, why)
        if tasks is None:
            self.planned_by = {"level": "none", "model": "", "route": "", "why": why}
            tasks = [single_task(self.job)]
        elif len(tasks) == 1:  # small: the job as it was given
            tasks = [single_task(self.job, tasks[0])]
        return self.mend_first(add_needs(tasks, self.ladder.needs))

    def closed_in(self, t: Task) -> list[str]:
        """The protected files that a task of a planner says it changes."""
        root, out = self.wt.path, []
        for n in ordered_files(t):
            p = Path(os.path.normpath(root / n))
            if "/" not in n and not p.exists():
                continue  # a name without its folder, not a file at the top
            if p.is_relative_to(root) and any(path_matches(g, p, root) for g in self.protected):
                out.append(n)
        return out

    def usable(self, raw: list[dict[str, Any]], *, last: bool) -> list[Task]:
        """A planner's list (:func:`parse_tasks`), without orders to change protected files:
        no worker could carry them out. The first such list goes back. Of the ``last`` one
        the tasks that would change nothing else are left out."""
        tasks = parse_tasks(raw, self.cfg.max_tasks)
        closed = {t.id: hit for t in tasks if (hit := self.closed_in(t))}
        if closed and not last:
            listed = "; ".join(f"task {i} changes {', '.join(n[:3])}" for i, n in closed.items())
            raise ValueError(f"no task can change protected files, but {listed}")
        # A single task gets the whole job, whatever the planner wrote in it.
        left = left_out(self.ladder.must, tasks) if len(tasks) > 1 else []
        if left and not last:
            listed = "; ".join(f"{t.title} ({', '.join(t.files)})" for t in left)
            raise ValueError(
                f"no task makes these changes, which the job asks for: {listed}. Nobody else makes "
                "them: give each to a task that names its files"
            )
        for t in [t for t in tasks if t.id in closed]:
            bad = closed[t.id]
            t.files, only = [f for f in t.files if f not in bad], bool(t.files)
            if t.files or not only:
                continue
            tasks.remove(t)
            for o in tasks:
                if t.id in o.depends_on:
                    rest = [d for d in (*o.depends_on, *t.depends_on) if d != t.id]
                    o.depends_on = list(dict.fromkeys(rest))
            self.notices.append(
                f"the planner's task {t.id} ({t.title}) was left out: it changes only files that "
                f"no task can change ({', '.join(bad[:5])})"
            )
        if not tasks:
            raise ValueError("every task would change only protected files")
        for t in left:
            self.notices.append(f"the plan left out {t.title}: llm-gate added a task for it")
            behind = [o.id for o in tasks]
            tasks.append(replace(t, id=_free(t.id, behind), depends_on=behind))
        return tasks

    def mend_first(self, tasks: list[Task]) -> list[Task]:
        """A planner is told to put the repair of red checks into its first task."""
        if not all_pass(self.before):  # nothing else can pass its checks before this one
            for t in tasks[1:]:
                if tasks[0].id not in t.depends_on:
                    t.depends_on.append(tasks[0].id)
        return tasks

    def outline(self) -> str:
        r = git(self.wt.path, "ls-files", "-co", "--exclude-standard", check=False)
        names = [n for n in r.stdout.splitlines() if n not in self.wt.linked]
        n = self.cfg.outline_files
        more = [f"… and {len(names) - n} more"] if len(names) > n else []
        return "\n".join(names[:n] + more)

    def split_cloud(self, req: Request) -> tuple[list[Task] | None, str]:
        why = ""
        for last in (False, True):
            v = self.ask(replace(req, trail=[why] if why else []))
            if v.outcome != "split":
                return None, f"{v.outcome}: {v.detail}"[:400]
            try:
                tasks = self.usable(v.tasks, last=last)
            except ValueError as exc:
                why = f"your last task list could not be used: {exc}"
                continue
            self.planned_by = {"level": "3", "model": v.model, "route": v.route, "why": ""}
            return tasks, ""
        return None, why

    def split_local(self, req: Request, why: str) -> tuple[list[Task] | None, str]:
        """The deep local model (else the fast one) splits the job, read-only.
        It sees no private passages: a task's text may reach a supervisor."""
        worker = replace(
            self.worker,
            allow=(),
            deny=(*self.worker.deny, "write:**", "bash:*"),
            knowledge_private=False,
            links=self.wt.targets,
            project=self.project,
            privacy=self.privacy[0],
        )
        levels = [("1b", self.ccfg.deep_model), ("1", self.ccfg.fast_model)]
        problem = "no local model answers"
        for level, model in levels:
            if not model or (self.served is not None and model not in self.served):
                continue
            session: str | None = None
            prompt = build_prompt(req, max_chars=_LOCAL_SPLIT_CHARS)
            for last in (False, True):
                limit = max(30.0, min(self.ccfg.worker_max_time_s, self.meter.left()))
                try:
                    with gpu_round(self.ladder.slot, self.meter.deadline):
                        wr = worker.run(
                            self.wt.path,
                            prompt,
                            model,
                            resume=session,
                            max_steps=self.ccfg.worker_max_steps,
                            max_time=limit,
                        )
                except SlotBusy as exc:
                    return None, f"{why}; local planner: {exc}"
                self.refused += wr.refused
                self.trace.hop(
                    level=level,
                    role="split",
                    model=wr.model,
                    tokens_in=wr.tokens_in,
                    tokens_out=wr.tokens_out,
                    verdict="unavailable" if wr.unavailable else wr.stop_reason,
                    seconds=wr.seconds,
                    detail=(wr.error or wr.final)[:400],
                    **({"gate_wait_s": wr.gate_wait_s} if wr.gate_wait_s else {}),
                )
                if wr.gate_away:
                    raise GateAway(wr.error)
                if wr.unavailable:
                    break
                session = wr.session or session
                try:
                    v = verdict_from(find_verdict_json(wr.final) or {}, "split")
                    if v.outcome != "split":
                        raise ValueError("no JSON object with verdict 'split' and tasks")
                    tasks = self.usable(v.tasks, last=last)
                except ValueError as exc:
                    problem = str(exc)
                    prompt = (
                        f"Your answer could not be used: {exc}. Answer again with the one JSON "
                        "object in the shape asked for, and nothing else."
                    )
                    continue
                self.planned_by = {"level": level, "model": wr.model, "route": "local", "why": why}
                return tasks, ""
            if session:
                break  # it answered, twice not usably: do the job as one task
        return None, f"{why}; local planner: {problem}"

    # -- tasks ---------------------------------------------------------------------------
    def run_tasks(self, tasks: list[Task]) -> None:
        """Run ``tasks`` in waves; every one of them ends up in ``outcomes``."""
        pending = list(tasks)
        while pending:
            status = {o.task.id: o.status for o in self.outcomes}
            for t in list(pending):
                # (what waits for a dropped task was kept from starting by the time)
                if bad := [
                    d for d in t.depends_on if status.get(d) in ("failed", "skipped", OWNER)
                ]:
                    status[t.id] = "skipped"
                    why = f"needs {', '.join(bad)}"
                    if self.held.issuperset(bad):
                        self.held.add(t.id)
                        why += ", which waits for the owner"
                    self.settle(_Outcome(t, "skipped", why))
                    pending.remove(t)
            if not pending:
                break  # the last ones waited for a task that failed
            wave = self.next_wave(pending)
            if self.meter.remaining() <= 0:
                for t in pending:
                    self.not_started.append(t.id)
                    self.settle(_Outcome(t, "skipped", f"not started: {self.meter.reason}"))
                return
            self.running = wave
            if len(wave) > 1:
                with ThreadPoolExecutor(len(wave)) as pool:
                    futures = [pool.submit(self.attempt, t) for t in wave]
                    try:
                        results = [f.result() for f in futures]
                    except BaseException as exc:
                        # Ctrl-C reaches this thread only: end the work of the others.
                        self.halt(f"stopped: {exc or type(exc).__name__}")
                        with all_stopped():
                            pool.shutdown(cancel_futures=True)
                        raise
            else:
                results = [self.attempt(t) for t in wave]
            moved = False
            for t, attempt in zip(wave, results, strict=True):
                outcome = self.integrate(t, attempt, moved)
                moved = moved or outcome.status == "ok"
                self.settle(outcome)
                pending.remove(t)

    def next_wave(self, pending: list[Task]) -> list[Task]:
        """The tasks to run now. Of the caller's own, one that names no files
        runs alone (nobody said that it keeps out of the others' way), and so
        does the first one while the checks are red (it may be the repair)."""
        waiting = {t.id for t in pending}
        ready = [t for t in pending if waiting.isdisjoint(t.depends_on)]
        if self.generators and self.generators.active:
            return ready[:1]  # two changes of what a generator reads never fit together
        if self.ladder.tasks is not None:
            mending = pending[0] is self.tasks[0] and not all_pass(self.broken)
            if mending or not ready[0].files:
                return ready[:1]
            ready = list(takewhile(lambda t: t.files, ready))
        return ready[: self.cfg.parallel]

    def halt(self, reason: str) -> None:
        """Every limit of the run is reached now."""
        self.meter.stop(reason)
        self.alarm.ring()
        if self.ladder.slot is not None:
            self.ladder.slot.give_up(reason)

    def interrupted(self, why: str) -> LadderResult:
        """The result of a run that was stopped: what is integrated so far, not
        checked as a whole."""
        self.halt(why)
        settled = {o.task.id for o in self.outcomes}
        for t in self.tasks:
            if t.id in settled:
                continue
            if t in self.running:
                self.settle(_Outcome(t, "dropped", f"stopped: {why}"))
            else:
                self.not_started.append(t.id)
                self.settle(_Outcome(t, "skipped", f"not started: {why}"))
        self.final_checks = "unknown"
        cut = {
            "kind": "interrupted",
            "why": why,
            "not_started": self.not_started,
            "dropped": self.dropped,
        }
        return self.finish("interrupted", "interrupted", why, cut)

    def settle(self, o: _Outcome) -> None:
        if o.status == "dropped":
            self.dropped.append(o.task.id)
        elif o.status == "ok" and self.ladder.branch:
            o.tree = snapshot(self.wt.path, exclude=self.wt.linked)
        elif o.status == OWNER:
            self.held.add(o.task.id)
        nothing = [{**f.named(), "given_lines": ""} for f in o.task.focus]
        o.focus = self.given.get(o.task.id, nothing)
        o.stat, o.check = self.stat(o), self.check_row(o)
        self.outcomes.append(o)
        self.trail.append(
            f"task {o.task.id} ({o.task.title}): {o.status}" + (f"; {o.error}" if o.error else "")
        )
        d = o.as_dict()
        self.trace.write(
            {
                "type": "task",
                **{
                    k: d[k]
                    for k in ("id", "title", "size", "status", "error", "started_at_level")
                    + ("chain_end", "worker_end", "no_change_reason", "no_change_class", "cascades")
                },
            }
        )

    def clock(self) -> float:
        """The cascade's clock. Past the deadline it runs ahead by more than the
        grace, so that a cascade ends before its next round (the ``wall_s`` in
        the trace of such a cascade is too long by as much)."""
        now = time.monotonic()
        return now if now < self.meter.deadline else now + self.cfg.deadline_grace_s + 1.0

    def attempt(self, task: Task, note: str = "") -> _Attempt:
        """One cascade for ``task`` from the integration state. Its local
        rounds run under the ladder's GPU slot, when there is one."""
        links = self.links_at_risk()
        before = marks(links)  # its own check may write there too
        if (early := self.look_before(task)) is not None:
            return replace(early, links=changed(before, marks(links)))
        done = [o.task for o in self.outcomes if o.status in DONE]
        level = task.start_level or (
            "1b" if self.cfg.large_starts_deep and task.size == "large" else "1"
        )
        if task is self.tasks[0] and not all_pass(self.broken):  # it is the repair
            red = f"These checks fail before any work:\n\n{failure_report(self.broken)}"
            note = f"{red}\n\n{note}" if note else red
        if was := self.looked.get(task.id):
            red = (
                "This command says whether the task is done. It failed before any work and has to "
                f"pass at the end, beside the project's checks:\n\n{failure_report([was])}"
            )
            note = f"{red}\n\n{note}" if note else red
        if most := self.size_words():
            keep = f"Keep the change small: it is taken only with {most} (added and removed)."
            if self.generators and self.generators.active:
                keep += " What a generator writes does not count."
            note = f"{keep}\n\n{note}" if note else keep
        if self.wants_proof(task):
            note = f"{_REPRODUCE}\n\n{note}" if note else _REPRODUCE
        if task.may_change_tests:
            note = f"{blocking.MAY_CHANGE}\n\n{note}" if note else blocking.MAY_CHANGE
        elif self.guards_tests(task):
            note = f"{blocking.GUARDED}\n\n{note}" if note else blocking.GUARDED
        if grow := self.rules.append_only:
            these = (
                "To these files, except to tests," if task.may_change_tests else "To these files"
            )
            keep = (
                f"{these} you may only add: new files and new lines. Do not delete one, and "
                f"do not remove or alter a line that is there: {', '.join(grow)}."
            )
            if task.from_review and (own := self.grown()):
                keep += (
                    " But what this run itself added to them you may alter and delete where the "
                    f"reviewer asks for it, and only that: {', '.join(own)}. The lines that were "
                    "there before the run stay. The whole change is reviewed again."
                )
            note = f"{keep}\n\n{note}" if note else keep
        if globs := self.rules.owner_review:
            keep = (
                "Only the owner may accept a change to these files, so change one only when the "
                f"task cannot be done without it: {', '.join(globs)}."
            )
            note = f"{keep}\n\n{note}" if note else keep
        if protected := self.protected:
            keep = f"Do not change, add or delete these files: {', '.join(protected)}."
            note = f"{keep}\n\n{note}" if note else keep
        if self.generators and (keep := self.generators.told()):
            note = f"{keep}\n\n{note}" if note else keep
        made = self.generators.for_task() if self.generators else None
        found: list[dict[str, Any]] = []

        def blocked(wt: Worktree, final: str, results: list[CheckResult]) -> str:
            final = redact(without_values(final, [self.s.token, *known_values()]))
            found[:] = blocking.blocked_by(
                wt.path, wt.base_tree, final, results, lambda n: self.closed_test(n, task)
            )
            if task.from_review:  # a test that this run added is open to it
                base = self.wt.base_tree
                found[:] = [
                    c for c in found if blocking.had(self.wt.path, base, c["file"], c["test"])
                ]
            return blocking.in_words(found) if found else ""

        cascade = Cascade(
            self.wt.path,
            replace(
                self.ccfg,
                max_time_s=max(1.0, min(self.ccfg.max_time_s, self.meter.left())),
                checks_baseline=False,
                review_enabled=False,  # the whole change is reviewed at the end
            ),
            worker=self.closed_worker(),
            settings=self.s,
            local_only=self.ladder.local_only,
            plan=False,
            supervisors={"2": self.supervisors("2")},
            trace_dir=self.ladder.trace_dir,
            worktree_link=self.link,
            parent=self.parent(task.id, self.asked(task)),
            start_level=level,
            clock=self.clock,
            slot=self.ladder.slot,
            climb_unchanged=self.ladder.climb_unchanged,
            # A task with a check of its own: when that is green, it says that all is well.
            climb_no_change=self.cfg.climb_no_change and not task.checks,
            tidy=self.ladder.tidy,
            gives_up=self.ladder.gives_up,
            contradicts=self.ladder.contradicts,
            objects=self.ladder.objects,
            blocked=blocked if self.hears_claims() else None,
            generators=made,
            say=self.ladder.say,
        )
        focus = self.show_focus(task) if task.focus else ""
        res: dict[str, Any] | None = None
        error = ""
        try:
            res = cascade.run(task_prompt(task, self.tasks, self.job, done, note, focus)).data
        except (SetupError, OSError, ValueError, WorkspaceError, subprocess.SubprocessError) as exc:
            error = f"{type(exc).__name__}: {exc}"[:400]
        late = self.out_of_time(res)
        return _Attempt(res, error, late, found, links=changed(before, marks(links)), made=made)

    def links_at_risk(self) -> dict[str, Path]:
        """The linked folders that a program of a task could write into. The sandbox of the
        workers has them read-only, but Claude runs the checks outside it at level 2."""
        claude = self.ccfg.level2_edit and self.may_ask()
        return {} if self.policy.box is not None and not claude else self.wt.targets

    def show_focus(self, task: Task) -> str:
        """The code that ``task`` is about, from the state that it starts from."""
        text, self.given[task.id] = show_focus(
            task.focus,
            lambda name: plainfile.read_text(self.wt.path, name, errors="replace"),
            self.cfg.focus_chars,
            {_plain(f["path"]) for o in self.outcomes if o.status == "ok" for f in o.files},
        )
        return text

    # -- existing tests that stand in the way --------------------------------------------
    def hears_claims(self) -> bool:
        """``llm-gate new`` and ``add``, which protect files of their own, have a judge for what
        a worker says about a test."""
        return not self.ladder.protected and self.ladder.gives_up is None

    def closed_test(self, name: str, task: Task) -> bool:
        """Do the project's rules keep ``task`` from changing this test file?"""
        root = self.wt.path
        globs = self.rules.never
        own = bool(task.from_review) and name not in self.old_files
        if not task.may_change_tests and not own:
            globs = (*globs, *self.rules.append_only)
        return is_test_file(name) and any(path_matches(g, root / name, root) for g in globs)

    def guards_tests(self, task: Task) -> bool:
        if not self.hears_claims() or self.rules == Rules():
            return False
        return any(self.closed_test(n, task) for n in blocking.files_now(self.wt.path))

    def refused_for_tests(self, o: _Outcome) -> list[dict[str, Any]]:
        """The existing tests that a change which breaks the rules did alter, and that its
        worker calls wrong. The checks ran on the altered ones, so nobody saw them fail."""
        if not self.hears_claims():
            return []
        added = {_plain(f["path"]) for f in o.files if f["change"] == "added"}

        def altered(name: str) -> bool:
            own = [f for f in o.files if _plain(f["path"]) == name]
            return bool(own and self.broken_rules(own, o.diff, o.task))

        before = set(blocking.files_now(self.wt.path))
        return blocking.claims(o.results[-1]["final"], before, added, altered)

    def out_of_time(self, res: dict[str, Any] | None) -> bool:
        """Did the time limit end this cascade, rather than the work itself?"""
        if self.meter.left() <= 0:
            return True
        if self.meter.remaining() > 0 or res is None or res["status"] in DONE:
            return False
        cut = res["chain_end"]["cut"] or {}
        return cut.get("kind") in ("time", "slot") or self.meter.reason in cut.get("why", "")

    def integrate(self, task: Task, a: _Attempt, moved: bool) -> _Outcome:
        """Take a task's change into the integration worktree. One that does
        not fit (``moved``: another task of its wave went first) is done again
        from the current state."""
        o = _Outcome(task)
        repairs = 0
        while True:
            res = a.result
            wrote = f"files changed in {', '.join(a.links)}" if a.links else ""
            if wrote:
                self.notices.append(
                    f"{wrote} while task {task.id} ran: these are the project's own installed "
                    "folders, which its worktree only links to. Nothing was put back: if it was "
                    "not you, install or build them again"
                )
            if a.already_green:
                o.status, o.already_green = "no_change", True
                return o
            if res is None:
                o.status, o.error = "dropped" if a.late else "failed", a.error
                return o
            o.results.append(res)
            self.tuned = self.tuned or bool(res["privacy"].get("private_weights"))
            for n in res["notices"]:
                if n not in self.notices:
                    self.notices.append(n)
            o.diff, o.files = res["diff"], res["files_changed"]
            o.own_lines = []
            foreign = self.look_at_generated(o, a.made)
            if a.late:
                o.status, o.error = "dropped", f"stopped: {self.meter.reason}"
                return o
            if wrote:  # its checks ran with other packages than the project had
                o.status, o.links = "failed", a.links
                o.error = f"{wrote}: the project's own, which a task may not change"
                return o
            if res["status"] not in DONE:
                o.status, o.error = "failed", res["error"] or res["stop_reason"]
                o.blocked_by = a.blocked_by
                o.no_generator = a.made is not None and a.made.failed
                return o
            if res.get("no_change_reason") == "ran_out":
                # Nobody said that nothing has to change: what needs this task has to wait.
                o.status, o.error = "failed", res["error"]
                return o
            if o.refused == "too_big" and not o.diff.strip():
                o.status, o.too_big = "failed", True
                o.error = "the change was too big, and the next try changed nothing"
                return o
            if any(f"{_plain(f['path'])}/".startswith(".llm-gate/") for f in o.files):
                o.status = "failed"
                o.error = "the change touches .llm-gate/ (the project's checks and permissions)"
                return o
            touched = self.broken_rules(o.files, o.diff, task) or foreign or self.emptied(o)
            if self.ladder.refuses and o.diff.strip():
                touched = touched or self.ladder.refuses(o.diff, o.files)
            if touched and (tests := self.refused_for_tests(o)):
                o.status, o.error, o.blocked_by = "failed", blocking.in_words(tests), tests
                return o
            o.own_lines = [] if touched else self.own_taken(o)
            big = "" if touched else self.over_size(o)
            unproved = "" if touched or big else self.unproved(o)
            mine = [] if touched or big or unproved else self.for_owner(o.files)
            problem = touched or big or unproved
            problem = problem or (self.keep(o) if mine else self.take(o.diff, moved, task))
            if mine and not problem:
                quoted = "".join(
                    f'; {PROTECTED_FILE} says owner_review: "{g}"'
                    for g in self.rules.owner_review
                    if self.matching([g], mine)
                )
                o.status, o.owner_files = OWNER, mine
                o.error = f"{', '.join(mine)}: only the owner may accept this change{quoted}"
                return o
            if not problem:
                o.status = res["status"]
                return o
            over = self.meter.remaining() <= 0
            twice = bool(big) and o.refused == "too_big"
            old_lines = bool(task.from_review) and touched.startswith(_ONLY_ADD)
            if repairs >= self.cfg.max_repairs or over or twice:
                could = (repairs < self.cfg.max_repairs and not twice) or self.meter.left() <= 0
                o.status = "dropped" if over and could and not touched else "failed"
                o.too_big = bool(big) and o.status == "failed"
                o.old_lines = old_lines
                lead = "" if touched or big else "the change does not fit the other tasks': "
                o.error = f"{lead}{problem}"[:600]
                if unproved:
                    self.end_unproved(o)
                return o
            repairs += 1
            o.refused = "tests_red" if problem.startswith(_RED_TOGETHER) else "other"
            if old_lines:
                o.refused = _OLD_LINES
            if unproved:
                o.refused = "not_reproduced"
            if big:
                o.refused = "too_big"
                problem += (
                    ". Do the task again with a smaller change: only what it asks for, and no "
                    "clean-up, renaming or new layout beside it."
                )
            note = (
                "This task was done once already, but the change was not taken: "
                if touched or big or unproved
                else "This task was done once already, but other tasks changed the project in "
                "the meantime and the change does not fit any more:\n"
            ) + (
                f"{problem[:4000]}\n\nThe earlier "
                f"change, for reference (it is NOT applied here):\n{o.own[0][:12000]}"
            )
            a = self.attempt(task, note)
            moved = False

    # -- what the generators of the project wrote ------------------------------------------
    def look_at_generated(self, o: _Outcome, made: TaskGenerators | None) -> str:
        """Tell what was written by hand from what was generated. Why the change is not taken:
        a file of a generator, or its script, is not as llm-gate itself left it; ``""`` = all
        are."""
        o.by_hand = None
        if self.generators is None or made is None:
            return ""
        o.generators = made.rows(self.wt.path)
        if not o.diff.strip() or (trees := self.trees(o.diff)) is None:
            return ""  # take() says that it does not apply
        before, after = trees
        root = self.wt.path
        o.by_hand = tree_diff(root, before, self.generators.by_hand(root, before, after))
        if not (names := made.foreign(root, after)):
            return ""
        return (
            f"it changes files that only a generator of the project writes, or its script: "
            f"{', '.join(names[:5])}"
        )

    def for_review(
        self, diff: str, files: list[dict[str, str]]
    ) -> tuple[str, str, list[dict[str, str]]]:
        """The whole change for a reviewer, and what was written by hand of it: diff and files."""
        if self.generators is None:
            return diff, diff, files
        root, before, after = self.wt.path, self.wt.base_tree, self.wt.tree()
        own = tree_diff(root, before, self.generators.by_hand(root, before, after))
        shown, _ = self.generators.shown(root, before, after)
        return shown, *own

    # -- the size of a change -------------------------------------------------------------
    def stat(self, o: _Outcome) -> dict[str, int]:
        """The files and lines of the last change, but for generated ones; a binary file has no
        lines."""
        added = removed = 0
        diff, files = o.own
        if diff.strip():
            whole = diff.patch if isinstance(diff, Diff) else diff
            # What git cannot read here is not taken either: take() applies it the same way.
            r = run_git(self.wt.path, ["apply", "--numstat", "-"], stdin=whole.encode("utf-8"))
            for row in r.stdout.splitlines():
                plus, minus, _ = row.split(b"\t", 2)
                added += int(plus) if plus.isdigit() else 0
                removed += int(minus) if minus.isdigit() else 0
        return {"files": len(files), "added": added, "removed": removed}

    def limits(self) -> dict[str, int]:
        most = {"files": self.cfg.max_task_files, "lines": self.cfg.max_task_lines}
        return {k: n for k, n in most.items() if n is not None}

    def size_words(self) -> str:
        return " and ".join(f"at most {n} changed {k}" for k, n in self.limits().items())

    def over_size(self, o: _Outcome) -> str:
        """Which limit the change of a task is over; ``""`` = none."""
        if not (limits := self.limits()):
            return ""
        stat = self.stat(o)
        size = {"files": stat["files"], "lines": stat["added"] + stat["removed"]}
        over = [f"{size[k]} {k}, at most {n} are allowed" for k, n in limits.items() if size[k] > n]
        return f"the change is too big: {'; '.join(over)}" if over else ""

    # -- what only the owner may accept ---------------------------------------------------
    def matching(self, globs: Iterable[str], names: Iterable[str]) -> list[str]:
        root, globs = self.wt.path, tuple(globs)
        return [n for n in names if any(path_matches(g, root / n, root) for g in globs)]

    def for_owner(self, files: list[dict[str, str]]) -> list[str]:
        return self.matching(self.rules.owner_review, [_plain(f["path"]) for f in files])

    def keep(self, o: _Outcome) -> str:
        """In the place of :meth:`take`: the change never touches the integration worktree,
        so that nothing after it, not even an interrupted run, can carry it on."""
        if (trees := self.trees(o.diff)) is None:
            return "the change does not apply to the project with the other tasks' changes"
        o.owner_tree = trees[1]
        return ""

    def waits(self, cut: dict[str, Any] | None) -> tuple[str, str, str, dict[str, Any]]:
        """The end of a ladder in which all is well but for what only the owner may accept."""
        listed = "; ".join(
            f"task {o.task.id} ({', '.join(o.owner_files)})" for o in self.outcomes if o.owner_files
        )
        why = f"the owner must look at the change of {listed}"
        return OWNER, "a change waits for the owner", why, cut or {"kind": OWNER, "why": why}

    # -- the proof of a repair -----------------------------------------------------------
    def wants_proof(self, task: Task) -> bool:
        """A task with a check of its own is judged by that one."""
        if task.reproduce is not None:
            return task.reproduce
        return self.cfg.reproduce and not task.checks

    def still_to_prove(self, task: Task) -> bool:
        """Must the whole change, with what ``task`` made of it for a reviewer, still show
        the fault? Only when it is the work of one proved task: on the code before all of them
        the new tests of several may not even start."""
        made = [o for o in self.outcomes if o.status == "ok" and not o.task.from_review]
        proof = made[0].proof if len(made) == 1 else None
        return bool(task.from_review) and proof is not None and proof.status == "proved"

    def emptied(self, o: _Outcome) -> str:
        """A local reviewer may be wrong: its objections do not undo all of the work."""
        if o.task.from_review != "local" or not o.diff.strip():
            return ""
        trees = self.trees(o.diff)
        return "it takes the whole change back" if trees and trees[1] == self.wt.base_tree else ""

    def unproved(self, o: _Outcome) -> str:
        """Why the change of a task that mends a fault is not taken: no new test of it fails
        on the code as it is without it. ``""`` = it is taken, also when that cannot be told."""
        whole = self.still_to_prove(o.task)
        if not (whole or self.wants_proof(o.task)) or not o.diff.strip():
            return ""
        if (trees := self.trees(o.diff)) is None:
            return ""  # it does not apply: take() says so
        if whole:
            trees = (self.wt.base_tree, trees[1])
        checks = self.asked(o.task)
        judged = self.tasks if whole else [o.task]
        red_anyhow = {c.key for t in judged if (c := self.own_check(t))}
        limit = sum(c.timeout_s for c in checks)
        more: dict[str, Any] = {}
        if (made := self.generators) is not None:
            limit += made.setup.timeout_s * len(made.active)
            more["generated"] = lambda name: made.whose(name) is not None
            more["prepare"] = lambda wt, until: made.again(wt, trees[0], until, self.trace)
        limit = min(self.meter.left(), limit)
        if checks and limit <= 0:
            proof = Proof("error", error="no time was left for it")
        else:
            root = self.wt.path
            proof = prove(
                root,
                *trees,
                checks,
                self.policy,
                links=self.link,
                timeout_s=limit,
                red_anyhow=red_anyhow,
                **more,
            )
        o.proof = proof
        self.trace.hop(
            level="0",
            role="proof",
            verdict=proof.status,
            seconds=proof.seconds,
            detail=f"{o.task.id}: {', '.join(proof.tests or proof.new_tests)}"[:400],
        )
        if proof.status == "error":
            why = " ".join(proof.error.split())[:400]
            self.notices.append(
                f"task {o.task.id}: whether a new test shows the fault could not be looked at, so "
                f"its change was not held back for that: {why}"
            )
        if proof.status not in _UNPROVED:
            return ""
        files = ", ".join(proof.new_tests[:5])
        return _UNPROVED[proof.status].format(files=files) + _OR_NOTHING

    def end_unproved(self, o: _Outcome) -> None:
        """The last change of a task was not proved. When only tests were written, and they
        find nothing wrong, the complaint was not true: that is no failure."""
        assert o.proof is not None
        o.error = f"the change is not proved: {o.proof.status}"
        if o.status == "dropped":  # there was no time for another try
            return
        o.unproved = True
        # (a check of the task's own that was red does say that something was wrong)
        only_tests = all(is_test_file(_plain(f["path"])) for f in o.own[1]) and not o.task.check
        if not o.task.from_review and only_tests and o.proof.status in ("not_red", "no_new_tests"):
            o.status, o.diff, o.files, o.by_hand = "no_change", "", [], None
            o.error = "nothing was reproduced: only tests were written, and they show no fault"

    def broken_rules(self, files: list[dict[str, str]], diff: str, task: Task) -> str:
        """The rules about files that a change of ``task`` breaks, however it was made;
        ``""`` when it keeps them all."""
        names = [_plain(f["path"]) for f in files]

        def matching(globs: Iterable[str]) -> list[str]:
            return self.matching(globs, names)

        out = []
        if hit := matching(self.protected):
            quoted = "".join(
                f'; {PROTECTED_FILE} says never: "{g}"' for g in self.rules.never if matching([g])
            )
            quoted += "".join(f"; {who}" for g, who in self.ladder.owners.items() if matching([g]))
            out.append(f"it changes protected files: {', '.join(hit)}{quoted}")
        grown = matching(self.rules.append_only)
        if task.may_change_tests:
            grown = [n for n in grown if not is_test_file(n)]
        if bad := self.taken(grown, diff, task):
            quoted = "".join(
                f'; {PROTECTED_FILE} says append_only: "{g}"'
                for g in self.rules.append_only
                if not set(matching([g])).isdisjoint(bad)
            )
            out.append(f"{_ONLY_ADD}: {', '.join(bad)}{quoted}")
        return "; ".join(out)

    def taken(self, names: Collection[str], diff: str, task: Task) -> list[str]:
        """Which of these ``append_only`` files lose something through ``diff`` that ``task`` may
        not take. What a task of this ladder added is open to one that a review asked for; each
        line of the state that the ladder began with is not."""
        lost = self.not_only_added(set(names), diff) if names else []
        if lost and task.from_review:
            # (both: an earlier task with `may_change_tests` may have altered old lines)
            lost = self.not_only_added(set(lost), diff, self.wt.base_tree)
        return lost

    def own_taken(self, o: _Outcome) -> list[str]:
        """Where a change that a review asked for, and that keeps the rules, alters or deletes
        what this ladder added to ``append_only`` files."""
        if not o.task.from_review or not o.diff.strip():
            return []
        names = self.matching(self.rules.append_only, [_plain(f["path"]) for f in o.files])
        return self.not_only_added(set(names), o.diff) if names else []

    def grown(self) -> list[str]:
        """The ``append_only`` files that the ladder has added, or added lines to, in words."""
        root = self.wt.path
        now = snapshot(root, exclude=self.wt.linked)
        args = ("diff-tree", "-r", "-z", "--no-renames", "--name-only", "--diff-filter=AM")
        names = git(root, *args, self.wt.base_tree, now).stdout.split("\0")
        return [
            f"{n} ({'only the lines that it added' if n in self.old_files else 'the whole file'})"
            for n in self.matching(self.rules.append_only, [n for n in names if n])
        ]

    def trees(self, diff: str) -> tuple[str, str] | None:
        """The integration state without and with ``diff``; ``None`` = it does not apply."""
        root = self.wt.path
        before = snapshot(root, exclude=self.wt.linked)
        with tempfile.TemporaryDirectory(prefix="llm-gate-index-") as td:
            env = {"GIT_INDEX_FILE": str(Path(td) / "index")}
            git(root, "read-tree", before, env=env)
            whole = diff.patch if isinstance(diff, Diff) else diff
            args = ["apply", "--cached", "--whitespace=nowarn", "-"]
            r = run_git(root, args, env=env, stdin=whole.encode("utf-8"))
            if r.returncode != 0:
                return None
            return before, git(root, "write-tree", env=env).stdout.strip()

    def not_only_added(self, names: set[str], diff: str, since: str = "") -> list[str]:
        """Which of ``names`` lose something through ``diff``: compared as
        trees, before (or ``since``) and after. A diff that does not apply is :meth:`take`'s
        business."""
        root = self.wt.path
        if (trees := self.trees(diff)) is None:
            return []
        before, after = since or trees[0], trees[1]

        def blob(sha: str) -> bytes:
            r = run_git(root, ["cat-file", "blob", sha])
            if r.returncode != 0:
                raise WorkspaceError(f"git cannot read {sha}")
            return r.stdout

        # ":<mode> <mode> <sha> <sha> <status>" NUL path NUL, not quoted
        raw = git(root, "diff-tree", "-r", "-z", "--no-renames", before, after).stdout.split("\0")
        bad = []
        for meta, name in zip(raw[::2], raw[1::2], strict=False):
            old_mode, new_mode, old, new, status = meta.removeprefix(":").split()
            if name not in names or status == "A":
                continue
            same_kind = old_mode[:3] == new_mode[:3] == "100"
            if status == "D" or not same_kind or not _only_adds(blob(old), blob(new)):
                bad.append(name)
        return bad

    def take(self, diff: str, moved: bool, task: Task) -> str:
        """Apply the change of ``task`` to the integration worktree; ``""``, or the
        problem (the worktree is then as it was)."""
        if err := apply_diff(self.wt.path, diff):
            return err
        if not (moved and diff.strip() and self.asked(task)):
            return ""  # the task's own checks ran on exactly this state
        results = self.run_checks("integrate", task=task)
        if all_pass(results):
            return ""
        if err := apply_diff(self.wt.path, diff, reverse=True):
            raise WorkspaceError(f"cannot take a change back out: {err}")
        return f"{_RED_TOGETHER}:\n" + failure_report(results)

    # -- the whole run -------------------------------------------------------------------
    def run(self) -> LadderResult:
        self.alarm.start()
        try:
            return self._run()
        except KeyboardInterrupt as exc:
            if not self.ladder.result_on_interrupt:
                raise
            return self.interrupted(str(exc) or "stopped by a signal")
        finally:
            self.alarm.cancel()

    def _run(self) -> LadderResult:
        self.trace.write(
            {
                "type": "start",
                "kind": "ladder",
                "id": self.trace.id,
                "task": self.job[:200],
                "project": str(self.project),
                "privacy": self.privacy[0],
                "checks": [c.shown for c in self.checks],
                "checks_source": self.checks_source,
                "local_only": self.ladder.local_only,
            }
        )
        try:
            if self.gate_away is not None:
                raise self.gate_away
            self.before = self.run_checks("baseline")
            own = {c.key for t in self.ladder.tasks or [] if (c := self.own_check(t))}
            rows = list(zip(self.checks, self.before, strict=True))
            self.awaited = {c.key for c, r in rows if not r.ok and c.key in own}
            self.broken = [r for c, r in rows if c.key not in self.awaited]
            red = not all_pass(self.broken) and self.meter.remaining() > 0
            if red and not self.ladder.fix_baseline:
                failed = baseline_cut(self.broken)
                self.planned_by["why"] = "the checks fail before any work"
                self.last, self.final_checks = self.before, "fail"
                error = f"{BASELINE_FAILED}: {failed['why']}"
                given, configured = self.ladder.worktree_link, self.s.worktree_link
                if hint := unlinked_hint(self.project, given, configured):
                    self.notices.append(hint)
                    error = f"{error}; {hint}"
                return self.finish("failed", BASELINE_FAILED, error, failed)
            if all_pass(self.broken) and (there := self.red_in_a_task()):
                failed = task_baseline_cut(there)
                self.planned_by["why"] = "the checks fail in the worktree of a task"
                self.before = self.last = there
                self.final_checks = "fail"
                error = f"{BASELINE_FAILED}: {failed['why']}\n{failure_report(there)[-1500:]}"
                return self.finish("failed", BASELINE_FAILED, error, failed)
            if old := self.stale():
                why = (
                    f"before any work {_not_current(old)}. Mend what the output names first; when "
                    "it says that the files are old, run the generator and commit what it writes"
                )
                self.planned_by["why"] = _reason(old)
                self.before = self.last = [*self.before, *old]
                self.final_checks = "fail"
                error = f"{BASELINE_FAILED}: {why}\n{failure_report(old)[-1500:]}"
                failed = {"kind": BASELINE_FAILED, "why": why}
                return self.finish("failed", BASELINE_FAILED, error, failed)
            self.tasks = self.split()
        except GateAway as exc:  # before any task: nothing to do without a local model
            reason, why = "the gate did not answer", str(exc)[:400]
            self.planned_by = {"level": "none", "model": "", "route": "", "why": why}
            gone: dict[str, Any] = {"kind": "gate", "why": why}
            return self.finish("failed", reason, f"{reason}: {why}", gone)
        self.trace.write(
            {
                "type": "split",
                "planned_by": self.planned_by,
                "tasks": [{"id": t.id, "title": t.title, "size": t.size} for t in self.tasks],
            }
        )
        self.run_tasks(self.tasks)
        status, reason, error, cut = self.conclude()
        self.rest = status
        if self.held and status in ("ok", "unreviewed", "no_change"):
            status, reason, error, cut = self.waits(cut)
        return self.finish(status, reason, error, cut)

    def finish(
        self, status: str, reason: str, error: str, cut: dict[str, Any] | None
    ) -> LadderResult:
        """What else can fail the run is looked at before the project gets anything."""
        self.change = self.wt.diff()
        self.rules_changed = self.policy.changed_rules(self.guarded)
        branch = self.write_branch(status)
        if branch is not None:
            self.write_owner_branches(branch)
        return self.result(status, reason, error, cut, branch)

    def write_branch(self, status: str) -> dict[str, Any] | None:
        """The integrated tasks as commits on a branch of the project; its
        working tree, index and current branch are not touched."""
        name = self.ladder.branch
        if not name:
            return None
        taken = [o for o in self.outcomes if o.tree]
        out = branches.report(name, [o.task.id for o in taken], self.final_checks)
        if not taken:
            return out
        if self.rules_changed:
            out["error"] = f"not written: {self.rules_changed}"
            return out
        withheld = ""
        if self.ladder.branch_if_good:
            if status not in ("ok", "unreviewed"):
                out["error"] = f"not written: the ladder ended {status}"
                return out
            if self.wt.moved():
                withheld = branches.MOVED
        steps = [self.step(o, o.tree) for o in taken]
        branches.write(
            self.wt,
            self.snapshot_commit,
            steps,
            out,
            kind="ladder",
            run_id=self.trace.id,
            force=self.ladder.branch_force,
            withheld=withheld,
        )
        if out["error"] and not withheld:
            self.notices.append(f"the branch {name!r} was not written: {out['error']}")
        return out

    def step(self, o: _Outcome, tree: str) -> branches.Step:
        level = o.results[-1]["chain_end"]["level"]
        body = f"Task: {o.task.id}\nStatus: {o.status}\nLevel: {level}\nLadder: {self.trace.id}"
        wrote = [g["id"] for g in o.generators if g["files"]]
        body += "".join(f"\nllm-gate-generator: {gid}" for gid in wrote)
        return branches.Step(o.task.id, tree, o.task.title, body)

    def write_owner_branches(self, main: dict[str, Any]) -> None:
        """Each change that waits for the owner as a branch of its own: one commit after those
        of the tasks that were taken before it."""
        commits = {c["task"]: c["commit"] for c in main["commits"]}
        names: list[str] = []
        onto = ""
        for o in self.outcomes:
            onto = commits.get(o.task.id, onto)
            if not o.owner_tree:
                continue
            tid = re.sub(r"[^A-Za-z0-9_]+", "-", o.task.id).strip("-") or "task"
            names.append(_free(f"{main['name']}-owner-review-{tid}", names))
            checks = "pass" if o.results[-1]["checks"] else "none"
            out = o.owner_branch = branches.report(names[-1], [o.task.id], checks)
            if self.rules_changed or (main["error"] and not main["commit"]):
                out["error"] = main["error"] or f"not written: {self.rules_changed}"
                continue
            if self.ladder.branch_if_good:
                out["error"] = "not written: its run leaves a branch only for a good result"
                continue
            branches.write(
                self.wt,
                self.snapshot_commit,
                [self.step(o, o.owner_tree)],
                out,
                kind="ladder",
                run_id=self.trace.id,
                force=self.ladder.branch_force,
                onto=onto,
            )
            if out["error"]:
                self.notices.append(f"the branch {out['name']!r} was not written: {out['error']}")

    def replan(
        self, title: str, instruction: str, *, review: str = "", further: bool = False
    ) -> bool:
        """One more task from the integration state, when the bounds allow it. ``review``: it is
        for the objections of a reviewer, ``cloud`` or ``local``. ``further``: the caller has
        looked at a bound of its own, so ``max_replans`` does not count."""
        if (self.replans >= self.cfg.max_replans and not further) or self.meter.remaining() <= 0:
            return False
        self.replans += 1
        t = Task(
            f"replan-{self.replans}",
            title,
            instruction,
            start_level="1b" if self.ccfg.changes_to == "deep" else "1",
            reproduce=False,  # it mends the change, no fault of the project
            from_review=review,
        )
        self.tasks = [*self.tasks, t]
        self.run_tasks([t])
        o = self.outcomes[-1]
        if o.status == "ok" and o.own_lines:  # the next reviewer and the reader have to know
            said = f"{t.id}, which a review asked for, altered or deleted lines that this run "
            said += f"itself had added to append_only files: {', '.join(o.own_lines)}"
            self.trail.append(said)
            self.notices.append(said)
        return True

    def conclude(self) -> tuple[str, str, str, dict[str, Any] | None]:
        """Checks and review of the whole change: status, reason, error, cut."""
        again: list[str] = []
        while True:
            try:  # checks that a task added count too
                known = {(c.command, c.cwd) for c in self.checks}
                self.checks += [
                    c for c in discover(self.wt.path)[0] if (c.command, c.cwd) not in known
                ]
            except ChecksError as exc:
                self.final_checks = "unknown"
                return "failed", "the checks cannot be read", str(exc), None
            self.last = self.run_checks("integrate", timed=False)
            self.final_checks = (
                "none" if not self.last else "pass" if all_pass(self.last) else "fail"
            )
            bad = [o for o in self.outcomes if o.status not in DONE and o.task.id not in self.held]
            if bad:
                first = bad[0]
                end = (first.results[-1]["chain_end"] if first.results else None) or {}
                cut = end.get("cut")
                if self.not_started or self.dropped:
                    cut = self.time_cut()
                names = ", ".join(o.task.id for o in bad)
                reason = f"not every task was done: {names}"
                if all(o.old_lines for o in bad):  # the others' work is good as it is
                    reason = f"the review's changes would alter older lines: {names}"
                if self.meter.remaining() > 0 and (old := self.stale(end=True)):
                    self.notices.append(f"with the tasks that were done, {_not_current(old)}")
                return (
                    "failed",
                    reason,
                    f"task {first.task.id} {first.status}: {first.error}",
                    cut,
                )
            diff, files = self.wt.diff()
            # What would mend these waits for the owner: nobody does it a second time.
            held = [c for t in self.tasks if t.id in self.held and (c := self.own_check(t))]
            waits = {c.shown for c in held if c.key in self.awaited}
            due = [r for r in self.last if r.command not in waits]
            if not all_pass(due):
                if self.replan("Make the checks pass", fix_prompt(due)):
                    continue
                error = "the checks fail on the whole change"
                return "failed", error, error, self.time_cut()
            if not diff.strip():
                error = "the checks pass but nothing was changed"
                return "no_change", "nothing was changed", error, None
            if old := self.stale(end=True):  # no worker may write these files, nor the inputs
                why = f"with the change {_not_current(old)}"
                if any(r.status == "fail" for r in old):
                    why += ". Do the `inputs` name all that it reads?"
                self.last, self.final_checks = [*self.last, *old], "fail"
                error = f"{why}\n{failure_report(old)[-1500:]}"
                cut = {"kind": "generator", "why": why}
                return "failed", _reason(old), error, cut
            self.wanted = again + [
                f"task {o.task.id} changed nothing ({o.task.title})"
                for o in self.outcomes
                if o.status == "no_change" and not o.already_green  # that a command says
            ]
            shown, by_hand, files = self.for_review(diff, files)
            if self.ccfg.review_enabled:
                self.wanted += review_triggers(by_hand, files, self.ccfg, rng=self.ladder.rng)
                self.wanted += judge_triggers(by_hand, files)
                self.wanted += [
                    f"the planner calls task {t.id} high-risk"
                    for t in self.tasks
                    if t.risk == "high" and t.id not in self.held
                ]
            if not self.wanted:
                return "ok", "every task done, checks pass", "", None
            if not self.ccfg.review_enabled:
                cut = {"kind": "supervisor", "why": "cascade.review.enabled is false"}
                return "unreviewed", "checks pass; review wanted", "", cut
            if not self.may_ask():
                if reason := self.local_end(shown, files):
                    return "unreviewed", reason, "", self.cloud_cut()
                again = [f"an earlier review asked for: {self.objected}"]
                continue
            if cut := self.time_cut():
                return "unreviewed", "checks pass; review wanted, but the time is over", "", cut
            v, is_cut = self.review(shown, files)
            if v.outcome == "approve":
                if is_cut and v.route == "api":
                    why = "the API reviewer saw only part of the change (it cannot read files)"
                    cut = {"kind": "supervisor", "why": why}
                    return "unreviewed", "checks pass; review incomplete", "", cut
                self.reviewed = True
                return "ok", "approved by the reviewer", "", None
            if v.outcome != "changes":
                kind = "budget" if v.outcome == "budget" else "supervisor"
                cut = self.time_cut() or {"kind": kind, "why": f"{v.outcome}: {v.detail}"[:400]}
                return "unreviewed", "checks pass; review wanted", "", cut
            asked = "; ".join(v.changes)[:500]
            self.trail.append(f"level 3 review asked for: {asked}")
            again = [f"an earlier review asked for: {asked}"]
            asks = changes_prompt(v.changes, "The reviewer")
            if not self.replan("The reviewer's changes", asks, review="cloud"):
                reason = "the reviewer asked for changes"
                cut = self.time_cut() or {
                    "kind": "rounds",
                    "why": f"max_replans {self.cfg.max_replans} used",
                }
                return "failed", reason, f"{reason} that were not made: {asked}", cut
            if self.outcomes[-1].status == OWNER:  # to ask again would bring the same answer
                return "unreviewed", "the reviewer's changes wait for the owner", "", None

    def review_job(self) -> str:
        held = [
            t.title
            for t in self.tasks
            if t.id in self.held and not t.id.startswith("replan-")  # no part of the job
        ]
        left = "This part is not in the change, because the project's owner looks at it alone; "
        left += f"do not ask for it: {', '.join(held)}"
        if self.ladder.tasks is None:
            return f"{self.job}\n\n{left}" if held else self.job
        lead = [self.intent] if self.intent else []
        tasks = [t for t in self.ladder.tasks if t.id not in self.held]
        rows = [f"## {t.title}\n{t.instruction}" for t in tasks]
        return "\n\n".join([*lead, "The tasks:", *rows, *([left] if held else [])])

    def review(self, diff: str, files: list[dict[str, str]]) -> tuple[Verdict, bool]:
        req = Request(
            "review",
            self.review_job(),
            self.wt.path,
            diff,
            self.last,
            list(self.trail),
            self.wanted,
            model=self.ccfg.level3_model,
            rules=self.review_rules,
        )
        is_cut = prompt_is_cut(req)
        if is_cut:
            names = ", ".join(f["path"] for f in files)[:4000]
            req.trail.insert(0, f"the diff below is CUT; read the changed files: {names}")
        v = self.ask(req)
        self.ruled = bool(self.review_rules) and v.outcome in ("approve", "changes")
        return v, is_cut

    # -- the review by a local model -----------------------------------------------------
    @property
    def objected(self) -> str:
        return "; ".join(self.local.get("objections", []))[:500]

    def local_end(self, diff: str, files: list[dict[str, str]]) -> str:
        """A review is wanted and Claude may not be asked: why the ladder ends here, or ``""``:
        the objections of a local reviewer were met, so the change is looked at once more. It
        may be wrong, so what it says fails nothing: the reader decides."""
        not_allowed = "checks pass; review wanted but not allowed"
        if not self.ccfg.review_local:
            return not_allowed
        self.local = self.review_locally(diff, files)
        if not self.local["done"]:
            return not_allowed
        if self.local["verdict"] == "accept":
            return "checks pass; reviewed by a local model"
        self.trail.append(f"the local review asked for: {self.objected}")
        rounds = sum(t.from_review == "local" for t in self.tasks)
        now = _said(self.local["objections"])
        new, self.said = not now <= self.said, self.said | now
        if new and rounds < self.cfg.max_local_review_rounds:
            who = "A reviewer, who saw only the task and the change,"
            asked = changes_prompt(self.local["objections"], who)
            asked += " Where the reviewer is wrong, change nothing and say why."
            if self.ladder.tasks is not None:  # else the job is in the prompt anyhow
                asked += f"\n\nWhat the change is for:\n{self.review_job()}"
            title = "The local reviewer's objections"
            if self.replan(title, asked, review="local", further=rounds > 0):
                o = self.outcomes[-1]
                if o.status in DONE:
                    return ""
                self.notices.append(
                    "what the local reviewer asked for was not done, and the change is as it was "
                    f"before: {o.error}"
                )
        self.notices += [f"the local reviewer objects: {x}" for x in self.local["objections"]]
        return "checks pass; a local model objects to the change"

    def local_question(self, diff: str, files: list[dict[str, str]]) -> str:
        names = [(_plain(f["path"]), f["change"]) for f in files]
        proofs = [o for o in self.outcomes if o.proof and o.status == "ok"]
        mended = [o for o in self.outcomes if o.task.from_review and o.status == "ok"][-1:]
        whole = [o for o in proofs if o.task.from_review][-1:]  # that is of it all
        proofs = whole or proofs
        proof = [
            f"{o.task.title}: {o.proof.status}"
            + (f", these fail there: {', '.join(o.proof.tests)}" if o.proof.tests else "")
            for o in proofs
            if o.proof
        ]
        if proof and mended and proofs[-1] is not mended[0]:
            proof.append("this was looked at before the last correction of the change")
        again = {n for o in self.outcomes if o.status == "ok" for n in o.own_lines}
        prompt = review_text(
            self.review_job(),
            diff,
            tests=[
                f"{n} ({change}{'; altered after an earlier review' if n in again else ''})"
                for n, change in names
                if is_test_file(n)
            ],
            proof=proof,
            said=[
                f"[{o.task.title}]\n{o.results[-1]['final']}"
                for o in self.outcomes
                if o.results and o.task.id not in self.held
            ],
            rules=self.review_rules,
        )
        return redact(prompt)

    def review_locally(self, diff: str, files: list[dict[str, str]]) -> dict[str, Any]:
        """One question to the highest local model that answers, in a conversation of its own,
        without tools and in an empty folder; asked once more after an answer that cannot be
        read."""
        prompt = first = self.local_question(diff, files)
        if len(first) > PROMPT_CHARS:
            return {
                "done": False,
                "why": "the change is too long for one question to a local model",
            }
        worker = replace(
            self.worker,
            allow=(),
            deny=("read:**", "write:**", "bash:*", "web:*"),
            knowledge_private=False,
            memory=False,
            links={},
            project=self.project,
            privacy=self.privacy[0],
            rules=None,
        )
        fast, deep = self.ccfg.fast_model, self.ccfg.deep_model
        why = "no local model answers"
        for level, model in (("1b", deep if deep != fast else ""), ("1", fast)):
            if not model or (self.served is not None and model not in self.served):
                continue
            session, prompt = None, first
            for _ in range(2):
                if self.meter.remaining() <= 0:
                    return {"done": False, "why": self.meter.reason}
                limit = max(1.0, min(self.ccfg.worker_max_time_s, self.meter.left()))
                try:
                    with (
                        gpu_round(self.ladder.slot, self.meter.deadline),
                        tempfile.TemporaryDirectory(prefix="llm-gate-review-") as empty,
                    ):
                        wr = worker.run(
                            Path(empty), prompt, model, resume=session, max_steps=2, max_time=limit
                        )
                except SlotBusy as exc:
                    return {"done": False, "why": str(exc)[:400]}
                self.tuned = self.tuned or wr.private_weights
                found, verdict = None, "unavailable" if wr.unavailable else wr.stop_reason
                detail = wr.error
                if wr.stop_reason in ("done", "empty_reply", "max_steps"):  # it answered
                    try:
                        known = [self.s.token, *known_values()]
                        found = read_review(redact(without_values(wr.final, known)))
                        verdict, detail = found.verdict, "; ".join(found.objections)
                    except ValueError as exc:
                        verdict, detail = "unreadable", str(exc)
                self.trace.hop(
                    level=level,
                    role="review",
                    model=wr.model,
                    tokens_in=wr.tokens_in,
                    tokens_out=wr.tokens_out,
                    verdict=verdict,
                    seconds=wr.seconds,
                    detail=detail[:400],
                    **({"gate_wait_s": wr.gate_wait_s} if wr.gate_wait_s else {}),
                )
                if found is not None:
                    self.ruled = bool(self.review_rules)
                    return {"done": True, "by": "local", "level": level, **asdict(found)}
                if wr.unavailable:
                    why = (wr.error or why)[:400]
                    break
                if verdict != "unreadable":  # its time or context is used up, or the gate is gone
                    return {"done": False, "why": f"the local reviewer: {detail or verdict}"[:400]}
                why = f"the local reviewer's answer cannot be read: {detail}"
                prompt = f"That is not usable: {detail}. Answer with the JSON object only."
                session = wr.session or None
            else:
                return {"done": False, "why": why}  # it answered, twice not usably
        return {"done": False, "why": why}

    def owner_part(self) -> dict[str, Any]:
        """What only the owner may accept; nothing when there is nothing."""
        waiting = [o for o in self.outcomes if o.status == OWNER]
        if not waiting:
            return {}
        part = {
            "tasks": [o.task.id for o in waiting],
            "files": list(dict.fromkeys(f for o in waiting for f in o.owner_files)),
            "skipped": [
                o.task.id for o in self.outcomes if o.task.id in self.held and o not in waiting
            ],
            "rest": self.rest or "interrupted",
        }
        return {OWNER: part}

    def no_change_reason(self, diff: str) -> str:
        said = [str(o.results[-1].get("no_change_reason")) for o in self.outcomes if o.results]
        if diff.strip() or not said:
            return ""
        return "ran_out" if "ran_out" in said else "said_done" if "said_done" in said else ""

    def result(
        self,
        status: str,
        reason: str,
        error: str,
        cut: dict[str, Any] | None,
        branch: dict[str, Any] | None,
    ) -> LadderResult:
        diff, files = self.change
        project_moved: dict[str, str] = {}
        written = [branch, *(o.owner_branch for o in self.outcomes)]
        if moved := self.wt.moved(but=[str(b["name"]) for b in written if b]):
            project_moved = {"why": moved, "status": status}
            status = status if status == "interrupted" else "failed"
            error = "; ".join(x for x in (error, moved) if x)
        if self.rules_changed:
            status = status if status == "interrupted" else "failed"
            error = "; ".join(x for x in (error, self.rules_changed) if x)
        self.notices += [*self.wt.unlinked, *self.wt.notices]
        self.notices += self.generators.notices if self.generators else []
        if self.cloud and self.base.read_outside() and contained.LOCAL_FROM_NOW not in self.notices:
            self.notices.append(contained.LOCAL_FROM_NOW)
        if self.base.fetched() and contained.FETCHED not in self.notices:
            self.notices.append(contained.FETCHED)
        results = [r for o in self.outcomes for r in o.results]
        own = [r for r in read(self.trace.path) if r.get("type") == "hop"]
        by_level = _merge_levels([_by_level(own), *(r["by_level"] for r in results)])
        ends = [str(r["chain_end"]["level"]) for r in results]
        if self.reviewed or any(h["role"] == "review" and h["level"] == "3" for h in own):
            ends.append("3")
        level = max(ends, key=lambda x: LEVELS.index(x) if x in LEVELS else -1, default="0")
        chain_end = {"level": level, "reason": reason, "cut": cut}
        cost = {
            k: round(sum(float(row[k]) for row in by_level.values()), 6)
            for k in ("usd", "usd_notional")
        }
        # Baseline, split, integration and review are the ladder's own hops.
        local = [h for h in own if h.get("route") == "local"]
        tokens_in = sum(r["tokens"]["prompt"] for r in results) + sum(
            int(h["tokens_in"]) for h in local
        )
        tokens_out = sum(r["tokens"]["completion"] for r in results) + sum(
            int(h["tokens_out"]) for h in local
        )
        wall = round(time.monotonic() - self.started, 2)
        self.trace.write(
            {
                "type": "end",
                "status": status,
                "chain_end": chain_end,
                "rounds": sum(r["rounds"] for r in results),
                "supervisor_calls": self.meter.used,
                "usd": cost["usd"],  # with the tasks' cascades
                "wall_s": wall,
            }
        )
        data = {
            "version": RESULT_SCHEMA_VERSION,
            "kind": "ladder",
            "schema": LADDER_SCHEMA,
            "ladder": self.trace.id,
            "session": None,
            "status": status,
            "stop_reason": reason,
            "exit_code": CASCADE_EXIT[status],
            "error": error,
            "final": "\n".join(
                f"[{o.task.id}] {o.task.title}: {o.status}"
                + (f"; {o.error}" if o.no_generator else "")
                for o in self.outcomes
            ),
            "model": ", ".join(dict.fromkeys(r["model"] for r in results if r["model"])),
            "project": str(self.project),
            "worktree": {
                "path": str(self.wt.path),
                "kept": self.ladder.keep_worktree or bool(self.wt.broken),
            },
            "files_changed": files,
            "diff": diff,
            "commands": [c for r in results for c in r["commands"]],
            "refused": [
                *({**c, "task": ""} for c in self.refused),
                *(
                    {**c, "task": o.task.id}
                    for o in self.outcomes
                    for r in o.results
                    for c in r["refused"]
                ),
            ],
            "refused_by_rule": refused_by_rule(
                [*self.refused, *(c for r in results for c in r["refused"])]
            ),
            "todos": [],
            "steps": sum(r["steps"] for r in results),
            "tokens": {
                "prompt": tokens_in,
                "completion": tokens_out,
                "total": tokens_in + tokens_out,
            },
            "tool_calls": _merge_counts(r["tool_calls"] for r in results),
            "tool_errors": _merge_counts(r["tool_errors"] for r in results),
            "wall_s": wall,
            # the ladder's own fields
            "planned_by": self.planned_by,
            "tasks": [o.as_dict() for o in self.outcomes],
            "levels": own,
            "by_level": by_level,
            "chain_end": chain_end,
            "no_change_reason": self.no_change_reason(diff),
            "privacy": {
                "class": self.privacy[0],
                "source": self.privacy[1],
                "cloud_allowed": self.may_ask(),
                "private_weights": self.tuned,
                "read_outside": self.base.read_outside(),
            },
            "fetched": self.base.fetched(),
            "checks": [r.as_dict() for r in self.last],
            "baseline": baseline_report(self.before),
            "checks_before": [r.as_dict() for r in self.before],
            "checks_source": self.checks_source,
            "review": {
                "wanted": self.wanted,
                "done": self.reviewed,
                **self.local,
                **({"rules": True} if self.ruled else {}),
            },
            "branch": branch,
            "project_moved": project_moved,
            "replans": self.replans,
            "rounds": sum(r["rounds"] for r in results),
            "supervisor_calls": self.meter.used,
            "cost": cost,
            "cost_by_route": routes([*own, *(h for r in results for h in r["levels"])]),
            "purpose": self.ccfg.ledger_purpose,
            "notices": self.notices,
            "trail": self.trail,
            **self.owner_part(),
            **({"generators": self.generators.rows()} if self.generators else {}),
        }
        return LadderResult(data)


_LEVEL_KEYS = ("hops", "tokens_in", "tokens_out", "usd", "usd_notional")


def _by_level(hops: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return _merge_levels({str(h["level"]): {**h, "hops": 1}} for h in hops)


def _reason(old: Sequence[CheckResult]) -> str:
    """In short, for what :meth:`.Generators.stale` found."""
    if any(r.status == "fail" for r in old):
        return "generated files are not current"
    return "it could not be told whether generated files are current"


def _not_current(old: Sequence[CheckResult]) -> str:
    """The generators whose files are old, and those of which that could not be told, with the
    last lines of their output."""
    stale = [f"{r.name} (`{r.command}`)" for r in old if r.status == "fail"]
    blind = [r for r in old if r.status == "error"]
    out = [f"generated files are not current: {', '.join(stale)}"] if stale else []
    if blind:
        ends = [" ".join(r.output.splitlines()[-3:])[-400:] for r in blind]
        rows = [
            f"{r.name} (`{r.command}`): {one_line(x, 400)}"
            for r, x in zip(blind, ends, strict=True)
        ]
        out.append(f"{_reason(blind)}, because the command failed to look: {'; '.join(rows)}")
    return ", and ".join(out)


def _merge_levels(parts: Iterable[dict[str, dict[str, Any]]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for part in parts:
        for level, row in part.items():
            to = out.setdefault(level, dict.fromkeys(_LEVEL_KEYS, 0))
            for k in _LEVEL_KEYS:
                to[k] = round(to[k] + (row.get(k) or 0), 6)
    return dict(sorted(out.items()))


def _merge_counts(parts: Iterable[dict[str, int]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for part in parts:
        for k, v in part.items():
            out[k] = out.get(k, 0) + v
    return out


__all__ = [
    "LADDER_SCHEMA",
    "OWNER",
    "PROTECTED_FILE",
    "Ladder",
    "LadderConfig",
    "LadderResult",
    "Meter",
    "Metered",
    "Rules",
    "Task",
    "check_branch",
    "judge_triggers",
    "parse_tasks",
    "read_tasks",
    "single_task",
    "size_limit",
    "task_prompt",
]

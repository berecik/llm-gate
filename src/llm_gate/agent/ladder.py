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
  becomes one more task, at most ``ladder.max_replans`` times.

Time and supervisor calls are bounded for the whole ladder (:class:`Meter`);
the privacy class is decided once, on the real project, and handed to every
task (:class:`~.cascade.Parent`).
"""

from __future__ import annotations

import random
import re
import subprocess
import threading
import time
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any

from llm_gate.agent.cascade import (
    CASCADE_EXIT,
    Cascade,
    CascadeConfig,
    LocalWorker,
    Parent,
    apply_diff,
    changes_prompt,
    classify_project,
    cloud_allowed,
    consult,
    fix_prompt,
    review_triggers,
    served_models,
)
from llm_gate.agent.checks import (
    CheckResult,
    ChecksError,
    all_pass,
    discover,
    failure_report,
    run_checks,
)
from llm_gate.agent.headless import RESULT_SCHEMA_VERSION, SetupError, load_settings
from llm_gate.agent.permissions import path_matches
from llm_gate.agent.settings import Settings
from llm_gate.agent.supervisor import (
    Request,
    Supervisor,
    Verdict,
    build_prompt,
    find_verdict_json,
    prompt_is_cut,
    verdict_from,
)
from llm_gate.agent.trace import LEVELS, Trace, read, subscription_calls_today
from llm_gate.agent.workspace import (
    WorkspaceError,
    Worktree,
    find_root,
    git,
    snapshot,
    tree_diff,
)

#: Task statuses after which the tasks that depend on it may start.
DONE = ("ok", "no_change")
#: Outcomes of a call that did no work: they do not use up the call bound.
_NOT_A_CALL = ("limit", "auth", "budget", "unavailable")
#: Characters of the split prompt for a local planner (a smaller window).
_LOCAL_SPLIT_CHARS = 24000
_JOB_CONTEXT_CHARS = 2000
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
    max_repairs: int = 1
    max_supervisor_calls: int = 8
    max_time_s: float = 14400.0
    outline_files: int = 300
    large_starts_deep: bool = True

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None) -> LadderConfig:
        c = dict(cfg or {})
        d = cls()
        return cls(
            max_tasks=max(1, int(c.get("max_tasks", d.max_tasks))),
            parallel=max(1, int(c.get("parallel", d.parallel))),
            max_replans=max(0, int(c.get("max_replans", d.max_replans))),
            max_repairs=max(0, int(c.get("max_repairs", d.max_repairs))),
            max_supervisor_calls=int(c.get("max_supervisor_calls", d.max_supervisor_calls)),
            max_time_s=float(c.get("max_time_s", d.max_time_s)),
            outline_files=int(c.get("outline_files", d.outline_files)),
            large_starts_deep=bool(c.get("large_starts_deep", d.large_starts_deep)),
        )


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


def _texts(v: Any) -> list[str]:
    return [str(x).strip() for x in v if str(x).strip()] if isinstance(v, list) else []


def parse_tasks(raw: list[dict[str, Any]], max_tasks: int) -> list[Task]:
    """A planner's task list, checked and in dependency order (else in the
    planner's order); :class:`ValueError` says what is wrong with it."""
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
        tasks.append(
            Task(
                id=str(r.get("id") or f"t{i}").strip()[:40],
                title=(str(r.get("title") or "").strip() or text.splitlines()[0])[:120],
                instruction=text,
                files=_texts(r.get("files")),
                depends_on=_texts(r.get("depends_on")),
                size=size if size in ("small", "medium", "large") else "medium",
                risk=risk if risk in ("low", "medium", "high") else "low",
            )
        )
    ids = [t.id for t in tasks]
    if len(set(ids)) != len(ids):
        raise ValueError("task ids are not unique")
    for t in tasks:
        if unknown := [d for d in t.depends_on if d not in ids]:
            raise ValueError(f"task {t.id} depends on unknown tasks: {', '.join(unknown)}")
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


def single_task(job: str, size: str = "medium", risk: str = "low") -> Task:
    """The whole job as one task: a plain cascade."""
    return Task("t1", job.strip().splitlines()[0][:120], job.strip(), size=size, risk=risk)


def task_prompt(task: Task, tasks: list[Task], job: str, done: list[Task], note: str = "") -> str:
    out = [task.instruction]
    if len(tasks) > 1:
        out.append(
            f"This is one task ({task.title!r}) of a larger job. Do only this task; the others "
            f"are done separately. The whole job, for context:\n{job.strip()[:_JOB_CONTEXT_CHARS]}"
        )
        if done:
            out.append("Already done here:\n" + "\n".join(f"- {t.title}" for t in done))
    if task.files:
        out.append("Files expected to change: " + ", ".join(task.files))
    if note:
        out.append(note)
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


# -- shared bounds ---------------------------------------------------------------------------


class Meter:
    """The supervisor calls and the time of one ladder, shared by all its
    levels (thread-safe). One call is kept back for the review."""

    def __init__(self, max_calls: int, deadline: float, daily_calls: int, today: int) -> None:
        self.max_calls = max_calls
        self.deadline = deadline
        self.daily_calls = daily_calls
        self.used = 0
        self._subscription = today
        self._lock = threading.Lock()

    def remaining(self) -> float:
        return self.deadline - time.monotonic()

    def take(self, route: str, mode: str) -> str:
        """Book one call; ``""``, or why it may not be made."""
        with self._lock:
            limit = self.max_calls - (0 if mode == "review" else 1)
            if self.used >= limit:
                kept = "" if mode == "review" else ", one kept for the review"
                return f"ladder.max_supervisor_calls {self.max_calls} reached{kept}"
            if self.remaining() <= 0:
                return "ladder.max_time_s reached"
            if route == "subscription":
                if self.daily_calls and self._subscription >= self.daily_calls:
                    return (
                        f"{self.daily_calls} subscription calls today "
                        "(cascade.supervisor.subscription_daily_calls)"
                    )
                self._subscription += 1
            self.used += 1
            return ""

    def give_back(self) -> None:
        with self._lock:
            self.used -= 1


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
            sup = replace(sup, timeout_s=max(1.0, min(sup.timeout_s, self.meter.remaining())))
        v: Verdict = sup.ask(req)
        if v.outcome in _NOT_A_CALL:
            self.meter.give_back()
        return v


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
    worktree_link: list[str] | None = None
    keep_worktree: bool = False
    protected: tuple[str, ...] = ()  # path globs no task may change (contracts, the judge)

    def run(self, job: str) -> LadderResult:
        project = find_root(self.project)
        s = self.settings or load_settings()
        trace = Trace(directory=self.trace_dir)
        link = s.worktree_link if self.worktree_link is None else self.worktree_link
        wt = Worktree.create(project, f"ladder-{trace.id}", link)
        try:
            return _Run(self, job, project, s, trace, wt, link).run()
        finally:
            if not self.keep_worktree:
                wt.remove()


@dataclass
class _Outcome:
    """What became of one task, over all its attempts."""

    task: Task
    status: str = "skipped"  # ok | no_change | failed | skipped
    error: str = ""
    results: list[dict[str, Any]] = field(default_factory=list)
    diff: str = ""  # the last attempt's change
    files: list[dict[str, str]] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        last = self.results[-1] if self.results else {}
        started = [
            h["level"]
            for h in (self.results[0]["levels"] if self.results else [])
            if h.get("role") == "worker" and h.get("verdict") != "unavailable"
        ]
        return {
            **{k: v for k, v in asdict(self.task).items() if k != "start_level"},
            "status": self.status,
            "error": self.error,
            "started_at_level": started[0] if started else "",
            "chain_end": last.get("chain_end"),
            "attempts": len(self.results),
            "cascades": [r["cascade"] for r in self.results],
            "rounds": sum(r["rounds"] for r in self.results),
            "by_level": _merge_levels(r["by_level"] for r in self.results),
            "files_changed": self.files,
            "final": last.get("final", ""),
            # a change that is part of the result is in the ladder's own diff
            "diff": self.diff if self.status == "failed" else "",
        }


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
        self.ladder, self.job, self.project, self.s = ladder, job, project, s
        self.trace, self.wt, self.link = trace, wt, link
        self.cfg, self.ccfg = ladder.cfg, ladder.cascade_cfg
        self.started = time.monotonic()
        self.base = Cascade(
            project,
            self.ccfg,
            worker=ladder.worker,
            settings=s,
            supervisors=ladder.supervisors,
        )
        self.policy = self.base._policy(wt.path, s)
        try:
            self.checks, self.checks_source = discover(wt.path)
        except ChecksError as exc:
            raise SetupError(str(exc)) from exc
        self.privacy = classify_project(project, self.ccfg)
        self.cloud = not ladder.local_only and cloud_allowed(self.privacy[0], self.ccfg)
        self.meter = Meter(
            self.cfg.max_supervisor_calls,
            self.started + self.cfg.max_time_s,
            self.ccfg.subscription_daily_calls,
            subscription_calls_today(ladder.trace_dir),
        )
        self.served = served_models(s)
        self.tasks: list[Task] = []
        self.before: list[CheckResult] = []
        self.last: list[CheckResult] = []
        self.outcomes: list[_Outcome] = []
        self.planned_by: dict[str, str] = {}
        self.notices: list[str] = []
        self.trail: list[str] = []
        self.wanted: list[str] = []
        self.reviewed = False
        self.replans = 0

    # -- shared pieces -------------------------------------------------------------------
    def supervisors(self, level: str) -> list[Supervisor]:
        """The cascade's supervisors behind the shared meter; none at all when
        the project may not reach the cloud."""
        if not self.cloud:
            return []
        return [Metered(x, self.meter) for x in self.base._supervisors(level)]

    def ask(self, req: Request) -> Verdict:
        v, _ = consult(
            self.supervisors("3"),
            req,
            "3",
            cfg=self.ccfg,
            trace=self.trace,
            trace_dir=self.ladder.trace_dir,
            notices=self.notices,
        )
        return v

    def cloud_cut(self) -> dict[str, str]:
        if self.ladder.local_only:
            return {"kind": "local_only", "why": "a local-only run (--local-only)"}
        cls, why = self.privacy
        return {
            "kind": "privacy",
            "why": f"project class {cls!r} ({why}) stays on the local levels "
            "(cascade.privacy.local_only)",
        }

    def time_cut(self) -> dict[str, str] | None:
        if self.meter.remaining() > 0:
            return None
        return {"kind": "time", "why": f"ladder.max_time_s {self.cfg.max_time_s:g} reached"}

    def run_checks(self, role: str) -> list[CheckResult]:
        """The checks on the integration worktree. Files the checks themselves
        leave behind are taken out again: they are no part of the change."""
        if not self.checks:
            return []
        root, linked = self.wt.path, self.wt.linked
        t0 = time.monotonic()
        before = snapshot(root, exclude=linked)
        res = run_checks(
            self.checks,
            root,
            self.policy,
            output_chars=self.ccfg.checks_output_chars,
            deadline=self.meter.deadline,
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

    # -- split ---------------------------------------------------------------------------
    def split(self) -> list[Task]:
        req = Request(
            "split",
            self.job,
            self.wt.path,
            checks=self.before,
            model=self.ccfg.level3_model,
            outline=self.outline(),
            max_tasks=self.cfg.max_tasks,
        )
        tasks, why = self.split_cloud(req) if self.cloud else (None, self.cloud_cut()["why"])
        if tasks is None:
            tasks, why = self.split_local(req, why)
        if tasks is None:
            self.planned_by = {"level": "none", "model": "", "route": "", "why": why}
            tasks = [single_task(self.job)]
        elif len(tasks) == 1:  # small: the job as it was given
            tasks = [single_task(self.job, tasks[0].size, tasks[0].risk)]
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
        for _ in range(2):
            v = self.ask(replace(req, trail=[why] if why else []))
            if v.outcome != "split":
                return None, f"{v.outcome}: {v.detail}"[:400]
            try:
                tasks = parse_tasks(v.tasks, self.cfg.max_tasks)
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
            self.ladder.worker,
            allow=(),
            deny=(*self.ladder.worker.deny, "write:**", "bash:*"),
            knowledge_private=False,
        )
        levels = [("1b", self.ccfg.deep_model), ("1", self.ccfg.fast_model)]
        problem = "no local model answers"
        for level, model in levels:
            if not model or (self.served is not None and model not in self.served):
                continue
            session: str | None = None
            prompt = build_prompt(req, max_chars=_LOCAL_SPLIT_CHARS)
            for _ in range(2):
                wr = worker.run(
                    self.wt.path,
                    prompt,
                    model,
                    resume=session,
                    max_steps=self.ccfg.worker_max_steps,
                    max_time=max(30.0, min(self.ccfg.worker_max_time_s, self.meter.remaining())),
                )
                self.trace.hop(
                    level=level,
                    role="split",
                    model=wr.model,
                    tokens_in=wr.tokens_in,
                    tokens_out=wr.tokens_out,
                    verdict="unavailable" if wr.unavailable else wr.stop_reason,
                    seconds=wr.seconds,
                    detail=(wr.error or wr.final)[:400],
                )
                if wr.unavailable:
                    break
                session = wr.session or session
                try:
                    v = verdict_from(find_verdict_json(wr.final) or {}, "split")
                    if v.outcome != "split":
                        raise ValueError("no JSON object with verdict 'split' and tasks")
                    tasks = parse_tasks(v.tasks, self.cfg.max_tasks)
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
                if bad := [d for d in t.depends_on if status.get(d, "ok") not in DONE]:
                    status[t.id] = "skipped"
                    self.settle(_Outcome(t, "skipped", f"needs {', '.join(bad)}"))
                    pending.remove(t)
            waiting = {t.id for t in pending}
            wave = [t for t in pending if waiting.isdisjoint(t.depends_on)][: self.cfg.parallel]
            if self.meter.remaining() <= 0:
                for t in pending:
                    self.settle(_Outcome(t, "skipped", "ladder.max_time_s reached"))
                return
            if len(wave) > 1:
                with ThreadPoolExecutor(len(wave)) as pool:
                    results = list(pool.map(self.attempt, wave))
            else:
                results = [self.attempt(t) for t in wave]
            moved = False
            for t, (res, error) in zip(wave, results, strict=True):
                outcome = self.integrate(t, res, error, moved)
                moved = moved or outcome.status == "ok"
                self.settle(outcome)
                pending.remove(t)

    def settle(self, o: _Outcome) -> None:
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
                    + ("chain_end", "cascades")
                },
            }
        )

    def attempt(self, task: Task, note: str = "") -> tuple[dict[str, Any] | None, str]:
        """One cascade for ``task`` from the integration state: its result, or
        why it could not run."""
        done = [o.task for o in self.outcomes if o.status in DONE]
        level = task.start_level or (
            "1b" if self.cfg.large_starts_deep and task.size == "large" else "1"
        )
        worker = self.ladder.worker
        if protected := self.ladder.protected:
            # An early refusal; the change itself is looked at in integrate().
            worker = replace(worker, deny=(*worker.deny, *(f"write:{p}" for p in protected)))
            keep = f"Do not change, add or delete these files: {', '.join(protected)}."
            note = f"{keep}\n\n{note}" if note else keep
        cascade = Cascade(
            self.wt.path,
            replace(
                self.ccfg,
                max_time_s=max(1.0, min(self.ccfg.max_time_s, self.meter.remaining())),
                checks_baseline=False,
                review_enabled=False,  # the whole change is reviewed at the end
            ),
            worker=worker,
            settings=self.s,
            local_only=self.ladder.local_only,
            plan=False,
            supervisors={"2": self.supervisors("2")},
            trace_dir=self.ladder.trace_dir,
            worktree_link=self.link,
            parent=Parent(
                self.trace.id,
                task.id,
                self.project,
                self.privacy,
                tuple(self.checks),
                self.checks_source,
            ),
            start_level=level,
        )
        try:
            return cascade.run(task_prompt(task, self.tasks, self.job, done, note)).data, ""
        except (SetupError, OSError, ValueError, WorkspaceError, subprocess.SubprocessError) as exc:
            return None, f"{type(exc).__name__}: {exc}"[:400]

    def integrate(
        self, task: Task, res: dict[str, Any] | None, error: str, moved: bool
    ) -> _Outcome:
        """Take a task's change into the integration worktree. One that does
        not fit (``moved``: another task of its wave went first) is done again
        from the current state."""
        o = _Outcome(task)
        repairs = 0
        while True:
            if res is None:
                o.status, o.error = "failed", error
                return o
            o.results.append(res)
            for n in res["notices"]:
                if n not in self.notices:
                    self.notices.append(n)
            o.diff, o.files = res["diff"], res["files_changed"]
            if res["status"] not in DONE:
                o.status, o.error = "failed", res["error"] or res["stop_reason"]
                return o
            if any(f["path"].startswith(".llm-gate/") for f in o.files):
                o.status = "failed"
                o.error = "the change touches .llm-gate/ (the project's checks and permissions)"
                return o
            touched = self.protected_in(o.files)
            problem = "" if touched else self.take(o.diff, moved)
            if touched:
                problem = f"it changes protected files: {', '.join(touched)}"
            if not problem:
                o.status = res["status"]
                return o
            if repairs >= self.cfg.max_repairs or self.meter.remaining() <= 0:
                o.status = "failed"
                lead = "" if touched else "the change does not fit the other tasks': "
                o.error = f"{lead}{problem}"[:600]
                return o
            repairs += 1
            note = (
                "This task was done once already, but the change was not taken: "
                if touched
                else "This task was done once already, but other tasks changed the project in "
                "the meantime and the change does not fit any more:\n"
            ) + (
                f"{problem[:4000]}\n\nThe earlier "
                f"change, for reference (it is NOT applied here):\n{o.diff[:12000]}"
            )
            res, error = self.attempt(task, note)
            moved = False

    def protected_in(self, files: list[dict[str, str]]) -> list[str]:
        """The changed files a task had to leave alone, however it changed them."""
        root = self.wt.path
        return [
            f["path"]
            for f in files
            if any(path_matches(p, root / f["path"], root) for p in self.ladder.protected)
        ]

    def take(self, diff: str, moved: bool) -> str:
        """Apply one change to the integration worktree; ``""``, or the
        problem (the worktree is then as it was)."""
        if err := apply_diff(self.wt.path, diff):
            return err
        if not (moved and diff.strip() and self.checks):
            return ""  # the task's own checks ran on exactly this state
        results = self.run_checks("integrate")
        if all_pass(results):
            return ""
        if err := apply_diff(self.wt.path, diff, reverse=True):
            raise WorkspaceError(f"cannot take a change back out: {err}")
        return "the checks fail with both changes:\n" + failure_report(results)

    # -- the whole run -------------------------------------------------------------------
    def run(self) -> LadderResult:
        self.trace.write(
            {
                "type": "start",
                "kind": "ladder",
                "id": self.trace.id,
                "task": self.job[:200],
                "project": str(self.project),
                "privacy": self.privacy[0],
                "checks": [c.command for c in self.checks],
                "checks_source": self.checks_source,
                "local_only": self.ladder.local_only,
            }
        )
        self.before = self.run_checks("baseline")
        self.tasks = self.split()
        self.trace.write(
            {
                "type": "split",
                "planned_by": self.planned_by,
                "tasks": [{"id": t.id, "title": t.title, "size": t.size} for t in self.tasks],
            }
        )
        self.run_tasks(self.tasks)
        status, reason, error, cut = self.conclude()
        return self.result(status, reason, error, cut)

    def replan(self, title: str, instruction: str) -> bool:
        """One more task from the integration state, when the bounds allow it."""
        if self.replans >= self.cfg.max_replans or self.meter.remaining() <= 0:
            return False
        self.replans += 1
        t = Task(
            f"replan-{self.replans}",
            title,
            instruction,
            start_level="1b" if self.ccfg.changes_to == "deep" else "1",
        )
        self.tasks = [*self.tasks, t]
        self.run_tasks([t])
        return True

    def conclude(self) -> tuple[str, str, str, dict[str, str] | None]:
        """Checks and review of the whole change: status, reason, error, cut."""
        again: list[str] = []
        while True:
            try:  # checks that a task added count too
                known = {c.command for c in self.checks}
                self.checks += [c for c in discover(self.wt.path)[0] if c.command not in known]
            except ChecksError as exc:
                return "failed", "the checks cannot be read", str(exc), None
            self.last = self.run_checks("integrate")
            bad = [o for o in self.outcomes if o.status not in DONE]
            if bad:
                first = bad[0]
                end = (first.results[-1]["chain_end"] if first.results else None) or {}
                cut = end.get("cut")
                cut = self.time_cut() or cut
                names = ", ".join(o.task.id for o in bad)
                return (
                    "failed",
                    f"not every task was done: {names}",
                    f"task {first.task.id} {first.status}: {first.error}",
                    cut,
                )
            diff, files = self.wt.diff()
            if not all_pass(self.last):
                if self.replan("Make the checks pass", fix_prompt(self.last)):
                    continue
                error = "the checks fail on the whole change"
                return "failed", error, error, self.time_cut()
            if not diff.strip():
                error = "the checks pass but nothing was changed"
                return "no_change", "nothing was changed", error, None
            self.wanted = again + [
                f"task {o.task.id} changed nothing ({o.task.title})"
                for o in self.outcomes
                if o.status == "no_change"
            ]
            if self.ccfg.review_enabled:
                self.wanted += review_triggers(diff, files, self.ccfg, rng=self.ladder.rng)
                self.wanted += judge_triggers(diff, files)
                self.wanted += [
                    f"the planner calls task {t.id} high-risk"
                    for t in self.tasks
                    if t.risk == "high"
                ]
            if not self.wanted:
                return "ok", "every task done, checks pass", "", None
            if not self.ccfg.review_enabled:
                cut = {"kind": "supervisor", "why": "cascade.review.enabled is false"}
                return "unreviewed", "checks pass; review wanted", "", cut
            if not self.cloud:
                reason = "checks pass; review wanted but not allowed"
                return "unreviewed", reason, "", self.cloud_cut()
            v, is_cut = self.review(diff, files)
            if v.outcome == "approve":
                if is_cut and v.route == "api":
                    why = "the API reviewer saw only part of the change (it cannot read files)"
                    cut = {"kind": "supervisor", "why": why}
                    return "unreviewed", "checks pass; review incomplete", "", cut
                self.reviewed = True
                return "ok", "approved by the reviewer", "", None
            if v.outcome != "changes":
                kind = "budget" if v.outcome == "budget" else "supervisor"
                cut = {"kind": kind, "why": f"{v.outcome}: {v.detail}"[:400]}
                return "unreviewed", "checks pass; review wanted", "", cut
            asked = "; ".join(v.changes)[:500]
            self.trail.append(f"level 3 review asked for: {asked}")
            again = [f"an earlier review asked for: {asked}"]
            if not self.replan("The reviewer's changes", changes_prompt(v.changes, "The reviewer")):
                reason = "the reviewer asked for changes"
                cut = {"kind": "rounds", "why": f"max_replans {self.cfg.max_replans} or time used"}
                return "failed", reason, f"{reason} that were not made: {asked}", cut

    def review(self, diff: str, files: list[dict[str, str]]) -> tuple[Verdict, bool]:
        req = Request(
            "review",
            self.job,
            self.wt.path,
            diff,
            self.last,
            list(self.trail),
            self.wanted,
            model=self.ccfg.level3_model,
        )
        is_cut = prompt_is_cut(req)
        if is_cut:
            names = ", ".join(f["path"] for f in files)[:4000]
            req.trail.insert(0, f"the diff below is CUT; read the changed files: {names}")
        return self.ask(req), is_cut

    def result(
        self, status: str, reason: str, error: str, cut: dict[str, str] | None
    ) -> LadderResult:
        diff, files = self.wt.diff()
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
            "ladder": self.trace.id,
            "session": None,
            "status": status,
            "stop_reason": reason,
            "exit_code": CASCADE_EXIT[status],
            "error": error,
            "final": "\n".join(f"[{o.task.id}] {o.task.title}: {o.status}" for o in self.outcomes),
            "model": ", ".join(dict.fromkeys(r["model"] for r in results if r["model"])),
            "project": str(self.project),
            "worktree": {"path": str(self.wt.path), "kept": self.ladder.keep_worktree},
            "files_changed": files,
            "diff": diff,
            "commands": [c for r in results for c in r["commands"]],
            "refused": [c for r in results for c in r["refused"]],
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
            "privacy": {
                "class": self.privacy[0],
                "source": self.privacy[1],
                "cloud_allowed": self.cloud,
            },
            "checks": [r.as_dict() for r in self.last],
            "checks_before": [r.as_dict() for r in self.before],
            "checks_source": self.checks_source,
            "review": {"wanted": self.wanted, "done": self.reviewed},
            "replans": self.replans,
            "rounds": sum(r["rounds"] for r in results),
            "supervisor_calls": self.meter.used,
            "cost": cost,
            "notices": self.notices,
            "trail": self.trail,
        }
        return LadderResult(data)


_LEVEL_KEYS = ("hops", "tokens_in", "tokens_out", "usd", "usd_notional")


def _by_level(hops: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return _merge_levels({str(h["level"]): {**h, "hops": 1}} for h in hops)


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
    "Ladder",
    "LadderConfig",
    "LadderResult",
    "Meter",
    "Metered",
    "Task",
    "judge_triggers",
    "parse_tasks",
    "single_task",
    "task_prompt",
]

# SPDX-License-Identifier: AGPL-3.0-or-later
"""Jobs in the background: their state on disk, and the process that does one (docs/JOBS.md).

:func:`start` writes ``<state>/agent/jobs/<id>/`` and starts a process of its own session,
without a terminal, that outlives the shell. There is no daemon: each of these processes
waits for its turn (``jobs.max_running``), then for the GPU slot, works, and writes how it
ended.

* In a git repository a job is one cascade, or a ladder, in a worktree of its own; a good
  result becomes a new local branch. The project's working tree is not touched, unless the
  job was started with ``apply_when_green``.
* Elsewhere it is one run of ``llm-gate do`` in the folder, with its undo journal.

Files of a job, for its owner alone: ``job.json`` (the state, replaced as a whole),
``log``, ``result.json``, ``change.patch`` (the change, also a partial one), ``alive``
(locked by the job's process as long as it lives: who can lock it knows that the process is
gone), ``stop`` (somebody asked for the end).
"""

from __future__ import annotations

import fcntl
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import unicodedata
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, TextIO, cast

import yaml

from llm_gate import paths
from llm_gate.agent import branches
from llm_gate.agent.cascade import apply_diff, classify_project, config_from
from llm_gate.agent.checks import ChecksError
from llm_gate.agent.childenv import shield_process
from llm_gate.agent.gitrun import run_git
from llm_gate.agent.headless import Options, SetupError, StderrEvents, load_settings
from llm_gate.agent.permissions import parse_rule
from llm_gate.agent.procgroup import GRACE_S, REAP_S, orderly_stop, signals_held
from llm_gate.agent.session import new_id
from llm_gate.agent.settings import Settings
from llm_gate.agent.tellowner import VIAS, Phrase, tell_owner
from llm_gate.agent.webtools import known_values, without_values
from llm_gate.agent.workspace import STATUS, Diff, WorkspaceError, Worktree, find_root, git, is_repo
from llm_gate.knowledge.secrets import redact
from llm_gate.limits import amount, count
from llm_gate.slots import LEASE_ENV, YIELD_ENV, Held, SlotBusy

JOB_SCHEMA = 1
#: What a job is until it ends; then one of ENDED.
OPEN = ("queued", "running")
#: ``refused``: nothing was run; ``lost``: its process is gone and wrote no end.
ENDED = ("done", "failed", "refused", "stopped", "lost")
GOOD = ("ok", "unreviewed")

POLL_S = 0.5
#: A job still at work this long after its time is stopped.
OVERTIME_S = 300.0
#: How long ``stop`` waits for an orderly end before it kills.
STOP_S = 30.0

_BOOT = """
import os, sys
if os.fork():
    os._exit(0)
sys.path.insert(0, sys.argv[1])
from llm_gate.agent.jobs import runner
sys.exit(runner(sys.argv[2], int(sys.argv[3])))
"""


class JobError(Exception):
    """A request about jobs that cannot be done; the message says why."""


@dataclass
class JobsConfig:
    """``agent.yaml jobs``."""

    max_running: int = 1
    wait_s: float = 86400.0
    max_time_s: float = 21600.0
    notify: bool = True
    notify_via: str = "auto"
    keep: int = 50
    keep_days: float = 30.0

    @classmethod
    def from_config(cls, cfg: Any) -> JobsConfig:
        """:class:`ValueError`, naming the key, for what cannot be meant."""
        c = {} if cfg is None else cfg
        if not isinstance(c, Mapping):
            raise ValueError("jobs must be a mapping")  # noqa: TRY004 — a config error
        say = c.get("notify", cls.notify)
        if not isinstance(say, bool):
            raise ValueError("jobs.notify must be true or false")  # noqa: TRY004
        via = c.get("notify_via", cls.notify_via)
        if via not in VIAS:
            raise ValueError(f"jobs.notify_via must be one of {', '.join(VIAS)}")
        return cls(
            max_running=max(1, count(c.get("max_running", cls.max_running), "jobs.max_running")),
            wait_s=amount(c.get("wait_s", cls.wait_s), "jobs.wait_s"),
            max_time_s=amount(c.get("max_time_s", cls.max_time_s), "jobs.max_time_s"),
            notify=say,
            notify_via=via,
            keep=count(c.get("keep", cls.keep), "jobs.keep"),
            keep_days=amount(c.get("keep_days", cls.keep_days), "jobs.keep_days"),
        )


# -- the state on disk -----------------------------------------------------------------------


def jobs_dir() -> Path:
    return Path(os.path.abspath(paths.state_root())) / "agent" / "jobs"


def _write(path: Path, text: str) -> None:
    """As a whole or not at all, also through a crash; readable for the owner alone."""
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8", errors="surrogateescape", newline="") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def born(pid: int) -> str:
    """When a process began, as the system says it; ``""`` = there is none. A process
    number is used again, the two together are not."""
    try:
        if sys.platform == "linux":
            stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
            return stat.rpartition(")")[2].split()[19]
        argv = ["ps", "-o", "lstart=", "-p", str(pid)]
        done = subprocess.run(argv, capture_output=True, text=True, timeout=10, check=False)
        return done.stdout.strip()
    except (OSError, IndexError, subprocess.SubprocessError):
        return ""


@dataclass
class Job:
    dir: Path
    data: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def read(cls, folder: Path) -> Job | None:
        """The job as it is now; ``None`` = there is none (yet)."""
        # First the lock, then the state: the end is written while it is still held.
        alive = _alive(folder)
        try:
            data = json.loads((folder / "job.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        if not isinstance(data, dict) or data.get("id") != folder.name:
            return None
        job = cls(folder, data)
        if job.status in OPEN and not alive:
            data.update(status="lost", exit_code=1, waiting="", reason=LOST)
        return job

    @property
    def id(self) -> str:
        return str(self.data["id"])

    @property
    def status(self) -> str:
        return str(self.data.get("status"))

    @property
    def ended(self) -> bool:
        return self.status not in OPEN

    @property
    def project(self) -> Path:
        return Path(str(self.data["project"]))

    @property
    def log(self) -> Path:
        return self.dir / "log"

    def save(self, **fields: Any) -> None:
        self.data.update(fields)
        _write(self.dir / "job.json", json.dumps(self.data, indent=1) + "\n")

    def result(self) -> dict[str, Any]:
        try:
            out = json.loads((self.dir / "result.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return out if isinstance(out, dict) else {}

    def as_dict(self) -> dict[str, Any]:
        """For a program: the state, and where the rest is."""
        there = {
            key: str(p) if (p := self.dir / name).exists() else ""
            for key, name in (("log", "log"), ("result", "result.json"), ("patch", "change.patch"))
        }
        return {**self.data, "files": {"dir": str(self.dir), **there}}


LOST = "its process is gone and wrote no end (killed, or the machine was switched off)"


def _alive(folder: Path) -> bool:
    try:
        fd = os.open(folder / "alive", os.O_RDWR)
    except OSError:
        return False
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return True
    finally:
        os.close(fd)
    return False


@contextmanager
def _taken(job: Job) -> Iterator[None]:
    """Write to a job whose process has ended; :class:`JobError` when it has not."""
    end = time.monotonic() + 5.0  # one that has just written its end is on its way out
    fd = os.open(job.dir / "alive", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        while True:
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if time.monotonic() >= end:
                    raise JobError(f"job {job.id} is in use") from None
                time.sleep(0.02)
        yield
    finally:
        os.close(fd)


def all_jobs(project: Path | None = None) -> list[Job]:
    """The jobs of ``project``, or all; the newest first."""
    try:
        folders = [p for p in jobs_dir().iterdir() if p.is_dir()]
    except OSError:
        return []
    jobs = [j for p in folders if (j := Job.read(p)) is not None]
    if project is not None:
        jobs = [j for j in jobs if j.data.get("project") == str(project)]
    return sorted(jobs, key=_order, reverse=True)


def _order(job: Job) -> tuple[float, str]:
    return float(job.data.get("created") or 0), job.id


def find(name: str) -> Job:
    """By its id, or by a beginning or an end of it that no other job has."""
    hits = [j for j in all_jobs() if j.id == name] or [
        j for j in all_jobs() if name and (j.id.startswith(name) or j.id.endswith(name))
    ]
    if len(hits) == 1:
        return hits[0]
    if hits:
        raise JobError(f"{name!r} fits {len(hits)} jobs: {', '.join(j.id for j in hits[:5])}")
    raise JobError(f"there is no job {name!r} (llm-gate job list --all)")


# -- starting --------------------------------------------------------------------------------

#: The options of a job → its value when it is not given.
OPTIONS: dict[str, Any] = {
    "model": "",
    "allow": [],
    "deny": [],
    "commands": "",
    "max_time": 0.0,
    "no_memory": False,
    # in a repository
    "deep_model": None,
    "ladder": False,
    "plan": None,
    "local_only": False,
    "fix_baseline": False,
    "link": [],
    "purpose": "",
    "max_usd": None,
    "slot": None,
    "wait": None,
    "apply_when_green": False,
    # elsewhere
    "max_steps": 0,
    "here": False,
}
_IN_REPO = (
    *("deep_model", "ladder", "plan", "local_only", "fix_baseline", "purpose", "max_usd"),
    *("slot", "apply_when_green", "commands", "link"),
)
_ELSEWHERE = ("max_steps", "here")


def slug(task: str) -> str:
    """A few words of the task for the name of the branch."""
    text = redact(task).replace("ł", "l").replace("Ł", "L")
    plain = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    words = re.findall(r"[a-z0-9]+", plain.lower())
    out = ""
    for w in words:
        if len(out) + len(w) > 32:
            break
        out += f"-{w}"
    return out


def _run_for(cwd: Path, o: Mapping[str, Any], wait_s: float) -> Any:
    """The cascade or the ladder that these options ask for, as the command line makes it."""
    how: dict[str, Any] = {
        "model": o["model"],
        "deep_model": o["deep_model"],
        "allow": tuple(o["allow"]),
        "deny": tuple(o["deny"]),
        "commands": o.get("commands") or "",
        "local_only": o["local_only"],
        "purpose": o["purpose"],
        "max_usd": o["max_usd"],
        "slot": o["slot"],
        "slot_wait": wait_s,
        "fix_baseline": o["fix_baseline"],
        "link": tuple(o.get("link") or ()),
    }
    run: Any
    if o["ladder"]:
        from llm_gate.agent.ladder_cli import ladder_for

        run = ladder_for(cwd, **how)
    else:
        from llm_gate.agent.cascade_cli import cascade_for

        run = cascade_for(cwd, plan=o["plan"], **how)
    run.worker.memory = not o.get("no_memory")
    return run


def _check(cwd: Path, repo: bool, o: Mapping[str, Any], name: str, s: Settings) -> str:
    """What can be known to be wrong before anything runs; ``""`` = nothing."""
    from llm_gate.agent.do_cli import _leaves, refused_folder

    wrong = _ELSEWHERE if repo else _IN_REPO
    given = [f"--{k.replace('_', '-')}" for k in wrong if o[k] != OPTIONS[k]]
    if given:
        where = "in a git repository" if repo else "outside a git repository"
        return f"{', '.join(given)} cannot be used {where}"
    for key in ("max_time", "wait", "max_usd"):
        if o[key] is not None:
            amount(o[key], f"--{key.replace('_', '-')}")
    for rule in (*o["allow"], *o["deny"]):
        parse_rule(rule)
    if repo:
        if o["ladder"] and o["plan"] is not None:
            return "a ladder always plans; drop --plan/--no-plan"
        _run_for(cwd, o, 0.0)  # its options and settings are read, nothing runs
        branches.check_branch(cwd, name, False)
        return ""
    count(o["max_steps"], "--max-steps")
    if any(_leaves(r) for r in o["allow"]):
        return "--allow write: takes a path in the folder; nothing is written outside it"
    return refused_folder(cwd, here=bool(o["here"]))


def start(cwd: Path, task: str, options: Mapping[str, Any] | None = None) -> Job:
    """Start a job and return at once. :class:`JobError` when it could not work at all."""
    o = {**OPTIONS, **(options or {})}
    if not task.strip():
        raise JobError("no task")
    cwd = Path(os.path.realpath(cwd))
    if not cwd.is_dir():
        raise JobError(f"{cwd} is not a folder")
    repo = is_repo(cwd)
    project = find_root(cwd) if repo else cwd
    jid = new_id()
    name = f"job/{jid}{slug(task)}" if repo else ""
    try:
        s = load_settings()
        cfg = JobsConfig.from_config(s.raw.get("jobs"))
        if why := _check(project, repo, o, name, s):
            raise JobError(why)
        privacy = classify_project(project, config_from(s))[0]
    except (SetupError, WorkspaceError, ValueError, yaml.YAMLError) as exc:
        raise JobError(str(exc)) from exc
    prune(cfg)
    base = jobs_dir()
    base.mkdir(mode=0o700, parents=True, exist_ok=True)
    os.chmod(base, 0o700)
    folder = base / jid
    folder.mkdir(mode=0o700)
    job = Job(folder)
    alive = os.open(folder / "alive", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(alive, fcntl.LOCK_EX)  # handed on with the descriptor: there is no gap
        job.save(
            version=JOB_SCHEMA,
            id=jid,
            task=task,
            kind=("ladder" if o["ladder"] else "cascade") if repo else "do",
            cwd=str(cwd),
            project=str(project),
            privacy=privacy,
            options=o,
            status="queued",
            waiting="turn",
            created=round(time.time(), 3),
            started=None,
            ended=None,
            pid=0,
            born="",
            turn=False,
            exit_code=None,
            outcome="",
            reason="",
            branch={"name": name, "written": False, "commit": ""} if repo else None,
            worktree=None,
            applied=False,
            not_applied="",
            undo="",
            notice=None,
        )
        try:
            _spawn(job, alive)
        except (OSError, subprocess.SubprocessError) as exc:
            shutil.rmtree(folder, ignore_errors=True)
            raise JobError(f"the job could not be started: {exc}") from exc
    finally:
        os.close(alive)
    return job


def _spawn(job: Job, alive: int) -> None:
    # The lease of an outer `slot run` ends with that command, not with the job.
    env = {k: v for k, v in os.environ.items() if k not in (LEASE_ENV, YIELD_ENV)}
    package = str(Path(__file__).resolve().parents[2])
    # -P: nothing is imported from the folder it is started in.
    argv = [sys.executable, "-P", "-c", _BOOT, package, str(job.dir), str(alive)]
    fd = os.open(job.log, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    try:
        # A new session, then a second fork: no terminal, and none can be had again.
        subprocess.run(
            argv,
            start_new_session=True,
            stdin=subprocess.DEVNULL,
            stdout=fd,
            stderr=fd,
            pass_fds=(alive,),
            env=env,
            check=True,
            timeout=60,
        )
    finally:
        os.close(fd)


# -- the process of a job --------------------------------------------------------------------


class _Log(io.TextIOBase):
    """Standard output (the log), line by line without what looks like a key."""

    def __init__(self) -> None:
        self._rest = ""
        self._lock = threading.Lock()
        self.keys: list[str] = []

    def write(self, text: str) -> int:
        with self._lock:
            *lines, self._rest = (self._rest + text).split("\n")
            for line in lines:
                self._put(line + "\n")
        return len(text)

    def _put(self, line: str) -> None:
        sys.stdout.write(redact(without_values(line, [*self.keys, *known_values()])))
        sys.stdout.flush()

    def say(self, line: str) -> None:
        with self._lock:
            rest, self._rest = self._rest, ""
            self._put((f"{rest}\n" if rest else "") + line + "\n")


@dataclass
class _End:
    status: str
    exit_code: int
    reason: str = ""
    outcome: str = ""  # the status of the run itself


def runner(folder: str, alive: int) -> int:
    """The whole life of the process that :func:`start` made."""
    shield_process()
    os.set_inheritable(alive, False)
    for sig in (signal.SIGTERM, signal.SIGHUP):  # whatever the caller ignored
        signal.signal(sig, signal.SIG_DFL)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    data = json.loads((Path(folder) / "job.json").read_text(encoding="utf-8"))
    return _Runner(Job(Path(folder), data)).run()


class _Runner:
    def __init__(self, job: Job) -> None:
        self.job, self.o = job, job.data["options"]
        self.log = _Log()
        self.cfg = JobsConfig()
        self.over = threading.Event()  # the time of the job was used up
        self.result: dict[str, Any] = {}

    def run(self) -> int:
        job = self.job
        with orderly_stop():
            try:
                job.save(pid=os.getpid(), born=born(os.getpid()))
                self.not_stopped()  # `stop` cannot signal a process it does not know yet
                end = self.work()
            except KeyboardInterrupt as exc:
                end = _End("stopped", 130, str(exc) or "stopped by a signal")
            except SlotBusy as exc:
                end = _End("refused", 5, str(exc))
            except (SetupError, WorkspaceError, ChecksError, ValueError, yaml.YAMLError) as exc:
                ran = job.status == "running"
                end = _End("failed" if ran else "refused", 1 if ran else 2, str(exc))
            except Exception as exc:  # noqa: BLE001 — a job always says how it ended
                traceback.print_exc()
                end = _End("failed", 1, f"{type(exc).__name__}: {' '.join(str(exc).split())}")
            with signals_held(drop=True):
                self.finish(end)
        return end.exit_code

    def not_stopped(self) -> None:
        if (self.job.dir / "stop").exists():
            raise KeyboardInterrupt("job stop")

    def work(self) -> _End:
        s = load_settings()
        self.log.keys = [s.token] if s.token else []
        self.cfg = JobsConfig.from_config(s.raw.get("jobs"))
        wait = self.cfg.wait_s if self.o["wait"] is None else float(self.o["wait"])
        until = time.monotonic() + wait
        self.turn(until)
        if self.job.data["kind"] == "do":
            return self.do_run()
        return self.repo_run(max(0.0, until - time.monotonic()))

    def turn(self, until: float) -> None:
        """Wait until fewer than ``jobs.max_running`` older jobs are under way."""
        while True:
            self.not_stopped()
            with _queue():
                others = [j for j in all_jobs() if j.id != self.job.id and not j.ended]
                ahead = [j for j in others if j.data["turn"] or _order(j) < _order(self.job)]
                if len(ahead) < self.cfg.max_running:
                    self.job.save(turn=True, waiting="slot")
                    return
            if time.monotonic() >= until:
                raise SlotBusy(f"{len(ahead)} other job(s) were still ahead (jobs.max_running)")
            time.sleep(POLL_S)

    def begin(self) -> None:
        self.job.save(status="running", waiting="", started=round(time.time(), 3))
        self.log.say(f"[job {self.job.id}] started")

    @contextmanager
    def bounded(self, max_time: float) -> Iterator[None]:
        """The runs keep to their time by themselves; one that does not is stopped."""

        def ring() -> None:
            self.over.set()
            os.kill(os.getpid(), signal.SIGTERM)

        timer = threading.Timer(min(max_time + OVERTIME_S, threading.TIMEOUT_MAX), ring)
        timer.daemon = True
        timer.start()
        try:
            yield
        finally:
            timer.cancel()

    def max_time(self, own: float) -> float:
        """``--max-time``, else the run's own limit; never more than ``jobs.max_time_s``."""
        wanted = float(self.o["max_time"] or own)
        return min(wanted, self.cfg.max_time_s or wanted)

    def repo_run(self, wait_s: float) -> _End:
        job = self.job
        run = _run_for(job.project, self.o, wait_s)
        run.branch = job.data["branch"]["name"]
        if job.data["kind"] == "ladder":
            run.branch_if_good = True
        run.say, run.on_start = self.log.say, self.note_worktree
        run.worker.events = StderrEvents(cast(TextIO, self.log))
        run.cfg.max_time_s = self.max_time(run.cfg.max_time_s)
        slot: Held | None = run.slot
        with slot or nullcontext():
            self.begin()
            with self.bounded(run.cfg.max_time_s):
                r: dict[str, Any] = run.run(job.data["task"]).data
        self.result = r
        said = r["status"]
        reason = r["error"] or ("" if said == "ok" else r["stop_reason"])
        if said == "interrupted":
            return _End("stopped", 130, reason, said)
        good = said in GOOD or (said == "no_change" and r["no_change_reason"] != "ran_out")
        return _End("done" if good else "failed", int(r["exit_code"]), reason, said)

    def note_worktree(self, run_id: str, wt: Worktree) -> None:
        head = _git_word(wt.project, "rev-parse", "--verify", "-q", "HEAD")
        tree = _git_word(wt.project, "rev-parse", "--verify", "-q", "HEAD^{tree}")
        self.job.save(
            run=run_id,
            worktree={"path": str(wt.path), "base_tree": wt.base_tree, "linked": wt.linked},
            head=head,
            clean=bool(tree) and tree == wt.base_tree,
        )

    def do_run(self) -> _End:
        from llm_gate.agent import do_cli

        job, o = self.job, self.o
        root = job.project
        if why := do_cli.refused_folder(root, here=o["here"]):
            raise SetupError(why)
        s = load_settings()
        limit = self.max_time(do_cli.DoConfig.from_config(s.raw.get("do")).max_time_s)
        out = io.StringIO()
        self.begin()
        with self.bounded(limit):
            code = do_cli.run_job(
                do_cli.Job(
                    root,
                    job.data["task"],
                    Options(
                        cwd=root,
                        model=o["model"],
                        max_steps=o["max_steps"],
                        max_time=limit,
                        allow=tuple(o["allow"]),
                        deny=tuple(o["deny"]),
                    ),
                    output="json",
                    here=root == Path(os.path.realpath(Path.home())),
                    verbose=True,
                    out=out,
                    err=cast(TextIO, self.log),
                )
            )
        self.result = r = json.loads(out.getvalue())
        job.data["undo"] = (r.get("undo") or {}).get("id", "")
        reason = r["error"] or ("" if code == 0 else r["stop_reason"])
        if code == 130:
            return _End("stopped", 130, reason, r["status"])
        if r["stop_reason"] == "usage":
            return _End("refused", code, reason, r["status"])
        if code == 3:
            reason = f"done, but {len(r['refused'])} action(s) were refused"
        return _End("done" if code in (0, 3) else "failed", code, reason, r["status"])

    def finish(self, end: _End) -> None:
        job, r = self.job, self.result
        if end.status == "stopped" and self.over.is_set():
            end.status, end.reason = "failed", "it did not end in its time and was stopped"
        diff = r.get("diff") or ""
        if diff and job.data["kind"] != "do":
            _write(job.dir / "change.patch", diff.patch if isinstance(diff, Diff) else diff)
        if made := r.get("branch"):
            keep = ("name", "written", "commit", "base", "includes_uncommitted", "error")
            job.data["branch"] = {k: made[k] for k in keep}
        if self.o["apply_when_green"] and end.outcome != "interrupted":
            why = self.apply(r) if r else "nothing was run"
            job.data.update(applied=not why, not_applied=why)
        if r:
            r["applied"] = bool(job.data["applied"])
            _write(job.dir / "result.json", json.dumps(r, indent=2) + "\n")
        privacy = r.get("privacy") or {}
        kept = bool((r.get("worktree") or {}).get("kept"))
        self.log.say(f"[job {job.id}] {end.status}" + (f": {end.reason}" if end.reason else ""))
        state: dict[str, Any] = {
            "status": end.status,
            "waiting": "",
            "ended": round(time.time(), 3),
            "exit_code": end.exit_code,
            "outcome": end.outcome,
            "reason": redact(end.reason)[:1000],
            "private_weights": bool(privacy.get("private_weights")),
            "read_outside": bool(privacy.get("read_outside")),
            "fetched": bool(r.get("fetched")),
        }
        if job.data["privacy"] == "shareable":  # it may have been marked otherwise since
            state["privacy"] = privacy.get("class", "shareable")
        if not kept:
            state["worktree"] = None
        job.data.update(state)
        job.save(notice=announce(job, self.cfg))

    def apply(self, r: dict[str, Any]) -> str:
        """The change into the working tree; ``""``, or why it was not done."""
        job = self.job
        if r["status"] != "ok":
            return f"the result is {r['status']}, not ok"
        if not job.data.get("clean"):
            return "the working tree had changes of its own when the work began"
        try:
            if _git_word(job.project, "rev-parse", "--verify", "-q", "HEAD") != job.data["head"]:
                return "HEAD is another commit than when the work began"
            env = {"GIT_OPTIONAL_LOCKS": "0"}  # a look, which leaves the index as it is
            if git(job.project, *STATUS, env=env).stdout.strip():
                return "the working tree is not clean"
            return apply_diff(job.project, r["diff"])
        except (WorkspaceError, OSError, subprocess.SubprocessError) as exc:
            return str(exc)


@contextmanager
def _queue() -> Iterator[None]:
    fd = os.open(jobs_dir() / "queue.lock", os.O_RDWR | os.O_CREAT, 0o600)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _git_word(project: Path, *args: str) -> str:
    return git(project, *args, check=False).stdout.strip()


# -- the notice ------------------------------------------------------------------------------


def announce(job: Job, cfg: JobsConfig) -> dict[str, Any]:
    """Tell the owner that a job ended (docs/OWNER-NOTICES.md): what became of it, for the
    ``notice`` of the job. It may be spoken in a room, so only a project that is marked
    ``shareable`` gets more than its name and ok or failed; and a gate on another machine
    is not told the name either."""
    d = job.data
    if not cfg.notify:
        return {"status": "off", "reason": "jobs.notify is false"}
    if job.status == "stopped":
        return {"status": "off", "reason": "it was stopped"}
    ok = job.status == "done"
    words: dict[str, Any] = {"project": job.project.name or str(job.project)}
    open_ = d.get("privacy") == "shareable" and _class_now(job) == "shareable"
    away: Phrase | None = None  # for a gate on another machine; None = the same words
    if not open_ or d.get("private_weights") or d.get("read_outside"):
        away = Phrase("job.away_ok" if ok else "job.away_failed")
        key = "job.private_ok" if ok else "job.private_failed"
    else:
        words["task"] = _short(d["task"], 80)
        branch = d.get("branch") or {}
        if not ok:
            key, words["reason"] = "job.failed", _short(d["reason"], 120)
        elif branch.get("written"):
            key = "job.done_unreviewed" if d["outcome"] == "unreviewed" else "job.done_branch"
            words["branch"] = branch["name"]
        else:
            key = "job.no_change" if d["outcome"] == "no_change" else "job.done"
    return tell_owner(
        Phrase(key, words),
        kind="done" if ok else "failed",
        priority="low" if ok else "normal",  # not "high": a job may fail at night
        source="job",
        away=away,
        via=cfg.notify_via,
    )


def _class_now(job: Job) -> str:
    """The class of the project at this moment: it may have been marked since the job was
    started, while it waited or worked."""
    try:
        return classify_project(job.project, config_from(load_settings()))[0]
    except Exception:  # noqa: BLE001 — what cannot be told counts as private
        return "private"


def _short(text: str, limit: int) -> str:
    text = " ".join(redact(text).split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


# -- what one does with a job ----------------------------------------------------------------


def wait(job: Job, timeout: float | None = None) -> Job:
    """Until it has ended, or ``timeout``: the job as it is then."""
    end = None if timeout is None else time.monotonic() + timeout
    while True:
        now = Job.read(job.dir)
        if now is None:
            raise JobError(f"job {job.id} was dropped")
        if now.ended or (end is not None and time.monotonic() >= end):
            return now
        time.sleep(0.1)


def stop(job: Job, *, patience_s: float = STOP_S) -> Job:
    """End a job with all it started. What it did so far stays as ``change.patch`` (in a
    plain folder: in the folder). Also for a lost job: its worktree is cleared away."""
    if job.status not in OPEN:
        if job.status == "lost" and job.data.get("worktree"):
            with _taken(job):
                _clear(job)
                job.save()
        return job
    (job.dir / "stop").touch(mode=0o600)
    end, told = time.monotonic() + patience_s, False
    while True:
        now = Job.read(job.dir)
        if now is None:
            raise JobError(f"job {job.id} was dropped")
        if now.status not in OPEN:
            break
        if time.monotonic() >= end:
            _signal(now, signal.SIGKILL)  # what it started is ended by the wardens
        elif not told:
            told = _signal(now, signal.SIGTERM)
        time.sleep(0.05)
    if now.status == "lost":
        time.sleep(GRACE_S + REAP_S if now.data.get("worktree") else 0)
        with _taken(now):
            _clear(now)
            why = "it did not end when it was asked to and was killed"
            now.save(status="stopped", exit_code=130, ended=round(time.time(), 3), reason=why)
    return now


def _signal(job: Job, sig: int) -> bool:
    """Signal the job's process, and only that one; false when it is not known (yet)."""
    pid, since = int(job.data.get("pid") or 0), str(job.data.get("born") or "")
    if pid <= 1 or not since or born(pid) != since:
        return False
    try:
        os.kill(pid, sig)
    except ProcessLookupError:
        return False
    return True


def _worktree(job: Job) -> Worktree | None:
    """The worktree that a job without an end left behind."""
    w = job.data.get("worktree")
    if not w:
        return None
    path = Path(str(w["path"]))
    base = Path(os.path.realpath(paths.state_root() / "agent" / "worktrees"))
    if path.parent != base or not path.is_dir():
        return None
    return Worktree(job.project, path, str(w["base_tree"]), [str(x) for x in w["linked"]])


def _clear(job: Job) -> None:
    """Keep the partial change of a job that wrote no end, and remove its worktree. When
    the change cannot be read, the worktree stays."""
    wt = _worktree(job)
    if wt is not None:
        try:
            diff, _ = wt.diff()
        except WorkspaceError as exc:
            raise JobError(f"{exc}; the worktree stays") from exc
        if diff:
            _write(job.dir / "change.patch", diff.patch if isinstance(diff, Diff) else diff)
        wt.remove()
    job.data["worktree"] = None


def take_branch(job: Job) -> str:
    """The owner's word that a good result, held back because the project's branches or
    index changed during the run, gets its branch: the name of it."""
    made, r = job.data.get("branch") or {}, job.result()
    if made.get("written"):
        raise JobError(f"job {job.id} has its branch already: {made['name']}")
    if not made.get("commit") or (r.get("project_moved") or {}).get("status") not in GOOD:
        raise JobError(f"job {job.id} has no result that waits for a branch")
    with _taken(job):
        try:
            branches.check_branch(job.project, made["name"], False)
            git(job.project, "branch", "--no-track", made["name"], made["commit"])
        except (SetupError, WorkspaceError) as exc:
            raise JobError(str(exc)) from exc
        made.update(written=True, error="")
        outcome = r["project_moved"]["status"]
        job.save(
            branch=made,
            status="done",
            outcome=outcome,
            exit_code=3 if outcome == "unreviewed" else 0,
            reason="the branch was written on your word",
        )
    return str(made["name"])


def branch_state(job: Job) -> str:
    """``""`` (none), ``merged`` into the current branch, ``unmerged``, ``changed`` (it is
    not where the job left it) or ``gone``."""
    made = job.data.get("branch") or {}
    if not made.get("written"):
        return ""
    tip = _git_word(job.project, "rev-parse", "--verify", "-q", f"refs/heads/{made['name']}")
    if not tip:
        return "gone"
    if tip != made["commit"]:
        return "changed"
    inside = run_git(job.project, ["merge-base", "--is-ancestor", tip, "HEAD"]).returncode == 0
    return "merged" if inside else "unmerged"


def drop(job: Job, *, branch: bool = False) -> list[str]:
    """Forget a job. ``branch``: delete its branch as well, merged or not. What was done,
    in words."""
    if not job.ended:
        raise JobError(f"job {job.id} is {job.status}; stop it first: llm-gate job stop {job.id}")
    state = branch_state(job) if job.project.is_dir() else "gone"
    made, out = job.data.get("branch") or {}, []
    if state in ("merged", "unmerged", "changed"):
        name = made["name"]
        if not branch:
            out.append(f"the branch {name} stays ({state}; git branch -D {name} deletes it)")
        elif state == "changed":
            raise JobError(f"{name} is not as the job left it; look at it, then git branch -D")
        else:
            r = run_git(job.project, ["branch", "-D", name])
            if r.returncode != 0:
                raise JobError(r.stderr.decode("utf-8", "replace").strip())
            back = f"git branch {name} {made['commit']}"
            out.append(f"the branch {name} is deleted ({state}; {back} brings it back)")
    with _taken(job):
        if (wt := _worktree(job)) is not None:
            wt.remove()
            out.append("its worktree is removed")
        shutil.rmtree(job.dir)
    return [f"job {job.id} is dropped", *out]


def prune(cfg: JobsConfig) -> list[str]:
    """Forget old jobs: beyond the newest ``jobs.keep``, and those that ended more than
    ``jobs.keep_days`` ago (0 = any age). Never one that has not ended or left a worktree
    behind; branches stay."""
    ended = [j for j in all_jobs() if j.ended]
    limit = time.time() - cfg.keep_days * 86400
    out = []
    for i, j in enumerate(ended):
        at = float(j.data.get("ended") or j.data.get("created") or 0)
        if (i >= cfg.keep or (cfg.keep_days and at < limit)) and _worktree(j) is None:
            try:
                with _taken(j):
                    shutil.rmtree(j.dir)
            except (JobError, OSError):
                continue
            out.append(j.id)
    return out


__all__ = [
    "ENDED",
    "JOB_SCHEMA",
    "OPEN",
    "OPTIONS",
    "Job",
    "JobError",
    "JobsConfig",
    "all_jobs",
    "announce",
    "branch_state",
    "drop",
    "find",
    "jobs_dir",
    "prune",
    "runner",
    "start",
    "stop",
    "take_branch",
    "wait",
]

# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate-eval`` — the evaluation harness's command line.

  llm-gate-eval lock --cutoff 2026-01-31T00:00:00+00:00 --held-out ID=REASON ...
  llm-gate-eval build --repos repos.json --name v1      # mine tasks (held-out material only)
  llm-gate-eval merge part-a part-b --name v1           # join task sets mined separately
  llm-gate-eval repoint --taskset v1                    # are its commits where repos.json points?
  llm-gate-eval verify --taskset v1                     # re-check its tasks without a model
  llm-gate-eval run --taskset v1 --model gate-code-fast [--rag] [--repeats 3] [--subset smoke|full]
  llm-gate-eval report RUN.json ...                     # markdown over runs (spread per arm)
  llm-gate-eval estimate-cloud RUN.json ... [--price-model claude-opus-5-5]
  llm-gate-eval generate --allow-setup [--cases ID ...] [--arms local claude]
                                                        # llm-gate new, judged by hidden checks

Data: ``LLM_GATE_EVAL_DIR`` (default ``<state>/eval``): ``heldout.lock.json``,
``repos.json``, ``tasks/<name>.json``, ``verify/<name>.json``, ``runs/<run>.json|.md``,
``reports/``. Scratch (repo mirrors,
task copies): ``LLM_GATE_EVAL_WORK`` (default ``<eval dir>/work``). The gate's
token: ``LLM_GATE_TOKEN`` (or ``agent.yaml token_file``). Needs ``git`` and
bubblewrap (``bwrap``) for ``build``, ``verify`` and ``run``, and ``ruff`` for the style
check of ``run``. See docs/EVAL.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from llm_gate.agent.childenv import shield_process
from llm_gate.eval import agent, cloud, generate, lock, mine, run, sandbox, settings, tasksets
from llm_gate.eval.cases import CASES_DIR, CaseError, load_cases
from llm_gate.eval.repos import RepoSpec, by_name, git_text, mirror
from llm_gate.eval.tasksets import TaskSetError

log = logging.getLogger("llm_gate.eval")


def eval_dir() -> Path:
    return settings.eval_dir()


def work_dir() -> Path:
    return settings.work_dir()


def _need_tools(*, style: bool = False) -> str:
    """Non-empty message naming a missing external tool."""
    if shutil.which("git") is None:
        return "git is not installed (needed to mirror and read the repositories)"
    if not sandbox.available():
        return (
            "bubblewrap (`bwrap`) is not installed: tests run only inside its sandbox "
            "(no network, no $HOME); install it (e.g. the `bubblewrap` package)"
        )
    if style and run.ruff_exe() is None:
        return (
            "ruff is not installed: the style check needs it (pip install ruff); "
            "pass --no-style to run without it (style is then recorded as null)"
        )
    return ""


def _say(msg: str) -> None:
    print(f"{datetime.now():%H:%M:%S} {msg}", flush=True)


def gamemode_active() -> str:
    """Non-empty reason when a GPU shared with games must be left alone (GameMode)."""
    exe = shutil.which("gamemoded")
    if not exe:
        return ""
    try:
        out = subprocess.run(
            [exe, "-s"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""
    return "GameMode is active" if "is active" in out else ""


def cmd_lock(a: argparse.Namespace) -> int:
    mpath = Path(a.manifest) if a.manifest else settings.default_manifest()
    raw = mpath.read_bytes()
    rows = lock.load_manifest(mpath)
    held = dict(h.split("=", 1) if "=" in h else (h, "held out") for h in a.held_out)
    lk = lock.build_lock(rows, raw, cutoff=a.cutoff, held_out=held, note=a.note)
    path = eval_dir() / "heldout.lock.json"
    lock.write_lock(path, lk, overwrite=a.overwrite)
    _say(
        f"lock {lk.lock_id} → {path} (cutoff {lk.cutoff}, {len(lk.held_out_repos)} held-out repos)"
    )
    return 0


def cmd_build(a: argparse.Namespace) -> int:
    if missing := _need_tools():
        _say(missing)
        return 2
    lk = lock.load_lock(eval_dir() / "heldout.lock.json")
    mpath = Path(a.manifest) if a.manifest else settings.default_manifest()
    rows = {str(r["id"]): r for r in lock.load_manifest(mpath)}
    try:
        cfg = tasksets.read_repos(_repos_file(a))
    except TaskSetError as e:
        _say(str(e))
        return 2
    runs = settings.verify_runs() if a.verify_runs is None else a.verify_runs
    specs: list[RepoSpec] = []
    for r in cfg.values():
        if a.only and r["name"] not in a.only:
            continue
        row = rows.get(str(r["id"]))
        if row is None or not lock.eligible(row):
            _say(f"skip {r['id']}: not an eligible (own, high/medium) manifest entry")
            continue
        g = row.get("git") or {}
        specs.append(
            RepoSpec(
                id=str(r["id"]),
                name=str(r["name"]),
                blocked=tuple(lock.secret_files(row)),
                held_out=lk.repo_held_out(str(r["id"])),
                owner_emails=tuple(g.get("owner_emails") or []),
                **tasksets.places(r, row),
            )
        )
    by_name(specs)  # no two under one name
    mirrors = work_dir() / "mirrors"
    scratch = work_dir() / "mine"
    tasks: list[dict[str, Any]] = []
    drops: dict[str, Any] = {}
    heads: dict[str, str] = {}
    for spec in specs:
        _say(f"mirror {spec.name}")
        mdir = mirror(spec, mirrors)
        head = git_text(mdir, "rev-parse", "HEAD").strip()
        heads[spec.name] = head
        dc, df, dq = mine.Drops(), mine.Drops(), mine.Drops()
        if "commit" in a.kinds:
            tasks += mine.mine_commits(
                mdir,
                spec,
                lk,
                scratch,
                dc,
                limit=a.commit_limit,
                verify_timeout_s=a.verify_timeout,
                verify_runs=runs,
                progress=_say,
            )
        if "function" in a.kinds:
            tasks += mine.mine_functions(
                mdir,
                spec,
                lk,
                head,
                scratch,
                df,
                limit=a.function_limit,
                verify_timeout_s=a.verify_timeout,
                verify_runs=runs,
                progress=_say,
            )
        if "question" in a.kinds and spec.extra.get("rag_indexed", True):
            tasks += mine.mine_questions(mdir, spec, lk, head, dq, limit=a.question_limit)
        drops[spec.name] = {
            "commit": dc.to_json(),
            "function": df.to_json(),
            "question": dq.to_json(),
        }
        _say(
            f"{spec.name}: commits {dc.to_json()['kept']} functions {df.to_json()['kept']} "
            f"questions {dq.to_json()['kept']}"
        )
    mine.assign_smoke(tasks, per_kind=settings.smoke_per_kind())
    body = json.dumps(tasks, sort_keys=True).encode()
    doc = {
        "name": a.name,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "lock_id": lk.lock_id,
        "sha256": hashlib.sha256(body).hexdigest()[:16],
        "heads": heads,
        "repos": [s.to_json() for s in specs],
        "drops": drops,
        "tasks": tasks,
    }
    out = eval_dir() / "tasks" / f"{a.name}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and not a.overwrite:
        _say(f"{out} exists; pass --overwrite")
        return 1
    out.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", "utf-8")
    _say(
        f"task set {a.name}: {len(tasks)} tasks "
        f"({sum(1 for t in tasks if t.get('smoke'))} smoke) → {out}"
    )
    return 0


def cmd_merge(a: argparse.Namespace) -> int:
    """Join task sets mined separately (e.g. one repo each, in parallel)."""
    lk = lock.load_lock(eval_dir() / "heldout.lock.json")
    parts = [json.loads((eval_dir() / "tasks" / f"{n}.json").read_text("utf-8")) for n in a.parts]
    if any(p.get("lock_id") != lk.lock_id for p in parts):
        _say("a part was built under another lock")
        return 2
    by_name([RepoSpec.from_json(r) for p in parts for r in p["repos"]])
    tasks = [t for p in parts for t in p["tasks"]]
    mine.assign_smoke(tasks, per_kind=settings.smoke_per_kind())
    body = json.dumps(tasks, sort_keys=True).encode()
    doc = {
        "name": a.name,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "lock_id": lk.lock_id,
        "sha256": hashlib.sha256(body).hexdigest()[:16],
        "heads": {k: v for p in parts for k, v in p["heads"].items()},
        "repos": [r for p in parts for r in p["repos"]],
        "drops": {k: v for p in parts for k, v in p["drops"].items()},
        "tasks": tasks,
    }
    out = eval_dir() / "tasks" / f"{a.name}.json"
    if out.exists() and not a.overwrite:
        _say(f"{out} exists; pass --overwrite")
        return 1
    out.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", "utf-8")
    _say(
        f"task set {a.name}: {len(tasks)} tasks "
        f"({sum(1 for t in tasks if t.get('smoke'))} smoke) → {out}"
    )
    return 0


def _repos_file(a: argparse.Namespace) -> Path:
    return Path(a.repos) if a.repos else settings.repos_file()


def _taskset(name: str) -> dict[str, Any]:
    path = eval_dir() / "tasks" / f"{name}.json"
    try:
        doc: dict[str, Any] = json.loads(path.read_text("utf-8"))
    except FileNotFoundError:
        raise TaskSetError(f"there is no task set {path}") from None
    return doc


def cmd_repoint(a: argparse.Namespace) -> int:
    """Are the commits of a task set in the repositories repos.json names now?"""
    if shutil.which("git") is None:
        _say("git is not installed")
        return 2
    try:
        ts = _taskset(a.taskset)
        specs, problems = tasksets.resolve(ts, _repos_file(a), settings.default_manifest())
    except TaskSetError as e:
        _say(str(e))
        return 2
    bad = False
    for name in sorted({str(t["repo"]) for t in ts["tasks"]}):
        tasks = [t for t in ts["tasks"] if t["repo"] == name]
        why = [problems[name]] if name in problems else tasksets.missing_paths(specs[name])
        lost: dict[str, str] = {}
        if not why:
            try:
                lost = tasksets.lost_commits(
                    specs[name], tasks, ts, work_dir() / "mirrors", strict=True
                )
            except TaskSetError as e:
                why = [str(e)]
        why += [f"{tid}: commit {sha} is not there" for tid, sha in lost.items()]
        bad = bad or bool(why)
        where = f" in {specs[name].source}" if name in specs else ""
        _say(f"{name}: {len(tasks)} tasks{where}: {'NOT usable' if why else 'all commits found'}")
        for w in why:
            _say(f"  {w}")
    return 1 if bad else 0


def cmd_verify(a: argparse.Namespace) -> int:
    """Re-check a task set without a model; writes the list ``run --skip-tasks`` reads."""
    if missing := _need_tools():
        _say(missing)
        return 2
    runs = settings.verify_runs() if a.verify_runs is None else a.verify_runs
    try:
        ts = _taskset(a.taskset)
        tasks = [t for t in ts["tasks"] if t["kind"] in ("commit", "function")]
        specs = _usable_specs(a, ts, tasks)
        lost: dict[str, str] = {}
        for name, spec in specs.items():
            own = [t for t in tasks if t["repo"] == name]
            lost |= tasksets.lost_commits(spec, own, ts, work_dir() / "mirrors")
    except TaskSetError as e:
        _say(str(e))
        return 2
    out = Path(a.out) if a.out else eval_dir() / "verify" / f"{a.taskset}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    defective: dict[str, str] = {}
    unchecked: dict[str, str] = {}

    def write(complete: bool) -> None:
        doc = {
            "taskset": ts.get("name"),
            "taskset_sha": ts.get("sha256"),
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
            "complete": complete,
            "tasks": len(tasks),
            "verify_runs": runs,
            "defective": defective,
            "not_checked": unchecked,
        }
        out.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", "utf-8")

    write(False)
    for i, t in enumerate(tasks, 1):
        tid, name = str(t["id"]), str(t["repo"])
        if tid in lost:
            status, why = tasksets.DEFECTIVE, f"commit {lost[tid]} is not in the repository"
        else:
            status, why = tasksets.verify_task(
                t,
                specs[name],
                work_dir() / "mirrors" / f"{name}.git",
                work_dir() / "verify" / str(os.getpid()),
                runs=runs,
                timeout_s=a.verify_timeout,
            )
        if status != tasksets.OK:
            (defective if status == tasksets.DEFECTIVE else unchecked)[tid] = why
            write(False)
        _say(f"{i}/{len(tasks)} {tid} {status}{f': {why}' if why else ''}")
    write(True)
    _say(
        f"{len(tasks)} tasks: {len(defective)} defective, {len(unchecked)} could not be checked "
        f"→ {out} (leave the defective ones out with: run --skip-tasks {out})"
    )
    return 1 if defective or unchecked else 0


def _usable_specs(
    a: argparse.Namespace, ts: dict[str, Any], tasks: Sequence[Mapping[str, Any]]
) -> dict[str, RepoSpec]:
    """The repositories of ``tasks`` as repos.json has them now, all paths there."""
    names = {str(t["repo"]) for t in tasks}
    specs, problems = tasksets.resolve(ts, _repos_file(a), settings.default_manifest(), names)
    why = [*problems.values(), *(w for s in specs.values() for w in tasksets.missing_paths(s))]
    if why:
        raise TaskSetError("; ".join(why))
    return specs


def cmd_run(a: argparse.Namespace) -> int:
    lk = lock.load_lock(eval_dir() / "heldout.lock.json")
    try:
        ts = _taskset(a.taskset)
    except TaskSetError as e:
        _say(str(e))
        return 2
    if ts.get("lock_id") != lk.lock_id:
        _say(
            f"task set was built under lock {ts.get('lock_id')}, current lock is "
            f"{lk.lock_id}: rebuild it"
        )
        return 2
    allowed = settings.allowed_models()
    try:
        routes, cap = settings.cloud_models()
    except ValueError as e:
        _say(str(e))
        return 2
    if a.model not in allowed | routes:
        _say(
            f"{a.model}: only the local models in agent.yaml eval.models "
            f"({sorted(allowed)}) and the cloud routes in eval.cloud.models "
            f"({sorted(routes)}) are run"
        )
        return 2
    if missing := _need_tools(style=not a.no_style):
        _say(missing)
        return 2
    from llm_gate.agent.settings import GateConfigError

    try:
        token = settings.gate_token()
        url = settings.gate_url(a.gateway)
        gate_wait_s = settings.gate_wait_s()
    except GateConfigError as e:
        _say(str(e))
        return 2
    try:
        skip = tasksets.read_skips(a.skip_tasks, ts)
        cfg = run.RunConfig(
            a.model,
            a.rag,
            1,
            agent.Sampling(),
            subset=a.subset,
            kinds=tuple(a.kinds),
            limit=a.limit,
            skip=skip,
        )
        tasks = run.select(ts["tasks"], cfg)
        names = {str(t["repo"]) for t in tasks}
        specs, problems = tasksets.resolve(ts, _repos_file(a), settings.default_manifest(), names)
        if problems:
            raise TaskSetError("; ".join(problems.values()))
    except TaskSetError as e:
        _say(f"not starting: {e}")
        return 2
    recorded = ts
    ts = {**ts, "repos": [s.to_json() for s in specs.values()]}  # in memory only
    arm = None
    if a.model in routes:
        arm, why = _cloud_arm(a, ts, cap, skip)
        if arm is None:
            _say(f"not starting the cloud run: {why}")
            return 2
        _say(f"cloud run: ≈ ${arm.estimate_usd:.2f} each, at most about ${cap:.2f}")
    try:
        for name, spec in specs.items():
            if arm is not None and spec.id not in arm.shareable:
                continue
            own = [t for t in tasks if t["repo"] == name]
            tasksets.require(spec, own, recorded, work_dir() / "mirrors")
    except TaskSetError as e:
        _say(f"not starting: {e}")
        return 2
    pause = settings.pause_on_gamemode()
    scratch = settings.rag_scratch()

    def stop() -> str:
        if left() <= 0:
            return "the time of --until is reached"
        return gamemode_active() if any(a.model.startswith(p) for p in pause) else ""

    until = None
    try:
        until = until_epoch(a.until) if a.until else None
    except ValueError as e:
        _say(str(e))
        return 2

    def left() -> float:
        return float("inf") if until is None else until - time.time()

    resume = Path(a.resume) if a.resume else None
    first, repeats = a.start_repeat, a.repeats
    if resume is not None:
        try:
            first, repeats = int(json.loads(resume.read_text("utf-8"))["repeat"]), 1
        except (OSError, ValueError, KeyError, TypeError) as e:
            _say(f"{resume} is not a run file ({type(e).__name__})")
            return 2
    paths = []
    for rep in range(first, first + repeats):
        cfg = run.RunConfig(
            model=a.model,
            rag=a.rag,
            repeat=rep,
            sampling=agent.Sampling(seed=a.seed + rep - 1),
            max_steps=a.max_steps,
            subset=a.subset,
            kinds=tuple(a.kinds),
            limit=a.limit,
            allowed_models=allowed,
            rag_scratch=scratch,
            style=not a.no_style,
            cloud=arm,
            skip=skip,
        )
        gw = (
            agent.Gateway(url, token=token)
            if arm is None
            else cloud.CloudGateway(url, token, max_usd=arm.max_usd)
        )
        gw.gate_wait_s = gate_wait_s
        gw.seconds_left = left
        if resume is not None and (
            why := run.resumable(json.loads(resume.read_text("utf-8")), cfg, ts, lk.lock_id)
        ):
            _say(f"{resume.name} cannot be continued: {why}")
            return 2
        if stop():
            _say(f"not starting: {stop()}")
            return 3
        p = run.run_taskset(
            ts,
            cfg,
            mirrors=work_dir() / "mirrors",
            work=work_dir(),
            gw=gw,
            out_dir=Path(a.out_dir) if a.out_dir else eval_dir() / "runs",
            lock_id=lk.lock_id,
            progress=_say,
            should_stop=stop,
            resume=resume,
        )
        paths.append(p)
        _say(f"run → {p}")
        doc = json.loads(p.read_text("utf-8"))
        if not doc["complete"] and (arm is not None or doc.get("stopped")):
            what = "the cloud run" if arm is not None else "the run"
            _say(f"{what} is incomplete; no further repeats")
            return 4
        if not doc["complete"] and left() <= 0:
            _say(f"stopped by --until; go on with --resume {p}")
            return 3
    return 0


def until_epoch(text: str, now: datetime | None = None) -> float:
    """The next time the clock shows ``HH:MM``, as Unix time."""
    try:
        at = datetime.strptime(text, "%H:%M")
    except ValueError:
        raise ValueError(f"--until is a time like 06:30, not {text!r}") from None
    now = now or datetime.now()
    then = now.replace(hour=at.hour, minute=at.minute, second=0, microsecond=0)
    return (then if then > now else then + timedelta(days=1)).timestamp()


def _cloud_arm(
    a: argparse.Namespace, ts: dict[str, Any], cap: float, skip: frozenset[str] = frozenset()
) -> tuple[cloud.CloudArm | None, str]:
    """The cloud arm, or the reason it may not start."""
    from llm_gate.config import load
    from llm_gate.gateway.cloud_code import PURPOSE_EVAL, CloudRoute
    from llm_gate.routing.cloud_budget import CloudBudget

    if cap <= 0:
        return None, "agent.yaml eval.cloud.max_usd_per_run is 0"
    specs = [RepoSpec.from_json(s) for s in ts["repos"]]
    try:
        names = by_name(specs)
    except ValueError as e:
        return None, str(e)
    shareable = cloud.shareable_repos(specs, settings.default_manifest())
    cfg = run.RunConfig(
        a.model,
        a.rag,
        1,
        agent.Sampling(),
        subset=a.subset,
        kinds=tuple(a.kinds),
        limit=a.limit,
        skip=skip,
    )
    ids = [str(t["id"]) for t in run.select(ts["tasks"], cfg) if names[t["repo"]].id in shareable]
    if not ids:
        return None, "no selected task comes from a shareable repository"
    runs = cloud.local_usage(eval_dir() / "runs", str(ts.get("sha256")), a.rag, ids)
    if not runs:
        return None, (
            "no complete local run of these tasks to estimate the cost from; run a local "
            "model on the same task set, subset and --rag first"
        )
    llm = load("llm")
    routes = (llm.get("gateway") or {}).get("cloud_models") or {}
    model = CloudRoute.from_config(routes.get(a.model), purpose=PURPOSE_EVAL).model_id()
    try:
        budget = CloudBudget.from_config(llm)
    except ValueError as e:
        return None, str(e)
    usd = run.cloud_estimate(runs, budget.price(model))
    if usd > cap:
        return None, f"it would cost about ${usd:.2f}, over eval.cloud.max_usd_per_run ${cap:.2f}"
    # The gate checks its ledger at every call; here only when it is this machine's.
    if llm.get("budget") and budget.left(PURPOSE_EVAL) < usd:
        left = budget.left(PURPOSE_EVAL)
        return None, f"it would cost about ${usd:.2f}; the ledger leaves ${left:.2f} for eval today"
    return cloud.CloudArm(cap, usd, shareable), ""


START_WAIT_S = 15.0


def cmd_generate(a: argparse.Namespace) -> int:
    """The generation benchmark (docs/EVAL.md §8)."""
    from llm_gate.agent.cascade import cloud_allowed, config_from, served_models
    from llm_gate.agent.client import GateAway
    from llm_gate.agent.generate import NewConfig
    from llm_gate.agent.headless import SetupError, load_settings
    from llm_gate.agent.settings import Settings
    from llm_gate.agent.setup_run import missing_programs
    from llm_gate.agent.spec import SetupStep

    conf = settings.generate_config()
    folder = Path(conf.pop("cases_dir") or CASES_DIR).expanduser()
    try:
        cases = load_cases(folder, a.cases)
    except CaseError as e:
        _say(str(e))
        return 2
    if a.list:
        for c in cases:
            _say(f"{c.id}: {c.title}; {len(c.checks)} hidden checks, {len(c.spec.setup)} commands")
        return 0
    if missing := _need_tools():
        _say(missing)
        return 2
    try:
        s = load_settings()
    except SetupError as e:
        _say(str(e))
        return 2
    try:
        cascade, new = config_from(s), NewConfig.from_config(s.raw.get("new"))
    except ValueError as e:
        _say(str(e))
        return 2
    opts = generate.Options(
        model=a.model or cascade.fast_model,
        deep_model=cascade.deep_model if a.deep_model is None else a.deep_model,
        privacy=a.privacy,
        allow_setup=a.allow_setup,
        knowledge=a.knowledge,
        probes=not a.no_probes,
        keep=a.keep,
        setup=new.setup,
        permissions=s.permissions,
        **conf,
    )
    work = settings.work_dir() / "generate"
    models = [m for m in (opts.model, opts.deep_model) if m]
    allowed = settings.allowed_models()
    steps = [x for c in cases for x in (*c.spec.setup, *c.rebuild)]
    steps += [SetupStep(x) for c in cases for x in (c.command, *(t.command for t in c.start)) if x]
    why = generate.refusal(cases, a.arms, opts, cloud_ok=cloud_allowed(a.privacy, cascade))
    if not why and (other := sorted(set(models) - allowed)):
        why = f"{', '.join(other)}: only the models in agent.yaml eval.models are run"
    if not why and (gone := [n for n in ("make", "python3") if not shutil.which(n)]):
        why = f"not installed: {', '.join(gone)}"
    if not why and (gone := missing_programs(steps, new.setup)):
        why = f"the cases need {', '.join(gone)} on {new.setup.path()} (new.setup.tool_dirs)"
    if not why and any((p / ".git").exists() for p in (work, *work.resolve().parents)):
        why = f"{work} is inside a git repository; set LLM_GATE_EVAL_WORK to another place"
    if not why and "claude" in a.arms and not cascade.api_backup:
        command = str((s.raw.get("claude") or {}).get("command") or "claude")
        if shutil.which(os.path.expanduser(command)) is None:
            why = f"the arm `claude` needs `{command}`, or cascade.api_backup"
    if not why:
        # Nothing has begun: long enough for a restart, not for a gate that is off.
        s.gate.gate_wait_s = min(s.gate.gate_wait_s, START_WAIT_S)
        try:
            served = served_models(s)
        except GateAway:
            served = None
        if served is None:
            why = f"the gate at {s.url} does not answer"
        elif gone := [m for m in models if m not in served]:
            why = f"the gate does not serve {', '.join(gone)}"
    if why:
        _say(why)
        return 2

    def for_agents() -> Settings:
        x = load_settings()
        x.knowledge = {**x.knowledge, "enabled": a.knowledge}
        x.web = {}  # a model is measured on what it can do itself
        return x

    pause = settings.pause_on_gamemode()

    def stop() -> str:
        return gamemode_active() if any(m.startswith(p) for m in models for p in pause) else ""

    limits = {k: v for k, v in vars(new).items() if k != "setup"}
    paths: list[Path] = []
    try:
        for rep in range(a.start_repeat, a.start_repeat + a.repeats):
            for arm in a.arms:
                if stop():
                    _say(f"not starting: {stop()}")
                    return 3
                paths.append(
                    generate.run_cases(
                        cases,
                        replace(opts, arm=arm, repeat=rep),
                        lambda argv: generate.run_new(argv, for_agents),
                        work=work,
                        out_dir=eval_dir() / "runs",
                        limits=limits,
                        progress=_say,
                        should_stop=stop,
                    )
                )
                _say(f"run → {paths[-1]}")
    except KeyboardInterrupt:
        _say("interrupted; the finished cases are in the run file")
        return 130
    docs = [json.loads(p.read_text("utf-8")) for p in paths]
    sys.stdout.write(generate.report_md(docs))
    return 0 if all(d["complete"] for d in docs) else 3


def cmd_report(a: argparse.Namespace) -> int:
    runs = [json.loads(Path(p).read_text("utf-8")) for p in a.runs]
    made = [r for r in runs if r.get("set") == generate.SET]
    mined = [r for r in runs if r.get("set") != generate.SET]
    parts = [run.summary_md(mined)] if mined else []
    md = "\n".join([*parts, *([generate.report_md(made)] if made else [])])
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(md, "utf-8")
    sys.stdout.write(md)
    return 0


def cmd_estimate(a: argparse.Namespace) -> int:
    from llm_gate.routing.cloud_budget import DEFAULT_PRICES

    runs = [json.loads(Path(p).read_text("utf-8")) for p in a.runs]
    prices = DEFAULT_PRICES.get(a.price_model)
    if prices is None:
        _say(f"no price for {a.price_model}; known: {sorted(DEFAULT_PRICES)}")
        return 2
    usd = run.cloud_estimate(runs, prices)
    _say(f"one run of these tasks on {a.price_model} ≈ ${usd} (from local tokens; no caching)")
    return 0


def main(argv: list[str] | None = None) -> int:
    if argv is None:  # a process of its own, which may hold keys
        shield_process()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(
        prog="llm-gate-eval",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest="cmd", required=True)
    repos_help = "default: agent.yaml eval.repos, else <eval dir>/repos.json"
    runs_help = "tests of the solved state per task (default: agent.yaml eval.verify_runs)"
    s = sub.add_parser("lock", help="write the held-out lock")
    s.add_argument("--manifest", default=None, help="default: agent.yaml eval.manifest")
    s.add_argument("--cutoff", required=True)
    s.add_argument("--held-out", action="append", default=[], metavar="ID=REASON")
    s.add_argument("--note", default="")
    s.add_argument("--overwrite", action="store_true")
    s.set_defaults(fn=cmd_lock)
    s = sub.add_parser("build", help="mine the task set")
    s.add_argument("--manifest", default=None, help="default: agent.yaml eval.manifest")
    s.add_argument("--repos", default="", help=repos_help)
    s.add_argument("--name", required=True)
    s.add_argument("--kinds", nargs="+", default=["commit", "function", "question"])
    s.add_argument("--commit-limit", type=int, default=0)
    s.add_argument("--function-limit", type=int, default=25)
    s.add_argument("--question-limit", type=int, default=30)
    s.add_argument("--verify-timeout", type=float, default=mine.VERIFY_TIMEOUT_S)
    s.add_argument("--verify-runs", type=int, default=None, help=runs_help)
    s.add_argument("--only", nargs="*", default=[], help="repo names to mine (default all)")
    s.add_argument("--overwrite", action="store_true")
    s.set_defaults(fn=cmd_build)
    s = sub.add_parser("merge", help="join task sets mined separately")
    s.add_argument("parts", nargs="+")
    s.add_argument("--name", required=True)
    s.add_argument("--overwrite", action="store_true")
    s.set_defaults(fn=cmd_merge)
    s = sub.add_parser("repoint", help="check a task set's commits against repos.json")
    s.add_argument("--taskset", required=True)
    s.add_argument("--repos", default="", help=repos_help)
    s.set_defaults(fn=cmd_repoint)
    s = sub.add_parser("verify", help="re-check a task set without a model; list defective tasks")
    s.add_argument("--taskset", required=True)
    s.add_argument("--repos", default="", help=repos_help)
    s.add_argument("--verify-timeout", type=float, default=mine.VERIFY_TIMEOUT_S)
    s.add_argument("--verify-runs", type=int, default=None, help=runs_help)
    s.add_argument("--out", default="", help="default: <eval dir>/verify/<taskset>.json")
    s.set_defaults(fn=cmd_verify)
    s = sub.add_parser("run", help="run a model on a task set")
    s.add_argument("--taskset", required=True)
    s.add_argument("--model", required=True)
    s.add_argument("--rag", action="store_true", help="add the search_knowledge tool")
    s.add_argument("--repeats", type=int, default=3)
    s.add_argument("--seed", type=int, default=1, help="seed of repeat 1 (repeat n: seed+n-1)")
    s.add_argument(
        "--start-repeat",
        type=int,
        default=1,
        help="number of the first repeat (to add repeats to earlier runs)",
    )
    s.add_argument("--subset", choices=["smoke", "full"], default="smoke")
    s.add_argument("--kinds", nargs="+", default=["commit", "function", "question"])
    s.add_argument("--limit", type=int, default=0)
    s.add_argument("--max-steps", type=int, default=30)
    s.add_argument("--repos", default="", help=repos_help)
    s.add_argument(
        "--skip-tasks",
        nargs="+",
        default=[],
        metavar="ID|FILE",
        help="leave tasks out: ids, a file with one id per line, or the file `verify` wrote",
    )
    s.add_argument(
        "--gateway", default="", help="the gate's URL (default: LLM_GATE_URL, agent.yaml gate_urls)"
    )
    s.add_argument(
        "--no-style", action="store_true", help="skip the ruff style check (style recorded as null)"
    )
    s.add_argument("--out-dir", default="", help="default: <eval dir>/runs")
    s.add_argument("--until", default="", metavar="HH:MM", help="stop at this time (exit 3)")
    s.add_argument("--resume", default="", metavar="RUN.json", help="go on with an unfinished run")
    s.set_defaults(fn=cmd_run)
    s = sub.add_parser("report", help="markdown summary over run files")
    s.add_argument("runs", nargs="+")
    s.add_argument("--out", default="")
    s.set_defaults(fn=cmd_report)
    s = sub.add_parser("estimate-cloud", help="what a cloud reference run would cost")
    s.add_argument("runs", nargs="+")
    s.add_argument("--price-model", default="claude-opus-5-5")
    s.set_defaults(fn=cmd_estimate)
    s = sub.add_parser("generate", help="projects built by `llm-gate new`, judged by hidden checks")
    s.add_argument("--cases", nargs="+", default=[], metavar="ID", help="default: all")
    s.add_argument("--list", action="store_true", help="show the cases and run nothing")
    s.add_argument(
        "--arms",
        nargs="+",
        choices=generate.ARMS,
        default=["local"],
        help="local models only, or with Claude allowed (default: local)",
    )
    s.add_argument("--repeats", type=int, default=3)
    s.add_argument("--start-repeat", type=int, default=1, help="number of the first repeat")
    s.add_argument(
        "--allow-setup",
        action="store_true",
        help="approve the cases' setup commands (they run code from the network)",
    )
    s.add_argument(
        "--privacy",
        choices=("private", "shareable"),
        default="private",
        help="the projects' class; the arm `claude` needs shareable",
    )
    s.add_argument("-m", "--model", default="", help="the fast local model")
    s.add_argument("--deep-model", default=None, help="the deep local model ('' = none)")
    s.add_argument(
        "--knowledge",
        action="store_true",
        help="let the agents search the knowledge base (it may hold these cases)",
    )
    s.add_argument("--no-probes", action="store_true")
    s.add_argument("--keep", action="store_true", help="keep the generated projects")
    s.set_defaults(fn=cmd_generate)
    a = p.parse_args(argv)
    return int(a.fn(a))


if __name__ == "__main__":
    raise SystemExit(main())

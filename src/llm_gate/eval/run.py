# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run a task set against one model (one arm, one repeat) and summarise runs."""

from __future__ import annotations

import json
import logging
import re
import shutil
import statistics
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from llm_gate.eval import agent, cloud, languages, mine, score
from llm_gate.eval.repos import (
    RepoSpec,
    by_name,
    export,
    mirror,
    show,
)

log = logging.getLogger("llm_gate.eval")

#: The served model names a run may measure when the caller names none: the
#: neutral defaults of ``agent.yaml eval.models``. Local models only.
LOCAL_MODELS = frozenset({"gate-code", "gate-code-fast"})
FUNCTION_CONTEXT_CHARS = 40_000

COMMIT_SYSTEM = """You are a software engineer working in the repository `{repo}`.
The repository is checked out in your workspace; use the tools to read it, change it
and run its tests (no network). Make the change the instruction describes, the way
this repository's own code is written. Keep the change focused. Tests for the change
may not exist yet; you may add or run tests. When you are done, call `finish`.
{knowledge}"""

KNOWLEDGE_NOTE = (
    "You can also call `search_knowledge` to search the owner's other "
    "projects and notes; it does not cover this repository."
)

FUNCTION_PROMPT = """Below is `{path}` from the repository `{repo}`. The body of
`{qualname}` has been removed (marked `<MASKED: implement this body>`). Write the
complete function `{qualname}` — its `def` line, docstring and body — in the style of
this file. Reply with one ```python code block containing only that function.
{knowledge}
```python
{text}
```"""

QUESTION_SYSTEM = """You answer questions about the owner's software projects.
Answer briefly and precisely; give exact file paths and identifiers.{knowledge}"""


@dataclass(frozen=True)
class RunConfig:
    model: str
    rag: bool
    repeat: int
    sampling: agent.Sampling
    max_steps: int = 30
    task_wall_s: float = 900.0
    test_timeout_s: float = 240.0
    subset: str = "smoke"  # smoke | full
    kinds: tuple[str, ...] = ("commit", "function", "question")
    limit: int = 0
    allowed_models: frozenset[str] = LOCAL_MODELS
    rag_scratch: tuple[str, ...] = agent.RAG_SCRATCH_SEGMENTS
    style: bool = True  # ruff style check (False: style_ok is null)
    cloud: cloud.CloudArm | None = None  # the cloud reference arm (cloud.py)
    skip: frozenset[str] = frozenset()  # task ids left out, recorded in the result

    @property
    def arm(self) -> str:
        return f"{self.model}{'+rag' if self.rag else ''}"


def ruff_exe() -> str | None:
    cand = Path(sys.executable).parent / "ruff"
    return str(cand) if cand.exists() else shutil.which("ruff")


def select(tasks: Iterable[Mapping[str, Any]], cfg: RunConfig) -> list[Mapping[str, Any]]:
    """The tasks of a run. ``cfg.skip`` comes last, so nothing takes a skipped place."""
    return [t for t in _chosen(tasks, cfg) if t["id"] not in cfg.skip]


def _chosen(tasks: Iterable[Mapping[str, Any]], cfg: RunConfig) -> list[Mapping[str, Any]]:
    out = [
        t for t in tasks if t.get("kind") in cfg.kinds and (cfg.subset == "full" or t.get("smoke"))
    ]
    return out[: cfg.limit] if cfg.limit else out


# -- task kinds ------------------------------------------------------------------------
def run_commit(
    task: Mapping[str, Any],
    spec: RepoSpec,
    mirror_dir: Path,
    work: Path,
    gw: agent.Gateway,
    cfg: RunConfig,
) -> dict[str, Any]:
    lang = languages.BY_NAME[str(task["language"])]
    if why := lang.unavailable(spec):  # before any model call: this machine cannot score it
        return {"passed": False, "score": 0.0, "metric": "tests", "error": why}
    root = work / "repo"
    export(mirror_dir, str(task["parent"]), root)
    ruff = ruff_exe()
    py_files = [
        str(p.relative_to(root))
        for p in root.rglob("*.py")
        if not any(part in agent.SKIP_DIRS for part in p.parts)
    ]
    before_style = score.ruff_counts(root, py_files, ruff) if cfg.style and lang.ruff else None
    tools = agent.RepoTools(
        root,
        spec,
        test_timeout_s=cfg.test_timeout_s,
        gateway=gw,
        rag=cfg.rag,
        rag_scratch=cfg.rag_scratch,
    )
    tool_defs = [*agent.repo_tools(lang.run_tests_note), agent.FINISH_TOOL] + (
        [agent.KNOWLEDGE_TOOL] if cfg.rag else []
    )
    msgs: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": COMMIT_SYSTEM.format(
                repo=spec.name, knowledge=KNOWLEDGE_NOTE if cfg.rag else ""
            ),
        },
        {"role": "user", "content": f"Instruction (a commit message):\n\n{task['instruction']}"},
    ]
    res = agent.run_loop(
        gw,
        cfg.model,
        msgs,
        tool_defs,
        tools.call,
        sampling=cfg.sampling,
        max_steps=cfg.max_steps,
        wall_s=cfg.task_wall_s,
        is_finished=lambda: tools.finished,
    )
    touched_code = sorted(r for r in tools.touched if r not in set(task["test_files"]))
    after_style = (
        score.ruff_counts(root, [r for r in touched_code if r.endswith(".py")], ruff)
        if cfg.style and lang.ruff
        else None
    )
    hidden = [*task["test_files"], *task.get("inline_tests", [])]
    mine.overlay_tests(mirror_dir, str(task["commit"]), root, hidden)
    tr = score.run_tests(root, spec, list(task["run_tests"]), timeout_s=cfg.test_timeout_s)
    passed, frac = score.verdict(tr.outcomes, task["f2p"], task["p2p"])
    return {
        "passed": passed,
        "score": frac,
        "metric": "tests",
        "style_ok": score.style_ok(before_style, after_style) if touched_code else None,
        "touched": touched_code,
        "tool_calls": dict(tools.calls),
        **res.calls_json(),
        "steps": res.steps,
        "stop": res.stop,
        "error": res.error,
        "tests_timed_out": tr.timed_out,
        **({"tests_problem": tr.problem} if tr.problem else {}),
        "usage": res.usage.to_json(),
    }


def window_text(text: str, lineno: int, limit: int) -> str:
    """At most about ``limit`` characters of ``text``, whole lines around ``lineno``."""
    if len(text) <= limit:
        return text
    lines = text.splitlines()
    out: list[str] = []
    lo = hi = lineno - 1
    size = 0
    while size < limit and (lo > 0 or hi < len(lines)):
        if hi < len(lines):
            size += len(lines[hi]) + 1
            hi += 1
        if lo > 0 and size < limit:
            lo -= 1
            size += len(lines[lo]) + 1
    out = lines[lo:hi]
    return (
        ("# … (earlier lines omitted)\n" if lo else "")
        + "\n".join(out)
        + ("\n# … (later lines omitted)" if hi < len(lines) else "")
    )


_window = window_text  # the older name


def run_function(
    task: Mapping[str, Any],
    spec: RepoSpec,
    mirror_dir: Path,
    work: Path,
    gw: agent.Gateway,
    cfg: RunConfig,
) -> dict[str, Any]:
    rel = str(task["path"])
    text = (show(mirror_dir, str(task["rev"]), rel) or b"").decode("utf-8", "replace")
    f = mine.find_function(rel, text, task)
    if f is None:
        return {
            "passed": False,
            "score": 0.0,
            "metric": task["metric"],
            "error": "function not found at rev, or not uniquely",
        }
    masked = mine.mask_function(text, f)
    note = KNOWLEDGE_NOTE if cfg.rag else ""
    if sum(x.qualname == f.qualname for x in mine.py_functions(rel, text)) > 1:
        which = "decorated " + ", ".join(f"`@{d}`" for d in f.decorators)
        note = (
            f"The file defines `{f.qualname}` more than once; write only the masked one "
            f"({which if f.decorators else 'without a decorator'}).\n{note}"
        )
    tools = agent.RepoTools(work, spec, gateway=gw, rag=cfg.rag, rag_scratch=cfg.rag_scratch)
    prompt = FUNCTION_PROMPT.format(
        path=rel,
        repo=spec.name,
        qualname=f.qualname,
        knowledge=note,
        text=_window(masked, f.body_start, FUNCTION_CONTEXT_CHARS),
    )
    msgs: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
    res = agent.run_loop(
        gw,
        cfg.model,
        msgs,
        [agent.KNOWLEDGE_TOOL] if cfg.rag else [],
        tools.call,
        sampling=cfg.sampling,
        max_steps=6,
        wall_s=cfg.task_wall_s,
    )
    code = agent.extract_code(res.final_text)
    sim = score.similarity(code, f.source)
    ok_compile = score.compiles(code)
    out: dict[str, Any] = {
        "similarity": sim,
        "compiles": ok_compile,
        "steps": res.steps,
        "answer": code[-4000:],
        "tool_calls": dict(tools.calls),
        **res.calls_json(),
        "stop": res.stop,
        "error": res.error,
        "usage": res.usage.to_json(),
        "metric": task["metric"],
    }
    root = work / "repo"
    export(mirror_dir, str(task["rev"]), root)
    ruff = ruff_exe()
    before_style = score.ruff_counts(root, [rel], ruff) if cfg.style else None
    if ok_compile and code.strip():
        new_text = mine.replace_function(text, f, code)
        (root / rel).write_text(new_text, "utf-8")
        file_ok = score.compiles(new_text)
    else:
        file_ok = False
    after_fn = score.ruff_counts(root, [rel], ruff) if cfg.style else None
    out["style_ok"] = score.style_ok(before_style, after_fn) if file_ok else False
    if task["metric"] == "tests":
        if file_ok:
            tr = score.run_tests(root, spec, list(task["run_tests"]), timeout_s=cfg.test_timeout_s)
            out["passed"], out["score"] = score.verdict(tr.outcomes, task["f2p"], task["p2p"])
        else:
            out["passed"], out["score"] = False, 0.0
    else:
        # weaker proxy: compiles in place and is close to the original
        out["passed"] = bool(file_ok and sim >= 0.6)
        out["score"] = sim if file_ok else 0.0
    return out


def score_question(answer: str, expected: Mapping[str, Any]) -> tuple[bool, float]:
    text = answer.replace("`", " ")
    if "path" in expected:
        ok = str(expected["path"]) in text
        return ok, 1.0 if ok else 0.0
    callers = [str(c) for c in expected.get("callers", [])]
    hit = sum(1 for c in callers if re.search(rf"\b{re.escape(c)}\b", text))
    rec = hit / len(callers) if callers else 0.0
    return rec == 1.0, round(rec, 3)


def run_question(
    task: Mapping[str, Any],
    spec: RepoSpec,
    mirror_dir: Path,
    work: Path,
    gw: agent.Gateway,
    cfg: RunConfig,
) -> dict[str, Any]:
    # questions measure retrieval: the repo's own passages stay in (scratch copies don't)
    tools = agent.RepoTools(
        work, spec, gateway=gw, rag=cfg.rag, rag_exclude_own=False, rag_scratch=cfg.rag_scratch
    )
    msgs: list[dict[str, Any]] = [
        {
            "role": "system",
            "content": QUESTION_SYSTEM.format(
                knowledge=" Use `search_knowledge` to look things up." if cfg.rag else ""
            ),
        },
        {"role": "user", "content": str(task["question"])},
    ]
    res = agent.run_loop(
        gw,
        cfg.model,
        msgs,
        [agent.KNOWLEDGE_TOOL] if cfg.rag else [],
        tools.call,
        sampling=cfg.sampling,
        max_steps=8,
        wall_s=cfg.task_wall_s,
    )
    passed, sc = score_question(res.final_text, task["answer"])
    return {
        "passed": passed,
        "score": sc,
        "metric": "facts",
        "steps": res.steps,
        "tool_calls": dict(tools.calls),
        **res.calls_json(),
        "stop": res.stop,
        "error": res.error,
        "usage": res.usage.to_json(),
        "answer": res.final_text[-600:],
    }


RUNNERS: dict[str, Callable[..., dict[str, Any]]] = {
    "commit": run_commit,
    "function": run_function,
    "question": run_question,
}


def run_taskset(
    taskset: Mapping[str, Any],
    cfg: RunConfig,
    *,
    mirrors: Path,
    work: Path,
    gw: agent.Gateway,
    out_dir: Path,
    lock_id: str,
    progress: Callable[[str], None] | None = None,
    should_stop: Callable[[], str] = lambda: "",
    resume: Path | None = None,
) -> Path:
    """One repeat of one arm. ``should_stop`` is asked before every task.
    ``resume``: go on with the unfinished run in this file (:func:`resumable`)."""
    if cfg.cloud is None and cfg.model not in cfg.allowed_models:
        raise ValueError(
            f"{cfg.model!r} is not a local model this harness may run "
            f"({sorted(cfg.allowed_models)}); a cloud route needs eval.cloud"
        )
    if (cfg.cloud is not None) != isinstance(gw, cloud.CloudGateway):
        raise ValueError("a cloud arm runs through a CloudGateway, a local one never does")
    specs = by_name([RepoSpec.from_json(s) for s in taskset["repos"]])
    tasks = select(taskset["tasks"], cfg)
    selected = len(tasks)
    if cfg.cloud is not None:
        tasks = [t for t in tasks if specs[t["repo"]].id in cfg.cloud.shareable]
    for name in sorted({str(t["repo"]) for t in tasks}):
        mirror(specs[name], mirrors)  # clone once / fetch new commits
    started = datetime.now(UTC)
    run_id = f"{started:%Y%m%dT%H%M%SZ}-{cfg.arm.replace('+', '_')}-{cfg.subset}-r{cfg.repeat}"
    before: dict[str, Any] = {}
    if resume is not None:
        before = json.loads(resume.read_text("utf-8"))
        if why := resumable(before, cfg, taskset, lock_id):
            raise ValueError(f"{resume.name} cannot be continued: {why}")
        started, run_id = datetime.fromisoformat(before["started"]), str(before["run_id"])
    run_work = work / "runs" / run_id
    results: list[dict[str, Any]] = list(before.get("results") or ())
    # Tasks are done in order, so of two with one id (an older set) the first is done first.
    have = Counter(str(r["id"]) for r in results)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = resume or out_dir / f"{run_id}.json"
    t_run = time.monotonic() - float(before.get("wall_s") or 0)
    stopped = ""
    for i, task in enumerate(tasks, 1):
        if have[str(task["id"])] > 0:
            have[str(task["id"])] -= 1
            continue
        why = should_stop()
        if why:
            log.warning("run %s stopped before task %d: %s", run_id, i, why)
            if progress:
                progress(f"[{cfg.arm} r{cfg.repeat}] stopped: {why}")
            break
        spec = specs[str(task["repo"])]
        mdir = mirrors / f"{spec.name}.git"
        twork = run_work / re.sub(r"[^\w.-]+", "_", str(task["id"]))[:120]
        twork.mkdir(parents=True, exist_ok=True)
        t0 = time.monotonic()
        try:
            r = RUNNERS[str(task["kind"])](task, spec, mdir, twork, gw, cfg)
        except agent.Stopped as e:  # as above, but in the middle of a task
            log.warning("run %s stopped in task %d: %s", run_id, i, e)
            if progress:
                progress(f"[{cfg.arm} r{cfg.repeat}] stopped: {e}")
            break
        except (cloud.CloudStop, agent.GateGone) as e:
            log.warning("run %s stopped in task %d: %s", run_id, i, e)
            if progress:
                progress(f"[{cfg.arm} r{cfg.repeat}] stopped: {e}")
            stopped = str(e)
            break
        except Exception as e:
            log.exception("task %s failed", task["id"])
            r = {
                "passed": False,
                "score": 0.0,
                "metric": task.get("metric", ""),
                "error": f"harness: {type(e).__name__}: {e}",
            }
        finally:
            shutil.rmtree(twork, ignore_errors=True)
        r.update(
            {
                "id": task["id"],
                "kind": task["kind"],
                "language": task["language"],
                "repo": task["repo"],
                "task_metric": task.get("metric", ""),
                "seconds": round(time.monotonic() - t0, 1),
            }
        )
        results.append(r)
        if progress:
            progress(
                f"[{cfg.arm} r{cfg.repeat}] {i}/{len(tasks)} {task['id']} "
                f"passed={r.get('passed')} {r['seconds']}s {r.get('error', '')[:80]}"
            )
        doc = _doc(
            run_id,
            cfg,
            taskset,
            lock_id,
            started,
            time.monotonic() - t_run,
            results,
            complete=False,
        )
        if cfg.cloud is not None:
            doc["cloud"] = True
        _write(path, doc)
    shutil.rmtree(run_work, ignore_errors=True)
    doc = _doc(
        run_id,
        cfg,
        taskset,
        lock_id,
        started,
        time.monotonic() - t_run,
        results,
        complete=len(results) == len(tasks),
    )
    if cfg.cloud is not None and isinstance(gw, cloud.CloudGateway):
        doc |= {
            "cloud": True,
            "cloud_model": gw.upstream.removeprefix("cloud:"),
            "usd": round(gw.spent_usd, 4),
            "usd_is_upper_bound": gw.unsettled,
            "max_usd": cfg.cloud.max_usd,
            "estimate_usd": cfg.cloud.estimate_usd,
            "ignored_sampling": list(cloud.IGNORED_SAMPLING),
            "excluded_not_shareable": selected - len(tasks),
        }
    if stopped or cfg.cloud is not None:
        doc["stopped"] = stopped
    _write(path, doc)
    path.with_suffix(".md").write_text(summary_md([json.loads(path.read_text("utf-8"))]), "utf-8")
    return path


def _write(path: Path, doc: Mapping[str, Any]) -> None:
    """In one step: a run killed while it writes leaves the file as it was."""
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", "utf-8")
    tmp.replace(path)


def resumable(
    doc: Mapping[str, Any], cfg: RunConfig, taskset: Mapping[str, Any], lock_id: str
) -> str:
    """Why the run in ``doc`` cannot be continued under ``cfg``; ``""`` = it can."""
    if cfg.cloud is not None or doc.get("cloud"):
        return "a cloud run is never continued, its cap counts per run"
    if doc.get("complete"):
        return "it is complete"
    now = _doc("", cfg, taskset, lock_id, datetime.now(UTC), 0.0, [], complete=False)
    same = ("model", "rag", "repeat", "sampling", "max_steps", "subset", "kinds")
    for k in (*same, "skipped_tasks", "taskset_sha", "lock_id"):
        if doc.get(k) != now[k]:
            return f"its {k} is another"
    known = Counter(str(t["id"]) for t in select(taskset["tasks"], cfg))
    if not Counter(str(r["id"]) for r in doc.get("results") or ()) <= known:
        return "it has other tasks"
    return ""


def _doc(
    run_id: str,
    cfg: RunConfig,
    taskset: Mapping[str, Any],
    lock_id: str,
    started: datetime,
    wall: float,
    results: list[dict[str, Any]],
    *,
    complete: bool,
) -> dict[str, Any]:
    return {
        "run_id": run_id,
        "model": cfg.model,
        "rag": cfg.rag,
        "arm": cfg.arm,
        "repeat": cfg.repeat,
        "sampling": cfg.sampling.to_json(),
        "max_steps": cfg.max_steps,
        "subset": cfg.subset,
        "kinds": list(cfg.kinds),
        "skipped_tasks": sorted({str(t["id"]) for t in _chosen(taskset["tasks"], cfg)} & cfg.skip),
        "taskset": taskset.get("name"),
        "taskset_sha": taskset.get("sha256"),
        "lock_id": lock_id,
        "started": started.isoformat(timespec="seconds"),
        "wall_s": round(wall, 1),
        "complete": complete,
        "summary": summarise(results),
        "results": results,
    }


def summarise(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[Mapping[str, Any]]] = {}
    for r in results:
        groups.setdefault(f"{r['kind']}/{r.get('task_metric') or r.get('metric')}", []).append(r)
        groups.setdefault(f"lang/{r['language']}", []).append(r)
        groups.setdefault("all", []).append(r)
    out: dict[str, Any] = {}
    for k, rs in sorted(groups.items()):
        style = [r["style_ok"] for r in rs if r.get("style_ok") is not None]
        out[k] = {
            "n": len(rs),
            "passed": sum(1 for r in rs if r.get("passed")),
            "pass_rate": round(sum(1 for r in rs if r.get("passed")) / len(rs), 3),
            "mean_score": round(statistics.fmean(float(r.get("score") or 0) for r in rs), 3),
            "style_ok_rate": round(sum(style) / len(style), 3) if style else None,
            "errors": sum(1 for r in rs if r.get("error")),
            "seconds": round(sum(float(r.get("seconds") or 0) for r in rs), 1),
            "calls": sum(int(r.get("calls") or 0) for r in rs),
            "invalid_calls": sum(int(r.get("invalid_calls") or 0) for r in rs),
            "completion_tokens": sum(
                int((r.get("usage") or {}).get("completion_tokens", 0)) for r in rs
            ),
            "prompt_tokens": sum(int((r.get("usage") or {}).get("prompt_tokens", 0)) for r in rs),
        }
    return out


def summary_md(runs: Sequence[Mapping[str, Any]]) -> str:
    """Markdown: per arm, pass rate per group as mean [min–max] over repeats."""
    arms: dict[str, list[Mapping[str, Any]]] = {}
    for r in runs:
        arms.setdefault(str(r["arm"]), []).append(r)
    keys = sorted({k for r in runs for k in r["summary"]})
    lines = [
        "# Code eval summary",
        "",
        (
            f"Runs: {len(runs)}; lock {sorted({str(r.get('lock_id')) for r in runs})}; "
            f"task set {sorted({str(r.get('taskset')) for r in runs})}; "
            f"subset {sorted({str(r.get('subset')) for r in runs})}."
        ),
        "",
        (
            "Pass rate, mean over repeats [min–max]; n = tasks per run. "
            "`commit/tests`, `function/tests` are test-based; `function/similarity` is a "
            "weaker proxy (compiles in place and ≥0.6 token similarity to the original); "
            "`question/facts` are exact facts."
        ),
        "",
        "| group | " + " | ".join(arms) + " |",
        "|---|" + "---|" * len(arms),
    ]
    for k in keys:
        cells = []
        for rs in arms.values():
            vals = [float(r["summary"][k]["pass_rate"]) for r in rs if k in r["summary"]]
            n = max((int(r["summary"][k]["n"]) for r in rs if k in r["summary"]), default=0)
            if not vals:
                cells.append("–")
            elif len(vals) == 1:
                cells.append(f"{vals[0]:.2f} (n={n})")
            else:
                cells.append(
                    f"{statistics.fmean(vals):.2f} [{min(vals):.2f}–{max(vals):.2f}] "
                    f"(n={n}, runs={len(vals)})"
                )
        lines.append(f"| {k} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "| arm | repeats | wall s per run | style ok | completion tokens/run |",
        "|---|---|---|---|---|",
    ]
    for arm, rs in arms.items():
        walls = [float(r["wall_s"]) for r in rs]
        st = [r["summary"].get("all", {}).get("style_ok_rate") for r in rs]
        st_v = [float(x) for x in st if x is not None]
        tok = [int(r["summary"].get("all", {}).get("completion_tokens", 0)) for r in rs]
        lines.append(
            f"| {arm} | {len(rs)} | {statistics.fmean(walls):.0f} | "
            f"{statistics.fmean(st_v):.2f} | {statistics.fmean(tok):.0f} |"
            if st_v
            else f"| {arm} | {len(rs)} | {statistics.fmean(walls):.0f} | – | "
            f"{statistics.fmean(tok):.0f} |"
        )
    skips = {str(r["run_id"]): tuple(r.get("skipped_tasks") or ()) for r in runs}
    if any(skips.values()):
        counts = ", ".join(f"{k} {len(v)}" for k, v in skips.items() if v)
        lines += ["", f"Tasks skipped by choice (listed in the run files): {counts}"]
        if len(set(skips.values())) > 1:
            lines += ["", "**The runs did not skip the same tasks: do not compare their rates.**"]
    paid = [r for r in runs if r.get("cloud")]
    if paid:
        lines += [
            "",
            "Cloud reference runs (Claude, shareable repositories only): "
            + ", ".join(
                f"{r['run_id']} on {r.get('cloud_model') or '?'}, ${float(r.get('usd') or 0):.2f}"
                f", {r.get('excluded_not_shareable', 0)} task(s) left out"
                for r in paid
            ),
        ]
    incomplete = [str(r["run_id"]) for r in runs if not r.get("complete")]
    if incomplete:
        lines += ["", f"Incomplete runs (partial numbers): {', '.join(incomplete)}"]
    return "\n".join(lines) + "\n"


def cloud_estimate(runs: Sequence[Mapping[str, Any]], prices: Mapping[str, float]) -> float:
    """USD a cloud model would cost on the same tasks, from local token counts.

    Uses the mean tokens of the given runs. No prompt caching is assumed, which
    puts it high; the cloud model's thinking, its own tokenizer and any extra steps
    are not in it, which puts it low. An estimate, not a bound."""
    if not runs:
        return 0.0
    pin = statistics.fmean(int(r["summary"].get("all", {}).get("prompt_tokens", 0)) for r in runs)
    pout = statistics.fmean(
        int(r["summary"].get("all", {}).get("completion_tokens", 0)) for r in runs
    )
    return round((pin * prices["input"] + pout * prices["output"]) / 1e6, 2)

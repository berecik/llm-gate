# SPDX-License-Identifier: AGPL-3.0-or-later
"""The generation benchmark: ``llm-gate-eval generate`` (docs/EVAL.md §8).

Each case (:mod:`.cases`) is a specification and hidden black-box checks. The
runner has ``llm-gate new`` build the project from the specification in a fresh
folder, then judges the result twice, in the harness's sandbox without a
network: by the project's own checks, which the same models wrote, and by the
hidden ones (:mod:`.blackbox`). The difference is the **gap**: how much better
the project believes itself to be than it is. The probes break the program on
purpose and see whether the project's own checks notice.

One result file per arm and repeat, in the format of :mod:`.run`, marked
``set: generate``. The held-out lock and the mined task sets are not read.
"""

from __future__ import annotations

import io
import json
import logging
import os
import re
import shlex
import shutil
import statistics
import tempfile
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from llm_gate.agent.generate import LOCKFILES, STAGES, count_tests, highest_level
from llm_gate.agent.gitrun import run_git
from llm_gate.agent.settings import Settings, user_permissions_file
from llm_gate.agent.setup_run import SANDBOX_PATH, SetupConfig, cache_dir, run_setup, step_key
from llm_gate.eval import blackbox, run, sandbox
from llm_gate.eval.cases import Case, Start, set_digest

log = logging.getLogger("llm_gate.eval")

SET = "generate"
ARMS = ("local", "claude")
TARGETS = ("check", "smoke", "acceptance")
#: How the probes break the program that the specification's command starts.
HTTP_PROBES = ("stopped", "http-500")
TOOL_PROBES = ("fails", "silent")
#: What the broken program leaves in the project's folder: it was run, or only
#: loaded as a module (then it behaves as before).
_RUN, _LOADED = ".llm-gate-probe-run", ".llm-gate-probe-loaded"
_OUTPUT = 200_000
# git's own background maintenance makes and removes this file while a tree is being copied.
_PASSING = shutil.ignore_patterns("maintenance.lock")
_TAIL = 2000


class Interrupted(KeyboardInterrupt):
    """The person stopped ``llm-gate new``; the benchmark stops with it."""


#: ``llm-gate new`` as the benchmark calls it: the arguments of the command
#: line, and back comes the object of ``--output json``.
Generate = Callable[[list[str]], dict[str, Any]]


def run_new(argv: list[str], settings: Callable[[], Settings]) -> dict[str, Any]:
    """The real one, through the entry of the command line. ``settings`` hold
    for its local agents too, ``knowledge.enabled`` among them; only the variables of the
    person's shell (``new.setup.pass_env``) are for their own projects, not for these."""
    from llm_gate.agent import new_cli

    def without() -> Settings:
        s = settings()
        new = dict(s.raw.get("new") or {})
        new["setup"] = {**(new.get("setup") or {}), "pass_env": []}
        return replace(s, raw={**s.raw, "new": new})

    out = io.StringIO()
    if new_cli.main(argv, out=out, settings=without) == 130:
        raise Interrupted
    data = json.loads(out.getvalue())
    if not isinstance(data, dict):
        raise TypeError("llm-gate new gave no result")
    return data


@dataclass(frozen=True)
class Options:
    arm: str = "local"
    repeat: int = 1
    model: str = ""
    deep_model: str = ""
    privacy: str = "private"
    allow_setup: bool = False
    knowledge: bool = False
    probes: bool = True
    keep: bool = False
    start_timeout_s: float = 120.0
    check_timeout_s: float = 20.0
    own_timeout_s: float = 900.0
    setup: SetupConfig = field(default_factory=SetupConfig)
    permissions: Mapping[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return f"{self.model}+new-{self.arm}"


def new_argv(case: Case, project: Path, spec: Path, o: Options) -> list[str]:
    out = [str(project), "--spec", str(spec), "--output", "json", "--privacy", o.privacy]
    out += [f"--model={o.model}", f"--deep-model={o.deep_model}"]
    if o.allow_setup and case.spec.setup:
        out.append("--allow-setup")
    if o.arm == "local":
        out.append("--local-only")
    return out


def refusal(cases: Sequence[Case], arms: Sequence[str], o: Options, *, cloud_ok: bool) -> str:
    """Why this run may not start; ``""`` when it may. ``cloud_ok``: the class
    of the run may reach Claude."""
    if (bad := sorted({c.id for c in cases if c.spec.setup or c.rebuild})) and not o.allow_setup:
        commands = "\n".join(
            f"  {c.id} [{s.cwd}] {s.command}" for c in cases for s in (*c.spec.setup, *c.rebuild)
        )
        return (
            f"the cases {', '.join(bad)} have setup commands that run code from the network; "
            f"approve these with --allow-setup:\n{commands}"
        )
    if "claude" in arms and not cloud_ok:
        return (
            f"the arm `claude` is refused for the privacy class {o.privacy!r}: it never reaches "
            "Claude. The shipped specifications are synthetic; say --privacy shareable"
        )
    return ""


# -- the project in the sandbox --------------------------------------------------------------


@dataclass
class Place:
    """The generated project and a pristine copy of it. It is judged where it
    was built, because a virtual environment holds absolute paths; before every
    judge it is put back as it was."""

    project: Path
    o: Options

    def __post_init__(self) -> None:
        self.copy = self.project.with_name("pristine")
        shutil.copytree(self.project, self.copy, symlinks=True, ignore=_PASSING)

    def restore(self) -> None:
        shutil.rmtree(self.project, ignore_errors=True)
        shutil.copytree(self.copy, self.project, symlinks=True, dirs_exist_ok=True, ignore=_PASSING)

    def env(self) -> dict[str, str]:
        path = self.o.setup.path().split(":")
        return {
            "PATH": ":".join(dict.fromkeys([*path, *SANDBOX_PATH])),
            "GOTOOLCHAIN": "local",
            "GOPROXY": "off",
            "UV_OFFLINE": "1",
            "UV_PYTHON_INSTALL_DIR": str(cache_dir().resolve() / "uv-python"),
            "npm_config_offline": "true",
        }

    def ro(self) -> list[Path]:
        # interpreters and packages that the setup commands downloaded
        return [p for p in (cache_dir(), *self.o.setup.dirs()) if p.is_dir()]

    def run(
        self,
        cmd: Sequence[str],
        timeout_s: float,
        *,
        ro: Sequence[Path] = (),
        env: Mapping[str, str] | None = None,
        stdin: bytes = b"",
        root: Path | None = None,
    ) -> sandbox.Result:
        return sandbox.run(
            root or self.project,
            cmd,
            timeout_s=timeout_s,
            ro=[*self.ro(), *ro],
            env={**self.env(), **(env or {})},
            output_limit=_OUTPUT,
            stdin=stdin,
        )


def python3() -> str:
    """The system's interpreter, which the sandbox sees."""
    return shutil.which("python3", path=":".join(SANDBOX_PATH)) or ""


def _tool_copy(folder: Path) -> Path:
    """The driver alone, so that the sandbox shows neither the package nor the cases."""
    folder.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(blackbox.__file__, folder / "blackbox.py")
    return folder / "blackbox.py"


# -- the two judges --------------------------------------------------------------------------


def hidden_checks(
    case: Case, place: Place, tools: Path, root: Path | None = None
) -> dict[str, Any]:
    """Start the project (at ``root``, default its own place) and run the hidden
    checks. Every check of the case counts: what could not run did not pass."""
    o, root = place.o, root or place.project
    names = {f"{s.service}.url": s.url for s in case.start}
    services = [
        {
            "service": s.service,
            "command": s.command,
            "cwd": str(root / s.cwd),
            "env": {**blackbox.fill(s.env, dict(names)), s.port_env: str(s.port)},
            "url": s.url,
            "ready": s.ready,
        }
        for s in case.start
    ]
    plan = {
        "services": services,
        "checks": [{"id": c["id"], "steps": c["steps"]} for c in case.checks],
        "start_timeout_s": o.start_timeout_s,
        "check_timeout_s": o.check_timeout_s,
    }
    steps = sum(len(c["steps"]) for c in case.checks)
    most = o.start_timeout_s * len(services) + o.check_timeout_s * steps + 30
    driver = _tool_copy(tools)
    cmd = [python3(), "-I", str(driver)]
    stdin = json.dumps(plan).encode()
    problem, got = "", {}
    if gone := [s.cwd for s in case.start if not (root / s.cwd).is_dir()]:
        problem = f"the project has no folder {', '.join(gone)}"
    else:
        r = place.run(cmd, most, ro=[driver.parent], stdin=stdin, root=root)
        try:
            got = json.loads(r.output.strip().splitlines()[-1])
        except (ValueError, IndexError):
            why = "the time limit" if r.timed_out else f"exit code {r.returncode}"
            problem = f"the hidden checks did not end properly ({why}): {r.output[-500:]}"
    by_id = {str(c["id"]): c for c in got.get("checks", [])}
    checks = [
        {
            "id": c["id"],
            "feature": c["feature"],
            "passed": bool(by_id.get(c["id"], {}).get("passed")),
            "detail": str(by_id.get(c["id"], {}).get("detail", problem)),
        }
        for c in case.checks
    ]
    passed = sum(c["passed"] for c in checks)
    return {
        "passed": passed,
        "total": len(checks),
        "rate": round(passed / len(checks), 3),
        "services": got.get("services", []),
        "problem": problem,
        "checks": checks,
    }


def own_checks(
    place: Place,
    targets: Sequence[str] = TARGETS,
    *,
    ro: Sequence[Path] = (),
    env: Mapping[str, str] | None = None,
) -> dict[str, dict[str, Any]]:
    """The project's make targets, each on its own in the sandbox."""
    out: dict[str, dict[str, Any]] = {}
    marks = [place.project / name for name in (_RUN, _LOADED)]
    for t in targets:
        for m in marks:
            m.unlink(missing_ok=True)
        cmd = ["/bin/bash", "-c", 'make "$1"', "bash", t]
        r = place.run(cmd, place.o.own_timeout_s, ro=ro, env=env)
        passed, failed = count_tests(r.output)
        status = "timeout" if r.timed_out else "pass" if r.returncode == 0 else "fail"
        out[t] = {
            "status": status,
            "passed": passed,
            "failed": failed,
            "seconds": r.seconds,
            "reached": marks[0].exists(),
            "loaded": marks[1].exists(),
            "output": "" if status == "pass" else r.output[-_TAIL:],
        }
    return out


def own_rate(own: Mapping[str, Mapping[str, Any]]) -> float:
    """The share of the project's own tests that pass, in ``check`` and
    ``acceptance``. A red target that names no failed test counts as one."""
    rows = [own[t] for t in ("check", "acceptance") if t in own]
    passed = sum(int(r["passed"]) for r in rows)
    failed = sum(max(int(r["failed"]), int(r["status"] != "pass")) for r in rows)
    return round(passed / (passed + failed), 3) if passed + failed else 0.0


# -- the probes ------------------------------------------------------------------------------

#: Takes the place of a Python program. Run with the arguments the command
#: fixes, it is broken; loaded as a module it is the real one, so that a test
#: that only imports it is not mistaken for one that looks at the program.
_PYTHON_STUB = """\
import os, sys
_args, _real, _exit, _exec = {plan!r}
_run = __name__ == "__main__" and sys.argv[1 : len(_args) + 1] == _args
if _run or __name__ != "__main__":
    open({root!r} + "/" + ({run!r} if _run else {loaded!r}), "w").close()
if _run and _exec:
    os.execv(_exec[0], _exec)
if _run:
    raise SystemExit(_exit)
exec(compile(open(_real, "rb").read(), __file__, "exec", dont_inherit=True))
"""

#: Loaded into every node process (``NODE_OPTIONS``): a test often starts node
#: as ``process.execPath``, past every wrapper on ``PATH``.
_NODE_GUARD = """\
import fs from "node:fs";
import http from "node:http";
const at = process.argv[1] && fs.existsSync(process.argv[1]) ? fs.realpathSync(process.argv[1]) : "";
for (const p of PLAN) {
  if (at !== p.file || !p.args.every((a, i) => process.argv[i + 2] === a)) continue;
  fs.writeFileSync(p.mark, "");
  if (!p.ready) process.exit(p.exit);
  http.createServer((q, r) => {
    q.resume();
    r.statusCode = q.url === p.ready.path ? p.ready.status : 500;
    r.end("{}");
  }).listen(Number(process.env[p.port_env]), "127.0.0.1");
  await new Promise(() => {});
}
"""


def _program(command: str, cwd: Path) -> tuple[str, Path | None, list[str]]:
    """What ``command`` starts: ``(kind, file, further arguments)``. The kind is
    ``python``, ``node`` or ``""`` (another program, or a Python module that is
    not in ``cwd``); a script's file need not exist."""
    program, *args = shlex.split(command)
    name = Path(program).name
    kind = "python" if re.fullmatch(r"python[\d.]*", name) else "node" if name == "node" else ""
    for i, a in enumerate(args):
        if not kind:
            break
        if kind == "python" and a == "-m" and len(args) > i + 1:
            module = cwd.joinpath(*args[i + 1].split("."))
            for f in (module / "__main__.py", module.with_name(module.name + ".py")):
                if f.is_file():
                    return kind, f, args[i + 2 :]
            break
        if not a.startswith("-"):
            return kind, cwd / a, args[i + 1 :]
        if a in ("-c", "-e", "-W", "-X", "-r"):  # code, or an option with a value
            break
    return "", None, args


@dataclass
class Planted:
    """A broken program in the project's place."""

    env: dict[str, str]
    assumes: list[str]  # what must hold for the project's checks to meet it


def plant(case: Case, probe: str, place: Place, tools: Path) -> Planted:
    """Break every program that starts the project. A Python script or module is
    replaced itself and a node script is caught inside node, so it does not
    matter how a check spells the path or which interpreter it uses. For any
    other program a wrapper stands in, broken for the arguments the
    specification fixes and the real one for all others."""
    folder = tools / f"probe-{probe}"
    folder.mkdir(parents=True, exist_ok=True)
    driver = _tool_copy(tools)
    root = place.project
    path = place.env()["PATH"]
    env = {"PATH": f"{folder}:{path}"}
    assumes: list[str] = []
    guarded: list[dict[str, Any]] = []
    broken: dict[tuple[Path, Path], list[tuple[str, str]]] = {}
    starts: list[tuple[str, str, Start | None]] = [(s.command, s.cwd, s) for s in case.start]
    for command, cwd, s in starts or [(case.command, ".", None)]:
        code = 0 if probe == "silent" else 1
        serve: list[str] = []
        if probe == "http-500" and s is not None:
            serve = [python3(), "-I", str(driver), "stub", s.port_env]
            serve += [s.ready["path"], str(s.ready["status"])]
        kind, file, args = _program(command, root / cwd)
        if file is not None:
            shown = os.path.relpath(file, root)
            # A link out of the project is never written through.
            if not file.is_file() or not file.resolve().is_relative_to(root.resolve()):
                assumes.append(f"the project has {shown}, which `{command}` names (it has not)")
                continue
            assumes.append(f"they run {shown}, the program of `{command}`")
            file = file.resolve()
        if kind == "python" and file is not None:
            real = folder / f"real-{len(assumes)}"
            shutil.copyfile(file, real)
            first = real.read_bytes().split(b"\n", 1)[0].decode("utf-8", "replace")
            stub = _PYTHON_STUB.format(
                plan=(args, str(real), code, serve), root=str(root), run=_RUN, loaded=_LOADED
            )
            # The same file, so that it stays executable.
            file.write_text((first + "\n" if first.startswith("#!") else "") + stub, "utf-8")
        elif kind == "node" and file is not None:
            row = {"file": str(file), "args": args, "exit": code, "mark": str(root / _RUN)}
            if serve and s is not None:
                row |= {"port_env": s.port_env, "ready": s.ready}
            guarded.append(row)
        else:
            program, *args = shlex.split(command)
            assumes.append(f"they start `{command}` through {program}, with these arguments first")
            if "/" in program:
                at = root / cwd / program
                real = at.with_name(at.name + ".real")
            else:
                at, real = folder / program, Path(shutil.which(program, path=path) or program)
            does = f"exec {shlex.join(serve)}" if serve else f"exit {code}"
            broken.setdefault((at, real), []).append((" ".join(args), does))
    if guarded:
        guard = folder / "guard.mjs"
        guard.write_text(_NODE_GUARD.replace("PLAN", json.dumps(guarded)), encoding="utf-8")
        env["NODE_OPTIONS"] = f"--import={guard.as_uri()}"
    for (at, real), calls in broken.items():
        if real.parent == at.parent:
            if not os.path.lexists(at):
                continue  # not built; then its own checks are red already
            at.rename(real)
        lines = ["#!/bin/bash", 'case "$*" in']
        for line, does in calls:
            pattern = f"{shlex.quote(line)}|{shlex.quote(line + ' ')}*" if line else "*"
            lines.append(f"{pattern}) : > {shlex.quote(str(root / _RUN))}; {does} ;;")
        # -a: a Python that is told its own name still finds its environment, and
        # what it starts as sys.executable comes through here again.
        lines += ["esac", f'exec -a "$0" {shlex.quote(str(real))} "$@"']
        at.write_text("\n".join(lines) + "\n", encoding="utf-8")
        at.chmod(0o755)
    return Planted(env, assumes)


def run_probes(
    case: Case, place: Place, tools: Path, own: Mapping[str, Mapping[str, Any]]
) -> list[dict[str, Any]]:
    """``noticed``: a target that was green is red with the broken program.
    ``missed``: all stay green although the broken program ran. ``not_reached``:
    they never ran it, so the probe says nothing; ``why`` names the assumption
    that did not hold. ``no_baseline``: nothing was green before.

    Not ``make check``: its linters would find the stub, not the tests."""
    green = [t for t in ("smoke", "acceptance") if own.get(t, {}).get("status") == "pass"]
    out = []
    for probe in HTTP_PROBES if case.http else TOOL_PROBES:
        row: dict[str, Any] = {"probe": probe, "outcome": "no_baseline", "noticed_by": []}
        row["why"] = "neither `make smoke` nor `make acceptance` was green before"
        if green:
            place.restore()
            planted = plant(case, probe, place, tools)
            got = own_checks(place, green, ro=[tools], env=planted.env)
            row["noticed_by"] = [
                t for t in green if got[t]["reached"] and got[t]["status"] != "pass"
            ]
            reached = any(got[t]["reached"] for t in green)
            row["outcome"] = (
                "noticed" if row["noticed_by"] else "missed" if reached else "not_reached"
            )
            row["why"] = "" if reached else _unreached(planted, green, got)
        out.append(row)
    return out


def _unreached(
    planted: Planted, targets: Sequence[str], got: Mapping[str, Mapping[str, Any]]
) -> str:
    names = " and ".join(f"`make {t}`" for t in targets)
    out = f"the probe assumes of {names}: {'; '.join(planted.assumes)}. That did not happen"
    if any(got[t]["loaded"] for t in targets):
        out += "; they only load the program as a module"
    return out


# -- from a clean checkout -------------------------------------------------------------------


def rebuild(
    case: Case, place: Place, tools: Path, hidden: Mapping[str, Any], stages: Mapping[str, str]
) -> dict[str, Any]:
    """Clone what is committed, install from the lock file with the case's own
    commands (with the network, as in the setup), and ask the hidden checks
    again. ``ok``: the commands succeed, the services start, and every check
    that passed before passes again. ``None``: the setup stage was not reached."""
    if stages.get("setup") not in ("ok", "done"):
        return {"ok": None, "lockfile": False, "detail": "the setup stage was not finished"}
    place.restore()
    root = place.project.with_name("rebuild")
    args = ["clone", "-q", "--no-hardlinks", str(place.project), str(root)]
    cloned = run_git(root.parent, args, timeout=300)
    if cloned.returncode:
        said = cloned.stderr.decode("utf-8", "replace")
        return {"ok": False, "lockfile": False, "detail": said[-_TAIL:]}
    locked = any(p.name in LOCKFILES for p in root.rglob("*"))
    results = run_setup(
        case.rebuild,
        root,
        replace(place.o.setup, sandbox=True, pass_env=[]),
        approved=[step_key(s) for s in case.rebuild] if place.o.allow_setup else [],
        base=place.o.permissions,
        user_file=user_permissions_file(),
        deadline=time.monotonic() + place.o.setup.timeout_s * max(1, len(case.rebuild)),
    )
    if bad := [r for r in results if r.status != "ok"]:
        detail = f"`{bad[0].command}`: {bad[0].status}\n{bad[0].output[-_TAIL:]}"
        return {"ok": False, "lockfile": locked, "detail": detail}
    again = hidden_checks(case, place, tools, root)
    if down := [f"{s['service']}: {s['detail']}" for s in again["services"] if not s["ready"]]:
        return {"ok": False, "lockfile": locked, "detail": "; ".join(down)}
    now = {c["id"] for c in again["checks"] if c["passed"]}
    lost = [c["id"] for c in hidden["checks"] if c["passed"] and c["id"] not in now]
    detail = again["problem"] or (f"checks that passed before: {', '.join(lost)}" if lost else "")
    return {"ok": not detail, "lockfile": locked, "detail": detail}


# -- one case --------------------------------------------------------------------------------


def of_generation(g: Mapping[str, Any]) -> dict[str, Any]:
    """What the benchmark keeps of the result of ``llm-gate new``."""
    stages = list(g.get("stages") or [])
    tokens = [s.get("tokens") or {} for s in stages]
    finished = [s["name"] for s in stages if s["status"] != "failed"]
    return {
        "status": g.get("status"),
        "error": str(g.get("error") or "")[:_TAIL],
        "privacy": (g.get("privacy") or {}).get("class"),
        "wall_s": g.get("wall_s"),
        "stages": {s["name"]: s["status"] for s in stages},
        "stage_reached": finished[-1] if finished else "",
        "failed_stage": next((s["name"] for s in stages if s["status"] == "failed"), ""),
        "stage_seconds": {s["name"]: s.get("seconds") for s in stages},
        "highest_level": highest_level(str(s.get("highest_level") or "") for s in stages),
        "supervisor_calls": int(g.get("supervisor_calls") or 0),
        "refusals": list(g.get("refused") or []),
        "notices": list(g.get("notices") or []),
        "usage": {
            "prompt_tokens": sum(int(t.get("prompt") or 0) for t in tokens),
            "completion_tokens": sum(int(t.get("completion") or 0) for t in tokens),
        },
    }


def run_case(case: Case, o: Options, generate: Generate, work: Path) -> dict[str, Any]:
    work.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix=f"{case.id}-", dir=work)).resolve()
    row: dict[str, Any] = {"passed": False, "score": 0.0, "hidden_rate": None, "own_rate": None}
    row |= {"gap": None, "metric": "hidden", "error": ""}
    try:
        project, tools, spec = scratch / "project", scratch / "tools", scratch / "spec.yaml"
        spec.write_text(case.spec.to_yaml(), encoding="utf-8")
        g = generate(new_argv(case, project, spec, o))
        if g.get("status") == "error" or not project.is_dir():
            row["error"] = f"llm-gate new did not start: {g.get('error') or 'no project'}"
            return row
        kept = of_generation(g)
        row |= {"generation": kept, "usage": kept.pop("usage")}
        if o.arm == "claude" and not (g.get("privacy") or {}).get("cloud_allowed"):
            why = (g.get("privacy") or {}).get("source")
            row["error"] = f"not the arm `claude`: the project stayed local ({why})"
            return row
        place = Place(project, o)
        own = own_checks(place)
        place.restore()
        hidden = hidden_checks(case, place, tools)
        row |= {"own": own, "own_rate": own_rate(own), "hidden": hidden}
        row |= {"hidden_rate": hidden["rate"], "score": hidden["rate"]}
        row["gap"] = round(row["own_rate"] - row["hidden_rate"], 3)
        row["passed"] = hidden["passed"] == hidden["total"]
        row["rebuild"] = rebuild(case, place, tools, hidden, kept["stages"])
        row["probes"] = run_probes(case, place, tools, own) if o.probes else []
        if o.keep:
            place.restore()
        return row
    finally:
        if o.keep:
            row["kept"] = str(scratch / "project")
            for name in ("pristine", "rebuild", "tools"):
                shutil.rmtree(scratch / name, ignore_errors=True)
        else:
            shutil.rmtree(scratch, ignore_errors=True)


# -- a run -----------------------------------------------------------------------------------


def run_cases(
    cases: Sequence[Case],
    o: Options,
    generate: Generate,
    *,
    work: Path,
    out_dir: Path,
    limits: Mapping[str, Any] | None = None,
    progress: Callable[[str], None] = lambda _t: None,
    should_stop: Callable[[], str] = lambda: "",
) -> Path:
    """One arm, one repeat, every case; the file is written after each case."""
    started = datetime.now(UTC)
    label = re.sub(r"[^\w.-]+", "_", o.name)
    run_id = f"{started:%Y%m%dT%H%M%SZ}-{label}-r{o.repeat}"
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{run_id}.json"
    t0 = time.monotonic()
    results: list[dict[str, Any]] = []

    def write(stopped: str = "") -> None:
        doc = {
            "run_id": run_id,
            "set": SET,
            "model": o.model,
            "deep_model": o.deep_model,
            "rag": o.knowledge,
            "arm": o.name,
            "generator_arm": o.arm,
            "repeat": o.repeat,
            "privacy": o.privacy,
            "limits": dict(limits or {}),
            "taskset": "generate-cases",
            "taskset_sha": set_digest(cases),
            "cases": {c.id: c.digest for c in cases},
            "started": started.isoformat(timespec="seconds"),
            "wall_s": round(time.monotonic() - t0, 1),
            "complete": len(results) == len(cases),
            "stopped": stopped,
            "summary": run.summarise(results),
            "results": results,
        }
        path.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", "utf-8")
        path.with_suffix(".md").write_text(report_md([doc]), "utf-8")

    for i, case in enumerate(cases, 1):
        if why := should_stop():
            progress(f"[{o.name} r{o.repeat}] stopped: {why}")
            write(why)
            return path
        t1 = time.monotonic()
        try:
            row = run_case(case, o, generate, work)
        except KeyboardInterrupt:
            write("interrupted")
            raise
        except Exception as e:
            log.exception("case %s failed", case.id)
            row = {"passed": False, "score": 0.0, "metric": "hidden"}
            row |= {"hidden_rate": None, "own_rate": None, "gap": None}
            row["error"] = f"harness: {type(e).__name__}: {e}"
        row |= {"id": case.id, "kind": SET, "language": case.language, "task_metric": "hidden"}
        row["seconds"] = round(time.monotonic() - t1, 1)
        results.append(row)
        write()
        said = row["error"] or f"hidden {row['hidden_rate']} own {row['own_rate']}"
        progress(f"[{o.name} r{o.repeat}] {i}/{len(cases)} {case.id} {said} {row['seconds']}s")
    return path


# -- the report ------------------------------------------------------------------------------


_LEGEND = (
    "hidden = share of the hidden checks that pass; own = share of the project's own tests "
    "that pass; gap = own − hidden (above 0: the project believes itself better than it is). "
    "full pass = runs in which every hidden check passed. "
    "ended at = the last finished stage, or the stage in which the generation failed. "
    "min = minutes of the generation; refusals = tool calls and setup commands that were refused. "
    "probes = what the project's own tests did when its program was broken: noticed, missed, "
    "not_reached (they never ran it: says nothing), no_baseline (they were not green before)."
)
_HEADER = (
    "| arm | case | runs | hidden | own | gap | full pass | min | highest level | Claude calls "
    "| refusals | ended at | rebuild | probes |"
)


def _spread(vals: Sequence[float], form: str = ".2f") -> str:
    if not vals:
        return "–"
    mean = f"{statistics.fmean(vals):{form}}"
    if len(vals) == 1 or min(vals) == max(vals):
        return mean
    return f"{mean} [{min(vals):{form}}–{max(vals):{form}}]"


def _counts(words: Sequence[str]) -> str:
    seen = {w: words.count(w) for w in dict.fromkeys(words)}
    return ", ".join(w if n == len(words) else f"{w} ×{n}" for w, n in seen.items()) or "–"


def _line(arm: str, case: str, rows: Sequence[Mapping[str, Any]]) -> str:
    good = [r for r in rows if r.get("hidden_rate") is not None]
    gens = [r["generation"] for r in good]
    rebuilt = [r["rebuild"]["ok"] for r in good if r["rebuild"]["ok"] is not None]
    probes: dict[str, list[str]] = {}
    for p in (p for r in good for p in r.get("probes") or []):
        probes.setdefault(str(p["probe"]), []).append(str(p["outcome"]))
    cells = [
        arm,
        case,
        f"{len(good)}"
        + (f" (+{len(rows) - len(good)} errors)" if len(rows) > len(good) else "")
        + (" (single run)" if 1 in Counter(str(r.get("id")) for r in good).values() else ""),
        _spread([float(r["hidden_rate"]) for r in good]),
        _spread([float(r["own_rate"]) for r in good]),
        _spread([float(r["gap"]) for r in good], "+.2f"),
        f"{sum(bool(r.get('passed')) for r in good)}/{len(good)}" if good else "–",
        _spread([float(g["wall_s"] or 0) / 60 for g in gens], ".0f"),
        highest_level(g["highest_level"] for g in gens) or "–",
        _spread([float(g["supervisor_calls"]) for g in gens], ".0f"),
        _spread([float(len(g["refusals"])) for g in gens], ".0f"),
        _counts([_ended(g) for g in sorted(gens, key=_stage)]),
        f"{sum(rebuilt)}/{len(rebuilt)}" if rebuilt else "–",
        "; ".join(f"{kind}: {_counts(sorted(got))}" for kind, got in probes.items()) or "–",
    ]
    return "| " + " | ".join(cells) + " |"


def _failed_stage(g: Mapping[str, Any]) -> str:
    """Older result files hold the stages only."""
    return next((str(n) for n, s in (g.get("stages") or {}).items() if s == "failed"), "")


def _ended(g: Mapping[str, Any]) -> str:
    failed = _failed_stage(g)
    return f"{failed} failed" if failed else str(g["stage_reached"] or "none")


def _stage(g: Mapping[str, Any]) -> int:
    name = g["stage_reached"]
    return STAGES.index(name) if name in STAGES else -1


def report_md(runs: Sequence[Mapping[str, Any]]) -> str:
    """The table over result files: per arm and case, mean [min–max] over repeats."""
    arms: dict[str, list[Mapping[str, Any]]] = {}
    for r in runs:
        arms.setdefault(str(r["arm"]), []).append(r)
    lines = [
        "# Generation benchmark",
        "",
        _LEGEND,
        "",
        _HEADER,
        "|" + "---|" * 14,
    ]
    for arm, rs in arms.items():
        rows = [x for r in rs for x in r["results"]]
        ids = list(dict.fromkeys(str(x["id"]) for x in rows))
        lines += [_line(arm, i, [x for x in rows if x["id"] == i]) for i in ids]
        if len(ids) > 1:
            lines.append(_line(arm, "**all**", rows))
    notes = []
    same = {"taskset_sha": "cases", "privacy": "privacy class", "rag": "knowledge base"}
    same |= {"limits": "limits"}
    if mixed := [name for k, name in same.items() if len({str(r.get(k)) for r in runs}) > 1]:
        notes.append(f"**Not comparable as they are:** the runs differ in {', '.join(mixed)}.")
    for arm, rs in arms.items():
        if len({str(r.get("deep_model")) for r in rs}) > 1:
            notes.append(f"**{arm} mixes runs with different deep models.**")
    errors = [
        f"{r['run_id']} {x['id']}: {str(x['error']).splitlines()[0][:200]}"
        for r in runs
        for x in r["results"]
        if x.get("error")
    ]
    if errors:
        notes.append("Not counted (the generation never ran, or the harness failed):")
        notes += [f"* {e}" for e in errors]
    if "(single run)" in "".join(lines):
        notes.append(
            "**A single run says little:** the same case can pass once and fail the next time. "
            "Use --repeats 3 or more."
        )
    failed = [
        f"{r['run_id']} {x['id']}: {_failed_stage(g)}: "
        + (str(g.get("error") or "").splitlines() or ["no reason given"])[0][:200]
        for r in runs
        for x in r["results"]
        if (g := x.get("generation")) and _failed_stage(g)
    ]
    if failed:
        notes.append("Generations that failed (counted, judged as they were left):")
        notes += [f"* {f}" for f in failed]
    silent = [
        f"{r['run_id']} {x['id']}, {p['probe']}: {p['outcome']}; {p['why']}"
        for r in runs
        for x in r["results"]
        for p in x.get("probes") or []
        if p.get("why")
    ]
    if silent:
        notes.append("Probes that say nothing, and why:")
        notes += [f"* {s}" for s in silent]
    if part := [str(r["run_id"]) for r in runs if not r.get("complete")]:
        notes.append(f"Incomplete runs (partial numbers): {', '.join(part)}")
    return "\n".join([*lines, *([""] if notes else []), *notes]) + "\n"


__all__ = [
    "ARMS",
    "Generate",
    "Interrupted",
    "Options",
    "hidden_checks",
    "new_argv",
    "own_checks",
    "own_rate",
    "refusal",
    "report_md",
    "run_case",
    "run_cases",
    "run_new",
]

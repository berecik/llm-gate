# SPDX-License-Identifier: AGPL-3.0-or-later
"""The cases of the generation benchmark: a synthetic specification and hidden
checks as data (``generate_cases/*.yaml``; the format: docs/EVAL.md §8).

The generator sees the specification only. The checks can be fair only when the
specification fixes everything they rely on, so :func:`parse_case` refuses a
case whose start command, port variable, route, status, field, option or exit
code is not in the specification's text.
"""

from __future__ import annotations

import hashlib
import json
import re
import shlex
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from llm_gate.agent.spec import ProjectSpec, SetupStep, SpecError, missing, parse_spec

CASES_DIR = Path(__file__).parent / "generate_cases"
CASE_VERSION = 1
FIRST_PORT = 8101
METHODS = ("GET", "POST", "PUT", "PATCH", "DELETE")

_ID = re.compile(r"[a-z][a-z0-9-]{0,40}")
_VAR = re.compile(r"\$\{([\w.-]+)\}")
_ROUTE = re.compile(rf"\b({'|'.join(METHODS)})\s+(/[\w{{}}/.\-]*)")

_CASE = ("version", "id", "title", "language", "spec", "start", "command", "checks", "rebuild")
_START = ("service", "command", "port_env", "env", "ready")
_CHECK = ("id", "feature", "steps")
_REQUEST = ("to", "method", "path", "headers", "json", "body")
_RUN = ("args", "stdin", "files")
_HTTP_EXPECT = ("status", "headers", "body_contains", "json", "json_contains", "json_lacks", "save")
_RUN_EXPECT = ("exit", "stdout", "stdout_contains", "stderr_contains")


class CaseError(ValueError):
    """A case that cannot be used; the message says why."""


@dataclass(frozen=True)
class Start:
    """How one service is started: ``command`` in the service's folder."""

    service: str
    command: str
    cwd: str
    port_env: str
    port: int
    env: dict[str, str]
    ready: dict[str, Any]

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}"


@dataclass(frozen=True)
class Case:
    id: str
    title: str
    language: str
    spec: ProjectSpec
    checks: list[dict[str, Any]]
    start: list[Start] = field(default_factory=list)
    command: str = ""  # a command-line tool: what every ``run`` begins with
    rebuild: list[SetupStep] = field(default_factory=list)
    digest: str = ""

    @property
    def http(self) -> bool:
        return bool(self.start)


def _map(v: Any, where: str, known: Sequence[str], needed: Sequence[str] = ()) -> dict[str, Any]:
    if not isinstance(v, Mapping):
        raise CaseError(f"{where} must be a mapping")
    if extra := sorted(str(k) for k in v if k not in known):
        raise CaseError(f"{where} has unknown keys: {', '.join(extra)} (known: {', '.join(known)})")
    if gone := [k for k in needed if v.get(k) in (None, "", [])]:
        raise CaseError(f"{where} needs {', '.join(gone)}")
    return {str(k): x for k, x in v.items()}


def _list(v: Any, where: str) -> list[Any]:
    if not isinstance(v, list):
        raise CaseError(f"{where} must be a list")
    return v


def _int(v: Any, where: str) -> int:
    if not isinstance(v, int) or isinstance(v, bool):
        raise CaseError(f"{where} must be a number")
    return v


def _strings(v: Any) -> Iterator[str]:
    if isinstance(v, str):
        yield v
    elif isinstance(v, Mapping):
        for x in v.values():
            yield from _strings(x)
    elif isinstance(v, list):
        for x in v:
            yield from _strings(x)


def _keys(v: Any) -> Iterator[str]:
    if isinstance(v, Mapping):
        for k, x in v.items():
            yield str(k)
            yield from _keys(x)
    elif isinstance(v, list):
        for x in v:
            yield from _keys(x)


class _Told:
    """What the specification tells the generator about the visible interface."""

    def __init__(self, spec: ProjectSpec) -> None:
        d = spec.as_dict()
        for k in ("setup", "conventions", "assumptions"):
            d.pop(k)
        self.text = "\n".join(_strings(d))
        self.routes = {(m, p.rstrip(".")) for m, p in _ROUTE.findall(self.text)}

    def word(self, w: str) -> bool:
        return re.search(rf"(?<![\w-]){re.escape(w)}(?![\w-])", self.text) is not None

    def route(self, method: str, path: str) -> bool:
        path = path.partition("?")[0]
        for m, template in self.routes:
            parts = re.split(r"\{\w+\}", template)
            if m == method and re.fullmatch("[^/]+".join(map(re.escape, parts)), path):
                return True
        return False


def _start(raw: Any, spec: ProjectSpec, told: _Told) -> list[Start]:
    places = {s.id: s.path for s in spec.services}
    out: list[Start] = []
    for i, x in enumerate(_list(raw, "start"), 1):
        where = f"start[{i}]"
        s = _map(x, where, _START, ("service", "command", "port_env", "ready"))
        if s["service"] not in places or s["service"] in [o.service for o in out]:
            raise CaseError(f"{where}: unknown or repeated service {s['service']!r}")
        ready = _map(s["ready"], f"{where}.ready", ("path", "status"), ("path", "status"))
        env = {str(k): str(v) for k, v in (s.get("env") or {}).items()}
        command, port_env = str(s["command"]), str(s["port_env"])
        if len(shlex.split(command)) < 1 or command != shlex.join(shlex.split(command)):
            raise CaseError(f"{where}.command must be one plain command: {command!r}")
        if command not in told.text:
            raise CaseError(f"{where}: the specification does not fix the command `{command}`")
        if gone := [n for n in (port_env, *env) if not told.word(n)]:
            raise CaseError(f"{where}: the specification does not name {', '.join(gone)}")
        if not told.route("GET", str(ready["path"])):
            raise CaseError(f"{where}: the specification does not name GET {ready['path']}")
        _int(ready["status"], f"{where}.ready.status")
        port = FIRST_PORT + i - 1
        out.append(Start(s["service"], command, places[s["service"]], port_env, port, env, ready))
    known = {f"{s.service}.url" for s in out}
    for o in out:
        _vars(o.env, known, f"start of {o.service}")
    return out


def _vars(value: Any, known: set[str], where: str) -> None:
    for t in _strings(value):
        if gone := sorted({v for v in _VAR.findall(t)} - known):
            raise CaseError(f"{where} uses unknown names: {', '.join(gone)}")


def _http_step(step: dict[str, Any], where: str, starts: list[Start], told: _Told) -> None:
    r = _map(step["request"], f"{where}.request", _REQUEST, ("to", "method", "path"))
    e = _map(step["expect"], f"{where}.expect", _HTTP_EXPECT, ("status",))
    if r["to"] not in [s.service for s in starts]:
        raise CaseError(f"{where}: {r['to']!r} is not a started service")
    if not told.route(str(r["method"]), str(r["path"])):
        raise CaseError(f"{where}: the specification does not name {r['method']} {r['path']}")
    if not told.word(str(_int(e["status"], f"{where}.expect.status"))):
        raise CaseError(f"{where}: the specification does not name the status {e['status']}")
    fields = [
        *_keys(e.get("json")),
        *_keys(e.get("json_contains")),
        *_keys(e.get("json_lacks")),
        *(str(v) for v in (e.get("save") or {}).values()),
        *(str(k) for k in (e.get("headers") or {})),
    ]
    if gone := sorted({f for f in fields if not told.word(f)}):
        raise CaseError(f"{where}: the specification does not name the field {', '.join(gone)}")
    if gone := [str(t) for t in e.get("body_contains") or [] if str(t) not in told.text]:
        raise CaseError(f"{where}: the specification does not name {', '.join(gone)}")


def _run_step(step: dict[str, Any], where: str, command: str, told: _Told) -> None:
    r = _map(step["run"], f"{where}.run", _RUN)
    e = _map(step["expect"], f"{where}.expect", _RUN_EXPECT, ("exit",))
    if not command:
        raise CaseError(f"{where}: a `run` step needs the case's `command`")
    code = _int(e["exit"], f"{where}.expect.exit")
    if not told.word(str(code)):
        raise CaseError(f"{where}: the specification does not name the exit code {code}")
    for name in r.get("files") or {}:
        if not re.fullmatch(r"[\w-][\w.-]*", str(name)):
            raise CaseError(f"{where}: {name!r} is not a plain file name")
    options = [w for w in shlex.split(str(r.get("args") or "")) if re.match(r"--?[a-z]", w)]
    if gone := [o for o in options if not told.word(o.partition("=")[0])]:
        raise CaseError(f"{where}: the specification does not name {', '.join(gone)}")
    if gone := [str(t) for t in e.get("stderr_contains") or [] if str(t) not in told.text]:
        raise CaseError(f"{where}: the specification does not name {', '.join(gone)}")


def _checks(
    raw: Any, spec: ProjectSpec, starts: list[Start], command: str, told: _Told
) -> list[dict[str, Any]]:
    features = [f.id for f in spec.features]
    out: list[dict[str, Any]] = []
    for i, x in enumerate(_list(raw, "checks"), 1):
        c = _map(x, f"checks[{i}]", _CHECK, _CHECK)
        if not _ID.fullmatch(str(c["id"])) or c["id"] in [o["id"] for o in out]:
            raise CaseError(f"checks[{i}]: the id {c['id']!r} is not usable or repeated")
        if c["feature"] not in features:
            raise CaseError(f"check {c['id']}: unknown feature {c['feature']!r}")
        known = {"tmp", *(f"{s.service}.url" for s in starts)}
        steps = []
        for j, y in enumerate(_list(c["steps"], f"check {c['id']}: steps"), 1):
            where = f"check {c['id']}, step {j}"
            step = _map(y, where, ("request", "run", "expect"), ("expect",))
            if ("request" in step) == ("run" in step):
                raise CaseError(f"{where} needs either `request` or `run`")
            _vars({k: v for k, v in step.items()}, known, where)
            if "request" in step:
                _http_step(step, where, starts, told)
                known |= set(step["expect"].get("save") or {})
            else:
                _run_step(step, where, command, told)
                args = str(step["run"].get("args") or "")
                step["run"] = {**step["run"], "command": f"{command} {args}".strip()}
            steps.append(step)
        out.append({**c, "steps": steps})
    if gone := [f for f in features if f not in [c["feature"] for c in out]]:
        raise CaseError(f"no hidden check for the features {', '.join(gone)}")
    return out


def parse_case(data: Any) -> Case:
    d = _map(data, "the case", _CASE, ("id", "title", "language", "spec", "checks"))
    if d.get("version") != CASE_VERSION:
        raise CaseError(f"version must be {CASE_VERSION}")
    if not _ID.fullmatch(str(d["id"])):
        raise CaseError(f"id must be a short lower-case name, not {d['id']!r}")
    try:
        spec = parse_spec(d["spec"])
        if gaps := missing(spec):
            raise SpecError("; ".join(gaps))
        # The same reader as for a specification: plain folders, one-line commands.
        steps = parse_spec({"name": "x", "setup": d.get("rebuild") or []}).setup
    except SpecError as exc:
        raise CaseError(f"spec: {exc}") from exc
    if spec.privacy != "private":
        raise CaseError("spec: leave privacy out; the operator chooses it for a run")
    command = str(d.get("command") or "")
    if bool(command) == bool(d.get("start")):
        raise CaseError("a case needs either `start` (services) or `command` (a tool)")
    told = _Told(spec)
    if command and (command not in told.text or command != shlex.join(shlex.split(command))):
        raise CaseError(f"the specification does not fix the plain command `{command}`")
    starts = _start(d.get("start") or [], spec, told)
    checks = _checks(d["checks"], spec, starts, command, told)
    raw = json.dumps(data, sort_keys=True, ensure_ascii=False).encode()
    return Case(
        id=str(d["id"]),
        title=str(d["title"]),
        language=str(d["language"]),
        spec=spec,
        checks=checks,
        start=starts,
        command=command,
        rebuild=steps,
        digest=hashlib.sha256(raw).hexdigest()[:16],
    )


def load_cases(folder: Path = CASES_DIR, only: Sequence[str] = ()) -> list[Case]:
    """The cases of ``folder`` in the order of their file names."""
    out: list[Case] = []
    for p in sorted(folder.glob("*.yaml")):
        try:
            case = parse_case(yaml.safe_load(p.read_text(encoding="utf-8")))
        except (CaseError, OSError, UnicodeDecodeError, yaml.YAMLError) as exc:
            raise CaseError(f"{p.name}: {exc}") from exc
        if case.id in [c.id for c in out]:
            raise CaseError(f"{p.name}: the id {case.id} is there twice")
        out.append(case)
    if not out:
        raise CaseError(f"no cases in {folder}")
    if gone := sorted(set(only) - {c.id for c in out}):
        known = ", ".join(c.id for c in out)
        raise CaseError(f"unknown case {', '.join(gone)} (known: {known})")
    return [c for c in out if not only or c.id in only]


def set_digest(cases: Sequence[Case]) -> str:
    return hashlib.sha256("".join(sorted(c.digest for c in cases)).encode()).hexdigest()[:16]


__all__ = ["CASES_DIR", "Case", "CaseError", "Start", "load_cases", "parse_case", "set_digest"]

# SPDX-License-Identifier: AGPL-3.0-or-later
"""The specification of a module that is added to an existing project (``llm-gate
add``): like that of a new project (:mod:`.spec`), with one service, the keys it adds
to the shared environment, and the patches to existing services it would need. It is kept
as ``.llm-gate/modules/<id>.yaml``. The format: docs/NEW-PROJECT.md §9.

A specification approves nothing: ``approved`` of a patch or of a generator
(:mod:`.owned`) is the person's word alone, so it is dropped when a specification is read.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import PurePosixPath
from typing import Any

import yaml

from llm_gate.agent import owned
from llm_gate.agent.projectmap import ProjectMap, env_key, is_example_env, propose_path
from llm_gate.agent.projectmap import propose_port as _port_for
from llm_gate.agent.recipes import KINDS
from llm_gate.agent.spec import (
    _TEXT,
    Contract,
    ProjectSpec,
    SpecError,
    _id,
    _items,
    _path,
    _text,
    _texts,
    _unique,
    missing,
    parse_spec,
)
from llm_gate.agent.topics import kind_of
from llm_gate.knowledge.secrets import is_forbidden

MODULES = ".llm-gate/modules"
#: Kinds whose files end up with people who may read them.
CLIENTS = ("web", "mobile")
_MODULE = ("id", "path", "stack", "role", "depends_on", "kind", "port")
_ROUTE = ("method", "path", "summary", "request", "response", "auth", "source")


@dataclass
class EnvKey:
    name: str
    public: bool = False  # False = a secret: never in a client
    why: str = ""
    example: str = ""  # of a public key only


@dataclass
class Patch:
    """A change to what is there already. Nobody makes it without the person's yes."""

    id: str
    service: str
    files: list[str]
    change: str
    reason: str
    without: str = ""  # what does not work when it is refused
    approved: bool = False


@dataclass
class ModuleSpec(ProjectSpec):
    kind: str = ""
    port: int | None = None
    env: list[EnvKey] = field(default_factory=list)
    patches: list[Patch] = field(default_factory=list)
    #: Commands that own folders outside the module (:mod:`.owned`).
    generators: list[owned.TreeGenerator] = field(default_factory=list)
    #: Routes of the existing service, read from its code: its contract file is made of them.
    derived: list[dict[str, Any]] = field(default_factory=list)

    @property
    def id(self) -> str:
        return self.services[0].id if self.services else self.name

    @property
    def path(self) -> str:
        return self.services[0].path if self.services else "."

    @property
    def client(self) -> bool:
        return self.kind in CLIENTS

    @property
    def live(self) -> bool:
        """Does one test have to drive it against an existing service?"""
        return bool(self.services and self.services[0].depends_on)

    def provided(self) -> list[str]:
        return [c.path for c in self.contracts if c.provider == self.id]

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for k in ("services", "name", "privacy", "kind", "port", "version"):
            d.pop(k)
        module = asdict(self.services[0]) if self.services else {}
        if module:
            module["kind"] = self.kind
            if self.port is not None:
                module["port"] = self.port
        return {"version": self.version, "module": module, **d}

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.as_dict(), sort_keys=False, allow_unicode=True, width=88)


def spec_file(module: str) -> str:
    return f"{MODULES}/{module}.yaml"


def map_file(module: str) -> str:
    return f"{MODULES}/{module}.map.yaml"


#: How the `change` of a patch begins that changes nothing …
_NO_CHANGE = re.compile(
    r"[\W_]*(?:none(?! of\b)|no changes?|nothing|n/a|not needed|not required)(?![\w-])",
    re.IGNORECASE,
)
#: … unless its first sentence takes that back ("nothing but the CORS origin").
_YET = re.compile(r"\b(?:but|except|other than|apart from)\b", re.IGNORECASE)


def _no_change(change: str) -> bool:
    first = re.split(r"[.!?](?:\s|$)|\n", change.lstrip(" \t\n.*_-"), maxsplit=1)[0]
    return not change or bool(_NO_CHANGE.match(change) and not _YET.search(first))


def _as_notes(service: str, texts: list[str]) -> list[str]:
    """What a patch without a change said, whole, for the assumptions of the plan."""
    head = f"no change to {service or 'the project'} is needed"
    body = " ".join(t for t in texts if t)
    size = _TEXT - len(head) - 2
    return [f"{head}: {body[i : i + size]}" for i in range(0, len(body), size)] or [head]


def _flag(v: Any, where: str) -> bool:
    if not isinstance(v, bool):
        raise SpecError(f"{where} must be true or false")
    return v


def parse_module(data: Any, m: ProjectMap, *, default_id: str = "") -> ModuleSpec:
    """A specification from YAML or JSON data, completed by what the project says: the
    folder, the port and the contract when they are not given. What is wrong with it in this
    project is told by :func:`module_problems`."""
    if not isinstance(data, Mapping):
        raise SpecError("the specification must be a mapping")
    d = {k: v for k, v in data.items() if k not in ("name", "privacy")}
    own = {k: d.pop(k, None) for k in ("module", "env", "patches", "generators", "derived")}
    if "services" in d:
        raise SpecError('one module is added at a time: use "module", not "services"')
    row = own["module"] or {}
    if not isinstance(row, Mapping):
        raise SpecError("module must be a mapping")
    if extra := sorted(str(k) for k in row if k not in _MODULE):
        raise SpecError(
            f"module has unknown keys: {', '.join(extra)} (known: {', '.join(_MODULE)})"
        )
    service = {k: v for k, v in row.items() if k not in ("kind", "port")}
    sid = _id(service.get("id") or default_id, "module.id") if row else ""
    if row:
        service["id"] = sid
        if str(service.get("path") or "") in ("", "."):
            service["path"] = propose_path(m, sid)
    there = [s.id for s in m.services]
    base = parse_spec(
        {"name": sid or "module", **d, "services": [service] if row else []}, there=there
    )
    kind = _text(row.get("kind"), "module.kind", 20).lower()
    if kind and kind not in KINDS:
        raise SpecError(f"module.kind must be one of {', '.join(KINDS)}")
    if not kind and row:
        kind = kind_of(f"{row.get('stack') or ''} {row.get('role') or ''}")
    port = row.get("port")
    if port is None and row:
        port = _port_for(m, kind)
    if port is not None and (
        isinstance(port, bool) or not isinstance(port, int) or not 1023 < port < 65536
    ):
        raise SpecError("module.port must be a number from 1024 to 65535")

    env = []
    for i, e in enumerate(_items(own["env"], "env", ("name", "public", "why", "example")), 1):
        name = _text(e.get("name"), f"env[{i}].name", 80)
        if not re.fullmatch(r"[A-Za-z_]\w*", name):
            raise SpecError(f"env[{i}].name is no name of an environment variable: {name!r}")
        public = _flag(e.get("public", False), f"env[{i}].public")
        example = _text(e.get("example"), f"env[{i}].example", 200)
        if "\n" in example:
            raise SpecError(f"env[{i}].example must be one line")
        if public and env_key(name)["secret"]:
            raise SpecError(f"env[{i}]: {name} is named like a secret, so it cannot be public")
        if example and not public:
            raise SpecError(f"env[{i}]: a key that is not public has no example value")
        env.append(EnvKey(name, public, _text(e.get("why"), f"env[{i}].why", 300), example))
    _unique([e.name for e in env], "env")

    patches: list[Patch] = []
    known = tuple(k for k in Patch.__dataclass_fields__)
    for i, p in enumerate(_items(own["patches"], "patches", known), 1):
        of, change, reason, without = (
            _text(p.get(k), f"patches[{i}].{k}", limit)
            for k, limit in (
                ("service", 60),
                ("change", _TEXT),
                ("reason", _TEXT),
                ("without", _TEXT),
            )
        )
        if _no_change(change):
            said = _as_notes(of, [change, reason, without])
            base.assumptions += [x for x in said if x not in base.assumptions]
            continue
        files = [
            _path(f, f"patches[{i}].files", dot=False)
            for f in _texts(p.get("files"), f"patches[{i}].files")
        ]
        patches.append(
            Patch(
                _id(p.get("id") or f"p{i}", f"patches[{i}].id"),
                of,
                files,
                change,
                reason,
                without,
            )
        )
    _unique([p.id for p in patches], "patches")

    derived = []
    for r in _items(own["derived"], "derived", _ROUTE)[:200]:
        route: dict[str, Any] = {k: _text(r.get(k), f"derived.{k}", 400) for k in _ROUTE}
        route["auth"] = r.get("auth") is True
        derived.append(route)
    out = ModuleSpec(
        **{k: getattr(base, k) for k in ProjectSpec.__dataclass_fields__},
        kind=kind,
        port=port,
        env=env,
        patches=patches,
        generators=owned.parse(own["generators"]),
        derived=derived,
    )
    out.privacy = "private"  # not asked here: the project's own class counts
    _attach_contracts(out, m)
    return out


def _attach_contracts(spec: ModuleSpec, m: ProjectMap) -> None:
    """The real API of each service it uses: its contract file, else one made of the routes
    that were read from the code."""
    for used in spec.services[0].depends_on if spec.services else []:
        if any(c.provider == used for c in spec.contracts):
            continue
        for path in m.contracts_of(used)[:3]:
            _consume(spec, path, used)
        if not m.contracts_of(used) and m.derived.get(used):
            _consume(spec, derived_path(m, used), used)
            spec.derived = spec.derived or list(m.derived[used])


def _consume(spec: ModuleSpec, path: str, provider: str) -> None:
    spec.contracts.append(Contract(path, provider, [spec.id]))


def derived_path(m: ProjectMap, service: str) -> str:
    folder = next(
        (PurePosixPath(c["path"]).parent.as_posix() for c in m.contracts if "/" in c["path"]),
        "contracts",
    )
    return f"{folder}/{service}.yaml"


def module_problems(spec: ModuleSpec, m: ProjectMap, names: list[str]) -> list[str]:
    """What is still missing, or cannot be in this project (``names``: its files)."""
    out = [
        x.replace("services: at least one part to build", "module: what is added")
        for x in missing(spec)
    ]
    if not spec.services:
        return out
    if not spec.kind:
        out.append(f"module.kind: one of {', '.join(KINDS)}")
    sid, path = spec.id, spec.path
    if m.service(sid):
        out.append(f"module.id: the project has a service {sid!r} already")
    if any(n == path or n.startswith(f"{path}/") for n in names):
        out.append(f"module.path: {path} is there already; a module gets a folder of its own")
    if any(path.startswith(f"{s.path}/") for s in m.services if s.path != "."):
        out.append(f"module.path: {path} is inside an existing service")
    if PurePosixPath(path).parts[0] == "acceptance":
        out.append("module.path: acceptance/ is the folder of the tests")
    if spec.port is not None and spec.port in m.ports:
        out.append(f"module.port: {spec.port} is used by {m.ports[spec.port]}")
    have = set(names)
    for c in spec.contracts:
        if c.provider != sid and c.path not in have and not spec.derived:
            out.append(
                f"contracts {c.path}: this file of {c.provider} does not exist; name the real one, "
                'or list the routes you read in its code under "derived"'
            )
        if c.provider == sid and c.path in have:
            out.append(f"contracts {c.path}: this file exists already")
    for p in spec.patches:
        if not (p.files and p.change and p.reason):
            out.append(f"patches {p.id}: files, change and reason are needed")
        for f in p.files:
            if f == path or f.startswith(f"{path}/"):
                out.append(f"patches {p.id}: {f} belongs to the new module, that is no patch")
            elif f.split("/")[0] in ("acceptance", ".llm-gate"):
                out.append(f"patches {p.id}: {f} is not to be changed by a build")
            elif is_forbidden(f) and not is_example_env(f):
                out.append(f"patches {p.id}: {f} is a file for secrets")
    return out + generator_problems(spec, names)


def generator_problems(spec: ModuleSpec, names: Iterable[str]) -> list[str]:
    """Folders that a generator of ``spec`` may not own, by their names."""
    out, path, have = [], spec.path, set(names)
    patched = {f: p.id for p in spec.patches for f in p.files}
    for n_th, g in enumerate(spec.generators):
        where = f"generators {g.id}"
        for other in spec.generators[:n_th]:
            if both := [o for o in g.owns if any(owned.overlap(o, x) for x in other.owns)]:
                out.append(f"{where}: {both[0]} belongs to the generator {other.id} already")
        for f in [e for c in g.steps() for e in owned.entry_points(c.command, c.cwd)]:
            by = next((i for n, i in patched.items() if owned.within(n, f)), "")
            in_module = owned.within(f, path)
            if in_module or by:
                whose = f"the patch {by} changes" if by else f"is in {path}/, which agents write"
                out.append(
                    f"{where}: its command runs {f}, a file that {whose}. A generator must be "
                    "code that you have already"
                )
        if not g.owns:
            out.append(f"{where}: owns: at least one folder that the command writes")
        for o in g.owns:
            if why := owned.name_problem(o):
                out.append(f"{where}: {o} {why}")
            if path == o or path.startswith(f"{o}/"):
                out.append(
                    f"{where}: {o} holds the new module, which agents write; name only the "
                    "generated folders"
                )
        for p in spec.patches:
            if mine := [f for f in p.files if f in g.owns or g.owner_of(f)]:
                out.append(f"{where}: it owns {mine[0]}, so the patch {p.id} cannot change it")
        for c in spec.contracts:
            written = c.provider == spec.id or (spec.derived and c.path not in have)
            if written and g.owner_of(c.path):
                out.append(f"{where}: it owns {c.path}, a contract that an agent writes")
    return out


def contract_text(service: str, routes: list[dict[str, Any]]) -> str:
    """An OpenAPI file from routes that were read in the code of ``service``."""
    paths: dict[str, Any] = {}
    for r in routes:
        op: dict[str, Any] = {"summary": r["summary"] or f"{r['method']} {r['path']}"}
        if r["auth"]:
            op["security"] = [{"login": []}]
        if r["request"]:
            op["description"] = f"Request: {r['request']}"
        op["responses"] = {"default": {"description": r["response"] or "not read"}}
        op["x-source"] = r["source"]
        paths.setdefault(r["path"], {})[r["method"].lower()] = op
    head = (
        "# Derived from the code by llm-gate and a local model, and confirmed by the owner.\n"
        "# Where it differs from the service, the service is right: correct this file.\n"
    )
    info = {"title": service, "version": "0", "x-llm-gate": "derived"}
    doc = {"openapi": "3.1.0", "info": info, "paths": paths}
    if any(r["auth"] for r in routes):
        doc["components"] = {"securitySchemes": {"login": {"type": "http", "scheme": "bearer"}}}
    return head + yaml.safe_dump(doc, sort_keys=False, allow_unicode=True, width=88)


__all__ = [
    "CLIENTS",
    "MODULES",
    "EnvKey",
    "ModuleSpec",
    "Patch",
    "contract_text",
    "generator_problems",
    "map_file",
    "module_problems",
    "parse_module",
    "spec_file",
]

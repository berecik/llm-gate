# SPDX-License-Identifier: AGPL-3.0-or-later
"""The specification of a module that is added to an existing project (``llm-gate
add``): like that of a new project (:mod:`.spec`), with one service, the keys it adds
to the shared environment, and the patches to existing services it would need. It is kept
as ``.llm-gate/modules/<id>.yaml``. The format: docs/NEW-PROJECT.md §9.

A specification approves nothing: ``approved`` of a patch or of a generator
(:mod:`.owned`) is the person's word alone, so it is dropped when a specification is read.
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
from collections.abc import Container, Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import PurePosixPath
from typing import Any

import yaml

from llm_gate.agent import owned
from llm_gate.agent.judgekit import django_package, says_django
from llm_gate.agent.owned import link_in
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
    feature_rows,
    missing,
    parse_spec,
)
from llm_gate.agent.topics import kind_of_piece
from llm_gate.agent.webtext import visible
from llm_gate.knowledge.secrets import is_forbidden

MODULES = ".llm-gate/modules"
#: Kinds whose files end up with people who may read them.
CLIENTS = ("web", "mobile")
_MODULE = ("id", "path", "stack", "role", "depends_on", "kind", "port", "inside")
#: Folders that hold no source of the project: what is written there is lost, or changes
#: what is installed for all.
_NOT_OURS = frozenset(
    {*(".git", ".venv", "venv", "node_modules", "site-packages", "__pycache__")}
    | {*(".tox", "target", "dist", "build")}
)
_MANIFESTS = ("manage.py", "pyproject.toml", "setup.py", "package.json", "go.mod", "Cargo.toml") + (
    "pubspec.yaml",
)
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
    #: Of an app of a Django project: llm-gate itself writes the line in INSTALLED_APPS of
    #: the one file of this patch, before the tests are written (:mod:`.djangoapp`).
    installs_app: bool = False
    approved: bool | None = None  # None: nobody was asked

    @property
    def status(self) -> str:
        return {True: "approved", False: "refused", None: "not approved"}[self.approved]


@dataclass
class ModuleSpec(ProjectSpec):
    kind: str = ""
    port: int | None = None
    #: The existing service that the module is a part of: only then may it be in that folder.
    inside: str = ""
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
        for k in ("services", "name", "privacy", "kind", "port", "inside", "version"):
            d.pop(k)
        d["features"] = feature_rows(self.features)
        d["generators"] = [g.as_dict() for g in self.generators]
        module = asdict(self.services[0]) if self.services else {}
        if module:
            module["kind"] = self.kind
            if self.port is not None:
                module["port"] = self.port
            if self.inside:
                module["inside"] = self.inside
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


def _seen(text: str, where: str) -> None:
    """A person says yes to this text, so all of it can be seen: no control, zero-width or
    direction character. (A sign that only chooses the look of an emoji may stay.)"""
    for at, c in enumerate(text):
        hidden = unicodedata.category(c) in ("Cc", "Cf", "Cs", "Zl", "Zp") or not visible(c)
        if hidden and c not in "\n\t\ufe0e\ufe0f":
            raise SpecError(
                f"{where} has the invisible character U+{ord(c):04X} at position {at + 1} (line "
                f"{text.count(chr(10), 0, at) + 1}): take it out"
            )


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
    service = {k: v for k, v in row.items() if k not in ("kind", "port", "inside")}
    sid = _id(service.get("id") or default_id, "module.id") if row else ""
    inside = _id(row["inside"], "module.inside") if row.get("inside") else ""
    if row:
        service["id"] = sid
        if str(service.get("path") or "") in ("", "."):
            host = m.service(inside) if inside else None
            service["path"] = _inner_path(host.path, sid) if host else propose_path(m, sid)
    there = [s.id for s in m.services]
    base = parse_spec(
        {"name": sid or "module", **d, "services": [service] if row else []}, there=there
    )
    kind = _text(row.get("kind"), "module.kind", 20).lower()
    if kind and kind not in KINDS:
        raise SpecError(f"module.kind must be one of {', '.join(KINDS)}")
    if not kind and row:
        kind = kind_of_piece(str(row.get("stack") or ""), str(row.get("role") or ""))
    port = row.get("port")
    if port is None and row and not inside:  # a part of a service listens nowhere itself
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
        for k, shown in (("service", of), ("change", change), ("reason", reason)):
            _seen(shown, f"patches[{i}].{k}")
        _seen(without, f"patches[{i}].without")
        files = [
            owned._plain(_path(f, f"patches[{i}].files", dot=False), f"patches[{i}].files")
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
                _flag(p.get("installs_app", False), f"patches[{i}].installs_app"),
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
        inside=inside,
        env=env,
        patches=patches,
        generators=owned.parse(own["generators"]),
        derived=derived,
    )
    out.privacy = "private"  # not asked here: the project's own class counts
    _attach_contracts(out, m)
    return out


def _inner_path(host: str, sid: str) -> str:
    """A folder in the service that Python can import."""
    name = sid.replace("-", "_")
    return name if host == "." else f"{host}/{name}"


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
    if why := path_problem(path):
        out.append(f"module.path: {path} {why}")
    out += inside_problems(spec, m, names)
    out += django_problems(spec, names)
    if PurePosixPath(path).parts[0] == "acceptance":
        out.append("module.path: acceptance/ is the folder of the tests")
    if spec.port is not None and spec.port in m.ports:
        out.append(f"module.port: {spec.port} is used by {m.ports[spec.port]}")
    return out + kept_problems(spec, names)


def kept_problems(spec: ModuleSpec, names: Iterable[str], *, resumed: bool = False) -> list[str]:
    """What the contracts, patches and generators of ``spec`` may not say, also in a run that goes
    on. ``resumed``: a contract of the module may be there by now."""
    out, have = list[str](), set(names)
    for c in spec.contracts:
        if c.provider != spec.id and c.path not in have and not spec.derived:
            out.append(
                f"contracts {c.path}: this file of {c.provider} does not exist; name the real one, "
                'or list the routes you read in its code under "derived"'
            )
        if c.provider == spec.id and c.path in have and not resumed:
            out.append(f"contracts {c.path}: this file exists already")
    for p in spec.patches:
        if not (p.files and p.change and p.reason):
            out.append(f"patches {p.id}: files, change and reason are needed")
        out += [f"patches {p.id}: {f} {w}" for f in p.files if (w := patch_problem(f, spec.path))]
    return out + generator_problems(spec, have)


def patch_problem(name: str, module: str) -> str:
    """Why no patch may name the file ``name``; ``""`` = one may."""
    if owned.within(name, module):
        return "belongs to the new module, that is no patch"
    if any(owned.within(name, d) for d in ("acceptance", ".llm-gate", ".git")):
        return "is not to be changed by a build"
    if is_forbidden(name) and not is_example_env(name):
        return "is a file for secrets"
    return ""


#: What each stage that ends makes its work of. Patches and generators are looked at one by one.
_ASKED = ("module", "features", "contracts", "derived", "constraints", "conventions", "env")
READS: dict[str, tuple[str, ...]] = {
    "init": ("contracts", "derived"),
    "setup": ("module", "setup"),
    **dict.fromkeys(("judge", "build", "accept", "docs"), _ASKED),
}


def marks(spec: ModuleSpec) -> dict[str, str]:
    """Part of the specification → a mark, another one for each other content."""
    rows = spec.as_dict()
    return {
        k: hashlib.sha256(json.dumps(rows[k], sort_keys=True).encode()).hexdigest()
        for k in (*_ASKED, "setup")
    }


def spec_mark(spec: ModuleSpec) -> str:
    """The same for all of it, but for the person's word on its patches and generators."""
    rows = spec.as_dict()
    for k in ("patches", "generators"):
        rows[k] = [{x: v for x, v in r.items() if x != "approved"} for r in rows[k]]
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def path_problem(path: str) -> str:
    """Why no module may have the folder ``path``, by its name alone; ``""`` = it may."""
    for part in PurePosixPath(path).parts:
        if part.casefold() in _NOT_OURS or part.endswith(".egg-info"):
            return f"is in {part}/: installed packages, or what a build makes"
        if part.startswith("."):
            return f"is in the hidden folder {part}/"
    return ""


def app_of(spec: ModuleSpec, names: Iterable[str]) -> tuple[str, str]:
    """The folder of the Django project (of these files) that the module is an app of, and
    the name by which that imports it. ``("", "")`` = it is none. ``ValueError`` when it can
    have no such name."""
    have, path = set(names), PurePosixPath(spec.path)
    if not spec.services or not (spec.inside or says_django(spec.services[0].stack)):
        return "", ""
    home = next((f for f in path.parents if (f / "manage.py").as_posix() in have), None)
    return ("", "") if home is None else (str(home), django_package(spec.path, str(home)))


def django_problems(spec: ModuleSpec, names: Iterable[str]) -> list[str]:
    have, out, home = set(names), [], ""
    try:
        home, _ = app_of(spec, have)
        if spec.inside and "migrations" in PurePosixPath(spec.path).parts:
            out.append(f"module.path: {spec.path} is in the migrations of an app")
    except ValueError as exc:
        out.append(f"module.path: {exc}")
    asked = [p for p in spec.patches if p.installs_app]
    if len(asked) > 1:
        out.append(f"patches {', '.join(p.id for p in asked)}: only one can have installs_app")
    for p in asked:
        if not home and not out:
            out.append(f"patches {p.id}: installs_app is only for an app of a Django project")
        if len(p.files) != 1 or not p.files[0].endswith(".py") or p.files[0] not in have:
            out.append(
                f"patches {p.id}: with installs_app, files is exactly the one settings file "
                "that has INSTALLED_APPS"
            )
    return out


def inside_problems(spec: ModuleSpec, m: ProjectMap, names: Iterable[str]) -> list[str]:
    """A module may be in the folder of an existing service only as a named part of it, and
    only of a Django project: for others llm-gate knows no way to judge the part alone."""
    path, have = PurePosixPath(spec.path), set(names)
    around = [s for s in m.services if s.path != "." and path.is_relative_to(s.path)]
    around.sort(key=lambda s: -len(PurePosixPath(s.path).parts))  # the innermost first

    def django(top: str) -> bool:
        """Is there a ``manage.py`` between the module's folder and the service's?"""
        return any(
            (f / "manage.py").as_posix() in have for f in path.parents if f.is_relative_to(top)
        )

    if not spec.inside:
        return [
            f"module.path: {path} is inside an existing service"
            + (
                f". If the module is an app of that Django project, say so: `inside: {s.id}`"
                if django(s.path)
                else ""
            )
            for s in around[:1]
        ]
    host = m.service(spec.inside)
    if host is None:
        known = ", ".join(s.id for s in m.services) or "none"
        return [f"module.inside: the project has no service {spec.inside!r} (it has: {known})"]
    if host.path != "." and host not in around:
        return [f"module.path: {path} is not in {host.path}/, the folder of {host.id}"]
    if around and host is not around[0]:
        return [f"module.path: {path} is in the service {around[0].id}, not in {host.id} itself"]
    if not django(host.path):
        what = f"module.inside: no manage.py is above {path} in {host.id}. Only an app of a Django "
        what += "project can be a part of an existing service; give the module a folder beside it"
        return [what]
    # The map names no service within a service, so look for what would make it one.
    tops = [f for f in reversed(path.parents) if f.is_relative_to(host.path)]
    first = next(i for i, f in enumerate(tops) if (f / "manage.py").as_posix() in have)
    for f in tops[first + 1 :]:
        if own := next((n for n in _MANIFESTS if (f / n).as_posix() in have), ""):
            what = f"module.path: {path} is in {f}/, which has a {own} of its own: a program apart"
            return [f"{what} from {host.id}"]
    if spec_file(spec.id) in have:
        return [f"module.id: {spec_file(spec.id)} is there: a module {spec.id!r} was added before"]
    return []


def agent_places(spec: ModuleSpec, have: Container[str]) -> dict[str, str]:
    """What the agents of the run write apart from the files of patches, and how to call it."""
    tests = f"acceptance/{spec.id}"
    out = {spec.path: f"is in {spec.path}/, which agents write"}
    out |= dict.fromkeys(
        (tests, f"{tests}.mk"), "belongs to the module's tests, which agents write"
    )
    for c in spec.contracts:
        if c.provider == spec.id or (spec.derived and c.path not in have):
            out[c.path] = "is a contract that an agent writes"
    return out


def agents_write(spec: ModuleSpec, have: Container[str]) -> dict[str, str]:
    """:func:`agent_places`, and the files of patches."""
    patched = {f: f"the patch {p.id} changes" for p in spec.patches for f in p.files}
    return agent_places(spec, have) | patched


def generator_problems(spec: ModuleSpec, names: Iterable[str]) -> list[str]:
    """Folders and files that a generator of ``spec`` may not own, by their names."""
    out, path, have = [], spec.path, set(names)
    steps = [(x.id, step) for x in spec.generators for step in x.steps()]
    contracts, places = agent_places(spec, have), agents_write(spec, have)
    for n_th, g in enumerate(spec.generators):
        where = f"generators {g.id}"
        for other in spec.generators[:n_th]:
            theirs = other.everything
            if both := [o for o in g.everything if any(owned.overlap(o, x) for x in theirs)]:
                out.append(f"{where}: {both[0]} belongs to the generator {other.id} already")
        for step in g.steps():
            if why := owned.agents_code(step, places):
                out.append(f"{where}: its command {why}")
        for o in g.everything:
            for whose_id, step in steps:
                ran = owned.script_of(step.command)
                if ran and owned.within(ran, o):
                    whose = "its own" if whose_id == g.id else f"the generator {whose_id}'s"
                    out.append(f"{where}: it owns {o}, and {whose} command runs {ran}")
                    break
        if not g.everything:
            out.append(f"{where}: owns: at least one folder that the command writes")
        for o in g.owns:
            if why := owned.name_problem(o):
                out.append(f"{where}: {o} {why}")
            if path == o or path.startswith(f"{o}/"):
                out.append(
                    f"{where}: {o} holds the new module, which agents write; name only the "
                    "generated folders"
                )
        for f in g.owns_files:
            if why := owned.file_name_problem(f):
                out.append(f"{where}: {f} {why}")
            if owned.within(path, f):
                out.append(f"{where}: {f} is the folder of the new module")
            if owned.within(f, f"{path}/README.md"):
                out.append(f"{where}: {f} is written by an agent")
        for p in spec.patches:
            mine = [f for f in p.files if f in g.owns or g.owner_of(f)]
            mine += [f for f in g.owns_files if any(owned.overlap(f, x) for x in p.files)]
            if mine:
                out.append(f"{where}: it owns {mine[0]}, so the patch {p.id} cannot change it")
        for c in spec.contracts:
            if c.path in contracts and g.owner_of(c.path):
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
    "READS",
    "EnvKey",
    "ModuleSpec",
    "Patch",
    "agents_write",
    "app_of",
    "contract_text",
    "django_problems",
    "generator_problems",
    "kept_problems",
    "link_in",
    "map_file",
    "marks",
    "module_problems",
    "parse_module",
    "patch_problem",
    "path_problem",
    "spec_file",
    "spec_mark",
]

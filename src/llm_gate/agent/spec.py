# SPDX-License-Identifier: AGPL-3.0-or-later
"""The specification of a new project (``llm-gate new``): what the interview
fills in, the person confirms, and the generator builds from. It is kept in the
project as ``.llm-gate/project.yaml``. The format: docs/NEW-PROJECT.md §3."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field
from pathlib import PurePosixPath
from typing import Any

import yaml

SPEC_FILE = ".llm-gate/project.yaml"
SPEC_VERSION = 1
PRIVACY = ("private", "client", "shareable")

_NAME = re.compile(r"[a-z0-9][a-z0-9._-]{0,60}")
_ID = re.compile(r"[a-z][a-z0-9_-]{0,30}")
_TEXT = 2000
_CITATION = 240


class SpecError(ValueError):
    """The specification cannot be used; the message says why."""


@dataclass
class Service:
    id: str
    path: str = "."
    stack: str = ""
    role: str = ""
    depends_on: list[str] = field(default_factory=list)


@dataclass
class Contract:
    path: str
    provider: str = ""
    consumers: list[str] = field(default_factory=list)


@dataclass
class Feature:
    id: str
    text: str
    acceptance: list[str] = field(default_factory=list)
    #: Features that must be built before this one: it reads what they create.
    needs: list[str] = field(default_factory=list)
    #: The service whose tests show it; "" = llm-gate chooses by the acceptance lines.
    service: str = ""


@dataclass
class Convention:
    """How the person builds such things: a sentence and where it is from."""

    text: str
    source: str


@dataclass
class SetupStep:
    command: str
    cwd: str = "."
    why: str = ""


@dataclass
class ProjectSpec:
    name: str
    summary: str = ""
    privacy: str = "private"
    services: list[Service] = field(default_factory=list)
    contracts: list[Contract] = field(default_factory=list)
    features: list[Feature] = field(default_factory=list)
    constraints: list[str] = field(default_factory=list)
    conventions: list[Convention] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    setup: list[SetupStep] = field(default_factory=list)
    version: int = SPEC_VERSION

    def as_dict(self) -> dict[str, Any]:
        d = asdict(self)
        return {"version": d.pop("version"), **d, "features": feature_rows(self.features)}

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.as_dict(), sort_keys=False, allow_unicode=True, width=88)


#: What :mod:`.interview` writes under ``assumptions`` for the person to read: a question or a
#: topic that nobody settled. It says nothing about the project.
_UNSETTLED = re.compile(
    r"Not (?:answered|discussed)(?:, decided by the model)?:"
    r"|A topic of the recipe .+ was not discussed\.?$"
)


def decided(assumptions: Iterable[str]) -> list[str]:
    """The assumptions that say something about the project: without the open questions."""
    return [a for a in assumptions if not _UNSETTLED.match(a)]


def feature_rows(features: Iterable[Feature]) -> list[dict[str, Any]]:
    """As they stand in a specification: ``needs`` and ``service`` only where there is one."""
    return [
        {k: v for k, v in asdict(f).items() if v or k not in ("needs", "service")} for f in features
    ]


def needs_all(features: Iterable[Feature]) -> dict[str, set[str]]:
    """Feature → all that must be built before it, also by way of others.
    :class:`SpecError` for a feature that would have to wait for itself."""
    direct = {f.id: list(f.needs) for f in features}
    out: dict[str, set[str]] = {}
    for fid, first in direct.items():
        seen: set[str] = set()
        todo = list(first)
        while todo:
            n = todo.pop()
            if n not in seen:
                seen.add(n)
                todo += direct.get(n, [])
        if fid in seen:
            raise SpecError(f"features {fid}: it needs itself, by way of {', '.join(first)}")
        out[fid] = seen
    return out


# -- reading ---------------------------------------------------------------------------------


def _text(v: Any, where: str, limit: int = _TEXT) -> str:
    if v is None:
        return ""
    if isinstance(v, (dict, list)):
        raise SpecError(f"{where} must be text")
    out = str(v).strip()
    if len(out) > limit:
        raise SpecError(f"{where} is too long ({len(out)} characters; at most {limit})")
    return out


def _texts(v: Any, where: str) -> list[str]:
    if v is None:
        return []
    if not isinstance(v, list):
        raise SpecError(f"{where} must be a list")
    return [t for i, x in enumerate(v, 1) if (t := _text(x, f"{where}[{i}]"))]


def _items(v: Any, where: str, keys: tuple[str, ...]) -> list[dict[str, Any]]:
    if v is None:
        return []
    if not isinstance(v, list) or not all(isinstance(x, Mapping) for x in v):
        raise SpecError(f"{where} must be a list of mappings")
    for i, x in enumerate(v, 1):
        if extra := sorted(str(k) for k in x if k not in keys):
            raise SpecError(
                f"{where}[{i}] has unknown keys: {', '.join(extra)} (known: {', '.join(keys)})"
            )
    return [dict(x) for x in v]


def _path(v: Any, where: str, *, dot: bool = True) -> str:
    raw = _text(v, where, 200)
    p = PurePosixPath(raw or ".")
    if p.is_absolute() or ".." in p.parts or raw.startswith("~") or "\\" in raw:
        raise SpecError(f"{where} must be a path inside the project: {raw!r}")
    if p.parts and p.parts[0] in (".git", ".llm-gate"):
        raise SpecError(f"{where} may not be in {p.parts[0]}/")
    if any(c in raw for c in "*?[\n"):
        raise SpecError(f"{where} must be a plain path: {raw!r}")
    if not dot and str(p) == ".":
        raise SpecError(f"{where} is missing")
    return str(p)


def _id(v: Any, where: str) -> str:
    out = _text(v, where, 40).lower()
    if not _ID.fullmatch(out):
        raise SpecError(f"{where} must be a short lower-case id, not {out!r}")
    return out


def _unique(ids: list[str], where: str) -> None:
    if len(set(ids)) != len(ids):
        raise SpecError(f"{where}: ids are not unique")


def parse_spec(data: Any, *, there: Iterable[str] = ()) -> ProjectSpec:
    """A specification from YAML or JSON data. What is there must be right
    (:class:`SpecError`); what is still open is told by :func:`missing`.
    ``there``: services that exist already and may be named."""
    if not isinstance(data, Mapping):
        raise SpecError("the specification must be a mapping")
    known = tuple(ProjectSpec.__dataclass_fields__)
    if extra := sorted(str(k) for k in data if k not in known):
        raise SpecError(f"unknown keys: {', '.join(extra)} (known: {', '.join(known)})")
    if data.get("version", SPEC_VERSION) != SPEC_VERSION:
        raise SpecError(f"version must be {SPEC_VERSION}")
    name = _text(data.get("name"), "name", 80).lower().replace(" ", "-")
    if not _NAME.fullmatch(name):
        raise SpecError(f"name must be letters, digits, '-', '_' or '.', not {name!r}")
    privacy = _text(data.get("privacy") or "private", "privacy", 40)
    if privacy not in PRIVACY:
        raise SpecError(f"privacy must be one of {', '.join(PRIVACY)}")

    services = [
        Service(
            _id(s.get("id"), f"services[{i}].id"),
            _path(s.get("path"), f"services[{i}].path"),
            _text(s.get("stack"), f"services[{i}].stack"),
            _text(s.get("role"), f"services[{i}].role"),
            _texts(s.get("depends_on"), f"services[{i}].depends_on"),
        )
        for i, s in enumerate(
            _items(data.get("services"), "services", tuple(Service.__dataclass_fields__)), 1
        )
    ]
    ids = [s.id for s in services]
    _unique(ids, "services")
    places = [s.path for s in services]
    if len(set(places)) != len(places):
        raise SpecError("services: two services have the same path")
    contracts = [
        Contract(
            _path(c.get("path"), f"contracts[{i}].path", dot=False),
            _text(c.get("provider"), f"contracts[{i}].provider"),
            _texts(c.get("consumers"), f"contracts[{i}].consumers"),
        )
        for i, c in enumerate(
            _items(data.get("contracts"), "contracts", tuple(Contract.__dataclass_fields__)), 1
        )
    ]
    named = [(f"service {s.id}", d) for s in services for d in s.depends_on]
    named += [(f"contract {c.path}", x) for c in contracts for x in (c.provider, *c.consumers) if x]
    for who, ref in named:
        if ref not in (*ids, *there):
            raise SpecError(f"{who} names an unknown service: {ref!r}")
    features = [
        Feature(
            _id(f.get("id") or f"f{i}", f"features[{i}].id"),
            _text(f.get("text"), f"features[{i}].text"),
            _texts(f.get("acceptance"), f"features[{i}].acceptance"),
            _texts(f.get("needs"), f"features[{i}].needs"),
            _text(f.get("service"), f"features[{i}].service"),
        )
        for i, f in enumerate(
            _items(data.get("features"), "features", tuple(Feature.__dataclass_fields__)), 1
        )
    ]
    _unique([f.id for f in features], "features")
    for f in features:
        if unknown := [n for n in f.needs if n not in {x.id for x in features}]:
            raise SpecError(f"features {f.id} needs an unknown feature: {', '.join(unknown)}")
        if f.service and f.service not in (*ids, *there):
            raise SpecError(f"features {f.id} names an unknown service: {f.service!r}")
    needs_all(features)
    conventions = []
    for i, c in enumerate(
        _items(data.get("conventions"), "conventions", tuple(Convention.__dataclass_fields__)), 1
    ):
        conv = _text(c.get("text"), f"conventions[{i}].text", _CITATION)
        if "\n" in conv or "```" in conv:
            raise SpecError(f"conventions[{i}].text must be one sentence, not code")
        conventions.append(Convention(conv, _text(c.get("source"), f"conventions[{i}].source")))
    setup = []
    for i, s in enumerate(
        _items(data.get("setup"), "setup", tuple(SetupStep.__dataclass_fields__)), 1
    ):
        command = _text(s.get("command"), f"setup[{i}].command")
        if not command or not command.isprintable():  # what is shown is what runs
            raise SpecError(f"setup[{i}].command must be one line of printable characters")
        setup.append(
            SetupStep(
                command,
                _path(s.get("cwd"), f"setup[{i}].cwd"),
                _text(s.get("why"), f"setup[{i}].why"),
            )
        )
    return ProjectSpec(
        name=name,
        summary=_text(data.get("summary"), "summary"),
        privacy=privacy,
        services=services,
        contracts=contracts,
        features=features,
        constraints=_texts(data.get("constraints"), "constraints"),
        conventions=conventions,
        assumptions=_texts(data.get("assumptions"), "assumptions"),
        setup=setup,
    )


def load_spec(text: str) -> ProjectSpec:
    try:
        data = yaml.safe_load(text)
    except yaml.YAMLError as exc:
        raise SpecError(f"not readable as YAML: {exc}") from exc
    if isinstance(data, dict):  # `--spec-only --output json` puts them beside the specification
        data.pop("warnings", None)
    return parse_spec(data)


def missing(spec: ProjectSpec) -> list[str]:
    """What the specification still needs before anything can be built."""
    out = []
    if not spec.summary:
        out.append("summary: what the project is for")
    if not spec.services:
        out.append("services: at least one part to build")
    for s in spec.services:
        out += [f"services {s.id}: {k}" for k in ("stack", "role") if not getattr(s, k)]
    if any(s.depends_on for s in spec.services) and not spec.contracts:
        out.append("contracts: a service uses another one, so their interface needs a file")
    out += [f"contracts {c.path}: provider" for c in spec.contracts if not c.provider]
    if not spec.features:
        out.append("features: at least one thing it does")
    for f in spec.features:
        if not f.text:
            out.append(f"features {f.id}: text")
        if not f.acceptance:
            out.append(f"features {f.id}: acceptance (how one can see from outside that it works)")
    return out


__all__ = [
    "PRIVACY",
    "SPEC_FILE",
    "Contract",
    "Convention",
    "Feature",
    "ProjectSpec",
    "Service",
    "SetupStep",
    "SpecError",
    "decided",
    "feature_rows",
    "load_spec",
    "missing",
    "needs_all",
    "parse_spec",
]

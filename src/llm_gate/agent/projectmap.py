# SPDX-License-Identifier: AGPL-3.0-or-later
"""What an existing project is made of (``llm-gate add``): a map that the interview
and the builders get, so that nobody is asked what the project already says.

First without a model, from the files git knows (:func:`inspect_project`): manifests,
example environment files, compose, make targets, contracts. Then a local read-only
agent may add what only reading the code tells (:func:`look`); each route it names is held
against the file it says it is from.

The map is bounded, passes the redaction, and holds **names** of environment keys, never
a value. A ``.env`` file itself is not read here.
"""

from __future__ import annotations

import json
import re
import tomllib
from collections.abc import Callable, Iterable, Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath
from typing import Any

import yaml

from llm_gate.agent import plainyaml
from llm_gate.agent.checks import _MAKE_TARGET, ChecksError, discover
from llm_gate.agent.webtext import neutralise, one_line
from llm_gate.agent.workspace import git
from llm_gate.knowledge.secrets import is_forbidden, redact

MAP_CHARS = 12_000
#: Folders with other people's projects, copied in or installed.
_VENDORED = frozenset(
    ("vendor", "vendored", "third_party", "third-party", "node_modules", "site-packages", ".venv")
)
_MAX_FILE = 300_000
_MAX_READ = 400  # source files looked at for one question
_DEPTH = 4

_MANIFESTS = (
    ("pubspec.yaml", "Dart"),
    ("pyproject.toml", "Python"),
    ("manage.py", "Python"),
    ("requirements.txt", "Python"),
    ("setup.py", "Python"),
    ("package.json", "JavaScript"),
    ("go.mod", "Go"),
    ("Cargo.toml", "Rust"),
    ("pom.xml", "Java"),
    ("build.gradle", "Java"),
    ("build.gradle.kts", "Kotlin"),
    ("composer.json", "PHP"),
    ("Gemfile", "Ruby"),
)
#: dependency -> (how it is called, kind). The first that a service has names its kind.
_FRAMEWORKS: tuple[tuple[str, str, str], ...] = (
    ("flutter", "Flutter", "mobile"),
    ("expo", "Expo", "mobile"),
    ("react-native", "React Native", "mobile"),
    ("fastapi", "FastAPI", "backend"),
    ("djangorestframework", "Django REST framework", "backend"),
    ("django-ninja", "Django Ninja", "backend"),
    ("django", "Django", "backend"),
    ("flask", "Flask", "backend"),
    ("litestar", "Litestar", "backend"),
    ("starlette", "Starlette", "backend"),
    ("aiohttp", "aiohttp", "backend"),
    ("@nestjs/core", "NestJS", "backend"),
    ("express", "Express", "backend"),
    ("fastify", "Fastify", "backend"),
    ("koa", "Koa", "backend"),
    ("hono", "Hono", "backend"),
    ("github.com/gin-gonic/gin", "Gin", "backend"),
    ("github.com/labstack/echo/v4", "Echo", "backend"),
    ("github.com/go-chi/chi/v5", "chi", "backend"),
    ("axum", "axum", "backend"),
    ("actix-web", "Actix Web", "backend"),
    ("rocket", "Rocket", "backend"),
    ("rails", "Rails", "backend"),
    ("next", "Next.js", "web"),
    ("nuxt", "Nuxt", "web"),
    ("react", "React", "web"),
    ("vue", "Vue", "web"),
    ("svelte", "Svelte", "web"),
    ("@angular/core", "Angular", "web"),
    ("vite", "Vite", "web"),
    ("celery", "Celery", "worker"),
    ("typer", "Typer", "cli"),
    ("click", "Click", "cli"),
)
_AUTH = {
    "pyjwt": "JWT",
    "python-jose": "JWT",
    "djangorestframework-simplejwt": "JWT",
    "jsonwebtoken": "JWT",
    "github.com/golang-jwt/jwt/v5": "JWT",
    "fastapi-users": "fastapi-users",
    "django-allauth": "django-allauth",
    "authlib": "OAuth (Authlib)",
    "passport": "Passport",
    "next-auth": "NextAuth",
}
_ENV_EXAMPLE = re.compile(r"(^|.*\.)env\.(example|sample|template|dist|defaults)$|^example\.env$")
_SECRET_KEY = re.compile(
    r"SECRET|TOKEN|PASSWORD|PASSWD|\bPWD|PRIVATE|CREDENTIAL|SALT|HASH|DSN|KEY(_|$)|AUTH"
    r"|(DATABASE|DB|REDIS|MONGO|BROKER|AMQP)[A-Z_]*_?UR[IL]"
)
_PUBLIC_PREFIX = re.compile(r"^(VITE|NEXT_PUBLIC|REACT_APP|EXPO_PUBLIC|NUXT_PUBLIC|PUBLIC)_")
_SOURCE = (".py", ".js", ".ts", ".jsx", ".tsx", ".vue", ".svelte", ".go", ".rs", ".dart") + (
    ".java",
    ".kt",
    ".rb",
    ".php",
)
_CORS = re.compile(r"CORSMiddleware|allow_origins|CORS_[A-Z_]+|\bcors\s*\(|enableCors|AllowOrigin")
_CLIENT = re.compile(
    r"import\.meta\.env\.\w+|process\.env\.(?:NEXT_PUBLIC|REACT_APP|EXPO_PUBLIC)_\w+|baseURL"
    r"|axios\.create|String\.fromEnvironment"
)
_PORT = re.compile(
    r"(?:--port[= ]|\bport:\s*|\bEXPOSE\s+|\b\w*PORT\s*=\s*)[\"']?(\d{4,5})\b", re.IGNORECASE
)
_WORD = re.compile(r"[\w.-]{1,40}")
_METHODS = ("get", "post", "put", "patch", "delete", "head", "options")


@dataclass
class Found:
    """A service that is there."""

    id: str
    path: str
    kind: str  # recipes.KINDS, or "" = not known
    stack: str
    test: list[str] = field(default_factory=list)
    dependencies: list[str] = field(default_factory=list)


@dataclass
class ProjectMap:
    services: list[Found] = field(default_factory=list)
    #: path, provider (a service, or ""), auth, operations ("POST /login")
    contracts: list[dict[str, Any]] = field(default_factory=list)
    #: file, and its keys: name, secret, public
    env: list[dict[str, Any]] = field(default_factory=list)
    ports: dict[int, str] = field(default_factory=dict)
    make_targets: list[str] = field(default_factory=list)
    compose: list[str] = field(default_factory=list)
    checks: list[str] = field(default_factory=list)
    checks_source: str = "none"
    auth: list[str] = field(default_factory=list)
    cors: list[str] = field(default_factory=list)
    clients: list[str] = field(default_factory=list)  # how they reach the backend
    instructions: list[str] = field(default_factory=list)
    recipes: list[dict[str, Any]] = field(default_factory=list)
    unread: list[str] = field(default_factory=list)  # files that say more than is known here
    notes: list[str] = field(default_factory=list)  # a local model read these in the code
    #: service -> routes read from its code, when it has no contract
    derived: dict[str, list[dict[str, Any]]] = field(default_factory=dict)

    def service(self, sid: str) -> Found | None:
        return next((s for s in self.services if s.id == sid), None)

    def backends(self) -> list[Found]:
        return [s for s in self.services if s.kind == "backend"]

    def contracts_of(self, sid: str) -> list[str]:
        return [str(c["path"]) for c in self.contracts if c["provider"] == sid]

    def secret_keys(self) -> set[str]:
        return {k["name"] for f in self.env for k in f["keys"] if k["secret"]}

    def as_dict(self) -> dict[str, Any]:
        """Redacted, and cut until it is at most :data:`MAP_CHARS` long."""
        whole: dict[str, Any] = _clean(asdict(self))
        for s in whole["services"]:
            s["dependencies"] = s["dependencies"][:25]
        for most in (60, 30, 15, 8, 4, 2):
            out = {k: v for k, v in _shorter(whole, most).items() if v}
            if len(json.dumps(out, ensure_ascii=False)) <= MAP_CHARS:
                break
        return out

    def to_yaml(self) -> str:
        return yaml.safe_dump(self.as_dict(), sort_keys=False, allow_unicode=True, width=100)

    def answers(self) -> dict[str, str]:
        """The topics of the interview that the project itself settles."""
        out = {}
        if self.auth:
            out["auth"] = "; ".join(self.auth)
        if len(self.backends()) == 1:
            b = self.backends()[0]
            at = ", ".join(self.contracts_of(b.id)) or "routes read from its code"
            out["backend"] = f"{b.id} ({b.stack}), {at}"
        return {k: redact(one_line(v, 400)) for k, v in out.items()}


def _clean(v: Any) -> Any:
    if isinstance(v, str):
        return redact(one_line(v, 400))
    if isinstance(v, dict):
        return {(_clean(k) if isinstance(k, str) else k): _clean(x) for k, x in v.items()}
    return [_clean(x) for x in v] if isinstance(v, (list, tuple)) else v


def _shorter(v: Any, most: int) -> Any:
    if isinstance(v, dict):
        return {k: _shorter(x, most) for k, x in v.items()}
    if isinstance(v, list):
        cut = [_shorter(x, most) for x in v[:most]]
        more = len(v) - most
        return [*cut, f"… and {more} more"] if more > 0 and isinstance(v[0], str) else cut
    return v


# -- reading ---------------------------------------------------------------------------------


class _Files:
    """The project's files as git knows them. No link is followed: it may lead out."""

    def __init__(self, root: Path) -> None:
        self.root = root
        names = git(root, "ls-files", "-coz", "--exclude-standard").stdout.split("\0")
        self.names = sorted({n for n in names if n})
        self.unread: dict[str, str] = {}

    def yaml(self, name: str) -> Any:
        """The data of a YAML file; ``None`` and a line in ``unread`` when it is not read."""
        try:
            return plainyaml.load(self.text(name))
        except plainyaml.PlainYamlError as exc:
            self.unread[name] = one_line(str(exc), 200)
            return None

    def below(self, folder: str) -> Iterator[str]:
        head = "" if folder == "." else f"{folder}/"
        return (n for n in self.names if n.startswith(head))

    def text(self, name: str, *, example: bool = False) -> str:
        p = self.root / name
        try:
            inside = p.resolve(strict=True) == self.root / name
            if not inside or not p.is_file() or p.stat().st_size > _MAX_FILE:
                return ""
            if is_forbidden(name) and not example:
                return ""
            return p.read_text(encoding="utf-8", errors="replace")
        except (OSError, RuntimeError):
            return ""

    def grep(self, names: Iterable[str], rx: re.Pattern[str], most: int = 8) -> list[str]:
        out: list[str] = []
        left = _MAX_READ
        for n in names:
            if not n.endswith(_SOURCE):
                continue
            left -= 1
            if left < 0 or len(out) >= most:
                break
            for i, line in enumerate(self.text(n).splitlines(), 1):
                if rx.search(line):
                    out.append(f"{n}:{i}: {one_line(line, 160)}")
                    if len(out) >= most:
                        break
        return out


def _dep(name: str) -> str:
    return re.split(r"[\s\[<>=!~;@(]", name.strip(), maxsplit=1)[0].lower()


def _dependencies(files: _Files, folder: str) -> list[str]:
    def at(name: str) -> str:
        return files.text(name if folder == "." else f"{folder}/{name}")

    out: list[str] = []
    try:
        data = tomllib.loads(at("pyproject.toml"))
        project = data.get("project") or {}
        groups = [project.get("dependencies") or []]
        groups += list((project.get("optional-dependencies") or {}).values())
        groups += list((data.get("dependency-groups") or {}).values())
        out += [_dep(d) for g in groups for d in g if isinstance(d, str)]
        poetry = (data.get("tool") or {}).get("poetry") or {}
        out += [str(k).lower() for k in poetry.get("dependencies") or {} if k != "python"]
    except (tomllib.TOMLDecodeError, AttributeError, TypeError):
        pass
    for line in at("requirements.txt").splitlines():
        if line.strip() and line.strip()[0] not in "#-":
            out.append(_dep(line))
    try:
        data = json.loads(at("package.json") or "{}")
        for key in ("dependencies", "devDependencies"):
            out += [str(k).lower() for k in data.get(key) or {}]
    except (ValueError, AttributeError, TypeError):
        pass
    try:
        data = files.yaml("pubspec.yaml" if folder == "." else f"{folder}/pubspec.yaml") or {}
        for key in ("dependencies", "dev_dependencies"):
            out += [str(k).lower() for k in data.get(key) or {}]
    except (AttributeError, TypeError):
        pass
    out += re.findall(r"^\s*(?:require\s+)?([\w.-]+\.[a-z]+/\S+) v", at("go.mod"), re.MULTILINE)
    try:
        data = tomllib.loads(at("Cargo.toml"))
        out += [str(k).lower() for k in data.get("dependencies") or {}]
    except (tomllib.TOMLDecodeError, AttributeError, TypeError):
        pass
    out += [d.lower() for d in re.findall(r"^\s*gem [\"']([\w-]+)", at("Gemfile"), re.MULTILINE)]
    return list(dict.fromkeys(d for d in out if d))


def _foreign(files: _Files) -> Callable[[PurePosixPath], bool]:
    """Is this folder in a project of somebody else: a vendored one, or the place of a
    submodule, also where its files were copied in?"""
    paths = re.findall(r"^\s*path\s*=\s*(.+?)\s*$", files.text(".gitmodules"), re.MULTILINE)
    modules = {PurePosixPath(p.strip('"')) for p in paths}
    return lambda folder: (
        not _VENDORED.isdisjoint(x.lower() for x in folder.parts)
        or not modules.isdisjoint((folder, *folder.parents))
    )


def _services(root: Path, files: _Files) -> list[Found]:
    folders: dict[str, str] = {}  # folder -> language
    foreign = _foreign(files)
    for name in files.names:
        p = PurePosixPath(name)
        language = dict(_MANIFESTS).get(p.name)
        if language and len(p.parts) <= _DEPTH and not foreign(p.parent):
            folders.setdefault(p.parent.as_posix(), language)
    below = tuple(f"{f}/" for f in folders if f != ".")

    def code_at_root() -> bool:
        """Has the root code of its own, beside that of the services below it?"""
        return any(
            n.endswith(_SOURCE) and not n.startswith(below) and not foreign(PurePosixPath(n).parent)
            for n in files.names
        )

    out: list[Found] = []
    for folder in sorted(folders, key=lambda f: (f.count("/"), f)):
        if any(folder.startswith(f"{s.path}/") for s in out):
            continue  # android/ of a Flutter app
        deps = _dependencies(files, folder)
        known = [(label, kind) for dep, label, kind in _FRAMEWORKS if dep in deps]
        language = folders[folder]
        manage = "manage.py" if folder == "." else f"{folder}/manage.py"
        if manage in files.names and not any(kind == "backend" for _, kind in known):
            # Django may come with a package that builds on it, and no manifest names it then.
            known.insert(0, ("Django", "backend"))
            language = "Python"
        if folder == "." and below and not (known and code_at_root()):
            continue  # a workspace, or tools or requirements for all of them
        if any(n.endswith((".ts", ".tsx")) for n in files.below(folder)):
            language = "TypeScript" if language == "JavaScript" else language
        try:
            checks, _ = discover(root / folder)
        except ChecksError:
            checks = []
        main = known[0][1] if known else ""
        labels = [label for label, kind in known if kind == main][:3]
        sid = re.sub(r"[^a-z0-9_-]+", "-", PurePosixPath(folder).name.lower()).strip("-")
        if not re.match(r"[a-z]", sid):
            sid = "app"
        ids = {s.id for s in out}
        while sid in ids:
            sid += "-2"
        out.append(
            Found(
                sid[:30],
                folder,
                main,
                ", ".join([language, *labels]),
                [c.command for c in checks],
                deps,
            )
        )
    if len(out) > 1 and out[0].path == ".":  # a root with a framework and services below
        out.sort(key=lambda s: s.path != ".")
    return out


def _contracts(files: _Files, services: list[Found]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    names = re.compile(r"(^|/)(openapi|swagger)[\w.-]*\.(ya?ml|json)$", re.IGNORECASE)
    folder = re.compile(r"(^|/)(contracts?|schemas?|api-specs?)/[^/]+\.(ya?ml|json|graphql|proto)$")
    for n in files.names:
        if not (names.search(n) or folder.search(n)) or len(out) >= 20:
            continue
        data: Any = None
        if n.endswith((".yaml", ".yml")):
            data = files.yaml(n)
            if n in files.unread:
                continue
        elif n.endswith(".json"):
            try:
                data = json.loads(files.text(n))
            except (ValueError, RecursionError):
                continue
        data = data if isinstance(data, dict) else {}
        routes = data.get("paths")
        if not names.search(n) and not isinstance(routes, dict) and n.endswith((".json", "ml")):
            continue  # a JSON schema or a fixture is no interface of a service
        ops = [
            f"{m.upper()} {path}"
            for path, item in (routes.items() if isinstance(routes, dict) else ())
            if isinstance(item, dict)
            for m in item
            if str(m).lower() in _METHODS
        ]
        parts = data.get("components")
        schemes = (parts if isinstance(parts, dict) else {}).get("securitySchemes")
        auth = [
            " ".join(
                v[k]
                for k in ("type", "scheme", "bearerFormat", "in", "name")
                if isinstance(v.get(k), str) and _WORD.fullmatch(v[k])
            )
            for v in (schemes.values() if isinstance(schemes, dict) else ())
            if isinstance(v, dict)
        ]
        inside = [s for s in services if s.path != "." and n.startswith(f"{s.path}/")]
        stem = PurePosixPath(n).stem.lower().removesuffix(".openapi")
        named = [s for s in services if s.id == stem]
        backends = [s for s in services if s.kind == "backend"]
        provider = (inside or named or (backends if len(backends) == 1 else []))[:1]
        out.append(
            {
                "path": n,
                "provider": provider[0].id if provider else "",
                "auth": auth,
                "operations": ops,
            }
        )
    return out


def env_key(name: str) -> dict[str, Any]:
    public = bool(_PUBLIC_PREFIX.match(name))
    return {"name": name, "secret": not public and bool(_SECRET_KEY.search(name)), "public": public}


def is_example_env(name: str) -> bool:
    return bool(_ENV_EXAMPLE.match(PurePosixPath(name).name.lower()))


def _env(files: _Files) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for n in files.names:
        if is_example_env(n) and len(out) < 10:
            keys = re.findall(
                r"^\s*(?:export\s+)?([A-Za-z_]\w*)\s*=", files.text(n, example=True), re.MULTILINE
            )
            out.append({"file": n, "keys": [env_key(k) for k in dict.fromkeys(keys)]})
    return out


def _compose(files: _Files) -> dict[str, list[int]]:
    """service -> the ports it has on this machine"""
    out: dict[str, list[int]] = {}
    for n in files.names:
        if not re.fullmatch(r"(docker-)?compose[\w.-]*\.ya?ml", PurePosixPath(n).name):
            continue
        try:
            rows = dict(files.yaml(n)["services"]).items()
        except (ValueError, KeyError, TypeError):
            continue
        for name, item in rows:
            ports = []
            given = item.get("ports") if isinstance(item, dict) else None
            for p in given if isinstance(given, list) else ():
                port = p.get("published") if isinstance(p, dict) else p
                shown = str(port) if isinstance(port, (str, int)) else ""
                parts = shown.split("/")[0].split(":")
                host = parts[-2] if len(parts) > 1 else parts[0]
                ports += [int(x) for x in re.findall(r"(\d{2,5})(?=\}?$)", host)]
            out.setdefault(str(name), []).extend(ports)
    return out


def _ports(files: _Files, compose: dict[str, list[int]]) -> dict[int, str]:
    out: dict[int, str] = {}
    for name, ports in compose.items():
        for port in ports:
            out.setdefault(port, f"compose service {name}")
    wanted = re.compile(
        r"(^|/)(vite\.config\.[jt]s|Dockerfile[\w.-]*|Procfile|Makefile|package\.json|"
        r"angular\.json|next\.config\.\w+)$"
    )
    for n in files.names:
        example = is_example_env(n)
        if (example or wanted.search(n)) and n.count("/") < _DEPTH:
            for port in _PORT.findall(files.text(n, example=example)):
                out.setdefault(int(port), n)
    return dict(sorted(out.items()))


def inspect_project(root: Path) -> ProjectMap:
    files = _Files(root)
    services = _services(root, files)
    contracts = _contracts(files, services)
    env = _env(files)
    compose = _compose(files)
    try:
        checks, source = discover(root)
    except ChecksError:
        checks, source = [], "cannot be read"
    deps = {d for s in services for d in s.dependencies}
    auth = [f"{c['path']}: {a}" for c in contracts for a in c["auth"]]
    auth += [what for dep, what in _AUTH.items() if dep in deps and what not in auth]
    if not auth and any("JWT" in k["name"] for f in env for k in f["keys"]):
        auth.append("JWT (by the names of the environment keys)")
    backends = [n for s in services if s.kind == "backend" for n in files.below(s.path)]
    clients = [n for s in services if s.kind in ("web", "mobile") for n in files.below(s.path)]
    own = ("AGENTS.md", "CLAUDE.md", "CONTRIBUTING.md", "README.md")
    return ProjectMap(
        services=services,
        contracts=contracts,
        env=env,
        ports=_ports(files, compose),
        make_targets=list(dict.fromkeys(_MAKE_TARGET.findall(files.text("Makefile")))),
        compose=list(compose),
        checks=[c.shown for c in checks],
        checks_source=source,
        auth=list(dict.fromkeys(auth)),
        cors=files.grep(backends, _CORS),
        clients=files.grep(clients, _CLIENT),
        instructions=[n for n in own if n in files.names],
        unread=[f"{n}: {why}" for n, why in files.unread.items()],
    )


# -- where a new module goes -----------------------------------------------------------------

_USUAL = {"backend": "api", "web": "web", "mobile": "mobile", "worker": "worker", "cli": "cli"}
_PORTS = {"backend": 8000, "web": 5173}


def propose_path(m: ProjectMap, module: str) -> str:
    """Beside its siblings and named as they are: ``apps/NAME`` where they are in ``apps/``,
    ``shop-NAME`` where they are ``shop-api`` and ``shop-web``."""
    paths = [PurePosixPath(s.path) for s in m.services if s.path != "."]
    parents = [p.parent.as_posix() for p in paths]
    parent = max(sorted(set(parents)), key=parents.count) if parents else "."
    names = [p.name for p in paths if p.parent.as_posix() == parent]
    head = names[0].rpartition("-")[0] if len(names) > 1 else ""
    if head and all(n.startswith(f"{head}-") for n in names) and not module.startswith(head):
        module = f"{head}-{module}"
    return module if parent == "." else f"{parent}/{module}"


def propose_port(m: ProjectMap, kind: str) -> int | None:
    port = _PORTS.get(kind)
    while port in m.ports:
        port += 1
    return port


# -- what only reading the code tells --------------------------------------------------------

LOOK = """\
You read an existing project so that a new module can be added to it. You change nothing. \
llm-gate has found this without a model:

{map}

Read the code (grep and read) and answer with ONE JSON object and nothing else:
{{"auth": "how a client logs in and sends its credentials, in one sentence, or empty",
 "notes": ["at most eight facts that a builder of the new module must know: how an existing \
client reaches the backend, error format, naming, what is easy to break"]{operations}}}
Say only what you saw. Never quote a password, token or other secret."""
_OPERATIONS = """,
 "operations": {{"{service}": [{{"method": "POST", "path": "/login", "summary": "…", "request": \
"fields and types", "response": "status and fields", "auth": false, "source": "file:line where \
the route is"}}]}}"""


def verified_routes(root: Path, given: Any) -> tuple[list[dict[str, Any]], int]:
    """The routes that are where the model says they are, and how many were not: the last
    fixed part of the path must stand in the file it names."""
    files = _Files(root)
    good: list[dict[str, Any]] = []
    rows = given if isinstance(given, list) else []
    for r in rows[:200]:
        if not isinstance(r, dict):
            continue
        method, path = str(r.get("method") or "").lower(), str(r.get("path") or "")
        source = str(r.get("source") or "")
        name = source.rpartition(":")[0] or source
        fixed = [x for x in path.split("/") if x and x[0] not in "{:<["]
        text = files.text(name) if name in files.names else ""
        if method not in _METHODS or not path.startswith("/") or not text:
            continue
        if fixed and not re.search(rf"(?<!\w){re.escape(fixed[-1])}(?!\w)", text):
            continue
        clean = {
            k: redact(one_line(str(r.get(k) or ""), 300))
            for k in ("summary", "request", "response")
        }
        good.append(
            {
                "method": method.upper(),
                "path": one_line(path, 200),
                **clean,
                "auth": r.get("auth") is True,
                "source": one_line(source, 200),
            }
        )
    return good, len(rows) - len(good)


def look(root: Path, m: ProjectMap, ask: Callable[[str], dict[str, Any] | None]) -> list[str]:
    """Let a read-only agent fill ``notes``, ``auth`` and, for a backend without a contract,
    ``derived``. ``ask`` returns its JSON object. What it could not do is returned."""
    bare = [s.id for s in m.backends() if not m.contracts_of(s.id)]
    more = "".join(_OPERATIONS.format(service=s) for s in bare[:1])
    got = ask(LOOK.format(map=m.to_yaml(), operations=more))
    if got is None:
        return ["the code was not read by a model; the map has only what the files' names say"]
    notes = got.get("notes")
    notes = notes if isinstance(notes, list) else []
    m.notes = [redact(one_line(neutralise(str(n)), 300)) for n in notes[:8] if str(n).strip()]
    if (auth := str(got.get("auth") or "").strip()) and not m.auth:
        m.auth = [redact(one_line(auth, 300)) + " (read from the code by a model)"]
    out = []
    routes = got.get("operations")
    for sid in bare[:1]:
        good, bad = verified_routes(root, routes.get(sid) if isinstance(routes, dict) else None)
        if good:
            m.derived[sid] = good
        if bad:
            out.append(
                f"{bad} route(s) that the model named for {sid} are not in its code: dropped"
            )
    return out


__all__ = [
    "MAP_CHARS",
    "Found",
    "ProjectMap",
    "env_key",
    "inspect_project",
    "is_example_env",
    "look",
    "propose_path",
    "propose_port",
    "verified_routes",
]

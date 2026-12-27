# SPDX-License-Identifier: AGPL-3.0-or-later
"""The agent's settings: ``agent.yaml`` (layered like every llm-gate config,
with the package defaults always underneath) plus the environment.

``agent.yaml`` is the one source for both coding engines: the own agent
(``llm-gate code``) and the Claude Code launcher (``llm-gate code --claude``).
Where the gate is and how its token is found — ``gate_urls`` tried in order,
``token_file``, the probe timeouts — is read and resolved here, once
(:class:`GateSettings`, :func:`find_token`, :func:`candidate_urls`,
:func:`probe_gates`)."""

from __future__ import annotations

import http.client
import json
import os
import re
import stat
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml

from llm_gate import env
from llm_gate.agent.gate import find_waiting
from llm_gate.config import PACKAGE_DEFAULTS, load
from llm_gate.limits import CONTEXT_SIZES, amount, count
from llm_gate.net import refuse_redirects

DEFAULT_PORT = 18100
KNOWLEDGE_SCOPES = ("project", "all")  # knowledge.scope


def _merge(dst: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dst.get(k), dict):
            _merge(dst[k], v)
        else:
            dst[k] = v
    return dst


def agent_config() -> dict[str, Any]:
    """``agent.yaml``: the shipped defaults with whatever the config stack
    (or a host program's loader) says on top."""
    base = yaml.safe_load((PACKAGE_DEFAULTS / "agent.yaml").read_text(encoding="utf-8")) or {}
    try:
        site = load("agent").data
    except Exception:  # noqa: BLE001 — a host loader without an agent config
        site = {}
    return _merge(base, dict(site or {}))


# -- the gate: where it is and its token -----------------------------------------------------

#: ``claude.models`` roles the launcher knows (see ``launcher.MODEL_VARS``).
CLAUDE_ROLES = ("main", "opus", "sonnet", "haiku", "fable", "subagent")

_ENV_KEY_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class GateConfigError(ValueError):
    """``agent.yaml`` or the environment cannot name a usable gate or token."""


class NoGateError(OSError):
    """None of the candidate gate addresses answered."""


def local_gate_url() -> str:
    """``http://127.0.0.1:<llm.yaml gateway.port>``."""
    try:
        port = int(load("llm").get("gateway.port", DEFAULT_PORT) or DEFAULT_PORT)
    except (OSError, ValueError, yaml.YAMLError):
        port = DEFAULT_PORT
    return f"http://127.0.0.1:{port}"


@dataclass
class GateSettings:
    """``agent.yaml``: ``gate_urls``, ``token_file``, ``probe_timeout_s``,
    ``check_timeout_s``, ``gate_wait_s`` and ``claude.command`` / ``claude.models`` — shared by
    the own agent and the Claude Code launcher."""

    gate_urls: list[str] = field(default_factory=list)
    token_file: Path | None = None
    probe_timeout_s: float = 3.0
    check_timeout_s: float = 300.0
    gate_wait_s: float = 120.0  # for a gate that is away (a restart); 0 = do not wait
    command: str = "claude"
    models: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_config(
        cls, cfg: Mapping[str, Any], *, default_url: Callable[[], str] = local_gate_url
    ) -> GateSettings:
        urls = cfg.get("gate_urls") or []
        if isinstance(urls, str):
            urls = [urls]
        if not isinstance(urls, list):
            raise GateConfigError("agent.yaml: gate_urls must be a list of URLs")
        urls = [str(u).strip() for u in urls if str(u).strip()]
        if not urls:
            urls = [default_url()]
        token_file = cfg.get("token_file") or None
        claude = cfg.get("claude") or {}
        if not isinstance(claude, Mapping):
            raise GateConfigError("agent.yaml: claude must be a mapping")
        models: dict[str, str] = {}
        for role, name in dict(claude.get("models") or {}).items():
            if str(role) not in CLAUDE_ROLES:
                raise GateConfigError(
                    f"agent.yaml: claude.models.{role}: unknown role "
                    f"(one of {', '.join(CLAUDE_ROLES)})"
                )
            if name:
                models[str(role)] = str(name)
        try:
            wait, probe, check = (
                amount(cfg.get(k, getattr(cls, k)), f"agent.yaml: {k} (seconds)")
                for k in ("gate_wait_s", "probe_timeout_s", "check_timeout_s")
            )
        except ValueError as exc:
            raise GateConfigError(str(exc)) from exc
        return cls(
            gate_urls=urls,
            token_file=Path(str(token_file)).expanduser() if token_file else None,
            probe_timeout_s=probe,
            check_timeout_s=check,
            gate_wait_s=wait,
            command=str(claude.get("command") or cls.command),
            models=models,
        )


def read_env_file(path: Path) -> dict[str, str]:
    """``KEY=VALUE`` lines (``export`` prefix, ``#`` comments and one pair of
    surrounding quotes allowed). Read as data: nothing is expanded or run."""
    return parse_env(path.read_text(encoding="utf-8"))


def parse_env(text: str) -> dict[str, str]:
    """The text of such a file."""
    out: dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, sep, value = line.partition("=")
        key = key.strip()
        if not sep or not _ENV_KEY_RE.fullmatch(key):
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1]
        out[key] = value
    return out


def find_token(
    environ: Mapping[str, str],
    gate: GateSettings,
    *,
    warn: Callable[[str], None] | None = None,
) -> str:
    """The gate token: ``LLM_GATE_TOKEN`` (legacy ``BLAZEN_GATEWAY_TOKEN``), else
    the same names in ``token_file``. :class:`GateConfigError` when there is
    none; ``warn`` hears about a token file others can read (never the token)."""
    token = env.get_str("TOKEN", legacy="BLAZEN_GATEWAY_TOKEN", environ=environ).strip()
    where = "LLM_GATE_TOKEN"
    if not token and gate.token_file is not None:
        path = gate.token_file
        where += f" or {path}"
        if path.is_file():
            try:
                pairs = read_env_file(path)
            except (OSError, UnicodeDecodeError) as exc:
                raise GateConfigError(
                    f"can't read the token file {path}: {exc.__class__.__name__}"
                ) from None
            token = env.get_str("TOKEN", legacy="BLAZEN_GATEWAY_TOKEN", environ=pairs).strip()
            if token and warn and path.stat().st_mode & (stat.S_IRWXG | stat.S_IRWXO):
                warn(f"warning: {path} is readable by others; `chmod 600` it")
    if not token:
        hint = "" if gate.token_file else " (or set token_file in agent.yaml)"
        raise GateConfigError(f"no gate token: set {where}{hint}")
    if any(c.isspace() for c in token):
        raise GateConfigError("the gate token contains whitespace")
    return token


def normalize_url(url: str) -> str:
    u = url.strip().rstrip("/")
    u = u.removesuffix("/v1")
    if not u.startswith(("http://", "https://")):
        raise GateConfigError(f"not an http(s) URL: {url!r}")
    return u


def candidate_urls(
    explicit: str | None, environ: Mapping[str, str], gate: GateSettings
) -> tuple[list[str], str]:
    """The gate addresses to try, in order, and where they came from: an
    explicit one (``--gate``), else ``LLM_GATE_URL``, else ``gate_urls``."""
    if explicit:
        return [normalize_url(explicit)], "--gate"
    if from_env := environ.get("LLM_GATE_URL", "").strip():
        return [normalize_url(from_env)], "LLM_GATE_URL"
    return [normalize_url(u) for u in gate.gate_urls], "agent.yaml gate_urls"


def error_reason(exc: BaseException) -> str:
    reason = getattr(exc, "reason", None)
    return str(reason or exc) or exc.__class__.__name__


def probe_gates(
    urls: Sequence[str], source: str, token: str, timeout: float
) -> tuple[str, list[str]]:
    """The first address that answers ``GET /v1/models`` with the token, and the
    model names it serves. :class:`NoGateError` names every address tried."""
    tried: list[str] = []
    for url in urls:
        req = urllib.request.Request(url + "/v1/models", method="GET")
        req.add_header("Authorization", f"Bearer {token}")
        try:
            with urllib.request.urlopen(refuse_redirects(req), timeout=timeout) as resp:
                status, body = resp.status, resp.read()
        except urllib.error.HTTPError as exc:
            with exc:
                status, body = exc.code, b""
        except (OSError, ValueError, http.client.HTTPException) as exc:
            tried.append(f"{url}: {error_reason(exc)}")
            continue
        if status == 200:
            try:
                data = json.loads(body)
            except (ValueError, UnicodeDecodeError):
                data = None
            rows = data.get("data") if isinstance(data, dict) else None
            names = [str(r.get("id")) for r in rows or [] if isinstance(r, dict)]
            return url, names
        if status == 401:
            tried.append(f"{url}: the gate refused the token (401)")
        else:
            tried.append(f"{url}: HTTP {status}")
    raise NoGateError(
        f"no gate answered (from {source}):\n  " + "\n  ".join(tried or ["(no address)"])
    )


def gate_token(gate: GateSettings | None = None, environ: Mapping[str, str] | None = None) -> str:
    """The token, or ``""`` when there is none (the caller reports it)."""
    try:
        return find_token(os.environ if environ is None else environ, gate or GateSettings())
    except GateConfigError:
        return ""


def user_permissions_file() -> Path:
    """``LLM_GATE_PERMISSIONS``, else ``$XDG_CONFIG_HOME/llm-gate/permissions.yaml``."""
    if p := env.get_str("PERMISSIONS").strip():
        return Path(p).expanduser()
    return user_config_dir() / "permissions.yaml"


def user_instructions_file() -> Path:
    """``$XDG_CONFIG_HOME/llm-gate/ai.md``: what the owner wants in every project."""
    return user_config_dir() / "ai.md"


def user_config_dir() -> Path:
    xdg = os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config")
    return Path(xdg) / "llm-gate"


@dataclass(slots=True)
class Limits:
    max_steps: int = 60
    max_wall_s: float = 1800.0
    context_tokens: int = 32768
    model_context: dict[str, int] = field(default_factory=dict)
    compact_at: float = 0.75
    compact_to: float = 0.5
    keep_tool_results: int = 6
    max_output_tokens: int = 8192
    stream_retries: int = 1

    def budget(self, window: int) -> int:
        """The tokens above which a conversation is shortened where the model takes
        ``window``: without the room for the answer, and at least half. 0 = not known:
        ``context_tokens``."""
        if window <= 0:
            return self.context_tokens
        return max(window - self.max_output_tokens, window // 2)


def _links(value: Any) -> list[str] | None:
    """``worktree.link``: names, or ``None`` = ``auto`` (:func:`.setup_run.worktree_links`)."""
    if value == "auto":
        return None
    if value is not None and not isinstance(value, list):
        raise GateConfigError(f"agent.yaml: worktree.link is {value!r}, not a list or auto")
    return [str(x) for x in value or []]


def _limits(cfg: Mapping[str, Any]) -> Limits:
    """``agent.yaml limits``."""
    out = Limits()
    own = cfg.get("model_context") or {}
    if not isinstance(own, Mapping):
        raise GateConfigError(f"agent.yaml: limits.model_context is {own!r}, not model: tokens")
    try:
        for f in fields(Limits):
            default = getattr(out, f.name)
            if f.name == "model_context":
                continue
            read = count if isinstance(default, int) else amount
            setattr(out, f.name, read(cfg.get(f.name, default), f"limits.{f.name}"))
        for k, v in own.items():
            size = count(v, f"limits.model_context.{k}")
            if size and size not in CONTEXT_SIZES:
                raise ValueError(f"limits.model_context.{k}: {size} is no context size")
            out.model_context[str(k)] = size
    except ValueError as exc:
        raise GateConfigError(f"agent.yaml: {exc}") from exc
    return out


@dataclass(slots=True)
class Settings:
    url: str
    token: str
    model: str
    fallback_models: list[str]
    temperature: float | None
    limits: Limits
    connect_s: float
    first_byte_s: float
    idle_s: float
    instruction_files: list[str]
    instructions_max_chars: int
    tools: dict[str, dict[str, Any]]
    knowledge: dict[str, Any]
    worktree_link: list[str] | None  # None = auto
    permissions: dict[str, Any]
    web: dict[str, Any] = field(default_factory=dict)  # read by webtools.WebSettings
    raw: dict[str, Any] = field(default_factory=dict)
    gate: GateSettings = field(default_factory=GateSettings)
    # every address to try, in order (``url`` is the first); see :meth:`find_gate`
    urls: list[str] = field(default_factory=list)
    url_source: str = ""

    @classmethod
    def from_config(
        cls, cfg: dict[str, Any] | None = None, *, environ: Mapping[str, str] | None = None
    ) -> Settings:
        c = agent_config() if cfg is None else cfg
        environ = os.environ if environ is None else environ
        gate = GateSettings.from_config(c)
        urls, source = candidate_urls(None, environ, gate)
        lim = c.get("limits") or {}
        to = c.get("timeouts") or {}
        ins = c.get("instructions") or {}
        temp = c.get("temperature")
        limits = _limits(lim)
        knowledge = dict(c.get("knowledge") or {})
        if (scope := knowledge.get("scope", "project")) not in KNOWLEDGE_SCOPES:
            raise GateConfigError(
                f"agent.yaml: knowledge.scope is {scope!r}, not one of "
                + ", ".join(KNOWLEDGE_SCOPES)
            )
        try:
            for key in ("timeout_s", "max_timeout_s"):  # read where they are used
                amount(((c.get("tools") or {}).get("bash") or {}).get(key, 0), f"tools.bash.{key}")
            connect_s, first_byte_s, idle_s = (
                amount(to.get(k, d), f"timeouts.{k}")
                for k, d in (("connect_s", 5), ("first_byte_s", 600), ("idle_s", 300))
            )
        except ValueError as exc:
            raise GateConfigError(f"agent.yaml: {exc}") from exc
        return cls(
            url=urls[0],
            token=gate_token(gate, environ),
            model=str(c.get("model") or "gate-code-fast"),
            fallback_models=[str(m) for m in (c.get("fallback_models") or [])],
            temperature=None if temp is None else float(temp),
            limits=limits,
            connect_s=connect_s,
            first_byte_s=first_byte_s,
            idle_s=idle_s,
            instruction_files=[str(f) for f in (ins.get("files") or [])],
            instructions_max_chars=int(ins.get("max_chars", 12000)),
            tools={str(k): dict(v or {}) for k, v in (c.get("tools") or {}).items()},
            knowledge=knowledge,
            worktree_link=_links((c.get("worktree") or {}).get("link", "auto")),
            permissions=dict(c.get("permissions") or {}),
            web=c.get("web") or {},
            raw=c,
            gate=gate,
            urls=urls,
            url_source=source,
        )

    def find_gate(
        self, *, wait_s: float | None = None, check: Callable[[], None] = lambda: None
    ) -> str:
        """With more than one candidate address, the first that answers (and
        make it :attr:`url`); with one, that one, unprobed. While addresses are
        away, one that serves :meth:`models` is waited for (``gate_wait_s``);
        :class:`~.gate.GateAway` when all of them stay away."""
        if len(self.urls) > 1:
            wait = self.gate.gate_wait_s if wait_s is None else wait_s
            if wait > 0:
                timeout = self.gate.probe_timeout_s
                got = find_waiting(
                    self.urls, self.token, timeout, self.models(), wait_s=wait, check=check
                )
                if hit := got.best or got.other:
                    self.url = hit.url
                    return self.url
            self.url, _ = probe_gates(
                self.urls, self.url_source, self.token, self.gate.probe_timeout_s
            )
        return self.url

    def models(self) -> list[str]:
        """The model, then its fallbacks, without repeats."""
        out: list[str] = []
        for m in [self.model, *self.fallback_models]:
            if m and m not in out:
                out.append(m)
        return out

    def tool(self, name: str, key: str, default: Any) -> Any:
        return (self.tools.get(name) or {}).get(key, default)


__all__ = [
    "CLAUDE_ROLES",
    "GateConfigError",
    "GateSettings",
    "Limits",
    "NoGateError",
    "Settings",
    "agent_config",
    "candidate_urls",
    "error_reason",
    "find_token",
    "gate_token",
    "local_gate_url",
    "normalize_url",
    "probe_gates",
    "read_env_file",
    "user_config_dir",
    "user_instructions_file",
    "user_permissions_file",
]

# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate code --claude``: the installed Claude Code on your own models.

Starts the ``claude`` command with its endpoint pointed at the gate's
Anthropic Messages door (``/v1/messages``, see ``gateway/anthropic.py``) and
the gate token as its credential. Everything is set **for the child process
only**: nothing is written to the shell, to a profile or to a Claude Code
settings file, so plain ``claude`` keeps its normal login.

Before starting it

1. finds the gate: ``--gate URL``, else ``LLM_GATE_URL``, else ``gate_urls``
   in ``agent.yaml`` (tried in order: the local address first, then fallbacks),
   else ``http://127.0.0.1:<llm.yaml gateway.port>``; each is probed with an
   authenticated ``GET /v1/models``;
2. checks that the Anthropic door maps the model names Claude Code will ask for
   (a request the door rejects *after* resolving the model, so no model runs);
3. compares ``claude --version`` with :data:`TESTED_CLAUDE_VERSION` and warns
   when it differs — Anthropic's documentation does not support pointing Claude
   Code at non-Claude models, so an update may break this route.

The token comes from ``LLM_GATE_TOKEN`` (legacy ``BLAZEN_GATEWAY_TOKEN``), else
from the ``KEY=VALUE`` file named by ``token_file`` in ``agent.yaml`` (read as data, never
run as shell). It is never printed, logged or put on a command line: it reaches
the child only as ``ANTHROPIC_AUTH_TOKEN``.

Which variables are set and removed, and why: see :data:`REMOVED_VARS` and
docs/CLAUDE-CODE.md.

The gate may answer from Claude when no local model does (``cloud_fallback`` on
the gate) only for requests that say so. The launcher makes Claude Code say it
(``ANTHROPIC_CUSTOM_HEADERS``) only when the project's privacy class permits it
(:func:`llm_gate.agent.cloud.fallback_allowed`), and removes it otherwise.

Usage::

    llm-gate code --claude [--gate URL] [--check | --print-env] [--] [claude args…]
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from llm_gate.agent.client import CLOUD_HEADER
from llm_gate.agent.cloud import fallback_allowed
from llm_gate.agent.settings import (
    GateConfigError,
    GateSettings,
    NoGateError,
    agent_config,
    error_reason,
    probe_gates,
    read_env_file,  # noqa: F401 — re-exported (tests, older callers)
)
from llm_gate.agent.settings import candidate_urls as _candidate_urls
from llm_gate.agent.settings import find_token as _find_token
from llm_gate.agent.settings import normalize_url as _normalize_url
from llm_gate.agent.workspace import find_root
from llm_gate.net import refuse_redirects

PROG = "llm-gate code --claude"

#: The Claude Code version this route was last checked with (a three-file task
#: through the Anthropic door, no tool errors). To update it: run
#: ``llm-gate code --claude --check``, then a real task on a scratch
#: repository with the new ``claude``; when both work, put the new
#: ``claude --version`` here and in docs/CLAUDE-CODE.md.
TESTED_CLAUDE_VERSION = "2.1.357"

#: Names probed on the door when ``claude.models`` (agent.yaml) sets none: shaped like
#: what Claude Code asks for by default (one per family), so a glob mapping such
#: as ``"claude-*": gate-code`` answers for them.
PROBE_MODELS = ("claude-opus-5-6", "claude-sonnet-5-6", "claude-haiku-5-5")

#: ``claude.models`` role (agent.yaml) → the Claude Code variables it sets
#: (code.claude.com/docs/en/env-vars, "Model selection").
MODEL_VARS: dict[str, tuple[str, ...]] = {
    "main": ("ANTHROPIC_MODEL",),
    "opus": ("ANTHROPIC_DEFAULT_OPUS_MODEL",),
    "sonnet": ("ANTHROPIC_DEFAULT_SONNET_MODEL",),
    # the haiku alias is also the background (small/fast) model; the older
    # ANTHROPIC_SMALL_FAST_MODEL is deprecated but still set for older clients
    "haiku": ("ANTHROPIC_DEFAULT_HAIKU_MODEL", "ANTHROPIC_SMALL_FAST_MODEL"),
    "fable": ("ANTHROPIC_DEFAULT_FABLE_MODEL",),
    "subagent": ("CLAUDE_CODE_SUBAGENT_MODEL",),
}

#: Always set for the child (values: the gate, the token, ``1``).
BASE_VARS = (
    "ANTHROPIC_BASE_URL",
    "ANTHROPIC_AUTH_TOKEN",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC",
)

#: Removed from the child's environment: anything that would make Claude Code
#: use a paid account, another provider or another endpoint instead of the gate
#: (code.claude.com/docs/en/env-vars and /authentication, "Authentication
#: precedence": a ``CLAUDE_CODE_USE_*`` provider wins over everything,
#: ``ANTHROPIC_AUTH_TOKEN`` over ``ANTHROPIC_API_KEY``, ``apiKeyHelper``,
#: ``CLAUDE_CODE_OAUTH_TOKEN``, profiles and the subscription login). Removing
#: the lower-ranked ones too keeps paid credentials out of the session's tools.
REMOVED_VARS = (
    # Anthropic API and subscription credentials
    "ANTHROPIC_API_KEY",
    "CLAUDE_CODE_OAUTH_TOKEN",
    "CLAUDE_CODE_OAUTH_REFRESH_TOKEN",
    "CLAUDE_CODE_OAUTH_SCOPES",
    "ANTHROPIC_PROFILE",
    "ANTHROPIC_FEDERATION_RULE_ID",
    "ANTHROPIC_ORGANIZATION_ID",
    "ANTHROPIC_WORKSPACE_ID",
    # other providers: their switches, endpoints and keys
    "CLAUDE_CODE_PROVIDER_MANAGED_BY_HOST",
    "AWS_BEARER_TOKEN_BEDROCK",
    "ANTHROPIC_BEDROCK_BASE_URL",
    "ANTHROPIC_BEDROCK_MANTLE_BASE_URL",
    "ANTHROPIC_AWS_BASE_URL",
    "ANTHROPIC_AWS_API_KEY",
    "ANTHROPIC_AWS_WORKSPACE_ID",
    "ANTHROPIC_FOUNDRY_BASE_URL",
    "ANTHROPIC_FOUNDRY_RESOURCE",
    "ANTHROPIC_FOUNDRY_API_KEY",
    "ANTHROPIC_FOUNDRY_AUTH_TOKEN",
    "ANTHROPIC_GOOGLE_CLOUD_BASE_URL",
    "ANTHROPIC_GOOGLE_CLOUD_PROJECT",
    "ANTHROPIC_GOOGLE_CLOUD_WORKSPACE_ID",
    "ANTHROPIC_VERTEX_BASE_URL",
    "ANTHROPIC_VERTEX_PROJECT_ID",
    # paid keys llm-gate itself reads (docs/CONFIGURATION.md §2)
    "OPENAI_API_KEY",
    "CHAT_GPT_KEY",
)
#: Every provider switch, including ones added after this list was written
#: (``CLAUDE_CODE_USE_BEDROCK``, ``_VERTEX``, ``_FOUNDRY``, ``_MANTLE``,
#: ``_ANTHROPIC_AWS``, ``_ANTHROPIC_GOOGLE_CLOUD``).
REMOVED_PREFIXES = ("CLAUDE_CODE_USE_",)

#: Exit codes.
EXIT_USAGE = 2
EXIT_NO_GATE = 3
EXIT_DOOR = 4
EXIT_NO_CLAUDE = 5
EXIT_CHECK_FAILED = 1

#: Extra request headers, ``Name: value`` lines (code.claude.com/docs/en/env-vars).
HEADERS_VAR = "ANTHROPIC_CUSTOM_HEADERS"

_VERSION_RE = re.compile(r"\d+\.\d+\.\d+")


class LaunchError(Exception):
    """A reason not to start, with the exit code to return."""

    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


# -- options and settings -------------------------------------------------------------------


@dataclass
class Options:
    gate: str | None = None
    check: bool = False
    print_env: bool = False
    claude_args: list[str] = field(default_factory=list)


USAGE = f"""usage: {PROG} [--gate URL] [--check | --print-env] [--] [claude arguments…]

Runs the installed `claude` against the llm-gate gateway (your own models).
Launcher options come first; everything after them (or after `--`) goes to
`claude` untouched.

  --gate URL    the gate to use (else LLM_GATE_URL, else gate_urls in agent.yaml)
  --check       send one tiny request through the Anthropic door and exit
  --print-env   print the names of the variables set and removed, and exit
  -h, --help    this text (`{PROG} -- --help` shows claude's)
"""


def parse_args(argv: Sequence[str]) -> Options:
    """The launcher's own options, from the front of ``argv``; the rest is
    claude's. A leading ``--claude`` (the subcommand's switch) is ignored."""
    args = list(argv)
    if args[:1] == ["--claude"]:
        args = args[1:]
    opts = Options()
    i = 0
    while i < len(args):
        a = args[i]
        if a == "--":
            i += 1
            break
        if a in ("-h", "--help"):
            raise LaunchError(0, USAGE)
        if a == "--check":
            opts.check = True
        elif a == "--print-env":
            opts.print_env = True
        elif a == "--gate" or a.startswith("--gate="):
            if a == "--gate":
                if i + 1 >= len(args):
                    raise LaunchError(EXIT_USAGE, "--gate needs a URL")
                i += 1
                value = args[i]
            else:
                value = a.split("=", 1)[1]
            opts.gate = value
        else:
            break
        i += 1
    opts.claude_args = args[i:]
    if opts.check and opts.print_env:
        raise LaunchError(EXIT_USAGE, "--check and --print-env don't go together")
    return opts


#: The launcher's settings are the gate settings of ``agent.yaml``, shared with
#: the own agent (``agent/settings.py``).
Settings = GateSettings


def settings_from(cfg: Mapping[str, Any]) -> GateSettings:
    try:
        return GateSettings.from_config(cfg)
    except GateConfigError as exc:
        raise LaunchError(EXIT_USAGE, str(exc)) from None


def find_token(environ: Mapping[str, str], settings: GateSettings) -> str:
    """The gate token (see :func:`llm_gate.agent.settings.find_token`)."""
    try:
        return _find_token(environ, settings, warn=_say)
    except GateConfigError as exc:
        raise LaunchError(EXIT_USAGE, str(exc)) from None


def normalize_url(url: str) -> str:
    try:
        return _normalize_url(url)
    except GateConfigError as exc:
        raise LaunchError(EXIT_USAGE, str(exc)) from None


def candidate_urls(
    opts: Options, environ: Mapping[str, str], settings: GateSettings
) -> tuple[list[str], str]:
    """The gate addresses to try, in order, and where they came from."""
    try:
        return _candidate_urls(opts.gate, environ, settings)
    except GateConfigError as exc:
        raise LaunchError(EXIT_USAGE, str(exc)) from None


@dataclass
class Reply:
    status: int
    headers: dict[str, str]
    body: bytes

    def json(self) -> Any:
        try:
            return json.loads(self.body)
        except (ValueError, UnicodeDecodeError):
            return None


def _request(method: str, url: str, token: str, *, body: Any = None, timeout: float) -> Reply:
    """One HTTP request with the token as a bearer header. HTTP errors come back
    as a :class:`Reply`; connection errors raise ``OSError``."""
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method)
    req.add_header("Authorization", f"Bearer {token}")
    if data is not None:
        req.add_header("Content-Type", "application/json")
        req.add_header("anthropic-version", "2023-06-01")
    try:
        # http(s) only (normalize_url)
        with urllib.request.urlopen(refuse_redirects(req), timeout=timeout) as resp:
            return Reply(resp.status, {k.lower(): v for k, v in resp.headers.items()}, resp.read())
    except urllib.error.HTTPError as exc:
        with exc:
            return Reply(exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read())


def _error_message(reply: Reply) -> str:
    d = reply.json()
    if isinstance(d, dict):
        err = d.get("error")
        if isinstance(err, dict):
            return str(err.get("message") or err)
        if err:
            return str(err)
    return reply.body[:200].decode("utf-8", "replace")


def find_gate(
    urls: Sequence[str], source: str, token: str, timeout: float
) -> tuple[str, list[str]]:
    """The first address that answers ``GET /v1/models`` with the token, and the
    model names it serves."""
    try:
        return probe_gates(urls, source, token, timeout)
    except NoGateError as exc:
        raise LaunchError(EXIT_NO_GATE, str(exc)) from None


def door_mapping(url: str, token: str, names: Sequence[str], timeout: float) -> dict[str, bool]:
    """For each requested name: does the Anthropic door map it to a served
    model? Asked with a request that the door turns down *after* resolving the
    model (an empty message list): 400 = mapped, 404 = not mapped. No model
    runs."""
    out: dict[str, bool] = {}
    for name in dict.fromkeys(names):
        body = {"model": name, "max_tokens": 1, "messages": []}
        try:
            reply = _request("POST", url + "/v1/messages", token, body=body, timeout=timeout)
        except (OSError, ValueError) as exc:
            raise LaunchError(
                EXIT_NO_GATE, f"{url}: the Anthropic door does not answer: {error_reason(exc)}"
            ) from None
        if reply.status == 404:
            out[name] = False
        elif reply.status == 400:
            out[name] = True
        else:
            raise LaunchError(
                EXIT_DOOR,
                f"{url}: unexpected answer from the Anthropic door for {name!r}: "
                f"HTTP {reply.status} ({_error_message(reply)})",
            )
    return out


def check_door(url: str, token: str, settings: Settings, served: Sequence[str]) -> list[str]:
    """The names the door maps; :class:`LaunchError` when it maps none. Warns
    about the ones it does not map."""
    asked = list(settings.models.values()) or list(PROBE_MODELS)
    mapped = door_mapping(url, token, asked, settings.probe_timeout_s)
    ok = [n for n, m in mapped.items() if m]
    missing = [n for n, m in mapped.items() if not m]
    if not ok:
        what = "the configured models" if settings.models else "Claude model names"
        raise LaunchError(
            EXIT_DOOR,
            f"the gate's Anthropic door maps none of {what} ({', '.join(asked)}).\n"
            "  On the gate, set gateway.anthropic.models in llm.yaml, e.g.\n"
            '    gateway: { anthropic: { models: { "claude-*": gate-code } } }\n'
            "  or here, set claude.models in agent.yaml to served names, e.g.\n"
            "    claude: { models: { main: gate-code, haiku: gate-code-fast } }\n"
            f"  The gate serves: {', '.join(served) or 'nothing'}",
        )
    if missing:
        _say(
            "warning: the Anthropic door does not map "
            + ", ".join(missing)
            + "; requests for it will fail (set gateway.anthropic.models on the gate)"
        )
    return ok


# -- the child ------------------------------------------------------------------------------


#: Options of ``claude`` that bring in other folders or an earlier session.
NOT_FROM_HERE = frozenset(
    ["--add-dir", "--continue", "--resume", "--from-pr", "--fork-session", "--session-id"]
    + ["--teleport"]
)


def cloud_allowed(cwd: Path, claude_args: Sequence[str], cfg: Mapping[str, Any]) -> bool:
    """May this session's requests fall back to Claude? By the project's class;
    never with ``--add-dir``, which brings in folders of another class, and never
    for a session that is continued: what it read before is not known here."""
    for a in claude_args:
        if a.split("=", 1)[0] in NOT_FROM_HERE:
            return False
        # -c, -r, -rID, and -c or -r in a cluster of short options (-pc)
        if re.match(r"-[A-Za-z]*[cr]", a):
            return False
    return fallback_allowed(find_root(cwd), cfg)[0]


def custom_headers(environ: Mapping[str, str], cloud: bool) -> str:
    """The caller's own custom headers; the cloud one only when ``cloud``."""
    lines = [
        ln
        for ln in environ.get(HEADERS_VAR, "").splitlines()
        if ln.strip() and ln.partition(":")[0].strip().lower() != CLOUD_HEADER.lower()
    ]
    return "\n".join([*lines, f"{CLOUD_HEADER}: allow"] if cloud else lines)


def child_env(
    environ: Mapping[str, str],
    url: str,
    token: str,
    models: Mapping[str, str],
    *,
    cloud: bool = False,
) -> dict[str, str]:
    """The environment for ``claude``: the caller's, without paid or provider
    credentials, plus the gate's endpoint, its token and the model mapping.
    ``cloud``: the gate may fall back to Claude for this session."""
    out = {
        k: v
        for k, v in environ.items()
        if k not in REMOVED_VARS and not k.startswith(REMOVED_PREFIXES)
    }
    out["ANTHROPIC_BASE_URL"] = url
    out["ANTHROPIC_AUTH_TOKEN"] = token
    out["CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC"] = "1"
    out.pop(HEADERS_VAR, None)
    if headers := custom_headers(environ, cloud):
        out[HEADERS_VAR] = headers
    for role, name in models.items():
        for var in MODEL_VARS[role]:
            out[var] = name
    return out


def set_names(models: Mapping[str, str]) -> list[str]:
    return [*BASE_VARS, *(v for role in models for v in MODEL_VARS[role])]


def removed_names(environ: Mapping[str, str]) -> list[str]:
    return sorted(k for k in environ if k in REMOVED_VARS or k.startswith(REMOVED_PREFIXES))


def find_claude(command: str, environ: Mapping[str, str]) -> str:
    found = shutil.which(command, path=environ.get("PATH"))
    if not found:
        raise LaunchError(
            EXIT_NO_CLAUDE,
            f"`{command}` not found on PATH; install Claude Code or set claude.command in agent.yaml",
        )
    return found


def claude_version(path: str, environ: Mapping[str, str]) -> str | None:
    """``claude --version`` → ``"2.1.357"`` (None when it can't be read)."""
    try:
        done = subprocess.run(
            [path, "--version"],
            env=dict(environ),
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    m = _VERSION_RE.search(done.stdout or "")
    return m.group(0) if m else None


def version_warning(version: str | None) -> str | None:
    if version == TESTED_CLAUDE_VERSION:
        return None
    seen = f"Claude Code {version}" if version else "a Claude Code whose version can't be read"
    return (
        f"warning: this is {seen}; the gate route was last checked with "
        f"{TESTED_CLAUDE_VERSION}. Anthropic's documentation does not support "
        "Claude Code on non-Claude models, so an update may break it; "
        f"`{PROG} --check` tests the route."
    )


def check_route(url: str, token: str, model: str, timeout: float) -> tuple[bool, str]:
    """One tiny request through the Anthropic door: (ok, report)."""
    body = {
        "model": model,
        "max_tokens": 16,
        "messages": [{"role": "user", "content": "Reply with the single word OK."}],
    }
    started = time.monotonic()
    try:
        reply = _request("POST", url + "/v1/messages", token, body=body, timeout=timeout)
    except (OSError, ValueError) as exc:
        return (
            False,
            f"{url}: no answer after {time.monotonic() - started:.1f} s: {error_reason(exc)}",
        )
    took = time.monotonic() - started
    if reply.status != 200:
        return False, f"{url}: HTTP {reply.status} after {took:.1f} s: {_error_message(reply)}"
    data = reply.json()
    if not isinstance(data, dict):
        return False, f"{url}: the answer is not JSON"
    text = "".join(
        str(b.get("text", ""))
        for b in data.get("content") or []
        if isinstance(b, dict) and b.get("type") == "text"
    ).strip()
    upstream = reply.headers.get("x-llm-gate-upstream", "?")
    usage = data.get("usage")
    if not isinstance(usage, dict):
        usage = {}
    lines = [
        f"route OK in {took:.2f} s",
        f"  gate:     {url}",
        f"  asked:    {model}",
        f"  served:   {data.get('model', '?')}",
        f"  upstream: {upstream}",
        f"  tokens:   in {usage.get('input_tokens', '?')}, out {usage.get('output_tokens', '?')}",
        f"  reply:    {text[:80]!r}",
    ]
    return True, "\n".join(lines)


def _exec(path: str, argv: list[str], environ: dict[str, str]) -> int:
    """Replace this process with ``claude`` (POSIX); elsewhere run it and
    return its exit code."""
    sys.stdout.flush()
    sys.stderr.flush()
    if os.name == "posix":
        os.execve(path, argv, environ)
    return subprocess.run([path, *argv[1:]], env=environ, check=False).returncode


def _say(message: str) -> None:
    print(f"{PROG}: {message}", file=sys.stderr)


# -- main -----------------------------------------------------------------------------------


def run(
    argv: Sequence[str],
    environ: Mapping[str, str],
    *,
    load: Callable[[], Mapping[str, Any]] = agent_config,
) -> int:
    opts = parse_args(argv)
    cfg = load()
    settings = settings_from(cfg)
    cloud = cloud_allowed(Path.cwd(), opts.claude_args, cfg)
    if opts.print_env:
        names = set_names(settings.models) + ([HEADERS_VAR] if cloud else [])
        print("set:   " + " ".join(names))
        print("unset: " + (" ".join(removed_names(environ)) or "(none present)"))
        return 0
    token = find_token(environ, settings)
    urls, source = candidate_urls(opts, environ, settings)
    url, served = find_gate(urls, source, token, settings.probe_timeout_s)
    mapped = check_door(url, token, settings, served)
    if opts.check:
        model = settings.models.get("main") or mapped[0]
        ok, report = check_route(url, token, model, settings.check_timeout_s)
        print(report if ok else f"route FAILED: {report}")
        try:
            path = find_claude(settings.command, environ)
        except LaunchError as exc:
            _say(str(exc))
        else:
            if warn := version_warning(claude_version(path, environ)):
                _say(warn)
        return 0 if ok else EXIT_CHECK_FAILED
    child = child_env(environ, url, token, settings.models, cloud=cloud)
    path = find_claude(settings.command, child)
    if warn := version_warning(claude_version(path, child)):
        _say(warn)
    return _exec(path, [settings.command, *opts.claude_args], child)


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point: ``llm-gate code --claude …`` calls this with the arguments
    after ``code`` (a leading ``--claude`` is ignored)."""
    try:
        return run(sys.argv[1:] if argv is None else argv, os.environ)
    except LaunchError as exc:
        if exc.code == 0:
            print(str(exc), end="")
        else:
            _say(str(exc))
        return exc.code
    except (ValueError, OSError) as exc:
        _say(f"{exc.__class__.__name__}: {exc}")
        return EXIT_USAGE


if __name__ == "__main__":
    sys.exit(main())

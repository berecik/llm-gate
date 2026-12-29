# SPDX-License-Identifier: AGPL-3.0-or-later
"""Variables of the person's shell that setup commands and generators get
(``new.setup.pass_env``): which names and values are refused, how they reach a command, and
how their values stay out of what is shown.

A value never stands on a command line: other users of the computer can read those. It
travels in the environment of bubblewrap itself (:func:`handed`)."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable, Mapping, Sequence
from urllib.parse import unquote

from llm_gate.agent.childenv import is_secret_var
from llm_gate.agent.launcher import REMOVED_VARS
from llm_gate.agent.permissions import _PROGRAM_VARS, _TOOL_FAMILIES, _TOOL_VARS, DANGEROUS_VARS
from llm_gate.agent.settings import GateConfigError, GateSettings, agent_config, gate_token
from llm_gate.knowledge.secrets import REDACTED, TOKEN_PATTERNS
from llm_gate.mesh import Mesh

SETTING = "new.setup.pass_env"
NOT_ON_MACOS = (
    f"{SETTING} does not work on macOS yet: the values would be visible to other users of this "
    "computer"
)
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_OWN = ("LLM_GATE_", "BLAZEN_")
_PROVIDERS = ("ANTHROPIC_", "OPENAI_", "CLAUDE_")
#: Where a database is and who asks, no secret: these values stay readable in an output, and
#: may stand in a generated file.
PLAIN = frozenset(
    "PGUSER PGHOST PGHOSTADDR PGPORT PGDATABASE PGSSLMODE "  # noqa: SIM905
    "POSTGRES_USER POSTGRES_HOST POSTGRES_PORT POSTGRES_DB "
    "MYSQL_USER MYSQL_HOST MYSQL_PORT MYSQL_TCP_PORT MYSQL_DATABASE "
    "DB_USER DB_HOST DB_PORT DB_NAME".split()
)
_SHORTEST = 4  # characters of a value that is hidden
_SEARCHED = 8  # … of a secret that is looked for in files
_PLACEHOLDER = re.compile(
    r"(?i)(please[-_ ]?)?change[-_ ]?(me|this)[!.]*|example|placeholder|x+|<[^<>]*>|"
    r"your[-_ ]([a-z]+[-_ ])*(here|key|token|secret|password)|"
    r"secret|password|postgres|postgresql|admin"
)
#: The password in an address, and in the options behind one or of libpq.
URL_PASSWORD = re.compile(r"[a-z][a-z0-9+.-]*://[^/\s:@]*:([^/\s]+)@", re.IGNORECASE)
_OPTION_PASSWORD = re.compile(r"(?:^|[?&\s])password=([^&\s]+)", re.IGNORECASE)


def _configured() -> set[str]:
    """The names that the configuration gives to secrets."""
    web = agent_config().get("web")
    search = web.get("search") if isinstance(web, Mapping) else None
    key = search.get("key_env") if isinstance(search, Mapping) else None
    return {*([str(key)] if key else []), *Mesh.load().token_names()}


def _refused(name: str, configured: Iterable[str], taken: Iterable[str]) -> str:
    """Why the variable ``name`` is not passed, by its name; ``""`` = it may be."""
    upper = name.upper()
    if is_secret_var(name) or upper.startswith(_OWN):
        return "is llm-gate's own"
    if name in REMOVED_VARS or upper.startswith(_PROVIDERS):
        return "belongs to a model provider"
    if name in configured:
        return "holds a key or a token by llm-gate's configuration"
    if (
        name in DANGEROUS_VARS | _PROGRAM_VARS | _TOOL_VARS
        or _TOOL_FAMILIES.fullmatch(name)
        or upper.startswith("GIT_")
    ):
        return "changes which programs run, or how"
    if name in taken:
        return "is set by the sandbox itself"
    return ""


def parse(value: object, taken: Iterable[str] = ()) -> list[str]:
    """The setting, each name once; :class:`ValueError` for a name that is refused. ``taken``:
    the names that the sandbox sets."""
    if value is None or value == []:
        return []
    if not isinstance(value, list) or not all(
        isinstance(x, str) and _NAME.fullmatch(x) for x in value
    ):
        raise ValueError(f"{SETTING} must be a list of names of variables")
    configured, taken = _configured(), set(taken)
    for x in value:
        if why := _refused(x, configured, taken):
            raise ValueError(f"{SETTING}: {x} {why}")
    return list(dict.fromkeys(value))


def value_problem(passed: Mapping[str, str]) -> str:
    """Why these values may not be handed on: one is a credential of something else. Names the
    variable, never the value."""
    if not passed:
        return ""
    configured = _configured()
    kept = {v for k, v in os.environ.items() if v and (is_secret_var(k) or k in configured)}
    try:
        gate = GateSettings.from_config(agent_config(), default_url=str)
    except GateConfigError:  # who needs the gate says so
        gate = GateSettings()
    kept |= {gate_token(gate), gate_token(gate, {})}  # the one in use, and that of token_file
    for name, value in passed.items():
        if value and value in kept:
            return f"{SETTING}: the value of {name} is a key or a token of llm-gate"
        if any(p.search(value) for p in TOKEN_PATTERNS):
            return f"{SETTING}: the value of {name} looks like a key or a token of a service"
    return ""


def handed(
    argv: Sequence[str], own: Mapping[str, str], passed: Mapping[str, str]
) -> tuple[list[str], dict[str, str]]:
    """The bubblewrap command line ``argv`` and the environment it is started with. ``own``:
    what it needs itself. bubblewrap hands its own environment on when it is not told to clear
    it, so the two are made here together: a line without ``--clearenv`` only ever comes with
    an environment of ``own`` and ``passed`` and nothing else. What the line sets still wins."""
    at = argv.index("--clearenv")
    line = [*argv[:at], *argv[at + 1 :]] if passed else list(argv)
    return line, {**passed, **own}


def secrets_of(passed: Mapping[str, str]) -> dict[str, str]:
    """value -> its variable, of all that is hidden: the values but those of :data:`PLAIN`, and
    the password in an address alone. None of under four characters."""
    out: dict[str, str] = {}
    for name, value in passed.items():
        if name in PLAIN:
            continue
        found = [value]
        for pattern in (URL_PASSWORD, _OPTION_PASSWORD):
            for m in pattern.finditer(value):
                found += [m[1], unquote(m[1])]
        for v in found:
            if len(v) >= _SHORTEST:
                out.setdefault(v, name)
    return out


def searchable(value: str) -> bool:
    """Is it looked for in files? Not what is short, or as a whole a placeholder."""
    return len(value) >= _SEARCHED and not _PLACEHOLDER.fullmatch(value)


def searched(passed: Mapping[str, str]) -> dict[str, str]:
    """Those of :func:`secrets_of` that are looked for in files."""
    return {v: name for v, name in secrets_of(passed).items() if searchable(v)}


def mask(output: bytes, passed: Mapping[str, str]) -> bytes:
    """``output`` without the values. As bytes: a value need not be text."""
    values = sorted(map(os.fsencode, secrets_of(passed)), key=len, reverse=True)
    if not values:
        return output
    return re.sub(b"|".join(map(re.escape, values)), REDACTED.encode(), output)


def added(names: Iterable[str], shown: Iterable[str]) -> list[str]:
    """Those of ``names`` that the person was not told of when they said yes."""
    known = set(shown)
    return [n for n in names if n not in known]


__all__ = [
    "NOT_ON_MACOS",
    "PLAIN",
    "SETTING",
    "URL_PASSWORD",
    "added",
    "handed",
    "mask",
    "parse",
    "searchable",
    "searched",
    "secrets_of",
    "value_problem",
]

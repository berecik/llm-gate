# SPDX-License-Identifier: AGPL-3.0-or-later
"""Secret hygiene for the RAG — applied before anything is stored.

Two layers:

* :func:`is_forbidden` — paths that are never read at all, whatever rag.yaml
  says (SSH/GPG keys, secrets.env, ``.env`` files, kubeconfigs, ``~/.config``,
  Claude settings, browser profiles …).
* :func:`redact` — token-shaped strings inside text that *is* indexed are
  replaced by ``[REDACTED]``; only the redacted text is stored, so no later step
  (search result, prompt, cloud call) can ever see the secret.

This is a package, not a file ``secrets.py``: that name is itself one of the
forbidden ones, and the coding agent could then not read a diff of this project.
"""

from __future__ import annotations

import re
from pathlib import PurePath

# Any path component equal to one of these → never indexed.
_FORBIDDEN_DIRS = frozenset(
    {
        ".ssh",
        ".gnupg",
        ".password-store",
        ".aws",
        ".azure",
        ".gcloud",
        ".kube",
        ".docker",
        ".config",
        ".mozilla",
        ".thunderbird",
        ".pki",
        ".local",
        ".cache",
        ".claude",
        ".codex",
        ".cargo",
        ".rustup",
        ".npm",
        ".pnpm-store",
        ".gradle",
        ".android",
        "google-chrome",
        "chromium",
        "BraveSoftware",
        "Keychains",
        "tailscale",
        ".tailscale",
    }
)
_FORBIDDEN_NAMES = frozenset(
    {
        "secrets.env",
        ".env",
        ".envrc",
        ".netrc",
        ".git-credentials",
        ".my.cnf",
        ".vault-token",
        ".pgpass",
        ".npmrc",
        ".pypirc",
        "kubeconfig",
        "credentials",
        "credentials.json",
        "id_rsa",
        "id_ed25519",
        "id_ecdsa",
        "known_hosts",
        "authorized_keys",
        ".mcp.json",
        ".claude.json",
        "msmtprc",
        ".msmtprc",
        "wpa_supplicant.conf",
        "shadow",
        "gshadow",
    }
)
_FORBIDDEN_SUFFIXES = (
    ".env",
    ".pem",
    ".key",
    ".p12",
    ".pfx",
    ".jks",
    ".keystore",
    ".kdbx",
    ".gpg",
    ".asc",
    ".age",
    ".ovpn",
    ".token",
    ".secret",
    ".tfstate",
)
_FORBIDDEN_PREFIXES = (".env.", "secrets.", "id_rsa", "id_ed25519")


_FORBIDDEN_ROOT_DIRS = frozenset(
    {
        ".ssh",
        ".gnupg",
        ".password-store",
        ".aws",
        ".azure",
        ".gcloud",
        ".kube",
        ".docker",
        ".config",
        ".claude",
        ".codex",
        "Keychains",
        "tailscale",
        ".tailscale",
    }
)


def root_forbidden(root: str | PurePath) -> bool:
    """A configured source root that lies inside a key/credential store."""
    return any(part in _FORBIDDEN_ROOT_DIRS for part in PurePath(root).parts)


def forbidden_dir(name: str) -> bool:
    """A folder of this name holds keys or the settings of programs: nothing in it is read."""
    return name in _FORBIDDEN_DIRS


def is_forbidden(path: str | PurePath) -> bool:
    """True if ``path`` — relative to its source root — may never be read into
    the index. (Relative, so an explicitly configured root under ``~/.local``,
    e.g. an application's data dir, is allowed while stray dot-dirs below it are not.)"""
    p = PurePath(path)
    parts = p.parts
    if any(part in _FORBIDDEN_DIRS for part in parts[:-1]):
        return True
    name = p.name
    low = name.lower()
    if low in _FORBIDDEN_NAMES or low.startswith(_FORBIDDEN_PREFIXES):
        return True
    return low.endswith(_FORBIDDEN_SUFFIXES)


#: Strings that are a credential by their shape alone.
TOKEN_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"sk-ant-[A-Za-z0-9_\-]{16,}"),  # Anthropic
    re.compile(r"\bsk-(?:proj-|svcacct-)?[A-Za-z0-9_\-]{20,}"),  # OpenAI
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{30,}"),  # GitHub
    re.compile(r"\bglpat-[A-Za-z0-9_\-]{20,}"),  # GitLab
    re.compile(r"\bxox[abprs]-[A-Za-z0-9\-]{10,}"),  # Slack
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),  # AWS key id
    re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"),  # Google API key
    re.compile(r"\b\d{8,10}:AA[0-9A-Za-z_\-]{33}\b"),  # Telegram bot
    re.compile(r"\btskey-[A-Za-z0-9\-]{20,}"),  # Tailscale
    re.compile(r"eyJ[A-Za-z0-9_\-]{10,}\.eyJ[A-Za-z0-9_\-]{10,}\.[A-Za-z0-9_\-]{10,}"),  # JWT
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?(?:-----END [A-Z ]*PRIVATE KEY-----|$)"),
)
_PATTERNS = TOKEN_PATTERNS  # the older name
# KEY=value / "key": "value" where the key name says secret. The value is replaced, the
# key name kept (useful context: "LLM_GATE_TOKEN=[REDACTED]"). The name is an atomic group,
# so a long run of such words without a value costs no more than its length allows.
_WORD = (
    r"TOKEN|SECRET|PASSWORD|PASSWD|API[_\-]?KEY|PRIVATE[_\-]KEY|ACCESS[_\-]KEY|AUTH|HASH|CREDENTIAL"
)
_NAME = rf"(?<![A-Z0-9_\-])((?>[A-Z0-9_\-]*(?:{_WORD})[A-Z0-9_\-]*))"
_ASSIGN = re.compile(rf"(?i){_NAME}(\"?\s*[:=]\s*\"?)(?=[^\s\"',;]{{6}})")
_VALUE = re.compile(r"[^\s\"',;]*")
_SECRET_WORD = re.compile(_WORD, re.IGNORECASE)


def _whole(stems: str) -> str:
    """The words, in lower case, capitalised or in upper case, where one ends."""
    return rf"[{stems[0].upper()}{stems[0]}]{stems[1:]}(?![a-z])|{stems.upper()}(?![A-Z])"


# Words that only contain one of those above. What else such a name says still counts, and so
# does a hint of a key next to it (tokenize_key).
_HARMLESS = re.compile(
    "|".join(
        _whole(stem + end)
        for stem, ends in (
            ("author", ("", "s", "ed", "ing", "ship", "ity", "ities", "itative")),
            ("authori", tuple(z + e for z in "sz" for e in ("e", "ed", "es", "er", "ing"))),
            ("hash", ("lib", "map", "set", "table", "able")),
            ("tokeni", tuple(z + e for z in "sz" for e in ("e", "ed", "es", "er", "ers", "ing"))),
            ("tokeni", ("sation", "zation")),
            ("secretar", ("y", "ies", "iat")),
        )
        for end in ends
    )
)
_KEYLIKE = re.compile(r"key|seed|salt|pass|pw|cookie|pin", re.IGNORECASE)

# A value that is code and not the secret itself: a short closed list (:func:`_is_code`).
_ROOTS = (
    r"self|this|request|req|settings|config|os|process|env|props|user|session|cls|ctx|context"
    r"|args|kwargs|options|params"
)
_LITERALS = (
    r"None|null|nil|undefined|True|False|true|false|string|str|bytes|bool|boolean|number|object"
    r"|SecretStr"
)
_ID = r"[A-Za-z_]\w*"
_DOTTED = rf"{_ID}(?:\??\.{_ID})*"
_ENDS = r"[)\]}!?:]*\Z"
_LITERAL = re.compile(rf"(?:{_LITERALS}){_ENDS}")
_GENERIC = re.compile(rf"[A-Z][A-Za-z]*<[A-Za-z_.<>\[\]|&]+>{_ENDS}")
# `f()`, `f(name)`, `x[name]`, and what is taken from its result.
_CALL = re.compile(rf"{_DOTTED}(?:\((?:{_ID})?\)|\[(?:{_ID})?\])(?:\??\.{_ID}(?:\(\))?)*{_ENDS}")
_CALL_CUT = re.compile(rf"{_DOTTED}[(\[](?:{_ID})?\Z")  # before a quote or a comma
_ATTRIBUTE = re.compile(rf"(?:{_ROOTS})\??\.{_DOTTED}{_ENDS}")
_BARE = re.compile(r"([A-Za-z_]+)(\)?)[)\]}:]*\Z")
_LINE = 400  # characters before a name that are looked at


def _says_secret(name: str) -> bool:
    rest = _HARMLESS.sub(" ", name)
    return rest == name or bool(_SECRET_WORD.search(rest) or _KEYLIKE.search(rest))


def _in_call(before: str) -> bool:
    """Is the end of ``before`` among the arguments of a call that the line opens?"""
    depth = 0
    for i in range(len(before) - 1, -1, -1):
        if before[i] == ")":
            depth += 1
        elif before[i] == "(":
            if depth == 0:
                return re.search(r"[A-Za-z_]\w*\Z", before[max(0, i - 80) : i]) is not None
            depth -= 1
    return False


def _is_code(m: re.Match[str], end: int) -> bool:
    """Is the value of this assignment, from the match to ``end``, one of the few forms that only a program has? All
    else counts as the secret itself, also what could be the name of a variable: a
    password may look like one."""
    name, sep = m.groups()
    if sep.endswith('"'):
        return False
    text = m.string
    if text[m.end()] == "=" and sep.strip() == "=":
        return True  # a comparison
    value = text[m.end() : end]
    after = text[end : end + 1]
    if _LITERAL.match(value) or _CALL.match(value) or _ATTRIBUTE.match(value):
        return True
    if sep.strip() == ":" and _GENERIC.match(value):
        return True
    if (cut := _CALL_CUT.match(value)) and after:
        return after in "\"'" if cut[0][-1] in "([" else after == ","
    bare = _BARE.match(value) if sep == "=" else None
    if bare is None or not (bare[2] or after == ","):
        return False
    start = max(text.rfind("\n", 0, m.start()) + 1, m.start() - _LINE)
    before = text[start : m.start()]
    if _in_call(before):
        return True  # f(token=caller)
    word, own = bare[1].lower(), name.lower()
    return (  # `    password=db_password,` alone on its line
        value == bare[1]
        and before.isspace()
        and text[end + 1 : end + 200].split("\n", 1)[0].strip() == ""
        and (word == own or word.endswith(f"_{own}") or own.endswith(f"_{word}"))
    )


def _assigned(text: str) -> str:
    out, at, pos, end = list[str](), 0, 0, 0
    while m := _ASSIGN.search(text, pos):
        pos = m.end()  # after code there may be one in what follows
        if pos >= end and (value := _VALUE.match(text, pos)):  # else it ends where the last did
            end = value.end()
        if _says_secret(m[1]) and not _is_code(m, end):
            out += [text[at:pos], REDACTED]
            at = pos = end
    return "".join([*out, text[at:]])


_VALUE_OF = re.compile(rf"(?i){_NAME}[\"'`]?\s*[:=]\s*[\"'`]?(?:(?:bearer|basic|token)\s+)?\Z")


def value_of_secret(before: str) -> bool:
    """Does what follows ``before`` on its line stand as the value of a name that says
    secret?"""
    m = _VALUE_OF.search(before[-_LINE:])
    return m is not None and _says_secret(m[1])


# `Authorization: <scheme> <credentials>`: the whole value, not only the scheme.
_AUTH_HEADER = re.compile(
    r"(?i)\b((?:proxy-)?authorization\"?\s*[:=]\s*[\"']?)[A-Z][A-Z0-9\-]*\s+[^\s\"',;]{6,}"
)
# A bearer credential or a secret flag value anywhere else. The digit keeps
# prose ("bearer authentication", "--token to the …") out.
_BEARER = re.compile(r"(?i)\b(bearer\s+)(?=[^\s\"']*\d)[A-Z0-9._~+/=\-]{12,}")
_FLAG = re.compile(
    r"(?i)(?<![\w\-])(--?[a-z\-]*(?:token|password|passwd|secret|api-key)\s+[\"']?)"
    r"(?=[^\s\"']*\d)[^\s\"'\-][^\s\"']{7,}"
)
# scheme://user:password@host
_URL_PASSWORD = re.compile(r"\b([a-zA-Z][a-zA-Z0-9+.\-]*://[^\s:/@\"']*:)[^\s/@\"']+(?=@)")
# Long opaque blobs after "=": hex ≥ 32 or base64-ish ≥ 40.
_BLOB = re.compile(r"(=\s*)([A-Fa-f0-9]{32,}|[A-Za-z0-9+/_\-]{40,}={0,2})(?=\s|$)")

REDACTED = "[REDACTED]"


def redact(text: str) -> str:
    """Replace secret-shaped substrings with ``[REDACTED]``."""
    for pat in _PATTERNS:
        text = pat.sub(REDACTED, text)
    text = _AUTH_HEADER.sub(lambda m: m.group(1) + REDACTED, text)
    for pat in (_BEARER, _FLAG, _URL_PASSWORD):
        text = pat.sub(lambda m: m.group(1) + REDACTED, text)
    text = _assigned(text)
    return _BLOB.sub(lambda m: m.group(1) + REDACTED, text)


__all__ = [
    "REDACTED",
    "TOKEN_PATTERNS",
    "forbidden_dir",
    "is_forbidden",
    "redact",
    "root_forbidden",
    "value_of_secret",
]

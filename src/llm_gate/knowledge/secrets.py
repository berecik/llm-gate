# SPDX-License-Identifier: AGPL-3.0-or-later
"""Secret hygiene for the RAG — applied before anything is stored.

Two layers:

* :func:`is_forbidden` — paths that are never read at all, whatever rag.yaml
  says (SSH/GPG keys, secrets.env, ``.env`` files, kubeconfigs, ``~/.config``,
  Claude settings, browser profiles …).
* :func:`redact` — token-shaped strings inside text that *is* indexed are
  replaced by ``[REDACTED]``; only the redacted text is stored, so no later step
  (search result, prompt, cloud call) can ever see the secret.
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


_PATTERNS: tuple[re.Pattern[str], ...] = (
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
# KEY=value / "key": "value" where the key name says secret. The value is
# replaced, the key name kept (useful context: "LLM_GATE_TOKEN=[REDACTED]").
_ASSIGN = re.compile(
    r"(?i)\b([A-Z0-9_\-]*(?:TOKEN|SECRET|PASSWORD|PASSWD|API_?KEY|APIKEY|PRIVATE_KEY|"
    r"ACCESS_KEY|AUTH|HASH|CREDENTIALS?)[A-Z0-9_\-]*)(\"?\s*[:=]\s*\"?)([^\s\"',;]{6,})"
)
# Long opaque blobs after "=": hex ≥ 32 or base64-ish ≥ 40.
_BLOB = re.compile(r"(=\s*)([A-Fa-f0-9]{32,}|[A-Za-z0-9+/_\-]{40,}={0,2})(?=\s|$)")

REDACTED = "[REDACTED]"


def redact(text: str) -> str:
    """Replace secret-shaped substrings with ``[REDACTED]``."""
    for pat in _PATTERNS:
        text = pat.sub(REDACTED, text)
    text = _ASSIGN.sub(lambda m: m.group(1) + m.group(2) + REDACTED, text)
    return _BLOB.sub(lambda m: m.group(1) + REDACTED, text)


__all__ = ["REDACTED", "is_forbidden", "redact"]

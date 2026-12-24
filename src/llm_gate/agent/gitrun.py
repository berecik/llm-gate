# SPDX-License-Identifier: AGPL-3.0-or-later
"""The git commands that llm-gate runs itself in a tree which an agent can write.

git runs programs that the repository's configuration names: filters, hooks, a file
system monitor. An agent may have written that configuration, so here none of them
runs, none could see the gateway's credentials (:func:`.childenv.child_env`), and git
is ended at a time-out together with all it started.

Without the filters git sees the files as they are on the disk. What a filter would
have made of them (git-lfs, git-crypt) is for the callers to think of:
:func:`filtered` names those files.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

from llm_gate.agent.childenv import child_env
from llm_gate.agent.procgroup import close_pipes, start_group, stop_group

TIMEOUT_S = 120.0
#: They start no program, whatever the configuration says (with the settings below), so
#: they need no process group of their own; and they must run while all groups are
#: being stopped, when a worktree is removed. None of those that write an index: git
#: then compares the files that changed in the same second, through the filters.
_PLAIN = frozenset(
    [
        "cat-file",
        "check-attr",
        "check-ignore",
        "check-ref-format",
        "commit-tree",
        "config",
        "for-each-ref",
        "ls-files",
        "ls-tree",
        "rev-list",
        "rev-parse",
        "symbolic-ref",
    ]
)
_FILTER_KEYS = ("clean", "smudge", "process", "required")
_SETTINGS = {
    "core.hooksPath": os.devnull,
    "core.fsmonitor": "false",
    "commit.gpgSign": "false",
}


def _run(
    argv: list[str], at: Path, env: dict[str, str], stdin: bytes, timeout: float, group: bool
) -> subprocess.CompletedProcess[bytes]:
    if not group:
        return subprocess.run(
            argv, cwd=at, env=env, input=stdin, capture_output=True, timeout=timeout, check=False
        )
    proc = start_group(
        argv,
        cwd=at,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        out, err = proc.communicate(stdin, timeout=timeout)
    except BaseException:
        try:
            stop_group(proc)
        finally:
            close_pipes(proc)
        raise
    stop_group(proc)
    return subprocess.CompletedProcess(argv, proc.returncode, out or b"", err or b"")


def _with(env: dict[str, str], settings: Mapping[str, str]) -> dict[str, str]:
    """``env`` with more settings for git. As variables, not as ``-c``: there a name
    with a ``=`` would be read as another one."""
    try:
        n = int(env.get("GIT_CONFIG_COUNT", "0"))
    except ValueError:
        n = 0
    out = dict(env)
    for i, (key, value) in enumerate(settings.items(), n):
        out[f"GIT_CONFIG_KEY_{i}"], out[f"GIT_CONFIG_VALUE_{i}"] = key, value
    out["GIT_CONFIG_COUNT"] = str(n + len(settings))
    return out


def _filters(at: Path, env: dict[str, str]) -> list[str]:
    """The names of the filters that are configured. ``git config`` runs nothing."""
    argv = ["git", "config", "--includes", "-z", "--name-only", "--get-regexp", r"^filter\."]
    r = _run(argv, at, env, b"", 20, False)
    if r.returncode not in (0, 1):  # 1 = there are none
        raise subprocess.SubprocessError(f"git config: {os.fsdecode(r.stderr).strip()}")
    keys = os.fsdecode(r.stdout).split("\0")
    return list(dict.fromkeys(k.partition(".")[2].rpartition(".")[0] for k in keys if k))


def run_git(
    at: Path,
    args: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    stdin: bytes = b"",
    timeout: float = TIMEOUT_S,
    own_env: bool = True,
) -> subprocess.CompletedProcess[bytes]:
    """Run ``git ARGS`` in ``at``; what it returns is not checked. Raises ``OSError`` or
    :class:`subprocess.SubprocessError` when it cannot run or does not end.
    ``own_env=False``: without the ``GIT_*`` variables of this process."""
    base = child_env()
    if not own_env:
        base = {k: v for k, v in base.items() if not k.startswith("GIT_")}
    base.pop("GIT_EXTERNAL_DIFF", None)
    base |= {"GIT_TERMINAL_PROMPT": "0", "GIT_NO_LAZY_FETCH": "1", **(env or {})}
    settings = dict(_SETTINGS)
    plain = args[0] in _PLAIN or tuple(args[:2]) in (("worktree", "remove"), ("worktree", "prune"))
    if not plain:
        for name in _filters(at, base):
            settings |= {
                f"filter.{name}.{key}": "false" if key == "required" else "" for key in _FILTER_KEYS
            }
    if args[0] in ("diff", "log", "show"):
        args = [args[0], "--no-ext-diff", "--no-textconv", *args[1:]]
    return _run(["git", *args], at, _with(base, settings), stdin, timeout, not plain)


def filtered(at: Path) -> list[str]:
    """The tracked files below ``at`` that a configured filter rewrites on their way into
    the repository (git-lfs, git-crypt)."""
    names = set(_filters(at, child_env()))
    if not names:
        return []
    files = run_git(at, ["ls-files", "-z"]).stdout
    said = run_git(at, ["check-attr", "-z", "--stdin", "filter"], stdin=files).stdout
    rows = os.fsdecode(said).split("\0")
    return [f for f, value in zip(rows[::3], rows[2::3], strict=False) if value in names]


__all__ = ["TIMEOUT_S", "filtered", "run_git"]

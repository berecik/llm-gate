# SPDX-License-Identifier: AGPL-3.0-or-later
"""The git commands that llm-gate runs itself in a tree which an agent can write, or
which came from somebody else.

git runs programs that the repository's configuration names: filters, hooks (also those
of ``[hook "name"]`` sections), a file system monitor, a signature check. An agent or
the author of a cloned project may have written that configuration, so here none of them
runs, none could see the gateway's credentials (:func:`.childenv.child_env`), and git
is ended at a time-out together with all it started. The same holds for the submodules:
git looks into them with *their* configuration.

Without the filters git sees the files as they are on the disk. What a filter would
have made of them (git-lfs, git-crypt) is for the callers to think of:
:func:`filtered` names those files.

A bare repository is only used where the caller names it as such (``bare=True``).
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Mapping, Sequence
from pathlib import Path

from llm_gate.agent.childenv import child_env, with_git_settings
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
SETTINGS = {
    "safe.bareRepository": "explicit",
    "core.hooksPath": os.devnull,
    "core.fsmonitor": "false",
    "commit.gpgSign": "false",
    "tag.gpgSign": "false",
    "log.showSignature": "false",  # it would run gpg.program
    "diff.submodule": "short",  # "diff" runs the programs of the submodule's own files
    "status.submoduleSummary": "false",
    "gc.auto": "0",  # it would run gc.recentObjectsHook
    "maintenance.auto": "false",
}


#: More of them where the command is a worker's. A submodule is another repository.
_WORKER = {
    **SETTINGS,
    "submodule.recurse": "false",
    "diff.ignoreSubmodules": "all",
    "protocol.file.allow": "never",
    "core.pager": "cat",
    **{f"gpg.{kind}program": "false" for kind in ("", "openpgp.", "x509.", "ssh.")},  # `%G?`
}
#: What stands in for a program that the configuration names, where no option of the command
#: can be relied on: the plain patch of the two files, and git's own merge.
_PLAIN_PATCH = (
    """f() { printf 'diff --git a/%s b/%s\\n' "$1" "$1"; """
    """diff -u --label "a/$1" --label "b/$1" -- "$2" "$5"; exit 0; }; f"""
)
_PLAIN_MERGE = "git merge-file %A %O %B"
#: :func:`add_and_write_tree`. The text is constant: the paths come on stdin, the settings in
#: the environment. ``git add`` writes nothing to stdout, so the line says that it succeeded.
_ADD = ("add", "-A", "--pathspec-from-file=-", "--pathspec-file-nul")
_ADDED = b"added\n"
_ADD_AND_WRITE_TREE = """\
command git add -A --pathspec-from-file=- --pathspec-file-nul || exit
echo added
exec git write-tree
"""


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


def _names(at: Path, env: dict[str, str], *sections: str) -> list[tuple[str, str]]:
    """(section, name) of each ``[section "name"]`` heading of the configuration. ``git
    config`` runs nothing."""
    keys = rf"^({'|'.join(sections)})\."
    argv = ["git", "config", "--includes", "-z", "--name-only", "--get-regexp", keys]
    r = _run(argv, at, env, b"", 20, False)
    if r.returncode not in (0, 1):  # 1 = there are none
        raise subprocess.SubprocessError(f"git config: {os.fsdecode(r.stderr).strip()}")
    out = []
    for key in os.fsdecode(r.stdout).split("\0"):
        section, _, rest = key.partition(".")
        if name := rest.rpartition(".")[0]:
            out.append((section, name))
    return list(dict.fromkeys(out))


def _is_set(at: Path, env: dict[str, str], key: str) -> bool:
    return (
        _run(["git", "config", "--includes", "--get", key], at, env, b"", 20, False).stdout != b""
    )


def _submodules(at: Path, env: dict[str, str]) -> list[Path]:
    """The folders of the submodules that are checked out, as the index names them."""
    env = {k: v for k, v in env.items() if not k.endswith("_PATHSPECS")}
    r = _run(["git", "ls-files", "--stage", "-z", "--full-name", ":/"], at, env, b"", 60, False)
    rows = os.fsdecode(r.stdout).split("\0")
    names = {row.partition("\t")[2] for row in rows if row.startswith("160000 ")}
    if not names:  # also: ``at`` is not in a repository (yet)
        return []
    top = _run(["git", "rev-parse", "--show-toplevel"], at, env, b"", 20, False).stdout
    root = Path(os.fsdecode(top).rstrip("\n"))
    return [root / n for n in sorted(names) if os.path.lexists(root / n / ".git")]


def _switched_off(at: Path, env: dict[str, str], *, drivers: bool = False) -> dict[str, str]:
    """Settings that switch off each filter and hook which the configuration names, there
    and in the submodules. ``drivers``: also what it names for patches, merges and trailers,
    and for a patch of any file."""
    out: dict[str, str] = {}
    alone = {k: v for k, v in env.items() if not k.startswith("GIT_")}
    alone = with_git_settings(alone, SETTINGS)
    todo, seen = [(at, env)], set()
    while todo:
        here, its = todo.pop()
        more = ("diff", "merge", "trailer") if drivers else ()
        if drivers and _is_set(here, its, "diff.external"):
            out["diff.external"] = _PLAIN_PATCH
        for section, name in _names(here, its, "filter", "hook", *more):
            if section == "hook":
                out[f"hook.{name}.enabled"] = "false"
            elif section == "diff":
                out[f"diff.{name}.textconv"] = "cat"
                out[f"diff.{name}.cachetextconv"] = "false"
                if _is_set(here, its, f"diff.{name}.command"):
                    out[f"diff.{name}.command"] = _PLAIN_PATCH
            elif section == "merge":
                out[f"merge.{name}.driver"] = _PLAIN_MERGE
            elif section == "trailer":
                out[f"trailer.{name}.command"] = out[f"trailer.{name}.cmd"] = "true"
            if section != "filter":
                continue
            for key in _FILTER_KEYS:
                out[f"filter.{name}.{key}"] = "false" if key == "required" else ""
        for folder in _submodules(here, its):
            if (real := os.path.realpath(folder)) not in seen:
                seen.add(real)
                todo.append((folder, alone))
    return out


def hardened(
    at: Path,
    args: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    own_env: bool = True,
    bare: bool = False,
    settings: Mapping[str, str] | None = None,
) -> tuple[list[str], dict[str, str]]:
    """The command line and the environment with which ``git ARGS`` in ``at`` runs no
    program of the repository."""
    base = child_env(at)
    if not own_env:
        base = {k: v for k, v in base.items() if not k.startswith("GIT_")}
    base.pop("GIT_EXTERNAL_DIFF", None)
    base |= {"GIT_TERMINAL_PROMPT": "0", "GIT_NO_LAZY_FETCH": "1"}
    if bare:
        base["GIT_DIR"] = os.path.realpath(at)
    base = with_git_settings(base | dict(env or {}), {**SETTINGS, **(settings or {})})
    if not _is_plain(args):
        base = with_git_settings(base, _switched_off(at, base))
    if args[0] in ("diff", "log", "show"):
        args = [args[0], "--no-ext-diff", "--no-textconv", *args[1:]]
    elif args[0] == "blame":
        args = [args[0], "--no-textconv", *args[1:]]
    return ["git", *args], base


def worker_env(at: Path) -> dict[str, str]:
    """The environment for a line of a worker with git commands in it, started in ``at``: they
    run no program of the repository, whatever options they are given."""
    env = child_env(at)
    env.pop("GIT_EXTERNAL_DIFF", None)
    env = with_git_settings(env | {"GIT_NO_LAZY_FETCH": "1"}, _WORKER)
    return with_git_settings(env, _switched_off(at, env, drivers=True))


def is_bare(at: Path) -> bool:
    """Is the folder ``at`` itself a git directory, by git's own test?"""
    return (at / "HEAD").is_file() and (at / "objects").is_dir() and (at / "refs").is_dir()


def _is_plain(args: Sequence[str]) -> bool:
    return args[0] in _PLAIN or tuple(args[:2]) in (("worktree", "remove"), ("worktree", "prune"))


def run_git(
    at: Path,
    args: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    stdin: bytes = b"",
    timeout: float = TIMEOUT_S,
    own_env: bool = True,
    bare: bool = False,
    settings: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[bytes]:
    """Run ``git ARGS`` in ``at``; what it returns is not checked. Raises ``OSError`` or
    :class:`subprocess.SubprocessError` when it cannot run or does not end.
    ``own_env=False``: without the ``GIT_*`` variables of this process. ``bare``: ``at``
    is a bare repository. ``settings``: more of git's settings for this call."""
    argv, full = hardened(at, args, env=env, own_env=own_env, bare=bare, settings=settings)
    return _run(argv, at, full, stdin, timeout, not _is_plain(args))


def add_and_write_tree(
    at: Path, paths: bytes, *, env: Mapping[str, str], timeout: float = TIMEOUT_S
) -> subprocess.CompletedProcess[bytes]:
    """``git add -A`` of the pathspecs ``paths`` (each ends with NUL) and, when that succeeded,
    ``git write-tree``: as two calls of :func:`run_git`, but in one process group, with one
    time limit and the same settings for both. ``args`` of the result is the command that
    ended last. The index must be filled before: it names the submodules, whose filters are
    switched off too."""
    _, full = hardened(at, _ADD, env=env)  # without git this is an OSError, as in run_git
    r = _run(["/bin/sh", "-c", _ADD_AND_WRITE_TREE], at, full, paths, timeout, True)
    added = r.stdout.startswith(_ADDED)
    r.args = ["git", "write-tree"] if added else ["git", *_ADD]
    r.stdout = r.stdout.removeprefix(_ADDED)
    return r


def filtered(at: Path) -> list[str]:
    """The tracked files below ``at`` that a configured filter rewrites on their way into
    the repository (git-lfs, git-crypt)."""
    env = with_git_settings(child_env(), SETTINGS)
    names = {name for _, name in _names(at, env, "filter")}
    if not names:
        return []
    files = run_git(at, ["ls-files", "-z"]).stdout
    said = run_git(at, ["check-attr", "-z", "--stdin", "filter"], stdin=files).stdout
    rows = os.fsdecode(said).split("\0")
    return [f for f, value in zip(rows[::3], rows[2::3], strict=False) if value in names]


__all__ = [
    "SETTINGS",
    "TIMEOUT_S",
    "add_and_write_tree",
    "filtered",
    "hardened",
    "is_bare",
    "run_git",
    "worker_env",
]

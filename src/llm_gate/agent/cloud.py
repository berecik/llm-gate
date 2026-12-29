# SPDX-License-Identifier: AGPL-3.0-or-later
"""May this project's session be answered by Claude when no local model is up?

The gate falls back to Claude only for a request sent with
``X-LLM-Gate-Cloud: allow`` (``gateway/cloud_code.py``). This module decides
when a client may send it:

* :func:`fallback_allowed` — by the project's privacy class: only a project
  marked ``shareable``, or of a class listed in ``cascade.privacy.allow_cloud``.
  Stricter than the cascade's own rule for its Claude levels, which a person
  starts knowingly: this fallback happens by itself, so an unknown or unmarked
  project does not get it;
* :func:`stays_inside` — by what a session has read: a tool call whose result
  may come from outside the project makes the session local for good.

A doubt always means "local only".
"""

from __future__ import annotations

import glob
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from llm_gate.agent import shellparse
from llm_gate.agent.permissions import (
    DEVICES,
    SYSTEM_BIN,
    Policy,
    _unwrap,
    by_proc,
    sets_what_runs,
)
from llm_gate.knowledge.secrets import is_forbidden


@dataclass(frozen=True)
class _Opts:
    """The options of a program that keep it to the files it is given: ``flags``
    and ``values`` (short, one letter each, the second kind takes a value) and
    ``longs`` (exact spelling, with or without ``=value``)."""

    flags: str = ""
    values: str = ""
    longs: frozenset[str] = frozenset()
    number: bool = False  # -5


def _opts(flags: str = "", values: str = "", longs: str = "", *, number: bool = False) -> _Opts:
    return _Opts(flags, values, frozenset(longs.split()), number)


_GREP = _opts(
    "abchHilLnoqsvwxzEFGPT",
    "emABC",
    "--color --colour --count --ignore-case --line-number --only-matching --invert-match "
    "--files-with-matches --files-without-match --word-regexp --line-regexp --quiet --silent "
    "--fixed-strings --extended-regexp --perl-regexp --regexp --max-count --context "
    "--after-context --before-context --with-filename --no-filename --no-messages --text",
    number=True,
)
# No option that recurses, follows links, reads a list of files or runs
# something is in here, so none of them, nor an abbreviation, is recognised.
_READERS: dict[str, _Opts] = {
    "ls": _opts(
        "1ABCFGQSUXZabcdfghiklmnopqrstuvx",
        longs="--color --all --almost-all --human-readable --group-directories-first --directory",
    ),
    "cat": _opts("AbeEnstTuv", longs="--number --show-all --squeeze-blank"),
    "head": _opts("qvz", "nc", "--lines --bytes --quiet --verbose", number=True),
    "tail": _opts("qvz", "nc", "--lines --bytes --quiet --verbose", number=True),
    "wc": _opts("clmwL", longs="--lines --words --chars --bytes --max-line-length"),
    "grep": _GREP,
    "egrep": _GREP,
    "fgrep": _GREP,
    "sort": _opts(
        "bcdfghimnrsuVzCM",
        "kt",
        "--numeric-sort --reverse --unique --human-numeric-sort --version-sort --ignore-case "
        "--key --field-separator --stable --check",
    ),
    "uniq": _opts("cdDuiz", "fsw", "--count --repeated --unique --ignore-case"),
    "cut": _opts("sz", "dfcb", "--delimiter --fields --characters --bytes --complement"),
    "tr": _opts("cCdst", longs="--delete --squeeze-repeats --complement"),
    "nl": _opts("p", "bnwsvi"),
    "diff": _opts(
        "abBceinpqstTuwy",
        "UCW",
        "--unified --context --brief --side-by-side --ignore-all-space --ignore-space-change "
        "--ignore-blank-lines --color",
    ),
    "cmp": _opts("bls", "n"),
    "comm": _opts("123"),
    "file": _opts("bhi", longs="--brief --mime --mime-type"),
    "stat": _opts("t", "c", "--format --printf"),
    "tree": _opts("aCdDfFghinpsu", "LIP", "--dirsfirst --noreport --gitignore"),
    "basename": _opts("az", "s"),
    "dirname": _opts("z"),
    "echo": _opts("neE"),
    "printf": _opts(),
    "pwd": _opts("LP"),
    "true": _opts(),
    "false": _opts(),
    "cd": _opts(),
    "mkdir": _opts("pv", "m", "--parents"),
    "rm": _opts("dfiv", longs="--force"),
    "mv": _opts("fnuv", longs="--force --no-clobber"),
    "cp": _opts("fnpuv", longs="--force --no-clobber"),
    "touch": _opts("acm"),
}
# find names files, it does not open them; what follows links or runs is left out.
_FIND = frozenset(
    [
        "-name",
        "-iname",
        "-path",
        "-ipath",
        "-regex",
        "-iregex",
        "-type",
        "-maxdepth",
        "-mindepth",
        "-size",
        "-mtime",
        "-mmin",
        "-empty",
        "-not",
        "-a",
        "-o",
        "-and",
        "-or",
        "-print",
        "-print0",
        "-prune",
        "-perm",
    ]
)
_GIT = frozenset(
    [
        "status",
        "diff",
        "log",
        "show",
        "ls-files",
        "ls-tree",
        "blame",
        "grep",
        "shortlog",
        "describe",
        "rev-parse",
        "merge-base",
        "branch",
        "tag",
        "add",
        "commit",
        "rm",
        "mv",
        "restore",
        "checkout",
        "switch",
        "reset",
        "stash",
    ]
)
_GIT_OPTS = _opts(
    "abdilpqsuvwzA",
    "nmU",
    "--all --amend --author --abbrev-ref --branch --cached --decorate --diff-filter --first-parent "
    "--format --graph --grep --hard --ignore-all-space --list --max-count --merges --message "
    "--mixed --name-only --name-status --no-color --no-edit --no-ext-diff --no-merges "
    "--no-patch --no-textconv --numstat --oneline --others --patch --porcelain --pretty "
    "--reverse --short --shortstat --show-current --show-toplevel --since --soft --staged "
    "--stat --tags --unified --until --verify --word-diff",
    number=True,
)
# Checks run the project's own code on the project's own files. What that code
# reads can't be told from here: they count as clean (docs/PRIVACY.md §2).
_CHECK = _opts(
    "qvl",
    longs="--check --check-only --diff --fix --quiet --verbose --select --ignore --write "
    "--list-different --noEmit --profile --ext --outputjson --max-line-length --version",
)
_CHECKERS: dict[str, _Opts] = {
    "pytest": _opts(
        "qvxsl",
        "kmrn",
        "--tb --maxfail --lf --ff --last-failed --failed-first --durations --co --collect-only "
        "--no-header --no-summary --cov --cov-report --timeout --disable-warnings "
        "--strict-markers --quiet --verbose --exitfirst",
    ),
    "unittest": _opts("vqfb", "skpt"),
    "ruff": _opts(
        "qvn",
        longs="--check --diff --fix --unsafe-fixes --preview --select --ignore --extend-select "
        "--output-format --no-cache --quiet --verbose --statistics --show-fixes --line-length",
    ),
    "mypy": _opts(
        "v",
        longs="--strict --ignore-missing-imports --no-error-summary --pretty --show-error-codes "
        "--no-incremental --check-untyped-defs",
    ),
    **{
        p: _CHECK
        for p in ("pyright", "black", "isort", "flake8", "pylint", "eslint", "tsc", "prettier")
    },
}
_TARGETS = frozenset(
    ["test", "tests", "check", "lint", "build", "fmt", "format", "typecheck", "clippy", "vet"],
)
_NPM = _opts("s", longs="--silent --if-present")
_RUNNERS: dict[str, _Opts] = {
    "make": _opts("ksB", "j", "--keep-going --silent --always-make --jobs"),
    "cargo": _opts(
        "qvrD",
        "pj",
        "--release --all --workspace --all-targets --all-features --no-default-features "
        "--features --lib --bins --tests --test --package --no-fail-fast --no-run --locked "
        "--offline --quiet --verbose --check --nocapture --test-threads --exact --ignored",
    ),
    "go": _Opts(),  # its options are words: _GO
    "npm": _NPM,
    "pnpm": _NPM,
    "yarn": _NPM,
}
_GO = frozenset(
    [
        "-v",
        "-run",
        "-count",
        "-race",
        "-short",
        "-cover",
        "-timeout",
        "-tags",
        "-failfast",
        "-l",
        "-w",
        "-d",
    ]
)
# They change which files are where, so that a later part of the same command
# reads something else than what was checked.
_MOVERS = frozenset(["rm", "mv", "cp"])
_GIT_MOVERS = frozenset(["rm", "mv", "restore", "checkout", "switch", "reset", "stash"])


def fallback_allowed(project: Path, cfg: Mapping[str, Any]) -> tuple[bool, str]:
    """(may be sent to Claude, why), for the ``agent.yaml`` mapping ``cfg``. A
    project that contains one of a class that may not is not allowed either."""
    from llm_gate.agent import cascade as c

    try:
        cc = c.CascadeConfig.from_config(cfg.get("cascade"))
        cls, why = c.classify_project(project, cc)
        if not _class_ok(cls, cc):
            return False, f"project class {cls} ({why})"
        root = c._real(project)
        for sub in _listed_projects(cc):
            p = c._real(sub)
            if p != root and root in p.parents:
                inner, _ = c.classify_project(p, cc)
                if not _class_ok(inner, cc):
                    return False, f"it contains a project of class {inner}"
        return True, f"project class {cls} ({why})"
    except Exception as exc:  # noqa: BLE001 — not classified = not allowed
        return False, f"could not be classified ({type(exc).__name__})"


def _class_ok(cls: str, cc: Any) -> bool:
    if cls in cc.privacy_allow_cloud:
        return True
    return cls == "shareable" and cls not in cc.privacy_local_only


def _listed_projects(cc: Any) -> list[Path]:
    from llm_gate import paths
    from llm_gate.knowledge.manifest import load_manifest, local_host, map_path

    out = [Path(p) for p in cc.privacy_projects]
    mpath = (
        Path(os.path.expanduser(cc.privacy_manifest))
        if cc.privacy_manifest
        else paths.state_root() / "corpus" / "manifest.jsonl"
    )
    here = local_host()
    out += [p for e in load_manifest(mpath) if (p := map_path(e, {}, here)) is not None]
    return out


# -- what a tool call may have read ----------------------------------------------------------


def _clean_path(policy: Policy, path: str | Path, cwd: Path) -> bool:
    """Inside the project, links followed, and not a secrets file."""
    if by_proc(str(path), cwd):
        return False
    try:
        p = policy.resolve(path, cwd)
    except ValueError:  # not a path: the tool says so
        return False
    if not policy.inside(p):
        return False
    rel = p.relative_to(policy.root)
    return not (rel.parts and is_forbidden(rel))


def stays_inside(tool: str, args: Mapping[str, Any], policy: Policy) -> bool:
    """Does the result of this tool call come from the project alone, as far as
    its arguments and the files as they are now tell? The loop asks before the call
    and after it. (``search_knowledge`` and links met by ``grep`` report
    through ``ToolContext.private_seen``.) An unknown tool: no."""
    if tool in ("todo", "search_knowledge", "web_search", "web_fetch", "remember", "forget"):
        return True  # what the web tools bring in is public; the last two show no note
    if tool in ("move", "copy"):
        ends = (str(args.get(k) or "..") for k in ("source", "destination"))
        return all(_clean_path(policy, p, policy.root) for p in ends)
    if tool in ("read", "symbol", "glob", "grep", "edit", "write", "delete", "mkdir", "download"):
        return _clean_path(policy, str(args.get("path") or "."), policy.root)
    if tool == "bash":
        return bash_stays_inside(str(args.get("command") or ""), policy)
    return False


def bash_stays_inside(command: str, policy: Policy) -> bool:
    """Is every part of ``command`` a known reader, git query or project check,
    with options known to stay with the files named, and all of those in the
    project?"""
    try:
        cmds = shellparse.parse(command)
    except shellparse.ParseError:
        return False
    cwd, owned = policy.root, policy.owners_line(command)
    moved = any(c.words and c.words[0].value == "cd" for c in cmds)
    for n, c in enumerate(cmds):
        if any(sets_what_runs(a, owned=owned) for a in c.assigns):
            return False
        for r in c.redirects:
            t = r.target
            if r.op in (">&", "<&") and (t.value.isdigit() or t.value == "-"):
                continue
            if r.op == "<<<" and not t.dynamic:
                continue
            if t.dynamic or t.glob or r.op in ("<<", "<<<"):
                return False
            if t.value not in DEVICES and not _clean_path(policy, t.value, cwd):
                return False
        words, why = _unwrap(list(c.words))
        if why or any(w.dynamic for w in words):
            return False
        front = c.words[: len(c.words) - len(words)]
        if any(sets_what_runs(w.value, owned=owned) for w in front):
            return False  # behind `env`
        if not words:
            continue
        prog = words[0].value
        own = "/" in prog and not prog.startswith(SYSTEM_BIN)
        if own and not policy.inside(policy.resolve(prog, cwd)):
            return False  # by a link out of the project: its name says too little here
        argv = [policy._program(words[0].value, cwd), *(w.value for w in words[1:])]
        values = _known(argv)
        if values is None or not all(_clean_word(w, policy, cwd, moved) for w in words[1:]):
            return False
        if not all(_clean_path(policy, v, cwd) for v in values if v and v not in DEVICES):
            return False
        beside = c.piped or any(o.after == "&" for o in cmds)  # with what stands before it
        if _moves(argv) and (c.nested or beside or n != len(cmds) - 1):
            return False
        if argv[0] == "diff" and any(
            w.glob or policy.resolve(w.value, cwd).is_dir() for w in words[1:]
        ):
            return False  # it opens the files in a folder, links too
        if argv[0] == "cd":
            # Only a leading `cd folder`: elsewhere it may or may not have run.
            if n or c.nested or len(argv) != 2 or argv[1] == "-":
                return False
            cwd = policy.resolve(argv[1], cwd)
            if not cwd.is_dir():
                return False
    return True


def _moves(argv: Sequence[str]) -> bool:
    if argv[0] == "git":
        return len(argv) > 1 and argv[1] in _GIT_MOVERS
    return argv[0] in _MOVERS


def _parse(args: Sequence[str], opts: _Opts) -> list[str] | None:
    """The values glued to options (``-n5``, ``--lines=5``); ``None`` when an
    option is not one of ``opts``."""
    values: list[str] = []
    for i, a in enumerate(args):
        if a == "--":
            # Where a program passes the rest on, that is options again.
            # Elsewhere they are names, and one like an option is too odd to judge.
            rest = _parse(args[i + 1 :], opts if opts in _RUNNERS.values() else _Opts())
            return None if rest is None else values + rest
        if not a.startswith("-") or a == "-" or (opts.number and a[1:].isdigit()):
            continue
        if a.startswith("--"):
            name, _, value = a.partition("=")
            if name not in opts.longs:
                return None
            values.append(value)
            continue
        for j, ch in enumerate(a[1:], 2):
            if ch in opts.values:
                values.append(a[j:])
                break
            if ch not in opts.flags:
                return None
    return values


def _known(argv: list[str]) -> list[str] | None:
    """The values glued to the options of a known command; ``None`` = not known."""
    prog, args = argv[0], argv[1:]
    if prog in ("test", "["):
        return []  # only its exit status comes back
    if prog == "find":
        return [] if all(a in _FIND for a in args if a.startswith("-")) else None
    if opts := _READERS.get(prog) or _CHECKERS.get(prog):
        return _parse(args, opts)
    if prog == "git":
        return _parse(args[1:], _GIT_OPTS) if args and args[0] in _GIT else None
    if re.fullmatch(r"python[0-9.]*", prog):
        if len(args) > 1 and args[0] == "-m" and args[1] in _CHECKERS:
            return _known(args[1:])
        return None
    if prog == "uv" and args[:1] == ["run"] and len(args) > 1:
        return _known(args[1:]) if args[1] != "uv" else None
    if prog in _RUNNERS:
        rest = args[1:] if args[:1] == ["run"] else args
        goals = [a for a in rest if not a.startswith("-")]
        if not (goals if prog == "make" else rest) or not all(
            g in _TARGETS for g in (goals if prog == "make" else rest[:1])
        ):
            return None
        if prog == "go":
            ok = all(a.partition("=")[0] in _GO for a in rest if a.startswith("-"))
            return [a.partition("=")[2] for a in rest if a.startswith("-")] if ok else None
        return _parse(rest, _RUNNERS[prog])
    return None


def _clean_word(w: shellparse.Word, policy: Policy, cwd: Path, moved: bool) -> bool:
    v = w.value
    if v.startswith("-") and not w.glob:
        return True  # an option: _known has looked at it and at its value
    if not v or v in DEVICES:
        return True
    if v.startswith("~") or (".." in v and (moved or w.glob)):
        return False
    if w.glob:
        found = glob.glob(v, root_dir=cwd, recursive=True, include_hidden=True)
        # A file named like an option would be read as one.
        if any(f.startswith("-") or not _clean_path(policy, f, cwd) for f in found):
            return False
        v = re.split(r"[*?\[]", v, maxsplit=1)[0] or "."
    # git's REV:PATH: a file of an older state, or of the index.
    _, colon, inner = v.partition(":")
    if colon and inner and not _clean_path(policy, inner.lstrip("0123:"), cwd):
        return False
    return _clean_path(policy, v, cwd)


__all__ = ["bash_stays_inside", "fallback_allowed", "stays_inside"]

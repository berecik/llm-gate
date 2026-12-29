# SPDX-License-Identifier: AGPL-3.0-or-later
"""What the agent may do without asking.

Every tool call is checked before it runs and gets a :class:`Decision`:
``allow`` (run it), ``ask`` (the owner says yes or no; headless mode cannot
ask and refuses) or ``deny`` (refused).

Rules come in layers:

* **base** — ``agent.yaml permissions`` (shipped defaults + site config);
* **user** — ``~/.config/llm-gate/permissions.yaml``: trusted, may lift a base deny;
* **project** — ``<root>/.llm-gate/permissions.yaml``: comes with the
  repository, so it is *not* trusted to lift a base deny or a built-in one;
* **session** — granted while the agent runs (``/permissions``, the ``a``
  answer at a prompt, ``--allow``); lifts denies for this run only.

Order of evaluation for one action (a command line is checked part by part,
and the worst verdict of its parts wins):

1. a deny rule of the user, the project or the session → **deny**;
2. a base deny or a built-in deny (``sudo``, writes outside the project or into
   ``.llm-gate``, a download piped into a shell) → **deny**, unless the session or
   the user file allows it;
3. something the check cannot trust (an unreadable command, a dynamic word
   where a path matters, a path that git may have replaced by a link earlier in the
   line) → **ask**, and a write into a ``.git`` or ``.llm-gate`` below the root →
   **deny**, whatever allow rules say;
4. a session allow → **allow**;
5. an ask rule (any layer) → **ask**;
6. an allow rule (any layer) → **allow**;
7. the built-in verdict: reads and edits inside the project are free, reads
   outside it ask, commands ask, except a leading ``cd`` into the project and
   ``sed -n`` that prints lines by number.

Folders a worktree links from the real project (``worktree.link``) can be read
and their programs run; writing through the link stays a write outside.
"""

from __future__ import annotations

import fnmatch
import glob
import hashlib
import itertools
import math
import os
import re
import shlex
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import lru_cache, partial
from pathlib import Path, PurePath
from typing import TYPE_CHECKING, Any, Literal

import yaml

from llm_gate.agent import gitindex, gitplaces, gitwrites, searches, shellparse
from llm_gate.agent.shellparse import SimpleCommand, Word
from llm_gate.agent.webclient import WebError, clean_host, inner_address
from llm_gate.agent.webtext import one_line
from llm_gate.knowledge.secrets import is_forbidden

if TYPE_CHECKING:
    from llm_gate.agent.contained import Box

Verdict = Literal["allow", "ask", "deny"]
KINDS = ("bash", "read", "write", "web")
PROJECT_RULES_FILE = ".llm-gate/permissions.yaml"
_RULE_KEYS = ("allow", "ask", "deny", "ask_assignments")
_MAX_GLOB = 5000  # files of one glob that are looked at
_RANK: dict[str, int] = {"allow": 0, "ask": 1, "deny": 2}

PRIVILEGE = frozenset({"sudo", "su", "doas", "pkexec", "run0"})
# Commands that change files: an argument outside the project is a write there.
WRITERS = frozenset(
    {
        "rm",
        "rmdir",
        "mv",
        "cp",
        "touch",
        "mkdir",
        "chmod",
        "chown",
        "chgrp",
        "ln",
        "tee",
        "truncate",
        "install",
        "rsync",
        "shred",
        "unlink",
        "patch",
    }
)
# Commands that only read the paths they are given (while no GUARDS option is used):
# others may write there, so for them a linked folder stays outside the project.
LINK_READERS = frozenset(
    [
        "ls",
        "cat",
        "head",
        "tail",
        "wc",
        "stat",
        "du",
        "tree",
        "grep",
        "egrep",
        "fgrep",
        "rg",
        "diff",
        "cmp",
        "cut",
        "find",
        "jq",
        "basename",
        "dirname",
        "realpath",
        "cd",
    ]
)
DOWNLOADERS = frozenset({"curl", "wget", "fetch", "aria2c"})
INTERPRETERS = frozenset(
    {"sh", "bash", "zsh", "dash", "ksh", "fish", "python", "perl", "ruby", "node", "php"}
)
SHELLS = frozenset({"sh", "bash", "zsh", "dash", "ksh"})
# Leading wrappers that run the rest of the words as the command.
WRAPPERS = frozenset({"time", "nohup", "command", "exec", "builtin"})
# Assignments in front of a command that change what it runs.
DANGEROUS_VARS = frozenset(
    {
        "PATH",
        "CDPATH",
        "LD_PRELOAD",
        "LD_LIBRARY_PATH",
        "LD_AUDIT",
        "DYLD_INSERT_LIBRARIES",
        "DYLD_LIBRARY_PATH",
        "BASH_ENV",
        "ENV",
        "PROMPT_COMMAND",
        "IFS",
        "GIT_SSH_COMMAND",
        "GIT_SSH",
        "GIT_EXEC_PATH",
        "GIT_CONFIG_GLOBAL",
        "GIT_CONFIG_SYSTEM",
        "GIT_CONFIG_COUNT",
        "PYTHONSTARTUP",
        "PYTHONPATH",
        "RIPGREP_CONFIG_PATH",
        "NODE_OPTIONS",
        "PAGER",
        "GIT_PAGER",
        "EDITOR",
        "VISUAL",
    }
)
# These too; what `env` runs with them is still looked at (_unwrap stops at those above).
_PROGRAM_VARS = frozenset(
    {
        "GIT_CONFIG_PARAMETERS",
        "GIT_EXTERNAL_DIFF",
        "GIT_EDITOR",
        "GIT_SEQUENCE_EDITOR",
        "GIT_ASKPASS",
        "SSH_ASKPASS",
        "GIT_PROXY_COMMAND",
        "GCONV_PATH",
        # make takes options (--eval, SHELL=) and more makefiles from these
        "MAKEFLAGS",
        "GNUMAKEFLAGS",
        "MFLAGS",
        "MAKEFILES",
    }
)
# These too, for the tools that a project's allowed commands start. Not in DANGEROUS_VARS, as
# behind `env` that would hide the command that they stand before from the deny rules.
_TOOL_VARS = frozenset(
    # Python: where its modules come from, and code or options that it starts with
    "PYTHONHOME PYTHONUSERBASE PYTHONBREAKPOINT PYTHONINSPECT PYTHONWARNINGS "  # noqa: SIM905
    "PYTHONPLATLIBDIR "
    "PYTHONPYCACHEPREFIX PYTHONEXECUTABLE PYTHON PYTEST_ADDOPTS PYTEST_PLUGINS "
    "COVERAGE_PROCESS_START "
    # pip and uv: another index, configuration, project or interpreter
    "PIP_INDEX_URL PIP_EXTRA_INDEX_URL PIP_FIND_LINKS PIP_CONFIG_FILE PIP_REQUIREMENT PIP_PYTHON "
    "UV_INDEX UV_DEFAULT_INDEX UV_EXTRA_INDEX_URL UV_FIND_LINKS UV_CONFIG_FILE UV_PYTHON "
    "UV_PROJECT UV_PROJECT_ENVIRONMENT UV_WORKING_DIRECTORY UV_WITH UV_ENV_FILE UV_OVERRIDE "
    # Node and Bun: modules, options, and the programs that packages start
    "NODE_PATH NODE_REPL_EXTERNAL_MODULE BUN_OPTIONS TS_NODE_COMPILER TS_NODE_PROJECT "
    "ESBUILD_BINARY_PATH NAPI_RS_NATIVE_LIBRARY_PATH "
    # Rust: the programs, their options (a linker, a plugin) and Cargo's configuration
    "RUSTC RUSTC_WRAPPER RUSTC_WORKSPACE_WRAPPER RUSTDOC RUSTFMT RUSTFLAGS RUSTDOCFLAGS "
    "RUSTUP_TOOLCHAIN RUSTUP_HOME CARGO CARGO_HOME CARGO_ENCODED_RUSTFLAGS "
    "CARGO_ENCODED_RUSTDOCFLAGS "
    # Go: options (-toolexec), the toolchain, and where modules come from unchecked
    "GOFLAGS GOPATH GOROOT GOENV GOWORK GOTOOLCHAIN GOTOOLDIR GOPROXY GOSUMDB GONOSUMDB GOPRIVATE "
    "GOINSECURE GOMODCACHE GOCACHEPROG GOAUTH GCCGO "
    # C, which make, Cargo's build scripts and cgo start: programs, and options that name some
    "CC CXX CPP LD AR AS FC HOST_CC HOST_CXX TARGET_CC TARGET_CXX CFLAGS CXXFLAGS CPPFLAGS "
    "LDFLAGS CGO_CFLAGS CGO_CPPFLAGS CGO_CXXFLAGS CGO_LDFLAGS PKG_CONFIG PKG_CONFIG_PATH "
    "COMPILER_PATH GCC_EXEC_PREFIX "
    # other languages: options and modules
    "PERL5OPT PERL5LIB PERLLIB PERL5DB RUBYOPT RUBYLIB "
    "JAVA_TOOL_OPTIONS _JAVA_OPTIONS JDK_JAVA_OPTIONS "
    # shells, and programs that others start; OpenSSL loads libraries that its file names
    "SHELLOPTS BASHOPTS PS4 SHELL ZDOTDIR MANPAGER LESSOPEN LESSCLOSE BROWSER "
    "OPENSSL_CONF OPENSSL_MODULES OPENSSL_ENGINES".split()
)
# Whole families. npm, pnpm and yarn take any of their settings so, in any case.
_TOOL_FAMILIES = re.compile(
    r"(?:LD|DYLD|CARGO_(?:TARGET|BUILD|ALIAS|REGISTRY|REGISTRIES)|CC|CXX|UV_INDEX|TOX|COREPACK"
    r"|BASH_FUNC|(?i:npm_config|pnpm_config|yarn))_.+",
    re.DOTALL,
)
# `NAME=`, `NAME+=`, `NAME[0]=`, and the `NAME%%=` of an exported shell function.
_ASSIGNED = re.compile(r"([A-Za-z_][^=+\[\]/$`\s%]*)(?:\[[^\]]*\]|%%)?\+?=")
_SETS_IF_UNSET = re.compile(r"\$\{(\w+):?=")
# Assignments that do so for git: another configuration (which names programs),
# repository or index, a file that git reads or writes. Every GIT_ variable counts that
# is not known to be harmless; GIT_TRACE=1 is, a trace written to a file is not.
_GIT_ASSIGNS = re.compile(
    r"(?:HOME|XDG_CONFIG_HOME)=.*"
    r"|GIT_(?!(?:(?:AUTHOR|COMMITTER)_\w+|OPTIONAL_LOCKS|TERMINAL_PROMPT|MERGE_AUTOEDIT"
    r"|CONFIG_NOSYSTEM|CEILING_DIRECTORIES|REFLOG_ACTION|ADVICE|NO_LAZY_FETCH"
    r"|NO_REPLACE_OBJECTS|FLUSH|PROGRESS_DELAY|(?:LITERAL|GLOB|NOGLOB|ICASE)_PATHSPECS)="
    r"|TRACE\w*=(?:\d|true|false)?\Z)\w*=.*",
    re.DOTALL,
)
# Harmless redirect targets.
DEVICES = frozenset({"/dev/null", "/dev/stdout", "/dev/stderr", "/dev/tty"})
# Bin folders whose programs are matched by their bare name.
SYSTEM_BIN = ("/usr/bin/", "/bin/", "/usr/local/bin/", "/usr/sbin/", "/sbin/", "/opt/homebrew/bin/")
PROJECT_BIN = (".venv/bin/", "venv/bin/", "node_modules/.bin/")
# Built-in allow rules hold only while none of these options is used: they make
# a read-only command write, delete or run another program.
GUARDS: dict[str, tuple[str, ...]] = {
    "find": (
        "-exec",
        "-execdir",
        "-ok",
        "-okdir",
        "-delete",
        "-fprint",
        "-fprint0",
        "-fprintf",
        "-fls",
        "-files0-from",
    ),
    "sort": ("-o", "--output", "--compress-program", "--files0-from"),
    "wc": ("--files0-from",),
    "du": ("--files0-from",),
    "tree": ("-o",),
    "rg": ("--pre", "--hostname-bin", "--search-zip", "-z"),
    "git diff": ("--output", "--ext-diff", "--textconv"),
    "git log": ("--output", "--ext-diff", "--textconv"),
    "git show": ("--output", "--ext-diff", "--textconv"),
    "git stash": ("--output", "--ext-diff", "--textconv"),
    "git blame": ("--output",),
    "git grep": ("-O", "--open-files-in-pager", "--textconv"),
    "git reflog": ("--output", "--ext-diff", "--textconv"),
    "git shortlog": ("--output",),
    "git rev-list": ("--output",),
    # They print the lines of a file as names, dates or patterns.
    "date": ("-s", "--set", "-f", "--file"),
    # A program from a file, which may load modules from any folder.
    "jq": ("-f", "--from-file", "-L", "--library-path"),
    "file": ("-f", "--files-from", "-m", "--magic-file", "-C", "--compile"),
}
# Options with which a command goes through links to other folders, whose names are then
# in none of its words: single letters, whole options, and the letters that take the rest
# of their word as a value. What `grep -R` and `rg -L` would reach is looked at file by
# file (searches.files_searched), so they ask only when it is outside, or secret.
_FOLLOWS: dict[str, tuple[str, tuple[str, ...], str]] = {
    "ls": ("LH", ("--dereference",), "ITw"),
    "find": ("LH", ("-follow",), ""),
    "du": ("LDH", ("--dereference",), "BdtX"),
    "tree": ("l", (), "LIPoHT"),
    "stat": ("L", ("--dereference",), "c"),
}
# Letters whose value is text, not a file: nothing after them in the word is a path.
_TEXT_LETTERS = {
    **dict.fromkeys(("grep", "egrep", "fgrep"), "emABCdD"),
    "rg": "eEgjmMrtTABCd",
    "ls": "ITw",
    "tree": "LIP",
    "diff": "xIFUW",
    "du": "Bdt",
    "pytest": "kmrnpW",
    "cut": "dfcb",
    "sort": "tk",
    "date": "dI",
    "stat": "c",
    "head": "nc",
    "tail": "nc",
    "git grep": "emABC",
    "git log": "SGLn",
    "git show": "SGL",
    "git diff": "SG",
    **dict.fromkeys(("git commit", "git tag", "git merge", "git stash"), "mSu"),
}
# Whole options that are the beginning of a guarded one.
_NOT_SHORTENED = frozenset({"--text"})
# All that `git branch` may be given and still only lists; so nothing shortened, and no
# `--no-list`, with which it creates a branch although `--list` is there too.
_BRANCH_LISTS = frozenset(
    ["all", "remotes", "verbose", "quiet", "list", "show-current", "contains", "merged"]
    + ["points-at", "sort", "format", "column", "color", "abbrev", "ignore-case", "omit-empty"]
)
# The rules that a command which would print a secret file is counted under.
_SEARCH_PRINTS = "a search that would print a secret file"
_GIT_PRINTS = "a git command that would print a secret file"
_GIT_STORES = "a git command that would store a secret file"
_MANY = "a git command on too many files"
#: Of a refusal that no rule lifts, in a run whose result is a diff.
RETURNS_DIFF = (
    "this run returns a diff: do not commit, switch, tag or stash here. Leave the changes "
    "in the files; llm-gate takes them from there"
)
#: Of a refusal in a worker's run, which sees only the history of its own worktree.
OWN_HISTORY = (
    "it may show work that did not lead to the files here: another branch, a stash, an earlier "
    "attempt, or a branch that has moved on since this run began. This run sees only its own "
    "history: use git log, git diff or git diff HEAD~N without it"
)
_OTHER_HISTORY = "git history of another branch or an earlier attempt"
#: Folders in which no tool moves, copies or deletes anything, whatever the rules say.
#: Below the project's root none writes there either.
KEPT = frozenset({".git", ".llm-gate"})
_KEPT_RULE = "a write into .git or .llm-gate"
_OTHER_REPOSITORY = "git in another repository than the project's"
_AFTER_MOVE = "a path after git changed the files"
_UNIGNORES = "a change to .gitignore that may uncover a secret file"
#: Said when the rules' own files, or files that no one may write, are not what they were.
BROKEN_RULES = "git changed files that the rules protect"
#: What a refused search in the shell names first: a tool that needs no question.
GREP_TOOL = "use the grep tool: it searches all the others and skips secret-looking files by name"
#: … by whatever ran during the run, a program that a check started as well.
RULES_CHANGED = "files that the rules protect changed during the run"
_MAX_TREE = 5000  # entries of a folder that a git command names
# They change how git reads the paths it is given.
_PATHSPECS = re.compile(r"--\w+-pathspecs|GIT_\w+_PATHSPECS=.*", re.DOTALL)
# git commands that leave the index as it is. After another one in the same line the
# index is not the one that is read before the line runs.
_INDEX_KEPT = frozenset(
    [
        "diff",
        "show",
        "log",
        "whatchanged",
        "diff-tree",
        "diff-index",
        "diff-files",
        "format-patch",
        "status",
        "grep",
        "blame",
        "annotate",
        "ls-files",
        "ls-tree",
        "rev-parse",
        "rev-list",
        "branch",
        "remote",
        "cat-file",
        "shortlog",
        "describe",
        "reflog",
        "merge-base",
        "name-rev",
        "check-ignore",
        "check-attr",
        "count-objects",
    ]
)
# Those of them that may also run in a submodule or another worktree of the project.
_READS_ELSEWHERE = _INDEX_KEPT - {"format-patch", "cat-file"}
# After these the index holds nothing but what it held, what they name, and what they
# would add from the working tree or from a commit that was looked at.
_INDEX_FOLLOWED = frozenset({"add", "commit", "switch", "checkout", "merge", "mv", "rm"})
# They may give git another repository or index (also from the agent's environment).
_GIT_PLACES = ("GIT_DIR", "GIT_INDEX_FILE", "GIT_WORK_TREE", "GIT_COMMON_DIR")
# `$F`, `${F}`, `$1`, `$@`; how many values of a line's variables are tried.
_VARIABLE = re.compile(r"\$(?:\{(\w+|@)\}|([A-Za-z_]\w*|[0-9@*]))")
_MAX_VALUES = 64
_MAX_VALUE = 4096  # characters of one value
_SETS_VARS = frozenset({"export", "declare", "typeset", "readonly", "local"})
# git options before the subcommand.
_GIT_FLAGS = frozenset({"--no-pager", "-P", "-p", "--paginate", "--no-optional-locks"})
# --bare makes the folder git stands in its repository, with a `config` of that folder.
_GIT_UNSAFE = (
    *("-c", "--exec-path", "--git-dir", "--work-tree", "--namespace", "--config-env"),
    *("--bare", "--attr-source"),
)
# A jq program reads more than the files of its words: modules from any folder, the
# environment, the name of its input.
_JQ_REACHES = re.compile(
    r"\b(?:import|include|input_filename|get_search_list)\b|(?<![.\w])env\b|\$ENV|\$__"
)


@dataclass(slots=True)
class Decision:
    """The verdict on one action. ``parts`` lists what was checked (the
    normalised commands of a line, or the path); ``reason`` says why."""

    verdict: Verdict
    reason: str = ""
    parts: list[str] = field(default_factory=list)
    kind: str = ""
    target: str = ""
    #: For each thing it asks about: the rule that made it ask (a short name to
    #: count by) and the ``--allow`` rule that would let it run, "" = none does.
    needs: list[tuple[str, str]] = field(default_factory=list)
    #: Of a command line: the words of each command in it, without the paths of ``parts``.
    commands: list[list[str]] = field(default_factory=list, repr=False, compare=False)

    @property
    def allowed(self) -> bool:
        return self.verdict == "allow"


def worst(decisions: Iterable[Decision], *, kind: str = "", target: str = "") -> Decision:
    ds = list(decisions)
    if not ds:
        return Decision("allow", "nothing to run", [], kind, target)
    top = max(_RANK[d.verdict] for d in ds)
    verdict: Verdict = "deny" if top == 2 else "ask" if top == 1 else "allow"
    reasons = [d.reason for d in ds if d.verdict == verdict and d.reason]
    parts: list[str] = []
    for d in ds:
        parts.extend(p for p in d.parts if p not in parts)
    needs = [n for d in ds if d.verdict == verdict for n in d.needs]
    reason = "; ".join(dict.fromkeys(reasons))
    return Decision(verdict, reason, parts, kind, target, list(dict.fromkeys(needs)))


# -- what would have allowed it --------------------------------------------------------

#: Rules that no ``--allow`` changes, by the name they are counted under.
UNREADABLE = "a command that cannot be checked"
UNKNOWN_PATH = "a reader given a path that is not known before the shell runs"
BY_PROC = "a path that leads through /proc"
#: Programs that print files, or what lies in folders; also git's that take any path.
_OPENS = (LINK_READERS - {"basename", "dirname", "realpath", "cd"}) | {"file", "sort", "uniq"}
#: The same of what prints the lines that it finds fault with, also behind ``uv run`` and
#: ``python -m``.
_QUOTES = frozenset(
    {"shellcheck", "ruff", "mypy", "pyright", "flake8", "black", "eslint", "tsc", "cargo", "go"}
)
#: The same of git: with one of these options (``diff`` without) it takes any path.
_GIT_OPENS = {"diff": "", "grep": "--no-index", "blame": "--contents"}
#: What a command is asked about when it reads, or may read, something private.
MATERIAL_RULES = frozenset(
    {
        BY_PROC,
        UNKNOWN_PATH,
        "a read outside the project",
        "a read of a secret file",
        _KEPT_RULE,
        _OTHER_REPOSITORY,
        _AFTER_MOVE,
        _SEARCH_PRINTS,
        _GIT_PRINTS,
        UNREADABLE,
    }
)
#: Never suggested: they print the environment.
_PRINT_ENV = frozenset({"env", "printenv", "set", "export", "declare", "typeset"})


def _bash_rule(words: list[str]) -> str:
    """The rule for exactly this command (and what follows it)."""
    if words[0] in _PRINT_ENV or words[0].startswith("<"):
        return ""
    return "bash:" + " ".join(_quote(glob.escape(w)) for w in words)


def allow_options(needs: Iterable[tuple[str, str]]) -> str:
    """The options that allow all of ``needs``; ``""`` when one cannot be allowed."""
    rules = [r for _, r in needs]
    return "" if not all(rules) else " ".join(f"--allow {shlex.quote(r)}" for r in rules)


def refused_by_rule(refused: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Refused calls counted by rule, the most frequent first. A call that broke
    several rules counts under each. ``allow``: the ``--allow`` rules that would
    have let them run (at most 20); none = no rule does, or none is suggested."""
    rows = []
    for r in refused:
        needs = r.get("needs") or [{"rule": str(r.get("reason") or ""), "allow": ""}]
        rules = dict.fromkeys(str(n["rule"]) for n in needs)
        rows += [
            {
                "rule": rule,
                "count": 1,
                "example": str(r.get("target") or ""),
                "allow": [n["allow"] for n in needs if n["rule"] == rule and n["allow"]],
            }
            for rule in rules
        ]
    return merge_by_rule(rows)


def merge_by_rule(rows: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for r in rows:
        to = out.setdefault(r["rule"], {**r, "count": 0, "allow": []})
        to["count"] += r["count"]
        to["allow"] = list(dict.fromkeys([*to["allow"], *r["allow"]]))[:20]
    return sorted(out.values(), key=lambda x: -x["count"])


# -- rules ---------------------------------------------------------------------------


@dataclass(slots=True)
class RuleSet:
    """``{verdict: {kind: [pattern, …]}}``. ``ask_assignments``: variables that make a command
    ask when it sets them, besides the built-in ones; no file can take one of those off.
    ``unknown``: other keys at the top, which mean nothing (``denies``)."""

    rules: dict[str, dict[str, list[str]]] = field(default_factory=dict)
    source: str = ""
    ask_assignments: tuple[str, ...] = ()
    unknown: tuple[str, ...] = ()

    @classmethod
    def of(cls, data: Any, source: str = "") -> RuleSet:
        out: dict[str, dict[str, list[str]]] = {}
        if not isinstance(data, Mapping):
            return cls({}, source)
        for verdict in ("allow", "ask", "deny"):
            block = data.get(verdict) or {}
            if not isinstance(block, Mapping):
                raise ValueError(  # noqa: TRY004 — a config error, kept as ValueError
                    f"{source}: {verdict} must be a mapping of kind → list"
                )
            for kind, pats in block.items():
                if kind not in KINDS:
                    raise ValueError(f"{source}: unknown kind {kind!r} (one of {', '.join(KINDS)})")
                if isinstance(pats, str):
                    pats = [pats]
                if not isinstance(pats, list):
                    raise ValueError(  # noqa: TRY004 — a config error, kept as ValueError
                        f"{source}: {verdict}.{kind} must be a list"
                    )
                out.setdefault(verdict, {})[str(kind)] = [str(p) for p in pats if str(p).strip()]
            for pat in (out.get(verdict) or {}).get("web", []):
                check_host_pattern(pat, f"{source}: {verdict}.web")
        names = data.get("ask_assignments")
        names = [] if names is None else [names] if isinstance(names, str) else names
        if not isinstance(names, list) or not all(
            isinstance(n, str) and re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", n) for n in names
        ):
            raise ValueError(f"{source}: ask_assignments must be a list of names of variables")
        other = tuple(str(k) for k in data if k not in _RULE_KEYS)
        return cls(out, source, tuple(names), other)

    @classmethod
    def from_file(cls, path: Path) -> RuleSet:
        if not path.is_file():
            return cls({}, str(path))
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        return cls.of(data, str(path))

    def patterns(self, verdict: str, kind: str) -> list[str]:
        return (self.rules.get(verdict) or {}).get(kind) or []

    def add(self, verdict: str, kind: str, pattern: str) -> None:
        lst = self.rules.setdefault(verdict, {}).setdefault(kind, [])
        if not any(p == pattern and type(p) is type(pattern) for p in lst):
            lst.append(pattern)

    def as_dict(self) -> dict[str, dict[str, list[str]]]:
        rules = ((v, self.rules[v]) for v in ("allow", "ask", "deny") if v in self.rules)
        return {v: {k: list(p) for k, p in kinds.items()} for v, kinds in rules}


def unknown_key(where: str, key: str, known: Iterable[str]) -> str:
    """The notice for a key in a file of the owner that nobody reads."""
    return (
        f"{where}: the key {one_line(key, 80)!r} is not known and has no effect "
        f"(known: {', '.join(known)})"
    )


def parse_rule(text: str) -> tuple[str, str]:
    """``"bash:make test"`` → ``("bash", "make test")`` (the command-line form)."""
    kind, sep, pattern = text.partition(":")
    kind = kind.strip()
    if not sep or kind not in KINDS or not pattern.strip():
        raise ValueError(f"a rule is KIND:PATTERN with KIND one of {', '.join(KINDS)}: {text!r}")
    if kind == "web":
        check_host_pattern(pattern.strip(), repr(text))
    return kind, pattern.strip()


def check_host_pattern(pattern: str, where: str) -> None:
    """:class:`ValueError` for a ``web`` pattern that no host can match, such as a URL
    or ``example.org:443``: a deny rule that never applies must not pass for one."""
    try:
        _host_pattern(pattern)
    except WebError as exc:
        raise ValueError(
            f"{where}: {pattern!r} is not a host; write docs.example.org, *.example.org or * "
            "(no port, no path; an IPv6 address in full, without wildcards)"
        ) from exc


@lru_cache(maxsize=1024)
def _host_pattern(pattern: str) -> str:
    """``pattern`` as hosts are written when they are compared; :class:`WebError` if
    no host can match it."""
    pat = pattern.strip()
    if not set(pat) & set("*?"):
        return inner_address(clean_host(pat))
    pat = pat.lower().removesuffix(".")
    try:
        labels = [x if x.isascii() else x.encode("idna").decode() for x in pat.split(".")]
    except UnicodeError as exc:
        raise WebError("not a host") from exc
    pat = ".".join(labels)
    clean_host(re.sub(r"[*?]", "a", pat))  # one of the names it stands for
    return pat


def host_matches(pattern: str, host: str) -> bool:
    """``example.org`` is that host alone, ``*.example.org`` those below it, ``*`` all."""
    return fnmatch.fnmatchcase(inner_address(host), _host_pattern(pattern))


class _Exact(str):
    """The rule for one command that was approved as it stands: no word may follow it. Its
    text has the globs escaped, so that it widens nothing where it is handed on as text."""

    __slots__ = ()


def command_matches(pattern: str, words: list[str]) -> bool:
    """A command rule matches when its words are a prefix of the command's
    words; ``*`` / ``?`` / ``[…]`` glob inside a word; a lone ``*`` matches
    any command. The rule of :meth:`Policy.grant_command` matches that command alone."""
    try:
        pw = shlex.split(pattern)
    except ValueError:
        pw = pattern.split()
    if not pw:
        return False
    if pw == ["*"]:
        return bool(words)
    if len(words) < len(pw) or (isinstance(pattern, _Exact) and len(words) > len(pw)):
        return False
    return all(fnmatch.fnmatchcase(w, p) for w, p in zip(words, pw, strict=False))


_MAKE_PLAIN = re.compile(r"-j\d*|-[ksn]|--no-print-directory")
_MAKE_ONE = re.compile(r"ONLY=(?:\./)?acceptance(?:/(?!\.\.(?:/|\Z))[\w.][\w.-]*)+")


def allow_matches(pattern: str, words: list[str]) -> bool:
    """:func:`command_matches` for an allow rule. To ``make`` each further word is another
    target, or changes what the target runs: ``SHELL=./x``, ``--eval=…``, ``-f``. So a rule
    for it covers only its own words and a few options that change nothing. ``ONLY=FILE``
    of the acceptance tests is one more (:mod:`.judgekit`); the rules for its makefiles
    take nothing else."""
    if not command_matches(pattern, words) or words[0].rpartition("/")[2] not in _MAKES:
        return command_matches(pattern, words)
    try:
        own = shlex.split(pattern)
    except ValueError:
        own = pattern.split()
    if own == ["*"]:
        return True
    given, more = words[: len(own)], words[len(own) :]
    wild = [w for w, p in zip(given, own, strict=True) if p not in (w, glob.escape(w))]
    if any(w.startswith("-") or "=" in w for w in wild):
        return False  # what `*` stands for is a target
    kit = any(re.fullmatch(r"acceptance/[\w.-]+\.mk", w) for w in given)
    return all(
        ("acceptance" in given and _MAKE_ONE.fullmatch(w)) or (not kit and _MAKE_PLAIN.fullmatch(w))
        for w in more
    )


_MAKES = frozenset({"make", "gmake"})


def _glob_re(pattern: str) -> re.Pattern[str]:
    out, i = [], 0
    while i < len(pattern):
        c = pattern[i]
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif c == "*":
            out.append("[^/]*")
            i += 1
        elif c == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(c))
            i += 1
    return re.compile("".join(out) + r"\Z")


def path_matches(pattern: str, path: Path, root: Path) -> bool:
    """A path rule: relative patterns match the project-relative path (inside
    the project only); ``/…`` and ``~/…`` match the absolute path. A pattern
    naming a folder (``docs/`` or ``docs``) also covers what is inside it."""
    pat = pattern.strip()
    if pat.startswith("~"):
        pat = os.path.expanduser(pat)
    if os.path.isabs(pat):
        subject = path.as_posix()
    else:
        try:
            subject = path.relative_to(root).as_posix()
        except ValueError:
            return False
        pat = pat.removeprefix("./")
    pat = pat.rstrip("/") or "/"
    rx = _glob_re(pat)
    if rx.match(subject):
        return True
    return not any(ch in pat for ch in "*?") and (subject + "/").startswith(pat.rstrip("/") + "/")


# -- the policy ----------------------------------------------------------------------


@dataclass(slots=True)
class _Part:
    """One simple command, normalised."""

    words: list[str]
    shown: str
    hard: Decision | None  # a verdict that rules other than deny don't change
    builtin_deny: str = ""  # a built-in deny reason
    guarded: bool = False  # base allow rules don't hold (a guard option is used)
    spellings: list[list[str]] = field(default_factory=list)  # as typed; from the project's root
    free: str = ""  # why the built-in verdict is to allow it
    why: str = ""  # why it is guarded


class Policy:
    """The rules for one project. Not thread-safe (the agent is one loop)."""

    def __init__(
        self,
        root: Path,
        *,
        base: RuleSet | None = None,
        user: RuleSet | None = None,
        project: RuleSet | None = None,
        links: Mapping[str, Path] | None = None,
        returns_diff: bool = False,
        own_history: bool = False,
    ) -> None:
        """``links``: folders linked into ``root`` (name → the real folder), as
        the worktree was made; never read from ``root``, where a task can write.
        ``returns_diff``: ``root`` is a worktree made for one run, whose result is the
        change of its files. It shares branches, tags and stashes with the owner's.
        ``own_history``: … and a program asked for it, which may have tried before: git may
        not show what is not in the history of ``HEAD``."""
        self.returns_diff = returns_diff
        self.own_history = own_history
        #: Is a reader asked about where a word of it is not known before the shell runs?
        self.asks_unknown = returns_diff
        self.root = Path(os.path.realpath(root))
        self.base = base or RuleSet({}, "base")
        self.user = user or RuleSet({}, "user")
        self.project = project or RuleSet({}, "project")
        self.session = RuleSet({}, "session")
        self._project_hosts: list[str] = []  # that the project's own file allows
        self.ignored_web: list[str] = []  # hosts allowed by the project's file, without effect
        self._index_moved = False  # does the line checked now change git's index?
        self._files_moved = False  # … or files, so that .gitignore may be another one?
        # … or files that it does not name, among them links; the current commit; the
        # index, from another commit? And does a part run beside the others?
        self._tree_moved = self._refs_moved = self._index_other = self._beside = False
        # Of these moves, what is not known; the links that a known one brings in. May an
        # ignore file leave out less? The index hold other files, a branch or a stash
        # have moved in a way that is not followed?
        self._tree_unknown = self._ignores_moved = False
        self._index_unknown = self._refs_unknown = False
        self._new_links: set[Path] = set()
        self._made: list[Path] = []  # what the line writes itself
        self.inits = False  # does the line make the project a repository?
        self._repository = gitplaces.repository(self.root)
        self._registered = gitplaces.registered(self._repository, self.root)
        self.links = {n: Path(os.path.realpath(p)) for n, p in (links or {}).items()}
        #: The sandbox for commands that no rule allows (:mod:`.contained`); only the tool
        #: that runs a worker's commands asks it, ``None`` = they are refused.
        self.box: Box | None = None
        self.box_settled = False  # decided for the whole job, before any worker ran
        #: The commands of the project's ``checks.yaml`` as it was when the rules were read,
        #: each with its folder: the owner's own lines (:meth:`owners_line`).
        self.own_lines: frozenset[tuple[str, str]] = frozenset()
        self._owned = False  # is the line checked now one of the owner's?
        #: Notices about keys in the files of :meth:`load` that mean nothing. Who starts a
        #: run says them; :meth:`for_run` does not hand them on, so each is said once.
        self.unknown_keys: list[str] = []

    @classmethod
    def load(
        cls,
        root: Path,
        base: Mapping[str, Any],
        user_file: Path,
        *,
        links: Mapping[str, Path] | None = None,
        returns_diff: bool = False,
        own_history: bool = False,
        project_web: bool = False,
    ) -> Policy:
        """``project_web``: hosts that the project's own file allows count too. Else a
        repository from elsewhere could open the internet for itself."""
        own = Path(root) / ".llm-gate"
        # A link could lead to a file that an agent may write.
        if any(p.is_symlink() for p in (own, own / "permissions.yaml")) and own.name not in (
            links or {}
        ):
            raise ValueError(f"{own / 'permissions.yaml'} is reached through a link: not read")
        project = RuleSet.from_file(own / "permissions.yaml")
        hosts = project.rules.get("allow", {}).pop("web", [])
        policy = cls(
            root,
            base=RuleSet.of(base, "agent.yaml permissions"),
            user=RuleSet.from_file(user_file),
            project=project,
            links=links,
            returns_diff=returns_diff,
            own_history=own_history,
        )
        policy.own_lines = lines_of_checks(Path(root))
        policy.unknown_keys = _unknown_keys(Path(root), policy)
        policy._project_hosts = hosts
        policy._open_web(project_web)
        return policy

    def _open_web(self, project_web: bool) -> None:
        self.ignored_web = [] if project_web else self._project_hosts
        if project_web and self._project_hosts:
            rules = self.project.as_dict()
            rules.setdefault("allow", {})["web"] = list(self._project_hosts)
            self.project = replace(self.project, rules=rules)

    @property
    def ask_assignments(self) -> frozenset[str]:
        """The variables that the rules of any layer add to those that ask."""
        layers = (self.base, self.user, self.project)
        return frozenset(n for layer in layers for n in layer.ask_assignments)

    def without_rules(self) -> Policy:
        """The built-in checks alone, for the same project as it was at the start."""
        out = Policy(self.root, links=self.links)
        out.own_lines = self.own_lines
        return self._with_state(out)

    def _with_state(self, other: Policy) -> Policy:
        other._repository, other._registered = self._repository, self._registered
        return other

    def for_run(
        self,
        root: Path,
        *,
        links: Mapping[str, Path] | None = None,
        returns_diff: bool = False,
        own_history: bool = False,
        project_web: bool = False,
    ) -> Policy:
        """The same rules for a run in ``root``, a working tree made from this project
        (or the project itself). Nothing is read there: an earlier run, or a program that
        it started, may have written other rules."""
        out = Policy(
            root,
            base=self.base,
            user=self.user,
            project=self.project,
            links=links,
            returns_diff=returns_diff,
            own_history=own_history,
        )
        out.own_lines = self.own_lines
        out._project_hosts = self._project_hosts
        out._open_web(project_web)
        out.box_settled = self.box_settled
        if self.box is not None:
            out.box = self.box.at(out)
        return self._with_state(out) if out.root == self.root else out

    def repository_made(self) -> None:
        """The project became a repository by a ``git init`` that was allowed."""
        self._repository = gitplaces.repository(self.root)

    # -- session -----------------------------------------------------------------------
    def grant(self, kind: str, pattern: str) -> None:
        self.session.add("allow", kind, pattern)

    def grant_command(self, part: str) -> None:
        """Allow this one command (a part of :attr:`Decision.parts`), and no other: ``*``,
        ``?`` and ``[`` in it stand for themselves."""
        try:
            words = shlex.split(part)
        except ValueError:  # it cannot be read, so no rule can allow it
            return
        self.session.add("allow", "bash", _Exact(" ".join(_quote(glob.escape(w)) for w in words)))

    def forbid(self, kind: str, pattern: str) -> None:
        self.session.add("deny", kind, pattern)

    def grant_decision(self, d: Decision) -> None:
        """Allow, for this session, exactly what ``d`` asked about."""
        if d.kind == "bash":
            for p in d.parts:
                self.grant_command(p)
        elif d.kind in ("read", "write") and d.target:
            self.grant(d.kind, d.target)
        elif d.kind == "web":  # the hosts, and for a download the file
            for _, rule in d.needs:
                if rule:
                    self.grant(*parse_rule(rule))

    # -- paths -------------------------------------------------------------------------
    def resolve(self, path: str | Path, cwd: Path | None = None) -> Path:
        p = Path(os.path.expanduser(str(path)))
        if not p.is_absolute():
            p = (cwd or self.root) / p
        return Path(os.path.realpath(p))

    def inside(self, path: Path) -> bool:
        return path == self.root or self.root in path.parents

    def _view(self, path: Path) -> PurePath | None:
        """A resolved path as the project sees it: relative to the root, or to
        the name of the link it is reached through; ``None`` = outside."""
        if self.inside(path):
            return path.relative_to(self.root)
        for name, target in self.links.items():
            if path == target or target in path.parents:
                return PurePath(name) / path.relative_to(target)
        return None

    def _secret_outside(self, path: Path) -> bool:
        """Judged below the folder it shares with the project: a project that
        lives under ``~/.cache`` does not make its neighbours secret."""
        return is_forbidden(path.relative_to(os.path.commonpath([path, self.root])))

    def _layers(self, verdict: str, kind: str) -> dict[str, list[str]]:
        return {
            "session": self.session.patterns(verdict, kind),
            "user": self.user.patterns(verdict, kind),
            "project": self.project.patterns(verdict, kind),
            "base": self.base.patterns(verdict, kind),
        }

    def _decide(
        self,
        kind: str,
        match: Any,
        *,
        builtin: Verdict,
        reason: str,
        builtin_deny: str = "",
        hard: Decision | None = None,
        base_allow_ok: bool = True,
        shown: str = "",
        needs: tuple[str, str] = ("", ""),
        allows: Any = None,
    ) -> Decision:
        """``allows``: ``match`` for the allow rules, where they are read more narrowly."""

        def hit(verdict: str, layers: Iterable[str]) -> str:
            lay = self._layers(verdict, kind)
            fits = allows if allows and verdict == "allow" else match
            for name in layers:
                for pat in lay[name]:
                    if fits(pat):
                        return f"{name} {verdict} rule {pat!r}"
            return ""

        parts = [shown] if shown else []
        if why := hit("deny", ("session", "user", "project")):
            return Decision("deny", why, parts, kind, shown, [(why, "")])
        lifted = ""
        deny_why = builtin_deny or hit("deny", ("base",))
        if deny_why:
            lifted = hit("allow", ("session", "user"))
            if not lifted:
                rule = needs[0] if kind == "write" and builtin_deny else ""
                return Decision("deny", deny_why, parts, kind, shown, [(rule or deny_why, "")])
        if hard is not None:
            asks = hard.needs or [(UNREADABLE, "")]
            return Decision(hard.verdict, hard.reason, parts, kind, shown, asks)
        if lifted:
            return Decision("allow", lifted, parts, kind, shown)
        if why := hit("allow", ("session",)):
            return Decision("allow", why, parts, kind, shown)
        if why := hit("ask", ("user", "project", "base")):
            return Decision("ask", why, parts, kind, shown, [(why, needs[1])])
        if why := hit("allow", ("user", "project")):
            return Decision("allow", why, parts, kind, shown)
        if base_allow_ok and (why := hit("allow", ("base",))):
            return Decision("allow", why, parts, kind, shown)
        asks = [needs] if builtin == "ask" else []
        return Decision(builtin, reason, parts, kind, shown, asks)

    def check_read(
        self, path: str | Path, cwd: Path | None = None, *, may_write: bool = False
    ) -> Decision:
        """``may_write``: it is given to a program that could write there too."""
        p = self.resolve(path, cwd)
        rel = self._view(p)
        seen = p if rel is None else self.root / rel
        secret = self._secret_outside(p) if rel is None else is_forbidden(rel)
        builtin: Verdict = "ask"
        if rel is None:
            rule = "a read outside the project"
            reason = f"{p} is outside the project" + (
                " and looks like a secret file" if secret else ""
            )
        elif secret:
            rule, reason = "a read of a secret file", f"{rel} looks like a secret file"
        elif may_write and not self.inside(p):
            rule = "a linked folder given to a program that may write"
            reason = f"{rel} is in a linked folder, which is for reading, and this may write there"
        else:
            builtin, rule, reason = "allow", "", "inside the project"
        name = str(p) if rel is None else rel.as_posix()
        # Nobody is told how to open a secret file or a process's environment.
        plain = not secret and not name.startswith("/proc") and not set(name) & set("*?")
        return self._decide(
            "read",
            lambda pat: path_matches(pat, p, self.root) or path_matches(pat, seen, self.root),
            builtin=builtin,
            reason=reason,
            shown=str(p),
            needs=(rule, f"read:{name}" if plain else ""),
        )

    def entry(self, path: str | Path, cwd: Path | None = None) -> Path:
        """Like :meth:`resolve`, but a link is the link itself, not where it leads."""
        p = Path(os.path.expanduser(str(path)))
        p = p if p.is_absolute() else (cwd or self.root) / p
        if p.name in ("", ".."):
            return self.resolve(p)
        return Path(os.path.realpath(p.parent)) / p.name

    def check_write(
        self,
        path: str | Path,
        cwd: Path | None = None,
        *,
        link: bool = False,
        content: str | None = None,
        adds: bool = False,
    ) -> Decision:
        """``link``: a link is replaced or removed itself, nothing is written through it.
        ``content``: what is written, where that is known; ``adds``: something harmless
        is added at the end."""
        p = self.entry(path, cwd) if link else self.resolve(path, cwd)
        inside = self.inside(p)
        name = p.relative_to(self.root).as_posix() if inside else str(p)
        # As it is written, too: a link named `.git` leads somewhere else.
        typed = Path(os.path.normpath((cwd or self.root) / os.path.expanduser(str(path))))
        hard = self._kept(p) or self._kept(typed) or (None if adds else self._uncovers(p, content))
        top = PurePath(name).parts[:1] if inside else ()
        deny, rule = "" if inside else f"{p} is outside the project", "a write outside the project"
        if top and top[0].casefold() == ".llm-gate":
            deny, rule = f"{name}: the agent does not change its own rules", _KEPT_RULE
        in_git = top == (".git",)
        return self._decide(
            "write",
            lambda pat: path_matches(pat, p, self.root),
            builtin="ask" if in_git else "allow" if inside else "deny",
            reason=f"{name} is git's own" if in_git else "inside the project" if inside else deny,
            builtin_deny=deny,
            hard=hard,
            base_allow_ok=not in_git,
            shown=str(p),
            needs=(rule if deny else "", "" if set(name) & set("*?") else f"write:{name}"),
        )

    def _kept(self, p: Path) -> Decision | None:
        """No rule and no answer lets anything be written there: a ``.git`` or
        ``.llm-gate`` below the root would be another repository's, whose configuration
        names programs and folders, or other rules. The root's own are for the rules."""
        if not self.inside(p):
            return None
        parts = p.relative_to(self.root).parts
        for i, part in enumerate(parts):
            if part.casefold() not in KEPT:
                continue
            if i == 0 and part.casefold() == ".llm-gate":
                continue  # denied by itself, and only the owner's own rule lifts it
            own = self.root / ".git"
            for_rules = i == 0 and part == ".git" and len(parts) > 1
            if for_rules and (own.is_dir() or not os.path.lexists(own)):
                continue
            why = f"{'/'.join(parts)}: nothing may be written into {part} there"
            return Decision("deny", why, needs=[(_KEPT_RULE, "")])
        return None

    def _uncovers(self, p: Path, content: str | None) -> Decision | None:
        """The word on a change of a ``.gitignore`` after which git may no longer leave
        out a secret-looking file that is there."""
        if p.name.casefold() != ".gitignore" or not self.inside(p):
            return None
        if content is not None:
            try:
                old = p.read_text(encoding="utf-8", errors="replace") if p.is_file() else ""
            except OSError:
                old = "?"
            if gitwrites.ignores_as_much(old, content):
                return None
        if not p.parent.is_dir():
            return None
        found = _secrets_among(p.parent, gitwrites.ignored(p.parent))
        if not found:
            return None
        why = (
            f"git leaves out {', '.join(found[:3])} (secret-looking) by its ignore rules, and "
            "after this change it may not; only add lines to .gitignore, with edit"
        )
        return Decision("ask", why, needs=[(_UNIGNORES, "")])

    # -- what git may have changed -----------------------------------------------------
    def protected_state(self) -> dict[str, str]:
        """The files that no tool may write, and what is in them now: those of
        ``.llm-gate`` and all that a deny rule covers. Taken before and after a git
        command that changes files, since not all of them can be told from its words."""
        own = self.root / ".llm-gate"
        names = [own, *_below(own)]
        patterns = [p for pats in self._layers("deny", "write").values() for p in pats]
        if patterns and self._repository is not None:
            top = self._repository[0]
            files = {top / n for n in gitwrites.tracked(top) or []}
            for pat in patterns:  # those that git does not track yet
                start = _WILD_PART.split(pat, maxsplit=1)[0].strip("/")
                if start and pat[0] not in "/~":
                    files.update(_below(self.root / start))
            names += [
                f
                for f in sorted(files)
                if self.inside(f)
                and any(path_matches(p, f, self.root) for p in patterns)
                and self.check_write(f, link=True).verdict == "deny"
            ]
        return {
            f.relative_to(self.root).as_posix(): said for f in names if (said := _content_mark(f))
        }

    @staticmethod
    def broken_rules(before: Mapping[str, str], after: Mapping[str, str]) -> str:
        """What is wrong when the two differ; ``""`` = nothing."""
        names = [n for n in sorted({*before, *after}) if before.get(n) != after.get(n)]
        if not names:
            return ""
        more = f" and {len(names) - 5} more" if len(names) > 5 else ""
        return (
            f"{BROKEN_RULES}: {', '.join(names[:5])}{more}. Nothing was put back; "
            "the owner has to look at it before anything else runs here"
        )

    def changed_rules(self, before: Mapping[str, str], *, lets: Policy | None = None) -> str:
        """Which of the files that the rules protect are not what they were at the start of
        the run (``before``: :meth:`protected_state`), whatever changed them; ``""`` = none.
        Not those that the owner's own rules (of ``lets``, else of this one) let the agent
        write."""
        after, lets = self.protected_state(), lets or self
        names = [n for n in sorted({*before, *after}) if before.get(n) != after.get(n)]
        if ".llm-gate" in names and "folder" in (before.get(".llm-gate"), after.get(".llm-gate")):
            # A folder that is new or gone: for what is in it, see there.
            there = {before.get(".llm-gate", ""), after.get(".llm-gate", "")}
            if there == {"folder", ""} and len(names) > 1:
                names.remove(".llm-gate")
        names = [n for n in names if not lets.check_write(self.root / n, link=True).allowed]
        if not names:
            return ""
        more = f" and {len(names) - 5} more" if len(names) > 5 else ""
        own = any(PurePath(n).parts[:1] == (".llm-gate",) for n in names)
        what = " (the change touches .llm-gate/, the project's checks and permissions)"
        return (
            f"{RULES_CHANGED}: {', '.join(names[:5])}{more}{what if own else ''}. Nothing was "
            "put back; look at it before anything else runs with these files"
        )

    def check_change(self, paths: Iterable[Path], same: Iterable[Path] = ()) -> Decision:
        """Every one of ``paths`` is changed or removed: a write to each. ``same``: those
        whose content stays."""
        kept = {*same}
        return self._all((p, self.check_write(p, link=True, adds=p in kept)) for p in paths)

    def check_move(self, pairs: Iterable[tuple[Path, Path]], *, copy: bool = False) -> Decision:
        """Every ``(source, destination)``: the first is read (and removed), the second
        written, and a secret-looking file does not get a name that hides what it is."""

        def each() -> Iterable[tuple[Path, Decision]]:
            for src, dst in pairs:
                if self._hides(src, dst):
                    why = "looks like a secret file and may not get a plain name"
                    yield src, Decision("deny", why, [str(src)], "write", str(src), [(why, "")])
                if not src.is_symlink():  # of a link only its text is taken
                    yield src, self.check_read(src)
                if not copy:
                    yield src, self.check_write(src, link=True)
                yield dst, self.check_write(dst, link=True)

        return self._all(each())

    def _hides(self, src: Path, dst: Path) -> bool:
        a, b = self._view(src), self._view(dst)
        return a is not None and is_forbidden(a) and (b is None or not is_forbidden(b))

    def _all(self, each: Iterable[tuple[Path, Decision]]) -> Decision:
        """The worst of many, each named in its reason."""
        held = [(p, d) for p, d in each if not d.allowed]
        if not held:
            return Decision("allow", "inside the project", kind="write")
        named = [
            d
            if str(self._view(p) or p) in d.reason
            else replace(d, reason=f"{self._view(p) or p}: {d.reason}")
            for p, d in held
        ]
        top = worst(named, kind="write")
        first = next(d for d in named if d.verdict == top.verdict)
        if len(held) == 1:
            return first
        reasons = list(dict.fromkeys(d.reason for d in named if d.verdict == top.verdict))
        more = f"; and {len(reasons) - 3} more" if len(reasons) > 3 else ""
        return replace(top, reason="; ".join(reasons[:3]) + more)

    def check_web(self, host: str, *, free: str = "") -> Decision:
        """A request to ``host``. ``free``: why no rule is needed to allow it."""
        reason = f"no rule allows the host {host}"
        if any(host_matches(p, host) for p in self.ignored_web):
            reason += " (the project's own permissions file does not count: web.project_rules)"
        return self._decide(
            "web",
            lambda pat: host_matches(pat, host),
            builtin="allow" if free else "ask",
            reason=free or reason,
            shown=host,
            needs=(f"no web rule for {host}", f"web:{host}"),
        )

    # -- commands ----------------------------------------------------------------------
    def owners_line(self, command: str, cwd: Path | None = None) -> bool:
        """Is this, to the letter and in its folder, a command of the project's ``checks.yaml``?"""
        at = Path(os.path.realpath(cwd or self.root))
        if not self.own_lines or not self.inside(at):
            return False
        folder = at.relative_to(self.root).as_posix()
        return (command.strip(), "" if folder == "." else folder) in self.own_lines

    def check_bash(
        self, command: str, cwd: Path | None = None, *, approved: bool = False
    ) -> Decision:
        """``approved``: a person approved this very line. For it, and for a check of the
        project, the variables of _TOOL_VARS, _TOOL_FAMILIES and ``ask_assignments`` are the
        owner's own choice; all other rules hold."""
        self._owned = approved or self.owners_line(command, cwd)
        if not command.strip():
            return Decision("deny", "empty command", [], "bash", command)
        try:
            os.fsencode(command)
            if "\0" in command:
                raise ValueError("a null character")
            out = self._check_line(command, cwd, beside=False)
            if self._beside and (self._tree_moved or self._refs_moved):
                # What stands before it may run after it.
                out = self._check_line(command, cwd, beside=True)
        except ValueError as exc:
            why = f"the command cannot be read: {exc}"
            return Decision("deny", why, [], "bash", command, [(UNREADABLE, "")])
        return out

    def _check_line(self, command: str, cwd: Path | None, *, beside: bool) -> Decision:
        self._index_moved = self._files_moved = self._index_other = self._beside = False
        self._tree_moved = beside and self._tree_moved
        self._refs_moved = beside and self._refs_moved
        self._tree_unknown = beside and self._tree_unknown
        self._refs_unknown = beside and self._refs_unknown
        self._new_links = self._new_links if beside else set()
        self._ignores_moved = self._index_unknown = False
        self._made, self.inits = [], False
        start = cwd or self.root
        parts, extra = self._parts(command, start, depth=0, known={"PWD": [str(start)]})
        decisions = [
            self._decide(
                "bash",
                lambda pat, p=part: any(command_matches(pat, w) for w in (p.words, *p.spellings)),
                allows=lambda pat, p=part: any(
                    allow_matches(pat, w) for w in (p.words, *p.spellings)
                ),
                builtin="allow" if part.free else "ask",
                reason=part.free or part.why or "commands ask unless a rule allows them",
                builtin_deny=part.builtin_deny,
                hard=part.hard,
                base_allow_ok=not part.guarded,
                shown=part.shown,
                needs=(f"no allow rule for {part.words[0]}", _bash_rule(part.words)),
            )
            for part in parts
        ]
        out = worst([*decisions, *extra], kind="bash", target=command)
        return replace(out, commands=[p.words for p in parts])

    def _parts(
        self, line: str, cwd: Path, depth: int, known: dict[str, list[str]]
    ) -> tuple[list[_Part], list[Decision]]:
        """The normalised parts of ``line`` and the path decisions their
        arguments and redirections need. ``known``: the values its variables may
        have; those the line sets are added."""
        try:
            cmds = shellparse.parse(line)
        except shellparse.ParseError as exc:
            hard = Decision("ask", f"cannot read the command with confidence ({exc})")
            return [_Part(["<unparsed>"], line.strip(), hard)], []
        parts: list[_Part] = []
        extra: list[Decision] = []
        prev: list[str] = []
        # Where the rest of the line runs is certain only after a `cd` that comes
        # first, in this shell, and always runs.
        leads = not any(c.after == "&" or c.braced for c in cmds)
        # What runs in the background may do so before or after the rest.
        self._index_moved = self._index_moved or any(c.after == "&" for c in cmds)
        self._files_moved = self._files_moved or any(c.after == "&" for c in cmds)
        self._ignores_moved = self._ignores_moved or any(c.after == "&" for c in cmds)
        self._index_unknown = self._index_unknown or any(c.after == "&" for c in cmds)
        self._beside = self._beside or any(c.after == "&" for c in cmds)
        for n, c in enumerate(cmds):
            start = cwd
            # With the values put in, a command is only checked more: what is not
            # known before the shell runs stays so, and none of it is allowed for this.
            # It counts as a part of its own where it is held back for more than
            # having no allow rule.
            tried = _with_values(c, known)
            if tried is None:
                extra.append(self._unseen("its variables have too many values to look at each"))
            for one in tried or []:
                inner: list[_Part] = []
                part, _ = self._part(
                    one, start, depth, prev_words=prev, extra=extra, parts=inner, known=known
                )
                if part is not None:
                    inner.append(part)
                parts += [p for p in inner if self._held_back(p)]
            got, cwd = self._part(
                c, cwd, depth, prev_words=prev, extra=extra, parts=parts, known=known
            )
            _learn(c, known)
            if got is not None:
                if n == 0 and leads and self._plain_cd(c, start, cwd):
                    got.free = "a folder of the project"
                parts.append(got)
                prev = got.words
        return parts, extra

    def _held_back(self, p: _Part) -> bool:
        """Is there more against it than that no rule allows it?"""
        if p.hard is not None or p.guarded or p.builtin_deny:
            return True
        return any(
            command_matches(pat, w)
            for verdict in ("deny", "ask")
            for pats in self._layers(verdict, "bash").values()
            for pat in pats
            for w in (p.words, *p.spellings)
        )

    def _part(
        self,
        c: SimpleCommand,
        cwd: Path,
        depth: int,
        *,
        prev_words: list[str],
        extra: list[Decision],
        parts: list[_Part],
        known: dict[str, list[str]],
    ) -> tuple[_Part | None, Path]:
        hard: Decision | None = None

        def ask(why: str) -> None:
            nonlocal hard
            if hard is None:
                hard = Decision("ask", why)

        owned = self._owned
        more = frozenset[str]() if owned else self.ask_assignments

        def look_at_sets(texts: Iterable[str]) -> None:
            for a in texts:
                if why := sets_what_runs(a):
                    ask(why)
                m = _ASSIGNED.match(a) if more else None
                if m is not None and m[1] in more:
                    say = f"sets {m[1]}, which the rules ask about (ask_assignments)"
                    extra.append(self._unseen(say, rule=f"ask_assignments: {m[1]}"))

        if owned:
            look_at_sets(a for a in c.assigns if a.partition("=")[0] in DANGEROUS_VARS)
        else:
            look_at_sets(c.assigns)
            dynamic = (*c.assigns, *_dynamic(c))
            look_at_sets(f"{n}=" for a in dynamic for n in _SETS_IF_UNSET.findall(a))
        for r in c.redirects:
            t = r.target
            if r.op in (">&", "<&") and (t.value.isdigit() or t.value == "-"):
                continue
            if r.op == "<<<":
                continue
            if t.dynamic or t.glob:
                ask(f"redirection target {t.value!r} is not known before the shell runs")
                continue
            if t.value in DEVICES:
                continue
            if self._tree_moved:
                extra.append(self._unseen(f"{t.value!r} {_MAY_BE_LINK}", rule=_AFTER_MOVE))
            if by_proc(t.value, cwd):
                extra.append(self._unseen(f"{t.value} {_LEADS_BY_PROC}", rule=BY_PROC))
            if r.writes:
                self._files_moved = True
                to = self.resolve(t.value, cwd)
                self._ignores_moved = self._ignores_moved or to.name.casefold() == ".gitignore"
                self._made.append(to)
                extra.append(self.check_write(t.value, cwd, adds=_adds_plainly(c, r)))
            if r.reads:
                extra.append(self.check_read(t.value, cwd))
        words = list(c.words)
        if not words:
            if hard is not None:
                return _Part(["<redirect>"], c.text() or "<redirect>", hard), cwd
            return None, cwd
        words, why = _unwrap(words)
        before = c.words[: len(c.words) - len(words)]  # `env F=x sh -c …`
        sets = [*c.assigns, *(w.value for w in before)]
        look_at_sets(a for a in sets if not (owned and _changes_tools(a)))
        for a in sets:
            if a in _PROGRAM_VARS:  # `env -u MAKEFLAGS`
                ask(f"sets {a}, which changes what runs")
        if why:
            ask(why)
        if not words:
            return _Part(["<empty>"], c.text(), hard or Decision("ask", "nothing to run")), cwd
        given, unknown = ([], "") if owned else _set_by(words)
        look_at_sets(given)
        if unknown:
            ask(f"the variable that {unknown} sets is not known before the shell runs")
        name = words[0]
        if name.dynamic:
            ask(f"the program name {name.value!r} is not known before the shell runs")
        argv = [w.value for w in words]
        spellings = [list(argv)]
        folder, slash, base = argv[0].rpartition("/")
        if slash and (seen := self._view(self.resolve(folder or "/", cwd))) is not None:
            # `../x` from a folder of the project; never a bare name, which is another program
            spellings.append([f"{seen}/{base}" if seen.parts else f"./{base}", *argv[1:]])
        argv[0] = self._program(argv[0], cwd)
        prog = argv[0]
        # sh -c "…": the string is a command line of its own.
        if prog in SHELLS and len(argv) >= 3 and argv[1] == "-c" and not words[2].dynamic:
            if depth >= 3:
                ask("shell inside shell nested too deeply")
            else:
                inner = {k: list(v) for k, v in known.items()}
                _learn(SimpleCommand(assigns=sets), inner)
                given = [w.value for w in words[3:]]
                inner |= {str(i): [v] for i, v in enumerate(given)}
                inner |= {k: [" ".join(given[1:])] for k in "@*"}
                sub, sub_extra = self._parts(argv[2], cwd, depth + 1, inner)
                parts.extend(sub)
                extra.extend(sub_extra)
                if hard is not None:  # what is set or redirected holds for all of it
                    parts.append(_Part(argv, " ".join(_quote(a) for a in argv), hard))
                return None, cwd
        if prog in ("eval", "source", "."):
            ask(f"{prog} runs text as commands")
        if prog == "xargs":
            ask("xargs runs a command built from its input")
        named = _may_name_paths(argv) if self._tree_moved and prog != "git" else ""
        if named and (named := self._may_be_link(named, words, cwd)):
            extra.append(self._unseen(f"{named!r} {_MAY_BE_LINK}", rule=_AFTER_MOVE))
        at = cwd
        changes, diff_only = _Changes(), False
        if prog == "git":
            argv, why, at = _git_normalise(argv, words, self, cwd)
            if why:
                ask(why)
            # Set earlier in the line, it may be exported.
            for a in (*sets, *(f"{k}={v}" for k, vs in known.items() for v in vs)):
                var = a.partition("=")[0]
                if var in DANGEROUS_VARS | _PROGRAM_VARS or _GIT_ASSIGNS.fullmatch(a):
                    ask(f"sets {var}, which changes what git runs, reads or writes")
            diff_only = self.returns_diff and (
                gitwrites.moves_refs(argv)
                or (argv[1:2] == ["branch"] and _guarded(argv))
                or gitwrites.shares_refs(argv, lambda name: os.path.lexists(at / name))
            )
            if not why and len(argv) > 1 and self._other_repository(at, argv):
                extra.append(
                    self._unseen(
                        f"git would use another repository than the project had at the start "
                        f"(in {self._view(at) or at})",
                        rule=_OTHER_REPOSITORY,
                    )
                )
            named = _git_after_move(argv, words) if self._tree_moved else ""
            if named and (named := self._may_be_link(named, words, cwd, at)):
                extra.append(self._unseen(f"{named!r} {_MAY_BE_LINK}", rule=_AFTER_MOVE))
            if argv[1:2] == ["remote"] and argv[2:] and gitwrites.addresses_hold_secrets(at):
                say = "the address of a remote may hold a password or token"
                extra.append(self._unseen(say, rule=_GIT_PRINTS))
            if hard is not None and not owned and any(_changes_tools(a) for a in sets):
                # It may be one that asks by itself, too: a sandbox looks at that by this rule.
                hard = replace(hard, needs=[(UNREADABLE, ""), ("no allow rule for git", "")])
            if not why:
                changes = self._git_changes(argv, words, at, sets, known)
                extra.extend(changes.extra)
                diff_only = diff_only or (self.returns_diff and changes.refs)
                if self.own_history and (other := _other_history(argv, words, at, known)):
                    say = f"{other}: {OWN_HISTORY}"
                    extra.append(self._unseen(say, "deny", _OTHER_HISTORY))
        if re.fullmatch(r"python[0-9.]*", prog):
            argv[0] = prog = "python"
        builtin_deny = ""
        if prog in PRIVILEGE:
            builtin_deny = f"{prog} runs as another user"
        if c.piped and prog in INTERPRETERS and prev_words and prev_words[0] in DOWNLOADERS:
            builtin_deny = "a download piped into an interpreter"
        builtin_deny = builtin_deny or changes.deny
        if diff_only:
            rule = "git changes more than files in a run that returns a diff"
            hard = Decision("deny", RETURNS_DIFF, needs=[(rule, "")])
        # Arguments that are paths outside the project.
        writer = prog in WRITERS
        lines = prog == "sed" and _prints_lines(words)
        scripts = _sed_scripts(words) if prog == "sed" else frozenset[int]()
        may_write = not lines and (prog not in LINK_READERS or _guarded(argv))
        for n, w in enumerate(words[1:], 1):
            if n in scripts:
                continue  # `s/a/b/` is no path
            if prog in searches.GREPS and w.value.startswith(("--exclude=", "--exclude-dir=")):
                continue  # what is left out is not read
            if w.dynamic and self._reads_unknown(argv, w, known):
                say = f"{w.value!r} is not known before the shell runs, and {prog} may open it: write it out"
                extra.append(self._unseen(say, rule=UNKNOWN_PATH))
            if any(by_proc(v.value, cwd) for v in (w, *_path_candidates(w)) if not v.dynamic):
                extra.append(self._unseen(f"{w.value} {_LEADS_BY_PROC}", rule=BY_PROC))
            if w.glob and not w.dynamic and not writer and not w.value.startswith("-"):
                extra.extend(self._globbed(w.value, cwd, may_write))
                continue
            if not writer:
                extra.extend(self._glued(w, argv, cwd, may_write))
            for cand in _path_candidates(w):
                if cand.dynamic:
                    if writer or cand.value.startswith(
                        ("~", "$HOME", "${HOME}", "/proc/", "/dev/fd/")
                    ):
                        ask(f"path {cand.value!r} is not known before the shell runs")
                    continue
                if cand.value in DEVICES:
                    continue
                p = self.resolve(cand.value, cwd)
                linked = not self.inside(p) and self._view(p) is not None
                if (
                    not _looks_like_path(cand.value, writer)
                    and not (cand.value and os.path.lexists(cwd / cand.value))
                    and not linked
                ):
                    continue
                if writer:
                    self._made.append(p)
                    extra.append(self.check_write(cand.value, cwd))
                elif (
                    linked
                    or (rel := self._view(p)) is None
                    or is_forbidden(rel)
                    or self._read_denied(p)
                ):
                    extra.append(self.check_read(p, may_write=may_write))
        self._files_moved = self._files_moved or writer
        self._ignores_moved = self._ignores_moved or writer
        if not writer:
            extra.extend(self._unnamed(argv, words, cwd, piped=c.piped))
            if prog == "git":
                odd = any(_PATHSPECS.fullmatch(a) for a in (*c.assigns, *c.argv))
                own = "--bare" not in c.argv and not any(
                    re.match(r"GIT_\w+=", a)
                    for a in (*c.assigns, *c.argv, *(f"{k}=" for k in known))
                )
                extra.extend(self._git_prints(argv, words, at, odd=odd, own=own))
                kept = (
                    argv[1:2] == []
                    or argv[1] in _INDEX_KEPT
                    or argv[1:3] == ["stash", "list"]
                    or (changes.read is not None and changes.read.stays and not changes.why)
                )
                stays = kept or argv[1] in ("add", "commit")
                self._index_moved = self._index_moved or not kept
                self._files_moved = self._files_moved or not stays
                self._ignores_moved = self._ignores_moved or (not stays and changes.uncovers)
                self._note_moves(argv, changes, kept=kept, known=not why, piped=c.piped)
        if prog == "cd":
            target = words[1] if len(words) > 1 else None
            if target is None or target.dynamic or target.value == "-":
                ask("cd to a folder not known before the shell runs")
            else:
                new = self.resolve(target.value, cwd)
                if self._view(new) is None:
                    extra.append(self.check_read(new))
                cwd = new
        guarded = _guarded(argv) or _follows_links(argv) or bool(changes.why)
        shown = " ".join(_quote(a) for a in argv)
        free = "prints lines by number" if lines else ""
        why = changes.why
        if prog == "git" and not why and gitwrites.uses_network(argv):
            why = f"git {argv[1]} is about another machine"
        return _Part(argv, shown, hard, builtin_deny, guarded, spellings, free, why), cwd

    def _reads_unknown(self, argv: list[str], w: Word, known: Mapping[str, list[str]]) -> bool:
        """May this word make a reader open a file that nobody looked at? The values that the
        line itself gives to a variable are looked at (:func:`_with_values`)."""
        if not self.asks_unknown:
            return False
        if argv[0] == "git" and len(argv) > 1 and argv[1] in _GIT_OPENS:
            option = _GIT_OPENS[argv[1]]
            given = (a.partition("=")[0] for a in argv[2:])
            if option and not any(len(a) > 2 and option.startswith(a) for a in given):
                return False
        elif argv[0] not in _OPENS and not _quotes(argv):
            return False
        elif _PLAIN_VARIABLES.fullmatch(w.value) and w.value in searches.only_patterns(argv):
            return False  # it opens nothing, and the shell makes no path of it
        tried = _with_values(SimpleCommand([w]), known)
        return not tried or any(x.dynamic for one in tried for x in one.words)

    def _read_denied(self, p: Path) -> bool:
        """Does a rule forbid to read this file of the project?"""
        return any(self._layers("deny", "read").values()) and (self.check_read(p).verdict == "deny")

    def _other_repository(self, at: Path, argv: list[str]) -> bool:
        """Would git in ``at`` use another repository than the project's at the start?
        What only reads may use one of its submodules or worktrees that was there."""
        now = gitplaces.repository(at)
        if now is None or now == self._repository:
            return False
        reads = argv[1] in _READS_ELSEWHERE or argv[1:3] in (
            ["stash", "list"],
            ["worktree", "list"],
        )
        return not (reads and not _guarded(argv) and self._registered.get(now[0]) == now[1])

    def _may_be_link(self, named: str, words: list[Word], cwd: Path, at: Path | None = None) -> str:
        """The word that may lead through a link which git brought in earlier in the line;
        ``""`` = none does. ``named``: the word that counts where that is not known."""
        if self._tree_unknown:
            return named
        if not self._new_links:
            return ""
        search = searches.read_search([w.value for w in words]) if words else None
        if search is not None and search.follow:
            return named
        for w in words[1:]:
            if w.dynamic or w.glob:
                return w.value
            cands = [w.value, *(c.value for c in _path_candidates(w)), *_suffixes(w.value, "")]
            if any(self._through_new_link(v, p) for v in cands for p in {cwd, at or cwd}):
                return w.value
        return ""

    def _through_new_link(self, value: str, cwd: Path) -> bool:
        """Does the path go through one of the new links, or name a folder with one in it?"""
        here = Path("/") if value.startswith("/") else cwd
        for part in PurePath(os.path.expanduser(value)).parts:
            here = Path(os.path.normpath(here / part))
            if here in self._new_links or (here.is_symlink() and part != ".."):
                return True
        return any(here in p.parents for p in self._new_links)

    def _note_moves(
        self, argv: list[str], changes: _Changes, *, kept: bool, known: bool, piped: bool
    ) -> None:
        """What this git command leaves uncertain for the rest of the line."""
        sub = argv[1] if len(argv) > 1 else ""
        w = changes.read
        if w is not None and w.force:
            self._index_unknown = True
        if not kept and sub not in _INDEX_FOLLOWED:
            self._index_unknown = True
            # A tag may have the name of a branch, and a stash is another one now.
            self._refs_unknown = self._refs_unknown or w is None or not known or w.refs
        if kept or sub in _STAYS:
            if w is not None and w.stays and w.refs:  # `git switch -c NAME`
                self._refs_moved = True
            return
        if w is None or not known:  # not a command that gitwrites reads
            self._tree_moved = self._refs_moved = self._index_other = True
            self._tree_unknown = self._index_unknown = True
        else:
            self._tree_moved = self._tree_moved or changes.tree
            # A tag or a stash leaves HEAD and the branches where they are.
            self._refs_moved = self._refs_moved or (changes.refs and sub not in ("tag", "stash"))
            self._index_other = self._index_other or sub in ("reset", "restore", "stash")
            self._index_other = self._index_other or changes.tree
            if changes.tree and changes.links is None:
                self._tree_unknown = self._index_unknown = True
            elif changes.tree:
                self._new_links |= changes.links or set()
        self._beside = self._beside or piped

    def _git_changes(
        self,
        argv: list[str],
        words: list[Word],
        at: Path,
        sets: list[str],
        known: Mapping[str, list[str]],
    ) -> _Changes:
        """What holds back a git command that changes the repository, run in ``at``:
        its form, the files it touches, the secret-looking ones it would store."""
        out = _Changes()
        given = words[len(words) - len(argv) + 1 :]
        args = _git_words(given, at)
        w = gitwrites.read_write(
            ["git", *(args if args is not None else (x.value for x in given))],
            lambda name: os.path.lexists(at / name),
            lambda name: (at / name).is_dir(),
        )
        out.read = w
        if w is None:
            return out
        sub = argv[1]
        out.tree = w.tree or args is None
        out.refs = w.refs
        if w.either and not self.returns_diff:  # there a `--` is needed, whatever it is
            out.refs = gitwrites.is_commit(at, w.either)
            out.tree = out.tree or out.refs
        out.uncovers = sub not in ("switch", "checkout", "mv") or w.tree or bool(w.files)
        before = [x.value for x in words[1 : len(words) - len(given)]]
        own = [a.partition("=")[0] for a in sets if shellparse._is_assignment(a)]
        own = [n for n in own if not gitwrites.HARMLESS_VARS.match(n)]
        own += [n for n in known if gitwrites.IDENTITY_VARS.match(n)]
        top = next((p for p in (at, *at.parents) if os.path.lexists(p / ".git")), None)
        if args is None:
            out.why = f"git {sub} with words that are not known before the shell runs"
        elif own:
            out.why = (
                f"sets {own[0]} for git {sub}, which may change who commits or what is checked"
            )
        elif any(
            b.startswith("-") and b not in ("-C", "--no-pager", "-P", "--no-optional-locks")
            for b in before
        ):
            out.why = f"git {sub} with options before the command"
        elif top is not None and not self.inside(top):
            out.why = "the repository is larger than the project"
        elif sub == "init" and top is not None:
            out.why = "the project is a repository already"
        elif top is None and w.adds is not None:
            out.why = "there is no repository here yet: run git init on its own first"
        elif self.returns_diff and sub == "restore" and w.files and not w.marked:
            out.why = "in this run git restore needs a -- before the files: git restore -- FILE"
        elif sub in ("checkout", "restore") and w.files and any(x.glob for x in given):
            out.why = f"git {sub} with a pattern may throw away more than you know; name the files"
        else:
            out.why = w.asks
        if not out.why and w.rewrites and gitwrites.published(at, w.rewrites):
            out.why = f"git {sub} would rewrite commits that a remote has (or may have) already"
        if not out.why and w.rewrites and self._refs_moved:
            out.why = (
                f"git {sub} would rewrite commits of a branch that this line changes first; "
                "run it on its own"
            )
        self.inits = self.inits or (sub == "init" and not out.why)
        if out.tree and args is not None and top is not None and not out.why:
            came = None
            if not self._refs_unknown:
                came = gitwrites.brought(top, w, sub, moved=self._refs_moved)
            if came is not None:
                out.links = {top / n for n in came.links}
                out.uncovers = came.ignores
        if w.stash is not None and not out.why:
            self._stash_shown(w.stash, top, out)
        if w.target and not (":" not in w.target and gitwrites.is_commit(at, w.target)):
            why = f"{w.target} is no commit: with a tag of a file its content can be printed"
            out.extra.append(self._unseen(why, rule=_GIT_PRINTS))
        if w.shows:
            out.extra.append(self._unseen(w.shows, rule=_GIT_PRINTS))
        out.extra += [self.check_read(p, at) for p in w.reads]
        same: set[Path] = set()
        back = bool(w.files) and sub in ("checkout", "restore")
        if back and out.why and top is not None and not (self._ignores_moved or self._index_other):
            # It asks for more than those ignore files, and they stay as they are.
            same = {top / n for n in gitwrites.unchanged(at, w, ".gitignore")}
        for name in w.files:
            p = self.entry(name, at)
            if sub == "rm" and p in (top, self.root):
                out.why = out.why or "git rm of the whole repository"
            out.extra.append(
                self.check_change([p]) if sub == "init" else self._tree_change([(p, None)], same)
            )
        if w.files and sub in ("checkout", "restore") and args is not None and top is not None:
            self._git_writes(w, sub, at, top, out, same)
        if w.moves:
            to = self.entry(w.moves[1], at)
            pairs = [
                (p, to / p.name if to.is_dir() else to)
                for p in (self.entry(m, at) for m in w.moves[0])
            ]
            out.tree = out.tree or any(_holds_links(a) for a, _ in pairs)
            out.uncovers = out.tree or any(_holds_ignores(p) for pair in pairs for p in pair)
            if any(self._hides(a, b) for a, b in pairs):
                out.deny = "git mv would give a secret-looking file a plain name"
            out.extra.append(self._tree_change(pairs))
        if w.adds is not None and args is not None and top is not None:
            self._git_stores(w, sub, at, top, out)
        return out

    def _git_writes(
        self,
        w: gitwrites.GitWrite,
        sub: str,
        at: Path,
        top: Path,
        out: _Changes,
        same: Iterable[Path],
    ) -> None:
        """The word on every file that comes from a commit or the index, also where there
        is none now."""
        if any(_vague(f) for f in w.files):
            return  # it asks already, and what it did is looked at afterwards
        files = None if not w.source and self._index_other else gitwrites.written(at, w)
        if files is None:
            why = f"git does not say which files git {sub} would write"
            out.extra.append(self._unseen(why, rule=_MANY))
            out.tree = True
            return
        if any(PurePath(n).name.casefold() == ".gitignore" for _, n in files):
            out.uncovers = True
        if len(files) > _MAX_TREE:
            why = f"git {sub} would write more files than can be looked at each"
            out.extra.append(self._unseen(why, rule=_MANY))
        # A link or a submodule: what is named after it may be somewhere else.
        out.tree = out.tree or any(not mode.startswith("100") for mode, _ in files)
        out.extra.append(self.check_change((top / name for _, name in files[:_MAX_TREE]), same))

    def _stash_shown(self, name: str, top: Path | None, out: _Changes) -> None:
        """The word on the secret-looking files that ``git stash show`` may print."""
        if top is None:
            return
        found = None if self._refs_unknown else gitwrites.stash_secrets(top, name)
        if found == []:
            return
        what = ", ".join(found[:3]) if found else "files that are not known"
        why = f"git stash show may print {what} (secret-looking); use --stat instead of the patch"
        out.extra.append(self._unseen(why, rule=_GIT_PRINTS))

    def _tree_change(
        self, pairs: Sequence[tuple[Path, Path | None]], same: Iterable[Path] = ()
    ) -> Decision:
        """The word on files and folders that git moves, or removes (``None``). ``same``:
        ignore files that will be there again with the same content."""
        moves, gone = list[tuple[Path, Path]](), list[Path]()
        for src, dst in pairs:
            try:
                below = tree(src, _MAX_TREE) if self.inside(src) else []
            except (searches.TooMany, OSError):
                why = f"{src.name} holds more files than can be looked at each"
                return self._unseen(why, rule=_MANY)
            below = [p for p in below if ".git" not in p.relative_to(src).parts]  # never git's own
            if dst is None:
                gone += [src, *below]
            else:
                moves += [(p, dst / p.relative_to(src)) for p in (src, *below)]
        return worst([self.check_change(gone, same), self.check_move(moves)], kind="write")

    def _git_stores(
        self, w: gitwrites.GitWrite, sub: str, at: Path, top: Path, out: _Changes
    ) -> None:
        """The secret-looking files whose content would enter the repository. One that
        is named and new is refused; one that comes with others asks."""
        files = gitwrites.stored(at, top, w, moved=self._files_moved, uncovered=self._ignores_moved)
        if files is None:
            why = f"git does not say which files git {sub} would store"
            out.extra.append(self._unseen(why, rule=_GIT_STORES))
            return
        new, old = files
        named = {self.entry(s, at) for s in w.adds or []}
        plain = [n for n in new if top / n in named]
        # Not listed by git: not there yet, but named here or written by this line; or
        # ignored as it is now, and the line changes files first.
        for p in named:
            if top in p.parents and (
                not os.path.lexists(p) or (w.new and self._files_moved and p.is_file())
            ):
                name = p.relative_to(top).as_posix()
                if name in plain or not is_forbidden(PurePath(name)):
                    continue
                if not gitwrites.is_tracked(top, name):
                    plain.append(name)
        vague = not w.adds or any(_vague(s) for s in w.adds)
        for p in self._made if w.new else []:
            if top in p.parents and (vague or any(p == n or n in p.parents for n in named)):
                name = p.relative_to(top).as_posix()
                if is_forbidden(PurePath(name)) and name not in plain:
                    new.append(name)
        if plain:
            out.deny = (
                f"git {sub} would put {', '.join(plain[:3])} (secret-looking) into the history"
            )
        held = [n for n in dict.fromkeys((*new, *old)) if n not in plain]
        if held:
            more = f" and {len(held) - 3} more" if len(held) > 3 else ""
            why = (
                f"git {sub} would store {', '.join(held[:3])}{more} (secret-looking) in the "
                "repository; name the other files one by one, or have .gitignore leave it out"
            )
            out.extra.append(self._unseen(why, rule=_GIT_STORES))

    def _globbed(self, pattern: str, cwd: Path, may_write: bool) -> list[Decision]:
        """The secret-looking files, and those outside, that a glob brings in."""
        out: list[Decision] = []
        for one in (pattern, *_braces(pattern)):
            whole = self.resolve(one, cwd)
            if _looks_like_path(one, False) and self._view(whole) is None:
                out.append(self.check_read(whole))
                continue
            found = glob.iglob(os.path.join(glob.escape(str(cwd)), one))
            names = list(itertools.islice(found, _MAX_GLOB + 1))
            if len(names) > _MAX_GLOB:
                return [*out, self._unseen(f"{one} matches too many files to look at each")]
            out += [
                self.check_read(p, may_write=may_write)
                for p in dict.fromkeys(self.resolve(n) for n in names)
                if not self.inside(p) or is_forbidden(p.relative_to(self.root))
            ]
        return out

    @staticmethod
    def _unseen(why: str, verdict: Verdict = "ask", rule: str = _SEARCH_PRINTS) -> Decision:
        return Decision(verdict, why, needs=[(rule, "")])

    def _unnamed(
        self, argv: list[str], words: list[Word], cwd: Path, *, piped: bool
    ) -> list[Decision]:
        """The secret-looking files a command prints without a word that is one's
        path now: in an older state of git, or below a folder it searches."""
        out = [self.check_read(self.root / p.lstrip("/")) for p in searches.git_files(argv)]
        search = searches.read_search(argv, piped=piped)
        if search is None:
            return out
        globs = {w.value for w in words if w.glob and not w.dynamic}
        folders: list[Path] = []
        for name in search.paths:
            names = (
                itertools.islice(glob.iglob(os.path.join(glob.escape(str(cwd)), name)), _MAX_GLOB)
                if name in globs
                else [name]
            )
            folders += [p for n in names if (p := self.resolve(n, cwd)).exists()]
        if search.only_folders and not any(f.is_dir() for f in folders):
            return out
        if not folders:  # none named, or none understood
            folders = [cwd]
        try:
            hits = searches.files_searched(search, [f for f in folders if f.is_dir()], self._view)
        except searches.TooMany:
            why = "there are too many files to look for secret ones: search a smaller folder"
            return [*out, self._unseen(why)]
        held = [(p, d) for p in hits if not (d := self.check_read(p)).allowed]
        if not held:
            return out
        seen = [self._view(p) or p for p, _ in held]
        options = dict.fromkeys(
            search.without(rel, is_dir=p.is_dir()) for rel, (p, _) in zip(seen, held, strict=True)
        )
        more = f" and {len(seen) - 3} more" if len(seen) > 3 else ""
        why = (
            f"the search would read {', '.join(str(p) for p in seen[:3])}{more} (secret-looking, "
            f"or outside the project); {'' if search.only_folders else f'{GREP_TOOL}, or '}"
            f"leave them out with {' '.join(options)}"
        )
        denied = any(d.verdict == "deny" for _, d in held)
        return [*out, self._unseen(why, "deny" if denied else "ask")]

    def _git_prints(
        self, argv: list[str], words: list[Word], at: Path, *, odd: bool, own: bool
    ) -> list[Decision]:
        """The secret-looking files in a patch or a ``git grep``, run in ``at``.
        ``odd``: its paths are not read in the usual way. ``own``: it uses the
        index of the repository that ``at`` is in."""
        g = searches.read_git(
            argv,
            lambda name: os.path.lexists(at / name),
            frozenset(w.value for w in words if w.dynamic),
        )
        if g is None:
            return []
        if odd:
            g.whole = True
        rule = _SEARCH_PRINTS if g.search else _GIT_PRINTS
        named = [p for p, _, _ in g.paths if g.search and set(p) & set("*?[")]
        out = [self.check_read(at / p) for p in named if is_forbidden(PurePath(p))]
        top = next((p for p in (at, *at.parents) if os.path.lexists(p / ".git")), self.root)
        limit = "name the files or folders to look at after `--`"
        if argv[1] == "status":
            limit = "leave out -v"
        elif argv[1] in ("stash", "reflog"):
            limit = "use --stat instead of the patch"
        elif not g.search and argv[1] != "format-patch":
            limit += ", or use --stat instead of the patch"
        if (
            (self._index_moved and (self._index_unknown or self._ignores_moved))
            or ".git" in at.relative_to(top if top in at.parents else at).parts
            or any(v in os.environ for v in _GIT_PLACES)
        ):
            own = False
        try:
            hits = searches.files_printed(g, at, top, lambda: self._tracked(top) if own else None)
        except searches.TooMany:
            why = f"there are too many files to look for secret ones: {limit}"
            return [*out, self._unseen(why, rule=rule)]
        held = [(p, d) for p in hits if not (d := self.check_read(p)).allowed]
        if not held:
            return out
        seen = [self._view(p) or p for p, _ in held]
        more = f" and {len(seen) - 3} more" if len(seen) > 3 else ""
        if g.search:
            here = at.relative_to(top)
            without = (searches.git_without(p.relative_to(top), here) for p, _ in held)
            limit = "leave them out with " + " ".join(dict.fromkeys(without))
        why = (
            f"git {argv[1]} would print {', '.join(str(p) for p in seen[:3])}{more} "
            f"(secret-looking); {limit}"
        )
        denied = any(d.verdict == "deny" for _, d in held)
        return [*out, self._unseen(why, "deny" if denied else "ask", rule)]

    def _tracked(self, top: Path) -> Iterable[str] | None:
        """The files that git tracks when the command runs; of those that an earlier part
        of the line adds, the secret-looking ones. ``None`` = not known."""
        now = gitindex.tracked(top)
        if now is None or not self._index_moved:
            return now
        more = gitwrites.untracked_secrets(top)
        return None if more is None else {*now, *more}

    def _glued(self, w: Word, argv: list[str], cwd: Path, may_write: bool) -> list[Decision]:
        """The word on files that hang on a short option (``-f/etc/x``, ``-bf.env``). What
        follows any letter may be one; it counts when it is a file outside the project
        that exists, or one inside that looks secret or that a rule names."""
        prog = argv[0]
        key = " ".join(argv[:2]) if prog == "git" else prog
        if prog in _NO_PATHS:
            return []
        out: list[Decision] = []
        for v in (w.value, *_braces(w.value)):
            for end in _suffixes(v, _TEXT_LETTERS.get(key, "")):
                if w.dynamic and "$" in end:
                    if end.startswith(("$HOME", "${HOME}")):
                        why = f"path {end!r} is not known before the shell runs"
                        out.append(self._unseen(why, rule=UNREADABLE))
                    continue
                p = self.resolve(end, cwd)
                if self._view(p) is None and (not end.strip("/") or not os.path.lexists(p)):
                    continue
                d = self.check_read(p, may_write=may_write)
                out += [] if d.allowed else [d]
        return out

    def _plain_cd(self, c: SimpleCommand, cwd: Path, new: Path) -> bool:
        """``cd FOLDER`` with a folder of the project that is there (else the shell
        stays where it is, and the paths after it mean something else)."""
        if len(c.words) != 2 or c.nested or c.piped or c.redirects or c.assigns:
            return False
        to = c.words[1]
        if to.dynamic or to.glob or not to.value or to.value.startswith("-"):
            return False
        # The shell takes `link/..` for the link's own folder, resolve() does not.
        lexical = self.resolve(os.path.normpath(cwd / to.value))
        return (
            c.words[0].value == "cd"
            and c.after in ("", "&&", ";", "\n")
            and self.inside(new)
            and lexical == new
            and new.is_dir()
            and os.access(new, os.X_OK)
        )

    def _program(self, name: str, cwd: Path) -> str:
        """A program given by path is matched by its bare name when it lives in
        a system bin folder or the project's virtualenv / node bin folder."""
        if "/" not in name:
            return name
        if name.startswith(SYSTEM_BIN):
            return os.path.basename(name)
        folder, _, base = name.rpartition("/")
        # Not the program's own link: a virtualenv's python is one to the system's.
        rel = self._view(self.resolve(folder or "/", cwd))
        if rel is not None and f"{rel}/" in PROJECT_BIN and base not in ("", ".", ".."):
            return base
        return name

    def place(self, name: str, cwd: Path) -> str:
        """Where ``name`` leads, seen from the root as :meth:`_view` does; ``""`` = outside."""
        rel = self._view(self.resolve(name, cwd))
        return "" if rel is None else rel.as_posix()

    def describe(self) -> dict[str, Any]:
        return {
            "root": str(self.root),
            "base": self.base.as_dict(),
            "user": {"file": self.user.source, **self.user.as_dict()},
            "project": {"file": self.project.source, **self.project.as_dict()},
            "session": self.session.as_dict(),
        }


@dataclass
class _Changes:
    """What :meth:`Policy._git_changes` found."""

    why: str = ""  # why no shipped rule may allow it
    deny: str = ""
    refs: bool = False
    tree: bool = False  # it may bring in files that nobody looked at, links among them
    links: set[Path] | None = None  # the links among those, ``None`` = not known
    uncovers: bool = True  # may an ignore file leave out less than before?
    read: gitwrites.GitWrite | None = None
    extra: list[Decision] = field(default_factory=list)


_LEADS_BY_PROC = "leads through /proc, where it is another place for the command"
_WILD_PART = re.compile(r"[*?\[]|[^/]*[*?\[]")
_MAY_BE_LINK = (
    "comes after git changed the files, so it may be a link to another place by then; "
    "run it as a command of its own"
)
# git commands after which the files, and HEAD, are what they were.
_STAYS = frozenset(
    ["", "add", "config", "fetch", "push", "init", "rm", "gc", "notes", "tag", "version", "help"]
    + ["for-each-ref", "show-ref", "check-ignore", "check-attr", "name-rev", "cherry", "ls-remote"]
)
# git commands whose plain words are branches and commits, not files.
_NAMES_REVS = frozenset(
    ["switch", "merge", "rebase", "cherry-pick", "revert", "stash", "tag", "branch"]
    + ["log", "show", "diff", "reset", "rev-parse", "describe", "merge-base", "status"]
)
# Their words are no files.
_NO_PATHS = frozenset(
    ["echo", "printf", "true", "false", ":", "pwd", "date", "sleep", "exit", "wait"]
)
_GOALS = frozenset({"npm", "pnpm", "yarn", "cargo", "go"})


def _may_name_paths(argv: list[str]) -> str:
    """The first word of a command that may be a file's or folder's; ``""`` = none is."""
    prog, args = argv[0], argv[1:]
    if prog in _NO_PATHS or (prog == "make" and all(re.fullmatch(r"[\w-]+", a) for a in args)):
        return ""  # (an option of make may name a file)
    if prog == "uv" and args[:1] == ["run"] and len(args) > 1:
        return _may_name_paths(args[1:])
    if prog == "python" and args[:1] == ["-m"]:
        args = args[2:]
    elif prog in _GOALS and args and "/" not in args[0]:
        args = args[2:] if args[0] == "run" and prog != "go" else args[1:]
    for a in args:
        if a.startswith("--") and "=" in a:
            value = a.partition("=")[2]
            if value and not value.isdigit():
                return a
        elif a not in DEVICES and ("/" in a if a.startswith("-") else a and not a.isdigit()):
            return a  # a name, or -f/x
    return ""


def _git_after_move(argv: list[str], words: list[Word]) -> str:
    """The word by which a git command may read or change something through a link that an
    earlier part of the line brought in; git follows none in the files it tracks."""
    given = [w.value for w in words[1 : len(words) - len(argv) + 1]]
    if "-C" in given:
        return "-C"
    if len(argv) < 2:
        return ""
    sub, args = argv[1], argv[2:]
    for a in args:
        if a.startswith(("--no-in", "--file", "--contents", "--pathspec-f")) or (
            a.startswith("-F") or (a == "--" and sub not in ("add", "commit"))
        ):
            return a
    if sub in _NAMES_REVS or sub in ("add", "commit"):
        return ""
    return next((a for a in args if not a.startswith("-")), "")


def _adds_plainly(c: SimpleCommand, r: shellparse.Redirect) -> bool:
    """``echo '*.log' >> .gitignore``: known words, none that takes a rule back."""
    return (
        r.op == ">>"
        and bool(c.words)
        and c.words[0].value in ("echo", "printf")
        and not any(w.dynamic or w.glob or "!" in w.value or "\\" in w.value for w in c.words)
    )


def _vague(spec: str) -> bool:
    return not spec or spec.startswith(":") or bool(set(spec) & set("*?[\\"))


def _holds_links(p: Path) -> bool:
    if p.is_symlink():
        return True
    try:
        return any(q.is_symlink() for q in tree(p, _MAX_TREE))
    except (searches.TooMany, OSError):
        return True


def _holds_ignores(p: Path) -> bool:
    if p.name.casefold() == ".gitignore":
        return True
    try:
        return any(q.name.casefold() == ".gitignore" for q in tree(p, _MAX_TREE))
    except (searches.TooMany, OSError):
        return True


def _below(folder: Path) -> list[Path]:
    """All in a folder, or the file itself; what cannot be read is left out."""
    if not folder.is_dir() or folder.is_symlink():
        return [folder] if os.path.lexists(folder) else []
    out: list[Path] = []
    for here, folders, names in os.walk(folder):
        out += [Path(here) / n for n in (*folders, *names)]
    return out


#: Nothing but variables by name: their values are the person's, or known from the line.
_PLAIN_VARIABLES = re.compile(r"(?:\$[A-Za-z_]\w*|\$\{[A-Za-z_]\w*\})+")


def _content_mark(p: Path) -> str:
    """What tells whether a file or link changed; ``""`` = there is none."""
    try:
        if p.is_symlink():
            return f"link {os.readlink(p)}"
        if p.is_file():
            with p.open("rb") as f:
                return hashlib.file_digest(f, "sha256").hexdigest()
        return "folder" if p.name == ".llm-gate" and p.is_dir() else ""
    except OSError as exc:
        return f"unreadable: {exc.errno}"


# Installed or built, and never a secret of the owner's.
_INSTALLED = frozenset({"node_modules", "site-packages", ".venv", "venv", "__pycache__", ".tox"})


def _secrets_among(at: Path, names: Iterable[str]) -> list[str]:
    """The secret-looking files among ignored ones, ``name/`` being a whole folder."""
    out: list[str] = []
    for name in names:
        rel = PurePath(name)
        if _INSTALLED & {*rel.parts}:
            continue
        if not name.endswith("/"):
            out += [name] if is_forbidden(rel) else []
            continue
        try:
            files = tree(at / name, _MAX_TREE)
        except (searches.TooMany, OSError):
            out.append(name)
            continue
        out += [
            q.relative_to(at).as_posix()
            for q in files
            if is_forbidden(q.relative_to(at)) and not q.is_dir()
        ]
    return out


def tree(folder: Path, limit: int) -> list[Path]:
    """All entries below ``folder``, links as themselves; :class:`searches.TooMany`
    above ``limit``. ``[]`` for a file or a link."""
    out: list[Path] = []
    todo = [folder] if folder.is_dir() and not folder.is_symlink() else []
    while todo:
        here = todo.pop()
        for e in os.scandir(here):
            out.append(here / e.name)
            if len(out) > limit:
                raise searches.TooMany
            if e.is_dir(follow_symlinks=False):
                todo.append(here / e.name)
    return sorted(out)


def by_proc(value: str, cwd: Path) -> bool:
    """Does the path lead through ``/proc``, by itself or by a link on the way? There
    ``self`` is the program that reads it, so ``/proc/self/root`` and ``/proc/self/cwd`` are
    other places for the command than for who looks at its words."""
    if value in DEVICES:
        return False
    text = os.path.expanduser(value)
    start = text if text.startswith("/") else f"{cwd}/{text}"
    if start.startswith(("/proc/", "/dev/fd/")):
        return True
    try:
        if os.path.realpath(start) == os.path.normpath(start):
            return False
    except (OSError, ValueError):
        return False
    todo, here = [*reversed(start.split("/"))], "/"
    for _ in range(4096):
        if not todo:
            break
        part = todo.pop()
        if part in ("", "."):
            continue
        here = os.path.dirname(here) if part == ".." else os.path.join(here, part)
        if here == "/proc":
            return True
        if part != ".." and os.path.islink(here):
            to = os.readlink(here)
            todo += reversed(to.split("/"))
            here = "/" if to.startswith("/") else os.path.dirname(here)
    return False


def _git_words(words: list[Word], at: Path) -> list[str] | None:
    """The words of a git command as the shell gives them to it; ``None`` = not known,
    or one may turn out to be an option."""
    out: list[str] = []
    for w in words:
        if w.dynamic:
            return None
        more = _braces(w.value)
        if any(v.startswith("-") for v in more) or (w.value[:1] == "-" and w.glob):
            return None
        for v in more or [w.value]:
            found: list[str] = []
            if w.glob:
                found = list(itertools.islice(glob.iglob(v, root_dir=at), _MAX_GLOB + 1))
                if len(found) > _MAX_GLOB or any(f.startswith("-") for f in found):
                    return None
            out += sorted(found) or [v]
    return out


def _quote(s: str) -> str:
    return s if s and re.fullmatch(r"[\w@%+=:,./*?\[\]{}^~-]+", s) else shlex.quote(s)


_SED_LINES = re.compile(r"\s*(\d+|\$)(\s*,\s*(\d+|\$))?\s*p\s*")


def _prints_lines(words: list[Word]) -> bool:
    """``sed -n 'A,Bp' FILE…`` with line numbers (or ``$``) only. Other scripts can
    write files and run commands, and so can options, which a glob may bring in."""
    if len(words) < 3 or words[1].value != "-n" or any(w.dynamic or w.glob for w in words):
        return False
    script, files = words[2].value, words[3:]
    return all(_SED_LINES.fullmatch(s) for s in script.split(";")) and not any(
        w.value.startswith("-") for w in files
    )


# A command of a sed script that touches no file but the one it edits, and runs nothing:
# so not e, r, R, w, W, nor these as a flag of s.
_SED_PLAIN = re.compile(r"[dDpPgGhHnNxz=]|[qQ]\s*\d*|[aic](?![^\n]*\\\n)[^\n]*")
_SED_ADDRESS = re.compile(
    r"(?:\d+(?:~\d+)?|\$|/(?:[^/\\\n]|\\.)+/[IM]*)"
    r"(?:\s*,\s*(?:[+~]?\d+|\$|/(?:[^/\\\n]|\\.)+/[IM]*))?\s*!?"
)


def _sed_harmless(script: str) -> bool:
    """Is it a script of such commands only? In doubt no. A ``[`` is always a doubt: seds
    differ in whether a ``/`` between brackets ends the pattern."""
    if "[" in script:
        return False
    i, some = 0, False
    while True:
        i += len(script[i:]) - len(script[i:].lstrip(" \t\n;{}"))
        if i >= len(script):
            return some
        if m := _SED_ADDRESS.match(script, i):
            i = m.end()
            i += len(script[i:]) - len(script[i:].lstrip(" \t{"))
        if script[i : i + 1] in ("s", "y"):
            d = re.escape(script[i + 1 : i + 2])
            if not d or d in ("\\\\", "\\\n") or d.isalnum() or d.isspace():
                return False
            part = rf"(?:(?!{d})[^\\]|\\.)*"
            m = re.compile(rf"[sy]{d}{part}{d}{part}{d}[gpiIM\d]*", re.DOTALL).match(script, i)
        else:
            m = _SED_PLAIN.match(script, i)
        if m is None:
            return False
        i, some = m.end(), True
        if script[i:].lstrip(" \t")[:1] not in ("", ";", "}", "\n"):
            return False


def _sed_scripts(words: list[Word]) -> frozenset[int]:
    """Which words of a sed command are its script, and no path: the first plain one, or
    what follows each ``-e``. None when an option is not known here, or for a script that
    may read or write files or run a command: those are looked at like any word."""
    found: list[int] = []
    named, odd, first, i = False, False, 0, 1
    while i < len(words):
        a = words[i].value
        if a == "--":
            first = first or (i + 1 if i + 1 < len(words) else 0)
            break
        if a in ("--expression", "--file"):
            named, i = True, i + 1
            found += [i] if a == "--expression" else []
            odd = odd or a == "--file"
        elif a.startswith("--"):
            name = a.partition("=")[0]
            if name == "--expression":
                named, odd = True, odd or not _sed_harmless(a.partition("=")[2])
            elif name not in ("--quiet", "--silent", "--regexp-extended", "--in-place"):
                return frozenset()
        elif a.startswith("-") and a != "-":
            m = re.fullmatch(r"-([nrEszu]*)(?:(i.*)|([ef])(.*))?", a, re.DOTALL)
            if m is None:
                return frozenset()
            if m[3]:
                named = True
                odd = odd or m[3] == "f" or (m[4] != "" and not _sed_harmless(m[4]))
                if not m[4]:
                    i += 1
                    found += [i] if m[3] == "e" else []
            elif m[2] == "i" and i + 2 < len(words) and words[i + 1].value == "":
                # BSD's `-i ''`. For GNU the '' is the script and the next word a file,
                # so that must not look like a path.
                i += 1
                if words[i + 1].value.startswith(("/", "~", ".")):
                    return frozenset()
        elif not first:
            first = i
        i += 1
    if not named and first:
        found = [first]
    # Several scripts are one to sed, so one that is not plain leaves none.
    given = [words[n] for n in found if n < len(words)]
    plain = all(not w.dynamic and not w.glob and _sed_harmless(w.value) for w in given)
    return frozenset(found) if plain and not odd else frozenset()


def _other_history(
    argv: list[str], words: list[Word], at: Path, known: Mapping[str, list[str]]
) -> str:
    """What a worker may not see in this git command; ``""`` = nothing."""
    unknown, spread = set[str](), ""
    for n, w in enumerate(words[len(words) - len(argv) + 1 :]):
        if w.value == "--":
            break
        # The shell makes several words of it, none of which is looked at.
        braces = w.brace and re.search(r"\{[^{}]*(?:,|\.\.)", w.value)
        if braces or (w.glob and n):
            spread = spread or w.value
        # The values of the line's own variables are looked at by themselves.
        if w.dynamic and re.search(r"[$`]", _VARIABLE.sub(partial(_known_out, known), w.value)):
            unknown.add(w.value)
    if spread and argv[1] not in gitwrites.NO_HISTORY:
        return f"{spread} (write the names out, and files after --)"
    return gitwrites.other_history(at, argv, unknown)


def _known_out(known: Mapping[str, list[str]], m: re.Match[str]) -> str:
    return "" if (m[1] or m[2]) in known else m[0]


def _unwrap(words: list[Word]) -> tuple[list[Word], str]:
    """Strip wrappers that run the rest (``time``, ``env X=1``, ``nice -n 5``,
    ``timeout 10``…). Returns the rest and a reason to ask, if any."""
    wrapped, why = False, ""
    for _ in range(8):
        if not words:
            return words, why
        head = words[0].value
        if wrapped and head.startswith("-"):  # `env -- git push` is one, too
            words, why = words[1:], f"the option {head} of a command that runs another one"
            continue
        wrapped = True
        if head in WRAPPERS:
            words = words[1:]
            if head == "command" and words and words[0].value in ("-v", "-V"):
                return [Word("command"), *words], why
            continue
        if head == "env":
            i = 1
            while i < len(words):
                v = words[i].value
                if v in ("-i", "--ignore-environment", "-"):
                    why = f"env {v} takes away variables that keep git to this repository"
                    i += 1
                elif v in ("-0", "--null"):
                    i += 1
                elif v in ("-u", "--unset", "-C", "--chdir", "-S", "--split-string"):
                    if v in ("-C", "--chdir", "-S", "--split-string"):
                        return words, f"env {v} changes what runs"
                    if i + 1 < len(words) and words[i + 1].value.startswith("GIT_"):
                        why = f"env {v} {words[i + 1].value} changes what git does"
                    i += 2
                elif shellparse._is_assignment(v):
                    if v.partition("=")[0] in DANGEROUS_VARS:
                        return words, f"sets {v.partition('=')[0]}, which changes what runs"
                    i += 1
                else:
                    break
            words = words[i:]
            if not words:
                return [Word("env")], why
            continue
        if head == "nice":
            i = 1
            if i < len(words) and words[i].value == "-n":
                i += 2
            elif i < len(words) and re.fullmatch(r"-n?-?\d+", words[i].value):
                i += 1
            words = words[i:]
            continue
        if head in ("timeout", "stdbuf"):
            i = 1
            while i < len(words) and words[i].value.startswith("-"):
                i += 1 if "=" in words[i].value or head == "stdbuf" else 2
            if head == "timeout":
                i += 1  # the duration
            words = words[i:]
            continue
        return words, why
    return words, "too many wrappers"


def lines_of_checks(root: Path, folder: str = "") -> frozenset[tuple[str, str]]:
    """The commands of ``checks.yaml`` in ``root``, or in a ``folder`` of it, each with the
    folder that it runs in."""
    from llm_gate.agent.checks import CHECKS_FILE, ChecksError, discover  # it imports this one

    try:
        checks, source = discover(root, folder)
    except ChecksError:  # who runs the checks says so
        return frozenset()
    if source != CHECKS_FILE:
        return frozenset()
    places = (PurePath(folder, c.cwd).as_posix() for c in checks)
    return frozenset(
        (c.command, "" if at == "." else at) for c, at in zip(checks, places, strict=True)
    )


def _unknown_keys(root: Path, policy: Policy) -> list[str]:
    from llm_gate.agent.checks import unknown_keys  # it imports this one

    files = ((PROJECT_RULES_FILE, policy.project), (policy.user.source, policy.user))
    out = [unknown_key(f, k, _RULE_KEYS) for f, layer in files for k in layer.unknown]
    return [*unknown_keys(root), *out]


def _changes_tools(a: str) -> bool:
    m = _ASSIGNED.match(a)
    return m is not None and (m[1] in _TOOL_VARS or bool(_TOOL_FAMILIES.fullmatch(m[1])))


def sets_what_runs(a: str, *, owned: bool = False) -> str:
    """Why a command asks that ``a`` stands before, or that sets it: ``NAME=value`` for one of
    the variables that change what a command runs. ``""`` = it is none.
    ``owned``: in a line of the owner's, where those of the tools are none."""
    m = _ASSIGNED.match(a)
    if m is None:
        return ""
    name = m[1]
    if name.startswith("GIT_") and name not in DANGEROUS_VARS | _PROGRAM_VARS:
        if _GIT_ASSIGNS.fullmatch(f"{name}={a[m.end() :]}"):
            return f"sets {name}, which changes what git runs, reads or writes"
        return ""
    if name in DANGEROUS_VARS | _PROGRAM_VARS or (not owned and _changes_tools(a)):
        return f"sets {name}, which changes what runs"
    return ""


def _dynamic(c: SimpleCommand) -> list[str]:
    return [w.value for w in (*c.words, *(r.target for r in c.redirects)) if w.dynamic]


def _set_by(words: list[Word]) -> tuple[list[str], str]:
    """The assignments that a command makes itself, as ``NAME=…``: those of ``export`` and its
    like, ``read`` and ``printf -v``, and those that `_unwrap` left in front (``time X=1 make``).
    And the program, when the name of a variable that it sets is not known."""
    out: list[str] = []
    for w in words:
        if not _ASSIGNED.match(w.value) and not (w.brace and "=" in w.value):
            break
        out += [w.value, *_braces(w.value)]
    prog, rest = words[0].value, words[1:]
    names: list[Word] = []
    if prog in _SETS_VARS:
        for w in rest:
            out += [w.value, *_braces(w.value)]
        names = [w for w in rest if not _ASSIGNED.match(w.value)]
    elif prog == "read":
        names = rest
    elif prog == "printf" and rest and rest[0].value.startswith("-v"):
        first = rest[0]
        glued = Word(first.value[2:], first.dynamic)
        names = [glued] if glued.value else rest[1:2]
    if prog not in _SETS_VARS:  # there a name alone sets nothing
        out += [f"{w.value}=" for w in names]
    return out, prog if any(w.dynamic for w in names) else ""


def _value_of(values: Mapping[str, str], m: re.Match[str]) -> str:
    return values.get(m[1] or m[2], m[0])


def _with_values(c: SimpleCommand, known: Mapping[str, list[str]]) -> list[SimpleCommand] | None:
    """``c`` with the known values in place of its variables, once for each choice
    of them; ``[]`` = it uses none, ``None`` = there are too many. A value with
    spaces is one word (``"$F"``) or several (``$F``): both are given."""

    def names(value: str) -> list[str]:
        found = (m[1] or m[2] for m in _VARIABLE.finditer(value))
        return [n for n in found if n in known]

    used = dict.fromkeys(n for w in c.words if w.dynamic for n in names(w.value))
    if not used:
        return []
    if math.prod(len(known[n]) for n in used) > _MAX_VALUES or any(
        len(v) > _MAX_VALUE for n in used for v in known[n]
    ):
        return None
    out = []
    for choice in itertools.product(*(known[n] for n in used)):
        values = dict(zip(used, choice, strict=True))
        whole, split = list[Word](), list[Word]()
        for w in c.words:
            if not w.dynamic or not names(w.value):
                whole.append(w)
                split.append(w)
                continue
            text = _VARIABLE.sub(partial(_value_of, values), w.value)
            open_ = any(x in text for x in ("$", "`", "<(", ">(")) or w.value.startswith("~")
            glob_ = w.glob or any(x in text for x in "*?[")
            whole.append(Word(text, open_, glob_, w.brace))
            split += [Word(t, open_, glob_, w.brace) for t in text.split()]
        for words in (whole, split) if split != whole else (whole,):
            out.append(SimpleCommand(words, piped=c.piped, nested=c.nested, after=c.after))
    return out


def _learn(c: SimpleCommand, known: dict[str, list[str]]) -> None:
    """Adds the variables that ``c`` sets for what follows it. All values a line
    gives to one are kept: which of them holds may depend on how a command ends."""
    sets = list(c.assigns) if not c.words else []
    if c.words and c.words[0].value in _SETS_VARS:
        sets = [w.value for w in c.words[1:]]
    for a in sets:
        if not shellparse._is_assignment(a):
            continue
        name, _, value = a.partition("=")
        # The value may use variables itself.
        one = _with_values(SimpleCommand([Word(value, dynamic=True)]), known)
        values = [w.words[0].value for w in one if w.words] if one else [value]
        if one is None:  # nor are there fewer when it is used
            values = ["x" * (_MAX_VALUE + 1)]
        had = known.setdefault(name, [])
        had += [v for v in dict.fromkeys(values) if v not in had]


def _git_normalise(
    argv: list[str], words: list[Word], policy: Policy, cwd: Path
) -> tuple[list[str], str, Path]:
    """``git -C dir --no-pager log`` → ``git log`` (and the folder it runs in);
    unsafe globals ask."""
    out = ["git"]
    at = cwd
    i = 1
    while i < len(argv):
        a = argv[i]
        if a in _GIT_FLAGS:
            i += 1
            continue
        if a == "-C":
            if i + 1 >= len(argv) or words[i + 1].dynamic:
                return argv, "git -C with an unknown folder", cwd
            at = policy.resolve(argv[i + 1], at)  # each one starts from the last
            if not policy.inside(policy.resolve(argv[i + 1], cwd)) or not policy.inside(at):
                return argv, f"git -C {argv[i + 1]} is outside the project", cwd
            i += 2
            continue
        if a.startswith(_GIT_UNSAFE) or a.startswith("--"):
            if a.startswith(_GIT_UNSAFE):
                return argv, f"git {a} can change what git runs", cwd
            i += 1
            continue
        break
    return out + argv[i:], "", at


def _guarded(argv: list[str]) -> bool:
    # `git branch NAME` creates a branch; `git remote -v add …` adds a remote.
    if argv[:2] == ["git", "branch"]:
        rest = argv[2:]
        if any(not a.startswith("-") for a in rest) and not {"--list", "-l"} & set(rest):
            return True
        for a in (x for w in rest for x in (w, *_braces(w))):
            if a.startswith("--") and a != "--":
                if a[2:].partition("=")[0] not in _BRANCH_LISTS:
                    return True
            elif a.startswith("-") and set(a[1:]) - set("arvqli"):
                return True
    if argv[:2] == ["git", "remote"] and argv[2:] not in ([], ["-v"], ["--verbose"]):
        rest = [a for a in argv[3:] if a not in ("--all", "--push")]
        if argv[2] != "get-url" or len(rest) != 1 or rest[0].startswith("-"):
            return True
    # Other words may be a command that deletes entries.
    plain = ("show", "list", "HEAD")
    if argv[:2] == ["git", "reflog"] and argv[2:] and argv[2] not in plain and argv[2][:1] != "-":
        return True
    if argv[0] == "uniq" and _uniq_writes(argv[1:]):
        return True
    if argv[0] == "jq" and any(_JQ_REACHES.search(a) for a in argv[1:]):
        return True
    keys = [argv[0]]
    if len(argv) > 1:
        keys.insert(0, f"{argv[0]} {argv[1]}")
    for key in keys:
        guard = GUARDS.get(key)
        if guard is None:
            continue
        for a in (x for w in argv[1:] for x in (w, *_braces(w))):
            option = a.partition("=")[0]
            for g in guard:
                # A long one also shortened, as GNU programs and some of git's take it.
                long = g.startswith("--") and len(option) > 2 and option not in _NOT_SHORTENED
                if a == g or (long and g.startswith(option)):
                    return True
                # Short flags bundled or with a glued value: -o<file>, -dfx.
                if len(g) == 2 and g[0] == "-" and a.startswith("-") and not a.startswith("--"):
                    if key in ("find",):
                        continue
                    if g[1] in a[1:]:
                        return True
        return False
    return False


def _quotes(argv: list[str]) -> bool:
    at = 2 if argv[:2] in (["uv", "run"], ["python", "-m"]) else 0
    return argv[at : at + 1] != [] and PurePath(argv[at]).name in _QUOTES


def _follows_links(argv: list[str]) -> bool:
    """Is an option of :data:`_FOLLOWS` given?"""
    letters, longs, takes = _FOLLOWS.get(argv[0], ("", (), ""))
    if not letters:
        return False
    for a in (x for w in argv[1:] for x in (w, *_braces(w))):
        if a == "--":
            break
        if a in longs:
            return True
        if a.startswith("--"):
            option = a.partition("=")[0]
            if len(option) > 3 and any(x.startswith(option) for x in longs if x[:2] == "--"):
                return True
            if any(option.startswith(x) for x in longs if x[:2] == "--"):
                return True
        elif argv[0] == "find":
            if a in {f"-{x}" for x in letters}:
                return True
        elif a.startswith("-"):
            for ch in a[1:]:
                if ch in letters:
                    return True
                if ch in takes:
                    break
    return False


def _suffixes(word: str, text: str) -> list[str]:
    """What may be the value of a short option in ``word``: all that follows each letter,
    up to one of ``text``, whose value is no file."""
    if len(word) < 3 or word[0] != "-" or word[1] == "-":
        return []
    out = []
    for i, ch in enumerate(word[1:], 2):
        if ch in text:
            break
        if word[i:]:
            out.append(word[i:])
    return out


def _uniq_writes(args: list[str]) -> bool:
    """``uniq IN OUT`` writes OUT: a second file name. An option not known here
    may take a value, which then counts as a name."""
    names, i, plain = 0, 0, False
    while i < len(args):
        a = args[i]
        if plain or a == "-" or not a.startswith("-"):
            names += 1
        elif a == "--":
            plain = True
        elif a in ("-f", "-s", "-w"):
            i += 1
        i += 1
    return names > 1


def _path_candidates(w: Word) -> list[Word]:
    """The word, or the value after ``=`` of an option like ``--out=/x``."""
    if w.value.startswith("-") and "=" in w.value:
        return [Word(w.value.split("=", 1)[1], w.dynamic, w.glob)]
    if w.value.startswith("-"):
        return []
    return [w, *(Word(v, w.dynamic, w.glob) for v in _braces(w.value))]


def _braces(value: str, most: int = 64) -> list[str]:
    """What ``{a,b}`` makes of a word (also of a quoted one, where it makes
    nothing: a path more is looked at, that is all)."""
    todo, out = [value], list[str]()
    while todo and len(out) + len(todo) <= most:
        v = todo.pop()
        m = re.search(r"\{([^{}]*,[^{}]*)\}", v)
        if m is None:
            out.append(v)
        else:
            todo += [v[: m.start()] + x + v[m.end() :] for x in m[1].split(",")]
    return [v for v in out if v != value]


def _looks_like_path(v: str, writer: bool) -> bool:
    """Writers' arguments are all paths; for other commands only what looks
    like a path that could leave the project is checked."""
    if not v or "://" in v:
        return False
    if writer:
        return True
    return v.startswith(("/", "~", "../")) or v == ".." or "/../" in v


__all__ = [
    "BROKEN_RULES",
    "GREP_TOOL",
    "KEPT",
    "KINDS",
    "OWN_HISTORY",
    "RETURNS_DIFF",
    "RULES_CHANGED",
    "Decision",
    "Policy",
    "RuleSet",
    "Verdict",
    "allow_options",
    "check_host_pattern",
    "command_matches",
    "host_matches",
    "lines_of_checks",
    "merge_by_rule",
    "parse_rule",
    "path_matches",
    "refused_by_rule",
    "sets_what_runs",
    "tree",
    "worst",
]

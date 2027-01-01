# SPDX-License-Identifier: AGPL-3.0-or-later
"""Level 0 of the cascade: the project's own checks, without a model.

Tests, linters and type checkers judge every result first and cost nothing.
Which checks a project has:

1. ``.llm-gate/checks.yaml`` in the project, when it exists::

       checks:
         - name: tests
           command: make test
           timeout_s: 600
         - name: lint
           command: ruff check .
           cwd: backend          # default: the root of the project

   (a mapping ``name: command`` or ``name: {command, timeout_s}`` works too);
2. else detection from common files, in this order:

   * ``Makefile`` with a ``check`` target → ``make check``; else its ``lint``
     and ``test`` targets;
   * ``pyproject.toml`` → ``ruff check .`` when ``[tool.ruff]`` is there,
     ``mypy`` when ``[tool.mypy]`` is, ``pytest -q`` when
     ``[tool.pytest.ini_options]`` is or a ``tests/`` folder exists (the
     project's ``.venv/bin/`` copy of a tool is used when there is one);
   * ``package.json`` → ``npm run lint`` and ``npm test`` for the scripts it has;
   * ``Cargo.toml`` → ``cargo test``;
   * ``go.mod`` → ``go vet ./...`` and ``go test ./...``.

Every check runs through the same permission policy as the agent's ``bash``
tool. Nobody can be asked during a cascade, so a check the policy does not
allow is *refused* (reported, not run): allow it in the permission rules
(``.llm-gate/permissions.yaml`` cannot lift a deny; the user file can) or with
``--allow bash:COMMAND``.
"""

from __future__ import annotations

import os
import posixpath
import re
import subprocess
import time
import tomllib
from collections.abc import Iterable
from dataclasses import asdict, dataclass, replace
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Any

from llm_gate.agent import plainfile, plainyaml
from llm_gate.agent.clash import shortened
from llm_gate.agent.permissions import Decision, Policy, allow_options, unknown_key
from llm_gate.agent.procgroup import start_group, stop_group
from llm_gate.agent.tools import _cap, _kill, _shell, child_env
from llm_gate.agent.webtext import one_line
from llm_gate.knowledge.secrets import redact
from llm_gate.limits import amount

if TYPE_CHECKING:
    from llm_gate.agent.contained import Box

CHECKS_FILE = ".llm-gate/checks.yaml"
DEFAULT_TIMEOUT_S = 600.0
DEFAULT_OUTPUT_CHARS = 6000
_KEYS = ("name", "command", "timeout_s", "cwd")


class _MakeTargets:
    """The targets of a makefile, those of a rule with several names (``a b: c``) one by one.
    Names made of variables or patterns are left out."""

    #: `a b:`, `a b::` and `a b &:`; no assignment (`:=`, `::=`), comment or recipe.
    _RULE = re.compile(r"^(?![ \t#])([^:#=\n]+?)[ \t]*&?(::?)(?![:=])", re.MULTILINE)
    _WORD = re.compile(r"[\w.%/-]|\$\([^()\s]*\)|\$\{[^{}\s]*\}")
    _NAME = re.compile(r"[A-Za-z0-9_.-]+")

    def _rules(self, text: str) -> list[tuple[list[str], str]]:
        out = []
        for m in self._RULE.finditer(re.sub(r"\\\n[ \t]*", " ", text)):
            words = m[1].split()
            # `$(foreach x,a b,…):` cannot be read word by word.
            if all(not self._WORD.sub("", w) for w in words):
                out.append(([w for w in words if self._NAME.fullmatch(w)], m[2]))
        return out

    def findall(self, text: str) -> list[str]:
        return [name for names, _ in self._rules(text) for name in names]

    def double(self, text: str, name: str) -> bool:
        """Is ``name`` a rule with two colons, to which no plain one can be added?"""
        return any(name in names for names, colon in self._rules(text) if colon == "::")


_MAKE_TARGET = _MakeTargets()
_VENV_BIN = ".venv/bin/"
_NPM_NO_TEST = "no test specified"


@dataclass(slots=True)
class Check:
    name: str
    command: str
    timeout_s: float = DEFAULT_TIMEOUT_S
    cwd: str = ""  # a folder of the project that it runs in; "" = its root
    #: What it looks at is not what the work is about, only what it must not break: after a round
    #: of a cascade it is run when all others pass, or when one was red for a whole round before.
    after: bool = False

    @property
    def key(self) -> tuple[str, str]:
        """What it does, whatever it is called."""
        return self.command, self.cwd

    @property
    def shown(self) -> str:
        return f"{self.command} (in {self.cwd}/)" if self.cwd else self.command

    def row(self) -> dict[str, Any]:
        """As it stands in ``checks.yaml``."""
        d = {"name": self.name, "command": self.command, "timeout_s": self.timeout_s}
        return {**d, "cwd": self.cwd} if self.cwd else d


@dataclass(slots=True)
class CheckResult:
    name: str
    command: str  # with the folder it ran in, when that is not the root
    status: str  # pass | fail | timeout | refused | error
    exit_code: int | None = None
    seconds: float = 0.0
    output: str = ""  # trimmed: head and tail kept

    @property
    def ok(self) -> bool:
        return self.status == "pass"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


class ChecksError(ValueError):
    """``.llm-gate/checks.yaml`` cannot be read."""


def _items(path: Path) -> tuple[Any, list[str]]:
    """The entries of the file, and the keys beside ``checks`` that mean nothing."""
    try:
        data = plainyaml.load(plainfile.read_text(path.parent, path.name)) or {}
    except (OSError, ValueError) as exc:
        raise ChecksError(f"{CHECKS_FILE}: {exc}") from exc
    items: Any = data
    other: list[str] = []
    if isinstance(data, dict) and "checks" in data:
        items, other = data["checks"], [str(k) for k in data if k != "checks"]
    if isinstance(items, dict):
        items = [
            {"name": k, **(v if isinstance(v, dict) else {"command": v})} for k, v in items.items()
        ]
    return items, other


def unknown_keys(root: Path) -> list[str]:
    """A notice for each key in the ``checks.yaml`` of ``root`` that nobody reads, such as
    ``timeout``. Nothing about a file that is not there or no good: who runs the checks says so."""
    path = root / CHECKS_FILE
    if not path.is_file():
        return []
    try:
        _from_file(path)
        items, other = _items(path)
    except ChecksError:
        return []
    out = [unknown_key(CHECKS_FILE, k, ("checks",)) for k in other]
    for i, it in enumerate(items):
        where = f"{CHECKS_FILE}: check {one_line(str(it.get('name') or i + 1), 80)}"
        out += [unknown_key(where, str(k), _KEYS) for k in it if k not in _KEYS]
    return out


def _from_file(path: Path) -> list[Check]:
    items, _ = _items(path)
    out: list[Check] = []
    if not isinstance(items, list):
        raise ChecksError(f"{CHECKS_FILE}: checks must be a list or a mapping")
    for i, it in enumerate(items):
        if not isinstance(it, dict) or not isinstance(it.get("command"), str):
            raise ChecksError(f"{CHECKS_FILE}: check {i + 1} needs a command")
        try:
            timeout = amount(it.get("timeout_s", DEFAULT_TIMEOUT_S), "timeout_s")
        except ValueError as exc:
            raise ChecksError(f"{CHECKS_FILE}: check {i + 1}: {exc}") from exc
        out.append(
            Check(
                str(it.get("name") or it["command"].split()[0]),
                it["command"].strip(),
                timeout,
                _folder(it.get("cwd"), i + 1),
            )
        )
    return out


def _folder(v: Any, n: int) -> str:
    try:
        return _inside(v)
    except ValueError as exc:
        raise ChecksError(f"{CHECKS_FILE}: check {n}: {exc}") from exc


def _inside(v: Any) -> str:
    p = PurePosixPath(v) if isinstance(v, str) else None
    if v in (None, "", "."):
        return ""
    if p is None or p.is_absolute() or ".." in p.parts:
        raise ValueError("cwd must be a folder of the project")
    return str(p)


def read_check(raw: Any, name: str) -> Check:
    """The ``check`` of a task as its caller wrote it; :class:`ValueError` says what is wrong
    with it. What needs the project is looked at with :func:`not_run`."""
    if not isinstance(raw, dict):
        raise ValueError("check must be an object with a command")  # noqa: TRY004 — a usage error
    known = [k for k in _KEYS if k != "name"]
    if unknown := [str(k) for k in raw if k not in known]:
        raise ValueError(
            f"check has unknown fields: {', '.join(unknown)} (known: {', '.join(known)})"
        )
    command = raw.get("command")
    if not isinstance(command, str) or not command.strip():
        raise ValueError("check needs a command")
    timeout = amount(raw.get("timeout_s", DEFAULT_TIMEOUT_S), "check: timeout_s")
    if not timeout:
        raise ValueError("check: timeout_s must be more than 0")
    try:
        return Check(name, command.strip(), timeout, _inside(raw.get("cwd")))
    except ValueError as exc:
        raise ValueError(f"check: {exc}") from exc


def _tool(root: Path, name: str) -> str:
    """The project's virtualenv copy of a Python tool, when it has one."""
    return f".venv/bin/{name}" if (root / ".venv" / "bin" / name).exists() else name


def _python_checks(root: Path) -> list[Check]:
    try:
        data = tomllib.loads(plainfile.read_text(root, "pyproject.toml"))
    except (OSError, ValueError):
        return []
    tool = data.get("tool") or {}
    out = []
    if "ruff" in tool:
        out.append(Check("ruff", f"{_tool(root, 'ruff')} check ."))
    if "mypy" in tool:
        files = (tool.get("mypy") or {}).get("files")
        out.append(Check("mypy", _tool(root, "mypy") + ("" if files else " .")))
    if "ini_options" in (tool.get("pytest") or {}) or (root / "tests").is_dir():
        out.append(Check("pytest", f"{_tool(root, 'pytest')} -q"))
    return out


def _node_checks(root: Path) -> list[Check]:
    import json

    try:
        data = json.loads(plainfile.read_text(root, "package.json"))
    except (OSError, ValueError):
        return []
    scripts = data.get("scripts") if isinstance(data, dict) else None
    if not isinstance(scripts, dict):
        return []
    out = []
    if "lint" in scripts:
        out.append(Check("lint", "npm run lint"))
    test = scripts.get("test")
    if isinstance(test, str) and _NPM_NO_TEST not in test:
        out.append(Check("test", "npm test"))
    return out


def discover(root: Path, folder: str = "") -> tuple[list[Check], str]:
    """The project's checks and where they came from (``checks.yaml``, the
    file they were detected from, or ``none``); or those of one ``folder`` of it."""
    if not plainfile.is_folder(root, folder):
        return [], "none"
    root = root / folder
    f = root / CHECKS_FILE
    if f.is_file() or f.is_symlink():
        return _from_file(f), CHECKS_FILE
    make = root / "Makefile"
    if make.is_file():
        try:
            targets = set(
                _MAKE_TARGET.findall(
                    plainfile.read_text(root, plainfile.within(root, "Makefile"), errors="replace")
                )
            )
        except OSError:
            targets = set()
        if "check" in targets:
            return [Check("check", "make check")], "Makefile"
        found = [Check(t, f"make {t}") for t in ("lint", "test") if t in targets]
        if found:
            return found, "Makefile"
    for name, finder in (("pyproject.toml", _python_checks), ("package.json", _node_checks)):
        if (root / name).is_file() and (found := finder(root)):
            return found, name
    if (root / "Cargo.toml").is_file():
        return [Check("cargo-test", "cargo test")], "Cargo.toml"
    if (root / "go.mod").is_file():
        return [Check("go-vet", "go vet ./..."), Check("go-test", "go test ./...")], "go.mod"
    return [], "none"


# -- one command in two spellings ------------------------------------------------------------

#: A line of nothing but words: no quotes, no variables, and one command.
_WORDS = re.compile(r"[\w./:=,@%+ \t-]+")
_CD = re.compile(r"cd[ \t]+([\w./-]+)[ \t]*&&[ \t]*(.+)")
_ASSIGNS = re.compile(r"[A-Za-z_]\w*=")
_MAKEFILE = re.compile(r"(?:-f|--file=|--makefile=)(.+)")
#: What starts another program, whose name is then the next word that is no option.
_STARTERS = re.compile(r"env|npx|sh|bash|python[\d.]*")
_RUNNERS = frozenset({"uv", "poetry", "pdm", "hatch", "pipenv"})


def plain_words(check: Check) -> tuple[str, list[str]] | None:
    """The folder a check works in (``cd x &&`` counts) and its words; ``None`` = it is more
    than one plain command."""
    folder, line = check.cwd, check.command
    if m := _CD.fullmatch(line):
        folder, line = f"{folder or '.'}/{m[1]}", m[2]
    if not _WORDS.fullmatch(line) or not (words := line.split()):
        return None
    return posixpath.normpath(folder or "."), words


def _makefiles(words: list[str]) -> tuple[list[str], list[str]]:
    """The makefiles that a line of ``make`` names, and the line without them."""
    names, rest, left = list[str](), list[str](), iter(words)
    for w in left:
        if w in ("-f", "--file", "--makefile"):
            names.append(next(left, ""))
        elif m := _MAKEFILE.fullmatch(w):
            names.append(m[1])
        else:
            rest.append(w)
    return names, rest


def _spelled(check: Check, root: Path) -> list[str] | None:
    """The words that say what ``check`` does, whatever its spelling: only what is surely the
    same. Blanks between plain words do not count, nor does ``-f Makefile`` where make takes that
    file anyway. ``./x`` is not ``x``, which is looked for in ``PATH``."""
    if not _WORDS.fullmatch(check.command):
        return None
    words = check.command.split()
    if words[:1] != ["make"]:
        return words
    names, rest = _makefiles(words)
    # An option could have the next word as its value, and `-C` leads to another folder.
    if names != ["Makefile"] or any(w.startswith("-") for w in rest):
        return words
    try:
        there = {*os.listdir(root / check.cwd)}
    except OSError:
        return words
    # These two come first when make looks for itself.
    return rest if "Makefile" in there and not there & {"GNUmakefile", "makefile"} else words


def the_projects(own: Check, checks: Iterable[Check], root: Path) -> Check | None:
    """Which of the project's ``checks`` is the command ``own`` of a task (:func:`_spelled`)."""
    checks = list(checks)
    if same := next((c for c in checks if c.key == own.key), None):
        return same
    if not (words := _spelled(own, root)):
        return None
    return next((c for c in checks if c.cwd == own.cwd and _spelled(c, root) == words), None)


def _gist(check: Check) -> tuple[str, str, list[str]] | None:
    """Folder, tool and targets, without the options: what a person would call the same."""
    if (read := plain_words(check)) is None:
        return None
    folder, words = read
    while words:
        first = PurePosixPath(words[0]).name
        if _ASSIGNS.match(words[0]) or _STARTERS.fullmatch(first):
            words = words[1:]
        elif first in _RUNNERS and words[1:2] == ["run"]:
            words = words[2:]
        else:
            break
        while words and words[0].startswith("-"):
            words = words[1:]
    if not words:
        return None
    tool, rest = PurePosixPath(words[0]).name, words[1:]
    if tool == "make":
        names, rest = _makefiles(rest)
        tool = " ".join([tool, *(n for n in names if posixpath.normpath(n) != "Makefile")])
        if "-C" in rest[:-1]:
            at = rest.index("-C")
            folder = posixpath.normpath(f"{folder}/{rest[at + 1]}")
            rest = rest[:at] + rest[at + 2 :]
    elif tool in ("npm", "pnpm", "yarn") and rest[:1] == ["run"]:
        rest = rest[1:]
    return folder, tool, [posixpath.normpath(w) for w in rest if w[0] != "-" and "=" not in w]


def looks_like(own: Check, checks: Iterable[Check]) -> Check | None:
    """The first of ``checks`` with the same tool and targets in the same folder."""
    if (gist := _gist(own)) is None:
        return None
    return next((c for c in checks if _gist(c) == gist), None)


def _decide(check: Check, at: Path, policy: Policy) -> Decision:
    """What the rules say about ``check``, run in ``at``. At the root they know a program of
    ``.venv/bin/`` by its bare name. So they do here for a check with a folder of its own, for
    the ``.venv`` of that folder and for this one program."""
    d = policy.check_bash(check.command, at)
    head, rest = _VENV_BIN, check.command.removeprefix(_VENV_BIN)
    if d.verdict != "ask" or not check.cwd or rest == check.command:
        return d
    if policy.place(head, at) != f"{check.cwd}/{head}".rstrip("/"):
        return d
    bare = policy.check_bash(rest, at)
    return bare if bare.verdict == "allow" else d


def not_run(check: Check, root: Path, policy: Policy) -> CheckResult | None:
    """The result of a check that may not run in ``root``, or cannot; ``None`` = it can."""
    at = root / check.cwd
    if check.cwd and (not at.is_dir() or at.resolve() != root.resolve() / check.cwd):
        why = f"{check.cwd} is no folder of the project, or is reached through a link"
        return CheckResult(check.name, check.shown, "error", output=f"not run: {why}")
    d = _decide(check, at, policy)
    if d.verdict != "allow":
        if d.verdict == "deny":
            why, rules = "denied", f"--allow 'bash:{check.command}'"
        else:
            why, rules = "needs permission", allow_options(d.needs)
        hint = f"allow it with {rules}" if rules else "no --allow rule can allow it"
        return CheckResult(
            check.name,
            check.shown,
            "refused",
            output=f"not run: {why} ({d.reason}); {hint}",
        )
    return None


def run_check(
    check: Check,
    root: Path,
    policy: Policy,
    *,
    output_chars: int = DEFAULT_OUTPUT_CHARS,
    deadline: float | None = None,
) -> CheckResult:
    """Run one check in ``root``, or its folder there, if the policy allows it without
    asking."""
    if (kept := not_run(check, root, policy)) is not None:
        return kept
    at = root / check.cwd
    timeout = check.timeout_s
    if deadline is not None:
        timeout = max(1.0, min(timeout, deadline - time.monotonic()))
    started = time.monotonic()
    argv, env = [*_shell(), check.command], child_env(root, linked=bool(policy.links))
    box = policy.box
    try:
        # A check runs what a worker wrote, and packages that nobody approved.
        if box is not None:
            plan = box.of_check(check.command, check.cwd)
            with box.started(plan) as (argv, env):
                res = _run(check, argv, at, env, started, timeout, output_chars)
            return _contained(res, box, plan.outside)
        return _run(check, argv, at, env, started, timeout, output_chars)
    except OSError as exc:
        return CheckResult(check.name, check.shown, "error", output=str(exc))


#: What git says in the sandbox, in every language: the path of the file is in it.
_NO_GIT = re.compile(r"\b(?:gitfile|not a git repository|safe\.directory)\b|/\.git\b")


def _contained(res: CheckResult, box: Box, outside: bool) -> CheckResult:
    """The result of a check that ran in the sandbox, with what is special there."""
    text = redact(res.output) if outside else res.output
    if res.status == "fail" and _NO_GIT.search(text):
        text += "\n[this ran in a sandbox, where git has one commit and changes nothing]"
    if said := box.said():
        text += f"\n{said}"
    if box.stuck:
        why = f"it left what may not stay in the worktree: {box.stuck}"
        return replace(res, status="error", output=f"{text}\n{why}".strip())
    return replace(res, output=text.strip())


def _shown(out: bytes, chars: int) -> str:
    text = out.decode("utf-8", errors="replace")
    return _cap(shortened(text) if len(text) > chars else text, chars)


def _run(
    check: Check,
    argv: list[str],
    at: Path,
    env: dict[str, str],
    started: float,
    timeout: float,
    output_chars: int,
) -> CheckResult:
    proc = start_group(
        argv,
        cwd=at,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
    )
    try:
        out, _ = proc.communicate(timeout=timeout)
        stop_group(proc)  # what it left in the background
    except subprocess.TimeoutExpired:
        out = _kill(proc)
        text = _shown(out, output_chars)
        return CheckResult(
            check.name,
            check.shown,
            "timeout",
            None,
            round(time.monotonic() - started, 2),
            f"{text}\n[stopped after {timeout:.0f} s]",
        )
    except KeyboardInterrupt:  # its own process group: the terminal's Ctrl-C misses it
        _kill(proc)
        raise
    text = _shown(out, output_chars)
    return CheckResult(
        check.name,
        check.shown,
        "pass" if proc.returncode == 0 else "fail",
        proc.returncode,
        round(time.monotonic() - started, 2),
        text.strip(),
    )


def run_checks(
    checks: list[Check],
    root: Path,
    policy: Policy,
    *,
    output_chars: int = DEFAULT_OUTPUT_CHARS,
    deadline: float | None = None,
) -> list[CheckResult]:
    return [
        run_check(c, root, policy, output_chars=output_chars, deadline=deadline) for c in checks
    ]


def all_pass(results: list[CheckResult]) -> bool:
    """Every check passed. A refused check counts as not passed: the result
    cannot be judged without it."""
    return all(r.ok for r in results)


def baseline_report(results: list[CheckResult], chars: int = 2000) -> list[dict[str, str]]:
    """The checks before any work, for the result: name, status, end of the output."""
    return [{"name": r.name, "status": r.status, "output_tail": r.output[-chars:]} for r in results]


#: The stop reason, and the kind of the cut, of a run that began with red checks.
BASELINE_FAILED = "baseline_failed"


def baseline_cut(results: list[CheckResult]) -> dict[str, str]:
    bad = ", ".join(f"{r.name} ({r.status})" for r in results if not r.ok)
    return {
        "kind": BASELINE_FAILED,
        "why": f"these checks do not pass before any work: {bad}; mend them first, or give "
        "--fix-baseline when that is the task",
    }


def task_baseline_cut(results: list[CheckResult]) -> dict[str, str]:
    """The same, when the checks pass in the worktree of a ladder and fail in one of a task."""
    bad = ", ".join(f"{r.name} ({r.status})" for r in results if not r.ok)
    return {
        "kind": BASELINE_FAILED,
        "where": "task",
        "why": "before any work these checks pass in the run's worktree and fail in the worktree "
        f"of a task: {bad}; that is the place where the work runs (its links, its sandbox), not "
        "the code, so mend that first",
    }


def failure_report(results: list[CheckResult], max_chars: int = 8000) -> str:
    """The failing checks with their output, for the next fix round."""
    parts = []
    for r in results:
        if r.ok:
            continue
        head = f"## {r.name}: {r.status}" + (
            f" (exit {r.exit_code})" if r.exit_code is not None else ""
        )
        parts.append(f"{head}\n$ {r.command}\n{r.output}")
    return _cap("\n\n".join(parts), max_chars)


__all__ = [
    "BASELINE_FAILED",
    "CHECKS_FILE",
    "Check",
    "CheckResult",
    "ChecksError",
    "all_pass",
    "baseline_cut",
    "baseline_report",
    "discover",
    "failure_report",
    "looks_like",
    "not_run",
    "plain_words",
    "read_check",
    "run_check",
    "run_checks",
    "task_baseline_cut",
    "the_projects",
]

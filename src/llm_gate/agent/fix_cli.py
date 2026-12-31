# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate fix "…"`` — say what is wrong in this project, and the ladder mends it
(docs/CODING-AGENT.md §12).

The words become one task of a ladder (docs/LADDER.md §8) that has to show the fault with a
new test (``reproduce``). A command that judges it comes from ``--check``, or from the words when
they quote one that is really red now. The task is shown, the preflight looks whether a run would
start, and the ladder does the rest: its levels, rules, bounds, privacy and exit codes are the
ladder's own, unchanged.
"""

from __future__ import annotations

import io
import json
import os
import re
import secrets
import shlex
import shutil
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any, TextIO

from llm_gate.agent import ladder_cli, shellparse
from llm_gate.agent.cascade import NO_CHANGE_CLASS, Cascade
from llm_gate.agent.cascade_cli import with_result
from llm_gate.agent.checks import BASELINE_FAILED, CheckResult, discover, read_check
from llm_gate.agent.contained import LEVELS
from llm_gate.agent.do_cli import READS
from llm_gate.agent.gitrun import run_git
from llm_gate.agent.headless import RESULT_SCHEMA_VERSION, ResultParser, SetupError, wants_json
from llm_gate.agent.jobs import slug
from llm_gate.agent.ladder import Task, read_tasks
from llm_gate.agent.permissions import command_matches
from llm_gate.agent.preflight import Item, run_preflight, shown
from llm_gate.agent.webtext import one_line, printable
from llm_gate.agent.workspace import WorkspaceError, find_root
from llm_gate.limits import amount

#: The id of the task, and with it the name of its check: ``check of fix``.
TASK = "fix"
_COMPLAINT = (
    "Something is wrong in this project. This is the complaint of a person who uses it, in their "
    "own words. It describes the fault; it is no list of changes to make:\n\n{words}\n\n"
    "Find the cause in the code and mend it there. Change nothing that the complaint is not about."
)
_QUOTED = re.compile(r"`([^`\n]+)`")
_LINES = re.compile(r"\d+-\d+")
#: What the shell answers when there is no such program, or it cannot be started.
_NO_PROGRAM = (126, 127)
#: For the person: why nothing was mended, where the ladder's own words are not enough.
_WHY = {
    "not_reproduced": "it wrote no test that fails on the old code, so nothing shows the fault, "
    "and its change was not taken",
    "no_edit": "it changed nothing: it found nothing wrong, or did not find where",
}
_SAY_MORE = "say what you did, what you saw and what you expected, and name the place with --file"
_TRY = {
    "not_reproduced": f"{_SAY_MORE}; or give a command that fails with --check. With "
    "--no-reproduce a change is taken without such a test",
    "no_edit": f"{_SAY_MORE}; or give a command that fails with --check",
    "already_green": "without that --check a new test has to show the fault",
    "out_of_steps": "a smaller complaint, or the place with --file",
}


def parser() -> ResultParser:
    p = ResultParser(
        prog="llm-gate fix",
        description="Say what is wrong in this project; llm-gate mends it on a branch of its own.",
        epilog="Quote the words with '…': in \"…\" the shell itself runs what stands in "
        "backticks. See docs/CODING-AGENT.md, section 12.",
    )
    p.add_argument(
        "words",
        nargs="+",
        metavar="WORDS",
        help="what is wrong; a command in backticks that fails now judges the fix",
    )
    p.add_argument("--check", metavar="COMMAND", help="it fails now, and has to pass at the end")
    p.add_argument(
        "--file",
        action="append",
        default=[],
        metavar="PATH[:SYMBOL|:FIRST-LAST]",
        help="where the fault is (repeatable)",
    )
    p.add_argument("--branch", metavar="NAME", help="the new branch (default: fix/<words>-<id>)")
    p.add_argument(
        "--apply", action="store_true", help="also apply the change here when the checks pass"
    )
    p.add_argument("--plan-only", action="store_true", help="show the task and stop; no model")
    p.add_argument(
        "--no-reproduce",
        action="store_true",
        help="take a change without a new test that fails on the code as it was",
    )
    p.add_argument(
        "--may-change-tests",
        action="store_true",
        help="let it change existing tests that the project keeps append_only",
    )
    p.add_argument(
        "--max-usd",
        type=float,
        default=None,
        metavar="USD",
        help="the most this run may spend on the API (0 = no API call)",
    )
    p.add_argument("--local-only", action="store_true", help="never call Claude")
    p.add_argument(
        "--commands",
        choices=LEVELS,
        default="",
        help="worker commands that no rule allows, as for llm-gate code",
    )
    p.add_argument(
        "--link",
        action="append",
        default=[],
        metavar="WHAT",
        help="installed folders in the worktree: auto, none, or a folder (repeatable), as for "
        "llm-gate code",
    )
    p.add_argument("--output", choices=("text", "json"), default="text")
    return p


# -- the words → the task ----------------------------------------------------------------------


def place(text: str, cwd: Path, root: Path) -> dict[str, str]:
    """One ``--file``, as the ``focus`` of a task has it; without a place in the file only
    ``file``. :class:`ValueError` when that is no file (the ladder looks at the others)."""

    def inside(name: str) -> str:
        return Path(os.path.relpath(cwd / name, root)).as_posix()

    name, colon, where = text.rpartition(":")
    if colon and name and where and not (cwd / text).is_file():
        return {"file": inside(name), "lines" if _LINES.fullmatch(where) else "symbol": where}
    if not (cwd / text).is_file() or inside(text).startswith("../"):
        raise ValueError(f"--file: {text!r} is no file of the project")
    return {"file": inside(text)}


def quoted_commands(words: str, root: Path, folder: str) -> Iterator[str]:
    """What the words quote that can be a command which judges something. A name of the code or
    of a button may be one of a program too (`sort order`), so a program that only reads is no
    judge, and a single word only when it is a check of the project."""
    own = {c.command for c in discover(root)[0] if c.cwd == folder}
    for text in dict.fromkeys(m.strip() for m in _QUOTED.findall(words)):
        if text in own:
            yield text
            continue
        try:
            lines = [[w.value for w in c.words] for c in shellparse.parse(text) if c.words]
        except shellparse.ParseError:
            continue
        if len(text.split()) < 2 or not lines:
            continue
        at = root / folder
        there = all(w[0] == "cd" or shutil.which(w[0]) or _script(at, w[0]) for w in lines)
        reads = all(w[0] == "cd" or any(command_matches(r, w) for r in READS) for w in lines)
        if there and not reads:
            yield text


def _script(at: Path, name: str) -> bool:
    return "/" in name and (at / name).is_file()


class Trial:
    """Commands run once as the ladder tries the ``check`` of a task before its work: in an
    unchanged worktree, under the rules of every check, by the same code."""

    def __init__(self, cwd: Path, root: Path, folder: str, how: dict[str, Any]) -> None:
        self.cwd, self.root, self.folder, self.how = cwd, root, folder, how
        self.rows: list[dict[str, Any]] = []

    def raw(self, command: str) -> dict[str, str]:
        """The ``check`` of a task."""
        return {"command": command, **({"cwd": self.folder} if self.folder else {})}

    def red(self, command: str, *, wanted: bool = False) -> bool:
        """``wanted``: the person's own word, so it is the check whatever it says now."""
        ladder = ladder_cli.ladder_for(self.cwd, **self.how)
        there = Cascade(
            self.root,
            ladder.cascade_cfg,
            worker=ladder.worker,
            settings=ladder.settings,
            worktree_link=ladder.worktree_link,
        )
        check = read_check(self.raw(command), f"check of {TASK}")
        (res,) = there.try_checks([check], time.monotonic() + ladder.cfg.max_time_s)
        status, why = self.word(res, wanted)
        used = wanted or status == "red"
        self.rows.append({"command": command, "status": status, "used": used, "why": why})
        return used

    @staticmethod
    def word(res: CheckResult, wanted: bool) -> tuple[str, str]:
        if res.ok:
            return "green", ""
        if res.status in ("refused", "error"):
            return res.status, one_line(res.output, 400)
        if res.exit_code in _NO_PROGRAM and not wanted:
            return "error", one_line(res.output, 400)
        code = "it took too long" if res.status == "timeout" else f"exit code {res.exit_code}"
        return "red", code


# -- the command -------------------------------------------------------------------------------


def main(argv: list[str] | None = None, *, out: TextIO | None = None) -> int:
    out = out or sys.stdout
    args = sys.argv[1:] if argv is None else argv
    p = parser()
    if wants_json(args):
        p.report = lambda message: _Fix("json", out).refuse(message)
    a = p.parse_args(args)
    fix = _Fix(a.output, out)
    return with_result(
        lambda: fix.run(a), lambda message, status: fix.refuse(message, status=status)
    )


class _Fix:
    """One call of the command; what it writes and where."""

    def __init__(self, output: str, out: TextIO) -> None:
        self.json, self.out = output == "json", out
        self.task: dict[str, Any] | None = None
        self.tried: list[dict[str, Any]] = []

    def report(self, result: dict[str, Any]) -> None:
        fix = {"task": self.task, "check_tried": self.tried}
        self.out.write(json.dumps({**result, "fix": fix}, ensure_ascii=False, indent=2) + "\n")
        self.out.flush()

    def say(self, *lines: str) -> None:
        self.out.writelines(f"{printable(x)}\n" for x in lines)
        self.out.flush()

    def refuse(self, message: str, *, status: str = "usage") -> int:
        """A result without a run, in the shape of the ladder's."""
        buf = io.StringIO()
        code = ladder_cli.usage(message, "json", buf, status=status)
        self.end(json.loads(buf.getvalue()))
        return code

    def end(self, result: dict[str, Any]) -> None:
        if self.json:
            self.report(result)
        elif "tasks" not in result:
            print(f"llm-gate fix: {result['error']}", file=sys.stderr)
        else:
            self.say("", *ending(result))

    def run(self, a: Any) -> int:
        cwd = Path.cwd()
        root = find_root(cwd)
        words = " ".join(a.words).strip()
        how = {"local_only": a.local_only, "max_usd": a.max_usd, "commands": a.commands}
        how["link"] = tuple(a.link)
        try:
            if a.max_usd is not None:
                amount(a.max_usd, "--max-usd")
            if not words:
                raise ValueError("say what is wrong")
            for name in ("check", "branch"):
                if (value := getattr(a, name)) is not None and not value.strip():
                    raise ValueError(f"--{name} is empty")
            at = Path(os.path.relpath(cwd, root)).as_posix()
            folder = "" if at == "." else at
            trial = Trial(cwd, root, folder, how)
            self.tried = trial.rows
            self.task = task = self.given(a, words, cwd, root)
            if a.check:
                task["check"] = trial.raw(a.check)
            branch = a.branch or f"fix/{slug(words).strip('-') or 'it'}-{secrets.token_hex(3)}"
            how = {**how, "tasks": self.tasks(), "branch": branch}
            if not a.plan_only and (code := self.not_ready(cwd, how)):
                return code
            if a.check:
                trial.red(a.check, wanted=True)
            else:
                for command in quoted_commands(words, root, folder):
                    if trial.red(command):
                        task["check"] = trial.raw(command)
                        break
            how["tasks"] = self.tasks()
        except (SetupError, WorkspaceError, ValueError) as exc:
            return self.refuse(str(exc))
        if not self.json:
            self.say(*self.plan(branch, a.apply))
        if a.plan_only:
            if self.json:
                head = {"version": RESULT_SCHEMA_VERSION, "kind": "fix", "status": "planned"}
                self.report({**head, "exit_code": 0, "error": "", "branch": branch})
            return 0
        buf = io.StringIO()
        code = ladder_cli.run_ladder(cwd, "", output="json", out=buf, apply=a.apply, **how)
        self.end(json.loads(buf.getvalue()))
        return code

    def given(self, a: Any, words: str, cwd: Path, root: Path) -> dict[str, Any]:
        """The task without its check."""
        places = [place(f, cwd, root) for f in a.file]
        task: dict[str, Any] = {
            "id": TASK,
            "title": one_line(words, 100),
            "instruction": _COMPLAINT.format(
                words="\n".join(f"> {x}".rstrip() for x in words.splitlines())
            ),
            "reproduce": not a.no_reproduce,
        }
        if places:
            task["files"] = list(dict.fromkeys(f["file"] for f in places))
        if focus := [f for f in places if len(f) > 1]:
            task["focus"] = focus
        if a.may_change_tests:
            task["may_change_tests"] = True
        return task

    def tasks(self) -> list[Task]:
        return read_tasks([self.task], 1)

    def not_ready(self, cwd: Path, how: dict[str, Any]) -> int:
        """The preflight: 0, or its exit code when something would stop the run (then its
        result is written)."""
        buf = io.StringIO()
        if not (code := run_preflight(cwd, output="json", out=buf, **how)):
            return 0
        got = json.loads(buf.getvalue())
        if self.json or "items" not in got:
            self.end(got)
            return code
        self.say(*(shown(Item(**i)) for i in got["items"]))
        if any("--allow" in i["detail"] for i in got["items"]):
            self.say(
                "There is no --allow here: write the rule into .llm-gate/permissions.yaml, "
                "without the --allow (docs/CODING-AGENT.md, section 3)."
            )
        return code

    def plan(self, branch: str, apply: bool) -> list[str]:
        assert self.task is not None
        t = self.task
        out = ["The task for the ladder:", ""]
        out += [f"  {x}".rstrip() for x in t["instruction"].splitlines()]
        out.append("")
        if "files" in t:
            at = [f"{f['file']}, {f.get('symbol') or f['lines']}" for f in t.get("focus", [])]
            rest = [f for f in t["files"] if all(f != x["file"] for x in t.get("focus", []))]
            out.append(f"  where:  {'; '.join([*at, *rest])}")
        out.append(
            "  proof:  a new test that fails on the code as it is now"
            if t["reproduce"]
            else "  proof:  no new test is asked for (--no-reproduce)"
        )
        if t.get("may_change_tests"):
            out.append("  tests:  it may change existing ones (--may-change-tests)")
        judge = "a new test" if t["reproduce"] else "the project's checks"
        judge = "another command" if "check" in t else judge
        for r in self.tried:
            c, why = f"`{r['command']}`", f" ({r['why']})" if r["why"] else ""
            if r["used"]:
                now = {"red": f"red now{why}", "green": "it passes now, so nothing would be done"}
                out.append(f"  check:  {c}, {now.get(r['status'], 'it cannot run' + why)}")
            elif r["status"] == "green":
                out.append(f"  note:   {c} passes now; the fix will be judged by {judge}")
            else:
                out.append(f"  note:   {c} is not used as the check: it cannot run{why}")
        out.append(f"  branch: {branch}")
        if apply:
            out.append("  apply:  also to your working tree, when the checks pass (--apply)")
        return out


# -- the end, for a person ---------------------------------------------------------------------


def ending(r: dict[str, Any]) -> list[str]:
    """A result of the ladder as one paragraph, and the commands to look at the change and to
    take it."""
    t: dict[str, Any] = next((t for t in r["tasks"] if t["id"] == TASK), {})
    good, waits = r["status"] in ("ok", "unreviewed"), r["status"] == "owner_review"
    text = []
    if waits:
        files = ", ".join(t["owner_review"])
        text.append(f"A change is there, and only you may accept it: it touches {files}.")
    elif good:
        shows = t["proof"]["status"] == "proved" if "proof" in t else bool(t.get("check"))
        text.append("Mended." if shows else "Changed; no test shows that the fault is gone.")
    else:
        text += _not_mended(r, t)
    if good or waits:
        text += _shown_by(t)
        files = t["files_changed"] if waits else r["files_changed"]
        plus, minus = _lines(Path(r["project"]), t["diff"] if waits else r["diff"])
        names = ", ".join(f["path"] for f in files)
        n = f"{len(files)} file{'s' * (len(files) != 1)}"
        text.append(f"Changed: {n} (+{plus} -{minus}): {names}.")
    if r["status"] == "unreviewed":
        text.append(f"Look at it before you take it: {r['stop_reason']}.")
        text += [f"The objection: {one_line(x, 400)}" for x in r["review"].get("objections", [])]
    out = [" ".join(text), *_branch(r, t, good=good, waits=waits)]
    return out + [f"  note:   {one_line(n, 400)}" for n in r["notices"]]


def _shown_by(t: dict[str, Any]) -> list[str]:
    out = []
    proof, check = t.get("proof") or {}, t.get("check")
    if proof.get("status") == "proved":
        tests = ", ".join(proof["tests"] or proof["new_tests"])
        out.append(f"The proof: {tests} fails on the old code and passes now.")
    elif proof:
        out.append(f"Whether its new test fails on the old code is not known: {proof['error']}.")
    if check:
        out.append(f"`{check['command']}` was {check['before']} and is {check['after']}.")
    return out


def _not_mended(r: dict[str, Any], t: dict[str, Any]) -> list[str]:
    cls = str(t.get("no_change_class", ""))
    kind = (r["chain_end"]["cut"] or {}).get("kind", "")
    advice = _TRY.get(cls, "")
    if r["status"] == "interrupted":
        return ["Stopped before the end; nothing was mended."]
    if kind == BASELINE_FAILED:
        red = ", ".join(c["name"] for c in r["baseline"] if c["status"] != "pass")
        why = f"checks of the project fail before any work: {red}"
        advice = "mend them first, or, when that is the fault, give the command with --check"
        if r["chain_end"]["cut"].get("where") == "task":
            why, advice = one_line(r["error"], 600), ""
    elif cls == "blocked_by_test":
        tests = "; ".join(f"{b['file']}::{b['test']} ({b['why']})" for b in t["blocked_by"])
        why = f"an existing test stands in the way, and the project protects it: {tests}"
        advice = "read that test; when it is wrong, --may-change-tests lets the fix change it"
    elif cls == "already_green":
        why = f"`{t['check']['command']}` passes already, so nothing was done: either it "
        why += "is mended, or that command does not really run here"
    elif cls == "generator_failed":
        why = f"{NO_CHANGE_CLASS[cls]}: {one_line(t['error'], 800)}"
    elif cls:
        why = _WHY.get(cls, NO_CHANGE_CLASS.get(cls, cls))
    elif still := [c["name"] for c in t.get("checks", []) if c["status"] != "pass"]:
        why = f"with its change these checks still fail: {', '.join(still)}"
        advice = "the place with --file, or a smaller complaint"
    else:
        why = one_line(r["error"], 600)
    out = [f"Not mended: {why.rstrip('.')}."]
    if cls and (said := one_line(str(t.get("final", "")), 300)):
        out.append(f"Its last words: “{said}”")
    return out + ([f"Try: {advice}."] if advice else [])


def _branch(r: dict[str, Any], t: dict[str, Any], *, good: bool, waits: bool) -> list[str]:
    b = (t.get("owner_branch") if waits else r["branch"]) or {}
    out = ["  It is applied to your working tree."] if r["applied"] else []
    if why := r.get("apply_error"):
        out.append(f"  It was not applied to your working tree: {one_line(why, 400)}")
    if not b.get("written"):
        no = b.get("error")
        return out + ([f"  There is no branch: {one_line(no, 400)}"] if no else [])
    name = shlex.quote(b["name"])
    # What was not committed is the first commit of the branch, and is in the files here already.
    dirty = b["includes_uncommitted"]
    since = f"{b['commits'][0]['commit'][:12]}~1" if dirty else b["base"][:12]
    out += [f"  branch: {b['name']}", f"  look:   git diff {since} {name}"]
    if (good or waits) and not r["applied"]:
        apply = f"git diff --binary {since} {name} | git apply"
        out.append(f"  take:   {apply if dirty else f'git merge {name}'}")
    return out


def _lines(project: Path, diff: str) -> tuple[int, int]:
    """The lines that a diff adds and removes; a binary file has none."""
    got = run_git(project, ["apply", "--numstat", "-"], stdin=diff.encode("utf-8")).stdout
    rows = [x.split(b"\t", 2) for x in got.splitlines()]
    plus, minus = (sum(int(x[i]) for x in rows if x[i].isdigit()) for i in (0, 1))
    return plus, minus


__all__ = ["ending", "main", "parser", "quoted_commands"]

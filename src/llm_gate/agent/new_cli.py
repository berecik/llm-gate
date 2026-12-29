# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate new DIR``: a new project after a conversation (docs/NEW-PROJECT.md)."""

from __future__ import annotations

import argparse
import copy
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from difflib import SequenceMatcher
from functools import partial
from itertools import accumulate
from pathlib import Path
from typing import Any, TextIO

from llm_gate.agent import recipes as rec
from llm_gate.agent import setup_env
from llm_gate.agent.cascade import (
    CASCADE_EXIT,
    CascadeConfig,
    LocalWorker,
    classify_project,
    cloud_allowed,
    config_from,
    configured_class,
    file_class,
    served_models,
)
from llm_gate.agent.client import GateAway
from llm_gate.agent.contained import LEVELS
from llm_gate.agent.generate import (
    NEW_SCHEMA,
    REPAIRS,
    RESULT_VERSION,
    GenerateResult,
    NewConfig,
    read_state,
    stages_done,
    state_file,
    write_state,
)
from llm_gate.agent.headless import ResultParser, SetupError, load_settings, wants_json
from llm_gate.agent.interview import NO_PREFERENCE, Interview, InterviewError
from llm_gate.agent.ladder import LadderConfig
from llm_gate.agent.newjudge import NewGenerator
from llm_gate.agent.procgroup import orderly_stop
from llm_gate.agent.repl import TermEvents
from llm_gate.agent.settings import Settings, user_permissions_file
from llm_gate.agent.setup_run import PROBED, missing_programs, refusal, sandbox_problem, step_key
from llm_gate.agent.spec import (
    PRIVACY,
    SPEC_FILE,
    ProjectSpec,
    SetupStep,
    SpecError,
    load_spec,
    missing,
)
from llm_gate.agent.specwords import misplaced, routed
from llm_gate.agent.toolchain import closed_sdk, missing_toolchain
from llm_gate.agent.topics import INTERVIEWS
from llm_gate.agent.webtext import one_line, printable
from llm_gate.agent.workspace import WorkspaceError

PRIVATE_COST = (
    "no planning or review by Claude: local models only, and the result ends `unreviewed` by design"
)
HELP = "yes | edit | privacy CLASS | talk | quit"


class Usage(Exception):
    """The command cannot start; nothing was created."""


class Quit(Exception):
    """The person stopped before anything was created."""


class _Events(TermEvents):
    """Notices and searches of the interview; its JSON answers are not shown."""

    def text(self, piece: str) -> None:
        return


@dataclass
class Terminal:
    out: TextIO
    reader: Callable[[str], str] = input

    def say(self, text: str = "") -> None:
        # What a model wrote may not move the cursor over what the person approves.
        self.out.write(printable(text) + "\n")
        self.out.flush()

    def read(self, prompt: str) -> str:
        self.out.write(printable(prompt))
        self.out.flush()
        return self.reader("").strip()

    def choose(self, prompt: str) -> str:
        try:
            return self.read(prompt)
        except EOFError as exc:
            raise Quit from exc

    def ask(self, message: str, questions: list[str]) -> str | None:
        """One turn of the interview; ``None`` = decide the rest yourself."""
        self.say("\n" + message if message else "")
        for i, q in enumerate(questions, 1):
            self.say(f"  {i}. {q}")
        try:
            answer = self.read("(/done = decide the rest yourself, /quit) > ")
        except EOFError:
            return None
        if answer == "/quit":
            raise Quit
        return None if answer == "/done" else answer or NO_PREFERENCE


def parser() -> ResultParser:
    p = ResultParser(
        prog="llm-gate new",
        description="Make a new project after a conversation: a specification you confirm, "
        "then checks, features and documentation written by agents (docs/NEW-PROJECT.md).",
    )
    p.add_argument("dir", metavar="DIR", type=Path, help="the project's folder (new or empty)")
    src = p.add_mutually_exclusive_group()
    src.add_argument(
        "-p",
        dest="prompt",
        metavar="TEXT",
        help="what to build, without a conversation ('-' = standard input)",
    )
    src.add_argument(
        "--spec",
        type=Path,
        metavar="FILE",
        help="build from this specification, without a conversation",
    )
    src.add_argument("--resume", action="store_true", help="go on after the last finished stage")
    p.add_argument(
        "--spec-only", action="store_true", help="print the specification and create nothing"
    )
    p.add_argument(
        "--allow-setup",
        action="store_true",
        help="approve all setup commands (needed when nobody can be asked)",
    )
    p.add_argument(
        "--privacy", choices=PRIVACY, help="the project's privacy class (default: private)"
    )
    p.add_argument("--local-only", action="store_true", help="never ask Claude in this run")
    p.add_argument(
        "--interview",
        choices=INTERVIEWS,
        help="how far the conversation goes: what shapes the build and an offer of more "
        "(adaptive), all of it (thorough), or only what is missing (brief); default: new.interview",
    )
    p.add_argument(
        "--repair-tests",
        choices=REPAIRS,
        help="who may correct an acceptance test that contradicts the specification: nobody "
        "(off), a local model (local), or one whose change Claude approves (supervised); "
        "default: new.repair_tests",
    )
    p.add_argument(
        "--commands",
        choices=LEVELS,
        default="",
        help="what happens to worker commands that no rule allows: refused (rules), run in a "
        "sandbox (contained), or in one with all files and the network (open); default "
        "cascade.worker.commands",
    )
    p.add_argument("-m", "--model", default="", metavar="NAME", help="the fast local model")
    p.add_argument(
        "--deep-model", default=None, metavar="NAME", help="the deep local model ('' = none)"
    )
    p.add_argument("--output", choices=("text", "json"), default="text")
    return p


_SHOWN = 600  # characters of a value that was changed
_ANSWER = "Answer the question in a terminal (--resume with a keyboard)"


def _apart(old: Any, new: Any) -> tuple[str, str, int]:
    """Two values as a person can compare them: long ones from a little before the first
    difference on, with their lengths. And how many differences go on after what is shown."""
    a, b = json.dumps(old), json.dumps(new)
    if max(len(a), len(b)) <= _SHOWN:
        return a, b, 0
    first = next((i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), None)
    at = max(0, (min(len(a), len(b)) if first is None else first) - _SHOWN // 4)

    def part(x: str) -> str:
        cut = x[at : at + _SHOWN]
        dots = ("… " if at else "", " …" if at + _SHOWN < len(x) else "")
        return f"{dots[0]}{cut}{dots[1]} ({len(x)} characters, from {at + 1})"

    # By words: letter by letter takes too long for a long text.
    words = [re.findall(r"\w{1,20}|\W", x) for x in (a, b)]
    ends = [[0, *accumulate(len(w) for w in x)] for x in words]
    changes = SequenceMatcher(None, words[0], words[1], autojunk=False).get_opcodes()
    until = at + _SHOWN
    more = sum(
        tag != "equal" and max(ends[0][i], ends[1][j]) > until for tag, _, i, _, j in changes
    )
    return part(a), part(b), more


def _more(names: str, who: str) -> str:
    verb = "get" if who == "They" else "gets"
    return (
        f"{who} now {verb} more variables of your shell than you were told: {names} "
        f"({setup_env.SETTING})."
    )


def setup_line(cwd: str, command: str) -> str:
    return f"[{cwd}] {command}"


def approved_lines(keys: list[str]) -> list[str] | None:
    """The approved setup commands (:func:`.step_key`) for a person; ``None`` when an older
    llm-gate kept one without its folder."""
    try:
        return [setup_line(cwd, command) for cwd, command in map(json.loads, keys)]
    except (TypeError, ValueError):
        return None


@dataclass
class NewCommand:
    args: argparse.Namespace
    settings: Settings
    term: Terminal
    interactive: bool
    worker: LocalWorker
    session_dir: Path | None = None
    generator: dict[str, Any] | None = None  # more fields for Generator (tests)

    def __post_init__(self) -> None:
        a = self.args
        self.root = Path(os.path.realpath(os.path.expanduser(a.dir)))
        self.cfg = NewConfig.from_config(self.settings.raw.get("new"))
        if a.repair_tests:
            self.cfg.repair_tests = a.repair_tests
        if a.interview:
            self.cfg.interview = a.interview
        if why := self.cfg.setup.writable_problem(self.root):
            raise Usage(why)
        self.cascade_cfg: CascadeConfig = config_from(self.settings)
        if a.model:
            self.cascade_cfg.fast_model = a.model
        if a.deep_model is not None:
            self.cascade_cfg.deep_model = a.deep_model
        self.confirmed = bool(a.privacy)
        self.interview: Interview | None = None
        self.said: list[str] = []  # of the specification: the result has it among its notices
        self.whole = ""  # where the whole texts of what was changed are, old and new
        self.where: Path | None = None  # the folder of a run that goes on

    # -- the way through -----------------------------------------------------------------
    def run(self) -> GenerateResult | ProjectSpec:
        if self.args.resume:
            return self.resume()
        if not self.args.spec_only:
            self.check_place()
        spec = self.specification()
        if self.args.privacy:
            spec = replace(spec, privacy=self.args.privacy)
        elif not self.interactive and cloud_allowed(spec.privacy, self.cascade_cfg):
            self.term.say(
                f"The class {spec.privacy!r} of the file is not used without --privacy "
                f"{spec.privacy}: the project is private."
            )
            spec = replace(spec, privacy="private")
        spec = self.confirm(spec) if self.interactive else self.routed(spec)
        if self.args.spec_only:
            wrong = [f"the setup cannot run: {p}" for p in self.setup_problems(spec.setup)]
            for w in wrong:
                self.term.say(f"warning: {w}")
            self.said += wrong
            return spec
        spec, approved = self.approve(spec, [])
        return self.generate(spec, approved)

    def resume(self) -> GenerateResult:
        try:
            spec = load_spec((self.root / SPEC_FILE).read_text(encoding="utf-8"))
        except OSError as exc:
            raise Usage(f"nothing to resume in {self.root}: {exc}") from exc
        self.usable(spec)
        self.tools()
        before = spec
        if self.args.privacy:
            spec = replace(spec, privacy=self.args.privacy)
        state = read_state(self.root)
        approved = state["approved"]
        if "setup" not in stages_done(self.root):
            if (self.root / ".git").exists():
                self.where = self.root
            self.whole = f"{self.root / SPEC_FILE} and, as approved, {state_file(self.root)}"
            spec, approved = self.approve_again(spec, approved, approved_lines(approved))
        if spec != before:  # the class in the file counts too (cascade.file_class)
            (self.root / SPEC_FILE).write_text(spec.to_yaml(), encoding="utf-8")
        return self.generate(spec, approved)

    def check_place(self) -> None:
        if self.root.exists() and (not self.root.is_dir() or any(self.root.iterdir())):
            hint = "; --resume goes on with it" if (self.root / SPEC_FILE).is_file() else ""
            raise Usage(f"{self.root} is not an empty folder{hint}")
        self.tools()

    def tools(self) -> None:
        for name in ("git", "make"):
            if shutil.which(name) is None:
                raise Usage(f"{name} is not installed; every new project needs it")

    def usable(self, spec: ProjectSpec) -> None:
        if gaps := missing(spec):
            raise Usage("the specification is not complete: " + "; ".join(gaps))

    def routed(self, spec: ProjectSpec) -> ProjectSpec:
        """What no test of a feature can show is a constraint, whoever wrote it as a feature."""
        spec, notes = routed(spec)
        for n in notes:
            if n not in self.said:
                self.said.append(n)
                self.term.say(f"notice: {n}")
        return spec

    # -- the specification ---------------------------------------------------------------
    def specification(self) -> ProjectSpec:
        a = self.args
        if a.spec:
            try:
                spec = load_spec(a.spec.read_text(encoding="utf-8"))
            except OSError as exc:
                raise Usage(str(exc)) from exc
            self.usable(spec)
            return spec
        text = sys.stdin.read() if a.prompt == "-" else a.prompt or ""
        if self.interactive:
            text = self.term.choose("What do you want to build? > ")
        if not text.strip():
            raise Usage("say what to build")
        self.interview = Interview(
            self.settings,
            self.interview_models(),
            re.sub(r"[^a-z0-9._-]+", "-", self.root.name.lower()).strip("-._")[:60] or "project",
            self.term.ask if self.interactive else (lambda _m, _q: None),
            say=self.term.say,
            max_turns=self.cfg.max_turns,
            tools=tuple(t for t in PROBED if shutil.which(t, path=self.cfg.setup.path())),
            events=_Events(self.term.out),
            session_dir=self.session_dir,
            mode=self.cfg.interview,
            catalog=rec.load(None),
            lacking=lambda spec: missing_toolchain(
                " ".join(s.stack for s in spec.services), self.cfg.setup
            ),
            objections=lambda spec: [*self.command_problems(spec.setup), *misplaced(spec)],
            alone=not self.interactive,
            review=True,
            notes=self.said,
        )
        return self.interview.run(text)

    def interview_models(self) -> list[str]:
        """The deep local model, then the fast one; only what the gate serves."""
        c = self.cascade_cfg
        wanted = list(dict.fromkeys(m for m in (c.deep_model, c.fast_model) if m))
        served = served_models(self.settings, models=wanted)
        got = [m for m in wanted if served is None or m in served]
        if not got:
            raise Usage(f"the gate serves none of the local models {', '.join(wanted)}")
        if c.deep_model and got[0] != c.deep_model:
            self.term.say(f"{c.deep_model} is not served; the conversation uses {got[0]}.")
        return got

    # -- the person's word ---------------------------------------------------------------
    def privacy_lines(self, spec: ProjectSpec) -> list[str]:
        cfg = self.cascade_cfg
        own = configured_class(self.root, cfg)
        if own is None and cloud_allowed(spec.privacy, cfg):
            own = file_class(self.root, cfg)  # of a project this one is made in
        if own is not None:
            cls, why = own
            out = [f"Privacy: {cls} ({why} wins over this choice)"]
        else:
            cls = spec.privacy
            out = [f"Privacy: {cls}"]
            found, why = classify_project(self.root, cfg)
            if cloud_allowed(cls, cfg) and not cloud_allowed(found, cfg):
                out.append(f"  Note: without your choice it would be {found} ({why}).")
        if cloud_allowed(cls, cfg):
            out.append("  Claude may see this project's code (plans, fixes, reviews).")
        else:
            out.append(f"  {cls} costs: {PRIVATE_COST}.")
        return out

    def confirm(self, spec: ProjectSpec) -> ProjectSpec:
        show = True
        while True:
            if show:
                spec = self.routed(spec)
                self.term.say(f"\n{spec.to_yaml()}")
                self.term.say(f"Folder: {self.root}")
                self.term.say("\n".join(self.privacy_lines(spec)))
            show = True
            word, _, rest = self.term.choose(f"Is this right? [{HELP}] > ").partition(" ")
            word = word.lower()
            if word in ("y", "yes"):
                self.confirmed = True
                return spec
            if word in ("q", "quit", "/quit"):
                raise Quit
            if word in ("e", "edit"):
                spec = self.edit(spec)
            elif word in ("p", "privacy") and rest.strip() in PRIVACY:
                spec = replace(spec, privacy=rest.strip())
            elif word in ("t", "talk") and self.interview is not None:
                text = rest.strip() or self.term.choose("What should change? > ")
                self.interview.draft = spec.as_dict()
                spec = self.interview.more(text)
            else:
                self.term.say(f"Answer with one of: {HELP}. Classes: {', '.join(PRIVACY)}.")
                show = False

    def edit_setup(self, spec: ProjectSpec) -> ProjectSpec:
        """``edit`` at the question about the setup commands."""
        return self.edit(spec)

    def edit(self, spec: ProjectSpec) -> ProjectSpec:
        editor = os.environ.get("VISUAL") or os.environ.get("EDITOR") or "vi"
        with tempfile.TemporaryDirectory(prefix="llm-gate-new-") as td:
            p = Path(td) / "project.yaml"
            p.write_text(spec.to_yaml(), encoding="utf-8")
            while True:
                try:
                    subprocess.run([*shlex.split(editor), str(p)], check=True)
                    return self.read_edited(p.read_text(encoding="utf-8"))
                except (OSError, subprocess.CalledProcessError) as exc:
                    self.term.say(f"The editor did not work ({exc}); nothing is changed.")
                    return spec
                except SpecError as exc:
                    self.term.say(f"This cannot be used: {exc}")
                    if self.term.choose("Edit again? [yes | no] > ").lower() not in ("y", "yes"):
                        return spec

    def read_edited(self, text: str) -> ProjectSpec:
        new = load_spec(text)
        if gaps := missing(new):
            raise SpecError("; ".join(gaps))
        return new

    def setup_problems(self, steps: list[SetupStep]) -> list[str]:
        if not steps:
            return []
        return [x for x in (sandbox_problem(self.cfg.setup), *self.command_problems(steps)) if x]

    def command_problems(self, steps: list[SetupStep]) -> list[str]:
        """Those that other commands would not have."""
        out = []
        base, user = self.settings.permissions, user_permissions_file()
        for s in steps:
            if why := refusal(s.command, self.root, base, user, cwd=s.cwd):
                out.append(f"`{s.command}` is refused: {why}")
        out += [
            f"{n} is not found where setup commands run ({self.cfg.setup.path()}); "
            "see new.setup.tool_dirs"
            for n in missing_programs(steps, self.cfg.setup)
        ]
        return out

    def setup_notes(self, steps: list[SetupStep]) -> list[str]:
        """What the person should know before the commands run; nothing of it stops them."""
        setup = self.cfg.setup
        return [*setup.notices(), *closed_sdk(steps, setup)] if steps else []

    def passed(self) -> list[str]:
        """The names of the variables that commands get from the person's shell."""
        return list(self.cfg.setup.passed())

    def approve(self, spec: ProjectSpec, already: list[str]) -> tuple[ProjectSpec, list[str]]:
        """The setup commands, shown in full; only what the person approves runs."""
        while True:
            new = [s for s in spec.setup if step_key(s) not in already]
            problems = self.setup_problems(new)
            if new:
                self.term.say("\nSetup commands (they run code from the network):")
                for s in new:
                    why = one_line(s.why, 600)  # a model's; it may not look like our own lines
                    self.term.say(f"  [{s.cwd}] {s.command}" + (f"    # {why}" if why else ""))
                if names := ", ".join(self.passed()):
                    self.term.say(
                        f"They get these variables of your shell: {names} ({setup_env.SETTING})"
                    )
            for p in problems:
                self.term.say(f"  ! {p}")
            for n in self.setup_notes(new):
                self.term.say(f"  note: {n}")
            if problems and not self.interactive:
                raise Usage("the setup commands cannot run: " + "; ".join(problems))
            if not new:
                return spec, already
            if self.args.allow_setup and not problems:
                return spec, self.approved([*already, *map(step_key, new)])
            if not self.interactive:
                raise Usage("the setup commands need your approval: --allow-setup")
            options = "edit | quit" if problems else "all | one (by one) | edit | quit"
            word = self.term.choose(f"Run them? [{options}] > ").lower()
            if word in ("q", "quit", "/quit"):
                raise Quit
            if word in ("e", "edit"):
                spec = self.edit_setup(spec)
            elif word in ("a", "all") and not problems:
                return spec, self.approved([*already, *map(step_key, new)])
            elif word in ("o", "one") and not problems:
                return self.one_by_one(spec, already)

    def approve_again(
        self, spec: ProjectSpec, approved: list[str], had: list[str] | None
    ) -> tuple[ProjectSpec, list[str]]:
        """The setup commands of a run that goes on. A yes holds for the same command in the same
        folder, and --allow-setup gives none to another one. ``had``: those of the last run, as
        :func:`setup_line` has them; ``None`` = an older llm-gate kept no folders."""
        # What an older llm-gate kept has no folder, so it is no key and asked again.
        approved = [k for k in approved if k in {step_key(s) for s in spec.setup}]
        self.args.allow_setup = False
        shown = read_state(self.where or self.root)["pass_env"]
        more = ", ".join(setup_env.added(self.passed(), shown)) if approved else ""
        if more:
            approved = []  # a yes to a command that gets less
        if fresh := [s for s in spec.setup if step_key(s) not in approved]:
            now = [setup_line(s.cwd, s.command) for s in spec.setup]
            said = "" if had is None else self.compared({"commands": had}, {"commands": now})
            changed = bool(said)
            if more:
                said = f"{said} {_more(more, 'They')}".strip()
            if not self.interactive:
                new = ", ".join(setup_line(s.cwd, s.command) for s in fresh)
                said = said or "No approval of these commands in these folders is kept."
                raise Usage(
                    f"the setup commands need your approval, and --allow-setup gives none to what "
                    f"was not approved before: {new}. {said} {_ANSWER}"
                )
            if changed:
                self.term.say("\nThe setup commands were changed since you were asked.")
            if said:
                self.term.say(said if changed else f"\n{said}")
        return self.approve(spec, approved)

    def compared(self, old: Mapping[str, Any], new: Mapping[str, Any]) -> str:
        """What is another one, old and new."""
        out, more = [], 0
        for k in (k for k in new if old.get(k) != new[k]):
            was, now, rest = _apart(old.get(k), new[k])
            out.append(f"{k} was: {was}. {k} is: {now}.")
            more += rest
        if more:
            out.append(f"{more} more difference(s) follow. The whole texts: {self.whole}.")
        return " ".join(out)

    def approved(self, keys: list[str]) -> list[str]:
        """Hears of every yes to a setup command; a run that goes on keeps it at once."""
        if self.where:
            state = {"approved": keys, "pass_env": self.passed()}
            write_state(self.where, {**read_state(self.where), **state})
        return keys

    def one_by_one(self, spec: ProjectSpec, already: list[str]) -> tuple[ProjectSpec, list[str]]:
        kept, approved = [], list(already)
        for s in spec.setup:
            if step_key(s) not in approved:
                word = self.term.choose(f"  [{s.cwd}] {s.command}\n  [yes | no = leave it out] > ")
                if word.lower() not in ("y", "yes"):
                    continue
                approved = self.approved([*approved, step_key(s)])
            kept.append(s)
        return replace(spec, setup=kept), approved

    # -- building ------------------------------------------------------------------------
    def generate(self, spec: ProjectSpec, approved: list[str]) -> GenerateResult:
        generator = NewGenerator(
            self.root,
            spec,
            self.cfg,
            LadderConfig.from_config(self.settings.raw.get("ladder")),
            self.cascade_cfg,
            self.settings,
            worker=self.worker,
            approved=approved,
            confirmed=self.confirmed,
            local_only=self.args.local_only,
            say=self.term.say,
            recipes=rec.load(None).select(
                stack=" ".join(f"{s.stack} {s.role}" for s in spec.services)
            ),
            **(self.generator or {}),
        )
        generator.notices += self.said
        return generator.run()


def not_reviewed(r: dict[str, Any], cfg: CascadeConfig) -> list[str]:
    """What an ``unreviewed`` end means, and what the person can do about it."""
    p, at = r["privacy"], shlex.quote(r["project"])
    stages = [s for s in r["stages"] if s["status"] == "unreviewed"]
    names = ", ".join(s["name"] for s in stages)
    out = [f"Not reviewed: the work of the stages {names}. All checks pass; no reviewer read it."]
    local_class = not cloud_allowed(p["class"], cfg)
    if p["cloud_allowed"]:
        whys = dict.fromkeys(s["detail"] for s in stages if s["detail"])
        out.append(f"Claude was allowed, but the review did not happen: {'; '.join(whys)}")
    else:
        what = f"a {p['class']} project" if local_class else "a run with --local-only"
        out.append(
            f"That is the normal end of {what}: Claude does the reviews, and it never sees this "
            "code. Nothing went wrong."
        )
    out.append(f"You can read the changes yourself: git -C {at} log -p")
    open_class = next((c for c in PRIVACY if cloud_allowed(c, cfg)), "")
    if not local_class:
        out.append("Or ask for a review in Claude Code in that folder.")
    elif open_class:
        out.append(
            f"Or, if Claude may see this code: llm-gate new {at} --resume --privacy {open_class} "
            "changes the class; then ask for a review in Claude Code in that folder."
        )
    return out


def summary(r: dict[str, Any], say: Callable[[str], None], cfg: CascadeConfig) -> None:
    say(f"\n[new] {r['status']}: {r['project']} ({r['wall_s']:.0f} s)")
    p = r["privacy"]
    say(f"  privacy: {p['class']} ({p['source']}); {r['supervisor_calls']} supervisor call(s)")
    if r["status"] == "unreviewed":
        for line in not_reviewed(r, cfg):
            say(f"  {line}")
    for n in r["notices"]:
        say(f"  notice: {n}")
    if r["refused_installs"]:
        say("  agents wanted to install: " + "; ".join(r["refused_installs"]))
    if r["error"]:
        say(f"  error: {r['error']}")
        say(f"  go on with: {r['resume']}")


def main(
    argv: list[str] | None = None,
    *,
    out: TextIO | None = None,
    reader: Callable[[str], str] = input,
    settings: Settings | Callable[[], Settings] | None = None,
    worker: LocalWorker | None = None,
    session_dir: Path | None = None,
    generator: dict[str, Any] | None = None,
) -> int:
    """The command. A program that calls it (the benchmark, a test) may bring
    ``settings``: they hold for the conversation, the generator and every local
    agent. A function is asked again for each agent's round, as the
    configuration is without it. ``worker`` replaces the local agent as a whole,
    ``session_dir`` is where sessions are kept, ``generator`` has more fields
    for :class:`Generator`."""
    out = out or sys.stdout
    argv = list(sys.argv[1:] if argv is None else argv)
    p = parser()
    if wants_json(argv):
        p.report = lambda message: _usage(message, "json", out)
    args = p.parse_args(argv)
    # Standard output carries the result only, when something will read it.
    term = Terminal(sys.stderr if args.output == "json" or args.spec_only else out, reader)
    resume = f"llm-gate new {shlex.quote(str(args.dir))} --resume"
    headless = args.prompt is not None or args.spec is not None
    interactive = not headless and (reader is not input or sys.stdin.isatty())
    if not headless and not args.resume and not interactive:
        return _usage("nobody can answer here; use -p TEXT or --spec FILE", args.output, out)
    try:
        fresh: Callable[[], Settings]
        if settings is None:
            fresh = load_settings
        elif isinstance(settings, Settings):
            fresh = partial(copy.deepcopy, settings)  # a run changes its own copy
        else:
            fresh = settings
        s = fresh()
        worker = worker or LocalWorker(
            fresh, session_dir=session_dir, stop_on_interrupt=True, commands=args.commands
        )
        command = NewCommand(args, s, term, interactive, worker, session_dir, generator)
        with orderly_stop():
            got = command.run()
    except (Usage, SpecError, InterviewError, SetupError, WorkspaceError, ValueError) as exc:
        return _usage(str(exc), args.output, out)
    except GateAway as exc:
        return _usage(str(exc), args.output, out, "failed")
    except Quit:
        term.say("Nothing was created." if not args.resume else "Nothing was changed.")
        return CASCADE_EXIT["failed"]
    except KeyboardInterrupt as exc:
        begun = (Path(args.dir).expanduser() / SPEC_FILE).is_file()
        term.say("\ninterrupted" + (f"; go on with: {resume}" if begun else ""))
        if args.output == "json":
            _usage(str(exc) or "stopped by a signal", args.output, out, "interrupted")
        return 130
    if isinstance(got, ProjectSpec):
        if args.output == "json":
            data = {**got.as_dict(), **({"warnings": command.said} if command.said else {})}
            _put(out, json.dumps(data, ensure_ascii=False, indent=2) + "\n")
        else:
            _put(out, got.to_yaml())
        return 0
    got.data["resume"] = resume if got.data["error"] else ""
    if args.output == "json":
        _put(out, json.dumps(got.data, ensure_ascii=False, indent=2) + "\n")
    else:
        summary(got.data, term.say, command.cascade_cfg)
    out.flush()
    return got.exit_code


def _put(out: TextIO, text: str) -> None:
    """A result as it is, for a file or a program; what a terminal shows may not steer it."""
    out.write(printable(text) if out.isatty() else text)


def _usage(
    message: str,
    output: str,
    out: TextIO,
    reason: str = "usage",
    *,
    kind: str = "new",
    more: Mapping[str, Any] | None = None,
) -> int:
    code = CASCADE_EXIT[reason]
    if output == "json":
        row = {
            "version": RESULT_VERSION,
            "schema": NEW_SCHEMA,
            "kind": kind,
            "status": "error" if reason == "usage" else reason,
            "stop_reason": reason,
            "exit_code": code,
            "error": message,
            **(more or {}),
        }
        out.write(json.dumps(row) + "\n")
    else:
        print(printable(f"llm-gate {kind}: {message}"), file=sys.stderr)
    return code


__all__ = ["NewCommand", "Terminal", "main", "parser"]

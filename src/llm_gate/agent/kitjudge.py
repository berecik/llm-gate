# SPDX-License-Identifier: AGPL-3.0-or-later
"""The judge that llm-gate writes for the most part, one small test file after the other
(docs/NEW-PROJECT.md §4 and §9). ``llm-gate add`` has one place for it, that of its module;
``llm-gate new`` has one for each service. What a file belongs to is known by its name:
:meth:`KitJudge.kit_of`, :meth:`KitJudge.place_of`, :meth:`KitJudge.folders_of`.
"""

from __future__ import annotations

import re
import tempfile
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any

from llm_gate.agent import plainfile
from llm_gate.agent.cascade import served_models
from llm_gate.agent.checks import _MAKE_TARGET, Check
from llm_gate.agent.generate import (
    _USABLE,
    Generator,
    Place,
    Stage,
    StageError,
    _end_of,
    count_tests,
    installed,
    not_there,
    state_file,
    tests_naming,
    unnamed_features,
)
from llm_gate.agent.gitrun import run_git
from llm_gate.agent.judgekit import (
    _JS_KINDS,
    Kit,
    Limits,
    Names,
    database_problem,
    file_problems,
    how_it_fails,
    importable,
    own_database,
    run_problem,
    slug,
    too_long,
    type_problems,
    without_target,
)
from llm_gate.agent.judgereview import Findings, assertions, read_review, review_text
from llm_gate.agent.kitonly import Fault, faults_text
from llm_gate.agent.pagenames import NAMES_FILE
from llm_gate.agent.pagewide import Wide, too_wide_words, wide_queries
from llm_gate.agent.selecttext import all_options_read
from llm_gate.agent.spec import Feature, Service
from llm_gate.agent.webtext import one_line
from llm_gate.agent.workspace import Diff, git
from llm_gate.knowledge.secrets import redact

#: Seconds for the tests of one feature, which fail fast.
_ONE_TEST_S = 300.0
#: Of a contract, for the second look at a test.
_CONTRACT_CHARS = 20_000
#: So much over ``judge_test_lines`` a test may be, when its writer could not shorten it.
_SPARE = 1.25
#: So often a page test is written in all that no page can pass, while its faults change.
_KIT_TRIES = 3


class NoReply(StageError):
    """The writer of a test answered nothing, also when it was asked once more."""


def closed_paths(names: Iterable[str], opened: Iterable[str]) -> tuple[str, ...]:
    """Globs for everything but ``opened`` (files, and folders with a ``/`` at the end), as
    few as they can be. They are the early refusal; what a new folder beside them holds is
    found when the change is looked at (:meth:`.Generator.outside`)."""
    names, opened = list(names), list(opened)
    folders = {o.rstrip("/") for o in opened if o.endswith("/")}
    folders |= {o for o in opened if any(n.startswith(f"{o}/") for n in names)}
    files = {o for o in opened if not o.endswith("/")} - folders

    def walk(head: str, below: list[str]) -> list[str]:
        if any(f.startswith(head) and "/" not in f[len(head) :] for f in files):
            out = [head + n for n in below if "/" not in n and head + n not in files]
        else:
            out = [f"{head}*"]
        for sub in sorted({n.split("/")[0] for n in below if "/" in n}):
            full = head + sub
            if full in folders:
                continue
            if any(o.startswith(f"{full}/") for o in files | folders):
                inner = [n.removeprefix(f"{sub}/") for n in below if n.startswith(f"{sub}/")]
                out += walk(f"{full}/", inner)
            else:
                out.append(f"{full}/**")
        return out

    return tuple(walk("", names))


def _wrongs(problem: str) -> set[str]:
    """What is wrong, without the lines where: those change with each try."""
    head, _, rest = problem.partition("\n")
    rows = [x for x in rest.split("\n") if x.startswith("- ")] if head.endswith(":") else []
    return {re.sub(r"\bline \d+", "line", x) for x in rows or [head]}


def in_short(problem: str) -> str:
    """The reason in one line. Where the first line only says that there are some (``… breaks
    the rules:``), with those that follow it."""
    head, _, rest = redact(problem).partition("\n")
    if head.endswith(":"):
        head = f"{head} {rest}"
    return one_line(head, 300)


@dataclass(frozen=True)
class TestPart:
    """One test file of the judge, for a model of its own."""

    __test__ = False  # not a test of ours

    feature: Feature
    file: str
    live: bool = False  # against the real service

    @property
    def name(self) -> str:
        return f"feature {self.feature.id}" + (", live" if self.live else "")


class KitJudge(Generator):
    """A generator whose acceptance tests are one file for each feature, in the form of a
    :class:`.Kit`."""

    what = "a new module"  # what the tests are for, in the words of their task

    def __post_init__(self) -> None:
        super().__post_init__()
        self.dropped: dict[str, str] = {}  # test files that were not good enough: why
        self.red_by: dict[str, str] = {}  # test files that are good: why they fail now
        self.served: list[str] | None = None  # the local models, once a review needed one
        self.review_private = False  # a reviewer has private weights: what it said stays here

    # -- what a file of the judge belongs to ---------------------------------------------
    def kit_of(self, name: str) -> Kit | None:
        """The templates for the test file ``name``; None = a model chose its runner."""
        raise NotImplementedError

    def place_of(self, name: str) -> Place:
        return self.place

    def folders_of(self, name: str) -> tuple[str, list[str]]:
        """The folder of what is tested, and those of the project's other services."""
        raise NotImplementedError

    def tested(self, part: TestPart) -> Service:
        """The service that ``part`` looks at."""
        return self.spec.services[0]

    def all_parts(self) -> list[TestPart]:
        """Every test file that llm-gate asks for."""
        raise NotImplementedError

    def rows_of(self, part: TestPart) -> list[str]:
        """What is tested in a few lines, for whoever writes or reads a test."""
        raise NotImplementedError

    def about_of(self, part: TestPart) -> str:
        return self.asked_of(part.feature)

    def example_of(self, part: TestPart) -> str:
        kit = self.kit_of(part.file)
        return kit.example if kit else ""

    def facts_of(self, part: TestPart) -> str:
        return self.facts()

    def past_kit(self, name: str, text: str) -> list[Fault] | None:
        """What is wrong with a test of a page that is to find things only through the test kit of
        the page (:mod:`.kitonly`); ``None`` = there is no such kit for the file ``name``."""
        return None

    def better_test(self, name: str, text: str) -> tuple[str, list[str]]:
        """A new test with what llm-gate can mend itself, and what that was."""
        return text, []

    def no_page_passes(self, part: TestPart, problem: str) -> bool:
        """Is it a test of a page with a test kit that uses the kit wrongly?"""
        past = self.past_kit(part.file, plainfile.text(self.root, part.file))
        return past is not None and (
            any(f.never for f in past) or "a test fails by a mistake of its own" in problem
        )

    def seen_as(self) -> Path:
        """The project whose privacy class counts, for a worker in an empty folder."""
        return self.root

    def live_dropped(self, why: str) -> None:
        """The test against a real service was not good enough."""

    def own_file(self, name: str) -> Path:
        """Where llm-gate itself writes the file ``name``, through no link."""
        p = self.root / name
        if p.is_symlink() or not p.resolve().is_relative_to(self.root):
            raise StageError(f"llm-gate does not write {name}: it is a link or outside")
        return p

    # -- the tests, one after the other --------------------------------------------------
    def write_parts(self, parts: list[TestPart], stage: Stage) -> None:
        """Each file is looked at when it is written, so the work of one that fails is no
        loss for the others, and ``--resume`` keeps those that are good."""
        for n, part in enumerate(parts):
            left = ", ".join(p.name for p in parts[n:])
            problem = ""
            if plainfile.is_file(self.root, part.file):
                problem = self.test_problem(part)
                if not problem:
                    self.say(f"      judge: {part.name} … test is there, {self.fails(part)}")
                    continue
            self.write_test(part, stage, problem, left)

    def parts_missing(self) -> list[str]:
        """The features whose test file is not there. A live test is more evidence, not a
        condition."""
        out = []
        for part in self.all_parts():
            if part.live or plainfile.is_file(self.root, part.file):
                continue
            why = self.dropped.get(part.file) or f"{part.file} is not there"
            if found := tests_naming(self.root, self.spec, part.feature.id):
                why += f" (a test that names {part.feature.id} is in {', '.join(found)})"
            out.append(f"{part.name} has no acceptance test: {why}")
        return out

    def write_missing(self, files: Mapping[str, str]) -> None:
        for name, text in files.items():
            p = self.own_file(name)
            if not p.exists():
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(text, encoding="utf-8")

    def drop_extra(self, kit: Kit, place: Place, parts: list[TestPart]) -> None:
        """One test file for each feature, no more: `make acceptance` would run the others
        too, and the builders would have to fulfil what nobody asked for."""
        known = {p.file for p in parts} | {
            kit.test_file(f"{f.id}_live") for f in self.spec.features
        }
        folder = self.root / place.tests
        for p in sorted(folder.glob(PurePosixPath(kit.pattern.format(id="*", slug="*")).name)):
            name = p.relative_to(self.root).as_posix()
            if name not in known:
                self.drop_test(name, f"{name} is for no feature of the specification")

    def review(self, part: TestPart, stage: Stage, deadline: float) -> Findings | None:
        """What a second local model finds in a test (:mod:`.judgereview`). It sees the
        specification of the feature and the file, has no tools, and works in an empty
        folder. ``None`` = there is no usable answer, which is a notice and stops nothing."""
        c = self.cascade_cfg
        test = plainfile.text(self.root, part.file)
        spec = self.review_spec(part)
        row: dict[str, Any] = {"file": part.file, "model": "", "found": [], "error": ""}
        stage.reviews.append(row)
        if self.served is None:
            wanted = [m for m in (c.deep_model, c.fast_model) if m]
            self.served = served_models(self.settings, models=wanted) or wanted
        worker = replace(
            self.ruled(),
            allow=(),
            deny=("read:**", "write:**", "bash:*", "web:*"),
            knowledge_private=False,
            memory=False,
            project=self.seen_as(),
            privacy=self.privacy[0],
            idle_steps=0,
            rules=None,
            links={},
        )
        problem = "no local model answers"
        prompt = first = review_text(part.file, test, spec)
        for model in dict.fromkeys(m for m in (c.deep_model, c.fast_model) if m in self.served):
            session, prompt = None, first
            for _ in range(2):
                left = min(deadline, self.stage_deadline, self.deadline) - time.monotonic()
                if left <= 1:
                    row["error"] = "its time was used up"
                    break
                with tempfile.TemporaryDirectory(prefix="llm-gate-review-") as empty:
                    wr = worker.run(
                        Path(empty), prompt, model, resume=session, max_steps=2, max_time=left
                    )
                stage.tokens["prompt"] += wr.tokens_in
                stage.tokens["completion"] += wr.tokens_out
                stage.tokens["total"] += wr.tokens_in + wr.tokens_out
                row["model"], session = wr.model, wr.session or None
                if wr.unavailable:
                    problem = wr.error or wr.stop_reason
                    break
                self.review_private |= wr.private_weights
                try:
                    found = read_review(wr.final, test, spec)
                except ValueError as exc:
                    problem = f"its answer is no review: {exc}"
                    prompt = f"That is not usable: {exc}. Answer with the JSON object only."
                    continue
                row["found"] = self.clean(found.lines())
                return found
            if row["error"] or not wr.unavailable:
                break
        row["error"] = row["error"] or self.clean(problem)[:300]
        self.notices.append(f"{part.file} was not compared with the specification: {row['error']}")
        return None

    def review_spec(self, part: TestPart) -> str:
        """All that a test may go by: what its writer was told of the feature, and the text of
        the contracts that the writer could read."""
        kit = self.kit_of(part.file)
        assert kit is not None
        out = [chr(10).join(self.rows_of(part)), self.asked_of(part.feature)]
        out.append(f"A test reaches the module so: {kit.start}. {kit.notes}")
        for c in self.spec.contracts:
            if plainfile.is_file(self.root, c.path):
                text = plainfile.text(self.root, c.path)[:_CONTRACT_CHARS]
                out.append(f"The interface of {c.provider}, {c.path}:\n{text}")
        return "\n\n".join(out)

    def hold_to_spec(self, part: TestPart, stage: Stage) -> None:
        """A second look at a new test. What it finds goes back to the writer once, and once
        more when a contradiction is still there: no program could pass that test. What is
        found then too is said to the person, and the test stays: the reviewer may be wrong."""
        if part.live or not self.cfg.judge_review:
            return
        deadline = time.monotonic() + self.cfg.judge_review_s
        found = self.review(part, stage, deadline)
        if not found:
            return
        p, why = self.root / part.file, ""
        for again in (False, True):
            if again and not found.against:
                break
            self.say(f"      judge: {part.name} … goes back: {in_short(found.lines()[0])}")
            before, red_by = plainfile.read_bytes(self.root, part.file), self.red_by[part.file]
            spent = time.monotonic()
            why = self.mended(part, stage, found, again=again, refused=why)
            deadline += time.monotonic() - spent  # the writer's time is not the reviewer's
            if why:
                if p.is_symlink():  # nothing is written through a link
                    p.unlink()
                p.write_bytes(before)
                self.red_by[part.file] = red_by
            elif plainfile.read_bytes(self.root, part.file) != before:
                found = self.review(part, stage, deadline)
                if not found:
                    return
        left = "\n".join(f"- {x}" for x in self.clean(found.lines()))
        self.notices.append(
            f"{part.file} may ask for more than the specification says; read it. "
            + (f"Its rewrite was not taken ({in_short(why)}). " if why else "")
            + f"A second model found:\n{left}"
        )

    def mended(
        self, part: TestPart, stage: Stage, found: Findings, *, again: bool, refused: str = ""
    ) -> str:
        """Let the writer correct its test. Why the new one is not taken; ``""`` = it is.
        ``again``: a contradiction was there after the first time too. ``refused``: why the
        rewrite before this one was not taken."""
        if min(self.stage_deadline, self.deadline) <= time.monotonic():
            return "the time of the judge stage is used up"
        listed = "\n".join(f"- {x}" for x in found.lines())
        problem = (
            f"A reviewer compared {part.file} with the specification:\n{listed}\n"
            "Read the file. Take out or correct what the specification does not demand and what "
            "contradicts itself, and keep every other assertion as it is. Where the reviewer is "
            "wrong, change nothing."
        )
        if again:
            problem += (
                " It was asked for once already, and a contradiction is still there: write the "
                "tests on those lines anew, from what the specification says."
            )
        if refused:
            problem += f"\nYour last rewrite of it was not taken: {refused[:1500]}"
        old = plainfile.text(self.root, part.file)
        had = assertions(old)
        try:
            job = self.test_job(part, problem)
            self.ask_writer(job, part, stage, local_only=self.review_private)
        except StageError as exc:
            return str(exc)
        if why := self.test_problem(part):
            return why
        new = plainfile.text(self.root, part.file)
        if not again and (why := self.asks_whole_page(part.file, new, old)):
            return why
        lost = had - assertions(new)
        if lost > found.may_go:
            return f"it lost {lost} assertions, and {found.may_go} were in question"
        return ""

    def only(self, *names: str) -> tuple[str, ...]:
        """Rules for a worker that may write these files alone."""
        out = git(self.root, "ls-files", "-coz", "--exclude-standard").stdout.split("\0")
        return tuple(f"write:{c}" for c in closed_paths([n for n in out if n], names))

    def try_scripts(self, kit: Kit, place: Place) -> None:
        """The module's own scripts (lint, types, build) belong to its check. One that is red
        before anything is built is left out and named: the gate would never open."""
        p, text = self.root / place.makefile, kit.makefile
        for name in kit.scripts:
            check = Check(name, f"{place.make} {name}", place.check.timeout_s)
            (r,) = self.checks([check])
            if not r.ok:
                text = without_target(text, name)
                note = (
                    f"the module's own script for `{name}` is not part of `{place.check.command}`: "
                    f"it fails before anything is built ({r.status}: {_end_of(self.clean(r.output))[-300:]})"
                )
                self.notices.append(note)
                self.say(
                    f"      judge: `{place.make} {name}` fails on the empty module and is left out"
                )
        p.write_text(text, encoding="utf-8")

    def write_test(self, part: TestPart, stage: Stage, problem: str, left: str) -> None:
        """One small task; what is wrong with its file goes back once, and once more to the
        writer of a page test that no page can pass, unless it makes the same faults again. Then
        the file is dropped, and the gate finds the feature without a test."""
        for n in range(_KIT_TRIES):
            if n > 1 and self.stage_deadline <= time.monotonic():
                break
            if part.live and self.stage_deadline <= time.monotonic() < self.deadline:
                problem = f"the time of the judge stage is used up\n{problem}".strip()
                break
            self.need_judge_time(left)
            # What recipes say is about building, but for `testing`, which is in the job; only
            # the live test starts something real.
            advice = self.advice() if part.live else ""
            job = self.test_job(part, problem) + advice
            try:
                self.ask_writer(job, part, stage, left="" if part.live else left)
            except NoReply as exc:
                problem = f"{exc}\n{problem}".strip()
                break
            before, problem = problem, self.test_problem(part, strict=not n)
            if not problem:
                self.say(f"      judge: {part.name} … test written, {self.fails(part)}")
                self.hold_to_spec(part, stage)
                return
            self.say(f"      judge: {part.name} … not good yet: {in_short(problem)}")
            repeated = _wrongs(before) <= _wrongs(problem)
            if n and (repeated or not self.no_page_passes(part, problem)):
                break
        self.drop_test(part.file, problem)
        if part.live:
            self.live_dropped(f"{in_short(problem)} (the feature has its own test, which counts)")

    def ask_writer(
        self, job: str, part: TestPart, stage: Stage, *, left: str = "", local_only: bool = False
    ) -> None:
        """One job for the file of ``part``, and what it made is taken. A worker that ends
        with an empty reply is no word about the test: the same job is given once more, and
        :class:`NoReply` says that this one ended so too. ``left``: what is not written yet,
        for the error when there is no time for that; without it the first one counts."""
        deny = self.only(part.file)
        for again in (False, True):
            if again:
                if left:
                    self.need_judge_time(left)
                elif min(self.stage_deadline, self.deadline) <= time.monotonic():
                    raise NoReply(
                        f"{part.file}: its writer answered nothing, and the time of the judge "
                        "stage is used up"
                    )
                self.say(f"      judge: {part.name} … its writer answered nothing; asked once more")
            res = self.cascade(
                job,
                stage,
                judged=False,
                task=part.name,
                deny=deny,
                local_only=local_only,
                limit_s=self.cfg.judge_feature_s,
            )
            if not self.no_reply(res):
                self.take_test(res, part, stage)
                return
        raise NoReply(f"{part.file}: its writer answered nothing, twice")

    @staticmethod
    def no_reply(res: Mapping[str, Any]) -> bool:
        """Did this cascade fail because its last worker ended with an empty reply? Not when
        something else stopped it after that."""
        status = res["rules_changed"].get("status", res["status"])
        cut = res["chain_end"]["cut"] or {}
        last = next((h["verdict"] for h in reversed(res["levels"]) if h["role"] == "worker"), "")
        stopped = cut.get("kind") in ("slot", "workspace")
        return status == "failed" and last == "empty_reply" and not stopped

    def fails(self, part: TestPart) -> str:
        return f"fails as it should ({self.red_by[part.file]})"

    def take_test(self, res: dict[str, Any], part: TestPart, stage: Stage) -> None:
        self.take_only(res, [part.file], part.name, stage, f"the tests of {part.name}")

    def take_only(
        self, res: dict[str, Any], files: list[str], name: str, stage: Stage, what: str
    ) -> None:
        """Of all that the worker changed its own files, and nothing else."""
        status = res["rules_changed"].get("status", res["status"])
        if status not in (*_USABLE, "no_change"):
            if not self.ran_out(res):
                raise StageError(f"{what} could not be written: {res['error']}")
            self.unfinished(res, stage, name)
        names = [f["path"] for f in res["files_changed"]]
        if other := [n for n in names if n not in files]:
            note = f"{name}: its worker also changed {', '.join(other[:5])}; that was not taken"
            self.notices += [note] if note not in self.notices else []
        if own := [n for n in names if n in files]:
            diff = res["diff"]
            whole = diff.patch if isinstance(diff, Diff) else diff
            args = ["apply", "--whitespace=nowarn", *(f"--include={n}" for n in own), "-"]
            r = run_git(self.root, args, stdin=whole.encode("utf-8"))
            if r.returncode != 0:
                raise StageError(f"{what} cannot be applied: {r.stderr.decode('utf-8', 'replace')}")

    def test_problem(self, part: TestPart, *, strict: bool = False) -> str:
        """Why the file of ``part`` is no good; ``""`` = it keeps the limits, runs and
        fails now. One that is a little too long (:data:`_SPARE`), and nothing else, is taken
        with a notice; not when ``strict``, for the first answer of its writer. So is one that
        asks the whole page for what is a part's, reads all options of a select as the chosen
        one, or goes past the test kit of its page: a feature without a test is worse."""
        of_select = all_options_read if part.file.endswith(_JS_KINDS) else lambda _: ""
        if not plainfile.is_file(self.root, part.file):
            return f"{part.file} was not written"
        text, done = self.better_test(part.file, plainfile.text(self.root, part.file))
        if done:
            self.own_file(part.file).write_text(text, encoding="utf-8")
            said = "; ".join(done)
            self.say(
                f"      judge: {part.name} … llm-gate mended what has one right answer: {said}"
            )
        found = self.limits_broken(part.file, text, part.feature.id)
        lines, most, long = len(text.splitlines()), self.cfg.judge_test_lines, ""
        if not strict and lines <= most * _SPARE and found == [too_long(lines, most)]:
            found, long = [], f"{part.file} has {lines} lines; {most} asked"
        if not found and unnamed_features(replace(self.spec, features=[part.feature]), text):
            found = [
                f"it does not name the feature: begin it with a comment `feature {part.feature.id}`"
            ]
        if part.live and not re.search(r"(?<![a-z])live(?![a-z])", text):
            found.append("the name of its test has no `live` in it")
        wide = self.asks_whole_page(part.file, text)
        if self.past_kit(part.file, text) is None:  # else that is said in the words of the kit
            wide = "; ".join(filter(None, (wide, of_select(text))))
        if wide and strict:
            found.append(wide)
        if found:
            return f"{part.file} breaks the rules:\n" + "\n".join(f"- {x}" for x in found)
        if found := self.types_broken(part):
            return f"{part.file} does not fit the types:\n" + "\n".join(f"- {x}" for x in found)
        (r,) = self.checks([Check(part.name, self.one_test(part.file), _ONE_TEST_S)])
        output = self.clean(r.output)
        if r.status not in ("pass", "fail"):
            return f"`{r.command}`: {r.status}\n{output[-1500:]}"
        kit = self.kit_of(part.file)
        if kit and kit.django:
            said = own_database(output) or database_problem(output)
            if said:  # the smoke test had it: this is the test's own doing, or bad luck
                return f"{part.file}: the test database did not answer this test: {said}"
        package = kit.package if kit else ""
        why = run_problem(r.output, *count_tests(r.output), package)
        if gone := not_there(r.output):
            why = f"a test file or the test runner is not there: {gone[0]}"
        self.red_by[part.file] = how_it_fails(r.output, package)
        if why:
            return f"{part.file}: {why}\n{output[-2500:]}"
        said = f"{part.file}: {wide}" if wide else ""
        self.notices += [x for x in (long, said) if x and x not in self.notices]
        return ""

    def asks_whole_page(self, name: str, text: str, before: str = "") -> str:
        """What to say of the queries in a page test that another feature can break
        (:mod:`.pagewide`), or that go past the test kit of the page. ``before``: only of those
        that this text did not have, and then also of what no page can pass, which else
        :meth:`limits_broken` says."""
        if not name.endswith(_JS_KINDS):
            return ""
        if (past := self.past_kit(name, text)) is not None:
            old = {(f.code, f.why) for f in self.past_kit(name, before) or ()} if before else set()
            new = [f for f in past if (f.code, f.why) not in old]
            return faults_text(f for f in new if before or not f.never)
        had = {w.query for w in wide_queries(before)}
        found: list[Wide] = [w for w in wide_queries(text) if w.query not in had]
        names = f"{PurePosixPath(name).parent}/kit/{NAMES_FILE}"
        there = names if plainfile.is_file(self.root, names) else ""
        return too_wide_words(found, there) if found else ""

    def types_broken(self, part: TestPart) -> list[str]:
        """By the module's own type checker, where the makefile has a target for that."""
        kit, place = self.kit_of(part.file), self.place_of(part.file)
        target = kit.types if kit else ""
        text = plainfile.text(self.root, place.makefile)
        if not target or target not in _MAKE_TARGET.findall(text):
            return []
        (r,) = self.checks([Check(target, f"{place.make} {target}", _ONE_TEST_S)])
        return type_problems(self.clean(r.output), part.file)[:10]

    def one_test(self, name: str) -> str:
        return f"{self.place_of(name).acceptance.command} ONLY={name}"

    def limits_broken(self, name: str, text: str, feature: str = "") -> list[str]:
        limits, names = Limits(self.cfg.judge_test_lines, self.cfg.judge_tests), Names()
        kit = self.kit_of(name)
        if name.endswith(".py"):
            here, others = self.folders_of(name)
            django, app = (kit.django, kit.package) if kit else ("", "")
            others = [x for x in others if x not in (".", django)]
            names = importable(
                self.root, here, others, django=django, package=app if django else ""
            )
            if kit is None:  # helpers beside the tests
                beside = importable(self.root, self.place_of(name).tests).own
                names = replace(names, own=names.own | beside, foreign=names.foreign - beside)
        own_path = kit is None
        found = file_problems(name, text, limits, names=names, feature=feature, own_path=own_path)
        never = [f for f in self.past_kit(name, text) or () if f.never]
        return found + ([faults_text(never)] if never else [])

    def drop_test(self, name: str, problem: str) -> None:
        """Take a file of the judge out, and keep it beside the state of the run."""
        self.dropped[name] = problem = self.clean(problem)
        p = self.root / name
        where = ""
        if plainfile.is_file(self.root, name):
            kept = state_file(self.root).with_name("dropped") / p.name
            kept.parent.mkdir(parents=True, exist_ok=True)
            kept.write_bytes(plainfile.read_bytes(self.root, name))
            where = f" (kept as {kept})"
        p.unlink(missing_ok=True)
        self.notices.append(f"dropped{where}: {_end_of(problem[:1000])}")
        self.say(f"      judge: {name} is dropped: {in_short(problem)}")

    def test_job(self, part: TestPart, problem: str) -> str:
        """The task of one file. It holds this feature and no other, so that a small model
        has one short thing to write."""
        kit, f = self.kit_of(part.file), part.feature
        assert kit is not None
        rows = self.rows_of(part)
        others = [p.file for p in self.all_parts() if p != part and self.kit_of(p.file) == kit]
        there = [n for n in others if plainfile.is_file(self.root, n)]
        if there:
            rows.append(
                f"- tests of other features are there ({', '.join(there)}): name commands, options "
                "and functions as they do"
            )
        about = self.about_of(part)
        example = self.example_of(part)
        wrong = ""
        if problem:
            wrong = f"\nThe file is there or was tried already, and this is wrong:\n{problem}\n"
        return f"""\
Write ONE file, {part.file}: the acceptance test of one feature of {self.what}. Change no other \
file. The module is not built yet, so the tests run and FAIL now; do not build anything.
{wrong}
{chr(10).join(rows)}

{about}

How:
- The test runner is {kit.name}. Run the file with `{self.one_test(part.file)}`.
- A test reaches the module so: {kit.start}. {kit.notes}
- Assert only what is written above or in the interfaces: a text, a number or a name that you \
make up is one that no builder can know. A result that comes later than its cause is waited for.
- The name of every test holds `{slug(f.id)}{"_live" if part.live else ""}`, and the first line of the file is a comment with \
`feature {f.id}`.{self.rules_text(kit.imports)}

A whole file for another feature, `hello`, as a pattern:
```
{example}```{self.testing([self.tested(part)])}

{self.facts_of(part)}

{installed([self.one_test(part.file)])}
When the file is written and its tests fail because the feature is missing, stop."""

    def rules_text(self, imports: str = Kit.imports) -> str:
        """The limits that :meth:`limits_broken` looks for, in words."""
        c = self.cfg
        return f"""

Rules, which llm-gate checks:
- At most {c.judge_test_lines} lines in a file and {c.judge_tests} tests in it. No long comments: \
a docstring has at most 5 lines.
- The tests run and FAIL now, because nothing is built. So no skip, no xfail, no todo, and no test \
that catches an exception to go on.
- {imports} No test runner of your own: no \
main function, no exit. An acceptance test does not import the code of another service; it talks \
to it over its interface.
- No network but 127.0.0.1. No test waits longer than 30 seconds."""

    def asked_of(self, f: Feature) -> str:
        lines = "\n".join(f"- {a}" for a in f.acceptance)
        return f"The feature {f.id}: {f.text}\nIt must be so:\n{lines}"


__all__ = ["KitJudge", "TestPart", "closed_paths", "in_short"]

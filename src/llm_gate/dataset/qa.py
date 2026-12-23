# SPDX-License-Identifier: AGPL-3.0-or-later
"""Explain and navigate: questions about a project, answered from retrieved code.

A **local** model writes the question and the answer from one passage of the
project. The example then has the harness's retrieval shape: the question, a
``search_knowledge`` call, passages (the right one among others), the answer. It
teaches answering from what was found, with exact paths, rather than reciting.

Every pair is checked against the project without a model: the answer names the
passage's file; every path in it exists; every identifier, and every number,
stands in the passage. The model is then asked once more whether the passage
supports the answer.
"""

from __future__ import annotations

import random
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from llm_gate.dataset import clean
from llm_gate.dataset.example import Example, Tally, calls_message, tool_call, tool_message
from llm_gate.dataset.localmodel import LocalModel, json_object
from llm_gate.dataset.settings import QaSettings
from llm_gate.dataset.sources import Project
from llm_gate.eval.agent import KNOWLEDGE_TOOL
from llm_gate.eval.mine import stable_fraction
from llm_gate.eval.run import QUESTION_SYSTEM
from llm_gate.knowledge.code_chunker import chunk_code

PASSAGE_CHARS = 1_400  # the harness cuts a passage at 1500
MIN_PASSAGE_CHARS = 350
DISTRACTORS = 3
ANGLES = (
    "how one specific behaviour works, step by step",
    "where something is implemented and what it is responsible for",
    "how the code treats one particular input, condition or error that it handles explicitly",
    "what a developer must know before changing this code",
    "which values, defaults or conditions decide the result",
)
WRITE = """Below is one passage from the software project `{project}`, file `{path}`.

<passage>
{text}
</passage>

Write ONE question a developer of this project might really ask, and its answer.
The question is about {angle}.
Rules:
- The person asking cannot see the passage. Name the feature, function or component in
  the question; never write "this code", "this function", "the passage" or "the snippet".
- The question must not contain the file path.
- The answer uses only facts from the passage, names the file as `{path}`, puts every
  identifier in backticks exactly as written, and is 2 to 5 sentences long.
- State what the code does. Never guess ("probably", "should"), and never say what the
  file or project does NOT contain: you see only one part of it.
- If the passage is too trivial for a useful question, answer {{"skip": true}}.
{language}
Reply with one JSON object only: {{"question": "...", "query": "3 to 8 search words",
"answer": "..."}}"""
CHECK = """Passage from `{path}`:

<passage>
{text}
</passage>

Question: {question}
Answer: {answer}

Is every statement of the answer supported by the passage, and does the answer really
answer the question? Reply with one word: yes or no."""

_TICKED = re.compile(r"`([^`\n]+)`")
_PATHLIKE = re.compile(r"(?<![\w/.-])(?:[\w.-]+/)+[\w.-]+\.\w{1,5}\b")
_VAGUE = re.compile(
    r"\b(?:this|the (?:given|above|provided|following)) (?:code|function|file|passage|snippet|"
    r"class|method|module|script|component)\b|\bpassage\b|\bsnippet\b",
    re.IGNORECASE,
)

_GUESS = re.compile(
    r"\b(?:probably|likely|presumably|perhaps|might|possibly|it seems|appears to|should not)\b|"
    r"\b(?:does|do|is|are|there is|there are) (?:not|no)\b[^.]{0,40}\b(?:validat|contain|includ|any )|"
    r"\bprawdopodobnie\b|\bbyć może\b|\bnie (?:zawiera|posiada|ma) (?:żadn|walidac)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Passage:
    path: str
    lang: str
    lines: str
    text: str


def passages(
    project: Project,
    files: Mapping[str, str],
    owned: Callable[[str, int, int], bool] = lambda *_: True,
) -> list[Passage]:
    """Passages big enough to ask about, whose lines the owner wrote."""
    out = []
    for rel, text in files.items():
        lang = clean.language(rel)
        if not clean.is_code(rel):
            continue
        for c in chunk_code(
            text,
            path=rel,
            source="dev",
            private=True,
            project=project.name,
            relpath=rel,
            lang=lang,
            max_chars=PASSAGE_CHARS - 150,
        ):
            if (
                c.symbol
                and MIN_PASSAGE_CHARS <= len(c.text) <= PASSAGE_CHARS
                and owned(rel, c.start, c.end)
            ):
                out.append(Passage(rel, lang, f"{c.start}-{c.end}", c.text))
    return out


def problems(question: str, answer: str, p: Passage, files: Mapping[str, str]) -> str:
    """Why a pair is not kept (``""`` = it passed every check)."""
    if not 20 <= len(question) <= 400 or not 60 <= len(answer) <= 1400:
        return "question or answer of an unusable length"
    if _VAGUE.search(question) or p.path in question:
        return "question refers to text the asker cannot see"
    if _GUESS.search(answer):
        return "answer guesses, or claims that something is absent"
    if p.path not in answer:
        return "answer does not name the file"
    for path in _PATHLIKE.findall(answer):
        if path not in files and path not in p.text:
            return "answer names a file that does not exist"
    for tick in _TICKED.findall(answer):
        if tick == p.path or tick in p.text or tick in files:
            continue
        words = re.findall(r"[A-Za-z_]\w+", tick)
        if not words or any(not re.search(rf"\b{re.escape(w)}\b", p.text) for w in words):
            return "answer names a symbol the passage does not have"
    for number in re.findall(r"(?<![\w.])\d{2,}(?![\w])", answer.replace(p.path, "")):
        if number not in p.text:
            return "answer has a number the passage does not have"
    return ""


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z]{4,}", text.lower()))


def _show(project: Project, p: Passage) -> str:
    return f"[dev] {project.name}/{p.path} {p.lines}\n{p.text}"


def _material(project: Project, p: Passage) -> str:
    """What a prompt about ``p`` would tell the model."""
    return f"{project.name}/{p.path}\n{p.text}"


def make_example(
    project: Project, p: Passage, pool: list[Passage], d: Mapping[str, str], time: int, model: str
) -> Example:
    asked = _words(d["question"] + " " + d["query"])
    others = [o for o in pool if o != p and o.text != p.text]
    others.sort(key=lambda o: (-len(asked & _words(o.text)), o.path, o.lines))
    shown = [p, *others[:DISTRACTORS]]
    random.Random(d["question"]).shuffle(shown)
    system = QUESTION_SYSTEM.format(knowledge=" Use `search_knowledge` to look things up.")
    return Example(
        kind="question",
        project=project.id,
        language=p.lang,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": d["question"]},
            calls_message([tool_call(1, "search_knowledge", {"query": d["query"]})], weight=0),
            tool_message(1, "\n\n".join(_show(project, s) for s in shown)),
            {"role": "assistant", "content": d["answer"], "weight": 1},
        ],
        tools=[KNOWLEDGE_TOOL],
        time=time,
        origin={"path": p.path, "lines": p.lines, "generated_by": model},
    )


def write_questions(
    projects: Sequence[tuple[Project, Mapping[str, str], list[Passage], int]],
    model: LocalModel,
    cfg: QaSettings,
    tally: Tally,
    refuse: Callable[[Example], str] = lambda _: "",
    progress: Callable[[str], None] | None = None,
    *,
    refuse_text: Callable[[str], str] = lambda _: "",
    scan: Callable[[Mapping[str, str]], set[str]] = lambda _: set(),
) -> list[Example]:
    """At most ``max_examples`` checked pairs, spread over the projects.

    ``refuse_text`` (why a text may not be used) and ``scan`` (key → text, returns
    the keys with a secret) judge what a prompt would hold **before** it is sent;
    ``refuse`` judges the finished example."""
    queue: list[tuple[int, float, Project, Passage]] = []
    pools: dict[str, list[Passage]] = {}
    for project, _, pool, _ in projects:
        pools[project.id] = pool
        ranked = sorted(pool, key=lambda p: stable_fraction(f"qa:{project.id}:{p.path}:{p.text}"))
        for i, p in enumerate(ranked[: cfg.per_project * 2]):
            queue.append((i, stable_fraction(f"{project.id}:{p.path}:{p.lines}"), project, p))
    queue.sort(key=lambda q: (q[0], q[1]))
    leaked = scan({str(n): _material(q[2], q[3]) for n, q in enumerate(queue)})
    by_id = {p.id: (files, t) for p, files, _, t in projects}
    per: dict[str, int] = {}
    out: list[Example] = []
    for n, (i, frac, project, p) in enumerate(queue):
        if len(out) >= cfg.max_examples:
            break
        if per.get(project.id, 0) >= cfg.per_project:
            continue
        files, time = by_id[project.id]
        tally.see("question")
        foreign = cfg.language and frac < cfg.second_language_share
        why = "secret (external scanner)" if str(n) in leaked else ""
        if why := why or refuse_text(_material(project, p)):
            tally.drop("question", f"not sent to the model: {why}")
            continue
        text = p.text.split("\n", 1)[-1]
        reply = model.ask(
            WRITE.format(
                project=project.name,
                path=p.path,
                text=text,
                angle=ANGLES[i % len(ANGLES)],
                language=f"- Write the question and the answer in {cfg.language}.\n"
                if foreign
                else "",
            )
        )
        if not reply:
            tally.drop("question", "no answer from the model")
            continue
        raw = json_object(reply)
        d = {k: str(raw.get(k) or "").strip() for k in ("question", "query", "answer")}
        if raw.get("skip"):
            tally.drop("question", "the model found nothing to ask")
            continue
        if not all(d.values()):
            tally.drop("question", "unusable reply")
            continue
        if why := problems(d["question"], d["answer"], p, files):
            tally.drop("question", why)
            continue
        if why := refuse_text("\n".join([_material(project, p), *d.values()])):
            tally.drop("question", f"not sent for the second look: {why}")
            continue
        verdict = model.ask(
            CHECK.format(path=p.path, text=text, **{k: d[k] for k in ("question", "answer")})
        )
        if not verdict.strip().lower().startswith("yes"):
            tally.drop("question", "second look: the passage does not support the answer")
            continue
        ex = make_example(project, p, pools[project.id], d, time, model.model)
        if why := refuse(ex):
            tally.drop("question", why)
            continue
        out.append(ex)
        per[project.id] = per.get(project.id, 0) + 1
        if progress and len(out) % 25 == 0:
            progress(f"questions: {len(out)} kept")
    return out


__all__ = ["Passage", "make_example", "passages", "problems", "write_questions"]

# SPDX-License-Identifier: AGPL-3.0-or-later
"""Completion in context: the body of a function, given its file and the
signatures it uses from other files.

The prompt is the harness's own function prompt. Python functions come from the
syntax tree; brace languages and shell from the knowledge base's definition
finder, taken only where the body is plainly delimited.
"""

from __future__ import annotations

import re
import warnings
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass

from llm_gate.dataset import clean
from llm_gate.dataset.example import Example, Tally
from llm_gate.dataset.settings import DatasetConfig
from llm_gate.dataset.sources import Project, Repo, walk_plain
from llm_gate.eval import mine
from llm_gate.eval.lock import HeldOutLock
from llm_gate.eval.run import FUNCTION_PROMPT, window_text
from llm_gate.knowledge.code_chunker import Def, find_defs, language_of

MAX_SIGNATURES = 8
_BRACE_LANGS = frozenset(
    [
        "rust",
        "go",
        "typescript",
        "javascript",
        "java",
        "kotlin",
        "swift",
        "dart",
        "c",
        "cpp",
        "shell",
        "csharp",
        "php",
    ]
)
_CALL = re.compile(r"\b([A-Za-z_]\w{3,})\s*\(")
_CONTAINER_LINE = re.compile(
    r"^\s*(?:[\w()\"]+\s+)*(?:class|struct|impl|trait|interface|object|enum|extension|mixin|"
    r"protocol|mod|namespace|record|actor|union|type|typedef)\b"
)
_TEST_PATH = re.compile(r"(?:^|/)(?:tests?|__tests__|spec)/|(?:^|/)test_|_test\.|\.test\.|\.spec\.")


@dataclass(frozen=True)
class Function:
    path: str
    lang: str
    name: str
    start: int  # first line of the signature, 1-based
    body_start: int
    body_end: int
    source: str
    signature: str

    @property
    def body_lines(self) -> int:
        return self.body_end - self.body_start + 1


def python_functions(rel: str, text: str) -> list[Function]:
    lines = text.splitlines()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)  # old code, odd escapes
        found = mine.py_functions(rel, text)
    return [
        Function(
            rel,
            "python",
            f.qualname,
            f.lineno,
            f.body_start,
            f.end,
            f.source,
            lines[f.lineno - 1].strip(),
        )
        for f in found
        if f.body_start > f.lineno
    ]


def _leaves(defs: Sequence[Def], prefix: str = "") -> Iterator[tuple[str, Def]]:
    for d in defs:
        yield prefix + d.name, d
        yield from _leaves(d.children, f"{d.name.split(' for ')[-1].split('<')[0]}.")


def brace_functions(rel: str, text: str, lang: str) -> list[Function]:
    lines = text.splitlines()
    out: list[Function] = []
    for name, d in _leaves(find_defs(lines, lang)):
        s = d.start
        while s < d.end and (not lines[s].strip() or re.match(r"\s*(?:#|//|/\*|\*|@)", lines[s])):
            s += 1
        o = s
        while o < min(d.end, s + 12) and not lines[o].rstrip().endswith("{"):
            o += 1
        if o >= d.end or not lines[o].rstrip().endswith("{") or _CONTAINER_LINE.match(lines[s]):
            continue
        if not lines[d.end].strip().startswith("}") or d.end - o < 2:
            continue
        out.append(
            Function(
                rel,
                lang,
                name,
                s + 1,
                o + 2,
                d.end,
                "\n".join(lines[s : d.end + 1]),
                lines[s].strip(),
            )
        )
    return out


def functions(rel: str, text: str) -> list[Function]:
    lang = language_of(rel) or clean.script_language(text)
    if lang == "python":
        return python_functions(rel, text)
    return brace_functions(rel, text, lang) if lang in _BRACE_LANGS else []


def mask(text: str, f: Function) -> str:
    """``text`` with the body of ``f`` replaced by the harness's marker."""
    lines = text.splitlines()
    first = next((ln for ln in lines[f.body_start - 1 : f.body_end] if ln.strip()), "    ")
    indent = first[: len(first) - len(first.lstrip())]
    sign = "#" if f.lang in ("python", "shell") else "//"
    marker = [f"{indent}{sign} <MASKED: implement this body>"]
    if f.lang == "python":
        marker.append(f"{indent}raise NotImplementedError")
    return "\n".join([*lines[: f.body_start - 1], *marker, *lines[f.body_end :]]) + "\n"


def prompt(
    f: Function, text: str, project: str, signatures: Sequence[str], context_chars: int
) -> str:
    template = FUNCTION_PROMPT
    if f.lang != "python":
        template = template.replace("```python", f"```{f.lang}").replace(
            "its `def` line, docstring and body", "its signature and body"
        )
    uses = ""
    if signatures:
        uses = "\nSignatures from other files that it uses:\n" + "\n".join(signatures) + "\n"
    return template.format(
        path=f.path,
        repo=project,
        qualname=f.name,
        knowledge=uses,
        text=window_text(mask(text, f), f.body_start, context_chars),
    )


def _worth_learning(f: Function) -> str:
    body = f.source.splitlines()[f.body_start - f.start :]
    if f.name.rsplit(".", 1)[-1].startswith("__"):
        return "dunder method"
    codeish = [ln for ln in body if re.search(r"[A-Za-z]", ln)]
    literal = [ln for ln in codeish if re.match(r"\s*[\"'rbf]*[\"'].*[\"'],?\s*$", ln)]
    if not codeish or len(literal) > len(codeish) / 2:
        return "body is mostly literals"
    commented = [ln for ln in codeish if ln.lstrip().startswith(("#", "//"))]
    if len(commented) > len(codeish) / 2:
        return "body is mostly commented out"
    if re.search(r"NotImplementedError|unimplemented!|todo!\(|TODO: implement", f.source):
        return "unfinished function"
    return ""


def _owned(
    repo: Repo | None, project: Project, rev: str, f: Function, blames: dict[str, list[str]]
) -> bool:
    if repo is None:
        return project.row.get("class") == "own"
    if project.sole_author:
        return True
    if f.path not in blames:
        blames[f.path] = repo.blame(rev, f.path)
    who = blames[f.path][f.start - 1 : f.body_end]
    return bool(who) and sum(w in project.owners for w in who) >= 0.8 * len(who)


def state_files(
    project: Project,
    lock: HeldOutLock,
    cfg: DatasetConfig,
    repo: Repo | None,
    rev: str,
    drop: Callable[[str], None] = lambda _: None,
) -> dict[str, str]:
    """Source files of a project at ``rev`` (or on disk, without git), cleaned."""
    out: dict[str, str] = {}

    def take(rel: str, size: int, read: Callable[[], bytes]) -> None:
        why = clean.skip_file(rel)
        if not why and project.is_blocked(rel):
            why = "secret finding, or another project"
        if not why and size > cfg.limits.max_file_chars:
            why = "too large"
        if not why:
            try:
                text = read().decode("utf-8").replace("\r\n", "\n")
            except UnicodeDecodeError:
                why = "not UTF-8"
            else:
                why = clean.skip_text(text, cfg.owner_names)
                if not why and not clean.language(rel) and not clean.script_language(text):
                    why = "not a source file (data, binary, notebook, other)"
                if not why:
                    out[rel] = clean.scrub(text)
        if why:
            drop(why)

    if repo is not None:
        for rel, (oid, size) in sorted(repo.tree(rev).items()):
            take(rel, size, lambda oid=oid: repo.blob(oid))  # type: ignore[misc]
    else:
        for rel, path, _ in walk_plain(project, lock):
            take(rel, path.stat().st_size, path.read_bytes)
    return out


def mine_completions(
    project: Project,
    files: Mapping[str, str],
    cfg: DatasetConfig,
    tally: Tally,
    *,
    time: int,
    repo: Repo | None = None,
    rev: str = "",
    known: frozenset[str] = frozenset(),
    share: float = 1.0,
) -> tuple[list[Example], frozenset[str]]:
    """Examples from one state of a project, and the sources of all functions in
    it. ``known`` functions (of an earlier state) are left out."""
    lim = cfg.limits
    found = {rel: functions(rel, text) for rel, text in files.items()}
    sources = frozenset(f.source for fs in found.values() for f in fs)
    where: dict[str, list[Function]] = {}
    for fs in found.values():
        for f in fs:
            where.setdefault(f.name.rsplit(".", 1)[-1], []).append(f)
    blames: dict[str, list[str]] = {}
    ranked: list[tuple[int, float, Function]] = []
    for rel, fs in found.items():
        good = []
        for f in fs:
            if f.source in known:
                continue
            tally.see("completion")
            why = _worth_learning(f)
            if not lim.completion_min_lines <= f.body_lines <= lim.completion_max_lines:
                why = "body size out of range"
            if not why and not _owned(repo, project, rev, f, blames):
                why = "not written by the owner"
            if why:
                tally.drop("completion", why)
            else:
                good.append((mine.stable_fraction(f"{project.id}:{rel}:{f.name}"), f))
        good.sort(key=lambda x: x[0])
        # the first of every file before the second of any
        ranked += [(i // 2, frac, f) for i, (frac, f) in enumerate(good)]
        over = len(good) - lim.completions_per_file
        if over > 0:
            ranked = ranked[: len(ranked) - over]
            tally.drop("completion", "over the per-file limit", over)
    ranked.sort(key=lambda x: (x[0], x[1]))
    limit = max(1, round(lim.completions_per_project * share))
    tests_left = round(limit * lim.completion_test_share)
    out: list[Example] = []
    for _, _, f in ranked:
        test = bool(_TEST_PATH.search(f.path))
        if len(out) >= limit or (test and tests_left <= 0):
            tally.drop("completion", "over the per-project limit")
            continue
        tests_left -= test
        body = "\n".join(f.source.splitlines()[f.body_start - f.start :])
        uses: list[str] = []
        for name, _n in Counter(_CALL.findall(body)).most_common():
            other = where.get(name, [])
            if len(other) == 1 and other[0].path != f.path and len(uses) < MAX_SIGNATURES:
                uses.append(f"{other[0].path}: {other[0].signature}")
        ask = prompt(f, files[f.path], project.name, uses, lim.completion_context_chars)
        out.append(
            Example(
                kind="completion",
                project=project.id,
                language=f.lang,
                messages=[
                    {"role": "user", "content": ask},
                    {
                        "role": "assistant",
                        "content": f"```{f.lang}\n{f.source}\n```",
                        "weight": 1,
                    },
                ],
                time=time,
                origin={"path": f.path, "symbol": f.name, "rev": rev},
            )
        )
    return out, sources


def owned_ranges(project: Project, repo: Repo | None, rev: str) -> Callable[[str, int, int], bool]:
    """Whether lines ``start``-``end`` of a file are the owner's (80 % by blame)."""
    blames: dict[str, list[str]] = {}

    def owned(rel: str, start: int, end: int) -> bool:
        f = Function(rel, "", "", start, start, end, "", "")
        return _owned(repo, project, rev, f, blames)

    return owned


__all__ = [
    "Function",
    "functions",
    "mask",
    "mine_completions",
    "owned_ranges",
    "prompt",
    "state_files",
]

# SPDX-License-Identifier: AGPL-3.0-or-later
"""Commit to change: the message is the instruction, the diff is the answer.

The answer is written the way the harness's loop makes a model work: look at the
files (``view_file``, context only), then change them (``edit_file`` with an
exact, unique ``old_text``, or ``write_file``), then ``finish``. The edits are
replayed on the old text; an example is kept only if they give the new text
exactly.
"""

from __future__ import annotations

import difflib
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from llm_gate.dataset import clean
from llm_gate.dataset.example import Example, Tally, calls_message, tool_call, tool_message
from llm_gate.dataset.settings import DatasetConfig
from llm_gate.dataset.sources import (
    Commit,
    Project,
    Repo,
    ai_coauthored,
    clean_message,
)
from llm_gate.eval import agent, languages
from llm_gate.eval.lock import HeldOutLock
from llm_gate.eval.mine import stable_fraction
from llm_gate.eval.run import COMMIT_SYSTEM

MAX_EDITS_PER_FILE = 12
VIEW_MARGIN = 40
VIEW_LINE_OVERHEAD = 8  # the number before a line, and its newline
VIEW_CHARS = agent.TOOL_OUTPUT_LIMIT - 100
#: Commit messages that describe bookkeeping, not a change to make.
_EMPTY_MESSAGES = ("wip", "merge ", "bump version", "initial commit", "first commit", "revert ")


@dataclass(frozen=True)
class FileChange:
    path: str
    before: str | None  # None = new file
    after: str
    lang: str = ""


def _tidy(old: str, new: str, text: str) -> tuple[str, str]:
    """A replacement without the blank edges both sides share, as long as
    ``old`` still names one place."""
    while old.endswith("\n") and new.endswith("\n") and text.count(old[:-1]) == 1:
        old, new = old[:-1], new[:-1]
    while old.startswith("\n") and new.startswith("\n") and text.count(old[1:]) == 1:
        old, new = old[1:], new[1:]
    return old, new


def edits(before: str, after: str) -> list[tuple[str, str]] | None:
    """Exact replacements that turn ``before`` into ``after`` when applied in
    order, each ``old_text`` unique at its turn; ``None`` when there are none
    of a sensible size."""
    a, b = before.splitlines(keepends=True), after.splitlines(keepends=True)
    ops = [
        o
        for o in difflib.SequenceMatcher(None, a, b, autojunk=False).get_opcodes()
        if o[0] != "equal"
    ]
    for context in (1, 3, 8):
        hunks: list[list[int]] = []
        for _, i1, i2, j1, j2 in ops:
            if hunks and i1 - hunks[-1][1] <= 2 * context:
                hunks[-1][1], hunks[-1][3] = i2, j2
            else:
                hunks.append([i1, i2, j1, j2])
        if len(hunks) > MAX_EDITS_PER_FILE:
            continue
        text = before
        out: list[tuple[str, str]] = []
        for i1, i2, j1, j2 in hunks:
            lead = min(context, i1, j1)
            tail = min(context, len(a) - i2, len(b) - j2)
            old = "".join(a[i1 - lead : i2 + tail])
            new = "".join(b[j1 - lead : j2 + tail])
            old, new = _tidy(old, new, text)
            if not old.strip() or text.count(old) != 1:
                break
            text = text.replace(old, new, 1)
            out.append((old, new))
        else:
            if text == after:
                return out
    return None


def view(text: str, start: int, end: int) -> str:
    """What the harness's ``view_file`` answers for these lines."""
    lines = text.splitlines()
    end = min(end, len(lines))
    body = "\n".join(f"{i:5d}  {lines[i - 1]}" for i in range(start, end + 1))
    return f"{body}\n({len(lines)} lines in file)"


def fits_one_view(text: str) -> bool:
    lines = text.splitlines()
    return (
        len(lines) <= agent.VIEW_MAX_LINES
        and len(text) + VIEW_LINE_OVERHEAD * len(lines) <= VIEW_CHARS
    )


def windows(before: str, after: str) -> list[tuple[int, int]]:
    """Line ranges to look at: the whole file when it fits in one view, else the
    surroundings of every change, each cut to what one view shows."""
    a = before.splitlines()
    if fits_one_view(before):
        return [(1, len(a))]
    out: list[list[int]] = []
    sm = difflib.SequenceMatcher(None, a, after.splitlines(), autojunk=False)
    for op, i1, i2, _, _ in sm.get_opcodes():
        if op == "equal":
            continue
        s, e = max(1, i1 + 1 - VIEW_MARGIN), min(len(a), i2 + VIEW_MARGIN)
        if out and s <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], e)
        else:
            out.append([s, e])
    cut: list[tuple[int, int]] = []
    for s, e in out:
        first, size = s, 0
        for i in range(s, e + 1):
            size += len(a[i - 1]) + VIEW_LINE_OVERHEAD
            if i > first and (size > VIEW_CHARS or i - first >= agent.VIEW_MAX_LINES):
                cut.append((first, i - 1))
                first, size = i, len(a[i - 1]) + VIEW_LINE_OVERHEAD
        cut.append((first, e))
    return cut


def change_messages(changes: Sequence[FileChange]) -> list[dict[str, Any]] | str:
    """Look, change, finish — or the reason it cannot be written that way."""
    looks: list[dict[str, Any]] = []
    seen: list[dict[str, Any]] = []
    acts: list[dict[str, Any]] = []
    done: list[dict[str, Any]] = []
    n = 0
    for c in changes:
        if c.before is not None:
            whole = fits_one_view(c.before)
            for s, e in windows(c.before, c.after):
                n += 1
                args: dict[str, Any] = {"path": c.path}
                if not whole:
                    args |= {"start_line": s, "end_line": e}
                shown = view(c.before, s, e)
                if len(shown) > agent.TOOL_OUTPUT_LIMIT:
                    return "a line is too long for the harness's view"
                looks.append(tool_call(n, "view_file", args))
                seen.append(tool_message(n, shown))
    for c in changes:
        steps = edits(c.before, c.after) if c.before is not None else None
        if steps is None and c.before is not None and len(c.before.splitlines()) > 120:
            return "no clean set of unique edits"
        if steps is None:
            n += 1
            acts.append(tool_call(n, "write_file", {"path": c.path, "content": c.after}))
            done.append(tool_message(n, "ok"))
        for old, new in steps or ():
            n += 1
            args = {"path": c.path, "old_text": old, "new_text": new}
            acts.append(tool_call(n, "edit_file", args))
            done.append(tool_message(n, "ok"))
    out: list[dict[str, Any]] = []
    if looks:
        out += [calls_message(looks, weight=0), *seen]
    out += [calls_message(acts, weight=1), *done]
    out.append(calls_message([tool_call(n + 1, "finish", {})], weight=1))
    return out


def changed_lines(before: str | None, after: str) -> int:
    sm = difflib.SequenceMatcher(
        None, (before or "").splitlines(), after.splitlines(), autojunk=False
    )
    return sum(i2 - i1 + j2 - j1 for op, i1, i2, j1, j2 in sm.get_opcodes() if op != "equal")


def file_changes(
    repo: Repo, project: Project, c: Commit, cfg: DatasetConfig
) -> tuple[list[FileChange], str]:
    """The files of a commit an example would hold, or why the commit is out."""
    lim = cfg.limits
    out: list[FileChange] = []
    lines = 0
    for ch in repo.changes(c):
        if ch.mode in ("160000", "120000") or ch.old == ch.new:
            continue  # submodule pointer, symbolic link, mode change
        if project.is_blocked(ch.path):
            return [], "touches a file with a secret finding, or another project"
        why = clean.skip_file(ch.path)
        if why == "credential path":
            return [], "touches a credential path"
        if why:
            continue  # generated and data files are not part of the instruction
        if ch.status not in "AM":
            return [], "deletes or renames files (the harness has no tool for it)"
        raw_new = repo.blob(ch.new)
        raw_old = repo.blob(ch.old) if ch.old else None
        if max(len(raw_new), len(raw_old or b"")) > lim.max_file_chars:
            return [], "a changed file is too large"
        try:
            after = raw_new.decode("utf-8").replace("\r\n", "\n")
            before = raw_old.decode("utf-8").replace("\r\n", "\n") if raw_old is not None else None
        except UnicodeDecodeError:
            continue
        lang = clean.language(ch.path) or clean.script_language(after)
        if not lang or clean.skip_text(after, cfg.owner_names):
            continue
        before = clean.scrub(before) if before is not None else None
        after = clean.scrub(after)
        if before == after:
            continue
        lines += changed_lines(before, after)
        out.append(FileChange(ch.path, before, after, lang))
        if len(out) > lim.max_files:
            return [], f"changes more than {lim.max_files} files"
        if lines > lim.max_changed_lines:
            return [], f"changes more than {lim.max_changed_lines} lines"
    if not out:
        return [], "no source file changed"
    if all(f.lang in clean.PROSE for f in out):
        return [], "documentation only"
    return out, ""


def main_language(changes: Sequence[FileChange]) -> str:
    code = Counter(c.lang for c in changes if clean.is_code(c.path) or "." not in c.path)
    other = Counter(c.lang for c in changes if c.lang not in clean.PROSE)
    best = code or other
    return best.most_common(1)[0][0] if best else "markdown"


def conventions(repo: Repo, rev: str, project: Project, cfg: DatasetConfig) -> str:
    """The start of the repository's own agent instructions at ``rev``."""
    for name in ("AGENTS.md", "CLAUDE.md", "CONTRIBUTING.md"):
        if project.is_blocked(name):
            continue
        text = repo.blob(f"{rev}:{name}").decode("utf-8", "replace").strip()
        if len(text) >= 200:
            limit = cfg.limits.conventions_chars
            if len(text) > limit:
                text = text[: text.rfind("\n", 0, limit)].rstrip() + "\n…"
            return f"\nThe repository's {name}:\n\n{clean.scrub(text)}\n"
    return ""


def system_message(repo: Repo, project: Project, c: Commit, cfg: DatasetConfig) -> dict[str, Any]:
    text = COMMIT_SYSTEM.format(repo=project.name, knowledge="").rstrip() + "\n"
    if stable_fraction(f"conventions:{c.sha}") < cfg.limits.conventions_share:
        text += conventions(repo, c.parent, project, cfg)
    return {"role": "system", "content": text}


def message_reason(message: str, cfg: DatasetConfig) -> str:
    low = message.lower()
    if len(message) < cfg.limits.min_message_chars or len(low.split()) < 3:
        return "commit message too short to be an instruction"
    if low.startswith(_EMPTY_MESSAGES):
        return "commit message says nothing about the change"
    return ""


def owner_commits(
    repo: Repo, project: Project, lock: HeldOutLock, tally: Tally, kind: str = "commit"
) -> list[Commit]:
    """The owner's commits the lock lets us use, oldest first."""
    out = []
    allowed = repo.trainable(project.id, lock)
    for c in repo.commits():
        tally.see(kind)
        if c.email not in project.owners:
            tally.drop(kind, "not by the owner")
        elif c.sha not in allowed:
            tally.drop(kind, "after the held-out cut-off")
        else:
            out.append(c)
    return out[::-1]


def commit_example(
    repo: Repo,
    project: Project,
    c: Commit,
    cfg: DatasetConfig,
    *,
    kind: str = "commit",
    instruction: Sequence[dict[str, Any]] | None = None,
) -> Example | str:
    """One example, or the reason there is none."""
    if not c.parent:
        return "first commit of the repository"
    ai = ai_coauthored(c.message, cfg.ai_trailers)
    if ai and cfg.ai_coauthored == "exclude":
        return "an AI assistant is named as co-author"
    message = clean.scrub(clean_message(c.message))
    if instruction is None and (why := message_reason(message, cfg)):
        return why
    changes, why = file_changes(repo, project, c, cfg)
    if why:
        return why
    done = change_messages(changes)
    if isinstance(done, str):
        return done
    ask = instruction or [
        {"role": "user", "content": f"Instruction (a commit message):\n\n{message}"}
    ]
    lang = main_language(changes)
    runner = languages.BY_NAME.get(lang, languages.PYTHON)
    ex = Example(
        kind=kind,
        project=project.id,
        language=lang,
        messages=[system_message(repo, project, c, cfg), *ask, *done],
        tools=[*agent.repo_tools(runner.run_tests_note), agent.FINISH_TOOL],
        time=c.time,
        origin={"commit": c.sha, "files": [f.path for f in changes], "ai_coauthored": ai},
    )
    if len(ex.text()) > cfg.limits.max_example_chars:
        return "longer than the example budget"
    return ex


def mine_commits(
    repo: Repo,
    project: Project,
    lock: HeldOutLock,
    cfg: DatasetConfig,
    tally: Tally,
    progress: Callable[[str], None] | None = None,
) -> list[Example]:
    out: list[Example] = []
    for c in owner_commits(repo, project, lock, tally):
        ex = commit_example(repo, project, c, cfg)
        if isinstance(ex, str):
            tally.drop("commit", ex)
        else:
            out.append(ex)
    if progress:
        progress(f"{project.id}: {len(out)} commit examples")
    return out


__all__ = [
    "FileChange",
    "change_messages",
    "commit_example",
    "edits",
    "file_changes",
    "mine_commits",
    "owner_commits",
    "view",
    "windows",
]

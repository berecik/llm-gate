# SPDX-License-Identifier: AGPL-3.0-or-later
"""Agent session logs: what the owner asked for, and the commit it led to.

From a Claude Code session log (JSON lines) this takes the owner's own turns and
pairs them with the commits made in that session. A record (a request, or a ``git
commit`` call) belongs to the project whose root holds the working directory the
log recorded for it, links followed; without one it is not used. Within a project
the commits are found through the calls and the commit time. The answer is always the code that is in git,
never what an assistant wrote in the log; the assistant's last words before a
short reply ("yes, the second one") are kept as context without loss.

Dropped: records of no project, sessions and turns that name a denied or held-out project, turns with
secrets, everything after the cut-off, and requests that do not say what to do.
A local model can be asked whether the request really asks for the commit.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from llm_gate.dataset import clean
from llm_gate.dataset.commits import commit_example
from llm_gate.dataset.example import Example, Tally
from llm_gate.dataset.localmodel import LocalModel
from llm_gate.dataset.settings import DatasetConfig
from llm_gate.dataset.sources import Commit, Project, Repo, clean_message, utc
from llm_gate.eval.lock import HeldOutLock

KIND = "transcript"
RECORD = "session"  # tally key: requests and commit calls, before they are paired
COMMIT_WINDOW_S = 240
MAX_REQUEST_CHARS = 4_000
MAX_CONTEXT_CHARS = 1_200
SHORT_REPLY_CHARS = 160
MAX_TURNS = 3  # the last words before a commit; older ones are about other things
JUDGE = """A developer wrote to a coding agent:

<request>
{request}
</request>

Later the agent made this commit:

<commit>
{message}
Files: {files}
</commit>

Does the commit do something the request asks for (all of it or a clear part)?
Reply with one word: yes or no."""
_NOT_TYPED = re.compile(
    r"^\s*(?:<(?:command-|local-command|task-notification|system-reminder|bash-|teammate)|"
    r"\[Request interrupted|Caveat:|This session is being continued)"
)
_TAGGED = re.compile(r"<(system-reminder|ide_\w+|pasted_content)\b.*?</\1[^>]*>", re.DOTALL)


@dataclass
class Turn:
    time: float
    text: str
    typed: bool  # False: a suggestion the owner accepted
    before: str = ""  # the assistant's last text
    cwd: str = ""  # the recorded working directory
    before_cwd: str = ""


@dataclass
class Session:
    path: Path
    turns: list[Turn] = field(default_factory=list)
    commits: list[tuple[float, str]] = field(default_factory=list)  # `git commit`: time, cwd


def _time(value: Any) -> float:
    try:
        return datetime.fromisoformat(str(value)).timestamp()
    except ValueError:
        return 0.0


def _texts(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(
        str(b.get("text", ""))
        for b in content or ()
        if isinstance(b, Mapping) and b.get("type") == "text"
    )


def read_session(path: Path) -> Session:
    s = Session(path)
    said = said_cwd = ""
    with path.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            try:
                d = json.loads(line)
            except ValueError:
                continue
            if not isinstance(d, dict) or d.get("isSidechain") or d.get("isMeta"):
                continue
            content = (d.get("message") or {}).get("content")
            t = _time(d.get("timestamp"))
            cwd = d["cwd"] if isinstance(d.get("cwd"), str) else ""
            if d.get("type") == "assistant":
                if text := _texts(content).strip():
                    said, said_cwd = text, cwd
                for b in content if isinstance(content, list) else ():
                    if (
                        isinstance(b, Mapping)
                        and b.get("type") == "tool_use"
                        and re.search(r"\bgit\b[^\n]*\bcommit\b", json.dumps(b.get("input")))
                    ):
                        s.commits.append((t, cwd))
            elif d.get("type") == "user" and not d.get("isCompactSummary"):
                origin = d.get("origin")
                if isinstance(origin, Mapping) and origin.get("kind") != "human":
                    continue
                text = _TAGGED.sub("", _texts(content)).strip()
                if text and not _NOT_TYPED.match(text):
                    typed = d.get("promptSource") != "suggestion_accepted"
                    s.turns.append(Turn(t, text, typed, said, cwd, said_cwd))
    s.turns.sort(key=lambda x: x.time)
    return s


def session_files(roots: Iterable[Path]) -> list[Path]:
    return sorted(p for r in roots for p in r.rglob("*.jsonl") if "subagents" not in p.parts)


def _other_repository(folder: Path, root: Path) -> bool:
    """Whether a repository of its own lies between ``root`` and ``folder``. A
    work tree of the project's repository is not one."""
    while folder != root:
        git = folder / ".git"
        try:
            if git.is_dir():
                return True
            if git.is_file():
                target = git.read_text("utf-8").removeprefix("gitdir:").strip()
                real = Path(os.path.realpath(folder / target))
                return not real.is_relative_to(root / ".git" / "worktrees")
        except (OSError, ValueError):
            return True
        folder = folder.parent
    return False


class Homes:
    """Which project a working directory belongs to."""

    def __init__(self, projects: Iterable[Project]) -> None:
        roots = [(Path(os.path.realpath(p.root)), p) for p in projects]
        self.roots = sorted(roots, key=lambda x: -len(x[0].parts))
        self.known: dict[str, str] = {}

    def of(self, cwd: str) -> str:
        """The project's id (``""`` = none)."""
        if cwd not in self.known:
            self.known[cwd] = self._find(cwd)
        return self.known[cwd]

    def _find(self, cwd: str) -> str:
        if not os.path.isabs(cwd) or "\0" in cwd:
            return ""
        real = Path(os.path.realpath(cwd))
        for root, p in self.roots:
            if real.is_relative_to(root):
                rel = real.relative_to(root).as_posix()
                foreign = rel != "." and (p.is_blocked(rel) or _other_repository(real, root))
                return "" if foreign else p.id
        return ""


def _by_project(
    s: Session, homes: Homes, until: float, tally: Tally
) -> tuple[dict[str, list[Turn]], dict[str, list[float]]]:
    """The requests and the commit calls of a session, by project id."""

    def home(time: float, cwd: str) -> str:
        tally.see(RECORD)
        if not 0 < time <= until:
            tally.drop(RECORD, "after the held-out cut-off, or without a time")
        elif not cwd:
            tally.drop(RECORD, "no working directory recorded")
        elif pid := homes.of(cwd):
            return pid
        else:
            tally.drop(RECORD, "working directory in no project with usable commits")
        return ""

    turns: dict[str, list[Turn]] = {}
    calls: dict[str, list[float]] = {}
    for t in s.turns:
        if pid := home(t.time, t.cwd):
            if homes.of(t.before_cwd) != pid:
                t = replace(t, before="")  # said about another project
            turns.setdefault(pid, []).append(t)
    for time, cwd in s.commits:
        if pid := home(time, cwd):
            calls.setdefault(pid, []).append(time)
    return turns, calls


def _request(turns: Sequence[Turn]) -> list[dict[str, Any]]:
    """The owner's turns as chat messages; a short reply keeps what it answers."""
    out: list[dict[str, Any]] = []
    for t in turns:
        if len(t.text) < SHORT_REPLY_CHARS and t.before:
            said = t.before[-MAX_CONTEXT_CHARS:]
            if len(t.before) > MAX_CONTEXT_CHARS:
                said = "…" + said.split("\n", 1)[-1]
            if not out:
                out.append({"role": "user", "content": "(earlier messages omitted)"})
            out.append({"role": "assistant", "content": clean.scrub(said), "weight": 0})
        elif out and out[-1]["role"] == "user":
            out[-1]["content"] += "\n\n" + clean.scrub(t.text)
            continue
        out.append({"role": "user", "content": clean.scrub(t.text)})
    return out


def mine_transcripts(
    sessions: Sequence[Path],
    repos: Sequence[tuple[Project, Repo, Sequence[Commit]]],
    lock: HeldOutLock,
    cfg: DatasetConfig,
    tally: Tally,
    *,
    deny: re.Pattern[str] | None,
    judge: LocalModel | None = None,
    refuse: Callable[[str], str] = lambda _: "",
    progress: Callable[[str], None] | None = None,
) -> list[Example]:
    """``repos``: the projects with the owner's usable commits, as mined.
    ``refuse``: why a text may not be shown to the judge (``""`` = it may)."""
    homes = Homes(p for p, _, _ in repos)
    timeline = sorted(
        ((c.time, p, r, c) for p, r, cs in repos for c in cs), key=lambda x: (x[0], x[3].sha)
    )
    out: list[Example] = []
    used: set[str] = set()
    for path in sessions:
        turns, calls = _by_project(read_session(path), homes, lock.cutoff_time.timestamp(), tally)
        previous: dict[str, float] = {}
        groups: dict[str, list[Turn]] = {}
        paired: set[tuple[str, float]] = set()
        for when, project, repo, c in timeline:
            pid = project.id
            near = [t for t in calls.get(pid, ()) if 0 <= when - t <= COMMIT_WINDOW_S]
            paired.update((pid, t) for t in near)
            if not near or pid not in turns or c.sha in used:
                continue
            used.add(c.sha)
            tally.see(KIND)
            new = [t for t in turns[pid] if previous.get(pid, 0.0) < t.time <= when]
            previous[pid] = when
            step = not new
            if len(new) > MAX_TURNS:
                why = f"request: older than the last {MAX_TURNS} before a commit"
                tally.drop(RECORD, why, len(new) - MAX_TURNS)
            # several commits can serve one request
            group = groups[pid] = new[-MAX_TURNS:] or groups.get(pid, [])
            if not group:
                tally.drop(KIND, "no request before the commit")
                continue
            text = "\n\n".join(t.text for t in group)
            whole = "\n".join([text, *(t.before for t in group)])
            if len(text) > MAX_REQUEST_CHARS:
                tally.drop(KIND, "request too long (pasted material)")
                continue
            if clean.secret_hits(whole):
                tally.drop(KIND, "a secret in the request or its context")
                continue
            if deny and deny.search(whole):
                tally.drop(KIND, "names a project that is not trained on")
                continue
            ask = _request(group)
            subject = clean.scrub(clean_message(c.message)).split("\n", 1)[0]
            if judge is not None:
                asked = "\n\n".join(str(m["content"]) for m in ask)
                files = ", ".join(ch.path for ch in repo.changes(c)[:12]) if c.parent else ""
                shown = f"{asked}\n{subject}\n{files}"
                named = "names a project that is not trained on"
                if why := named if deny and deny.search(shown) else refuse(shown):
                    tally.drop(KIND, f"not sent to the model: {why}")
                    continue
                verdict = judge.ask(JUDGE.format(request=asked, message=subject, files=files))
                if not verdict.strip().lower().startswith("yes"):
                    tally.drop(KIND, "the request does not ask for this commit")
                    continue
            elif len(text) < 40:
                tally.drop(KIND, "request too short to say what to do")
                continue
            ask[-1] = {
                **ask[-1],
                "content": f"{ask[-1]['content']}\n\n"
                f"({'Next step' if step else 'This step'}: {subject})",
            }
            ex = commit_example(repo, project, c, cfg, kind=KIND, instruction=ask)
            if isinstance(ex, str):
                tally.drop(KIND, ex)
                continue
            assert lock.allows_training(project.id, utc(c.time))
            ex.origin["typed"] = all(t.typed for t in group)
            out.append(ex)
        for pid, times in calls.items():
            if n := sum((pid, t) not in paired for t in times):
                why = f"commit call: no commit of its project within {COMMIT_WINDOW_S} s"
                tally.drop(RECORD, why, n)
        for pid, asked_for in turns.items():
            if n := sum(t.time > previous.get(pid, 0.0) for t in asked_for):
                tally.drop(RECORD, "request: no commit of its project followed", n)
        if progress and paired:
            progress(f"session {path.stem[:8]}: {len(out)} transcript examples so far")
    return out


__all__ = ["Session", "Turn", "mine_transcripts", "read_session", "session_files"]

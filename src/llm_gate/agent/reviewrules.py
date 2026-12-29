# SPDX-License-Identifier: AGPL-3.0-or-later
"""The rules of a project for whoever reviews a change of it: ``.llm-gate/review.md``
(docs/LADDER.md §3). They are the owner's words, so they are read from the state that a run
starts from, never from a tree that a worker can write to."""

from __future__ import annotations

from pathlib import Path

from llm_gate.agent.headless import SetupError
from llm_gate.agent.recipes import MAX_TEXT
from llm_gate.agent.workspace import git

REVIEW_FILE = ".llm-gate/review.md"


def tracked_text(project: Path, root: Path, tree: str, name: str) -> str | None:
    """The file ``name`` of ``tree``; ``None`` = there is none. :class:`SetupError` when the
    project has one that git does not see, or it is no regular file."""
    entry = git(root, "ls-tree", tree, "--", name).stdout.split()
    if not entry:
        own = project / name
        if own.exists() or own.is_symlink():
            raise SetupError(f"{name} is ignored by git, so it cannot be trusted")
        return None
    if not entry[0].startswith("100"):
        raise SetupError(f"{name} must be a regular file")
    return git(root, "cat-file", "blob", entry[2]).stdout


def review_rules(project: Path, root: Path, tree: str) -> str:
    """What the reviewers of a change get; ``""`` = no rules. A file that is too long is an
    error and not cut: nobody would notice that a rule is missing."""
    return checked_rules(tracked_text(project, root, tree, REVIEW_FILE) or "")


def checked_rules(text: str) -> str:
    """The text of the file, when it can be used; else :class:`SetupError`."""
    text = text.strip()
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise SetupError(f"{REVIEW_FILE} is not UTF-8 text") from exc
    if len(text) > MAX_TEXT:
        raise SetupError(f"{REVIEW_FILE} has {len(text)} characters; at most {MAX_TEXT} are read")
    return text


__all__ = ["REVIEW_FILE", "checked_rules", "review_rules", "tracked_text"]

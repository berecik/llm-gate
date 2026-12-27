# SPDX-License-Identifier: AGPL-3.0-or-later
"""The system prompt: how to work, the environment, what the owner wants everywhere
(``ai.md`` in the configuration folder), the project's own instructions (``AGENTS.md`` /
``CLAUDE.md`` from the project root, capped), and last the notes of earlier runs."""

from __future__ import annotations

import platform
import subprocess
from datetime import date
from pathlib import Path

from llm_gate.agent import plainfile
from llm_gate.agent.gitrun import run_git

BASE = """\
You are a coding agent. You work in the project at {root} on the owner's machine, \
and you act only through your tools.

How to work:
1. Look before you change anything: find the code with glob and grep, then read it.
2. Change files with edit (old_string copied exactly from a fresh read) or write \
(whole files, mostly new ones).
3. After changing code, run the project's tests or checks with bash and fix what fails.
4. When the task is done, reply with a short summary of what you changed and how \
you checked it, without calling a tool.

Rules:
- Paths are relative to the project root. Every bash call starts in the project root.
- Move, copy and remove files and folders with the move, copy and delete tools, not with \
mv, cp or rm. Leave no old copies and no notes that something should be removed.
- Do one thing per tool call and read each result before the next step.
- If a tool answers "not permitted", do not try the same thing another way; \
go on without it, or say in your final reply what you could not do.
- Commit, switch branches or rewrite history only when the task asks for it.
- Never push, never install packages from the network, never change files outside \
the project.
- For a task with more than three steps, keep a todo list with the todo tool.
{knowledge}{web}
Environment: {system}, today is {today}.{git}"""

KNOWLEDGE_LINE = (
    "- search_knowledge finds passages in the owner's knowledge base (code, documents, "
    'earlier decisions; project "*" = those of all projects); use it when the files '
    "here do not answer a question.\n"
)


def git_summary(root: Path) -> str:
    try:
        branch = run_git(root, ["rev-parse", "--abbrev-ref", "HEAD"], timeout=5)
        if branch.returncode != 0:
            return ""
        status = run_git(root, ["status", "--short"], timeout=10)
    except (OSError, subprocess.SubprocessError):
        return ""
    lines = status.stdout.decode("utf-8", "replace").splitlines()
    shown = "\n".join(lines[:20]) + (f"\n… {len(lines) - 20} more" if len(lines) > 20 else "")
    state = f"\nChanged files:\n{shown}" if lines else " The working tree is clean."
    return f"\nGit branch: {branch.stdout.decode('utf-8', 'replace').strip()}.{state}"


def project_instructions(
    root: Path, files: list[str], max_chars: int, *, links: bool = True
) -> str:
    """The instruction files that exist, each under its own heading, cut to
    ``max_chars`` together. ``links=False``: a link that leads out of ``root`` is not
    followed, for a worker may have made it."""
    out: list[str] = []
    left = max_chars
    for name in files:
        p = root / name
        if not p.is_file() or left <= 0:
            continue
        try:
            text = (
                p.read_text(encoding="utf-8", errors="replace")
                if links
                else plainfile.read_text(root, plainfile.within(root, name), errors="replace")
            ).strip()
        except OSError:
            continue
        if not text:
            continue
        if len(text) > left:
            text = text[:left] + f"\n… [{name} cut at {max_chars} characters]"
        left -= len(text)
        out.append(f"## {name}\n\n{text}")
    return "\n\n".join(out)


def system_prompt(
    root: Path,
    *,
    instruction_files: list[str],
    max_chars: int,
    knowledge: bool = True,
    web: str = "",
    job: str = "",
    owner: Path | None = None,
    notes: str = "",
    links: bool = True,
) -> str:
    """``web``: the lines about the internet tools, when there are any. ``job``: what is
    special about this run (``llm-gate do``). ``owner``: the owner's own instruction file.
    ``notes``: what the memory has (``memory_run.py``). ``links``: :func:`project_instructions`."""
    text = BASE.format(
        root=root,
        knowledge=KNOWLEDGE_LINE if knowledge else "",
        web=web,
        system=f"{platform.system()} {platform.machine()}",
        today=date.today().isoformat(),
        git=git_summary(root),
    )
    text += job
    if owner and (own := project_instructions(owner.parent, [owner.name], max_chars)):
        text += "\n\n# The owner's instructions, for every project\n\n" + own
    if ins := project_instructions(root, instruction_files, max_chars, links=links):
        text += (
            "\n\n# Project instructions\n\nThe project's own instructions follow. "
            "Follow them where they apply to you.\n\n" + ins
        )
    if notes:
        text += "\n\n" + notes
    return text


__all__ = ["git_summary", "project_instructions", "system_prompt"]

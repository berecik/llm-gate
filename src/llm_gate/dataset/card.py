# SPDX-License-Identifier: AGPL-3.0-or-later
"""The data card: what is in a dataset version and what is not."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from typing import Any

from llm_gate.dataset.example import KINDS, Example
from llm_gate.dataset.settings import DatasetConfig

TOP_PROJECTS = 20
KIND_TEXT = {
    "commit": "commit message → the edits, in the harness's tool format",
    "completion": "function body, given its file and the signatures it uses",
    "question": "question → answer from retrieved passages; written by a local model, checked "
    "against the project",
    "transcript": "the owner's request to an agent → the commit it led to",
}


def stats(examples: Sequence[Example], chars_per_token: float) -> dict[str, Any]:
    def tokens(text: str) -> int:
        return round(len(text) / chars_per_token)

    out: dict[str, Any] = {"examples": len(examples), "kinds": {}, "projects": {}}
    for kind in KINDS:
        items = [e for e in examples if e.kind == kind]
        sizes = sorted(tokens(e.text()) for e in items)
        out["kinds"][kind] = {
            "train": sum(e.split == "train" for e in items),
            "validation": sum(e.split == "validation" for e in items),
            "tokens": sum(sizes),
            "target_tokens": sum(tokens(e.target()) for e in items),
            "median_tokens": sizes[len(sizes) // 2] if sizes else 0,
            "max_tokens": sizes[-1] if sizes else 0,
            "ai_coauthored": sum(bool(e.origin.get("ai_coauthored")) for e in items),
        }
    by_lang: dict[str, Counter[str]] = {}
    by_project: dict[str, Counter[str]] = {}
    for e in examples:
        by_lang.setdefault(e.language, Counter())[e.kind] += 1
        by_project.setdefault(e.project, Counter())[e.kind] += 1
    out["languages"] = {
        k: dict(v) for k, v in sorted(by_lang.items(), key=lambda x: (-sum(x[1].values()), x[0]))
    }
    out["projects"] = {
        k: dict(v) for k, v in sorted(by_project.items(), key=lambda x: (-sum(x[1].values()), x[0]))
    }
    return out


def _table(head: str, rows: Mapping[str, Mapping[str, int]], limit: int = 0) -> list[str]:
    out = [f"| {head} | " + " | ".join(KINDS) + " | all |", "|---" * (len(KINDS) + 2) + "|"]
    items = list(rows.items())
    for name, c in items[:limit] if limit else items:
        cells = " | ".join(str(c.get(k, 0)) for k in KINDS)
        out.append(f"| {name} | {cells} | {sum(c.values())} |")
    if limit and len(items) > limit:
        rest: Counter[str] = Counter()
        for _, c in items[limit:]:
            rest.update(c)
        cells = " | ".join(str(rest.get(k, 0)) for k in KINDS)
        out.append(f"| {len(items) - limit} more | {cells} | {sum(rest.values())} |")
    return out


def render(version: Mapping[str, Any], cfg: DatasetConfig) -> str:
    s = version["stats"]
    g = version["gates"]
    kinds = s["kinds"]
    done = {True: "passed", False: "FAILED"}
    lines = [
        f"# Data card — dataset {version['name']}",
        "",
        (
            f"Built {version['created']} under held-out lock `{version['lock_id']}` (cut-off "
            f"{version['cutoff']}). Private data: made from the owner's own projects, for models that "
            f"stay on the owner's machines."
        ),
        "",
        "## Contents",
        "",
        "| type | what | train | validation | tokens (est.) | of them targets | median | longest |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for k in KINDS:
        v = kinds[k]
        lines.append(
            f"| {k} | {KIND_TEXT[k]} | {v['train']} | {v['validation']} | {v['tokens']} | "
            f"{v['target_tokens']} | {v['median_tokens']} | {v['max_tokens']} |"
        )
    train = sum(v["train"] for v in kinds.values())
    val = sum(v["validation"] for v in kinds.values())
    lines += [
        (
            f"| **all** | | **{train}** | **{val}** | {sum(v['tokens'] for v in kinds.values())} | "
            f"{sum(v['target_tokens'] for v in kinds.values())} | | |"
        ),
        "",
        (
            f"Token counts are estimates ({cfg.limits.chars_per_token} characters each), without the "
            f"tool specifications."
        ),
        "",
        "## Languages",
        "",
        *_table("language", s["languages"]),
        "",
        f"## Projects (top {TOP_PROJECTS} of {len(s['projects'])})",
        "",
        *_table("project", s["projects"], TOP_PROJECTS),
        "",
        "## Who wrote the targets",
        "",
    ]
    for k in ("commit", "transcript"):
        n = kinds[k]["train"] + kinds[k]["validation"]
        lines.append(
            f"* {k}: {kinds[k]['ai_coauthored']} of {n} come from commits whose trailer names an "
            f"AI assistant as co-author (`origin.ai_coauthored`)."
        )
    lines += [
        (
            "* completion: function bodies as they stand in the repositories; a file does not say who "
            "or what typed it, so AI-assisted code is in here too, uncounted."
        ),
        (
            f"* question: written by a local model ({', '.join(version['models']) or 'none'}); at "
            f"most {cfg.qa.max_examples} by configuration."
        ),
        "* Assistant text from session logs is never a target.",
        "",
        "## Checks on the written files",
        "",
        (
            f"* Held-out material: **{done[g['held_out']['passed']]}** — {g['examples_checked']} "
            f"examples against {g['held_out']['commits_indexed']} commit hashes and "
            f"{g['held_out']['content_windows_indexed']} content windows of "
            f"{g['held_out']['files_indexed']} held-out file versions."
        ),
        f"* Secrets: **{done[g['secrets']['passed']]}** — built-in patterns"
        + (f" and {g['secrets']['external_scanner']}" if g["secrets"]["external_scanner"] else "")
        + ".",
        (
            f"* Personal data patterns and names of projects not trained on: "
            f"**{done[g['other']['passed']]}**."
        ),
        "",
        "## What was left out, and why",
        "",
        "Projects:",
        "",
        *(
            f"* {n} — {why}"
            for why, n in sorted(version["projects_skipped"].items(), key=lambda x: -x[1])
        ),
    ]
    cand = version["candidates"]
    for kind in ("file", "session", *KINDS):
        reasons = cand["dropped"].get(kind)
        if not reasons:
            continue
        what = "session records" if kind == "session" else f"{kind} candidates"
        lines += ["", f"{what} ({cand['seen'].get(kind, 0)} seen):", ""]
        lines += [f"* {n} — {why}" for why, n in reasons.items()]
    lines += [
        "",
        "## Using it",
        "",
        (
            "* `train.jsonl`, `validation.jsonl`: one example per line (`messages`, `tools`, "
            "`chat_template_kwargs`). Render with the base model's own chat template; put loss only on "
            "messages with `weight: 1`."
        ),
        (
            "* The split is by project and by time: whole projects and the newest part of each larger "
            "history are validation."
        ),
        (
            "* No general coding examples are mixed in. Some usually are, against forgetting; that is "
            "the trainer's decision."
        ),
        "",
    ]
    return "\n".join(lines)


__all__ = ["render", "stats"]

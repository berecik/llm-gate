# SPDX-License-Identifier: AGPL-3.0-or-later
"""From the manifest to a dataset version.

Order: select projects, index what is held out, mine every project (cached by
its state), pair session logs with commits, let the local model write
questions, filter, remove near-duplicates, split, write — and then check the
written files again. A version directory appears only when both gates pass:

* **held out**: no held-out commit hash or content (:mod:`.heldout`), no commit
  or file the lock does not allow;
* **secrets**: no hit of the built-in patterns nor of ``secret_scanner``.

The same inputs, cache and code give the same bytes; the build time is only in
``version.json``.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from llm_gate.dataset import card, clean, dedup, private
from llm_gate.dataset.commits import mine_commits, owner_commits
from llm_gate.dataset.complete import mine_completions, owned_ranges, state_files
from llm_gate.dataset.example import KINDS, Example, Tally, from_json
from llm_gate.dataset.heldout import HeldOutIndex, build_index
from llm_gate.dataset.localmodel import LocalModel
from llm_gate.dataset.qa import Passage, passages, write_questions
from llm_gate.dataset.settings import DatasetConfig, UsageError
from llm_gate.dataset.sources import (
    Commit,
    Project,
    Repo,
    load_rows,
    project_name,
    select,
    utc,
    walk_plain,
)
from llm_gate.dataset.transcripts import mine_transcripts, session_files
from llm_gate.eval.lock import HeldOutLock, load_lock
from llm_gate.eval.mine import stable_fraction

FORMAT_VERSION = 1
SPLITS = ("train", "validation")
#: Last path parts too common to identify a project of a denied class: such a
#: name needs an explicit form in ``deny_terms``.
GENERIC_NAMES = frozenset(
    [
        "android",
        "ios",
        "macos",
        "linux",
        "windows",
        "web",
        "app",
        "apps",
        "api",
        "core",
        "common",
        "backend",
        "frontend",
        "server",
        "client",
        "proxy",
        "worker",
        "shell",
        "scripts",
        "tests",
        "test",
        "tools",
        "utils",
        "docs",
        "main.py",
        "config.py",
        "readme.md",
        "makefile",
        "dockerfile",
        "docker-compose.yml",
        "pyproject.toml",
        ".gitignore",
        ".gitlab-ci.yml",
        "fastapi",
        "django",
        "flask",
    ]
)


class GateError(RuntimeError):
    """A finished build failed a check; no version was written."""


@dataclass
class Mined:
    project: Project
    state: str  # what the project looked like: commit ids or a file digest
    examples: list[Example]
    tally: Tally
    files: dict[str, str] = field(default_factory=dict)  # the train state's source files
    time: int = 0
    commits: list[Commit] = field(default_factory=list)
    rev: str = ""  # of the train state


def _sha(*parts: str) -> str:
    return hashlib.sha256("\0".join(parts).encode()).hexdigest()


def code_digest() -> str:
    """Hash of this package's sources: a cache entry never outlives its code."""
    here = Path(__file__).parent
    return _sha(*(p.read_text("utf-8") for p in sorted(here.glob("*.py"))))[:16]


def _covers(term: tuple[str, str], row: Mapping[str, Any], name: str) -> bool:
    """Whether a configured term finds the name of the project ``row``."""
    form, value = term
    if form != "path":
        return value.lstrip("._") == name
    want = [p.lstrip("._") for p in value.split("/") if p]
    for place in (row.get("rel"), row.get("path")):
        have = [p.lstrip("._") for p in str(place or "").lower().split("/") if p]
        if have[-len(want) :] == want:
            return True
    return False


def deny_terms(rows: Sequence[Mapping[str, Any]], cfg: DatasetConfig) -> tuple[str, ...]:
    """Names of projects of the denied classes, plus the configured terms. A name
    that is too short or too common to be searched for as it is must be among the
    configured terms, else :class:`UsageError`: no name goes unenforced silently."""

    def trained(r: Mapping[str, Any]) -> bool:  # the manifest's word for this very project
        return r.get("train") in ("yes", True) and "manifest_class" not in r

    ours = {part.lower() for r in rows if trained(r) for part in str(r.get("rel") or "").split("/")}
    skip = GENERIC_NAMES | ours | {g.lower() for g in cfg.generic_names}
    given = [clean.split_term(t) for t in cfg.deny_terms]
    names: set[str] = set()
    missing: set[str] = set()
    for r in rows:
        name = project_name(r).lower().lstrip("._")
        if not name or r.get("class") not in cfg.deny_classes or trained(r):
            continue
        if len(name) >= 5 and name not in skip:
            names.add(name)
        elif not any(_covers(t, r, name) for t in given):
            missing.add(f"{name} ({r.get('id')})")
    if missing:
        raise UsageError(
            "these names of projects that must not appear are too short or too common to search "
            f"for as they are: {', '.join(sorted(missing))}. Add each to dataset.deny_terms as "
            "'word:NAME' (a whole word) or 'path:FOLDER/NAME' (whole parts of its path)"
        )
    return tuple(sorted(names | set(cfg.deny_terms)))


def is_validation_project(project_id: str, cfg: DatasetConfig) -> bool:
    return stable_fraction(f"val:{project_id}") < cfg.limits.val_repo_share


def time_split(commits: Sequence[Commit], cfg: DatasetConfig) -> int:
    """Commit time after which a project's history is validation (0 = none)."""
    if len(commits) < cfg.limits.val_time_min_commits:
        return 0
    times = sorted(c.time for c in commits)
    return times[int(len(times) * (1 - cfg.limits.val_time_share)) - 1]


def _dump(ex: Example) -> dict[str, Any]:
    return ex.to_json(1.0) | {"split": ex.split}


def _load(d: Mapping[str, Any]) -> Example:
    ex = from_json(d)
    ex.split = str(d.get("split") or "train")
    return ex


def mine_project(
    project: Project,
    lock: HeldOutLock,
    cfg: DatasetConfig,
    say: Callable[[str], None],
) -> Mined:
    """Commit and completion examples of one project, from the cache when the
    project, the lock, the limits and this code are unchanged."""
    repo = Repo(project.root) if project.is_git and not project.root.is_file() else None
    commits: list[Commit] = []
    late: Commit | None = None
    split_at = 0
    if repo is not None:
        allowed = repo.trainable(project.id, lock)
        history = [c for c in repo.commits() if c.sha in allowed]
        late = history[0] if history else None
        commits = owner_commits(repo, project, lock, Tally())
        split_at = time_split(commits, cfg)
        state = late.sha if late else "no commit before the cut-off"
    else:
        digest = hashlib.sha256()
        for rel, p, mtime in walk_plain(project, lock):
            digest.update(f"{rel}\0{p.stat().st_size}\0{int(mtime)}\n".encode())
        state = "files:" + digest.hexdigest()[:16]
    early = late
    if repo is not None and split_at:
        early = next((c for c in history if c.time <= split_at), late)
    files: dict[str, str] = {}
    tally = Tally()

    def drop(why: str) -> None:
        tally.drop("file", why)

    if repo is None or early is not None:
        files = state_files(project, lock, cfg, repo, early.sha if early else "", drop)
    when = early.time if early else 0
    key = _sha(
        code_digest(),
        project.id,
        state,
        lock.lock_id,
        json.dumps(asdict(cfg.limits), sort_keys=True),
        json.dumps([sorted(project.blocked), project.nested, sorted(project.owners)]),
        cfg.ai_coauthored,
        json.dumps([cfg.owner_names, project.row.get("class"), project.sole_author]),
        json.dumps(cfg.ai_trailers),
    )
    path = cfg.cache / "projects" / f"{key[:32]}.json.gz"
    if path.exists():
        with gzip.open(path, "rt", encoding="utf-8") as f:
            d = json.load(f)
        examples = [_load(x) for x in d["examples"]]
        tally = Tally.from_json(d["tally"])
    else:
        tally.see("file", len(files) + sum(tally.dropped.get("file", Counter()).values()))
        examples = []
        if repo is not None:
            mined = mine_commits(repo, project, lock, cfg, tally)
            for ex in mined:
                ex.split = "validation" if split_at and ex.time > split_at else "train"
            examples += mined
        rev = early.sha if early else ""
        done, known = mine_completions(project, files, cfg, tally, time=when, repo=repo, rev=rev)
        examples += done
        if repo is not None and late is not None and early is not None and late.sha != early.sha:
            newer = state_files(project, lock, cfg, repo, late.sha)
            new, _ = mine_completions(
                project,
                newer,
                cfg,
                tally,
                time=late.time,
                repo=repo,
                rev=late.sha,
                known=known,
                share=cfg.limits.val_time_share * 1.5,
            )
            for ex in new:
                ex.split = "validation"
            examples += new
        private.make_dir(path.parent)
        with private.open_file(path) as raw, gzip.open(raw, "wt", encoding="utf-8") as f:
            json.dump({"examples": [_dump(e) for e in examples], "tally": tally.to_json()}, f)
    if repo is not None:
        repo.close()
    n = Counter(e.kind for e in examples)
    say(f"{project.id}: {n['commit']} commits, {n['completion']} completions")
    return Mined(project, state, examples, tally, files, when, commits, early.sha if early else "")


def _passages(m: Mined) -> list[Passage]:
    repo = Repo(m.project.root) if m.rev else None
    try:
        return passages(m.project, m.files, owned_ranges(m.project, repo, m.rev))
    finally:
        if repo is not None:
            repo.close()


# -- filters ------------------------------------------------------------------------
@dataclass
class Checks:
    deny: re.Pattern[str] | None
    held_out: HeldOutIndex
    lock: HeldOutLock

    def text_reason(self, text: str) -> str:
        """Why a text may not even be shown to the local model (``""`` = it may)."""
        if hits := clean.secret_hits(text):
            return f"secret-shaped string ({hits[0]})"
        if hits := clean.personal_hits(text):
            return f"personal data ({hits[0]})"
        if self.deny and self.deny.search(text):
            return "names a project that is not trained on"
        if hits := self.held_out.hits([text]):
            return f"held-out material ({hits[0]})"
        return ""

    def reason(self, ex: Example) -> str:
        """Why an example may not be in a dataset (``""`` = it may)."""
        text = ex.text()
        if hits := clean.secret_hits(text):
            return f"secret-shaped string ({hits[0]})"
        if hits := clean.personal_hits(text):
            return f"personal data ({hits[0]})"
        target = ex.target()
        if clean.STAND_IN_EMAIL in target or clean.STAND_IN_PHONE in target:
            return "the target needs an address or phone number that was replaced"
        if self.deny and self.deny.search(text):
            return "names a project that is not trained on"
        if not self.lock.allows_training(ex.project, utc(ex.time)):
            return "not allowed by the held-out lock"
        if hits := self.held_out.example_hits(ex):
            return f"held-out material ({hits[0]})"
        return ""


def scan(command: Sequence[str], examples: Iterable[Example]) -> set[str]:
    """Ids of examples the external scanner reports. The command gets ``{path}``
    (a directory with one file per example) and ``{report}`` (a JSON list of
    findings with a ``File`` each, the gitleaks format)."""
    texts = {}
    if command:
        for ex in examples:
            raw = json.dumps(ex.messages, ensure_ascii=False)
            texts[ex.id] = ex.text() + "\n" + raw
    return scan_texts(command, texts)


def scan_texts(command: Sequence[str], texts: Mapping[str, str]) -> set[str]:
    """:func:`scan` for texts by key (a file name each)."""
    if not command or not texts:
        return set()
    with tempfile.TemporaryDirectory(prefix="llm-gate-scan-") as tmp:
        root = Path(tmp) / "examples"
        private.make_dir(root)
        report = Path(tmp) / "report.json"
        for key, text in texts.items():
            private.write_text(root / f"{key}.txt", text)
        argv = [a.format(path=root, report=report) for a in command]
        proc = subprocess.run(argv, capture_output=True, check=False)
        if not report.exists():
            raise GateError(f"the secret scanner wrote no report (exit code {proc.returncode})")
        found = json.loads(report.read_text("utf-8") or "[]") or []
        return {Path(str(f.get("File"))).stem for f in found} & texts.keys()


def deduplicate(examples: list[Example], cfg: DatasetConfig, tally: Tally) -> list[Example]:
    """Near-duplicates out. Training before validation, a request in the owner's
    words before the bare commit, older before newer."""
    rank = {"transcript": 0, "commit": 1, "completion": 2, "question": 3}
    kept: list[Example] = []
    for group in (("transcript", "commit"), ("completion",), ("question",)):
        items = [e for e in examples if e.kind in group]
        items.sort(key=lambda e: (e.split != "train", rank[e.kind], e.time, e.project, e.id))
        same = dedup.near_duplicates([e.target() for e in items], cfg.limits.near_duplicate)
        for i, e in enumerate(items):
            if i in same:
                other = "another project" if items[same[i]].project != e.project else "itself"
                tally.drop(e.kind, f"near-duplicate (of {other})")
            else:
                kept.append(e)
    return kept


# -- versions --------------------------------------------------------------------------
def _write_split(path: Path, examples: Sequence[Example], cfg: DatasetConfig) -> str:
    digest = hashlib.sha256()
    with private.open_file(path) as f:
        for ex in examples:
            d = ex.to_json(cfg.limits.chars_per_token)
            line = json.dumps(d, ensure_ascii=False).encode() + b"\n"
            digest.update(line)
            f.write(line)
    return digest.hexdigest()


def read_split(path: Path) -> list[Example]:
    out = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            out.append(from_json(json.loads(line)))
    return out


def verify(directory: Path, checks: Checks, command: Sequence[str]) -> dict[str, Any]:
    """Both gates over the files of a version, read back from disk."""
    examples = [e for s in SPLITS for e in read_split(directory / f"{s}.jsonl")]
    bad: Counter[str] = Counter()
    for ex in examples:
        if why := checks.reason(ex):
            bad[why] += 1
    scanned = scan(command, examples)
    if scanned:
        bad["secret (external scanner)"] += len(scanned)
    held = sum(n for why, n in bad.items() if "held-out" in why)
    return {
        "examples_checked": len(examples),
        "held_out": {
            "passed": held == 0,
            "commits_indexed": len(checks.held_out.commits),
            "content_windows_indexed": len(checks.held_out.content),
            "files_indexed": checks.held_out.files,
            "repositories": len(checks.held_out.repos),
        },
        "secrets": {
            "passed": not any(why.startswith("secret") for why in bad),
            "external_scanner": Path(command[0]).name if command else "",
        },
        "other": {"passed": not any(why.startswith(("personal", "names")) for why in bad)},
        "failures": dict(bad),
        "passed": not bad,
    }


def changes(old: Path, new: Path) -> dict[str, Any]:
    """What changed from version ``old`` to version ``new``."""
    va, vb = (json.loads((d / "version.json").read_text("utf-8")) for d in (old, new))
    ea, eb = ({e.id: e for s in SPLITS for e in read_split(d / f"{s}.jsonl")} for d in (old, new))
    pa, pb = va["projects"], vb["projects"]
    added, removed = sorted(eb.keys() - ea.keys()), sorted(ea.keys() - eb.keys())
    return {
        "from": va["name"],
        "to": vb["name"],
        "lock_changed": va["lock_id"] != vb["lock_id"],
        "code_changed": va["code"] != vb["code"],
        "config_changed": va["config"] != vb["config"],
        "projects_added": sorted(pb.keys() - pa.keys()),
        "projects_removed": sorted(pa.keys() - pb.keys()),
        "projects_changed": sorted(k for k in pa.keys() & pb.keys() if pa[k] != pb[k]),
        "examples_kept": len(ea.keys() & eb.keys()),
        "added_by_kind": dict(sorted(Counter(eb[i].kind for i in added).items())),
        "removed_by_kind": dict(sorted(Counter(ea[i].kind for i in removed).items())),
        "added": added,
        "removed": removed,
    }


def build(
    cfg: DatasetConfig,
    name: str,
    *,
    ask: Callable[[str], LocalModel | None] = lambda _: None,
    since: str = "",
    say: Callable[[str], None] = lambda _: None,
) -> Path:
    """Build version ``name``; returns its directory. ``ask`` makes the client of
    a local model by name (``None`` = no model, no generated questions)."""
    if not re.fullmatch(r"[\w][\w.-]*", name):
        raise ValueError(f"not a version name: {name!r}")
    final = cfg.datasets / name
    if final.exists():
        raise FileExistsError(f"{final} exists; versions are never overwritten")
    if since and not (cfg.datasets / since / "version.json").exists():
        raise FileNotFoundError(f"no version {since!r} to compare with")
    rows = load_rows(cfg)
    names = deny_terms(rows, cfg)
    if n := private.tighten_known(cfg.datasets, cfg.cache):
        say(f"{n} files and directories of earlier builds were open to other users; now not")
    private.make_dir(cfg.datasets)
    private.make_dir(cfg.cache)
    lock = load_lock(cfg.lock)
    sel = select(rows, lock, cfg)
    say(f"{len(sel.projects)} projects; lock {lock.lock_id}")
    held = build_index(lock, sel.projects, cfg.heldout_sources)
    say(f"held out: {len(held.commits)} commits, {len(held.content)} content windows")
    checks = Checks(clean.deny_regex(names), held, lock)
    tally = Tally()
    examples: list[Example] = []
    mined = [mine_project(p, lock, cfg, say) for p in sel.projects]
    for m in mined:
        tally.add(m.tally)
        examples += m.examples

    # what the owner asked agents for
    logs = session_files(cfg.sessions)
    if logs:
        strict = clean.deny_regex(
            names + tuple(project_name(r) for r in rows if lock.repo_held_out(str(r.get("id"))))
        )
        repos = [(m.project, Repo(m.project.root), m.commits) for m in mined if m.commits]
        judge = ask(cfg.session_judge) if cfg.session_judge else None

        def refuse(text: str) -> str:
            if why := checks.text_reason(text):
                return why
            hit = scan_texts(cfg.secret_scanner, {"request": text})
            return "secret (external scanner)" if hit else ""

        found = mine_transcripts(
            logs, repos, lock, cfg, tally, deny=strict, judge=judge, refuse=refuse, progress=say
        )
        for why, n in tally.dropped.get("session", Counter()).most_common():
            say(f"session records dropped: {n} — {why}")
        splits = {m.project.id: time_split(m.commits, cfg) for m in mined}
        for ex in found:
            at = splits[ex.project]
            ex.split = "validation" if at and ex.time > at else "train"
        examples += found
        for _, r, _ in repos:
            r.close()

    writer = ask(cfg.qa.model) if cfg.qa.model else None
    if writer is not None:
        examples += write_questions(
            [(m.project, m.files, _passages(m), m.time) for m in mined],
            writer,
            cfg.qa,
            tally,
            checks.reason,
            say,
            refuse_text=checks.text_reason,
            scan=lambda texts: scan_texts(cfg.secret_scanner, texts),
        )

    good: list[Example] = []
    for ex in examples:
        if why := checks.reason(ex):
            tally.drop(ex.kind, why)
            continue
        if is_validation_project(ex.project, cfg):
            ex.split = "validation"
        good.append(ex)
    good = deduplicate(good, cfg, tally)
    leaked = scan(cfg.secret_scanner, good)
    for ex in good:
        if ex.id in leaked:
            tally.drop(ex.kind, "secret (external scanner)")
    good = [e for e in good if e.id not in leaked]
    good.sort(key=lambda e: (KINDS.index(e.kind), e.project, e.time, e.id))
    say(f"{len(good)} examples; writing and checking")

    staging = cfg.datasets / f".{name}.building"
    shutil.rmtree(staging, ignore_errors=True)
    private.make_dir(staging)
    try:
        digests = {
            s: _write_split(staging / f"{s}.jsonl", [e for e in good if e.split == s], cfg)
            for s in SPLITS
        }
        gates = verify(staging, checks, cfg.secret_scanner)
        if not gates["passed"]:
            raise GateError(f"the built dataset failed its checks: {gates['failures']}")
        places = {"datasets", "cache", "manifest", "lock"}
        settings = {k: v for k, v in asdict(cfg).items() if k not in places}
        version = {
            "format": FORMAT_VERSION,
            "name": name,
            "created": datetime.now(UTC).isoformat(timespec="seconds"),
            "lock_id": lock.lock_id,
            "cutoff": lock.cutoff,
            "manifest_sha256": hashlib.sha256(cfg.manifest.read_bytes()).hexdigest(),
            "code": code_digest(),
            "config": _sha(json.dumps(settings, sort_keys=True, default=str))[:16],
            "projects": {m.project.id: m.state for m in mined},
            "projects_skipped": dict(sel.skipped),
            "sha256": digests,
            "gates": gates,
            "candidates": tally.to_json(),
            "models": sorted({m for m in (cfg.qa.model, cfg.session_judge) if m}),
            "stats": card.stats(good, cfg.limits.chars_per_token),
        }
        private.write_text(
            staging / "version.json", json.dumps(version, indent=1, ensure_ascii=False) + "\n"
        )
        private.write_text(staging / "DATA-CARD.md", card.render(version, cfg))
        if since:
            diff = changes(cfg.datasets / since, staging)
            private.write_text(
                staging / f"changes-since-{since}.json", json.dumps(diff, indent=1) + "\n"
            )
        staging.rename(final)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return final


def checks_for(cfg: DatasetConfig) -> Checks:
    """The gates' inputs, to check an existing version again."""
    rows = load_rows(cfg)
    lock = load_lock(cfg.lock)
    names = deny_terms(rows, cfg)
    sel = select(rows, lock, cfg)
    held = build_index(lock, sel.projects, cfg.heldout_sources)
    return Checks(clean.deny_regex(names), held, lock)


__all__ = [
    "Checks",
    "GateError",
    "build",
    "changes",
    "checks_for",
    "deduplicate",
    "deny_terms",
    "read_split",
    "scan",
    "scan_texts",
    "verify",
]

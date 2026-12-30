# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate-rag`` — the knowledge base: plan / index / search / status / collect.

    llm-gate-rag plan
    llm-gate-rag index [--source S] [--refresh hourly]
    llm-gate-rag search "jak działa bramka" [--no-private]
    llm-gate-rag status
    llm-gate-rag collect   # system-state snapshot only

(``python -m llm_gate.knowledge`` works too.)

Exit 0 on success; ``index`` writes ``<rag>/last-index.json`` for the reports.
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
import time
from pathlib import Path
from typing import Any

from llm_gate.knowledge.chunker import kind_of
from llm_gate.knowledge.knowledge import Knowledge
from llm_gate.knowledge.sources import SizeSkips, Source, iter_files
from llm_gate.paths import state_root

log = logging.getLogger("llm_gate.knowledge.cli")


def _collector(k: Knowledge) -> Any:
    def collect(src: Source) -> None:
        if src.collect != "system" or not src.roots:
            return
        from llm_gate.knowledge.system_state import (
            collect as run,
        )

        run(
            src.roots[0],
            report_dirs=list(src.attrs.get("report_dirs") or []),
            units=[str(u) for u in (src.attrs.get("units") or [])],
            private_dirs=[Path(str(p)).expanduser() for p in (src.attrs.get("private_dirs") or [])],
            title=str(src.attrs.get("title") or "Stan systemu"),
        )

    return collect


def cmd_plan(k: Knowledge) -> int:
    total_chunks = 0
    for src in k.sources:
        if not src.enabled:
            print(f"{src.name:10s} disabled")
            continue
        files = size = 0
        kinds: dict[str, int] = {}
        t0 = time.monotonic()
        too_big = SizeSkips()
        for _root, path in iter_files(src, skipped=too_big):
            files += 1
            try:
                size += path.stat().st_size
            except OSError:
                pass
            kd = kind_of(path)
            kinds[kd] = kinds.get(kd, 0) + 1
        est = int(size / max(1, k.chunk_chars * 0.8))
        total_chunks += est
        roots = ", ".join(str(r) + ("" if r.is_dir() else " (missing)") for r in src.roots)
        print(
            f"{src.name:10s} {'private' if src.private else 'shared ':7s} {files:7d} files "
            f"{size / 1e6:9.1f} MB ~{est:7d} chunks  {kinds}  [{time.monotonic() - t0:.0f}s] "
            f"{roots}"
        )
        if too_big.count:
            print(
                f"{'':10s} {too_big.count} file(s) over {src.max_bytes // 1024} KB skipped, "
                f"largest {too_big.largest_path} ({too_big.largest / 1e6:.1f} MB)"
            )
    # bge-m3, order of magnitude: a 24 GB desktop GPU ~300 chunks/s, an iGPU ~25/s
    print(
        f"total ~{total_chunks} chunks: desktop GPU ≈ {total_chunks / 300 / 60:.0f} min, "
        f"iGPU alone ≈ {total_chunks / 25 / 3600:.1f} h"
    )
    return 0


def _past(until: str) -> bool:
    """True once the wall clock reaches ``until`` (HH:MM) — a night run that
    started at 03:00 with --until 07:00 stops at 07:00, not at the next 07:00."""
    if not until:
        return False
    h, m = (int(x) for x in until.split(":"))
    now = time.localtime()
    return (now.tm_hour * 60 + now.tm_min - h * 60 - m) % (24 * 60) < 12 * 60


def cmd_index(k: Knowledge, names: list[str], refresh: str, no_embed: bool, until: str = "") -> int:
    stopping = {"v": False}

    def _stop(*_a: Any) -> None:
        stopping["v"] = True

    signal.signal(signal.SIGTERM, _stop)

    def stop() -> bool:
        return stopping["v"] or _past(until)

    picked = [
        s
        for s in k.sources
        if s.enabled
        and (not names or s.name in names)
        and (not refresh or s.refresh == refresh or (refresh == "nightly"))
    ]
    results = []
    for src in picked:
        if stop():
            break
        log.info("indexing %s …", src.name)
        st = k.index(src, stop=stop, embed=not no_embed, collect=_collector(k))
        log.info("%s: %s", src.name, st.as_dict())
        results.append(st.as_dict())
    at = time.strftime("%Y-%m-%dT%H:%M:%S")
    keys = ["last_index"]
    if not names and refresh != "hourly" and not stop():
        keys.append("last_index:nightly")  # every source, to the end (`llm-gate health`)
    k.store.db.executemany(
        "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", [(key, at) for key in keys]
    )
    k.store.db.commit()
    (k.root / "last-index.json").write_text(
        json.dumps(
            {
                "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "refresh": refresh or "all",
                "sources": results,
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    return 0


def cmd_search(
    k: Knowledge,
    query: str,
    top_k: int,
    no_private: bool,
    as_json: bool,
    sources: list[str],
    project: list[str] | None = None,
    lang: list[str] | None = None,
    path: list[str] | None = None,
    kind: list[str] | None = None,
) -> int:
    hits = k.search(
        query,
        top_k=top_k,
        include_private=not no_private,
        sources=sources or None,
        project=project or None,
        language=lang or None,
        path=path or None,
        kind=kind or None,
        caller="cli",
    )
    if as_json:
        print(json.dumps([h.as_dict() for h in hits], ensure_ascii=False, indent=1))
        return 0
    for h in hits:
        cos = f"{h.cos:.3f}" if h.cos is not None else "  –  "
        flag = "P" if h.private else " "
        where = f"{h.project}/{h.relpath}" if h.project and h.relpath else h.path
        print(f"{flag} {cos} {h.title}  ({where}:{h.start}-{h.end})")
        print("    " + h.text[:240].replace("\n", " ⏎ "))
    if not hits:
        print("(nothing above the floor)")
    return 0


def cmd_code_eval(k: Knowledge, sources: list[str], rebuild: bool, per_lang: int) -> int:
    """Local code retrieval test: build (or reuse) eval/code-questions.jsonl from the
    indexed code files, then print recall@5 / MRR@10 per language."""
    from llm_gate.knowledge import code_eval
    from llm_gate.knowledge.code_chunker import language_of

    path = k.root / "eval" / "code-questions.jsonl"
    if rebuild or not path.exists():
        names = sources or [s.name for s in k.sources if s.code and s.enabled]
        files = [
            Path(str(r[0]))
            for r in k.store.db.execute(
                f"SELECT path FROM files WHERE source IN ({','.join('?' * len(names))})", names
            )
            if language_of(str(r[0]))
        ]
        code_eval.write(code_eval.build(files, per_lang=per_lang), path)
    qs = [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]
    res = code_eval.evaluate(qs, lambda q: k.search(q, top_k=10, caller="code-eval"))
    print(json.dumps(res, indent=1))
    return 0


def cmd_archive_plan(manifest: Path, host: str) -> int:
    """Print what a read-only pull would copy (nothing is copied)."""
    from llm_gate.knowledge.manifest import (
        load_manifest,
        pull_plan,
    )

    entries = load_manifest(manifest)
    if not entries:
        print(f"no manifest at {manifest} (see docs/KNOWLEDGE.md, the project manifest)")
        return 1
    rows = pull_plan(entries, host=host)
    total = sum(b for _e, b in rows)
    for e, b in rows:
        print(f"{b / 1e6:10.1f} MB  {e.rag:7s} {e.origin:9s} {e.id}  {e.path}")
    print(
        f"{len(rows)} project(s), {total / 1e9:.2f} GB on {host} (manifest sizes; "
        f"the pull copies indexable files only)"
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(prog="llm-gate-rag")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan", help="count files/chunks per source (dry run)")
    pi = sub.add_parser("index", help="index sources (incremental)")
    pi.add_argument("--source", action="append", default=[])
    pi.add_argument("--refresh", choices=["hourly", "nightly"], default="")
    pi.add_argument("--no-embed", action="store_true", help="text + FTS only")
    pi.add_argument(
        "--until",
        default="",
        metavar="HH:MM",
        help="stop cleanly at this time (the night window end)",
    )
    ps = sub.add_parser("search")
    ps.add_argument("query")
    ps.add_argument("-k", "--top-k", type=int, default=6)
    ps.add_argument("--no-private", action="store_true")
    ps.add_argument("--source", action="append", default=[])
    ps.add_argument("--json", action="store_true")
    ps.add_argument("--project", action="append", default=[])
    ps.add_argument("--lang", action="append", default=[])
    ps.add_argument("--path", action="append", default=[], help="glob or prefix")
    ps.add_argument("--kind", action="append", default=[], help="text|code|commit|transcript")
    pc = sub.add_parser("code-eval", help="local code retrieval test (recall@5, MRR@10)")
    pc.add_argument("--source", action="append", default=[])
    pc.add_argument("--rebuild", action="store_true")
    pc.add_argument("--per-lang", type=int, default=60)
    pa = sub.add_parser(
        "archive-plan", help="what a read-only pull of a host's rag-allowed projects would copy"
    )
    pa.add_argument("--manifest", default="", help="default: <state>/corpus/manifest.jsonl")
    pa.add_argument("--host", required=True, help="the manifest host to plan a pull from")
    sub.add_parser("status")
    sub.add_parser("collect", help="write the system-state snapshot only")
    sub.add_parser("tune", help="re-weigh the search on the stored test questions")
    a = ap.parse_args(argv)
    if a.cmd == "archive-plan":
        return cmd_archive_plan(
            Path(a.manifest).expanduser()
            if a.manifest
            else state_root() / "corpus" / "manifest.jsonl",
            a.host,
        )
    k = Knowledge()
    if a.cmd == "plan":
        return cmd_plan(k)
    if a.cmd == "index":
        return cmd_index(k, a.source, a.refresh, a.no_embed, a.until)
    if a.cmd == "search":
        return cmd_search(
            k, a.query, a.top_k, a.no_private, a.json, a.source, a.project, a.lang, a.path, a.kind
        )

    if a.cmd == "code-eval":
        return cmd_code_eval(k, a.source, a.rebuild, a.per_lang)
    if a.cmd == "status":
        print(json.dumps(k.status(), ensure_ascii=False, indent=1))
        return 0
    if a.cmd == "tune":
        from llm_gate.knowledge.tuning import tune

        out = tune(k)
        print(json.dumps(out, ensure_ascii=False, indent=1))
        return 75 if out.get("without_vector") else 0  # EX_TEMPFAIL: not now
    if a.cmd == "collect":
        for src in k.sources:
            _collector(k)(src)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: AGPL-3.0-or-later
"""Knowledge facade — index, search and prompt context over your machines' files.

One object used by every caller: the ``llm-gate-rag`` CLI and timers
(indexing), the gateway (the chat and RAG models, ``/v1/rag/search``, MCP) and
any program that imports it (e.g. a voice assistant answering open questions).

Privacy: passages of a ``private`` source (personal notes, home documents, an
assistant's memory or transcripts) go to local models only. The
context therefore comes in two variants — ``local`` (everything) and ``cloud``
(shareable passages only) — and when the best passage is private the turn is
marked ``local_only`` so the caller skips the cloud backends altogether.
"""

from __future__ import annotations

import concurrent.futures
import hashlib
import hmac
import json
import logging
import os
import secrets
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime
from pathlib import Path
from typing import Any

from llm_gate.knowledge import gitmeta
from llm_gate.knowledge.chunker import (
    Chunk,
    chunk_text,
    chunk_transcripts,
    read_document,
)
from llm_gate.knowledge.code_chunker import chunk_code, language_of
from llm_gate.knowledge.secrets import redact
from llm_gate.knowledge.sources import (
    SizeSkips,
    Source,
    folders_of,
    iter_files,
    load_sources,
    projects_containing,
)
from llm_gate.knowledge.store import Filters, Hit, Store
from llm_gate.paths import state_root

log = logging.getLogger("llm_gate.knowledge")

# Unembedded chunks may still answer when they are among the best BM25 hits.
LEXICAL_ONLY_TOP = 3
# Share of a question's RAG budget that may go to embedding the question.
QUERY_EMBED_SHARE = 0.6

SEARCH_DEFAULTS: dict[str, float] = {
    "top_k": 6,
    "max_chars": 2400,
    "min_cos": 0.45,
    "w_vec": 1.0,
    "w_fts": 1.0,
    "k_rrf": 60,
    "budget_ms": 400,
    "pool_n": 50,
}
# Bumped when the way a source is cut changes: every file of the source is
# re-chunked once (unchanged chunks keep their vectors).
CHUNKER_VERSION = "2026-12-23.code1"
# The nightly tuning loop may move these within fixed bounds only.
TUNING_BOUNDS: dict[str, tuple[float, float]] = {
    "min_cos": (0.30, 0.65),
    "w_vec": (0.3, 2.0),
    "w_fts": (0.0, 2.0),
    "top_k": (3, 10),
}


def default_root() -> Path:
    """``<state>/rag`` (see :func:`llm_gate.paths.state_root`)."""
    return state_root() / "rag"


@dataclass
class KnowledgeContext:
    local: str = ""  # prompt block for local/LAN models
    cloud: str = ""  # prompt block for cloud models (no private)
    local_only: bool = False  # best evidence is private → skip the cloud
    hits: list[Hit] = field(default_factory=list)

    @property
    def sources(self) -> list[str]:
        return [f"{h.path}:{h.start}-{h.end}" for h in self.hits]


@dataclass
class IndexStats:
    source: str
    files_seen: int = 0
    files_indexed: int = 0
    files_removed: int = 0
    files_skipped: int = 0
    files_too_big: int = 0
    commits: int = 0
    chunks: int = 0
    embedded: int = 0
    pending: int = 0
    seconds: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return dict(self.__dict__)


class Knowledge:
    def __init__(
        self,
        cfg: Any = None,
        *,
        store: Store | None = None,
        embedder: Any = None,
        root: Path | None = None,
    ) -> None:
        if cfg is None:
            from llm_gate.config import load

            cfg = load("rag")
        self.cfg = cfg
        get = cfg.get if hasattr(cfg, "get") else (lambda _k, d=None: d)
        self.enabled = bool(get("enabled", False))
        conf_root = str(get("store", "") or "")
        self.root = root or (Path(os.path.expanduser(conf_root)) if conf_root else default_root())
        self.sources: list[Source] = load_sources(cfg)
        idx = get("index", {}) or {}
        self.chunk_chars = int(idx.get("chunk_chars", 2400))
        self.max_chunks_per_run = int(idx.get("max_chunks_per_run", 200_000))
        self._search_cfg = {**SEARCH_DEFAULTS, **(get("search", {}) or {})}
        # Metadata-only search log, the raw material for learning
        # from use: which chunks were offered, for which (hashed) question.
        self.log_usage = bool((get("search", {}) or {}).get("log_usage", False))
        emb = get("embed", {}) or {}
        self._embed_cfg = emb
        self._store = store
        self._embedder = embedder
        # 4: a slow query embedding left running must not starve the next search.
        self._pool = concurrent.futures.ThreadPoolExecutor(max_workers=4, thread_name_prefix="rag")

    # -- lazy parts ------------------------------------------------------------------
    @property
    def store(self) -> Store:
        if self._store is None:
            self._store = Store(self.root)
        return self._store

    @property
    def embedder(self) -> Any:
        if self._embedder is None:
            from llm_gate.knowledge.embed import PoolEmbedder

            night = str(self._embed_cfg.get("night", "23-07")).split("-")
            self._embedder = PoolEmbedder.from_mesh(
                category=str(self._embed_cfg.get("category", "embed")),
                night=(int(night[0]), int(night[1])),
            )
            self._embedder.batch = int(self._embed_cfg.get("batch", 32))
        return self._embedder

    def search_params(self) -> dict[str, float]:
        """Config search params, overlaid by the nightly-tuned values."""
        params = dict(self._search_cfg)
        try:
            tuned = json.loads((self.root / "tuning.json").read_text(encoding="utf-8"))
            for k, (lo, hi) in TUNING_BOUNDS.items():
                if k in tuned:
                    params[k] = min(hi, max(lo, float(tuned[k])))
        except (OSError, ValueError, TypeError):
            pass
        return params

    def source(self, name: str) -> Source | None:
        return next((s for s in self.sources if s.name == name), None)

    # -- indexing ----------------------------------------------------------------------
    def index(
        self,
        src: Source,
        *,
        stop: Callable[[], bool] = lambda: False,
        embed: bool = True,
        collect: Callable[[Source], None] | None = None,
    ) -> IndexStats:
        t0 = time.monotonic()
        st = IndexStats(src.name)
        if collect is not None and src.collect:
            collect(src)
        if n := self.store.set_private(src.name, src.private):
            log.info(
                "%s: %d chunk(s) are now %s", src.name, n, "private" if src.private else "shared"
            )
        known = self.store.file_state(src.name)
        version = self._chunker_version(src)
        vkey = f"chunker:{src.name}"
        row = self.store.db.execute("SELECT value FROM meta WHERE key=?", (vkey,)).fetchone()
        rechunk = (row[0] if row else "") != version and bool(known)
        if rechunk:
            log.info("%s: chunking changed (%s) — every file is re-cut once", src.name, version)
        seen: set[str] = set()
        budget = self.max_chunks_per_run
        too_big = SizeSkips()
        repos = _RepoCache(src)
        for root, path in self._walk(src, too_big, repos):
            if stop() or budget <= 0:
                break
            key = str(path)
            seen.add(key)
            st.files_seen += 1
            try:
                s = path.stat()
            except OSError:
                continue
            if not rechunk and known.get(key) == (s.st_mtime, s.st_size):
                continue
            text = read_document(path)
            if not text or not text.strip():
                st.files_skipped += 1
                self.store.replace_file(src.name, key, s.st_mtime, s.st_size, [])
                continue
            label = f"{root.name}/{path.relative_to(root).as_posix()}"
            if src.fmt == "transcripts":
                chunks = chunk_transcripts(
                    text,
                    path=key,
                    source=src.name,
                    private=src.private,
                    max_chars=self.chunk_chars,
                    label=label,
                    owner_sim=float(src.attrs.get("owner_sim", 0.45)),
                )
            else:
                chunks = self._chunks(src, root, path, text, label, repos)
            self.store.replace_file(src.name, key, s.st_mtime, s.st_size, chunks)
            st.files_indexed += 1
            st.chunks += len(chunks)
            budget -= len(chunks)
        st.files_too_big = too_big.count
        too_big.warn(src.name, src.max_bytes // 1024)
        if src.git_history and not stop() and budget > 0:
            st.commits, budget = self._index_history(
                src, repos, known, seen, budget, rechunk=rechunk
            )
            st.chunks += st.commits
        if not stop() and budget > 0:
            # Files gone from disk (or now excluded / aged out) leave the index.
            # A root that is missing or empty is a disk that isn't mounted, not
            # a deleted collection: what was indexed from it stays.
            away = [r for r in src.roots if _is_away(r)]
            gone = [p for p in known if p not in seen and not any(_under(p, r) for r in away)]
            for r in away:
                if n := sum(_under(p, r) for p in known):
                    log.warning(
                        "%s: %s is missing or empty — keeping its %d indexed file(s)",
                        src.name,
                        r,
                        n,
                    )
            st.files_removed = self.store.remove_files(gone)
            with self.store.db:
                self.store.db.execute(
                    "INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (vkey, version)
                )
        if embed:
            st.embedded, st.pending = self.embed_pending(src.name, stop=stop)
        self.store.export_vectors(src.name)
        st.seconds = round(time.monotonic() - t0, 1)
        return st

    def _chunker_version(self, src: Source) -> str:
        return (
            f"{CHUNKER_VERSION}:{int(src.code)}:{src.project_from}:{int(src.git_history)}:"
            f"{self.chunk_chars}"
        )

    def _walk(
        self, src: Source, too_big: SizeSkips, repos: _RepoCache
    ) -> Iterator[tuple[Path, Path]]:
        """``iter_files``, minus the files an ``own-fork`` project's owner never touched."""
        for root, path in iter_files(src, skipped=too_big):
            pr = src.projects.get(str(root))
            if pr is not None and pr.origin == "own-fork":
                touched = repos.touched(root)
                if path.relative_to(root).as_posix() not in touched:
                    continue
            yield root, path

    def _chunks(
        self, src: Source, root: Path, path: Path, text: str, label: str, repos: _RepoCache
    ) -> list[Chunk]:
        rel = path.relative_to(root).as_posix()
        key = str(path)
        lang = language_of(path) if src.code else ""
        project = src.project_of(root, rel)
        prel = src.project_relpath(root, rel)
        date = repos.file_date(root, rel) if src.code else ""
        if lang:
            return chunk_code(
                text,
                path=key,
                source=src.name,
                private=src.private,
                project=project,
                relpath=prel,
                lang=lang,
                max_chars=self.chunk_chars,
                label=label,
                commit_date=date,
            )
        chunks = chunk_text(
            text,
            path=key,
            source=src.name,
            private=src.private,
            max_chars=self.chunk_chars,
            label=label,
        )
        if project or prel:
            # Prose keeps its text (and so its vectors); only metadata is added.
            chunks = [
                replace(c, project=project, relpath=prel if project else "", commit_date=date)
                for c in chunks
            ]
        return chunks

    def _index_history(
        self,
        src: Source,
        repos: _RepoCache,
        known: dict[str, tuple[float, int]],
        seen: set[str],
        budget: int,
        *,
        rechunk: bool,
    ) -> tuple[int, int]:
        """The owner's commits of every repository of the source, one chunk each."""
        authors = list(src.git_authors) or gitmeta.default_authors()
        total = 0
        for repo, project in repos.repositories():
            key = str(repo / gitmeta.HISTORY_KEY)
            state = gitmeta.head_state(repo)
            if state is None:
                continue
            seen.add(key)
            if not rechunk and known.get(key) == state:
                continue
            chunks = gitmeta.history_chunks(
                repo,
                gitmeta.owner_commits(repo, authors),
                source=src.name,
                private=src.private,
                project=project,
            )
            self.store.replace_file(src.name, key, state[0], state[1], chunks)
            total += len(chunks)
            budget -= len(chunks)
            if budget <= 0:
                break
        return total, budget

    def embed_pending(
        self, source: str, *, stop: Callable[[], bool] = lambda: False, chunk: int = 2048
    ) -> tuple[int, int]:
        """Embed chunks without a vector, through the compute pool."""
        done = 0
        emb = self.embedder
        if not emb.available:
            log.warning("no embedding worker allowed now — %s stays lexical-only", source)
            return 0, self.store.count_missing(source)
        failed: set[int] = set()
        while not stop():
            rows = [
                r
                for r in self.store.missing_vectors(source, chunk + len(failed))
                if r[0] not in failed
            ][:chunk]
            if not rows:
                break
            ids = [i for i, _ in rows]
            texts = [t for _, t in rows]
            results = emb.embed_many(texts, stop=stop)
            b = emb.batch
            for k, vecs in enumerate(results):
                part = ids[k * b : (k + 1) * b]
                if vecs is None:
                    failed.update(part)
                    continue
                self.store.set_vectors(part, vecs)
                done += len(part)
            if all(v is None for v in results):
                break
        return done, self.store.count_missing(source)

    # -- search -------------------------------------------------------------------------
    def private_sources(self) -> frozenset[str]:
        """Sources that are private by today's configuration."""
        return frozenset(s.name for s in self.sources if s.private)

    def _hidden_sources(self) -> frozenset[str]:
        """Stored sources that are switched off or gone from the configuration."""
        if not self.sources:
            return frozenset()
        on = {s.name for s in self.sources if s.enabled}
        return frozenset(s for s in self.store.sources() if s not in on)

    def projects_at(self, path: str, name: str = "", *, include_private: bool = True) -> list[str]:
        """The projects to search for somebody who works in the folder ``path``: those
        whose folder it is or lies in, if they have chunks the caller may see. ``name``
        (for a folder of another machine, whose paths say nothing here): else the one
        project of that name. Empty = not known."""

        def seen(project: str) -> bool:
            return self.store.has_project(
                project,
                include_private=include_private,
                private_sources=self.private_sources(),
                hidden_sources=self._hidden_sources(),
            )

        try:
            found = [p for p in projects_containing(self.sources, path) if seen(p)]
            if found or not name:
                return found
            same = [p for p in self.store.project_names() if p.casefold() == name.casefold()]
            same = [p for p in same if seen(p)]
        except ValueError:  # a null character, or half of a surrogate pair
            return []
        return same if len(same) == 1 else []

    def standing(self, project: str) -> str:
        """``private`` when any passage of ``project`` is, whatever the case of its letters,
        ``shareable`` when it has others only, ``""`` when it is not known here."""
        same = [p for p in self.store.project_names() if p.casefold() == project.casefold()]
        if any(self.store.has_private(p, self.private_sources()) for p in same):
            return "private"
        known = self.store.has_project(project, hidden_sources=self._hidden_sources())
        return "shareable" if known else ""

    def folders_of(self, project: str) -> list[Path]:
        """The folders on this machine that are ``project``."""
        return folders_of(self.sources, project)

    def private_at(self, paths: Sequence[str]) -> bool:
        """Does the ``path`` filter of a search match anything private?"""
        roots = [r for s in self.sources if s.private for r in s.roots]
        return self.store.private_at(paths, self.private_sources(), roots)

    def in_private_source(self, folder: str | Path) -> bool:
        """Is ``folder`` in a private source, by the source whose folder is the nearest above
        it, or is one inside it? Sources that are switched off count."""
        at = Path(os.path.realpath(folder))
        tops = [(Path(os.path.realpath(r)), s.private) for s in self.sources for r in s.roots]
        if any(private and at in top.parents for top, private in tops):
            return True
        above = [(len(t.parts), private) for t, private in tops if t == at or t in at.parents]
        return bool(above) and max(above)[1]  # of two alike the private one

    def search(
        self,
        query: str,
        *,
        top_k: int | None = None,
        sources: Sequence[str] | None = None,
        include_private: bool = True,
        embed_query: bool = True,
        qvec: Any = None,
        project: str | Sequence[str] | None = None,
        language: str | Sequence[str] | None = None,
        path: str | Sequence[str] | None = None,
        kind: str | Sequence[str] | None = None,
        caller: str = "",
    ) -> list[Hit]:
        """Hybrid search. ``project`` / ``language`` / ``path`` / ``kind`` narrow it
        (one value or a list each; ``path`` is a glob or a prefix of the
        project-relative path). Old callers pass none and get what they got."""
        t0 = time.monotonic()
        p = self.search_params()
        filters = Filters.of(project, language, path, kind)
        if qvec is None and embed_query:
            try:
                qvec = self.embedder.embed_query(query)
            except Exception as exc:  # noqa: BLE001 — lexical-only still works
                log.warning("query embedding failed (%s) — lexical search only", exc)
        hits = self.store.search(
            query,
            qvec,
            top_k=int(top_k or p["top_k"]),
            sources=sources,
            include_private=include_private,
            w_vec=p["w_vec"],
            w_fts=p["w_fts"],
            k_rrf=int(p["k_rrf"]),
            pool_n=int(p["pool_n"]),
            filters=filters or None,
            private_sources=self.private_sources(),
            hidden_sources=self._hidden_sources(),
        )
        for h in hits:  # rows stored before a redaction rule existed
            h.title, h.text = redact(h.title), redact(h.text)
        if qvec is not None:
            floor = p["min_cos"]
            # A chunk not embedded yet (a big source fills in over nights) has
            # no cosine: keep it only as one of the strongest lexical matches.
            hits = [
                h
                for h in hits
                if (h.cos is not None and h.cos >= floor)
                or (h.cos is None and h.lex_rank is not None and h.lex_rank < LEXICAL_ONLY_TOP)
            ]
        if self.log_usage:
            self._log_usage(
                query,
                hits,
                caller=caller,
                filters=filters,
                sources=sources,
                include_private=include_private,
                vector=qvec is not None,
                ms=(time.monotonic() - t0) * 1000.0,
            )
        return hits

    # -- usage log (learning from use) -------------------------------------------------
    def _usage_salt(self) -> bytes:
        p = self.root / "usage" / ".salt"
        try:
            return p.read_bytes()
        except OSError:
            p.parent.mkdir(parents=True, exist_ok=True)
            salt = secrets.token_bytes(16)
            p.write_bytes(salt)
            os.chmod(p, 0o600)
            return salt

    def _log_usage(
        self,
        query: str,
        hits: Sequence[Hit],
        *,
        caller: str,
        filters: Filters,
        sources: Sequence[str] | None,
        include_private: bool,
        vector: bool,
        ms: float,
    ) -> None:
        """One metadata-only line per search: never the question or a passage.
        The question is a salted hash (to join a later "this passage was used"
        signal), plus its length."""
        try:
            qh = hmac.new(
                self._usage_salt(), " ".join(query.lower().split()).encode("utf-8"), hashlib.sha256
            ).hexdigest()[:24]
            rec = {
                "ts": datetime.now().isoformat(timespec="seconds"),
                "caller": caller,
                "q": qh,
                "q_len": len(query),
                "vector": vector,
                "ms": round(ms, 1),
                "private_ok": include_private,
                "sources": list(sources or []),
                "filters": {k: list(v) for k, v in filters.__dict__.items() if v},
                "hits": [
                    {
                        "id": h.id,
                        "src": h.source,
                        "rank": r,
                        "score": round(h.score, 5),
                        "cos": None if h.cos is None else round(h.cos, 4),
                        "lex": h.lex_rank,
                        "kind": h.kind,
                    }
                    for r, h in enumerate(hits)
                ],
            }
            d = self.root / "usage"
            d.mkdir(parents=True, exist_ok=True)
            with (d / f"{today_stamp()}.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
        except OSError as exc:
            log.debug("usage log failed: %s", exc)

    def context_for(
        self,
        question: str,
        *,
        header: str = "",
        budget_ms: float | None = None,
        include_private: bool = True,
        top_k: int | None = None,
        max_chars: int | None = None,
        caller: str = "",
    ) -> KnowledgeContext:
        """Prompt context for one open question, within a time budget.
        ``include_private=False`` (a caller who may not see the owner's private
        sources at all, e.g. a tokenless VPN client) drops them before ranking."""
        if not self.enabled or not question.strip():
            return KnowledgeContext()
        p = self.search_params()
        ms = float(budget_ms if budget_ms is not None else p["budget_ms"])
        deadline = time.monotonic() + ms / 1000.0
        # The query vector gets most of the budget. When the embedding workers
        # are busy (a bulk index queues 32-chunk batches ahead of it), answer
        # from the strongest keyword matches instead of from nothing.
        qvec = None
        qfut = self._pool.submit(self.embedder.embed_query, question)
        try:
            qvec = qfut.result(timeout=ms * QUERY_EMBED_SHARE / 1000.0)
        except concurrent.futures.TimeoutError:
            log.info("knowledge: query embedding slow — keyword matches only")
        except Exception as exc:  # noqa: BLE001
            log.warning("query embedding failed (%s) — keyword matches only", exc)
        fut = self._pool.submit(
            self.search,
            question,
            top_k=top_k,
            include_private=include_private,
            qvec=qvec,
            embed_query=False,
            caller=caller,
        )
        try:
            hits = fut.result(timeout=max(0.05, deadline - time.monotonic()))
            if qvec is None:
                hits = hits[:LEXICAL_ONLY_TOP]
        except concurrent.futures.TimeoutError:
            log.info("knowledge: over %.0f ms — answering without it", ms)
            return KnowledgeContext()
        except Exception as exc:  # noqa: BLE001
            log.warning("knowledge search failed: %s", exc)
            return KnowledgeContext()
        if not hits:
            return KnowledgeContext()
        max_chars = int(max_chars or p["max_chars"])
        ctx = KnowledgeContext(hits=hits, local_only=hits[0].private)
        ctx.local = render(hits, header, max_chars)
        ctx.cloud = render([h for h in hits if not h.private], header, max_chars)
        return ctx

    def status(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "root": str(self.root),
            "enabled": self.enabled,
            "sources": self.store.stats(),
        }
        try:
            out["workers"] = self.embedder.pool.status()
        except Exception as exc:  # noqa: BLE001
            out["workers"] = f"unavailable: {exc}"
        return out


class _RepoCache:
    """Per index run: one ``git log`` per repository, reused for every file."""

    def __init__(self, src: Source) -> None:
        self.src = src
        self._dates: dict[Path, dict[str, str]] = {}
        self._touched: dict[Path, set[str]] = {}
        self._repo_of: dict[tuple[Path, str], tuple[Path, str] | None] = {}

    def _repo(self, root: Path, rel: str) -> tuple[Path, str] | None:
        """(repository dir, path of the file inside it) for a file under ``root``."""
        first = rel.split("/", 1)[0] if "/" in rel else ""
        k = (root, first)
        if k not in self._repo_of:
            cand = None
            if gitmeta.is_repo(root):
                cand = (root, "")
            elif first and gitmeta.is_repo(root / first):
                cand = (root / first, first)
            self._repo_of[k] = cand
        hit = self._repo_of[k]
        if hit is None:
            return None
        repo, prefix = hit
        return repo, rel[len(prefix) + 1 :] if prefix else rel

    def file_date(self, root: Path, rel: str) -> str:
        r = self._repo(root, rel)
        if r is None:
            return ""
        repo, inner = r
        if repo not in self._dates:
            self._dates[repo] = gitmeta.last_commit_dates(repo)
        return self._dates[repo].get(inner, "")

    def touched(self, root: Path) -> set[str]:
        if root not in self._touched:
            authors = list(self.src.git_authors) or gitmeta.default_authors()
            self._touched[root] = (
                gitmeta.owner_touched_files(root, authors) if gitmeta.is_repo(root) else set()
            )
        return self._touched[root]

    def repositories(self) -> list[tuple[Path, str]]:
        """(repo, project id) for every repository root of the source."""
        out: list[tuple[Path, str]] = []
        for root in self.src.roots:
            if not root.is_dir():
                continue
            if gitmeta.is_repo(root):
                out.append((root, self.src.project_of(root, "x")))
            elif self.src.project_from == "children":
                for d in sorted(root.iterdir()):
                    if (
                        d.is_dir()
                        and not d.is_symlink()
                        and gitmeta.is_repo(d)
                        and not self._excluded(d.name)
                    ):
                        out.append((d, d.name))
        return out

    def _excluded(self, name: str) -> bool:
        import fnmatch

        return any("/" not in p and fnmatch.fnmatch(name, p) for p in self.src.exclude)


def _is_away(root: Path) -> bool:
    try:
        return next(root.iterdir(), None) is None
    except OSError:
        return True


def _under(path: str, root: Path) -> bool:
    return path.startswith(f"{root}{os.sep}")


def render(hits: Sequence[Hit], header: str, max_chars: int) -> str:
    """Hits → one prompt block, each passage tagged with its source."""
    if not hits:
        return ""
    parts: list[str] = []
    left = max_chars
    for k, h in enumerate(hits, 1):
        body = h.text.strip()
        piece = f"\n[{k}] {h.title} ({Path(h.path).name}:{h.start}-{h.end})\n{body}"
        if len(piece) > left:
            if left < 300:
                break
            piece = piece[:left].rstrip() + "…"
        parts.append(piece)
        left -= len(piece)
    return f"\n\n{header}" + "".join(parts) if parts else ""


def today_stamp() -> str:
    return datetime.now().strftime("%Y-%m-%d")


__all__ = [
    "SEARCH_DEFAULTS",
    "TUNING_BOUNDS",
    "IndexStats",
    "Knowledge",
    "KnowledgeContext",
    "render",
]

# SPDX-License-Identifier: AGPL-3.0-or-later
"""The RAG store: SQLite (chunks + FTS5) and per-source vector matrices.

* ``rag.db`` — ``files`` (what was indexed, mtime/size), ``chunks`` (redacted
  text, title, line range, privacy flag, the float16 vector as a BLOB — the
  source of truth) and ``chunks_fts`` (FTS5, diacritics-insensitive, kept in
  sync by triggers).
* ``vectors/<source>.npy`` + ``.ids.npy`` — every embedded chunk of a source as
  one float16 matrix, exported after each index run (atomic rename) and
  memory-mapped by readers, so the gateway, the CLI and other readers share one copy
  in the page cache.

Search is hybrid: BM25 (FTS5) and cosine each rank up to ``pool_n`` candidates,
fused by reciprocal rank fusion (weights tunable — the nightly loop tunes them).
"""

from __future__ import annotations

import os
import re
import sqlite3
import threading
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from llm_gate.knowledge.chunker import Chunk

DIM = 1024

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS files (
  path TEXT PRIMARY KEY, source TEXT NOT NULL, mtime REAL, size INTEGER, chunks INTEGER);
CREATE INDEX IF NOT EXISTS files_source ON files(source);
CREATE TABLE IF NOT EXISTS chunks (
  id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT NOT NULL, path TEXT NOT NULL,
  start INTEGER, end_ INTEGER, title TEXT, text TEXT NOT NULL, private INTEGER NOT NULL,
  vec BLOB);
CREATE INDEX IF NOT EXISTS chunks_path ON chunks(path);
CREATE INDEX IF NOT EXISTS chunks_source ON chunks(source);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
  title, text, content='chunks', content_rowid='id',
  tokenize='unicode61 remove_diacritics 2');
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
  INSERT INTO chunks_fts(rowid, title, text) VALUES (new.id, new.title, new.text); END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
  INSERT INTO chunks_fts(chunks_fts, rowid, title, text)
  VALUES ('delete', old.id, old.title, old.text); END;
"""

# Schema v2: chunk metadata for code-aware retrieval and filters.
# Added with ALTER TABLE … ADD COLUMN: existing rows and their vectors stay as
# they are (the new columns read "" until the file is re-indexed).
SCHEMA_VERSION = 2
_V2_COLUMNS = (
    ("project", "TEXT NOT NULL DEFAULT ''"),
    ("relpath", "TEXT NOT NULL DEFAULT ''"),
    ("lang", "TEXT NOT NULL DEFAULT ''"),
    ("symbol", "TEXT NOT NULL DEFAULT ''"),
    ("kind", "TEXT NOT NULL DEFAULT 'text'"),
    ("commit_date", "TEXT NOT NULL DEFAULT ''"),
)
_V2_INDEXES = """
CREATE INDEX IF NOT EXISTS chunks_project ON chunks(project);
CREATE INDEX IF NOT EXISTS chunks_lang ON chunks(lang);
"""


def migrate(db: sqlite3.Connection) -> list[str]:
    """Bring ``chunks`` to the current schema in place; returns the columns added.
    Idempotent, keeps every row and vector."""
    have = {str(r[1]) for r in db.execute("PRAGMA table_info(chunks)")}
    added: list[str] = []
    with db:
        for col, decl in _V2_COLUMNS:
            if col not in have:
                try:
                    db.execute(f"ALTER TABLE chunks ADD COLUMN {col} {decl}")
                except sqlite3.OperationalError as exc:
                    # Several processes may open the store at the same time.
                    if "duplicate column" not in str(exc):
                        raise
                    continue
                added.append(col)
        db.executescript(_V2_INDEXES)
        db.execute(
            "INSERT OR REPLACE INTO meta(key, value) VALUES ('schema_version', ?)",
            (str(SCHEMA_VERSION),),
        )
    return added


_GLOB_CHARS = frozenset("*?[")


def _as_list(v: str | Sequence[str] | None) -> list[str]:
    if not v:
        return []
    return [v] if isinstance(v, str) else [str(x) for x in v if x]


@dataclass(frozen=True)
class Filters:
    """Optional search filters. Each takes one value or a list (OR).
    ``path`` is a glob over the project-relative path or the absolute path; a
    value without ``* ? [`` is a prefix."""

    project: tuple[str, ...] = ()
    language: tuple[str, ...] = ()
    path: tuple[str, ...] = ()
    kind: tuple[str, ...] = ()

    @classmethod
    def of(
        cls,
        project: str | Sequence[str] | None = None,
        language: str | Sequence[str] | None = None,
        path: str | Sequence[str] | None = None,
        kind: str | Sequence[str] | None = None,
    ) -> Filters:
        return cls(
            tuple(_as_list(project)),
            tuple(x.lower() for x in _as_list(language)),
            tuple(_as_list(path)),
            tuple(_as_list(kind)),
        )

    def __bool__(self) -> bool:
        return bool(self.project or self.language or self.path or self.kind)

    def sql(self, alias: str = "c") -> tuple[str, list[Any]]:
        """``AND …`` conditions (parameterised) for these filters."""
        conds: list[str] = []
        args: list[Any] = []
        for col, vals in (("project", self.project), ("lang", self.language), ("kind", self.kind)):
            if vals:
                conds.append(f"{alias}.{col} IN ({','.join('?' * len(vals))})")
                args.extend(vals)
        if self.path:
            ors = []
            for p in self.path:
                g = p if _GLOB_CHARS & set(p) else p.rstrip("*") + "*"
                ors.append(f"({alias}.relpath GLOB ? OR {alias}.path GLOB ?)")
                args.extend([g, g if g.startswith("/") else "*/" + g])
            conds.append("(" + " OR ".join(ors) + ")")
        return ("".join(f" AND {c}" for c in conds), args)


_WORD = re.compile(r"\w{3,}", re.UNICODE)


@dataclass
class Hit:
    id: int
    source: str
    path: str
    start: int
    end: int
    title: str
    text: str
    private: bool
    score: float = 0.0  # fused RRF score
    cos: float | None = None  # cosine to the query, when a query vector was given
    lex_rank: int | None = None  # BM25 rank (0 = best), when it matched lexically
    project: str = ""
    relpath: str = ""
    lang: str = ""
    symbol: str = ""
    kind: str = "text"
    commit_date: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "source": self.source,
            "path": self.path,
            "lines": [self.start, self.end],
            "title": self.title,
            "text": self.text,
            "private": self.private,
            "score": round(self.score, 5),
            "cos": None if self.cos is None else round(self.cos, 4),
            "project": self.project,
            "relpath": self.relpath,
            "language": self.lang,
            "symbol": self.symbol,
            "kind": self.kind,
            "commit_date": self.commit_date,
        }


# Polish inflects heavily ("komenda/komendy/komend"): a long word is matched by
# its stem-ish prefix. Short words stay exact (a prefix of 3 letters matches
# half the corpus).
STEM_MIN_LEN = 6
STEM_KEEP = 5


def _term(w: str) -> str:
    if len(w) >= STEM_MIN_LEN:
        return f'"{w[: max(STEM_KEEP, len(w) - 3)]}"*'
    return f'"{w}"'


def fts_query(text: str) -> str:
    """Free text → a safe FTS5 OR-query of quoted words (no syntax injection);
    long words become prefix terms."""
    words = list(dict.fromkeys(w.lower() for w in _WORD.findall(text)))[:24]
    return " OR ".join(_term(w) for w in words)


class Store:
    def __init__(self, root: Path, *, dim: int = DIM) -> None:
        self.root = root
        self.dim = dim
        root.mkdir(parents=True, exist_ok=True)
        (root / "vectors").mkdir(exist_ok=True)
        self.db = sqlite3.connect(root / "rag.db", timeout=60, check_same_thread=False)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.execute("PRAGMA synchronous=NORMAL")
        self.db.executescript(_SCHEMA)
        migrate(self.db)
        self._mm: dict[str, tuple[float, npt.NDArray[np.float16], npt.NDArray[np.int64]]] = {}
        self._lock = threading.Lock()

    def close(self) -> None:
        self.db.close()

    # -- writing ---------------------------------------------------------------------
    def file_state(self, source: str) -> dict[str, tuple[float, int]]:
        rows = self.db.execute("SELECT path, mtime, size FROM files WHERE source=?", (source,))
        return {str(p): (float(m), int(s)) for p, m, s in rows}

    def replace_file(
        self, source: str, path: str, mtime: float, size: int, chunks: Sequence[Chunk]
    ) -> list[int]:
        """Drop the file's old chunks and insert ``chunks``; returns their ids.
        A chunk whose title+text is unchanged keeps its vector (no re-embed)."""
        with self.db:
            old = {
                (str(t), str(x)): v
                for t, x, v in self.db.execute(
                    "SELECT title, text, vec FROM chunks WHERE path=? AND vec IS NOT NULL", (path,)
                )
            }
            self.db.execute("DELETE FROM chunks WHERE path=?", (path,))
            ids: list[int] = []
            for c in chunks:
                cur = self.db.execute(
                    "INSERT INTO chunks(source, path, start, end_, title, text, private, vec, "
                    "project, relpath, lang, symbol, kind, commit_date) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (
                        source,
                        c.path,
                        c.start,
                        c.end,
                        c.title,
                        c.text,
                        int(c.private),
                        old.get((c.title, c.text)),
                        c.project,
                        c.relpath,
                        c.lang,
                        c.symbol,
                        c.kind,
                        c.commit_date,
                    ),
                )
                ids.append(int(cur.lastrowid or 0))
            self.db.execute(
                "INSERT OR REPLACE INTO files(path, source, mtime, size, chunks) "
                "VALUES (?,?,?,?,?)",
                (path, source, mtime, size, len(chunks)),
            )
        return ids

    def set_private(self, source: str, private: bool) -> int:
        """Bring the stored flag of a source's chunks in line; returns how many changed."""
        with self.db:
            cur = self.db.execute(
                "UPDATE chunks SET private=? WHERE source=? AND private<>?",
                (int(private), source, int(private)),
            )
        return int(cur.rowcount)

    def remove_files(self, paths: Iterable[str]) -> int:
        n = 0
        with self.db:
            for p in paths:
                self.db.execute("DELETE FROM chunks WHERE path=?", (p,))
                self.db.execute("DELETE FROM files WHERE path=?", (p,))
                n += 1
        return n

    def drop_source(self, source: str) -> None:
        with self.db:
            self.db.execute("DELETE FROM chunks WHERE source=?", (source,))
            self.db.execute("DELETE FROM files WHERE source=?", (source,))
        for suffix in (".npy", ".ids.npy"):
            (self.root / "vectors" / f"{source}{suffix}").unlink(missing_ok=True)

    def missing_vectors(self, source: str, limit: int) -> list[tuple[int, str]]:
        rows = self.db.execute(
            "SELECT id, title || char(10) || text FROM chunks "
            "WHERE source=? AND vec IS NULL ORDER BY id LIMIT ?",
            (source, limit),
        )
        return [(int(i), str(t)) for i, t in rows]

    def count_missing(self, source: str) -> int:
        """How many chunks still lack a vector (no text is loaded)."""
        row = self.db.execute(
            "SELECT COUNT(*) FROM chunks WHERE source=? AND vec IS NULL", (source,)
        ).fetchone()
        return int(row[0])

    def set_vectors(self, ids: Sequence[int], vecs: npt.NDArray[np.float32]) -> None:
        with self.db:
            self.db.executemany(
                "UPDATE chunks SET vec=? WHERE id=?",
                [(vecs[k].astype(np.float16).tobytes(), int(i)) for k, i in enumerate(ids)],
            )

    def export_vectors(self, source: str) -> int:
        """Write ``vectors/<source>.npy`` (+ ids) from the DB; atomic."""
        # Streamed: a big source (dev: 200k+ chunks) must not hold every blob twice.
        n = int(
            self.db.execute("SELECT COUNT(vec) FROM chunks WHERE source=?", (source,)).fetchone()[0]
        )
        vdir = self.root / "vectors"
        ids = np.zeros(n, dtype=np.int64)
        mat = np.zeros((n, self.dim), dtype=np.float16)
        k = 0
        for i, blob in self.db.execute(
            "SELECT id, vec FROM chunks WHERE source=? AND vec IS NOT NULL ORDER BY id", (source,)
        ):
            if k >= n:  # a writer added vectors since the count
                break
            ids[k] = int(i)
            v = np.frombuffer(blob, dtype=np.float16)
            if v.shape[0] == self.dim:
                mat[k] = v
            k += 1
        ids, mat = ids[:k], mat[:k]
        for name, arr in ((f"{source}.npy", mat), (f"{source}.ids.npy", ids)):
            tmp = vdir / f".{name}.tmp"
            with tmp.open("wb") as f:
                np.save(f, arr)
            os.replace(tmp, vdir / name)
        return k

    # -- reading ---------------------------------------------------------------------
    def sources(self) -> list[str]:
        return [str(r[0]) for r in self.db.execute("SELECT DISTINCT source FROM chunks")]

    def stats(self) -> dict[str, dict[str, int]]:
        out: dict[str, dict[str, int]] = {}
        for src, files in self.db.execute("SELECT source, COUNT(*) FROM files GROUP BY source"):
            out.setdefault(str(src), {})["files"] = int(files)
        for src, n, nv in self.db.execute(
            "SELECT source, COUNT(*), COUNT(vec) FROM chunks GROUP BY source"
        ):
            d = out.setdefault(str(src), {})
            d["chunks"] = int(n)
            d["embedded"] = int(nv)
        return out

    def _matrix(self, source: str) -> tuple[npt.NDArray[np.float16], npt.NDArray[np.int64]] | None:
        path = self.root / "vectors" / f"{source}.npy"
        try:
            mtime = path.stat().st_mtime
        except OSError:
            return None
        with self._lock:
            hit = self._mm.get(source)
            if hit is not None and hit[0] == mtime:
                return hit[1], hit[2]
            mat = np.load(path, mmap_mode="r")
            ids = np.load(self.root / "vectors" / f"{source}.ids.npy")
            self._mm[source] = (mtime, mat, ids)
            return mat, ids

    def _rows(self, ids: Sequence[int]) -> dict[int, Hit]:
        if not ids:
            return {}
        qmarks = ",".join("?" * len(ids))
        rows = self.db.execute(
            f"SELECT id, source, path, start, end_, title, text, private, project, relpath, "
            f"lang, symbol, kind, commit_date FROM chunks WHERE id IN ({qmarks})",
            [int(i) for i in ids],
        )
        return {
            int(r[0]): Hit(
                int(r[0]),
                str(r[1]),
                str(r[2]),
                int(r[3] or 0),
                int(r[4] or 0),
                str(r[5] or ""),
                str(r[6]),
                bool(r[7]),
                project=str(r[8] or ""),
                relpath=str(r[9] or ""),
                lang=str(r[10] or ""),
                symbol=str(r[11] or ""),
                kind=str(r[12] or "text"),
                commit_date=str(r[13] or ""),
            )
            for r in rows
        }

    def _cosines(self, ids: Sequence[int], q: npt.NDArray[np.float32]) -> dict[int, float]:
        if not ids:
            return {}
        qmarks = ",".join("?" * len(ids))
        out: dict[int, float] = {}
        for i, blob in self.db.execute(
            f"SELECT id, vec FROM chunks WHERE vec IS NOT NULL AND id IN ({qmarks})",
            [int(x) for x in ids],
        ):
            v = np.frombuffer(blob, dtype=np.float16).astype(np.float32)
            if v.shape[0] == q.shape[0]:
                out[int(i)] = float(v @ q)
        return out

    def project_names(self) -> list[str]:
        """Every project that has chunks."""
        rows = self.db.execute("SELECT DISTINCT project FROM chunks WHERE project != ''")
        return [str(r[0]) for r in rows]

    def has_project(
        self,
        project: str,
        *,
        include_private: bool = True,
        private_sources: Collection[str] = (),
        hidden_sources: Collection[str] = (),
    ) -> bool:
        """Has ``project`` a chunk that :meth:`search` may return with the same arguments?"""
        out = sorted({*hidden_sources, *(() if include_private else private_sources)})
        sql = f"SELECT 1 FROM chunks WHERE project=? AND source NOT IN ({','.join('?' * len(out))})"
        if not include_private:
            sql += " AND private=0"
        return self.db.execute(sql + " LIMIT 1", (project, *out)).fetchone() is not None

    def has_private(self, project: str, private_sources: Collection[str] = ()) -> bool:
        """Has ``project`` a chunk that is private, by its own mark or by its source?"""
        names = sorted(private_sources)
        sql = f"private<>0 OR source IN ({','.join('?' * len(names))})"
        row = self.db.execute(
            f"SELECT 1 FROM chunks WHERE project=? AND ({sql}) LIMIT 1", (project, *names)
        )
        return row.fetchone() is not None

    def private_at(
        self, paths: Sequence[str], private_sources: Collection[str], roots: Iterable[Path] = ()
    ) -> bool:
        """Does the ``path`` filter ``paths`` match a private chunk, or one of ``roots``?"""
        names = sorted(private_sources)
        cond, args = Filters.of(path=paths).sql("c")
        sql = f"(c.private<>0 OR c.source IN ({','.join('?' * len(names))})){cond}"
        if self.db.execute(
            f"SELECT 1 FROM chunks c WHERE {sql} LIMIT 1", (*names, *args)
        ).fetchone():
            return True
        globs = [a for a in args if str(a).startswith(("*", "/"))]
        return any(fnmatchcase(f"{r}/", g) for r in roots for g in globs)

    def search(
        self,
        query: str,
        qvec: npt.NDArray[np.float32] | None = None,
        *,
        top_k: int = 6,
        sources: Sequence[str] | None = None,
        include_private: bool = True,
        w_vec: float = 1.0,
        w_fts: float = 1.0,
        k_rrf: int = 60,
        pool_n: int = 50,
        filters: Filters | None = None,
        private_sources: Collection[str] = (),
        hidden_sources: Collection[str] = (),
    ) -> list[Hit]:
        """``private_sources``: private whatever the stored flag says (the owner
        changed the configuration since the source was indexed).
        ``hidden_sources``: never answered from (switched off, not dropped yet)."""
        allowed = set(sources) if sources else None
        fused: dict[int, float] = {}
        lex: dict[int, int] = {}
        # Filters (project / language / path / kind) are applied inside SQL, so a
        # narrow filter still gets a full pool of candidates.
        fsql, fargs = filters.sql("c") if filters else ("", [])
        keep_ids: set[int] | None = None
        if fsql:
            src_sql = ""
            if allowed:
                src_sql = f" AND c.source IN ({','.join('?' * len(allowed))})"
            keep_ids = {
                int(r[0])
                for r in self.db.execute(
                    f"SELECT c.id FROM chunks c WHERE 1=1{fsql}{src_sql}",
                    [*fargs, *sorted(allowed or ())],
                )
            }
        # Lexical (BM25). Every condition is in the SQL, before the LIMIT: rows the
        # caller may not have must not use up the pool.
        fq = fts_query(query)
        if fq and w_fts > 0:
            asql, aargs = "", []
            if allowed:
                asql += f" AND c.source IN ({','.join('?' * len(allowed))})"
                aargs += sorted(allowed)
            out_src = sorted({*hidden_sources, *(() if include_private else private_sources)})
            if out_src:
                asql += f" AND c.source NOT IN ({','.join('?' * len(out_src))})"
                aargs += out_src
            if not include_private:
                asql += " AND c.private=0"
            sql = (
                "SELECT c.id FROM chunks_fts f JOIN chunks c ON c.id = f.rowid "
                f"WHERE chunks_fts MATCH ?{fsql}{asql} ORDER BY rank LIMIT ?"
            )
            for rank, (cid,) in enumerate(self.db.execute(sql, (fq, *fargs, *aargs, pool_n))):
                fused[int(cid)] = w_fts / (k_rrf + rank + 1)
                lex[int(cid)] = rank
        # Semantic (cosine over the memory-mapped matrices).
        cos: dict[int, float] = {}
        if qvec is not None and w_vec > 0:
            q16 = qvec.astype(np.float32)
            cand: list[tuple[float, int]] = []
            for src in self.sources():
                if (allowed and src not in allowed) or src in hidden_sources:
                    continue
                if not include_private and src in private_sources:
                    continue
                m = self._matrix(src)
                if m is None or m[0].shape[0] == 0:
                    continue
                mat, ids = m
                if keep_ids is not None:
                    rows_i = np.nonzero(np.isin(ids, np.fromiter(keep_ids, dtype=np.int64)))[0]
                    if rows_i.shape[0] == 0:
                        continue
                    mat, ids = mat[rows_i], ids[rows_i]
                scores = np.empty(mat.shape[0], dtype=np.float32)
                for s in range(0, mat.shape[0], 65536):
                    scores[s : s + 65536] = mat[s : s + 65536].astype(np.float32) @ q16
                n = min(pool_n * 2, scores.shape[0])
                top = np.argpartition(-scores, n - 1)[:n]
                cand.extend((float(scores[j]), int(ids[j])) for j in top)
            cand.sort(reverse=True)
            if not include_private and cand:
                priv = self._rows([i for _s, i in cand])
                cand = [(s, i) for s, i in cand if i in priv and not priv[i].private]
            for rank, (sc, cid) in enumerate(cand[:pool_n]):
                cos[cid] = sc
                fused[cid] = fused.get(cid, 0.0) + w_vec / (k_rrf + rank + 1)
        best = sorted(fused.items(), key=lambda kv: -kv[1])[:top_k]
        rows = self._rows([i for i, _ in best])
        if qvec is not None:
            need = [i for i, _ in best if i not in cos]
            cos.update(self._cosines(need, qvec.astype(np.float32)))
        out: list[Hit] = []
        for cid, score in best:
            h = rows.get(cid)
            if h is None:
                continue
            h.private = h.private or h.source in private_sources
            h.score = score
            h.cos = cos.get(cid)
            h.lex_rank = lex.get(cid)
            out.append(h)
        return out


__all__ = ["DIM", "SCHEMA_VERSION", "Filters", "Hit", "Store", "fts_query", "migrate"]

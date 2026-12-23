# SPDX-License-Identifier: AGPL-3.0-or-later
"""Code-aware RAG: definition-aligned chunks per language with
project/path/language/symbol metadata, search filters, the owner's git history,
manifest-driven archive sources, the schema migration that keeps vectors and the
metadata-only usage log."""

from __future__ import annotations

import json
import shutil
import sqlite3
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from llm_gate.gateway.server import (
    MCP_TOOLS,
    Gateway,
    GatewayError,
)
from llm_gate.knowledge.code_chunker import chunk_code, find_defs, language_of
from llm_gate.knowledge.knowledge import Knowledge
from llm_gate.knowledge.manifest import (
    load_manifest,
    parse_entry,
    pull_plan,
    select_projects,
)
from llm_gate.knowledge.sources import iter_files, load_sources
from llm_gate.knowledge.store import Filters, Store, migrate

HAVE_GIT = shutil.which("git") is not None


def _vec(*hot: int, dim: int = 8) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    for h in hot:
        v[h] = 1.0
    return (v / np.linalg.norm(v)).astype(np.float32)


class _Emb:
    available = True
    batch = 4

    def embed_query(self, text: str) -> np.ndarray:
        return _vec(0)

    def embed_many(self, texts, *, stop=lambda: False):
        return [
            np.stack([_vec(len(t) % 8) for t in texts[i : i + self.batch]])
            for i in range(0, len(texts), self.batch)
        ]


def _names(src: str, lang: str) -> list[str]:
    lines = src.split("\n")
    out = []
    for d in find_defs(lines, lang):
        out.append(d.name)
        out.extend(f"{d.name}.{c.name}" for c in d.children)
    return out


# -- definitions per language -------------------------------------------------------------


PY = '''import os


@decorator
def top(a, b):
    """Add two numbers."""
    return a + b


class Store:
    """A store."""

    def __init__(self):
        self.x = 1

    async def get(self, k):
        return k
'''

RUST = """use std::io;

/// A point.
#[derive(Debug)]
pub struct Point { x: i32 }

impl Point {
    /// New point.
    pub fn new(x: i32) -> Self {
        Point { x }
    }
}

impl fmt::Display for Point {
    fn fmt(&self, f: &mut fmt::Formatter) -> fmt::Result { write!(f, "{}", self.x) }
}

pub(crate) async fn run() {
    let s = "}{";
}
"""

DART = """import 'package:flutter/material.dart';

/// The app.
class MyApp extends StatelessWidget {
  const MyApp({super.key});

  @override
  Widget build(BuildContext context) {
    return MaterialApp();
  }

  Future<void> load() async {
    await Future.delayed(Duration.zero);
  }
}

void main() {
  runApp(const MyApp());
}
"""

TS = """import x from "y";

export interface Props { a: string }

export function render(p: Props): string {
  return p.a;
}

export const handler = async (req: Request) => {
  return 1;
};

export class Api {
  private base = "";
  async fetchAll(id: number): Promise<void> {
    if (id) { return; }
  }
}
"""


@pytest.mark.parametrize(
    ("src", "lang", "expected"),
    [
        (PY, "python", ["top", "Store", "Store.__init__", "Store.get"]),
        (
            RUST,
            "rust",
            [
                "Point",
                "Point",
                "Point.new",
                "fmt::Display for Point",
                "fmt::Display for Point.fmt",
                "run",
            ],
        ),
        (DART, "dart", ["MyApp", "MyApp.MyApp", "MyApp.build", "MyApp.load", "main"]),
        (TS, "typescript", ["Props", "render", "handler", "Api", "Api.fetchAll"]),
        (
            (
                "package main\n\nfunc (s *Srv) Start() error {\n\treturn nil\n}\n\n"
                "type Srv struct {\n\tx int\n}\n"
            ),
            "go",
            ["Srv.Start", "Srv"],
        ),
        (
            (
                "class Repo(val db: Db) {\n    fun find(id: Int): User? {\n        return null\n"
                "    }\n}\n\nfun main() {\n}\n"
            ),
            "kotlin",
            ["Repo", "Repo.find", "main"],
        ),
        (
            (
                'struct ContentView: View {\n    var body: some View {\n        Text("x")\n    }\n'
                "    func load() {\n    }\n}\n"
            ),
            "swift",
            ["ContentView", "ContentView.load"],
        ),
        (
            "public class A {\n    public int get(int x) {\n        return x;\n    }\n}\n",
            "java",
            ["A", "A.get"],
        ),
        (
            "#!/bin/bash\nset -e\nbackup() {\n  rsync -a x y\n}\nfunction clean {\n  rm -f z\n}\n",
            "shell",
            ["backup", "clean"],
        ),
    ],
)
def test_definitions_per_language(src, lang, expected):
    assert _names(src, lang) == expected


def test_code_chunks_carry_a_header_and_metadata():
    chunks = chunk_code(
        PY,
        path="/r/my_app/src/x.py",
        source="dev",
        private=False,
        project="my_app",
        relpath="src/x.py",
        lang="python",
        max_chars=2400,
        commit_date="2026-12-23T10:00:00+01:00",
    )
    assert len(chunks) == 1  # small file: definitions merged into one passage
    c = chunks[0]
    assert c.text.startswith("my_app/src/x.py:1-17 top, Store\n")
    assert (c.project, c.relpath, c.lang, c.kind) == ("my_app", "src/x.py", "python", "code")
    assert c.commit_date.startswith("2026-12-23") and c.start == 1


def test_a_big_class_is_split_into_its_methods_and_decorators_stay_attached():
    body = "\n".join(f"        x{i} = {i}" for i in range(40))
    src = (
        "class Big:\n    '''doc'''\n\n    @property\n    def a(self):\n"
        + body
        + "\n\n    def b(self):\n"
        + body
        + "\n"
    )
    chunks = chunk_code(
        src,
        path="/p/m.py",
        source="dev",
        private=False,
        project="p",
        relpath="m.py",
        lang="python",
        max_chars=900,
    )
    syms = [c.symbol for c in chunks]
    assert any("Big.a" in s for s in syms) and "Big.b" in syms
    a = next(c for c in chunks if "Big.a" in c.symbol)
    assert "    @property" in a.text.splitlines()
    # Every line of the file is in exactly one chunk.
    covered = [ln for c in chunks for ln in range(c.start, c.end + 1)]
    assert sorted(covered) == list(range(1, src.count("\n") + 1))


def test_tokens_are_redacted_in_code_chunks():
    src = 'API_KEY = "sk-ant-api03-AbCdEfGhIjKlMnOpQrStUvWxYz012345"\n\ndef f():\n    pass\n'
    chunks = chunk_code(
        src, path="/p/s.py", source="dev", private=False, project="p", relpath="s.py", lang="python"
    )
    assert all("sk-ant" not in c.text for c in chunks)


def test_language_of():
    assert language_of("a/b.rs") == "rust" and language_of("x.tsx") == "typescript"
    assert language_of("README.md") == "" and language_of("conf.yaml") == ""


# -- indexing, filters, git history ---------------------------------------------------------


def _git(repo: Path, *args: str, date: str = "2026-12-20T10:00:00+01:00") -> None:
    env = {
        "GIT_AUTHOR_DATE": date,
        "GIT_COMMITTER_DATE": date,
        "HOME": str(repo.parent),
        "PATH": "/usr/bin:/bin",
    }
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True, env=env)


def _dev_tree(tmp_path: Path) -> Path:
    dev = tmp_path / "dev"
    (dev / "alpha" / "src").mkdir(parents=True)
    (dev / "alpha" / "src" / "store.py").write_text(PY)
    (dev / "alpha" / "README.md").write_text("# Alpha\nSklep z danymi.\n")
    (dev / "beta" / "lib").mkdir(parents=True)
    (dev / "beta" / "lib" / "main.dart").write_text(DART)
    (dev / "beta" / "src").mkdir()
    (dev / "beta" / "src" / "point.rs").write_text(RUST)
    return dev


def _k(tmp_path: Path, dev: Path, **extra: Any) -> Knowledge:
    cfg = {
        "enabled": True,
        "search": {"min_cos": 0.0},
        "sources": {
            "dev": {"paths": [str(dev)], "code": True, "project_from": "children", **extra}
        },
    }
    return Knowledge(
        cfg, store=Store(tmp_path / "rag", dim=8), embedder=_Emb(), root=tmp_path / "rag"
    )


def test_indexing_stores_metadata_and_filters_narrow_the_search(tmp_path):
    dev = _dev_tree(tmp_path)
    k = _k(tmp_path, dev)
    st = k.index(k.sources[0])
    assert st.files_indexed == 4 and st.pending == 0
    hits = k.search("store point app", top_k=20, embed_query=False)
    by = {(h.project, h.relpath) for h in hits}
    assert ("alpha", "src/store.py") in by and ("beta", "src/point.rs") in by
    readme = next(h for h in k.search("sklep danymi", embed_query=False))
    assert (readme.project, readme.relpath, readme.kind) == ("alpha", "README.md", "text")
    # Filters: project, language, path (prefix and glob), kind — lexical and vector.
    for kw, want in [
        ({"project": "beta"}, {"beta"}),
        ({"language": "rust"}, {"beta"}),
        ({"path": "src/store"}, {"alpha"}),
        ({"path": "lib/*.dart"}, {"beta"}),
        ({"project": ["alpha", "beta"], "language": ["python"]}, {"alpha"}),
    ]:
        for qv in (None, _vec(0)):
            got = k.search("store point app build", top_k=20, qvec=qv, embed_query=False, **kw)
            assert got and {h.project for h in got} == want, (kw, qv)
    assert k.search("store", project="nope", embed_query=False) == []
    d = hits[0].as_dict()
    assert {"project", "relpath", "language", "symbol", "kind", "lines", "path"} <= set(d)


@pytest.mark.skipif(not HAVE_GIT, reason="git not installed")
def test_owner_commits_become_chunks_and_files_get_their_last_commit_date(tmp_path):
    dev = _dev_tree(tmp_path)
    repo = dev / "alpha"
    _git(repo, "init", "-q")
    _git(repo, "add", ".")
    _git(
        repo,
        "-c",
        "user.name=Owner",
        "-c",
        "user.email=owner@example.org",
        "commit",
        "-q",
        "-m",
        "Add the store",
        "-m",
        "Why: cache lookups.",
        date="2026-12-01T09:00:00+01:00",
    )
    (repo / "src" / "store.py").write_text(PY + "\n# more\n")
    _git(repo, "add", ".")
    _git(
        repo,
        "-c",
        "user.name=Someone",
        "-c",
        "user.email=else@example.org",
        "commit",
        "-q",
        "-m",
        "Foreign change",
        date="2026-12-05T09:00:00+01:00",
    )
    k = _k(tmp_path, dev, git_history=True, git_authors=["owner@example.org"])
    st = k.index(k.sources[0])
    assert st.commits == 1
    c = k.search("why cache lookups", kind="commit", embed_query=False)
    assert c and c[0].project == "alpha" and c[0].kind == "commit"
    assert "Add the store" in c[0].text and "src/store.py" in c[0].text
    assert "Foreign" not in " ".join(
        h.text for h in k.search("foreign change", top_k=50, embed_query=False)
    )
    code = k.search("store", project="alpha", language="python", embed_query=False)
    assert code and code[0].commit_date.startswith("2026-12-05")
    # A second run with nothing new re-cuts nothing.
    st2 = k.index(k.sources[0])
    assert st2.files_indexed == 0 and st2.commits == 0


def test_a_changed_chunker_recuts_once_and_prose_keeps_its_vectors(tmp_path):
    dev = _dev_tree(tmp_path)
    cfg = {"enabled": True, "sources": {"dev": {"paths": [str(dev)]}}}
    k = Knowledge(cfg, store=Store(tmp_path / "rag", dim=8), embedder=_Emb(), root=tmp_path / "rag")
    k.index(k.sources[0])
    db = k.store.db
    md_vec = db.execute("SELECT vec FROM chunks WHERE path LIKE '%README.md'").fetchone()[0]
    assert db.execute("SELECT COUNT(*) FROM chunks WHERE kind='code'").fetchone()[0] == 0
    k2 = _k(tmp_path, dev)
    k2._store = k.store
    st = k2.index(k2.sources[0], embed=False)
    assert st.files_indexed == 4  # unchanged files, but the cut changed
    row = db.execute("SELECT vec, project FROM chunks WHERE path LIKE '%README.md'").fetchone()
    assert row[0] == md_vec and row[1] == "alpha"
    assert (
        db.execute("SELECT COUNT(*) FROM chunks WHERE kind='code' AND vec IS NULL").fetchone()[0]
        > 0
    )
    assert k2.index(k2.sources[0], embed=False).files_indexed == 0


# -- migration ---------------------------------------------------------------------------------

_V1 = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE files (path TEXT PRIMARY KEY, source TEXT NOT NULL, mtime REAL, size INTEGER,
  chunks INTEGER);
CREATE TABLE chunks (id INTEGER PRIMARY KEY AUTOINCREMENT, source TEXT NOT NULL,
  path TEXT NOT NULL, start INTEGER, end_ INTEGER, title TEXT, text TEXT NOT NULL,
  private INTEGER NOT NULL, vec BLOB);
CREATE VIRTUAL TABLE chunks_fts USING fts5(title, text, content='chunks', content_rowid='id',
  tokenize='unicode61 remove_diacritics 2');
CREATE TRIGGER chunks_ai AFTER INSERT ON chunks BEGIN
  INSERT INTO chunks_fts(rowid, title, text) VALUES (new.id, new.title, new.text); END;
"""


def test_migration_from_v1_keeps_rows_and_vectors(tmp_path):
    root = tmp_path / "rag"
    root.mkdir()
    db = sqlite3.connect(root / "rag.db")
    db.executescript(_V1)
    blob = _vec(3).astype(np.float16).tobytes()
    db.execute(
        "INSERT INTO chunks(source, path, start, end_, title, text, private, vec) "
        "VALUES ('dev', '/x/a.py', 1, 9, 'a.py', 'stary tekst', 0, ?)",
        (blob,),
    )
    db.commit()
    db.close()
    s = Store(root, dim=8)
    row = s.db.execute("SELECT vec, project, kind, lang FROM chunks").fetchone()
    assert row == (blob, "", "text", "")
    assert s.db.execute("SELECT value FROM meta WHERE key='schema_version'").fetchone()[0] == "2"
    assert migrate(s.db) == []  # idempotent
    s.export_vectors("dev")
    hits = s.search("stary tekst", _vec(3))
    assert hits and hits[0].cos == pytest.approx(1.0, abs=1e-3) and hits[0].kind == "text"


def test_filters_sql_is_parameterised():
    sql, args = Filters.of(project="a'; DROP", path="src").sql()
    assert "DROP" not in sql and "a'; DROP" in args and "src*" in args
    assert not Filters.of()


# -- manifest-driven sources -----------------------------------------------------------------


def _manifest(tmp_path: Path) -> Path:
    own = tmp_path / "arch" / "own_app"
    own.mkdir(parents=True)
    (own / "main.py").write_text("def main():\n    pass\n")
    (own / "config.py").write_text("PASSWORD = 'x'\n")
    rows = [
        {
            "id": "own_app",
            "host": "gpu-box",
            "path": str(own),
            "origin": "own",
            "use": {"rag": "yes", "train": "yes"},
            "canonical": True,
            "size_bytes": 100,
            "secrets": [{"file": "config.py", "rule": "generic-password", "commit": "abc"}],
        },
        {
            "id": "own_app_copy",
            "host": "gpu-box",
            "path": str(own),
            "origin": "own",
            "rag": "yes",
            "duplicate_of": "own_app",
        },
        {
            "id": "client_x",
            "host": "gpu-box",
            "path": str(tmp_path / "arch" / "client_x"),
            "origin": "client",
            "rag": "private",
            "canonical": True,
        },
        {"id": "book", "host": "gpu-box", "path": "/nowhere", "origin": "learning", "rag": "no"},
        {
            "id": "far",
            "host": "laptop",
            "path": "/remote/archive/far",
            "origin": "own",
            "rag": "yes",
            "canonical": True,
            "size_bytes": 5_000_000,
        },
        {
            "id": "far2",
            "host": "laptop",
            "path": "/remote/archive/far2",
            "origin": "own",
            "rag": True,
            "size_bytes": 7_000_000,
        },
    ]
    p = tmp_path / "manifest.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows) + "{broken\n")
    return p


def test_manifest_selects_canonical_allowed_projects_and_maps_hosts(tmp_path):
    entries = load_manifest(_manifest(tmp_path))
    assert len(entries) == 6
    sel = select_projects(
        entries,
        want="yes",
        here="gpu-box",
        host_roots={"laptop": [{"from": "/remote/archive", "to": str(tmp_path / "mirror")}]},
    )
    ids = [pr.id for _p, pr in sel.roots]
    assert ids == ["own_app", "far", "far2"]
    assert sel.skipped_duplicates == 1 and sel.skipped_flag == 2
    assert sel.roots[1][0] == tmp_path / "mirror" / "far"
    assert "config.py" in sel.roots[0][1].excludes
    unmapped = select_projects(entries, want="yes", here="gpu-box")
    assert unmapped.skipped_unmapped == 2
    priv = select_projects(entries, want="private", here="gpu-box")
    assert [pr.id for _p, pr in priv.roots] == ["client_x"]
    plan = pull_plan(entries, host="laptop")
    assert [e.id for e, _b in plan] == ["far2", "far"]
    assert parse_entry({"path": "/x"}) is None


def test_manifest_source_never_reads_secret_findings(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_GATE_HOST", "gpu-box")
    m = _manifest(tmp_path)
    srcs = load_sources(
        {
            "sources": {
                "archive": {"manifest": str(m), "select": True, "code": True},
                "archive_private": {"manifest": str(m), "select": "private", "private": True},
            }
        }
    )
    arch = next(s for s in srcs if s.name == "archive")
    assert arch.project_from == "manifest" and not arch.private
    assert [p.name for _r, p in iter_files(arch)] == ["main.py"]
    root = arch.roots[0]
    assert arch.project_of(root, "main.py") == "own_app"
    priv = next(s for s in srcs if s.name == "archive_private")
    assert priv.private and [pr.id for pr in priv.projects.values()] == ["client_x"]
    # Missing manifest → no roots, nothing indexed.
    none = load_sources({"sources": {"a": {"manifest": str(tmp_path / "nope.jsonl")}}})[0]
    assert none.roots == ()


@pytest.mark.skipif(not HAVE_GIT, reason="git not installed")
def test_own_fork_indexes_only_the_owners_files(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_GATE_HOST", "gpu-box")
    fork = tmp_path / "fork"
    fork.mkdir()
    (fork / "upstream.py").write_text("def up():\n    pass\n")
    _git(fork, "init", "-q")
    _git(fork, "add", ".")
    _git(
        fork,
        "-c",
        "user.name=Up",
        "-c",
        "user.email=up@example.org",
        "commit",
        "-q",
        "-m",
        "upstream",
    )
    (fork / "mine.py").write_text("def mine():\n    pass\n")
    _git(fork, "add", ".")
    _git(
        fork,
        "-c",
        "user.name=Owner",
        "-c",
        "user.email=owner@example.org",
        "commit",
        "-q",
        "-m",
        "my change",
    )
    m = tmp_path / "m.jsonl"
    m.write_text(
        json.dumps(
            {
                "id": "fork",
                "host": "gpu-box",
                "path": str(fork),
                "origin": "own-fork",
                "rag": "yes",
                "canonical": True,
            }
        )
        + "\n"
    )
    cfg = {
        "enabled": True,
        "sources": {
            "archive": {"manifest": str(m), "code": True, "git_authors": ["owner@example.org"]}
        },
    }
    k = Knowledge(cfg, store=Store(tmp_path / "rag", dim=8), embedder=_Emb(), root=tmp_path / "rag")
    st = k.index(k.sources[0], embed=False)
    assert st.files_indexed == 1
    paths = {r[0] for r in k.store.db.execute("SELECT path FROM files")}
    assert paths == {str(fork / "mine.py")}


# -- usage log ---------------------------------------------------------------------------------


def test_usage_log_is_metadata_only(tmp_path):
    dev = _dev_tree(tmp_path)
    k = _k(tmp_path, dev)
    k.index(k.sources[0])
    k.log_usage = True
    k.search("tajne pytanie o sklep store", project="alpha", embed_query=False, caller="mcp")
    files = list((tmp_path / "rag" / "usage").glob("*.jsonl"))
    assert len(files) == 1
    raw = files[0].read_text()
    rec = json.loads(raw)
    assert "tajne" not in raw and "def top" not in raw
    assert rec["caller"] == "mcp" and rec["filters"] == {"project": ["alpha"]}
    assert rec["hits"] and {"id", "rank", "score"} <= set(rec["hits"][0])
    assert len(rec["q"]) == 24 and rec["q_len"] == len("tajne pytanie o sklep store")


# -- gateway -----------------------------------------------------------------------------------


class _RecK:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def search(self, query: str, **kw: Any) -> list[Any]:
        self.calls.append(kw)
        return []


def test_gateway_passes_filters_and_old_calls_are_unchanged():
    k = _RecK()
    g = Gateway(router=None, knowledge=k)
    g.rag_search({"query": "x"})
    assert k.calls[-1] == {"top_k": 6, "sources": None, "include_private": False}
    g.rag_search(
        {
            "query": "x",
            "project": "my_app",
            "language": ["python", "rust"],
            "path": "rpi5/src",
            "kind": "code",
        }
    )
    assert (
        k.calls[-1]["project"] == ["my_app"]
        and k.calls[-1]["language"] == ["python", "rust"]
        and k.calls[-1]["path"] == ["rpi5/src"]
    )
    with pytest.raises(GatewayError):
        g.rag_search({"query": "x", "project": 3})
    g._mcp_tool("search_knowledge", {"query": "x", "language": "dart"})
    assert k.calls[-1]["include_private"] is False and k.calls[-1]["language"] == ["dart"]
    props = MCP_TOOLS[0]["inputSchema"]["properties"]
    assert {"project", "language", "path", "kind"} <= set(props)
    assert MCP_TOOLS[0]["inputSchema"]["required"] == ["query"]


# -- local code test set ---------------------------------------------------------------------


def test_code_eval_builds_docstring_questions_and_scores_them(tmp_path):
    from llm_gate.knowledge import code_eval

    dev = _dev_tree(tmp_path)
    (dev / "alpha" / "src" / "doc.py").write_text(
        'def mean(xs):\n    """Return the arithmetic mean of a list of numbers."""\n'
        "    return sum(xs) / len(xs)\n"
    )
    files = [
        dev / "alpha" / "src" / "doc.py",
        dev / "alpha" / "src" / "store.py",
        dev / "beta" / "src" / "point.rs",
    ]
    qs = code_eval.build(files, per_lang=10)
    assert {
        "question": "Return the arithmetic mean of a list of numbers.",
        "path": str(files[0]),
        "start": 1,
        "end": 1,
        "lang": "python",
        "symbol": "mean",
    } in qs
    assert all(len(q["question"].split()) >= code_eval.MIN_WORDS for q in qs)
    k = _k(tmp_path, dev)
    k.index(k.sources[0])
    res = code_eval.evaluate(qs, lambda q: k.search(q, top_k=10, embed_query=False))
    assert res["python"]["recall@5"] == 1.0 and res["ALL"]["n"] == len(qs)
    code_eval.write(qs, tmp_path / "eval" / "code-questions.jsonl")
    assert len((tmp_path / "eval" / "code-questions.jsonl").read_text().splitlines()) == len(qs)


def test_migration_tolerates_a_concurrent_migrator(tmp_path, monkeypatch):
    from llm_gate.knowledge import store as store_mod

    root = tmp_path / "rag"
    root.mkdir()
    db = sqlite3.connect(root / "rag.db")
    db.executescript(_V1)
    db.commit()
    stale = sqlite3.connect(root / "rag.db")
    # Another process adds the columns between our PRAGMA and our ALTER.
    real = store_mod._V2_COLUMNS
    monkeypatch.setattr(store_mod, "_V2_COLUMNS", real)
    for col, decl in real[:2]:
        db.execute(f"ALTER TABLE chunks ADD COLUMN {col} {decl}")
    db.commit()

    class _Stale:
        def __init__(self, conn: sqlite3.Connection) -> None:
            self.conn = conn

        def execute(self, sql: str, *a: Any) -> Any:
            if sql.startswith("PRAGMA table_info"):
                return iter([(0, "id"), (1, "source")])  # what it saw before
            return self.conn.execute(sql, *a)

        def executescript(self, sql: str) -> Any:
            return self.conn.executescript(sql)

        def __enter__(self) -> Any:
            return self.conn.__enter__()

        def __exit__(self, *exc: object) -> Any:
            return self.conn.__exit__(*exc)

    added = migrate(_Stale(stale))  # type: ignore[arg-type]
    assert "project" not in added and "lang" in added

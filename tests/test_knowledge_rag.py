# SPDX-License-Identifier: AGPL-3.0-or-later
"""The knowledge base: secret hygiene, chunking, sources, the hybrid store, the
compute pool, the private/cloud split and the gateway's /v1/rag/search."""

from __future__ import annotations

import json
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from llm_gate.config import PACKAGE_DEFAULTS
from llm_gate.gateway.server import Gateway, make_handler
from llm_gate.knowledge.chunker import chunk_text, kind_of, read_document
from llm_gate.knowledge.compute_pool import (
    ComputePool,
    Worker,
    in_window,
    workers_from_mesh,
)
from llm_gate.knowledge.embed import FOREIGN_VRAM_MIB, nvidia_busy
from llm_gate.knowledge.knowledge import Knowledge, render
from llm_gate.knowledge.secrets import (
    REDACTED,
    is_forbidden,
    redact,
    root_forbidden,
)
from llm_gate.knowledge.sources import Source, iter_files, load_sources
from llm_gate.knowledge.store import Hit, Store, fts_query
from llm_gate.llm.localllm import LlmError
from llm_gate.routing.model_router import ModelRouter

CONFIGS = PACKAGE_DEFAULTS
NOW = datetime(2026, 12, 22, 12, 0)


# -- secrets ----------------------------------------------------------------------------


def test_secret_files_are_never_read():
    for p in [
        ".ssh/id_ed25519",
        "x/.gnupg/pubring.kbx",
        "secrets.env",
        "app/.env",
        ".env.local",
        "certs/server.key",
        "tls.pem",
        ".config/llm-gate/llm.yaml",
        ".kube/config",
        ".claude/settings.json",
        ".mcp.json",
        "x/kubeconfig",
    ]:
        assert is_forbidden(p), p
    for p in ["docs/README.md", "src/main.rs", "configs/llm.yaml", "notes/env.md"]:
        assert not is_forbidden(p), p
    assert root_forbidden(Path("/home/u/.ssh"))
    assert not root_forbidden(Path("/home/u/.local/share/llm-gate/data"))


def test_tokens_are_redacted_before_storage():
    text = (
        "ANTHROPIC_API_KEY=sk-ant-api03-AbCdEfGhIjKlMnOpQrStUvWxYz012345\n"
        "token: ghp_abcdefghijklmnopqrstuvwxyz0123456789\n"
        "LLM_GATE_TOKEN=3f9a1c7e5b2d4f6a8c0e1b3d5f7a9c1e3f5a7b9d\n"
        "password = hunter2hunter2\n"
        "zwykły tekst o radiu Trójka"
    )
    out = redact(text)
    assert "sk-ant" not in out and "ghp_" not in out and "hunter2" not in out
    assert "3f9a1c7e" not in out
    assert "LLM_GATE_TOKEN=" + REDACTED in out
    assert "zwykły tekst o radiu Trójka" in out
    chunks = chunk_text(text, path="x.env.md", source="dev", private=False)
    assert all("sk-ant" not in c.text for c in chunks)


@pytest.mark.parametrize(
    "line",
    [
        # The name only looks like one that says secret.
        "books = Book.objects.filter(Q(author=Caller) | Q(author=request.user))",
        "authority = 'example'; authored_by: somebody",
        "tokenizer = whitespace_splitter",
        "authors: everybody",
        "hashlib = something",
        "secretary: Somebody",
        "f(token=caller)",
        'password=request.POST["p"]',
        "token = get_token()",
        "digest = hashlib.sha256(data)",
        # The name does, the value is code.
        "Q(auth=Caller)",
        "login(token=request.user, password=None)",
        'SECRET_KEY = os.environ["SECRET_KEY"]',
        'SECRET_KEY = env.str("SECRET_KEY")',
        "token = get_token(user)",
        "        token=request.auth,",
        "        password=password,",
        "    api_key: SecretStr",
        "password_hash: Mapped[str] = mapped_column()",
        "if token == expected_token:",
        "interface A { password: string; }",
        "  authToken: this.config.authToken,",
        "const apiKey = process.env.API_KEY!;",
        "if (user.token===session.token) {",
        "let token: Option<String> = None;",
    ],
)
def test_code_is_not_redacted(line: str) -> None:
    assert redact(line) == line


@pytest.mark.parametrize(
    "line",
    [
        "PASSWORD={s}",
        "export AUTH_TOKEN={s}",
        "  - DB_PASSWORD={s}",
        "docker run -e PGPASSWORD={s} image",
        "TS_AUTHKEY={s}",
        "OAUTH2_SECRET={s}",
        "auth-token: {s}",
        "password: {s}",
        "password = {s}",
        "the login (password: {s})",
        "host=db;password={s};",
        "tool --password={s}",
        "https://example.org/x?token={s}&y=1",
        "authority: https://example.org/x?token={s}",
        'apiKey: "{s}",',
        '"password": "{s}"',
        'login(password="{s}")',
        'SECRET_KEY = "{s}"',
        "//registry.example.org/:_authToken={s}",
        "Authorization: {s}",
        "secret_hash = {s}",
    ],
)
@pytest.mark.parametrize(
    "secret", ["correcthorse", "p4ssw0rd!x", "3f9a1c7e5b2d4f6a", "Zk3.Cl2FMQ.xY9z"]
)
def test_secrets_are_still_redacted(line: str, secret: str) -> None:
    assert secret not in redact(line.format(s=secret))


@pytest.mark.parametrize(
    "line",
    """db.password=my_dog
 password=my_dog
# password=my_dog
password: myDogRex
password: hunter.two
POSTGRES_PASSWORD: my.secret.pw
MYSQL_ROOT_PASSWORD: rootpassword
- postgres_password=my_dog
api_key: AbCdEfGhIjKl
token = AbCdEfGhIjKlMnOp
client_secret = GOCSPX_abcdefg
token: eyJhbGciOi.eyJzdWIi.abcDEFghi
//registry.npmjs.org/:_auth=dXNlcjpwYXNz
Authorization: AbcDefGhi
X-Auth-Token: AbcDefGhi
X-Api-Key: AbcDefGhiJkl
host=x user=me password=my_dog
Server=x;User Id=me;Password=my_dog;
curl -d password=my_dog
12:password=my_dog
.env:3:db_password=my_dog
+password = my_dog
password = Sunshine
SECRET_KEY = Django_insecure
TOKEN = AbcDefGhi
secret = change_me
token = default_token
@override_settings(SECRET_KEY=other.key)
connect(password=hunter2x)
token = pass(12345)
password=my_dog,""".splitlines(),
)
def test_a_value_that_could_be_a_name_is_redacted(line: str) -> None:
    out = redact(line)
    assert REDACTED in out
    for value in ("dog", "Dog", "bCdE", "bcDe", "nshine", "insecure", "hunter", "12345", "wYXNz"):
        assert value not in out


@pytest.mark.parametrize(
    "name",
    [
        "AUTHPASS",
        "SMTPAUTHPASS",
        "authpw",
        "authcookie",
        "authinfo",
        "authid",
        "authuser",
        "HASHSALT",
        "hashsalt",
        "hashedpw",
        "hashed",
        "authed_cookie",
        "AUTHENTICATOR",
        "authenticator_seed",
        "TOKENISSUER",
        "SECRETARN",
        "SECRETARGS",
        "APITOKENIS",
        "tokenize_key",
        "authorization",
        "authorisation",
        "oauth",
        "DB_PASSWORD",
        "author_token",
        "AuthorPassword",
    ],
)
def test_names_that_say_secret(name: str) -> None:
    for value in ("myDogRex", "my_dog_rex", "Sunshine", "my.secret.pw", "hunter2x"):
        for form in ("{}={}", "  {} = {}", "{}: {}", "# {}={}", "x=1 {}={}", '{}: "{}"'):
            assert value not in redact(form.format(name, value)), (form, value)


@pytest.mark.parametrize(
    "name",
    [
        "author",
        "authors",
        "authored",
        "authorship",
        "authority",
        "authorities",
        "authorized",
        "hashlib",
        "hashmap",
        "hashtable",
        "tokenizer",
        "Tokenizer",
        "tokenize",
        "tokenization",
        "secretary",
    ],
)
def test_names_that_only_contain_such_a_word(name: str) -> None:
    assert redact(f"{name} = something") == f"{name} = something"


@pytest.mark.parametrize(
    "line",
    [
        "Password: " + "_" * 5000 + ".",
        "token = " + "a_" * 3000 + "#",
        "token = " + "a." * 3000 + "#",
        "token = " + "a(" * 3000,
        "token = f(a)" + ".a()" * 2000 + "#",
        "token: A<" + ">" * 5000 + "x",
        "token: " + "A<]" * 2000,
        "password=f(" + ")" * 5000 + "x",
        "token" + " " * 5000,
        "auth-" * 2000,
        "hash" * 3000,
        "token=" * 3000,
        "token==" * 3000,
        "author=" * 3000,
        "authorize" * 2000 + "=abcdefgh",
        "f(token=a_bcdef," * 1000,
    ],
    ids=lambda line: line[:12],
)
def test_no_line_takes_long_to_redact(line: str) -> None:
    start = time.perf_counter()
    redact(line)
    assert time.perf_counter() - start < 0.8


# -- chunking / reading -------------------------------------------------------------------


def test_markdown_chunks_carry_the_heading_and_line_range():
    md = "# Gateway\n" + "tekst o bramce\n" * 120 + "## Token\n" + "o tokenie\n" * 120
    chunks = chunk_text(
        md, path="/r/docs/x.md", source="dev", private=False, max_chars=1200, label="proj/docs/x.md"
    )
    assert len(chunks) >= 3
    assert chunks[0].title == "proj/docs/x.md › Gateway" and chunks[0].start == 1
    assert any(c.title.endswith("› Token") for c in chunks)
    assert all(c.end >= c.start for c in chunks)
    # Overlap: consecutive chunks share a few lines, nothing is lost.
    assert chunks[1].start <= chunks[0].end + 1


def test_kinds_and_binary_files(tmp_path):
    assert kind_of(Path("a.py")) == "text" and kind_of(Path("Makefile")) == "text"
    assert kind_of(Path("a.pdf")) == "pdf" and kind_of(Path("a.docx")) == "zipxml"
    assert kind_of(Path("a.png")) == ""
    b = tmp_path / "bin.txt"
    b.write_bytes(b"abc\x00def")
    assert read_document(b) is None


def test_sources_walk_excludes_and_privacy(tmp_path):
    (tmp_path / "proj" / "target").mkdir(parents=True)
    (tmp_path / "proj" / ".ssh").mkdir()
    (tmp_path / "proj" / "src").mkdir()
    (tmp_path / "proj" / "src" / "a.py").write_text("print(1)\n")
    (tmp_path / "proj" / "target" / "b.rs").write_text("fn x(){}\n")
    (tmp_path / "proj" / ".ssh" / "config").write_text("Host x\n")
    (tmp_path / "proj" / "secrets.env").write_text("K=v\n")
    (tmp_path / "proj" / "vllm").mkdir()
    (tmp_path / "proj" / "vllm" / "c.py").write_text("x=1\n")
    srcs = load_sources(
        {
            "sources": {
                "dev": {"paths": [str(tmp_path / "proj")], "exclude": ["vllm"]},
                "keys": {"paths": [str(tmp_path / "proj" / ".ssh")], "private": True},
            }
        }
    )
    dev = next(s for s in srcs if s.name == "dev")
    keys = next(s for s in srcs if s.name == "keys")
    assert keys.roots == ()  # a key store can't even be configured
    files = [p.name for _r, p in iter_files(dev)]
    assert files == ["a.py"]


# -- store ------------------------------------------------------------------------------------


def _vec(*hot: int, dim: int = 8) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    for h in hot:
        v[h] = 1.0
    return (v / np.linalg.norm(v)).astype(np.float32)


def test_fts_query_is_safe():
    assert fts_query('jak działa "bramka" OR x; DROP') == '"jak" OR "dział"* OR "bramk"* OR "drop"'
    # Long words match their inflections.
    assert fts_query("przykładów komendy") == '"przykła"* OR "komen"*'
    assert fts_query("a b") == ""


def test_hybrid_search_fuses_and_filters_private(tmp_path):
    from llm_gate.knowledge.chunker import Chunk

    st = Store(tmp_path, dim=8)
    ids = st.replace_file(
        "dev",
        "/d/gateway.md",
        1.0,
        10,
        [Chunk("dev", "/d/gateway.md", 1, 5, "gateway › Token", "Bramka LLM wymaga tokenu", False)],
    )
    st.set_vectors(ids, np.stack([_vec(0)]))
    ids2 = st.replace_file(
        "notes",
        "/j/notes.json",
        1.0,
        10,
        [Chunk("notes", "/j/notes.json", 1, 1, "notatki", "Kod do furtki to cztery", True)],
    )
    st.set_vectors(ids2, np.stack([_vec(1)]))
    st.export_vectors("dev")
    st.export_vectors("notes")
    hits = st.search("bramka tokenu", _vec(0), top_k=3)
    assert hits[0].path == "/d/gateway.md" and hits[0].cos == pytest.approx(1.0, abs=1e-3)
    hits = st.search("kod furtki", _vec(1), top_k=3)
    assert hits[0].private
    assert all(not h.private for h in st.search("kod furtki", _vec(1), include_private=False))
    # Re-indexing an unchanged chunk keeps its vector (no re-embed).
    st.replace_file(
        "dev",
        "/d/gateway.md",
        2.0,
        10,
        [Chunk("dev", "/d/gateway.md", 1, 5, "gateway › Token", "Bramka LLM wymaga tokenu", False)],
    )
    assert st.missing_vectors("dev", 10) == []
    assert st.stats()["dev"] == {"files": 1, "chunks": 1, "embedded": 1}
    st.remove_files(["/d/gateway.md"])
    assert "dev" not in st.stats()


def _add(st: Store, source: str, private: bool, texts: list[str]) -> list[int]:
    from llm_gate.knowledge.chunker import Chunk

    path = f"/{source}/{private}.md"
    return st.replace_file(
        source, path, 1.0, 1, [Chunk(source, path, 1, 1, "", t, private) for t in texts]
    )


@pytest.mark.parametrize(
    ("flag", "args"),
    [
        (True, {"include_private": False}),
        (False, {"include_private": False, "private_sources": {"crowd"}}),
        (False, {"hidden_sources": {"crowd"}}),
        (False, {"sources": ["few"]}),
    ],
)
def test_rows_the_caller_may_not_have_take_no_place_among_the_keyword_candidates(
    tmp_path, flag, args
):
    st = Store(tmp_path, dim=8)
    _add(st, "crowd", flag, ["furtka"] * 200)  # shorter, so each ranks above the five
    few = _add(st, "few", False, ["furtka " + "inne słowa " * 20] * 5)
    assert {h.id for h in st.search("furtka", top_k=50, **args)} == set(few)


@pytest.mark.parametrize("include_private", [True, False])
@pytest.mark.parametrize("sources", [None, ["open", "notes"], ["late"]])
@pytest.mark.parametrize("hidden", [set(), {"open"}, {"late", "notes"}])
def test_what_a_search_may_return_and_its_keyword_ranking(
    tmp_path, include_private, sources, hidden
):
    st = Store(tmp_path, dim=8)
    rows: dict[int, tuple[str, bool]] = {}
    # "late" is private by today's configuration only: its stored flags still say shareable.
    for n, (src, flag) in enumerate(
        [("open", False), ("open", True), ("notes", True), ("late", False)]
    ):
        texts = ["furtka" + " słowo" * (4 * k + n) for k in range(3)]  # all lengths differ
        ids = _add(st, src, flag, texts)
        st.set_vectors(ids, np.stack([_vec(0, n + 1)] * 3))
        rows |= {i: (src, flag or src == "late") for i in ids}
    for src in ("open", "notes", "late"):
        st.export_vectors(src)
    may = {
        i
        for i, (src, private) in rows.items()
        if (include_private or not private) and (not sources or src in sources)
        if src not in hidden
    }
    ranking = [
        i
        for (i,) in st.db.execute(
            "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH 'furtka' ORDER BY rank"
        )
        if i in may
    ]
    for qvec in (None, _vec(0)):  # keywords alone, then fused with the vectors
        hits = st.search(
            "furtka",
            qvec,
            top_k=50,
            sources=sources,
            include_private=include_private,
            private_sources={"late"},
            hidden_sources=hidden,
        )
        assert {h.id for h in hits} == may
        assert {h.id: h.lex_rank for h in hits} == {i: r for r, i in enumerate(ranking)}


def test_partly_embedded_source_counts_and_exports_only_its_vectors(tmp_path):
    from llm_gate.knowledge.chunker import Chunk

    st = Store(tmp_path, dim=8)
    ids = st.replace_file(
        "dev",
        "/d/a.md",
        1.0,
        10,
        [Chunk("dev", "/d/a.md", k, k, f"a {k}", f"tekst numer {k}", False) for k in range(5)],
    )
    st.set_vectors(ids[1:3], np.stack([_vec(1), _vec(2)]))
    assert st.count_missing("dev") == 3
    assert st.export_vectors("dev") == 2
    mat = np.load(tmp_path / "vectors" / "dev.npy")
    got = np.load(tmp_path / "vectors" / "dev.ids.npy")
    assert got.tolist() == list(ids[1:3])
    assert mat.shape == (2, 8) and mat[1] == pytest.approx(_vec(2), abs=1e-3)


class _FakeEmbedder:
    def __init__(self, table: dict[str, np.ndarray], batch: int = 2) -> None:
        self.table, self.batch = table, batch
        self.available = True

    def embed_query(self, text: str) -> np.ndarray:
        for k, v in self.table.items():
            if k in text.lower():
                return v
        return _vec(7)

    def embed_many(self, texts, *, stop=lambda: False):
        return [
            np.stack([self.embed_query(t) for t in texts[i : i + self.batch]])
            for i in range(0, len(texts), self.batch)
        ]


def _knowledge(tmp_path: Path) -> Knowledge:
    docs = tmp_path / "dev"
    docs.mkdir()
    (docs / "gateway.md").write_text("# Bramka\nBramka LLM na serwerze wymaga tokenu.\n")
    notes = tmp_path / "notes"
    notes.mkdir()
    (notes / "furtka.md").write_text("# Furtka\nKod do furtki zapisany przez właściciela.\n")
    cfg = {
        "enabled": True,
        "search": {"min_cos": 0.5, "budget_ms": 5000},
        "sources": {
            "dev": {"paths": [str(docs)]},
            "notes": {"paths": [str(notes)], "private": True},
        },
    }
    emb = _FakeEmbedder({"bramk": _vec(0), "furtk": _vec(1)})
    k = Knowledge(cfg, store=Store(tmp_path / "rag", dim=8), embedder=emb, root=tmp_path / "rag")
    for src in k.sources:
        st = k.index(src)
        assert st.files_indexed == 1 and st.embedded >= 1 and st.pending == 0
    return k


def test_a_busy_embedder_still_gives_keyword_passages_in_budget(tmp_path):
    import time as _time

    k = _knowledge(tmp_path)
    release = threading.Event()

    class _Busy:
        def embed_query(self, text: str) -> np.ndarray:
            release.wait(5)  # stuck behind a bulk index
            return _vec(0)

    k._embedder = _Busy()
    t = _time.monotonic()
    ctx = k.context_for("jak działa bramka", header="H:", budget_ms=400)
    took = _time.monotonic() - t
    release.set()
    assert took < 0.6
    assert ctx.hits and ctx.hits[0].path.endswith("gateway.md") and ctx.hits[0].cos is None


def test_knowledge_context_splits_private_from_cloud(tmp_path):
    k = _knowledge(tmp_path)
    ctx = k.context_for("jak działa bramka", header="H:")
    assert not ctx.local_only and "tokenu" in ctx.cloud and ctx.cloud == ctx.local
    ctx = k.context_for("jaki jest kod do furtki", header="H:")
    assert ctx.local_only and "furtki" in ctx.local and "furtki" not in ctx.cloud
    assert ctx.sources[0].startswith(str(tmp_path / "notes" / "furtka.md"))
    # Nothing above the floor → no context at all.
    assert k.context_for("pogoda w Krakowie", header="H:").hits == []
    # Off → nothing, without touching the store.
    k.enabled = False
    assert k.context_for("bramka").hits == []


def test_nightly_tuning_overrides_within_bounds(tmp_path):
    k = _knowledge(tmp_path)
    (k.root / "tuning.json").write_text(json.dumps({"w_vec": 99, "min_cos": 0.1}))
    p = k.search_params()
    assert p["w_vec"] == 2.0 and p["min_cos"] == 0.30


def test_render_respects_the_budget():
    hits = [Hit(i, "dev", f"/x/{i}.md", 1, 2, f"t{i}", "x" * 500, False) for i in range(10)]
    out = render(hits, "H:", 1200)
    assert out.startswith("\n\nH:") and len(out) <= 1300


# -- compute pool ----------------------------------------------------------------------------


def _pool(clock: datetime, up: set[str], busy: bool = False) -> ComputePool[Any, Any]:
    ws = [
        Worker("igpu", "gpu-box", "u1", "bge-m3", when="always", priority=60),
        Worker("big-gpu", "gpu-box", "u2", "bge-m3", when="night", priority=90),
        Worker("laptop", "laptop", "u3", "bge-m3", when="reachable", priority=80),
    ]
    return ComputePool(
        ws, probe=lambda w: w.name in up, gpu_busy=lambda _w: busy, clock=lambda: clock
    )


def test_the_big_gpu_is_only_used_at_night_and_when_idle():
    assert in_window(datetime(2026, 1, 1, 23), (23, 7)) and in_window(
        datetime(2026, 1, 1, 3), (23, 7)
    )
    assert not in_window(datetime(2026, 1, 1, 12), (23, 7))
    all_up = {"igpu", "big-gpu", "laptop"}
    assert _pool(NOW, all_up).pick().name == "laptop"  # day: no big GPU
    assert _pool(NOW.replace(hour=3), all_up).pick().name == "big-gpu"
    assert _pool(NOW.replace(hour=3), all_up, busy=True).pick().name == "laptop"
    assert _pool(NOW, {"igpu", "big-gpu"}).pick().name == "igpu"  # laptop asleep


def test_an_idle_big_gpu_works_by_day_until_something_else_needs_it():
    ws = [
        Worker("igpu", "gpu-box", "u1", "bge-m3", when="always", priority=60),
        Worker("big-gpu", "gpu-box", "u2", "bge-m3", when="idle", priority=90),
    ]
    busy = {"v": False}
    pool: ComputePool[Any, Any] = ComputePool(
        ws, probe=lambda _w: True, gpu_busy=lambda _w: busy["v"], clock=lambda: NOW
    )
    assert not in_window(NOW, (23, 7))  # midday
    assert pool.pick().name == "big-gpu"
    busy["v"] = True  # a game starts
    assert pool.pick().name == "igpu"


def test_a_desktop_gpu_is_busy_for_games_vllm_and_foreign_work_but_not_for_our_own_load():
    def st(util: int, procs: list[tuple[str, int]], game: bool = False) -> Any:
        return lambda: {"util": util, "procs": procs, "game": game}

    desktop = [("cosmic-comp", 135), ("/usr/lib/gnome-remote-desktop-daemon", 260)]
    assert not nvidia_busy(state=st(0, desktop))(None)  # idle desktop
    assert not nvidia_busy(state=st(0, [*desktop, ("python3", 3000)]))(None)  # a small model loaded
    assert not nvidia_busy(state=st(95, [*desktop, ("/usr/bin/ollama", 1400)]))(None)  # us
    assert nvidia_busy(state=st(0, desktop, game=True))(None)  # GameMode
    assert nvidia_busy(state=st(0, [("vllm", FOREIGN_VRAM_MIB + 9000)]))(None)
    assert nvidia_busy(state=st(80, desktop))(None)  # someone's job

    def broken() -> Any:
        raise FileNotFoundError("nvidia-smi")

    assert nvidia_busy(state=broken)(None)  # can't tell → leave it alone


def test_a_worker_uses_its_first_answering_url_cable_then_vpn():
    up = {"http://tb", "http://ts"}
    w = Worker("laptop", "laptop", "http://tb", "bge-m3", fallback_urls=("http://ts",))
    t = {"now": 0.0}
    pool: ComputePool[Any, Any] = ComputePool(
        [w], probe=lambda x: x.url in up, monotonic=lambda: t["now"], probe_ttl_s=60
    )
    assert pool.pick().url == "http://tb"
    up.discard("http://tb")  # cable out
    t["now"] += 61
    assert pool.pick().url == "http://ts"
    assert pool.call(lambda x, _b: x.url, 0) == "http://ts"
    up.clear()
    t["now"] += 61
    assert pool.pick() is None  # laptop asleep
    up.add("http://tb")
    t["now"] += 61
    assert pool.status()[0]["url"] == "http://tb"


def test_failed_batches_move_to_another_worker():
    pool = _pool(NOW.replace(hour=3), {"igpu", "big-gpu", "laptop"})

    def fn(w: Worker, b: int) -> str:
        if w.name == "big-gpu":
            raise RuntimeError("cuda oom")
        return f"{w.name}:{b}"

    out = pool.map_batches(fn, list(range(12)))
    assert all(o is not None and not o.startswith("big-gpu") for o in out)
    assert pool.call(lambda w, b: f"{w.name}:{b}", 1) == "big-gpu:1"


def test_workers_come_from_the_mesh():
    from llm_gate.mesh import Mesh

    mesh = Mesh(
        {
            "nodes": {
                "gpu-box": {
                    "host": "127.0.0.1",
                    "resources": {
                        "embed": {
                            "igpu-bge-m3": {
                                "kind": "ollama",
                                "url": "http://127.0.0.1:11435",
                                "model": "bge-m3",
                                "when": "always",
                            }
                        }
                    },
                },
                "laptop": {
                    "host": "192.0.2.21",
                    "resources": {
                        "embed": {
                            "laptop-bge-m3": {
                                "kind": "ollama",
                                "url": "http://192.0.2.21:11434",
                                "model": "bge-m3",
                                "parallel": 2,
                                "fallback_urls": ["http://198.51.100.2:11434"],
                            }
                        }
                    },
                },
            }
        }
    )
    ws = {w.name: w for w in workers_from_mesh(mesh, "embed")}
    assert ws["laptop-bge-m3"].fallback_urls == ("http://198.51.100.2:11434",)
    assert ws["igpu-bge-m3"].when == "always" and ws["laptop-bge-m3"].when == "reachable"
    assert ws["laptop-bge-m3"].weight == 2


class _Fake:
    def __init__(self, answer: str | None) -> None:
        self.answer, self.available, self.calls = answer, True, []

    def chat(self, user: str, *, system: str | None = None, history: Any = None) -> str:
        self.calls.append((user, system))
        if self.answer is None:
            raise LlmError("down")
        return self.answer

    def chat_stream(self, user: str, **kw: Any):
        yield self.chat(user, **kw)


# -- gateway ------------------------------------------------------------------------------------


def test_gateway_rag_search_needs_the_token_and_hides_private_by_default(tmp_path):
    k = _knowledge(tmp_path)
    gw = Gateway(ModelRouter({"routing": {"tasks": {}}}), k)
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(gw, "s3cret"))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}/v1/rag/search"

    def post(body: dict[str, Any], token: str | None = "s3cret") -> dict[str, Any]:
        headers = {"Content-Type": "application/json"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        req = urllib.request.Request(url, data=json.dumps(body).encode(), headers=headers)
        with urllib.request.urlopen(req, timeout=5) as resp:
            return json.loads(resp.read())

    try:
        with pytest.raises(urllib.error.HTTPError) as e:
            post({"query": "furtka"}, token=None)
        assert e.value.code == 401
        assert post({"query": "kod do furtki"})["data"] == []
        data = post({"query": "kod do furtki", "include_private": True})["data"]
        assert data and data[0]["private"]
        assert post({"query": "bramka tokenu"})["data"][0]["source"] == "dev"
        with pytest.raises(urllib.error.HTTPError) as e:
            post({"query": ""})
        assert e.value.code == 400
    finally:
        srv.shutdown()


def test_source_dataclass_defaults():
    s = Source("x", ())
    assert not s.private and s.refresh == "nightly" and "node_modules" in s.exclude


def test_a_chunk_not_embedded_yet_is_found_by_its_words(tmp_path):
    """A big source is text-indexed by day and embedded over nights: until then
    its strongest lexical hits must still answer (they have no cosine)."""
    k = _knowledge(tmp_path)
    late = tmp_path / "dev" / "wireguard.md"
    late.write_text("# Tunel\nKonfiguracja tunelu wireguard między serwerem a laptopem.\n")
    st = k.index(next(s for s in k.sources if s.name == "dev"), embed=False)
    assert st.files_indexed == 1
    hits = k.search("konfiguracja tunelu wireguard")
    assert hits and hits[0].path == str(late) and hits[0].cos is None
    assert hits[0].lex_rank == 0


def test_a_question_uses_the_always_on_worker_and_probes_nothing_else():
    from llm_gate.knowledge.embed import PoolEmbedder

    probed: list[str] = []
    busy_checks: list[str] = []
    ws = [
        Worker("big-gpu", "gpu-box", "u2", "bge-m3", when="night", priority=90),
        Worker("laptop", "laptop", "u3", "bge-m3", when="reachable", priority=80),
        Worker("igpu", "gpu-box", "u1", "bge-m3", when="always", priority=60),
    ]
    pool: ComputePool[Any, Any] = ComputePool(
        ws,
        probe=lambda w: probed.append(w.name) or True,
        gpu_busy=lambda w: busy_checks.append(w.name) or False,
        clock=lambda: NOW.replace(hour=3),
    )
    used: list[str] = []

    def fake(w: Worker, texts: Any) -> np.ndarray:
        used.append(w.name)
        return np.stack([_vec(0) for _ in texts])

    emb = PoolEmbedder(pool, embed_fn=fake)
    emb.embed_query("pytanie")
    assert used == ["igpu"] and probed == ["igpu"] and busy_checks == []
    # Bulk work at night still goes to the big GPU first.
    used.clear()
    emb.embed_many(["a"] * 4)
    assert "big-gpu" in used


def test_system_snapshot_never_copies_reports_from_private_dirs(tmp_path, monkeypatch):
    from llm_gate.knowledge import system_state

    monkeypatch.setattr(system_state, "_run", lambda *a, **k: "")
    learn = tmp_path / "assistant" / "learning" / "reports"
    learn.mkdir(parents=True)
    (learn / "2026-12-21.md").write_text("## Digest lokalny\n- tematy: wakacje w górach\n")
    other = tmp_path / "backups"
    other.mkdir()
    (other / "last.md").write_text("backup OK\n")
    out = tmp_path / "system"
    out.mkdir()
    system_state.collect(
        out,
        report_dirs=[learn, {"path": str(other), "pattern": "*.md"}],
        private_dirs=[tmp_path / "assistant"],
    )
    text = "".join(p.read_text() for p in out.glob("*.md"))
    assert "wakacje" not in text and "backup OK" in text


def test_system_snapshot_lists_only_the_configured_units(tmp_path, monkeypatch):
    from llm_gate.knowledge import system_state

    calls: list[list[str]] = []

    def run(cmd: list[str], timeout: float = 20.0) -> str:
        calls.append(cmd)
        return "unit.service loaded active running" if "list-units" in cmd else ""

    monkeypatch.setattr(system_state, "_run", run)
    out = tmp_path / "system"
    system_state.collect(out, units=["myapp*"], title="Stan testu")
    listed = [c for c in calls if "list-units" in c]
    assert listed and "myapp*" in listed[0]
    assert (out / "services.md").read_text().startswith("# Stan testu — services")
    calls.clear()
    system_state.collect(out)
    assert not [c for c in calls if "list-units" in c]


def test_dev_skips_python_envs_and_build_caches_whatever_their_name(tmp_path):
    proj = tmp_path / "proj"
    files = {
        "src/a.py": "x",
        ".venv-tts/lib/torch/b.py": "x",
        "env311/pyvenv.cfg": "home=/usr",
        "env311/lib/c.py": "x",
        ".docker-target/CACHEDIR.TAG": "Signature",
        ".docker-target/debug/d.rs": "x",
        "vendor/site-packages/e.py": "x",
        "pkg/foo-1.0.dist-info/LICENSE.txt": "x",
    }
    for rel, text in files.items():
        (proj / rel).parent.mkdir(parents=True, exist_ok=True)
        (proj / rel).write_text(text)
    dev = load_sources({"sources": {"dev": {"paths": [str(proj)]}}})[0]
    assert [p.name for _r, p in iter_files(dev)] == ["a.py"]


def test_a_documents_only_source_matches_case_insensitively(tmp_path):
    nas_cfg = {
        "paths": [str(tmp_path)],
        "enabled": True,
        "private": True,
        "include": ["*.pdf", "*.docx", "*.odt", "*.ods", "*.odp", "*.pptx", "*.xlsx"],
    }
    for name in ["SKAN.PDF", "umowa.docx", "notes.txt", "main.c", "build.log", "a.odt"]:
        (tmp_path / name).write_bytes(b"x")
    nas = next(s for s in load_sources({"sources": {"nas": nas_cfg}}) if s.name == "nas")
    assert sorted(p.name for _r, p in iter_files(nas)) == ["SKAN.PDF", "a.odt", "umowa.docx"]

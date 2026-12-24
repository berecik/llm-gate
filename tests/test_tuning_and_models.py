# SPDX-License-Identifier: AGPL-3.0-or-later
"""Search tuning from test questions; served model names from config."""

from __future__ import annotations

import json
import random
import threading
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from llm_gate.gateway.server import (
    MODELS,
    Gateway,
    GatewayError,
    make_ollama_handler,
    models_from_config,
    ollama_tags,
)
from llm_gate.knowledge.knowledge import Knowledge
from llm_gate.knowledge.store import Store
from llm_gate.knowledge.tuning import sample_test_chunks, save_questions, tune
from llm_gate.routing.model_router import ModelRouter, Task

TOPICS = [
    "bramka",
    "furtka",
    "pogoda",
    "radio",
    "kalendarz",
    "notatki",
    "budzik",
    "pociąg",
    "rower",
    "ogród",
    "kuchnia",
    "garaż",
]


class _HashEmbedder:
    available = True
    batch = 64

    def _v(self, text: str) -> np.ndarray:
        v = np.zeros(16, dtype=np.float32)
        for i, t in enumerate(TOPICS):
            if t in text.lower():
                v[i] = 1.0
        v[15] = 0.05
        return v / np.linalg.norm(v)

    def embed_query(self, text: str) -> np.ndarray:
        return self._v(text)

    def embed_many(self, texts: list[str], *, stop: Any = lambda: False) -> list[np.ndarray]:
        return [
            np.stack([self._v(t) for t in texts[i : i + self.batch]])
            for i in range(0, len(texts), self.batch)
        ]


def _knowledge(tmp_path: Path) -> Knowledge:
    docs = tmp_path / "dev"
    docs.mkdir()
    for t in TOPICS:
        (docs / f"{t}.md").write_text(f"# {t}\n" + f"Opis tematu {t}. " * 40 + "\n")
    k = Knowledge(
        {"enabled": True, "sources": {"dev": {"paths": [str(docs)]}}},
        store=Store(tmp_path / "rag", dim=16),
        embedder=_HashEmbedder(),
        root=tmp_path / "rag",
    )
    k.index(k.sources[0])
    return k


def test_sampled_chunks_become_stored_questions(tmp_path: Path) -> None:
    k = _knowledge(tmp_path)
    tests = sample_test_chunks(k.store, 5, sources=("dev",), rng=random.Random(1))
    assert len(tests) == 5 and all(len(t["text"]) <= 900 for t in tests)
    answers = [
        {"fragment": 0, "question": "Co to jest?"},
        {"fragment": 1, "pytanie": "Gdzie to jest?"},
        {"fragment": 99, "question": "out of range"},
        {"fragment": 2, "question": "co to jest?"},
    ]  # duplicate, any case
    assert save_questions(k.root, tests, answers) == 2
    rows = (k.root / "eval" / "questions.jsonl").read_text().splitlines()
    assert [json.loads(r)["path"] for r in rows] == [tests[0]["path"], tests[1]["path"]]


def test_tune_needs_ten_questions_and_reports_the_grid(tmp_path: Path) -> None:
    k = _knowledge(tmp_path)
    assert tune(k)["questions"] == 0
    qpath = k.root / "eval" / "questions.jsonl"
    rows = []
    for t in TOPICS:
        hit = k.store.search(t, k.embedder.embed_query(t), top_k=1)[0]
        rows.append(
            {"question": f"opis tematu {t}", "path": hit.path, "start": hit.start, "end": hit.end}
        )
    qpath.parent.mkdir(parents=True, exist_ok=True)
    qpath.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tune(k)
    assert out["questions"] == len(TOPICS) and out["without_vector"] == 0
    assert out["mrr_before"] > 0.5 and len(out["grid"]) == 6
    assert "mrr_after" in out


@pytest.mark.parametrize("failing", [1, len(TOPICS)])
@pytest.mark.parametrize("how", ["raises", "none"])
def test_tune_is_skipped_when_a_question_has_no_vector(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failing: int, how: str
) -> None:
    k = _knowledge(tmp_path)
    qpath = k.root / "eval" / "questions.jsonl"
    qpath.parent.mkdir(parents=True, exist_ok=True)
    rows = [{"question": f"opis {t}", "path": f"{t}.md", "start": 0, "end": 9} for t in TOPICS]
    qpath.write_text("".join(json.dumps(r) + "\n" for r in rows))
    stored = k.root / "tuning.json"
    stored.write_text('{"w_vec": 1.5, "w_fts": 1.0}')
    bad = {f"opis {t}" for t in TOPICS[:failing]}
    embed = k.embedder.embed_query

    def flaky(text: str) -> Any:
        if text not in bad:
            return embed(text)
        if how == "raises":
            raise TimeoutError("no embedding worker answered")
        return None

    monkeypatch.setattr(k.embedder, "embed_query", flaky)
    out = tune(k)
    assert out["questions"] == len(TOPICS) and out["without_vector"] == failing
    assert out["tuned"] is None and "grid" not in out
    assert f"skipped: {failing} of {len(TOPICS)}" in out["note"]
    assert stored.read_text() == '{"w_vec": 1.5, "w_fts": 1.0}'


@pytest.mark.parametrize(("out", "code"), [({"without_vector": 2}, 75), ({"questions": 3}, 0)])
def test_the_tune_command_says_not_now(
    monkeypatch: pytest.MonkeyPatch, out: dict[str, int], code: int
) -> None:
    from llm_gate.knowledge import cli

    monkeypatch.setattr(cli, "Knowledge", lambda: None)
    monkeypatch.setattr("llm_gate.knowledge.tuning.tune", lambda _k: out)
    assert cli.main(["tune"]) == code


def test_served_model_names_come_from_config() -> None:
    assert models_from_config(None) == MODELS
    site = models_from_config(
        {"assistant-command": "command", "assistant-chat": "open_qa", "ide-rag": "code"}
    )
    assert site["ide-rag"] is Task.CODE
    with pytest.raises(ValueError, match="unknown task"):
        models_from_config({"x": "nonsense"})
    with pytest.raises(ValueError):
        models_from_config(["not", "a", "mapping"])


class _Fake:
    available = True

    def __init__(self, answer: str) -> None:
        self.answer = answer

    def chat(self, user: str, **_kw: Any) -> str:
        return self.answer

    def chat_stream(self, user: str, **kw: Any) -> Any:
        yield self.chat(user, **kw)


def test_a_renamed_model_is_served_and_the_default_names_are_gone() -> None:
    router = ModelRouter(
        {"routing": {"tasks": {"command": ["local"], "open_qa": ["local"]}}},
        backends={"local": _Fake("ok")},
    )
    gw = Gateway(router, models={"assistant-command": Task.COMMAND, "assistant-chat": Task.OPEN_QA})
    assert [m["id"] for m in gw.models()["data"]] == ["assistant-command", "assistant-chat"]
    engine, _resp = gw.complete(
        {"model": "assistant-chat", "messages": [{"role": "user", "content": "hej"}]}
    )
    assert engine == "local"
    with pytest.raises(GatewayError):
        gw.complete({"model": "gate-chat", "messages": [{"role": "user", "content": "x"}]})
    # The Ollama door lists every served model but the command one.
    assert [m["name"] for m in ollama_tags(gw.served)["models"]] == ["assistant-chat:latest"]
    srv = ThreadingHTTPServer(("127.0.0.1", 0), make_ollama_handler(gw))
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        url = f"http://127.0.0.1:{srv.server_address[1]}/api/tags"
        with urllib.request.urlopen(url, timeout=5) as r:
            names = [m["name"] for m in json.loads(r.read())["models"]]
        assert names == ["assistant-chat:latest"]
    finally:
        srv.shutdown()

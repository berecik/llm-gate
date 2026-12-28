# SPDX-License-Identifier: AGPL-3.0-or-later
"""Unit tests for the brain's task-based :class:`ModelRouter`."""

from __future__ import annotations

from collections.abc import Iterator

import pytest

from llm_gate.config import PACKAGE_DEFAULTS
from llm_gate.mesh import Mesh
from llm_gate.routing.model_router import ModelRouter, Task

CONFIGS = PACKAGE_DEFAULTS


@pytest.fixture(autouse=True)
def _config_root(monkeypatch):
    # Load the repo's real llm.yaml so routing tasks AND backend model names
    # (asserted by the eviction test) resolve — hermetic, not the host's /etc/llm-gate.
    monkeypatch.setenv("LLM_GATE_CONFIG_ROOT", str(CONFIGS))


class _Fake:
    """A minimal ``Llm`` whose availability we control, tracking eviction."""

    def __init__(self, name: str, *, available: bool = True) -> None:
        self.name = name
        self._available = available
        self.closed = False

    @property
    def available(self) -> bool:
        return self._available

    def chat(self, user: str, *, system: str | None = None) -> str:
        return f"{self.name}:{user}"

    def chat_stream(self, user: str, *, system: str | None = None) -> Iterator[str]:
        yield self.chat(user, system=system)

    def close(self) -> None:
        self.closed = True


# A table of several backends for the tests of the mechanics (order, what is away, eviction,
# the cached probe). What the shipped llm.yaml says is tested by itself, below.
_QA = ["gpt-5.5", "ollama-11b", "bielik-4.5b"]
_MESH_CFG = {
    "routing": {
        "single_local_model": True,
        "ollama_probe_ttl_s": 30,
        "tasks": {
            "command": ["ollama-11b", "bielik-1.5b"],
            "recommend": ["ollama-11b", "bielik-4.5b"],
            "open_qa": _QA,
        },
        "backends": {
            "bielik-1.5b": {"model": "bielik-1.5b-v3-instruct-q4_k_m"},
            "bielik-4.5b": {"model": "bielik-4.5b-v3-instruct-q6_k"},
        },
    }
}


def _router(*, ollama_up: bool, key: bool):
    seen: dict[str, _Fake] = {}
    r = ModelRouter(
        cfg=_MESH_CFG,
        ollama=_Fake("ollama", available=ollama_up),
        openai=_Fake("gpt", available=key),
        local_factory=lambda model: seen.setdefault(model, _Fake(model)),
    )
    return r, seen


def test_default_config_never_routes_to_the_cloud():
    """With the shipped llm.yaml every task goes to Ollama, then the in-process
    model — never to a cloud backend, even with an OpenAI key present."""
    seen: dict[str, _Fake] = {}
    r = ModelRouter(  # no cfg override → loads the shipped llm.yaml
        ollama=_Fake("ollama", available=True),
        openai=_Fake("gpt", available=True),
        local_factory=lambda model: seen.setdefault(model, _Fake(model)),
    )
    for task in Task:
        assert r.first(task)[0] == "ollama-11b"
        assert not any(r.is_cloud(name) for name, _b in r.route(task))
    down = ModelRouter(
        ollama=_Fake("ollama", available=False),
        openai=_Fake("gpt", available=True),
        local_factory=lambda model: seen.setdefault(model, _Fake(model)),
    )
    assert down.first(Task.OPEN_QA)[0] == "bielik-1.5b"


@pytest.mark.parametrize(
    ("ollama_up", "key", "command", "recommend", "open_qa"),
    [
        (True, True, ["ollama-11b", "bielik-1.5b"], ["ollama-11b", "bielik-4.5b"], _QA),
        (True, False, ["ollama-11b", "bielik-1.5b"], ["ollama-11b", "bielik-4.5b"], _QA[1:]),
        (False, False, ["bielik-1.5b"], ["bielik-4.5b"], ["bielik-4.5b"]),
        (False, True, ["bielik-1.5b"], ["bielik-4.5b"], ["gpt-5.5", "bielik-4.5b"]),
    ],
    ids=["all-up", "no-key", "only-local", "ollama-down"],
)
def test_each_task_goes_down_its_list_past_what_is_away(
    ollama_up, key, command, recommend, open_qa
):
    r, _ = _router(ollama_up=ollama_up, key=key)
    for task, names in (
        (Task.COMMAND, command),
        (Task.RECOMMEND, recommend),
        (Task.OPEN_QA, open_qa),
    ):
        assert [n for n, _ in r.route(task)] == names
        assert r.first(task)[0] == names[0]


def test_single_local_eviction():
    r, seen = _router(ollama_up=False, key=False)
    _, cmd = r.first(Task.COMMAND)
    cmd.chat("hi")  # loads 1.5B
    _, rec = r.first(Task.RECOMMEND)
    rec.chat("polecaj")  # must evict 1.5B before 4.5B
    assert seen["bielik-1.5b-v3-instruct-q4_k_m"].closed
    assert not seen["bielik-4.5b-v3-instruct-q6_k"].closed


def test_probe_cache_avoids_repeat_network_calls():
    calls = {"n": 0}

    class Probe(_Fake):
        @property
        def available(self) -> bool:  # counts probes
            calls["n"] += 1
            return True

    ticks = iter([0.0, 1.0, 2.0])
    r = ModelRouter(
        cfg=_MESH_CFG,
        ollama=Probe("ollama"),
        openai=_Fake("gpt", available=False),
        local_factory=lambda m: _Fake(m),
        clock=lambda: next(ticks),
    )
    r.first(Task.COMMAND)
    r.first(Task.COMMAND)
    assert calls["n"] == 1  # second call within TTL used the cache


# -- the mesh supplies the endpoints (the "where") ----------


def test_the_mesh_says_where_a_backend_is(monkeypatch):
    llm = {
        "ollama-11b": {"kind": "openai", "url": "http://192.0.2.10:11434"},
        "big-peer": {"kind": "openai", "url": "http://192.0.2.20:11436", "model": "Big"},
    }
    r = ModelRouter(mesh=Mesh({"nodes": {"gpu-box": {"resources": {"llm": llm}}}}))
    assert r._build("ollama-11b").url == "http://192.0.2.10:11434"
    peer = r._build("big-peer")  # no adapter of its own: any OpenAI-compatible server
    assert (peer.url, peer.model) == ("http://192.0.2.20:11436", "Big")
    assert r._build("some-typo-backend") is None  # skipped, never a crash
    # Ollama that the mesh does not name: the environment says where.
    monkeypatch.setenv("LLM_GATE_OLLAMA_URL", "http://192.0.2.9:11434")
    r = ModelRouter(mesh=Mesh({"nodes": {"gpu-box": {"resources": {}}}}))
    assert r._build("ollama-11b").url == "http://192.0.2.9:11434"

# SPDX-License-Identifier: AGPL-3.0-or-later
"""The mesh registry: nodes, resources, lookups."""

import textwrap

from llm_gate.mesh import Mesh

_YAML = textwrap.dedent("""
    version: 1
    self: gateway
    nodes:
      gpu-box:
        role: gpu
        host: 192.0.2.10
        resources:
          llm:
            ollama-11b: { kind: openai, url: "http://192.0.2.10:11434", model: bielik-11b }
          embed:
            box-bge-m3: { kind: ollama, url: "http://192.0.2.10:11434", model: bge-m3, when: idle }
      laptop:
        role: desktop
        host: 192.0.2.20
        resources:
          llm:
            laptop-local: { kind: apple, local: true, voice: "n/a" }
""")


def _mesh(tmp_path):
    p = tmp_path / "mesh.yaml"
    p.write_text(_YAML)
    return Mesh.load(str(p))


def test_lists_nodes_and_host(tmp_path):
    m = _mesh(tmp_path)
    assert set(m.nodes) == {"gpu-box", "laptop"}
    assert m.host("gpu-box") == "192.0.2.10"
    assert m.host("nope") is None


def test_resolves_a_resource(tmp_path):
    m = _mesh(tmp_path)
    r = m.resource("embed", "box-bge-m3")
    assert r is not None and r.node == "gpu-box"
    assert r.url == "http://192.0.2.10:11434"
    assert r.kind == "ollama"
    assert r.attrs["when"] == "idle"
    assert not r.local


def test_local_resource_has_no_url(tmp_path):
    m = _mesh(tmp_path)
    r = m.resource("llm", "laptop-local")
    assert r is not None and r.local and r.url is None


def test_resources_across_nodes_and_self(tmp_path, monkeypatch):
    m = _mesh(tmp_path)
    assert {r.name for r in m.resources("llm")} == {"ollama-11b", "laptop-local"}
    assert m.self_node == "gateway"
    assert m.resource("llm", "nope") is None
    monkeypatch.setenv("LLM_GATE_NODE", "other")
    assert _mesh(tmp_path).self_node == "other"


def test_missing_file_is_empty(tmp_path):
    m = Mesh.load(str(tmp_path / "nope.yaml"))
    assert m.nodes == []

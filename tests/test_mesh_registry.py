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


def test_nodes_and_their_resources_are_found_by_name(tmp_path, monkeypatch):
    p = tmp_path / "mesh.yaml"
    p.write_text(_YAML)
    m = Mesh.load(str(p))
    assert set(m.nodes) == {"gpu-box", "laptop"} and m.self_node == "gateway"
    assert m.host("gpu-box") == "192.0.2.10" and m.host("nope") is None
    r = m.resource("embed", "box-bge-m3")
    assert r is not None and (r.node, r.kind) == ("gpu-box", "ollama")
    assert r.url == "http://192.0.2.10:11434" and r.attrs["when"] == "idle" and not r.local
    here = m.resource("llm", "laptop-local")
    assert here is not None and here.local and here.url is None
    assert {r.name for r in m.resources("llm")} == {"ollama-11b", "laptop-local"}
    assert m.resource("llm", "nope") is None
    monkeypatch.setenv("LLM_GATE_NODE", "other")
    assert Mesh.load(str(p)).self_node == "other"
    assert Mesh.load(str(tmp_path / "nope.yaml")).nodes == []

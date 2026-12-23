# SPDX-License-Identifier: AGPL-3.0-or-later
"""Layered configuration, environment names old and new, file locations."""

from __future__ import annotations

import os

from llm_gate import env
from llm_gate.config import PACKAGE_DEFAULTS, ConfigLoader, default_roots, load
from llm_gate.mesh import Mesh, deployed_path
from llm_gate.paths import runtime_dir, state_root


def test_config_root_accepts_pathsep_list(tmp_path, monkeypatch):
    defaults, site = tmp_path / "defaults", tmp_path / "site"
    defaults.mkdir()
    site.mkdir()
    (defaults / "llm.yaml").write_text("version: 1\ngateway:\n  port: 1\n  listen: [a]\n")
    (site / "llm.yaml").write_text("version: 1\ngateway:\n  port: 2\n")
    monkeypatch.setenv("LLM_GATE_CONFIG_ROOT", f"{defaults}{os.pathsep}{site}")
    cfg = ConfigLoader().load("llm")
    assert cfg.get("gateway.port") == 2  # site wins
    assert cfg.get("gateway.listen") == ["a"]  # defaults survive
    assert cfg.sources == [defaults / "llm.yaml", site / "llm.yaml"]


def test_legacy_config_root_is_honoured_and_the_new_name_wins(tmp_path, monkeypatch):
    old, new = tmp_path / "old", tmp_path / "new"
    for d, port in ((old, 1), (new, 2)):
        d.mkdir()
        (d / "llm.yaml").write_text(f"gateway:\n  port: {port}\n")
    monkeypatch.delenv("LLM_GATE_CONFIG_ROOT")
    monkeypatch.setenv("BLAZEN_CONFIG_ROOT", str(old))
    assert load("llm").get("gateway.port") == 1
    monkeypatch.setenv("LLM_GATE_CONFIG_ROOT", str(new))
    assert load("llm").get("gateway.port") == 2


def test_default_roots_are_package_then_system_then_user(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    roots = default_roots()
    assert roots[0] == PACKAGE_DEFAULTS
    assert str(roots[1]) == "/etc/llm-gate"
    assert roots[2] == tmp_path / "llm-gate"


def test_shipped_defaults_load_and_serve_neutral_model_names():
    cfg = ConfigLoader(roots=[PACKAGE_DEFAULTS]).load("llm")
    assert set(cfg.get("gateway.models")) == {"gate-command", "gate-chat", "gate-rag"}
    assert cfg.get("budget") is None  # no metering unless a site asks
    assert ConfigLoader(roots=[PACKAGE_DEFAULTS]).load("rag").get("enabled") is False
    assert ConfigLoader(roots=[PACKAGE_DEFAULTS]).load("notify").get("enabled") is False


def test_env_prefers_the_new_name(monkeypatch):
    monkeypatch.setenv("BLAZEN_GATEWAY_TOKEN", "old")
    assert env.get("TOKEN", legacy="BLAZEN_GATEWAY_TOKEN") == "old"
    monkeypatch.setenv("LLM_GATE_TOKEN", "new")
    assert env.get("TOKEN", legacy="BLAZEN_GATEWAY_TOKEN") == "new"
    assert env.get_str("NOT_SET_ANYWHERE") == ""


def test_state_root_new_name_then_legacy_data_dir_then_xdg(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_GATE_STATE_DIR", str(tmp_path / "s"))
    assert state_root() == tmp_path / "s"
    monkeypatch.delenv("LLM_GATE_STATE_DIR")
    monkeypatch.setenv("BLAZEN_DATA_DIR", str(tmp_path / "old" / "data"))
    assert state_root() == tmp_path / "old"  # the legacy layout's parent
    monkeypatch.delenv("BLAZEN_DATA_DIR")
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "xdg"))
    assert state_root() == tmp_path / "xdg" / "llm-gate"


def test_runtime_dir(monkeypatch, tmp_path):
    monkeypatch.delenv("LLM_GATE_RUNTIME_DIR")
    monkeypatch.setenv("BLAZEN_RUNTIME_DIR", str(tmp_path / "old"))
    assert runtime_dir() == tmp_path / "old"
    monkeypatch.delenv("BLAZEN_RUNTIME_DIR")
    monkeypatch.setenv("XDG_RUNTIME_DIR", str(tmp_path))
    assert runtime_dir() == tmp_path / "llm-gate"


def test_mesh_location(monkeypatch, tmp_path):
    assert deployed_path() is None  # nothing deployed in the tests
    assert Mesh.load().nodes == []
    p = tmp_path / "mesh.yaml"
    p.write_text(
        "nodes:\n  box:\n    host: 192.0.2.1\n    resources:\n      llm:\n"
        "        m: {kind: openai, url: 'http://192.0.2.1:1'}\n"
    )
    monkeypatch.setenv("BLAZEN_MESH", str(p))  # the legacy name still works
    assert deployed_path() == p
    assert Mesh.load().resource("llm", "m") is not None
    user = tmp_path / "xdg"
    (user / "llm-gate").mkdir(parents=True)
    (user / "llm-gate" / "mesh.yaml").write_text("nodes: {}\n")
    monkeypatch.delenv("BLAZEN_MESH")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(user))
    assert deployed_path() == user / "llm-gate" / "mesh.yaml"

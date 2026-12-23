# SPDX-License-Identifier: AGPL-3.0-or-later
"""A program that embeds llm-gate: its own config loader, its own directories,
its own site files over (or instead of) the package defaults, and the site
values a voice assistant typically sets (report folders, private folders,
phrases)."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from llm_gate import config, i18n, paths
from llm_gate.config import PACKAGE_DEFAULTS, ConfigLoader, load
from llm_gate.knowledge import system_state
from llm_gate.mesh import deployed_path
from llm_gate.owner import notify as n
from llm_gate.paths import models_dir, runtime_dir, set_host_dirs, state_root


@pytest.fixture(autouse=True)
def _no_host() -> Iterator[None]:
    yield
    config.set_loader(None)
    set_host_dirs()


# -- configuration ------------------------------------------------------------------


class _HostConfig:
    def __init__(self, name: str, data: dict[str, Any], sources: list[Path]) -> None:
        self.name, self.data, self.sources = name, data, sources


def test_a_host_loader_resolves_every_config(tmp_path: Path) -> None:
    asked: list[str] = []

    def host(name: str) -> _HostConfig:
        asked.append(name)
        data: dict[str, Any] = {
            "notify": {"enabled": True, "questions": {"wake_words": ["helper"]}},
            "phrases": {"messages": {"proxy.option": {"pl": "Wariant {n}: {text}.", "en": "x"}}},
        }.get(name, {})
        return _HostConfig(name, data, [tmp_path / f"{name}.yaml"])

    config.set_loader(host)
    cfg = load("notify")
    assert cfg.name == "notify" and cfg.get("questions.wake_words") == ["helper"]
    assert cfg.sources == [tmp_path / "notify.yaml"]
    # Modules that load their own config go through it too.
    assert n.config()["enabled"] is True
    pattern = n.wake_pattern()
    assert pattern is not None and pattern.search("helper")
    assert i18n.msg("proxy.option", "pl", n=2, text="b") == "Wariant 2: b."
    assert "phrases" in asked and "notify" in asked
    config.set_loader(None)
    assert load("notify").get("enabled") is False  # back to the package defaults


def test_config_root_replaces_the_package_defaults(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site = tmp_path / "site"
    site.mkdir()
    (site / "llm.yaml").write_text("gateway:\n  port: 9\n")
    monkeypatch.setenv("LLM_GATE_CONFIG_ROOT", str(site))
    cfg = load("llm")
    assert cfg.get("gateway.port") == 9
    assert cfg.get("gateway.models") is None  # not merged over the package defaults
    assert cfg.sources == [site / "llm.yaml"]


def test_merge_order_package_then_host_defaults_then_site(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    host_defaults, site = tmp_path / "host-defaults", tmp_path / "site"
    host_defaults.mkdir()
    site.mkdir()
    (host_defaults / "llm.yaml").write_text(
        "gateway:\n  models: {assistant-chat: open_qa}\n  port: 1\n"
    )
    (site / "llm.yaml").write_text("gateway:\n  port: 2\n")
    roots = os.pathsep.join(map(str, (PACKAGE_DEFAULTS, host_defaults, site)))
    monkeypatch.setenv("LLM_GATE_CONFIG_ROOT", roots)
    cfg = ConfigLoader().load("llm")
    assert cfg.sources == [
        PACKAGE_DEFAULTS / "llm.yaml",
        host_defaults / "llm.yaml",
        site / "llm.yaml",
    ]
    assert cfg.get("gateway.port") == 2  # the site wins
    # Mappings merge key by key: the host's name joins the package's.
    assert cfg.get("gateway.models.assistant-chat") == "open_qa"
    assert cfg.get("gateway.models.gate-chat") == "open_qa"
    assert cfg.get("gateway.passthrough.connect_timeout_s") == 3  # package default kept


def test_a_site_phrase_overrides_one_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site = tmp_path / "site"
    site.mkdir()
    (site / "phrases.yaml").write_text(
        "messages:\n  proxy.how_yes_no:\n    pl: 'Powiedz: Asystencie, tak.'\n"
        "    en: 'Say: Assistant, yes.'\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("LLM_GATE_CONFIG_ROOT", f"{PACKAGE_DEFAULTS}{os.pathsep}{site}")
    assert i18n.msg("proxy.how_yes_no", "pl") == "Powiedz: Asystencie, tak."
    assert i18n.msg("proxy.how_yes_no", "en") == "Say: Assistant, yes."
    assert i18n.msg("proxy.answer_yes", "pl") == "tak"  # the rest stays


# -- directories -------------------------------------------------------------------


def test_host_dirs_come_after_the_own_variables_and_before_the_legacy_ones(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for k in ("LLM_GATE_STATE_DIR", "LLM_GATE_RUNTIME_DIR"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("BLAZEN_DATA_DIR", str(tmp_path / "legacy" / "data"))
    monkeypatch.setenv("BLAZEN_RUNTIME_DIR", str(tmp_path / "legacy-run"))
    monkeypatch.setenv("BLAZEN_MODELS_DIR", str(tmp_path / "legacy-models"))
    mesh = tmp_path / "host-mesh.yaml"
    mesh.write_text("nodes: {}\n")
    monkeypatch.setenv("BLAZEN_MESH", str(tmp_path / "legacy-mesh.yaml"))
    set_host_dirs(
        state=lambda: tmp_path / "host-state",
        runtime=lambda: tmp_path / "host-run",
        models=lambda: tmp_path / "host-models",
        mesh=lambda: mesh,
    )
    assert state_root() == tmp_path / "host-state"
    assert runtime_dir() == tmp_path / "host-run"
    assert models_dir() == tmp_path / "host-models"
    assert deployed_path() == mesh
    # The own names still win.
    monkeypatch.setenv("LLM_GATE_STATE_DIR", str(tmp_path / "own"))
    monkeypatch.setenv("LLM_GATE_RUNTIME_DIR", str(tmp_path / "own-run"))
    monkeypatch.setenv("LLM_GATE_MODELS_DIR", str(tmp_path / "own-models"))
    monkeypatch.setenv("LLM_GATE_MESH", str(tmp_path / "own-mesh.yaml"))
    assert state_root() == tmp_path / "own"
    assert runtime_dir() == tmp_path / "own-run"
    assert models_dir() == tmp_path / "own-models"
    assert deployed_path() == tmp_path / "own-mesh.yaml"


def test_a_host_without_an_opinion_falls_through(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("LLM_GATE_STATE_DIR", raising=False)
    monkeypatch.setenv("BLAZEN_DATA_DIR", str(tmp_path / "legacy" / "data"))
    set_host_dirs(state=lambda: None, mesh=lambda: None)
    assert state_root() == tmp_path / "legacy"
    assert deployed_path() is None
    assert models_dir() == tmp_path / "legacy" / "models"
    set_host_dirs()
    assert paths.host_path("state") is None


# -- system snapshot ----------------------------------------------------------------


def test_a_report_entry_may_span_folders_and_name_its_section(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(system_state, "_run", lambda *a, **k: "")
    log, lib = tmp_path / "log" / "watcher", tmp_path / "lib" / "watcher"
    log.mkdir(parents=True)
    lib.mkdir(parents=True)
    (log / "old-report.txt").write_text("stary raport\n")
    os.utime(log / "old-report.txt", (1, 1))
    (lib / "new-report.txt").write_text("nowy raport\n")
    (lib / "notes.txt").write_text("nie raport\n")
    out = tmp_path / "system"
    system_state.collect(
        out,
        report_dirs=[{"path": [str(log), str(lib)], "pattern": "*report*", "title": "Watcher"}],
    )
    text = (out / "reports.md").read_text(encoding="utf-8")
    assert "## Watcher" in text and "nowy raport" in text
    assert "stary raport" not in text and "nie raport" not in text
    specs = system_state.report_specs([str(log), {"path": []}, {"path": str(lib)}])
    assert [s.heading for s in specs] == ["Ostatni raport: watcher"] * 2


def test_private_dirs_may_be_patterns(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(system_state, "_run", lambda *a, **k: "")
    deep = tmp_path / "assistant" / "state" / "learning" / "reports"
    flat = tmp_path / "assistant" / "learning"
    public = tmp_path / "assistant" / "backups"
    for d, text in ((deep, "tajne 1"), (flat, "tajne 2"), (public, "kopia OK")):
        d.mkdir(parents=True)
        (d / "r.md").write_text(text + "\n")
    out = tmp_path / "system"
    system_state.collect(
        out,
        report_dirs=[deep, flat, public],
        private_dirs=["*/assistant/learning", "*/assistant/*/learning"],
    )
    text = (out / "reports.md").read_text(encoding="utf-8")
    assert "kopia OK" in text and "tajne" not in text

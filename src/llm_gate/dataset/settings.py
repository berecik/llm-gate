# SPDX-License-Identifier: AGPL-3.0-or-later
"""Where datasets live and what goes into them (``agent.yaml dataset``).

* **Datasets**: ``LLM_GATE_DATASET_DIR``, else ``<state>/corpus/datasets``.
* **Cache** (mined projects, local-model answers): ``dataset.cache``, else
  ``<datasets>/../dataset-cache``.
* **Manifest, held-out lock, gate and token**: as for ``llm-gate-eval``.
* ``--config FILE`` (YAML, the content of the ``dataset`` section) is laid over
  ``agent.yaml``: the place for site values such as path maps and deny terms.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

from llm_gate import env
from llm_gate.dataset import clean
from llm_gate.eval import settings as eval_settings
from llm_gate.paths import state_root


class UsageError(ValueError):
    """The configuration must be completed before anything can be built."""


def _merge(dst: dict[str, Any], src: Mapping[str, Any]) -> dict[str, Any]:
    for k, v in src.items():
        if isinstance(v, Mapping) and isinstance(dst.get(k), dict):
            _merge(dst[k], v)
        else:
            dst[k] = v
    return dst


def datasets_dir() -> Path:
    if d := env.get("DATASET_DIR"):
        return Path(d).expanduser()
    return state_root() / "corpus" / "datasets"


@dataclass(frozen=True)
class Limits:
    """Sizes that decide what one example may be."""

    max_example_chars: int = 48_000
    max_changed_lines: int = 600
    max_files: int = 12
    max_file_chars: int = 400_000
    min_message_chars: int = 20
    completion_context_chars: int = 14_000
    completion_min_lines: int = 4
    completion_max_lines: int = 60
    completions_per_file: int = 6
    completions_per_project: int = 400
    completion_test_share: float = 0.2
    conventions_chars: int = 3_000
    conventions_share: float = 0.33
    near_duplicate: float = 0.8
    chars_per_token: float = 3.5
    val_repo_share: float = 0.06
    val_time_share: float = 0.1
    val_time_min_commits: int = 20


@dataclass(frozen=True)
class QaSettings:
    model: str = ""  # a served local model; '' = no question/answer examples
    max_examples: int = 300
    per_project: int = 40
    second_language_share: float = 0.0
    language: str = ""  # the second language questions may be asked in
    max_tokens: int = 900
    timeout_s: float = 300.0


@dataclass(frozen=True)
class DatasetConfig:
    manifest: Path
    lock: Path
    datasets: Path
    cache: Path
    host_roots: dict[str, list[dict[str, str]]] = field(default_factory=dict)
    heldout_sources: dict[str, str] = field(default_factory=dict)
    owner_emails: tuple[str, ...] = ()
    owner_names: tuple[str, ...] = ()  # as in copyright notices; any case, parts of names do
    sessions: tuple[Path, ...] = ()
    session_judge: str = ""  # local model that says whether a request led to a commit
    deny_terms: tuple[str, ...] = ()
    include_classes: tuple[str, ...] = ()  # taken although not marked `train: yes`
    deny_classes: tuple[str, ...] = ("client", "unknown")
    generic_names: tuple[str, ...] = ()
    skip_projects: tuple[str, ...] = ()
    secret_scanner: tuple[str, ...] = ()
    ai_trailers: tuple[str, ...] = ("claude", "copilot", "gpt", "codex", "gemini", "junie")
    ai_coauthored: str = "tag"  # tag | exclude
    limits: Limits = field(default_factory=Limits)
    qa: QaSettings = field(default_factory=QaSettings)
    pause_on_gamemode: tuple[str, ...] = ()


def _dataclass_from(cls: Any, raw: Any) -> Any:
    if not isinstance(raw, Mapping):
        return cls()
    known = cls.__dataclass_fields__
    unknown = sorted(set(raw) - set(known))
    if unknown:
        raise ValueError(f"unknown dataset setting(s): {', '.join(unknown)}")
    return cls(**{k: type(known[k].default)(v) for k, v in raw.items()})


def _strings(raw: Any) -> tuple[str, ...]:
    if isinstance(raw, str):
        raw = [raw]
    return tuple(str(x) for x in raw or () if str(x).strip())


def config_from(raw: Mapping[str, Any]) -> DatasetConfig:
    data = datasets_dir()
    deny = list(_strings(raw.get("deny_terms")))
    if f := str(raw.get("deny_terms_file") or ""):
        text = Path(f).expanduser().read_text(encoding="utf-8")
        deny += [ln.strip() for ln in text.splitlines() if ln.strip() and ln[0] != "#"]
    for term in deny:
        try:
            clean.split_term(term)
        except ValueError as e:
            raise UsageError(f"dataset.deny_terms: {e}") from e
    both = set(_strings(raw.get("include_classes"))) & set(
        _strings(raw.get("deny_classes", ("client", "unknown")))
    )
    if both:
        raise ValueError(f"dataset: class both included and denied: {', '.join(sorted(both))}")
    policy = str(raw.get("ai_coauthored") or "tag")
    if policy not in ("tag", "exclude"):
        raise ValueError("dataset.ai_coauthored must be 'tag' or 'exclude'")
    scanner = raw.get("secret_scanner")
    return DatasetConfig(
        manifest=Path(str(raw.get("manifest") or eval_settings.default_manifest())).expanduser(),
        lock=Path(
            str(raw.get("lock") or eval_settings.eval_dir() / "heldout.lock.json")
        ).expanduser(),
        datasets=data,
        cache=Path(str(raw.get("cache") or data.parent / "dataset-cache")).expanduser(),
        host_roots={str(k): list(v) for k, v in dict(raw.get("host_roots") or {}).items()},
        heldout_sources={str(k): str(v) for k, v in dict(raw.get("heldout_sources") or {}).items()},
        owner_emails=tuple(e.lower() for e in _strings(raw.get("owner_emails"))),
        owner_names=_strings(raw.get("owner_names")),
        sessions=tuple(Path(p).expanduser() for p in _strings(raw.get("sessions"))),
        session_judge=str(raw.get("session_judge") or ""),
        deny_terms=tuple(deny),
        include_classes=_strings(raw.get("include_classes")),
        deny_classes=_strings(raw.get("deny_classes", ("client", "unknown"))),
        generic_names=_strings(raw.get("generic_names")),
        skip_projects=_strings(raw.get("skip_projects")),
        secret_scanner=_strings(scanner),
        ai_trailers=_strings(raw.get("ai_trailers") or DatasetConfig.ai_trailers),
        ai_coauthored=policy,
        limits=_dataclass_from(Limits, raw.get("limits")),
        qa=_dataclass_from(QaSettings, raw.get("qa")),
        pause_on_gamemode=eval_settings.pause_on_gamemode(),
    )


def load_config(extra: Path | None = None) -> DatasetConfig:
    from llm_gate.agent.settings import agent_config

    section = agent_config().get("dataset")
    raw: dict[str, Any] = dict(section) if isinstance(section, Mapping) else {}
    if extra is not None:
        more = yaml.safe_load(extra.read_text(encoding="utf-8")) or {}
        if not isinstance(more, Mapping):
            raise ValueError(f"{extra}: expected a mapping")
        raw = _merge(raw, more)
    return config_from(raw)


__all__ = [
    "DatasetConfig",
    "Limits",
    "QaSettings",
    "UsageError",
    "config_from",
    "datasets_dir",
    "load_config",
]

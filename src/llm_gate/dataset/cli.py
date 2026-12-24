# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate-dataset`` — build and check training datasets from your projects.

    llm-gate-dataset plan   [--config FILE]                 which projects would be read
    llm-gate-dataset build  --name v1 [--since v0] [--no-model] [--config FILE]
    llm-gate-dataset verify --name v1 [--config FILE]       both gates again
    llm-gate-dataset diff   v1 v2                           what changed
    llm-gate-dataset sample --name v1 --per-kind 30 --out FILE   examples to read yourself

See ``docs/DATASET.md``.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import sys
from pathlib import Path

from llm_gate.dataset import build as builder
from llm_gate.dataset import private
from llm_gate.dataset.example import KINDS, Example
from llm_gate.dataset.localmodel import LocalGateway, LocalModel, NotNow
from llm_gate.dataset.settings import DatasetConfig, UsageError, load_config
from llm_gate.dataset.sources import load_rows, select
from llm_gate.eval import settings as eval_settings
from llm_gate.eval.lock import load_lock


def _say(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


def _config(a: argparse.Namespace) -> DatasetConfig:
    return load_config(Path(a.config) if a.config else None)


def cmd_plan(a: argparse.Namespace) -> int:
    cfg = _config(a)
    rows = load_rows(cfg)
    sel = select(rows, load_lock(cfg.lock), cfg)
    for p in sel.projects:
        how = "git" if p.is_git else "files"
        side = " validation" if builder.is_validation_project(p.id, cfg) else ""
        print(f"{p.id}\t{how}\t{p.root}{side}")
    for why, n in sel.skipped.most_common():
        _say(f"skipped {n}: {why}")
    builder.deny_terms(rows, cfg)  # what a build would refuse
    return 0


def cmd_build(a: argparse.Namespace) -> int:
    from llm_gate.eval.cli import gamemode_active

    cfg = _config(a)
    gateway = None
    if not a.no_model and (cfg.qa.model or cfg.session_judge):
        from llm_gate.agent.settings import GateConfigError

        try:
            url, token = eval_settings.gate_url(a.gateway), eval_settings.gate_token()
            gate_wait_s = eval_settings.gate_wait_s()
        except GateConfigError as e:
            _say(str(e))
            return 2
        gateway = LocalGateway(url, token=token, timeout_s=cfg.qa.timeout_s)
        gateway.gate_wait_s = gate_wait_s

    def ask(model: str) -> LocalModel | None:
        def busy() -> str:
            shared = any(model.startswith(p) for p in cfg.pause_on_gamemode)
            return gamemode_active() if shared else ""

        return LocalModel(
            gateway,
            model,
            cfg.cache / "answers",
            allowed=eval_settings.allowed_models(),
            max_tokens=cfg.qa.max_tokens,
            busy=busy,
        )

    try:
        path = builder.build(cfg, a.name, ask=ask, since=a.since, say=_say)
    except NotNow as e:
        _say(f"stopped: {e}; what was done is cached, run the same command again later")
        return 3
    except UsageError:
        raise
    except (
        builder.GateError,
        FileExistsError,
        FileNotFoundError,
        PermissionError,
        ValueError,
    ) as e:
        _say(str(e))
        return 1
    print(path)
    return 0


def cmd_verify(a: argparse.Namespace) -> int:
    cfg = _config(a)
    result = builder.verify(cfg.datasets / a.name, builder.checks_for(cfg), cfg.secret_scanner)
    print(json.dumps(result, indent=1))
    return 0 if result["passed"] else 1


def cmd_diff(a: argparse.Namespace) -> int:
    cfg = _config(a)
    print(json.dumps(builder.changes(cfg.datasets / a.old, cfg.datasets / a.new), indent=1))
    return 0


def show(ex: Example) -> str:
    """An example as text to read."""
    out = [f"## {ex.kind} {ex.id} — {ex.project} ({ex.language})", ""]
    for m in ex.messages:
        out.append(f"### {m['role']}" + (" (target)" if m.get("weight") == 1 else ""))
        if m.get("content"):
            out.append(str(m["content"]))
        for c in m.get("tool_calls") or ():
            out.append(f"-> {c['function']['name']}")
            out += [f"   [{k}]\n{v}" for k, v in c["function"]["arguments"].items()]
    return "\n".join(out) + "\n"


def cmd_sample(a: argparse.Namespace) -> int:
    cfg = _config(a)
    examples = builder.read_split(cfg.datasets / a.name / f"{a.split}.jsonl")
    rng = random.Random(a.seed)
    text = []
    for kind in KINDS:
        items = [e for e in examples if e.kind == kind]
        text += [show(e) for e in rng.sample(items, min(a.per_kind, len(items)))]
    private.write_text(Path(a.out), "\n".join(text))
    _say(f"{len(text)} examples → {a.out}")
    return 0


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(
        prog="llm-gate-dataset",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = p.add_subparsers(dest="cmd", required=True)

    def command(name: str, fn: object, text: str) -> argparse.ArgumentParser:
        s = sub.add_parser(name, help=text)
        s.add_argument("--config", default="", help="YAML laid over agent.yaml's dataset section")
        s.set_defaults(fn=fn)
        return s

    command("plan", cmd_plan, "list the projects a build would read")
    s = command("build", cmd_build, "build a version")
    s.add_argument("--name", required=True)
    s.add_argument("--since", default="", help="an older version to compare with")
    s.add_argument("--gateway", default="", help="the gate's URL")
    s.add_argument(
        "--no-model", action="store_true", help="ask no model; use its cached answers only"
    )
    s = command("verify", cmd_verify, "run the held-out and secret checks on a version")
    s.add_argument("--name", required=True)
    s = command("diff", cmd_diff, "what changed between two versions")
    s.add_argument("old")
    s.add_argument("new")
    s = command("sample", cmd_sample, "random examples to read")
    s.add_argument("--name", required=True)
    s.add_argument("--split", default="train", choices=list(builder.SPLITS))
    s.add_argument("--per-kind", type=int, default=30)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--out", required=True)
    a = p.parse_args(argv)
    try:
        return int(a.fn(a))
    except UsageError as e:
        _say(str(e))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

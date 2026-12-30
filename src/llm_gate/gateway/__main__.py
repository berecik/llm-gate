# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run the gateway: ``llm-gate`` (or ``python -m llm_gate.gateway``).

Listens on every address in llm.yaml ``gateway.listen`` at ``gateway.port``
(an address that can't be bound — a direct link with the cable out — is
skipped with a warning). ``gateway.allow_from`` (addresses/networks) says who may
connect at all; unset = anyone who reaches a listen address. Refuses to start
without ``LLM_GATE_TOKEN`` (legacy ``BLAZEN_GATEWAY_TOKEN``) — it spends the
owner's API money.

With ``gateway.ollama.enabled`` it also speaks the Ollama protocol on
``gateway.ollama.port`` (IDE clients that send no key); private sources are
served there only to ``gateway.ollama.private_from`` (addresses/networks,
loopback by default).

``gateway.models`` names the served conversation models (name → task chain);
``gateway.code_models`` serves coding models that are forwarded
untouched (tools, streaming) to mesh upstreams — see ``passthrough.py``.
``gateway.anthropic`` maps Claude model names onto them for Anthropic-protocol
clients (``POST /v1/messages``) — see ``anthropic.py``.

``llm-gate code …`` is the coding agent (:mod:`llm_gate.agent.cli`),
``llm-gate do …`` does a small job in the current folder (:mod:`llm_gate.agent.do_cli`),
``llm-gate fix "…"`` mends what a person says is wrong here (:mod:`llm_gate.agent.fix_cli`),
``llm-gate job …`` works in the background (:mod:`llm_gate.agent.job_cli`),
``llm-gate memory …`` shows and changes the agent's notes (:mod:`llm_gate.agent.memory_cli`),
``llm-gate new …`` makes a new project (:mod:`llm_gate.agent.new_cli`),
``llm-gate add …`` adds a module to an existing one (:mod:`llm_gate.agent.add_cli`),
``llm-gate clients …`` gives other machines tokens of their own (:mod:`llm_gate.gateway.clients_cli`),
``llm-gate recipes …`` shows what both know about stacks (:mod:`llm_gate.agent.recipes`),
``llm-gate generators …`` keeps your word on the generators of a project (:mod:`llm_gate.agent.laddergen`) and
``llm-gate health`` (or ``doctor``) is the health check (:mod:`llm_gate.health`), not the gateway;
``llm-gate --help`` shows this text, and
every other invocation starts the gateway as before.
"""

from __future__ import annotations

import logging
import sys
import threading
from http.server import BaseHTTPRequestHandler
from typing import Any

from llm_gate import env
from llm_gate.agent.childenv import shield_process
from llm_gate.config import load
from llm_gate.gateway import anthropic, batches, usage_log
from llm_gate.gateway.clients import Clients, load_clients, token_digest
from llm_gate.gateway.cloud_code import PURPOSE_CODE, CloudCoder, CloudRoute
from llm_gate.gateway.passthrough import (
    Passthrough,
    Timeouts,
    cloud_models_from_config,
    code_models_from_config,
    knowledge_context,
)
from llm_gate.gateway.peers import LOCAL_NODE, PeerSearch
from llm_gate.gateway.server import (
    CODE_HEADER,
    CODE_MAX_CHARS,
    CODE_TOP_K,
    Gateway,
    GatewayServer,
    make_handler,
    make_ollama_handler,
    models_from_config,
)
from llm_gate.i18n import msg
from llm_gate.routing.cloud_budget import CloudBudget
from llm_gate.routing.model_router import ModelRouter

log = logging.getLogger("llm_gate.gateway")


def main(argv: list[str] | None = None) -> int:
    if argv is None:  # a process of its own, which may hold the gateway's token
        shield_process()
    args = sys.argv[1:] if argv is None else argv
    if args[:1] in (["-h"], ["--help"]):  # not a gateway that nobody asked for
        print(__doc__)
        return 0
    if args[:1] == ["code"]:  # `llm-gate code …` — the coding agent, not the gateway
        from llm_gate.agent.cli import main as code_main

        return code_main(list(args[1:]))
    if args[:1] == ["do"]:  # `llm-gate do WORDS…` — a small job in the current folder
        from llm_gate.agent.do_cli import main as do_main

        return do_main(list(args[1:]))
    if args[:1] == ["fix"]:  # `llm-gate fix "…"` — mend what a person says is wrong here
        from llm_gate.agent.fix_cli import main as fix_main

        return fix_main(list(args[1:]))
    if args[:1] == ["job"]:  # `llm-gate job start …` — work in the background
        from llm_gate.agent.job_cli import main as job_main

        return job_main(list(args[1:]))
    if args[:1] == ["memory"]:  # `llm-gate memory` — what the agent keeps between runs
        from llm_gate.agent.memory_cli import main as memory_main

        return memory_main(list(args[1:]))
    if args[:1] == ["new"]:  # `llm-gate new DIR` — a new project after a conversation
        from llm_gate.agent.new_cli import main as new_main

        return new_main(list(args[1:]))
    if args[:1] == ["add"]:  # `llm-gate add [DIR]` — a module for an existing project
        from llm_gate.agent.add_cli import main as add_main

        return add_main(list(args[1:]))
    if args[:1] == ["clients"]:  # `llm-gate clients …` — named clients and their limits
        from llm_gate.gateway.clients_cli import main as clients_main

        return clients_main(list(args[1:]))
    if args[:1] == ["recipes"]:  # `llm-gate recipes …` — advice about stacks, as data
        from llm_gate.agent.recipes import main as recipes_main

        return recipes_main(list(args[1:]))
    if args[:1] == ["generators"]:  # `llm-gate generators …` — the person's word on each
        from llm_gate.agent.laddergen import main as generators_main

        return generators_main(list(args[1:]))
    if args[:1] in (["health"], ["doctor"]):  # one command: look at the running stack
        from llm_gate.health import main as health_main

        return health_main(list(args[1:]))
    if args[:1] == ["slot"]:  # `llm-gate slot …` — one big job at a time on a GPU
        from llm_gate.slots import main as slot_main

        return slot_main(list(args[1:]))
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    token = env.get_str("TOKEN", legacy="BLAZEN_GATEWAY_TOKEN").strip()
    if not token:
        log.error("LLM_GATE_TOKEN is not set — refusing to start (fail closed)")
        return 2
    cfg = load("llm").get("gateway", {}) or {}
    try:
        served = models_from_config(cfg.get("models"))
        # A cap that is no number would be no cap: say so now, not at the first call.
        llm = load("llm")
        budget = CloudBudget.from_config(llm)
        batch = batches.from_config(
            cfg.get("batch"), budget if llm.get("budget") else None, Passthrough({})
        )
        CloudRoute.from_config(cfg.get("cloud_fallback"), purpose=PURPOSE_CODE)
        own = (token, _token("PREVIOUS"), _token("SHAREABLE"))
        named = load_clients(token_digest(t) for t in own if t)
    except ValueError as exc:
        log.error("gateway: %s", exc)
        return 2
    listen = [str(a) for a in (cfg.get("listen") or ["127.0.0.1"])]
    port = int(cfg.get("port", 18100))
    knowledge = None
    try:
        if bool(load("rag").get("enabled", False)):
            from llm_gate.knowledge.knowledge import Knowledge

            knowledge = Knowledge()
            log.info("knowledge base: %s", knowledge.root)
    except Exception as exc:  # noqa: BLE001 — the gateway runs without it
        log.warning("knowledge base unavailable: %s", exc)
    lang = str(cfg.get("language", "pl"))
    peers, node = _peers(knowledge)
    gateway = Gateway(
        ModelRouter(),
        knowledge,
        peers=peers,
        node=node,
        knowledge_header=msg("prompts.knowledge_context.header", lang),
        code=_code_models(cfg, knowledge, reserved=list(served)),
        models=served,
    )
    if batch is not None:
        # What the other doors know to be private, this one must know too.
        if gateway.code is not None:
            batch.pt = gateway.code
        else:
            batch.pt.work = gateway.work
    allow = [str(a) for a in (cfg.get("allow_from") or [])] or None

    def bind(p: int, handler: type[BaseHTTPRequestHandler]) -> list[GatewayServer]:
        out = []
        for addr in listen:
            try:
                out.append(GatewayServer((addr, p), handler, allow_from=allow))
            except OSError as exc:  # e.g. a link-local address while its cable is out
                log.warning("gateway: can't listen on %s:%d (%s) — skipped", addr, p, exc)
        return out

    private_from = [str(a) for a in (cfg.get("private_from") or ["127.0.0.1", "::1"])]
    a_cfg = anthropic.AnthropicConfig.from_config(
        cfg.get("anthropic"), lambda n: bool(gateway.code and gateway.code.resolve(n))
    )
    if a_cfg.models:
        log.info("Anthropic Messages door: %s", ", ".join(f"{p} → {t}" for p, t in a_cfg.models))
    servers = bind(
        port,
        make_handler(
            gateway,
            token,
            private_from=private_from,
            anthropic_cfg=a_cfg,
            previous_token=_token("PREVIOUS"),
            shareable_token=_token("SHAREABLE"),
            clients=Clients(),
            batches=batch,
        ),
    )
    if not servers:
        log.error("gateway: no listen address could be bound")
        return 1
    if batch is not None:  # only now: another gateway may be running and sending one
        batch.start()
        threading.Thread(target=batch.settle_open, daemon=True).start()
        log.info("Message Batches door: %s", ", ".join(batch.limits.models) or "no model")
    oll = cfg.get("ollama", {}) or {}
    if bool(oll.get("enabled", False)):
        oport = int(oll.get("port", 11500))
        ohandler = make_ollama_handler(
            gateway,
            private_from=[str(a) for a in (oll.get("private_from") or ["127.0.0.1", "::1"])],
            allow_hosts=[str(h) for h in (oll.get("allow_hosts") or [])],
        )
        servers += bind(oport, ohandler)
        log.info("Ollama protocol on %s port %d (no token)", ", ".join(listen), oport)
    if named:
        log.info("gateway: %d named client(s) in clients.yaml", len(named))
    if allow:
        log.info("gateway: callers allowed from %s", ", ".join(allow))
    for srv in servers[1:]:
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    log.info("LLM gateway on %s port %d", ", ".join(listen), port)
    try:
        servers[0].serve_forever()
    except KeyboardInterrupt:
        pass
    return 0


def _token(which: str) -> str:
    """``LLM_GATE_TOKEN_PREVIOUS`` / ``LLM_GATE_TOKEN_SHAREABLE`` (optional)."""
    return env.get_str(f"TOKEN_{which}", legacy=f"BLAZEN_GATEWAY_TOKEN_{which}").strip()


def _peers(knowledge: Any) -> tuple[PeerSearch | None, str]:
    """The other gateways of ``rag.yaml peers``, and the name of this node."""
    if knowledge is None:
        return None, LOCAL_NODE
    try:
        from llm_gate.mesh import Mesh

        mesh = Mesh.load()
        node = str(mesh.self_node or LOCAL_NODE)
        return PeerSearch.from_config(load("rag"), mesh), node
    except Exception as exc:  # noqa: BLE001 — a search of this node alone still works
        log.error("gateway: rag.yaml peers cannot be used (%s): no other node is searched", exc)
        return None, LOCAL_NODE


def _code_models(cfg: dict[str, Any], knowledge: Any, *, reserved: list[str]) -> Passthrough | None:
    """``gateway.code_models`` → the pass-through, or None (none configured)."""
    spec = cfg.get("code_models") or {}
    direct = cloud_models_from_config(
        cfg.get("cloud_models"), reserved=[*reserved, *(str(n) for n in spec)]
    )
    if not spec and not direct:
        return None
    try:
        from llm_gate.mesh import Mesh

        mesh: Any = Mesh.load()
    except Exception as exc:  # noqa: BLE001 — no mesh, no upstreams
        log.warning("gateway: mesh registry unavailable (%s) — no code models", exc)
        return None
    models = code_models_from_config(spec, mesh, reserved=reserved)
    if not models and not direct:
        return None
    context = (
        None
        if knowledge is None
        else knowledge_context(
            knowledge,
            header=CODE_HEADER,
            budget_ms=1500.0,
            top_k=CODE_TOP_K,
            max_chars=CODE_MAX_CHARS,
        )
    )
    for m in models.values():
        log.info(
            "code model %s → %s (rag %s)",
            m.name,
            " → ".join(f"{u.name} [{', '.join(u.urls)}]" for u in m.upstreams),
            m.rag,
        )
    for name in direct:
        log.info("cloud model %s → Claude (needs X-LLM-Gate-Cloud: allow)", name)
    pt = Passthrough(
        models,
        timeouts=Timeouts.from_config(cfg.get("passthrough")),
        context=context,
        cloud=_cloud(cfg) if direct or any(m.cloud_fallback for m in models.values()) else None,
        cloud_models=direct,
    )
    pt.usage_log = usage_log.from_config(cfg)
    return pt


def _cloud(cfg: dict[str, Any]) -> CloudCoder:
    """Claude for the coding models, metered by the ``budget`` block (without one
    it refuses every call)."""
    llm = load("llm")
    budget = CloudBudget.from_config(llm) if llm.get("budget") else None
    if budget is None:
        log.warning("gateway: cloud coding models need a budget block in llm.yaml — refused")
    return CloudCoder(
        budget, CloudRoute.from_config(cfg.get("cloud_fallback"), purpose=PURPOSE_CODE)
    )


if __name__ == "__main__":
    sys.exit(main())

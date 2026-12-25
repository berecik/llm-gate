# Claude Code notes — llm-gate

Read [`AGENTS.md`](AGENTS.md) first: it holds the rules (public repository,
checks, conventions, git). When the two files disagree, the stricter one wins.

- `README.md` is the overview; `docs/` has one page per part (gateway and
  configuration, clients, knowledge base, privacy, owner notices, coding agent,
  small jobs (`do`), background jobs, memory, Claude Code launcher, cascade, ladder,
  new projects and modules, recipes, evaluation harness,
  training datasets, continuous loop, GPU slots, operations, roadmap).
- The package is `src/llm_gate/`: `gateway`, `knowledge`, `llm`, `routing`,
  `owner`, `agent`, `eval`, `dataset`, `loop`, plus `config`, `env`, `paths`,
  `i18n`, `mesh`.
- Plan before changing a protocol door, the privacy rules, the spend ledger
  or the permission checks of the coding agent.
- Scratch projects and live-check output go outside the repository (a
  temporary directory), never into the tree.
- Keep `AGENTS.md` and this file in step when a rule changes.

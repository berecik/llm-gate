# llm-gate

A small, self-hosted LLM gateway for one person and their machines. It puts
local models (Ollama, llama.cpp, any OpenAI-compatible server) and, if you
want, Claude and ChatGPT behind one OpenAI-compatible endpoint; it adds a
private knowledge base (RAG) over your code and documents; and it lets coding
agents send you short notices and questions.

It was written for a household with a GPU box, a laptop and a voice
assistant, and split out of that project. It is a working tool, not a
product: one maintainer, no stability promises yet.

## What it does

* **One endpoint, many backends.** `POST /v1/chat/completions` and
  `GET /v1/models`. Each served model name maps to a task chain — an ordered
  list of backends (local first or cloud first, your choice); the first one
  that answers wins, a failure moves to the next.
* **Coding models, forwarded untouched.** For agents with tools and long
  sessions, requests go byte for byte to your own model servers, with true SSE
  streaming, failover before the first byte, and optional RAG that keeps the
  server's prompt cache intact.
* **Knowledge base.** SQLite FTS5 + bge-m3 vectors, hybrid search, code-aware
  chunks (one chunk per function or class, with project, path, language and
  symbol), your git history, transcripts, and a redacted snapshot of the
  machine. Embedding work is spread over a pool of machines with policies
  (`always`, `idle`, `night`, `reachable`).
* **Privacy classes.** Private sources never reach a cloud model; if the best
  passage is private, the turn is answered locally. Secrets are never indexed.
  See [docs/PRIVACY.md](docs/PRIVACY.md).
* **IDE doors.** An MCP endpoint (`search_knowledge`), the RAG model over the
  OpenAI protocol, the same models over the Ollama protocol for clients that
  only speak that, and the coding models over the Anthropic Messages protocol
  (`/v1/messages`) for Anthropic-protocol agents.
* **Budget.** Optional monthly and daily allowance for Claude, with a separate
  cap for IDE use; when it is spent, the next (local) backend answers.
* **A coding agent.** `llm-gate code` is a terminal coding agent on your own
  models through the gate: read, search, edit, run commands with your
  permission (allow / ask / deny rules, every part of a command line
  checked), your knowledge base as a tool, web search, page reading and downloads
  (off by default, and closed to private projects), sessions on disk, and a headless
  mode with a JSON result and a diff, optionally in a fresh git worktree. See
  [docs/CODING-AGENT.md](docs/CODING-AGENT.md). `llm-gate code --claude`
  starts the installed Claude Code on the same local models instead, for one
  session ([docs/CLAUDE-CODE.md](docs/CLAUDE-CODE.md)).
* **Small jobs from the shell.** `llm-gate do rename every txt file …` does one
  request in the current folder, asks before a command that no rule allows,
  lists what changed, and takes it back with `llm-gate do --undo`. See
  [docs/DO.md](docs/DO.md).
* **Say what is wrong.** `llm-gate fix 'the export leaves out the last row'` makes one task of
  your words, shows it, and lets the ladder mend the project on a new branch, with a test that
  fails on the old code. See [docs/CODING-AGENT.md](docs/CODING-AGENT.md), section 12.
* **Work in the background.** `llm-gate job start -- TASK…` returns at once, works in a
  git worktree of its own, and leaves a new local branch when the checks pass. See
  [docs/JOBS.md](docs/JOBS.md).
* **It remembers, when you let it.** Short notes about this machine, the project and
  the folder steer later runs. Each new one is put to you first, unless you switch the automatic
  mode on. See [docs/MEMORY.md](docs/MEMORY.md).
* **A cascade.** `llm-gate code --cascade -p TASK` lets the project's checks
  judge first, the local models do the work, and Claude (on your subscription,
  through `claude -p`; an API key only as an opted-in backup under its own daily
  cap) debug, plan or review only when the local levels are stuck or the change
  is risky. Private and client projects stay local. The gateway's MCP tools
  `local_generate` / `local_fix` / `local_prepare` give other agents the local
  levels. See [docs/CASCADE.md](docs/CASCADE.md).
* **A ladder.** `llm-gate code --ladder -p JOB` splits work between levels of
  agents: a planner splits the job into tasks, each task runs as a cascade in
  its own worktree, and the whole change is checked, then reviewed when it is
  risky or large. It runs the code generators that a project names, after
  you approved them with `llm-gate generators`. See [docs/LADDER.md](docs/LADDER.md).
* **New projects.** `llm-gate new DIR` talks with you about what you want to
  build, without templates or fixed questions, and builds it from the
  specification you confirm: checks and acceptance tests first, then the
  features. See [docs/NEW-PROJECT.md](docs/NEW-PROJECT.md).
* **New modules.** `llm-gate add` looks at an existing project, asks only what it
  does not answer, and builds another part (a mobile app beside the API, say) on a
  branch, while the project's own checks stay green. Changes to existing services
  need your yes, one by one. Frameworks can ship recipes for it:
  [docs/RECIPES.md](docs/RECIPES.md).
* **An evaluation harness.** `llm-gate-eval` measures a served model on tasks
  mined from your own held-out repositories (commit reproduction, function
  completion, project questions), with tests run in a bubblewrap sandbox and
  one comparable result file per run. See [docs/EVAL.md](docs/EVAL.md).
* **A health check.** `llm-gate health` prints a line per part (servers, index
  age, last evaluation, spend, disk, units, listen addresses, file modes, project
  classes) without waking a model or spending anything.
* **Tokens for other machines.** `llm-gate clients add NAME` makes a token that opens only
  the doors and models you list, with daily limits, and never private passages, paid models
  or tools on the gateway's machine. See [docs/CLIENTS.md](docs/CLIENTS.md).
* **Gateways that share.** Two machines with a gateway each can use each other's models and
  search each other's shareable knowledge. Both sides are listed by hand, nothing private goes to a
  machine you did not mark as yours, and a request goes one gateway far. See
  [docs/CLIENTS.md](docs/CLIENTS.md) §5.
* **Notices and questions.** Agents and scripts can `notify_owner` and
  `ask_owner` (MCP or HTTP). llm-gate writes them to a spool directory that a
  voice assistant or any other program can speak; answers come back by voice
  or by `llm-gate-owner answer`.

Polish is the first language of the built-in sentences; English is included.

## Status

| Part | State |
|---|---|
| OpenAI-compatible gateway, task chains, failover | built, in daily use |
| Coding-model pass-through with opt-in RAG | built, in daily use |
| Knowledge base, compute pool, MCP, Ollama door | built, in daily use |
| Claude budget | built, in daily use |
| Notices and questions | built, in daily use |
| Named clients with limits, `llm-gate clients` | built; tested with fake model servers, not yet in use |
| Message Batches door for Claude (`gateway.batch`) | built, off by default; checked with the real SDK against a fake provider, no paid run yet |
| Anthropic Messages endpoint (`/v1/messages`) onto the local coding models | built; checked with Claude Code 2.1.357 (see below) |
| Coding agent `llm-gate code` (interactive, sessions, headless, worktree) | built; unit-tested against a fake model server, not yet measured on live models |
| Claude Code launcher `llm-gate code --claude` | built; unsupported by Anthropic's docs, checked with Claude Code 2.1.357 |
| Cascade `llm-gate code --cascade` and the MCP worker tools | built; unit-tested with a fake model server and a fake `claude`, not yet run live |
| Ladder `llm-gate code --ladder` | built; unit-tested with a fake model server and scripted supervisors, not yet run live |
| `llm-gate fix`: a complaint in words → one task of the ladder | built; unit-tested with a fake model server, not yet run live |
| Evaluation harness `llm-gate-eval` (held-out lock, mined tasks, sandboxed tests) | built; runners for Python, Rust, Go and JavaScript/TypeScript commits, function and question tasks Python only, cloud reference arm and the benchmark of generated projects (`generate`) built but not yet run; an example timer |
| New projects `llm-gate new` | built; unit-tested with a fake model server on two tiny specifications, not yet run live |
| New modules `llm-gate add`, recipes | built; tested with a fake model server on a small two-service project, not yet run live |
| Training datasets `llm-gate-dataset` (commits, functions, checked questions, session logs) | built; it trains nothing, names of people are not detected |
| systemd units and timers (examples), operations guide | built; checked with `systemd-analyze verify`, not yet run as shipped |
| Fine-tune experiment | planned |
| Continuous nightly loop `llm-gate-loop` (retrain, measure, promote or discard; all of it opt-in) | built, not yet run with a real trainer |

See [docs/ROADMAP.md](docs/ROADMAP.md).

**About Claude Code.** The Anthropic endpoint lets Claude Code
(`ANTHROPIC_BASE_URL` = the gateway, `ANTHROPIC_API_KEY` = the gateway token)
run on your local coding models. Claude Code's own documentation does not
support pointing it at non-Claude models; this works in practice but is
unsupported, and a Claude Code update may break it. It was checked with Claude
Code 2.1.357.

## Quick start

Python 3.12 or newer, Linux or macOS.

```sh
git clone <this repository> llm-gate && cd llm-gate
python -m venv .venv && . .venv/bin/activate
pip install -e '.[cloud]'          # add 'local' for in-process llama.cpp
```

A minimal site config, `~/.config/llm-gate/llm.yaml`, for one Ollama server:

```yaml
routing:
  tasks:
    open_qa: [ollama-11b]
    code:    [ollama-11b]
```

```sh
export LLM_GATE_OLLAMA_URL=http://127.0.0.1:11434
export LLM_GATE_OLLAMA_MODEL=qwen3:8b          # any model your Ollama has
export LLM_GATE_TOKEN=$(openssl rand -hex 24)
llm-gate                                        # listens on 127.0.0.1:18100

curl -s http://127.0.0.1:18100/v1/chat/completions \
  -H "Authorization: Bearer $LLM_GATE_TOKEN" \
  -d '{"model": "gate-chat", "messages": [{"role": "user", "content": "Cześć!"}]}'
```

Add Claude: `export ANTHROPIC_API_KEY=…` and put `claude` first in a chain,
e.g. `open_qa: [claude, ollama-11b]`.

Knowledge base: enable it and a source in `~/.config/llm-gate/rag.yaml`, then

```sh
llm-gate-rag plan          # what would be indexed
llm-gate-rag index         # build it (needs an embed worker in mesh.yaml)
llm-gate-rag search "how is the token checked"
```

Run `llm-gate` and timed `llm-gate-rag index` runs under systemd or another
supervisor; the token and API keys belong in an environment file only you can
read. Hardened example units, backup and upgrades:
[docs/OPERATIONS.md](docs/OPERATIONS.md).

## Documentation

* [docs/CONFIGURATION.md](docs/CONFIGURATION.md) — files, layering, environment, every section
* [docs/KNOWLEDGE.md](docs/KNOWLEDGE.md) — the knowledge base, compute pool, IDE doors, coding models
* [docs/CODING-AGENT.md](docs/CODING-AGENT.md) — `llm-gate code`: use, tools, permissions, sessions, headless output; `llm-gate fix`: say what is wrong
* [docs/DO.md](docs/DO.md) — `llm-gate do`: a small job in the current folder, dry run, undo
* [docs/JOBS.md](docs/JOBS.md) — `llm-gate job`: work in the background, on a branch of its own
* [docs/MEMORY.md](docs/MEMORY.md) — `llm-gate memory`: the notes the agent keeps about the machine, the project and the folder
* [docs/CLAUDE-CODE.md](docs/CLAUDE-CODE.md) — `llm-gate code --claude`: Claude Code on the gate
* [docs/CASCADE.md](docs/CASCADE.md) — the cascade: levels, policy, privacy, costs, MCP worker tools
* [docs/LADDER.md](docs/LADDER.md) — the ladder: a job split into tasks, one cascade each; `llm-gate generators`: which code generators you approve
* [docs/NEW-PROJECT.md](docs/NEW-PROJECT.md) — `llm-gate new` and `llm-gate add`: a new project, or a new module, after a conversation
* [docs/RECIPES.md](docs/RECIPES.md) — recipes: what a framework tells llm-gate about its stack
* [docs/EVAL.md](docs/EVAL.md) — `llm-gate-eval`: held-out lock, tasks, the fixed loop, result files
* [docs/DATASET.md](docs/DATASET.md) — `llm-gate-dataset`: what may be trained on, example types, format, the held-out and secret gates
* [docs/LOOP.md](docs/LOOP.md) — `llm-gate-loop`: the nightly loop, the contract of your training commands, when a new model is taken
* [docs/SLOTS.md](docs/SLOTS.md) — `llm-gate slot`: one big job at a time on a GPU
* [docs/OPERATIONS.md](docs/OPERATIONS.md) — installing, systemd units, who can reach what, backup and restore, upgrades, token rotation
* [docs/PRIVACY.md](docs/PRIVACY.md) — what may go where
* [docs/CLIENTS.md](docs/CLIENTS.md) — `llm-gate clients`: a token for each machine, person or other gateway, with limits
* [docs/OWNER-NOTICES.md](docs/OWNER-NOTICES.md) — notices, questions and the spool interface
* [docs/MIGRATING.md](docs/MIGRATING.md) — compatibility with the earlier embedded version
* [docs/ROADMAP.md](docs/ROADMAP.md) — what is planned

## Development

```sh
python -m venv .venv && .venv/bin/pip install -e '.[dev]'
.venv/bin/ruff check src tests
.venv/bin/ruff format --check src tests
.venv/bin/mypy
.venv/bin/pytest -q
```

Tests are hermetic: they use temporary directories, fake backends and local
HTTP servers, and never touch the network or your config. To run them on another
day, set `LLM_GATE_TEST_CLOCK=+40` (days) or `=2028-02-29T12:00` (local time).

## Licence

GNU Affero General Public License v3.0 or later — see [LICENSE](LICENSE) and
[NOTICE](NOTICE). If you run a modified llm-gate as a service for others, the
AGPL asks you to offer them your source.

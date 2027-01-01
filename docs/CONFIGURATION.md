# Configuration

## 1. Files and layering

llm-gate reads seven YAML files: `llm.yaml` (models, routing, gateway, budget),
`rag.yaml` (knowledge base), `notify.yaml` (notices and questions),
`clients.yaml` (tokens for other machines and people),
`phrases.yaml` (the Polish and English sentences it says), `agent.yaml`
(the coding agent, `llm-gate code`) and `loop.yaml` (the nightly loop). The shipped
defaults live in the package (`src/llm_gate/defaults/`); each later layer is
deep-merged on top, so an override lists only the keys it changes:

1. the package defaults,
2. `/etc/llm-gate/`,
3. `$XDG_CONFIG_HOME/llm-gate/` (usually `~/.config/llm-gate/`).

`LLM_GATE_CONFIG_ROOT` (a `:`-separated list of directories, lowest first)
replaces that list entirely; tests use it to stay hermetic. Lists are replaced,
not merged.

Every cap, limit and waiting time is a finite number of 0 or more. `nan`, `inf`,
a negative number or no number at all is an error that names the key, never "no cap".

**Embedding llm-gate in another program.** A program with a configuration
stack of its own can make llm-gate read through it:
`llm_gate.config.set_loader(loader)`, where `loader(name)` returns an object
with a `data` mapping (and optionally `sources`). Its files must then carry
every key llm-gate reads (compare with `src/llm_gate/defaults/`), because the
package defaults are no longer merged underneath. Likewise
`llm_gate.paths.set_host_dirs(state=..., runtime=..., models=..., mesh=...)`
gives the program's own state, runtime and model directories and its mesh
file (each a function returning a path, or `None` for no opinion); the
`LLM_GATE_*` variables still win, the program's answer comes before the legacy
`BLAZEN_*` names and the built-in defaults.

`mesh.yaml` — the machines and the model servers they run — is a separate
file, looked up at `LLM_GATE_MESH`, then `/etc/llm-gate/mesh.yaml`, then
`~/.config/llm-gate/mesh.yaml`. Without one the mesh is empty and only
environment-configured backends exist. See
`src/llm_gate/defaults/mesh.example.yaml`. A resource's `slot: NAME` names the
GPU it runs on, so that big jobs take turns ([SLOTS.md](SLOTS.md)).

## 2. Environment

Every `LLM_GATE_<NAME>` variable is also read under its older `BLAZEN_<NAME>`
spelling (see [MIGRATING.md](MIGRATING.md)).

| Variable | Meaning |
|---|---|
| `LLM_GATE_TOKEN` | bearer token for the gateway; required to start it, and by `llm-gate code` to call it (on another machine: the token of a named client, [CLIENTS.md](CLIENTS.md)) |
| `LLM_GATE_TOKEN_PREVIOUS` | also accepted while you rotate the token; every use is logged with the client's address |
| `LLM_GATE_TOKEN_SHAREABLE` | a second token that never yields a private passage ([PRIVACY.md](PRIVACY.md) §3) |
| `LLM_GATE_URL` | where `llm-gate code` (and `--claude`) finds the gate; wins over `gate_urls` in `agent.yaml` (default `http://127.0.0.1:<gateway.port>`) |
| `LLM_GATE_EVAL_DIR`, `LLM_GATE_EVAL_WORK` | the evaluation harness's data (default `<state>/eval`) and scratch (default `<eval dir>/work`), see [EVAL.md](EVAL.md) |
| `BRAVE_SEARCH_API_KEY` | the key of `web_search` with Brave (another name: `agent.yaml web.search.key_env`); hidden from the agent's commands |
| `LLM_GATE_EVAL_MODELS`, `LLM_GATE_EVAL_PAUSE_ON_GAMEMODE` | override `agent.yaml eval.models` / `eval.pause_on_gamemode` (comma-separated) |
| `LLM_GATE_DATASET_DIR` | training datasets (default `<state>/corpus/datasets`), see [DATASET.md](DATASET.md) |
| `LLM_GATE_PERMISSIONS` | the per-user permission rules of `llm-gate code` (default `$XDG_CONFIG_HOME/llm-gate/permissions.yaml`) |
| `LLM_GATE_CONFIG_ROOT` | config directories (above) |
| `LLM_GATE_STATE_DIR` | state root (default `~/.local/share/llm-gate`): `rag/`, `proxy/`, `cloud-spend.jsonl`, `corpus/`, `models/`, `agent/` (coding-agent sessions and worktrees) |
| `LLM_GATE_RUNTIME_DIR` | runtime dir (default `$XDG_RUNTIME_DIR/llm-gate`): the notice spool, the language file |
| `LLM_GATE_SLOT_DIR` | the GPU slots' directory (default `$XDG_RUNTIME_DIR/llm-gate/slots`, whatever the two above say); the same for every job, see [SLOTS.md](SLOTS.md) §4 |
| `LLM_GATE_MESH`, `LLM_GATE_NODE` | the mesh file; which of its nodes this machine is (default: the mesh file's `self:` key) |
| `LLM_GATE_HOST` | this machine's name in a project manifest (default: the hostname) |
| `LLM_GATE_OLLAMA_URL`, `LLM_GATE_OLLAMA_MODEL`, `LLM_GATE_OLLAMA_KEEP_ALIVE` | the `ollama-11b` backend when the mesh doesn't name it |
| `LLM_GATE_MODELS_DIR` | GGUF files for the in-process backend |
| `LLM_GATE_LLM_MODEL` | overrides `active_model` |
| `LLM_GATE_CLAUDE_MODEL`, `LLM_GATE_CLAUDE_EFFORT` | the Claude backend's model and effort |
| `ANTHROPIC_API_KEY` | Claude (with the `cloud` extra) |
| `OPENAI_API_KEY` (or `CHAT_GPT_KEY`), `OPENAI_MODEL` | ChatGPT |

Keep keys and the token in a file readable only by you (e.g. a systemd
`EnvironmentFile=` with mode 600, [OPERATIONS.md](OPERATIONS.md) §1), never in the YAML.

## 3. `llm.yaml`

The commented shipped file is the reference; the important parts:

* **`routing.tasks`** — for each task (`command`, `recommend`, `open_qa`,
  `code`) an ordered list of backends; the first available one answers, and
  a failure moves to the next. Built-in backend names: `bielik-1.5b`,
  `bielik-4.5b` (in-process llama.cpp, `local` extra), `ollama-11b` (an Ollama
  server), `gpt-5.5` (OpenAI), `claude` (Anthropic). Any other name is a mesh
  `llm` resource of `kind: openai`. A `routing.backends` entry with
  `kind: claude` is another Claude configuration (e.g. `claude-ide` with
  `purpose: ide`); `cloud: true` marks any backend as a cloud service for the
  privacy rules.
* **`routing.chat_task`** — `open_qa` re-asks a chat-only answer of the command
  chain on the `open_qa` chain.
* **`budget`** — absent by default (nothing metered). With it, every Claude
  call is checked against a month-to-date allowance and recorded in
  `<state>/cloud-spend.jsonl`; `ide_daily_usd` caps calls with purpose `ide`;
  `night_reserve_usd` is kept aside during the day for a nightly batch job.
  When the allowance is spent, the chain skips Claude and the next backend
  answers. Running calls hold a reservation in `<ledger>.holds` (it expires
  after 15 minutes if a process dies). A line of the ledger that cannot be read
  (a process died while it wrote) is reported once per process as an error in the
  log and is not counted; the rows after it are. A model without a known price is counted
  at the dearest list price; `prices` sets it (rates you
  leave out keep their list value). OpenAI calls are recorded without
  a price and do not count. `daily_caps` caps further purposes per day, inside
  the allowance: `code` (default 1.0, the coding models' `cloud_fallback`,
  and Claude levels of `notify.yaml` without a `purpose`) and
  `eval` (default 0, `gateway.cloud_models`); 0 allows none. A name of your own
  is a budget line for `llm-gate code --cascade`/`--ladder --purpose NAME`
  ([CASCADE.md](CASCADE.md) §3).
* **`gateway.models`** — the served conversation model names and the task
  chain each runs. The defaults are `gate-command`, `gate-chat`, `gate-rag`;
  rename them freely (clients see only these names). The command model is not
  offered on the Ollama port.
* **`gateway.listen`, `port`, `allow_from`, `private_from`** — where it
  listens, who may connect at all, and which callers may receive private
  passages on coding models.
* **`gateway.code_models`** — coding models forwarded untouched to OpenAI-
  compatible upstreams from the mesh, with failover before the first byte and
  opt-in RAG (see [KNOWLEDGE.md](KNOWLEDGE.md) §4.2). Each entry:
  `upstreams` (mesh resources of `kind: openai` or `gate`, by name, in order), `rag: off | first`,
  `rag_private`, and `cloud_fallback` (default `false`): Claude answers when no
  upstream does, for requests sent with `X-LLM-Gate-Cloud: allow` that hold
  nothing private ([PRIVACY.md](PRIVACY.md) §2). Needs a `budget` block,
  `ANTHROPIC_API_KEY` and the `cloud` extra.
  `private_weights: true` marks a model tuned on private material: every
  conversation with it stays local ([PRIVACY.md](PRIVACY.md) §2).
* **`gateway.usage_log`** — `{enabled: false, keep_days: 90}`: numbers per coding
  request (model, door, status, seconds, tokens, tool calls), never text
  ([PRIVACY.md](PRIVACY.md) §2).
* **`gateway.cloud_fallback`** — how that call is made: `model` (`""` = the
  Claude backend's default, `LLM_GATE_CLAUDE_MODEL`), `max_tokens` (16000),
  `effort` (`medium`). Every call first reserves the most it can cost, one input
  token per byte plus all of `max_tokens`, several times the usual price: at $5 /
  $20 per million a $1 `code` cap takes requests up to about 135 KB. Raise the cap
  for longer sessions. A caller can lower the limit for one call with the header
  `X-LLM-Gate-Max-USD`.
* **`gateway.cloud_models`** — default `{}`. Routes that go to Claude directly, for
  the evaluation harness: name → `{model, max_tokens, effort}`. Same header and
  privacy rule, budget purpose `eval`; not listed in `/v1/models` and not a target
  of the Anthropic door.
* **`gateway.batch`** — the door for Claude's Message Batches (`POST /v1/messages/batches`, `GET …/ID`,
  `GET …/ID/results`, `POST …/ID/cancel`): half the price, an answer within a day. `enabled` (default
  `false`: the routes do not exist), `purposes` (`[night]`; each needs a cap `budget.daily_caps.<name>`,
  or `X-LLM-Gate-Max-USD` with every submit), `models` (empty; Claude ids with a price), `max_requests` (2),
  `max_tokens` (16000, per request), `max_input_bytes` (262144, the whole batch), `keep_days` (30: so
  long a key is known). A value that cannot be used stops the start. It needs a `budget` block,
  `ANTHROPIC_API_KEY` and the `cloud` extra. What may leave: [PRIVACY.md](PRIVACY.md) §2, "A batch"; the
  money: §4. A purpose has one open batch at a time; one that still seems open after 48 hours no longer
  blocks the next, but stays booked. The results are read only from the address that the SDK is set to
  (`ANTHROPIC_BASE_URL`, or the provider's own); a proxy that passes on another `results_url` cannot be used. How to use it:

  ```python
  client = anthropic.Anthropic(base_url="http://gpu-box:18100", api_key=GATE_TOKEN)  # no /v1
  batch = client.messages.batches.create(
      requests=[{"custom_id": "review", "params": params}],
      extra_body={"shareable": ["review"]},
      extra_headers={
          "X-LLM-Gate-Cloud": "allow",
          "X-LLM-Gate-Purpose": "night",
          "X-LLM-Gate-Batch-Key": "night-2026-01-31",  # the same for every retry
      },
  )
  ```

  `params` may have `model`, `max_tokens`, `system`, one user message, `stop_sequences`, `output_config`,
  `thinking` of type `adaptive` and `cache_control`; anything else is refused by name. The same key and
  body return the same batch, also after a restart; a key never sends twice. After a cancel, wait for
  `ended` before you read the results. A refusal has its reason in `X-LLM-Gate-Refused`:

  | Answer | Word |
  |---|---|
  | 400 | `shape`: a field, a header or the key |
  | 403 | `cloud`, `shareable`, `private`; `owner` |
  | 404 | `model`; `not-found` (an id that did not come through this door) |
  | 409 | `key-reused`, `in-progress`, `open-batch`; `unknown` (the answer to the submit was lost, it may be paid); `not-ended` (no results yet) |
  | 413 | `too-large` |
  | 429 | `budget`: the message names the most this batch can cost |
  | 502 | `provider`: it refused the submit (nothing spent), or did not answer a later call |
  | 503 | `config` (key, SDK, budget, price or cap is missing), `ledger`, `state` |
* **`gateway.anthropic`** — the Anthropic Messages door (`POST /v1/messages`)
  onto the coding models: `models` maps requested names or globs to served code
  models (default: nothing mapped), `max_tokens_cap` clamps `max_tokens`. See
  [KNOWLEDGE.md](KNOWLEDGE.md) §4.3.
* **`gateway.ollama`** — the same conversation models over the Ollama protocol
  on another port, without a token. Off by default. Web pages are refused;
  `allow_hosts` lists public DNS names of your own that may use the port.
* **`health`** — what `llm-gate health` asks for beyond the rest of the
  configuration: `index_max_age_h`, `eval_max_age_d` (30; 0 = any age),
  `min_free_gb`, `mounts` (paths that must be mounted), `units` (systemd user units
  that must run; user units named `llm-gate*` are looked at without being listed).

### `llm-gate health`

```text
OK    gate     answers on port 18100
OK    chat     chat-s up
OK    code     big away, coder on demand
...
```

One line per part: the gate, the conversation, coding and embedding model servers,
the age of the index, the last complete evaluation and its held-out lock, the spend
with its caps, open reservations and batches, disk and mounts, units and timers, notices, the
listen addresses and who may use them, the modes of the secret files and the state
directory, the named clients, the project classes; the other gateways with what they offer, when there are any; and who holds which GPU slot, when there are any, and one for the nightly loop, when it is on.
Exit code 1 when something needs you; `--json` for a
program, `--sentence [--lang pl|en]` for one sentence a voice assistant can say.
It asks no model anything and spends nothing. A server that systemd starts on
demand is not connected to, because that would load the model. Run it with the
gateway's environment so it reads the same configuration.

## 4. `rag.yaml`

See [KNOWLEDGE.md](KNOWLEDGE.md). Every source has `enabled`, `private`,
`paths`, `include`/`exclude` globs, `max_kb`, `max_age_days`, `refresh`
(`hourly` / `nightly`) and optionally `code`, `project_from`, `git_history`,
`git_authors`, `format: transcripts`, `manifest` + `select` + `host_roots`,
or `collect: system` + `units` + `report_dirs` + `private_dirs`.

| Key | Default | |
|---|---|---|
| `peers` | `[]` | `kind: gate` resources of `mesh.yaml` whose knowledge is searched too ([KNOWLEDGE.md](KNOWLEDGE.md) §5). Read when the gateway starts |
| `peer_search.timeout_s` | 2.0 | for all of them together |
| `peer_search.max_hits` | 3 | passages of one answer that may come from them, and at most half of `top_k`; 0 = none |

**`mesh.yaml`**, an `llm` resource of `kind: gate` (another llm-gate, [CLIENTS.md](CLIENTS.md) §5): `url` (without
`/v1`), `fallback_urls` (more addresses of the same machine), `token_env`, `model` (the name there), `when: reachable` (may be away),
and `private` (default `false`; `true` = that machine is yours and may see private material).

An `llm` resource of either kind that is an upstream of a coding model may have `context_tokens`: what one request
may hold there. `GET /v1/models` tells it to the clients ([KNOWLEDGE.md](KNOWLEDGE.md) §4.2). A llama-server and vLLM
say it themselves; set it for another server or a gateway. 1 024 to 10 000 000; anything else is ignored with a warning.

## 5. `notify.yaml`

See [OWNER-NOTICES.md](OWNER-NOTICES.md). Off by default, and so are its two parts that call a model:
`interpreter` (`model`, `timeout_s` 8, `max_chars` 200, `min_chars` 60, `cloud` `[]`) words a notice
for speaking; `answers` (`model`, `timeout_s` 10, `window_s` 30, `retries` 2, `cloud` `[]`) reads
spoken answers. `question_max_chars` (400) is the longest question, with its options, and the longest sentence that
says an answer back: neither is ever cut. `cloud_max_per_day` (50) bounds the cloud calls of both, and `questions_keep_days` (7)
says when a closed question is deleted. `model` is a local backend and `cloud` an ordered list of levels for what is
`shareable`, both named as in `llm.yaml routing`. Every key: [OWNER-NOTICES.md](OWNER-NOTICES.md) §7.

## 6. `phrases.yaml`

The sentences llm-gate says or writes, in Polish (`pl`) and English (`en`):
notices (`proxy.*`) and the header put above knowledge passages in prompts
(`prompts.knowledge_context`). Override any key in a site `phrases.yaml`.

## 7. `agent.yaml`

Both coding engines read it: the own agent, `llm-gate code` — see
[CODING-AGENT.md](CODING-AGENT.md) §8 for every key — and the Claude Code
launcher, `llm-gate code --claude` ([CLAUDE-CODE.md](CLAUDE-CODE.md)).

* **The gate**, shared by both: `gate_urls` (tried in order with an
  authenticated `GET /v1/models` when there is more than one; empty =
  `http://127.0.0.1:<llm.yaml gateway.port>`; `LLM_GATE_URL` wins),
  `token_file` (a `KEY=VALUE` file holding `LLM_GATE_TOKEN`, read as data,
  used when the variable is not set), `probe_timeout_s` (3),
  `gate_wait_s` (120: how long the own agent, the cascade, the ladder,
  `llm-gate new`, the harness and the dataset builder wait for a gate that is
  away, for example during a restart; 0 = not at all; CODING-AGENT.md §8),
  `check_timeout_s` (300, `--claude --check`), `claude.command` (`claude`)
  and `claude.models` (launcher: role → a name the door maps).
* **The own agent:** `model` (`gate-code-fast`) and `fallback_models`
  (`[gate-code]`); `limits` (`max_steps`, `max_wall_s`, `context_tokens`,
  `model_context` (served model → its context size; CODING-AGENT.md §5),
  `compact_at`, `compact_to`, `keep_tool_results`, `max_output_tokens`,
  `stream_retries`);
  `timeouts`; `instructions` (`AGENTS.md` / `CLAUDE.md` from the project root,
  capped); per-tool limits under `tools` (`bash`, `read`, `grep`, `glob`, `move`,
  `copy`, `delete`; CODING-AGENT.md §8); `knowledge` (`search_knowledge`:
  `scope`, `project` (default: the project the agent works in) or `all`; `top_k`,
  `max_chars`; private passages allowed for the local coding models); `web` (the internet tools
  `web_search`, `web_fetch`, `download`: off; provider, hosts, caps, `allow_private`,
  `project_rules`, `mcp_workers`;
  CODING-AGENT.md §11); `worktree.link` (`auto`: the installed `.venv` and
  `node_modules` are linked into worktrees; and the folders in the
  project's `.llm-gate/links.yaml` (`links`); or a list; CODING-AGENT.md §7); and
  `permissions`, the base allow / ask / deny rules (CODING-AGENT.md §3).
  Per-user rules live in a separate `~/.config/llm-gate/permissions.yaml`,
  per-project rules in the project's `.llm-gate/permissions.yaml`.
* **Small jobs** (`do:`, `llm-gate do`): `model` (empty = the agent's), `max_steps` (30),
  `max_time_s` (300), `knowledge` and `cloud` (both false: no knowledge search, no
  fallback to Claude), and the undo journal: `undo.keep_runs` (20; 0 = none),
  `undo.keep_days` (14; 0 = any age), `undo.max_mb` (200 per run). [DO.md](DO.md) §9.
* **Jobs in the background** (`jobs:`, `llm-gate job`): `max_running` (1 on this machine),
  `wait_s` (86400: for its turn and the GPU slot), `max_time_s` (21600; 0 = no cap of its
  own), `notify` (true: an owner notice at the end), `notify_via` (`auto`: on this machine,
  and when notices are off here, through the gate; `local`; `gate`), `keep` (50) and
  `keep_days` (30).
  [JOBS.md](JOBS.md) §4.
* **Notes from run to run** (`memory:`): `enabled` (true), `workers` (`none`; `recall` =
  the workers of the cascade, the ladder, `llm-gate new`, the MCP tools and `llm-gate code
  -p` get the notes, too), `auto` (false: a new note is kept only after a question),
  `auto_levels` (`[project, dir]`: what `auto` covers), `facts` (true: the system, the shell
  and the installed tools in the prompt), `max_notes` (50) and `max_bytes` (20000) per place,
  `recall.max_notes` (12) and `recall.max_chars` (1500) per level and run. An unknown key is
  an error. Your own words for every project are in `~/.config/llm-gate/ai.md`.
  [MEMORY.md](MEMORY.md) §8.
* **The cascade** (`cascade:`): models per level, rounds and escalation,
  when a worker that only reads is stopped (`worker.idle_steps`, 10), when one that repeats
  a failing command is told so (`worker.same_failure_runs`, 4), what happens to a worker's
  command that no rule allows (`worker.commands`: `auto`, `rules`, `contained` or `open`;
  `auto` = `contained` in projects that `llm-gate new` made here (not on macOS) or that you
  trusted, else `rules`; at the last two the tests and checks run in the sandbox too; `open` gives a command all files and the network at once,
  [CODING-AGENT.md](CODING-AGENT.md) §3) and whether such commands reach the sockets of local
  databases (`worker.database_sockets`, false),
  review triggers, the review of a ladder by a local model where Claude may not be asked
  (`review.local`, true), the supervisors (`claude -p` on the subscription; the API
  backup off by default, with its ledger purpose `cascade` and daily cap),
  budget lines of a caller's own (`purpose`, `purposes`, `api.max_usd_per_run`),
  the GPU slot of command-line runs (`slot`, `slot_wait_s`, [SLOTS.md](SLOTS.md)),
  privacy classes that stay local, and `mcp.roots` for the gateway's worker
  tools (empty = not offered). Every key and default:
  [CASCADE.md](CASCADE.md) §5.
* **The ladder** (`ladder:`): `max_tasks` (8), `parallel` (1), `max_replans`
  (1), `max_local_review_rounds` (2: tasks made of a local reviewer's objections), `max_repairs` (1), `max_supervisor_calls` (8) and `max_time_s` (14400)
  for the whole ladder, `deadline_grace_s` (120: how long a running task may go
  on after the time limit), `outline_files` (300), `focus_chars` (12000: the code that the
  `focus` of a task puts into the worker's first message), `large_starts_deep` (true),
  `climb_no_change` (true: a task that ended without a change is looked at once by the deep local model),
  `reproduce` (false; true: a task's change is taken only with a new test that fails on the code as it was);
  `max_task_files` and `max_task_lines` (no limit: the most files, and lines added and removed, of one task's change).
  Models, privacy and review thresholds are the cascade's. See
  [LADDER.md](LADDER.md) §5. In a project, `.llm-gate/protected.yaml` (`never`,
  `append_only`, `owner_review`) names files that a ladder's tasks may not change, or whose change only you
  may accept (§10 there), and `.llm-gate/review.md` has rules for the reviewers of a change (§3 there).
* **New projects and modules** (`new:`, read by `llm-gate new` and `llm-gate add`):
  `interview` (`adaptive`; `thorough` or `brief`: how far the conversation goes), `max_turns` (12),
  `max_time_s` (21600), `max_supervisor_calls` (12), `judge_rounds` (3),
  `judge_base_s` (1800) and `judge_feature_s` (900: the time of the judge stage, the second one for
  each feature and each other part a model writes; also the most for one try at a feature's test file),
  `judge_test_lines` (120) and `judge_tests` (6: the most in one file of acceptance tests, where llm-gate writes the makefile; tests of a Django app use the
  project's own settings and test database, NEW-PROJECT.md §9),
  `judge_review` (true: a second local model compares each such test with the
  specification) and `judge_review_s` (300: its time for each test, also in the middle of an answer; added to the stage's),
  `accept_repairs` (1), `service_repair_s` (900: `llm-gate add`, the time of such a ladder when only the project's own try or
  tests of another service are red, NEW-PROJECT.md §9), `neighbour_test_s` (600: `llm-gate add`, each test command of a
  service in which a generator wrote, §9 there), `repair_tests` (`"off"`; `local` or `supervised`: who may correct
  an acceptance test that contradicts the specification), `repair_max_tests` (3) and `repair_max_lines` (150: the
  most lines of such a correction; 60 for one failing test and 30 more for each other one, up to that),
  `page_kit` (`"off"`; experimental: with `auto` the names on a page and a test kit for it are written before
  its tests, NEW-PROJECT.md §4) and
  `setup` (`timeout_s` 900, `sandbox` true: bubblewrap, on
  macOS `sandbox-exec`; `tool_dirs` `[]`; `writable_dirs` `[]`: folders outside the project that setup
  may write (a generator only reads them once agents have worked: in `llm-gate add` after the build, in a ladder always), with a
  warning in NEW-PROJECT.md §4; `database_sockets` false; `pass_env` `[]`, below). With `database_sockets: true` a setup command that has
  the network can also connect to the Unix socket of a local PostgreSQL (`.s.PGSQL.<port>` in `/tmp`,
  `/run/postgresql`, `/var/run/postgresql`) or MySQL (`/tmp/mysql.sock`, and `mysqld.sock` in
  `/run/mysqld` and `/var/run/mysqld`), and to no other; a link, also a hard one, does not count.
  `cascade.worker.database_sockets` opens the same places, so the two folders `mysqld`, which were
  added later, widen both settings (on macOS they are not opened). **The
  risk:** many servers let you in there without a password, as your user. The command, and any
  package it installs, can then read, change and delete all of your databases, and as a superuser
  of the server run programs outside the sandbox. A command that may run code written by agents
  (a generator after the build or of a ladder, and its `check`) does not get the sockets by this setting, only when
  you approve that generator with `network: database` (NEW-PROJECT.md §9, LADDER.md §13; it needs no setting).
  Without it use TCP (`PGHOST=localhost`): the sandbox does
  not close that, and the server usually asks for a password there; one that is set to trust
  `localhost` does not.
  `setup` also holds for the generators of a ladder (LADDER.md §13), which run in no other sandbox: with `sandbox: false` none runs.
  A command without the network is told so (`CARGO_NET_OFFLINE`, `npm_config_offline`, `UV_OFFLINE`, `PIP_NO_INDEX`) and finds only what is in
  the package cache below; how to fill it: LADDER.md §13.
  `pass_env` names variables of your shell that setup commands and generators get (one of a ladder only with `network: true` or `database`),
  for example `[PGUSER, PGPASSWORD]`; without it they get none. It is read from your own configuration only: a project, a
  specification or a recipe cannot name one. **The risk:** a setup command runs code from the network,
  and any package it installs can read these variables and send them away; NEW-PROJECT.md §9 says when code that
  agents wrote can read them. Use a database user for this purpose alone. Refused with an error are llm-gate's own
  variables (`LLM_GATE_*`, `BLAZEN_*`), those of model providers (`ANTHROPIC_*`, `OPENAI_*`, `CLAUDE_*`, …),
  those that your configuration gives to keys (`web.search.key_env`, `token_env` of the mesh), those that change which programs run
  (`LD_PRELOAD`, `MAKEFLAGS`, `GIT_*`, …) and those that the sandbox sets (`HOME`, `PATH`, …). Before anything runs,
  a value that looks like a known key or token, or is one of llm-gate's, is refused too; the message names the variable
  only. One that is not set is left out with a notice. It does not work on macOS yet and is refused there: the values would be
  visible to other users of the computer. With `sandbox: false` it changes nothing: commands then have your shell's variables.
  `~/.cargo/bin` is readable and last
  on the `PATH` when cargo is there for the commands (rustup's folder in `tool_dirs`, or a cargo of
  the system); the rest of `~/.cargo` is not. The classes chosen there are kept in
  `<state>/agent/privacy.jsonl`, the setup commands' downloads in
  `<state>/agent/package-cache`. See [NEW-PROJECT.md](NEW-PROJECT.md) §5–6.
  Your own recipes are in `~/.config/llm-gate/recipes/*.md` ([RECIPES.md](RECIPES.md)).
* **The evaluation harness** (`eval:`, read by `llm-gate-eval`): `models`
  (the served names a run may measure, `[gate-code-fast, gate-code]`),
  `cloud` (`{models: [], max_usd_per_run: 0}`, the cloud reference arm: off),
  `pause_on_gamemode` (`[]`), `smoke` (tasks per kind in the smoke subset),
  `manifest` (`''` = `<state>/corpus/manifest.jsonl`), `repos` (`''` = `<eval dir>/repos.json`),
  `verify_runs` (2: how often a task's solved state is tested when it is mined or
  verified), `rag_exclude_paths` and
  `generate` (the benchmark of `llm-gate new`: `cases_dir` `''` = the shipped
  cases, `start_timeout_s` 120, `check_timeout_s` 20, `own_timeout_s` 900). See
  [EVAL.md](EVAL.md) §5 and §8. Test environments and
  toolchains are set per repository in `repos.json`
  ([EVAL.md](EVAL.md) §3), not here.
* **Training datasets** (`dataset:`, read by `llm-gate-dataset`): where
  projects, held-out clones and session logs are, what may not appear, the
  local model that writes questions. See [DATASET.md](DATASET.md) §5.

## 8. `loop.yaml`

The nightly loop, see [LOOP.md](LOOP.md). A switch is on only when it says `true`.

| Key | Default | |
|---|---|---|
| `enabled` | false | the whole loop |
| `steps.index`, `steps.usage`, `steps.tune` | `check`, true, false | `index`: `check`, `run` or `off` |
| `tune_every_days` | 7 | |
| `retrain.enabled` | false | |
| `retrain.every_days`, `.min_new_examples`, `.max_nights` | 7, 200, 8 | |
| `retrain.dataset_config` | `""` | a file for `llm-gate-dataset build --config` |
| `window.start`, `.end`, `.grace_s` | `""`, `""`, 300 | when the GPU may be used, local time |
| `slot`, `slot_wait_s` | `""`, 600 | the GPU's slot ([SLOTS.md](SLOTS.md)) |
| `commands.train`, `.serve`, `.promote`, `.rollback` | `[]` | lists of words; contract in LOOP.md §3 |
| `serve.port`, `.name`, `.ready_s` | 0, `candidate`, 600 | the model under test |
| `serve.base` | `""` | a word for your base model: a new one starts the measurements again |
| `serve.live_model` | `""` | the gate's name of the model that a promotion replaces |
| `eval.taskset`, `.skip_tasks`, `.kinds`, `.repeats` | `""`, `[]`, `[commit, function]`, 3 | as for `llm-gate-eval run` |
| `eval.max_age_days` | 30 | older measurements of the current model are repeated |
| `decide.margin`, `.confidence`, `.tool_call_margin` | 0.03, 0.95, 0.01 | LOOP.md §4 |
| `decide.max_lost` | 0.02 | a repeat that lost a larger share of its attempts is measured again; at most 0.05 |
| `promote` | false | false = a better model waits for `llm-gate-loop promote` |
| `keep_versions` | 2 | finished models kept besides those in use or waiting; 1 or more |
| `machine_id` | `""` | a name for this machine, only where the system has no id of its own (LOOP.md §3) |
| `synced_paths` | `[]` | folders that are copied elsewhere: no model is written there |
| `report.keep_days`, `report.notice` | 90, true | |

## 9. `clients.yaml`

`clients.yaml` has one key, `clients` (`{}`): name → what the client's token opens. Written by
`llm-gate clients`, read again by the gateway when it changes; an unknown key is an error.
See [CLIENTS.md](CLIENTS.md).

| Key of a client | Default | |
|---|---|---|
| `token_sha256` | – | needed: the SHA-256 of the token, in hex |
| `kind` | `client` | or `peer`: another gateway ([CLIENTS.md](CLIENTS.md) §5) |
| `models` | `[]` | served names or globs; empty = none |
| `doors` | `[chat, messages]` | of `chat`, `messages`, `rag`, `notify`, `ask`, `mcp` |
| `from` | `[]` | addresses or networks, on top of `gateway.allow_from`; empty = no limit of its own |
| `daily_requests`, `daily_tokens` | 0 | per local day; 0 = unlimited. Tokens that no server reports are estimated |
| `notices_per_hour` | 4 | notices and questions, 0-60; 0 = none |
| `expires` | – | a date, the last day the token works |
| `disabled` | false | true = refused |
| `peers` | false | true = its searches, and its model requests with `X-LLM-Gate-Cloud: allow`, may go on to other gateways ([CLIENTS.md](CLIENTS.md) §5) |

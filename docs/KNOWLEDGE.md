# Knowledge base (RAG) and compute pool

The knowledge base turns files on your machines into one searchable index that
the gateway uses for its chat and RAG models, that coding agents query over
MCP, and that any program can query over HTTP or the `llm-gate-rag` CLI.
Configuration: `rag.yaml` (shipped defaults in `src/llm_gate/defaults/rag.yaml`,
everything off) and the `embed` resources of `mesh.yaml`.

## 1. Sources and privacy classes

A **source** is a set of directories walked for indexable files. Every source
has a privacy flag:

| Flag | Who may read its passages |
|---|---|
| `private: false` (shareable) | any model, including cloud models (Claude, ChatGPT), MCP clients, `/v1/rag/search` |
| `private: true` | local models only (backends not marked as cloud), and HTTP callers that ask with `include_private: true` |

**Private = local models only.** When the best passage for a question is
private, the turn skips every cloud backend of its chain and is answered by the
local ones. See [PRIVACY.md](PRIVACY.md) for every door and its rule.

**Secrets are never indexed.** `.ssh`, `.gnupg`, `*.env`, `secrets.env`,
`*.pem`, `*.key`, kubeconfigs, `~/.config`, browser profiles, credential stores
and similar are hard-excluded (`knowledge/secrets/`, not configurable), and
token-shaped strings in indexed text (API keys, GitHub and cloud tokens,
`KEY=value` lines) are replaced by `[REDACTED]` *before* storage.

The shipped `rag.yaml` lists example sources, all disabled: `dev` (your code,
shareable), `notes` and `documents` (private), `transcripts` (private, see §2.2),
`archive` / `archive_private` (a project manifest, §2.3) and `system` (a
redacted snapshot of the machine, §2.4).

A source folder that is missing or empty is taken for a disk that is not
mounted: what was indexed from it stays, with a warning. To forget a folder, take
it out of `paths`.

## 2. How it works

```
files ─▶ read (text/PDF/office) ─▶ redact ─▶ chunk (~600 tokens, heading-aware;
      code: one chunk per definition) ─▶ SQLite rag.db (chunks + FTS5)
      ─▶ bge-m3 vectors via the compute pool ─▶ vectors/<source>.npy (memory-mapped)

question ─▶ BM25 (FTS5) + cosine ─▶ reciprocal-rank fusion ─▶ cosine floor ─▶ top-k
         ─▶ prompt block for local models (all) / for cloud models (shareable only)
```

* Store: `<state>/rag/` (`rag.db`, `vectors/`, `system/`, `eval/`,
  `tuning.json`, `last-index.json`); `<state>` is `~/.local/share/llm-gate`
  unless `LLM_GATE_STATE_DIR` says otherwise, or `store:` in `rag.yaml`.
* Indexing is incremental (mtime and size); an unchanged chunk keeps its vector;
  a huge first index spreads over several runs (`index.max_chunks_per_run`).
* A chat turn waits at most `search.budget_ms` (400 ms) for the knowledge
  base, then answers without it. Unembedded chunks still answer when they are
  among the best keyword hits.
* Files over a source's `max_kb` are skipped with one warning per run (count
  and largest file); `llm-gate-rag plan` prints the same.

### 2.1 Code-aware chunks, filters, git history

* **Code files** of a source with `code: true` are cut on their
  **definitions** — functions, methods, classes, impls — found by per-language
  heuristics (Python by indentation; Rust, Go, Dart, TypeScript/JavaScript,
  Java, Kotlin, Swift, C/C++, shell by a definition pattern and brace
  counting). Small neighbours are merged up to `chunk_chars`, a big class is
  split into its members (`Class.method`), comments and decorators stay with
  their definition. Each chunk starts with `project/path:12-40 symbol` and
  carries `project`, `relpath`, `lang`, `symbol`, `kind` and the file's
  last-commit date. Measured against tree-sitter on two mid-sized code bases,
  98–100 % of definitions land whole in one chunk (tree-sitter 99–100 %, a
  plain prose splitter 87–95 %), so tree-sitter is not a dependency.
* **Projects**: `project_from: children` (every top-level folder of a root is a
  project), `root` (the root is one project, `project:` names it) or
  `manifest` (§2.3).
* **Search filters**: `project`, `language`, `path` (a glob or prefix of the
  project-relative path) and `kind` (`code`, `text`, `commit`, `transcript`) —
  in the CLI, `POST /v1/rag/search` and the MCP tool. Applied inside SQL and as
  an id mask on the vectors, so a narrow filter still gets a full candidate
  pool.
* **Git history** (`git_history: true`): every commit of yours (`git_authors`,
  else `git config --global user.email`) in every repository of the source is
  one `commit` chunk — subject, body, date, short hash, touched files.
* A changed way of cutting a source (`CHUNKER_VERSION`, `code`,
  `project_from`, `git_history`, `chunk_chars`) re-cuts each of its files once;
  chunks whose text did not change keep their vectors.

### 2.2 Transcripts (`format: transcripts`)

A source with `format: transcripts` reads `<day>/transcripts.jsonl` files, one
JSON object per transcribed segment:

```json
{"ts": "2026-01-15T08:15:02.123+01:00", "text": "…", "speaker_sim": 0.62, "playing": false}
```

Consecutive segments become one passage, one line each as
`HH:MM:SS [owner|other|media] text` (`owner` when `speaker_sim` ≥ `owner_sim`,
`media` while something was playing); a 10-minute pause starts a new passage.
This is the interface for a voice assistant (or a meeting recorder) that wants
its transcripts searchable. Such a source should always be `private: true`
and usually has `max_age_days` (e.g. 30).

### 2.3 Project manifest sources

A manifest is a JSON-lines file you produce with your own inventory of your
machines, one line per project:

```json
{"id": "my-app", "host": "laptop", "path": "/home/me/src/my-app", "origin": "own",
 "canonical": true, "rag": "yes", "secrets": []}
```

`origin` is one of `own`, `own-fork`, `client`, `learning`, `upstream`, `data`,
`unknown`; `rag` is `yes`, `private` or `no`. Field names are read tolerantly
(`use.rag` or `rag`; `class` or `origin`; `secrets` or `secret_findings`). A
`rag.yaml` source with `manifest:` takes its roots from that file:

* `select: "yes"` takes projects marked `rag: yes` (a shareable source);
  `select: private` takes `rag: private` (make the source `private: true`);
* only canonical copies; duplicates are skipped;
* files with a secret finding are never read;
* `own-fork`: only the files you changed are indexed (asked from git);
* a project on another host is read from a **local read-only copy** mapped by
  `host_roots` (`{laptop: [{from: /path/there, to: /local/mirror}]}`), never
  from a network mount; unmapped projects are skipped and counted.
  `llm-gate-rag archive-plan --host laptop` prints what such a copy would
  hold; making the copy is up to you.

### 2.4 System snapshot (`collect: system`)

`llm-gate-rag collect` (and every `index` run of such a source) writes short,
redacted Markdown files into the source's first path: failed systemd units,
the user units you list in `units:`, a counted summary of the last day's journal
errors, k3s pods, disks, memory, NVIDIA GPUs, and the newest report of each
`report_dirs` entry (a path, or `{path, pattern, title}` where `path` may be
a list of folders searched together and `title` replaces the section heading).
Report directories below a `private_dirs` entry are never included; an entry
with `*`, `?` or `[` is a pattern matched against the folder and each of its
parents (e.g. `"*/assistant/*/learning"`). Every command is best-effort; a
missing tool leaves its section out. The headings are Polish.

### 2.5 Learning from use and tuning

* `search.log_usage: true` writes one metadata-only line per search to
  `<rag>/usage/<day>.jsonl`: time, caller, a salted hash and the length of the
  question, filters, and the offered chunk ids with rank and scores. Never the
  question or passage text.
* `llm-gate-rag tune` measures MRR@10 and hit@5 over the test questions in
  `<rag>/eval/questions.jsonl` for a small grid of fusion weights; the best is
  kept in `<rag>/tuning.json` only if it beats the current setting, with a
  cosine floor that passes 90 % of correct hits (within fixed bounds).
  When any question cannot be embedded (no worker answered), the tuning is
  skipped and the stored weights stay: `note` says why, `without_vector` how
  many questions had none, and the command ends with 75 ("not now"). The nightly
  loop then tries again the next night ([LOOP.md](LOOP.md) §1).
  Questions come from `llm_gate.knowledge.tuning.sample_test_chunks` +
  `save_questions` (a model writes a question per sampled shareable chunk) or
  from `llm-gate-rag code-eval --rebuild` (built locally from doc comments).

## 3. Compute pool

Embedding workers are `embed` resources in `mesh.yaml` (any `kind: ollama`
server with `bge-m3`), each with a `when` policy:

| `when` | Meaning |
|---|---|
| `always` | usable any time (e.g. a GPU or iGPU reserved for this work) |
| `idle` | any time the GPU is not busy with something else: a game (GameMode), a foreign process holding ≥ 12 GiB, or ≥ 20 % load with no Ollama on it. Our own embedding load never counts as busy |
| `night` | inside the `embed.night` window (default 23–07) **and** idle |
| `reachable` | whenever a 1.5 s health probe answers (a laptop that sleeps and travels); cached 60 s |

**`idle` and `night` are for this machine's workers only.** They ask the local
`nvidia-smi` and GameMode; Ollama cannot tell another machine's caller whether a
game runs there. A worker with one of them on another machine is therefore never
used, and `llm-gate health` warns about it: give it `reachable` or `always`, or run
the index on that machine. "This machine" is the node in `self:` (or
`LLM_GATE_NODE`); without either, a worker is here when it is marked `local: true` or
its URL is an address of this machine.

A worker's `fallback_urls` are tried in order when `url` doesn't answer (a
direct cable first, then a VPN address); the choice is re-checked every minute
(`llm-gate-rag status` shows the URL in use). A question's embedding prefers an
`always` worker; bulk embedding is spread over **all** allowed workers at once
(work-stealing threads; a failed batch moves to another worker). A machine
joins with one mesh entry (bulk work re-checks a shared GPU every few seconds:
when a game starts, the current batch ends and the rest waits for another worker
or the next run):

```yaml
  newnode:
    host: 192.0.2.30
    resources:
      embed:
        newnode-bge-m3: { kind: ollama, url: "http://192.0.2.30:11434", model: bge-m3, when: reachable }
```

## 4. Using it

```sh
llm-gate-rag plan                          # files/chunks per source (dry run)
llm-gate-rag index [--source dev] [--refresh hourly] [--until 07:00]
llm-gate-rag search "jak działa bramka" [--no-private] [--json] \
           [--project my-app] [--lang python] [--path 'src/*'] [--kind commit]
llm-gate-rag status                        # sizes + which workers are allowed now
llm-gate-rag collect                       # system snapshot only
llm-gate-rag code-eval [--rebuild]         # local code retrieval test (recall@5, MRR@10)
llm-gate-rag tune                          # re-weigh the search on the test questions
llm-gate-rag archive-plan --host laptop    # what a read-only copy of a host's projects holds
```

Run `index --refresh hourly` and a nightly `index` from cron or systemd
timers; the `--until HH:MM` flag stops a night run cleanly.

Over HTTP (Bearer `LLM_GATE_TOKEN`):

```sh
curl -s http://127.0.0.1:18100/v1/rag/search -H "Authorization: Bearer $T" \
  -d '{"query": "certificate rotation", "top_k": 5, "project": "my-app"}'
```

Private sources are returned only with `"include_private": true`, and never to a named
client, which needs the door `rag` for this ([CLIENTS.md](CLIENTS.md)).

**The project of a folder.** A program that works in a folder and does not know what its
project is called here sends `"project_path": "/path/of/the/folder"` instead of
`project`. The gate looks for the indexed project whose own folder is that one or the
nearest above it: by `project_from` (§2.1), a top-level folder of a root (`children`),
or the root itself (`root`, `manifest`). When two sources give one folder two names,
each name that has passages is searched. `"project_name"` (optional) is for a caller on
another machine: when the path gives nothing, the one project with that name (upper and
lower case alike) is taken. The answer then has `"scope"`: the projects searched, or
`[]` when none is known or it has no passage this caller may see, and everything was
searched. The filter is the project's name, so two projects with one name are searched
together. The coding agent's `search_knowledge` works this way
([CODING-AGENT.md](CODING-AGENT.md) §2); the MCP tool of the same name (§4.1) searches
everything unless `project` is given.

Each passage has `node`, the name of this machine (`self:` in `mesh.yaml`, else `local`).
Other nodes can be searched too, see §5.

### 4.1 In an IDE or agent

| Door | For | Auth | Private sources |
|------|-----|------|-----------------|
| MCP `http://<gate>:18100/mcp` | Claude Code, JetBrains agents, any MCP client | Bearer token | **never** (results go into a cloud agent's context) |
| OpenAI `http://<gate>:18100/v1`, model `gate-rag` | any OpenAI-compatible client | API key = token | local-only rule (§1) |
| Ollama `http://<gate>:11500`, model `gate-rag` | any Ollama client | none | only for `gateway.ollama.private_from` callers |

MCP tools: `search_knowledge(query, top_k?, sources?, project?, language?, path?,
kind?, peers?)` and `knowledge_status()`. Claude Code:
`claude mcp add --transport http knowledge http://<gate>:18100/mcp --header "Authorization: Bearer <T>"`.

The RAG model answers on the `code` chain with up to 8 passages (8000
characters) retrieved for the **last 1500 characters** of the message (IDEs
put files first and the question last).

### 4.2 Coding models (`gateway.code_models`)

A coding agent (tool calls, long sessions) needs its request to reach the model
as it was sent, so code models are served on a second path
(`gateway/passthrough.py`):

- **Untouched**: `tools`, `tool_choice`, tool-call and tool-result messages,
  sampling fields, `stream_options`; the answer's `tool_calls`,
  `reasoning_content`, `usage` and every SSE line come back byte for byte. Only
  `model` becomes the upstream's alias, and `x_rag` is dropped. A stream is
  relayed line by line; a client that disconnects closes the upstream
  connection, which stops generation. One exception: for a named client
  ([CLIENTS.md](CLIENTS.md)) a streamed request always asks for the usage, and the
  chunk with it is left out unless the client asked too. `stream` must be a boolean or
  `null`; anything else is a 400 for every caller.
- **Upstreams**: mesh `llm` resources of `kind: openai`, or `kind: gate` for another
  gateway ([CLIENTS.md](CLIENTS.md) §5), in the model's order,
  each with `url` and `fallback_urls`. A `cloud: true` resource is refused. With
  `cloud_fallback: true`, Claude may answer after the last of them
  ([PRIVACY.md](PRIVACY.md) §2): tools and streaming work; a forced `tool_choice`
  or an image is refused (503); sampling fields and reasoning are not passed on.
  The header `X-LLM-Gate-Cost-USD` gives the price of a non-streamed answer.
- **Failover only before the first byte**: a refused or timed-out connection
  (`connect_timeout_s` 3), an HTTP 404/408/429/5xx, or a stream that ends
  before its first line moves on. A URL whose connection failed is skipped for
  `down_ttl_s` (30 s). Once the client has a byte, a break becomes an SSE
  `error` event; it is never re-asked elsewhere. There is no separate probe: a
  socket-activated model server accepts the connection and answers once it has
  loaded (`first_byte_timeout_s` 600).
- **Context size**: `GET /v1/models` gives a coding model a `context_length`, in tokens, when it is
  known: that of the server that answered for it last. It is the resource's `context_tokens` in
  `mesh.yaml`, else what the server says: `n_ctx` in `/props` of a llama-server (of one slot),
  `max_model_len` in `/v1/models` of vLLM. The gateway asks a server only after it has answered a
  request, beside it and at most every 10 minutes, so a list of the models wakes no machine and
  loads no model. Without `context_tokens` the field is missing before the first answer after a start,
  for another gateway, and for a server that says nothing (any more). With it, it is there from the start.
  A size below 1 024 or above 10 000 000 counts as not said.
- **RAG is opt-in**: the model name `<model>+rag`, the request field
  `x_rag: true`, or `rag: first` in the model's config. Passages are appended
  to the **first** user message and remembered for the session (12 h, sliding),
  so every turn sends the same bytes and the model server's prompt cache keeps
  its prefix. Measured on one llama-server, 3 turns, 12 passages (≈ 515 tokens):

  | Injection | turn 1 computed | turn 2 computed | turn 3 computed |
  |-----------|-----------------|-----------------|-----------------|
  | none | 749 | 25 | 22 |
  | first message (this design) | 1264 | 25 | 22 |
  | latest message each turn (naive) | 1263 | 549 | 547 |

- **Privacy**: private passages are added only when the model has
  `rag_private: true` **and** the caller is in `gateway.private_from`.
- **No shared locks** with the conversation path. Response headers
  `X-LLM-Gate-Upstream` and `X-LLM-Gate-Passages` say who answered
  (a named client gets only the second).
- Logged per request: client, model, upstream, status, prompt / completion /
  cached tokens, time to first byte, duration, passages, failovers. Never text.

### 4.3 Anthropic protocol (`gateway.anthropic`)

`POST /v1/messages` and `POST /v1/messages/count_tokens` put the same coding
models behind the Anthropic Messages API, for Claude Code and other
Anthropic-protocol clients (`gateway/anthropic.py`). A request is translated to
OpenAI chat-completions and sent down the path of §4.2 (same upstreams,
failover, RAG opt-in, cancellation); the answer comes back as Anthropic content
blocks, or as the full event sequence when streamed (`message_start`,
`content_block_start/delta/stop` with `text_delta`, `thinking_delta` +
`signature_delta`, `input_json_delta`, `message_delta` with `stop_reason` and
usage, `message_stop`). Errors use Anthropic's shape
(`{"type":"error","error":{...},"request_id":...}`); a break after the first
byte becomes an in-stream `error` event. A request with an empty list
(`"messages": []`), as Claude Code's probes send, gets the usual 400 but is
logged at debug level only.

- **Local models.** `gateway.anthropic.models` maps a requested name (exact, or
  a glob such as `"claude-opus-*"`) to a served code model; a code model's own
  name always works; anything else is a 404 that lists the valid names. Targets
  can only be code models, whose upstreams can't be cloud services; Anthropic's
  cloud is reached only through a code model's `cloud_fallback` (§4.2). The
  shipped default maps nothing.
- **Auth**: the gateway token, as `x-api-key` or `Authorization: Bearer`. The
  `?beta=true` query that some clients add is ignored.
- **Translated**: `system` (string or blocks), `system` messages in the middle
  of a conversation (sent as wrapped user text, because some chat templates
  allow a system turn only first), `tool_use` / `tool_result` (with
  `is_error`), `tool_choice` (`auto` / `any` / `tool` / `none`,
  `disable_parallel_tool_use`), `stop_sequences`, `temperature` / `top_p` /
  `top_k`, `output_config.format` (JSON schema), `thinking.type: disabled`.
- **Dropped**: `cache_control`, `metadata`, `context_management`, effort,
  server tools and `defer_loading` tools. Images and binary documents become a
  one-line note (the local models read text only). `max_tokens` is clamped to
  `max_tokens_cap` (32768).
- **Thinking**: the upstream's `reasoning_content` becomes a `thinking` block.
  With `display: omitted` the text is hidden but carried in the block's opaque
  `signature` (`llm-gate:` + base64), so the next turn gives the model its own
  reasoning back. A custom stop sequence is reported as `end_turn`
  (llama-server does not say which stop matched).
- **Usage**: `input_tokens` = prompt − cached, `cache_read_input_tokens` = the
  server's cached tokens, `output_tokens` = completion tokens.
  `count_tokens` is an estimate (characters / 4) and calls no upstream.

**Claude Code caveat.** Claude Code's own documentation does not support
pointing it at non-Claude models through a gateway. It works in practice, but
treat it as a convenience that a Claude Code update may break. The door was
checked with Claude Code 2.1.357 on a three-file task. The simple way is
`llm-gate code --claude` ([CLAUDE-CODE.md](CLAUDE-CODE.md)): it finds the gate,
checks the door's model mapping and starts `claude` with
`ANTHROPIC_BASE_URL=http://<gate>:18100` and the gateway token as
`ANTHROPIC_AUTH_TOKEN`, for that one child process only (paid keys removed
from its environment). By hand, `ANTHROPIC_AUTH_TOKEN=<gateway token>` (or
`ANTHROPIC_API_KEY`; the door accepts both headers) with the same base URL.

## 5. Search across nodes

Each node has its own index. With `peers` in `rag.yaml`, a search here asks other gateways too:

```yaml
peers: [laptop-gate]        # `kind: gate` resources of mesh.yaml (CLIENTS.md §5)
peer_search: { timeout_s: 2.0, max_hits: 3 }
```

The other side needs nothing but a client of kind `peer` with the door `rag` for this gateway.
Peers are searched for `POST /v1/rag/search` and the MCP tool `search_knowledge`, not for the passages
that the gateway itself adds to a question for a model.

**What happens.** After the local search all peers are asked at once, for at most `timeout_s`
together. They get the question, `top_k` and the filters `language`, `kind` and `path`. They
do not get a folder or the names in `project` and `sources`: those are yours, so this gateway
asks for more passages (50) and picks by the names itself. A search that came from a peer is
answered from the local index alone.

**How they are merged.** By rank, not by score: the best passage here, the best one of the
peers, the second one here, and so on; several peers take turns. Scores of two indexes cannot
be compared, and a peer could claim any number. At most `max_hits` are from peers, and at most
half of `top_k` as long as anything was found here (with `top_k: 1` none). The same text
counts once, and the local copy is kept. `data` is in this order; `score` is what each node said.

**What the answer says:**

| Field | |
|---|---|
| `data[].node` | the node that the passage is from; `remote: true` when it is another one |
| `nodes` | the nodes that answered, this one first |
| `peers` | per peer `name` (in `mesh.yaml`), `node`, `status` and `hits` (the passages it gave, before merging). `[]` = none was asked |

`status` is `ok`, `timeout`, `refused` (400, 401, 403, 429) or `error`. A peer that failed is never an error
for the caller; it is not asked for 30 seconds then, and has the same status meanwhile. The
MCP tool says in its first line which nodes were searched. Without `peers` there are
neither `nodes` nor `peers`.

**When a peer is asked.** Two things are needed. First, somebody says that the question is not
private:

* the caller, with `"peers": true`; or
* the class of what it is about: every project in `project`, and the folder in `project_path`,
  is `shareable` ([CASCADE.md](CASCADE.md) §4), also what lies inside. `unknown` and `unmarked`
  are not enough, and `cascade.privacy.allow_cloud` does not count here. A folder of another
  machine has no class here, so it needs `"peers": true`.

**A search that names no project and does not say `"peers": true` stays here.** For the MCP tool
the default is `false` as well.

Second, nothing says that it is private. Each of these keeps it here, also against `"peers": true`:

* it asks for `include_private`, whether the token may have it or not;
* it is about a private source, or a project with a private passage here;
* its folder, or that of its project, is in a private source or has one inside;
* the class of the folder or a project is `private`, `client` or one of
  `cascade.privacy.local_only`, or cannot be read; also when a project inside is of such a class;
* the `path` filter is absolute (`/…`, `~`, `C:`), holds your home folder, or matches anything in
  a private source, in whatever project (so a wide one, `*.md` or `src/`, often does);
* the question or a filter holds something that looks like a secret;
* it quotes an answer made from private passages;
* the caller says so: `"peers": false`, or an `X-LLM-Gate-Cloud` header other than `allow`
  (`allow` alone does not send a search: it is a word about models);
* the caller is a client without `peers: true` in its entry ([CLIENTS.md](CLIENTS.md) §5).

The folder and each project are judged by themselves, with all that this node knows, also what
the caller may not see. This holds whether the peer is marked `private: true` or not.

**What a peer gets from here** has no absolute path: `path` is the place in the project (or in
the source), and `source` is the name you gave it in `rag.yaml`. Its `path` filter is held
against that alone, and a `project_path` it sends is ignored.

**Passages of another node are foreign text.** The gateway takes only those marked shareable,
checks each field, redacts what looks like a secret and removes control, direction and
invisible characters. The MCP tool puts them between marks with a random word that is new for each
answer, so a passage cannot end itself and pass for one of yours.

**The coding agent** says `"peers": true` only with `knowledge.include_private: false`, in a project
that Claude may see ([PRIVACY.md](PRIVACY.md) §2), and while its session has read nothing private
or from outside the project through a file or command. By default it includes private passages, so **no peer is asked**.
It shows the node of such a passage, puts it between marks as it does with web text, and keeps
no note by itself afterwards ([MEMORY.md](MEMORY.md)).

<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Clients: a token for each machine or person

`LLM_GATE_TOKEN` opens everything, and `LLM_GATE_TOKEN_SHAREABLE` everything but private
passages. For another machine, a person you lend a model to, or a program that you trust
less than yourself, make a **client**: a token of its own that opens only what you list,
as much per day as you say, until you revoke it. The two tokens of yours work as before.

## 1. Make one

```sh
llm-gate clients add tablet --models gate-chat 'gate-code*' --daily-requests 500
```

The token is printed **once**, on the first line. Only its SHA-256 is written, to
`~/.config/llm-gate/clients.yaml` (mode 600), so a lost token cannot be shown again:
remove the client and add it anew.

| Option | Default | |
|---|---|---|
| `--models M…` | none | served names or globs (`gate-code*`). Without one the client can use no model |
| `--doors D…` | `chat messages` | what it may call, see §2 |
| `--daily-requests N`, `--daily-tokens N` | 0 = unlimited | per local day, see §3 |
| `--notices-per-hour N` | 4 | notices and questions together, at most 60; 0 = none. For the doors `notify` and `ask`, see §2 |
| `--from CIDR…` | anywhere | addresses or networks, on top of `gateway.allow_from` |
| `--expires DATE` | never | the last day it works |
| `--kind client\|peer` | `client` | `peer` = another gateway. Only stored and shown for now |

| Command | |
|---|---|
| `llm-gate clients [list] [--json]` | who there is and what each may do; never a hash |
| `llm-gate clients revoke NAME` | refused from its next request on; the entry stays (`disabled: true`) |
| `llm-gate clients remove NAME` | takes the entry out; its past use stays in the ledger |
| `llm-gate clients usage [NAME] [--days N] [--json]` | per day: requests, tokens, last use, refusals by reason; N at most 400 |

Run them on the gateway's machine, as its user and with its settings (`LLM_GATE_CONFIG_ROOT`,
`LLM_GATE_STATE_DIR`), or they look at other files.

**The gateway takes a change at the next request**, without a restart, also one made by hand
in an editor. An answer that is being streamed goes on to its end. While the file cannot be
used (a wrong key, not YAML, not readable, a client with one of your own tokens), **no** client
token is accepted and the log says why; your own tokens still work. The gateway does not *start*
with such a file. The message names the client and the key, never a value that may be a token.

The file, for changes by hand (the commands write it anew and drop comments):

```yaml
clients:
  tablet:
    token_sha256: "…"          # 64 hex digits
    models: [gate-chat, "gate-code*"]
    doors: [chat, messages]
    from: [192.168.1.0/24]
    daily_requests: 500
    daily_tokens: 2000000
    notices_per_hour: 4
    expires: 2030-12-31
    disabled: false
```

It is layered like every configuration file ([CONFIGURATION.md](CONFIGURATION.md) §1): an
entry in `/etc/llm-gate/clients.yaml` counts too, and yours wins key by key. An unknown key is
an error. For a token of your own making use at least 32 random characters: the hash of a
guessable word can be guessed.

## 2. The doors

| Door | Opens |
|---|---|
| `chat` | `POST /v1/chat/completions`: conversation and coding models |
| `messages` | `POST /v1/messages` and `/count_tokens`: coding models over the Anthropic protocol. A requested name counts as the model it is mapped to; one mapped to `NAME+rag` as `NAME`, without passages, for a client without the door `rag` |
| `rag` | `POST /v1/rag/search`, and shareable passages in the answers of the models (`gate-rag`, `NAME+rag`, `x_rag`) |
| `notify` | `POST /v1/notify`, see below |
| `ask` | `POST /v1/ask`, and the answers to the client's **own** questions, see below |
| `mcp` | `POST /mcp`, with the tools of its other doors: `search_knowledge` and `knowledge_status` with `rag`, `notify_owner` with `notify`, `ask_owner` and `owner_answer` with `ask` |

`GET /v1/models` is open to every client and lists only its models. There is no embeddings
door, because the gateway serves no embeddings. A route that belongs to no door is refused.

Without `rag` a client gets nothing from the knowledge base: a model answers it without
passages, whatever it asks for (`x_rag`, a model with `rag: first`), and the names `NAME+rag` are
not among its models.

**Notices and questions** of a client come after yours:

* what is said aloud begins with its name ("Client tablet: …");
* the priority is `normal` at most, so quiet hours hold its notices, and a question asked in them
  is not said aloud;
* it has `notices_per_hour` of its own, for both together. They do not count against
  `rate.max_per_hour`, which is yours. One notice too many is `dropped`, a question gets 429;
* it has one open question at a time, for at most 300 seconds. A voice assistant gets the
  questions of your own agents first.

**What a client never gets**, whatever is listed:

* a private passage. With `rag` it sees what the shareable token sees;
* a tool that runs commands or reads files on the gateway's machine (`local_generate`,
  `local_fix`, `local_prepare`);
* a paid model. The cloud backends of a chain are skipped, `cloud_fallback` and
  `gateway.cloud_models` are closed, and `X-LLM-Gate-Cloud` is ignored. There is no key to
  change that;
* the name or address of a model server from the gateway: no `X-LLM-Gate-Upstream`, no `x_engine`,
  and when none answers only `no model server answered`. The log has the details. What a model
  server writes into its own answer (its `model` field, the text of an error) goes through.

A model with `private_weights` can recite what it was tuned on. It is a model like any other
here: a glob such as `*` includes it. List names if you have one.

## 3. Limits and refusals

| Answer | When | Word in the ledger |
|---|---|---|
| 401 | revoked, or after its last day | `disabled`, `expired` |
| 403 | another address than `from` | `from` |
| 403 | a door it does not have | `door` |
| 404 | a route that belongs to no door | `door` |
| 403 | a model it does not have; the answer names those it has | `model` |
| 429 with `Retry-After` (seconds to the next local midnight) | a daily limit is reached | `limit` |
| 503 | it has a daily limit and the ledger cannot be read or written | – |

An MCP tool it may not use is an MCP error with status 200 (`tool`).

Every `POST` that gets past the rows above the 429 counts as a request, `count_tokens` and each
MCP message too, also when the model then fails. Requests at the same time cannot pass
`daily_requests` together.

**Tokens** are those that the model server reports, prompt and completion, cached ones
included: an agent sends its whole conversation again at every step. The gateway asks the
server of a stream for its usage also when the client did not.

**What is not reported is estimated**: the prompt as a third of the characters of the request,
the answer as a third of the characters that the model wrote, or one token for each chunk of a
stream if that is more. This is so for the conversation models (`gate-chat`, `gate-rag`), which
report nothing to the gateway, and for a stream that the client leaves early or that breaks off.
`clients usage` says how many answers were estimated (`estimated` in the ledger). The estimate
leaves out passages of the knowledge base that the gateway added. `--daily-requests` is exact.

With `daily_tokens`, the estimated prompt is set aside in the same step that checks the limit
(`reserved` in the ledger) and replaced by the real number at the end. So requests at the same
time see each other's prompts, but not what is still being generated: they can go beyond the limit
by their answers, and the last request that is let in may go beyond it as a whole. What was set
aside for an answer that a stop of the gateway cut off stays counted for that day.

`stream` must be `true` or `false` (or `null`, or left out); anything else is a 400, for your own
tokens too, because model servers read it in different ways.

The ledger is `<state>/gateway/clients/<day>.json` (mode 600, kept 400 days): numbers, times and
refusals per client, no text and no address. A request and its tokens belong to the day it began.

## 4. Use it from another machine

The gateway listens on this machine only until `gateway.listen` names another address
([OPERATIONS.md](OPERATIONS.md) §3). Then, on the other machine:

```sh
export LLM_GATE_URL=http://gpu-box:18100
export LLM_GATE_TOKEN=lgc_…            # the client's token
curl -s $LLM_GATE_URL/v1/models -H "Authorization: Bearer $LLM_GATE_TOKEN"
```

* **`llm-gate code` and `llm-gate do`** read the same two variables; in a file, use
  `agent.yaml token_file` and `gate_urls`. They work on the files of the machine they run on;
  only the model is remote. They need the door `chat` and their models (`gate-code-fast` and
  `gate-code` unless you changed them): `--models 'gate-code*'`. Their `search_knowledge` needs
  `rag`, and the notice of `llm-gate job` through the gate `notify`.
* **`llm-gate code --claude`** and other Anthropic clients need the door `messages`; the token
  goes as `x-api-key` or as `Bearer`.
* **Any OpenAI client**: base URL `http://gpu-box:18100/v1`, API key = the token.

## 5. What it does not protect against

* **A token is a password.** Whoever has it is the client. `from` helps against a token that
  leaks, not against one used on the right machine.
* **Traffic is plain HTTP**: the token and the texts can be read on the way. Between machines
  use a VPN, a direct cable or a TLS proxy. Behind a proxy on the gateway's machine every
  caller comes from `127.0.0.1`, so `from` cannot tell them apart
  ([OPERATIONS.md](OPERATIONS.md) §3).
* **The Ollama port has no token**, so none of this holds there: no revoking, no limit, no list
  of models. Whoever reaches it uses the conversation models, paid ones included. It is off by
  default. When it is on and there are clients, `clients add`, `clients list` and
  `llm-gate health` warn. Keep it off, or let `gateway.allow_from` keep the clients' machines out
  (that closes both ports to them).
* **No fair share.** The limits are per day. A client can still keep the GPU busy, and its
  requests count as a person's: background jobs make way for them ([SLOTS.md](SLOTS.md)).
* You can read what a client asked only where the model servers log it. The gateway's log has
  the client's name, address, model and numbers; no hash and no text of a conversation. A name that
  the client sent (a model, a route) is cut to one short printable line, and in it what looks like
  a token is masked. A token without a known form (one you made yourself) is not recognised there.

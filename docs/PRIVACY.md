# Privacy rules

llm-gate is built for one owner who wants cloud models for some questions and
local models for everything personal. These are the rules the code enforces.

## 1. Defaults

* Out of the box every routing chain is local (`ollama-11b`, then the
  in-process model). No cloud backend is called until you name one in
  `routing.tasks` **and** give it a key.
* The knowledge base, notices and the Ollama port are off until switched on.
* llm-gate sends no telemetry. Logs hold metadata (client, model, engine,
  timings, token counts, passage counts), never question or answer text.

## 2. Private and shareable knowledge

Every knowledge source is either shareable or private (`private: true`).

| Door | Shareable passages | Private passages |
|---|---|---|
| Conversation and RAG models (`/v1/chat/completions`), local backend | yes | yes |
| Same, cloud backend (`claude`, `gpt-5.5`, anything `cloud: true`) | yes | **never** — if a private passage ranks first, the cloud backends of the chain are skipped and a local one answers |
| Coding models (pass-through) | when RAG is on | only if the model has `rag_private: true` **and** the caller is in `gateway.private_from` |
| `POST /v1/rag/search` (token) | yes | only with `"include_private": true` |
| MCP `search_knowledge` (token) | yes | **never** (its results go into a cloud agent's context) |
| Ollama port (no token) | yes | only for callers in `gateway.ollama.private_from` |
| Spend ledger, usage log | — | no text at all: model, tokens, cost; salted question hashes and chunk ids |

Secrets are excluded from indexing by path and redacted by pattern before
storage ([KNOWLEDGE.md](KNOWLEDGE.md) §1). Notices are redacted before they are
stored or spoken.

## 3. Network

* The gateway listens on `127.0.0.1` unless you add addresses to
  `gateway.listen`. `allow_from` limits who may connect on every port.
* Every route on the main port needs the bearer token. The
  gateway refuses to start without `LLM_GATE_TOKEN`.
* The Ollama port has no token (Ollama clients can't send one); keep it on
  addresses only your machines reach and use `allow_from`.
* Coding-model upstreams marked `cloud: true` are refused: the pass-through
  path only reaches your own model servers.

## 4. Money

With a `budget` block, every Claude call is checked before it is made and
recorded after; when the allowance is spent the chain moves on to the next
(local) backend instead of failing. IDE use (`purpose: ide`) has its own daily
cap so it cannot eat the conversation budget.

## 5. What you still decide

* Which sources are shareable. A shareable source may end up in a prompt sent
  to Anthropic or OpenAI.
* Who reaches the listen addresses. A token in an IDE config is a password to
  your shareable knowledge and your paid API key.
* What a watcher does with notices. They may be spoken aloud in a room.

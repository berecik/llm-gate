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
storage ([KNOWLEDGE.md](KNOWLEDGE.md) §1), and again when a passage is read, so
a newer pattern also covers what was stored before it. Notices are redacted
before they are stored or spoken.

What else holds:

* **The configuration of today counts**, not that of the day a file was
  indexed: a source switched to `private: true` is private from the next
  request (after the gateway restarted with it), and a source that is disabled
  or gone from `rag.yaml` answers nothing even before it is dropped.
* **An answer made from private passages stays private in the next turn.** The
  client sends it back as history; the gateway recognises it (by hashes of the
  answer and its sentences, kept in memory only) and uses local models for that
  conversation. Limits: a restart forgets it, a sentence under 24 letters is not
  recognised, and neither is text the client re-worded or the user retyped. The
  coding models (always local) and other gateways are not part of this.
* **A private project's code stays away from Claude in the cascade, the ladder
  and `llm-gate new`.** The class comes from `cascade.privacy.projects`, else
  from the manifest and the choice made in `llm-gate new`. `private` or `client`
  in the project's own `.llm-gate/project.yaml` holds over those two, also after
  the project was moved or cloned; a file that cannot be read counts as
  `private`, and `shareable` there grants nothing
  ([CASCADE.md](CASCADE.md) §4).
* **MCP hides private sources completely**: `knowledge_status` does not name them.
* **Passages are data.** An indexed file may contain text that looks like an
  instruction. Models are told not to follow it, which lowers the risk but does
  not remove it. What limits the damage is structural: a cloud model is never
  given private passages, and the gateway itself runs no tools. An agent that
  runs commands needs its own permission rules.

## 3. Network

* The gateway listens on `127.0.0.1` unless you add addresses to
  `gateway.listen`. `allow_from` limits who may connect on every port.
* Every route on the main port needs the bearer token. The
  gateway refuses to start without `LLM_GATE_TOKEN`. Refused requests are logged
  (address and path, never the token).
* **Two kinds of token.** `LLM_GATE_TOKEN` can ask for private passages
  (`include_private`). `LLM_GATE_TOKEN_SHAREABLE` (optional) opens the same
  routes but never yields a private passage: give it to cloud agents, to IDEs
  whose model is a cloud one, and to machines that may be lost or stolen.
* **Rotation** without a flag day: put the old value in
  `LLM_GATE_TOKEN_PREVIOUS`, the new one in `LLM_GATE_TOKEN`, restart. Both work;
  the log says which address "still uses the previous token". When that line
  stops appearing, remove the previous one and restart.
* The Ollama port has no token (Ollama clients can't send one); keep it on
  addresses only your machines reach and use `allow_from`. Because a browser on
  one of those machines can be made to call it, requests from web pages are
  refused: a foreign `Origin`, or a `Host` that is a public DNS name (DNS
  rebinding). `gateway.ollama.allow_hosts` lists names of your own that need it.
* Coding-model upstreams marked `cloud: true` are refused: the pass-through
  path only reaches your own model servers.

## 4. Money

With a `budget` block, the most a Claude call can cost (its input plus
`max_tokens`) is **reserved** before it is made and replaced by the real cost
after it, so calls running at the same time cannot pass a cap together. Streams
that break off or that the client leaves are recorded with an estimate of what
was generated. If the ledger cannot be written, Claude is not called. OpenAI
calls are recorded (tokens, no price) but **not capped**: remove `gpt-5.5` from a
chain to stop them. When the allowance is spent the chain moves on to the next
(local) backend instead of failing. IDE use (`purpose: ide`) has its own daily
cap so it cannot eat the conversation budget.

## 5. What you still decide

* Which sources are shareable. A shareable source may end up in a prompt sent
  to Anthropic or OpenAI.
* Who reaches the listen addresses. A token in an IDE config is a password to
  your shareable knowledge and your paid API key.
* What a watcher does with notices. They may be spoken aloud in a room.

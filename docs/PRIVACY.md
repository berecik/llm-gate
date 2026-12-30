# Privacy rules

llm-gate is built for one owner who wants cloud models for some questions and
local models for everything personal. These are the rules the code enforces.

## 1. Defaults

* Out of the box every routing chain is local (`ollama-11b`, then the
  in-process model). No cloud backend is called until you name one in
  `routing.tasks` **and** give it a key.
* The knowledge base, notices and the Ollama port are off until switched on.
* llm-gate sends no telemetry. Logs hold metadata (client, model, engine,
  timings, token counts, passage counts), never question or answer text. A name that a caller
  sent is logged as one short printable line, with what looks like a token masked. When a
  model server refuses a request, the log has its status only: an error message can quote the
  request. A caller with your own token also reads which known error it was ("exceeds the
  available context size", "failed to parse input"), in fixed words and nothing around them.
  The reason that another gateway gives goes to that caller as it is, and not into the log.

## 2. Private and shareable knowledge

Every knowledge source is either shareable or private (`private: true`).

| Door | Shareable passages | Private passages |
|---|---|---|
| Conversation and RAG models (`/v1/chat/completions`), local backend | yes | yes |
| Same, cloud backend (`claude`, `gpt-5.5`, anything `cloud: true`) | yes | **never** — if a private passage ranks first, the cloud backends of the chain are skipped and a local one answers |
| Coding models (pass-through) | when RAG is on | only if the model has `rag_private: true` **and** the caller is in `gateway.private_from` |
| `POST /v1/rag/search` (token) | yes | only with `"include_private": true` |
| MCP `search_knowledge` (token) | yes | **never** (its results go into a cloud agent's context) |
| Coding models answered by Claude (`cloud_fallback`, `gateway.cloud_models`) | when RAG is on | **never**: see "The cloud fallback" below |
| Message Batches (`/v1/messages/batches`, off by default) | never added | **never**: see "A batch" below |
| Any door, with the token of a named client ([CLIENTS.md](CLIENTS.md)) | only with its door `rag` | **never** |
| Another gateway that asks (kind `peer`) | only with its door `rag` | **never**, whatever it asks for |
| Ollama port (no token) | yes | only for callers in `gateway.ollama.private_from` |
| Spend ledger, usage log | — | no text at all: model, tokens, cost; salted question hashes and chunk ids |

Secrets are excluded from indexing by path and redacted by pattern before
storage ([KNOWLEDGE.md](KNOWLEDGE.md) §1), and again when a passage is read, so
a newer pattern also covers what was stored before it. Notices are redacted
before they are stored or spoken, also after a model has worded them.

**What counts as `name = value` with a secret.** The name contains `TOKEN`, `SECRET`, `PASSWORD`,
`PASSWD`, `API_KEY`, `PRIVATE_KEY`, `ACCESS_KEY`, `AUTH`, `HASH` or `CREDENTIAL`, in any case and also
inside a word (`PGPASSWORD`, `authpw`). Only a few words that contain one by chance do not count:
`author`, `authority`, `authorized`, `hashlib`, `hashmap`, `tokenizer`, `secretary` and their like;
`authorization` does. The value, of six characters or more, is taken out, also when it could be
a name in a program (`password = my_dog`, `token = default_token`). It stays only when it is

* `None`, `null`, `true`, `string`, `str`, `SecretStr` and a few more, or a type like `Option<String>`
  after a `:`;
* a call or an index that is empty, has a plain name in it or goes on with a quote (`get_token()`,
  `f(user)`, `os.environ["X"]`);
* an attribute of `self`, `this`, `request`, `settings`, `config`, `os`, `process`, `env`, `props`, `user`,
  `session` and a few more (`request.user`);
* a bare name as an argument of a call on the same line (`f(token=caller)`), or alone on an indented
  line when it repeats the name (`password=password,`);
* the rest of a comparison (`==`).

**What is not taken out**, unless it has the known shape of a token: a password that has one of
these forms (`connect(password=Sunshine)`); a value between single quotes (`password = 'correcthorse'`)
or with a prefix (`b"…"`); an assignment with a type or another sign (`secret: &str = "…"`,
`password := "…"`); a value shorter than six characters; what follows a space, comma or semicolon
in a value; and a secret whose name does not say so. Redaction lowers the risk; it is no
permission to read a file that holds secrets.

What else holds:

* **The configuration of today counts**, not that of the day a file was
  indexed: a source switched to `private: true` is private from the next
  request (after the gateway restarted with it), and a source that is disabled
  or gone from `rag.yaml` answers nothing even before it is dropped.
* **An answer made from private passages stays private in the next turn.** The
  client sends it back as history; the gateway recognises it (by hashes of the
  answer and its sentences, kept in memory only) and uses local models for that
  conversation, also when a person quotes it in a new one. Limits: a restart
  forgets it, a sentence under 24 letters is not recognised, and neither is text
  that was re-worded. An answer that a coding model made from private passages
  counts for the coding models only (code repeats whole lines everywhere); one by a
  model with `private_weights` counts for every model. Another gateway does not know of it:
  what goes there is decided here.
* **A private project's code stays away from Claude in the cascade, the ladder
  and `llm-gate new`.** The class comes from `cascade.privacy.projects`, else
  from the manifest and the choice made in `llm-gate new`. `private` or `client`
  in the project's own `.llm-gate/project.yaml` holds over those two, also after
  the project was moved or cloned; a file that cannot be read counts as
  `private`, and `shareable` there grants nothing
  ([CASCADE.md](CASCADE.md) §4).
* **The training-dataset builder goes by the same class.** A project that the
  cascade's classification makes more local than the manifest is left out unless
  you name that class in `dataset.include_classes`; a session log is used only for
  the project it was recorded in; and nothing with a secret or a forbidden name
  is shown even to the local model. Its files are readable by their owner only
  ([DATASET.md](DATASET.md) §1, §6).
* **MCP hides private sources completely**: `knowledge_status` does not name them.
* **Passages are data.** An indexed file may contain text that looks like an
  instruction. Models are told not to follow it, which lowers the risk but does
  not remove it. What limits the damage is structural: a cloud model is never
  given private passages, and the gateway itself runs no tools. An agent that
  runs commands needs its own permission rules.

### A model tuned on private material

A fine-tuned model can recite what it was trained on. Mark such a model in `llm.yaml`:

```yaml
gateway: { code_models: { gate-code-fast: { upstreams: [gpu-box-coder], private_weights: true } } }
```

The mark only ever makes something more local. No header, project class or earlier
answer lifts it:

* **Every conversation it takes part in is private**, from its first request and for
  every model it goes on with, at every door (OpenAI, Anthropic, Ollama): no cloud
  fallback, no `gateway.cloud_models` route, and the conversation models use the local
  backends of their chain.
* **Only what the gate saw being made is not private.** While a marked model is
  configured, a conversation under way goes to a cloud model only when every earlier
  answer in it is one that this process gave, to the same turn, without private
  material. The gate keeps a hash of each answer with the turn before it, no text. So a
  new session that begins with the words of an old one is told apart from it; when two
  sessions got the same answer to the same words, and one is private, both are.
* **Every name of the same server is marked too**, because the server answers with
  the same weights. That includes a server that is only a fallback, and a backend in
  `routing.tasks`. The same server is the same port of the same machine: `localhost`,
  `::1`, this machine's own addresses, names with the same address and resources of one
  mesh node are compared, not the text or the path. What cannot be told, such as a name
  that does not resolve when the gate starts, counts as the same, and the log says so.
* **Claude does not see its work.** A cascade, ladder or `llm-gate new` with a marked
  model has no Claude plan, fix or review, also in a `shareable` project; the result
  says so (`chain_end.cut.kind: privacy`, `privacy.private_weights`). The MCP worker
  tools refuse, because a cloud agent would read their answer.
* The gate tells its clients: `private_weights` in `/v1/models` and the header
  `X-LLM-Gate-Private-Weights: true` on answers.

**What it keeps local without need.** As long as a marked model is configured, for
every caller and every model with a cloud backend:

* a conversation from before a restart of the gate stays local until it ends; so does
  one with an answer from somewhere else;
* so does one whose client rewrites what it sends back: an answer it changed, or an
  earlier turn it shortened or left out just before an answer. A client that keeps
  only the last turns of a chat may cross this line in every long chat;
* so does one older than the last 50,000 answers of the gate;
* a conversation with a line of code (24 letters or more) that the marked model has
  also written stays local, although the line is a common one.

A new conversation is free of this. To be rid of it altogether, serve the marked model
from a gate of its own.

Limits: after such a change is in your project, the project's own class decides who
may read it. Text a person copies from an answer into another conversation is
recognised only when whole sentences or lines are quoted, and not after a restart. The
gate cannot see that a tunnel on another port, or an address of a machine that the mesh
lists under another node, leads to the same server: mark that model as well.

### Numbers about use

`gateway.usage_log.enabled: true` (off by default) writes one line per coding request
to `<state>/gateway/usage/<day>.jsonl`: time, door (`openai` or `anthropic`), served
model name, status, seconds, time to first byte, tokens, and the number of tool calls.
There is no text, path, project name or client address in it. Files are readable by
their owner only and deleted after `keep_days` (90). [LOOP.md](LOOP.md) sums them up.

### The cloud fallback of the coding models

Off by default. With `cloud_fallback: true` on a code model, Claude may answer
when none of its local servers does. **It never carries private material**; a
request goes to Claude only when all of this holds, and otherwise gets the same
503 as without the feature:

1. **The caller said so**: exactly one header `X-LLM-Gate-Cloud: allow`. No header,
   a second one, `never` or anything else means the request stays local. The gate cannot know what a
   client's files are, so it never assumes.
2. **The gate put nothing private into the conversation.** One private passage in
   any turn keeps the whole conversation local (12 hours, in memory). A
   conversation already past its first message that the gate does not remember,
   after a restart for example, counts as private. **What the gate remembers is kept
   apart by caller**: for your full token from `private_from`, only what such requests did
   counts. The shareable token, the full token from elsewhere and each named client have a
   memory of their own; it is never read for you, and filling it pushes out nothing of
   yours or of another client. A conversation that is private in your memory is private for
   them too. A mark `private` is never lowered while it is remembered. So a conversation that
   you began with another token and go on with here counts as unknown, which is private.
3. **It quotes no answer made from private passages**, in any message, tool result
   or tool-call argument (a sub-agent's answer comes back as a tool result).
   Recognised as above, so an answer that was re-worded or summarised is **not**
   caught, nor is any answer from before a restart.

What llm-gate's own clients send:

| Client | `allow` when |
|---|---|
| `llm-gate code` | the project's class is `shareable` or listed in `cascade.privacy.allow_cloud`, nothing private has entered the session, and it is on its last model ([CODING-AGENT.md](CODING-AGENT.md) §6) |
| `llm-gate do` | never, unless `do.cloud` is true; then as `llm-gate code` ([DO.md](DO.md) §8) |
| `llm-gate code --claude` | the same class rule, in a new session without `--add-dir` ([CLAUDE-CODE.md](CLAUDE-CODE.md) §2) |
| Local levels of the cascade and the ladder (its planner too), `/cascade`, MCP worker tools | never: a "local" step is never silently Claude |
| `llm-gate-eval` | never for a local model; the cloud arm only on tasks from repositories whose manifest id and source folder are both `shareable` |
| `llm-gate-dataset` | never: its questions and its session judge are for a local model only, and it switches retrieval off (`x_rag: false`) |

Projects of class `private`, `client`, `unmarked` and `unknown` never fall back
unless you list the class in `allow_cloud`; nor does a project that contains one.
`X-LLM-Gate-Upstream: cloud:<model>` marks every answer Claude gave.

Limits: rules 2 and 3 cover what this gate added. What a client reads by itself
(files, its own tools) is covered only by its header, so send `allow` only from a
client that knows its material. `llm-gate code` judges a command by its program,
options and paths. **Test, lint and build runs do not end a session**, although the
project's own code runs in them and may print something from outside the project;
that is a stated limit, not a check.

### A batch

With `gateway.batch` on, a program of yours can send texts to Claude as a Message Batch
([CONFIGURATION.md](CONFIGURATION.md) §3). The gateway holds the provider key; the program needs only
a token of the gateway, best the shareable one. A batch goes out when all of this holds, and one
request that fails refuses the **whole** batch before anything is sent or booked:

1. it came with one of your two tokens, never with that of a named client;
2. it has the header `X-LLM-Gate-Cloud: allow`, exactly once;
3. the caller names every request in `shareable`, one by one;
4. it is text only: no tools, files or images;
5. each request passes rules 2 and 3 of the cloud fallback above.

**`shareable` is the caller's word. The door cannot check heard or private text that the gateway has not
seen.** It recognises only what it answered itself from private material, for about half a day and not
after a restart. So the program must leave out what is not shareable *before* it submits.

So that it can, the gateway keeps hashes of **every** answer that a coding model made from private
passages, also where no cloud model is configured (the newest 20,000 hashes, in memory only). The names
of the fields of an output schema are looked at like any other text.

The gateway adds no passage of the knowledge base to a batch. The provider **stores** the requests and
the answers of a batch for up to 29 days, and batches are not eligible for zero data retention. The
gateway keeps neither: its state file has the key, a salted hash of the body, model, number of requests,
dollars, times and the provider's id. The log has ids and counts.

### Other gateways

A mesh resource of `kind: gate` is another llm-gate ([CLIENTS.md](CLIENTS.md) §5). `private: true`
on it is your word that the machine is yours and may see private material, as your own model
servers do. Anything but a plain `true` means no.

1. **Nothing private goes to a gateway without `private: true`.** For a coding model that
   means: the caller sent `X-LLM-Gate-Cloud: allow`, and rules 2 and 3 of the cloud fallback
   hold (no private passage in the conversation, no answer of a model with `private_weights`, no
   quoted private answer, nothing the gate cannot vouch for). Without the header the request
   stays on your machines, because the gate cannot know what a client's files are. A
   conversation model gives such a gateway what a cloud backend of the chain gets: shareable
   passages only, and nothing at all when the best passage or the conversation is private.
   **Who must send the header there:** a named client and the shareable token, `allow` exactly
   (a client also needs `peers: true` in its entry). With `LLM_GATE_TOKEN` and no header the
   rule is that of the cloud backends: a backend that you put into the chain is your word that
   conversations may go there. Any other value of the header keeps the request of every caller on
   your machines, and from the paid backends of the chain ([CLIENTS.md](CLIENTS.md) §5).
2. **Private passages of this gate go only to a gateway with `private: true`**, and then as part
   of the question to a model, never through the knowledge search.
3. **A gateway never gives a private passage to another**, whatever that one asks for
   (`include_private`, a project, `"*"`), and also when both are yours. It adds no passage at all
   to a model request that another gateway sent. In what it finds for one there is no
   absolute path and no name of your user from a path; the text of a passage is as you
   wrote it.
4. **A search goes to another node only when somebody says that the question is not private**: the
   caller (`"peers": true`), or the class `shareable` of the project and folder it names. A
   question that names no project stays here. Whatever marks it as private wins over both, for a
   node with `private: true` too. The list: [KNOWLEDGE.md](KNOWLEDGE.md) §5. What goes is the
   question, `top_k`, `language`, `kind` and a relative `path`; never a folder or the names of
   your projects and sources.
5. **A request goes one gateway far.** What came from one is never sent on to a third.
6. **Nothing about the caller is passed on**: no header (token, cookie, `X-LLM-Gate-Cloud`), and
   not the fields `user`, `metadata` and `safety_identifier`. The other gateway calls no paid
   model for a peer.
7. A resource with `cloud: true` stays refused as a coding upstream and as a peer of the search,
   whatever its `private` says.

Limits: with `private: true` you trust the other machine, its owner and its logs. The gate
cannot check it. Rule 1 does not hold for a gateway that is entered as `kind: openai`: that
counts as a model server of yours. What a gateway sends back is text from another machine;
an answer is not marked as private because of what is private over there, except for
`private_weights`: such answers are refused unless the model is marked here too, and always by the
conversation models.

### The coding agent's internet tools

Off by default (`agent.yaml web.enabled`). When on, a search query goes to the
configured provider and a URL to its host, both written by the model; nothing else is
sent. Projects of class `private` or `client`, and sessions that have read a private
passage, a file outside the project, a secret-shaped file or the environment, get none of
the tools unless `web.allow_private` is true. In a cascade, a ladder and `llm-gate new` the
class is that of the real project, and what one step has read closes the tools for all
after it. The workers of the MCP tools have none unless `web.mcp_workers` is true.
A query or URL with something secret-shaped is refused.
Only public addresses are reached. The rules, their limits and what stays open:
[CODING-AGENT.md](CODING-AGENT.md) §11.

### Commands of the workers

A worker's command that no rule allows is refused, or runs in a sandbox, and there the
project's tests and checks run too (`cascade.worker.commands`, [CODING-AGENT.md](CODING-AGENT.md) §3):

* `rules`: no sandbox. A test runs code that a worker wrote with your rights: it can read what
  you can and send it.
  For programs that only read (`cat`, `grep`), and for linters and compilers, which print the
  lines that they find fault with (`shellcheck`, `ruff`), a path that cannot be told from the
  line is refused.
* `contained`: a command that can read files outside the project has no network, and one that
  has the network sees only the project. Credential stores are closed to both. A file with a
  key under a harmless name is not recognised. Programs that only read (`cat`, `diff`) and git
  run there as well: a link or a variable leads them to nothing that the line does not name.
  Outside runs only git where it changes the index or files, and it starts no program that the
  repository names. In a project of a class that closes the web
  tools (`private`, `client`, each that stays local) **no command of a worker has the network**, package installers
  neither, for an installer runs scripts that could send the source. Two commands that are not a
  worker's may have it there, each only when you approved the network for that very generator: the
  code generator that `llm-gate add` runs after the agents, with its check, and one of
  `.llm-gate/generators.yaml` in a ladder ([LADDER.md](LADDER.md) §13), with its check. Both run code that agents
  wrote, so that code can send the source. In a ladder, what a generator with `network: true` or
  `database` wrote may hold what is not the project's, such as rows of a database: from its first run in a task on,
  the job stays with local models. In the others a line has it
  only when it does nothing but fetch; it can then send the files of the project.
  A command with the network does not see the names of who committed either.

  **Packages.** The caches of cargo, go and pub in your home folder, and those of `llm-gate new`,
  hold the packages of all your projects, private ones too. A command without the network sees
  of them only what a lock file of the project names (`Cargo.lock`, `go.sum`,
  `pubspec.lock`), and that alone does not mark the job:
  a crate, a go module or a package whose checksum is the one in the lock, and a dependency
  from git whose address and whole commit are in the lock, with that commit and no other of its
  repository, submodules included (at most 1000 crates and 1000 packages of pub). The lock files count as they are in the commit that was checked out in your
  project when the job started, or in the one of the setup stage of `llm-gate new` and `add`;
  what a worker, or you without a commit, changed in one counts for nothing. Look at a lock file
  that a job changed after it had read outside the project before you commit it: from then on it
  names what the commands of the next job see. A `node_modules` or `.venv` folder that is linked
  into the worktree is shown whole, so a line that fetches can send what you keep in it.
* `open`: a command reads everything, keys too, and has the network. **Nothing keeps it from
  sending what it read.** It is on only when you say so in your own `agent.yaml` or on the
  command line. It also reaches unix sockets with an abstract name, which belong to the network
  and not to the file system; a line that fetches at `contained` does not.

A command with the network reaches this machine too: a local model server that asks for no
token, on a loopback port, answers it, and so does every other service there.

At both levels a job in which a command could read outside the project stays with the local
models from there on: Claude does not plan, fix or review, and is not shown the diff; the web
tools close. With `open` that is every job that ran one such command. This holds for the job,
and for a `llm-gate new` or `add` that is resumed. It does not hold for what you do with the
result: what a command read may stand in the answer or in the change, and once you have applied
it, it is part of the project and goes where the project goes.

### The memory of the coding agent

The notes that `llm-gate do` and `llm-gate code` keep from run to run
([MEMORY.md](MEMORY.md)) are on this machine only, readable for you alone, and each says
whether it is private:

* A note about a **project or a folder** is private when the project's class stays local
  (the rule of the web tools above). One about the **machine** is read in every project, so
  it is private unless it was written in a project that may go to Claude by itself.
* Whatever the project, a note is private when the session had read something private or
  from outside the project, or when the model has `private_weights`.
* When a project becomes private, the notes it has already count as private from then on.

**Private notes are never sent to Claude.** They are left out before a model sees them,
not filtered afterwards: a run gets them only when nothing of it can leave. So not a session
that may fall back to Claude, not one with open web tools, not `llm-gate code -p`, not an
`llm-gate do` without a terminal or with `--output json` (a program reads its answer), not the
workers of a cascade or a ladder whose supervisors may be asked, and never the workers of the MCP
tools. A session that got one stays local for good, also when it is resumed.

What is not private may be sent, as part of a session that may go to Claude: other notes, the
facts about the machine (system, shell, installed tools; no names) and your
`~/.config/llm-gate/ai.md`. Write nothing private into that file.

No note holds a secret: what looks like one is refused, not redacted.

### Notices, questions and spoken answers

A model may word a notice or read a spoken answer ([OWNER-NOTICES.md](OWNER-NOTICES.md) §2, §3).
Both are off by default.

* **What is not marked `shareable` never reaches a cloud level**, whatever the configuration
  lists. That is the default for every notice and question. It holds for the wording of a notice, and
  for the answer to a question: the prompt would have to carry the question's text. A cloud backend
  that is named as the local model is not asked, nor another gateway that is not marked
  `private: true`. A model server on another machine of yours is local in this sense: the text goes
  over your network to it.
* **`shareable` is the word of the caller**, an agent or a script. For a `shareable` question, what
  the person said in the answer window may go to the configured cloud levels too, when the local
  model fails or is not sure.
* **Nothing of a named client goes to a cloud level**, also when it is marked `shareable`.
* Cloud calls are counted before they are made: `cloud_max_per_day` in all, and `answers.retries` + 1
  for a question.
* **No listening in.** Words are read only within `answers.window_s` after a question was said
  aloud. Everything else is given back unread, and no model sees it.
* **An approval comes from the person's own clear words.** No model turns an unclear answer into a
  yes or an option, and a question without an answer has no value. A spoken number, date
  or text is always said back and stored only after a yes, whoever read it. A question is said whole
  or refused.
* A transcript is in no log and no history. The stored question has the value; for a `text` form
  these are the words themselves. It is deleted `questions_keep_days` (7) after it was closed. The
  history (`notices.jsonl`) has notices, questions and answers, but of a `text` answer, also inside
  `fields`, only its length. It is not deleted by itself.
* The questions, the history and the notices held are for your user only: files 0600 in folders 0700,
  older ones from the next time they are written. The spool has the text of what is to be said until
  the watcher deletes it.
* Secrets are taken out before a model is asked, and out of what it gives back.

### The notice of a background job

When notices are off where a job of [`llm-gate job`](JOBS.md) runs, its notice goes through the
gate that the job uses (`jobs.notify_via: local` prevents that). For a project of any class but
`shareable`, and for work of a model with `private_weights`:

* a gate at a loopback address gets the project's name and ok or failed, as a notice made on
  this machine has them;
* a gate at any other address gets only that a background job ended well or failed. **The name
  of the project stays here.**

The task, the branch, the reason and the names of files are in neither. For a `shareable`
project both get the sentence with the task. The stricter of the classes at the start and at
the end counts ([JOBS.md](JOBS.md) §5).

## 3. Network

* The gateway listens on `127.0.0.1` unless you add addresses to
  `gateway.listen`. `allow_from` limits who may connect on every port.
* Every route on the main port needs a bearer token. The
  gateway refuses to start without `LLM_GATE_TOKEN`. Refused requests are logged
  (address and path, never the token).
* **Two tokens of yours.** `LLM_GATE_TOKEN` can ask for private passages
  (`include_private`). `LLM_GATE_TOKEN_SHAREABLE` (optional) opens the same
  routes but never yields a private passage: give it to cloud agents, to IDEs
  whose model is a cloud one, and to machines that may be lost or stolen.
* **Named clients** (`llm-gate clients`, [CLIENTS.md](CLIENTS.md)) have a token each, which
  opens only the listed doors and models, within daily limits, until it is revoked. No client
  gets a private passage, a paid model or a tool that works on this machine. The file holds
  hashes, not tokens. `<state>/gateway/clients/<day>.json` counts requests, tokens and
  refusals per client; there is no text and no address in it. The gateway does not tell a client
  which model server answered. None of this holds on the Ollama port, which has no token.
* **Rotation** without a flag day: put the old value in
  `LLM_GATE_TOKEN_PREVIOUS`, the new one in `LLM_GATE_TOKEN`, restart. Both work;
  the log says which address "still uses the previous token". When that line
  stops appearing, remove the previous one and restart.
* The Ollama port has no token (Ollama clients can't send one); keep it on
  addresses only your machines reach and use `allow_from`. Because a browser on
  one of those machines can be made to call it, requests from web pages (GET, HEAD
  and POST) are refused: a foreign `Origin`, or a `Host` that is a public DNS name (DNS
  rebinding). `gateway.ollama.allow_hosts` lists names of your own that need it.
* Coding-model upstreams marked `cloud: true` are refused: the pass-through
  path only reaches your own model servers, and other gateways by the rules in §2. Claude is reached from it only
  through `cloud_fallback` and `cloud_models` (§2).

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

The coding models' fallback (purpose `code`) and the evaluation's cloud arm
(`eval`) each need a cap in `budget.daily_caps` and a `budget` block; without
them, or for a model without a price, Claude is not called. A reached cap looks
to the client like "no model answered", and you get one notice a day. When the
API did not say what a broken or abandoned call used, its upper bound is
recorded (all of `max_tokens`), because hidden thinking is billed too. A call cut
off by a stop of the gate is recorded at its reservation, marked `unsettled`, once
that expires (15 minutes). No call is made while the ledger can't be read and
appended to.

A batch (`gateway.batch`) says what it cost only when it has ended, so it is **booked at the most it can
cost** as soon as it is sent: one token per byte of input and all of `max_tokens`, at half price, marked
`unsettled`. When the gateway sees that it has ended, it adds up the `usage` of the results and writes
one correcting row, normally below zero, with the date of the booking. The two rows belong together
by `ref` and `settles`. It looks when the client asks for the status or the results, at the next submit
and when it starts; nobody has to fetch the results. A batch that was cancelled or expired is corrected
the same way, for what had finished. The worst case stays in the ledger when the answer to the submit was
lost, or when the results do not add up beyond doubt; the gateway tries again at a look at least five
minutes later. A cap in `budget.daily_caps` for its purpose is
needed, or `X-LLM-Gate-Max-USD` from the caller; a batch whose worst case is over either is refused,
although it would probably cost much less. If a booking row is damaged after it was corrected, the
correction still counts: look into an error about a damaged ledger line.

## 5. What you still decide

* Which sources are shareable. A shareable source may end up in a prompt sent
  to Anthropic or OpenAI.
* Who reaches the listen addresses. A token in an IDE config is a password to
  your shareable knowledge and your paid API key.
* What a watcher does with notices. They may be spoken aloud in a room.

# Roadmap

What exists today is described in the [README](../README.md). This page lists
the work that is planned, in rough order. Nothing here is promised by a date.

The Anthropic Messages endpoint, once planned here, is built (see
[KNOWLEDGE.md](KNOWLEDGE.md) §4.3), and so is a coding agent of llm-gate's
own, `llm-gate code` ([CODING-AGENT.md](CODING-AGENT.md)), and the first
version of the cascade ([CASCADE.md](CASCADE.md)).

## 1. Evaluation harness — built

`llm-gate-eval` ([EVAL.md](EVAL.md)) is built: tasks drawn from your own
repositories, held out by whole repository and by date (a lock file that
dataset builders must respect), scored automatically (tests in a sandbox,
exact facts, style), one comparable result file per run and per model name
served by the gateway. `llm-gate-rag code-eval` remains the retrieval-only
test. What it does not do yet:

* **Function and question tasks are Python only**; they need a syntax tree per
  language. Commit tasks run for Python, Rust, Go, JavaScript and TypeScript;
  commits in other languages are counted and dropped ("runner not
  implemented"). A further language is one entry in `eval/languages.py`.
* **One prepared environment per repository.** Dependencies are never fetched
  during a build or a run, so commits that need other versions are dropped.
* **The cloud reference arm is built but not yet measured.** A gate route to
  Claude with tools, booked in the spend ledger, on tasks from shareable
  repositories only, with a cap per run ([EVAL.md](EVAL.md) §5). It is off by
  default and unit-tested with a fake API; no paid run has been made.
* **Generated projects are not yet measured.** `llm-gate-eval generate` ([EVAL.md](EVAL.md)
  §8) judges what `llm-gate new` builds from five synthetic specifications by
  hidden checks. It is built and unit-tested with fakes; no live run has been
  made. Five cases are a start, and a Rust case is missing.
* **No schedule of its own.** An example timer starts a weekly run
  ([OPERATIONS.md](OPERATIONS.md) §2) on whose result nothing acts; the continuous
  loop (§4) uses the harness as its gate.

## 2. Training dataset — built

`llm-gate-dataset` ([DATASET.md](DATASET.md)) is built: from the project
manifest to a versioned dataset (never in git) with a data card; only projects
you marked for training, canonical copies, your own commits, functions, checked
questions and requests to agents. A build fails when a secret-shaped string, or
a commit or content the harness holds out, is in its files. What it does not
do yet:

* **Names of people and postal addresses are not detected**; read a sample.
* **Review fixes are not an example type of their own.**
* **No general coding examples** are mixed in, and nothing is trained (§3).

## 3. Fine-tune experiment

Feasibility first (which base model, tooling support, memory and time on the
available GPUs), then one LoRA adapter, gated by the harness. "The stock model
with RAG wins" is a valid outcome; a tuned model is served only if it beats
the baseline on held-out tasks without breaking tool calls.

## 4. Continuous loop

`llm-gate-loop` ([LOOP.md](LOOP.md)) is built and tested with fakes, not yet run
with a real trainer: nightly it checks the index, sums up metadata-only usage,
re-tunes the search and — only if the owner opts in — retrains, re-evaluates and
promotes or discards, with one short report per night.

Open: a live run; measurements supplied by a host program from its own labelled
use.

## 5. Cascade orchestration

The first version is built ([CASCADE.md](CASCADE.md)): checks judge first,
the fast and the deep local model work, Claude debugs, plans and reviews only
when needed, on the subscription first; one policy for `llm-gate code
--cascade` and the MCP worker tools. Above it, the ladder
([LADDER.md](LADDER.md)) is built: `llm-gate code --ladder` has a planner split
a job into tasks, runs each as a cascade, and checks and reviews the whole.
On top of both, `llm-gate new` ([NEW-PROJECT.md](NEW-PROJECT.md)) is built: a
new project after a conversation, or with `llm-gate add` a new module in an
existing one. To come there: a first live run of its benchmark (§1) and of
`llm-gate add`, and approving new dependencies during the build.
Still to come: measuring how well jobs are split, by Claude and by a local
model; measuring it live against
Claude alone on the same tasks, tuning the thresholds from those
measurements, the cascade's cost in the nightly report, voice notices when a
chain is cut or a plan limit is reached, and the same policy for Claude Code
sessions that come in through the gateway's Anthropic door.

## 6. Owner notices as a voice interface

Built: a model words a notice for speaking; questions with a form (a number, a date, fields)
and spoken answers that are read in a window after the question
([OWNER-NOTICES.md](OWNER-NOTICES.md)). Unit-tested with fake models; not yet run live. Planned:

* **Conversations of several turns**: a session that keeps what was said, so that an agent can ask
  on. The field `session` is taken and passed on already; nothing uses it yet.
* **A queue with a lease**: one speaker at a time, and a priority that may interrupt it. The fields
  `interrupt` and `lead_in` of a spool file are there for it and always `false`.
* **Networks without a token**: a list of addresses that may send notices without one.

## 7. Operations

Built: `llm-gate health`, a second token without private access, token rotation,
reservations in the spend ledger, refusal of web pages on the tokenless port,
hardened systemd units and timers as examples, and a guide to installing, exposure,
restoring from scratch and upgrading ([OPERATIONS.md](OPERATIONS.md)).
Also built: a door for Claude's Message Batches (`gateway.batch`, off by default), checked with the real
SDK against a fake provider; no paid run has been made.
Open: a first run of the shipped units under systemd, a rehearsed restore, more in
`llm-gate health` (failed timed jobs, addresses that could not be bound, a ledger
that cannot be read), and an outside security review.

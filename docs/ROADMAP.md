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
* **No cloud reference arm.** Only the local models in `eval.models` are run.
  A ceiling reference needs a gate route that serves a cloud coding model with
  tools and books every call in the spend ledger, and tasks from shareable
  repositories only. `estimate-cloud` prices such a run from local token
  counts in the meantime.
* **No schedule.** Runs are started by hand; the continuous loop (§4) is
  where it would run nightly as a gate.

## 2. Training dataset

A reproducible pipeline from the project manifest to a versioned dataset
(never in git) with a data card: only projects marked for training, canonical
copies, minus everything held out by the harness; examples built from commits
(message + diff), review fixes and agent instructions rather than raw files;
secrets excluded by path and pattern, with a test that fails if a held-out file
or commit appears in the dataset.

## 3. Fine-tune experiment

Feasibility first (which base model, tooling support, memory and time on the
available GPUs), then one LoRA adapter, gated by the harness. "The stock model
with RAG wins" is a valid outcome; a tuned model is served only if it beats
the baseline on held-out tasks without breaking tool calls.

## 4. Continuous loop

Nightly: index new commits, collect metadata-only usage, re-tune search, and —
only if the owner opts in — retrain, re-evaluate and promote or discard,
with one short report per night.

## 5. Cascade orchestration

The first version is built ([CASCADE.md](CASCADE.md)): checks judge first,
the fast and the deep local model work, Claude debugs, plans and reviews only
when needed, on the subscription first; one policy for `llm-gate code
--cascade` and the MCP worker tools. Above it, the ladder
([LADDER.md](LADDER.md)) is built: `llm-gate code --ladder` has a planner split
a job into tasks, runs each as a cascade, and checks and reviews the whole.
On top of both, `llm-gate new` ([NEW-PROJECT.md](NEW-PROJECT.md)) is built: a
new project after a conversation. To come there: a benchmark of synthetic
specifications with hidden acceptance tests, a command to add a service, and
approving new dependencies during the build.
Still to come: measuring how well jobs are split, by Claude and by a local
model; measuring it live against
Claude alone on the same tasks, tuning the thresholds from those
measurements, the cascade's cost in the nightly report, voice notices when a
chain is cut or a plan limit is reached, and the same policy for Claude Code
sessions that come in through the gateway's Anthropic door.

## 6. Operations

Built: `llm-gate health`, a second token without private access, token rotation,
reservations in the spend ledger, refusal of web pages on the tokenless port.
Open: systemd units and timers shipped as
examples, a restore-from-scratch guide, and an outside security review.

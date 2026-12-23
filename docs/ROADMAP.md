# Roadmap

What exists today is described in the [README](../README.md). This page lists
the work that is planned, in rough order. Nothing here is promised by a date.

The Anthropic Messages endpoint, once planned here, is built (see
[KNOWLEDGE.md](KNOWLEDGE.md) §4.3), and so is a coding agent of llm-gate's
own, `llm-gate code` ([CODING-AGENT.md](CODING-AGENT.md)), and the first
version of the cascade ([CASCADE.md](CASCADE.md)).

## 1. Evaluation harness

A fixed test of whether a model can do *your* work, built before any
fine-tuning: tasks drawn from your own repositories, held out by whole
repository and by date (recorded in a lock file that dataset builders must
respect), scored automatically (tests pass, patch applies, retrieval hit),
one comparable result file per run and per model name served by the gateway.
`llm-gate-rag code-eval` (retrieval only) is its first, small piece.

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
--cascade` and the MCP worker tools. Still to come: measuring it live against
Claude alone on the same tasks, tuning the thresholds from those
measurements, the cascade's cost in the nightly report, voice notices when a
chain is cut or a plan limit is reached, and the same policy for Claude Code
sessions that come in through the gateway's Anthropic door.

## 6. Operations

An exposure audit of every listening port, systemd units and timers shipped as
examples, a restore-from-scratch guide, and an outside security review.

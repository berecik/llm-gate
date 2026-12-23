# Rules for coding agents — llm-gate

These rules apply to every agent harness. `CLAUDE.md` adds notes for Claude Code.

## 1. This repository is public

Nothing private goes into it, in code, tests, fixtures, docs, comments or
commit messages:

- no client, employer or household names;
- no machine names or network addresses (examples use `gpu-box` and `laptop`);
- no home-directory paths, user names or e-mail addresses of real people;
- no tokens, keys or other secrets, real or realistic (tests build fake ones);
- no transcripts, captured agent requests or excerpts of anyone's private code.

Site values (served model names, sources, machines, identities) come from the
configuration or command-line options, never from defaults in the package.
Search your diff for the kinds of strings above before every commit.

## 2. Checks

```bash
.venv/bin/ruff check src tests
.venv/bin/ruff format --check src tests
.venv/bin/mypy
.venv/bin/pytest -q
```

All four must pass before a change is called done. Never weaken or skip a
failing test: find the cause. Tests use synthetic data and temporary
directories and must not need a network, a GPU or a running gateway.

## 3. Conventions

- Python 3.11+, standard library plus the dependencies in `pyproject.toml`;
  a new dependency needs the maintainer's word.
- Every source file starts with the SPDX line (`AGPL-3.0-or-later`).
- Settings are read through `llm_gate.env` (`LLM_GATE_*`) and the YAML
  defaults in `src/llm_gate/defaults/`; every new key gets a default there and
  an entry in `docs/CONFIGURATION.md`.
- Privacy classes are a contract (`docs/PRIVACY.md`): private sources never
  reach a cloud model, the MCP tools never return them, and every paid call is
  written to the spend ledger. A change that touches these needs a test.
- Minimal diffs; do not refactor unrelated code. Update the docs with the
  behaviour.

## 4. Git

Commit only when asked. Pushing, tags and releases need the maintainer's word
each time. Never force-push.

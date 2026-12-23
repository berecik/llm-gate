# Evaluation harness — can a model do *your* work?

`llm-gate-eval` measures a model the gate serves, by name, on tasks mined from
your own repositories, and writes one comparable JSON result per run plus a
short markdown summary. It is meant as the gate any change to your coding
models passes through: a new model, a fine-tuned adapter, a retrieval change.

It talks to the gate over HTTP only (`POST /v1/chat/completions`, and
`POST /v1/rag/search` in the `+rag` arm), so it measures what an agent would
see, whatever upstream serves the name. Code: `src/llm_gate/eval/`; tests:
`tests/test_eval.py`, `tests/test_eval_languages.py`, `tests/test_eval_cloud.py`.

**What it is not (yet).** Commit tasks exist for Python, Rust, Go, JavaScript
and TypeScript (§3); other languages are counted and dropped, and function and
question tasks are Python only. A run refuses any model name not listed in
`agent.yaml eval.models` or `eval.cloud.models`. Nothing runs on a schedule; you
start every run.

## 1. Requirements

* `git`, to mirror the repositories and read their history.
* [bubblewrap](https://github.com/containers/bubblewrap) (`bwrap`) — every
  test runs inside it. `build` and `run` refuse to start without it.
* `ruff`, for the style check of `run` (`pip install ruff`; the `dev` extra
  has it). `--no-style` runs without it and records style as `null`.
* A running gate and its token (`LLM_GATE_TOKEN`, or `token_file` in
  `agent.yaml`), as for `llm-gate code`.
* A project manifest (below) and, per repository, what its tests need offline:
  a Python interpreter, or `cargo`, `go`, or `npm` with `node`.

## 2. The held-out lock

A model must never be tested on code it was trained on. The lock
`<eval dir>/heldout.lock.json` names

* **whole repositories never trained on**, in any form, including every copy
  the manifest links to them (other places, older clones);
* a **cut-off**: for every other repository, nothing committed after it may be
  trained on, and everything committed after it is eval material.

A training-data builder must call
`HeldOutLock.allows_training(repo_id, commit_time)` (`llm_gate.eval.lock`)
for every commit and file it takes. Only your own projects (`class: own`,
confidence high or medium, the canonical copy) are eligible as eval material;
`build_lock` refuses anything else, so client or employer code can never
become test material. The lock carries a `lock_id` (a hash of the cut-off and
the repository set); task sets and run results record it, `run` refuses a task
set built under another lock, and `lock` never replaces a different lock
without `--overwrite`: moving the cut-off invalidates comparisons with older
runs.

### The manifest

JSON lines, one project per line (by default `<state>/corpus/manifest.jsonl`,
the file the knowledge base's manifest sources read). The harness uses:

| field | meaning |
|---|---|
| `id` | stable project id (e.g. `laptop-dev:myproject`) |
| `class`, `confidence` | eligibility: `own` and `high` / `medium` |
| `canonical`, `dup_of`, `dup_group` | the canonical copy; its copies are held out with it |
| `path`, `host` | where it is (the default `source` of a repository) |
| `secret_findings`, `sensitive_files` | files never shown to a model, never put in a prompt |
| `git.owner_emails` | your commit addresses (commit tasks are your commits only) |

## 3. Tasks

`llm-gate-eval build` mines them from held-out material only:

| kind | from | the model gets | scored by | strength |
|---|---|---|---|---|
| `commit` | your commits that changed code and tests in a language with a runner, where the changed tests fail on the parent and pass on the commit | the commit message; the repository at the parent **without** the new tests, no `.git` | the commit's changed tests (fail→pass, pass→pass) after the model's edit | test-based |
| `function` | Python functions (4–40 body lines) new since the cut-off or in a held-out repository, body masked | the file with the body masked | the tests that fail when the body is masked (`metric: tests`); else compiles in place and ≥ 0.6 token similarity to the original (`metric: similarity`) | test-based / **weaker proxy** |
| `question` | symbols new since the cut-off, in repositories your knowledge base indexes | "in which file is X defined", "which functions call X" | exact facts from the AST (the path in the answer; recall of caller names) | exact facts |

Style is measured on every Python code-writing task: the files the model
changed may not have more ruff findings (under the repository's own config)
than before. For other languages `style_ok` is `null`.

Every dropped candidate is counted with its reason, per language, in the task
set's `drops` ("no test change", "tests do not run here (deps/services)",
"runner not implemented for this language",
"cargo is not installed", "no npm test script in package.json", …). A deterministic,
kind-balanced **smoke subset** (`eval.smoke`, 6 commit / 8 function / 8
question tasks by default) is marked when the set is built.

### Languages

A commit's language is the one most of its code files are in. Everything that
differs per language is one entry in `src/llm_gate/eval/languages.py` (file
suffixes, what is a test, the command, how its output is read); a further
language is another entry.

| language | tests | command (from the nearest…) | outcomes |
|---|---|---|---|
| Python | `test_*.py`, `*_test.py`; only the changed test functions | `<python> -m pytest <node ids>` (pytest config) | junit XML |
| Rust | `tests/*.rs`, `tests/*/main.rs`, and top-level `#[cfg(test)] mod` items of the changed files | `cargo test --offline --no-fail-fast` with `--test=<name>` for the changed integration tests and `--lib` / `--bins` for unit tests (`Cargo.toml` with a `[package]`) | libtest lines |
| Go | `*_test.go`; only the changed `Test…`, `Example…`, `Fuzz…` functions | `go test -json -count=1 -run=… ./<package>` per changed package (`go.mod`) | JSON events |
| JavaScript, TypeScript | `*.test.*`, `*.spec.*`, files under `test/`, `tests/`, `__tests__/` | the project's own `npm test`, whole suite (`package.json` with a test script) | `✔` / `✖` marks (node, jest, mocha, vitest, ava), TAP, jest's and vitest's line per file |

Rust unit tests share a file with the code they test. The commit's test modules
are taken out of the file for the task and put into the model's version of it
for scoring, in place of the test modules there; `inline_tests` in the task
lists those files.

**Nothing ran is never a success.** Only a test the output names can pass. A
build error, an empty suite, an exit code 0 without a named test, or a command
that hit the time limit gives no outcome, and the required tests then count as
not passed.

**Toolchains.** The sandbox sees `/usr`, `/etc`, `/opt` and the `ro_paths`; a
toolchain is looked for in the `ro_paths` first (`<path>/bin/cargo` or
`<path>/cargo`). One installed under your home directory must be named there. A
`cargo` in `/usr/bin` that is a rustup proxy does not count: name the toolchain
directory that `rustup which cargo` shows (without `/bin/cargo`). At mining time
a missing toolchain drops the commit with a counted reason ("cargo is not
installed", "cargo is not visible in the sandbox …"); at run time the task fails
with that text as its `error`, before any model call.

**Dependencies are never fetched.** As with the Python environment, you prepare
them and name them read-only in `ro_paths`; vendored ones (`cargo vendor`, `go
mod vendor`) need nothing. A commit whose dependencies are not there is dropped
("dependencies not available offline", or "tests do not run here
(deps/services)" when the output does not say so).

* Rust: a `CARGO_HOME` made for this purpose with `cargo fetch`, named in
  `extra.env`. Do not use `~/.cargo` itself: it can hold a registry token.
* Go: the module cache, named as `GOMODCACHE` in `extra.env`.
* JavaScript: an installed `node_modules` directory, named in
  `extra.node_modules`; it is linked into the package for the test command only.

**Limits.**

* One prepared environment serves every commit of a repository: a commit that
  needs other dependency versions is dropped.
* Rust: doc tests, examples and benches are not run; test modules nested in
  another module, and `#[cfg(test)]` items other than modules, count as code (so
  the parent's stay visible and the commit's are not laid over). All tests of
  the selected targets run, not only the changed ones. `rust-toolchain.toml` is
  ignored; the toolchain found is used.
* Go: a version the `go` line asks for is not downloaded. Tests behind build
  tags do not run. The standard library is compiled once per task copy, which
  takes some seconds.
* JavaScript: a reporter that prints dots or only totals names no test, so the
  commit is dropped. Lines are recognised by form, so a program that prints
  `✔ name` itself looks like a test, and the model can edit `package.json`:
  look at `touched` when a pass surprises.

### `repos.json`

The list `build --repos` reads, one object per repository:

```json
[
  {"id": "laptop-dev:myproject", "name": "myproject",
   "source": "/path/to/a/clone/or/a/git/url",
   "python": "/path/to/a/test/venv/bin/python",
   "ro_paths": ["/path/to/a/test/venv"],
   "pythonpath": ["src"],
   "extra": {"rag_indexed": true}}
]
```

`ro_paths` are bound read-only into the sandbox: they must cover the test
interpreter or toolchain and the prepared dependencies, including every
directory its symlinks pass through (a uv-managed Python links through a
version-alias directory). `pythonpath`
entries are repository-relative. Question tasks are mined only where
`extra.rag_indexed` is not `false`. `python` may be left out for a repository
without Python tests. Two more optional keys, for example for a Rust and a
JavaScript project:

```json
[
  {"id": "laptop-dev:mytool", "name": "mytool",
   "ro_paths": ["/path/to/a/rust/toolchain", "/path/to/a/cargo-home"],
   "extra": {"env": {"CARGO_HOME": "/path/to/a/cargo-home"}}},
  {"id": "laptop-dev:mysite", "name": "mysite",
   "ro_paths": ["/path/to/prepared/node_modules"],
   "extra": {"node_modules": "/path/to/prepared/node_modules"}}
]
```

`extra.env` is added to the environment of every test command of that
repository. Both are stored in the task set: put no secret there.

## 4. The fixed loop

One tool loop for every model, so runs compare models, not agents:
`list_dir`, `view_file`, `search`, `edit_file`, `write_file`, `run_tests`,
`finish`, and in the `+rag` arm `search_knowledge` (the gate's
`/v1/rag/search`). Step limit 30, 15 minutes per task, sampling fixed
(temperature 0.7, top_p 0.8, max_tokens 8192), seed = repeat number. Each
configuration runs three times by default; the summary reports mean and
[min–max].

**RAG leakage guard.** The live index holds your repositories' *current*
state, which is the answer to a commit or function task. In those tasks
`search_knowledge` drops every passage from the task's own repository (any
path with `/<name>/`) and from scratch copies (`eval.rag_exclude_paths`). The
`+rag` arm therefore measures help from your *other* projects. Question tasks
keep the repository's own passages, since retrieval is what they measure.

**Sandbox.** Tests run in bubblewrap with no network, `/usr`, `/etc` and
`/opt` read-only, the task copy read-write, a private `/tmp`, an empty `/home`
apart from the `ro_paths`; a wall-clock limit kills the process tree. Files
the manifest's secret scan flagged are refused by every tool.

## 5. Using it

```sh
llm-gate-eval lock --cutoff 2026-01-31T00:00:00+00:00 \
    --held-out laptop-dev:myproject="never trained on" --note "first lock"
llm-gate-eval build --repos repos.json --name v1          # or --only NAME …, then merge
llm-gate-eval merge part-a part-b --name v1                # join sets mined separately
llm-gate-eval run --taskset v1 --model gate-code-fast [--rag] --repeats 3 --subset full
llm-gate-eval report <eval dir>/runs/*.json --out <eval dir>/reports/x.md
llm-gate-eval estimate-cloud <eval dir>/runs/<run>.json [--price-model claude-opus-5-5]
```

`python -m llm_gate.eval` is the same command. `estimate-cloud` prices a run
from the token counts of a local run of the same tasks, with the spend
ledger's price table (`llm_gate.routing.cloud_budget.DEFAULT_PRICES`), without
caching. **It is an estimate, not an upper bound**: Claude's thinking tokens,
cache writes, its different tokenizer and any extra steps it takes are not in it.

### The cloud reference arm

Claude on the same tasks, as a ceiling to compare with. Off by default. On the
gate (`llm.yaml`) add a route and a daily cap, in `agent.yaml` name the route and
a cap per run:

```yaml
# llm.yaml, on the gate
gateway: { cloud_models: { gate-claude: { model: claude-opus-5-5 } } }
budget: { daily_caps: { eval: 5 } }
```

```yaml
# agent.yaml, where the harness runs
eval: { cloud: { models: [gate-claude], max_usd_per_run: 5 } }
```

`llm-gate-eval run --taskset v1 --model gate-claude --repeats 1` then:

* runs only tasks from repositories the manifest marks shareable by id (`rag: yes`,
  not `client`) and whose `source` is a local folder of class `shareable` too
  (manifest or `cascade.privacy.projects`); the others
  are left out and counted (`excluded_not_shareable`). Compare arms on the same
  tasks;
* does not start without a complete local run that covers these tasks (same task
  set and `--rag`), or when the estimate from it is over `max_usd_per_run` or
  over what the ledger leaves (checked here when this machine has the ledger);
* sends what is left of `max_usd_per_run` with every call; the gate refuses one
  whose highest possible cost is over that or over its ledger. This bound is
  several times the usual price, so leave room above the estimate. The run stops
  there, when the dearest call so far would not fit, or when the gate fails or
  does not report a cost; such a failed call counts at the most it can have cost
  (`usd_is_upper_bound`). Such a run
  is marked `complete: false` with the reason in `stopped`, the task it was in is
  not scored, no further repeats start, and the exit code is 4.

Claude rejects sampling fields, so temperature, top_p and seed do not apply
(`ignored_sampling`); repeats differ by chance only. Local arms send
`X-LLM-Gate-Cloud: never`, so a local model's score is never Claude's.

### Files

| | where |
|---|---|
| data: `heldout.lock.json`, `tasks/<name>.json`, `runs/<run>.json` and `.md`, `reports/` | `LLM_GATE_EVAL_DIR`, else `<state>/eval` (`llm_gate.paths.state_root()`, so the legacy `BLAZEN_DATA_DIR` rule applies; legacy `BLAZEN_EVAL_DIR`) |
| scratch: repository mirrors, task copies | `LLM_GATE_EVAL_WORK`, else `<eval dir>/work` (legacy `BLAZEN_EVAL_WORK`) |

### `agent.yaml eval`

| key | default | meaning |
|---|---|---|
| `models` | `[gate-code-fast, gate-code]` | the served names a run may measure; `LLM_GATE_EVAL_MODELS` (comma-separated) wins |
| `cloud.models`, `cloud.max_usd_per_run` | `[]`, `0` | the gate routes of the cloud arm, and its cap in dollars per run (0 = none runs) |
| `pause_on_gamemode` | `[]` | model-name prefixes whose runs do not start, and stop between tasks, while Feral GameMode is active (a GPU shared with games); `LLM_GATE_EVAL_PAUSE_ON_GAMEMODE` wins |
| `smoke` | `{commit: 6, function: 8, question: 8}` | tasks per kind in the smoke subset |
| `manifest` | `''` = `<state>/corpus/manifest.jsonl` | the project manifest |
| `rag_exclude_paths` | `["/_test_projects/", "/.claude/worktrees/"]` | path segments of scratch copies `search_knowledge` never shows |

The gate is found as for `llm-gate code`: `--gateway`, else `LLM_GATE_URL`,
else the first of `gate_urls`, else `http://127.0.0.1:<gateway.port>` (not
probed: the run fails per task if it does not answer).

## 6. Result files

A run file holds `run_id`, `model`, `rag`, `arm`, `repeat`, `sampling`,
`max_steps`, `subset`, `kinds`, `taskset`, `taskset_sha`, `lock_id`,
`started`, `wall_s`, `complete`, `summary` (per group: `n`, `passed`,
`pass_rate`, `mean_score`, `style_ok_rate`, `errors`, `seconds`, token counts)
and `results` (one object per task). It is rewritten after every task, so an
interrupted run leaves a partial file with `complete: false`; `report` marks
those. A commit task whose tests
could not run at all says why in `tests_problem`. A cloud run also has
`cloud: true`, `cloud_model`, `usd`, `usd_is_upper_bound`, `max_usd`, `estimate_usd`,
`ignored_sampling`, `excluded_not_shareable` and `stopped`.

## 7. What a set can and cannot tell

The test-based tasks are usually few (tens), so differences of a few
tasks are within noise — look at the [min–max] over repeats. The similarity
metric rewards looking like the original, not being correct. Questions are
only asked about repositories your knowledge base indexes, so they say little
about the rest.

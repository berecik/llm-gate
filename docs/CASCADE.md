<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# The cascade: `llm-gate code --cascade`

Each kind of compute for what it is good at. The project's own checks judge
every result first and cost nothing; the local models do the work; Claude is
called only when the local levels are stuck, when a large task needs a plan,
or when a change is risky enough to deserve a second pair of eyes — and then
on your Claude subscription first. One policy (`llm_gate.agent.cascade`) is
used by the command line and by the gateway's MCP worker tools.
For a job of several tasks, the ladder runs one cascade per task: [LADDER.md](LADDER.md).

```sh
llm-gate code --cascade -p "fix the failing test in tests/test_money.py"
llm-gate code --cascade -p "…" --output json      # the result as JSON (§7)
llm-gate code --cascade -p "…" --apply            # apply the diff when the checks pass
llm-gate code --cascade -p "…" --plan             # have level 3 plan first
llm-gate code --cascade -p "…" --local-only       # never call Claude
llm-gate code --cascade -p "…" -m FAST --deep-model DEEP   # the names your gate serves
/cascade TASK                                     # the same from the interactive prompt
llm-gate code cost                                # what the cascade used, per level
llm-gate code trace                               # the last cascade, hop by hop
```

The work happens in a fresh git worktree of the project (uncommitted changes
included, as `--worktree` does, [CODING-AGENT.md](CODING-AGENT.md) §7); the installed `.venv` and `node_modules` are
linked into it (`worktree.link`, or `--link` for one run, there). Your
working tree is untouched unless you pass `--apply` (or answer yes when
`/cascade` asks). The result is the change of the files, so the worker cannot commit,
switch branches, tag or stash there; the refusal tells it so
([CODING-AGENT.md](CODING-AGENT.md) §3). The checks are held to the same rule.

## 1. Levels

| Level | Who | What it does | Costs |
|---|---|---|---|
| 0 | the project's checks | tests, linters, type checkers; judge every round | nothing |
| 1 | the own agent on the fast local model (`cascade.models.fast`) | does the task, then fix rounds with the failing output | local compute |
| 1b | the same session on the deep local model (`cascade.models.deep`), when it answers | takes over when level 1 is stuck | local compute |
| 2 | Claude (`cascade.supervisor.level2.model`, default `opus`) | debugs and fixes with the whole trail of earlier rounds | subscription (or the API backup) |
| 3 | Claude (`cascade.supervisor.level3.model`, default `fable`) | plans a large task at the start; reviews a risky or large change at the end | subscription (or the API backup) |

**Level 0 — the checks.** From `.llm-gate/checks.yaml` in the project:

```yaml
checks:
  - name: tests
    command: python -m pytest -q
    timeout_s: 600
  - name: lint
    command: ruff check .
    cwd: backend          # a folder of the project; default: its root
```

With `cwd` the rules see the command as it runs in that folder, and a program of that folder's
`.venv/bin/` by its bare name, as at the root. A `cwd` outside the project or behind a link is refused.
Any other key of a check, or beside `checks`, has no effect; a notice names it.

YAML aliases (`*name`) are not read in this file: it may come from a stranger, and a few lines
of them can stand for gigabytes.

Or, without that file, detected: a `Makefile` with a `check` target
(`make check`), else its `lint` and `test` targets; `pyproject.toml` (`ruff
check .` with `[tool.ruff]`, `mypy` with `[tool.mypy]`, `pytest -q` with
`[tool.pytest.ini_options]` or a `tests/` folder — the project's
`.venv/bin/` copy when the worktree has one, see `worktree.link`);
`package.json` (`npm run lint`, `npm test`); `Cargo.toml` (`cargo test`);
`go.mod` (`go vet ./...`, `go test ./...`). A project without checks is
judged by the worker finishing its task.

What a check leaves running, such as a server that a test did not stop, is
stopped when the check ends ([CODING-AGENT.md](CODING-AGENT.md) §2).

Checks go through the **same permission policy** as the agent's `bash` tool
([CODING-AGENT.md](CODING-AGENT.md) §3). Nobody is asked during a cascade, so a
check the rules do not allow is *refused* — reported, not run — and counts as
not passed. Allow it in your rules or with `--allow 'bash:COMMAND'`; the rule
is a prefix matched word by word, so it must spell the check's command exactly
as `checks.yaml` does, options included (`bash:make check` does not cover
`make --no-print-directory check`). Each
check's output is kept trimmed (`cascade.checks.output_chars`, head and tail).

## 2. The policy

| Rule | Default (`agent.yaml`) | |
|---|---|---|
| Baseline checks | `cascade.checks.baseline: true` | run once before any work, reported as `baseline` (name, status, end of the output) and `checks_before`. When one does not pass, the cascade ends there: `failed` (exit code 1), `stop_reason` and `cut.kind` `baseline_failed`, no model and no Claude call. `--fix-baseline` works on it anyway. With `false` nothing is run and nothing is stopped |
| Plan first | `plan.enabled: true`, `plan.task_chars: 2000` | a task text this long (or `--plan`) is planned at level 3; the steps go into the worker's prompt |
| Stop at a local level | — | the checks pass and no review trigger fires |
| Escalate | `escalate_after: 2` | after this many failed rounds at a level: 1 → 1b → 2 (a level whose model does not answer is skipped) |
| Nothing done is a failed round | — | a worker that is **cut** (steps, time, context) before it changed anything did not do the task, also when the checks pass: the round counts as failed. The next one gets the files it read and its last words; a supervisor is told the files only. A worker that **says** it is done without a change ends the chain, as before; for a task of a ladder the next local level looks once first ([LADDER.md](LADDER.md) §3) |
| A last word when the steps run out | — | a round that ends by `max_steps` gets one more request in the same session, without tools: what is done, what is not and why, with a line `WRONG TEST: …` for a test that is wrong and `NOT OPEN: …` for a closed file that has the cause ([NEW-PROJECT.md](NEW-PROJECT.md) §4, §9). The answer is the round's last reply (`final`, `wrong_tests`) and its tokens are counted. For everything else the round has ended by `max_steps`, and the request is not one of its `steps`. It gets at most 2048 tokens and 120 seconds, never more than the round or the cascade has left. An error, an empty reply or a tool call changes nothing. For every local round of a cascade, so also for the tasks of a ladder, `llm-gate new` and `add`, `local_generate` and `local_fix`; not for `local_prepare`, the ladder's planner, `llm-gate do` or a plain `llm-gate code` |
| Only reading is stopped | `worker.idle_steps: 10` | a worker that only read for so many steps in a row (files, searches, commands such as `ls` or `git log`, refused calls) is told once to make the change or to say what blocks it. After as many again the round ends (`no_progress`), and the next level goes on at once with the list of files it read; where there is no next level it is tried again here. A test run, a script or any edit starts the count again. Not for a run that may not write (`--deny 'write:**'`), which is a question, nor for `local_prepare` and the ladder's planner. For other questions use `llm-gate code -p`; 0 = off |
| The same failure again | `worker.same_failure_runs: 4` | when one command has failed so many times in the same way, the worker is told once, in the result of that command, to read the failure and the code instead of running it again. Two failures are the same when the last 30 lines are, without times, dates, addresses, temporary folders and line numbers; what was edited in between does not matter. A pipe into `tail` or `head` is not part of the command, and hides no failure that the output shows. Another failure, or a run that passes, starts the count again. For every run in a worktree of its own; 0 = off |
| Who wrote a file | — | in files that the run **created**, a line of the comment at the very top that says *written by hand*, or was copied from another file and says which tool created that one, is taken out before the checks run, and a notice says so. A line with a licence, a mark of a generator or an order to a tool stays ([NEW-PROJECT.md](NEW-PROJECT.md) §9). Only a run of its own does this, not one that works for another (a round of a ladder or of `llm-gate new` and `add`). The same for `llm-gate code -p --worktree` |
| Fix rounds | — | carry the failing checks' output and resume the same session. After a round whose conversation the server refused, or that was too long (`upstream_error`, `context_full`), the next one starts a new session with the whole task. The run's `error` says what the server answered |
| Review triggers | `review.lines: 300`, `review.files: 10`, `review.sample_rate: 0.0`, the risk areas below | a change whose checks pass goes to level 3 for review when any fires |
| Stop rule | — | the chain ends at the first supervisor that answers `approve`; a level-2 fix counts when the checks pass after it |
| Changes go down | `changes_to: fast` | a supervisor's `changes` become a new round at the lowest local level (`deep` to start at 1b) |
| Round bound | `max_rounds: 6` | local rounds in all |
| Supervisor bound | `max_supervisor_calls: 3` | plan, fix and review calls in all |
| Time bound | `max_time_s: 3600`; per round `worker.max_time_s: 900`, `worker.max_steps: 40` | waiting for a gate that is away is part of `max_time_s`: when that ends the wait, `cut.kind` is `time` |
| Gate away | `gate_wait_s: 120` (top level of `agent.yaml`) | a restart of the gate is waited for ([CODING-AGENT.md](CODING-AGENT.md) §8). If it stays away the cascade ends `failed` (exit code 1) with `cut.kind: gate`: no level is given up for it, and Claude is not asked |
| Privacy cut | `privacy.local_only: [private, client]`, `privacy.allow_cloud: []` | §4 |
| Budget cut | `supervisor.subscription_daily_calls: 40`; `api.daily_usd: 1.0` and the overall Claude budget | §5 |

**Risk areas** (`cascade.review.risk`; a mapping there replaces the built-in
list): a change matches when a changed path matches one of `paths`, an added
or removed line matches one of `content`, or a removed line matches one of
`content_removed` (all regular expressions).

| Area | Paths | Content |
|---|---|---|
| `auth` | `auth`, `login`, `session`, `permission(s)`, `acl`, `oauth`, `jwt`, `crypto`, `security` | passwords, secrets, API keys, JWT, bcrypt/argon2, HMAC, CSRF, authorization, authentication |
| `money` | `payment(s)`, `billing`, `invoice(s)`, `pricing`, `checkout`, `wallet`, `ledger` | price, amount, currency, refund, invoice, charge, payment, balance |
| `migrations` | `migration(s)/`, `alembic/`, `*.sql` | `ALTER`/`DROP`/`CREATE TABLE`/`INDEX`/`COLUMN` |
| `deletion` | a deleted file | `rm -r`/`-f`, `shutil.rmtree`, `os.remove`/`unlink`/`rmdir`, `.unlink(`, `DELETE FROM`, `TRUNCATE`, `remove_dir_all` |
| `concurrency` | — | threading, multiprocessing, asyncio, locks and semaphores, `go func`, `sync.Mutex`/`WaitGroup`, atomics |
| `public_interface` | `api`, `openapi`, `proto`, `*.proto`, `__init__.py` | a removed or changed definition (`def`, `class`, `pub fn`/`struct`/`enum`/`trait`, `export`, exported Go `func`) |

The result says how the chain ended: `chain_end = {level, reason, cut}`, with
`cut = {kind, why}` when it stopped short — `privacy`, `budget`,
`supervisor` (a plan limit, no login, a timeout, an unusable answer),
`rounds`, `time`, `local` (no local model answered), `gate` (the gate itself was
away and did not come back), `slot` (the GPU slot was
given back to a person and not free again in time; Claude is not asked instead),
`interrupted`, `local_only` or `not_open` (a worker says that the cause is in a file that is closed to it:
in `llm-gate add`, [NEW-PROJECT.md](NEW-PROJECT.md) §9, and in `llm-gate new` the acceptance test of a piece, §4). A cascade without checks whose worker never finished says so
in `chain_end.reason` and `error` (*the worker did not finish in 2 round(s): steps ran
out*, or *time ran out*); its `stop_reason` is the same as with checks.

| `status` | exit code | |
|---|---|---|
| `ok` | 0 | the checks pass (and a wanted review approved, or none wanted) |
| `failed` | 1 | the checks still fail where the chain ended |
| `error` | 2 | bad options or configuration (an unknown option, no git repository, unreadable `checks.yaml`): a short result with `stop_reason: "usage"` and `error` |
| `unreviewed` | 3 | the checks pass, a review was wanted but the chain was cut before it, as always in a local-only run. `--apply` applies it all the same, because the checks pass: the summary then says *applied without review* and why one was wanted, and the JSON has `applied_without_review: true`. To hold such a change back, leave `--apply` out and apply the `diff` of an `ok` result |
| `no_change` | 4 | the checks pass but the project is unchanged (nothing was done); `no_change_reason` says which: `said_done`, the last one to look at it said that nothing has to change, or `ran_out`, every level that could try was cut before it changed anything. Neither is a success; the second is work that is still open |
| `busy` | 5 | the GPU slot (`--slot`) was not free in time: nothing was run and Claude was not called ([SLOTS.md](SLOTS.md)) |
| `interrupted` | 130 | Ctrl-C, SIGTERM or SIGHUP: running commands and `claude` are stopped, the result has what was done so far and is never applied |
| `error` | 1 | an error nobody expected: a short result with `error` (its class and one line), the traceback on standard error |

**Nothing ran is never a success.** The models must be the names *your* gate
serves: before the first round the cascade reads the gate's model list
(`GET /v1/models`) and records each level whose model is not on it as a hop
with verdict `unavailable` (a model that answers with an error, or not at all,
is recorded the same way after its first request). When no local level could
run and no supervisor fixed the task, the status is `failed` (exit 1) and
`error` names the models asked for, the names the gate serves, and the keys to
set: `cascade.models.fast` / `cascade.models.deep` in `agent.yaml`, or
`-m NAME` / `--deep-model NAME` for one run (`--deep-model ''` drops level 1b).

## 3. Reaching Claude: subscription first

**The subscription route** runs the installed Claude Code as a child process
in the cascade's worktree. The command line (the prompt goes in on standard
input):

```
claude -p --output-format json --json-schema '<the verdict schema>'
       --max-turns N --no-session-persistence --restricted
       --tools Read,Glob,Grep --allowedTools Read,Glob,Grep
       --disallowedTools 'mcp__*,WebFetch,WebSearch' --strict-mcp-config
       --permission-mode dontAsk --permission-prompts none
       --model <opus | fable | the configured name>  [supervisor.extra_args…]
```

A level-2 fix run (`supervisor.level2.edit: true`) gets `--tools
Read,Glob,Grep,Edit,Write,Bash` and `--allowedTools` with `Edit`, `Write` and
`Bash(<check command>)` / `Bash(<check command> *)` for each of the project's
checks — it may edit the worktree and run the checks, nothing else. What the
flags do, from Claude Code's CLI reference and headless guide
(code.claude.com/docs/en/cli-reference, /headless): `--restricted` removes the
command-running tools and WebFetch unless `--tools` names them, confines the
file tools to the working directory, loads only managed settings and
`--settings` (so neither a user `apiKeyHelper` nor a project's hooks apply),
and refuses `bypassPermissions`; `dontAsk` denies every call not pre-allowed;
`--permission-prompts none` lets nothing wait for a person; `--json-schema`
puts the verdict in `structured_output`; `--max-turns` bounds the run.

Checked against Claude Code 2.1.357: every flag above is accepted (including
`--max-turns`, which `claude --help` does not list), the verdict arrives in
`structured_output`, a tool call outside the allowed list is refused without a
prompt and listed in `permission_denials` (the hop's `detail` counts them),
and `modelUsage` names the model the alias resolved to (the hop's `model`).

Its **environment** is yours minus every API key, provider switch and gateway
variable: every `ANTHROPIC_*` variable (keys, `ANTHROPIC_BASE_URL`,
`ANTHROPIC_AUTH_TOKEN`, model overrides), every `CLAUDE_CODE_USE_*`, every
`LLM_GATE_*` and `BLAZEN_*`, `OPENAI_API_KEY`, `CHAT_GPT_KEY`, the Bedrock /
Vertex / Foundry credentials (the launcher's removal list,
`launcher.REMOVED_VARS`). The subscription's own `CLAUDE_CODE_OAUTH_TOKEN`
(from `claude setup-token`) is kept; `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`
is set. So the child can only use your subscription login.

The fixed prompt asks for **one JSON verdict**: `{"verdict": "approve"}`, or
`{"verdict": "changes", "changes": ["…"]}` (each item an instruction a
smaller model can carry out), or in plan mode `{"verdict": "plan", "steps":
["…"]}`. It carries the task, why a review was triggered, the trail of earlier
rounds, the checks with their failing output and the diff, and in a review the project's own rules from
`.llm-gate/review.md` ([LADDER.md](LADDER.md) §3) — all passed through
the secret redactor first. The answer is read from `structured_output`, else
from the last JSON object in the text (code fences and prose around it are
tolerated); anything else is `garbage`. `is_error` with a usage-limit message
is `limit`, a missing login is `auth`; a run past its timeout is stopped
(`timeout`). None of these is a verdict: the API backup is tried when it is
enabled, otherwise the chain ends where it is (`cut.kind: supervisor`), and a
limit or a missing login is listed under `notices` for you.

**The API backup** (`cascade.api_backup: true`, off by default) makes one
Messages API call through llm-gate's Claude backend with `ANTHROPIC_API_KEY`
— never the subscription's credentials. It has no tools: it reads the diff and
the check output and answers with a verdict (changes go down to the local
levels). Before each call the cascade checks the ledger: today's spend under
the purpose `cascade` plus an upper estimate of the call must stay under
`api.daily_usd` (or `budget.daily_caps.cascade` in `llm.yaml` when that is
lower), and the overall Claude budget (`llm.yaml budget`) must allow
it; after the call the tokens and dollars are recorded under that purpose. A
call that failed but may have been billed (a timeout, a broken connection) is
recorded at its upper estimate, marked `unsettled`.

The **upper estimate** counts one input token for every UTF-8 byte of the text,
which no script can exceed, a small allowance for what the API adds around it,
and all of `api.max_tokens`. For ordinary text it is three to four times too high
on the input side, so a small limit refuses calls that would have fitted. Two
things are outside the bound: another, dearer model that the API lets answer after
a refusal, and anything the API adds beyond the allowance. The provider's own count
is what is recorded, also when it is higher than the estimate.

**A budget line of the caller's own.** `--purpose NAME` (or `cascade.purpose`)
books a cascade or ladder run apart from the others, so a nightly job and your
own runs do not use up each other's allowance:

```yaml
# llm.yaml                          # agent.yaml
budget:                             cascade:
  daily_caps: { nightly: 0.5 }        purposes: { nightly: { subscription_daily_calls: 10 } }
```

* Both bounds stay **inside** the global ones: a purpose's calls also count
  towards `supervisor.subscription_daily_calls` and the Claude budget.
* What is not set is 0, and **0 means none** here. A name with neither setting
  is refused before any work (exit code 2). `cascade.api.daily_usd` does not
  apply to it, and it does not switch `api_backup` on.
* A name is 1 to 32 lowercase letters, digits and dashes; `day`, `night`,
  `ide`, `openai`, `code` and `eval` are taken.

`--max-usd USD` (or `api.max_usd_per_run`) bounds the API dollars of one run, a
ladder with all its tasks: the upper estimate of a call must fit before it is
made. 0 allows no API call. The days of the daily bounds, for calls and for
dollars, are calendar days in the machine's local time: a run
that passes midnight goes on with the next day's; `--max-usd` and
`max_supervisor_calls` hold for all of it.

**How subscription calls are counted.** A call is written to the trace before it
is made, in one step with the look at the caps, so runs at the same time cannot
share the last call. It counts for the day it began, also when the run is killed
in the middle of it. A call that did no work is taken off again: a plan limit, no
login, no `claude` to start. (A ladder that met the plan limit still counts it for
itself, so that it does not go on asking.)

A cap or a limit must be a finite number of 0 or more, in the files and on the
command line; `nan`, `inf` or a negative number is a usage error (exit code 2).

**Honest limits.**

* The subscription route depends on the installed Claude Code and its flags
  (checked with 2.1.357); a newer version may rename or change them. Its
  usage-limit and login messages are recognised by their wording.
* A subscription call is not billed per call, but it uses your plan's usage
  limits; `supervisor.subscription_daily_calls` caps how many the cascade may
  make in a day. `total_cost_usd` from Claude Code is recorded as
  `usd_notional` (what the same call would cost on the API), not as spend.
* A run killed with **SIGKILL** leaves no result. On Linux its `claude` and its
  commands are stopped all the same; on macOS they go on to their own end. The
  call is counted either way.
* Settings that Claude Code always loads (managed settings) still apply.
* A level-2 run that edits the worktree also runs the project's checks, which
  run the project's code with your rights.

## 4. Privacy

The project's class comes from `cascade.privacy.projects` (path → class, the
deepest match wins), else from the project manifest
([KNOWLEDGE.md](KNOWLEDGE.md), `privacy.manifest`, default
`<state>/corpus/manifest.jsonl`): `origin: client` → `client`, `rag: private`
→ `private`, `rag: yes` → `shareable`, other entries → `unmarked`; a project in
neither is `unknown`. For projects made by `llm-gate new`, a class recorded at
their creation counts as well: it can make the project more local, or less local
when you chose it yourself ([NEW-PROJECT.md](NEW-PROJECT.md) §5). Last, the
`privacy` in `.llm-gate/project.yaml` of the project (or of a folder above it)
can only make it more local; a file that cannot be read counts as `private`.
`cascade.privacy.projects` wins over all of these. A class in `privacy.local_only` (default `private` and
`client`) ends at the local levels — no plan, no fix, no review is sent to
Claude — unless the class is also in `privacy.allow_cloud`. The result says
so: `chain_end.cut = {kind: privacy, why: …}` and `privacy = {class, source,
cloud_allowed, private_weights, read_outside}`.

A local model that the gate marks `private_weights` (tuned on private material,
[PRIVACY.md](PRIVACY.md) §2) keeps the run at the local levels in every project,
`shareable` ones too, and `privacy.allow_cloud` does not change that.

The same holds from the moment when a worker's sandboxed command could read files outside the
project (`read_outside`, [CODING-AGENT.md](CODING-AGENT.md) §3): no plan, fix or review by
Claude after it, and Claude is not shown the change. A notice says so once.

The local workers search the knowledge base with private passages allowed (the
models are local); nothing the supervisor sees comes from the knowledge base.

## 5. Configuration — `agent.yaml`, `cascade:`

| Key | Default | |
|---|---|---|
| `models.fast`, `models.deep` | `gate-code-fast`, `gate-code` | levels 1 and 1b (`deep: ""` = no 1b) |
| `max_rounds`, `escalate_after`, `max_supervisor_calls`, `max_time_s` | 6, 2, 3, 3600 | §2 |
| `changes_to` | `fast` | `fast` or `deep` |
| `worker.max_steps`, `worker.max_time_s` | 40, 900 | per local round |
| `worker.idle_steps` | 10 | §2, *Only reading is stopped* |
| `worker.same_failure_runs` | 4 | §2, *The same failure again* |
| `worker.commands`, `worker.database_sockets` | `auto`, false | commands that no rule allows: refused or in a sandbox, and whether tests and checks run in it, `--commands` ([CODING-AGENT.md](CODING-AGENT.md) §3) |
| `checks.baseline`, `checks.output_chars` | true, 6000 | |
| `plan.enabled`, `plan.task_chars` | true, 2000 | |
| `review.local` | true | in a ladder, a local model reviews where Claude may not be asked ([LADDER.md](LADDER.md) §3); not in a plain cascade, `llm-gate new` or `add` |
| `review.enabled`, `review.lines`, `review.files`, `review.sample_rate`, `review.risk` | true, 300, 10, 0.0, built in | §2 |
| `supervisor.level2` | `{model: opus, edit: true, max_turns: 40, timeout_s: 1200}` | |
| `supervisor.level3` | `{model: fable, max_turns: 30, timeout_s: 900}` | |
| `supervisor.subscription_daily_calls` | 40 | 0 = no cap |
| `supervisor.extra_args` | `[]` | more `claude -p` arguments |
| `api_backup` | false | §3 |
| `api.purpose`, `api.daily_usd`, `api.models.level2`, `api.models.level3`, `api.max_tokens` | `cascade`, 1.0, `""`, `""`, 4096 | `""` = the Claude backend's default model |
| `api.max_usd_per_run` | null | §3, `--max-usd`; null = no limit of its own |
| `purpose`, `purposes` | `""`, `{}` | §3, `--purpose`; `purposes: {NAME: {subscription_daily_calls: N}}` |
| `slot`, `slot_wait_s` | `""`, 600 | the GPU slot a command-line run holds, `--slot`, `--slot-wait` ([SLOTS.md](SLOTS.md)) |
| `privacy.manifest`, `privacy.local_only`, `privacy.allow_cloud`, `privacy.projects` | `""`, `[private, client]`, `[]`, `{}` | §4 |
| `mcp.roots`, `mcp.max_steps`, `mcp.max_time_s` | `[]`, 30, 600 | §6 |

The `claude` executable is `claude.command` (shared with the launcher).

## 6. MCP worker tools

The gateway's MCP endpoint (`POST /mcp`) offers three tools that run **the
local levels only** (checks, fast and deep local model — never Claude) for an
agent behind the gateway, such as Claude Code or an IDE agent. They are
advertised only when `cascade.mcp.roots` lists at least one folder.

| Tool | Input | Returns |
|---|---|---|
| `local_generate` | `repo`, `spec`, optional `files`, `max_steps`, `max_time_s` | `status`, `diff`, `files_changed`, `checks` (name, command, status, exit code, output), `chain_end`, `review_wanted`, `levels`, `rounds`, `final`, `refused`, `refused_by_rule`, `tokens`, `wall_s` |
| `local_fix` | `repo`, `failure` (the failing output), optional `check` (the command, run again after the fix), `files`, limits | the same |
| `local_prepare` | `repo`, `question`, optional `max_files` (1–30), limits | `files` (path, why), `symbols`, `notes`, `passages` (shareable knowledge-base passages), `tokens`, `wall_s` |

* `repo` is an absolute path to the top of a git repository **inside one of
  `mcp.roots`** (symbolic links are resolved first); anything else is refused.
* A repository whose class stays local (§4) is refused: what these tools return
  goes into the caller's context, which may be a cloud model.
* The work happens in a throw-away worktree; **nothing is applied** — the
  caller reviews the diff and runs `git apply` itself. `local_prepare` is
  read-only (writes and commands are denied).
* The workers have no internet tools, also where `web.enabled` is true, unless
  `web.mcp_workers` is ([CODING-AGENT.md](CODING-AGENT.md) §11).
* They work on a repository whose checks fail already (as with `--fix-baseline`):
  the caller asked for exactly this work, and a failing test is often the task.
* Steps and time are capped by `mcp.max_steps` / `mcp.max_time_s`; one job runs
  at a time (a second call gets an error saying so).
* The local workers inside the gateway reach the gate like any client: through
  `gate_urls` with the gateway's own token.

## 7. Trace, cost and the JSON result

Every hop is one JSONL record under `<state>/agent/cascade/<id>.jsonl`
(mode 0600, strings redacted): `level`, `role` (`baseline`, `checks`,
`worker`, `plan`, `fix`, `review`), `model`, `route` (`local`, `subscription`,
`api`), `tokens_in`, `tokens_out`, `usd` (money spent: the API route only),
`usd_notional`, `verdict`, `seconds`, `detail`; plus a `start` and an `end`
record, and a `call` record before each subscription call (its hop has the same
`call`). `llm-gate code cost [--days N] [--json]` sums them per level and
route; `llm-gate code trace [ID] [--json] [--list]` shows one cascade.

`--output json` prints the headless result ([CODING-AGENT.md](CODING-AGENT.md)
§7: `version`, `session`, `status`, `stop_reason`, `exit_code`, `error`,
`final`, `model`, `project`, `worktree`, `files_changed`, `diff`, `commands`,
`refused`, `refused_by_rule`, `steps`, `tokens`, `tool_calls`, `tool_errors`, `wall_s`) with
`kind: "cascade"` and the cascade's own fields: `cascade` (the trace id),
`final_from` (the round that `final` is from: `round`, `level`, `model`, and `changed`:
`false` when the worker said it was done and that round left the files as they were, or
as they were before any work; `null` when no worker gave a last reply),
`wrong_tests` (the lines `WRONG TEST: …` with which a worker of any round called a test wrong),
`levels` (every hop), `by_level` (hops, tokens and dollars per level),
`worker_end` (why the last worker stopped: `done`, `max_steps`, `no_progress`, `time_limit`, …),
`no_change_reason` (§2; empty unless `no_change`),
`no_change_class` (why nothing was changed) and `levels_tried` ([LADDER.md](LADDER.md) §6),
`chain_end`, `privacy`, `fetched` (a worker's command had the network: the change may contain
fetched files), `checks`, `baseline`, `checks_before`, `checks_source`, `plan`,
`review` (`wanted` triggers, `done`, `rules: true` when the reviewer had the project's rules), `rounds`, `supervisor_calls`, `cost`
(`usd`, `usd_notional`), `cost_by_route` (`subscription`: `calls`,
`usd_notional`; `api`: `calls`, `usd` and `usd_unsettled`, the part of `usd`
that is an upper estimate), `purpose`, `notices`, `trail`, `applied` and
`applied_without_review` (§2, `unreviewed`).
Calls that did no work (a plan limit, no login, no budget) are not in `calls`.
When a run moved a branch, a tag, the stash, `HEAD` or the index of your repository, or
changed its `.git/config`, hooks or `info/`, the
cascade ends `failed` and `error` names it ([CODING-AGENT.md](CODING-AGENT.md) §3); the
diff is there, and `project_moved` has `why` and the `status` without that. `branch` is
`null`, but for a [job in the background](JOBS.md). The same when `.llm-gate/` or a file that a write rule denies changed in the
worktree, whatever changed it: `rules_changed` has `why` and the `status` without that, and
`--apply` does not apply it. The rules are read once, before the first round. When the changes in the worktree cannot be read, it ends `failed` with
`cut.kind: workspace` and the worktree stays (`worktree.path`). A secret-shaped file is one
line of the `diff`, without its content; `--apply` applies all of it.
A usage error (exit 2), also of a command line that cannot be read, has only
`version`, `kind`, `status: "error"`, `stop_reason: "usage"`, `exit_code` and
`error`.

## 8. Limits of this version

* Not yet measured on live models: thresholds are first guesses.
  `scripts/live-check-cascade.sh` runs the four reference scenarios (an easy
  task ends at level 1 with zero cloud tokens; a planted bug reaches level 2
  and stops there; a risky change is reviewed although its tests pass; a
  private project stays local).
* "Large" is measured by the task text's length or `--plan`, not by what the
  task turns out to need.
* In the interactive prompt, `/cascade [--plan] [--local-only] TASK`
  ([CODING-AGENT.md](CODING-AGENT.md) §1) takes its models from
  `cascade.models`, not from the session's `/model`, and shows no progress
  while it runs.
* Claude Code sessions that come in through the gateway's Anthropic door are
  not under this policy (they are Claude Code's own loop on the local models).

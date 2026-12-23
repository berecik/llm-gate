<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# The ladder: `llm-gate code --ladder`

One job, split over several levels of agents. A planner at the top splits the
job into tasks; each task runs as one cascade ([CASCADE.md](CASCADE.md)):
local models do the work, a supervisor debugs what they cannot; the project's
checks judge every step; at the end the whole change is checked and, when it
is risky or large, reviewed once more at the top.

```sh
llm-gate code --ladder -p "add CSV export to the report, with tests and docs"
llm-gate code --ladder -p "…" --output json     # the result as JSON (§6)
llm-gate code --ladder -p "…" --apply           # apply the diff when it is good
llm-gate code --ladder -p "…" --local-only      # never call Claude; a local model plans
llm-gate code --ladder -p "…" -m FAST --deep-model DEEP
llm-gate code trace                             # the last ladder and its tasks
```

`--allow`, `--deny`, `--keep-worktree` and `-C` work as for `--cascade`.
`--plan` / `--no-plan` do not apply: a ladder always plans. Your working tree
is untouched unless you pass `--apply`.

## 1. Who does what

| Step | Who | What |
|---|---|---|
| Split | level 3 (`cascade.supervisor.level3`), read-only; else a local model | a list of tasks with dependencies |
| Work | levels 1 and 1b: the local models, one cascade per task | the task, then fix rounds |
| Debug | level 2 (`cascade.supervisor.level2`), inside a task's cascade | fixes what the local levels could not |
| Judge | level 0: the project's checks | after every round, and on the whole change |
| Review | level 3 | the whole change, when a review trigger fires |

## 2. The split

The planner gets the job, the names of the project's files (up to
`ladder.outline_files`) and the result of the checks before any work. It
answers with at most `ladder.max_tasks` tasks:

```json
{"verdict": "split", "tasks": [
  {"id": "t1", "title": "…", "instruction": "…", "files": ["…"],
   "depends_on": [], "size": "small", "risk": "low"}]}
```

* `size: large` starts the task on the deep local model (level 1b) when the
  gate serves it (`ladder.large_starts_deep`); other tasks start at level 1.
* `risk: high` makes the final review certain.
* `files` is a hint to the worker, not a limit.
* A list with unknown or circular dependencies, repeated ids or too many tasks
  is sent back once with the reason.
* One task means the job is small: it runs as a plain cascade on your own words.

Claude is asked first, on the subscription and then through the API backup if
you enabled it. When it may not or cannot answer (privacy, `--local-only`,
budget, a plan limit, no login), the deep local model splits the job, else the
fast one, with writing and commands denied. When that gives no usable list
either, the whole job is one task. `planned_by` in the result says who planned,
and why not somebody higher.

**Checks that fail before any work.** A task passes only when *all* checks
pass, so the planner is told to put everything that makes them pass into the
first task, and every other task is made to wait for it.

## 3. Running and integrating

Everything happens in one *integration worktree*: a copy of the project's
current state that collects the finished tasks.

1. Tasks run in waves of up to `ladder.parallel` whose dependencies are done.
   Each gets its own worktree, made from the integration worktree.
2. When the whole wave has ended, the changes are applied in task order. If
   another task of the wave went first, the checks run again on both together.
3. A change that does not apply, or fails the checks together with the others,
   is taken back out, and its task is done again from the current state with
   the reason in its prompt (`ladder.max_repairs`). Nothing is dropped silently.
4. A failed task stops the tasks that depend on it. The others go on.
5. After the tasks the full checks run on the integration worktree, with any
   checks a task added. If they fail, that becomes one more task.
6. The whole change is reviewed at level 3 when a trigger fires. The changes
   the reviewer asks for become **one** more task, and the result is checked
   and reviewed again. Steps 5 and 6 share the bound `ladder.max_replans`.

Tasks are not reviewed one by one: a risky line would be paid for twice.

**Review triggers** are the cascade's ([CASCADE.md](CASCADE.md) §2), applied to
the whole change, and: a task the planner calls high-risk; a task that changed
nothing; a change to the checks' configuration (`pyproject.toml`, `Makefile`,
`package.json`, `conftest.py` and similar); tests removed or renamed.

A change that touches `.llm-gate/` (the project's checks and permissions) is
refused and its task fails. [`llm-gate new`](NEW-PROJECT.md) protects more files
(contracts, acceptance tests, lock files, the root `Makefile`): a task that
changes one, by whatever means, is done again (`ladder.max_repairs`), then fails.

## 4. Bounds, privacy and status

`ladder.max_time_s` and `ladder.max_supervisor_calls` hold for the whole
ladder; one call is kept back for the review. A call refused at once (a plan
limit, no login, no budget) does not use up the bound. Within a task the
cascade's own bounds still apply. Spending has no ladder limit of its own: the
API backup's daily cap and the Claude budget count every ladder and cascade
together ([CASCADE.md](CASCADE.md) §3), as does `subscription_daily_calls`.

The privacy class is decided **once, on the real project**, and handed to every
task. A project that stays local makes no supervisor call at any level: no
split, no fix, no review. A local planner is given no private passages from
the knowledge base, because the text of a task may later reach a supervisor.

| `status` | exit code | |
|---|---|---|
| `ok` | 0 | every task done, the checks pass, a wanted review approved |
| `failed` | 1 | a task failed or was skipped, the checks fail on the whole change, or the reviewer asked for changes that were not made |
| — | 2 | bad options or configuration |
| `unreviewed` | 3 | the checks pass, a review was wanted but could not be had |
| `no_change` | 4 | nothing was changed |

`--apply` applies `ok` and `unreviewed` results. A failed ladder is **never**
applied; its result holds the partial diff of the tasks that were done.

An approval through the API does not count when the change was too long to be
sent whole: that reviewer cannot open files, so the result is `unreviewed`.

## 5. Configuration — `agent.yaml`, `ladder:`

| Key | Default | |
|---|---|---|
| `max_tasks` | 8 | the most tasks a planner may return |
| `parallel` | 1 | independent tasks at once; 1 suits one GPU |
| `max_replans` | 1 | extra tasks after a failed final check or a review |
| `max_repairs` | 1 | per task: done again when its change does not fit |
| `max_supervisor_calls` | 8 | Claude calls of the whole ladder |
| `max_time_s` | 14400 | wall time of the whole ladder |
| `outline_files` | 300 | file names shown to the planner |
| `large_starts_deep` | true | `size: large` starts at level 1b |

Models, privacy, the API backup and the review thresholds are the `cascade:`
keys ([CASCADE.md](CASCADE.md) §5). `cascade.changes_to` also decides where an
extra task starts.

## 6. Trace, cost and the JSON result

A ladder has its own file among the cascade traces, with its own hops (split,
checks on the integration worktree, review) and one record per task that names
its cascades; each cascade keeps its own trace. `llm-gate code trace [ID]`
shows the ladder, then its cascades (`--json`: the ladder's records only).
`llm-gate code cost` counts every hop once.

`--output json` prints the fields of the headless result
([CODING-AGENT.md](CODING-AGENT.md) §7) with `kind: "ladder"` and:

* `ladder` (the trace id), `planned_by` (`level`, `model`, `route`, `why`);
* `tasks`: the planner's fields plus `status` (`ok`, `no_change`, `failed`,
  `skipped`), `error`, `started_at_level`, `chain_end`, `attempts`,
  `cascades`, `rounds`, `by_level`, `files_changed`, `final`, and for a failed
  task its `diff`;
* `levels` (the ladder's own hops), `by_level` and `cost` (with every task's);
* `chain_end`, `privacy`, `checks`, `checks_before`, `checks_source`,
  `review`, `replans`, `rounds`, `supervisor_calls`, `notices`, `trail`,
  `applied`.

## 7. Limits of this version

* **Not yet run on live models.** It is tested with a fake model server and
  scripted supervisors only. How well Claude splits a job for small models, and
  above all how well a local model does, is unknown. The defaults are guesses.
* A bad split costs time: tasks that cannot pass the checks on their own fail,
  however good the work is.
* The API route plans from file names alone; it cannot read the project.
* A wave waits for its slowest task before the next one starts.
* `parallel` above 1 needs a model server that answers several requests at once.
* A job that changes a file whose text is not UTF-8 fails.
* An interrupted ladder cannot be resumed.
* The ladder runs from the command line only; the MCP worker tools do not
  offer it.

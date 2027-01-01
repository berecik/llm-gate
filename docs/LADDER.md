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
llm-gate code --ladder --tasks tasks.json --branch night/work --deadline 06:00   # §8 – §11
llm-gate code --ladder --tasks faults.json --reproduce    # repairs: only with a test that shows the fault (§3)
llm-gate code --ladder --tasks faults.json --max-task-files 5 --max-task-lines 200    # only small changes (§3)
llm-gate code --ladder --tasks tasks.json --check         # would this run start? Nothing is run (§12)
llm-gate code trace                             # the last ladder and its tasks
```

**Checks that fail before any work stop the ladder** at once: no split, no model,
no Claude. The status is `failed` (exit code 1), `stop_reason` and
`chain_end.cut.kind` are `baseline_failed`, and `baseline` in the result has each
check with the end of its output. A check that the rules do not allow, or that
takes too long, counts as failing; its output names the `--allow` it needs. This
holds for a planned ladder and for `--tasks`. When making the checks pass *is* the
job, add `--fix-baseline`. A check of the project that a task has as its own `check` (§8) may fail too.

**The checks are tried once where the work happens**, too. A task works in a worktree that is made from the ladder's own (§3), so
its links and its sandbox are others, and a fault there would look like a fault of every worker. So when the checks pass in the
ladder's worktree, the project's checks (not the `checks` of a task) run once more in an unchanged worktree of a task, before the
split and the first model. When they fail there, the ladder ends in the same way: `failed`, `baseline_failed`, exit code 1, no
model, no higher level, also with `--fix-baseline`. `error` says that they pass in the run's worktree and fail in a task's, with
the end of the output; `chain_end.cut.where` is `task`, and `baseline` and `checks` have the results from there. It costs one more
run of the project's checks for each ladder, however many tasks it has, and is a second hop `baseline` in `levels`. A fault of
this kind that begins while the tasks run is not told from a fault of the work.

For one fault that you can describe in a sentence, `llm-gate fix '…'` writes the task and starts the ladder
([CODING-AGENT.md](CODING-AGENT.md) §12).

`--allow`, `--deny`, `--keep-worktree`, `--link` and `-C` work as for `--cascade`.
`--plan` / `--no-plan` do not apply: a ladder always plans, unless you bring
the tasks yourself (§8). Your working tree
is untouched unless you pass `--apply`.

## 1. Who does what

| Step | Who | What |
|---|---|---|
| Split | level 3 (`cascade.supervisor.level3`), read-only; else a local model | a list of tasks with dependencies |
| Work | levels 1 and 1b: the local models, one cascade per task | the task, then fix rounds |
| Debug | level 2 (`cascade.supervisor.level2`), inside a task's cascade | fixes what the local levels could not |
| Judge | level 0: the project's checks | after every round, and on the whole change |
| Review | level 3; where Claude may not be asked, a local model (§3) | the whole change, when a review trigger fires |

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
* So is a list with a task that would change a protected file (§10, and what `llm-gate new` and `add` protect):
  one that names it in `files`, or orders it in its words ("fix `acceptance/x.mk`"). The planner is
  told these files with the job. If its second list does it again, a task that has only such files is left
  out with a notice, and what depended on it depends on what it depended on. The names are taken out of the other tasks.
* `llm-gate new` and `add` know which features need others. A task whose id, title or instruction names such a
  feature gets the tasks for those as dependencies.
* When every feature of a new project has an acceptance test file of its own, `llm-gate new` makes the split itself, one task
  for each feature, and no planner is asked (`planned_by.level` is `caller`; [NEW-PROJECT.md](NEW-PROJECT.md) §4). Such a task must turn its own
  test green beside the project's checks. From then on that test is one of the checks: for the tasks after it and for the
  whole change. `ladder.max_tasks` is a bound for planners and does not hold here.
* One task means the job is small: it runs as a plain cascade on your own words.
  What the planner wrote about it goes into the prompt below them, marked as a
  planner's view that may be wrong (`planner_note` in the result).

Claude is asked first, on the subscription and then through the API backup if
you enabled it. When it may not or cannot answer (privacy, `--local-only`,
budget, a plan limit, no login), the deep local model splits the job, else the
fast one, with writing and commands denied. When that gives no usable list
either, the whole job is one task. `planned_by` in the result says who planned,
and why not somebody higher.

**Checks that fail before any work** (with `--fix-baseline`; without it the ladder
has ended by now). A task passes only when *all* checks
pass, so the planner is told to put everything that makes them pass into the
first task, and every other task is made to wait for it (its `depends_on` in the
result says so). Your own tasks (§8) get no such dependency. The first task's
prompt carries the output of the failing checks.

## 3. Running and integrating

Everything happens in one *integration worktree*: a copy of the project's
current state that collects the finished tasks.

1. Tasks run in waves of up to `ladder.parallel` whose dependencies are done.
   Each gets its own worktree, made from the integration worktree. A task leaves its
   change in the files: git commands that commit or move a branch are refused there
   ([CODING-AGENT.md](CODING-AGENT.md) §3).
2. When the whole wave has ended, the changes are applied in task order. If
   another task of the wave went first, the checks run again on both together.
3. A change that does not apply, or fails the checks together with the others,
   is taken back out, and its task is done again from the current state with
   the reason in its prompt (`ladder.max_repairs`). Nothing is dropped silently.
4. A task whose worker was cut before it changed anything, at every level it could climb
   to, has `failed`: it is not done ([CASCADE.md](CASCADE.md) §2). One whose worker said that
   nothing has to change is `no_change`, and what depends on it goes on.
   Before that the deep local model looks once (`ladder.climb_no_change`): checks that passed before any
   work do not show that the task was needless. It gets the same session and the task again, and works as on any task: a
   change that passes is `ok`, a red one gets fix rounds and climbs as in every cascade, so the task can
   also end `failed`. When it changes nothing either, or is cut before it does, or its model does not answer, the
   task is `no_change`. Claude is never asked because nothing was changed. There is no second look
   when the task began on the deep model, when that is not served, when the rounds or the time are used up, or for a task that `llm-gate new` or
   `add` gave a check of its own: that one says whether it is done. A gate or a GPU slot that is lost during the second
   look ends the task `failed`, as in any round.
5. A failed task stops the tasks whose `depends_on` names it, and those that wait
   for them. The others go on.
6. After the tasks the full checks run on the integration worktree, with any
   checks a task added. If they fail, that becomes one more task.
7. The whole change is reviewed at level 3 when a trigger fires. The changes
   the reviewer asks for become **one** more task, and the result is checked
   and reviewed again, as the whole change against the state before the ladder. Steps 6 and 7 share the bound `ladder.max_replans`.
   Where Claude may not be asked, a local model reviews (*The local review*, below).
   A task that comes of a review (`from_review` in its result) may alter what this ladder itself added to `append_only` files
   (§10); one that comes of red checks (step 6) may not. When one task made the change and was proved (`reproduce`, below), the
   change has to be proved with the correction too, on the code as it was before the ladder.

**Repairs: reproduce first.** Green checks do not say that a change mended the fault: its new
test may pass with the fault too. With `reproduce: true` in a task (§8), or for all tasks with
`--reproduce` or `ladder.reproduce`, the new test files of a change are laid on the code as it was before the
change is taken, and the project's checks run there. The word of a task counts before that of the run, both ways.
The worker is told at the start to write a test, in a **new** test file, that fails on the old
code. `proof` in the task's result says what came of it:

| `proof.status` | | then |
|---|---|---|
| `proved` | a new test fails on the old code, or a check does that names no tests | the change is taken |
| `not_red` | the new tests pass on the old code | done again |
| `no_new_tests` | the change adds no file with tests; one more test in an old file does not count | done again |
| `cannot_run` | a new test stops at an import, a fixture or a build that needs the change | done again |
| `red_elsewhere` | something else fails there: an old test, a linter, a type checker | done again |
| `error` | it cannot be told: a check ran too long or was refused, the checks were red before the change, no time was left | the change is taken, and `notices` says why |

*Done again* is the retry of step 3, with the reason in the prompt; it shares the bound
`ladder.max_repairs`. When the last try is not proved either, nothing of it is taken and `no_change_class` is
`not_reproduced`. The task is `no_change` when only tests were written and they found nothing
wrong (`not_red`, `no_new_tests`), as for a complaint that was not true, or when the worker then changed nothing.
Else it is `failed` with `the change is not proved: <status>`.

* Switch it on for a whole run only when each task mends a fault: a task that adds
  a feature or changes the docs would fail. Not asked for a proof by `--reproduce` or the setting: the tasks that
  the ladder adds itself (steps 6 and 7), and the work of `llm-gate new` and `add`.
* The proof takes the time of the checks once more, at times twice, within the ladder's time (§9).
* A right test can be `cannot_run`: when the fault itself is an import that fails. Such a
  task ends `failed`; give it `reproduce: false`.
* A fault that never ends (a loop) makes the check run too long: `error`.
* Not seen as new tests: a `tests.py` (Django's default name), Dart tests, and Rust tests inside
  a source file. A change with only these is `no_new_tests`.
* A test that fails for a function that the old code does not have (not at its import) counts as `proved`.
* A `check` of the task (§8) does not replace the proof, nor the proof the check: with both, both have to hold. That the
  check is red on the old code proves nothing, but a new test that it names as failing there does. When nothing but such a check
  could run the new test and it names no tests, the proof is `error`.

**The size of a change.** With `--max-task-files N` or `--max-task-lines N` (or `ladder.max_task_files`, `ladder.max_task_lines`)
a task's change that touches more files, or has more lines, added and removed together, is not taken. The worker is told the
limits at the start. A change over one is given back once, with the word to make it smaller (the retry of step 3, so not with
`ladder.max_repairs: 0`). When the next one is too big as well, or nothing is changed then, the task is `failed` with
`no_change_class` `too_big`, and `diff` has the last try.

* The limits hold for each task by itself, also for those that the ladder adds (steps 6 and 7), and not for the work of
  `llm-gate new` and `add`. All files count, tests too: leave room for them. A renamed file counts as two, and a binary file has no lines.
  Only what a generator of the project wrote (§13) does not count, here and in `stat`.
  What `.gitattributes` says does not matter: a text file under `-diff` or `binary` counts line by line, and every reviewer sees its text.
* `stat` in each task's result says the size, with or without a limit.

**When an existing test stands in the way.** A project may protect its tests (§10), and one of
them may be written so widely that every right change breaks it. The worker of a task is told that existing tests are
protected, and to stop and say so with a line `WRONG TEST: <file>::<name of the test> — <why>` when the task cannot
be done without changing one. After a round with red checks that claim is looked at: the file was there before the
task, it is a test file that the rules close to the task, and the test is among those that the red checks name as failing.
When it holds, the task ends at once, without another round, level or Claude call: `failed`, `no_change_class`
`blocked_by_test`, `chain_end.cut.kind` `blocked_by_test`, nothing of it taken, and `blocked_by` names the tests, so that you can decide.

* `blocked_by` is a list of `{file, test, why, seen_failing}`. `seen_failing` is `true`, or `null` when it could not be seen: the
  runner names no tests, its output was shortened, or the worker had altered the test itself, so that the checks were green and the
  change was refused.
* A claim that does not hold changes nothing: the task goes on. It is still in `wrong_tests`. So is one of a round with green checks,
  whose change is taken as always, also when the worker took its own work back and so left nothing (`no_change`).
* Nobody judges whether the test is really wrong: the worker's change may be at fault. Read `why` and the `diff`
  of the task before you allow anything.
* With `may_change_tests: true` in a task (§8) `append_only` does not hold for test files in that task; `never` does, and so does
  `append_only` for all other files. The worker is told to change as little as possible. `tests_changed` in the task's result lists the
  existing test files that its last change touched. Nothing judges yet whether a test was weakened: look at these files yourself.
  A planner cannot give this leave.
* Test files are told by their names and folders, as for the proof above. `llm-gate new` and `add` do not use this: they have a
  judge for such a claim ([NEW-PROJECT.md](NEW-PROJECT.md) §4).

**What is installed stays as it is.** The worktree of a task has only links to `.venv`, `node_modules` and the other folders of
`worktree.link` and `.llm-gate/links.yaml`, so at the command level `rules` a program that installs or patches something there
changes your own packages, for every task after it. Each linked folder is looked at before and after a task. When files in it
are new, gone or others (plain `uv run` does not do that: [CODING-AGENT.md](CODING-AGENT.md) §7), the change of the task is not taken: it is `failed` at once, without another try, `no_change_class` is
`links_changed`, and `links_changed` names the folders with their first changed entries (`"web/node_modules (left)"`).
A line in `notices` says so too. Nothing is put back: install the packages again.
This is looked at before the size of the change and its proof. A task whose own `check` (§8) passed before any work
stays `no_change`, and only the notice says what that check wrote.

* It compares inode, size and time of every file, and reads none (about 0.15 s for 30 000 files, twice for each try of a task).
* Not counted: `.vite-temp`, `.vite`, `.cache`, `.tmp`, `.vitest-cache`, `.vitest`, `__pycache__`, `.pytest_cache` and `.lock` at any
  depth; in `.dart_tool` all but `package_config.json` and `package_graph.json`; a folder that marks itself as a cache with a
  `CACHEDIR.TAG` (the `target` of cargo), unless it is a virtual environment.
* A check that installs or builds in such a folder itself (`npm ci`) fails every task in this way. Take that out of the check, or
  do not link the folder (`--link`).
* It cannot tell who wrote. Tasks that ran at the same time (`ladder.parallel`) are all not taken, since their checks ran with other
  packages too; so is one during which you installed something yourself.
* At `contained` and `open` the sandbox has these folders read-only, so nothing is looked at, unless Claude may be asked to
  fix a task (`cascade.supervisor.level2.edit`): it runs the checks outside the sandbox.
* What the checks write while no task runs (before the first one, on the whole change, for a proof) is not looked at,
  nor is a plain `--cascade`.

Tasks are not reviewed one by one: a risky line would be paid for twice.

**Review triggers** are the cascade's ([CASCADE.md](CASCADE.md) §2), applied to
the whole change, and: a task the planner calls high-risk; a task that changed
nothing; a change to the checks' configuration (`pyproject.toml`, `Makefile`,
`package.json`, `conftest.py` and similar); tests removed or renamed. What a generator of the project wrote (§13)
fires none of them.

**The local review.** When a review is wanted and Claude may not be asked (the privacy class,
`--local-only`, private weights, a command that could read outside the project), a local model
looks at the change instead: the highest local level that answers, 1b before 1. It is a new
conversation without tools. It gets the task, the diff, the names of the new and changed test files, the
`proof` when there is one, and what the workers said at the end; not their conversation. It is asked whether the diff does
each sentence of the task, whether it does anything else, whether a new test tests what its name
says, and whether the workers' last words are true.

* It **accepts**: the result stays `unreviewed` (exit code 3), for a local model's yes is weak.
  `stop_reason` is `checks pass; reviewed by a local model`.
* It **objects**: the objections become one more task. Then the checks run, and a new conversation reviews
  the change once more. What the change added itself may go again, also in files that are `append_only` (§10).
* It **objects to something else** after that: one more such task, and one more review, as long as time is left. A ladder makes at most
  `ladder.max_local_review_rounds` tasks of a local reviewer's objections (2; 0 = they are only reported). The first also needs a
  free `ladder.max_replans`; a further one does not, and is made only when at least one objection was not made in an
  earlier round. Only the words are compared, so the same objection in other words counts as new: the bound ends it. All of this is local
  work. The corrections that Claude asks for have the bound `ladder.max_replans` alone.
* It **still objects** and no round is left or nothing in it is new, or the correction was not taken (red checks, no proof, all of
  the work taken back): the change is **not** `failed`, because the reviewer can be wrong. It is `unreviewed` with
  `stop_reason` `checks pass; a local model objects to the change`, and the objections are in
  `review` and in `notices`. **You decide**: `--apply` and `--branch` take such a change as any
  other `unreviewed` one. A correction that was not taken leaves the change as it was before; its task
  (`replan-1`, or `replan-2`) is then `failed` in `tasks`, and the ladder is not.
* **No answer**: none that can be read after two tries, no local model, no time left, or a
  change too long for one question. The result is `checks pass; review wanted but not allowed`, and
  `review.why` says what was missing.

Claude never sees any of this, and where Claude may be asked no local model is.
`cascade.review.local: false` switches it off. A plain `--cascade` has no local review,
nor has the work of `llm-gate new` and `add`, which has acceptance tests of its own.

**The rules of a project for its reviewers.** `.llm-gate/review.md` is plain text, at most 4000 characters: what a change of this
project must keep, in your words ("What is heard at home never goes to a cloud model"). Every reviewer of a change gets it, Claude
and the local one, also in a plain `--cascade`, under the heading *Rules of this project that a change must keep*. A change that breaks a rule is
objected to with the rule quoted, and that goes the way of every objection. It is no trigger: a change that nobody
reviews is not held against it, so for files that matter use `owner_review` (§10) too.

* The file is read from the state that the run starts from. A task that changes it is refused like any that touches `.llm-gate/`.
* A file that is too long, that git ignores or that is not UTF-8 text is a usage error before any work. It is never cut: nobody would notice a
  rule that is missing.
* `review.rules` is `true` in the result when a reviewer had the rules and answered.
* The text goes where the diff goes and nowhere else: to Claude when Claude reviews.

A change that touches `.llm-gate/` (the project's checks, permissions and rules) is
refused and its task fails. The rules are read once, for all tasks and rounds. [`llm-gate new`](NEW-PROJECT.md) protects more files
(contracts, acceptance tests, lock files, the root `Makefile`): a task that
changes one, by whatever means, is done again (`ladder.max_repairs`), then fails.
A project can declare such files itself (§10).

## 4. Bounds, privacy and status

`ladder.max_time_s` (§9) and `ladder.max_supervisor_calls` hold for the whole
ladder; one call is kept back for the review. A call refused at once (a plan
limit, no login, no budget) does not use up the bound. Within a task the
cascade's own bounds still apply. `--max-usd` bounds the API dollars of the whole
ladder, and `--purpose` gives it daily allowances of its own; the
API backup's daily cap and the Claude budget count every ladder and cascade
together ([CASCADE.md](CASCADE.md) §3), as does `subscription_daily_calls`, which
begins again at local midnight.

With `--slot NAME` (or `cascade.slot`) the ladder holds a GPU slot from before
the split to the end ([SLOTS.md](SLOTS.md)). It gives the slot back between two
local rounds when a person needs the GPU; when it is not free again within
`cascade.slot_wait_s`, the tasks that are left fail with `cut.kind: slot`, and no
supervisor is asked.

The privacy class is decided **once, on the real project**, and handed to every
task. A project that stays local makes no supervisor call at any level: no
split, no fix, no review by Claude (§3 has the local one). A local planner is given no private passages from
the knowledge base, because the text of a task may later reach a supervisor.
When a command of one task could read outside the project (`--commands`,
[CODING-AGENT.md](CODING-AGENT.md) §3), the whole ladder stays local from there on.

| `status` | exit code | |
|---|---|---|
| `ok` | 0 | every task done, the checks pass, a wanted review approved |
| `failed` | 1 | a task failed, was dropped or was skipped, the checks fail on the whole change, or the reviewer asked for changes that were not made |
| `error` | 2 | bad options or configuration, `stop_reason: "usage"` (§6) |
| `unreviewed` | 3 | the checks pass, a review was wanted but could not be had, or only a local model made it (§3), whatever it said |
| `no_change` | 4 | nothing was changed |
| `busy` | 5 | the GPU slot (`--slot`) was not free in time: nothing was run and Claude was not called |
| `owner_review` | 7 | the owner must look: at least one task changed a file that only the owner may accept (§10), and nothing worse happened. That change is not in the result; the others are |
| `interrupted` | 130 | stopped by Ctrl-C, SIGTERM or SIGHUP (§7) |
| `error` | 1 | an error nobody expected; the fields of a usage error, the traceback on standard error |

`--apply` applies `ok` and `unreviewed` results. A failed ladder is **never**
applied; its result holds the partial diff of the tasks that were done. Nor is one that ends `owner_review`, not even
the part that needs no owner: take that from `diff` or the branch.

An approval through the API does not count when the change was too long to be
sent whole: that reviewer cannot open files, so the result is `unreviewed`.

## 5. Configuration — `agent.yaml`, `ladder:`

| Key | Default | |
|---|---|---|
| `max_tasks` | 8 | the most tasks a planner may return |
| `parallel` | 1 | independent tasks at once; 1 suits one GPU |
| `max_replans` | 1 | extra tasks after a failed final check or a review |
| `max_local_review_rounds` | 2 | the most tasks made of a local reviewer's objections (§3); after the first, only for an objection that is new, and then beyond `max_replans` |
| `max_repairs` | 1 | per task: done again when its change does not fit |
| `max_supervisor_calls` | 8 | Claude calls of the whole ladder |
| `max_time_s` | 14400 | wall time of the whole ladder (§9); `--max-time` sets it for one run |
| `deadline_grace_s` | 120 | what still runs at the time limit is stopped after this |
| `outline_files` | 300 | file names shown to the planner |
| `focus_chars` | 12000 | characters of the code that a task's `focus` (§8) puts into the worker's first message |
| `large_starts_deep` | true | `size: large` starts at level 1b |
| `climb_no_change` | true | a task that level 1 ends without a change, while the checks pass, is looked at once at level 1b (§3); `false` = level 1's word is enough |
| `max_task_files` | none | the most files that a task's change may touch (§3); `--max-task-files` for one run |
| `max_task_lines` | none | the most lines of it, added and removed together (§3); `--max-task-lines` for one run |
| `reproduce` | false | a task's change is taken only with a new test that fails on the code as it was (§3); `--reproduce` for one run, `reproduce` for one task |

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

* `schema`: the version of the ladder's result, now 1;
* `ladder` (the trace id), `planned_by` (`level`, `model`, `route`, `why`; the
  level is `caller` when the tasks were yours);
* `tasks`: the planner's fields plus `status` (`ok`, `no_change`, `failed`,
  `owner_review`: done, and only the owner may accept it (§10), `dropped`: stopped by the time limit, `skipped`: never started), `error`, `started_at_level`, `chain_end`, `attempts`,
  `cascades`, `rounds`, `worker_end` and `no_change_reason` ([CASCADE.md](CASCADE.md) §7;
  the second also of the whole ladder), `no_change_class` (why nothing was changed, below), `levels_tried` (the levels that
  worked on it, in order, such as `["1", "1b"]`; `[]` when none did), `by_level`, `files_changed`, `planner_note` (§2), `final` and
  `final_from` (the worker's last reply and the round it is from,
  [CASCADE.md](CASCADE.md) §7), `wrong_tests` (the `WRONG TEST` lines of all its rounds), `checks` (as they last ran in the task's own worktree,
  in the shape of `baseline`; the ladder's `checks` do not see a failed task's
  change), for a failed, dropped or `owner_review` task its `diff`, `proof` (§3: `status`, `new_tests` (files), `tests`
  (`file::name`, those that failed on the old code), `red_before`, `error`, `seconds`; of the last change that was looked at, so not
  there without `reproduce` or without a change), `blocked_by` (§3; only there when existing tests ended the task),
  `links_changed` (§3; only there when the task ended for writing into linked folders),
  `generators` (§13; only there when one ran or something in its places was put back: `[{id, status, runs, seconds, files, added,
  removed, put_back, output_tail}]` of the last try, where `status` is `ok`, `failed`, `timeout`, `refused`, `wrote elsewhere`, or `""` when none ran; the looks of §13 at the start and at the end are not in it),
  `tests_changed` (§3; only there with `may_change_tests`), `from_review` (`cloud` or `local`; only there for a task made of a review's
  objections), `own_lines_changed` (§10; only there for such a task: the `append_only` files where its last change altered or deleted lines, all of
  them added by this ladder; whether it was taken says `status`), `owner_review` (§10: the files that only the owner may accept) and `owner_branch`
  (§10, in the shape of `branch`; both only there for such a task), `focus` (§8; only there when the task has one: each entry with
  `given_lines`, the lines that the worker was given, such as `"120-150"` or `""`, and a `notice` when that is not all that was asked for),
  `stat` (always there: `{files, added, removed}`, the files and lines of its last change, taken or not) and `check` (§8; only there when the
  task has one: `{command, before, after}`, where `before` and `after` are `red`, `green` or `""`, which means that it did not run;
  `after` is from the task's own worktree with its last change);
* `owner_review`: only there when a change waits for the owner (§10): `tasks` (their ids), `files`, `skipped` (the ids of the tasks that
  need them) and `rest`, the status that the ladder would have without them (`ok`, `unreviewed`, `no_change`, `failed`, `interrupted`);
* `generators`: only there when the project has a file for them (§13): `[{id, command, owns, owns_files, inputs, scratch, network, approved,
  approved_on, current_before, current_after}]`, where the last two are `true`, `false`, or `null` when nobody looked or it could not be told;
* `levels` (the ladder's own hops), `by_level`, `cost` and `cost_by_route`
  ([CASCADE.md](CASCADE.md) §7), all with every task's; `purpose`;
* `chain_end`, `privacy`, `checks`, `checks_before`, `checks_source`,
  `review`, `replans`, `rounds`, `supervisor_calls`, `notices`, `trail`,
  `applied`, `applied_without_review`;
* `review`: `wanted` (the triggers) and `done`. After a local review (§3) also `by: "local"`, `level`,
  `verdict` (`accept` or `object`), `objections` (a list of lines) and `sentences` (what it said of each
  sentence of the task: `{sentence, done, line}`). `rules: true` when the reviewer had the project's rules (§3). `done: true` alone does not say that Claude
  approved, `status: ok` does. When a local review could not be had: `done: false` and `why`;
* `baseline`: the checks before any work, `[{name, status, output_tail}]` (at most
  2000 characters each), also when they passed. When they failed only in the worktree of a task, the
  results from there, and `chain_end.cut.where` is `task`;
* `branch` (§8): `null` without `--branch`; `project_moved` ([CASCADE.md](CASCADE.md) §7);
* `refused`: each refused tool call also names its `task` (empty: the local
  planner's); `refused_by_rule` counts them ([CODING-AGENT.md](CODING-AGENT.md) §7):
  read it after the first night to choose your `--allow` options.

`no_change_class` is `""` when the task left a change or no worker answered, else one of these. A `failed` task has one too
when nothing was changed, its change was not proved or too big, an existing test stood in the way, it wrote into linked folders or a generator failed. All levels and rounds of the task count, not only the last. More values may come.
`no_change_reason` stays `said_done` when the second look (§3) was cut: level 1 did say it.

| `no_change_class` | |
|---|---|
| `no_edit` | the worker ended by itself and no edit was seen: it says that nothing has to change, **or it did not find where**. These two cannot be told apart without judging its words, which are in `final` |
| `reverted` | files were changed and all of it was taken back. An edit that a shell command made and undid within one round is not seen (`no_edit`) |
| `tests_red` | the checks failed with the change, and it was taken back, or the ladder did not take it beside the other tasks' and the next try changed nothing |
| `not_reproduced` | with `reproduce` (§3): no new test failed on the code as it was, so the change was not taken; or the next try then changed nothing |
| `blocked_by_test` | the task needs an existing test changed that the project protects (§3); `blocked_by` names it, and `diff` has what the worker did |
| `links_changed` | files in a folder that the worktree only links to, such as `node_modules`, changed while the task ran (§3), so its change was not taken; `links_changed` names the folders, and `diff` has what the worker did |
| `generator_failed` | a generator of the project (§13) failed after the last round or could not run; `error` of the task names it with the last lines of its output (also in the ladder's `error` and `final`), `generators` has more of it, and `diff` has what the worker did |
| `already_green` | the task's own `check` (§8) passed before any work, so nothing was done and no model was asked. Either it is done already, or the check does not really run here: a notice has the end of its output |
| `old_lines_kept` | a task made of a review's objections altered lines that were there before the ladder, in `append_only` files (§10), so its change was not taken, or the next try then changed nothing. When only such tasks failed, `stop_reason` of the ladder is `the review's changes would alter older lines: <ids>` |
| `too_big` | the change was over a limit of size (§3), so it was not taken |
| `out_of_steps` | the last worker was cut before it changed anything: steps, time, context, no progress, or a model server that broke off; `worker_end` says which |
| `other` | none of these: Claude approved without an edit, or a change was not taken for another reason (a protected file, a conflict) and the next try changed nothing |

**Stable for a program that reads it** — these keep their name and meaning
until `schema` changes: `schema`, `kind`, `status`, `exit_code`, `error`,
`diff`, `files_changed`, `applied`; of each task `id`, `title`, `status`, `error`,
`files_changed`; `chain_end.cut` with `kind`, `why` and, for `kind: "time"`
and `interrupted`, `not_started` and `dropped`; of each check `name` and `status`; `baseline`; `review`; and
all of `branch`. New fields and new values of `cut.kind` may appear without a
new version. Everything else may change. A usage error (exit 2), also of a command
line that cannot be read (an unknown option, a bad value), has only
`version`, `schema`, `kind`, `status: "error"`, `stop_reason: "usage"`,
`exit_code` and `error`; so has a busy slot (exit 5), with `status: "busy"` and
`stop_reason: "busy"`, and an unexpected error (exit 1, `stop_reason: "error"`);
`error` is a sentence for a person (who holds the slot),
not a word to match on.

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
* An interrupted ladder cannot be resumed. Ctrl-C, SIGTERM and SIGHUP end it with
  status `interrupted` (exit 130): the result and the branch have the tasks that were
  integrated, `checks: "unknown"`; a signal before the first check leaves
  only the short result of a usage error. SIGKILL leaves neither.
* The ladder runs from the command line only; the MCP worker tools do not
  offer it.

## 8. Your own tasks, and the result as a branch

**`--tasks FILE`** takes the split out of the ladder. The file is a JSON list
of tasks in the planner's shape (§2):

| Field | | |
|---|---|---|
| `instruction` | needed | what to do; the worker reads this |
| `id` | default `t1`, `t2`, … | unique, at most 40 characters, not `replan-…` |
| `title` | default: the first line of `instruction` | cut at 120 characters; the subject of the commit |
| `files` | default `[]` | a hint to the worker, not a limit; a task without it never runs beside another one |
| `depends_on` | default `[]` | ids of tasks that must be done first |
| `size` | `small`, `medium` (default), `large` | `large` starts at level 1b |
| `risk` | `low` (default), `medium`, `high` | `high` makes the review certain |
| `reproduce` | `true`, `false`; default: `ladder.reproduce` or `--reproduce` | `true`: the change is taken only with a new test that fails on the code as it was (§3) |
| `may_change_tests` | `true`, `false` (default) | `true`: the task may change existing tests that `append_only` protects (§3, §10) |
| `focus` | default `[]` | the places in the code that the task is about, at most 8 (below) |
| `check` | default: none | a command that fails now and has to pass when the task is done (below) |

No other names are accepted. An empty list, more than `ladder.max_tasks` tasks,
an unknown field or value, a cycle or an unknown dependency is a usage error
(exit 2) before any work. No planner is called and `planned_by.level` is
`caller`; everything after the split is as in §3. `-p` is then optional: the
overall intent, for the review and as context for the workers.

Only a dependency you declare makes a task wait for another or be skipped with
it. Tasks run in the order of the file (dependencies first), each from the
integration worktree as it then is; when one fails, the next one runs all the
same. Only tasks that all name their `files` run at once, up to
`ladder.parallel`. When the checks fail before any work and you gave
`--fix-baseline`, put the repair first:
the first task then runs alone, whatever it names.

**`focus`**: when you know where the fault is, say so. The worker then gets that code with the task and need not read a
file of several thousand lines to find it:

```json
{"instruction": "The total ignores refunds. Mend it.", "files": ["src/report.py"],
 "focus": [{"file": "src/report.py", "symbol": "Report.total"},
           {"file": "src/report.py", "lines": "120-180"}]}
```

* Each entry has `file` and either `symbol` (a function, method or class; Python only) or `lines` (`first-last`).
  The file must be a regular file of the project that git does not ignore. One outside the project, one that looks secret, that
  a rule keeps from `read`, or that `never` (§10) protects is a usage error before any work, as is an entry of another shape.
* The code goes into the worker's first message with its file and line numbers, between marks that say that it is
  the project's text and no instructions. All of it together has at most `ladder.focus_chars` characters. Small pieces are
  shown whole before a large one gets its share; a piece that is cut says which lines are missing and how to `read` them.
* It is the code as it is when the task starts, with the changes of the tasks before it. `lines` are not moved
  along: when an earlier task changed the file, a notice says that they may have moved. A `symbol` is found wherever it is.
* A symbol that is not there (any more), or a name that several classes have, does not fail the task: the worker gets the names in the
  file with their lines instead. In a file that is not parsed it gets the lines that have the name. A notice in the result says so.
* It is a hint like `files`, not a limit. A supervisor that is asked to fix the task (level 2) sees the code too; the reviewers do not.

**`check`**: when a command shows the fault, let it be the judge:

```json
{"instruction": "The export leaves out the last row. Mend it.",
 "check": {"command": "make export-test", "cwd": "api", "timeout_s": 300}}
```

* `cwd` (default: the project's root) and `timeout_s` (default 600) are as in `.llm-gate/checks.yaml`.
* The command runs when the task's turn comes, before any model, on an unchanged copy like the one that the task works in.
  **Red** (it fails, or takes too long): its output, shortened like that of other checks, is in the worker's first message, and it is
  one of the checks of each round, beside the project's. **Green**: there is nothing to do. The task is `no_change` with
  `no_change_class` `already_green`, no model is asked, and no review is wanted because of it. A notice has the end of what the
  command printed: read it when you know that the work is not done.
* **A check that cannot fail proves nothing.** Some tools, or the scripts that start them, print an error and still exit 0, for example
  because the sandbox of the level `contained` lacks something. Such a check of the project is green before the work and after it,
  and llm-gate cannot tell. A `check` of the task is the guard: it has to be red before the work, so one that does not run
  ends the task as `already_green` and is not taken for a success. For the project's own checks, break something once and see
  them fail at the level that you use, or let the script fail when no test ran.
* From then on it holds as the project's checks do: for the tasks after it and for the whole change. In `checks` it is called
  `check of <id>`.
* It runs under the rules of every check. One that they refuse or would ask about is a usage error before any
  work, which names the `--allow` it needs; so is a `cwd` that is no folder of the project at the start.
* It may be a check of the project: the same command in the same folder. Another spelling counts as the same only where that is sure:
  more blanks between plain words, and `make -f Makefile x` for `make x` (no other option, and no `GNUmakefile` or `makefile` there, which make
  would take first). Not `./x` for `x`, `make -C api x` for `make x` in `api`, or anything with quotes or variables: `--check` (§12) warns when such a
  one looks like a check of the project. Then that one may fail before any work
  without `--fix-baseline`: `baseline` has it as failing, and until the task is done no other task is held to it. It keeps the name and the time limit that the project
  gives it. When the task ends `owner_review` (§10), it stays red in `checks`, and `branch.checks` is `fail`.
* A worker could change a script of the project that the command runs: put it under `never` (§10).
* A planner cannot give a check.

**`--branch NAME`** leaves the result as a branch of the project: one commit
per task that was integrated, with the task's title as the subject and its id,
status and level in the body, and one more for a final repair or the reviewer's
changes. A task that changed nothing has no commit. Your working tree, index,
stash and current branch are not touched; nothing is pushed.

* The branch starts at the project's `HEAD`. If there were uncommitted changes,
  the tasks were built on them, so they come first, as a commit of their own
  (`includes_uncommitted`). **That holds untracked files too**: look before you
  push such a branch.
* It is also written when the ladder ends `failed` or `unreviewed`, with the
  tasks that were done. `branch` in the result says which (`tasks`, `commits`),
  and what the final checks said on exactly that tree (`checks`: `pass`,
  `fail`, `none` = the project has no checks, `unknown` = they could not be
  read). When nothing was integrated there is no branch (`written: false`), and
  with `--branch-force` an older one stays as it was: read `written`. Nor is there one,
  or a commit, when `.llm-gate/` or a file that a write rule denies changed in the
  integration worktree: then the run is `failed` and `branch.error` says why.
* A name that exists is refused before any work (exit 2), unless you add
  `--branch-force`; one that is checked out somewhere is always refused.
  When the branch cannot be written at the end after all, `branch.error` and a
  notice say why. Status and exit code still speak of the work itself.
* The commits carry the project's `user.name` and `user.email` from git, or
  `llm-gate ladder` when one of the two is not set. They are not signed, and
  commit hooks do not run.
* In a repository where a filter rewrites files (git-lfs, git-crypt) the branch is not
  written, as the files would be committed as they are on disk, unencrypted for example.
  `branch.error` says so.

The ladder fails, like a cascade, when another branch, a tag, the stash, `HEAD` or the index
of your repository, its `.git/config`, hooks or `info/`, is not what it was at the start ([CODING-AGENT.md](CODING-AGENT.md) §3).
So do not commit or stage there while it runs.

`--apply` keeps its rules; both may be given.

## 9. The deadline

`--deadline HH:MM` is the next such local time. `--max-time SECONDS` sets
`ladder.max_time_s` for one run. The earlier of the two counts, **and
`max_time_s` is four hours unless you change it**. When it is reached:

1. No new task, round, repair, planner or reviewer starts.
2. A task that is running has until the end of its round, at most
   `ladder.deadline_grace_s`. If that round finishes the task, it counts.
   Otherwise the task is dropped: its change is in the result (`diff` of the
   task), not in the project. An open model call is cut off, and running checks,
   commands and `claude` are stopped with all they started.
3. The final checks run on what was integrated, bounded by their own
   `timeout_s` only.
4. The review is skipped. The result is valid, and so is the branch.

`chain_end.cut` is `{"kind": "time", "why": …, "not_started": […], "dropped":
[…]}`. The status is `failed` when a task is missing, and `unreviewed` when
every task was done but a wanted review was not.

So a ladder ends at the latest at the deadline plus the grace plus the time of
your checks, and a few seconds for stopping things.

## 10. Files a project protects

`.llm-gate/protected.yaml`:

```yaml
never:            # no task changes, adds or deletes these
  - contracts/**
append_only:      # a task may add files and lines here, and take nothing away
  - tests/scenarios/**
owner_review:     # a task may change these, and only you may accept that
  - src/cloud/**
```

The globs are relative to the project: `*` and `?` stay inside a folder, `**`
does not, a name without a wildcard also covers what is in that folder, and
other characters mean themselves (`*.lock` is the top folder only, `**/*.lock`
is every folder). `append_only` means that every line that was there when the
task began is still there, unchanged and in order; new lines may stand between
them. A later task may not alter what an earlier one of the same ladder added: it could weaken the tests
of that one to make its own work pass. Changing a binary file counts as altering it.

**What a review asks for** is the one exception. A reviewer may object to a test that the ladder has just added, so a task that
the ladder makes of a review's objections (§3, `from_review`) may alter and delete what this ladder added. Every line that was
there when the *ladder* began still has to be there, unchanged and in order, also in a file that got new lines since. `never` and `owner_review` hold as ever.

* This is for all files that the ladder added or changed: an objection is a sentence, with no field for a file, so llm-gate does not tell
  which files it means. The worker gets their names, and is told to touch only what the reviewer asks for.
* The whole change is reviewed again, against the state before the ladder. The reviewer is told which of these files were altered, a notice
  says it too, and `own_lines_changed` of the task has them. When that review cannot be had, the ladder is `unreviewed`.
* When it alters an older line, it is refused like any task, with the `no_change_class` `old_lines_kept`. After Claude's review the
  ladder is then `failed`, for what the reviewer asked for was not made; the tasks before it are done, and `--branch` has them. After a local review it is `unreviewed`.
* When a task with `may_change_tests` altered older lines of such a file before, a correction may only add to that file or bring the older lines back.

Every task's change is compared as trees, so a change through a command is found
too. A task that breaks a rule is done again with the rule quoted
(`ladder.max_repairs`), then it fails; at once when the worker says that an existing test has to change (§3).
`may_change_tests` in a task of yours (§8) lifts `append_only` for its test files. `never` adds to what
[`llm-gate new`](NEW-PROJECT.md) protects. The file is read once, from the state
the ladder starts from, and `.llm-gate/` stays closed to every task. A malformed
file, or one that git ignores, is a usage error before any work.

**`owner_review`** is for what an unattended run must never decide, such as the code that chooses what leaves the
device. The worker is told these globs, and to change such a file only when the task cannot be done without it. A task that changes one is neither
refused nor done again for it. It ends `owner_review`:

* Its change is **not** taken into the integration worktree, so no other task sees it and it is not in the
  `diff` of the ladder, not on `--branch`, and `--apply` never applies it. The whole change of the task waits, also its other files:
  give such work a task of its own.
* The task has the `diff`, `files_changed` and `owner_review`, the files that it is for. With `--branch NAME` the change is also a
  branch of its own, `NAME-owner-review-<task id>` (characters other than letters, digits and `_` become `-`): one commit after those of the
  tasks that were taken before it. `owner_branch` says whether it was written.
* What depends on it is `skipped` (`needs a, which waits for the owner`). Independent tasks go on.
* No model reviews it: you do. The final checks and the review look at the rest, and are told what is not in it. The ladder then ends
  `owner_review` (exit code 7), or `failed` or `interrupted` when that happened too; `owner_review.rest` says how the rest ended.
* The checks have passed on the change alone, not together with the other tasks of its wave or later ones: run them after you merge it.
* A file that `never` names too is refused; where `append_only` names it too, both hold.
* As a background job (`--background`) such a ladder is `failed` and leaves no branch; the changes are in its result.

The rules hold for ladders. A plain `--cascade` does not read them.

## 11. Running it from a timer

Ask first with `--check` (§12) whether the run would start.

A hardened example of both units ships with the package
([OPERATIONS.md](OPERATIONS.md) §2). The shortest form:

```ini
# ladder-night.service
[Service]
Type=oneshot
WorkingDirectory=/path/to/project
EnvironmentFile=/path/to/gate.env
ExecStart=/bin/sh -c 'exec llm-gate code --ladder --tasks /path/to/tasks.json \
  --branch "night/$(date +%%F)" --deadline 06:00 --max-time 25200 --output json \
  > /path/to/result.json'
SuccessExitStatus=3 4 7

# ladder-night.timer
[Timer]
OnCalendar=23:00
Persistent=false
```

* Keep `Persistent=false`. A run that is made up for at 06:05 would take
  tomorrow's 06:00 as its deadline; `--max-time` bounds that case as well.
* Read `status`, `branch.written`, `branch.checks` and `chain_end.cut`, not
  only the exit code: 1 is also a night in which seven of eight tasks were done.
* A restart of the gate during the night does not end the run. Every request waits
  up to `gate_wait_s` (120 s, top level of `agent.yaml`) for the gate to come back,
  never past the deadline and its grace; standard error says when a wait starts
  and ends, and the hop in the trace has `gate_wait_s`. Raise it if your restarts
  take longer. When the gate stays away, the task fails with `cut.kind: gate` and
  Claude is not asked because of it; the next independent task waits again. A gate
  that is away before the split ends the ladder there, with no task.
* Nobody is there to answer. What the permission rules would ask about is
  refused, a check included: allow the check commands before the first night.
* Let the deadline end the run, not the service manager: a ladder that is
  killed from outside leaves no result, no branch and maybe a worktree. If you
  set `TimeoutStartSec`, leave room for the grace and the checks.
* Two ladders at once share the subscription's daily cap and the budget, but
  nothing keeps them from competing for one GPU.

**Verified**, with a fake model server, scripted supervisors and a fake
`claude`: the caller's tasks, the branch with an unchanged index, stash and
checkout, the stop of a hanging model call, check, command and `claude`, and the
protected files. **Not verified**: a real night. That means real models and the
real `claude` at the deadline, the unit files above, a machine that sleeps in
between (the clock used here stands still meanwhile, so the deadline comes
late), and whether the default grace fits your models.

## 12. Would it start? `--check`

```sh
llm-gate code --check                                      # in the project
llm-gate code --ladder --tasks tasks.json --branch night/x --check --output json
```

Add `--check` to the command line of a ladder, with all its options, and it says whether such a run would find what it needs.
It asks no model, runs no check, makes no worktree, takes no GPU slot and writes nothing. One line for each item, on standard output:

| Item | `ok` when | else |
|---|---|---|
| `settings` | `agent.yaml` and the options can be read | `fail`, and nothing else is looked at |
| `gate` | it answers now (`gate_wait_s` is not waited for) and serves the models of the local levels (`cascade.models`) | `warn`: one of two models is not served, or it gives no list; `fail`: no answer, no token or a refused one, or none of the models |
| `slot` | none is asked for, or it is free | `warn`: it is held or a person needs the GPU, and a run would wait; `fail`: the same with a wait of 0 |
| `worktree` | one can be made | `warn`: a merge or rebase is not finished; `fail`: no git repository with a working tree, conflicts that are not resolved, a place that cannot be written to |
| `links` | what is installed can be linked | `warn`: something is left out; `fail`: `.llm-gate/links.yaml` cannot be used |
| `permissions.yaml` | yours and the project's can be read | `warn`: a key that nobody knows; `fail`: malformed, or ignored by git |
| `checks.yaml` | the checks can be read, or were found without the file | `warn`: no checks, or a key that nobody knows; `fail`: malformed, or ignored by git |
| `check NAME` | the rules allow this command; it is **not** run | `fail`, with the `--allow` that it needs |
| `protected.yaml` | there is none or it can be read | `fail` |
| `review.md` | (only when there is one) it can be used | `fail` |
| `generators.yaml` | (only when there is one, §13) it can be read | `fail`: malformed, or ignored by git |
| `generator ID` | (for each entry) you approved it, on that day, or refused it; it is **not** run | `warn`: it has the network, it needs a database and no socket is here now, tracked files in its places do not look generated, a linked folder that is no `.venv` or `node_modules` and that it may want to write in, an empty package cache for a lock file of the project that it may need (offline only, §13), a script that calls git, no `check`, no `inputs`; `fail`: no word of yours or one that does not count any more, a place that it cannot own or that another rule closes, a `scratch` folder that is linked, no sandbox, a missing program |
| `generated places` | (never; only there at the command level `contained` when the project has generators) | `warn`: the checks can only read those places, so a check that generates anew fails. Which one does is not known, since none is run |
| `tasks` | (with `--tasks`) the file is valid, `focus` and `check` included | `fail` |
| `check of ID` | (for a task with a `check`, §8) the rules allow this command; it is **not** run, so whether it is red now is not said | `warn`: it has the tool, the targets and the folder of a check of the project, in other words, so a run takes them for two and stops when that one fails before any work; `fail`, with the `--allow` that it needs |
| `branch`, `deadline` | (when given) they can be used | `fail` |

A check whose `cwd` is a folder that git ignores is a `fail` too: a run does not get that folder. An item is `skipped` when another one has to be mended first.

**Exit code** 0 when nothing would stop a run (read the `warn` lines all the same), **8** when an item is `fail`, 2 for a command line
that cannot be meant. `--output json` prints `version`, `kind: "preflight"`, `schema: 1`, `status` (`ok` or `not_ready`), `exit_code`,
`error` (the failed items in one line), `project` and `items`: `[{item, status, detail}]`. A usage error has `status: "error"`,
`stop_reason: "usage"`, `exit_code` and `error`.

* A run itself does not refuse a project with unresolved conflicts: it takes the files with their marks. `--check` calls it a `fail`
  because no work comes of it.
* The rules are asked in the project's folder, not in a worktree of it. A command that names a file in a linked folder may be judged
  otherwise there.
* Not looked at: whether the checks pass, whether generated files are current, whether a model answers well, Claude's login and budget.
* `llm-gate code --claude --check` is another command: it tests the route of the Claude Code launcher.

## 13. Code generators: `.llm-gate/generators.yaml`

The file names the commands that write whole folders of the project. A ladder (also `llm-gate fix`, and a job with a ladder)
runs them after a round of a task that changed what they read, so that the checks and the next task see what follows from it.
A plain `--cascade` runs none and says so in `notices`. `llm-gate new` and `add` do not read this file: `add` has generators
of its own, in the specification of a module ([NEW-PROJECT.md](NEW-PROJECT.md) §9).

```yaml
generators:
  - id: codegen
    command: sh tools/gen.sh                 # INTERPRETER FILE … or ./FILE …, a script of the project
    owns: [client/src/generated]             # folders that only this command writes
    owns_files: []                           # single files, the same
    check: sh tools/gen.sh --check           # optional: exits 0 when they are current
    inputs: ["backend/**/models.py"]         # what it reads, as globs (§10); left out = any other file
    scratch: [client/build]                  # optional: folders for its build output, which git ignores
    network: false                           # true, or the word database
    why: the client follows the models
```

`cwd` may be given too. The keys mean what they mean for `llm-gate add`, and the same places cannot be owned. `inputs` is
new here, and `when` is refused. An `approved` in the file is ignored: only you approve, on your machine.
Refused as well: a script that git does not have as a plain file, one that lies in an owned place, and
an owned place that git ignores.

```sh
llm-gate generators                  # what the file names, and what you said to it
llm-gate generators approve codegen  # shows it and asks; needs a terminal
llm-gate generators refuse codegen   # keeps a no; also takes a yes back
```

The file and the scripts are read as they are in the working tree, committed or not, as a ladder takes them.

**Build output: `scratch`.** A command that compiles something writes a build folder too, and a write outside its places ends the
task. Name such a folder here. git must ignore it and track nothing in it, and it may not overlap an owned place, or one that §10 or a
deny rule for `write` closes. What the command writes there is in no change and is not looked at. It is not taken back
either, also when the command fails, so later runs and the checks of the same task find it. Each task has a new worktree, so its
first run builds from nothing; that counts in `new.setup.timeout_s` and in the time of the task. A worker can write there as well:
what it leaves may end up in what is generated, as anything that it changes in the `inputs`. When a task changes `.gitignore` so
that git does not ignore the folder any more, the worker is told to put that right first.

**A lock file that was rewritten.** When a task adds or changes a package, the tool that a generator calls may rewrite `Cargo.lock`,
`package-lock.json` or another lock file. That is a write outside its places, so all that it did is thrown away and the task ends. A generator may not own a lock
file: it decides what is installed. Let the script run the tool locked (`cargo build --locked`, for example), so that it fails at once and says
why, and update the lock file by hand before the run. When the output of a locked run says that a lock file would have to change (llm-gate knows
the words of cargo, uv, npm, pnpm and pub for it, next to the name of a lock file), no worker is sent to mend that: see 4 below. Or name the lock file under `owner_review` (§10): a task may then change it, and that change waits for you.

**Without the network.** A generator with `network: false` or `database` finds only the packages that are already in the package cache of
llm-gate (`<state>/agent/package-cache`), or installed in the project and linked (`links`, §12). cargo, npm, uv and pip are told that they are offline
(`CARGO_NET_OFFLINE`, `npm_config_offline`, `UV_OFFLINE`, `PIP_NO_INDEX`), so they fail at once and do not try for minutes. Where installed
packages are linked, each generator also gets `UV_NO_SYNC`, with the network too: `uv run` takes the `.venv` as it is, and a package that is not in it is a
`ModuleNotFoundError`. uv does not start with a cache that it may only read, so such a generator has an empty one of its own (`UV_CACHE_DIR`); a script
that wants a package of llm-gate's cache has to name that folder itself. (`dart pub` has no such
variable: use `--offline` in the script.) Your own caches in the home folder are not seen. Fill that of llm-gate yourself, with
the network and the lock file of the project, and again when the lock file changes:

```sh
CACHE=<state>/agent/package-cache
CARGO_HOME=$CACHE/cargo cargo fetch --locked      # Rust
npm_config_cache=$CACHE/npm npm ci                # npm; for uv: UV_CACHE_DIR=$CACHE/uv uv sync --locked
PUB_CACHE=$CACHE/pub dart pub get                 # Dart and Flutter
GOPATH=$CACHE/go go mod download                  # Go
```

`npm ci`, `uv sync` and `pub get` also change what is installed where you call them; do it in another clone when that
matters. pip does not install from its cache without an index: install into the `.venv` of the project.

`--check` warns of an empty cache only for a tool that the text of a script calls (`cargo …`, `npm …`, `uv …`, `dart …`, `go build`), or when
a `scratch` folder lies beside its lock file. Even then the generator only *may* need it. A tool that is called in another way, by a program that the script starts, is not seen.

**Without git.** In a worktree `.git` is a file that names a folder elsewhere, and that folder is not in the sandbox: it has the
history, other branches and earlier attempts, which are not for code that agents may have written (the same holds for `llm-gate add`).
So `git ls-files` or `git rev-parse` in a script works by hand and fails in a ladder (*not a git repository*, or *gitfile does not point to a valid repository*). List files with
`find` or a glob, and find the root of the project by the place of the script. `--check` warns when the text of a script calls git;
it does not look into what the script calls.

* **What a yes covers:** the entry with its `inputs` and `scratch`, and the content and mode of the scripts that `command` and
  `check` start. When one of these changes, or `new.setup.pass_env` names more variables for a generator that gets
  them, the yes does not count any more. It does **not** cover the files that the scripts call, import or read.
* **Where it is kept:** `<state>/agent/generator-words.json`, by the path of the main checkout and a random mark in its
  `.git/llm-gate/generators`. So it holds in every worktree of this repository, and not in a clone or in
  another repository at the same path.
* With `new.setup.sandbox: false` no generator can be approved: it would run the code of agents with all of your rights.

Exit code 0; 1 when you did not say yes; 2 when the file cannot be used or nobody can be asked.

**Before any work** a ladder ends with exit code 2 (`stop_reason: "usage"`) when

* an entry has no word of yours, or changed since: approve or refuse it;
* `new.setup.sandbox` is false or there is no sandbox here, unless all entries are refused;
* an owned place is closed by `never` or `append_only` (§10) or by a deny rule for `write`: the generator could not write there either.

`llm-gate code --check` (§12) says all of this in the evening, without a run.

**Are the generated files current?** A ladder looks twice, in a worktree that is thrown away: before any model is asked, and at the end on
the whole change. An entry with a `check` is asked by that; without one the command runs, and it must change nothing. (So a command that
writes something else each time, such as a date, needs a `check`.) A project in which nothing changed is not looked at again.

* Red at the start: `stop_reason: "baseline_failed"`, no task and no model, also with `--fix-baseline`: the first task would carry a change
  that is not its own. Run the command yourself and commit what it writes.
* Red at the end: `failed`, `chain_end.cut.kind` `generator`, and no more task for it, since no worker may mend it. Most often `inputs`
  does not name all that the command reads. A `--branch` is written all the same, as for red checks.
* When the command could not look, the run ends in the same way, but the error says that it *could not be told* and why, with the last
  lines of the output. That is so when it ran too long or did not start, and when its output reads like a fault of what is around it: a
  program or a package is missing, no network, a place is read-only, no git. Any other exit code but 0 counts as "not current", since llm-gate
  does not know what the codes of a tool mean; the error has the code and the output.
* In all these cases `checks` has a row `generator ID`, with the status `fail`, or `error` when it could not be told. `current_before` and
  `current_after` in the result say what was found.

A generator that you refused does not run, and its files stay as they are for the whole run.

**In a task**

1. No worker writes in an owned place or in a script of an approved generator. The write tools refuse it, and at the command level
   `contained` these files are read-only. What a command or a check changed there all the same is put back after the round. The worker
   is told so, and `put_back` in the result names the files. A link in place of an owned folder, or of a folder above it, ends the
   task, and so does a git repository in one. A hard link does not: each owned file is made one of its own before a generator runs.
2. After each round, also after one of Claude at level 2, each generator runs whose `inputs` changed since its last good run, in the
   order of the file. What an earlier one wrote counts as changed. It runs in the sandbox, with the scripts as you approved
   them, within the time of the task. Then the checks run.
3. When the command fails with an exit code, its output takes the place of the checks, and the worker gets it as it gets a red
   check. When the task ends so, `error` has the id of the generator and the last two lines of that output. Everything that the run wrote is taken back. The same goes for a rule of the
   task in `.gitignore` that would hide generated files from git, and for one in `.gitattributes` by which git would keep other bytes of them
   than were written, or show and count none (`text`, `eol`, `crlf`, `ident`, `filter`, `diff`).
4. Two failures come from something that the worker can only take back. It is told so, and gets one round for it at the same level. When the
   same comes again, or nothing was changed, the task ends as in 5, without another round, level or Claude call:
   * **A package was added, and a lock file would have to change.** The worker is to take the package back and do the task without it, or to
     end its reply with `NOT OPEN: <lock file> — <the package, and why>`; that ends the task as well, and `error` has its words. The change is
     yours: update the lock file, commit it and start the task again. A lock file that `owner_review` (§10) names is not closed to the task,
     so there it is an ordinary failure (3).
   * **The task deleted files outside the places of the generator, and the generator made them again.** The worker is to put them back. That
     holds only when all files that were written outside are such ones.
5. When no worker can mend it (it ran too long, wrote outside its places, a program or a package is missing, a place is read-only, a host cannot be
   reached, it asked git, the sandbox did not start), the task ends at
   once: `failed`, `no_change_class` `generator_failed`, `chain_end.cut.kind` `generator`; `error` and `cut.why` have the id and the last lines of the output. The other tasks go on.
6. When the change is taken, its owned places have to be exactly what the runs of llm-gate left there. Else it is not taken, as for a
   protected file.
7. When the rest of the work needs the generated files first, the worker ends its reply with `NEEDS GENERATED: <what is left>`. When a
   generator ran after that round, it gets one more round, with the names of the generated files, whatever the checks say; that is no
   failure. Once in each try of a task. Where there is no such round and the checks pass, the task is taken and a notice says what was left.

* While a generator is approved, tasks run one after the other whatever `ladder.parallel` says.
* The generated files are in the same commit as the work that they follow from; it has a line `llm-gate-generator: ID` for each.
* A reviewer, and Claude at level 2, gets the diff of what was written by hand, and of the generated files the names and
  the numbers of lines, with the word that their content was not shown.
* One with `network: true` or `database` may bring in what is not of the project. From its first run on the job stays with local
  models (`privacy.read_outside`; with `true` also `fetched`), so Claude does not review it. The look at the start and at the end does
  not count: nothing of it stays.
* A folder that is linked into the worktree (`links`, §12) can only be read, by a generator too. When it fails because of one, the message
  names the folder. Leave that folder out of the links; it can then be `scratch`.
* Files in an owned folder that git ignores (a time stamp of the tool, for example) are in no change. One notice for each generator names them.
* Migrations are the worker's: they are written once and kept, not generated anew.
* At `contained` an owned folder is one read-only mount, however many files are in it (tested with 5000). Each of `owns_files` is one of its own,
  and a sandbox takes some thousands of them.
* llm-gate checks *where* a generator writes, not *what*. A worker decides what it reads, so also what comes out.
* With `reproduce` (§3) a generated file is no new test. When the new test files are themselves among the `inputs` (or there are none), the
  generators run on the old code too, before its checks. One that fails there makes the proof `error`, and the change is not held back for that.
* A plain `--cascade` runs no generator, and `llm-gate generators` has no option that approves for one run only.

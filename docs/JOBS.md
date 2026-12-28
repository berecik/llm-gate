<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Work in the background: `llm-gate job`

```sh
cd my-project
llm-gate job start -- add a --verbose flag to the CLI and test it
llm-gate job list
llm-gate job show 3f9a1c        # the id, or a beginning or an end of it
```

`start` returns at once. The work goes on without the terminal, also after the shell is
closed, and ends in a **new local branch** of the project. Your working tree, index and
current branch are not touched, nothing is pushed, and no service is restarted. A short
notice says that the job ended (§5).

The same from the other commands: `llm-gate do --background WORDS…` and
`llm-gate code -p TASK --background`.

## 1. What runs

| Where | What | The result |
|---|---|---|
| in a git repository | a [cascade](CASCADE.md) in a worktree of its own; with `--ladder` a [ladder](LADDER.md) | the branch `job/<id>-<words of the task>`, when the checks pass |
| in another folder | one run of [`llm-gate do`](DO.md) **in the folder**, with its undo journal | the folder; `llm-gate do --undo ID` takes it back |

In a repository `llm-gate do --background` is a cascade, too, not a `do` run.

Nobody can be asked: an action that would ask is **refused** and listed, as in every
headless run ([CODING-AGENT.md](CODING-AGENT.md) §7). A job has the rules, the privacy
class, the limits of money and Claude calls and the fallback of the same run in the
foreground, and no others.

| Option of `start` | |
|---|---|
| `-C, --cwd DIR` | the project (default: the current folder) |
| `-m, --model NAME`, `--allow KIND:PATTERN`, `--deny KIND:PATTERN` | as in `llm-gate code` |
| `--max-time S` | seconds of work, instead of the run's own limit; never more than `jobs.max_time_s` |
| `--wait S` | how long it may wait for its turn and the GPU slot, together (default `jobs.wait_s`) |
| `--no-memory` | without the notes of earlier runs, also where `memory.workers` is `recall` ([MEMORY.md](MEMORY.md) §8) |
| `--json` | the job as JSON |
| `--ladder`, `--plan`, `--no-plan`, `--local-only`, `--deep-model`, `--fix-baseline`, `--link`, `--purpose`, `--max-usd`, `--slot` | in a repository: as in `llm-gate code --cascade` / `--ladder` |
| `--apply-when-green` | in a repository: §3 |
| `--max-steps N`, `--here` | in another folder: as in `llm-gate do` |

What can be known to be wrong (an unknown purpose, a bad rule, a folder that `do` refuses)
is a usage error (exit code 2) at `start`, and there is no job. With `code --background`,
`--apply` means `--apply-when-green` and `--slot-wait` means `--wait`; `--tasks`,
`--branch`, `--deadline`, `--resume`, `--continue`, `--worktree`, `--keep-worktree` and
`--remember` (a job keeps no notes) are refused.

## 2. The commands

| | |
|---|---|
| `job list [--all]` | the jobs of this project; `--all`: of every project |
| `job show ID` | how it stands; at the end: files, checks, refusals, the branch and how to look at it, take it or drop it |
| `job log ID [-f]` | what it wrote; `-f` goes on until it ends |
| `job wait ID [--timeout S]` | waits for the end; the exit code is the job's, or 75 when the time was over first |
| `job stop ID` | ends it with all it started; its work so far stays as `change.patch` |
| `job branch ID` | writes a branch that was held back (§3) |
| `job drop ID [--branch]` | forgets an ended job. Its branch stays and is named; `--branch` deletes it too, **merged or not**, and prints the command that brings it back. A branch that you have moved on is never deleted |
| `job prune` | forgets old jobs (`jobs.keep`, `jobs.keep_days`), never a branch; every `start` does it, too |

All take `--json`.

| Status | |
|---|---|
| `queued` | waits for its turn, or for the GPU slot (`waiting`: `turn`, `slot`) |
| `running` | at work |
| `done` | the result is good. Also: not reviewed although a review was wanted (exit code 3), nothing had to be changed (4), done with refused actions in a plain folder (3) |
| `failed` | the checks fail, the worker was cut before it changed anything, or an error; the change is in `change.patch` |
| `refused` | nothing was run: its turn or the GPU slot did not come in time (5), or the settings are wrong (2) |
| `stopped` | by `job stop` or a signal (130) |
| `lost` | its process is gone and wrote no end: it was killed, or the machine was switched off. `job stop` then keeps the change as a patch and removes the worktree |

## 3. The branch, and the working tree

The branch is written at the very end, only for a result that is `ok` or `unreviewed`: one
commit for a cascade, one per task for a ladder. It starts at the `HEAD` of the moment the
job **began to work**, not of `start`. Changes that were not committed at that moment are
its first commit ([LADDER.md](LADDER.md) §8 has the rules, git filters included). `job
show` names the commands:

```
branch job/20260101-101500-3f9a1c-add-a-verbose-flag (unmerged)
look:  git diff main...job/20260101-101500-3f9a1c-add-a-verbose-flag
take:  git merge job/20260101-101500-3f9a1c-add-a-verbose-flag
drop:  llm-gate job drop 20260101-101500-3f9a1c --branch
```

**When you commit, stage or make a branch in the project during the job**, the run ends
`failed`: llm-gate cannot tell your change from one that the model's commands made
([CODING-AGENT.md](CODING-AGENT.md) §3). The work is not lost. `job show` says that only
this was wrong, and `job branch ID` writes the branch on your word. Edits to files are no
such change. A second job of the same project that ends meanwhile
(`jobs.max_running` above 1) is one: its branch is new.

**`--apply-when-green`** also applies the result to the working tree. Only when the status
is `ok`, the tree is clean (untracked files count, whatever `status.showUntrackedFiles`
says) and was so at the beginning, and `HEAD` is still the same
commit. Otherwise the branch is there and `job show` says why it was not applied. Nothing
is staged or committed in your tree.

## 4. The queue and the limits

There is no daemon. Each job is a process that waits until fewer than `jobs.max_running`
older jobs are under way, then for its GPU slot (`--slot`, `cascade.slot`;
[SLOTS.md](SLOTS.md)), if there is one. A running job gives the slot back to a person as
any other run does.

`agent.yaml jobs`:

| Key | Default | |
|---|---|---|
| `max_running` | 1 | jobs at work at once on this machine |
| `wait_s` | 86400 | how long a job waits for its turn and the slot |
| `max_time_s` | 21600 | the most a job may work; 0 = only the run's own limit. Five minutes later it is stopped |
| `notify` | true | a notice at the end (§5) |
| `notify_via` | `auto` | `local`: by this machine's `notify.yaml`; `gate`: through the gate; `auto`: local, and when notices are off here, the gate |
| `keep`, `keep_days` | 50, 30 | the ended jobs that are kept; `keep_days: 0` = any age |

The limits of the run itself (`cascade.max_time_s`, `ladder.max_time_s`, `do.max_time_s`)
hold as well.

## 5. The notice

At the end the owner gets one sentence ([OWNER-NOTICES.md](OWNER-NOTICES.md)), when notices
are on. They may be on only where the gate runs: as a service with a configuration of its
own, or on another machine. So when they are off here, the job hands the sentence to the gate
it works with (`POST /v1/notify`, the same addresses in the same order, the same token; three
seconds for each, ten in all). `jobs.notify_via` (§4) allows only the one or the other way. A
notice that cannot be delivered changes nothing about the job.

`job show` says what became of it: `notice: sent (local)`, `sent (gate)`, `held (gate)`,
`dropped (local: duplicate)`, `off (gate: …)` when the gate has notices off, too, or `failed
(gate: …)`. In `job.json` that is `{"status", "via", "reason"}`, where `queued` is "sent".

The sentence may be spoken in a room, so:

* a project of class `shareable`: the project's name, the task (cut to 80 characters), and
  the branch or the reason;
* **any other class** (`private`, `client`, `unmarked`, `unknown`, also a plain folder), and
  work of a model marked `private_weights`: *a background job in NAME finished: ok*, or
  *failed*. No task, no file, no branch, no reason. **A gate on another machine does not get
  the name either**, only *a background job ended well*, or *failed*. Another machine is every
  address that is not `localhost` or a loopback address, also a name or a network address of
  this one. A tunnel that listens on `localhost` counts as this machine.

The class is looked up again when the notice is made, and the stricter of the two counts: a
project that you mark `private` while its job waits is not talked about.

A good end has the priority `low`, a bad one `normal`, so none is spoken in quiet hours.
There is none for a job that was stopped. The gate drops the same sentence within
`dedupe_s`, so of two jobs without a name that end alike shortly after each other only the
first is heard. The words are in the language that is set here, and the gate marks them with
the one that is set there: keep the two the same.

## 6. Files

`<state>/agent/jobs/<id>/`, for your user alone (0700, files 0600):

| | |
|---|---|
| `job.json` | the state; replaced as a whole at each step |
| `log` | the steps as `-v` prints them, keys removed |
| `result.json` | the result of the cascade, the ladder or the `do` run |
| `change.patch` | the change, for `git apply`; also a partial one. **It is the real change**: a secret-looking file, which `result.json` only names, is in it |
| `alive`, `stop` | locks and marks of the program |

`job show`, `job log` and `job list` print control and invisible characters as `�`, so what a
model wrote cannot steer your terminal; `--json` and the files have them as they are.

`job.json` and `log` hold the task as you wrote it. A program reads `job show ID --json`:
`status`, `exit_code`, `outcome` (the status of the run), `reason`, `branch` (`name`,
`written`, `commit`), `applied`, `not_applied`, `notice`, `files`, `result`.

## 7. Limits

* A process that ends all of a user's processes ends a job, too: a shutdown, a logout with
  `KillUserProcesses=yes` in systemd's `logind.conf`, or stopping the unit that started it.
  The job is then `lost` or `stopped`, and is not started again.
* On Linux nothing that a job started outlives it, even when it is killed with SIGKILL. On
  macOS that holds for `job stop`, not for a SIGKILL from outside.
* The environment and the settings are those of `start` and of the moment the job begins:
  the first is copied, the second read again.

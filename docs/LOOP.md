<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# The continuous loop: `llm-gate-loop`

One command for a nightly timer. It looks after the index, sums up how the coding
models were used, re-weighs the search and, only when you switch it on, trains a new
version of your coding model, measures it against the current one and puts it into use
or throws it away. In the morning there is one short report.

Everything is off until `loop.yaml` says `enabled: true`; training
(`retrain.enabled`) and putting a new model into use (`promote`) have switches of
their own. Without `promote` a better model waits and the report says "would promote".

llm-gate brings no trainer and no model server. You give it four commands (§3).

```sh
llm-gate-loop run --dry-run        # what would be done now; writes and starts nothing
llm-gate-loop run                  # one night
llm-gate-loop run --until 05:30    # a night that begins now, whatever `window` says
llm-gate-loop status [--json]      # the model in use, the cycle, the last report
llm-gate-loop resolve              # the path of the model your server may load
llm-gate-loop promote ID           # take a model that "would promote"
llm-gate-loop rollback             # back to the previous model, then to the base model
llm-gate-loop abandon              # give the cycle under way up; a promotion is taken back
```

`run` ends with 0 (also when there was nothing to do), 1 when a step failed, 2 for the
configuration, 3 when another run, or a program left over from a killed one, is still
going. Code: `src/llm_gate/loop/`; tests: `tests/test_loop.py`,
`tests/test_loop_decide.py`.

## 1. A night

1. **Index** (`steps.index`): `check` looks whether the last full index run is recent
   (`llm.yaml health.index_max_age_h`), for a site that has a timer for it; `run` runs
   it; `off`.
2. **Usage** (`steps.usage`): requests, failures, tokens and tool calls per model in
   the last seven days, when `llm.yaml gateway.usage_log` is on ([PRIVACY.md](PRIVACY.md) §2).
3. **Tune** (`steps.tune`): `llm-gate-rag tune`, every `tune_every_days`. When it ends
   with 75 (not every test question could be embedded) the step is `not now`, neither
   ok nor failed: the report says that it was skipped, and it runs again the next night.
4. **Retrain** (`retrain.enabled`): a *cycle*, which may take several nights (§2).

A step that fails does not stop the others.

```ini
# llm-gate-loop.service
[Service]
Type=oneshot
ExecStart=%h/.local/bin/llm-gate-loop run
TimeoutStopSec=10min

# llm-gate-loop.timer
[Timer]
OnCalendar=*-*-* 00:55
Persistent=false
```

`Persistent=false` matters: otherwise a missed night starts in the morning. Set
`window` as well. A run up to two hours before the window waits for it; outside it no
cycle is begun or gone on with.

## 2. A cycle

`dataset` → `training` → `evaluating` → `decided` → `promoting`, and it ends as

| | |
|---|---|
| `live` | the new model is in use |
| `would_promote` | it is better, but `promote` is off (or was switched off before a promotion was finished), the gate does not mark the live model `private_weights`, or the current model changed meanwhile |
| `kept` | the current model stays |
| `skipped` | fewer than `retrain.min_new_examples` new examples |
| `abandoned` | three failures in one stage, more than `max_nights`, a held-out lock that moved, a promotion that was taken back, or `abandon` |

* **Dataset.** `llm-gate-dataset build` makes the version `loop-<id>` and it is
  compared with the version of the last cycle that ended in an answer. **"Nothing new"
  is a normal result**: the held-out lock has a cut-off date, no newer commit is ever
  trained on, and the loop never moves the lock. Moving it is your decision, with new
  task sets ([EVAL.md](EVAL.md)); until then a cycle has something new only when
  projects or settings changed. A skipped version is deleted, the others stay.
* **Training.** Your `train` command, with a deadline, until it says it is finished.
* **Seal.** The digest of every file it wrote, and the machine, are recorded.
* **Measuring.** Your `serve` command runs the candidate, then the current model, on a
  spare local port, and `llm-gate-eval` does the same tasks with both, `eval.repeats`
  times in alternating order. Finished repeats are kept, an unfinished one is gone on
  with the next night. When the task set, the skipped tasks, the harness,
  `serve.base` or the current model change, measuring starts again.
* **Decision** (§4) and, if you want that, **promotion**: `serving.json` is replaced,
  `promote` is run, and the live model must answer through the gate with a well-formed
  tool call. If anything of that fails, the pointer goes back and `rollback` is run.

Killed at any point, by a power cut too, the next run goes on from the last finished
step. A promotion that was cut off is finished, or taken back when `promote` or
`retrain.enabled` is off by then; `rollback` and `abandon` take it back at once, also
with `enabled: false`, when `run` does nothing. The same holds for `promote ID` by hand
with `promote: false`: cut off, it is taken back, and the model waits again.

A cycle or a report dated in the future (the clock was wrong) is left out when the next
training is planned, and the report says so.

**The end of the night.** `window.grace_s` before the window ends, or on a SIGTERM,
the trainer gets a SIGTERM and time to save (the grace; at most 30 s for a SIGTERM);
then it is killed. With `slot` the GPU slot is held during training and measuring
([SLOTS.md](SLOTS.md)). When a person needs the GPU, the yield file appears first, the
SIGTERM comes after `grace_s`, and the GPU part of the night is over: one stray request
to a model on that slot ends it.

## 3. Your four commands

Lists of words in `loop.yaml commands`, no shell. The loop adds the options. They run
in the loop's directory, so give absolute paths. Environment variables that look like
a secret (`…TOKEN…`, `…SECRET…`, `…API_KEY`) are not passed on. Each also gets
`LLM_GATE_LOOP_CYCLE` and `LLM_GATE_LOOP_DEADLINE` (Unix time, empty = none), and with a slot
`LLM_GATE_SLOT_LEASE` and `LLM_GATE_SLOT_YIELD_FILE`.

| Command | Is called with | Must |
|---|---|---|
| `train` | `--dataset DIR --work DIR --out DIR` | go on from what it saved in `--work`; write the model to `--out`; when finished, print one line of JSON last: `{"finished": true, "artifact": "adapter", "base": "name of the base model"}` with `artifact` a path inside `--out` |
| `serve` | `--artifact PATH\|none --port N --name NAME` | stay in the foreground and serve the OpenAI API on `127.0.0.1:N`; list `NAME` in `/v1/models` once it is ready; `none` = the base model; the same settings for both |
| `promote` | `--artifact PATH --previous PATH\|none` | make the live server use `PATH`; end with 0 only when it answers; may be called twice |
| `rollback` | `--artifact PATH\|none` | the same, back |

Exit codes: 0 = done; **75** = not now, try the next night (`train`, `serve`); **4** =
cut off, but saved (`train`); anything else = failed. `promote` and `rollback` have
300 seconds. A link in `--out`, or in the place of `--out`, is refused, because what it
points to is not sealed and may lie anywhere.

`acme-train` here is a made-up trainer with checkpoints of its own:

```sh
#!/bin/sh
# train.sh --dataset DIR --work DIR --out DIR
dataset=$2 work=$4 out=$6
acme-train --data "$dataset/train.jsonl" --checkpoints "$work" --resume-if-possible \
           --stop-at "${LLM_GATE_LOOP_DEADLINE:-0}" --stop-file "${LLM_GATE_SLOT_YIELD_FILE:-}" >&2
case $? in
  0) ;;                # finished
  10) exit 4 ;;        # its own code for "stopped, checkpoint written"
  *) exit 1 ;;
esac
rm -rf "$out/adapter" && cp -RL "$work/final" "$out/adapter" || exit 1
echo '{"finished": true, "artifact": "adapter", "base": "acme-coder-30b"}'
```

A shell does not pass a SIGTERM on, but the loop signals the whole process group.

The server that runs all day asks at every start which model it may load, and starts
its base model unless the answer is 0:

```sh
if model=$(llm-gate-loop resolve); then set -- --adapter "$model"; else set --; fi
exec acme-server --model acme-coder-30b "$@" --port 12000
```

`resolve` answers only when the files are exactly the sealed ones, they were trained
on this machine, the decision was to promote them, no folder on the way is a link, none
lies in a repository or a synchronised folder, and all belong to you and are closed to
others (0700). It reads every file, so it takes seconds for a large model. 3 = nothing
is promoted, 4 = refused.

**It never gives a model that has not passed its live check, with one exception**: while
the promotion is running, because your server must load the model to be checked. A lock
that the kernel frees with the process marks that time. After a kill at any point
before the check was passed, `resolve` gives the model before it (or 3). A server that
had already loaded the new model keeps it until it is restarted or the next `run` or
`rollback`; `llm-gate health` warns of it.

`llm-gate health` makes the same checks and shows a promoted model that does not
resolve as a failure. It reads a file again only when its size, times or inode changed.
`status` looks at names and sizes only.

**What this cannot stop:** `resolve` gives a path, and your server opens it a moment
later. A program that runs as you can swap the files in between; nobody else can, since
the folders are closed.

A model is sealed for the machine id of the system. A container has none of its own (it
comes with the image), and some systems have an empty one: there nothing is sealed until
`machine_id` in `loop.yaml` gives a name that no other machine has.

## 4. When is it better?

Only tasks judged by tests decide. The score of a task is its mean over the repeats;
what counts is the difference per task. Random draws of tasks (a bootstrap; the
repeats of one task are not separate evidence) give the interval. The candidate is
taken when

* the gain is at least `decide.margin` (3 points) and the one-sided 95 % lower bound
  is above zero, and
* its tool calls are no worse: the upper bound of the rise in malformed calls is at
  most `decide.tool_call_margin` (1 point), and it does not have more tasks without a
  single valid call.

Fewer than 20 such tasks give no decision. **An attempt lost by the server or the
harness counts against the candidate**: its own as failed, one of the current model as
passed. A repeat that lost more than `decide.max_lost` of its attempts (2 %) is
incomplete: it is thrown away and measured again, and after three such nights the cycle
is given up. After the first repeat a candidate that has no chance to
reach the margin is dropped; a promotion always needs all repeats. After every
promotion the seeds change and the current model is measured again, so the luck of
one comparison does not carry into the next.

**Expect "cannot tell".** With around 100 tasks and three repeats a true gain of 5
points is missed more often than found; about 10 are needed. The report says so in one
sentence, with the interval and the gain that the set could have shown:

> Cannot tell: the measured gain is +2.1 points (90 % interval -3.0 to +7.2, 92 tasks,
> 3 repeats), and a set of this size misses a true gain of less than about 8 points
> more than one time in five, so the current model stays.

More tasks help more than more repeats. Running the loop every week and taking the
first "better" makes a lucky one more likely than 5 % over a year.

## 5. Privacy

* A tuned model can recite what it was trained on. Mark the live model
  `private_weights: true` in `llm.yaml` ([PRIVACY.md](PRIVACY.md) §2) before you switch
  `promote` on. Unless everything in the dataset was the owner's own and cleared for a
  cloud model, the loop asks the running gate and promotes nothing it does not mark.
* Models stay on the machine that trained them; there is no command to copy one. The
  directory is for the owner only, may not lie in a git repository or in a folder of
  `synced_paths`, and carries `CACHEDIR.TAG`, which many backup programs honour. List
  the folders you synchronise; the loop cannot know them.
* The report, the events and the notice are made of numbers and fixed phrases. What a
  command prints is only in `logs/`, which is as private as your code.
* The model under test listens on `127.0.0.1` without a token while it is measured.

## 6. Files and recovery

`<state>/loop/`: `reports/<day>.md` and `.json`, `events.jsonl`, `logs/`, `cycle.json`,
`cycles/`, `models/<id>/`, `runs/` (measurements), `work/`, `serving.json`. Reports,
logs and measurements are kept for `report.keep_days`. Never deleted are the current and
the previous model, the one under way and every model that waits as "would promote" while
it can still be promoted; of the others the `keep_versions` (1 or more) newest are kept.
So with `promote: false` look at the waiting ones now and then: they take space until you
promote one.

| | |
|---|---|
| "still going from a run that was killed" | a trainer or server outlived a `kill -9` of the loop: stop it, then run again |
| a new model behaves badly | `llm-gate-loop rollback` |
| "THE ROLLBACK COMMAND FAILED" | `resolve` already gives the earlier model: repair the command or restart the server; the next `run` or `rollback` tries again, and goes no step further back |
| a cycle that cannot succeed | `llm-gate-loop abandon` |
| the same failure every night | `logs/<day>-<command>.err` |

A notice is queued ([OWNER-NOTICES.md](OWNER-NOTICES.md)) when a cycle ended with an
answer or something failed, always with low priority, so that it waits for the end of
the quiet hours.

**Planned:** measurements supplied by a host program, with labelled examples from its
own use. The seam is `llm_gate.loop.evaluator.Evaluator`.

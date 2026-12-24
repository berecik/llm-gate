<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# GPU slots: `llm-gate slot`

One GPU, several big jobs: a ladder over night, the bulk embedding of an index,
a training run. A **slot** is a name for the GPU. A job takes it before it starts
and gives it back at the end, so big jobs run one after another. Off until you
name a slot; nothing is enforced on a job that does not ask.

```sh
llm-gate slot run gpu-box --owner trainer --wait 3600 -- ./train.sh
llm-gate slot status            # who holds what, and the directory
llm-gate code --ladder -p "…" --slot gpu-box
```

## 1. Your own jobs: `slot run`

`llm-gate slot run NAME --owner WHO [--purpose WHAT] [--wait S] -- COMMAND…`
holds the slot while the command runs. This is the way for a trainer, a backup
job or anything else outside llm-gate, in any language.

* It waits up to `--wait` seconds (default 0), then exits with **75** without
  starting the command. Otherwise the exit code is the command's own (128 + N
  when signal N ended it, 126 / 127 when it could not be started).
* SIGTERM, SIGINT and SIGHUP are passed on to the command; the slot is given back
  when the command has ended.
* The command also gets `LLM_GATE_SLOT_YIELD_FILE`: a file that is there while a
  person needs the GPU (§2).
* The command gets `LLM_GATE_SLOT_LEASE=NAME:LEASE`. An llm-gate job inside it that
  wants the same slot works under that lease instead of waiting for its parent.

For a script that cannot be wrapped:

| Command | |
|---|---|
| `slot take NAME --owner WHO [--purpose WHAT] [--ttl S] [--wait S]` | prints a lease; it is over after `--ttl` seconds (120) unless renewed |
| `slot renew NAME LEASE` | starts the time to live again |
| `slot release NAME LEASE` | gives the slot back |
| `slot status [NAME] [--json]` | who holds what |
| `slot wait NAME --timeout S` | waits until it is free, without taking it (another job may be faster: `take --wait` is safe) |

Exit codes (`run` and `status` have more, above and in §4): 0 done, 1 busy, 2 bad options, 3 (`renew`) still yours but a person
needs the GPU, 4 the lease is not yours any more. Slot names have up to 32 lowercase
letters, digits and dashes; owner and purpose are one word each. A time is a finite
number of seconds, 0 or more.

## 2. A person goes first

People never take a slot and never wait for one. Name the slot in `mesh.yaml` on
each server that runs on that GPU:

```yaml
gpu-box-coder: { kind: openai, url: "http://192.0.2.10:12000", model: coder, slot: gpu-box }
```

When a coding request goes to such a server, the gateway marks the slot as wanted.
It does nothing else: the request is not held up or refused, whoever holds the
slot. Requests of jobs that hold a slot carry `X-LLM-Gate-Priority: batch` and do
not count. For 60 seconds after a mark no job can take the slot, and a holder is
asked to give it back. Nothing is ever killed: a command under `slot run` goes on,
unless it looks for itself:

```sh
while train_one_step; do                                   # under `llm-gate slot run`
  [ -e "$LLM_GATE_SLOT_YIELD_FILE" ] && { save_checkpoint; exit 0; }
done
```

The file appears within a second or so and goes away 60 seconds after the last
request, so look often. It is there too when the lease was lost. Without `slot run`,
`slot renew` says it with exit code 3, and `slot status NAME --json` has
`yield_asked` (true or false) and `yield_asked_since` (Unix time or null) in
`slots[0]`.

## 3. What llm-gate's own jobs do

| Job | |
|---|---|
| `llm-gate code --ladder` / `--cascade` with `--slot` or `cascade.slot` | waits up to `--slot-wait` / `cascade.slot_wait_s` (600 s) before anything else, then ends with exit code 5, status `busy`. Gives way to a person between two local rounds and waits again as long; if that is not enough it ends with `cut.kind: slot`. It never asks Claude because the GPU is busy. It holds the slot during supervisor calls too |
| Bulk embedding (`llm-gate-rag index`) on a worker with a `slot` | never waits: leaves that worker out and uses the others. What is not embedded stays searchable by words and is embedded by the next run |
| One question to the knowledge base | does not look at slots |
| `llm-gate-eval` | wrap it in `slot run` |
| `llm-gate-loop run` with `slot` in `loop.yaml` | waits up to `slot_wait_s` (600 s), holds the slot while it trains and measures, and gives it back for the rest of the night when a person needs the GPU ([LOOP.md](LOOP.md) §2) |
| `/cascade`, `llm-gate new`, the MCP worker tools | a person waits for them: no slot |

A ladder inside `slot run` does not give way to a person, because the slot is its
parent's. Use `--slot` for one that should. `slot_wait_s` below 60 means that a run
ends as soon as a person needs the GPU.

## 4. Things to know

* **All jobs, and the gateway, must use the same directory**; two mean no protection.
  It is `$XDG_RUNTIME_DIR/llm-gate/slots`. Without that variable (cron, a bare
  shell) it is `/run/user/<uid>/llm-gate/slots` when `/run/user/<uid>` is there,
  else `/tmp/llm-gate-<uid>/slots`. Neither `LLM_GATE_STATE_DIR` and
  `LLM_GATE_RUNTIME_DIR` nor a program that embeds llm-gate moves it; only
  `LLM_GATE_SLOT_DIR` does, and then it must be set for every job.
* `slot status` prints the directory. When `LLM_GATE_SLOT_DIR` is set and the default
  directory holds live leases too, it warns and ends with exit code 5.
* The leases are gone after a reboot.
* The directory belongs to one user on one machine. The GPU may be elsewhere,
  as long as every job that uses it starts on this machine.
* **Several GPUs**: one name each. A job takes one slot.
* **A free slot is not free memory.** Jobs hold slots, model servers do not: a
  server that loads on demand may keep its model for a while (Ollama: 30 minutes
  after embedding). A trainer should stop or unload it after taking the slot.
* A lease lasts for twelve renewals of an llm-gate job (one every ten seconds). Its age is
  taken from the clock that nobody can set, so moving the wall clock ends no
  lease; that clock stands still while the machine sleeps, as the job does.
* **A lease that is lost** all the same (the job was stopped for longer than that):
  a cascade or ladder ends its open model call within ten seconds, and the
  round (verdict `slot_lost`) is done again when the slot is free. A command that the model
  is running at that moment goes on to its end. Under `slot run` only the
  yield file says it.
* A job that crashed or was killed frees its slot after the time to live (two
  minutes). When `slot run` itself is killed with SIGKILL, its command may go on
  without the slot.
* There is no queue: of several jobs that wait, any may be next.

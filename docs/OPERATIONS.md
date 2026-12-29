<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Operations: install, expose, back up, upgrade

For one Linux machine with systemd that runs the gate, the index and the night
jobs under your own user. What this page says about behaviour was read from the
code; where that was not possible it says **not verified**.

## 1. Installing on a new machine

1. **Packages**: Python 3.12 or newer and `git`. `bubblewrap` for `llm-gate-eval`
   and `llm-gate new`; `ruff` for the style check of an evaluation run;
   `nvidia-smi` when an embedding worker on this machine is `when: idle` or `night`
   (without it such a worker counts as busy and is never used, and neither is one
   on another machine: [KNOWLEDGE.md](KNOWLEDGE.md) §3).
2. **The program**, in an environment of its own, with its commands where the units
   look for them (`~/.local/bin`):

   ```sh
   git clone <this repository> ~/.local/share/llm-gate-src
   python -m venv ~/.local/share/llm-gate-venv
   cd ~/.local/share/llm-gate-src && ~/.local/share/llm-gate-venv/bin/pip install '.[cloud]'
   mkdir -p ~/.local/bin
   ln -s ~/.local/share/llm-gate-venv/bin/llm-gate* ~/.local/bin/
   ```

   Leave out `[cloud]` without Claude.
3. **Directories.** The units do not start without the state directory:

   ```sh
   mkdir -p ~/.config/llm-gate ~/.local/share/llm-gate ~/.config/systemd/user
   chmod 700 ~/.config/llm-gate ~/.local/share/llm-gate
   ```
4. **Secrets and environment**, in `~/.config/llm-gate/`:

   | File | Holds | Read by |
   |---|---|---|
   | `gate.env` | `LLM_GATE_TOKEN`; optional `LLM_GATE_TOKEN_SHAREABLE`, `LLM_GATE_TOKEN_PREVIOUS`, `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`, the `token_env` variables of the mesh | the gateway only |
   | `agent.env` | `LLM_GATE_TOKEN` and nothing else | the ladder and the evaluation |
   | `site.env` (optional) | settings without secrets: `LLM_GATE_STATE_DIR`, `LLM_GATE_SLOT_DIR`, … | every unit |

   ```sh
   ( umask 077
     t=$(openssl rand -hex 24)
     echo "LLM_GATE_TOKEN=$t" > ~/.config/llm-gate/gate.env
     echo "LLM_GATE_TOKEN=$t" > ~/.config/llm-gate/agent.env )
   stat -c '%a %n' ~/.config/llm-gate/*.env      # must say 600
   ```

   Two files, because the ladder runs commands that agents chose. llm-gate takes
   the paid keys and every `LLM_GATE_*` token, key or secret out of the
   environment of such commands (`agent/tools.py`, `is_secret_var`), but it cannot
   know a `token_env` variable of your own, so the agents' units do not get the
   gateway's file at all.
5. **Configuration**: `llm.yaml`, `rag.yaml`, `agent.yaml` with only the keys you
   change ([CONFIGURATION.md](CONFIGURATION.md)), and the machines and model
   servers in `mesh.yaml`. Set `token_file: ~/.config/llm-gate/agent.env` in
   `agent.yaml`, so that `llm-gate code` and `llm-gate health` find the token in a
   plain shell too. Copy the examples from the package:

   ```sh
   D=$(~/.local/share/llm-gate-venv/bin/python -c 'import llm_gate.config as c; print(c.PACKAGE_DEFAULTS)')
   cp "$D/mesh.example.yaml" ~/.config/llm-gate/mesh.yaml      # then edit it
   cp "$D"/systemd/llm-gate* ~/.config/systemd/user/           # then edit them
   ```
6. **First index**, by hand, to see what it does:

   ```sh
   llm-gate-rag plan        # files, chunks and an estimate of the time; writes no passages
   llm-gate-rag status      # which embedding workers may work now
   llm-gate-rag index
   ```

   At most `index.max_chunks_per_run` (200 000) chunks per source and run: a huge
   index takes several runs.
7. **The units** (§2):

   ```sh
   systemctl --user daemon-reload
   systemctl --user enable --now llm-gate.service llm-gate-index-hourly.timer llm-gate-index-nightly.timer
   loginctl enable-linger          # run without a login session
   llm-gate health
   ```

   List them under `llm.yaml health.units`. A timer that waits is `active`; a
   service that a timer starts is not between its runs, so list the timer.

## 2. The systemd examples

They ship as package data in `llm_gate/defaults/systemd/`, beside
`mesh.example.yaml`. Nothing installs or reads them; you copy them.

| Unit | When | What to change first |
|---|---|---|
| `llm-gate.service` | always; restarted after a failure, not after exit code 2 (no token, bad configuration) | nothing |
| `llm-gate-index-hourly` | five past, 08–22 | nothing |
| `llm-gate-index-nightly` | 23:15, stops at 07:00 | nothing |
| `llm-gate-ladder` | Monday to Saturday 00:30, deadline 06:00 | the project (twice), `night-tasks.json`, the slot, the purpose |
| `llm-gate-eval` | Sunday 00:30 | the slot, the task set, the model |

* **The ladder** needs an allowance for its purpose (`nightly`), or it ends with
  exit code 2 before any work ([CASCADE.md](CASCADE.md) §3), and rules that allow
  the project's checks ([LADDER.md](LADDER.md) §11). Each run writes a branch
  `night/<run id>` and `<state>/last-ladder.json`, which the next run overwrites.
  Delete old branches yourself. The same task file is run every night until you
  change it or stop the timer. With `cascade.api_backup` add `ANTHROPIC_API_KEY`
  to `agent.env`.
* **The evaluation** needs the lock and a task set ([EVAL.md](EVAL.md) §2–5).
* **A directory elsewhere** must be named in `ReadWritePaths=` too: a moved state
  directory, `rag.yaml store`, `budget.ledger`, `LLM_GATE_SLOT_DIR`, the notice
  spool, `LLM_GATE_EVAL_DIR` / `_WORK`, and for the gateway the folders in
  `cascade.mcp.roots`.

**What the hardening allows.** The whole file system is read-only for a unit but
the state directory, `$XDG_RUNTIME_DIR/llm-gate` and what the ladder's work needs.
Home stays readable, because the index reads your sources there. Left out, with the
reason:

* `ProtectKernelTunables=`, `RestrictNamespaces=` and `SystemCallFilter=` for the
  ladder and the evaluation, because tests run in bubblewrap. That bubblewrap fails
  when `/proc/sys` is covered, and works without that, was checked in a namespace
  built like the unit's.
* `PrivateDevices=`: `nvidia-smi` must see the GPU. No unit computes on it; the model
  servers do.
* Options that only take capabilities away (`CapabilityBoundingSet=`,
  `ProtectClock=`, …): a user service has none.

User units need unprivileged user namespaces for this. The units were checked with
`systemd-analyze verify` and by tests. **Not verified**: a run of any of them under
systemd, and what `claude -p` does when it can write only `~/.claude`,
`~/.claude.json` and `~/.cache` (the ladder's unit).

## 3. Who can reach what

llm-gate listens on two ports at most. Both use `gateway.listen`, which is
`127.0.0.1` by default. In the table, *token* is `LLM_GATE_TOKEN` or the previous
one, *shareable* is `LLM_GATE_TOKEN_SHAREABLE`, a *client* has a token of
`clients.yaml` ([CLIENTS.md](CLIENTS.md)); paths are below `src/llm_gate/`.

**The port itself**

| Port | By default | Decided in |
|---|---|---|
| 18100 (`gateway.port`) | on, this machine only; no start without a token | `gateway/__main__.py` `main`, `bind` |
| 11500 (`gateway.ollama.port`) | **off**; when on, the same addresses and **no token** | `gateway/__main__.py` `main` (`ollama.enabled`) |
| both: `gateway.allow_from` | empty = anyone who reaches the address; else other callers are disconnected | `gateway/server.py` `GatewayServer.verify_request` |

**The doors on 18100.** Each needs one of the tokens, as `Authorization: Bearer` or
`x-api-key` (`gateway/server.py`, `Handler._authorized`). The table is about your two tokens.
A client has the doors, models and addresses of its entry and nothing private, paid or that
runs here (`gateway/clients.py`); by default there is none. A client of kind `peer` is another
gateway, and what it asks is never sent on to a third (§8).

| Door | By default | Private passages | Decided in |
|---|---|---|---|
| `GET /v1/models` | open to both tokens | – | `server.py` `do_GET` |
| `POST /v1/chat/completions`, conversation models | on; may spend money when a chain names a cloud backend | token: for local backends; shareable: never | `server.py` `do_POST`, `Gateway.answer` |
| the same, coding models | none until `code_models` | token, **and** caller in `gateway.private_from` (loopback), **and** `rag_private` | `server.py` `do_POST` (`trusted`), `passthrough.py` |
| Claude behind the coding models | off (`cloud_fallback`, `cloud_models`); then only with `X-LLM-Gate-Cloud: allow` and a `budget` | never | `gateway/__main__.py` `_cloud`, `cloud_code.py` |
| `/v1/messages/batches` (submit, status, results, cancel) | 404 until `gateway.batch.enabled`; then for both tokens, only with `X-LLM-Gate-Cloud: allow`, a `budget` and a cap; **spends money** | never | `gateway/__main__.py`, `batch_door.py`, `batches.py` |
| `POST /v1/messages`, `/count_tokens` | 404 until there are coding models | as for coding models | `server.py` `do_POST`, `anthropic.py` |
| `POST /v1/rag/search` | 404 until `rag.yaml enabled` | token and `include_private: true` | `server.py` `do_POST`, `Gateway.rag_search` |
| `POST /mcp`: `search_knowledge`, `knowledge_status` | answers "off" until `rag.yaml enabled` | never | `server.py` `Gateway._mcp_tool` |
| `POST /mcp`: `local_generate`, `local_fix`, `local_prepare` | off until `cascade.mcp.roots`; **they run commands in those projects**, for both tokens | never | `local_tools.py` |
| `POST /v1/notify`, `/v1/ask`, `GET /v1/ask/ID`, the MCP notice tools | off until `notify.yaml enabled`; both tokens | – | `owner_doors.py` `_enabled` |

**The doors on 11500**: `/api/chat`, `/api/generate`, `/api/show`, `/api/tags`,
`/api/version`, `/api/ps`. Whoever reaches the port may use the conversation models
but the command one, a paid backend of their chains included. Private passages only
for callers in `gateway.ollama.private_from` (loopback); GET, HEAD and POST
requests from web pages get 403 (`server.py` `make_ollama_handler`, `web_page`).

**Not ports of llm-gate**

| | Who may reach it |
|---|---|
| other gateways (`kind: gate` in `mesh.yaml`) | this one only connects to them, with the token they gave it; what may go there: [PRIVACY.md](PRIVACY.md) §2 |
| the model servers in `mesh.yaml` | their own setting. llm-gate only connects to them; an Ollama or llama-server on `0.0.0.0` is open to your network whatever this page says |
| slots, notice spool | your user: files in `$XDG_RUNTIME_DIR/llm-gate` |
| `llm-gate health`, the index, the ladder | open no port (`health.py` only sends requests) |
| `llm-gate-eval generate` | its test services, for the length of a check, in a sandbox without a network |

Traffic is plain HTTP: the token and the passages can be read on the way. Between
machines use a VPN, a direct cable or a TLS proxy. Behind a proxy on this machine
**every caller comes from `127.0.0.1`**, so `allow_from` and `private_from` no longer
tell them apart; the gateway does not read `X-Forwarded-For`.

An address in `listen` that cannot be bound at the start is skipped with a warning
and **not tried again**: restart the gateway when the link is up. `llm-gate health` shows it (`listen`).

## 4. Backup and restore

`<state>` is `~/.local/share/llm-gate` unless `LLM_GATE_STATE_DIR` says otherwise.

| What | Where | If it is lost |
|---|---|---|
| **Configuration, environment files** | `~/.config/llm-gate/`, `/etc/llm-gate/`, your units | written again by hand. The files hold secrets: encrypt the backup, or leave `*.env` out and make new tokens |
| **Project classes** | `<state>/agent/privacy.jsonl`, `<state>/corpus/manifest.jsonl` | a private project can become `unknown`, a class that the cascade and the ladder **may send to Claude**. Always back these up |
| **Spend ledger** | `<state>/cloud-spend.jsonl` | this month counts as unspent, so up to a second allowance can be spent. `.holds` beside it need not be kept |
| Batches sent | `<state>/gateway/batches.json` | their ids answer 404, they stay booked at their worst case, and **a key could send a second time**. If it is damaged, no batch is sent until it is repaired or moved away |
| **Evaluation** | `<state>/eval/`: `heldout.lock.json`, `repos.json`, `tasks/`, `verify/`, `runs/`, `reports/` | the lock and the task sets cannot be made again the same; old runs lose their meaning. `work/` need not be kept |
| **Datasets** | `<state>/corpus/datasets/` | built again, if the sources and the lock are still the same |
| Index | `<state>/rag/` | built again (below). Worth keeping: `tuning.json`, `eval/` |
| Use of the clients | `<state>/gateway/clients/` | today's limits start again at zero |
| Traces, sessions, notices | `<state>/agent/`, `<state>/proxy/` | history only, apart from `privacy.jsonl` |

Safe to lose: `<state>/agent/worktrees/` and `package-cache/`, `<state>/models/`
(downloads), everything in `$XDG_RUNTIME_DIR/llm-gate`.

**The index: back up or rebuild?** `llm-gate-rag plan` ends with an estimate, at
about 300 chunks a second on a 24 GB desktop GPU and 25 on an integrated one:
100 000 chunks are 6 minutes or 1.1 hours, plus the time to read and cut the files
(not verified for your machine). To copy `rag.db` while something writes to it, use
SQLite's own backup, not `cp`; it holds your private passages in plain text:

```sh
sqlite3 ~/.local/share/llm-gate/rag/rag.db ".backup '/path/to/backup/rag.db'"
```

**Restoring**, in this order:

1. Install (§1, steps 1–3). Do not enable a unit yet.
2. Put back `~/.config/llm-gate/`; `chmod 600 *.env`. Make new tokens if the old
   machine was lost or stolen, and change the paid keys at their providers.
3. Put back the project classes, the ledger, `eval/` and the datasets, **before**
   anything may call Claude.
4. Correct what names the old machine: `mesh.yaml` (`self:`, addresses), the paths
   and `host` in the manifest, `repos.json` (then `llm-gate-eval repoint --taskset
   NAME`), `cascade.privacy.projects`. A path that no longer matches loses its class.
5. Put back `rag/`, or run `llm-gate-rag index`. A source folder that is missing or
   empty is taken for a disk that is not mounted: its passages stay.
6. Start the gateway, then `llm-gate health`: `gate`, `chat`, `code` and `embed` must
   be `OK`; `index` must show a plausible number of passages; `spend` must show this
   month's amount, not `$0.00` or `no ledger yet`; `eval` the last run; `privacy` the
   number of projects you had. For the class of one project:
   `llm-gate code --cascade --local-only -p "…" --output json` in it shows the class
   under `privacy`.
7. Enable the timers.

## 5. Upgrading

```sh
systemctl --user stop llm-gate-index-hourly.timer llm-gate-index-nightly.timer
systemctl --user stop llm-gate.service
cd ~/.local/share/llm-gate-src && git pull
~/.local/share/llm-gate-venv/bin/pip install --upgrade '.[cloud]'
diff -r src/llm_gate/defaults/systemd ~/.config/systemd/user | grep llm-gate   # changed examples?
systemctl --user daemon-reload
systemctl --user start llm-gate.service llm-gate-index-hourly.timer llm-gate-index-nightly.timer
llm-gate health
```

* **Defaults** are read from the package, so the new ones hold at once. Two things do
  not follow: units you copied, and a copy of the defaults that you named in
  `LLM_GATE_CONFIG_ROOT` ([MIGRATING.md](MIGRATING.md)); compare those yourself.
* Stopping a timer does not stop a run it has started. Look first
  (`systemctl --user list-units 'llm-gate*'`) and do not replace the program under a
  running ladder or evaluation.
* With an editable install (`pip install -e`) the checkout **is** the program: `git
  pull` alone changes what the next command runs, while the gateway keeps the old
  code until its restart.

**What a stop or restart of the gateway does.** It ends at once, without waiting
for requests:

* Open answers break off. A stream that had begun is lost to its client.
* `llm-gate code`, the cascade, the ladder, `llm-gate new`, the evaluation and the
  dataset builder wait up to `gate_wait_s` (120, top level of `agent.yaml`) for the
  gate and send the request again. Raise it when your upgrades take longer; the
  value is read when a job starts. After that a ladder's task fails, and an
  evaluation run stops with exit code 4 ([LADDER.md](LADDER.md) §11,
  [EVAL.md](EVAL.md) §5).
* An MCP worker tool that is running is stopped with the gateway.
* A Claude call that was cut off is booked at its reservation after 15 minutes.
* The gateway forgets which conversations held private passages. For the coding
  models such a conversation then counts as private; for the conversation models see
  the limits in [PRIVACY.md](PRIVACY.md) §2.
* Model servers, slots and the index are not affected.

## 6. Changing the token

The gateway takes two full tokens at a time, so clients can change one by one:

1. In `gate.env` move the old value to `LLM_GATE_TOKEN_PREVIOUS` and put a new one in
   `LLM_GATE_TOKEN`. Restart the gateway; these tokens are read at the start only.
2. Change `agent.env`, then every other client.
3. Watch who still uses the old one:
   `journalctl --user -u llm-gate.service | grep 'previous token'` names the address.
4. When no new line appears, remove `LLM_GATE_TOKEN_PREVIOUS` and restart.

The previous token has **all** rights of the current one, private passages included.
After a leak leave step 1's overlap out. The shareable token has no overlap: a new
value holds from the restart on.

The token of a client needs none of this: `llm-gate clients add` a second one, change the
machine, `llm-gate clients revoke` the first. Both count without a restart
([CLIENTS.md](CLIENTS.md)).

## 7. When something is wrong

`llm-gate health` (or `llm-gate doctor`, the same command) prints `OK`, `WARN`, `FAIL` or `OFF` per part and ends with 1 when
there is a `WARN` or `FAIL`. Run it with the gateway's settings (`site.env`), or it
looks at another state directory. "Log" is
`journalctl --user -u llm-gate.service -n 50`.

| Line | Meaning | Do |
|---|---|---|
| `FAIL gate … does not answer` | nothing listens on `127.0.0.1` (health asks only there, whatever `listen` says) | `systemctl --user status llm-gate`; the log. Exit code 2: the token or the configuration; 1: no address could be bound; `226/NAMESPACE`: a directory in `ReadWritePaths=` is missing |
| `FAIL gate … refuses the token` | health has another token than the gateway | compare `agent.env` with `gate.env`; was the gateway restarted? |
| `OK gate` without a token set | health takes a 401 for an answer then: it says nothing about the token | set `token_file` (§1) |
| `chat` / `code` / `embed`: `NAME DOWN` | that server does not answer. `FAIL`: none does; `WARN`: others do | the server on its machine; the address in `mesh.yaml` |
| … `NAME away` | a machine with `when: reachable` sleeps; not a problem while another answers | – |
| … `NAME not in the mesh` | `llm.yaml` names a server that `mesh.yaml` does not have, or the file was not found or is not valid YAML. For `ollama-11b` also: `LLM_GATE_OLLAMA_URL` is not set in health's environment | the name; `LLM_GATE_MESH`; `/etc/llm-gate/mesh.yaml` wins over yours |
| … `NAME up, but refuses our token` / `wants a token and the gateway sends it none` | it answers 401 or 403. Only OpenAI-compatible model servers get a token, an Ollama never does | the variable in the server's `token_env` (`mesh.yaml`) in `gate.env`; restart the gateway |
| … `NAME up, but wants a token and VAR is not set here` | health cannot tell whether the gateway's token is right | run health with the variable set |
| `WARN embed … never used from here: NAME` | a worker on another machine has `when: idle` or `night`, which look at this machine's GPU | `reachable` or `always`; a wrong `self:` in `mesh.yaml`? ([KNOWLEDGE.md](KNOWLEDGE.md) §3) |
| `FAIL index cannot be read` | no index yet, or another state directory | `llm-gate-rag index`; `LLM_GATE_STATE_DIR` |
| `FAIL index never finished` | no run came to its end | the log of `llm-gate-index-nightly` |
| `WARN index last nightly run …` | older than `health.index_max_age_h` (30) | the timer; did `--until` end the run early? Such a run does not count |
| `index … N not embedded` | those passages are found by words only | `llm-gate-rag status`: is a worker allowed now? Is the slot taken? |
| `WARN eval … too old` / `no complete run` | the last complete run is older than `health.eval_max_age_d` (30; 0 = any age) / every run was broken off. A bad result is no warning | the timer and log of `llm-gate-eval` |
| `WARN eval … NO HELD-OUT LOCK` / `lock cannot be read` | nothing keeps the test repositories out of training; no run starts | restore `heldout.lock.json`, do not make a new one ([EVAL.md](EVAL.md) §2) |
| `WARN spend` | this month's allowance up to today is used up; the chains go on with the next backend | wait, or raise `budget` |
| `FAIL spend … Claude is not called` | the ledger or its `.holds` cannot be read or written | owner and mode of the file; is `budget.ledger` in `ReadWritePaths=`? |
| `spend … open reservation(s)` | calls running now; one left by a crash is booked after 15 minutes | – |
| `WARN spend … batch whose answer was lost` | the answer to a submit never came: the batch may exist and may be paid. It is not sent again, and its worst case stays booked | the provider's console; the warning goes when `gateway.batch.keep_days` are over |
| `WARN spend … open batch` / `batch not settled` | it was sent over 48 hours ago and its real cost is not in the ledger | the gateway's log; a status call or a restart looks again |
| a batch is refused with 503 `state`, "its key is taken" | the provider refused it and nothing was spent, but the list of sent batches could not be written | make room or repair the owner and mode of `<state>/gateway/`, then restart the gateway: that frees the key |
| `gateway: batch ID was sent, but could not be written down` in the log | it is paid and the gateway does not know its id | the provider's console, with that id |
| `spend … no ledger yet` | no paid call was ever written down here. After a restore: the ledger is missing | §4 |
| `FAIL disk` / `WARN disk NOT MOUNTED` | under `health.min_free_gb` / a path in `health.mounts` is not mounted | free space; mount it before the next index |
| `FAIL units NAME …` | not `active` | `systemctl --user status NAME` |
| `FAIL units NAME failed` for a unit you did not list | a user unit named `llm-gate*` failed. The evaluation also ends so when its slot was taken (75) or a game ran (3) | `systemctl --user status NAME`; then `reset-failed NAME` |
| `WARN units NAME.timer is enabled but stopped` | it will not fire until it is started, for example after an upgrade | `systemctl --user start NAME.timer` |
| `WARN units NAME.timer was due …` | its time passed over 5 minutes ago and its job does not run | `systemctl --user status NAME.timer` |
| `WARN listen … NOT LISTENING` | an address was missing when the gateway started, or the gateway is down | restart the gateway when the link is up |
| `WARN listen … NO token, allow_from is empty` | whoever reaches the Ollama door may use the models, paid ones included | `gateway.allow_from`; a narrower `gateway.listen` (§3) |
| `WARN files …` | the `token_file`, `gate.env`, `agent.env` or the state directory is open to group or others | the `chmod` it names |
| `WARN clients … open to other users` | others can read `clients.yaml`: the hashes and who may do what | `chmod 600` |
| `WARN clients … the Ollama port is on` | that port asks for no token, so no limit of a client holds there | `gateway.ollama.enabled: false`, or `gateway.allow_from` ([CLIENTS.md](CLIENTS.md) §6) |
| `FAIL clients … no client token is accepted` | `clients.yaml` has a mistake; the gateway would not start with it | the key or line it names |
| `WARN peers … no token for it` | the mesh entry has no `token_env`, or the variable is not set in health's environment | the variable in `gate.env`; run health with it set |
| `WARN peers … refuses our token` / `HTTP 400` | the token is wrong, revoked or bound to another address, or it is not of kind `peer` there | `llm-gate clients` on that machine (§8) |
| `WARN peers … does not offer us` | the `model` of the mesh entry is not among the models of our token there | `--models` there, or `model` here |
| `WARN peers … plain http to a public address` | the token and what is asked cross the internet unencrypted. An address of this machine, a private network or a tailnet (100.64.0.0/10) is fine | `https`, or the address in your VPN |
| `WARN peers … has private_weights there` | its answers are refused until our model is marked too | `private_weights: true` ([PRIVACY.md](PRIVACY.md) §2) |
| `clients … disabled`, `expired` | information, never a warning | `llm-gate clients remove NAME` when you no longer need the record |
| `privacy …` | how many projects have a class. `WARN`: a manifest you use is missing or has damaged lines, or the registry cannot be read (then what could go to Claude stays local). `FAIL`: the manifest cannot be read. A lost class counts as `unknown`, which may go to Claude unless `cascade.privacy.local_only` names it | restore the files (§4) before any cascade or ladder runs |
| `slots NAME held by …` | information, never a warning | after a crash the slot is free within two minutes |
| `… could not be checked (…)` | the check itself failed, often on a wrong value in the configuration | the exception's name; the section of that part |

Units with other names are looked at only when `health.units` lists them. When each
timer fires next: `systemctl --user list-timers 'llm-gate*'`.

## 8. Two gateways that use each other

A asks, B gives. For both directions do it twice. What the parts mean: [CLIENTS.md](CLIENTS.md) §5.

1. **On B**: it must listen on an address that A reaches (`gateway.listen`, §3), and
   `gateway.allow_from`, if set, must have A. Then make the token:

   ```sh
   llm-gate clients add node-a --kind peer --models gate-code --doors chat,messages,rag \
     --from 192.0.2.10
   ```

   `rag` lets A search B's shareable passages. A sends model requests to `chat` only. No restart.
2. **On A**, the token into `gate.env` (mode 600), under a name of your choice:
   `GPU_BOX_GATE_TOKEN=lgc_…`
3. **On A**, in `mesh.yaml`:

   ```yaml
   self: laptop                  # the name that passages of this node carry
   nodes:
     gpu-box:
       host: 192.0.2.11
       resources:
         llm:
           gpu-box-gate:
             kind: gate
             url: "http://192.0.2.11:18100"
             token_env: GPU_BOX_GATE_TOKEN
             model: gate-code
             private: true       # only when B is yours and may see private material
   ```
   `fallback_urls` may list more addresses, **all of the same machine**: they get the same token.
   `llm-gate health` sends it to the first one that answers, and so does the gateway.
4. **On A**, use it: `gateway.code_models.gate-code.upstreams: [laptop-coder, gpu-box-gate]` in
   `llm.yaml`, and `peers: [gpu-box-gate]` in `rag.yaml`. A client of A needs `peers: true` in its entry
   (`llm-gate clients add … --peers`) for searches there, and for models when B is not `private`.
5. Restart A's gateway (these files and the environment are read at the start), then look, with
   the variables of `gate.env` set:

   ```text
   OK    peers    gpu-box-gate up, offers gate-code (may see private)
   ```

To end it: `llm-gate clients revoke node-a` on B counts at the next request. On B,
`llm-gate clients usage node-a` shows what A used. A new token: §6.

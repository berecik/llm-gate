# Training dataset — your projects as examples

`llm-gate-dataset` turns your own repositories into a versioned dataset for
fine-tuning a coding model you run yourself. It is meant to run before the
[evaluation harness](EVAL.md): the harness says what a model may be tested on,
this command builds training data that provably contains none of it.

Code: `src/llm_gate/dataset/`; tests: `tests/test_dataset.py`.

**What it is not.** It does not train anything. It mixes in no general coding
examples (the usual guard against forgetting; the trainer's decision). A few
thousand examples can shift style and habits; they do not teach a model new
abilities.

## 1. What may enter

In this order; every exclusion is counted in the data card.

1. **Projects** the [manifest](EVAL.md#the-manifest) marks `train: yes`, canonical
   copy only, plus every project of a class in `include_classes`: work you may
   use on your own machines but did not mark (empty by default; build it as a
   version of its own, and take the class out of `deny_classes`). A project is also left out when *any* copy of it belongs to a class
   in `deny_classes` (your code inside a client's repository is the client's
   question). Projects of another machine are read from a copy the manifest
   records as identical (`dup_kind`), or from a mirror named in `host_roots`; a
   directory that only has the same path is never taken for a copy.

   **A project's own word counts too.** The manifest is held against the
   cascade's classification ([PRIVACY.md](PRIVACY.md) §2): the project's
   `.llm-gate/project.yaml`, the choice made in `llm-gate new`,
   `cascade.privacy.projects`. The more local answer holds (`client` before
   `private` before the rest). When that is not the manifest's (its `class`, or
   `rag: private`), the manifest's `train: yes` does not carry over: the project
   is read only if the declared class is in `include_classes`, and `client` puts
   its name and its copies under `deny_classes`. A declaration never lets a
   project in. A folder inside a project with a local class of its own is not read.
2. **The held-out lock**: `HeldOutLock.allows_training` is asked for every
   project, commit and file (files without git: by modification time). A commit
   is used only if it **and all its ancestors** are before the cut-off: with a
   wrong clock or rewritten dates, an early-looking commit can sit on top of a
   later one, and its files then hold the later work.
3. **What you wrote**: commits by the manifest's `git.owner_emails`; in shared
   repositories and forks, only functions, and passages for questions, that
   `git blame` gives you 80 % of; without git, only projects of class `own`. No
   vendored, generated, minified, scaffolded, lock, data or fixture files, no
   file whose copyright or author notice names someone not in `owner_names`,
   and nothing in dot-directories. A repository that is still a project
   template someone else wrote is not recognised: put it in `skip_projects`.
4. **Secrets**: nothing from files the manifest's scan flagged. An example with
   a secret-shaped string is dropped, not redacted.
5. **Personal data**: e-mail addresses and phone numbers get a stand-in, the
   same before and after a change; an example that would have to write one is
   dropped. Account and national id numbers drop the
   example. These are patterns: **names and postal addresses are not detected**.
   Read a sample.
6. **Names** of projects in `deny_classes`, and `deny_terms`, drop the example.
   See [Names](#names-that-may-not-appear).
7. **Near-duplicates** (MinHash over the target, `limits.near_duplicate`).

### Names that may not appear

The name of every project in `deny_classes` is searched for by itself, at the
start of a word, in any case. A name shorter than five characters, on the
built-in list of common words (`GENERIC_NAMES` in `dataset/build.py`), in
`generic_names`, or the same as a folder of a project you train on would hit
ordinary text. It is not skipped: `plan`, `build` and `verify` stop with exit
code 2 and list such names until `deny_terms` has each in one of these forms:

| entry | finds | does not find |
|---|---|---|
| `word:web` | `web`, `Web.`, `web_api` | `website`, `WebApi` |
| `path:web` | `src/web/x`, `web/`, `host/web.git` | "the web", `website/`, `web.py` |
| `path:acme/web` | `~/acme/web/x`, "see acme/web" | `src/web/x` |
| `web` | every word that starts so, `website` too | `cobweb` |

A `path:` entry with folders counts only for the project at that place (the end
of its `rel` or `path`); a second project called `web` needs its own. The longer
the path, the fewer good examples are lost, and the more mentions without the
path are missed.

## 2. Example types

| type | the model sees | the target |
|---|---|---|
| `commit` | the commit message; `view_file` results of the files before | `edit_file` / `write_file` calls, `finish` |
| `completion` | a file with one body masked; signatures it uses from other files | the function |
| `question` | a question; passages from `search_knowledge` | an answer with exact paths and names |
| `transcript` | what you asked an agent for | the commit it led to, as in `commit` |

Prompts, tools and tool outputs are the evaluation harness's own
(`llm_gate.eval.agent`, `.run`; `run_tests` is described for the commit's
language where the harness has a runner for it). A commit's edits are replayed on the old text;
the example is kept only if they give the new text exactly. A third of the
commit examples (`limits.conventions_share`) carry the start of the
repository's `AGENTS.md` or `CLAUDE.md` in the system message, as context.

**Questions** are written by a local model (`qa.model`, a name from
`agent.yaml eval.models`) from one passage, then checked without a model: the
answer names the file, every path exists, every identifier and number is in the
passage. A second call asks whether the passage supports the answer.
Every request to the gate, here and for `session_judge`, carries
`X-LLM-Gate-Cloud: never`: when no local server answers, the build stops, and
the gate's cloud fallback ([PRIVACY.md](PRIVACY.md) §2) is not used. It also
carries `x_rag: false`, so that neither a `+rag` name nor `rag: first` in the
gate's configuration adds passages of other projects; an answer that reports
passages stops the build. Conversation models (`gate-rag`, `gate-chat`, ...) know
neither switch and are refused.

Secrets, personal data, names that may not appear and held-out content are looked
for **before** a prompt is sent, for questions and for `session_judge`
(`secret_scanner` too, if set), and again in the finished example. What fails
is not sent and is counted as `not sent ...`.

**Transcripts** come from Claude Code session logs (`sessions`). A record (your
turn, or a `git commit` call) belongs to a project only if the working directory
the log recorded for it is inside that project's root, links followed, and not in
another project or repository inside it. A record without a working directory is
not used. Your turns are then paired with that project's commits made within four
minutes after a commit call (the last three turns before each). The
build prints, and `version.json` and the data card list, how many session records
were dropped and why. The target is always the code in
git. What an assistant wrote in the log is never a target; its last words before
a short reply of yours are kept as context.

**AI-assisted commits.** `origin.ai_coauthored` marks commits whose trailer
names an assistant (`ai_trailers`). `ai_coauthored: exclude` leaves them out.
Function bodies carry no such mark. Whether you may train on such code is
between you and that assistant's terms.

## 3. Format

`train.jsonl` and `validation.jsonl`, one JSON object per line:

| field | meaning |
|---|---|
| `id` | hash of the content; the same example keeps its id across versions |
| `kind`, `project`, `language`, `time`, `origin` | where it comes from |
| `messages`, `tools` | the chat. Tool-call `arguments` are **objects**, as chat templates expect, not JSON strings |
| `messages[].weight` | on assistant messages: 1 = target, 0 = context. Put loss on 1 only |
| `chat_template_kwargs` | `{"enable_thinking": false}`: the targets hold no reasoning, so render them in the template's non-thinking mode, or the model learns to skip thinking when asked to think |
| `tokens_est`, `target_tokens_est` | characters / `limits.chars_per_token` |

Render with the base model's **own** chat template.

The split is by project and time, not at random: `val_repo_share` of the
projects, and the newest `val_time_share` of every history with at least
`val_time_min_commits` commits. Functions for training are taken from the state
*before* that newest part.

## 4. The gates

Before a version appears, its written files are read back and checked:

* **held out** — no commit hash (or abbreviation of seven or more digits) and no
  run of six non-trivial lines from a held-out repository, or from anything
  committed after the cut-off or on top of such a commit, wherever it turns up.
  Indentation is ignored. A held-out repository that cannot be read stops the
  build.
* **secrets** — the built-in patterns, and `secret_scanner` if set.

A failure writes no version. `verify` runs both again on an existing one.

## 5. Using it

```sh
llm-gate-dataset plan   --config site.yaml            # projects it would read
llm-gate-dataset build  --config site.yaml --name v1
llm-gate-dataset build  --config site.yaml --name v2 --since v1
llm-gate-dataset diff   v1 v2
llm-gate-dataset verify --config site.yaml --name v1
llm-gate-dataset sample --config site.yaml --name v1 --per-kind 30 --out sample.txt
```

A version is a directory `<datasets>/<name>/` with the two splits, `version.json`
(inputs, digests, counts, gates), `DATA-CARD.md` and, with `--since`,
`changes-since-<old>.json`: projects that changed, example ids added and
removed. Versions are never overwritten.

Mined projects are cached by their state, the lock, the limits and the code;
model answers by model name and prompt. The same inputs and cache give the same
files. Without the answer cache the questions are asked again, and may differ:
keep it. `--no-model` uses cached answers only. While GameMode is active, a model
in `eval.pause_on_gamemode` is not asked, and a gate that stays unreachable
stops the build; run the same command again later.

| | where |
|---|---|
| datasets | `LLM_GATE_DATASET_DIR`, else `<state>/corpus/datasets` |
| cache | `dataset.cache`, else `dataset-cache` beside the datasets |

Settings are the `dataset` section of `agent.yaml`; `--config` lays a YAML file
with the same keys over it. `limits` (defaults in
`llm_gate.dataset.settings.Limits`):

| key | default | meaning |
|---|---|---|
| `max_example_chars` | 48000 | longest example |
| `max_changed_lines`, `max_files` | 600, 12 | largest commit |
| `min_message_chars` | 20 | shortest commit message |
| `completion_min_lines`, `completion_max_lines` | 4, 60 | size of a body |
| `completion_context_chars` | 14000 | how much of the file is shown |
| `completions_per_file`, `completions_per_project` | 6, 400 | caps |
| `completion_test_share` | 0.2 | share of test functions |
| `conventions_chars`, `conventions_share` | 3000, 0.33 | agent instructions as context |
| `near_duplicate` | 0.8 | similarity that counts as a repeat |
| `val_repo_share`, `val_time_share`, `val_time_min_commits` | 0.06, 0.1, 20 | the split |
| `chars_per_token` | 3.5 | for the estimates |

**Datasets are private data.** They hold your code and your words to agents.
Keep them, the cache and the site file out of git. Directories are made `0700`
and files `0600`, whatever the umask, `sample --out` included; what an earlier
version left wider in the datasets directory and the cache is narrowed by the
next `build`, which says so. An existing folder you name in `--out` keeps its
own mode.

## 6. Limits

* **Versions built before these rules** (sessions matched by folder, declared
  classes, retrieval off, short names) are not repaired, and `verify` cannot
  tell where a request was typed, whether the gate added passages or whether
  a project may still be read: build a new version. Model answers cached
  before are not used again; delete the old cache if you do not want to keep it.
* A session is placed by its folder, not its subject: a request typed inside a
  project about something else counts as that project's. Links are followed as
  they are today. A log copied from another machine is matched by the path in it,
  which may be another project here.
* A declared class is read where the project is read. A project that is not on
  this machine, or a folder with a class only in the registry of `llm-gate new`
  and no file of its own, is judged by the manifest and by the project around it.
* A project the manifest itself marks both `rag: private` and `train: yes` is used.
* Names are found as written: not abbreviated, translated or misspelt, nor in
  the forms the table above leaves out.
* The patterns for secrets and personal data miss what has no such shape, and
  names of people are not detected at all (§1).
* File modes do not protect from the administrator, from backups or on file
  systems without them.

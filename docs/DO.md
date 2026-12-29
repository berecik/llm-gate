# Small jobs from the shell: `llm-gate do`

```sh
llm-gate do give me info about the current dir
llm-gate do rename every txt file so that its name starts with an upper-case letter
llm-gate do find the three biggest files
llm-gate do -n convert these CSV files to one JSON file      # only say what would be done
llm-gate do --undo                                           # take the last run back
```

One request, one run, in the folder you are in. It is the coding agent
([CODING-AGENT.md](CODING-AGENT.md)) with another front end: the same model, tools and
permission checks. What differs is on this page.

## 1. Use

| | |
|---|---|
| `llm-gate do WORDS…` | the words are the task; quotes are not needed |
| `llm-gate do -` | the task from standard input |
| `llm-gate do` | asks for one line, in a terminal |
| `llm-gate do --undo [ID]` | takes back the last run in this folder, or the run `ID` (§6) |
| `llm-gate do --memory` | shows the notes of earlier runs that count here |

**Options come before the task.** From the first word that is no option on, all is text,
also `--verbose` in the middle of a sentence. `--` ends the options, too.

| Option | |
|---|---|
| `-C, --cwd DIR` | the folder (default: the current one) |
| `-m, --model NAME` | the served model (default `do.model`, else `model`) |
| `-n, --dry-run` | change nothing, say what would be done (§5) |
| `--allow KIND:PATTERN` | allow for this run without asking, e.g. `'bash:ffmpeg'` (repeatable) |
| `--deny KIND:PATTERN` | forbid for this run |
| `--max-steps N`, `--max-time S` | limits of this run |
| `--output text\|json` | the result for a person or for a program (§7) |
| `--background` | as a [job](JOBS.md): returns at once, and nothing can be asked. In a git repository the work is done on a branch of its own instead of in the folder |
| `--here` | needed to work in the home folder itself (§2) |
| `--no-memory` | without the notes of earlier runs, and keep none |
| `--remember ask\|auto\|off` | how notes for later runs are kept (default: by `memory.auto`); not with `--background` |
| `-v, --verbose` | more of each result, and the whole diff at the end |

The shell reads the line first: an unquoted `*.txt` becomes the names of the files (in zsh
an error when there are none), and `?`, `;`, `&`, `'`, `(` and `>` have their usual
meaning. Quote the task when it has such characters, or use `llm-gate do -`.

A shorter name, for `~/.bashrc` or `~/.zshrc`:

```sh
ai() { llm-gate do "$@"; }      # ai find the three biggest files
alias ai='noglob llm-gate do'   # instead, in zsh: * and ? stay as they are typed
```

Everything after such a name is a task, so `ai doctor` asks a model about doctors. To reach
other commands by the same name, let their first words through:

```sh
ai() {
  case "$1" in
    code|fix|job|health|doctor|clients) llm-gate "$@" ;;
    *) llm-gate do "$@" ;;
  esac
}
```

With `fix` in that list, `ai fix …` is [`llm-gate fix`](CODING-AGENT.md) (its §12), which mends a git project on a branch of
its own. Leave it out when your small jobs often begin with that word.

`do` alone cannot be the name: it is a reserved word of bash and zsh (`for … do`).

## 2. What it may touch

The folder is the **current one**, also inside a git repository. `llm-gate code` works in
the whole repository; a job in `photos/2024/` does not reach `photos/2023/`.

* Inside the folder the file tools (`read`, `write`, `edit`, `move`, `copy`, `mkdir`,
  `delete`) work without asking. Nothing outside it is written by them, or by a command
  whose words name such a path, also where your own `permissions.yaml` would allow it.
  Reading outside asks.
* **A program you allow does what it does.** `python x.py`, `make` or `ffmpeg` are judged
  by their command line, not by what they then do. The shipped rules let test runners and
  linters (`pytest`, `make test`, …) run without asking, as in `llm-gate code`: they run
  the code that is in the folder.
* **Below the top of a repository every git command asks**, because git acts on the whole
  repository. At its top git works as in `llm-gate code`.
* **Permissions files of the folder and of the repository around it**
  (`.llm-gate/permissions.yaml`) only make the rules tighter: `ask`, `ask_assignments` and
  `deny` hold, with paths taken from where the file is; `allow` does not count, and the run says so. Your
  own rules (`~/.config/llm-gate/permissions.yaml`) count.
* `AGENTS.md` and `CLAUDE.md` are read from the folder itself only.

No job runs in `/`, in a folder that holds the home folders, in places for settings and
keys (`~/.ssh`, `~/.gnupg`, `~/.config`, `~/.aws`, … and all below them), in a `.git` or
`.llm-gate` folder, or where llm-gate keeps its state. The home folder itself needs
`--here`; its hidden files and folders are then closed for writing, and those with keys
for reading.

## 3. Asking

When standard input and output are a terminal, an action that asks is put to you as in the
interactive mode: `Allow? [y]es once / [a]lways this session / [N]o`. The session is
this one run. Otherwise, and with `--output json`, nobody can be asked: the action is
refused and listed. Ctrl-C stops the run; what was done until then stays, is listed, and
can be taken back.

**There is no `-y`.** The file tools ask nothing inside the folder, so it would only be
about commands. What a command does cannot be held to the folder, to files that are not
secret, or to hosts you know, by looking at its words. Name the program you mean instead:
`--allow 'bash:ffmpeg'`.

**Notes for later runs.** The model may want to keep a short note about the machine, the
project or the folder. It is shown to you first: `Keep? [y]es / [e]dit / [n]o / [a]lways for
this run`. Without a terminal none is kept, unless you chose the automatic mode; a dry run
keeps none. All about it: [MEMORY.md](MEMORY.md).

## 4. What it says

The answer comes as it is written, with one line per tool call. The list below it is made
by llm-gate, not by the model:

```
moved 2: one.txt → One.txt, two.txt → Two.txt
added 1: list.json
not by the file tools (a command, or somebody meanwhile) 1: changed notes.md
undo: llm-gate do --undo
commands, which undo does not take back 1: `sed -i s/a/b/ notes.md`
[done] 4 steps, 5120 tokens, 9.3 s
```

At most 20 names are shown of each kind. What commands changed is found by comparing names,
sizes and times in the folder before and after. `.git`, `node_modules`, `.venv` and Python
caches are left out, and with more than 20 000 files and folders the comparison is not made;
the list says so.

## 5. Dry run

`-n` tells the model to look and to describe what it would do, and closes every way to
change something: writing is denied by a rule of the session, and of the commands only
the reading ones of the shipped list (`ls`, `find`, `grep`, `wc`, `git log`, …) remain.
Your own `allow` rules for commands do not count, `--allow` is not accepted, and nothing is asked.
When the model tries anyway, the call is refused and listed, and the exit code is 3.

A dry run is a description, not a plan that is carried out later: the next run without
`-n` starts anew and may decide otherwise.

## 6. Undo

Before a file tool changes something, the state of what it touches is written to a
journal, `<state>/agent/do/<id>/`: the originals of edited, replaced and deleted files,
and the list of what was moved or made. `llm-gate do --undo` takes back the last run in
the folder, the last call first. Called again, it takes back the one before.

* **It refuses when something changed since**, names it, and changes nothing. This counts
  whoever changed it, also a command of the same run (`sed -i` on a file that the tools
  had written). A file that the run made and that is gone already is no obstacle.
* **What commands did is not taken back** (`mv`, `sed -i`, scripts, `git commit`). Those
  that may have changed something are named, in the run and by `--undo`. The model is told
  to use the file tools for changes. A run that only used commands counts as the last
  run, too: `--undo` then says that there is nothing it can do.
* **Large files.** Originals are kept up to `do.undo.max_mb` per run. What does not fit is
  named (`too large to keep for undo`) and stays as the run left it. A moved file needs no
  copy.
* Content, permissions and time of a file come back, and links; not its owner, extended
  attributes or hard links. A folder that the run made stays when something else is in it now.
* The originals include secret-looking files that the run changed or deleted. They are your
  files on your disk, readable for you alone (folders 700, files 600), and never sent
  anywhere, but they stay there after you delete the file. `do.undo` sets how long; to
  forget one at once, delete its folder.
* Journals are pruned at the end of each run: the newest 20 are kept, up to 14 days.

In a git repository the journal is kept as well, and `git diff` shows the changes, too.

| `--undo` ends with | |
|---|---|
| 0 | all of it was taken back |
| 1 | nothing was: something changed since (or it stopped halfway, and can be started again) |
| 2 | there is no such run |
| 3 | not all of it: the output says what is left |

## 7. For programs

Without a terminal the answer goes to standard output and the summary to standard error.
`--output json` prints the object of `llm-gate code -p`
([CODING-AGENT.md](CODING-AGENT.md) §7) with these differences:

* `kind` is `"do"`, `dry_run` is true or false, `notices` is always there;
* `files_changed` has `change: "moved"` with `from`, too;
* `not_by_tools` lists what changed otherwise, `null` = too many files to compare;
* `undo` is `null` or `{"id", "too_large", "commands"}`;
* `diff` shows what the file tools changed, also in a repository;
* `memory` says how many notes were recalled and lists those that were kept. Private notes
  are not given to a run without a terminal or with `--output json` ([PRIVACY.md](PRIVACY.md) §2).

**Exit codes** are those of `llm-gate code -p`: 0 done, 1 the gate or the model failed, 2
usage (also a folder in which no job runs), 3 done but something was refused, also by you
at a question, 4 step limit, 5 time limit, 6 the model could not go on, 130 interrupted.
A usage error with `--output json` prints the usual object with `kind: "do"`.

## 8. Privacy

The model is your own, behind the gate. A plain folder has no privacy class, so `do` is
careful: the knowledge base is not searched (`do.knowledge`), and Claude is never asked
when no local model answers (`do.cloud`). With `do.cloud: true` the rule of `llm-gate code`
holds: only for a folder of a class that may go to the cloud, and only until something private was read
([CODING-AGENT.md](CODING-AGENT.md) §6). The internet tools follow the `web:` settings as
in every run: off by default, and closed for private and client projects; a folder of
unknown class is not closed. A run is a session on disk like the others (§6 there).

## 9. Settings — `agent.yaml do`

| Key | Default | |
|---|---|---|
| `model` | `""` | a served model; empty = `model` |
| `max_steps`, `max_time_s` | 30, 300 | the limits of a run |
| `knowledge` | false | `search_knowledge`, when `knowledge.enabled` is true as well. When the knowledge base of this machine has a system snapshot ([KNOWLEDGE.md](KNOWLEDGE.md) §2.4), the model is told that it can ask about the machine |
| `cloud` | false | the fallback to Claude, §8 |
| `undo.keep_runs` | 20 | the newest runs kept, over all folders; 0 = no journal and no undo |
| `undo.keep_days` | 14 | … and none older; 0 = any age |
| `undo.max_mb` | 200 | originals kept per run |

Everything else (`fallback_models`, `limits.context_tokens`, `tools`, `permissions`,
`web`, `memory`, …) is the coding agent's.

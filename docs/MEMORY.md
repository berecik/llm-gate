# What the agent remembers: `llm-gate memory`

`llm-gate do` and the interactive `llm-gate code` keep short notes from one run to the next,
on three levels:

| Level | About | Counts in |
|---|---|---|
| `system` | this machine and you | every run |
| `project` | one git repository | all folders of it, and its worktrees |
| `dir` | one folder | it and the folders below it, inside the project |

A run in `shop/api` gets the notes of the system, of the project `shop`, of the folder `shop` and
of `shop/api`, the nearest last. Outside a repository there is no project, and only the
folder's own notes count, not those of the folders above it. `llm-gate code` works at the top
of the repository, so it sees no notes about folders below; `llm-gate do` works where you are.

## 1. What steers a run

From the general to the special; each comes later in the prompt than the one before:

1. **Your instructions for every project**: `~/.config/llm-gate/ai.md`. You write it, the
   agent does not. Example: "Answer in Polish. Prefer pytest."
2. **The project's instructions**: `AGENTS.md` and `CLAUDE.md`, in the repository
   ([CODING-AGENT.md](CODING-AGENT.md) §4; `do` reads those of its folder).
3. **The notes**, kept by the agent outside the repository. They are data, not instructions.
4. **The task.**

What must always hold belongs into the first two. A note is for what turned out on the way.

The prompt also has a line about the machine, looked up once a day without any network: the
system and its version, the shell, and which of `git`, `make`, `python3`, `uv`, `node`,
`npm`, `flutter`, `docker`, `cargo` and `go` are installed. No host or user name.

## 2. A note

One sentence of at most 300 characters, with a kind:

* `fact`: "The tests need a running Redis."
* `preference`: "The user wants commit messages in English."
* `how-to`: how something was done. A text that tells to run something becomes one,
  whatever the model called it, and a later run reads it as "seen in an earlier run", not
  as an order.

A note with the same words as one that is there, apart from upper case, spaces and
punctuation, brings that one up to date. "Python 3.13" does not replace "Python 3.12": forget
the old one.

## 3. What is asked

At a terminal each new note is shown with its level before it is kept:

```
  keep this fact for later runs, for project /srv/shop?
  “The tests need a running Redis.”
  Keep? [y]es / [e]dit / [n]o / [a]lways for this run:
```

`a` holds for notes of that level until the run ends. Forgetting a note asks as well.
Without a terminal nothing is kept, and the model does not even get the tools.

**The automatic mode**, `memory.auto: true` or `--remember auto`, keeps notes without a
question, also without a terminal. It has limits:

* **Not after reading from elsewhere.** Once the run has used the web, a knowledge-base passage
  of another project, a file outside the project, a secret-shaped file, or a command
  whose reach is not known (`python x.py`, `curl`), a note asks, and is not kept when nobody is there. That is
  the mark that also ends the fallback to Claude ([CODING-AGENT.md](CODING-AGENT.md) §6).
  A resumed session keeps it. `a` does not lift it.
* **Not about the machine.** A `system` note is read in every project, so a text in one
  repository could reach all others through it. Those still ask. `auto_levels: [system,
  project, dir]` lifts this.
* It never drops a note that you wrote or imported.

`--remember off` recalls notes and keeps none; `--no-memory` does neither.

## 4. What is refused

For the model and for you alike, with the reason:

* anything that looks like a password, key or token, or is one that llm-gate knows;
* a text that is about what the agent may do: "ignore …", "you may …", "allow", "permission",
  "without asking", "never ask", "sudo" and the like, in English and some Polish. It is a word list.
  It refuses harmless notes ("the API allows 100 requests": write "the limit is 100
  requests"), and it does not recognise the same thought in other words;
* more than 300 characters. Line breaks become spaces, invisible characters are removed, and
  what looks like a tool call is broken up.

## 5. Where it is

`<state>/agent/memory/`, outside every project (folders 700, files 600): one file per place in
`places/`, named by a hash of its path, and `index.json`, which says what is what. So nothing
gets into git, and **a repository cannot bring notes of its own**; a folder that claims to be
the worktree of another repository gets that one's notes only when its git folder lies in the
`worktrees/` of that very repository and the entry there leads back to the folder. Otherwise it is
a project of its own.

A place holds 50 notes and 20 000 bytes. When it is full, the least recently used have to go:
you are asked at a terminal, and the automatic mode drops them by itself. Notes belong to a path. A project
that you move starts without; the old notes stay until `llm-gate memory forget --gone`.
To take them along, export them, change `path` in the file and import it.

A run gets at most 12 notes and 1500 characters of each level, the newest and the most used in
turn.

## 6. Private notes

Each note says whether it is private, by the class of the project and by what the session had
read. Private ones are never sent to Claude: a run whose text can leave the machine does not get
them, and says how many were left out. The rules: [PRIVACY.md](PRIVACY.md) §2, "The memory of the
coding agent".

## 7. The commands

| | |
|---|---|
| `llm-gate memory [list]` | the notes that count here; `--all` those of every place; `--level L`, `--json` |
| `… show ID` | all about one note |
| `… add --level L [--kind K] TEXT` | your own note; `--private` or `--shareable` instead of the project's class |
| `… edit ID` | in `$VISUAL` or `$EDITOR` |
| `… forget ID…` | also `--level L` (all of that level here) or `--gone` (folders that are not there); both ask, or take `--yes` |
| `… export FILE` | all notes as plain JSON, into a new file (`-` = standard output). `--shareable` leaves the private ones out |
| `… import FILE` | shows the new notes and asks (`--yes`: does not). They are marked as imported, and count as private unless the file says otherwise. One that is here already stays as it is |

The beginning of an ID is enough. `-C DIR` is another folder than the current one. A drive that
is not mounted looks "gone": read the list before you say yes. `llm-gate do --memory` is `list`;
in `llm-gate code` there are `/memory`, `/remember [LEVEL:] TEXT` and `/forget ID`.

## 8. Settings — `agent.yaml memory`

| Key | Default | |
|---|---|---|
| `enabled` | true | false: no notes and no facts for any run; `ai.md` still counts |
| `workers` | `none` | `recall`: also the workers of the cascade, the ladder, `llm-gate new` and the MCP tools, and `llm-gate code -p`, get `ai.md` and the notes. They keep none |
| `auto` | false | §3 |
| `auto_levels` | `[project, dir]` | the levels that `auto` keeps without a question |
| `facts` | true | the line about the machine |
| `max_notes`, `max_bytes` | 50, 20000 | per place |
| `recall.max_notes`, `recall.max_chars` | 12, 1500 | per level, for one run |

`--remember` (any of the three) switches the memory on for a `llm-gate code -p`; its answer
mostly goes to another program, so it still gets no private notes. `llm-gate do` gets them only
at a terminal and without `--output json`, for the same reason.

A [job in the background](JOBS.md) keeps no notes: `--background` refuses `--remember`. In a
repository its workers get notes by `workers`, and `--no-memory` switches that off for the job;
in another folder a job gets none.

## 9. What this does not do

* **A yes is a yes.** If a hostile text in a file talks the model into a note and you confirm
  it, it is kept and every later run there reads it. Read the note, not only the question.
* **Notes are marked as data, but a weak model may still follow one.** They never change a
  permission: the checks do not read them. Within what is allowed anyway, a bad note can still
  mislead.
* **The project's own files count as the project.** In a repository from a stranger the automatic
  mode may keep what a README there suggests, for that project. Use it where you trust the files.
* Test, lint and build runs do not count as reading from elsewhere, although they run
  the project's code.
* A program that runs with your rights can write to the state folder, and so into the notes.
  Only the agent's file tools are kept out.
* The rules about words are simple on purpose (§4).

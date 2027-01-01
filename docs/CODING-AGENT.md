# The coding agent: `llm-gate code`

A terminal coding agent that runs on your own models through the gate. It
reads, searches and edits the files of the project you start it in, runs
commands with your permission, searches your knowledge base, keeps every
session on disk, and has a headless mode that other programs can use as a
local worker.

It talks to the gate's OpenAI door (`POST /v1/chat/completions`, streaming,
with tools) on the coding models of `llm.yaml gateway.code_models` — see
[KNOWLEDGE.md](KNOWLEDGE.md) §4.2. Standard library only; no extra packages.

`llm-gate code --claude …` starts Claude Code on the gate instead (the
launcher, [CLAUDE-CODE.md](CLAUDE-CODE.md)); `llm-gate code --cascade -p …`
puts this agent inside the cascade — checks first, the local models, Claude
only when they are stuck or the change is risky ([CASCADE.md](CASCADE.md)).
Everything below is about llm-gate's own agent.

For a small job in any folder ("rename every txt file …") there is `llm-gate do WORDS…`:
the same agent for one request, held to the current folder, with undo ([DO.md](DO.md)).
`llm-gate job start -- TASK…`, or `-p TASK --background`, works without the terminal and
leaves a branch ([JOBS.md](JOBS.md)). `llm-gate fix '…'` takes a complaint about the project and
mends it (§12).

## 1. Use

```sh
export LLM_GATE_TOKEN=…                    # the gate's token
export LLM_GATE_URL=http://gpu-box:18100   # if the gate is not on this machine
cd my-project
llm-gate code                              # interactive
llm-gate code -p "fix the failing test"    # one task, headless
python -m llm_gate.agent …                 # the same command
```

The **project root** is the top of the git repository you are in (or the
current folder outside a repository). Every command runs there; edits inside
it are free; nothing outside it is written without your word.

Interactive mode is a plain prompt (readline history). Answers stream as they
come; every tool call is one line (`● edit src/calc.py`), edits show a
coloured diff, and an action that needs your permission asks:

```
● bash curl -s https://example.org/api
  bash needs your permission: commands ask unless a rule allows them
  curl -s https://example.org/api
  Allow? [y]es once / [a]lways this session / [N]o:
```

`a` allows exactly that command (every part of it) for the rest of the
session. **Ctrl-C** stops the current step — a running command is killed, the
conversation stays valid — and returns to the prompt; **Ctrl-D** or `/quit`
leaves.

| Command | |
|---|---|
| `/help` | the list |
| `/model [NAME]` | show or change the served model |
| `/permissions` | the rules of every layer |
| `/permissions allow KIND PATTERN` | allow for this session (`KIND`: `bash`, `read`, `write`, `web`) |
| `/permissions deny KIND PATTERN` | deny for this session |
| `/cost` | tokens in/out/cached, requests, model time, tool calls and failures |
| `/compact` | shorten old tool results now |
| `/todo` | the agent's task list |
| `/cascade [--plan] [--local-only] TASK` | run a task through the cascade (below) |
| `/resume [ID]` | list this project's sessions, or continue one |
| `/memory` | the notes of earlier runs that count here ([MEMORY.md](MEMORY.md)) |
| `/remember [LEVEL:] TEXT`, `/forget ID` | keep a note (level `system`, `project` or `dir`), remove one |
| `/quit` | leave |

`/cascade TASK` runs the [cascade](CASCADE.md) on the session's project, in a
separate git worktree, with the session's settings and its `/permissions`
rules (an allowed write outside the project is not passed on). It also works on a
project whose checks fail already (`--fix-baseline` on the command line). It prints the
diff and the short summary, and when the checks pass asks before applying the
diff to your working tree; without a yes, or when standard input is not a
terminal, nothing is applied. **Ctrl-C** stops the whole cascade. The
conversation then continues: the agent gets a one-line note of the result with
your next prompt. `/cost` does not count the cascade; `llm-gate code cost` does.

Options:

| Option | |
|---|---|
| `-p, --print TASK` | run one task headless (`-` reads it from standard input) |
| `--output text\|json` | headless output (below) |
| `-m, --model NAME` | the served model (default `agent.model`) |
| `-C, --cwd DIR` | the project folder |
| `-c, --continue` | continue the last session of this project |
| `-r, --resume [ID]` | continue a session (an unambiguous prefix of the id is enough; no id = the last one here) |
| `--worktree` | headless: work in a fresh git worktree, return a diff |
| `--keep-worktree` | do not remove that worktree afterwards |
| `--link WHAT` | for a run in a worktree, also of a cascade or ladder: which installed folders are linked into it, instead of `worktree.link`: `auto`, `none`, or a folder such as `api/.venv` (repeatable; §7) |
| `--max-steps N`, `--max-time S` | override the limits for this run |
| `--allow KIND:PATTERN`, `--deny KIND:PATTERN` | session rules from the command line (repeatable) |
| `--no-memory`, `--remember ask\|auto\|off` | without the notes of earlier runs; how new ones are kept ([MEMORY.md](MEMORY.md)) |
| `-v, --verbose` | headless: progress on standard error |
| `--show-reasoning` | show the model's reasoning text |
| `--cascade` | with `-p`: run the task through the cascade ([CASCADE.md](CASCADE.md)); also `--apply`, `--fix-baseline`, `--plan` / `--no-plan`, `--local-only`, `--deep-model NAME` (`-m` sets level 1) |
| `--check` | would a ladder with these options start here? One line for each thing it needs; nothing is run or changed; exit code 8 when something would stop it ([LADDER.md](LADDER.md) §12) |

`llm-gate code cost [--days N] [--json]` and `llm-gate code trace [ID] [--list]
[--json]` summarise what the cascade used.

## 2. Tools

| Tool | Arguments | What it does |
|---|---|---|
| `read` | `path`, `offset`, `limit` | numbered lines; long files in pages |
| `symbol` | `path`, `name` | one function, method or class of a Python file with line numbers (`"add"`, `"Report.total"`); without `name` the names in the file with their lines |
| `glob` | `pattern`, `path` | file names; `*.py` matches at any depth, `src/**/*.ts` matches paths; honours `.gitignore` |
| `grep` | `pattern`, `path`, `glob`, `ignore_case` | `path:line: text`; an invalid regular expression is searched as literal text |
| `edit` | `path`, `old_string`, `new_string`, `replace_all` | exact replacement; must occur once unless `replace_all` |
| `write` | `path`, `content` | creates or replaces a whole file |
| `move` | `source`, `destination`, `overwrite` | moves or renames a file or a folder; into the destination when that is a folder or ends with `/` |
| `copy` | `source`, `destination`, `overwrite` | the same for a copy; links are copied as links |
| `mkdir` | `path` | a folder, with those above it |
| `delete` | `path`, `recursive` | removes a file, an empty folder, or with `recursive` a folder with all in it |
| `bash` | `command`, `timeout` | runs in the project root, output and exit code |
| `search_knowledge` | `query`, `project`, `top_k` | passages from the knowledge base: of the current project, or of the one named, or of all with `project: "*"` |
| `web_search` | `query`, `max_results` | search results from the internet; the web tools are **off** until you switch them on (§11) |
| `web_fetch` | `url`, `max_chars`, `offset` | a page or text file from the internet as text, in parts |
| `download` | `url`, `path`, `sha256`, `overwrite` | saves a file from the internet in the project |
| `todo` | `items` (`text`, `status`: `pending`/`in_progress`/`done`) | the task list |
| `remember` | `level`, `text`, `kind` | keeps a short note for later runs, after a question ([MEMORY.md](MEMORY.md)); there only where a note can be kept |
| `forget` | `id` | removes such a note |

Errors come back as text starting with `Error:` that says what to do next —
for example a non-unique `edit` lists every match with its line number and
suggests more context or `replace_all`; an `old_string` that is not found
shows the closest lines and says whether only the whitespace differs.
`move` and `copy` replace a file only with `overwrite: true`, and never a folder. All
three stop at a number of files and folders (`tools.move.max_files`, `tools.copy.max_files`
1000, `tools.delete.max_files` 200) and `copy` at `tools.copy.max_bytes` (50 MB). A link
is moved, copied or removed itself; what it leads to stays.
`edit`, `write` and `copy` never write into a file that is there: the new content goes
into a file beside it, which then takes its place. So a hard link to a file elsewhere
stops being one, and the other file keeps its content. What a call names is looked at
again when it runs. The answer to a change of a secret-shaped file shows no content.
`write` ends a text file with a line end when the content has none, and says so; a file
that was there without one keeps it so, and `edit` changes only what it names.
`write` and `edit` refuse the mark of a redaction, `[REDACTED]`, in a file that has none, where
it stands as the value of a name that says secret (after `password =`), as the password
in an address, or without quotes in code: there it is the copy of a text from which something was
taken out before the model saw it. A diff that adds it so is not applied either. Between quotes
or in a page it is a text like any other (`MASK = "[REDACTED]"`).
`symbol` is for large files: it shows one function without the rest. It opens what `read` may open, asks where
`read` asks and has its caps (`tools.read`). The name of a method is enough when only one class has it; a name that is not there is
answered with the nearest ones. Only Python is parsed. For another language, or a file with a syntax error, the
answer says so and gives the lines that have the name, to go on with `read`. Module-level variables are not listed.
`grep` opens only files that `read` may open without asking: a secret-shaped file and a
link that leaves the project are left out, and the answer counts them and names the first.
That is no refusal, so a headless run does not end with exit code 3 for it.
Common misspellings of tool and argument names (`read_file`, `file_path`,
`old_str`, `str_replace`, `cmd`…) are accepted; arguments sent as a string
inside a string are unpacked; tool calls that a model writes as
`<tool_call>{…}</tool_call>` text are read too.

In a worker's run, a command that fails again and again in the same way says so in its
result ([CASCADE.md](CASCADE.md) §2, *The same failure again*).

`bash` never keeps state between calls (each starts in the root), never
outlives the task's time limit, keeps the head and tail of long
output, and does not pass the gate
token or Claude/OpenAI API keys to the command. `PAGER` and `GIT_PAGER` are
`cat`; git never prompts and opens no editor (`GIT_EDITOR` is `true`: a message is given
with `-m`). When git does not know who commits, the result tells the model to stop and
report it, not to set a name.

**Nothing a command started outlives it.** This holds for `bash`, the checks,
setup commands and `claude`, after a normal end, a timeout and Ctrl-C: what is
left gets SIGTERM, and SIGKILL after at most 5 s. So a server started with `&`
is gone in the next `bash` call: start it and use it in one command, or keep it
running yourself outside the agent.

* On Linux each command runs under a small process of llm-gate's own (named
  `llm-gate-run`), which finds every descendant, also one that left the process
  group or whose parent has ended (the server behind `go run`), and which ends them
  when llm-gate itself is killed, SIGKILL included.
* On macOS it is the process group only: a process that starts a session of its
  own (`setsid`) stays, and so does everything after a SIGKILL of llm-gate.
* Not stopped anywhere: what another service starts on request (`systemd-run`,
  `docker run -d`), processes of another user (`sudo`), and what is left when a
  command kills `llm-gate-run` itself with SIGKILL.

`search_knowledge` asks the gate (`POST /v1/rag/search`); when the gate does
not answer it reads the local knowledge store directly (if `rag.yaml` enables
one on this machine).

**It searches the project the agent works in** unless the model names another one, or
`"*"` for all. The first line of the answer says what was searched. When the current
project is not in the knowledge base, everything is searched and that line says so; when
nothing is found in it, the answer names `"*"` and the model decides. A git worktree
that its repository lists counts as that repository (a `.git` file that only claims it does not), so a cascade, a ladder and `--worktree` search the real
project; `llm-gate new` and the workers of the MCP tools use the same tool. The agent
sends the project's folder to your own gate, which knows the indexed folders
([KNOWLEDGE.md](KNOWLEDGE.md) §4). A gate on another machine has other paths: there the
name of the repository's folder counts too, if just one indexed project has it.
`knowledge.scope: all` searches everything by default.

With other nodes configured at the gate (`rag.yaml peers`), their passages come with the name of the
node, between marks, and count as text from outside the project. They are asked only with
`include_private: false` and in a project that Claude may see (§6) ([KNOWLEDGE.md](KNOWLEDGE.md) §5).

Private passages are included by default because the coding models run on local
upstreams, and a session that received one is never sent to Claude (§6); set
`agent.knowledge.include_private: false` if you point the agent at anything
else.

## 3. Permissions

Every tool call gets a verdict before it runs: **allow**, **ask** (you say yes
or no; headless mode cannot ask and refuses) or **deny**.

Built in:

* reads inside the project are free; reads outside it ask; secret-shaped
  paths (`.env`, `.ssh/`, `*.pem`, …, the knowledge base's list) ask;
* edits and new files inside the project are free; writes outside it are
  **denied**; writing `.llm-gate/**` (the agent's own permissions) is denied;
  writing `.git/**` asks. In a folder below (`pkg/.git`, `pkg/.llm-gate`, in any
  spelling of upper and lower case), and the project's `.git` itself (a file in a
  worktree), a write is denied, also by a redirection or `git mv`, and no rule lifts it;
* `edit` is a read too: it asks for `.env`, and a read rule that denies holds;
* a change that takes lines out of a `.gitignore` or adds an exception to it asks when a
  secret-shaped file that is there would no longer be ignored;
* `move`, `copy`, `mkdir` and `delete` count as a write to every path they change, so
  every write rule holds, and the source of `move` and `copy` as a read. In a folder
  every file counts: one that is protected refuses the whole call, by name. No rule or
  answer lets them touch anything outside the project, in a `.git` or `.llm-gate`, the
  project's root itself or a folder linked into a worktree, nor give a secret-shaped file
  a name that does not look like one. `rm`, `mv` and `cp` in `bash` stay commands that
  ask, so headless agents use the tools;
* commands ask, unless a rule allows them. Two forms need no rule: `cd FOLDER` as
  the first command of a line, into a folder of the project that exists (`cd api &&
  pytest`; not in a subshell, a pipe or the background), and `sed -n 'A,Bp' FILE`
  with line numbers or `$` only. `env` and `printenv` ask: they print the environment;
* folders linked into a worktree (`worktree.link`, §7) can be read and their
  programs run, like the project's own; secret-shaped files in them ask, and
  **writing through the link is denied**. Only plain readers (`ls`, `cat`, `grep`,
  `find`, `diff`, …) get a path there; another program (`ruff check --fix .venv`,
  `pytest --basetemp=.venv/x`) might write to it, so that asks;
* a command that would print a secret-shaped file of the project asks like a `read` of
  it, also when it does not name one plainly: `cat .e*`, `git show HEAD:.env` (there now
  or not), and a recursive `grep` or `rg` over a folder that holds such a file. The
  refusal of a search names the options that leave the files out
  (`--exclude=.env`, `--glob '!.env'`); a search with none below it runs as before.
  At most 50 000 entries are looked at, more asks. `node_modules`, `site-packages` and
  `.git` below the searched folder are not looked into, nor does `rg` count as reading
  hidden files unless it is told to (§10). A source file called `secrets`
  (`secrets.rs`, …) counts as secret-shaped, whatever it holds; the refusal names the `grep`
  tool, which searches the others and skips it;
* the same holds for git when it prints files nobody named: a patch (`git diff`,
  `git show REV`, `git log -p`, `git stash show -p`, `git format-patch --stdout`,
  `git status -v`) of the whole repository, and `git grep` (also with `-l` or `-c`, like
  `grep`) in the folder it runs in. It asks when a secret-shaped file lies in what the
  command covers; a pathspec that covers none (`git diff -- src tests`) and the
  forms without content (`--stat`, `--name-only`, `--name-status`, `--shortstat`,
  `--numstat`, `--no-patch`, `--quiet`, …) run as before. The refusal says so. Only
  files git tracks count, as its index lists them (it is read, git is not run), so an
  ignored `.env` is no reason to ask. All files of the working tree count instead for
  the forms that print others too (`git grep --untracked` or `--no-index`,
  `git diff --no-index`, `git stash show -u`) and when the index does not tell: a split
  or sparse one, one above 32 MB, `GIT_…=` variables, or a git command earlier in the line
  after which it cannot be told (`git add -f … && git diff --cached`). The files that
  submodules track count too.
  A tracked source file called `secrets.py` counts too; when it may be read, a `read`
  rule for it (`--allow 'read:src/secrets.py'`) also lifts this;
* variables that the same line sets to plain text are put in before paths are checked:
  `F=.env; cat $F` asks like `cat .env`. So are options and rules: `O=--output=f; git
  diff $O` asks like `git diff --output=f`, `X=push; git $X` is denied like `git push`.
  This only adds checks: a command that asks because of a variable still does. Neither
  quotes around the variable nor a substitution in its value are told apart, so
  `P='a -z'; rg "$P"` and `S=$(grep -lo x f); sort $S` ask, too;
* a path glued to a short option is a path: after `-`, what follows each letter is looked
  at (`grep -f.env`, `du -aX/x`). It counts when it exists outside the project, or when it
  is secret-shaped or closed by a read rule; so `-n5`, `-j8` and `-fPIC` are none. `file
  -f`/`-m` and `date -f` print what is in the file and always ask;
* options that follow links ask: `ls -L`/`-H`, `find -L`/`-H`/`-follow`, `du -L`/`-D`/`-H`,
  `tree -l`, `stat -L`. For `grep -R` and `rg -L` the files are looked at one by one, and it
  asks when one of them is outside or secret-shaped;
* the script of `sed` (`s/a/b/`, `/x/d`; the first plain word, or after `-e`) is no path, its
  files are. A script that may read or write a file or run a command (`r`, `w`, `e`), one
  with a `[`, and one that llm-gate cannot read are looked at like any other word, and so are
  the other scripts of that command;
* `sudo`, `su`, `doas`, `pkexec` are denied; a download piped into an
  interpreter (`curl … | sh`) is denied;
* a command that changes files (`rm`, `mv`, `cp`, `touch`, `tee`, `ln`,
  `chmod`, …) with an argument outside the project is a write there (denied);
  a redirection (`>`, `>>`, `&>`) to a file outside the project likewise;
  `/dev/null` and friends are fine.

**Command lines are read, not guessed.** A line is split into the simple
commands it would run — across `|`, `&&`, `||`, `;`, `&`, newlines,
subshells `( … )`, groups `{ …; }`, command substitutions `$( … )` and
backticks, process substitutions `<( … )`, and `sh -c '…'` — and **every part
must be allowed**; the worst verdict wins. Wrappers are looked through
(`time`, `env A=1`, `nice`, `timeout 60`, `command`, `exec`); git's global
options are normalised (`git -C . --no-pager push` is `git push`); a program
given by path in a system bin folder or in the project's `.venv/bin` /
`node_modules/.bin` is matched by its name, linked or not. A rule may also spell
the program as it is typed, or by its path from the project's root. Anything it cannot read with
confidence **asks** — here-documents (headless, the refusal says to put the text into a
file with the `write` tool and to run the command on it), `if`/`for`/`case`, arithmetic, an
unbalanced quote, `eval`, `source`, `xargs`, a program name or a path that
is only known when the shell runs (`$CMD`, `~/x`, `$HOME`), assignments that
change what runs (the list is below; `PAGER=…` and
`GIT_PAGER=…` whatever the value, also `cat`: use `git --no-pager`), also in front of
`sh -c '…'`, and git options that run other programs (`-c`, `--exec-path`). So does every
`GIT_…=` that is not known to be harmless (`GIT_TRACE=1` is, `GIT_TRACE=/x` writes a
file), and `env -i`, which takes llm-gate's own settings for git away. For git alone, so do
other assignments that give it another configuration (`HOME=…`, `XDG_CONFIG_HOME=…`). Others
(`LC_ALL=C git log`, `TZ=UTC …`, `NO_COLOR=1 …`) change nothing. Allow rules of the
shipped list do not hold when an option, shortened or not, turns a read-only command
into one that writes or runs another program (`find -delete/-exec`, `sort -o`,
`sort --compress-program`, `wc --files0-from`, `git branch -D`, `git diff --output`, `git blame --output`,
`rg --pre`, …).

**Variables that change what a command runs** ask, whatever rule allows the command, and the
reason names the variable (`sets RUSTC_WRAPPER, which changes what runs`). Headless, that is a
refusal; at `contained` the command runs in the sandbox instead. They are:

* the shell and the loader: `PATH`, `CDPATH`, `IFS`, `ENV`, `BASH_ENV`, `SHELLOPTS`, `BASHOPTS`, `PS4`,
  `SHELL`, `ZDOTDIR`, `PROMPT_COMMAND`, `BASH_FUNC_*`, `LD_*`, `DYLD_*`, `GCONV_PATH`, `OPENSSL_CONF` and its
  modules and engines;
* programs that others start: `EDITOR`, `VISUAL`, `PAGER`, `MANPAGER`, `LESSOPEN`, `LESSCLOSE`, `BROWSER`,
  `SSH_ASKPASS`, and git's own (above);
* make and C: `MAKEFLAGS`, `GNUMAKEFLAGS`, `MFLAGS`, `MAKEFILES`, `CC`, `CXX` (also `CC_*`, `CXX_*`, `HOST_…`,
  `TARGET_…`), `CPP`, `LD`, `AR`, `AS`, `FC`, `CFLAGS`, `CXXFLAGS`, `CPPFLAGS`, `LDFLAGS`, `PKG_CONFIG`,
  `PKG_CONFIG_PATH`, `COMPILER_PATH`, `GCC_EXEC_PREFIX`;
* Python: `PYTHON`, `PYTHONPATH`, `PYTHONHOME`, `PYTHONUSERBASE`, `PYTHONSTARTUP`, `PYTHONINSPECT`,
  `PYTHONBREAKPOINT`, `PYTHONWARNINGS` (it can import a module), `PYTHONPYCACHEPREFIX`, `PYTHONPLATLIBDIR`,
  `PYTHONEXECUTABLE`, `PYTEST_ADDOPTS`, `PYTEST_PLUGINS`, `COVERAGE_PROCESS_START`, `TOX_*`; for pip and uv another index, configuration, project or interpreter
  (`PIP_INDEX_URL`, `PIP_CONFIG_FILE`, `UV_INDEX*`, `UV_DEFAULT_INDEX`, `UV_PYTHON`, `UV_PROJECT`, …);
* Node: `NODE_OPTIONS`, `NODE_PATH`, `NODE_REPL_EXTERNAL_MODULE`, `BUN_OPTIONS`, `TS_NODE_COMPILER`,
  `TS_NODE_PROJECT`, `ESBUILD_BINARY_PATH`, `NAPI_RS_NATIVE_LIBRARY_PATH`, `COREPACK_*`, and in any case
  `npm_config_*`, `pnpm_config_*`, `yarn_*`;
* Rust: `RUSTC`, `RUSTC_WRAPPER`, `RUSTC_WORKSPACE_WRAPPER`, `RUSTDOC`, `RUSTFMT`, `RUSTFLAGS`,
  `RUSTDOCFLAGS`, `RUSTUP_HOME`, `RUSTUP_TOOLCHAIN`, `CARGO`, `CARGO_HOME`, `CARGO_ENCODED_…FLAGS`,
  `CARGO_TARGET_*` (also `CARGO_TARGET_DIR`), `CARGO_BUILD_*`, `CARGO_ALIAS_*`, `CARGO_REGISTRY_*`,
  `CARGO_REGISTRIES_*`;
* Go: `GOFLAGS`, `GOPATH`, `GOROOT`, `GOENV`, `GOWORK`, `GOTOOLCHAIN`, `GOTOOLDIR`, `GOPROXY`, `GOSUMDB`,
  `GONOSUMDB`, `GOPRIVATE`, `GOINSECURE`, `GOMODCACHE`, `GOCACHEPROG`, `GOAUTH`, `GCCGO`, and the four
  `CGO_…FLAGS`;
* others: `PERL5OPT`, `PERL5LIB`, `PERLLIB`, `PERL5DB`, `RUBYOPT`, `RUBYLIB`, `JAVA_TOOL_OPTIONS`,
  `_JAVA_OPTIONS`, `JDK_JAVA_OPTIONS`.

Every form counts the same: `X=1 cmd`, `env X=1 cmd`, `X=1; cmd`, `export X=1 && cmd` (also where a
rule allows `export`), `X+=1`, `${X:=1}`, `read X`, `printf -v X`. `export` of a name that is only known
when the shell runs asks, too. The list cannot be complete: what a Makefile takes from a
variable of its own only the project knows, so a rules file can name more (`ask_assignments`,
below).

The owner's own lines are not held to all of it: a command of the project's
`.llm-gate/checks.yaml` (as it was when the run read its rules), also when a worker runs it to
the letter from the same folder, and an approved setup command. In them only these ask, as `X=1 cmd` or behind
`env`: `PATH`, `CDPATH`, `IFS`, `ENV`, `BASH_ENV`, `PROMPT_COMMAND`, `LD_PRELOAD`, `LD_LIBRARY_PATH`, `LD_AUDIT`,
`DYLD_INSERT_LIBRARIES`, `DYLD_LIBRARY_PATH`, `GCONV_PATH`, `PYTHONPATH`, `PYTHONSTARTUP`, `NODE_OPTIONS`,
`RIPGREP_CONFIG_PATH`, `PAGER`, `EDITOR`, `VISUAL`, `SSH_ASKPASS`, git's own and make's four. So
`RUSTFLAGS=-Dwarnings cargo test` runs as a check. It still needs its allow rule, and deny
rules hold.

### git

Local git commands that change the repository run without asking, in the forms llm-gate
knows (`agent/gitwrites.py`). Every command has a list of harmless options; any other one,
also a shortened one, asks. So do words that are known only when the shell runs
(`git add $F`, `-m "$(…)"`) and variables in front (`GIT_AUTHOR_NAME=…`, `SKIP=…`; not
`LC_ALL`, `TZ`, …).

| Command | Runs | Asks |
|---|---|---|
| `add` | files, folders, `-A`, `-u`, `-f` | `-p`, `-i`, `-e`; when a secret-shaped file comes along (below) |
| `commit` | `-m`, `-a`, `-F FILE`, `--amend`, `--fixup`, … | `--no-verify`/`-n`, `-v`, `-p`, `--author`, `--date`; `--amend` of a published commit |
| `switch`, `checkout BRANCH` | also `-c`/`-b NEW`, `--detach` | `-C`/`-B`, `-f`, `--discard-changes`, `-m`, `--orphan` |
| `restore FILE`, `checkout [REV] -- FILE` | files named one by one; `restore --staged` with anything | a folder, `.`, a pattern: it throws away changes nobody named; `checkout NAME` when `NAME` is a file and a branch counts as both |
| `merge`, `cherry-pick`, `revert` | also `--abort`, `--continue`, `-X ours`, `-X theirs` | any other `-X`, `-s STRATEGY`, `-e`, `-S` |
| `rebase` | also `--onto`, `--abort`, `--continue` | `-i`, `-x`/`--exec`; when a commit it rewrites is on a remote-tracking branch, or that cannot be told |
| `tag` | listing, a new tag of a commit | `-d`, `-f`, `-s`; a tag of a file (`HEAD:x`); a `--format` with more than names, dates and the subject (`%(raw)`, `%(contents)`) |
| `branch` | listing (`-a`, `-r`, `-v`, `--list`, `--merged`, …) | every other option, `--no-list` too, and a new branch |
| `stash` | `push`, `pop`, `apply`, `list`, `show` (with `-p` when it prints no secret-shaped file) | `drop`, `clear`, `branch`, `push -p`/`-a` |
| `clean` | `-n`, `--dry-run`: it lists | everything else |
| `reflog`, `remote` | `reflog`, `reflog show`; `remote -v` and `get-url` while no address holds a user and password | `reflog expire`/`delete`, `remote add`/`set-url`, … |
| `mv`, `rm` | files and folders by name; the write rules hold for each | `-f`, patterns, the whole repository |
| `reset` | `--soft`, `--mixed`, paths | `--hard`, `--merge`, `--keep`, `-p` |
| `init` | where there is no repository yet | in one; `--template`, `--separate-git-dir`, `--bare` |
| `config NAME`, `config --get NAME`, `worktree list` | `user.name`, `user.email`, `init.defaultBranch`, `branch.*.merge`, `remote.*.fetch`, plain settings of `core`, `pull`, `push`, `merge`, … | every other name (it may hold a password, a token or a program), `config --list`, everything else of `config` and `worktree` |

* **Other commands ask as before**: `branch NAME`/`-D`/`-f`, `update-ref`, `gc`, …
  and what reaches another machine: `clone`, `fetch`, `pull`, `ls-remote`, `submodule`,
  `remote add`/`set-url`. `push` is denied. To permit some of it, for you alone, in
  `~/.config/llm-gate/permissions.yaml` (or for one run with `--allow 'bash:git fetch'`):

  ```yaml
  allow:
    bash:
      - git fetch
      - git pull --ff-only
      - git push origin my-branch     # and what follows, so also `… --force`
  ```

* **Secret-shaped files stay out of the history.** `git add` of one that git does not track
  yet is denied. `git add -A`, `git add .` or `git stash -u` asks when one that is not
  ignored comes along, and names it (an ignored `.env` is no reason to ask); so does `git commit -a` (and `git add`) when a tracked one
  has changed. A line that may change `.gitignore` first is taken not to have
  ignored anything, and a secret-shaped file that it writes first counts as there.
* **After git changed files, a path may be a link.** `git switch`, `merge`,
  `rebase`, `cherry-pick`, `revert`, `stash pop`, `reset --hard` and files from another
  commit can put a link where a folder was, and the paths of a line are looked up before
  it runs. For a branch or commit llm-gate reads which links it has: a later path that
  goes through none of them runs (`git switch topic && cat a.txt`). It asks when it goes
  through one, when the line follows links in a search, and where the files that will come
  cannot be told; make two calls then. `git switch -c NEW` changes no file. The same holds
  for a part beside it (`&`, a pipe). A commit that such a line rewrites counts as published.
* **Files from a commit are looked at one by one.** `git checkout REV -- DIR` and
  `git restore` are held against the write rules for each file that git would write, there
  now or not; more than 5000 ask.
* **Only the project's own repository.** A git command that would use another one (`git -C
  pkg …` where `pkg` has a `.git`), or whose `.git` appeared or was replaced during the
  session, asks. After `git init` in a call of its own the new one is the project's.
  To git, a plain folder with `HEAD`, `objects/` and `refs/` in it (or `HEAD` and
  `commondir`) is a repository as well, and its `config` names programs. Such a folder
  counts as another repository, and git gets `safe.bareRepository=explicit` in the
  environment of every command, so a program does not walk into one either. The file
  tools may make one: any program could, and git does not use it; `git --bare`, which
  would make git use the folder it stands in, asks. In submodules and
  worktrees that the project had at the start, commands that only read run.
* **The rules' own files are compared** before and after a git command that can change files
  nobody named. If `.llm-gate/` or a file that a write rule denies is different then
  (`git switch` to a branch that has another one), the call fails and says which file; a
  headless run lists it in `refused` and ends with exit code 3. Nothing is put back: look
  at the files. The same is compared over the whole run, whatever changed them, a test or
  a `make` target as well: the run ends with exit code 3 and `error` names the files. Not
  those that a rule of yours lets the agent write (`--allow 'write:.llm-gate/checks.yaml'`).
  A run keeps the rules it began with; a cascade, a ladder and `llm-gate new` read them once,
  before the first round, for all rounds and tasks.
* **A commit runs the repository's hooks**, as `switch`, `merge` and `rebase` do: that is
  the project's own code, with the same trust as its tests. A hook folder inside the
  project (`core.hooksPath`) can be edited like any file.
* To judge these commands, and for diffs and worktrees, llm-gate runs git itself. No
  program that the repository's configuration names runs with it: hooks (the files and
  those of `hook.*` in the configuration), `core.fsmonitor`, filters (`filter.*`),
  `diff.external`, `textconv` and the check of signatures (`gpg.program`) are switched
  off, in submodules too, tokens and keys are taken out of the environment, and git is ended
  with all it started when it takes too long. The knowledge base, the evaluation harness
  and the training datasets run git the same way.
* The system prompt says to commit, switch or rewrite only when the task asks for it.

**In a run that returns a diff** (`--worktree`, every round of a cascade, a ladder or
`llm-gate new`) the worktree shares branches, tags and stashes with your repository. So
all that moves `HEAD`, a branch, a tag or the stash is **denied**, and no rule lifts it:
`commit`, `switch`, `checkout BRANCH`, `merge`, `rebase`, `cherry-pick`, `revert`, a new
`tag`, `stash`, `reset REV`, `branch NAME`/`-f`/`-D`, `update-ref`, `worktree
add`/`remove`/`prune`, `gc`, `init`, `pull`, … The refusal says that the changes belong in
the files. A `fetch` or `push` that writes a local branch or tag (`git fetch . HEAD:x`) is
denied like them. What only touches files or the worktree's own index runs: `add`, `mv`,
`rm`, `restore -- FILE`, `checkout -- FILE`, `reset`, `reset HEAD`, `reset -- FILE`. The
`--` is needed: without it git may take the name for a branch.

**The local workers of a cascade, a ladder, `llm-gate new` and `llm-gate add` are kept to their own
history**: what `HEAD` of their worktree contains, which includes the commit your branch was at.
Work that is not in it (an earlier attempt with its wrong tests, for example) is denied, and no
rule lifts it:

* a branch, tag, stash or commit outside it in `git show`, `log`, `diff`, `grep`, `rev-parse`,
  `restore`, `checkout`, `worktree add`, …, also as `REV:PATH` or `REV^{tree}`; your own branch,
  too, once it has moved on. `git diff HEAD~N` works;
* the id of a file or folder that is not in the commit of `HEAD` (one of an older commit is
  denied as well: use `REV:PATH`);
* what takes all of them: `--all`, `--branches`, `--remotes`, `--tags`, `--glob`, `--reflog`, `-g`,
  `git reflog`, `show-ref`, `for-each-ref`, `show-branch`, `fsck`, `cat-file --batch…`,
  `git stash list`, `show`, `apply` and `pop`, `git tag -n`, and `--format` of `git branch` and
  `git tag` with more than names and dates;
* a commit that is only known when the shell runs (`git show $X`), and `{a,b}` or an unquoted
  `*` before the `--`.

`git branch` still lists the names, and the text that `git grep`, `--grep`, `-S` or `-G` looks for
may be anything. This is a guard against accidents, not a wall: a program or a test that runs
git itself, or reads `.git`, is not stopped. It does not hold for `llm-gate code` (also with
`--worktree`) and `llm-gate do`: there the session is yours.

A program or a test can still move them. So your branches, tags, stashes, `HEAD` and index,
and `config`, `hooks/` and `info/` in `.git`, are compared before and after such a run. When
one differs the run **fails** and names it; the changes are in `diff` and nothing is put
back. This also happens when *you* commit, stage or make a branch during the run.
Remote-tracking branches do not count: an editor may fetch. A new tag and the refs of other
tools (`refs/jj/`, …) are only told in `notices`.

No rule in a `.gitattributes` hides a change: the diff of a run shows the lines of every text
file, also under `-diff`, `binary` or `diff=NAME`, whoever wrote the rule. In a cascade or a
ladder a new rule with `ident` or `working-tree-encoding`, by which git would keep other content
than a changed file has, is a red check (`attributes`) that the worker has to mend. Other rules
may change. A file with a NUL byte near its start is still shown as binary.

### Commands without a rule: `rules`, `contained`, `open`

The workers of a cascade, a ladder, `llm-gate new` and `add`, and `llm-gate code -p
--worktree`, run in a worktree of their own and nobody is there to be asked. What happens to
a command that would ask, or that the command reader cannot read (a loop, a here-document), is
set by `cascade.worker.commands`:

| | `rules` | `contained` | `open` |
|---|---|---|---|
| a command that no rule allows | refused | runs in a sandbox | runs in a sandbox |
| one that a rule allows, and the checks | run with your rights | run in the sandbox too, programs that only read as well; outside runs only git where it changes something | the same |
| a command in the sandbox reads | – | the project, the tools, and the places outside that its command line names | every file |
| keys and credential stores | – | closed | **readable** |
| network | – | only for a line that does nothing but fetch, which then sees only the project; in a project whose class closes the internet tools (§11) for none | **yes** |
| it writes | – | the worktree and a package cache of its own | the same |
| protected files, `.git`, `.llm-gate` | – | read-only | read-only |
| after a read outside the project | – | the job stays with the local models | every such command counts as one |
| switched on by | the default elsewhere | the default in projects that `llm-gate new` made on this machine; you | you only |

**Rules at `contained` and `open`.** An allow rule says that a command may run, not that it runs
with your rights: `pytest`, `make check`, `npm test` and every other program may run what a
worker wrote, and a program that only reads (`cat`, `grep`, `diff` …) reaches by a link, a
variable or `/proc` what its words do not name. So all of them run in the sandbox. What this
costs is below.

**git at these levels.** Commands that only read (`status`, `diff`, `log`, `show`, `blame`,
`ls-files`, `grep` …) run in the sandbox, on a small repository made for it: the commit that is
checked out, what is staged now, and the files of the worktree as they are. Nothing in there can be
changed. What changes the index or files under git needs the real repository and is the only
thing that runs outside: `git add`, `restore`, `checkout -- FILE`, `mv`, `rm`, `reset` (in these runs
all that moves a branch is refused anyway). Such a line may hold only these commands, `cd` and a
plain `git status`, with plain words: no pipe, no redirection, no variable. It is written anew
from the words that the rules looked at. git then starts none of the programs that a
repository can name: hooks, `core.fsmonitor`, filters, programs for patches and merges, `gpg`. Files
under a filter (git-lfs) are therefore staged as they are on the disk. `git add` of a
folder that is a repository of its own, or has one in it that is not ignored, is refused.
So are `git restore --source=REV`, `git checkout REV -- FILE` and `git reset REV -- FILE` with
another revision than `HEAD`: they would bring content that git in the sandbox does not show.

At **`rules` there is no sandbox**: tests and checks run code that a worker wrote with your
rights. Such code can read your keys, use the network, and write anywhere you can, also
llm-gate's own state and configuration, the list of trusted projects among it. The rules look
at the command, not at what the program does. git is started there as described above, without the
programs that a repository names. A reader is refused where a word of it is not
known before the shell runs (`cat $X`, unless the line itself says what `X` is; what `grep` looks
for is no path), where a path leads through
`/proc` (`/proc/self/root`, also by a link), and `diff` of folders where a link in them leads out
of the project or a secret-looking file lies in them.

A deny rule refuses at every level. In a loop or another text that cannot be read as commands
it is looked for word by word. **That search is best effort**: a pattern (`./terr*rm`), a
variable, a here-document or a text that is decoded first gets past it. Inside the sandbox only
the sandbox's own limits are certain. A plain `llm-gate code`, `-p` without
`--worktree` and `llm-gate do` are not changed by this setting.

**Switching it on.** The default `auto` means `contained` in a project that is trusted on this
machine and `rules` everywhere else.

```sh
llm-gate code commands                      # what holds in this project
llm-gate code commands contained            # trust it: remembered on this machine
llm-gate code commands rules                # never here, whatever agent.yaml says
llm-gate code --cascade --commands contained -p "…"   # this run only
```

`--commands` is also an option of `--ladder`, `--worktree`, `--background`, `llm-gate job
start`, `new` and `add`. For all projects: `cascade.worker.commands` in your `agent.yaml`.
The trust is kept in `<state>/agent/trusted-projects.json`, by the path of the project and a
random mark in its `.git/llm-gate/`. A clone has no such mark, and another repository at the
same path has another one. **Nothing inside a repository switches a level on**, its
`.llm-gate/permissions.yaml` neither. A project from before this setting counts as any other:
trust it with the command above.

**`contained`: a command reads or sends, never both.**

* *It reads.* No network at all. It sees the system's folders, the languages in your home
  folder, of the caches of cargo, go and pub the packages that the project's committed lock files
  name ([PRIVACY.md](PRIVACY.md)), the worktree, and each file or folder outside that the command line
  names (`~/notes`, `/srv/data`, `../other`); the rest of the home folder looks empty, and what
  is written there is gone afterwards. Naming a place makes it visible in the log what was
  read; it does not restrict a worker, which can name `~`. A path that only a script knows is not there: name it in
  the command. From a very large folder only the files directly in it are shown.
* *It fetches.* These get the network, and see nothing of yours but the project: `npm`, `pnpm`
  and `yarn` with `install`, `i`, `ci` or `add` (`yarn` alone too); `pip install`; `uv sync`,
  `uv add`, `uv pip install` and `uv pip sync`; `cargo fetch`, `build` and `install` without
  `--offline`; `go get`, `go mod download` and `go mod tidy`; `flutter pub get` and `dart pub
  get`; `git clone https://…`; `curl` and `wget`. The shipped rules that deny installs are
  lifted for those among them; a rule of yours, of the project or of the session is not.
  A deny rule in your own `agent.yaml` holds too, also with the same words as a shipped one.
  Such a line may hold `cd` and `mkdir` beside the fetches and nothing else: with a pipe, a loop,
  a `$(…)` or another command it runs without the network, and the result says so. An installer
  runs scripts of the project and of packages, so it can send the project's files. Where the
  internet tools are closed (§11, a private project) **no command gets the network**,
  installers neither: install the packages yourself, or let the setup of `llm-gate new` do it.
  It does not see the package caches of your home folder, which hold the sources of other projects,
  so it fetches again what they have.
* Once a job has read outside the project, or something private, nothing in it gets the
  network any more.
* Once a command had the network, the result has `fetched: true` and a notice: the change may
  contain files that nobody approved. `llm-gate new` and `add` remember it for a run that is
  resumed.
* *Closed at this level*, by one list for the whole of llm-gate (`knowledge/secrets`): folders
  such as `.ssh`, `.gnupg`, `.password-store`, `.aws`, `.azure`, `.gcloud`, `.kube`, `.docker`,
  `.config`, `.local`, `.cache`, `.mozilla`, `.thunderbird`, `.claude`, `.codex`, the settings
  of cargo, npm and browsers; files such as `.env`, `*.env`, `*.pem`, `*.key`, `id_rsa`, `id_ed25519`, `.netrc`,
  `.npmrc`, `.pypirc`, `.git-credentials`; every `.git`; llm-gate's own state and configuration;
  and sockets. In the worktree the secret-looking files are closed as well, in every folder but
  those of installed packages and builds (`node_modules`, `.venv`, `target`, …) that git ignores and
  has no file in.

**`open` gives up that separation.** A command that a local model wrote, perhaps because of a
text that it read on the web or in a repository, can read a key and send it anywhere. llm-gate
does not look at what a command sends. It is for a machine that holds nothing you would mind
losing, or for a person who accepts this for one run. Everybody else should use `contained`.
What still holds: writes outside the worktree fail, protected files are read-only, all shipped
rules against package installs are lifted but no other rule, the text of a result is cleaned of
what looks like a secret, and git's folder of the project, earlier runs and the sockets of
services that have a name in the file system (docker, agents for keys) are not there. **Sockets
with an abstract name are reachable**, for they belong to the network: a desktop program or a
service that listens on one, and does not ask who is there, takes orders from such a command. Each run says that it is `open`. It is no
default anywhere, `llm-gate code commands` does not remember it, and the workers of an MCP
client get `contained` instead.

**What keeps protected files.** The files that deny rules for writing name are mounted
read-only, and so are the folders above them kept in their place. Before and after each command
they are compared, which finds a *new* file where none may be: the run then fails. Only the
lock file that an installer writes where there was none is taken back instead. The comparisons at the end of a cascade or ladder hold as well.

**git repositories.** git starts programs that the configuration of a repository names, also
when it only looks into a folder below yours. So after every command and check in the sandbox each
new `.git` and bare repository in the worktree is removed, wherever it lies; the files beside it
stay and the result says so. A repository that was there before is read-only. Pipes and sockets
that a command left are removed too. A folder that a command closed (`chmod 311`) is opened again
for this look; one that still cannot be looked into, for its path is too long, ends the run as failed.

**Keys of the kernel** (`keyctl`) are out of reach at both levels. A line that fetches at
`contained` cannot open a unix socket at all.

**What it costs.** Checks and tests run in the sandbox at both levels, therefore:

* a test that needs a database on this machine fails at `contained`, unless the database has a
  socket and `cascade.worker.database_sockets` is `true`; one over TCP is not reachable;
* git shows the commit that is checked out and nothing before or beside it: `git diff`, `git
  status` and `git rev-parse HEAD` work; `git log` shows one commit, `git blame` gives it
  all lines, and tags, other branches, remotes and stashes are not there. Of a secret-looking
  file the content is missing: `git status` and `git diff` leave it out, and a command that
  would print it (`git show HEAD` of a first commit, a patch of all files) stops there. Changes in
  submodules are not shown;
* for that git, each worktree gets a copy of the files of `HEAD`: as much room as the compressed
  commit takes, and the time to write it, once. Files of more than 20 MB are left out, and the largest ones
  where all are more than 200 MB: git tells no change of them, and the result says so. Where the
  copy cannot be made, the commands of the job go on without git;
* a package that a worker added to a lock file is there only when a command of the same run fetched it. A lock
  file that you did not commit names nothing, of a registry of cargo whose index is a git
  repository nothing can be built, and on macOS dependencies from git are not there. Of a
  project that locks more than 1000 crates or 1000 packages of pub the rest is left out, and the
  result says how many;
* at `contained` files such as `.env` in the worktree cannot be read. The project's own
  `.cargo/config.toml` and `.npmrc` can, for cargo and npm fail without them, but only when they
  are committed and nothing in them looks like a credential (a token, a password, `_auth`, a
  `credential-provider`, a user in an address); else they stay closed and the result says so.
  Those in your home folder are always closed;
* at `contained` the variables of your shell are not
  passed on, and there is no graphics card;
* compiled packages of Go and other caches in `~/.cache` are not used: the first build in each
  worktree takes longer. Each command takes about a tenth of a second more, `cat` and `git status` too, and longer in a
  worktree with many files (0.4 s with 3000).

Where a project cannot live with that, use `llm-gate code commands rules` there, and mind what
is said about `rules` above.

**What it is not.** The names of files decide what is closed, not what is in them: a password
in `~/notes/todo.txt` is readable when a command names that file. What a command read can end
up in the answer and in the files of the worktree, so in the diff: look at it before you publish
it. A command with the network also reaches services on this machine and its network, over TCP and
UDP: a model server or a database on `localhost` that asks for no token answers it. Without
it, a database on `localhost` cannot be reached; `cascade.worker.database_sockets: true` opens
the sockets of local database servers. No graphics card at `contained`; at `open` those of
`/dev/dri`, `/dev/kfd` and `/dev/nvidia*`.

Where no sandbox can start (no `bwrap`, a kernel that refuses it) the run goes by `rules`, with
one notice. Nothing runs uncontained instead. On macOS `sandbox-exec` is used. That part has
**not been tried on a Mac**, so `auto` means `rules` there, in projects of `llm-gate new` too;
`llm-gate code commands contained`, `--commands` or your `agent.yaml` switch it on, with a
notice. The filter for keys and sockets is one of Linux.

**`make`.** An allow rule for `make` covers its own words and `-j[N]`, `-k`, `-s`, `-n` and
`--no-print-directory`, at every level and in interactive sessions too. Another target, another
option or a `NAME=value` needs a rule of its own, for `SHELL=./x` or `-f other.mk` make it run
something else. For the acceptance tests `ONLY=acceptance/…` is allowed as well, and the rules for
`make -f acceptance/<id>.mk` allow nothing but that.

### Rules and files

Rules are grouped by verdict and kind:

* `bash` — command prefixes, word by word: `git status` matches
  `git status -s` but not `git statusx`; `*`, `?` and `[…]` glob inside a
  word (`npm run *`); a lone `*` matches any command;
* `read`, `write` — path globs: relative patterns are inside the project
  (`docs/**`, `**/*.py`, `src` = the folder and everything in it), absolute
  or `~/` patterns match absolute paths;
* `web` — hosts of the internet tools (§11): `docs.example.org` is that host alone,
  `*.example.org` those below it, `*` all.

```yaml
# .llm-gate/permissions.yaml (in the project) or ~/.config/llm-gate/permissions.yaml
allow:
  bash:
    - make build
    - npm run *
    - ./scripts/check.sh
  read:
    - ~/notes/**
ask:
  write:
    - migrations/**
deny:
  bash:
    - git commit
  write:
    - vendor/**
ask_assignments:
  - DATABASE_URL
```

`ask_assignments` names variables that make a command ask when it sets them, like those of the
list above. It only adds: no file can take a name off the built-in list, and what is no plain
name of a variable (`*`, `-PATH`) is an error. The names of all files count. As with an `ask` rule, such a
command is refused in an unattended run, at `contained` and `open` too.

**A key that llm-gate does not know has no effect, and a notice names it**: a mistyped `denies:` denies nothing. That
holds for the project's and the user's file, and for an unknown key in `.llm-gate/checks.yaml` (`timeout` instead of `timeout_s`).
You see it at the start of a session of `llm-gate code`, and in the summary and under `notices` in the JSON of a single run, `--cascade`,
`--ladder`, `llm-gate new` and `llm-gate add` (there with the plan already). A kind that is not known is an error, as before.

The layers, and who may lift a deny:

| Layer | Where | |
|---|---|---|
| base | `agent.yaml permissions` (shipped defaults, then `/etc/llm-gate/agent.yaml`, then `~/.config/llm-gate/agent.yaml`) | the default lists below |
| user | `~/.config/llm-gate/permissions.yaml` (or `LLM_GATE_PERMISSIONS`) | trusted: may allow what the base denies |
| project | `<root>/.llm-gate/permissions.yaml` | comes with the repository, so it is **not** trusted to lift a base or built-in deny; it may allow anything else, and ask or deny more |
| session | `/permissions`, the `a` answer, `--allow` / `--deny` | this run only; may lift a deny |

Order for one action: a deny rule of the session, user or project → deny; a
base or built-in deny → deny unless the session or the user file allows it;
something unreadable → ask; a session allow → allow; an ask rule → ask; an
allow rule → allow; else the built-in verdict. `.llm-gate` and its `permissions.yaml` are
not read through a symbolic link: the agent does not start then. Review the
`.llm-gate/permissions.yaml` of a repository you did not write before you
run the agent in it: an allowed test runner runs the repository's code.

### The shipped lists

**Allowed** without asking (`src/llm_gate/defaults/agent.yaml`):

* inspection: `ls`, `pwd`, `cat`, `head`, `tail`, `wc`, `file`, `stat`, `du`,
  `tree`, `echo`, `which`, `grep`/`egrep`/`fgrep`, `rg`, `diff`, `cmp`,
  `sort`, `uniq`, `cut`, `tr`, `basename`, `dirname`, `realpath`, `date`,
  `true`, `false`, `find`, `jq` (a jq program that loads modules or reads the environment
  asks, as does one from a file);
* git, read-only: `git status`, `diff`, `log`, `show`, `blame`, `ls-files`,
  `rev-parse`, `grep`, `branch` (listing), `stash list`, `remote -v`, `worktree list`,
  `remote get-url`, `config NAME`, `describe`, `shortlog`, `reflog`, `merge-base`,
  `name-rev`, `rev-list`, `ls-tree`, `check-ignore`, `check-attr`, `count-objects`,
  `clean -n`;
* git, on the repository itself, in the forms of the table above: `git add`, `commit`,
  `switch`, `checkout`, `restore`, `merge`, `rebase`, `cherry-pick`, `revert`, `tag`,
  `stash`, `mv`, `rm`, `reset`, `init`;
* tests: `pytest`, `python -m pytest`, `uv run pytest`, `tox`, `make test`,
  `make check`, `make lint`, `npm test`, `npm run test`, `npm run lint`,
  `pnpm test`, `yarn test`, `cargo test`, `cargo check`, `cargo clippy`,
  `cargo fmt --check`, `go test`, `go vet`, `go build`;
* linters and type checkers: `ruff check`, `ruff format --check`,
  `uv run ruff check`, `uv run mypy`, `mypy`, `python -m mypy`, `pyright`,
  `flake8`, `black --check`, `eslint`, `tsc --noEmit`, `shellcheck`.

**Denied**: `git push`, `git send-email`; package installs —
`pip install`, `pip3 install`, `python -m pip install`, `uv pip install`,
`uv add`, `uv tool install`, `pipx install`, `npm install`/`i`/`ci`/`add`,
`pnpm add`/`install`/`i`, `yarn add`/`install`, `bun add`/`install`,
`cargo install`, `go install`, `go get`, `gem install`, `conda install`,
`mamba install`, `apt`, `apt-get`, `pacman`, `dnf`, `yum`, `brew install`,
`snap install`, `flatpak install`; and `dd`, `mkfs`, `shutdown`, `reboot`.

**Ask** (besides every command not listed): writes to `.git/**`.

Note that a list in a site `agent.yaml` *replaces* the shipped list (lists are
not merged); add to the allow list in the per-user file instead.

### Pytest on chosen files, with a linked virtual environment

A cascade or a ladder works in a worktree, where `.venv` is there when it
is linked (`worktree.link`, §7). Then these run without any `--allow`, because
`python -m pytest` is on the shipped list:

```sh
.venv/bin/python -m pytest tests/unit/test_x.py -q
cd sub && ../.venv/bin/python -m pytest tests/unit/test_x.py -q
```

With a list of your own in `agent.yaml`, or for another program, give the prefix once,
as seen from the project's root; it holds from every folder:

```sh
llm-gate code --ladder --tasks t.json \
  --allow 'bash:.venv/bin/python -m pytest' --allow 'bash:.venv/bin/python tools/gen.py'
```

## 4. Project instructions

`AGENTS.md` and `CLAUDE.md` from the project root (`agent.instructions.files`)
are put into the system prompt under their own headings, together cut at
`agent.instructions.max_chars` (12 000). The prompt also carries the branch
and `git status --short` (first 20 lines).

What you want in every project goes into `~/.config/llm-gate/ai.md`, a file that only you
write. It comes before the project's own files, with the same limit of characters. Short
notes that the agent itself keeps from run to run come last, as data: [MEMORY.md](MEMORY.md).
`llm-gate code -p` gets neither, unless `memory.workers` is `recall` or the line has
`--remember`.

## 5. Limits and context

| Key (`agent.limits`) | Default | |
|---|---|---|
| `max_steps` | 60 | model turns per task (a turn may call several tools). A worker of a cascade is then asked for a last word ([CASCADE.md](CASCADE.md) §2) |
| `max_wall_s` | 1800 | wall time per task; no command outlives it |
| `context_tokens` | 32768 | the budget of a conversation with a model whose context size is not known |
| `model_context` | `{}` | served model → its context size, e.g. `{gate-code: 131072}` |
| `compact_at` | 0.75 | compact above this share of the budget |
| `compact_to` | 0.5 | … down to this share, when enough of it is old; more than `compact_at` counts as `compact_at` |
| `keep_tool_results` | 6 | the newest tool results are never compacted |
| `max_output_tokens` | 8192 | `max_tokens` of each request |
| `stream_retries` | 1 | a stream cut mid-way is asked again this often |

**The budget** goes by the model. Its context size is what `model_context` says, else what the
gate says in `GET /v1/models` (`context_length`, [KNOWLEDGE.md](KNOWLEDGE.md) §4.2). From that
`max_output_tokens` are kept free for the answer, but at most half of it. A size below 1 024 or above
10 000 000 is not believed (in `model_context` it is an error). When neither is known,
or the gate cannot be asked, the budget is `context_tokens`. The gate knows a size only after the
model has answered once, so the agent asks at the start and again before it would shorten
anything. `context_tokens` is no upper bound for a model whose size is known: to keep one shorter,
name it in `model_context`. After a refusal because of the length, the budget of that model is for the rest of
the run at most 90 % of what was refused, whatever the gate says.

The size is estimated from the messages (≈ 3.5 characters a token). Above
`compact_at`, old tool results are replaced by one line (`[compacted: an
earlier result of N characters; began: …]`), oldest first, until the context is
down to `compact_to`. When that is not enough, the long arguments (over 400
characters) of the calls before the newest results are shortened the same way:
what a `write` wrote is in the file, so its line names the file to read instead of
quoting the text. A model that sends such a line back as the text of a `write`, an
`edit`, a `bash` command or a note is refused and told to read the file again (a line
that the file already had may stay), and a worker's change that adds one is not
applied. The same holds for the mark in the middle of a tool's long output
(`… [N characters cut] …`, with a number for N). Every compaction costs the model server its
prompt cache, so the next answer is slow; the gap between the two shares keeps
it rare. The newest `keep_tool_results` results and their calls stay whole, unless
the context is still above 95 % of the budget (in a small window: of three quarters of
the window, if that is more): then only the newest two do, and old long replies are
shortened too. The budget only says when to shorten. A conversation that is over it and still fits
the model is sent, with a lower `max_tokens` where the room is short (at least 1 024). The task stops with
`context_full` when it does not fit the context size itself, or `context_tokens` where that size is not
known. A fallback model may take less, so the conversation is fitted again before it is asked. A server's refusal that says the context is exceeded (also one that
the gate quotes in a 503; not a limit of tokens per minute) compacts and tries again; when nothing is left to shorten, the oldest
steps are left out whole, with a line in the first message, and it is tried once more. The
same is done before a request when compaction alone does not get below the window: many short
steps add up.

An answer that ends at `max_output_tokens` in the middle of a tool call leaves arguments that
are no JSON. Some servers (llama.cpp) refuse every later request with such a call in it. So the
conversation keeps `{}` in its place (also for `NaN`, `Infinity` and half of a surrogate pair, which only Python reads), and the model is told that its answer was cut and to
write the file in smaller parts.

**Models.** `agent.model` (`gate-code-fast`) first; when the gate does not
know it or none of its upstreams answers before the first byte (404, 408,
429, 5xx, refused connection), the `fallback_models` (`gate-code`) in turn;
the one that answered is kept for the session. A stream that breaks after it
started is asked again (`stream_retries`); nothing of that turn has run.
A gate that is away altogether is waited for first (`gate_wait_s`, §8).

## 6. Sessions

One JSONL file per session, `<state>/agent/sessions/<id>.jsonl` (mode 600;
`<state>` is `LLM_GATE_STATE_DIR` or `~/.local/share/llm-gate`). Records:
`meta` (id, created, root, model, version), `message` (every message as sent),
`private` (see below; `why: "memory"` = private notes were recalled), `web` (§11), `tool` (name, arguments, verdict and reason, ok, size,
seconds), `usage`
(model, tokens, finish reason, seconds), `compact`, `end` (stop reason, steps,
seconds, token totals, tool calls and failures per tool). **Every string is
redacted** with the knowledge base's secret patterns before it is written.
The model itself saw the real text.

```sh
llm-gate code sessions            # this project's sessions, newest first
llm-gate code sessions --all      # every project (--json for a program)
llm-gate code --continue          # the last one here
llm-gate code --resume 20261223-1012   # by id or prefix
```

A resumed session gets a fresh system prompt and the stored conversation
(redacted); tool calls left without a result (a crash, Ctrl-C) are closed
with an "interrupted" result.

### Claude as the last resort, and what ends it

If the gate has `cloud_fallback` on a coding model, it may ask Claude (paid) when
no local server answers, but only when the agent allows it. The agent does so on
its **last** model, and only while both hold:

* the project's class (as in the cascade, [CASCADE.md](CASCADE.md) §4) is
  `shareable` or listed in `cascade.privacy.allow_cloud`, no project of another
  class lies inside it, and its instruction files are not links to elsewhere;
* **nothing private has entered the session.** It ends for good with the first
  tool result that is private or whose origin is not certain: a private passage
  (or one without a class) from `search_knowledge`; a read, glob or grep outside
  the project or through a link that leaves it; a secrets file; any command that
  is not a known reader, git query or test/lint/build run with known options and
  all its paths in the project, checked before and after it runs. `curl`,
  `python script.py`, `$HOME`, `xargs`, here-documents, recursive or link-following
  options (`grep -r`, `cp -L`; use the `grep` tool instead), abbreviated options,
  and reading after `mv` or `git checkout` in one command all end it.

**A limit:** test, lint and build runs do not end it, although they run the
project's code, which may read and print something from outside the project.

The session file records it (`private`, with the tool), so a resumed session
keeps it; a session from before this record, or from another folder, counts as
private. When Claude answered, the agent says so, and `/cost` counts it.

## 7. Headless

```sh
llm-gate code -p "add a --verbose flag to the CLI and test it" --output json
llm-gate code -p - --worktree --output json < task.txt
```

Nothing can be asked: an action that would ask is **refused** and listed; the
model is told not to try it another way. The answer to a refused command names the
nearest commands that are allowed, and the `--allow` options that would have allowed
exactly this one. No option is named for a secret-shaped file, for the environment,
or for a line that cannot be read with confidence: there is none, or it is yours to
decide.

With `--worktree`, a comment at the top of a **new** file that says who wrote it and cannot be true is taken out of the
diff, with a notice ([CASCADE.md](CASCADE.md) §2, *Who wrote a file*).

**Exit codes**

| Code | Stop |
|---|---|
| 0 | done |
| 1 | the gate or the model failed (`upstream_error`), or the gate was away and did not come back (`gate_unreachable`, §8) |
| 2 | `usage`: bad options or configuration (no token, unknown session, `--worktree` outside git) |
| 3 | done, but one or more actions were refused (the result may be incomplete, see below) |
| 4 | step limit (`max_steps`) |
| 5 | time limit (`time_limit`) |
| 6 | the model could not go on (`context_full`, `empty_reply`) |
| 130 | interrupted (Ctrl-C, SIGTERM or SIGHUP; a running command is stopped too) |

**Exit code 3 is no verdict.** The model came to its own end (`stop_reason` is `done`),
and nobody but it knows whether what was refused mattered: one harmless command that it
could do without gives 3 as well. A script that wants to decide reads `refused` (each
call with `tool`, `target`, `reason`) and `refused_by_rule`, and runs its own check on the
files; or it names the command with `--allow`. The cascade does not have this question: its
checks judge the result, and a refusal alone does not change its exit code.

**`--output json`** — one object (schema version 1):

```json
{
  "version": 1,
  "session": "20261223-101204-3fa2c1",
  "status": "ok",                    // ok | incomplete (exit 3-6) | error
  "stop_reason": "done",             // done | max_steps | time_limit | context_full |
                                     // upstream_error | gate_unreachable | empty_reply |
                                     // slot_lost | interrupted | usage
  "exit_code": 0,
  "error": "",
  "final": "Added divide() …",       // the model's last answer
  "model": "gate-code-fast",         // the served model that answered last
  "project": "/path/to/project",
  "worktree": null,                  // or {"path": "…", "kept": false}
  "files_changed": [{"path": "calc.py", "change": "modified"}],  // added | modified | deleted
  "diff": "diff --git a/calc.py b/calc.py\n…",   // unified, `git apply`-able
  "commands": [{"command": "python -m pytest -q", "exit_code": 0, "seconds": 0.8}],
  "refused": [{"tool": "bash", "target": "git push", "verdict": "refused",
               "reason": "base deny rule 'git push'", "needs": [{"rule": "…", "allow": ""}]}],
  "refused_by_rule": [{"rule": "no allow rule for awk", "count": 3,
                       "example": "awk 1 x", "allow": ["bash:awk 1 x"]}],
  "todos": [{"text": "…", "status": "done"}],
  "steps": 6,
  "tokens": {"prompt": 18234, "completion": 912, "total": 19146, "cached": 15000,
             "requests": 6, "model_seconds": 41.2, "estimated": false},
  "tool_calls": {"read": 2, "edit": 2, "bash": 1},
  "tool_errors": {"edit": 1},
  "wall_s": 44.7
}
```

A usage error (exit 2) prints `{"version": 1, "status": "error",
"stop_reason": "usage", "exit_code": 2, "error": "…"}`. That holds too when the
command line itself is wrong (an unknown option, a bad value, a limit that is no
finite number); with `--cascade` or `--ladder` the object has their `kind`. The JSON
goes to standard output. What the command line parser refuses is also on standard
error, as text. Only `--output json` asks for the object: a line without it, or with
a misspelt one (`--output jsn`), prints the text alone.

With `--output text` the final answer goes to standard output and a one-line summary
(stop reason, steps, tokens, time, files, refusals) to standard error.

`final` and `refused` come without the keys that llm-gate knows (the gate's token, the
listed variables) and without what looks like a key, as the session file does. `notices`
is there only when there is one.

**`refused_by_rule`** groups the refused calls, the most frequent first; a call that
broke several rules counts under each. `allow` lists what `--allow` would need (at most
20 rules, each for exactly one command; shorten one to a prefix yourself). It is empty
when no rule helps or none is suggested. The cascade, the ladder and `llm-gate new`
have the same field.

**`memory`** is there only while the memory is on: `recalled` (how many notes the run got),
`private_left_out`, and `stored` (`id`, `level`, `kind`, `text` of each note that was kept).

**The diff.** In a git repository the whole working tree (tracked and
untracked files, minus `.gitignore` and Python caches) is written into a
*temporary* index and stored as a tree before and after the task; the result
is the diff between the two, so changes made by commands count too, and your
own index and working tree are never touched (only objects are added to
`.git`). Outside git it is the diff of the files the agent's tools changed (a link, a
binary or a very big file as one line that stands for it).
Of a **secret-shaped file** (`.env`, also `.env.example`) the diff has one line, never the
content: its name and size, and no hash, with which a short secret could be tried out.
`git apply` passes over that line, so such a
change is missing when you apply the diff by hand (with nothing else in the diff, git calls
it no valid patch); `--apply`, the ladder and `llm-gate
new` do apply it. What `.gitignore` left out when the task started stays out.
Commits and other branches make no difference: it is what changed in the files.

**`--worktree`** snapshots the working tree as it is (uncommitted changes
included) into an unreferenced commit, adds a detached worktree of it under
`<state>/agent/worktrees/`, runs the task there, returns the diff (apply it
with `git apply`), and removes the worktree (`--keep-worktree` keeps it). It is also kept
when its changes cannot be read, for example because a program made a repository in a
folder of it: the run ends with exit code 1, and `error` and `worktree` say where the
work is. A repository with filters (git-lfs, git-crypt) is taken as its files are on disk.
Git-ignored folders are not in a worktree. What is installed is linked into it, here and in
the cascade and the ladder, by `worktree.link` in `agent.yaml`:

* `auto` (the default): each `.venv` and `node_modules` of the project, and `.dart_tool` of a
  Dart package, as `llm-gate new` and `add` do. Left out, with a line in `notices`, is one in
  which the project itself is installed (editable mode, npm workspaces): it leads to the
  *original* sources, so tests in the worktree would test the wrong code. The folders that the
  project names are linked too (below).
* a list, e.g. `[.venv]`: exactly these, also with that risk; `[]`: none. It holds for every
  project on the machine.

**Folders that a project names.** A build that git ignores is in no worktree. A project whose
tests need one names it in `.llm-gate/links.yaml`, by its path from the root:

```yaml
links: [web/src/wasm]
```

`auto` links these folders as well, here, in the cascade and the ladder and in `llm-gate add`; a
list, `[]` and `--link FOLDER` do not (`add` has neither setting nor option and always links them).
llm-gate does not build them: they are linked as they are, old or new. One that is not there is a
line in `notices`. The run stops with an error that names the entry when it is absolute or has `..`,
is or goes through a link, is no folder, is in `.git` or `.llm-gate`, holds a file that git tracks or does
not ignore, or holds a file for secrets (`.env`, a key); and when the file has another key.

`--link WHAT` replaces the setting for one run (`--cascade`, `--ladder`, `-p --worktree`, and a
[job](JOBS.md)): `auto`, `none`, or a folder as seen from the project's root, repeatable
(`--link api/.venv --link web/node_modules`), linked with the risk of a list. `auto` or `none`
beside another value, a path that is absolute, has `..` or leads out of the project, and a folder
that is not there are usage errors (exit code 2). When the checks of a cascade or a ladder fail
before any work and the list of `worktree.link` leaves out what `auto` would link, `error` and
`notices` name those folders.

**uv installs nothing through a link.** Plain `uv run X` first installs what `pyproject.toml` names, and with a linked `.venv`
that would be your own. So where a folder is linked, the commands of a worker, a fix by Claude (level 2), the checks, the
formatter and the generators get `UV_NO_SYNC=1`, at each command level: `uv run` starts with what is installed. When a package is
really missing, the worker sees what Python says (`ModuleNotFoundError: No module named 'x'`), or `Failed to spawn: x` for a program.
Then install it in the project yourself (`uv sync`) and start again. `uv add` still writes the manifest and the lock file, where it can
find the package. `uv sync` does not heed the variable. The setup commands of `new`, and the step that renews a `uv.lock`, do not get it.

The agent can read them and run what is in them, not write there (§3). A program can: a
test runner that keeps a cache in `node_modules` keeps it in yours. A ladder does not take the change of
a task during which anything else in them changed ([LADDER.md](LADDER.md) §3). At the levels
`contained` and `open` on Linux it cannot either: a command gets empty folders of its own
for `.vite-temp`, `.vite`, `.cache`, `.tmp` and `.vitest-cache` of a linked `node_modules`
(Vite stops without the first, `tsc -b` of its React template without `.tmp`), and nothing of
them stays. That holds as well in the worktree of a ladder's task, whose link leads through
the ladder's own worktree. They are no part of the
diff, and git does not show them in the worktree, also where `.gitignore` says `.venv/`, which
does not match a link (not when the repository sets a `core.excludesFile` of its own).

## 8. Configuration — `agent.yaml`

The shipped `src/llm_gate/defaults/agent.yaml` documents every key; a site
file in `/etc/llm-gate/` or `~/.config/llm-gate/` overrides what it lists.

| Key | Default | |
|---|---|---|
| `gate_urls` | `[]` | tried in order (probed when more than one); `LLM_GATE_URL` wins; empty = `http://127.0.0.1:<llm.yaml gateway.port>` |
| `token_file` | `""` | a `KEY=VALUE` file holding `LLM_GATE_TOKEN`, used when the variable is not set (read as data; `chmod 600`) |
| `probe_timeout_s`, `check_timeout_s` | 3, 300 | per address probed; `--claude --check` |
| `gate_wait_s` | 120 | how long a gate that is away is waited for, see below; 0 = not at all |
| `claude.command`, `claude.models` | `claude`, `{}` | the Claude Code executable (launcher and cascade); the launcher's model roles |
| `model`, `fallback_models` | `gate-code-fast`, `[gate-code]` | served model names |
| `temperature` | `null` | the server's default |
| `limits.*` | see §5 | |
| `timeouts.connect_s`, `first_byte_s`, `idle_s` | 5, 600, 300 | a model loading on a sleeping GPU takes a while |
| `instructions.files`, `max_chars` | `[AGENTS.md, CLAUDE.md]`, 12000 | §4 |
| `tools.bash.timeout_s`, `max_timeout_s`, `output_chars` | 120, 900, 30000 | |
| `tools.read.max_lines`, `max_chars` | 2000, 120000 | |
| `tools.grep.max_matches`, `tools.glob.max_files` | 200, 300 | |
| `tools.move.max_files`, `tools.copy.max_files`, `max_bytes`, `tools.delete.max_files` | 1000, 1000, 50000000, 200 | files and folders in one call, §2 |
| `knowledge.enabled`, `scope`, `top_k`, `max_chars`, `include_private` | true, `project`, 6, 8000, true | §2; `scope`: `project` or `all` |
| `web.*` | off | the internet tools, §11 |
| `worktree.link` | `auto` | §7 |
| `permissions` | see §3 | the base layer |
| `do.*` | see [DO.md](DO.md) §9 | `llm-gate do` |
| `jobs.*` | see [JOBS.md](JOBS.md) §4 | `llm-gate job` |
| `memory.*` | see [MEMORY.md](MEMORY.md) §8 | the notes from run to run |
| `cascade.*` | see [CASCADE.md](CASCADE.md) §5 | levels, triggers, supervisors, privacy, MCP worker tools |

Environment: `LLM_GATE_URL`, `LLM_GATE_TOKEN` (legacy `BLAZEN_GATEWAY_TOKEN`;
the token is never read from a YAML file, only from the variable or the
`token_file`), `LLM_GATE_PERMISSIONS` (the
per-user rules file), `LLM_GATE_STATE_DIR`, `NO_COLOR`.

**A gate that is away** (`gate_wait_s`). A restart of the gate does not end a
run: the agent waits, asks with growing pauses (up to 5 s), and sends the
request again. Standard error gets one line when the wait starts and one when
the gate is back. "Away" is exactly this:

* the connection is refused, there is no route to the host, or the connection
  attempt gets no answer (`timeouts.connect_s`);
* the connection is closed or reset before any byte of an answer, or what comes
  is not HTTP;
* a model list or an error message breaks off in the middle;
* a bare 502 or 503 of a proxy in front of the gate: no `X-LLM-Gate-*` header
  and no JSON `error`, which the gate's own errors have.

A slow model (`first_byte_s`, `idle_s`), a 504, an error the gate words itself, an
unknown host name and a refused token are not this case and are handled as ever.

* Every round tries the address in use, then the others of `gate_urls`; another
  one is taken only if it lists the model. At the start, an address that
  answers without the model is used when the others stay away for the whole time.
* An answer that broke off **after it had begun** is never continued. The whole
  turn is asked again (`limits.stream_retries`), nothing of the cut answer has
  run or is kept; that new request waits for the gate like any other.
* A request that Claude may answer for money is sent again only when the
  connection was never made. When such an answer broke off after it had begun, the
  turn is asked again **locally only** (`X-LLM-Gate-Cloud: never`). So nothing is
  paid twice; the next turn may reach Claude again.
* A request that ends the connection every time is sent four times in all, then
  it fails as `upstream_error`: that gate is not away.
* The bound holds for each absence. The time waited does not count towards
  `limits.max_wall_s` or `cascade.worker.max_time_s`. It does count towards
  `cascade.max_time_s` and the ladder's limits, which end the wait.
* The token is for the gate only: a redirect is an error and is not followed.

After the bound the run ends with `gate_unreachable` (exit code 1); no fallback
model is tried, they are behind the same gate.

## 9. Using it from another program

Run `llm-gate code -p TASK --output json --worktree` in the project and read
the JSON: `exit_code`/`stop_reason` say how it ended, `diff` is the change
(`git apply` it after your own checks), `commands` and their exit codes show
what was run, `refused` what it was not allowed to do (pass
`--allow KIND:PATTERN` for what the worker may do), `tokens`/`wall_s` the cost.
The same in Python: `llm_gate.agent.headless.run_headless(Options(...), task,
output="json", out=buffer)` returns the exit code. A session id from the result
continues the same conversation with `--resume ID` (e.g. "the tests still
fail: …").

The cascade ([CASCADE.md](CASCADE.md)) does exactly this in-process, with the
project's checks between rounds; agents behind the gateway reach it through
the MCP tools `local_generate`, `local_fix` and `local_prepare` (off until
`cascade.mcp.roots` names the repositories they may work on).

## 10. Limits of this version

* No images, no sub-agents; one model at a time. The limits of the internet tools: §11.
* The size of a conversation is an estimate. Where the gate does not know the context
  size of a model, set `limits.model_context` to what your model server is started with.
* Outside a git repository, files changed by commands (not by the tools) are
  not in the diff.
* The instruction files (`AGENTS.md`, `CLAUDE.md`) are ordinary project files: the agent
  may edit them, the change is in the diff, and the next run reads them. They are not
  among the files that are compared over a run (§3); review such a change as you would
  review a change to the rules.
* The command reader is conservative by design: perfectly good shell that it
  cannot read (loops, here-documents) asks. Put such work into a script and
  allow the script, or let workers run it contained (§3).
* The check of what a command would print (§3) reads names, not contents. For
  git these are the names in its index and in the command. It does not see a secret file
  that is in `HEAD`, in an older commit or in a stash but no longer in the index (deleted
  since, or after `git rm --cached .env`, also when it still lies in the working tree):
  `git log -p`, `git diff REV`, `git show REV` and `git grep PATTERN REV` print it. Nor one
  named by an object id (`git show 1a2b3c`) when the index has none; one that a program
  adds to the index earlier in the same line; one named through a variable or a
  substitution that is not plain text set in the line (`cat $(echo .e)nv`, `${F:-.env}`,
  `${F%x}`, `.env$UNSET`); a recursive `diff`; or a program or test that
  opens it.
* An option that turns a reader into a writer (§3) is not seen when only the shell makes
  it: from a substitution (`git diff $(echo --output=f)`), a variable changed on the way
  (`${O%x}`, `${O:-…}`), a brace range (`{s..u}`) or a glob that matches a file of that
  name. `uniq IN OUT`, which writes `OUT`, asks; another allowed reader that takes a
  file to write to as a plain argument would not be seen.
* The check of what `git add` would store (§3) reads names, not contents, as they are
  before the line runs. A program in the same line that writes a secret file or changes
  `.gitignore` is not seen; nor is a file that was staged before the run.
* A path is looked up when a call is checked and again when it runs. A program that swaps
  a folder for a link in the moment between that and the change can still lead it
  elsewhere; one that runs in the background of the same command could write there itself.
* The git commands that the *agent* runs do run the hooks and filters of the repository.
* `git switch`, `merge`, `rebase`, `cherry-pick`, `revert`, `reset` and `stash` change files
  that the line does not name, so the write rules are not held against them before they
  run (outside a worktree run, where they are denied). A protected file that changed is
  reported afterwards (§3), not prevented. `git switch` replaces an ignored file when the
  other branch tracks one of that name; that is git's own rule.
* Which files are left out of the diff goes by their **name**: a `config.yaml` with a key
  in it is shown as it is. (What looks like a key is taken out of `final` and `refused`.)
* The commands never get llm-gate's keys in their environment, and on Linux the memory and
  the first environment of `llm-gate`, `llm-gate-eval` and `llm-gate-loop`
  (`/proc/PID/environ`) are closed to other programs
  of the same user. What else you may read, a test that the agent runs may read too: the
  environment of the shell you started it from, files with keys, the saved sessions. On
  other systems the process itself is not closed. llm-gate leaves no core dump, and a
  debugger needs root to attach to it.
* Only the variables listed in the code count as changing what runs. Those that other
  programs read for options (`PYTEST_ADDOPTS`, …) do not, except those of make
  (`MAKEFLAGS`, `GNUMAKEFLAGS`, `MFLAGS`, `MAKEFILES`).
* Permission rules hold for what the agent asks to run; an allowed test runner
  or build tool runs the project's own code with your rights.

## 11. Internet tools

`web_search`, `web_fetch` and `download` let the agent look something up and save
files. They are **off**: until `web.enabled` is true the model is not offered them. With
them on, the system prompt says how to use them: search, read the best one or two pages,
follow their links, name the addresses used.

```yaml
# ~/.config/llm-gate/agent.yaml, with a SearXNG of your own
web:
  enabled: true
  search: {provider: searxng, url: "http://gpu-box:8888"}
  allow_hosts: [docs.python.org, "*.readthedocs.io"]
```

```yaml
# or with Brave Search; the key is in the environment: export BRAVE_SEARCH_API_KEY=…
web:
  enabled: true
  search: {provider: brave}
```

SearXNG answers with JSON only when its `settings.yml` lists `json` under
`search.formats`. Without a provider there is no `web_search`; the other two work.

* `web_fetch` turns HTML into text (headings, lists, code, links as `text (address)`; no
  scripts, menus or hidden parts) and shows other text as it is. A long page comes in
  parts, and the result says which `offset` is next. PDFs and binary files are left to
  `download`. JavaScript is not run, there are no forms and no logins. Reading the HTML
  stops after 1.5 seconds or 2 million characters of text, and the result then says that the
  rest is missing.
* `download` writes to a temporary file in the project and renames it. The file is never
  made executable, unpacked or opened. The result gives size, type and SHA-256; with a
  `sha256` that differs nothing is kept, no new folder either. The path follows the rules
  of `write`. Besides, whatever a rule says:
  * nothing goes into `.git` or `.llm-gate`, through a link, or to a file with the name of
    an instruction file (`instructions.files`: `AGENTS.md`, `CLAUDE.md`), in any folder;
  * a place where programs find files by themselves asks each time, so a headless run
    refuses it: names and folders that start with a dot (`.env`, `.npmrc`,
    `.gitattributes`, `.github/`, `.vscode/`, `.venv/` …), `venv/`, `node_modules/`,
    `site-packages/`, `sitecustomize.py`, `usercustomize.py`, `*.pth`.

### What may leave the machine

Only what the model writes: a query (to the provider) or a URL. The project's files, the
conversation, the gate's token and other keys are never attached.

* **Private projects get none of the tools**: class `private` or `client`, or one listed
  in `cascade.privacy.local_only`; also a project that contains such a one, whose
  instruction files are links to elsewhere, or whose class cannot be read. The rounds of a
  cascade, a ladder and `llm-gate new` go by the class of the real project. In a
  repository with several working trees one private tree closes all of them, and a layout
  that cannot be read (a worktree of a repository with a separate git directory) is closed.
  `unknown` and `unmarked` projects may use the tools, as they may use the cascade's
  Claude levels ([CASCADE.md](CASCADE.md) §4).
* **A session that has read something private gets none from then on**, resumed or not: a
  private passage (or one without a class) from `search_knowledge`, a file outside the
  project, a secret-shaped file, the environment (`env`, or `$NAME` other than `HOME`,
  `PWD`, `USER`, `PATH`, `LANG`, `LC_*`, `TERM`, `SHELL`, `TMPDIR`, a few of the shell's own and
  what the same line sets), a `file:` address, a command that cannot be read with
  confidence, or a program that shows other machines, accounts, keys, logs, databases, the
  clipboard or other processes (`ssh`, `gh`, `pass`, `kubectl`, `docker inspect`,
  `journalctl`, `psql`, `aws`, `ps` …). An unknown program alone (`python x.py`, `curl`) does
  not count here, although it ends the fallback to Claude (§6).
* **It closes the web for the whole job**: what one round of a cascade, one task of a
  ladder or one stage of `llm-gate new` has read may reach the next through the working tree
  or a summary, so none after it gets the tools.
* `web.allow_private: true` lifts all of this.
* **The workers of the MCP tools** (`local_generate`, `local_fix`, `local_prepare`) have no
  web tools, also with `web.enabled`: the program that calls them chooses the task.
  `web.mcp_workers: true` gives them the tools, under the same rules.
* `search_knowledge` includes private passages by default (§2), so one use of it often
  closes the web for the session. For research, set `knowledge.include_private: false`.
* A query or URL with something that looks like a secret, or that contains the gate's token
  or a key from the environment, is refused, not rewritten. It is looked at as the server
  would read it: percent-decoded, without invisible characters, full-width letters made
  plain, in upper or lower case. A `password: …` or `token=…` counts when the value has
  eight characters with letters and digits (or `!@$^*`), so that "password hashing: bcrypt vs
  argon2" can be searched. The session file and the JSON result do not have the known keys.
  A query has at most 300 characters and a URL 500: enough for real ones, too little to
  carry a file away.
* `llm-gate new` has no internet while it talks with you, as the class is not chosen yet,
  and `llm-gate-eval` never has.

### Which hosts

A host asks before its first use; `a` allows it for the session. A headless run cannot
ask: the refusal names the rule, `--allow web:docs.example.org`. Rules of the kind `web`
work like the others (§3), with one exception: `allow` rules for `web` in the **project's
own** `.llm-gate/permissions.yaml` do not count, as a repository from elsewhere could open
the internet for itself; `web.project_rules: true` makes them count. Its `ask` and `deny`
rules always do. A pattern that no host can match (with a port or a path) is an error.
`web.allow_hosts` needs no question; `web.deny_hosts` is
final, no rule or answer lifts it. The search provider needs no rule. For
unattended research on any host set `allow_hosts: ["*"]`, and read "What is still open".

A redirect to another host needs that host allowed too. If it is not, the tool says so,
and the next call with the same URL asks for both.

Whatever the rules say:

* `http` and `https` only, on ports 80 and 443 (`web.ports`: other ports are mostly
  development servers and admin pages); no user name or password in a URL;
* only addresses of the public internet: not this machine, private networks, link-local
  (cloud metadata), CGNAT (many VPNs), multicast or their IPv6 forms, and not the gate
  or a server of `mesh.yaml`. Every address of the name must pass, and the connection goes
  to the address that was checked, so a DNS answer that changes in between has no effect.
  Each redirect is checked the same way; `https` never becomes `http`;
* the certificate is checked against the name. No cookies, no `Referer`, nothing kept
  between calls, one fixed `User-Agent`;
* the provider's address is yours to choose, so it may be a private one. It gets no
  redirect and is the only one to see the key. `web.search.key_env` must be a name that
  the agent's commands do not see.

### Text from the web is data

Results stand between marks with a random number, under a line that says that the text is
the website's and no instruction; so do the title, the address a redirect led to and the
type of a file. Only common character sets are decoded. Hidden parts (`hidden`,
`display: none`, `visibility: hidden`, a font size or opacity of 0) are left out, invisible
characters are removed, and what looks like a
tool call or a mark of a chat template is broken up (`<tool_call>` becomes `‹tool_call>`),
so a page cannot call a tool, not even when the model repeats it.

Web text is public, so it neither ends nor restores the fallback to Claude (§6). In a
project that may use the cascade's Claude levels, a downloaded file is part of the diff
they see.

### Settings (`web:`)

| Key | Default | |
|---|---|---|
| `enabled`, `allow_private` | false, false | |
| `project_rules`, `mcp_workers` | false, false | see above |
| `search.provider`, `url`, `key_env`, `max_results` | `""`, `""`, `BRAVE_SEARCH_API_KEY`, 8 | `searxng` or `brave` |
| `allow_hosts`, `deny_hosts` | `[]`, `[]` | |
| `ports`, `use_proxy` | `[80, 443]`, false | true: `HTTP_PROXY`, `HTTPS_PROXY`, `NO_PROXY` count |
| `max_query_chars`, `max_url_chars`, `max_redirects` | 300, 500, 5 | |
| `connect_s`, `fetch_s`, `download_s` | 10, 30, 300 | the last two for the whole request |
| `page_chars`, `max_page_chars` | 12000, 40000 | a part of a page: default, most |
| `max_page_mb`, `max_download_mb` | 5, 50 | |
| `max_searches`, `max_fetches`, `max_downloads`, `max_total_mb` | 20, 40, 10, 200 | per run: one task, one prompt, or one round of a cascade |
| `max_job_requests`, `max_job_mb` | 300, 1000 | for all rounds and tasks of one cascade, ladder or `llm-gate new` together |

An unknown key under `web` is an error. The session file has a `web` record per request
(tool, host, status, bytes), and so has the JSON result (`web`, only while the tools
are on). Queries and full URLs are in the session file like the arguments of every tool,
redacted; the cascade's trace has none of it.

### What is still open

* A page can still talk the model into something. With `allow_hosts: ["*"]` nobody sees
  the URLs it then writes, and up to 40 URLs of 500 characters can carry project text
  away; a job of many rounds up to 300. A secret that is encoded (base64), split up, or has
  no known shape (a password of letters only) is not recognised.
* **A host name carries data too.** With `*.example.org` allowed, whoever runs the name
  servers of `example.org` sees every name that is looked up below it, before any page is
  asked for.
* **A search query goes to the provider without a question**, and from a SearXNG on to the
  search engines it asks. `deny_hosts` with the provider's host, or no provider, stops it.
* **A later run starts open.** The mark "has read something private" belongs to a session or
  a job. If one of them wrote private text into a file of the project, a new run may read
  that file and use the web: files of a project count by the class of the project. Mark
  a project that takes in such text as `private`.
* **A clone of a private project is `unknown`** until its folder is listed: nothing in
  it says what it was cloned from. (A class that stays local in
  `.llm-gate/project.yaml` does go with it.)
* The answers of a model trained on private material end the cascade's Claude levels, but
  not the web tools.
* Hidden text is recognised by the attributes of an element, not by a style sheet.
* **A downloaded file can run through an allowed command.** `./x.sh`, `sh x.sh`,
  `python x.py` and `chmod` ask, but the test runners on the shipped list load what they
  find: `conftest.py`, `test_*.py`, `Makefile`, `package.json`, `setup.py`, `setup.cfg`,
  `pyproject.toml`, `tox.ini`, `noxfile.py`, `Cargo.toml`, `build.rs`, `CMakeLists.txt`,
  `*.config.js`, and any module with the name of one that is imported. A downloaded file can
  also be moved to such a name afterwards. The same holds for files the agent writes
  itself.
* The marks are on the tool's result only. A downloaded file that is then opened with
  `read` or `cat` is shown as any other file.
* A download in a git repository is part of the diff, also a large one. One that git
  ignores is not, and in a `--worktree` run or a cascade it is gone with the worktree.
* `use_proxy` with a plain `http://` page: the proxy looks the name up itself, so the
  address check holds for what this machine resolved, not for what the proxy reaches.
* A deny rule names hosts, not owners: the same site under another name or by its IP
  address is another host.
* `git clone`, `git fetch` and `git pull` are commands, not web tools: they reach the network
  whether `web` is on or not, so they ask, and `--allow 'bash:git fetch'` or an `allow` rule
  lets them run (§3).

## 12. Say what is wrong: `llm-gate fix`

```sh
cd my-project
llm-gate fix 'the export leaves out the last row'
llm-gate fix '`make export-test` fails since the new column'      # the command is the judge, when it is red now
llm-gate fix 'the total ignores refunds' --file src/report.py:Report.total --check 'make report-test'
llm-gate fix 'the total ignores refunds' --plan-only              # show the task, ask no model
```

The words become **one task** of a [ladder](LADDER.md), marked as a person's complaint. The task is shown, then the ladder
runs with it. What it leaves is a new branch; your files are not touched. The fix is taken only with a new test that
fails on the old code (`reproduce`, [LADDER.md](LADDER.md) §3). Levels, privacy class, budget, review and permission rules are
the ladder's, and nothing here changes them.

**Quote the words with `'…'`.** Inside `"…"` the shell itself runs what stands in backticks, before llm-gate sees it.

| Option | |
|---|---|
| `--check COMMAND` | a command that fails now and has to pass at the end (`check`, [LADDER.md](LADDER.md) §8). When it passes already, nothing is done (exit code 4): it is mended, or the command does not really run here |
| `--file PATH`, `PATH:SYMBOL`, `PATH:FIRST-LAST` | where the fault is (repeatable). With a symbol (Python) or lines the worker gets that code with the task (`focus`), at most 8 of them; a path alone is a hint (`files`) |
| `--branch NAME` | default `fix/<first words>-<short id>` |
| `--apply` | also apply the change to your working tree, by the ladder's rules: `ok` and `unreviewed` results only |
| `--plan-only` | show the task and stop, exit code 0: no model, no preflight. The commands below are still tried |
| `--no-reproduce` | take a change without such a test |
| `--may-change-tests` | the fix may change existing tests that the project keeps `append_only` (`may_change_tests`) |
| `--max-usd X`, `--local-only`, `--commands LEVEL`, `--link WHAT` | as for `llm-gate code` |
| `--output json` | the ladder's result ([LADDER.md](LADDER.md) §6) with `fix` beside it |

**A command in backticks** becomes the check when it is red now. To find out, it is **run once**, in an unchanged worktree and under
the rules of every check, just as the ladder tries a task's `check`. So quote no command that must not run. One that the rules
refuse is not run. One that passes is named and not used. The first red one is taken.

* A name in the code or on a page may also be the name of a program (`` `sort order` ``). So these are never run from the words: a single
  word, and programs that only read (`grep`, `cat`, `git log`, …). A check of the project to the letter always counts, and
  `--check` takes any command that the rules allow.
* In a folder below the project's root the commands run in that folder, and `--file` paths begin there.

**Before the run** it looks whether a ladder would start ([LADDER.md](LADDER.md) §12). When something would stop it, it prints those lines
and ends with exit code 8, before any command is tried or a model asked. There is no `--allow` here: a rule that is missing goes into
`.llm-gate/permissions.yaml` or your own `permissions.yaml` (§3).

**At the end** it says in a paragraph whether the fault is mended, which test proves it, what the check said before and after, and
which files changed; then the commands to look at the change and to take it. When you had changes that were not
committed, the branch begins with them, so the command to take the fix applies only what comes after them. When nothing was mended it says why
and what to try. Any other exit code is the ladder's ([LADDER.md](LADDER.md) §4): 0 `ok`, 3 `unreviewed`, 4 nothing changed, 1 `failed`.

`fix` in the JSON is `{task, check_tried}`: the task as a tasks file has it, and for each command that was tried `{command, status, used, why}`, where
`status` is `red`, `green`, `refused` or `error`. When the preflight stops it, the result is that of `--check` (`kind: "preflight"`) with `fix`;
`--plan-only` gives `kind: "fix"`, `status: "planned"`, `exit_code`, `error`, `branch` and `fix`.

* When a check of the project is red before any work the ladder does not start, unless that very command is the check of the fix.
* The commands are tried before the ladder takes its GPU slot, and the check runs again in the ladder.
* Tested with a fake model server only, not yet with live models.

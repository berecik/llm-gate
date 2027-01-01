<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# A new project: `llm-gate new`

A conversation with a local model ends in a specification that you confirm.
Then agents build the project from it. There are no templates and no fixed
questions: each stack's own project generator creates the services, and
agents write the rest. What judges the work is written first, and the agents
that build the features cannot change it.

```sh
llm-gate new shop                                # talk, confirm, build
llm-gate new shop -p "…"                         # no conversation: the model decides
llm-gate new shop -p "…" --spec-only > shop.yaml # only the specification
llm-gate new shop --spec shop.yaml --allow-setup # build from a file, unattended
llm-gate new shop --resume                       # go on after the last finished stage
```

To add a part to a project that exists, use `llm-gate add` (§9).

| Option | |
|---|---|
| `DIR` | the project's folder; it must not exist yet, or be empty |
| `-p TEXT` | what to build, without a conversation (`-` = standard input) |
| `--spec FILE` | build from this specification (§3) |
| `--spec-only` | print the specification and create nothing |
| `--allow-setup` | approve all setup commands, each in its folder; needed when nobody can be asked. With `--resume` it approves nothing new: a command that you did not approve in this folder is asked about, or, with nobody to ask, stops the run, which shows the old and the new commands |
| `--privacy CLASS` | `private` (default), `client` or `shareable` (§5) |
| `--interview MODE` | `adaptive`, `thorough` or `brief` (§1); default `new.interview` |
| `--resume` | go on after the last finished stage |
| `--local-only` | never ask Claude in this run |
| `--repair-tests MODE` | who may correct a wrong acceptance test: `off`, `local` or `supervised` (§4); default `new.repair_tests` |
| `-m NAME`, `--deep-model NAME` | the local models, as for `--cascade` |
| `--output json` | the result as JSON (§6) |

It needs `git` and `make`, a sandbox for the setup commands (bubblewrap; on
macOS the system's `sandbox-exec`, §4), and a gate that serves a local coding
model.

## 1. The conversation

The deep local model (`cascade.models.deep`) asks; when the gate does not
serve it, the fast one does, and says so. Claude is never asked here. The
model can write no file and run no command.

Each turn it says what it now knows and what is still open. Code checks the
parts and tells the model what is missing. The conversation ends when nothing
is missing and nothing is open, when you answer `/done`, or after
`new.max_turns`. Then the model decides the rest; every question you did not
answer is listed under `assumptions` (*Not answered, …*). `/quit` leaves; nothing is created.

**What goes back to the model.** When the specification is complete, code looks at it once more. A setup
command that would be refused (§4) or whose program is not there, and a feature that no test of a feature
can show (§3), go back to the model with the reason, two rounds at most. What is left of the
setup's problems is shown at the approval; with `--spec-only` it is a warning on standard error, and
in the JSON it is under `warnings`. `--spec` takes such a file as it is and does not read `warnings`.

**How far it goes** is `new.interview`, or `--interview`:

* `adaptive` (default): first what shapes the build, such as features, stack, data and login.
  Then you see a list of what you did not mention (deployment, logs, offline use, …) and
  answer `yes`, `no`, `pick` or the numbers.
* `thorough`: goes through that list without asking first.
* `brief`: asks only for what the specification needs.

Code keeps the list of topics for each kind of part. A topic counts as settled when you
were asked about it, or when the model quotes words that you really said. When you answer `no`, the model decides
the other topics and writes each decision as a sentence under `assumptions`. Each topic that you did not talk about is also listed
there as *Not discussed: …*. That line, like *Not answered, …*, is for you alone: it claims no decision, and llm-gate gives it to no builder and reads
no fact from it. Questions come with options and a recommendation; an empty
answer means that the model decides. The model may suggest up to three features a round
that you did not name, marked as optional. It gets the recipes that fit the stack
([RECIPES.md](RECIPES.md)), and tells you at once when a program the stack needs is not
installed.

**With nobody to ask** (`-p`) the model is told to ask and suggest nothing, and to write only what your text asks for
as a feature; it decides the open topics in one more answer (not with `brief`).

Then the knowledge base is searched for how you usually build this kind of
service. What the model finds goes into `conventions` as one sentence with its
source (project and path, no code). A source that was not among the passages is
dropped. Only shareable passages are searched, because you choose the privacy
class later, and it may be one that reaches Claude.

**A second look at the draft.** At the end a fresh local model gets what you said and the draft, nothing else. For each
feature it copies your sentence that asks for it, and it names sentences that cannot be true together. Code looks
the copies up; one that is not in the text counts as none.

* A feature without a sentence is left out with `-p`. In a conversation you are asked: `yes`, `no`, or the numbers of those to keep.
  One that another feature needs stays, and so does one that the look does not mention.
* Contradictions go back to the first model once. It may change the features, constraints, assumptions and the summary, and may
  neither add nor lose a feature; otherwise the draft stays. Nobody looks a third time.

It is one answer of at most 300 seconds. When it fails, takes longer or finds a sentence for no feature at all, the draft stays as it was. Each of these
is a notice, also in the result of the build. A specification from `--spec` is not looked at, since there is no request to hold it
against. It can miss things and be wrong: read the specification.

## 2. Your word

You see the whole specification, the folder, the privacy class and what it
costs. Answer `yes`, `edit` (in `$EDITOR`), `privacy CLASS`, `talk` (go on with
the conversation) or `quit`. Nothing exists on disk before `yes`.

Then you see every setup command in full and approve all of them, go through
them one by one, or edit them. A specification cannot approve its own commands.

## 3. The specification — `.llm-gate/project.yaml`

```yaml
version: 1
name: todo
summary: A to-do list with an API and a web page.
privacy: private
services:
- {id: api, path: api, stack: "Python, FastAPI, pytest", role: the API, depends_on: []}
- {id: web, path: web, stack: "TypeScript, React, vitest", role: the page, depends_on: [api]}
contracts:
- {path: contracts/api.yaml, provider: api, consumers: [web]}
features:
- id: f1
  text: Add a to-do.
  acceptance: ['POST /todos with {"title": "milk"} answers 201 with an id']
constraints: []
conventions: []
assumptions: []
setup:
- {command: uv init --bare --name todo-api, cwd: api, why: the project file}
```

Needed are `summary`, at least one service with `stack` and `role`, at least
one feature with `acceptance`, and a contract when one service uses another.
Paths stay inside the project.

A feature that reads or counts what another one creates (an average of ratings: the ratings)
names it: `needs: [f1]`. An unknown id, or a circle, is refused. The build ladder then does the task
for `f1` first, also when its planner had them in another order ([LADDER.md](LADDER.md) §2).

With several services a feature can name the one whose tests show it: `service: web`. It must be one of `services`.
Without it llm-gate chooses, and a notice says what it chose (§4, *Which service shows a feature*).

**What is no feature.** Each feature gets a test in one service. What concerns the project as a whole goes under `constraints`:

| Written as a constraint | Who sees to it |
|---|---|
| `` `make run` installs what is missing and starts everything `` | the target in `project.mk` (§4) |
| the README lists the programs needed | the `docs` stage, which reads the constraints |
| api serves the built page too: one port for both | the test that page and service fit together (§4) |
| no horizontal scrolling at 360 px | **nobody**: the tests render a page in jsdom, which has no layout. The builders read it; look at it in a browser |

When such a line is among the `acceptance` of a feature, also in a file for `--spec`, llm-gate moves it to `constraints`, and a notice
names it. A feature with other lines keeps those; one without goes. It goes by words, so a line with a
request of its own (``After `make run`, GET /todos answers 200``) stays. If no feature were left, nothing is moved.
Whoever writes the test of a feature does not see these constraints.

## 4. The stages

Each finished stage is one commit in the *new* repository. Nothing is pushed
and no remote is set. `--resume` goes on after the last commit; within the
setup it goes on with the command that failed.

| Stage | What | Goes on when |
|---|---|---|
| `init` | repository, `.gitignore`, the specification, the privacy class | |
| `setup` | your approved commands | every command succeeded |
| `judge` | llm-gate writes the makefiles and the smoke tests; small tasks write the contracts and one acceptance test file for each feature (below) | the gate below |
| `build` | ladders ([LADDER.md](LADDER.md)) build the features one by one, each with a commit of its own (below) | the checks and the feature's own test pass |
| `accept` | the acceptance tests become checks; red ones get `new.accept_repairs` more ladders, and with `new.repair_tests` one look at the tests themselves | all are green, the lock files fit |
| `docs` | a cascade writes `README.md` and `AGENTS.md`; what is wrong goes back once | the make targets they name exist ("there is no `make test`" names none), all checks pass (see also "What a document names" below) |

**The gate for the judge.** Tests that pass without testing anything are worse
than none. So the judge counts only when `make check` is green, `make smoke` is
green and ran at least one test per service, `make acceptance` is *red* and at
least one test per feature ran and failed, an acceptance test names every
feature's id, the contracts exist and can be read, and the lock files fit (below). A run that is red because a test
file or the test runner is not there (`vitest: not found`, `No test files found`, …) does not count as red. The acceptance
tests of every service are in `acceptance/` at the root, the folder build agents may not
change; the gate says so when it finds them in a service's folder instead, and for a feature without a test it names
the test files elsewhere in the project that have its id.
The numbers come from
the test runner's own summary (pytest, unittest, vitest, jest, cargo, `go test
-v`, `node --test` with its `spec` or `tap` reporter); a runner that is not known counts as zero tests. The
reasons go back to the model up to `new.judge_rounds` times in all. When it
still fails, its files stay there uncommitted: mend them and use `--resume`.

**What llm-gate writes itself.** For each service it looks for a template that fits what the setup
installed there: the same ones as for a module (§9, *The judge of a module*, has the table and the rules of a test file), so no
model writes a makefile. Then these files are there, and no agent can change them:

* `acceptance/<service>.mk` and `acceptance/<service>/`: the makefile of the service with `check`, `smoke`, `unit`, `acceptance` and
  perhaps `format`, the settings of its test runner, a smoke test, and later its acceptance tests;
* the root `Makefile`, whose targets run those of all services. One that fails does not stop the others.
  `make acceptance ONLY=acceptance/api/test_f2.py` runs one file; a name that is not there is an error. A service without
  acceptance tests is left out of `make acceptance`.

Which makefiles are its own is kept in the state of the run (`.git/llm-gate/new.json`), not read from their first line, which can
be copied. **A root `Makefile` that a command of the setup leaves** is not llm-gate's: then a model writes the whole judge (below), and a
notice says so. If you want the templates, stop the run before the judge is done, delete that file and use `--resume`.

Every other target (`make run`, `make stop`) is the builders' work: they write `project.mk`, and the root `Makefile` hands on to it
every target that it does not have. It is started as a `make` of its own, so nothing in it can change what `check` means. For
each target that the specification names llm-gate looks for a line in `project.mk` that begins with its name
(`run:`), in the build and in `accept`. For that it reads the file and runs nothing: `make -n` would run some of it. A target in an included
file is not seen. A name counts in code marks (`` `make run` ``) and in quotes; without marks only the usual ones do (run, test, stop, build,
dev, start, install, lint, format, clean, check). Best use code marks.

**The start is tried once.** When the specification names `make run`, `start`, `serve` or `dev`, the task that writes `project.mk` has
one more check, `python3 acceptance/_start.py run`. llm-gate writes that script with the judge, and no agent can change it. It runs the target from
the root, with `PORT` set to a free port and without input, for five seconds, and then stops it with all it started. The check is red when the target ends with an error (a path that
is wrong after a `cd`), and when it ends well and leaves nothing running. In a project without a service over HTTP or a page
the target may end well. When the output says that a port is in use, other than the one it was given, the check passes with a notice in
its output: another program on the machine has it. `--resume` tries the start again. The check shows that the start does not fail at once, in a copy where the packages are
installed already. It does not show that the project answers, nor that each of several programs behind one target runs, and
`accept` does not repeat it. That the other targets *work* nobody has tried.

**One task for each feature**, as in §9: the same limits, the same proof that the test fails as it should, the same second
look, and `--resume` keeps the files that are good. How a test reaches the service depends on what it is:

* *A service over HTTP* (by its `stack`: FastAPI, Express, …) in Python or Node.js: a helper that llm-gate wrote starts the real program
  inside the test, on a free port with an empty store, and stops it. When the service ends before it answers, or within 0.3 s
  of the first connection (another program had taken the port), it is started again on a new port, three times at most. It gets `HOST`, `PORT`, `DATA_DIR` and the settings
  that the specification names by an ending that says what they hold (`…_PORT`, `…_HOST`, `…_DIR`, `…_DB`, `…_FILE`, `…_PATH`). The
  builders are told the same names, and the command: `python -m <package>`, or `npm start`.
* *A page* with vitest, React, Testing Library and jsdom (or happy-dom): it is rendered in the test, and `fetch` is replaced by one that
  answers what the contract says, by method and path, and 404 for the rest. One that gives every address the same data goes back to its
  writer (§9): the features that come later ask for other things in the same page. This is read from the text; a form that is not known is let through.
* *Anything else*: as a module of that kind.

**Which service shows a feature.** The one in its `service`. Without that, the one that most of its acceptance lines talk about: requests and
statuses point to a service over HTTP, what is seen, clicked and typed to a page, output and exit codes to a command-line tool. When that is even,
it is the one a person sees, a page before all others. A feature that spans two services is therefore tested on the page, with the
service behind it replaced as the contract describes it; its builder is told to look at the other side too, but **no test shows that this
feature works on both**. Split such a feature in two when that matters. There is no live test of a feature in `new`: whether a service can be
started is read from its code (§9), and there is none yet.

**Tests that llm-gate writes.** Two acceptance tests belong to no feature and are the same for every project; no model writes or
corrects them. Each is a task of its own behind the features. What they ask is in a JSON file beside them.

*Requests* (`_kit_requests`), for each service over HTTP in Python or Node.js. The requests are read from the service's contract, or from
the acceptance lines (`POST /todos with {"title": "milk"} …`) where it has none:

| Sent | Wanted |
|---|---|
| each `GET` and each `POST` without an id in its path, 40 requests or more, 8 at a time | no 5xx |
| a body that is cut off, where JSON is asked for | 4xx |
| `null` in a required field that the contract gives another type | 4xx |
| an id that is not there, in the path | 4xx where the contract names 404, else no 5xx |
| … or in a field `…_id`, `…Id` | 4xx where a path has that name (`list_id`, `/lists`) and the contract names a 4xx for the request, else no 5xx |
| a query value of the wrong kind (a number, a date, one of a list) | 4xx |
| 2**70, more than 64 bits, in each whole number of the path, the query and the body, one at a time | no 5xx |
| a lone surrogate (`"\ud800"`) in each text field of the body, one at a time | no 5xx |

The last two are read from a contract only, from the fields of the body itself and not from what is inside them: for each of the two at most 6
requests for an operation and 40 for a service. Where a `PUT` or `PATCH` is among them, the plain `POST` requests are sent first.

A 5xx that the contract names (not 500) is no fault, nor are 502, 503 and 504 of a service that uses another. Whether an answer is *right*
is not looked at, and where a login is needed most answers are 401, so little is shown.

*Together* (`_kit_together`), for a page and the service over HTTP that it uses (the first one). The real service is started with an empty store:

* **One port** (the specification says "one port", "same origin", that the service serves the page, or that `GET /` gives the page, at no address or at the only
  one it names): `npm run build` must work, the service is started again after it (it may look for the page
  only when it starts), `GET /` of the
  service must be that page, the scripts and styles it names must be there, and up to five plain `GET` requests of the service must still
  answer JSON and not the page.
* **Two ports**: the page is started with `vite`, which gets the address of the service in a setting (`API_URL`, by the service's id, or
  the name in the specification). The same requests must reach the service through the page's address, as they are or behind `/api` or `/<service>`, or the
  service must allow the page's origin (CORS). The builders are told the name of the setting.
* **The specification does not say**: either of the two.

No browser is started, so this does not show that the page *asks* for the right paths. There is no such test, and a notice says why, when the
service is not in Python or Node.js, when nothing says which requests it answers, or when a page on a port of its own is not built with vite. A test that
does not fail as it should before anything is built is left out with a notice.

**The contracts** are one small task before the tests: at most 200 lines, no examples. One that is missing, cannot be
read or is longer goes back once. When there is still none that can be read, llm-gate puts down the requests and statuses that the specification
names, and a notice says so.

**The names on a page** (`new.page_kit`) are **experimental and off by default**. With `auto`, a page with vitest, React,
Testing Library and a DOM, whose features are tested there and that uses exactly one service with an OpenAPI contract, gets the folder
`acceptance/<page>/kit/` after the contracts and before its tests:

* `names.json`: the regions of the page, the controls in each, which feature builds them, and what each quoted word of the
  acceptance lines is. A model writes it, and llm-gate holds it against the specification and the contract. A name that differs from
  the quoted word only in capitals, blanks around it or a full stop at its end gets the spelling of the specification, and a feature
  that is missing in the `users` of a region is added, where only one answer is possible: llm-gate does both without asking again.
  A button or link in a row that shows what the row is called has the name `{title}`, with the key of the rows in the brackets.
  What each row has for itself is listed in the row. When the words of the feature say so ("a task's member", "the member of a task",
  "each task has a member") and the list has the control beside the rows, llm-gate moves it into the row. A form in the same region, a filter and a mere text are left.
* `rules.json`: only where the contract has a filter that it tells in words (`overdue=true`). A model writes which rows it keeps.
* the rest: a stand-in for the service that is made from the contract, and helpers for tests. llm-gate writes it.

What is wrong with one of the two files goes back to the model, three tries in all. Then the stage stops with the list; mend the
file or use `--resume`, which keeps what is good. Each file counts as a part in the time of the stage. The kit is committed with
the judge, and no builder and no correction of a test may change it. A page whose tests were there before keeps them and gets no kit.
`kit/setup.ts` runs before each test, in place of the matchers of jest-dom.

**A test of such a page finds things only through the kit.** Its writer is told what the helpers of `kit/page` do, gets the names of its feature and
of those that are built before it as calls to copy (at most 7000 characters), and sees a pattern that uses nothing else. A feature that uses a region is built after the
feature that owns it. `open()` ends when the page shows what it loads first. llm-gate reads the test without a model. What can only mean one thing it
mends itself, says so in the output (`llm-gate mended what has one right answer: …`), and asks nobody:

* a helper of the kit that is called and not imported;
* a path for `api.seed`, `api.rows`, `api.answer` or `api.sent` without its beginning (`/items` where the contract has only `/api/items`);
* what a row is called in place of the name in brackets: `control(row("Items", "Milk"), "button", "Milk")` becomes `"{title}"`;
* a value that is read from a word: `expect(control(milk, "text", "Note").textContent).toBe("2 L")` can never be, for a text is found by its words.
  It becomes `expect(milk.textContent).toContain("2 L")`, or `chosen(…)` where the row has a list of that name.

* a control of each row that is asked of the region: `control("Items", "checkbox", "Done")` becomes `control(row("Items", "Milk"), …)`. Only where the
  test seeds that one row, looks for no other one of the region and fills in no form. `control` itself never searches the rows, for there may be several.

A correction of such a test during the build (§9) is mended in the same way before it is judged.

The rest goes back with the line and what to write instead:

| In the test | What becomes of it when it is still there after that |
|---|---|
| another import than `./kit/page` and `vitest`; `screen`, `document`, `querySelector`, `parentElement` and the like; a stub for `fetch`, or `vi`; a `catch`; a helper of its own with the name of one of the kit; a name that is no plain text in the call | the test is taken and a notice names the lines: a feature without a test is worse |
| `gone(…)` outside of `expect`, `toThrow`, "this text does not contain the word", an `eventually` without `await`, the text of a whole select | the same |
| a name that is not in `names.json`, or not in that place; a name of a feature that is built later; a helper that the kit does not have; `toBeNull` on what the kit found; a path that is not in the contract; a word that is to be another one; a message of the service looked for as a `text` (it is read from the `alert`) | no page can pass it: it goes back once more when its faults are not the same again, three tries in all. Then the test is dropped like any other that breaks the rules, its feature waits, and `--resume` asks for it again |

A correction of such a test may not bring any of these into it. The names are looked up in the text of the test: one that goes through several variables or a
parameter is not followed. The builders are not held to the names yet: only the tests show whether the page has them. Pages without a kit, and those
whose kit is from before this rule, are treated as described in §9.

**A writer that answers nothing.** When the worker that writes or corrects the test of one feature ends with an empty reply, the same job is
given once more; `runs` lists both. After a second empty reply that test counts as one that could not be written: a new one is dropped, so
its feature waits (below), and a correction asked for by the second look (§9) is not taken. The time of the stage does not grow for it.

**What the second look finds first.** What contradicts itself in a test, or cannot happen, comes before what the specification does not ask
for (§9). When the corrected test still has such a contradiction, its writer is asked once more. What is left then is a notice, and the
test stays: the reviewer may be wrong.

**A test that hangs** does not use up the stage. In Python each file is stopped after 120 seconds by `timeout`, and the next one
runs (not where the system has no `timeout`); with `pytest-timeout` in the environment each test has 60 seconds instead. vitest
has 30 seconds for a test (`testTimeout`), which cannot stop a loop that never waits. `node --test` has 120 seconds
(`--test-timeout`), Go (`-timeout`) and Rust (`timeout`) 300 for each file, because they compile first. Django gets 600 for all files that one
command runs. The makefile of the service says which it is.

`smoke` and `unit`, the two parts of `make check` that load the code of the service, are stopped by `timeout` as a whole, because the limits
of the test runners do not see an import that never ends (a file that starts its server when it is loaded): `smoke` after 120
seconds, `unit` after 300, and both after 300 in Go and Rust. The output then says `smoke: stopped after 120 s`.

**A service that no template fits** (jest, Flutter, two manifests in one folder, …) gets its makefile, its smoke
tests and its acceptance tests from a model, in its own files, and a notice names it. What the gate says goes back to that model, `new.judge_rounds`
times in all. The other services keep theirs. When no service has a template, or when the project has a root `Makefile` that a
model wrote (also one from an older version, with `--resume`), the whole judge is the model's:

**The judge as a model writes it.** The first round is one cascade for each part, in this order: the `Makefile`,
the smoke tests, the contracts, the acceptance tests. Each has its own step
budget (`cascade.worker.max_steps`), and a review looks at one part at a time.
When a service has no program yet, the smallest one that starts and answers is
written with its smoke test. A later round is one cascade that is told only what the
gate found, and to change nothing else. The gate looks at everything together,
after each round.

**Its time.** The stage may take `new.judge_base_s` and `new.judge_feature_s` more for each feature
and each other part that a model writes. When that is used up, no further model starts, and the
stage fails and says what is not written yet. Its files stay, and `--resume` gives the stage the
same time again. Every worker of the judge is told what it would look for first: the targets of the root
`Makefile`, the files of the services, the setup commands that ran, and the installed packages with
their versions. llm-gate reads that from files and starts nothing for it.

The contracts are parsed right after their part (`.json` as JSON, `.yaml` and `.yml`
as YAML). One that is missing or cannot be read goes back once, with the parser's
message, before the acceptance tests are written; what is still wrong then, the
gate reports.

**A part whose worker ran out of steps or time** is not thrown away: what it left is
taken, a notice names the part, and the gate decides as it does for every part. The
stage then ends `unreviewed` at best. This holds only when nothing else ended the
work: not when Claude was asked in that cascade, not when a budget kept Claude from
being asked (`chain_end.cut.kind` `budget`), not when the gate was away, and not for a
change to `.llm-gate/`. Those still stop the stage. So it holds for `--local-only` runs
and for a `private` or `client` project, whose runs stay local by their class: the gate
judges on this machine and nothing leaves it. In `build`, `accept` and `docs` the checks
decide after every round already, whether the worker finished or not.

**Wrong acceptance tests** are not found by this gate: a test that fails because a
helper of its own is wrong is as red as one that fails because nothing is built. The
judge is told to compare HTTP header names without regard to case, and to add one
test of its HTTP helpers alone that passes from the start and closes the small server it
starts (one left open keeps `node --test` running until the time limit). Nothing checks
that it did.

**When `accept` (or `build`) fails**, `error` has the last reply of the worker and
the end of the output of every check that still fails. A worker that says it is done
and has changed nothing is named as such (*the worker … changed nothing and says: …*):
then the tests may be wrong, not the code, and the builders may not change them. Read them,
mend them yourself and use `--resume`, or see the next paragraph. In `accept`, the level
of such a worker is not asked a second time; the next level still is. The builders are told
not to bend the project to a test that contradicts the specification, but to stop and end
with a line `WRONG TEST: <file>::<name> — <why>`; `error` repeats these lines. It counts from
every round of a worker, not only from its last words.

**Correcting a wrong acceptance test** (`new.repair_tests`, `--repair-tests`) is **off by
default**. When it is on and `accept` ends with red acceptance tests, one more cascade is
asked, once in the stage: a judge, not the builder. It gets the specification, the failing
tests with their output and the builders' `WRONG TEST` lines, and decides for each test
whether it contradicts the specification or itself. It may write the files of the failing
tests and the helpers these import, nothing else.

A `WRONG TEST` line does not wait for that. When repairs are on, it starts the same judge at once for the
tests it names, with the builder's reason and the test's output. When the build goes piece by piece (*The build follows
the features*, below) and the builder of a piece says it of the piece's own test, the try ends after that round, and the
test is judged before anything else is built, at most twice for each piece in a run: its builder may name another test of the
file later. When both are used up, the error says so. After a correction the piece is tried again
at the same level. When the test is kept, the piece gets its try at the higher level, or, where there is none, the rest
of the try that was cut short. Any other named test is judged after a build that failed (then what is left is built
once more), and in `accept` before the next ladder. Each named test is judged once; a correction that is thrown away is no judgement (below). What came of it is in
`notices` and in the stage's `repairs`. With `off`, the lines are only reported: the error of the piece has the line
and names the option.

In the build of a piece the line counts only for a test that fails at that moment, by the results of the checks after that round. When
the test passes, or is not there, no judge is asked and the try goes on: the builder is told once in a try that the test does not fail
now, and which tests do. Where the output does not tell which tests failed, the line counts.

* `local`: a local model alone. The stage then ends `unreviewed` at best.
* `supervised`: Claude must also approve the change. When Claude may not be asked (the
  privacy class, `--local-only`, no calls left), no test is corrected.

llm-gate takes the change only when it finds none of this. Otherwise it throws all of it away and tells the
judge why, who may write one more correction. When that is thrown away too, or Claude does not approve, or the judge
comes to no end, the tests count as not judged: the next claim about them is judged, once more. A judge that says
nothing about a test after a refusal has not kept it. The stage fails as before, with the reason, and the error of a
red piece begins with it, or with a claim that nobody judged since the test was corrected. The reasons:

* another file changed, or one was added or deleted; more than
  `new.repair_max_tests` tests and helpers changed (a changed helper counts as one, however
  many tests use it);
* too many lines, added and removed ones together: 60 for one failing test that the judge was asked about, 30 more
  for each other one, and never more than `new.repair_max_lines`. Of more than 60 lines, also a change after
  which more than half of a file's lines are gone: that is a new test, not a correction;
* a test that did not fail was changed, or one is gone, new or renamed; a feature that no
  test names any more;
* fewer assertions, one that is commented out or cannot fail (`assert True`, `x == x`), a new
  `skip`, `xfail`, `only` or exit, a new `if`, `return` or `try` in a test, other decorators;
* a corrected test that does not fail in the commit of `judge`, where nothing is built. When
  a helper changed, every test that failed there before must still fail.

Python tests are read by their syntax tree, JavaScript, TypeScript and Go by their text.
Tests in other languages, and output in which no failing test can be recognised, are not
corrected. A correction is a commit of its own (*llm-gate new: acceptance tests corrected*),
and stays there when the stage fails later. A notice and the stage's `repairs` name each test.
Then the acceptance tests run again; for what is still red, one more ladder may run (none with
`accept_repairs: 0`).

**The risk: a local model judges its own tests.** It is the same class of model that wrote
the test and the program. It can call a right test wrong because the program does not pass
it, and these rules cannot see that: an assertion may ask for *less* or for the *wrong
thing* (`== 201` becomes `>= 200`) as long as the test still fails when nothing is built.
Read the commit before you trust the result: `git -C DIR log -p --grep='tests corrected'`.

**A formatter's complaint** needs no model. When a red `make check` is the only
thing the gate finds wrong and the `Makefile` has a target `format`, llm-gate
runs `make format` itself, once in the stage, and then the whole gate again. It
runs on a copy, in bubblewrap without the network. Without bubblewrap (also on
macOS) it is skipped, and a notice says so. An agent wrote that target, so its
result is taken only when every changed file still says the same: Python by its
syntax tree and comments, YAML and JSON by their data. Go, Rust, JavaScript and
TypeScript are compared by their tokens, not by a parser. Brackets, operators and new
lines count. These do not: indentation, spaces between tokens, a line broken directly
inside `()` or `[]`, a comma after the last of several (in Rust not before `)`), and in
JavaScript the quotes of a plain string, the parentheses of an arrow function's only
parameter, and a semicolon that the end of the line stands for. In every other
file (also shell, CSS, Markdown, HTML, and JavaScript with JSX in it) only blanks at the ends of
lines and empty lines at the end of the file may change. So much of what prettier does
is not taken, for instance an object broken over several lines, and an agent has to do
it. A new or deleted file, a changed `Makefile`, anything in `.llm-gate/`, and a
file that the owner's `.llm-gate/protected.yaml` names (`never` or `append_only`,
[LADDER.md](LADDER.md) §10) discard all of it. The stage's `format` and a notice say what happened.

The same is done in `build` and `accept`, also of `llm-gate add`: when `make check` is red after a round of a
builder, `make format` runs on a copy of the task's worktree before the round is judged, and the checks run again if it
changed something. In `accept` it runs before the checks of the project are held against the builders. There it may
not change the files that the builders may not change either: the acceptance tests, the makefiles of the judge, the
contracts and the lock files. The rules of `protected.yaml` hold there too. If it does, nothing of it is taken.

**The work of a task that failed** is not lost: it is in `.git/llm-gate/` of the project (in a worktree, in its git
folder), as `STAGE_TASK-HASH_LADDER.diff` (a short hash of the task's id), and a notice names the file. `git apply` takes it as it is; it fits the state
that the task started from, which may hold other tasks of the same ladder (`STAGE__finished_LADDER.diff`). Of a
secret-looking file it says only the name. When a task of a feature is tried again, also after `--resume`,
its builder is shown the last of them (at most 12 000 characters), not applied. A split of the job by a planner has other tasks each
time, so there the files are for you. What a ladder kept is never shown to any builder, local or not, once
a model with `private_weights` took part in that ladder: the file says so and is for you only.

**What agents may run.** `llm-gate new` writes `.llm-gate/permissions.yaml` into
the project. Besides the shipped rules ([CODING-AGENT.md](CODING-AGENT.md) §3) it
allows `make smoke`, `make acceptance`, `make format`, `make format-check`,
`python --version`, `--version` of ruff, black, mypy, flake8 and pytest as `python
-m …`, `python -m ruff check`, `python -m ruff format` with `--check` or `--diff`,
and `python -m black` with `--check` or `--diff`. Other `make` targets ask, which
an unattended agent cannot. The rules stay in the finished project; projects
made before keep theirs. **`make` targets run code the agent wrote, with your
rights and outside any sandbox**, as `make check` always did. These rules are
prefixes (`make format SHELL=…` is allowed too): they keep an agent on its path,
they do not contain it.

**What a document names.** After the `docs` worker, llm-gate looks up each make target (with `-f` and `-C`), each
npm, pnpm or yarn script and each file or folder that `README.md` and `AGENTS.md` name in code marks or links. A
name that is not there goes back once, with the list. What is still wrong then is a notice, and the stage ends
`unreviewed`: llm-gate corrects no prose. It cannot check what a sentence says, only what it names. Addresses,
patterns, paths with `...` in them, endings (`.js`), names such as `Node.js`, `.env` files, what a `.gitignore` names and folders such as `dist/` are not looked up.
Nor is a path whose own sentence says that it is ignored, "not committed", "not in the repository", that it "does not exist", or that it "is created by" or
"is generated by" something. One number is looked at as well: "has N fields" (columns, endpoints, tests, targets) with a list of names right behind it that has
another length is a question under `notices` (*is this number right?*). Nothing goes back for it, because an item of the list may be something else.

**Leftovers.** After the build, files whose name asks to be removed
(`…-remove-me…`, `.orig`) and a folder that is there twice (`api/pkg` and
`api/src/pkg`) are listed under `notices`. Nothing is deleted.

**The build follows the features** when each has a test file of its own: one task for each, those of a service that others use first, and each
behind the features it `needs`. No planner is asked. A task is done when the project's checks and *its own* test are green, and the tests of
the features built before it still are, those of an earlier run too. These are run once the project's checks and its own test are green:
a first round that is red anyway does not wait for them. When one of its own has been red for a whole round, they are run after every round, and the builder
is told in a few lines which of them it broke (*You broke what others built: …*). Only features whose test is red become tasks.

Each task is a *piece*: it has a ladder of its own, and when that ends well its work is committed at once (*a part of the build: f1*), before the
next piece starts. A piece that ends red at the fast local model is built once more, from the state before it, at the deep one (when there is
one); from there it climbs to Claude as every task does, within the same limits, and never with `--local-only`. When it stays red, the pieces
that need it are skipped and all others are built.
When a piece was committed after another one went red, there is a second pass, and never a third: the red pieces and those skipped because of
them are tried once more, in their order, with everything that is built by then. That helps a feature whose test needs more than its `needs` says.
The time and all other limits hold for both passes together. The stage fails when a piece is still left: `error` names each failed piece, the
levels tried in both passes, its test and the files with its work, then the skipped ones.
When the project's checks do not pass before any work and this run has committed no piece yet, that is no fault of a piece: the build stops
there, without a higher level or another piece, and `error` shows the output of those checks once. `--resume` goes on with the first piece whose test is red.
The checks are also tried once in an unchanged worktree of a task ([LADDER.md](LADDER.md), at the top): before the first piece of a run, and before the next ladder after
one that ended red. When they pass in the ladder's worktree and fail there, the build stops in the same way, also when pieces are committed
already: no piece is built a second time or at a higher level for a fault of its surroundings.
What belongs to no feature (the fixed tests, `project.mk`) is built beside features that stayed red, and its task names those. Ctrl-C and the end of the time keep
all pieces that are committed. When the time is over, `error` says how much of it each stage took.
A review is asked for each piece when its change calls for one, within `new.max_supervisor_calls`, and the commit says what came of it
(`llm-gate-review: done`, `not wanted` or `missing`). The stage ends `unreviewed` when one is `missing`, or when a feature is built and no such
commit names it. When the reviewer asks for more than the builders could do, the piece is not committed: the change is kept as a file beside
the state of the run (a notice names it), `error` has what the reviewer asked for, and `--resume` builds that piece again. With a service that no
template fits, or with a model's judge, a planner splits the job as before.

**A query that finds too much.** A test that looks for `/add/i` on the whole page is green until another feature adds a second such button. llm-gate
reads that from the output of a red check (Testing Library: *Found multiple elements with …*) after every round, with the file and the line of the query:

* in the piece's own acceptance test: the try ends after that round, as after a `WRONG TEST` line, and the judge gets the test with the elements that
  the query found. When nobody may judge it (any more), the builder is told to make its own names differ;
* in the acceptance test of another piece: the builder is told which feature it broke. A judge is asked only once all else is green (*An older test that forbids the new work*, below). With `new.repair_tests: local` llm-gate may
  mend that test itself (*An older test that finds two*, below);
* in a unit test that was there before the piece: the builder is told the file and the line, and that it may narrow this one query to its form or row.

**An older test that finds two.** The page shows a member's name in a task, and a later piece brings a picker with the same names. The older test
`expect(await screen.findByText("Ada")).toBeTruthy()` throws then, and nothing is wrong with the page. With `new.repair_tests: local` llm-gate changes such a query
itself, without a model, to `expect((await screen.findAllByText("Ada")).length).toBeGreaterThan(0)`: at least one, no longer exactly one. All of this has to hold:

* everything else is green, the piece's own test too, and the older test fails because a query finds *several* elements, never because it finds none;
* the query only asks whether the element is there (`toBeTruthy`, `toBeInTheDocument`, `not.toBeNull`, or a line that only waits for it). One whose element is clicked, kept or read stays;
* the changed test is green with the new work, green on the code before it, and red where nothing is built.

The change is a commit of its own (`llm-gate-repair: widened`, with each query), a notice, and a row `widened` in the stage's `repairs`. The work of the piece then goes
through all checks, rules and the review once more as it is; no model writes it again. When one condition fails, the test stays and the piece goes on as before.
The changed test asks for less: it does not see it when the name is later gone from the task and only the picker has it. With `off` and `supervised` this is not done.

**A test that reads all options of a select.** `select.textContent` is the text of every option, so "Ada is not chosen any more" is never true of a select that
offers Ada. The writer of a page test hears that once. When such a test is red after a round and `new.repair_tests` is `local`, llm-gate reads `selectedOptions[0]?.textContent`
there, without a model. The changed test has to be green with the work, and red on the code before it and where nothing is built. It is a commit
(`llm-gate-repair: chosen`), a notice and a row `corrected`, and the work is checked again as above. This is done only where the test itself says `HTMLSelectElement`.

**An older test that forbids the new work.** Sometimes only tests of earlier pieces are red, and none of the ways above mends them: the test wants "overdue"
nowhere on the page, and the new feature is a filter with that name. When one of them stands in a file that wants a common word nowhere on the page, and the
others find a second element where they want one, the try ends after that round: another round could only hide the new work from the test. Otherwise the judge comes after the last round of a level. With `new.repair_tests` on, the judge of a dispute gets these tests, their output and the work as a diff, and decides whether the
work breaks the earlier feature or the test asks for more than the specification. A correction keeps to all rules for one, and must also be green with the work and on the code
before it. Then the work is checked again. When the judge keeps them, the builder goes on from its work. Each file has one such dispute in a run.

**Green work that is not taken as it is.** When all checks of a round pass, llm-gate looks at the change before the level ends, and tells the builder while its work is still in the files. It looks for two things:

* a change of an older unit test without the proof below. Without a correction in time the piece is not taken, and is built once more;
* a word that only the stylesheet draws: `content: attr(data-name)` on an empty button, link, heading or the like. A person sees the word, but it is no text of the page: it cannot be searched, copied or
  translated. This is said once; when the builder leaves it so, the work is taken and a notice names it.

**Work that was thrown away** is tried first when its piece is built again: when the piece's own test (as it is, or with the select mended), `make check` and the tests of the pieces before it pass with one of the last three
kept changes, that one goes through all checks, rules and the review, and no model writes it again. Otherwise, or when a rule refuses it, a builder goes on and is shown it.
A change by a model with `private_weights` is not used.

**The names of the page** (`names.json`, §4) are in the task of each builder of a page: its regions and controls, and whether they are there when the page opens.
A list from before llm-gate moved the controls of each row into the row (§4) is put right when the build begins, also with `--resume`: the list and the tests
that ask the region for such a control change together, without a model, in a commit of their own. That is done only when no feature that builds such a control
is green yet, each test can only mean one row, and each changed test still fails where nothing is built. Else a notice says what stands in the way.

**Unit tests of earlier pieces.** A piece may add test files, and tests to a file. It may change or delete a test that an earlier piece brought only with a proof,
which llm-gate looks for when the piece is green: the test failed with the new work, the changed one has no fewer assertions and no way past them (as for a
corrected acceptance test), and it is green on the code before the piece as well. So a query is narrowed to a form, row or name that was there before. Else the change is not taken, and the builder does the
piece once more with the reason. In JavaScript and TypeScript an old test can also fail because the piece moved a name that the test imports: it is `undefined` then, and `{ name: undefined }` fits every control. The builder is
told the module and the name, to export it there again and to leave the test as it was. A piece for a test that llm-gate itself wrote (*Together*, wrong requests) mends what was built wrong, and a unit test may say just that: there the
changed test may be red on the code before, all else holds, and a notice names the test. This holds for test files in Python, JavaScript, TypeScript and Go. Not looked at are helpers without a test of their own (`conftest.py`),
and lines that are only added outside of the tests.

A test that takes the page apart or acts on a copy of it (§9) passes with no program. One from before llm-gate looked for that is held against the specification before
its piece is built, once in a run and as `new.repair_tests` allows; with `off` a notice names it. That does not use up a dispute of the
piece: when the test was corrected, its builder may still call it wrong once.

A `WRONG TEST` line that no judge looked at in the run is in `notices`. One for a test that is not in its file ends no try: the worker hears which tests do fail.

**A feature without a test does not stop the others.** When a test was dropped (§9) and at least one other feature has a good one, the judge
stage ends; its `detail` and the output name the feature. The build then makes all features that have a test and need none that is without, nor a region of the page that such a one owns. The rest waits,
and so do `project.mk` and the tests that llm-gate writes, which belong to the whole project. After that the `build` stage ends `failed`, so
the run does too: `error` names each feature without a test and why. `--resume` asks for the missing tests first, commits them and builds what is
left. When the work on other features has made such a feature already, no new test can fail as it should: write that file yourself and commit
it. When no feature has a good test, or a model writes a part of the judge, the judge stage fails as before.

**What the builders cannot change:** the root `Makefile`, the contracts,
`acceptance/`, every lock file and `.llm-gate/`. Writing there is refused, and
every task's change is compared afterwards, so a change made through a command
is found too. Such a task is done once more, then it fails. Files that Python would load in place of the test runner or before
it (`pytest.py`, `sitecustomize.py`, `unittest.py`, `django.py`, …) are refused at the root, in a service's folder and in its `src/`, and the makefile loads pytest
before it lets the project's folders be imported from. That stops a mix-up and the simple trick. It is no sandbox: the tests load or start code
that an agent wrote, and such code can still change what a test sees.

**Compiled files** are no part of any stage after the setup. `make check` or an
agent may build a program, and its name says nothing (Go names it after the
module), so the content decides: ELF, Mach-O, Windows and WebAssembly programs,
static libraries, Java classes. A new one is left out of the change and gets a
line of its own in `.gitignore`; one that is already committed is not updated.
A notice names each. Everything else in the change is judged as before: the
documentation stage still refuses any other file that is not documentation.
Output that is text (a bundle in a folder `.gitignore` does not name, such as
`build/`) is not recognised.

**Lock files must fit.** When a manifest changed after the setup, its lock file
is looked at after `judge`, `build` and `accept`:

* `uv.lock`: llm-gate runs `uv lock --offline` itself, on a copy, in bubblewrap
  **without the network**, and takes over only the lock file. So a new
  `[build-system]` or version is locked without a model. It is not taken when it
  would hold a package or version that the setup did not lock.
* `package-lock.json`, `npm-shrinkwrap.json`: compared with `package.json`; a
  dependency that is new or has another range is a fault. Nothing is renewed.
* `go.sum`: nothing extra. The go command refuses to build when it does not fit
  `go.mod`, so `make check` is red.
* Other lock files (poetry, pdm, Pipenv, pnpm, yarn, bun, Cargo, Bundler,
  Composer, pub) are not checked; a notice says so when their manifest changed.

What cannot be renewed goes back to the agents with the reason, in the judge's
rounds or as one of the `new.accept_repairs`; they have to undo the change to the
manifest. If it still does not fit, the stage fails. Without bubblewrap (also on
macOS) or without `uv` in the sandbox, `uv.lock` is not checked, and a notice says so.
With `new.setup.sandbox: false` the packages are not in llm-gate's cache, so a
`uv.lock` that has to change cannot be renewed and goes back as well. No agent may
run more than before, and nothing is installed or fetched.

**Setup commands** are the only step that installs anything. An approved
command is still held against the permission rules
([CODING-AGENT.md](CODING-AGENT.md) §3). Your approval lifts only the shipped
denies of package installs. Your own deny rules, `sudo`, `git push`, `curl … |
sh`, writes outside the project and lines that cannot be read with confidence
are refused, and a refused command stops the stage.

The commands run in bubblewrap with the network. They see the system
read-only, the project, and a package cache of llm-gate's own
(`<state>/agent/package-cache`), not your home directory; the project's `.git`
and `.llm-gate` are read-only. Toolchains outside `/usr` go into
`new.setup.tool_dirs` (for Rust from rustup: `~/.rustup`). Without bubblewrap nothing runs, unless you set
`new.setup.sandbox: false`: the commands then have all of your rights.

**A Python outside the system folders.** A `.venv` made from one (a Python that uv
brought, for example) cannot start in the sandbox. `llm-gate add` says so before any
stage, and names the folder to put in `new.setup.tool_dirs`.

**A database on this computer.** The sandbox does not open the Unix socket of a database
server (`new.setup.database_sockets: false`): give the command the address over TCP, for
PostgreSQL `PGHOST=localhost`. The setting and its risk: docs/CONFIGURATION.md. A user and a password come from your shell
with `new.setup.pass_env` (§9). A generator can have
these sockets without the network: `network: database` (§9).

**Programs that cargo installed.** `~/.cargo/bin` can be read and is last on the PATH when
cargo is there; the rest of `~/.cargo` stays closed.

**Tools that write into their own installation.** The Flutter tool writes into
`<sdk>/bin/cache` whenever it starts, so `flutter create` fails in the sandbox
when the SDK is read-only there. llm-gate says so beside the setup commands,
before anything runs, and opens nothing by itself. There are two ways out:

* **A copy of the SDK for this purpose**, which you use for nothing else: its
  folder in `new.setup.tool_dirs`, its `bin/cache` in `new.setup.writable_dirs`.
  What setup does to it stays there. This is the safer way.
* The SDK you work with, opened with `new.setup.writable_dirs`:

  ```yaml
  new:
    setup:
      tool_dirs: [~/sdk/flutter]
      writable_dirs: [~/sdk/flutter/bin/cache]   # the narrowest folder that is enough
  ```

**What `writable_dirs` opens:** setup runs code from the network (packages, their
install scripts), and that code can then read, change and delete everything in the
folder. `bin/cache` holds the Dart program and the Flutter tool itself. Whoever changes
them has their code run **outside the sandbox, with your rights**, the next time you or a
check starts `flutter`. It holds for every setup command of every project, not only
for `flutter`. List a folder only if you accept that.

Links are followed first, and these are refused with an error when the settings are read:
`/`, your home folder and what holds it, folders for keys and settings (`~/.ssh`,
`~/.gnupg`, `~/.config`, … and a folder that has one of them directly in it), anything in a `.git` or
`.llm-gate`, and what holds or is in llm-gate's state or configuration. So is the project,
once it is known. A folder that is not there is left out with a notice, so one
configuration can serve two machines. The setting counts for setup commands and for
generators (§9) in the setup stage. After the build a generator can only read these folders, and
llm-gate's own runs without network (`make format`, `uv lock`) do not have them.

When a setup command fails and its output names a folder outside the project that it
could not write, the message ends with a line that names the folder and this setting. It is read
from the output, so it is a guess: a command that was refused a *read* there gets it too.

Files that tools keep in a home folder (`~/.config/flutter`, `~/.flutter`) go to
an empty one that is gone after the command. The packages go to `PUB_CACHE` in llm-gate's
cache; `CI` and `FLUTTER_SUPPRESS_ANALYTICS=true` are set.

On macOS the same commands run under `sandbox-exec`. **This is written from
documentation and hardly tested.** In one live run (Apple silicon, December 2026) macOS
accepted the profile, and a write outside the project was denied; `flutter create` failed
there, because the SDK was read-only. Everything else about it is untested live. The profile allows the
network, and writes only in the project (not its `.git` and `.llm-gate`),
the package cache and `new.setup.writable_dirs`; home folders, other disks and shared temporary folders
cannot be read. It differs from bubblewrap in three ways: the rest of the
system stays readable, a process that a command leaves in the background is
stopped with it only while it stays in the command's process group, and the keychain service is out of reach, which a tool
that checks certificates through it may not survive. Apple marks `sandbox-exec`
as deprecated and does not support profiles of others; an update of macOS may
break it. When it is missing, setup is refused as it is without bubblewrap.

Later stages work in git worktrees that share `.venv` and `node_modules` with
the project. An environment that holds the project itself (an editable install,
npm workspaces) would test the old code, so it is refused.

## 5. Privacy

A new project is `private` unless you choose otherwise. **What `private`
costs:** no planning or review by Claude. Local models do everything, and the
result ends `unreviewed` (exit code 3) by design, although its checks are green.
That is the normal end of a `private` or `client` project and of `--local-only`,
not a fault. The summary says once which stages nobody reviewed, why, and what
you can do:

* read the changes yourself: `git -C DIR log -p`, one commit per stage;
* if Claude may see the code after all, `llm-gate new DIR --resume --privacy
  shareable` changes the class. It does not review finished stages again: ask
  for the review in Claude Code in that folder.

When Claude was allowed but the review did not happen (a budget, a limit, no
login), the summary names that reason instead.

The class is written to `<state>/agent/privacy.jsonl` before any agent works on
the project, because an unlisted project may reach Claude. An entry can make a
project more local than the manifest says. It can make it less local only when
you chose the class yourself (at the confirmation, or with `--privacy`), and
only for exactly that folder. `cascade.privacy.projects` in the configuration
wins over it. When the file cannot be read, projects it might concern stay
local. A `shareable` in a `--spec` file counts only together with `--privacy`.

The project's own `.llm-gate/project.yaml` counts as well, wherever the project
sits: `private` or `client` there keeps it, and everything in it, local after a
move or a clone. A file that cannot be read or names no known class counts as
`private`. `shareable` in the file grants nothing by itself. A moved
`shareable` project is therefore judged like any other folder: by the
configuration and the manifest. To change the class later, change the file, and
for a class that may reach Claude also list the project in
`cascade.privacy.projects`.

The builders of a `private` project may see private passages of your knowledge
base. For a class that may reach Claude they see shareable passages only.

**Commands of the builders.** A project that `llm-gate new` creates is trusted on this
machine: a worker's command that no rule allows runs in a sandbox instead of being refused,
now and in later runs of `add`, `--cascade` and `--ladder`. A copy or clone of it elsewhere is
not trusted. `--commands rules` turns it off for one run, `llm-gate code commands rules` for
good. When such a command reads outside the project, the rest of the build stays with the local
models, also after `--resume` ([CODING-AGENT.md](CODING-AGENT.md) §3).

## 6. Result and configuration

Exit codes: 0 `ok`, 1 `failed` (also when the gate stays away for `gate_wait_s`,
[CODING-AGENT.md](CODING-AGENT.md) §8), 2 bad options or nothing created, 3
`unreviewed` (§5: often the normal end), 130 `interrupted` (Ctrl-C, SIGTERM or
SIGHUP; the JSON then has only `version`, `schema`, `kind`, `status`, `stop_reason`,
`exit_code` and `error`, and from `llm-gate add` also `notices`: what was noticed until then).

`--output json` prints:

* `schema`: the version of this result, now 1; `kind: "new"`, `status`,
  `exit_code`, `error`, `project`, `name`, `privacy`, `supervisor_calls`,
  `notices`, `wall_s`, `resume`, `recipes` (those the agents were given);
* `stages`, each with `name`, `status` (`ok`, `unreviewed`, `failed`, `done` = in
  an earlier run), `detail`, `seconds` (wall time), `commit`, `rounds`,
  `format` (llm-gate's own `make format`, above: `{}` when it was not needed, else
  `ran`, `changed` with the file names, `detail`),
  `repairs` (the disputed acceptance tests of `accept`, `[]` when there was no dispute:
  `test`, empty for a helper, `file`, `verdict` `kept`, `corrected` or `refused` = the
  change was thrown away, `reason`),
  `reviews` (`llm-gate add`: the second look at each acceptance test, §9: `file`, `model`,
  `found`, `error`; two rows when the test was written again),
  `highest_level` (`0` checks, `1`, `1b`, `2`, `3`; empty when no agent ran),
  `tokens` (`prompt`, `completion`, `total`, of all levels), `tasks` and `runs`.
  `tasks` are those of the stage's ladders: `id`, `title`, `status`
  ([LADDER.md](LADDER.md) §6), `error`, `rounds`, `highest_level`, `ladder`
  (the run's id), `final` (the end of the worker's last reply), `final_from` (the
  round it is from; `changed: false` = that worker changed nothing,
  [CASCADE.md](CASCADE.md) §7) and `failing` (the checks that did not pass at the
  task's end: `name`, `status`, `output_tail`). Both texts are the last 1500
  characters, with secrets redacted;
* `refused`: every tool call of a local agent that the permission rules refused,
  with `tool`, `target`, `reason`, `stage` and `task`. `task` is the id of the
  ladder's task (empty for its split) or the part of the judge. A refused setup
  command is there with `tool: "setup"`. What Claude was refused is not listed;
* `refused_by_rule`: the refused calls counted by rule
  ([CODING-AGENT.md](CODING-AGENT.md) §7);
* `refused_installs`: the packages among them, each once.
* `pass_env`: the names of the variables of your shell that setup commands or generators got (§9), else `[]`.
* `fetched`: a worker's command had the network in this run or in one that it resumes, so the
  project may contain files that nobody approved. A notice says so too.

**Stable for a program that reads it**, until `schema` changes: `schema`, `kind`,
`status`, `exit_code`, `error`, `project`, `privacy.class`,
`privacy.cloud_allowed`, `supervisor_calls`, `wall_s`, `resume`; of each stage
everything but `detail` and `runs`; and the five fields of `refused`. New fields
may appear without a new version, and everything else may change. A run that could
not start has only `version`, `schema`, `kind`, `status`, `stop_reason`, `exit_code`
and `error`. `stop_reason` is `usage` (exit 2, `status: "error"`: bad options, also a
command line that cannot be read), `failed` (the gate stayed away) or `interrupted`.

The runs' traces are shown by `llm-gate code trace ID`. When a ladder fails, the
work of its finished tasks is kept as a diff in the project's `.git/llm-gate/`; pieces of the build that were done before it are committed (§4, *The build follows the features*).

**From Python**, `llm_gate.agent.new_cli.main(argv, out=…, settings=…)` is the same
command. `settings` (a `Settings`, or a function that returns one and is asked
again for each round) holds for the conversation, the generator and every local
agent.

`agent.yaml`, `new:`

| Key | Default | |
|---|---|---|
| `max_turns` | 12 | turns of the conversation |
| `max_time_s` | 21600 | the whole generation; a resumed run starts again at zero |
| `max_supervisor_calls` | 12 | Claude calls of the whole generation |
| `judge_rounds` | 3 | tries to write a judge that passes the gate, where a model writes a makefile (§4, §9) |
| `judge_base_s` | 1800 | the time of the judge stage (§4), and … |
| `judge_feature_s` | 900 | … this much more for each feature and each other part a model writes. Also the most for one try at a feature's test file (§9) |
| `judge_test_lines` | 120 | lines of one file of acceptance tests, where llm-gate writes the makefile, and in `add` always; up to a quarter more is taken with a notice when the writer could not shorten it (§9) |
| `judge_tests` | 6 | tests in one such file |
| `judge_review` | true | a second local model compares each new acceptance test with the specification, where llm-gate writes the makefile (§9) |
| `judge_review_s` | 300 | for so long for each test at most, also in the middle of an answer; the judge stage gets as much more |
| `accept_repairs` | 1 | ladders to mend red acceptance tests |
| `service_repair_s` | 900 | `add`: the time of such a ladder when only the project's own try or tests of another service are red (§9) |
| `neighbour_test_s` | 600 | `add`: the time of each test command of a service in which a generator wrote (§9) |
| `repair_tests` | `"off"` | who may correct a wrong acceptance test: `off`, `local`, `supervised` (§4) |
| `repair_max_tests` | 3 | tests and helpers that one correction may change |
| `repair_max_lines` | 150 | the most lines that one may change: 60 for one failing test, 30 more for each other one, never more than this (§4) |
| `page_kit` | `"off"` | experimental: `auto` fixes the names on a page and writes a test kit for it before its tests; `off` (§4, *The names on a page*) |
| `interview` | `adaptive` | how far the conversation goes: `adaptive`, `thorough`, `brief` (§1) |
| `setup.timeout_s` | 900 | each setup command |
| `setup.sandbox` | true | false = with all of your own rights |
| `setup.tool_dirs` | `[]` | toolchains outside `/usr`, read-only in the sandbox |
| `setup.writable_dirs` | `[]` | folders outside the project that setup commands may write (§4: what that opens) |
| `setup.pass_env` | `[]` | names of variables of your shell that setup commands and generators get (§9: when code of agents can read them) |

Models, privacy and review thresholds are the `cascade:` keys, the ladder's
bounds the `ladder:` keys.

## 7. Coming from a template generator

| You used to | Now |
|---|---|
| pick a template and answer its questions | describe the project; stacks are free text |
| keep house rules in the templates | the knowledge base finds them in your projects; add what must hold to `constraints` |
| ask a service's own agent | `llm-gate code -C DIR/api`, or `llm-gate code --cascade -p "…"` |
| add a service | `llm-gate add` in the project (§9) |
| let a framework make the base itself (`django-admin startproject`, its own scaffold) | run its commands first and commit the result, then `llm-gate add` for each module (§9) |
| keep a framework's know-how in its generator | ship a recipe with the framework ([RECIPES.md](RECIPES.md)) |
| upgrade a project to a newer template | there is no template to follow: `llm-gate code --ladder -p "bring the project to …"` |
| carry a change back into the template | nothing to do: once indexed, the project is an example for the next one |

## 8. Limits of this version

* **A few tiny live runs so far**, all by local models: a to-do API in 22 minutes,
  two command-line tools in 10 and 15. Their checks and acceptance tests pass.
  How good a project a local model builds from nothing is **hardly measured**.
  The defaults are guesses.
* The conversation (§1) has been tested with a scripted model only, its second look at the draft too.
* The judge that llm-gate writes for `new`, and the build with one task for each feature (§4), have run with a scripted
  model only. The live runs above and their times are from before.
* The macOS sandbox has run on a Mac once, and little of it was tested (§4).
* The same class of model writes the acceptance tests and the code. The gate
  proves that the tests run and can fail, not that they ask for the right
  thing. Read `acceptance/` before you trust a green result. `new.repair_tests` lets such a
  model change a test as well (§4); it has not been run on live models yet.
* Two runs of one specification give two different projects. Nothing keeps
  projects alike over time, as a shared template did.
* Installs run third-party code. The sandbox keeps your files from them, not
  the network: they can reach the internet and services on this machine and
  its network. **Afterwards the installed code runs without that sandbox**,
  with your rights, when you run the checks or start the project, and where the commands of
  the workers are at `rules`. At `contained`, the default for a new project on Linux, the
  workers' commands and llm-gate's own checks run in the sandbox of
  [CODING-AGENT.md](CODING-AGENT.md) §3. There a check that needs git tags or history, a database over TCP or
  a graphics card fails; `--commands rules` runs it without a sandbox.
* A package that turns out to be missing: a worker may install it in its worktree to try
  something (`contained`, but not in a `private` project, where no command has the network), and installed folders are not part of its change. The run says
  which ones were refused; install what is missing yourself and resume.
* Counting tests relies on the runners' summaries and can be fooled.
* Not there yet: deployment files,
  development containers, several tasks at once, approving new
  dependencies during the build.

**Measuring it.** `llm-gate-eval generate` ([EVAL.md](EVAL.md) §8) builds projects
from five synthetic specifications and judges them by *hidden* black-box checks:
how many pass, how far that is from what the project's own checks say, whether
those notice a broken program, the time, and the highest level that was needed.
Only its smallest case has been run on live models, once.

## 9. A module for an existing project: `llm-gate add`

```sh
cd shop && llm-gate add                          # look, talk, confirm, build on a branch
llm-gate add shop -p "a Flutter app" --plan-only # what it would do; writes nothing
llm-gate add shop --spec app.yaml --allow-setup --allow-patches p1   # unattended
llm-gate add shop --resume                       # go on after the last finished stage
```

One run adds one module: a service, a web page, a mobile app, a worker, a command-line
tool or a library. The project must be a git repository with a commit and a clean tree.

| Option | |
|---|---|
| `DIR` | the project (default: the current folder) |
| `-p TEXT`, `--spec FILE`, `--spec-only`, `--allow-setup`, `--resume`, `--local-only`, `--repair-tests`, `-m`, `--deep-model`, `--output json` | as for `llm-gate new` |
| `--interview MODE` | how far the conversation goes (§1) |
| `--plan-only` | print the map, the specification and the plan; write nothing in the project |
| `--allow-patches IDS` | approve changes to existing services: ids with commas, only together with `--spec` or `--resume` (a plan you have seen; `--spec-only` prints one), or `all`: whatever the plan of this run asks for, unseen (default: none). With `-p` that is the one exception to "you approve what you have seen": a model drafts these patches in this run. What they change is on a branch that you read before you take it. With `--resume`, `all` is an error, and an id is a yes only to a patch that nobody has said yes or no to ("Your word" below) |
| `--allow-generators IDS` | approve commands that own folders or files (below): ids with commas, only together with `--spec` or `--resume`, or `all`, only together with `--spec` (default: none). `all` does not approve one with `network: database`: name its id. A generator that a model drafts in this run must be seen first: answer the questions in a terminal, or use `--spec-only` and then name the ids. With `--resume` the same holds as for patches. `--allow-setup` does not approve them |
| `--allow KIND:PATTERN` | a permission for this run, for a check of the project that would be refused: `'bash:make verify'`. It counts for the project's checks in every stage and for the builders. A rule is a prefix, so they may add words to it. It is not stored: give it again with `--resume` (the command that is printed has it, unless it looks like it holds a secret) |
| `--spec FILE --resume` | go on, and `FILE` as it is now takes the place of the specification on the branch (same id, same folder). When that one was edited since you last gave a file, and `FILE` does not say the same, the run stops and names both: go on without `--spec` to keep the edit, or copy the branch's over `FILE` first |
| `--allow-dirty` | start although the tree has changes. The branch begins at the last commit, *without* them |
| `--branch NAME` | default `add/<module>`; it must not exist |
| `--apply` | move your branch forward to the result when every check passed |

The command that a failed run prints to go on is whole: it has `--spec`, `--branch` and the permissions, models
and `--apply` that you gave. It has no approvals: your words are kept with the run ("Your word" below).

There is no `--privacy`: the project's own class counts, found as a cascade finds it
([CASCADE.md](CASCADE.md) §4), and it holds for the worktree of the run as well.

**The map.** First llm-gate reads the project, without a model: services and their stacks,
contracts, names of the keys in example environment files, ports, compose services, make
targets, checks, instruction files. Then a local agent that can only read adds how clients
reach the backend and log in. Values of a `.env` are never in the map. The conversation, the judge and the builders get it, and nobody
asks you what it answers. A YAML file with aliases (`*name`) is not read; it is listed under
`unread` and in the notices. The map is kept as `.llm-gate/modules/<id>.map.yaml`.
A folder with a `manage.py` is a Django service, also when no manifest names `django` because it comes with a package that builds
on it; not when a manifest names another backend framework, such as Flask. At the root of the project its id is `app`.

**Builds that the work needs.** The run works in a git worktree, which has nothing that git ignores. What is installed is linked into it.
A build that git ignores (WebAssembly for a page, say) is linked when the project names its folder in `.llm-gate/links.yaml`:

```yaml
links: [front/web/src/wasm, front/web/src/wasm-node]
```

It is linked for reading, as `.venv` and `node_modules` are; what may be named and what is refused is in
[CODING-AGENT.md](CODING-AGENT.md) §7. A folder that may not be named stops the command before anything is made, one that is not
there is a notice, and a new module cannot go into one. llm-gate **does not build it again**: the folder is linked as it is, so a build of
older generated code stays old in the run, also after a generator has written new code.

**The specification** is like §3, with one `module` in place of `services`:

```yaml
version: 1
summary: The to-do list on a phone.
module: {id: mobile, path: apps/mobile, kind: mobile, stack: "Flutter, Dart", role: the app, depends_on: [api]}
contracts:
- {path: contracts/api.yaml, provider: api, consumers: [mobile]}
features:
- {id: f1, text: Log in and add a to-do., acceptance: [an added to-do is in the list]}
env:
- {name: MOBILE_API_URL, public: true, why: where the API is, example: "http://10.0.2.2:8000"}
patches:
- {id: p1, service: api, files: [apps/api/main.py], change: allow the origin of the app,
   reason: a browser refuses it otherwise, without: the web build cannot log in}
setup:
- {command: flutter create --empty mobile, cwd: apps, why: the empty app}
generators:            # most modules need none: "Commands that own folders", below
- {id: codegen, command: python tools/generate.py, owns: [contract/rust, front/generated],
   check: python tools/generate.py --check, why: the client follows the models}
```

* The **folder** follows the project (`apps/x` where the others are in `apps/`), a **port** is
  one that is free. You can change both.
* A module may be in the folder of an existing service only when the specification says so: see
  "An app of a Django project" below. No module may be behind a symbolic link, in a hidden folder, or in
  `node_modules`, `.venv`, `venv`, `site-packages`, `__pycache__`, `.tox`, `target`, `dist` or `build`.
* The **contract** is the backend's own file. When there is none, the routes are read from
  its code, and a file marked `derived` is written. A route whose path is not in the source
  file it names is dropped; request and answer are the model's reading, so look at them.
* Each **patch** is a change to what exists. You say yes or no to each one, and
  nobody else can: without anybody to ask none is made. An `approved` in a file counts for nothing. When you edit the
  specification at the question about the setup commands, you are asked again about each patch that is
  no longer the same. The question has the whole text and each file on a line of its own; an invisible
  character in one of them is an error that names the place. The plan says what
  will not work without it, and the result says `applied`, `not made` (allowed, but not
  needed), `refused` (you said no) or `not approved` (nobody was asked). A patch whose `change` is empty or begins with "none", "no change",
  "nothing", "n/a", "not needed" or "not required" is no patch: you are not asked, and its text goes to
  `assumptions` ("no change to api is needed: …").
* Programs that the stack needs and that are not installed are named while you talk, with
  how to install them. `--plan-only` works without them. When the sandbox will not let
  `flutter` write into its own SDK, the plan says so (§4).

**The stages** are those of §4, on a new branch in a git worktree under
`<state>/agent/worktrees`. Your files, index and other branches stay as they are. When
something else in the repository changed meanwhile (a commit, a new branch, the index), the run
fails, because llm-gate cannot tell who did it: **do not commit or stage there while it runs.**

| Stage | What is different |
|---|---|
| `init` | the project's own checks must be green first |
| `setup` | (first, the tests of services in which a generator writes, below) a command that changes anything outside the module's folder fails the stage, also a file that git ignores; all that the commands of this try did is then taken back, and `--resume` runs them again. Approved generators run here too, and may write in the folders they own |
| `judge` | `acceptance/<id>.mk` (`check`, `smoke`, `acceptance`) and `acceptance/<id>/`, for the most part without a model (below). Where llm-gate knows how a used service starts, one test with `live` in its name is asked for: it starts the real service on a free port and drives the module's own client code: log in, then create, read, change, delete |
| `build` | everything but the module's folder and the files of approved patches is protected, and so are the folders of generators, wherever they are. After every round the generators run again |
| `accept` | the project's own checks must be green too, and the `check` of every generator. A generator for after the build that you added since runs first |
| `docs` | an agent writes the module's `README.md` only; where the project has no README at its root, llm-gate writes a short one (below). It is told what is there now (targets, scripts, files), not the plan. The rules for later runs are written here (below) |

Before every stage's commit llm-gate looks once more at the files in it: one that the stage may not
change fails the run, however it came there.

**When only a generator fails after the build**, the message says that the features are built. Their code stays in the
worktree, and `--resume` runs the generators and the checks first. When all is green, no ladder runs; what is red goes to
one ladder with exactly that. A patch that you add and approve now is built too.

**What cannot change with `--resume`.** A stage that has ended is not run again. So when the specification says something else now than
what such a stage used, the run stops before it does anything and names the part and the stage: the contracts and the `derived` routes after `init`; `setup` and the module's own
lines after `setup`; the features, contracts, `constraints`, `conventions`, `env` and the module's own lines after `judge`. Put it back, or
start the module again without `--resume`, on another `--branch` or after deleting this one. Otherwise the result would be judged by the old words.
When the judge had only begun, its files for the old features are moved beside the state of the run, and a notice names the place.
Patches and generators may still change; each has its own rule (below). A specification that you edit on the branch is held against the same.
The id and the folder of the module never change. When you edit the specification in the conversation, the branch has the edit and `FILE` does not:
the command that is printed for going on then has no `--spec`, and says why.
A patch, a contract or a generator that would not be accepted at the start is not accepted here either.

**Later runs.** The module's checks are in `.llm-gate/checks.yaml` from now on, so every later run in the project must be
allowed to start them. llm-gate therefore adds rules to the project's `.llm-gate/permissions.yaml`, in the commit of `docs`, and
the summary shows them. For a module `mobile`:

```yaml
allow:
  bash: [make -f acceptance/mobile.mk check, make -f acceptance/mobile.mk smoke, make -f acceptance/mobile.mk acceptance]
deny:
  write: [acceptance/mobile.mk]
```

This lets agents start these three targets, **with your rights and outside a sandbox**, as `make check` does. They run the module's
own code and tests, which agents may change. A rule is a prefix: words may follow it (`… check SHELL=…`). The second rule keeps
agents from changing the makefile, so the first goes on meaning the same. If you do not want this, take the lines out before you
merge the branch. Your own rules and comments stay. A file that git does not know, or that is written in a way that llm-gate cannot add
lines to (`allow: {…}`), is not changed, and a notice gives you the rules.

**A service that the module changes** (an approved patch names it, or the module is `inside` it) should still run
afterwards. Tests of the module do not show that. llm-gate looks for the project's own try of it: a target `e2e`, else
`smoke`, in the `Makefile` of the service's folder; then `e2e-<id>`, `<id>-e2e`, `smoke-<id>` or `<id>-smoke` in the root one, and
there also plain `e2e` or `smoke` when it is the only service. It runs before the build, and again in `accept` and at the end. Green before
and red after is a failure, and the next ladder gets the output. It runs only when your rules or `--allow 'bash:make e2e'` allow it.
When there is no such target, no rule, or it was red before, a notice says that nothing proves that the running service
still works. llm-gate writes no such test itself.

**A service in which a generator writes** (*Commands that own folders*, below) can break without anybody noticing: new generated code, and
tests that do not fit it. So before the first generator runs, llm-gate runs the tests of each service that has an owned folder in it: the
target `test`, else `check`, in the `Makefile` of its folder; `test-<id>`, `<id>-test`, `check-<id>` or `<id>-check` in the root one; else
what llm-gate would take as the checks of that folder ([CASCADE.md](CASCADE.md) §1), and for Flutter and Dart `flutter test` or `dart test`. When the generator changed something
there, they run again at the end of `setup`, in `accept` and at the end. Green before and red after fails the stage. In `setup` this waits
when an approved patch changes that service, because the builders may still mend it; in `accept` the next ladder gets the output first. Each command may take `new.neighbour_test_s` (§6, 600 seconds): raise it when a cold
build, of Rust for example, needs longer. `--resume` takes the new value for the tests that were green before. A service with a
`.llm-gate/checks.yaml` in its folder has the limits of that file instead. A command runs only when your rules
or `--allow` permit it. Where there is no such command, no rule, or it was red before, a notice names the generator, the service and
the reason, and says that its tests were not run. Tests that are already among the project's checks are not run twice.

At the end llm-gate prints for each such service the whole `llm-gate code` command that makes its tests fit the new generated code, for after the
merge (`follow_ups` in the JSON). The builders of `add` never write there by themselves. The plan says beforehand that this is likely. To have it in
the same run, offer the test files as a change under `patches`.

**When the cause is elsewhere.** A service that is red after the build may need a change in a file that nobody in the run may write. Then agents
would only burn time. So:

* When the output of a red check names its places (`--> file:line` of rustc, `file:line:` and `file(line,column): error` of compilers and type checkers, the file of a
  failed test) and each of them is closed, no agent is asked. Open is the module's folder, the files of approved patches and what a generator of the run owns.
  One name that is not found in the project, and llm-gate says nothing and asks the agents. A service's own try names with a failed test only where it was seen,
  so that alone does not stop the run.
* The agents that mend are told what is open. One that finds the cause elsewhere ends its answer with `NOT OPEN: <file> — <what has to change>`. When the
  file exists and is really closed, the mending ends after that round.
* The ladder for a red service is short in any case: `new.service_repair_s` (§6).

The message then names the check and the files, and has the entry for `patches`, the generator that would do instead (`owns_files`), and the
command to go on with. What a worker said may be wrong; read it before you say yes to the patch.
When one of the files is one that llm-gate opens for nobody (`acceptance/`, a CI file, what decides how things are built or checked, what your rules or
`.llm-gate/protected.yaml` keep), llm-gate proposes no entry: the message names the files and the reason, and the rest is yours.

**Every approved patch is in the plan.** A plan of the builders that leaves one out goes back once with the missing ones named; then llm-gate adds
a task for each itself, and a notice says so. The tests of a service that an approved patch opens are among the commands the agents are told, when your
rules allow them.

The project's checks run after `judge`, for every task of `build`, in `accept` and at the
end. When one goes red, the run fails.

### The judge of a module

A small local model that has to write a whole judge writes too much of it. So llm-gate writes what it
can know, and a model writes one short test file for each feature.

**What llm-gate writes**, without a model, when a template fits what is installed for the module:

* the makefile: `check` (which runs `smoke`, `unit`, and `format-check` and `lint` where the setup
  installed a tool for them; in Python also mypy when it is installed, but not for a Django app; with a `package.json` also its own
  scripts `lint`, `typecheck` (or `type-check`, `check-types`) and `build`), `smoke`, `unit`, `acceptance` and, with a formatter, `format`.
  `make -f acceptance/<id>.mk acceptance ONLY=FILE` runs one file, and a name that is not there is an error. For Python the runner is
  loaded before the project's folders can be imported from, and files such as `pytest.py` are refused in the module's folder (§4);
* the settings of the test runner. For vitest they start from the module's own `vitest.config.*` or `vite.config.*`, as it is when the
  tests run: its environment (jsdom), plugins and aliases. Its setup files (`setupFiles`, `globalSetup`) and every other setting that
  names code to run before a test are left out, so that no builder can change what an acceptance test sees; the module's own unit tests
  still load them. The matchers of `@testing-library/jest-dom` are there when it is installed. A plugin or the configuration file itself
  is still code of the module. Tests may import the module's files and its installed packages;
* a smoke test that only loads or builds the module. The gate (§4) wants one
  smoke test that passes. That the module starts and answers is for the builders' unit tests to show;
* when the setup left no source file: the smallest program, which ends with an error ("not built yet").

| Module | Runner | The file of the feature `f1` |
|---|---|---|
| an app of a Django project (`inside`, or a `stack` that is Django below a `manage.py`), or one with its own `manage.py`; Django in a `.venv` (below) | `manage.py test` | `test_f1.py` |
| other Python with pytest in a `.venv` (below) | pytest | `test_f1.py` |
| `package.json`, vitest installed | vitest | `accept_f1.ts` |
| `package.json`, none of vitest, jest, mocha or Playwright | `node --test` | `accept_f1.mjs` |
| `go.mod`, not a library | `go test`, each file alone | `f1_test.go` |
| `Cargo.toml`, not a library | `cargo test`, each file alone | `tests/test_f1.rs` |

**Which `.venv` counts.** The one in the module's folder, then those of the folders above it, up to the root of
the project: the first that has the runner. For a Django app it is looked for from the folder of `manage.py`
upwards. Only folders named `.venv` are seen, because only those are linked into the worktree. A folder counts as
Python when it has a source file, a `.venv` or a manifest; when it is still empty, the `stack` of the
specification decides.

**Scripts of `package.json`** count only when the first program they name is installed in the module's `node_modules` (or is `node`), so
nothing is fetched, and never with `--fix` or `--write`. `npm run a && …` is therefore not taken. A script that is red before
anything is built is left out of `check`, and a notice says so: no builder could be judged by it.

The project's own test run does not collect these files. No agent can change the makefile. A builder that
needs another one can only say so. A makefile that is there already and does not begin with
llm-gate's own first line stays as it is, and the judge goes on as under "No template" below.

**One task for each feature.** Its worker gets this feature, the module in a few lines, how a test reaches it, a
short example, and what is there (§4). Of what it changes, llm-gate takes that one file. A module that uses a
service may get one more task, for the live test (below). A contract that the module provides is written before. The file must keep
these rules, which llm-gate checks before it runs it:

* at most `new.judge_test_lines` lines and `new.judge_tests` tests, each with the feature's id in its name;
* no `skip`, `xfail`, `only` or `todo`; no test that catches an exception; in Python no helper that catches all of them;
* no runner of its own (`main`, `exit`, `if __name__`);
* in Python no import of what is not installed (the worker is told what is), no `sys.path`, and never the code of
  another service: an acceptance test talks to a service over its interface;
* no address but this machine's and the reserved example names;
* in JavaScript and TypeScript no stand-in for `fetch` that answers every address alike (§4);
* there, too, nothing that takes a part out of the page to look at it (`x.remove()`, `holder.appendChild(x)`): the page has lost that
  part then. A copy (`x.cloneNode(true)`) and what the test made itself may be changed, to read what is left;
* there, too, no event on such a copy (`fireEvent.change(copy.querySelector("select"), …)`, `user.click(…)`, `x.click()`): the page never hears of it, so no program can
  pass. A control is followed through the variables and helpers of the file. A correction by the judge of §4 with this fault, or the one before, is thrown away;
* in a page test no query of the whole page that another feature can break: one for exactly one element (`screen.getBy…`, `findBy…`, `queryBy…`) that looks for data of
  the test (a name that its stand-in answers), for one common word (`/add/i`), for a role without a name or for the value of a variable, and one that wants a common word nowhere
  (`screen.queryAllByText(/overdue/i).length` is 0), or a kind of control (`document.querySelectorAll('input[type="checkbox"]')`). The writer is told to look inside the form, row or part (`within(part).findBy…`), or to ask for at least one. That sends the
  file back once. If it still has such queries then, it is taken with a notice, for a feature without a test is worse. A correction or a rewrite may not bring new ones.

In TypeScript, when the module has a `tsconfig.json`, its own compiler reads the test too. A value of a wrong type sends the file back like an error
of syntax, with the compiler's reason; what is only not built yet does not. The writer may run the same check, `make -f acceptance/<id>.mk types`, and exactly
these words: with anything behind them it is refused. When a test would be good but for its types after it went back, it goes back one more time.
A test with a wrong type is never taken. A Python test must compile. There is one file for each feature: another test
file in that folder, for something that the specification does not list, is taken out with a notice.

Then it must run and fail, by itself. An import of what is not built yet (`from reviews.models import Review`)
is a good reason to fail *inside* a test. At the top of a Python file it stops the whole file and no test runs, so
the file goes back with exactly that reason, and so it does from `setUpTestData` or `setUpClass`. This is the same for pytest and Django. A file that cannot be loaded, one whose tests all pass, and in Python a
test that fails by a mistake of its own (`NameError`, an attribute that a `str` or a `CompletedProcess` does not have)
are not taken. With vitest such a mistake is a test file that cannot be read, or a `TypeError`, `ReferenceError` or `SyntaxError` thrown by a line of the
test file itself (`x.map is not a function` on a list of the DOM). An error that begins in the module's code is none, nor is a function
that the module does not have yet, or an answer that is no JSON. What is wrong goes back **once** (wrong types alone, and a page test that uses its kit wrongly, §4: twice), with the exact reason. When it is then still too long, by a quarter
of `new.judge_test_lines` at most, and all else is good, it is taken with a notice (*… has 123 lines; 120 asked*). Else the file is dropped, with a notice
that says where a copy is. The gate (§4) decides about all of it as before, and a feature without a
test fails it (in `new` only after the others are built, §4). There is no further round here: `--resume` keeps each file that is good and
writes only the others. Progress is said for each feature, with the reason of the failure (`judge: feature f1 … test
written, fails as it should (reviews.models is not built yet)`), and a dropped file with the reason why.

**A second look.** That a test fails now does not show that a correct program could pass it. So when a test is good so far, another
call of a local model (the deep one when it is served, else the fast one) gets the specification of this one feature, the contracts and
the test, and no tools (none is offered to it). For each assertion it must quote the sentence that demands it, or say that there is none, and it lists what in the test
contradicts itself. llm-gate checks that the quoted sentence is in the specification and the assertion in the test. What is
found goes back to the writer once, and once more when a contradiction is still there (§4). The new test must hold all the rules above, and may not lose more assertions than were in question;
else the first one stays, and the second request says why. What is still found then is a notice (*… may ask for more than the specification says; read it*), and the test
stays, because the reviewer can be wrong too. It never changes a test itself. An answer that is no review, or that is not there when its time is over, is a notice and stops nothing. `new.judge_review: false`
turns this off; `new.judge_review_s` is its time for each test. The live test is not reviewed, nor the tests of a module without a template.

**The live test is more evidence, not a condition.** It is asked for only when llm-gate can read in the
project how each used service starts, on a port of the test's choice, and that what it needs is installed. Nothing
is started to find out. It looks for, in this order:

* a make target that takes the port from `PORT`: `run`, `start`, `serve` or `dev` in the service's own `Makefile`, or with its
  id in the root one (`run-api`, `api-run`; without the id when it is the only service);
* in `package.json` a script `start`, `serve` or `dev` of Vite, Next.js or Astro, or one whose code reads `process.env.PORT`;
* in Python the only file that is a program and reads `PORT`, or the only one with `x = FastAPI(`, `Starlette(` or `Flask(`.

The packages of `pyproject.toml` (or `requirements.txt`) and those that this file imports must be in the `.venv` of the service or
of the project, those of `package.json` in `node_modules`. For a make target only the packages of the manifest are
looked at. When something is missing, a notice says so (*no live test for f1: llm-gate does not know how to
start api here (…)*) and the stage goes on. Otherwise the worker gets the command, the port and a
whole example that starts and stops the service. A test in which the service does not answer is not taken.
A live test that is still not good after it went back once is dropped with a notice; when the time of the stage is used up, none is
written. Neither fails the stage: the feature's own test is what the gate asks for. Go, Rust and Django modules get no live test.

**Folders that the setup made.** The program that the tests start is the package that is there
(`shopctl/` or `src/shopctl/`), else a `main.py`. When the setup left no source file, the package
gets the name of the project in `pyproject.toml`, else the module's id. When `uv init shopctl` made a
project one folder below the module's, that folder counts.

**No template** (Flutter and Dart, jest, Python without pytest, libraries in Go and Rust, other languages): a model
writes the makefile (at most 60 lines are asked for) and the smoke tests, and then again one task follows for each
feature. The same rules hold, but llm-gate does not know the runner, so it cannot run one file alone. A test file that breaks
them, or that has a test whose name holds the id of no feature, goes back once and is then dropped; a makefile that is too long stays, with a notice. A live test that is missing is asked for once more. `new.judge_rounds` counts here.

`llm-gate new` uses the same templates and rules for each of its services (§4).

### An app of a Django project

A Django app usually lives in the project's folder and is no service of its own. Say so with `inside`, the id of
the existing service:

```yaml
module: {id: reviews, path: backend/reviews, inside: backend, kind: backend, stack: "Python, Django", role: keeps reviews}
patches:
- {id: p1, service: backend, files: [backend/config/settings.py], change: add reviews to INSTALLED_APPS,
   reason: Django finds the app only then, installs_app: true}
- {id: p2, service: backend, files: [backend/config/urls.py], change: include reviews.urls under /reviews/,
   reason: its addresses}
```

Without `inside`, a folder in an existing service is refused. With it, `path` must be in that service's folder and below a
`manage.py`, not in a program apart from it (a folder with its own `pyproject.toml`, `package.json`, …), not in `migrations/`, and
new or empty; other frameworks are refused, because llm-gate knows no way to judge a part of them alone. Nothing else is
opened: agents write in `backend/reviews/` and in the files of approved patches only, and a generator
cannot own a folder that holds the module. The project's own checks must stay green as always. When the
project has none at its root, those of the service count, run in its folder (`cwd` in
`.llm-gate/checks.yaml`, [CASCADE.md](CASCADE.md) §1) and under the same rules as at the root. The module gets no port.

**No setup command is needed.** When there is no source file, llm-gate writes the empty app: `__init__.py`, `apps.py` and
`migrations/__init__.py`. Each folder of `path` below `manage.py` must have a name that Python can import (`product_reviews`, not `product-reviews`).

**`INSTALLED_APPS`.** Django does not find the models of an app that is not in this list. Builders make the
approved patches, but they come after the judge. So one patch may have `installs_app: true`. Its `files` is then exactly the
one settings file with the list. When you are asked about it, you read what follows from your yes: *llm-gate itself adds
"reviews" to INSTALLED_APPS in backend/config/settings.py before the tests are written*. That line is in the commit of `judge`, so
tests, builders and the project's checks all see it. Nothing else in the file changes. The words of
`change` decide nothing: without `installs_app`, or without your yes, llm-gate writes nothing, and a notice says that the app
is not in the list.

llm-gate changes only a list that is plain: `INSTALLED_APPS = [...]` with names in quotes, assigned once, at the top level, and
not used in another place of the file. With `+=`, a second assignment, `if`, a list made of other lists, or
`from … import *` behind it, it says that this cannot be done safely and leaves the line to the builders. The tests then fail
for that reason too, until they are built.

The other patches, and the rest of this one, are the builders' work, because they usually need code that is not there
yet (`include("reviews.urls")`). A yes that you take back before `judge` is finished takes the line back. When you change this
patch later, `--resume` says that you have to start again.

**The tests** run with `manage.py test`, in the project's own settings. It needs nothing beside Django, and a
project that has pytest-django is judged in the same way. `manage.py` is the one in the module's folder or the nearest above it.
A project may have a launcher of the same name one folder below that, because it closes the plain one to agents. The tests then start
with the one that a check in `.llm-gate/checks.yaml` calls (`python tools/manage.py test`), else with `scripts/manage.py` when it is there.
Only the script is taken from that check, not its options or variables.
A module beside the Django project, such as a program that calls its API, is no app of it and gets the template of
its own runner.

**The test database.** Django makes an empty database beside the real one and deletes it afterwards. It is called
`test_` and the name of the real one, or what `DATABASES[…]["TEST"]["NAME"]` says; with SQLite it is in memory unless that is set. The tests run
with `--noinput`: **a database of that name that is there already is deleted without a question.** So:

* before any test, each target of the makefile asks Django for these names. When one is the `NAME` of any database in the settings, nothing runs,
  and it says which setting to change. The same when the name cannot be found out and `TEST.NAME` is set;
* llm-gate knows only the databases in the settings. When another program has a database `test_shop` on the same server,
  give `TEST.NAME` a name that nobody uses. A `TEST_RUNNER` of your own may choose other names;
* do not run the project's tests on the same server at the same time.

A run that is killed can leave its test database there. The next run deletes it, because of `--noinput`.

Before any model starts, llm-gate runs the smoke test: the project loads with the empty app in it, and the
test database answers. When it does not, the stage ends at once and says what Django said. llm-gate never writes
settings for the tests. An error of the database in one feature's test only sends that file back.

### Commands that own folders

Some frameworks generate code outside the new module: a scaffold also writes a shared package
beside it, or a `generate` command rewrites whole folders whenever a model changes. A patch is
the wrong tool for that: the files are many, nobody knows their names in advance, and a model
must not write them. Such a command goes under `generators`:

| Key | |
|---|---|
| `id` | a short name; default `g1`, `g2`, … |
| `command` | needed; a script of yours, `sh tools/gen.sh` ("What the command may be", below), without shell operators (`&&`, `;`, a pipe, `>`). Invisible characters are refused, and several spaces become one, also between quotes: what you are shown is what runs |
| `cwd` | where it runs, inside the project; default `.`. The script is named from the project's root all the same |
| `owns` | the folders that it alone writes, relative to the project. `front/generated` and `front/generated/**` mean the same; other globs are refused |
| `owns_files` | single files that it alone writes, for a generated file that lies among others: `[front/core/src/bridge.rs]`. One of `owns` and `owns_files` is needed |
| `scratch` | folders for its build output, for a command that compiles something: `[front/target]`. See "Build output", below |
| `check` | a command of the same form that exits 0 when these folders are current |
| `when` | any of `before_setup` (in the setup stage, ahead of the setup commands: a scaffold that they install into), `setup` (after them) and `after_build` (after every build round). Default: `[setup, after_build]` |
| `network` | `true` = with the network after the build and for `check` as well; `database` = never the network, in no stage, but the sockets of the database servers of this computer ("A generator that needs a database", below); default `false` |
| `why` | for you |

**Several commands** run in the order of the list. A step that needs two commands is two generators, also in the same service: one that writes a folder of
bindings, and after it one that writes the file which joins them. They only may not own the same place. List both: a second command that
the project's script does not run leaves its file behind, and the service does not compile any more.

**Build output.** Without `scratch` a build folder is a write outside the generator's places, and all that it did is thrown away. A
`scratch` folder is one that git ignores and tracks nothing in. It may not overlap an owned place or what the agents of this run write (the
module's folder too, where a generator may write anyway), go through a link, or be closed by your rules or `.llm-gate/protected.yaml`. What the
command leaves there is in no commit, is not looked at and is not taken back, also when the command fails, so its next run finds it.
The question names these folders, and a yes covers them.

**A lock file that was rewritten** (`Cargo.lock`, `package-lock.json`, …) is a write outside its places too, and a generator may not own one. Let
the script run the tool locked, and update the lock file by hand before the run.

**Your word.** You are asked about each one, apart from the setup commands and the patches, with
its command, its check, its folders and its single files. A command, check, folder or file with a letter beyond ASCII is shown a
second time with its codes (`\u043e`): letters of two alphabets can look the same. The question says
when code that agents wrote may run (below), which recipe proposed the command or something like
it, and which recipes of strangers the model had read that wrote the plan ([RECIPES.md](RECIPES.md)). When a folder holds files that git tracks and that do not look
generated, the question says how many and names up to five: they may be overwritten. A file looks
generated when `.gitattributes` gives it `linguist-generated`, or when its first three lines have
the word "generated" and either "do not edit" or "by". A folder with files that look like tests
(`tests/`, `test_*.py`, `*.spec.ts`, …) gets a warning too, and so does a single file whose name looks like a test or a script
(`*.sh`, `*.py`, `bin/`, `scripts/`, …), also when it is not there yet. An `approved` in a file counts for nothing.
A "no" leaves the generator out, and the run goes on without it. With nobody to ask and no
`--allow-generators`, the run fails at the first stage that needs one and names it; `--resume` asks
again.

**Your word** on a patch or a generator is kept beside the branch, yes and no, with the day and what you
said it to. A resumed run writes each answer down at once, so it counts also when you leave at the next question. It keeps your word for the very same
thing, and compares each patch and generator with the last one that had its id. This is what `--resume` does:

| Your last word | The entry now | No option | Its id in `--allow-patches` or `--allow-generators` |
|---|---|---|---|
| yes | the same | it holds (but see `new.setup.pass_env`, below) | the same |
| no | the same | it holds: the run goes on without it | you are asked again, and told when you said no |
| nobody was asked | the same | you are asked; with nobody to ask, the run goes on without a patch and stops for a generator | a yes |
| any | changed | you are asked, and see the old and the new | the same: the option is no yes |
| – | a new id | you are asked | a yes |

* With nobody to ask, every "you are asked" of this table stops the run before any stage, with exit code 2.
  Only the third row has another case.
* `all` with `--resume` is an error: name the ids.
* What you refused stays refused, under a new id, with other reasons, and when it comes back after another
  entry had its id. Only what it does counts: of a patch `service`, `files`, `change` and `installs_app`, of a generator everything
  but `id` and `why`. A yes holds for the whole text.
* A generator that you approve in a conversation and that cannot run here (its program is missing) is left out
  of the run. Your yes is kept, and the result says `cannot run` and why in `problem`. The next `--resume` runs it
  when it can; when no stage is left for it, take it out of the specification.
* A setup command is approved together with its folder. `--allow-setup` with `--resume` is a yes to
  nothing new: a command that you did not approve in this folder is asked about, or stops the run. A command that you leave out
  is taken out of the specification; when it comes back, you are asked again.
* When the state of a run is damaged, so that a word may be lost, the run stops: start again without `--resume`.
* A run of an older llm-gate kept less. Its `refused` counts as your no, and its setup commands, kept
  without their folders, are asked about again.

What you answer in a conversation holds for the whole run, against every option: an option counts for the first questions only,
not for what you edit afterwards. So the command that is printed for going on
repeats none of them; it has only the ids of entries that llm-gate has just proposed itself.

What the old command of a changed generator did does not count for the new one: it has to run. When you refuse, change or remove one that has written already, its
commits are undone by a commit *takes back generated by ID*. When those files were changed since, the
run stops and says so. A changed generator that no remaining stage would run is an error.

**What cannot be owned:** the project itself, a folder that is or holds the new module (name the
generated folders *in* it), a folder of another generator, `acceptance/`, anything in or with a `.git` or `.llm-gate`,
anything in a `.venv`, `venv`, `node_modules`, `.github`, `.circleci`, `.husky` or `.githooks`, a folder that holds one of the
last two or is, holds or is in the one of `core.hooksPath`, a folder with a `.env*` file or another
file for secrets in it (also one that your permission rules close to reading), a path through a link,
a file under `owns`, the folder of an approved or refused patch's file, and the script of any generator's command or check, or
a folder that holds it. A **single file** has the same limits, and it may not be a file that a
patch names, the module's `README.md`, one that your rules or `.llm-gate/protected.yaml` close to writing, one in another repository, nor one that decides
what is built, checked, installed, loaded or told to agents. llm-gate knows these by their names: makefiles and other build files, manifests (`package.json`,
`Cargo.toml`, `requirements*.txt`, …), lock files, the settings of test runners, type checkers and linters (`vitest.config.*`, `tsconfig*.json`, `conftest.py`, …),
CI files, container files, `AGENTS.md` and `CLAUDE.md` in any folder, names that Python would load in place of a package
(`sitecustomize.py`, `pytest.py`, …), and every hidden file or file in a hidden folder. Upper and lower case and look-alike forms of a letter (a
fullwidth `M`) are the same here. A file with a name that is not on the list may steer something as well: read the names. The
command may leave the file out or replace it, by a plain file only: no link, no folder, and no change of who may execute it.

**What the command may be.** `command` and `check` have one form, and everything else is refused:

```
INTERPRETER FILE [ARG…]        sh tools/gen.sh     python3 tools/gen.py shop
./FILE [ARG…]                  ./tools/gen --all
```

* `INTERPRETER` is `sh`, `bash`, `python`, `python3` or `node`: the bare name, and no option before the file. No `VAR=value`, no
  other program (`npx`, `make`, `dart`, `go`, `env`, …), no `python -m`, no `sh -c`. `python` is the system's Python there, without
  the packages of your project; a script can call `.venv/bin/python` (for `manage.py makemigrations`, say).
* `FILE` is code that you have already: a plain file, no link, that git tracks at the commit which the run begins with, outside
  everything that agents of this run may write (the new module's folder, `acceptance/ID/`, `acceptance/ID.mk`, a contract that the module
  provides, the files of patches, approved or not). It is named **from the root of the project, not from `cwd`**, and llm-gate starts the copy
  in the worktree by its whole path: `cwd` never changes which file runs. For `./FILE` it must be executable in git.
* `ARG` is for your script. llm-gate does not read it; `$NAME` and `*` work, `$(…)` and shell operators do not.
* `cwd` may be any folder of the project that is no link, also the new module's.

For everything else write a script, commit it, and name the script. `npx openapi-typescript contracts/a.yaml -o front/api.ts` becomes the
line in `tools/gen.sh`, and the command is `sh tools/gen.sh`. A run keeps the commit that it began with, so a script that you
commit later needs a new run, not `--resume`. The reason for the rule: there is no end to the ways in which a command line can start a file that an agent wrote.

Right before every run llm-gate compares the script with that commit. When it is another one, the stage fails (*the generator's
script was changed*) and nothing runs. A file that git changes when it checks it out (line ends, LFS) counts as changed.

**llm-gate does not look inside the script.** What it imports, calls or reads is your word: a script that runs `dart run build_runner build` in the
module runs what the module declares, and agents wrote that. The question says so for each generator that runs after the build or has a
`check`, and for one whose `cwd` or arguments name a place where agents write.

The script has no git repository in its sandbox, so `git ls-files` and the like fail there ([LADDER.md](LADDER.md) §13, *Without git*).

A model that drafts the plan may only propose such scripts that are there. Another line goes back to it once; then it is left out, and a
notice gives you the line for your script.

**How it runs.** As a setup command does (§4: the sandbox, your deny rules, `new.setup.timeout_s`), and it can read the packages
that the project has installed (`.venv`, `node_modules`) and the folders of `.llm-gate/links.yaml`. In the setup stage it has the network, as setup
commands do. After the build it has none unless you approved `network: true`. With
`new.setup.sandbox: false` it has all of your rights and the network, always.

**A generator that needs a database** (one that reads the tables, for example) gets `network: database`. It then
reaches the socket files of local PostgreSQL and MySQL servers, at the usual places that
[CONFIGURATION.md](CONFIGURATION.md) lists under `new.setup.database_sockets`, whatever that setting says, and never the network. This is what
runs with what:

| What runs | `network` | The network | The sockets of databases | The passed variables (`new.setup.pass_env`) |
|---|---|---|---|---|
| a setup command | (has no such key) | yes | only with `new.setup.database_sockets: true` | yes |
| a generator in the setup stage | `false` or `true` | yes | only with `new.setup.database_sockets: true` | yes |
| | `database` | no | yes | yes |
| a generator after the build | `false` | no | no | no |
| | `true` | yes | no | yes |
| | `database` | no | yes | yes |
| a `check` | `false` | no | no | no |
| | `true` | yes | no | yes |
| | `database` | no | yes | yes |

* **A database that listens only on TCP is not reachable**, also not on `localhost`. The usual container with a
  published port is one. The program has to be told the socket: for PostgreSQL the folder is the host (`PGHOST=/run/postgresql`).
* **"No network" does not mean that nothing gets out.** Many servers let you in at the socket without a password, as your
  user. A superuser of the database can start programs on the server, outside the sandbox and with its network. After the
  build this holds for code that agents wrote, when the generator or its `check` runs such code.
* **What a generator did in a database is not taken back**, also not when its run fails and its files are. It can read, change and
  delete whatever your user can there, not only the database of this project.
* The question names the sockets that are there now. The yes holds for those that are there when it runs.
* `--allow-generators all` does not approve such a generator, only its id does. A yes to `false` or `true` is none to `database`.
* `network: database` was never tried on a Mac.

**Variables of your shell** (`new.setup.pass_env: [PGUSER, PGPASSWORD]`, in your own configuration only;
[CONFIGURATION.md](CONFIGURATION.md) says which names and values are refused). The last column says what gets them.

* **The risk: your password reaches code that agents wrote** when a generator with `network: true` or `database`, or its
  `check`, runs after the build. With the network that code can send it away. The question says so for each such generator.
  Without network and database no command gets the variables after the build.
* A worker's command in the sandbox (`contained`, `open`) never gets them by this setting, nor does llm-gate's own run without the network
  (`make format`, `uv lock`). At the level `rules` the commands of the workers have the variables of your shell anyway, but for
  llm-gate's own keys, whether you name them here or not.
* The questions about setup commands and generators name the variables, never a value. The result and the plan have the names in
  `pass_env`. When you name more of them later, `--resume` asks again about every setup command, and about every generator that gets them; fewer ask nothing.
* In the output of these commands the values are replaced by `[REDACTED]`, of an address also its password alone. Not hidden are
  values of under four characters and those of names that only say where the database is and who asks: `PGUSER`, `PGHOST`, `PGHOSTADDR`,
  `PGPORT`, `PGDATABASE`, `PGSSLMODE`, `POSTGRES_` with `USER`, `HOST`, `PORT` or `DB`, `MYSQL_` with `USER`, `HOST`, `PORT`, `TCP_PORT` or
  `DATABASE`, and `DB_` with `USER`, `HOST`, `PORT` or `NAME`.
* A setup command or a generator that writes a hidden value of eight characters or more into a file fails the stage. The message names
  the file and the variable. llm-gate looks before git gets a copy and before any model reads the file: at every file that is new or changed and
  that git does not ignore, also at its name and at where a link leads. `add` then takes back what the commands did; `new` leaves the file, uncommitted,
  and `--resume` fails again until the value is out of it.
* The runs of the benchmark (`llm-gate-eval generate`) get none of these variables.
* **Limits.** A value in another form (base64, escaped, compressed, in pieces) is not found, neither in an output nor in a file. Files that git
  ignores (an installed package, a cache) and the package cache are not searched. When you take a variable out of the setting before `--resume`, its value
  is not looked for any more.
* A program that crashes may leave its variables in the crash records of your system. While a command runs, other programs of your own user can read
  the values in `/proc/PID/environ`. When a command is stopped by its time limit in the middle of printing a value, the first part of the value stays in the output.

**After the build it may run what agents wrote.** A generator that reads your models often imports them, and
with them the new module or a file of a patch. A `check` does the same. That code then runs inside the
generator, with its rights: it can decide what is written in the owned folders, and it can make the `check`
pass. So "only the command writes there" does not mean "no model has a say in it": read these folders in the
result as you read the module. What llm-gate does about it: no network (unless you approved `network: true`), the package cache and
`new.setup.writable_dirs` can only be read (a cache for this run alone is in `/tmp`), and nothing outside the owned folders
and the module changes. A tool that must write in the package cache to start fails after the build; use `when: [setup]` for it.
A package manager is told that it is offline, so one that needs a package which is not in the cache fails at once.

**Afterwards llm-gate looks where it wrote.** It lists every file of the worktree before and after, with kind, mode,
size and times, also what git ignores, Python caches and the folders of submodules. Changes in
the generator's folders and in the module's folder become a commit of their own (*generated by ID*). One change
anywhere else fails the stage: a cache that the tool leaves beside its sources (`.cache/`, `__pycache__/`) as well, so
send that to `/tmp`. So do a run that fails, a file that cannot be read, a file for secrets, and a file
in which a value of your `.env` files or something shaped like a key or token is new. All that this run did is then
taken back, byte for byte: from git, or for ignored files from a copy made before (64 MB in all). A larger
ignored file is not copied. When it was changed, the error names it, and `--resume` waits until you deleted it. Ignored files *in* the
module's and the owned folders are not copied either; a notice names those that could not be put back.
A `check` is treated in the same way, but what it writes elsewhere is only taken back and fails nothing.

When a run is killed in the middle, `--resume` first puts everything back as it was before the
command, says so, and takes over nothing of it, also not what you changed in the worktree since (but for the
specification). In the setup stage each generator runs once, also when the stage is resumed.

**No agent writes there.** Judge and builders read these folders. A write is refused, and a change made
through a command is thrown away with the name of the generator that has to make it. A build round is one ladder: the generators
run when it has ended and before the final checks, so tasks of one build round do not see what
follows from each other's changes. (In a plain `llm-gate code --ladder` they do, by a file of the project, `.llm-gate/generators.yaml`: [LADDER.md](LADDER.md) §13.) What is missing then is the work of the next round (`new.accept_repairs`). At the end, before and after the
documentation, each `check` must exit 0; what it says goes to the builders, who can only change the module.

**The limit: llm-gate checks *where* a generator wrote, not *what* it wrote.** Approving one means that you
trust that command, and what it reads and runs, with these folders. What git ignores in an owned folder is
not committed; a notice names it. The agents do not see it either, so do not let git ignore an owned folder.

A recipe can propose a generator ([RECIPES.md](RECIPES.md)). It is shown with the recipe's name and runs only when it is in
the specification and you say yes. `--plan-only` lists them under `generators` (with `status`,
`warning` and `problems`) and `proposals` (with `planned_as`, the one of the plan that is the same, and `similar_to`, those with the
same script or line or a common folder; `advice` is the line for a script when the proposal is none). `llm-gate new` has no `generators`: there setup
commands may write anywhere in the project.

**After the merge.** The packages of the module are installed in the worktree of the run only. The branch does not bring them, and llm-gate
installs nothing in your folder. So a notice says what to run (*after the merge run: …*). The command comes from the lock files in the
module's folder (`npm ci`, `uv sync --locked`, …), or is the setup's own when that only installed what was written down. The section in the `Makefile` gets it as `install-<id>`, and a target `install` that
is there runs it too. Until then `check-<id>` stops with one line that says so.

**The README of the project.** When there is no `README*` at the root, llm-gate writes a short `README.md` without a model: the targets of the `Makefile` for
installing, the database, tests and running (by their names; what they do is not described), and the parts of the project with the
README of each. It is held against what is there like any document. One that is there only gets its section.

**Who wrote a file.** Agents copy the first lines of other files. In the first five lines of a file that agents wrote in the module's folder llm-gate takes out a line
of the unbroken comment at the very top (a `#!` line may stand above it) that says *written* (created, made) *by hand*, *manually* or *by a person*; and one that says *created* (written,
scaffolded, bootstrapped) *by* or *with* something, when another file of the project has the same line. A notice names the
file and the line. Lines that the setup left there stay, and so do lines with "generated by", because a tool that a builder ran may have written the file. So do the first and the last line of a longer comment.
A line that speaks of a copyright, a licence, a permission or a credit ("based on", "adapted from", "thanks to"), of generated code, or to a tool (`coding:`, `type:`, `eslint`, `noqa`, `pragma`, `lint`) always stays, and so
does one below the first code or in a string; when it may be untrue, a notice names it, and you decide.
A document that the agent of `docs` wrote anew (at most half of the old lines are left) keeps no such line of the old one either, nor a sentence
at its top like *This app was created by …*.

**Shared files** are changed by llm-gate itself, not by a model, one marked section each
(`>>> llm-gate add: <id> >>>`), and the rest of the file stays byte for byte: the
`Makefile` (its `check`, else `test`, runs the module too, and its `install` installs it), `.env.example`, `README.md`,
`AGENTS.md` and `.llm-gate/checks.yaml`. A compose file is changed only by a patch you
approved.

**Stable marks.** Your own tools may look for these lines; they stay as they are, each alone on its line. `<id>` is the id of the module.

| Where | Line |
|---|---|
| start and end of a section in the `Makefile`, the example environment file and `.llm-gate/checks.yaml` | `# >>> llm-gate add: <id> >>>` and `# <<< llm-gate add: <id> <<<` |
| the same in `README.md` and `AGENTS.md` | `<!-- >>> llm-gate add: <id> >>> -->` and `<!-- <<< llm-gate add: <id> <<< -->` |
| above the rules added to a list in `.llm-gate/permissions.yaml`, indented as they are | `# llm-gate add: the checks of the module <id>` |

What stands between the marks is not promised. A `checks.yaml` that llm-gate creates or has to write anew has no marks.

**Secrets and clients.** Whoever has a web or mobile app can read all of it. So for these
kinds only keys marked `public` may be in the module. After `judge`, `build` and `accept` the
module's files are searched for the values of the secret keys of your real environment files
(read by code only, never shown to a model; values of eight characters or more), for an
environment file, and for a `pubspec.yaml` that bundles one. A hit fails the run and names
the key and the file, not the value. The module of any other kind is searched as well, after `build` and at
the end, for those values and for what has the form of a known key or token. Environment files are those named `.env*` or `*.env`
anywhere in the project, links included, but not in `.git`, `.venv`, `node_modules`, `vendor`,
`target` and the like, nor examples. Of an address with a password in it, the password alone is
searched for as well, whatever the key is called. A value that is as a whole a placeholder (`changeme`,
`your-secret-key`, `<…>`) is none.

**The result** is the branch. `--output json` prints what §6 lists, with `kind: "add"` and
besides `branch` (`name`, `base`, `commit`, `files`, `worktree`, `written`), `plan`, `patches`
(with `status`), `recipes_given` (those that the model which wrote the plan had read), `generators` (the keys above with `status` `approved`, `refused`, `not approved` or `cannot run`, and `problem`, why it cannot; `runs`, each
with `when`, `status`, `seconds`, `files` and `commit`; `files_changed`, the sum of the runs that are `ok`, not of those `taken back`; `current`, what its `check` said last, or null), `shared`, `permissions` (the rules for later runs, above: `file`, `written`, `rules`), `map`, `recipes`, `applied` and `follow_ups` (`service`, `command`). `--plan-only` prints `status:
"plan"` with `new`, `shared`, `patches`, `generators`, `proposals`, `setup`, `pass_env`, `toolchain`, `recipes`, `recipes_given`, `notices`, `plan`
and `map`. A failed run keeps its worktree for `--resume`; one that finished no stage leaves
nothing. `--apply` is `git merge --ff-only`; it does nothing when your tree or branch
changed, or when a file that git ignores is in the way.

**Limits**

* **Hardly run live.** The first live run on macOS, a Flutter app for a project with a FastAPI
  backend and a React page, got as far as `flutter create`, which failed in the sandbox (§4). It is
  otherwise tested with a scripted model and small Python projects.
* The checks run in a worktree, without files git ignores. A check that needs your
  `.env` is red there, and the run stops at `init`.
* A project installed into its own `.venv` (an editable install) tests the code of your working
  tree, not the patched one. A notice says so.
* Setups that must change a manifest or lock file at the root (npm, pnpm and uv workspaces)
  are refused, also of a generator.
* In a file of the module or of a generator, a key or token is found by its form for well-known kinds only
  (GitHub, AWS, a private key, …), and only when it is new in that file. What the judge writes is
  searched for your own values, not for forms: tests may hold made-up tokens.
* With `new.setup.sandbox: false` a generator has all of your rights, so it could also change
  llm-gate's own records of the run. The look afterwards then finds mistakes, not an attack.
* Generators were tested with small scripts, in bubblewrap; with no real framework and not on macOS.
* **The Django template was tried by hand with a real Django on SQLite only**, never with PostgreSQL or
  another server, and never with a live model. Its own tests use a small stand-in for `manage.py test`,
  written from the source of Django 5.2. A project with a `TEST_RUNNER` of its own may print other counts, which
  the gate then does not believe. mypy is not part of the `check` of a Django app. Nothing looks for a missing migration by itself: a test
  that uses the table of a model without one fails.
* The templates of the judge have run with small modules only, and the judge with a scripted model
  only. The rules for a test file are read from its text: they find what small models do by habit, not
  a test that means to deceive. A live test that starts the service in
  another way than the example can fail for that reason, and nobody notices before `accept`.
* That a test has `live` in its name does not prove that it starts the service. Read it.
* No emulator or device is started. A mobile module is tested on this machine only.
* A secret is not found when it is encoded, split or shorter than eight characters, when its key
  is not named like one, when it is in another kind of file (`config.yaml`, a key file, a secret
  store) or runs over several lines, or when the client's file has more than 2 MB. Of an environment file the first
  300 000 characters count, and of the project the first 20 000 folders; a notice says when
  that was not all.
* A project whose files pass a git filter (git-lfs, git-crypt) is refused.

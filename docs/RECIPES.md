<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
# Recipes: what a framework tells llm-gate

A recipe is a Markdown file that says how a stack wants to be started, tested and
used, and what goes wrong with it. `llm-gate new` and `llm-gate add`
([NEW-PROJECT.md](NEW-PROJECT.md)) give the ones that fit to the model that talks
with you, to the judge and to the builders.

**A recipe is advice, not a rule.** It is text for a model. It grants no permission,
approves no setup command and no generator, opens no protected file and runs no code. Keys such as
`approved` or `allow` mean nothing and are ignored.

```sh
llm-gate recipes                       # what would be read in this project, and from where
llm-gate recipes show flutter          # the text a model gets
llm-gate recipes check my-recipe.md    # is it well formed?
```

`-C DIR` names another project, `--output json` prints JSON. Exit codes: 0, 1 (no such
recipe, or a bad file), 2 (bad options).

## 1. The format

```markdown
---
name: acme-api
kind: backend
applies_when:
  files: ["acme.toml", "*/acme.toml"]
  dependencies: [acme]
  stack: [acme]
setup:
  - uv init --bare --no-workspace --name NAME
  - uv add acme
generators:
  - command: .venv/bin/acme generate
    owns: [contract/generated]
    why: the clients follow the models
test: .venv/bin/python -m pytest -q
testing:
  - "Start the app with `acme.testing.client()`; it needs no server."
topics:
  - "One database for each tenant, or one for all?"
traps:
  - "Handlers run in a thread: do not keep a connection in a global."
---
Put handlers in `handlers/`, one file for each resource. …
```

| Key | |
|---|---|
| `name` | needed; lower-case letters, digits, `-`, `_`, `.` |
| `kind` | needed; `backend`, `web`, `mobile`, `worker`, `cli` or `library` |
| `applies_when` | one hit is enough: `files` (globs of the project's files; `*` also matches `/`), `dependencies` (names in a manifest), `stack` (words in the described stack). Without it a recipe is never chosen |
| `setup` | commands to propose; you approve each one as always |
| `generators` | commands that own folders or single files, to propose for `llm-gate add`: a list of mappings with `command`, `owns` or `owns_files` and, when needed, `id`, `cwd`, `check`, `when`, `network`, `why`, `scratch` (folders for build output, which git ignores) ([NEW-PROJECT.md](NEW-PROJECT.md) §9). **It only proposes**: you see it with the recipe's name, and it runs only when it is in the specification and you say yes there. Five are the most. `network` is `true`, `false` or the word `database` (the sockets of local database servers and no network), never a path. An entry that a specification could not have makes the file no recipe; an `approved` is ignored. A specification takes only a script of the project (`sh tools/gen.sh`). Any other line, as in the example, is for the person: the plan says to commit a script with that line and to add it as a generator |
| `test` | the usual test command |
| `testing` | up to three sentences for the model that writes the acceptance tests, each cut at 400 characters: how a test starts or replaces a part of the framework. It gets those of the recipes whose `stack` has a word in the stack or the role of the module that is tested. The models that build do not get them. The writer of one feature's test gets nothing else of a recipe; only a test against a running service, and a judge that a model writes as a whole, have the whole text besides |
| `topics` | questions for the second round of the conversation |
| `traps` | what goes wrong, one sentence each. The most useful part |
| the text | how the framework wants to be used |

Needed besides are a text or `traps`. A file has at most 32 000 bytes; a model gets at
most 4000 characters of a recipe and four recipes at a time: the first of every kind in the order of the places below, then the second of every kind (without the shipped ones that step back, §2), so that one package with several recipes does not push out the only one of another kind. An SPDX comment may stand
before the first `---`.

## 2. Where they are found

The first place wins for a name, so a project can replace a shipped recipe. A broken file keeps its name
as well (the `name` in it when that can be read, else the name of the file): no recipe of a later place takes over, and `recipes` names both files.

1. `.llm-gate/recipes/*.md` in the project.
2. Its installed packages, read as plain files. Nothing is imported or run:
   * Python: `<package>/llm_gate_recipes/*.md` in the `site-packages` of a `.venv` in the
     project;
   * npm: `<package>/llm-gate/recipes/*.md` in a `node_modules`.
3. Your own: `~/.config/llm-gate/recipes/*.md` (beside `permissions.yaml`).
4. Those of llm-gate: `fastapi`, `django`, `django-orm-bridge`, `react-vite`, `flutter`,
   `go-service`, `library-cli`.

`django-orm-bridge` is for projects on [django-orm-bridge](https://pypi.org/project/django-orm-bridge/) 0.6:
Django owns the schema, and a Rust service and React or Flutter fronts are generated from it. It is chosen
only when the stack or a manifest names the bridge, and comes before `django`, `react-vite` and `flutter`, which are
read beside it. It drives the bridge's own commands.

A shipped recipe also **steps back** for one of the first two places with another name, when both have the same `kind` and fit the
same stack: both have a word of `stack` in the stack of the module, or both fit the project and share a name under `stack` or
`dependencies`. So the recipes of a framework that builds on Django are not pushed out by llm-gate's own `django`, and in a
project with a FastAPI service besides `fastapi` stays. Name the common framework (`stack: [django]`) for that. Your own recipes (3) replace a shipped one by its name only.

`llm-gate new` starts without a project, so it reads 3 and 4 only.

The first two may be written by somebody you do not know. Their text goes to a model as
text from the internet does: control characters and look-alike marks are made harmless, it
stands between marks that it cannot forge, and the model is told whose words they are.
**That lowers the risk that a model obeys a hostile recipe; it does not remove it.** What
holds in any case are the permission rules, your approval of setup commands, generators and patches,
and the protected files. A `topics` entry of such a recipe is shown to you with the name of the
recipe. llm-gate's own words to a model call it "topic 1 of the recipe acme-api", and the
specification says only that a topic of that recipe was not discussed. A model that has read
the title may still repeat it, so read the specification.

A link that leads out of its place is not read. That goes for a whole `.venv` or `node_modules`
as well: when it is a link that leaves the project, its recipes are not read, and `recipes`
says so. The one exception is a git worktree whose folder links to that of the main checkout.
A front matter with YAML aliases (`*name`) is refused.

A command that such a recipe suggested can get into a plan in other words. So before you approve a
generator you see which recipe proposed it, proposed something similar (the same script or line, or a common
folder) or names it in its text, and which recipes of the first two places the model that wrote the plan had
read. With `--spec FILE` llm-gate cannot know who wrote the file; it says so when such recipes fit the project.

The result of a
run lists the recipes it used, with source and path, under `recipes`.

## 3. For authors of a framework

* Ship the file as package data (`acme/llm_gate_recipes/acme-api.md`). Installing your
  package is then enough for `llm-gate add`.
* Write what a good developer gets wrong the first time. A model knows the rest.
* One recipe for each kind of part. A framework with a client library ships two.
* Commands must run without prompts, leave a lock file and stay in the new folder. One that writes
  elsewhere is a generator, started by a script that the project has committed: ship such a script in your template, name every folder it writes, and give your generated files a first line such as
  `Code generated by acme. DO NOT EDIT.`
* A recipe cannot put a module into the folder of an existing service; only the specification can, with
  `inside`, and only for an app of a Django project ([NEW-PROJECT.md](NEW-PROJECT.md) §9). If your framework is built on
  Django, say in the text when a module is such an app.
* If your framework has a running service that modules change, give its `Makefile` a target `e2e` or `smoke` that starts it and
  asks it something. `llm-gate add` runs it before and after the build ([NEW-PROJECT.md](NEW-PROJECT.md) §9).
* In a template with a `package.json`, name the scripts `lint`, `typecheck` and `build`, and let them be green in the empty
  project: then they are part of the module's check.
* Run `llm-gate recipes check` on it in your tests.

## 4. Limits

* Packages of Go, Rust, Dart, Ruby and PHP are not searched, nor a Python environment
  that is not a `.venv` in the project.
* A recipe can name generated files and checks, but not enforce them: it writes neither `.llm-gate/protected.yaml`
  nor `.llm-gate/checks.yaml`. For `django-orm-bridge` the bridge's own `generate --check` finds a generated file that was
  changed by hand, once it is part of the project's checks.
* How much recipes improve a result has not been measured.

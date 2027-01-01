<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
---
name: django-orm-bridge
kind: backend
applies_when:
  dependencies: [django-orm-bridge, django_orm_bridge]
  stack: [django-orm-bridge, django_orm_bridge, django orm bridge, orm_bridge]
setup:
  - uv init --bare --no-workspace --name NAME --python ">=3.13"
  - uv add "django-orm-bridge>=0.6,<0.7" "psycopg[binary]"
  - uv add --dev ruff
  - uv run --no-sync django-admin startproject config .
test: .venv/bin/python manage.py test
topics:
  - "Which fronts: a web page (React), a phone app (Flutter, Android and iOS only), both or none?"
  - "Which PostgreSQL may development and tests use? The bridge takes no other database."
traps:
  - "Generated, read-only: in models_rs `src/generated/`, `src/lib.rs`, `src/remote.rs`, `src/schema_version.rs`, `tests/{serde,smoke,parity,patterns}.rs`; `src/generated/` of front/provider and front/web; `lib/generated/` of front/mobile. Mend the Django model and generate again; `src/custom/` is yours."
  - "Order after a model change: makemigrations, migrate, generate for rust and for each front. `generate` does not notice a missing migration."
  - "A refusal (`orm_bridge.E001`, or `CommandError: FILE:LINE: …`): rewrite the member as it says, or mark it `@shared(rust=\"native\")` and write it in `src/custom/APP/MODEL.rs`. Never approximate or drop the decorator; quote the exact text in your final reply. Writes inside a `@shared` member are refused."
  - "`cargo test` skips the comparison with Django's rows, and stays green, unless BRIDGE_ROWS_FILE (with seaorm: BRIDGE_PARITY_FILE) names a file by its absolute path."
  - "The Dart target refuses front models with a name of its own, `List` among them: call it `TaskList`."
  - "`cargo fmt --check` fails on models_rs as generated: leave it out there."
---
Django (Python 3.13+, Django 5.2+) alone defines the schema; everything else is Rust 1.94+ or a front.
There is no Python client for a service without Django. The bridge's commands write each layer: never
write its files by hand. This holds against other recipes (no `npm create vite`, no `flutter create`, no
endpoint per model). Layout: `backend/`, `models_rs/`, `api/`, `front/provider/`, `front/web/`, `front/mobile/`.

In settings: "django_orm_bridge" and the app in INSTALLED_APPS, PostgreSQL in DATABASES (startproject
leaves SQLite), `ORM_BRIDGE = {"INCLUDE": ["APP"], "FRONT": {"APP.MODEL": {}}}`. After models and `migrate`, in `backend/`, with `M` for `.venv/bin/python manage.py` and `B` for `M orm_bridge`
(where the project has `scripts/manage.py`, `M` is `.venv/bin/python scripts/manage.py`, for the tests too: such a project may refuse the plain form):

- `B generate --target rust --out ../models_rs --crate-name app_models`
- once each: `B new-layer rust-api --out ../api`, `B new-layer react --out ../front/web`,
  `B new-layer flutter --out ../front/mobile` (the last two make front/provider)
- later `B generate --target typescript --provider ../front/provider --out ../front/web/src/generated`;
  `--target dart … --out ../front/mobile/lib/generated`

The API refuses everybody until `api/src/caller.rs` checks a token and `api/src/policy.rs` allows
something; keep `main.rs`. Rules for agents: `models_rs/AGENTS.md`; name it in the project's AGENTS.md.

The gate: `makemigrations --check --dry-run`; `B generate … --check` for each target (red after a hand edit);
`B export --output models.json --check` if that file is kept; in models_rs `cargo test`,
`cargo test --features seaorm` (DATABASE_URL, migrated), `cargo check --target wasm32-unknown-unknown`; in api
`cargo test`. Put the first two into a `django.test.TestCase` with `call_command`: then `make check` runs them.

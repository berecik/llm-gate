<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
---
name: django
kind: backend
applies_when:
  files: [manage.py, "*/manage.py"]
  dependencies: [django, djangorestframework, django-ninja]
  stack: [django]
setup:
  - uv init --bare --no-workspace --name NAME
  - uv add django
  - uv add --dev pytest pytest-django ruff
  - uv run --no-sync django-admin startproject config .
test: .venv/bin/python -m pytest -q
topics:
  - "Does it need the admin site, and who may use it?"
traps:
  - "A new app is found only when it is in INSTALLED_APPS and its urls are included: both are changes to an existing file."
  - "Commit the migrations; `makemigrations --check --dry-run` belongs into the checks."
  - "ALLOWED_HOSTS and CSRF_TRUSTED_ORIGINS refuse a new client's host; browser clients of another origin also need CORS headers (django-cors-headers)."
  - "A custom user model must be there before the first migration."
---
In a project that has Django already, a new backend module is usually an app of it, not a
second service: then it shares settings, database and authentication, and `manage.py startapp`
creates it. SECRET_KEY, the database address and DEBUG come from the environment, and
DEBUG is off unless it is set. Query sets that loop over relations need `select_related` or
`prefetch_related`. Tests use the test database that Django makes.

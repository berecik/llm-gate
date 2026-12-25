<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
---
name: fastapi
kind: backend
applies_when:
  dependencies: [fastapi]
  stack: [fastapi]
setup:
  - uv init --bare --no-workspace --name NAME
  - uv add fastapi uvicorn
  - uv add --dev pytest httpx ruff
test: .venv/bin/python -m pytest -q
topics:
  - "Which origins may call the API from a browser (CORS)?"
traps:
  - "Without CORSMiddleware every browser client of another origin fails, and the API's own tests stay green. Read the allowed origins from an environment variable; never allow * together with credentials."
  - "`uv init` below a folder with a pyproject.toml joins that project's workspace and edits its file: use --no-workspace."
  - "Pydantic answers a bad body with 422, not 400: say in the contract which one it is."
  - "TestClient runs start-up and shutdown only as a context manager."
---
Keep routes thin: request and response models, then functions that do the work.
Read settings once from the environment, with the port in `PORT`. Give the service
`GET /health` without authentication. The generated `/openapi.json` is the real
contract: compare it with the file in the contract folder in a test.
Tests use a database of their own (a temporary file or a transaction that is rolled
back), never the one of the environment file.

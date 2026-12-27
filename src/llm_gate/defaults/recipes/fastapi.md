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
  - "Routes run in several threads: one SQLite connection for all of them raises sqlite3.InterfaceError under parallel requests, also with check_same_thread=False. Open one for each request in a dependency with yield, and close it there."
  - "Bad input answers 4xx, never 500: malformed JSON, null in a field, a reference to a row that is not there, a query value out of range. Test each of them."
  - "FastAPI's own 422 has a list in `detail`. If clients expect {\"detail\": \"text\"}, add a handler for RequestValidationError that answers that."
  - "When one port is promised for the page and the API, the service serves the built page: mount StaticFiles after the API's routes, or it answers for them."
---
Keep routes thin: request and response models, then functions that do the work.
Read settings once from the environment, with the port in `PORT`. Give the service
`GET /health` without authentication. The generated `/openapi.json` is the real
contract: compare it with the file in the contract folder in a test.
Tests use a database of their own (a temporary file or a transaction that is rolled
back), never the one of the environment file.

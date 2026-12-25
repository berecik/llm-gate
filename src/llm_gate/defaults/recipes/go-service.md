<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
---
name: go-service
kind: backend
applies_when:
  files: [go.mod, "*/go.mod"]
  stack: [go, golang]
setup:
  - go mod init NAME
test: go test ./...
traps:
  - "A server without ReadHeaderTimeout and an idle time-out keeps dead connections open."
  - "`go test` caches results: the live test needs -count=1."
  - "`go build` in the module's folder leaves a program there: build into a temporary folder."
---
`cmd/NAME/main.go` reads the environment (`PORT`) and starts; the rest is in `internal/`.
The standard library's `net/http` routes by method and path. Handlers take their store as an
interface, so tests use one in memory. Pass the request's context to everything that waits, and
stop on SIGTERM with `Shutdown`. Errors to a client are JSON with a stable code, never the text of
an internal error. Run the tests with `-race` where a C compiler is there.

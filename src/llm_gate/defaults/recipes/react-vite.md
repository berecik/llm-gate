<!-- SPDX-License-Identifier: AGPL-3.0-or-later -->
---
name: react-vite
kind: web
applies_when:
  files: [vite.config.ts, vite.config.js, "*/vite.config.ts", "*/vite.config.js"]
  dependencies: [react, vite]
  stack: [react, vite]
setup:
  - npm create vite@latest NAME -- --template react-ts
  - npm install
  - npm install --save-dev vitest jsdom @testing-library/react @testing-library/user-event
test: npm test
topics:
  - "Which browsers and screen sizes must it work on?"
traps:
  - "Everything in a variable that starts with VITE_ is in the bundle and public. No secret may have that prefix, and envPrefix stays as it is."
  - "The browser refuses calls to another origin unless the backend allows it (CORS), or the dev server proxies them."
  - "A page that calls `/api` reaches the dev server, not the backend: set `server.proxy` in the Vite configuration, or an explicit base address in the page and CORS in the backend. The proxy is not in the build."
  - "When one port is promised for the page and the API, the backend must serve `dist/`: the dev server is no way to deliver the page."
  - "The dev server's port must not be one that another service has; set strictPort, or it silently takes the next one."
  - "`npm test` with vitest watches files and never ends: the script must be `vitest run`."
---
One module holds every call to the backend (base address from `VITE_API_URL`, token,
errors); components do not call `fetch`. Its functions work without a browser, so a test can
drive them against the real backend. Keep types of the API next to it, taken from the contract.
Every view has a state for loading, for empty, for an error and for "logged out".

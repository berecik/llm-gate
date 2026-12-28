// SPDX-License-Identifier: AGPL-3.0-or-later
// Runs around every test of a page: each starts with a service without rows, an empty storage
// and no page.

import { cleanup } from "@testing-library/react";
import { afterAll, afterEach, beforeEach, vi } from "vitest";
import routes from "./routes.json";
import { createStandin } from "./standin.mjs";
import { state } from "./state";

// Set directly and not by `vi.stubGlobal`: vitest may undo stubs on its own (`unstubGlobals`).
const real = globalThis.fetch;

beforeEach(() => {
  state.standin = createStandin(routes);
  state.isOpen = false;
  globalThis.fetch = state.standin.fetch;
  window.localStorage.clear();
  window.sessionStorage.clear();
  window.history.replaceState(null, "", "/");
});

// Hooks end in the reverse order, so this comes after those of a test file.
afterEach(({ task }) => {
  cleanup();
  vi.unstubAllGlobals(); // else a stub left behind brings the stand-in of this test back later
  // A page that was still loading asks on: it gets no answer, and no error that fails the run.
  globalThis.fetch = () => new Promise(() => {});
  const guesses = state.standin?.unsure() ?? [];
  if (task.result?.state === "fail" && guesses.length) {
    const lines = guesses.map((line) => `  ${line}`).join("\n");
    console.error(`The stand-in for the service had to guess in "${task.name}":\n${lines}`);
  }
  state.standin = null;
  state.isOpen = false;
});

afterAll(() => {
  globalThis.fetch = real;
});

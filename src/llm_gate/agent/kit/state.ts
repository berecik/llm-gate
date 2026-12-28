// SPDX-License-Identifier: AGPL-3.0-or-later
// What setup.ts and page.tsx share during one test. No test imports it.

import type { Standin } from "./standin.mjs";

export const state: { standin: Standin | null; isOpen: boolean } = { standin: null, isOpen: false };

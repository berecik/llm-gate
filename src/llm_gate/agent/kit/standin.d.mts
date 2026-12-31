// SPDX-License-Identifier: AGPL-3.0-or-later
// The types of standin.mjs, for the tests of a page.

/** What a function given to `answer` gets. The values of the address are texts. */
export interface Asked {
  method: string;
  path: string;
  params: Record<string, string>;
  query: Record<string, string>;
  // As the page sent it: whether it is right is what the test finds out.
  body: any;
}

export type Fields = Record<string, any>;

export interface Standin {
  fetch: typeof fetch;
  seed(path: string, row: Fields): Fields;
  seed(path: string, rows: Fields[]): Fields[];
  answer(
    method: string,
    path: string,
    status: number,
    body?: unknown,
    options?: { times?: number },
  ): void;
  answer(
    method: string,
    path: string,
    status: number,
    body: (asked: Asked) => unknown,
    options?: { times?: number },
  ): void;
  sent(method: string, path: string): any[];
  rows(path: string): Fields[];
  offline(on?: boolean): void;
  waiting(): number;
  unsure(): string[];
}

export class StandinError extends Error {}
export function createStandin(routes: unknown, options?: { now?: () => Date }): Standin;

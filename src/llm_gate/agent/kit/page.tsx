// SPDX-License-Identifier: AGPL-3.0-or-later
// What the tests of a page use: they open it, find things by the names in names.json, do what a
// person does and look at what the page sent. The helpers return elements and values; `expect` is
// for the test. The service behind the page is the stand-in that setup.ts makes for each test.

import { act, cleanup, fireEvent, render, waitFor } from "@testing-library/react";
import { createElement } from "react";
import { vi } from "vitest";
import { byRole, KitError, list, one, PageError, plain } from "./find";
import { type Standin, StandinError } from "./standin.mjs";
import { state } from "./state";

export { control, gone, KitError, PageError, region, row, rows } from "./find";

// -- the page -------------------------------------------------------------------------------------

function service(): Standin {
  if (!state.standin) throw new KitError("there is no stand-in: is setup.ts in the setupFiles?");
  return state.standin;
}

/** With new modules, as a browser loads a page: what a module of the page keeps is gone. */
async function load() {
  vi.resetModules();
  const { App } = await import("./entry");
  render(createElement(App));
  state.isOpen = true;
  await loaded();
}

/** Waits until the page has shown what it asks the service for as it opens, one question after the
 * other. Not for ever: a test may hold an answer back. */
async function loaded() {
  for (let quiet = 0, turns = 0; quiet < 3 && turns < 50; turns += 1) {
    await act(() => new Promise<void>((done) => setTimeout(done, 0)));
    quiet = service().waiting() ? 0 : quiet + 1;
  }
}

/** Opens the page, with what it asks the service for as it opens. What comes after something that
 * the test does comes later: see `eventually`. */
export async function open(): Promise<void> {
  service();
  if (state.isOpen) throw new KitError("open: the page is open already; reload() opens it again");
  await load();
}

/** Opens the page again. The service, the storage and the address stay as they are. */
export async function reload(): Promise<void> {
  if (!state.isOpen) throw new KitError("reload: the page is not open; call open() first");
  cleanup();
  await load();
}

/** The service: `seed` gives it rows, `answer` fixes what its contract cannot tell, `sent` has the
 * bodies of the writes of the page, and `rows` is a copy of what a collection holds now. */
export const api: Pick<Standin, "seed" | "answer" | "sent" | "rows"> = {
  get seed() { return service().seed; },
  get answer() { return service().answer; },
  get sent() { return service().sent; },
  get rows() { return service().rows; },
};

// -- doing ----------------------------------------------------------------------------------------

/** As a person who goes there: the field that was left notices it. */
function enter(el: HTMLElement, does: string) {
  if (!el.isConnected) throw new PageError(`${does}: the element is gone; find it again`);
  act(() => el.focus());
}

/** Puts a value into a field; what was there is gone. A file field takes a File. */
export function fill(el: HTMLElement, value: string | File): void {
  const isField = el.matches("textarea, input:not([type=checkbox], [type=radio])");
  if (!isField) throw new KitError("fill is for fields: use choose for a list, press for the rest");
  const field = el as HTMLInputElement;
  if ((field.type === "file") !== (typeof value !== "string")) {
    throw new KitError("fill: a file field takes a File, any other a text");
  }
  if (el.matches(":disabled, [readonly]")) throw new PageError("fill: the field cannot be changed");
  if (typeof value === "string") {
    const probe = field.cloneNode() as HTMLInputElement;
    probe.value = value;
    if (value && !probe.value) throw new KitError(`fill: a ${field.type} field never has "${value}"`);
  }
  enter(el, "fill");
  fireEvent.change(el, { target: typeof value === "string" ? { value } : { files: [value] } });
}

/** Clicks. */
export function press(el: HTMLElement): void {
  enter(el, "press");
  fireEvent.click(el);
}

/** Chooses the option with this text, in a `<select>` or in a list that opens by a click. */
export function choose(el: HTMLElement, option: string): void {
  enter(el, "choose");
  const isSelect = el instanceof HTMLSelectElement;
  if (!isSelect && !byRole(el, "option").length) fireEvent.click(el);
  const all = isSelect ? [...el.options] : byRole(document.body, "option");
  const found = all.filter((o) => plain(o.textContent) === option);
  const there = () => `; the options are: ${list(all.map((o) => `"${plain(o.textContent)}"`))}`;
  const it = one(found, `the option "${option}"`, there);
  if (it.matches(":disabled, [aria-disabled=true]")) throw new PageError(`"${option}" is disabled`);
  if (isSelect) fireEvent.change(el, { target: { value: (it as HTMLOptionElement).value } });
  else fireEvent.click(it);
}

// -- reading what is set --------------------------------------------------------------------------

/** The text of the option that is chosen in a combobox or listbox; "" = none is. The text of the
 * element itself would be that of all its options. */
export function chosen(el: HTMLElement): string {
  if (el instanceof HTMLSelectElement) return plain(el.selectedOptions[0]?.textContent ?? "");
  if (!el.matches("[role=combobox], [role=listbox], input[list]")) {
    throw new KitError("chosen is for a combobox or listbox: use checked for what is ticked");
  }
  if (el instanceof HTMLInputElement) return plain(el.value);
  const option = byRole(el, "option").find((o) => o.getAttribute("aria-selected") === "true");
  if (option) return plain(option.textContent);
  return el.matches("[role=listbox]") ? "" : plain(el.textContent);
}

/** Whether a checkbox, radio or switch is on, in whichever way the page says it. */
export function checked(el: HTMLElement): boolean {
  if (el.matches("input[type=checkbox], input[type=radio]")) return (el as HTMLInputElement).checked;
  if (!el.matches("[role=checkbox], [role=radio], [role=switch]")) {
    throw new KitError("checked is for a checkbox, radio or switch: use chosen for a list");
  }
  const said = el.getAttribute("aria-checked");
  if (said === null) throw new PageError("checked: the control does not say it: no aria-checked");
  return said === "true";
}

// -- waiting and days -----------------------------------------------------------------------------

/** Tries `look` again until it does not throw, for two seconds, and returns what it gave. */
export async function eventually<T>(look: () => T): Promise<Awaited<T>> {
  const faults: unknown[] = []; // no waiting mends a fault of the test
  const seen = await waitFor(
    async () => {
      try {
        return await look();
      } catch (e) {
        if (!(e instanceof KitError || e instanceof StandinError)) throw e;
        faults.push(e);
        return undefined;
      }
    },
    { timeout: 2000 },
  );
  if (faults.length) throw faults[0];
  return seen as Awaited<T>;
}

/** The day `n` days from today, as YYYY-MM-DD, by the clock of this machine. */
export function day(n: number): string {
  const now = new Date();
  const then = new Date(Date.UTC(now.getFullYear(), now.getMonth(), now.getDate() + n));
  return then.toISOString().slice(0, 10);
}

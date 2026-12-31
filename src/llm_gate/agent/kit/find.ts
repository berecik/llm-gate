// SPDX-License-Identifier: AGPL-3.0-or-later
// Finds the things on a page by the names in names.json. Tests import it through page.tsx.

import { isInaccessible, within } from "@testing-library/react";
import data from "./names.json";

type Named = { kind: string; name: string };
type Row = { role: string; key: string; controls: Named[] };
type Region = { role: string; name: string; controls: Named[]; row?: Row | null };
/** The name of a region, or an element that `region`, `row` or `rows` gave. */
type Place = string | HTMLElement;

const { regions } = data as unknown as { regions: Region[] };
const BY_LABEL = ["date", "time", "datetime-local", "color", "password", "file"];
const CELLS = ["cell", "gridcell", "rowheader"];

/** The test uses the kit wrongly: no page can mend that. */
export class KitError extends Error {
  override name = "KitError";
}

/** The page has not what the test looks for, or has it twice. */
export class PageError extends Error {
  override name = "PageError";
  /** The thing itself is not there, but the place where it was looked for is. */
  readonly missing: boolean;
  constructor(message: string, missing = false) {
    super(message);
    this.missing = missing;
  }
}

/** The region of each element that was given to the test, whether the element is a row, and by which
 * value of its key it was found. */
const given = new WeakMap<HTMLElement, { of: Region; isRow: boolean; key?: string }>();

export const plain = (text: string | null) => (text ?? "").replace(/\s+/g, " ").trim();
const told = ({ kind, name }: Named) => (name ? `${kind} "${name}"` : kind);
export const list = (names: string[]) => names.join(", ") || "none";
export const byRole = (at: HTMLElement, role: string, name?: string) =>
  within(at).queryAllByRole(role, name ? { name } : {});

export function one(found: HTMLElement[], what: string, there: () => string): HTMLElement {
  const [first, ...more] = found;
  if (!first) throw new PageError(`${what} is not on the page${there()}`, true);
  if (more.length) throw new PageError(`${what} is on the page ${found.length} times`);
  return first;
}

function place(where: Place): { at: HTMLElement; of: Region; isRow: boolean; key?: string } {
  if (typeof where !== "string") {
    const known = given.get(where);
    if (!known) throw new KitError("this is no region and no row that the kit has found");
    if (!where.isConnected) {
      throw new PageError(`a ${known.isRow ? "row" : "part"} of "${known.of.name}" is gone; find it again`);
    }
    return { at: where, ...known };
  }
  const of = regions.find((r) => r.name === where);
  if (!of) {
    const names = list(regions.map((r) => `"${r.name}"`));
    throw new KitError(`no region "${where}" in names.json; the names are: ${names}`);
  }
  const found = byRole(document.body, of.role, of.name);
  const at = one(found, `the region "${of.name}" (role ${of.role})`, () => "");
  given.set(at, { of, isRow: false });
  return { at, of, isRow: false };
}

/** As `place`, for something inside it: that this is missing is not told by a missing place. */
function inside(where: Place) {
  try {
    return place(where);
  } catch (e) {
    throw e instanceof PageError ? new PageError(e.message) : e;
  }
}

/** Without what is in another listed region in there: a control belongs to the nearest one. */
function nearest(found: HTMLElement[], at: HTMLElement): HTMLElement[] {
  const others = regions.flatMap((r) => byRole(at, r.role, r.name)).filter((r) => r !== at);
  return found.filter((el) => !others.some((r) => r !== el && r.contains(el)));
}

function rowsAt(at: HTMLElement, of: Region): HTMLElement[] {
  if (!of.row) return [];
  const { role } = of.row;
  const notes = of.controls.filter((c) => c.kind === "text").map((c) => c.name);
  const all = nearest(byRole(at, role), at).filter(
    (el) =>
      !notes.includes(plain(el.textContent)) && // "No books yet" as the only entry of a list
      (role !== "row" || CELLS.some((cell) => byRole(el, cell).length)), // the head of a table
  );
  return all.filter((el) => !all.some((other) => other !== el && other.contains(el)));
}

/** Finds a region of names.json. */
export const region = (name: string): HTMLElement => place(name).at;

/** The rows of a region, in the order of the page; none is an empty list. */
export function rows(where: Place): HTMLElement[] {
  const { at, of, isRow } = inside(where);
  if (!of.row || isRow) throw new KitError(`"${of.name}" has no rows here in names.json`);
  const found = rowsAt(at, of);
  for (const el of found) given.set(el, { ...given.get(el), of, isRow: true });
  return found;
}

/** The texts of an element and of all in it: each piece, and the pieces of one element joined. */
const texts = (el: HTMLElement) =>
  [el, ...el.querySelectorAll("*")].flatMap((x) => {
    const own = [...x.childNodes].filter((n) => n.nodeType === 3).map((n) => n.textContent ?? "");
    return [...own, own.join("")].map(plain);
  });

/** The row of a region that shows `key`, the value of the key field, as a text of its own. */
export function row(where: Place, key: string | number): HTMLElement {
  const all = rows(where);
  const found = all.filter((el) => texts(el).includes(plain(String(key))));
  const name = typeof where === "string" ? where : given.get(where)?.of.name;
  const there = () => `; the rows are: ${list(all.map((el) => `"${plain(el.textContent)}"`))}`;
  const it = one(found, `a row "${key}" in "${name}"`, there);
  given.set(it, { ...given.get(it)!, key: plain(String(key)) });
  return it;
}

function byKind(at: HTMLElement, { kind, name }: Named): HTMLElement[] {
  if (kind === "alert" || kind === "status") {
    return byRole(at, kind).filter((el) => plain(el.textContent)); // an empty one says nothing
  }
  if (kind === "text") return within(at).queryAllByText(name).filter((el) => !isInaccessible(el));
  if (!BY_LABEL.includes(kind)) return byRole(at, kind, name);
  // The input of a file is often hidden behind its label.
  return within(at)
    .queryAllByLabelText(name)
    .filter((el) => el.matches(`input[type="${kind}"]`) && (kind === "file" || !isInaccessible(el)));
}

/** Finds a control of names.json: one of the region without its rows, or one of a row. The name
 * "{title}" in a row stands for what the row is called, where `title` is the key of the rows. */
export function control(where: Place, kind: string, name = ""): HTMLElement {
  const { at, of, isRow, key } = inside(where);
  const listed = isRow ? (of.row?.controls ?? []) : of.controls;
  const which = `${isRow ? "a row of " : ""}"${of.name}"`;
  const wanted = listed.find((c) => c.kind === kind && c.name === name);
  if (!wanted) {
    const names = `the names are: ${list(listed.map(told))}`;
    throw new KitError(`no control ${told({ kind, name })} for ${which} in names.json; ${names}`);
  }
  const called = isRow && name === `{${of.row?.key}}`;
  if (called && key === undefined) {
    throw new KitError(`find the row with row("${of.name}", …): "${name}" is what it was found by`);
  }
  const real = (c: Named) => (isRow && c.name === `{${of.row?.key}}` ? { ...c, name: key ?? "" } : c);
  const lines = isRow ? [] : rowsAt(at, of);
  const own = (c: Named) =>
    nearest(byKind(at, real(c)), at).filter((el) => !lines.some((line) => line.contains(el)));
  const there = () => `; of its names there are: ${list(listed.filter((c) => own(c).length).map(told))}`;
  return one(own(wanted), `${told(real(wanted))} in ${which}`, there);
}

/** Whether what `find` looks for is not there: `gone(() => row("Books", "Atlas"))`. The region
 * or the row in which it would be has to be there. */
export function gone(find: () => HTMLElement): boolean {
  try {
    find();
    return false;
  } catch (e) {
    if (e instanceof PageError && e.missing) return true;
    throw e;
  }
}

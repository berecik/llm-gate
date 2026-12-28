// SPDX-License-Identifier: AGPL-3.0-or-later
// Whether a row is in a filtered list: the filters that routes.json derived from the contract, and
// the rules that were written for the others (rules.json, read and checked by Python).

import { read, same, typesOf } from "./schemas.mjs";

/** The local date, as a service in the same place has it. */
function dayOf(now) {
  const two = (x) => String(x).padStart(2, "0");
  const year = String(now.getFullYear()).padStart(4, "0");
  return `${year}-${two(now.getMonth() + 1)}-${two(now.getDate())}`;
}

const ORDER = {
  "<": (a, b) => a < b,
  "<=": (a, b) => a <= b,
  ">": (a, b) => a > b,
  ">=": (a, b) => a >= b,
};

/** One term of a rule. `asked` is the value of the parameter. */
function holds([name, op, operand], row, fields, asked, now) {
  let have = row[name];
  let want = operand.literal;
  if (operand.is === "today") want = dayOf(now());
  // Read as the field is, for a contract that calls a number a text in the address.
  const { schema } = fields[name];
  if (operand.is === "value") want = typesOf(schema).length ? read(schema, String(asked)) : asked;
  if (op === "contains") {
    return typeof have === "string" && have.toLowerCase().includes(String(want).toLowerCase());
  }
  // A moment against a day: only its day counts.
  const isMoment = typeof have === "string" && /^\d{4}-\d\d-\d\d[Tt ]/.test(have);
  if (isMoment && /^\d{4}-\d\d-\d\d$/.test(want)) have = have.slice(0, 10);
  if (op === "=") return same(have, want);
  if (op === "!=") return !same(have, want);
  // Null is neither before nor after anything; nor is a text before a number.
  return have !== null && typeof have === typeof want && ORDER[op](have, want);
}

/** The rule for a value of the parameter; undefined = none was written. */
export const ruleFor = (rules, value) =>
  [String(value), "*"].filter((key) => Object.hasOwn(rules, key)).map((key) => rules[key])[0];

/** Whether a row passes one filter. Of a list of values one is enough. */
export function passes(filter, row, fields, asked, now) {
  if (!filter.rule) return same(row[filter.field], asked);
  return [asked].flat().some((value) => {
    const rule = ruleFor(filter.rule, value);
    return !rule || rule.terms.every((t) => holds(t, row, fields, value, now)) !== rule.not;
  });
}

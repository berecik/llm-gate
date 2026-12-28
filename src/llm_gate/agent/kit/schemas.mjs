// SPDX-License-Identifier: AGPL-3.0-or-later
// The schemas of routes.json for the stand-in: whether a value fits one, and how a value from an
// address is read by it.

export const isObject = (x) => typeof x === "object" && x !== null && !Array.isArray(x);
export const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
export const typesOf = (schema) => [schema, ...(schema.anyOf ?? [])].flatMap((s) => s.type ?? []);

const IS = {
  string: (x) => typeof x === "string",
  integer: (x) => Number.isInteger(x),
  number: (x) => typeof x === "number",
  boolean: (x) => typeof x === "boolean",
  array: (x) => Array.isArray(x),
  object: isObject,
  null: (x) => x === null,
};

/** 2030-02-30 is no day, though Date takes it for the 2nd of March. */
function isDay(text) {
  const day = /^\d{4}-\d\d-\d\d$/.test(text) ? new Date(`${text}T00:00:00Z`) : NaN;
  return !Number.isNaN(Number(day)) && day.toISOString().startsWith(text);
}

const FORMATS = {
  date: [isDay, "must be a day (YYYY-MM-DD)"],
  "date-time": [
    (x) => isDay(x.slice(0, 10)) && /^[Tt ]([01]\d|2[0-3]):[0-5]\d/.test(x.slice(10)),
    "must be a day and a time (YYYY-MM-DDTHH:MM)",
  ],
  uuid: [(x) => /^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i.test(x), "must be a UUID"],
};

/** A pattern that JavaScript cannot read (`\A`, `(?P<…>`) is not checked. */
function misses(pattern, text) {
  try {
    return pattern !== undefined && !new RegExp(pattern, "u").test(text);
  } catch {
    return false;
  }
}

/** Why `x` does not fit the schema, as "<field>: <why>"; "" = it fits. */
export function wrong(schema, x, at) {
  const no = (why) => `${at}: ${why}`;
  const inside = (name) => (at === "body" ? name : `${at}.${name}`);
  if (schema.type && !schema.type.some((t) => IS[t](x))) {
    return no(`must be of type ${schema.type.join(" or ")}`);
  }
  if (schema.anyOf?.every((one) => wrong(one, x, at))) return no("fits none of the allowed forms");
  if (schema.enum && !schema.enum.some((v) => same(v, x))) {
    return no(`must be one of ${JSON.stringify(schema.enum)}`);
  }
  if ("const" in schema && !same(schema.const, x)) {
    return no(`must be ${JSON.stringify(schema.const)}`);
  }
  if (typeof x === "string") {
    const length = [...x].length; // characters, not the halves of an emoji
    if (length < schema.minLength) return no(`must have at least ${schema.minLength} characters`);
    if (length > schema.maxLength) return no(`must have at most ${schema.maxLength} characters`);
    if (misses(schema.pattern, x)) return no(`must match ${schema.pattern}`);
    const [fits, why] = Object.hasOwn(FORMATS, schema.format ?? "") ? FORMATS[schema.format] : [];
    if (fits && !fits(x)) return no(why);
  }
  if (typeof x === "number") {
    if (x < schema.minimum) return no(`must be ${schema.minimum} or more`);
    if (x > schema.maximum) return no(`must be ${schema.maximum} or less`);
    if (x <= schema.exclusiveMinimum) return no(`must be more than ${schema.exclusiveMinimum}`);
    if (x >= schema.exclusiveMaximum) return no(`must be less than ${schema.exclusiveMaximum}`);
  }
  if (Array.isArray(x)) {
    if (x.length < schema.minItems) return no(`must have at least ${schema.minItems} entries`);
    if (x.length > schema.maxItems) return no(`must have at most ${schema.maxItems} entries`);
    return x.map((one, i) => wrong(schema.items ?? {}, one, inside(i))).find(Boolean) ?? "";
  }
  if (isObject(x)) {
    const known = schema.properties ?? {};
    const missing = (schema.required ?? []).find((name) => !Object.hasOwn(x, name));
    if (missing !== undefined) return `${inside(missing)}: is required`;
    if (Object.keys(x).length < schema.minProperties) return no("has too few fields");
    for (const [name, value] of Object.entries(x)) {
      const why = Object.hasOwn(known, name)
        ? wrong(known[name], value, inside(name))
        : schema.additionalProperties === false && `${inside(name)}: is not known`;
      if (why) return why;
    }
  }
  return "";
}

/** A value from an address, read by its schema; what cannot be read stays a text. */
export function read(schema, text) {
  const types = typesOf(schema);
  if (types.includes("integer") && /^-?\d+$/.test(text)) return Number(text);
  if (types.includes("number") && /^-?\d+(\.\d+)?$/.test(text)) return Number(text);
  if (types.includes("boolean") && /^(true|false)$/.test(text)) return text === "true";
  return text;
}

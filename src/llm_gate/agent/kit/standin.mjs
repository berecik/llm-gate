// SPDX-License-Identifier: AGPL-3.0-or-later
// The service behind a page, in the memory of one test: it takes the data of routes.json and
// answers as a service of that contract would. No socket, no DOM, no package.
// What the contract does not tell is guessed, and every guess is written down (`unsure`).

/** The test uses the stand-in wrongly. */
export class StandinError extends Error {}

const BASE = "http://standin.invalid"; // only the path and the query of an address count
const NO_BODY = [204, 205, 304];

// -- values and schemas ---------------------------------------------------------------------------

const isObject = (x) => typeof x === "object" && x !== null && !Array.isArray(x);
const same = (a, b) => JSON.stringify(a) === JSON.stringify(b);
const typesOf = (schema) => [schema, ...(schema.anyOf ?? [])].flatMap((s) => s.type ?? []);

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
function wrong(schema, x, at) {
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
function read(schema, text) {
  const types = typesOf(schema);
  if (types.includes("integer") && /^-?\d+$/.test(text)) return Number(text);
  if (types.includes("number") && /^-?\d+(\.\d+)?$/.test(text)) return Number(text);
  if (types.includes("boolean") && /^(true|false)$/.test(text)) return text === "true";
  return text;
}

// -- paths ----------------------------------------------------------------------------------------

const decoded = (text) => {
  try {
    return decodeURIComponent(text);
  } catch {
    return text;
  }
};

/** An operation with the pattern of its path: `/items/new` is tried before `/items/{id}`. */
function withPattern(operation) {
  const literal = operation.path.split(/\{[^{}]*\}/);
  const pattern = literal.map((x) => x.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("([^/]+)");
  const names = [...operation.path.matchAll(/\{([^{}]*)\}/g)].map((m) => m[1]);
  const rank = operation.path.split("/").map((x) => (x.includes("{") ? 1 : 0)).join("");
  return { ...operation, names, rank, pattern: new RegExp(`^${pattern}$`) };
}

// -- the stand-in ---------------------------------------------------------------------------------

export function createStandin(routes) {
  if (routes?.version !== 1) throw new StandinError("the stand-in needs routes.json of version 1");
  const { collections } = routes;
  const operations = routes.operations.map(withPattern);
  operations.sort((a, b) => (a.rank < b.rank ? -1 : Number(a.rank > b.rank)));
  const store = new Map();
  for (const path of Object.keys(collections)) store.set(path, { last: 0, rows: new Map() });
  const requests = [];
  const guesses = new Set(); // the same guess is told once
  let isOffline = false;

  /** The next id of a collection. Never one that was given before, as in a real service. */
  function nextId(path) {
    const { id, fields } = collections[path];
    const { schema } = fields[id];
    const number = ++store.get(path).last;
    if (typesOf(schema).some((t) => t === "integer" || t === "number")) return number;
    const uuid = [schema, ...(schema.anyOf ?? [])].some((s) => s.format === "uuid");
    return uuid ? `00000000-0000-4000-8000-${String(number).padStart(12, "0")}` : String(number);
  }

  /** A field of a row; a joined one is looked up now, so it follows a change over there. */
  function valueOf(path, row, name) {
    const field = collections[path].fields[name];
    if (field.from !== "join") return row[name];
    const id = valueOf(path, row, field.through);
    const there = store.get(field.collection).rows.get(String(id));
    if (there) return valueOf(field.collection, there, field.field);
    if (id !== null) {
      guesses.add(`${path}: ${field.through} ${id} points to nothing in ${field.collection}`);
    }
    return field.default;
  }

  function view(path, row) {
    const names = Object.keys(collections[path].fields);
    return Object.fromEntries(names.map((name) => [name, valueOf(path, row, name)]));
  }

  /** Puts what was sent into a row. `whole`: a field that may be sent and was not is reset. */
  function change(operation, row, sent, whole) {
    const { fields } = collections[operation.collection];
    for (const name of Object.keys(operation.body?.properties ?? {})) {
      if (!Object.hasOwn(fields, name) || fields[name].from !== "body") continue;
      if (Object.hasOwn(sent, name)) row[name] = sent[name];
      else if (whole) row[name] = structuredClone(fields[name].default);
    }
    return row;
  }

  /** What is wrong with a request by the contract; "" = nothing. */
  function refusal(operation, asked) {
    for (const [name, schema] of Object.entries(operation.params)) {
      const why = wrong(schema, asked.params[name], name);
      if (why) return why;
    }
    for (const { name, required, schema } of operation.query) {
      const given = Object.hasOwn(asked.query, name);
      const why = given && wrong(schema, asked.query[name], name);
      if (why) return why;
      if (required && !given) return `${name}: is required`;
    }
    if (!operation.body) return "";
    return asked.isJson ? wrong(operation.body, asked.body, "body") : "body: must be JSON";
  }

  /** The operations that the contract explains: [status, data], no data = no body. */
  function derived(operation, asked, at) {
    const { does, collection: path, status } = operation;
    const { rows } = store.get(path);
    const sent = isObject(asked.body) ? asked.body : {};
    if (does === "list") {
      const filters = operation.query.filter((q) => q.filter && Object.hasOwn(asked.query, q.name));
      const fits = (x) => filters.every((q) => same(x[q.filter.field], asked.query[q.name]));
      return [status, [...rows.values()].map((row) => view(path, row)).filter(fits)];
    }
    if (does === "create") {
      const { id, fields } = collections[path];
      const row = {};
      for (const [name, field] of Object.entries(fields)) {
        if (field.from === "id") row[name] = nextId(path);
        else if (field.from !== "join") row[name] = structuredClone(field.default);
      }
      rows.set(String(row[id]), change(operation, row, sent, false));
      return [status, view(path, row)];
    }
    const id = String(asked.params[operation.names.at(-1)]);
    const row = rows.get(id);
    if (!row) return [404, { [operation.error]: `${at}: there is no row with the id ${id}` }];
    if (does === "delete") {
      rows.delete(id);
      return [status, operation.sample ?? undefined];
    }
    if (does !== "read") change(operation, row, sent, does === "replace");
    return [status, view(path, row)];
  }

  /** The operations that it does not: a sample for a question, no answer for a write. */
  function guessed(operation, at) {
    if (operation.method === "GET") {
      guesses.add(`${at}: answered with a sample`);
      return [operation.status, operation.sample ?? undefined];
    }
    guesses.add(`${at}: no answer (501)`);
    return [501, { [operation.error]: `the stand-in has no answer for ${at}: use api.answer` }];
  }

  function answerTo(asked) {
    const at = `${asked.method} ${asked.path}`;
    const { operation } = asked;
    // An answer that the test has fixed (`answer`) goes here, before everything else.
    if (!operation) {
      const known = operations.some((o) => o.pattern.test(asked.path));
      const why = known ? "the method is not allowed here" : "there is nothing here";
      return [known ? 405 : 404, { [routes.operations[0]?.error ?? "detail"]: `${at}: ${why}` }];
    }
    const why = refusal(operation, asked);
    if (why && operation.refuses) return [operation.refuses, { [operation.error]: why }];
    if (why) guesses.add(`${at}: taken, though ${why} (the contract names no refusal)`);
    for (const name of Object.keys(asked.query)) {
      if (operation.query.some((q) => q.name === name && q.filter)) continue;
      guesses.add(`${at}: the parameter "${name}" was left out`);
    }
    return operation.does === "unknown" ? guessed(operation, at) : derived(operation, asked, at);
  }

  /** The operation of a request, and the request as its schemas read it. */
  function understand(method, url, text) {
    const path = url.pathname;
    const operation = operations.find((o) => o.method === method && o.pattern.test(path));
    const asked = { method, path, operation, params: {}, query: {}, body: text, isJson: false };
    const found = operation?.pattern.exec(path).slice(1) ?? [];
    found.forEach((x, i) => {
      const name = operation.names[i];
      asked.params[name] = read(operation.params[name] ?? {}, decoded(x));
    });
    for (const [name, value] of url.searchParams) { // of a repeated name the last counts
      const { schema = {} } = operation?.query.find((q) => q.name === name) ?? {};
      asked.query[name] = schema.type?.includes("array")
        ? url.searchParams.getAll(name).map((x) => read(schema.items ?? {}, x))
        : read(schema, value);
    }
    try {
      asked.body = text === undefined ? undefined : JSON.parse(text);
      asked.isJson = text !== undefined;
    } catch {
      // no JSON: the body stays the text that was sent
    }
    return asked;
  }

  /** As `fetch`. The parts are read one by one: a test runner with a DOM has an AbortSignal
   * and a FormData of its own, which the Request of Node does not take. */
  async function fetch(input, init = {}) {
    const whole = typeof input === "object" && "url" in input ? input : undefined; // a Request
    const url = new URL(whole ? whole.url : String(input), BASE);
    const signal = init.signal ?? whole?.signal;
    if (signal?.aborted) throw signal.reason;
    // As in a browser: `patch` in small letters is sent as it is, and no service knows it.
    const given = init.method ?? whole?.method ?? "GET";
    const usual = /^(delete|get|head|options|post|put)$/i.test(given);
    const method = usual ? given.toUpperCase() : given;
    let text = init.body ?? undefined;
    if (text === undefined && whole?.body) text = await whole.clone().text();
    if (text !== undefined && typeof text !== "string") text = await new Response(text).text();
    if (text !== undefined && (method === "GET" || method === "HEAD")) {
      throw new TypeError("Request with GET/HEAD method cannot have body");
    }
    const asked = understand(method, url, text);
    requests.push({ ...asked, body: structuredClone(asked.body) });
    if (isOffline) throw new TypeError("Failed to fetch");
    const [status, data] = answerTo(asked);
    await null; // the page may give up while it waits
    if (signal?.aborted) throw signal.reason;
    if (data === undefined || NO_BODY.includes(status)) return new Response(null, { status });
    const headers = { "Content-Type": "application/json" };
    return new Response(JSON.stringify(data), { status, headers });
  }

  return {
    fetch,

    /** The bodies of the writes to a path (`/items/1`, or `/items/{id}` for all), in order. */
    sent(method, path) {
      const real = new URL(path, BASE).pathname;
      const writes = method === "GET" ? [] : operations.filter((o) => o.method === method);
      const named = writes.find((o) => o.path === path);
      if (!named && !writes.some((o) => o.pattern.test(real))) {
        throw new StandinError(`sent: ${method} ${path} is no write of the contract`);
      }
      const fits = (r) => (named ? r.operation === named : r.method === method && r.path === real);
      return requests.filter(fits).map((r) => structuredClone(r.body));
    },

    /** What a collection holds now, as a GET without filters gives it. */
    rows(path) {
      if (!store.has(path)) throw new StandinError(`rows: ${path} is no collection`);
      return [...store.get(path).rows.values()].map((row) => structuredClone(view(path, row)));
    },

    /** From now on every request fails as without a network; `offline(false)` ends it. */
    offline(on = true) {
      isOffline = on;
    },

    /** What the stand-in had to guess, one line each. */
    unsure: () => [...guesses],
  };
}

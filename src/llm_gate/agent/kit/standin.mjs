// SPDX-License-Identifier: AGPL-3.0-or-later
// The service behind a page, in the memory of one test: it takes the data of routes.json and
// answers as a service of that contract would. No socket, no DOM, no package.
// What the contract does not tell is guessed, and every guess is written down (`unsure`).

import { passes, ruleFor } from "./filters.mjs";
import { isObject, read, typesOf, wrong } from "./schemas.mjs";

/** The test uses the stand-in wrongly. */
export class StandinError extends Error {}

const BASE = "http://standin.invalid"; // only the path and the query of an address count
const NO_BODY = [204, 205, 304];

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

/** `now` gives the Date that the word "today" of a rule means. */
export function createStandin(routes, { now = () => new Date() } = {}) {
  if (routes?.version !== 1) throw new StandinError("the stand-in needs routes.json of version 1");
  const { collections } = routes;
  const operations = routes.operations.map(withPattern);
  operations.sort((a, b) => (a.rank < b.rank ? -1 : Number(a.rank > b.rank)));
  const store = new Map();
  for (const path of Object.keys(collections)) store.set(path, { last: 0, rows: new Map() });
  const requests = [];
  let waiting = 0; // requests without an answer yet
  const fixed = []; // the answers of the test, the newest first
  const guesses = new Set(); // the same guess is told once
  let isOffline = false;

  /** The next id of a collection. Never one that was given before, as in a real service. */
  function nextId(path) {
    const { id, fields } = collections[path];
    const { schema } = fields[id];
    const here = store.get(path);
    const number = ++here.last;
    if (typesOf(schema).some((t) => t === "integer" || t === "number")) return number;
    const uuid = [schema, ...(schema.anyOf ?? [])].some((s) => s.format === "uuid");
    const text = uuid
      ? `00000000-0000-4000-8000-${String(number).padStart(12, "0")}`
      : String(number);
    return here.rows.has(text) ? nextId(path) : text; // a test may have seeded it
  }

  /** A field of a row; a joined one is looked up now, so it follows a change over there. */
  function valueOf(path, row, name) {
    const field = collections[path].fields[name];
    if (field.from !== "join" || Object.hasOwn(row, name)) return row[name]; // or seeded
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

  /** A new row: what is given, an id, and the defaults. */
  function add(path, given = {}) {
    const { id, fields } = collections[path];
    const { rows } = store.get(path);
    const row = structuredClone(given);
    if (!Object.hasOwn(row, id)) row[id] = nextId(path);
    for (const [name, field] of Object.entries(fields)) {
      const isOpen = field.from !== "join" && !Object.hasOwn(row, name);
      if (isOpen) row[name] = structuredClone(field.default);
    }
    rows.set(String(row[id]), row);
    return row;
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
      const { fields } = collections[path];
      const fits = (x) =>
        filters.every((q) => passes(q.filter, x, fields, asked.query[q.name], now));
      return [status, [...rows.values()].map((row) => view(path, row)).filter(fits)];
    }
    if (does === "create") {
      return [status, view(path, change(operation, add(path), sent, false))];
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

  /** The newest answer of the test for this request that is not used up. */
  function fixedAnswer(asked) {
    const one = fixed.find((f) => f.left > 0 && f.fits(asked));
    if (!one) return undefined;
    one.left -= 1;
    const { method, path, given, body } = asked;
    const told = structuredClone({ method, path, ...given, body });
    return [one.status, typeof one.body === "function" ? one.body(told) : one.body];
  }

  function answerTo(asked) {
    const at = `${asked.method} ${asked.path}`;
    const { operation } = asked;
    if (!operation) {
      const known = operations.some((o) => o.pattern.test(asked.path));
      const why = known ? "the method is not allowed here" : "there is nothing here";
      return [known ? 405 : 404, { [routes.operations[0]?.error ?? "detail"]: `${at}: ${why}` }];
    }
    const why = refusal(operation, asked);
    if (why && operation.refuses) return [operation.refuses, { [operation.error]: why }];
    if (why) guesses.add(`${at}: taken, though ${why} (the contract names no refusal)`);
    for (const [name, value] of Object.entries(asked.query)) {
      const { filter } = operation.query.find((q) => q.name === name) ?? {};
      const hasRule = (v) => !filter.rule || ruleFor(filter.rule, v);
      if (filter && [value].flat().every(hasRule)) continue;
      guesses.add(`${at}: the parameter "${name}" was left out`);
    }
    return operation.does === "unknown" ? guessed(operation, at) : derived(operation, asked, at);
  }

  /** The operation of a request, and the request as its schemas read it. */
  function understand(method, url, text) {
    const path = url.pathname;
    const operation = operations.find((o) => o.method === method && o.pattern.test(path));
    const given = { params: {}, query: Object.fromEntries(url.searchParams) }; // as texts
    const asked = { method, path, operation, given, params: {}, query: {}, body: text };
    const found = operation?.pattern.exec(path).slice(1) ?? [];
    found.forEach((x, i) => {
      const name = operation.names[i];
      given.params[name] = decoded(x);
      asked.params[name] = read(operation.params[name] ?? {}, given.params[name]);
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

  /** Tells the requests to a path of the contract: `/items/1`, or `/items/{id}` for all, whatever
   * the contract calls the id. */
  function requestsTo(who, method, path) {
    const real = new URL(path, BASE).pathname;
    const mine = operations.filter((o) => o.method === method);
    const shape = (x) => x.replace(/\{[^{}/]*\}/g, "{}");
    const named = mine.find((o) => o.path === path) ?? mine.find((o) => shape(o.path) === shape(path));
    if (!named && !mine.some((o) => o.pattern.test(real))) {
      throw new StandinError(`${who}: ${method} ${path} is not in the contract`);
    }
    return (r) => (named ? r.operation === named : r.method === method && r.path === real);
  }

  function seedOne(path, row) {
    const no = (why) => new StandinError(`seed: ${path}: ${why}`);
    if (!isObject(row)) throw no("a row must be an object");
    const { id, fields } = collections[path];
    const here = store.get(path);
    for (const [name, value] of Object.entries(row)) {
      if (!Object.hasOwn(fields, name)) throw no(`there is no field "${name}"`);
      const why = wrong(fields[name].schema, value, name);
      if (why) throw no(why);
    }
    if (here.rows.has(String(row[id]))) throw no(`the id ${row[id]} is there already`);
    if (typeof row[id] === "number") here.last = Math.max(here.last, Math.floor(row[id]));
    return add(path, row);
  }

  /** As `fetch`. The parts are read one by one: a test runner with a DOM has an AbortSignal
   * and a FormData of its own, which the Request of Node does not take. */
  async function fetch(input, init) {
    waiting += 1;
    try {
      return await answered(input, init);
    } finally {
      waiting -= 1;
    }
  }

  async function answered(input, init = {}) {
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
    const [status, answer] = fixedAnswer(asked) ?? answerTo(asked);
    const data = await answer; // the page may give up while it waits
    if (signal?.aborted) throw signal.reason;
    if (data === undefined || NO_BODY.includes(status)) return new Response(null, { status });
    const headers = { "Content-Type": "application/json" };
    return new Response(JSON.stringify(data), { status, headers });
  }

  return {
    fetch,

    /** Puts a row, or a list of rows, into a collection past the checks of a request. */
    seed(path, given) {
      if (!store.has(path)) throw new StandinError(`seed: ${path} is no collection`);
      if (!Array.isArray(given)) return structuredClone(view(path, seedOne(path, given)));
      const rows = given.map((row) => seedOne(path, row));
      return rows.map((row) => structuredClone(view(path, row)));
    },

    /** Fixes an answer that the contract cannot tell; it changes no row. `path` as in `sent`,
     * and with `?name=value` only for requests with this value. `body` is JSON or a function of
     * { method, path, params, query, body }. The newest that fits wins, `times` times. */
    answer(method, path, status, body, { times = Infinity } = {}) {
      const [place, query = ""] = path.split("?");
      const fits = requestsTo("answer", method, place);
      if (!(Number.isInteger(status) && status >= 200 && status <= 599)) {
        throw new StandinError(`answer: ${status} is no status of an answer`);
      }
      const wanted = [...new URLSearchParams(query)];
      const isAsked = ({ given }) => wanted.every(([name, value]) => given.query[name] === value);
      const kept = typeof body === "function" ? body : structuredClone(body);
      fixed.unshift({ fits: (r) => fits(r) && isAsked(r), status, body: kept, left: times });
    },

    /** The bodies of the writes to a path (`/items/1`, or `/items/{id}` for all), in order. */
    sent(method, path) {
      if (method === "GET") throw new StandinError(`sent: GET ${path} sends nothing`);
      const fits = requestsTo("sent", method, path);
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

    /** How many requests have no answer yet. */
    waiting: () => waiting,

    /** What the stand-in had to guess, one line each. */
    unsure: () => [...guesses],
  };
}

# SPDX-License-Identifier: AGPL-3.0-or-later
"""Right answers to the shipped cases, standard library only: they show that the
hidden checks can be passed. ``python3 reference.py todo|web|catalog|orders|links``."""

import http.server
import json
import os
import re
import sys
import urllib.error
import urllib.request

ROWS: dict = {}
PAGE = '<form id="new-todo"></form><ul id="todos"></ul><script src="/app.js"></script>'


def call(url, body=None):
    try:
        with urllib.request.urlopen(url, body) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def add(row):
    row = {"id": len(ROWS) + 1, **row}
    ROWS[str(row["id"])] = row
    return 201, row


def todo(method, path, query, body):
    if (method, path) == ("POST", "/todos"):
        title = (body or {}).get("title")
        return add({"title": title, "done": False}) if title and title.strip() else (422, {})
    if path == "/todos":
        want = {"done=true": [True], "done=false": [False]}.get(query, [True, False])
        return 200, [r for r in ROWS.values() if r["done"] in want]
    row = ROWS.get(path.removeprefix("/todos/"))
    if row is None:
        return 404, {}
    if method == "DELETE":
        del ROWS[str(row["id"])]
        return 204, None
    row.update(body or {})
    return 200, row


def web(method, path, query, body):
    if path == "/":
        return 200, PAGE
    if path == "/app.js":
        return 200, "fetch('/api/todos')"
    if path != "/api/todos":
        return 404, {}
    data = json.dumps(body).encode() if method == "POST" else None
    status, text = call(os.environ["API_URL"] + "/todos", data)
    return status, json.loads(text)


def catalog(method, path, query, body):
    sku = path.removeprefix("/products/")
    if method == "PUT":
        if body["price_cents"] < 0:
            return 422, {}
        ROWS[sku] = {"sku": sku, **body}
    return (200, ROWS[sku]) if sku in ROWS else (404, {})


def orders(method, path, query, body):
    if method == "GET":
        row = ROWS.get(path.removeprefix("/orders/"))
        return (200, row) if row else (404, {})
    status, text = call(f"{os.environ['CATALOG_URL']}/products/{body['sku']}")
    if status != 200 or body["quantity"] < 1:
        return 422, {}
    return add({**body, "total_cents": body["quantity"] * json.loads(text)["price_cents"]})


def links(method, path, query, body):
    if method == "POST":
        url = (body or {}).get("url") or ""
        if not re.match("https?://", url):
            return 400, {}
        code = f"c{len(ROWS)}"
        ROWS[code] = {"code": code, "url": url, "hits": 0}
        return 201, ROWS[code]
    row = ROWS.get(path.split("/")[2])
    if row is None:
        return 404, {}
    if path.startswith("/r/"):
        row["hits"] += 1
        return 302, row
    return 200, row


APP = globals()[sys.argv[1]]


class Handler(http.server.BaseHTTPRequestHandler):
    def answer(self):
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        try:
            body = json.loads(raw) if raw else None
        except ValueError:
            body = None
        path, _, query = self.path.partition("?")
        status, out = (200, {}) if path == "/health" else APP(self.command, path, query, body)
        text = isinstance(out, str)
        data = b"" if out is None else out.encode() if text else json.dumps(out).encode()
        self.send_response(status)
        self.send_header("Content-Type", "text/html" if text else "application/json")
        if status == 302:
            self.send_header("Location", out["url"])
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    do_GET = do_POST = do_PUT = do_PATCH = do_DELETE = answer

    def log_message(self, *args):
        pass


http.server.ThreadingHTTPServer(("127.0.0.1", int(os.environ["PORT"])), Handler).serve_forever()

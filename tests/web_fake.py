# SPDX-License-Identifier: AGPL-3.0-or-later
"""A fake website on 127.0.0.1 for the web tools, and a client that finds it
under names of its choice. Only the arguments ``resolver`` and ``address_ok`` of
:class:`WebClient` let a test reach a local address; no setting does."""

from __future__ import annotations

import socket
import ssl
import threading
import time
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Self

from llm_gate.agent.webclient import WebClient, WebError, public_address


class Site:
    """``pages``: path (without the query) → (status, headers, body), or a function
    that writes to the handler itself. Every request is kept."""

    def __init__(self, pages: dict[str, Any] | None = None, tls: ssl.SSLContext | None = None):
        self.pages: dict[str, Any] = pages or {}
        self.seen: list[tuple[str, dict[str, str]]] = []
        site = self

        class H(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a: Any) -> None:
                return

            def do_GET(self) -> None:
                self.close_connection = True
                site.seen.append((self.path, dict(self.headers)))
                page = site.pages.get(self.path.partition("?")[0], (404, {}, b"gone"))
                if callable(page):
                    page(self)
                    return
                status, headers, body = page
                self.send_response(status)
                for k, v in {"Content-Length": str(len(body)), **headers}.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

        class Server(ThreadingHTTPServer):
            daemon_threads = True

            def handle_error(self, *a: Any) -> None:  # a client that hung up
                return

        self.server = Server(("127.0.0.1", 0), H)
        if tls is not None:
            self.server.socket = tls.wrap_socket(self.server.socket, server_side=True)
        self.port = int(self.server.server_address[1])
        threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        ).start()

    def url(self, path: str = "/", host: str = "site.test") -> str:
        return f"http://{host}:{self.port}{path}"

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *a: object) -> None:
        self.server.shutdown()
        self.server.server_close()


def html(body: str, **headers: str) -> tuple[int, dict[str, str], bytes]:
    return 200, {"Content-Type": "text/html; charset=utf-8", **headers}, body.encode()


def drip(piece: bytes, pause: float, head: str = "") -> Callable[[Any], None]:
    """A body (or, with ``head``, headers) that comes slowly and never ends."""

    def page(h: Any) -> None:
        if not head:
            h.send_response(200)
            h.send_header("Content-Type", "text/plain")
            h.end_headers()
        else:
            h.wfile.write(head.encode())
        try:
            for _ in range(200):
                h.wfile.write(piece)
                h.wfile.flush()
                time.sleep(pause)
        except OSError:
            return

    return page


#: Names of the tests: these lead to 127.0.0.1, which the test client takes for public.
NAMES = {
    "site.test": ["127.0.0.1"],
    "other.test": ["127.0.0.1"],
    "search.test": ["127.0.0.1"],
    "inside.test": ["10.0.0.5"],
    "loop.test": ["127.0.0.2"],
    "mixed.test": ["127.0.0.1", "192.168.1.1"],
    "metadata.test": ["169.254.169.254"],
}


def resolve(host: str, port: int, timeout: float) -> list[str]:
    if host in NAMES:
        return NAMES[host]
    raise WebError(f"there is no host named {host}; check the URL or search for the page")


def local_or_public(address: str) -> bool:
    return address == "127.0.0.1" or public_address(address)


def client(*ports: int, **kw: Any) -> WebClient:
    args: dict[str, Any] = {
        "ports": (80, 443, *ports),
        "resolver": resolve,
        "address_ok": local_or_public,
    }
    return WebClient(**{**args, **kw})


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])

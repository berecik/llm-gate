# SPDX-License-Identifier: AGPL-3.0-or-later
"""HTTP for the web tools: ``GET`` only, and only to public addresses.

What holds for every request of :meth:`WebClient.open`:

* the URL is ``http`` or ``https``, without a user name or password, on an
  allowed port and not longer than the limit (:func:`parse_url`);
* the host is resolved here, **every** address of it must be public
  (:func:`public_address`) and none may be a server of the owner's, and the
  connection is made to the address that was checked. ``Host``, SNI and the
  certificate check use the name. So a name that answers differently the second
  time (DNS rebinding) changes nothing: there is no second time;
* redirects are followed here, one by one, each checked like a first request;
  another host needs the caller's word, and ``https`` never becomes ``http``;
* one time limit covers the whole request, however slowly the server sends;
* no cookies, no ``Referer``, no credentials, nothing kept between requests.

:meth:`WebClient.provider_get` is for the search provider alone, whose address
the owner configured (a SearXNG on one's own machine): no address rule there, and no
redirects, so its key goes nowhere else.
"""

from __future__ import annotations

import http.client
import ipaddress
import re
import socket
import ssl
import threading
import time
import urllib.request
import zlib
from base64 import b64encode
from collections.abc import Callable, Iterable, Iterator, Mapping
from dataclasses import dataclass, field
from typing import Any, Self
from urllib.parse import quote, unquote, urljoin, urlsplit

USER_AGENT = "Mozilla/5.0 (compatible; llm-gate-agent)"
DEFAULT_PORTS = (80, 443)
REDIRECTS = frozenset({301, 302, 303, 307, 308})
#: A redirect is the server's text, not the model's: signed links are long.
MAX_REDIRECT_CHARS = 8000
_CHUNK = 65536
_NAME = re.compile(
    r"(?=.{1,253}\Z)[a-z0-9_]([a-z0-9_-]*[a-z0-9_])?(\.[a-z0-9_]([a-z0-9_-]*[a-z0-9_])?)*"
)
_SAFE = "/%:@!$&'()*+,;=~-._?"

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address
Resolver = Callable[[str, int, float], list[str]]


class WebError(Exception):
    """A request that failed or was not made; the text is for the model."""


class HostNeedsPermission(WebError):
    """A redirect leads to a host the caller has not allowed yet."""

    def __init__(self, host: str) -> None:
        super().__init__(f"the page redirects to another host, {host}")
        self.host = host


@dataclass(frozen=True, slots=True)
class Target:
    scheme: str
    host: str  # lower case, punycode; an IPv6 address without brackets
    port: int
    path: str  # what goes on the request line, with the query

    @property
    def netloc(self) -> str:
        host = f"[{self.host}]" if ":" in self.host else self.host
        return host if self.port == _default_port(self.scheme) else f"{host}:{self.port}"

    @property
    def url(self) -> str:
        return f"{self.scheme}://{self.netloc}{self.path}"


def _default_port(scheme: str) -> int:
    return 443 if scheme == "https" else 80


def clean_host(host: str) -> str:
    """A host as it is compared and connected to; :class:`WebError` if it is none."""
    name = host.strip().lower().removesuffix(".")
    try:
        return str(ipaddress.ip_address(name.strip("[]")))
    except ValueError:
        pass
    try:
        name = name.encode("ascii").decode() if name.isascii() else name.encode("idna").decode()
    except UnicodeError as exc:
        raise WebError("the host name in the URL is not valid") from exc
    if not _NAME.fullmatch(name):
        raise WebError("the host name in the URL is not valid")
    return name


def parse_url(url: str, *, max_chars: int, ports: Iterable[int] = DEFAULT_PORTS) -> Target:
    """The parts of a URL that may be requested. The errors never repeat it."""
    text = url.strip()
    if len(text) > max_chars:
        raise WebError(
            f"the URL has {len(text)} characters, the limit is {max_chars}; use a shorter "
            "link to the same page (without tracking parameters)"
        )
    if re.search(r"[\x00-\x20\x7f-\xa0\\]", text):
        raise WebError("the URL contains a space, a control character or a backslash")
    try:
        parts = urlsplit(text)
        port = parts.port
    except ValueError as exc:
        raise WebError("this is not a valid URL") from exc
    scheme = parts.scheme.lower()
    if scheme not in ("http", "https") or not parts.netloc:
        raise WebError("give a full URL that starts with https:// or http://")
    if "@" in parts.netloc:
        raise WebError("a URL with a user name or password is not allowed; leave them out")
    host = clean_host(parts.hostname or "")
    port = _default_port(scheme) if port is None else port
    allowed = sorted(set(ports))
    if port not in allowed:
        raise WebError(
            f"port {port} is not allowed (web.ports: {', '.join(map(str, allowed))}); "
            "use another source"
        )
    path = quote(parts.path or "/", safe=_SAFE)
    if parts.query:
        path += "?" + quote(parts.query, safe=_SAFE)
    return Target(scheme, host, port, path)


# -- addresses ---------------------------------------------------------------------------

_NAT64 = ipaddress.ip_network("64:ff9b::/96")


def inner_address(address: str) -> str:
    """The server an address leads to: the IPv4 one inside an IPv4-mapped, NAT64 or
    6to4 address, else the address itself. ``address`` as it is when it is none."""
    try:
        ip: IPAddress = ipaddress.ip_address(address)
    except ValueError:
        return address
    if isinstance(ip, ipaddress.IPv6Address):
        if ip in _NAT64:
            return str(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF))
        return str(ip.ipv4_mapped or ip.sixtofour or ip)
    return str(ip)


def public_address(address: str) -> bool:
    """Is this an address of the public internet? Not loopback, private,
    link-local (cloud metadata), shared (CGNAT), multicast or reserved, nor an IPv6
    address that carries such an IPv4 one."""
    try:
        ip: IPAddress = ipaddress.ip_address(address)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.scope_id is not None or ip.is_site_local:
            return False
        if ip.teredo is not None:
            return False
        if (inner := inner_address(str(ip))) != str(ip):
            return public_address(inner)
    return ip.is_global and not (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    )


def system_resolver(host: str, port: int, timeout: float) -> list[str]:
    """The addresses of ``host``. In a thread, because ``getaddrinfo`` takes no time limit."""
    found: list[str] = []
    failed: list[Exception] = []

    def look() -> None:
        try:
            infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
            found.extend(dict.fromkeys(str(i[4][0]) for i in infos))
        except (OSError, UnicodeError) as exc:
            failed.append(exc)

    t = threading.Thread(target=look, daemon=True)
    t.start()
    t.join(timeout)
    if t.is_alive():
        raise WebError(f"the name {host} was not resolved within {timeout:.0f} s; try again later")
    if failed or not found:
        raise WebError(f"there is no host named {host}; check the URL or search for the page")
    return found


# -- one answer --------------------------------------------------------------------------


class _Cut(threading.Thread):
    """Ends a connection when the time for the whole request is up. A socket's own
    time limit starts again with every byte."""

    def __init__(self, seconds: float) -> None:
        super().__init__(daemon=True)
        self.seconds = seconds
        self.until = time.monotonic() + seconds
        self.sock: socket.socket | None = None
        self.expired = False
        self._done = threading.Event()
        self.start()

    def run(self) -> None:
        if self._done.wait(self.seconds):
            return
        self.expired = True
        if self.sock is not None:
            _shut(self.sock)

    def watch(self, sock: socket.socket) -> None:
        self.sock = sock
        if self.expired:  # it was too late for run() to see it
            _shut(sock)

    def left(self, most: float) -> float:
        return max(0.05, min(most, self.until - time.monotonic()))

    def stop(self) -> None:
        self._done.set()


def _shut(sock: socket.socket) -> None:
    try:
        # Not SSLSocket.shutdown, which takes the TLS state from under a reader.
        socket.socket.shutdown(sock, socket.SHUT_RDWR)
    except OSError:
        pass


@dataclass
class Answer:
    """A response whose body has not been read yet. Close it."""

    target: Target
    status: int
    headers: http.client.HTTPMessage
    _raw: http.client.HTTPResponse
    _conn: http.client.HTTPConnection
    _cut: _Cut
    received: int = 0  # bytes of the body that came over the network

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._cut.stop()
        self._raw.close()
        self._conn.close()

    @property
    def content_type(self) -> str:
        return self.headers.get_content_type() if self.headers.get("Content-Type") else ""

    @property
    def length(self) -> int | None:
        if self.headers.get("Transfer-Encoding"):
            return None
        value = (self.headers.get("Content-Length") or "").strip()
        return int(value) if value.isascii() and value.isdigit() else None

    def chunks(self) -> Iterator[bytes]:
        """The body as it was sent; :class:`WebError` when it breaks off."""
        while True:
            with _explained(self.target.host, self._cut):
                data = self._raw.read1(_CHUNK)
            if self._cut.expired:
                raise _timed_out(self.target.host, self._cut)
            if not data:
                break
            self.received += len(data)
            yield data
        if self.length is not None and self.received < self.length:
            raise WebError(
                f"the answer of {self.target.host} broke off after {self.received} of "
                f"{self.length} bytes; try again once"
            )

    def body(self, limit: int) -> tuple[bytes, bool]:
        """The first ``limit`` bytes of the body, unpacked if it was sent
        compressed, and whether there was more."""
        coding = (self.headers.get("Content-Encoding") or "identity").strip().lower()
        if coding not in ("identity", "gzip", "x-gzip", "deflate"):
            raise WebError(
                f"{self.target.host} sent the page in an encoding that is not read here; "
                "use another source"
            )
        unpack = None if coding == "identity" else _Unpack(coding == "deflate")
        out = bytearray()
        try:
            for data in self.chunks():
                out += data if unpack is None else unpack.feed(data, limit + 1 - len(out))
                if len(out) > limit or self.received > limit:
                    return bytes(out[:limit]), True
            if unpack is not None and unpack.unfinished:
                raise WebError(
                    f"the compressed answer of {self.target.host} broke off; try again once"
                )
        except zlib.error as exc:
            raise WebError(f"the compressed answer of {self.target.host} cannot be read") from exc
        return bytes(out), False


class _Unpack:
    """gzip, also of several members one after the other, and deflate, which some
    servers send without the zlib header."""

    def __init__(self, deflate: bool) -> None:
        self.deflate = deflate
        self.head = b""  # the first bytes, until there are enough to tell
        self.z: Any = None

    def feed(self, data: bytes, most: int) -> bytes:
        """At most ``most`` bytes; the caller stops when it gets as many."""
        if self.z is None:
            data = self.head = self.head + data
            if len(data) < 2:
                return b""
            bare = self.deflate and (data[0] & 15 != 8 or int.from_bytes(data[:2]) % 31 != 0)
            self.z = zlib.decompressobj(-15 if bare else 47)
        out = bytearray()
        while data and len(out) < most:
            if self.z.eof:
                # Another member; anything else after the end is no part of the page.
                if self.deflate or not data.startswith(b"\x1f"):
                    break
                self.z = zlib.decompressobj(47)
            out += self.z.decompress(data, most - len(out))
            data = self.z.unused_data
        return bytes(out)

    @property
    def unfinished(self) -> bool:
        return bool(self.head) and (self.z is None or not self.z.eof)


def _timed_out(host: str, cut: _Cut) -> WebError:
    return WebError(
        f"{host} did not finish its answer within {cut.seconds:.0f} s; try another source"
    )


class _explained:
    """Turns the errors of a connection into a :class:`WebError`."""

    def __init__(self, host: str, cut: _Cut) -> None:
        self.host, self.cut = host, cut

    def __enter__(self) -> None:
        return None

    def __exit__(self, kind: object, exc: BaseException | None, tb: object) -> None:
        if exc is None or isinstance(exc, WebError):
            return
        if not isinstance(exc, (OSError, ValueError, http.client.HTTPException)):
            return
        if self.cut.expired or isinstance(exc, TimeoutError):
            raise _timed_out(self.host, self.cut) from exc
        if isinstance(exc, ssl.SSLCertVerificationError):
            raise WebError(
                f"the certificate of {self.host} is not valid, so it was not asked; "
                "use another source"
            ) from exc
        raise WebError(
            f"the connection to {self.host} failed ({type(exc).__name__}); try another source"
        ) from exc


# -- the client --------------------------------------------------------------------------


@dataclass
class WebClient:
    """``address_ok`` and ``resolver`` are for tests, which have only 127.0.0.1:
    nothing in the configuration reaches them."""

    ports: tuple[int, ...] = DEFAULT_PORTS
    max_url_chars: int = 500
    max_redirects: int = 5
    connect_s: float = 10.0
    use_proxy: bool = False
    #: The gate and the model servers: refused by name and by address.
    own_hosts: frozenset[str] = frozenset()
    resolver: Resolver = system_resolver
    address_ok: Callable[[str], bool] = public_address
    ssl_context: ssl.SSLContext = field(default_factory=ssl.create_default_context)

    def parse(self, url: str) -> Target:
        return parse_url(url, max_chars=self.max_url_chars, ports=self.ports)

    def addresses(self, target: Target, timeout: float) -> list[str]:
        """The addresses to connect to; :class:`WebError` unless all may be."""
        refused = WebError(
            f"{target.host} is not on the public internet (or is a server of the owner's), and "
            "the web tools reach nothing else; use another source"
        )
        own = {inner_address(h) for h in self.own_hosts}
        if inner_address(target.host) in own:
            raise refused
        try:
            found = [str(ipaddress.ip_address(target.host))]
        except ValueError:
            found = self.resolver(target.host, target.port, timeout)
        if not found or not all(self.address_ok(a) for a in found):
            raise refused
        if own and {inner_address(a) for a in found} & self._own_addresses(timeout):
            raise refused
        return found

    def _own_addresses(self, timeout: float) -> set[str]:
        out: set[str] = set()
        for host in self.own_hosts:
            try:
                out.add(inner_address(str(ipaddress.ip_address(host))))
            except ValueError:
                try:
                    out.update(map(inner_address, self.resolver(host, 443, timeout)))
                except WebError:
                    continue  # it leads nowhere now
        return out

    def open(
        self,
        url: str,
        *,
        may_visit: Callable[[str], None],
        total_s: float,
        accept: str = "*/*",
    ) -> Answer:
        """``GET url``. ``may_visit(host)`` is asked before a redirect to another
        host is followed and raises when it is not allowed."""
        target = self.parse(url)
        first = target.host
        cut = _Cut(total_s)
        try:
            for _ in range(self.max_redirects + 1):
                addresses = self.addresses(target, cut.left(self.connect_s))
                answer = self._get(target, addresses, {"Accept": accept}, cut)
                location = answer.headers.get("Location")
                if answer.status not in REDIRECTS or not location:
                    return answer
                answer._raw.close()
                answer._conn.close()
                target = self._next(target, location)
                if target.host != first:
                    may_visit(target.host)
            raise WebError(
                f"{first} redirected more than {self.max_redirects} times; use another source"
            )
        except BaseException:
            cut.stop()
            raise

    def _next(self, target: Target, location: str) -> Target:
        # http.client reads headers as Latin-1; servers send UTF-8.
        try:
            location = location.encode("latin-1").decode("utf-8")
        except UnicodeError:
            pass
        try:
            joined = urljoin(target.url, location.strip())
            new = parse_url(joined, max_chars=MAX_REDIRECT_CHARS, ports=self.ports)
        except (ValueError, WebError) as exc:
            raise WebError(
                f"{target.host} redirects to an address that is not allowed ({exc})"
            ) from exc
        if target.scheme == "https" and new.scheme == "http":
            raise WebError(f"{target.host} redirects from https to plain http; use another source")
        return new

    # -- one request -------------------------------------------------------------------
    def _get(
        self, target: Target, addresses: list[str], headers: Mapping[str, str], cut: _Cut
    ) -> Answer:
        proxy = self._proxy(target) if self.use_proxy else None
        line = target.path
        extra: dict[str, str] = {}
        conn = http.client.HTTPConnection(target.host, target.port)
        with _explained(target.host, cut):
            try:
                if proxy is None:
                    conn.sock = self._connect(addresses, target.port, cut)
                else:
                    phost, pport, auth = proxy
                    conn.sock = self._connect([phost], pport, cut)
                    if target.scheme == "https":
                        _tunnel(conn.sock, addresses[0], target.port, auth)
                    else:
                        line = target.url  # the proxy looks the name up itself
                        extra = {"Proxy-Authorization": auth} if auth else {}
                if target.scheme == "https":
                    conn.sock = tls = self.ssl_context.wrap_socket(
                        conn.sock, server_hostname=target.host, do_handshake_on_connect=False
                    )
                    cut.watch(tls)
                    tls.do_handshake()
                conn.putrequest("GET", line, skip_host=True, skip_accept_encoding=True)
                sent = {
                    "Host": target.netloc,
                    "User-Agent": USER_AGENT,
                    "Accept-Encoding": "identity",
                    "Connection": "close",
                    **headers,
                    **extra,
                }
                for k, v in sent.items():
                    conn.putheader(k, v)
                conn.endheaders()
                raw = conn.getresponse()
            except BaseException:
                conn.close()
                raise
        return Answer(target, raw.status, raw.headers, raw, conn, cut)

    def _connect(self, addresses: list[str], port: int, cut: _Cut) -> socket.socket:
        error: OSError = OSError("no address")
        for address in addresses[:4]:
            try:
                sock = socket.create_connection((address, port), cut.left(self.connect_s))
            except OSError as exc:
                error = exc
                continue
            sock.settimeout(max(0.05, cut.seconds))
            cut.watch(sock)
            return sock
        raise error

    @staticmethod
    def _proxy(target: Target) -> tuple[str, int, str] | None:
        """Host, port and ``Proxy-Authorization`` from the usual variables."""
        found = urllib.request.getproxies_environment().get(target.scheme)
        if not found or urllib.request.proxy_bypass_environment(target.host):  # type: ignore[attr-defined]
            return None
        parts = urlsplit(found if "://" in found else f"http://{found}")
        if parts.scheme != "http" or not parts.hostname:
            raise WebError("the proxy set in the environment is not an http:// one; tell the owner")
        auth = ""
        if parts.username is not None:
            pair = f"{unquote(parts.username)}:{unquote(parts.password or '')}"
            auth = "Basic " + b64encode(pair.encode()).decode()
        return parts.hostname, parts.port or 80, auth

    # -- the search provider -----------------------------------------------------------
    def provider_get(
        self, url: str, *, headers: Mapping[str, str], limit: int, total_s: float
    ) -> tuple[int, bytes]:
        """Status and body of a configured provider's answer. A redirect is an
        answer like any other: the key in ``headers`` stays with this host."""
        parts = urlsplit(url)
        target = Target(
            parts.scheme,
            clean_host(parts.hostname or ""),
            parts.port or _default_port(parts.scheme),
            (parts.path or "/") + (f"?{parts.query}" if parts.query else ""),
        )
        cut = _Cut(total_s)
        try:
            found = self.resolver(target.host, target.port, cut.left(self.connect_s))
            with self._get(target, found, {"Accept": "application/json", **headers}, cut) as got:
                return got.status, got.body(limit)[0]
        finally:
            cut.stop()


def _tunnel(sock: socket.socket, address: str, port: int, auth: str) -> None:
    """Ask a proxy for a connection to the address that was checked."""
    where = f"[{address}]:{port}" if ":" in address else f"{address}:{port}"
    lines = [f"CONNECT {where} HTTP/1.1", f"Host: {where}"]
    if auth:
        lines.append(f"Proxy-Authorization: {auth}")
    sock.sendall(("\r\n".join(lines) + "\r\n\r\n").encode("ascii"))
    head = b""
    while not head.endswith(b"\r\n\r\n"):
        byte = sock.recv(1)  # not one byte of what follows
        if not byte or len(head) > 16384:
            raise ConnectionError("the proxy gave no answer")
        head += byte
    if head.split(b" ", 2)[1:2] != [b"200"]:
        raise ConnectionError("the proxy refused the connection")


__all__ = [
    "DEFAULT_PORTS",
    "Answer",
    "HostNeedsPermission",
    "Target",
    "WebClient",
    "WebError",
    "clean_host",
    "inner_address",
    "parse_url",
    "public_address",
    "system_resolver",
]

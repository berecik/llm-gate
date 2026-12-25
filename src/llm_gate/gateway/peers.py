# SPDX-License-Identifier: AGPL-3.0-or-later
"""The knowledge search of other gateways (``rag.yaml peers``, docs/KNOWLEDGE.md §5).

After its own search the gateway asks each peer (a mesh resource of ``kind: gate``) in
parallel, within one short time for all of them. Only :func:`question` goes there, and only
when :func:`stays_here` agrees: somebody said that the question is not private, or its project
is of class ``shareable``, and nothing speaks against it. A
peer answers with shareable passages; what it sends is another machine's text, so it is
checked field by field and marked ``remote``. A peer that fails is named in the answer and
left alone for a while; it is never an error for the caller.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import logging
import math
import os
import re
import socket
import ssl
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from fnmatch import fnmatchcase
from itertools import zip_longest
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlsplit

from llm_gate.agent.webtext import visible
from llm_gate.gateway.private_work import strings
from llm_gate.knowledge.secrets import redact
from llm_gate.limits import amount, count
from llm_gate.mesh import HOP_HEADER, Resource

log = logging.getLogger("llm_gate.gateway")

LOCAL_NODE = "local"  # the name of this node when mesh.yaml has no `self:`
SEARCH_PATH = "/v1/rag/search"
TIMEOUT_S = 2.0
MAX_HITS = 3
DOWN_S = 30.0  # how long a peer that failed is not asked again
MAX_ANSWER = 2_000_000  # bytes
MAX_TEXT = 8_000  # characters of one passage
MAX_FIELD = 500
MAX_ASKED = 50  # the most passages one search may ask for (server.py)
OK, TIMEOUT, REFUSED, ERROR = "ok", "timeout", "refused", "error"


class PeerSearch:
    """The peers of this gateway. ``environ``: where their tokens are."""

    def __init__(
        self,
        peers: Sequence[Resource],
        *,
        timeout_s: float = TIMEOUT_S,
        max_hits: int = MAX_HITS,
        environ: Mapping[str, str] | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.peers = tuple(peers)
        self.timeout_s, self.max_hits = timeout_s, max_hits
        self._environ = os.environ if environ is None else environ
        self._clock = clock
        self._down: dict[str, tuple[float, str]] = {}  # name → until when, and why

    @classmethod
    def from_config(cls, rag: Any, mesh: Any, **kw: Any) -> PeerSearch | None:
        """``rag.yaml peers``; None when it names no usable one. A setting that is no
        number, or a list that is none, is a :class:`ValueError`."""
        names = rag.get("peers") or []
        if not isinstance(names, list):
            raise ValueError("rag.yaml peers must be a list of names")  # noqa: TRY004
        own = rag.get("peer_search") or {}
        found = []
        for name in dict.fromkeys(str(n) for n in names):
            res = mesh.resource("llm", name)
            if res is None or not res.is_gate or not res.urls or res.attrs.get("cloud"):
                log.warning(
                    "gateway: rag.yaml peers: %s is no mesh llm resource of kind gate", name
                )
                continue
            found.append(res)
        if not found:
            return None
        return cls(
            found,
            timeout_s=amount(own.get("timeout_s", TIMEOUT_S), "rag.yaml peer_search.timeout_s"),
            max_hits=count(own.get("max_hits", MAX_HITS), "rag.yaml peer_search.max_hits"),
            **kw,
        )

    def ask(
        self, body: Mapping[str, Any], *, keep: Callable[[Mapping[str, Any]], bool] | None = None
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """The passages of all peers, and per peer ``{name, node, status, hits}``. Takes no
        longer than ``timeout_s``, whatever they do. ``keep``: which passages count."""
        # ASCII: a query may hold half of a surrogate pair, which UTF-8 cannot.
        payload = json.dumps(body, ensure_ascii=True).encode("ascii")
        until = time.monotonic() + self.timeout_s
        got: dict[str, tuple[str, list[dict[str, Any]]]] = {}
        lines = _Lines()

        def one(peer: Resource) -> None:
            try:
                answer = self._ask(peer, payload, until, lines)
            except TimeoutError:
                answer = TIMEOUT, []
            except Exception as exc:  # noqa: BLE001 — a peer's failure is never the caller's
                log.info("gateway: search at %s failed (%s)", peer.name, type(exc).__name__)
                answer = ERROR, []
            got[peer.name] = answer

        threads = []
        for p in self.peers:
            since, why = self._down.get(p.name, (0.0, ""))
            if why and self._clock() < since:
                got[p.name] = why, []
                continue
            # A daemon: one that hangs in a name lookup must not hold up a stop.
            t = threading.Thread(target=one, args=(p,), daemon=True, name=f"peer-{p.name}")
            t.start()
            threads.append((p, t))
        for _p, t in threads:
            t.join(max(0.0, until - time.monotonic()))
        answers = {p.name: got.get(p.name, (TIMEOUT, [])) for p in self.peers}
        lines.cut()  # whoever still waits for a peer stops now
        for p, _t in threads:
            status = answers[p.name][0]
            if status == OK:
                self._down.pop(p.name, None)
            else:
                self._down[p.name] = (self._clock() + DOWN_S, status)
        told, hits = [], []
        for p in self.peers:
            status, found = answers[p.name]
            found = [h for h in found if keep is None or keep(h)]
            hits += found
            told.append({"name": p.name, "node": p.node, "status": status, "hits": len(found)})
        return hits, told

    def _ask(
        self, peer: Resource, payload: bytes, until: float, lines: _Lines
    ) -> tuple[str, list[dict[str, Any]]]:
        headers = {"Content-Type": "application/json", HOP_HEADER: "1"}
        if token := peer.token(self._environ):
            headers["Authorization"] = f"Bearer {token}"
        failed: Exception | None = None
        for n, url in enumerate(peer.urls):
            left = until - time.monotonic()
            if left <= 0:
                raise TimeoutError
            try:
                # The addresses share the time, so that a silent one leaves some.
                raw_sock = _dial(url, time.monotonic() + left / (len(peer.urls) - n))
            except OSError as exc:
                failed = exc
                continue
            with lines.watched(raw_sock) as sock:
                conn, prefix = _connection(url, sock, until)
                try:
                    status, raw = _exchange(conn, prefix + SEARCH_PATH, payload, headers, until)
                finally:
                    conn.close()
            if status in (400, 401, 403, 429):
                return REFUSED, []
            if status != 200:
                return ERROR, []
            data = json.loads(raw)
            rows = data.get("data") if isinstance(data, dict) else None
            if not isinstance(rows, list):
                return ERROR, []
            return OK, [h for r in rows[:MAX_ASKED] if (h := remote_hit(r, peer.node)) is not None]
        raise failed or TimeoutError


class _Lines:
    """The connections of one search. :meth:`cut` ends all of them, so that a thread which
    reads from a peer that sends a byte now and then does not outlive the search. (A name
    lookup cannot be ended: it takes as long as the system's resolver does.)"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._open: set[socket.socket] = set()
        self._over = False

    @contextmanager
    def watched(self, sock: socket.socket) -> Iterator[socket.socket]:
        # A second handle: TLS takes the first one over.
        try:
            handle = sock.dup()
        except OSError:
            sock.close()
            raise
        with self._lock:
            over = self._over
            if not over:
                self._open.add(handle)
        try:
            if over:
                raise TimeoutError
            yield sock
        finally:
            with self._lock:
                self._open.discard(handle)
            handle.close()
            sock.close()

    def cut(self) -> None:
        with self._lock:
            self._over = True
            for handle in self._open:
                try:
                    handle.shutdown(socket.SHUT_RDWR)
                except OSError:
                    pass


def _dial(url: str, until: float) -> socket.socket:
    """A connection to the first address of ``url`` that takes one, before ``until``."""
    at = urlsplit(url)
    port = at.port or (443 if at.scheme == "https" else 80)
    failed: OSError = TimeoutError()
    found = socket.getaddrinfo(at.hostname or "", port, type=socket.SOCK_STREAM)
    for n, (family, kind, proto, _name, address) in enumerate(found):
        if (left := until - time.monotonic()) <= 0:
            raise TimeoutError
        sock = socket.socket(family, kind, proto)
        try:
            sock.settimeout(left / (len(found) - n))
            sock.connect(address)
        except OSError as exc:
            sock.close()
            failed = exc
            continue
        return sock
    raise failed


def _connection(
    url: str, sock: socket.socket, until: float
) -> tuple[http.client.HTTPConnection, str]:
    """An HTTP connection over ``sock``, and the path of ``url``."""
    at = urlsplit(url)
    host = at.hostname or ""
    conn: http.client.HTTPConnection
    if at.scheme == "https":
        sock.settimeout(max(0.001, until - time.monotonic()))
        conn = http.client.HTTPSConnection(host, at.port)
        conn.sock = ssl.create_default_context().wrap_socket(sock, server_hostname=host)
    else:
        conn = http.client.HTTPConnection(host, at.port)
        conn.sock = sock
    return conn, at.path.rstrip("/")


def _exchange(
    conn: http.client.HTTPConnection,
    path: str,
    payload: bytes,
    headers: Mapping[str, str],
    until: float,
) -> tuple[int, bytes]:
    """One POST; a redirect is an answer like any other, so the token stays here."""
    sock = conn.sock
    assert sock is not None

    def left() -> float:
        if (s := until - time.monotonic()) <= 0:
            raise TimeoutError
        return s

    sock.settimeout(left())
    conn.request("POST", path, body=payload, headers=dict(headers))
    resp = conn.getresponse()
    raw = bytearray()
    while True:
        # The answer's last bytes close the socket under us: nothing is left to time then.
        if sock.fileno() >= 0:
            sock.settimeout(left())
        if not (piece := resp.read1(65536)):
            return resp.status, bytes(raw)
        raw += piece
        if len(raw) > MAX_ANSWER:
            raise ValueError("the answer is too long")


# -- what a peer sends ---------------------------------------------------------------------


def _line(value: Any) -> str:
    """A field that is shown on one line: it must not be able to start another."""
    text = redact(value[:MAX_FIELD]) if isinstance(value, str) else ""
    return "".join(c if c.isprintable() else " " for c in text)


def _number(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, int | float) or not math.isfinite(value):
        return None
    return min(1.0, max(0.0, float(value)))


def clean(text: str) -> str:
    """Text of another machine without what moves a cursor, turns text around or is unseen."""
    return visible(text.replace("\r\n", "\n").replace("\r", "\n"))


def remote_hit(row: Any, node: str) -> dict[str, Any] | None:
    """A passage of another gateway in the shape of one's own, with ``node`` and ``remote``.
    None for one without text, or not plainly marked as shareable: it must not be here."""
    if not isinstance(row, dict) or row.get("private") is not False:
        return None
    text, lines = row.get("text"), row.get("lines")
    if not isinstance(text, str) or not clean(text[:MAX_TEXT]).strip():
        return None
    ok = isinstance(lines, list) and len(lines) == 2 and all(type(n) is int for n in lines)
    names = ("source", "path", "title", "project", "relpath", "language", "symbol", "kind")
    return {
        "id": None,  # a number of the other index
        **{k: _line(row.get(k)) for k in (*names, "commit_date")},
        "lines": list(lines) if ok and isinstance(lines, list) else [0, 0],
        "text": redact(clean(text[:MAX_TEXT])),
        "private": False,
        "score": _number(row.get("score")) or 0.0,
        "cos": _number(row.get("cos")),
        "node": node,
        "remote": True,
    }


def merged(
    own: list[dict[str, Any]], remote: list[dict[str, Any]], top_k: int, most: int
) -> list[dict[str, Any]]:
    """At most ``top_k`` of both, by rank: the best one here, the best one of the peers, the
    second one here, and so on. The peers take turns, each in its own order. Their scores do
    not count: another index has another scale, and a peer could claim any number. While
    there is something of one's own, at most half are from peers; never more than ``most``.
    The same text counts once, and one's own copy of it is kept."""

    def key(h: Mapping[str, Any]) -> bytes:
        return hashlib.sha256(" ".join(str(h["text"]).split()).encode("utf-8", "replace")).digest()

    by_node: dict[Any, list[dict[str, Any]]] = {}
    for h in remote:
        by_node.setdefault(h.get("node"), []).append(h)
    most = min(most, top_k // 2 if own else top_k)
    seen = {key(h) for h in own}
    taken: list[dict[str, Any]] = []
    for turn in zip_longest(*by_node.values()):
        for h in turn:
            if h is not None and len(taken) < most and (k := key(h)) not in seen:
                seen.add(k)
                taken.append(h)
    pairs = zip_longest(own, taken)
    return [h for pair in pairs for h in pair if h is not None][:top_k]


def who_answered(node: str, asked: Sequence[Mapping[str, Any]]) -> list[str]:
    return [node, *(str(p["node"]) for p in asked if p["status"] == OK)]


def told(asked: Sequence[Mapping[str, Any]]) -> str:
    """How the peers answered, to go behind the words that say what was searched."""
    return "".join(
        f"; {p['node']}: {p['hits']} passage(s)"
        if p["status"] == OK
        else f"; {p['node']} did not answer ({p['status']})"
        for p in asked
    )


# -- what a peer gets of one's own -----------------------------------------------------------


def shown_to_peer(h: Mapping[str, Any]) -> dict[str, Any]:
    """A passage of this node as another gateway gets it: no absolute path and no name of
    the user, only where the file is in its project or source."""
    full, home = PurePosixPath(str(h.get("path") or "")), Path.home()
    head, sep, rest = str(h.get("title") or "").partition(" › ")
    # Without a project the place in the source is in the title only: FOLDER/PLACE.
    place = str(h.get("relpath") or "") or head.partition("/")[2]
    if not place or place.startswith("/") or not str(full).endswith(f"/{place}"):
        place = full.name
    if full.is_relative_to(home):  # a source that begins above the home folder
        place = min(place, str(full.relative_to(home)), key=len)
    project = str(h.get("project") or "")
    project = "" if project == home.name else project
    head = project if h.get("kind") == "commit" else place
    return {
        **h,
        "id": None,
        "path": place,
        "relpath": place,
        "project": project,
        "title": head + sep + rest,
        "text": str(h.get("text") or "").replace(str(full), place),
    }


def path_matches(h: Mapping[str, Any], patterns: Sequence[str]) -> bool:
    """Does a passage as :func:`shown_to_peer` match the ``path`` filter? The index compares
    the absolute path too, so without this a peer could find that out by guessing."""
    names = (str(h["path"]), f"{h['project']}/{h['path']}")
    globs = [p if set("*?[") & set(p) else p + "*" for p in patterns]
    return any(fnmatchcase(n, g) for n in names for g in globs)


# -- what may be asked there ----------------------------------------------------------------


def question(query: str, top_k: int, filters: Mapping[str, Any]) -> dict[str, Any]:
    """All that a peer is told. Names of projects and sources are this node's own: they do
    not go there, the passages that come back are chosen by them here."""
    return {
        "query": query,
        "top_k": top_k,
        **{k: filters[k] for k in ("language", "kind", "path") if filters.get(k)},
    }


def stays_here(knowledge: Any, work: Any, body: Mapping[str, Any], asked: Mapping[str, Any]) -> str:
    """Why the question of the search ``body`` must not go to another gateway; ``""`` = it
    may. ``asked``: what would be sent (:func:`question`).

    Two things are needed. Somebody says that it is not private: the caller
    (``peers: true``), or the class of the project and of the folder it names, which must be
    ``shareable``. And nothing says that it is: that is judged with all that is known here,
    also what the caller may not see, for the folder and each project by itself, and no
    ``peers: true`` helps against it. What cannot be judged stays here."""
    try:
        return _veto(knowledge, work, body, asked) or _unsaid(knowledge, body)
    except Exception as exc:  # noqa: BLE001 — not judged = private
        return f"it could not be judged ({type(exc).__name__})"


def _named(body: Mapping[str, Any]) -> tuple[list[str], str]:
    """The projects and the folder that a search names."""
    projects = body.get("project") or []
    return [projects] if isinstance(projects, str) else list(projects), str(
        body.get("project_path") or ""
    )


def _veto(knowledge: Any, work: Any, body: Mapping[str, Any], asked: Mapping[str, Any]) -> str:
    if body.get("include_private"):
        return "it asks for private passages"
    if set(body.get("sources") or ()) & knowledge.private_sources():
        return "it is about a private source"
    if any(redact(s) != s for s in strings(asked)):
        return "it holds something that looks like a secret"
    if paths := asked.get("path"):
        home = str(Path.home()).strip("/")
        if any(re.match(r"\s*([/~\\]|[A-Za-z]:)", p) or home in p for p in paths):
            return "its path filter is not relative"
        if knowledge.private_at(paths):
            return "its path filter matches a private source"
    if work.why_local([{"role": "user", "content": asked["query"]}], code=True):
        return "it quotes a private answer"
    projects, folder = _named(body)
    if name := body.get("project_name"):
        projects.append(str(name))
    if folder:
        if not folder.startswith("/"):
            return "its folder is not an absolute path"
        projects += knowledge.projects_at(folder, include_private=True)
    if any(knowledge.standing(p) == "private" for p in projects):
        return "its project has private passages"
    folders = [Path(folder)] if folder else []
    folders += [f for p in projects for f in knowledge.folders_of(p)]
    if any(knowledge.in_private_source(f) for f in folders):
        return "its folder belongs to a private source"
    return _private_class(folders)


def _unsaid(knowledge: Any, body: Mapping[str, Any]) -> str:
    """``""`` when somebody said that the question is not private."""
    if body.get("peers") is True:
        return ""
    projects, folder = _named(body)
    if not projects and not folder:
        return "nobody said that it is not private"
    folders = [Path(folder)] if folder else []
    for p in projects:
        if not (found := knowledge.folders_of(p)):
            return "its project is not known here"
        folders += found
    return "" if all(_shareable(f) for f in folders) else "its project is not marked shareable"


def _shareable(folder: Path) -> bool:
    """Is ``folder`` in a project of class ``shareable``? The rule for Claude, without
    ``cascade.privacy.allow_cloud``: that is a word about Claude, not about other gateways."""
    from llm_gate.agent.cloud import fallback_allowed
    from llm_gate.agent.settings import agent_config

    cascade = dict(agent_config().get("cascade") or {})
    cascade["privacy"] = {**(cascade.get("privacy") or {}), "allow_cloud": []}
    return fallback_allowed(folder, {"cascade": cascade})[0]


def _private_class(folders: Sequence[Path]) -> str:
    """By the classes of the cascade (docs/CASCADE.md §4), as for the agent's web tools:
    ``private``, ``client`` and whatever ``cascade.privacy.local_only`` names, also of a
    project inside. What cannot be classified is private."""
    if not folders:
        return ""
    from llm_gate.agent import cascade as c
    from llm_gate.agent.cloud import _listed_projects
    from llm_gate.agent.settings import agent_config

    try:
        cc = c.CascadeConfig.from_config(agent_config().get("cascade"))
        local = {"private", "client", *cc.privacy_local_only}
        inner = [c._real(p) for p in _listed_projects(cc)]
        for folder in {c._real(f) for f in folders}:
            for p in (folder, *(p for p in inner if folder in p.parents)):
                if c.classify_project(p, cc)[0] in local:
                    return "its project is of a private class"
    except Exception as exc:  # noqa: BLE001 — not classified = private
        return f"the class of its project could not be read ({type(exc).__name__})"
    return ""


__all__ = [
    "LOCAL_NODE",
    "PeerSearch",
    "clean",
    "merged",
    "path_matches",
    "question",
    "remote_hit",
    "shown_to_peer",
    "stays_here",
    "told",
    "who_answered",
]

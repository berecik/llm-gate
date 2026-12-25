# SPDX-License-Identifier: AGPL-3.0-or-later
"""Coding models through the gateway, untouched.

The conversation path (:class:`~.server.Gateway`) rebuilds a request as plain
text for the chat backends; a coding agent needs the opposite: its ``tools``,
``tool_choice``, tool-call and tool-result messages, sampling fields and the
upstream's ``reasoning_content`` / ``usage`` must cross the gateway as they are,
and a stream must reach the client chunk by chunk.

* A **code model** (``llm.yaml gateway.code_models``, e.g. ``gate-code``) names
  an ordered list of upstreams: mesh ``llm`` resources of ``kind: openai`` (an
  OpenAI-compatible llama-server), each with its ``url`` and ``fallback_urls``
  (e.g. a laptop: a direct cable first, the VPN address next). The request body is forwarded
  byte-for-byte apart from ``model`` (the upstream's alias) and the gateway's
  own ``x_rag`` field.
* **Failover only before the first byte**: a refused or timed-out connection, or
  a 404/408/429/5xx answer, moves on to the next URL / upstream. Once the first
  line of the answer has reached the client, a break is reported in-stream as an
  SSE ``error`` event — never re-asked elsewhere. A URL whose connection failed is
  skipped for ``down_ttl_s`` so a sleeping laptop costs one timeout, not one per
  turn. There is no separate probe: a socket-activated model server
  accepts the connection and answers once its model is loaded.
* **RAG is opt-in** (model ``rag: first``, the ``<model>+rag`` name, or the
  request field ``x_rag``): passages for the *first* user message are appended
  to that message, and remembered, so every later turn of the session sends the
  same bytes in the same place and the upstream's prompt cache keeps its prefix.
  Agents should prefer the MCP tool ``search_knowledge``.
* **Privacy**: upstreams are local machines (a mesh resource marked ``cloud:
  true`` is refused). Private passages are added only when the model allows it
  (``rag_private: true``) *and* the caller is in ``gateway.private_from``.
* **Cloud fallback** (only for a model with ``cloud_fallback: true``): when no
  upstream answers, Claude may (:mod:`.cloud_code`), but only for a request
  whose caller sent ``X-LLM-Gate-Cloud: allow`` and whose conversation holds
  nothing private that this gateway put there. A conversation it can't vouch for
  (a restart, say) counts as private. ``gateway.cloud_models`` are routes that
  go to Claude directly, for the evaluation harness: same header, same rule, not
  listed in ``/v1/models``.
* Never takes the conversation path's locks: a long coding stream doesn't
  wait for a conversation turn and a conversation doesn't wait for it.
* Logs metadata only: model, upstream, status, tokens, cached tokens, timings.
"""

from __future__ import annotations

import hashlib
import http.client
import ipaddress
import json
import logging
import math
import os
import socket
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler
from typing import Any
from urllib.parse import urlsplit

from llm_gate.gateway.cloud_code import (
    CLOUD_HEADER,
    COST_HEADER,
    PURPOSE_EVAL,
    CloudCoder,
    CloudRefused,
    CloudReply,
    CloudRoute,
    header_allows,
    max_usd,
)
from llm_gate.gateway.logtext import MESSAGE_CHARS, shown
from llm_gate.gateway.private_work import PrivateWork, answer_message, answer_text, strings
from llm_gate.gateway.usage_log import ToolCalls, UsageLog
from llm_gate.mesh import own_address
from llm_gate.slots import PRIORITY_HEADER, Slots, slot_of

log = logging.getLogger("llm_gate.gateway")

RAG_SUFFIX = "+rag"
PRIVATE_WEIGHTS_HEADER = "X-LLM-Gate-Private-Weights"  # on answers of such a model
RAG_MODES = ("off", "first")
# 404 = a model alias missing mid-switch, 408/429 = busy, 5xx = loading / broken.
FAILOVER_STATUS = frozenset({404, 408, 429, 500, 502, 503, 504})
CHAT_PATH = "/v1/chat/completions"
WANT_EVERY_S = 10.0  # between two marks that a person needs a GPU
NO_SERVER = "no model server answered"  # all that a named client is told
# Characters per token where nothing was reported, as for a cloud stream that broke off
# (llm/anthropic_llm.py).
CHARS_PER_TOKEN = 3


class NoUpstream(Exception):
    """No upstream of a code model answered (→ HTTP 503)."""


@dataclass(frozen=True)
class Upstream:
    """One OpenAI-compatible model server, reachable at the first of ``urls``."""

    name: str
    urls: tuple[str, ...]
    model: str = ""
    token: str = field(default="", repr=False)
    slot: str = ""  # its GPU's slot (llm_gate.slots)
    node: str = ""  # its machine in the mesh


@dataclass(frozen=True)
class CodeModel:
    """A served coding model: upstreams in order, and its RAG policy."""

    name: str
    upstreams: tuple[Upstream, ...]
    rag: str = "off"  # off | first
    rag_private: bool = False  # private passages for private_from callers
    cloud_fallback: bool = False  # Claude when no upstream answers (cloud_code.py)
    cloud: CloudRoute | None = None  # a gateway.cloud_models route: Claude only
    # Tuned on private material, which it may recite: every conversation with it
    # is private.
    private_weights: bool = False


@dataclass(frozen=True)
class Timeouts:
    connect_s: float = 3.0  # a sleeping laptop costs this, once per down_ttl_s
    first_byte_s: float = 600.0  # cold model load + a long prompt
    idle_s: float = 300.0  # silence between two chunks of an answer
    down_ttl_s: float = 30.0  # a URL that refused is skipped this long

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None) -> Timeouts:
        c = dict(cfg or {})
        d = cls()
        return cls(
            connect_s=float(c.get("connect_timeout_s", d.connect_s)),
            first_byte_s=float(c.get("first_byte_timeout_s", d.first_byte_s)),
            idle_s=float(c.get("idle_timeout_s", d.idle_s)),
            down_ttl_s=float(c.get("down_ttl_s", d.down_ttl_s)),
        )


def code_models_from_config(
    models_cfg: Mapping[str, Any] | None,
    mesh: Any,
    *,
    reserved: Sequence[str] = (),
    env: Mapping[str, str] | None = None,
) -> dict[str, CodeModel]:
    """``gateway.code_models`` + the mesh registry → served code models.

    An upstream must be a mesh ``llm`` resource with ``kind: openai`` and a URL;
    one marked ``cloud: true`` is refused (this path never leaves the owner's
    machines). A model whose upstreams all fail to resolve is left out."""
    environ = os.environ if env is None else env
    out: dict[str, CodeModel] = {}
    for name, spec in (models_cfg or {}).items():
        name = str(name)
        if name in reserved or name.endswith(RAG_SUFFIX) or not isinstance(spec, Mapping):
            log.warning("gateway: code model %r skipped (reserved name or bad entry)", name)
            continue
        ups: list[Upstream] = []
        for uname in spec.get("upstreams") or ():
            res = None
            try:
                res = mesh.resource("llm", str(uname)) if mesh is not None else None
            except Exception:  # noqa: BLE001 — a bad mesh = no upstream
                res = None
            attrs: dict[str, Any] = dict(getattr(res, "attrs", {}) or {}) if res else {}
            if res is None or getattr(res, "kind", "") != "openai" or not getattr(res, "url", ""):
                log.warning(
                    "gateway: %s: upstream %s is not a mesh llm/openai resource", name, uname
                )
                continue
            if attrs.get("cloud"):
                log.warning("gateway: %s: upstream %s is a cloud service — refused", name, uname)
                continue
            urls = (str(res.url), *(str(u) for u in attrs.get("fallback_urls") or ()))
            token_env = str(attrs.get("token_env", "") or "")
            ups.append(
                Upstream(
                    str(uname),
                    tuple(u.rstrip("/") for u in urls),
                    model=str(attrs.get("model", "") or ""),
                    token=environ.get(token_env, "") if token_env else "",
                    slot=slot_of(attrs),
                    node=str(getattr(res, "node", "") or ""),
                )
            )
        if not ups:
            log.warning("gateway: code model %s has no usable upstream — not served", name)
            continue
        rag = str(spec.get("rag", "off") or "off")
        if rag not in RAG_MODES:
            log.warning("gateway: %s: rag %r unknown — off", name, rag)
            rag = "off"
        out[name] = CodeModel(
            name,
            tuple(ups),
            rag=rag,
            rag_private=bool(spec.get("rag_private", False)),
            cloud_fallback=spec.get("cloud_fallback") is True,
            # Anything but a plain "no" counts: a typo must not open the cloud.
            private_weights=spec.get("private_weights") not in (None, False),
        )
    return _spread_private_weights(out)


def _spread_private_weights(models: dict[str, CodeModel]) -> dict[str, CodeModel]:
    """A server that answers for a model with private weights has them under every
    name: the other models it is an upstream of count the same."""
    tuned = [up for m in models.values() if m.private_weights for up in m.upstreams]
    for name, m in models.items():
        if not m.private_weights and any(same_server(a, b) for a in m.upstreams for b in tuned):
            log.warning(
                "gateway: %s shares a server with a model of private_weights: also private", name
            )
            models[name] = replace(m, private_weights=True)
    return models


def _place(url: str) -> tuple[str, int] | None:
    """Host and port of ``url``; None when it cannot be read."""
    try:
        p = urlsplit(url if "://" in url else f"//{url}")
        host = (p.hostname or "").rstrip(".")
        return (host, p.port or (443 if p.scheme == "https" else 80)) if host else None
    except ValueError:
        return None


def _addresses(host: str) -> set[str] | None:
    """What ``host`` stands for, every address of this machine as ``self``; None when
    that cannot be found out."""
    if host == "localhost" or host.endswith(".localhost"):
        return {"self"}
    out = set()
    try:
        for found in socket.getaddrinfo(host, None):
            ip = ipaddress.ip_address(str(found[4][0]).split("%")[0])
            if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
                ip = ip.ipv4_mapped
            out.add("self" if own_address(str(ip)) else str(ip))
    except (OSError, ValueError):  # a UnicodeError is a ValueError
        return None
    return out or None


def same_server(a: Upstream, b: Upstream) -> bool:
    """Do two upstreams reach one server: the same port of the same machine, however it
    is written? What cannot be told counts as the same. The path does not matter."""

    def same(x: str, y: str) -> bool:
        p, q = _place(x), _place(y)
        if p is None or q is None:
            return True
        if p[1] != q[1]:
            return False
        if p[0] == q[0] or (a.node and a.node == b.node):
            return True
        here, there = _addresses(p[0]), _addresses(q[0])
        return here is None or there is None or bool(here & there)

    return any(same(x, y) for x in a.urls for y in b.urls)


def cloud_models_from_config(
    models_cfg: Mapping[str, Any] | None, *, reserved: Sequence[str] = ()
) -> dict[str, CodeModel]:
    """``gateway.cloud_models`` → routes that go to Claude directly."""
    out: dict[str, CodeModel] = {}
    for name, spec in (models_cfg or {}).items():
        name = str(name)
        if name in reserved or name.endswith(RAG_SUFFIX) or not isinstance(spec, Mapping):
            log.warning("gateway: cloud model %r skipped (reserved name or bad entry)", name)
            continue
        out[name] = CodeModel(name, (), cloud=CloudRoute.from_config(spec, purpose=PURPOSE_EVAL))
    return out


# -- messages ---------------------------------------------------------------------------


def first_user_index(messages: Sequence[Any]) -> int | None:
    for i, m in enumerate(messages):
        if isinstance(m, dict) and m.get("role") == "user":
            return i
    return None


def with_block(message: dict[str, Any], block: str) -> dict[str, Any]:
    """``message`` with ``block`` appended to its content (string or parts)."""
    content = message.get("content")
    if isinstance(content, list):
        return {**message, "content": [*content, {"type": "text", "text": block}]}
    return {**message, "content": f"{content or ''}{block}"}


class BlockCache:
    """Remembers the passages chosen for a session's first message (sliding TTL),
    so a session gets the same block on every turn even when the index changed
    or the search ran out of time once. An empty block is remembered too."""

    def __init__(
        self,
        size: int = 512,
        ttl_s: float = 12 * 3600.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._d: OrderedDict[str, tuple[float, str, int, bool]] = OrderedDict()
        self._size, self._ttl, self._clock = size, ttl_s, clock
        self._lock = threading.Lock()

    def get(self, key: str) -> tuple[str, int, bool] | None:
        now = self._clock()
        with self._lock:
            hit = self._d.get(key)
            if hit is None or now - hit[0] > self._ttl:
                self._d.pop(key, None)
                return None
            self._d[key] = (now, *hit[1:])
            self._d.move_to_end(key)
            return hit[1:]

    def put(self, key: str, block: str, n: int, private: bool) -> None:
        with self._lock:
            self._d[key] = (self._clock(), block, n, private)
            self._d.move_to_end(key)
            while len(self._d) > self._size:
                self._d.popitem(last=False)


class PrivateSeen:
    """Which conversations ever got a private passage (sliding TTL). A mark is
    only ever raised, in one step, so parallel requests can't undo it."""

    def __init__(
        self,
        size: int = 4096,
        ttl_s: float = 12 * 3600.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._d: OrderedDict[str, tuple[float, bool]] = OrderedDict()
        self._size, self._ttl, self._clock = size, ttl_s, clock
        self._lock = threading.Lock()

    def note(self, key: str, private: bool, *, unknown: bool) -> bool:
        """The mark of ``key`` after raising it by ``private``, or by
        ``unknown`` when it is not remembered."""
        now = self._clock()
        with self._lock:
            hit = self._d.get(key)
            known = hit is not None and now - hit[0] <= self._ttl
            mark = private or (hit[1] if hit is not None and known else unknown)
            self._d[key] = (now, mark)
            self._d.move_to_end(key)
            while len(self._d) > self._size:
                self._d.popitem(last=False)
            return mark

    def private(self, key: str) -> bool:
        """Is ``key`` remembered as private? Changes nothing, not even its age."""
        with self._lock:
            hit = self._d.get(key)
            return hit is not None and hit[1] and self._clock() - hit[0] <= self._ttl


# -- upstream connection ----------------------------------------------------------------


@dataclass
class Reply:
    """An upstream answer that has been accepted (2xx, or a 4xx to pass on)."""

    upstream: Upstream
    url: str
    conn: http.client.HTTPConnection
    resp: http.client.HTTPResponse
    first: bytes = b""  # streaming: the first line, read before committing
    body: bytes = b""  # non-streaming: the whole answer
    tried: list[str] = field(default_factory=list)
    # Gets the answer's text at the end (a private answer).
    remember: Callable[[str], None] | None = None
    # Gets the raw answer at the end, private or not (PrivateWork.saw).
    record: Callable[[Sequence[bytes]], None] | None = None
    _sent: list[bytes] = field(default_factory=list)

    @property
    def status(self) -> int:
        return int(self.resp.status)

    @property
    def content_type(self) -> str:
        return str(self.resp.getheader("Content-Type") or "application/json")

    def lines(self) -> Iterator[bytes]:
        """The streamed answer, line by line, starting with ``first``."""
        line = self.first or self.resp.readline()
        while line:
            if self.remember is not None or self.record is not None:
                self._sent.append(line)
                if line.strip() == b"data: [DONE]":
                    self.note()  # before the client can send it back
            yield line
            line = self.resp.readline()

    def note(self) -> None:
        """Hand the answer so far to ``remember`` and ``record``, once."""
        raw = [self.body, *self._sent]
        if self.remember is not None:
            self.remember(answer_text(raw))
            self.remember = None
        if self.record is not None:
            self.record(raw)
            self.record = None

    def close(self) -> None:
        """Drop the upstream connection — a server that streams stops generating."""
        self.note()
        try:
            self.conn.close()
        except OSError:
            pass


class _Failed(Exception):
    def __init__(self, why: str, *, mark_down: bool) -> None:
        super().__init__(why)
        self.mark_down = mark_down


def _connect(url: str, timeout: float) -> tuple[http.client.HTTPConnection, str]:
    parts = urlsplit(url)
    host = parts.hostname or ""
    cls = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
    conn = cls(host, parts.port, timeout=timeout)
    conn.connect()
    return conn, parts.path.rstrip("/")


class Passthrough:
    """Serve :class:`CodeModel` s: resolve, add passages when asked, forward."""

    def __init__(
        self,
        models: Mapping[str, CodeModel],
        *,
        timeouts: Timeouts | None = None,
        context: Callable[[str, bool], tuple[str, int] | tuple[str, int, bool]] | None = None,
        clock: Callable[[], float] = time.monotonic,
        cloud: CloudCoder | None = None,
        cloud_models: Mapping[str, CodeModel] | None = None,
    ) -> None:
        self.models = dict(models)
        #: what is private in a conversation; the gateway's other doors ask it too
        self.work = PrivateWork(tuned=any(m.private_weights for m in self.models.values()))
        self._tuned_backends: dict[tuple[str, str], bool] = {}
        #: counts and timings per request (usage_log.py); None = not kept
        self.usage_log: UsageLog | None = None
        self.cloud = cloud
        self.cloud_models = dict(cloud_models or {}) if cloud is not None else {}
        self.remember: Callable[[str], None] = self.work.code.add
        self.timeouts = timeouts or Timeouts()
        # (query, include_private) → (prompt block, passages, any private); the
        # gateway wires its knowledge-base call in; None = no RAG on this host.
        self._context = context
        self._clock = clock
        self._down: dict[str, float] = {}
        self._down_lock = threading.Lock()
        # Tells jobs that hold a GPU's slot that a person needs it.
        self.want: Callable[[str], None] = lambda slot: Slots().want(slot)
        self._wanted: dict[str, float] = {}
        self.blocks = BlockCache(clock=clock)
        # By first user message: what the cloud fallback goes by. The marks of trusted
        # callers, then those of the others: one memory for each named client and one
        # ("") for the rest, so nobody's requests push out or answer for another's.
        self._private_seen = PrivateSeen(clock=clock)
        self._others_seen: dict[str, PrivateSeen] = {}
        self._others_lock = threading.Lock()

    def count(
        self,
        door: str,
        model: CodeModel,
        status: int,
        seconds: float,
        ttfb: float = 0.0,
        usage: Mapping[str, Any] | None = None,
        tool_calls: int = 0,
    ) -> None:
        """One line in the usage file, when it is on."""
        if self.usage_log is not None:
            self.usage_log.add(door, model.name, status, seconds, ttfb, usage or {}, tool_calls)

    # -- names ---------------------------------------------------------------------------
    def names(self) -> list[str]:
        out = list(self.models)
        if self._context is not None:
            out += [n + RAG_SUFFIX for n in self.models]
        return out

    def resolve(self, served: str) -> tuple[CodeModel, bool] | None:
        """``gate-code`` → (model, False); ``gate-code+rag`` → (model, True)."""
        if served in self.models:
            return self.models[served], False
        if served.endswith(RAG_SUFFIX) and served[: -len(RAG_SUFFIX)] in self.models:
            return self.models[served[: -len(RAG_SUFFIX)]], True
        return None

    def resolve_cloud(self, served: str) -> CodeModel | None:
        """A ``gateway.cloud_models`` route. Kept out of :meth:`resolve`, so the
        Anthropic door can't map a name to one."""
        return self.cloud_models.get(served)

    def serves_tuned(self, name: str, url: str = "") -> bool:
        """Is the conversation backend ``name`` a server of a model with
        ``private_weights``?"""
        key = (name, url)
        if key not in self._tuned_backends:
            one = Upstream(name, (url,) if url else ())
            self._tuned_backends[key] = any(
                up.name == name or same_server(one, up)
                for m in self.models.values()
                if m.private_weights
                for up in m.upstreams
            )
        return self._tuned_backends[key]

    # -- request -------------------------------------------------------------------------
    def wants_rag(self, model: CodeModel, suffix: bool, body: Mapping[str, Any]) -> bool:
        asked = body.get("x_rag")
        if asked is not None:
            return asked is True or asked == "first"
        return suffix or model.rag == "first"

    def prepare(
        self,
        body: dict[str, Any],
        model: CodeModel,
        *,
        rag: bool,
        trusted: bool,
        query_of: Callable[[Any], str],
        guest: str = "",
    ) -> tuple[dict[str, Any], int, bool]:
        """The body to forward (``x_rag`` dropped), how many passages it got, and
        whether the conversation is, or may be, private: it has private passages
        or had an answer of a model with ``private_weights``.
        ``query_of`` turns the first user message's content into retrieval text.
        ``guest``: the named client that asks."""
        out = {k: v for k, v in body.items() if k != "x_rag"}
        messages = body.get("messages")
        idx = first_user_index(messages) if isinstance(messages, list) else None
        if idx is None or not isinstance(messages, list):
            # nothing to know the conversation by
            return out, 0, trusted or self.work.tuned
        include_private = bool(model.rag_private and trusted)
        query = query_of(messages[idx].get("content"))
        roles = [m.get("role") if isinstance(m, dict) else "" for m in messages]
        # One under way that is not remembered (a restart, eviction, an edited first
        # message) may hold private passages, whatever the models are set to now.
        unknown = trusted and sum(r not in ("system", "developer") for r in roles) > 1
        conv = hashlib.sha256(query.encode()).hexdigest()
        # A tuned model's part in it is known by the answers, not by the first message:
        # two sessions may begin with the same words.
        tuned = model.private_weights or self.work.unvouched(messages)
        if self._context is None or not rag or not query.strip():
            return out, 0, self._note(conv, False, unknown, trusted, guest) or tuned
        key = hashlib.sha256(f"{int(include_private)}\0{query}".encode()).hexdigest()
        cached = self.blocks.get(key)
        if cached is None:
            got = self._context(query, include_private)
            # A context that does not say counts as private when that was allowed.
            private = got[2] if len(got) > 2 else include_private and bool(got[0])
            cached = (got[0], got[1], private)
            self.blocks.put(key, *cached)
        block, n, private = cached
        if block:
            msgs = list(messages)
            msgs[idx] = with_block(messages[idx], block)
            out["messages"] = msgs
        return (
            out,
            n,
            self._note(conv, private, unknown, trusted, guest) or tuned,
        )

    def _note(self, conv: str, private: bool, unknown: bool, trusted: bool, guest: str) -> bool:
        """The mark of a conversation after this request. A trusted caller's goes by what
        trusted callers did alone. Another's is also private when theirs is, and leaves
        their memory as it was."""
        if trusted:
            return self._private_seen.note(conv, private, unknown=unknown)
        with self._others_lock:
            seen = self._others_seen.setdefault(guest, PrivateSeen(clock=self._clock))
        return seen.note(conv, private or self._private_seen.private(conv), unknown=unknown)

    def cloud_ok(self, headers: Any, body: Mapping[str, Any], private: bool) -> bool:
        """May this request go to Claude? The caller said so, its conversation got
        no private passage and no answer of a model with ``private_weights``, and it
        quotes no answer made from one, also not in a tool result or in a tool call's
        arguments."""
        if self.cloud is None or private or not header_allows(headers):
            return False
        if why := self.work.why_local(body.get("messages"), code=True):
            log.info("gateway: %s — not to the cloud", why)
            return False
        return True

    # -- forwarding ----------------------------------------------------------------------
    def _is_down(self, url: str) -> bool:
        with self._down_lock:
            until = self._down.get(url, 0.0)
        return self._clock() < until

    def _mark_down(self, url: str) -> None:
        with self._down_lock:
            self._down[url] = self._clock() + self.timeouts.down_ttl_s

    def _mark_wanted(self, slot: str) -> None:
        """Note that a person needs the GPU of ``slot``. In a thread of its own and
        at most every ``WANT_EVERY_S``: a request never waits for it or fails."""

        def mark() -> None:
            try:
                self.want(slot)
            except Exception as exc:  # noqa: BLE001
                log.debug("gateway: slot %s not marked as wanted (%s)", slot, exc)

        now = self._clock()
        with self._down_lock:
            if now - self._wanted.get(slot, -1e18) < WANT_EVERY_S:
                return
            self._wanted[slot] = now
        try:
            threading.Thread(target=mark, daemon=True).start()
        except RuntimeError as exc:
            log.debug("gateway: slot %s not marked as wanted (%s)", slot, exc)

    def _try(self, up: Upstream, url: str, payload: bytes, stream: bool) -> Reply:
        t = self.timeouts
        try:
            conn, prefix = _connect(url, t.connect_s)
        except (OSError, http.client.HTTPException) as exc:
            raise _Failed(f"connect: {exc}", mark_down=True) from exc
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream" if stream else "application/json",
        }
        if up.token:
            headers["Authorization"] = f"Bearer {up.token}"
        try:
            if conn.sock is not None:
                conn.sock.settimeout(t.first_byte_s)
            conn.request("POST", prefix + CHAT_PATH, body=payload, headers=headers)
            resp = conn.getresponse()
            reply = Reply(up, url, conn, resp)
            if resp.status in FAILOVER_STATUS:
                resp.read()
                raise _Failed(f"HTTP {resp.status}", mark_down=False)
            if 200 <= resp.status < 300 and stream:
                reply.first = resp.readline()
                if not reply.first:
                    raise _Failed("empty stream", mark_down=False)
            else:
                reply.body = resp.read()
            if conn.sock is not None:
                conn.sock.settimeout(t.idle_s)
            return reply
        except _Failed:
            conn.close()
            raise
        except (OSError, http.client.HTTPException) as exc:
            conn.close()
            # A refused/reset connection marks the URL down; a slow first byte
            # (a long prompt) does not — the next request may well be fine.
            raise _Failed(
                f"{type(exc).__name__}: {exc}",
                mark_down=not isinstance(exc, (TimeoutError, socket.timeout)),
            ) from exc

    def open(
        self,
        model: CodeModel,
        body: Mapping[str, Any],
        *,
        stream: bool,
        cloud_ok: bool = False,
        private: bool = False,
        limit_usd: float | None = None,
        batch: bool = False,
        asked: Any = None,
    ) -> Reply | CloudReply:
        """The first upstream URL that accepts the request (failover happens
        only here, before anything reached the client). With none left, Claude,
        if the model has the fallback and :meth:`cloud_ok` agreed. ``private``:
        remember the answer as made from private passages. ``limit_usd``: the
        most a cloud call may cost. ``batch``: a job asks, not a person. ``asked``: the
        messages as the client sent them; the answer is remembered with them."""
        record = None
        if self.work.tuned:
            mark = private or model.private_weights or bool(self.work.why_local(asked, code=True))

            def record(raw: Sequence[bytes]) -> None:
                self.work.saw(asked, answer_message(raw), mark)

        if model.cloud is not None and self.cloud is not None:
            if not cloud_ok:
                raise CloudRefused(
                    f"a cloud model takes only requests with {CLOUD_HEADER}: allow "
                    "and no private passages"
                )
            direct = self.cloud.open(body, stream=stream, route=model.cloud, limit_usd=limit_usd)
            return direct.recorded(record)
        tried: list[str] = []
        for up in model.upstreams:
            fwd = dict(body)
            if up.model:
                fwd["model"] = up.model
            payload = json.dumps(fwd, ensure_ascii=False).encode("utf-8")
            for url in up.urls:
                if self._is_down(url):
                    tried.append(f"{up.name}@{_host(url)}: down")
                    continue
                if up.slot and not batch:
                    self._mark_wanted(up.slot)
                try:
                    reply = self._try(up, url, payload, stream)
                except _Failed as exc:
                    if exc.mark_down:
                        self._mark_down(url)
                    tried.append(f"{up.name}@{_host(url)}: {exc}")
                    log.info(
                        "gateway: %s via %s failed before the first byte (%s) — next",
                        model.name,
                        _host(url),
                        exc,
                    )
                    continue
                reply.tried = tried
                if model.private_weights:
                    reply.remember = self.work.weights.add  # every door looks there
                elif private and self.cloud is not None:
                    reply.remember = self.remember
                if 200 <= reply.status < 300:
                    reply.record = record
                if reply.body:
                    reply.note()
                return reply
        if cloud_ok and model.cloud_fallback and self.cloud is not None:
            try:
                answer = self.cloud.open(body, stream=stream, limit_usd=limit_usd)
            except CloudRefused as exc:
                log.info(
                    "gateway: %s: no cloud fallback (%s)", model.name, shown(exc, MESSAGE_CHARS)
                )
            else:
                answer.tried = tried
                return answer.recorded(record)
        raise NoUpstream(f"no upstream answered for {model.name} ({'; '.join(tried)})")


def _host(url: str) -> str:
    return urlsplit(url).netloc or url


def parsed(raw: bytes) -> Any:
    """``raw`` as JSON, None when it cannot be read as that."""
    try:
        return json.loads(raw)
    except (ValueError, RecursionError):  # a UnicodeDecodeError is a ValueError
        return None


def usage_of(data: Any) -> dict[str, Any]:
    """Token counts from an OpenAI response or chunk, plus llama-server's
    ``timings.cache_n`` (prompt tokens served from the cache) when present."""
    out: dict[str, Any] = {}
    if not isinstance(data, dict):
        return out
    u = data.get("usage")
    if isinstance(u, dict):
        for k in ("prompt_tokens", "completion_tokens"):
            if isinstance(u.get(k), int):
                out[k] = u[k]
        details = u.get("prompt_tokens_details")
        if isinstance(details, dict) and isinstance(details.get("cached_tokens"), int):
            out["cached"] = details["cached_tokens"]
    t = data.get("timings")
    if isinstance(t, dict) and isinstance(t.get("cache_n"), int):
        out["cached"] = t["cache_n"]
    return out


def sse_usage(line: bytes) -> dict[str, Any]:
    """:func:`usage_of` for one SSE ``data:`` line (cheap check first)."""
    if not line.startswith(b"data: {") or (b'"usage"' not in line and b'"timings"' not in line):
        return {}
    return usage_of(parsed(line[len(b"data: ") :]))


def _only_usage(line: bytes) -> bool:
    """Is this SSE line the chunk that ``stream_options.include_usage`` adds?"""
    if not line.startswith(b"data: {") or b'"usage"' not in line:
        return False
    d = parsed(line[len(b"data: ") :])
    return isinstance(d, dict) and d.get("choices") == [] and bool(d.get("usage"))


def knowledge_context(
    knowledge: Any, *, header: str, budget_ms: float, top_k: int, max_chars: int
) -> Callable[[str, bool], tuple[str, int, bool]]:
    """The knowledge base as a :class:`Passthrough` context: (block, passages,
    whether any of them is private).
    A failure or a search over budget gives no block (and the session keeps
    that, so its prompt stays the same on every turn)."""

    def context(query: str, include_private: bool) -> tuple[str, int, bool]:
        try:
            k = knowledge.context_for(
                query,
                header=header,
                budget_ms=budget_ms,
                include_private=include_private,
                top_k=top_k,
                max_chars=max_chars,
            )
        except Exception as exc:  # noqa: BLE001 — answer without it
            log.warning(
                "gateway: knowledge failed for a code model (%s)", shown(exc, MESSAGE_CHARS)
            )
            return "", 0, False
        if k is None or not k.hits:
            return "", 0, False
        private = any(getattr(h, "private", True) is not False for h in k.hits)
        return str(k.local), len(k.hits), private

    return context


def estimate_prompt(body: Any) -> int:
    """The tokens of a request, by its size."""
    return max(1, len(json.dumps(body, ensure_ascii=False)) // CHARS_PER_TOKEN)


def said_chars(data: Any) -> int:
    """The characters that the model wrote in an OpenAI answer or chunk: text,
    reasoning and tool calls."""
    n = 0
    choices = data.get("choices") if isinstance(data, dict) else None
    for c in choices if isinstance(choices, list) else ():
        said = (c.get("message") or c.get("delta")) if isinstance(c, dict) else None
        if isinstance(said, dict):
            n += sum(len(t) for k, v in said.items() if k != "role" for t in strings(v))
    return n


#: takes the reported usage of an answer and an estimate of the tokens generated
Spent = Callable[[Mapping[str, Any], int], None]


class Settle:
    """Watches one answer for a named client and hands what it used to ``spent``, once: just
    before the client sees the end of it, so that its next request meets the new count, or
    when it broke off. Without ``spent`` it does nothing. ``sse`` False: the answer is JSON
    in one piece, whatever was asked for; its usage is read here, into ``usage``."""

    def __init__(self, spent: Spent | None, *, sse: bool) -> None:
        self._spent, self._sse = spent, sse
        self._raw: list[bytes] = []
        self._chars = self._chunks = 0

    def feed(self, raw: bytes) -> None:
        if self._spent is None:
            return
        if not self._sse:
            self._raw.append(raw)
        elif raw.startswith(b"data:") and (n := said_chars(parsed(raw[len(b"data:") :]))):
            self._chars += n
            self._chunks += 1

    def __call__(self, status: int, usage: dict[str, Any]) -> None:
        spent, self._spent = self._spent, None
        if spent is None or not 200 <= status < 300:
            return
        if self._raw:
            raw = b"".join(self._raw)
            data = parsed(raw)
            usage.update(usage_of(data))
            self._chars = len(raw) if data is None else said_chars(data)
        # A model server sends about one token per chunk.
        spent(usage, max(math.ceil(self._chars / CHARS_PER_TOKEN), self._chunks))


# -- HTTP relay ---------------------------------------------------------------------------


def _chunk(wfile: Any, data: bytes) -> None:
    wfile.write(f"{len(data):X}\r\n".encode() + data + b"\r\n")
    wfile.flush()


def relay(
    h: BaseHTTPRequestHandler,
    pt: Passthrough,
    body: dict[str, Any],
    *,
    client: str,
    trusted: bool,
    query_of: Callable[[Any], str],
    guest: str = "",
    knowledge: bool = True,
    spent: Spent | None = None,
) -> None:
    """Answer one chat-completions request for a code model on handler ``h``.
    Errors in the request itself propagate (the caller turns them into 4xx).

    ``guest``: the named client that asks (clients.py). Its request never goes to a cloud
    model, the upstream of a stream is told to report the usage, and the answer does not say
    which server gave it. ``spent`` gets what the answer used. ``knowledge`` False: no
    passages, whatever is asked."""
    started = time.monotonic()
    name = str(body.get("model") or "").removesuffix(":latest")
    direct = pt.resolve_cloud(name)
    found = pt.resolve(name) if direct is None else (direct, False)
    if found is None:
        raise KeyError(body.get("model"))
    model, suffix = found
    stream = body.get("stream") is True  # the door has refused what is no boolean
    rag = knowledge and direct is None and pt.wants_rag(model, suffix, body)
    fwd, passages, private = pt.prepare(
        body, model, rag=rag, trusted=trusted, query_of=query_of, guest=guest
    )
    hide_usage = False  # the client did not ask for the chunk that carries it
    if guest and stream:
        asked = fwd.get("stream_options")
        asked = asked if isinstance(asked, dict) else {}
        hide_usage = asked.get("include_usage") is not True
        fwd["stream_options"] = {**asked, "include_usage": True}
    try:
        ok = not guest and pt.cloud_ok(h.headers, body, private)
        reply = pt.open(
            model,
            fwd,
            stream=stream,
            cloud_ok=ok,
            private=private,
            limit_usd=max_usd(h.headers),
            batch=str(h.headers.get(PRIORITY_HEADER) or "").strip().lower() == "batch",
            asked=body.get("messages"),
        )
    except (NoUpstream, CloudRefused) as exc:
        log.info("gateway %s %s → 503 (%s)", client, model.name, shown(exc, MESSAGE_CHARS))
        pt.count("openai", model, 503, time.monotonic() - started)
        data = json.dumps(
            {"error": {"message": NO_SERVER if guest else str(exc), "code": 503}}
        ).encode()
        h.close_connection = True
        h.send_response(503)
        h.send_header("Content-Type", "application/json")
        if isinstance(exc, CloudRefused):
            h.send_header(COST_HEADER, f"{exc.cost_usd:.6f}")
        h.send_header("Content-Length", str(len(data)))
        h.end_headers()
        h.wfile.write(data)
        return
    ttfb = time.monotonic() - started
    usage: dict[str, Any] = {}
    calls = ToolCalls()
    sse = stream and reply.content_type.lower().startswith("text/event-stream")
    settle = Settle(spent, sse=sse)
    outcome = "ok"
    try:
        h.send_response(reply.status)
        h.send_header("Content-Type", reply.content_type)
        if not guest:
            h.send_header("X-LLM-Gate-Upstream", reply.upstream.name)
        h.send_header("X-LLM-Gate-Passages", str(passages))
        if model.private_weights:
            h.send_header(PRIVATE_WEIGHTS_HEADER, "true")
        if not (stream and 200 <= reply.status < 300):
            if isinstance(reply, CloudReply):
                h.send_header(COST_HEADER, f"{reply.cost_usd:.6f}")
            h.send_header("Content-Length", str(len(reply.body)))
            h.end_headers()
            settle.feed(reply.body)
            settle(reply.status, usage)
            h.wfile.write(reply.body)
            calls.feed(reply.body)
            usage = usage or usage_of(parsed(reply.body))
        else:
            h.send_header("Cache-Control", "no-cache")
            h.send_header("Transfer-Encoding", "chunked")
            h.end_headers()
            lines, done, broke, hidden = reply.lines(), False, "", False
            while True:
                try:
                    line = next(lines)
                except StopIteration:
                    # An OpenAI stream ends with [DONE]; a connection that just
                    # closed (http.client reads it as a clean end) broke off.
                    broke = "" if done else "closed before [DONE]"
                    break
                except (OSError, http.client.HTTPException) as exc:
                    broke = type(exc).__name__
                    break
                done = done or line.strip() == b"data: [DONE]"
                usage.update(sse_usage(line))
                calls.feed(line)
                settle.feed(line)
                if done:
                    settle(reply.status, usage)
                if hidden and not line.strip():
                    hidden = False  # the blank line that ends the chunk left out
                    continue
                hidden = hide_usage and _only_usage(line)
                if not hidden:
                    _chunk(h.wfile, line)
            if broke:
                settle(reply.status, usage)
                server = "the model server" if guest else f"upstream {reply.upstream.name}"
                # After the first byte: no failover, say so in the stream.
                outcome = f"upstream broke off ({broke})"
                _chunk(
                    h.wfile,
                    (
                        "data: "
                        + json.dumps(
                            {
                                "error": {
                                    "message": f"{model.name}: {server} broke off",
                                    "code": 502,
                                }
                            }
                        )
                        + "\n\n"
                    ).encode(),
                )
            h.wfile.write(b"0\r\n\r\n")
            h.wfile.flush()
    except (BrokenPipeError, ConnectionResetError):
        outcome = "client went away — upstream cancelled"
        h.close_connection = True
    finally:
        reply.close()  # a streaming server stops generating when its socket closes
        settle(reply.status, usage)
    status = reply.status if outcome == "ok" else 499 if outcome.startswith("client") else 502
    pt.count("openai", model, status, time.monotonic() - started, ttfb, usage, calls.n)
    log.info(
        "gateway %s %s → %s@%s %d%s ttfb %.1f s, %.1f s, passages %d, tokens %s%s, %s",
        client,
        model.name,
        reply.upstream.name,
        _host(reply.url),
        reply.status,
        " (stream)" if stream else "",
        ttfb,
        time.monotonic() - started,
        passages,
        {k: usage[k] for k in sorted(usage)} or "-",
        f", failovers {len(reply.tried)}" if reply.tried else "",
        outcome,
    )


__all__ = [
    "PRIVATE_WEIGHTS_HEADER",
    "RAG_SUFFIX",
    "CodeModel",
    "NoUpstream",
    "Passthrough",
    "Reply",
    "Settle",
    "Spent",
    "Timeouts",
    "Upstream",
    "cloud_models_from_config",
    "code_models_from_config",
    "estimate_prompt",
    "first_user_index",
    "knowledge_context",
    "relay",
    "sse_usage",
    "usage_of",
    "with_block",
]

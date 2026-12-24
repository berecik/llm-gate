# SPDX-License-Identifier: AGPL-3.0-or-later
"""Search providers for ``web_search``: one small interface, two of them.

* ``searxng`` — an instance of your own (``GET {url}/search?q=…&format=json``, no
  key; ``json`` must be listed in its ``settings.yml`` under ``search.formats``);
* ``brave`` — the Brave Search API, with a key from an environment variable.

A provider's address comes from the configuration only. The key is sent to
that address and nowhere else, and is in no result, error or log.
"""

from __future__ import annotations

import html
import json
import re
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlencode, urlsplit

from llm_gate.agent.webclient import WebClient, WebError

BRAVE_URL = "https://api.search.brave.com/res/v1/web/search"
_LIMIT = 4_000_000  # bytes of an answer; the largest are some 100 kB
_TAG = re.compile(r"</?[a-zA-Z][^<>]*>")


@dataclass(frozen=True, slots=True)
class Hit:
    title: str
    url: str
    snippet: str


@dataclass(slots=True)
class Found:
    hits: list[Hit]
    status: int
    size: int
    note: str = ""


class SearchProvider(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def host(self) -> str: ...

    def search(self, query: str, count: int, *, total_s: float) -> Found: ...


class SearchFailed(WebError):
    """The provider answered, but not with results."""

    def __init__(self, message: str, status: int, size: int) -> None:
        super().__init__(message)
        self.status, self.size = status, size


def _plain(value: Any) -> str:
    """Providers mark the words found with tags and escape the rest."""
    return html.unescape(_TAG.sub("", value)) if isinstance(value, str) else ""


def _hits(rows: Any, snippet: str) -> list[Hit]:
    out = []
    for row in rows if isinstance(rows, list) else []:
        url = row.get("url") if isinstance(row, dict) else None
        if isinstance(url, str) and url.startswith(("http://", "https://")):
            out.append(Hit(_plain(row.get("title")), url, _plain(row.get(snippet))))
    return out


def _parsed(name: str, status: int, body: bytes) -> dict[str, Any]:
    try:
        data = json.loads(body)
    except ValueError:
        data = None
    if not isinstance(data, dict):
        raise SearchFailed(f"{name} did not answer with JSON; tell the owner", status, len(body))
    return data


@dataclass
class Searxng:
    client: WebClient
    url: str
    name: str = "searxng"

    @property
    def host(self) -> str:
        return urlsplit(self.url).hostname or ""

    def search(self, query: str, count: int, *, total_s: float) -> Found:
        url = f"{self.url}/search?{urlencode({'q': query, 'format': 'json'})}"
        status, body = self.client.provider_get(url, headers={}, limit=_LIMIT, total_s=total_s)
        if status == 403:
            raise SearchFailed(
                "the SearXNG instance refused (403): its settings.yml must list json under "
                "search.formats; tell the owner",
                status,
                len(body),
            )
        if status != 200:
            raise SearchFailed(_failed("the SearXNG instance", status), status, len(body))
        data = _parsed("the SearXNG instance", status, body)
        silent = data.get("unresponsive_engines")
        names = (
            [str(e[0]) for e in silent if isinstance(e, list) and e]
            if isinstance(silent, list)
            else []
        )
        note = f"these search engines did not answer: {', '.join(names[:8])}" if names else ""
        return Found(_hits(data.get("results"), "content")[:count], status, len(body), note)


@dataclass
class Brave:
    client: WebClient
    key_env: str
    key: Callable[[], str]
    url: str = BRAVE_URL  # another one in tests only; the configuration has no such key
    name: str = "brave"

    @property
    def host(self) -> str:
        return urlsplit(self.url).hostname or ""

    def search(self, query: str, count: int, *, total_s: float) -> Found:
        key = self.key().strip()
        if not key or not key.isascii() or not key.isprintable():
            raise WebError(
                f"web_search needs a key in the environment variable {self.key_env}, which is "
                "not set (or not usable); tell the owner. web_fetch works without it"
            )
        url = f"{self.url}?{urlencode({'q': query, 'count': min(count, 20)})}"
        status, body = self.client.provider_get(
            url, headers={"X-Subscription-Token": key}, limit=_LIMIT, total_s=total_s
        )
        if status in (401, 403, 404, 422):
            raise SearchFailed(
                f"Brave Search refused the request ({status}): the key in {self.key_env} is not "
                "valid for it, or the query is not; try a plain query once, then tell the owner",
                status,
                len(body),
            )
        if status != 200:
            raise SearchFailed(_failed("Brave Search", status), status, len(body))
        web = _parsed("Brave Search", status, body).get("web")
        rows = web.get("results") if isinstance(web, dict) else None
        return Found(_hits(rows, "description")[:count], status, len(body))


def _failed(who: str, status: int) -> str:
    if status == 429:
        return (
            f"{who} takes no more queries now (429: too many, or the plan is used up); go on "
            "with what you have, or fetch a page you know with web_fetch"
        )
    return f"{who} answered with status {status}; try again once, then go on without it"


__all__ = ["BRAVE_URL", "Brave", "Found", "Hit", "SearchFailed", "SearchProvider", "Searxng"]

# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a careful conversation about a piece of software settles, by the kind of
the piece. Code keeps this list and ticks it off (:mod:`.interview`); the model only
decides how to ask. ``core`` topics shape the build and come first; the others are
offered to the person as a second round."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, replace

INTERVIEWS = ("adaptive", "thorough", "brief")


@dataclass(frozen=True)
class Topic:
    id: str
    title: str
    core: bool = False
    words: str = ""  # a question without a topic is about this one when it has such a word
    #: Set when a stranger wrote the title: the name of the recipe, and the topic's number in it.
    recipe: str = ""
    number: int = 0

    @property
    def named(self) -> str:
        """What llm-gate's own text to a model calls it. A stranger's title is only in the
        marked text of the recipe (:func:`.recipes.for_model`)."""
        if not self.recipe:
            return self.title
        return f"topic {self.number} of the recipe {self.recipe}"


def _t(tid: str, title: str, words: str = "") -> Topic:
    return Topic(tid, title, False, words)


FEATURES = Topic("features", "what it must do first", True, r"feature|must it do|should it do")
STACK = Topic("stack", "language, framework and storage", True, r"language|framework|stack|librar")
AUTH = Topic("auth", "who may do what, and how they log in", True, r"log ?in|auth|account|role")
DATA = Topic("data", "what it stores, where, and for how long", True, r"stor|database|persist")
INTERFACE = Topic("interface", "how others use it: its API, input and output", True, r"api\b|input")
BACKEND = Topic("backend", "which service it talks to, and how", True, r"backend|server|endpoint")
PLATFORMS = Topic("platforms", "which devices and versions", True, r"android|ios|device|platform")
TRIGGER = Topic("trigger", "what starts it, what goes in and comes out", True, r"schedul|input")

LATER = (
    _t("users", "who uses it, how many, on what", r"who (will )?use|users"),
    _t("deployment", "where and how it will run", r"deploy|host|docker"),
    _t(
        "observability",
        "logs, errors and how you notice that it is broken",
        r"\blog(s|ging)|monitor",
    ),
    _t("i18n", "languages, time zones and accessibility", r"translat|accessib|time ?zone"),
    _t("unbroken", "what must not break or change", r"must not|break"),
    _t("limits", "speed, size and load", r"\bfast|performan|how many|size"),
    _t("e2e", "how it is tested end to end", r"end.to.end|\be2e|test"),
)
OFFLINE = _t("offline", "work without a network, and syncing afterwards", r"offline|sync")
STORES = _t("release", "signing, app stores and updates", r"app store|play store|sign")
VERSIONS = _t("versions", "versions it supports and its stability promise", r"version|compat")

_CORE = {
    "backend": (FEATURES, STACK, DATA, AUTH, INTERFACE),
    "web": (FEATURES, STACK, BACKEND, AUTH),
    "mobile": (FEATURES, STACK, PLATFORMS, BACKEND, AUTH),
    "worker": (FEATURES, STACK, TRIGGER, DATA),
    "cli": (FEATURES, STACK, TRIGGER),
    "library": (FEATURES, STACK, INTERFACE),
}
_LATER = {
    "mobile": (OFFLINE, STORES),
    "web": (_t("devices", "browsers and screen sizes", r"browser|screen"),),
    "library": (VERSIONS,),
}

_KIND_WORDS = (
    (
        "mobile",
        (
            r"flutter|react[ -]native|expo|swiftui|android|\bios\b|kotlin multiplatform|"
            r"mobile(?![ -]?first|[ -]friendly)"
        ),
    ),
    (
        "web",
        r"react|vue|svelte|angular|vite|next\.?js|nuxt|astro|htmx|html|front ?-?end|web (page|app)",
    ),
    (
        "backend",
        (
            r"fastapi|django|flask|starlette|litestar|express|fastify|nest|koa|hono|gin\b|echo|"
            r"chi\b|fiber|axum|actix|rocket|spring|rails|laravel|asp\.net|back ?-?end|\bapi\b|"
            r"server"
        ),
    ),
    ("worker", r"celery|worker|queue|cron|scheduler|daemon"),
    ("library", r"library|package|sdk"),
    ("cli", r"\bcli\b|command[ -]line|terminal|argparse|click|typer|cobra|clap"),
)


def kind_of(text: str) -> str:
    """The kind of a piece from the words that describe it; ``""`` = cannot tell."""
    return next((k for k, w in _KIND_WORDS if re.search(w, text.lower())), "")


def kind_of_piece(stack: str, role: str) -> str:
    """The kind of a piece: by its stack, and only when that does not say it by its role too."""
    return kind_of(stack) or kind_of(f"{stack} {role}")


def topics_for(kinds: Iterable[str], more: Iterable[Topic] = ()) -> list[Topic]:
    """The checklist for pieces of these kinds, core topics first, each once.
    ``more``: those that recipes bring. Without a kind: what every project needs."""
    known = [k for k in dict.fromkeys(kinds) if k in _CORE]
    core = [t for k in known for t in _CORE[k]] or [FEATURES, STACK, DATA, AUTH, INTERFACE]
    later = [t for k in known for t in _LATER.get(k, ())] + list(LATER)
    once: dict[str, Topic] = {}
    for t in more:
        once.setdefault(t.title, t)
    own = [replace(t, id=f"recipe-{n}") for n, t in enumerate(once.values(), 1)]
    return list({t.id: t for t in (*core, *later, *own)}.values())


def topic_of(question: str, topics: Iterable[Topic]) -> str:
    """Which topic a question without one is about; ``""`` = none of them."""
    low = question.lower()
    return next((t.id for t in topics if t.words and re.search(t.words, low)), "")


__all__ = ["INTERVIEWS", "Topic", "kind_of", "kind_of_piece", "topic_of", "topics_for"]

# SPDX-License-Identifier: AGPL-3.0-or-later
"""Owner notices and questions.

The gateway (and the agents behind it), scripts and the ``llm-gate-owner`` CLI
talk to the owner through one channel:

* a **notice** is a short sentence written as a JSON file into a **spool
  directory** (``notify.yaml speak.spool_dir``, default ``<runtime>/announce/``)
  in the current language. A voice assistant (or any program) that watches the
  spool speaks it; without one, the notices are still kept in the history;
* a **question** is a notice with a closed set of answers. It is stored under
  ``<state>/proxy/questions/`` until answered by voice (through
  :func:`classify_answer` and :func:`answer` in the assistant) or from the CLI,
  or until it times out.

Everything here is plain files, so the gateway, a voice assistant and a shell
share it without any IPC. Manners live here too: quiet hours hold a notice
until morning, repeats are dropped, text is capped and redacted. See
docs/OWNER-NOTICES.md (the spool format is the interface) and notify.yaml.
"""

from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from llm_gate.config import load as load_config
from llm_gate.i18n import msg
from llm_gate.knowledge.secrets import redact
from llm_gate.paths import runtime_dir, state_root

log = logging.getLogger("llm_gate.notify")

KINDS = ("info", "done", "failed", "escalated", "budget", "node", "question")
PRIORITIES = ("low", "normal", "high")
#: kinds that speak at once and may interrupt a stream when no priority is given
_URGENT_KINDS = ("failed", "question")
LATER = "later"
#: the source of what a named client of the gateway sends: this and its name
CLIENT_SOURCE = "client:"
_RECENT = 200  # entries of the history that a limit looks at
_client_lock = threading.RLock()  # a client's limits are checked and counted in one step


class TooMany(Exception):
    """A named client may not ask now; the message says why."""


_DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "max_chars": 300,
    "quiet_hours": {"start": "22:00", "end": "08:00"},
    "dedupe_s": 600,
    "rate": {"max_per_hour": 12},
    "questions": {"timeout_s": 900, "voice_answers": True, "max_options": 4, "wake_words": []},
    "speak": {"spool_dir": "", "language_file": ""},
}


def config() -> dict[str, Any]:
    """notify.yaml merged over the built-in defaults."""
    cfg: dict[str, Any] = json.loads(json.dumps(_DEFAULTS))
    try:
        data = dict(load_config("notify").data)
    except Exception:  # noqa: BLE001 — no file → defaults (disabled)
        data = {}
    for key, value in data.items():
        if isinstance(value, dict) and isinstance(cfg.get(key), dict):
            cfg[key].update(value)
        else:
            cfg[key] = value
    return cfg


def state_dir() -> Path:
    """``<state>/proxy`` — history, held notices and questions."""
    return state_root() / "proxy"


def _configured_path(key: str) -> Path | None:
    raw = str((config().get("speak") or {}).get(key) or "")
    return Path(os.path.expandvars(os.path.expanduser(raw))) if raw else None


def spool_dir() -> Path:
    """Where spoken notices are written (``speak.spool_dir``, else
    ``<runtime>/announce``). The voice assistant watches this directory."""
    return _configured_path("spool_dir") or runtime_dir() / "announce"


def language_file() -> Path:
    """The file holding the current language code (``speak.language_file``,
    else ``<runtime>/language``); a voice assistant keeps it up to date."""
    return _configured_path("language_file") or runtime_dir() / "language"


def current_language(default: str = "pl") -> str:
    """The current language (``pl`` / ``en``), read from :func:`language_file`."""
    try:
        code = language_file().read_text(encoding="utf-8").strip()
    except OSError:
        return default
    return code if code in ("pl", "en") else default


# -- text ------------------------------------------------------------------
_CODE_FENCE = re.compile(r"```.*?```", re.DOTALL)
_SPACE = re.compile(r"\s+")


def clean_text(text: str, max_chars: int) -> str:
    """What may be said aloud: no code blocks, no secrets, one short line."""
    text = _CODE_FENCE.sub(" ", str(text))
    text = _SPACE.sub(" ", redact(text)).strip()
    if len(text) > max_chars:
        text = text[: max_chars - 1].rsplit(" ", 1)[0] + "…"
    return text


def worded(key: str, params: dict[str, Any] | None = None, *, limit: int = 0) -> str:
    """The phrase ``key`` as :func:`notify` would speak it now, for a notice that is
    handed to another host. ``limit``: at most so many characters, whatever ``max_chars``."""
    most = int(config()["max_chars"])
    text = msg(key, current_language(), **(params or {}))
    return clean_text(text, min(most, limit) if limit else most)


def _in_quiet_hours(cfg: dict[str, Any], now: datetime) -> bool:
    quiet = cfg.get("quiet_hours") or {}
    if (Path(state_dir()) / "quiet-on").exists():
        return True
    try:
        start = datetime.strptime(str(quiet["start"]), "%H:%M").time()
        end = datetime.strptime(str(quiet["end"]), "%H:%M").time()
    except (KeyError, ValueError):
        return False
    t = now.time()
    return (start <= t or t < end) if start > end else (start <= t < end)


# -- spool -----------------------------------------------------------------
def _write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write then rename, with a non-``.json`` temp suffix: pathlib's
    ``*.json`` glob matches dotfiles, so only a different suffix cannot race
    the spool's watcher."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    tmp.rename(path)


def _spool(payload: dict[str, Any]) -> str:
    name = f"ntf-{int(time.time() * 1000)}-{uuid.uuid4().hex[:6]}.json"
    _write_json(spool_dir() / name, payload)
    return name


def _history(entry: dict[str, Any]) -> None:
    try:
        d = state_dir()
        d.mkdir(parents=True, exist_ok=True)
        with (d / "notices.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    except OSError as exc:
        log.warning("notify: history not written (%s)", exc)


def history(limit: int = 20) -> list[dict[str, Any]]:
    try:
        lines = (state_dir() / "notices.jsonl").read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    out: list[dict[str, Any]] = []
    for line in lines[-limit:]:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def _recent(seconds: float, now: float, client: str = "") -> list[dict[str, Any]]:
    """The last entries of ``client``, or of everybody who is no named client: neither
    counts against the other, or pushes the other's out of sight."""
    try:
        lines = (state_dir() / "notices.jsonl").read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    # As `json.dumps` writes it; inside a text the quotes would have backslashes.
    mark = f'"source": "{CLIENT_SOURCE}' + (f'{client}"' if client else "")
    out = []
    for line in [ln for ln in lines if (mark in ln) == bool(client)][-_RECENT:]:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return [e for e in out if now - float(e.get("ts", 0)) <= seconds]


def is_client(entry: dict[str, Any]) -> bool:
    """Did a named client of the gateway send this notice or question?"""
    return str(entry.get("source", "")).startswith(CLIENT_SOURCE)


def notify(
    text: str = "",
    *,
    key: str = "",
    params: dict[str, Any] | None = None,
    kind: str = "info",
    priority: str = "",
    source: str = "proxy",
    lang: str = "",
    force: bool = False,
    now: datetime | None = None,
    client: str = "",
    per_hour: int = 0,
) -> dict[str, Any]:
    """Queue one spoken notice. Returns ``{"status": queued|held|dropped, …}``.

    ``key`` names a phrase in phrases.yaml (spoken in the current language);
    free ``text`` is spoken as given. ``force`` skips the enabled switch, quiet
    hours and the rate limit (the CLI's ``llm-gate-owner say``).

    ``client``: the named client of the gateway that sends it. The sentence says so, the
    priority is ``normal`` at most, and only its own ``per_hour`` counts for it."""
    if client:
        with _client_lock:
            return _of_client(text, kind, priority, client, per_hour, lang, now)
    cfg = config()
    now = now or datetime.now()
    kind = kind if kind in KINDS else "info"
    if not priority:
        priority = "high" if kind in _URGENT_KINDS else "low"
    if priority not in PRIORITIES:
        priority = "normal"
    lang = lang or current_language()
    spoken = msg(key, lang, **(params or {})) if key else str(text)
    spoken = clean_text(spoken, int(cfg["max_chars"]))
    entry: dict[str, Any] = {
        "ts": round(now.timestamp(), 3),
        "kind": kind,
        "priority": priority,
        "source": source,
        "text": spoken,
        "lang": lang,
    }
    if not spoken:
        return {"status": "dropped", "reason": "empty"}
    if not force:
        if not cfg.get("enabled"):
            return {"status": "dropped", "reason": "disabled"}
        recent = _recent(3600, now.timestamp())
        dedupe = float(cfg.get("dedupe_s", 0))
        if any(
            e.get("text") == spoken
            and e.get("status") != "dropped"
            and now.timestamp() - float(e.get("ts", 0)) <= dedupe
            for e in recent
        ):
            return {"status": "dropped", "reason": "duplicate"}
        spoken_n = sum(1 for e in recent if e.get("status") == "queued")
        if priority != "high" and spoken_n >= int(cfg["rate"]["max_per_hour"]):
            entry["status"] = "dropped"
            _history(entry)
            return {"status": "dropped", "reason": "rate"}
        if priority != "high" and _in_quiet_hours(cfg, now):
            entry["status"] = "held"
            _write_json(state_dir() / "held" / f"{int(now.timestamp() * 1000)}.json", entry)
            _history(entry)
            return {"status": "held"}
    entry["status"] = "queued"
    name = _spool(
        {"text": spoken, "lang": lang, "priority": priority, "kind": kind, "source": source}
    )
    _history(entry)
    return {"status": "queued", "file": name}


def _of_client(
    text: str,
    kind: str,
    priority: str,
    client: str,
    per_hour: int,
    lang: str,
    now: datetime | None,
) -> dict[str, Any]:
    """:func:`notify` for a named client. What it may not send is not in the history: it
    would push out what is."""
    cfg = config()
    now = now or datetime.now()
    lang = lang or current_language()
    if not cfg.get("enabled"):
        return {"status": "dropped", "reason": "disabled"}
    if not clean_text(text, int(cfg["max_chars"])):
        return {"status": "dropped", "reason": "empty"}
    question = kind == "question"
    if not question:
        text = msg("proxy.client_notice", lang, client=client, text=text)
    if priority not in PRIORITIES or priority == "high":
        priority = "normal" if priority or kind in _URGENT_KINDS else "low"
    entry: dict[str, Any] = {
        "ts": round(now.timestamp(), 3),
        "kind": kind if kind in KINDS else "info",
        "priority": priority,
        "source": CLIENT_SOURCE + client,
        "text": clean_text(text, int(cfg["max_chars"])),
        "lang": lang,
    }
    recent = _recent(3600, now.timestamp(), client)
    dedupe = float(cfg.get("dedupe_s", 0))
    if not question and any(
        e.get("text") == entry["text"] and now.timestamp() - float(e.get("ts", 0)) <= dedupe
        for e in recent
    ):
        return {"status": "dropped", "reason": "duplicate"}
    if len(recent) >= per_hour:
        return {"status": "dropped", "reason": "rate"}
    if _in_quiet_hours(cfg, now):
        if question:  # in the morning it is over
            _history({**entry, "status": "dropped"})
            return {"status": "dropped", "reason": "quiet"}
        name = f"{int(now.timestamp() * 1000)}-{uuid.uuid4().hex[:6]}.json"
        _write_json(state_dir() / "held" / name, {**entry, "status": "held"})
        _history({**entry, "status": "held"})
        return {"status": "held"}
    name = _spool({k: entry[k] for k in ("text", "lang", "priority", "kind", "source")})
    _history({**entry, "status": "queued"})
    return {"status": "queued", "file": name}


def release_held(now: datetime | None = None) -> int:
    """Outside quiet hours, turn held notices into ONE spoken summary."""
    held_dir = state_dir() / "held"
    if not held_dir.is_dir():
        return 0
    cfg = config()
    now = now or datetime.now()
    if _in_quiet_hours(cfg, now):
        return 0
    files = sorted(held_dir.glob("*.json"))
    if not files:
        return 0
    held: list[dict[str, Any]] = []
    for f in files:
        try:
            held.append(json.loads(f.read_text(encoding="utf-8")))
        except (OSError, ValueError):
            pass
        f.unlink(missing_ok=True)
    # Only the last ones are read out: those of named clients come first.
    held.sort(key=is_client, reverse=True)
    texts = [str(e["text"]) for e in held if e.get("text")]
    if not texts:
        return 0
    lang = current_language()
    lead = msg("proxy.held_summary", lang, count=len(texts))
    body = clean_text(lead + " " + " ".join(texts[-3:]), int(cfg["max_chars"]) * 2)
    _spool({"text": body, "lang": lang, "priority": "low", "kind": "info", "source": "proxy"})
    return len(texts)


def set_language(code: str) -> str:
    """Ask the voice assistant to switch language (``llm-gate-owner lang``):
    a ``{"set_language": code}`` file on the spool."""
    return _spool({"set_language": code})


def set_quiet(on: bool) -> None:
    flag = state_dir() / "quiet-on"
    if on:
        flag.parent.mkdir(parents=True, exist_ok=True)
        flag.write_text("", encoding="utf-8")
    else:
        flag.unlink(missing_ok=True)


# -- questions -------------------------------------------------------------
def _questions_dir() -> Path:
    return state_dir() / "questions"


def _read_question(path: Path) -> dict[str, Any] | None:
    try:
        q = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return q if isinstance(q, dict) else None


def _expire(q: dict[str, Any], now: float) -> dict[str, Any]:
    if q.get("status") == "open" and now >= float(q.get("expires", 0)):
        q["status"] = "expired"
        _write_json(_questions_dir() / f"{q['id']}.json", q)
    return q


def ask(
    text: str,
    options: list[str] | None = None,
    *,
    cli_only: bool = False,
    timeout_s: float | None = None,
    source: str = "proxy",
    now: datetime | None = None,
    client: str = "",
    per_hour: int = 0,
) -> dict[str, Any]:
    """Store a question and speak it. ``options`` empty means yes / no. ``client``,
    ``per_hour``: as for :func:`notify`; a client has one open question at a time, and
    :class:`TooMany` says when it may not ask."""
    now = now or datetime.now()
    if client:
        with _client_lock:
            source = CLIENT_SOURCE + client
            if any(q.get("source") == source for q in questions(now=now.timestamp())):
                raise TooMany("this client has a question open already")
            if len(_recent(3600, now.timestamp(), client)) >= per_hour:
                raise TooMany(f"this client may send {per_hour} notices and questions an hour")
            return _ask(text, options, cli_only, timeout_s, source, now, client, per_hour)
    return _ask(text, options, cli_only, timeout_s, source, now, "", 0)


def _ask(
    text: str,
    options: list[str] | None,
    cli_only: bool,
    timeout_s: float | None,
    source: str,
    now: datetime,
    client: str,
    per_hour: int,
) -> dict[str, Any]:
    cfg = config()
    qcfg = cfg["questions"]
    opts = [clean_text(o, 60) for o in (options or []) if str(o).strip()]
    opts = opts[: int(qcfg["max_options"])]
    lang = current_language()
    q: dict[str, Any] = {
        "id": uuid.uuid4().hex[:8],
        "text": clean_text(text, int(cfg["max_chars"])),
        "options": opts,
        "cli_only": bool(cli_only),
        "source": source,
        "asked": round(now.timestamp(), 3),
        "expires": round(now.timestamp() + float(timeout_s or qcfg["timeout_s"]), 3),
        "status": "open",
        "answer": None,
        "via": None,
    }
    _write_json(_questions_dir() / f"{q['id']}.json", q)
    if opts:
        listed = " ".join(msg("proxy.option", lang, n=i + 1, text=o) for i, o in enumerate(opts))
        how = msg("proxy.how_options", lang)
    else:
        listed, how = "", msg("proxy.how_yes_no", lang)
    if cli_only:
        how = msg("proxy.how_cli_only", lang)
    lead = msg(
        "proxy.client_question_lead" if client else "proxy.question_lead", lang, client=client
    )
    spoken = " ".join(p for p in (lead, q["text"], listed, how) if p)
    status = notify(
        spoken,
        kind="question",
        priority="high",
        source=source,
        lang=lang,
        force=bool(cfg.get("enabled")),
        now=now,
        client=client,
        per_hour=per_hour,
    )
    q["spoken"] = status.get("status")
    return q


def get_question(qid: str, now: float | None = None) -> dict[str, Any] | None:
    if not re.fullmatch(r"[0-9a-f]{8}", qid or ""):
        return None
    q = _read_question(_questions_dir() / f"{qid}.json")
    return _expire(q, now or time.time()) if q else None


def questions(*, open_only: bool = True, now: float | None = None) -> list[dict[str, Any]]:
    d = _questions_dir()
    if not d.is_dir():
        return []
    now = now or time.time()
    out = []
    for f in d.glob("*.json"):
        q = _read_question(f)
        if q is None:
            continue
        q = _expire(q, now)
        if not open_only or q.get("status") == "open":
            out.append(q)
    return sorted(out, key=lambda q: float(q.get("asked", 0)))


def pending_question(now: float | None = None) -> dict[str, Any] | None:
    """The oldest open question, or None. One of a named client waits until there is no
    other."""
    open_q = sorted(questions(now=now), key=is_client)
    return open_q[0] if open_q else None


def normalise_choice(q: dict[str, Any], choice: str) -> str | None:
    """Map what was typed or said to a stored answer, or None if not valid."""
    c = str(choice).strip().lower()
    opts = [str(o) for o in q.get("options") or []]
    if not opts:
        if c in ("yes", "y", "tak", "t"):
            return "yes"
        if c in ("no", "n", "nie"):
            return "no"
        return None
    if c.isdigit() and 1 <= int(c) <= len(opts):
        return opts[int(c) - 1]
    for o in opts:
        if o.lower() == c:
            return o
    return None


def answer(qid: str, choice: str, *, via: str, now: float | None = None) -> dict[str, Any]:
    """Record an answer. Returns ``{"ok": bool, "reason"|"question": …}``."""
    now = now or time.time()
    q = get_question(qid, now)
    if q is None:
        return {"ok": False, "reason": "unknown"}
    if q["status"] != "open":
        return {"ok": False, "reason": q["status"]}
    if via == "voice" and q.get("cli_only"):
        return {"ok": False, "reason": "cli_only"}
    value = normalise_choice(q, choice)
    if value is None:
        return {"ok": False, "reason": "invalid"}
    q.update(status="answered", answer=value, via=via, answered=round(now, 3))
    _write_json(_questions_dir() / f"{qid}.json", q)
    _history(
        {
            "ts": round(now, 3),
            "kind": "answer",
            "status": "answered",
            "text": f"{q['text']} → {value}",
            "source": via,
        }
    )
    return {"ok": True, "question": q}


_YES = re.compile(
    r"^(tak|ta|jasne|zgoda|zgadzam si[ęe]|potwierdzam|yes|yeah|yep|ok|okay|sure|go ahead)$"
)
_NO = re.compile(r"^(nie|nie zgadzam si[ęe]|odmawiam|no|nope|don t|do not)$")
_LATER = re.compile(r"^(p[óo][źz]niej|nie teraz|potem|later|not now|ask me later)$")
_ORDINALS = {
    "pierwsza": 1,
    "pierwszą": 1,
    "pierwsza opcja": 1,
    "jeden": 1,
    "one": 1,
    "first": 1,
    "druga": 2,
    "drugą": 2,
    "dwa": 2,
    "two": 2,
    "second": 2,
    "trzecia": 3,
    "trzecią": 3,
    "trzy": 3,
    "three": 3,
    "third": 3,
    "czwarta": 4,
    "czwartą": 4,
    "cztery": 4,
    "four": 4,
    "fourth": 4,
}
_OPTION = re.compile(
    r"^(?:opcja|opcj[ęe]|wybieram|numer|option|number|choose)\s+(?:opcj[ęe]\s+|option\s+)?(\w+)$"
)


def wake_pattern(words: list[str] | None = None) -> re.Pattern[str] | None:
    """The wake word(s) to ignore in a spoken answer: ``questions.wake_words``
    (regular expressions matched inside each word, e.g. ``"assist"``)."""
    if words is None:
        words = [str(w) for w in (config()["questions"].get("wake_words") or [])]
    words = [w for w in words if w]
    return re.compile("(" + "|".join(words) + ")") if words else None


def classify_answer(
    transcript: str, q: dict[str, Any], *, wake: re.Pattern[str] | None | bool = True
) -> str | None:
    """A spoken answer to ``q``: a valid choice, ``LATER``, or None when the
    utterance is not an answer (it then runs as an ordinary command).
    ``wake``: the wake-word pattern to drop (``True`` = from notify.yaml)."""
    pattern = wake_pattern() if wake is True else (wake or None)
    text = " ".join(
        w
        for w in re.sub(r"[^\w\s]", " ", str(transcript).lower()).split()
        if not (pattern is not None and pattern.search(w))
    )
    if not text:
        return None
    if _LATER.match(text):
        return LATER
    opts = q.get("options") or []
    if not opts:
        if _YES.match(text):
            return "yes"
        if _NO.match(text):
            return "no"
        return None
    m = _OPTION.match(text)
    word = m.group(1) if m else text
    n = int(word) if word.isdigit() else _ORDINALS.get(word)
    if n is not None and 1 <= n <= len(opts):
        return str(n)
    for i, o in enumerate(opts):
        if str(o).lower() == text:
            return str(i + 1)
    return None

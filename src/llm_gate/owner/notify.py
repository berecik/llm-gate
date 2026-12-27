# SPDX-License-Identifier: AGPL-3.0-or-later
"""Owner notices and questions.

The gateway (and the agents behind it), scripts and the ``llm-gate-owner`` CLI
talk to the owner through one channel:

* a **notice** is a short sentence written as a JSON file into a **spool
  directory** (``notify.yaml speak.spool_dir``, default ``<runtime>/announce/``)
  in the current language. A voice assistant (or any program) that watches the
  spool speaks it; without one, the notices are still kept in the history;
* a **question** is a notice that wants an answer in a given form (yes / no, one of
  a few options, a number, a date, …). It is stored under
  ``<state>/proxy/questions/`` until answered by voice (through
  :func:`interpret_answer`, or :func:`classify_answer` and :func:`answer`, in the
  assistant) or from the CLI, or until it times out.

Everything here is plain files, so the gateway, a voice assistant and a shell
share it without any IPC. Manners live here too: quiet hours hold a notice
until morning, repeats are dropped, text is capped and redacted. See
docs/OWNER-NOTICES.md (the spool format is the interface) and notify.yaml.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
import re
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from llm_gate.config import load as load_config
from llm_gate.i18n import msg
from llm_gate.knowledge.secrets import redact
from llm_gate.owner import forms, interpreter
from llm_gate.owner.forms import FormError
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
_client_lock = threading.RLock()  # limits are checked and counted in one step
_flying: list[dict[str, Any]] = []  # decided on, not yet in the history: they count too


class TooMany(Exception):
    """A named client may not ask now; the message says why."""


_DEFAULTS: dict[str, Any] = {
    "enabled": False,
    "max_chars": 300,
    "question_max_chars": 400,
    "quiet_hours": {"start": "22:00", "end": "08:00"},
    "dedupe_s": 600,
    "rate": {"max_per_hour": 12},
    "questions": {"timeout_s": 900, "voice_answers": True, "max_options": 4, "wake_words": []},
    "questions_keep_days": 7,
    "cloud_max_per_day": 50,
    "interpreter": {
        "enabled": False,
        "model": "",
        "timeout_s": 8,
        "max_chars": 200,
        "min_chars": 60,
        "cloud": [],
    },
    "answers": {
        "enabled": False,
        "model": "",
        "timeout_s": 10,
        "window_s": 30,
        "retries": 2,
        "cloud": [],
    },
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
        elif key in ("interpreter", "answers"):
            log.warning("notify.yaml %s is not a mapping: it is off", key)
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
    text = str(text).encode("utf-8", "replace").decode("utf-8")  # half of a surrogate pair
    text = _CODE_FENCE.sub(" ", text)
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
def _private_dir(path: Path) -> None:
    """``path``, in :func:`state_dir`, for this user only; also one that was open before."""
    path.mkdir(parents=True, exist_ok=True)
    for d in (state_dir(), path):
        if d.stat().st_mode & 0o777 != 0o700:
            d.chmod(0o700)


def _private_file(path: str, flags: int) -> int:
    fd = os.open(path, flags, 0o600)
    os.fchmod(fd, 0o600)
    return fd


def _write_json(path: Path, payload: dict[str, Any], *, private: bool = True) -> None:
    """Write then rename, with a non-``.json`` temp suffix: pathlib's
    ``*.json`` glob matches dotfiles, so only a different suffix cannot race
    the spool's watcher. ``private``: for this user only."""
    text = json.dumps(payload, ensure_ascii=False)
    tmp = path.with_name(path.name + ".tmp")
    if private:
        _private_dir(path.parent)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
    with open(tmp, "w", encoding="utf-8", opener=_private_file if private else None) as fh:
        fh.write(text)
    tmp.rename(path)


def _spool_name() -> str:
    """With the time of the decision: a notice that waits for a model keeps its place among
    those that a reader sorts by name."""
    return f"ntf-{int(time.time() * 1000)}-{uuid.uuid4().hex[:6]}.json"


def _spool(payload: dict[str, Any], name: str = "") -> str:
    """The item's ``id`` is its file name without ``.json``."""
    name = name or _spool_name()
    if "text" in payload:
        payload = {"id": name.removesuffix(".json"), **payload}
    _write_json(spool_dir() / name, payload, private=False)
    return name


def _history(entry: dict[str, Any]) -> None:
    try:
        d = state_dir()
        _private_dir(d)
        with open(d / "notices.jsonl", "a", encoding="utf-8", opener=_private_file) as fh:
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
    counts against the other, or pushes the other's out of sight. Those that are being
    worded now are among them."""
    try:
        lines = (state_dir() / "notices.jsonl").read_text(encoding="utf-8").splitlines()
    except OSError:
        lines = []
    # As `json.dumps` writes it; inside a text the quotes would have backslashes.
    mark = f'"source": "{CLIENT_SOURCE}' + (f'{client}"' if client else "")
    out = []
    for line in [ln for ln in lines if (mark in ln) == bool(client)][-_RECENT:]:
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    with _client_lock:
        out += [
            e
            for e in _flying
            if (e["source"] == CLIENT_SOURCE + client if client else not is_client(e))
        ]
    return [e for e in out if now - float(e.get("ts", 0)) <= seconds]


def is_client(entry: dict[str, Any]) -> bool:
    """Did a named client of the gateway send this notice or question?"""
    return str(entry.get("source", "")).startswith(CLIENT_SOURCE)


#: the later fields of a spool file, as a plain notice has them
_PLAIN = {"expects": "none", "interrupt": False, "lead_in": False}


@dataclass
class _Plan:
    """What becomes of a notice. It is decided on the text as it came; only then, and
    without a lock, may a model word it (:func:`_carry_out`)."""

    result: dict[str, Any]
    entry: dict[str, Any] | None = None  # None: nothing is left to do
    core: str = ""  # the part that a model may word
    whole: Callable[[str], str] = str  # the sentence around it
    as_is: str = ""  # why it is not to be worded
    shareable: bool = False
    extra: dict[str, Any] = field(default_factory=dict)  # more fields of the spool file
    name: str = ""  # of the spool file, when it is known already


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
    shareable: bool = False,
    as_is: bool = False,
    session: str = "",
) -> dict[str, Any]:
    """Queue one spoken notice. Returns ``{"status": queued|held|dropped, …}``.

    ``key`` names a phrase in phrases.yaml (spoken in the current language);
    free ``text`` is spoken as given, or as the interpreter words it when that is on.
    ``force`` skips the enabled switch, quiet hours and the rate limit (the CLI's
    ``llm-gate-owner say``).

    ``client``: the named client of the gateway that sends it. The sentence says so, the
    priority is ``normal`` at most, and only its own ``per_hour`` counts for it.

    ``shareable``: the text may go to a cloud level of the interpreter; without it, it
    stays on the owner's machines. ``as_is``: no model words it. ``session``: an id that is
    passed on to the voice program."""
    _recover()
    plan = _Plan({}, core=str(text), shareable=shareable, as_is="as_is" if as_is else "")
    if session:
        plan.extra["session"] = session
    lang = lang or current_language()
    if key:
        plan.core, plan.as_is = msg(key, lang, **(params or {})), "phrase"
    with _client_lock:
        if client:
            _of_client(plan, kind, priority, client, per_hour, lang, now)
        else:
            _of_owner(plan, kind, priority, source, lang, force, now)
    return _carry_out(plan)


def _of_owner(
    plan: _Plan,
    kind: str,
    priority: str,
    source: str,
    lang: str,
    force: bool,
    now: datetime | None,
) -> None:
    """Decide what becomes of a notice of the owner's own agents and scripts."""
    cfg = config()
    now = now or datetime.now()
    kind = kind if kind in KINDS else "info"
    if not priority:
        priority = "high" if kind in _URGENT_KINDS else "low"
    if priority not in PRIORITIES:
        priority = "normal"
    most = int(cfg["question_max_chars" if kind == "question" else "max_chars"])
    spoken = clean_text(plan.whole(plan.core), most)
    entry: dict[str, Any] = {
        "ts": round(now.timestamp(), 3),
        "kind": kind,
        "priority": priority,
        "source": source,
        "text": spoken,
        "lang": lang,
    }
    if not spoken:
        return _drop(plan, "empty")
    if not force:
        if not cfg.get("enabled"):
            return _drop(plan, "disabled")
        recent = _recent(3600, now.timestamp())
        dedupe = float(cfg.get("dedupe_s", 0))
        if any(
            e.get("text") == spoken
            and e.get("status") != "dropped"
            and now.timestamp() - float(e.get("ts", 0)) <= dedupe
            for e in recent
        ):
            return _drop(plan, "duplicate")
        spoken_n = sum(1 for e in recent if e.get("status") == "queued")
        if priority != "high" and spoken_n >= int(cfg["rate"]["max_per_hour"]):
            entry["status"] = "dropped"
            _history(entry)
            return _drop(plan, "rate")
        if priority != "high" and _in_quiet_hours(cfg, now):
            return _take(plan, entry, "held", f"{int(now.timestamp() * 1000)}.json")
    return _take(plan, entry, "queued", plan.name or _spool_name())


def _of_client(
    plan: _Plan,
    kind: str,
    priority: str,
    client: str,
    per_hour: int,
    lang: str,
    now: datetime | None,
) -> None:
    """:func:`_of_owner` for a named client. What it may not send is not in the history: it
    would push out what is."""
    cfg = config()
    now = now or datetime.now()
    if not cfg.get("enabled"):
        return _drop(plan, "disabled")
    question = kind == "question"
    most = int(cfg["question_max_chars" if question else "max_chars"])
    if not clean_text(plan.core, most):
        return _drop(plan, "empty")
    if not question:
        plan.whole = lambda t: msg("proxy.client_notice", lang, client=client, text=t)
    if priority not in PRIORITIES or priority == "high":
        priority = "normal" if priority or kind in _URGENT_KINDS else "low"
    # No paid model for a client, whatever it says about its text (docs/CLIENTS.md §2).
    plan.shareable = False
    entry: dict[str, Any] = {
        "ts": round(now.timestamp(), 3),
        "kind": kind if kind in KINDS else "info",
        "priority": priority,
        "source": CLIENT_SOURCE + client,
        "text": clean_text(plan.whole(plan.core), most),
        "lang": lang,
    }
    recent = _recent(3600, now.timestamp(), client)
    dedupe = float(cfg.get("dedupe_s", 0))
    if not question and any(
        e.get("text") == entry["text"] and now.timestamp() - float(e.get("ts", 0)) <= dedupe
        for e in recent
    ):
        return _drop(plan, "duplicate")
    if len(recent) >= per_hour:
        return _drop(plan, "rate")
    if _in_quiet_hours(cfg, now):
        if question:  # in the morning it is over; `ask` closes it
            _history({**entry, "status": "dropped"})
            return _drop(plan, "quiet")
        name = f"{int(now.timestamp() * 1000)}-{uuid.uuid4().hex[:6]}.json"
        return _take(plan, entry, "held", name)
    return _take(plan, entry, "queued", plan.name or _spool_name())


def _drop(plan: _Plan, reason: str) -> None:
    plan.result = {"status": "dropped", "reason": reason}


def _take(plan: _Plan, entry: dict[str, Any], status: str, name: str) -> None:
    entry["status"] = status
    plan.entry, plan.name = entry, name
    plan.result = {"status": status, **({"file": name} if status == "queued" else {})}
    _flying.append(entry)


def _carry_out(plan: _Plan) -> dict[str, Any]:
    """Word the notice when the interpreter is on, then queue or hold it and write it
    down. The history keeps the text as it came (repeats are found by it) and ``said``.
    Whatever goes wrong with the wording, the text is spoken as it came."""
    entry = plan.entry
    if entry is None:
        return plan.result
    try:
        try:
            _word(plan, entry)
        except Exception as exc:  # noqa: BLE001 — a notice is never lost over its wording
            log.warning("notify: not worded (%s)", type(exc).__name__)
            entry.pop("said", None)
        _deliver(entry, plan.extra, plan.name)
        with _client_lock:  # in one step, so that it is never counted twice
            _history(entry)
            _landed(entry)
    finally:
        _landed(entry)
    return plan.result


def _word(plan: _Plan, entry: dict[str, Any]) -> None:
    """Put ``said`` and ``interpreted`` into ``entry``. While a model works, the notice waits
    in ``pending/``, so that a restart does not lose it."""
    cfg = config()
    how = cfg["interpreter"]
    if not how.get("enabled"):
        return
    why = plan.as_is
    if entry["kind"] == "question":  # it is asked as its sender wrote it
        why = "question"
    elif not why and (entry["priority"] == "high" or entry["kind"] == "failed"):
        why = "urgent"
    if why:
        entry["interpreted"] = f"no:{why}"
        return
    most = int(cfg["max_chars"])
    until = time.time() + _seconds(how) + _PENDING_MARGIN_S
    # In the item on the spool too: it tells that this notice got there.
    plan.extra["pending_id"] = plan.name.removesuffix(".json")
    waiting = {"entry": entry, "extra": plan.extra, "until": until}
    _write_json(_pending_dir() / plan.name, waiting)
    core, level = interpreter.rewrite(
        clean_text(plan.core, most), str(entry["lang"]), how, shareable=plan.shareable
    )
    said = clean_text(plan.whole(core), most)
    if not level.startswith("no:") and said != entry["text"]:
        entry["said"] = said
    entry["interpreted"] = level


def _deliver(entry: dict[str, Any], extra: dict[str, Any], name: str) -> None:
    if entry["status"] == "held":
        _write_json(state_dir() / "held" / name, entry)
    else:
        payload = {k: entry[k] for k in ("lang", "priority", "kind", "source")}
        payload = {"text": entry.get("said") or entry["text"], **payload}
        _spool({**payload, **_PLAIN, **extra}, name)
    (_pending_dir() / name).unlink(missing_ok=True)


# -- notices that a restart left behind ------------------------------------
_PENDING_MARGIN_S = 30.0
_LOOK_AGAIN_S = 300.0  # another process may have left something since
_look_again: dict[Path, float] = {}  # when pending/ is read next, in this process


def _pending_dir() -> Path:
    return state_dir() / "pending"


def _seconds(how: dict[str, Any]) -> float:
    try:
        return min(max(float(how["timeout_s"]), 0.0), 3600.0)
    except (TypeError, ValueError):
        return 0.0


def _recover() -> None:
    """Queue or hold, as they came, the notices whose process ended while a model worded
    them. One that another process may still be at is looked at again when its time is up."""
    d, now = _pending_dir(), time.time()
    if now < _look_again.get(d, 0.0):
        return
    try:
        again = now + _LOOK_AGAIN_S
        if d.is_dir():
            with _client_lock, _questions_locked():
                for f in sorted(d.glob("*.json")):
                    try:
                        left = json.loads(f.read_text(encoding="utf-8"))
                        entry, until = dict(left["entry"]), float(left["until"])
                        if now < until:
                            again = min(again, until)
                            continue
                        extra = dict(left["extra"])
                        entry["interpreted"] = "no:restart"
                        if _is_delivered(f.name):  # it ended just after that
                            f.unlink(missing_ok=True)
                        else:
                            _deliver(entry, extra, f.name)
                        _history(entry)
                    except OSError as exc:
                        log.warning("notify: %s not recovered (%s)", f.name, type(exc).__name__)
                    except (ValueError, KeyError, TypeError, OverflowError) as exc:
                        log.warning("notify: %s is put aside (%s)", f.name, type(exc).__name__)
                        _put_aside(f)
                _clear_aside(now)
        _look_again[d] = again
    except Exception as exc:  # noqa: BLE001 — the notice at hand goes on
        log.warning("notify: pending notices not read (%s)", type(exc).__name__)


def _is_delivered(name: str) -> bool:
    """Is the notice that waited as ``name`` on the spool or held, or was it said already?"""
    if (spool_dir() / name).exists() or (state_dir() / "held" / name).exists():
        return True
    stem = name.removesuffix(".json")
    for f in spool_dir().glob("*.json"):
        item = _read_question(f)
        if item is not None and item.get("pending_id") == stem:
            return True
    return stem in (_read_question(state_dir() / "spoken.json") or {})


def _put_aside(f: Path) -> None:
    """A file that cannot be read goes to ``pending/bad/``: it is not tried for ever."""
    try:
        _private_dir(f.parent / "bad")
        target = f.parent / "bad" / f.name
        f.replace(target)
        os.utime(target)
    except OSError as exc:
        log.warning("notify: %s stays where it is (%s)", f.name, type(exc).__name__)


def _clear_aside(now: float) -> None:
    keep = _keep_s()
    for f in (_pending_dir() / "bad").glob("*.json"):
        if keep is not None and now - f.stat().st_mtime > keep:
            f.unlink(missing_ok=True)


def _landed(entry: dict[str, Any]) -> None:
    with _client_lock:
        _flying[:] = [e for e in _flying if e is not entry]


def release_held(now: datetime | None = None) -> int:
    """Outside quiet hours, turn held notices into ONE spoken summary."""
    _recover()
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
    # A model has worded them when they were held, so nothing waits for one here.
    texts = [str(e.get("said") or e["text"]) for e in held if e.get("text")]
    if not texts:
        return 0
    lang = current_language()
    lead = msg("proxy.held_summary", lang, count=len(texts))
    body = clean_text(lead + " " + " ".join(texts[-3:]), int(cfg["max_chars"]) * 2)
    said = {"text": body, "lang": lang, "priority": "low", "kind": "info", "source": "proxy"}
    _spool({**said, **_PLAIN})
    return len(texts)


def set_language(code: str) -> str:
    """Ask the voice assistant to switch language (``llm-gate-owner lang``):
    a ``{"set_language": code}`` file on the spool."""
    return _spool({"set_language": code})


def set_quiet(on: bool) -> None:
    flag = state_dir() / "quiet-on"
    if on:
        _private_dir(flag.parent)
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


_question_lock = threading.RLock()
_question_depth = 0


@contextmanager
def _questions_locked() -> Iterator[None]:
    """A question is read and changed in one step, here and in other processes: an answer
    must not be written over another one, or over the end of the question."""
    global _question_depth
    with _question_lock:
        if _question_depth:  # this thread has the file lock already
            yield
            return
        _private_dir(_questions_dir())
        with (_questions_dir() / ".lock").open("a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX)
            _question_depth = 1
            try:
                yield
            finally:
                _question_depth = 0


def _save_question(q: dict[str, Any]) -> None:
    _write_json(_questions_dir() / f"{q['id']}.json", q)


def _expire(q: dict[str, Any], now: float) -> dict[str, Any]:
    if q.get("status") != "open" or now < float(q.get("expires", 0)):
        return q
    with _questions_locked():
        q = _read_question(_questions_dir() / f"{q['id']}.json") or q
        if q.get("status") == "open":
            q["status"] = "expired"
            _forget(q)
            _save_question(q)
    return q


# What was said and not agreed to yet.
_UNSURE = ("partial", "unconfirmed", "confirmation", "said_value")


def _forget(q: dict[str, Any]) -> None:
    """A closed question keeps nothing of what was said but its answer."""
    for key in _UNSURE:
        q.pop(key, None)


def _keep_s() -> float | None:
    try:
        return float(config()["questions_keep_days"]) * 86400
    except (TypeError, ValueError):
        log.warning("notify.yaml questions_keep_days is not a number: nothing is deleted")
        return None


def _sweep(now: float) -> None:
    """Delete the questions that were closed ``questions_keep_days`` ago."""
    keep = _keep_s()
    if keep is None:
        return
    for f in _questions_dir().glob("*.json"):
        q = _read_question(f)
        if q is None or _expire(q, now).get("status") == "open":
            continue
        if now - float(q.get("answered") or q.get("expires") or 0) > keep:
            f.unlink(missing_ok=True)


def is_spooled(q: dict[str, Any]) -> bool:
    """Was the question handed to the voice program? One from before this was written down
    was."""
    return q.get("spooled", True) is True


def _form(
    options: list[str] | None, form: dict[str, Any] | None, cfg: dict[str, Any]
) -> dict[str, Any]:
    if options:
        if form is not None:
            raise FormError("give options or form, not both")
        form = {"type": "choice", "options": options}
    if form is None:
        return dict(forms.YES_NO)
    return forms.parse_form(
        form,
        max_options=int(cfg["questions"]["max_options"]),
        clean=lambda t: clean_text(t, _UNCUT),
        say_max=int(cfg["question_max_chars"]),
    )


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
    form: dict[str, Any] | None = None,
    shareable: bool = False,
    session: str = "",
) -> dict[str, Any]:
    """Store a question and speak it. ``options`` and ``form`` empty means yes / no; ``form``
    is described in docs/OWNER-NOTICES.md §3, and a wrong one is a :class:`FormError`. So is
    a question that is too long to be said whole (``question_max_chars``), or has a part that
    is never said (code, secrets): nobody agrees to the half of one. A client's question in quiet hours is not said and is ``dropped`` at once.
    ``client``, ``per_hour``: as for :func:`notify`; a client has one open question at a
    time, and :class:`TooMany` says when it may not ask. ``shareable``: the question and its
    spoken answer may go to a cloud level; without it, they stay on the owner's machines."""
    now = now or datetime.now()
    cfg = config()
    parsed = _form(options, form, cfg)
    _recover()
    _sweep(now.timestamp())
    with _client_lock:
        if client:
            source = CLIENT_SOURCE + client
            if any(q.get("source") == source for q in questions(now=now.timestamp())):
                raise TooMany("this client has a question open already")
            if len(_recent(3600, now.timestamp(), client)) >= per_hour:
                raise TooMany(f"this client may send {per_hour} notices and questions an hour")
        lang = current_language()
        name = _spool_name()
        q: dict[str, Any] = {
            "id": uuid.uuid4().hex[:8],
            "text": " ".join(text.split()),
            "options": list(parsed.get("options") or []),
            "form": parsed,
            "cli_only": bool(cli_only),
            "shareable": bool(shareable),
            "session": session or None,
            "item": name.removesuffix(".json"),
            "source": source,
            "asked": round(now.timestamp(), 3),
            "expires": round(
                now.timestamp() + float(timeout_s or cfg["questions"]["timeout_s"]), 3
            ),
            "status": "open",
            "answer": None,
            "via": None,
            "spooled": False,
        }
        plan = _Plan({}, name=name)
        plan.whole = _around_question(q, client, lang)
        plan.core = q["text"]
        q["sentences"] = [_whole(plan.whole(plan.core), int(cfg["question_max_chars"]))]
        _save_question(q)
        plan.extra = {"question": q["id"], "expects": "none" if cli_only else "answer"}
        if session:
            plan.extra["session"] = session
        if client:
            _of_client(plan, "question", "high", client, per_hour, lang, now)
        else:
            force = bool(cfg.get("enabled"))
            _of_owner(plan, "question", "high", source, lang, force, now)
        with _questions_locked():
            current = _read_question(_questions_dir() / f"{q['id']}.json") or q
            if current["status"] != "open":  # closed in the meantime: it is not said
                if plan.entry:
                    _landed(plan.entry)
                return {**current, "spoken": "dropped"}
            status = _carry_out(plan).get("status")
            if status == "queued":
                current["spooled"] = True
                _save_question(current)
            elif client:  # nobody hears it: it must not stand in the way of the next one
                reason = str(plan.result.get("reason") or "")
                current.update(status="dropped", reason=reason, answered=current["asked"])
                _save_question(current)
    return {**current, "spoken": status}


_UNCUT = 100_000


def _whole(sentence: str, most: int) -> str:
    said = clean_text(sentence, _UNCUT)
    if said != " ".join(sentence.split()):
        raise FormError(
            "the question has a part that is not said aloud: code, or what may be a secret. A "
            "question is spoken as it was sent, or not at all"
        )
    if len(said) > most:
        raise FormError(
            f"the question is too long to be said whole: {len(said)} characters with its options "
            f"and how to answer, and question_max_chars is {most}"
        )
    return said


def _around_question(q: dict[str, Any], client: str, lang: str) -> Callable[[str], str]:
    """Who asks before the question; after it the options and how to answer."""
    lead = msg(
        "proxy.client_question_lead" if client else "proxy.question_lead", lang, client=client
    )
    listed = " ".join(msg("proxy.option", lang, n=i, text=o) for i, o in enumerate(q["options"], 1))
    how = msg("proxy.how_cli_only", lang) if q["cli_only"] else forms.need(q["form"]).say(lang)
    return lambda text: " ".join(p for p in (lead, text, listed, how) if p)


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
    """The oldest open question that was queued to be said, or None. One of a named client
    waits until there is no other. ``form``, ``session`` and ``shareable`` are always there."""
    open_q = sorted(filter(is_spooled, questions(now=now)), key=is_client)
    if not open_q:
        return None
    q = {k: v for k, v in open_q[0].items() if k not in _UNSURE}
    return {
        **q,
        "form": forms.form_of(q),
        "session": q.get("session"),
        "shareable": q.get("shareable") is True,
    }


def _closed(q: dict[str, Any]) -> bool:
    """Is it a yes / no question or a choice?"""
    return forms.is_closed(forms.form_of(q))


def _spoken_choice(q: dict[str, Any], choice: str) -> str | None:
    """What an old voice program passes on: the place that :func:`classify_answer` gave comes
    before the text of an option, for ``2`` is the second one of 10, 5 and 2."""
    opts = [str(o) for o in q.get("options") or []]
    c = str(choice).strip()
    if c.isdecimal() and len(c) < 4 and 1 <= int(c) <= len(opts):
        return opts[int(c) - 1]
    return normalise_choice(q, choice)


def normalise_choice(q: dict[str, Any], choice: str) -> str | None:
    """Map what was typed or said to a stored answer, or None if not valid (always, for a
    question that is neither yes / no nor a choice)."""
    if not _closed(q):
        return None
    opts = [str(o) for o in q.get("options") or []]
    return forms.option(opts, str(choice)) if opts else forms.yes_no(str(choice))


def answer(qid: str, choice: str, *, via: str, now: float | None = None) -> dict[str, Any]:
    """Record an answer. Returns ``{"ok": bool, "reason"|"question": …}``. For a question
    with another form than yes / no or options ``choice`` is what was typed; a spoken answer
    to one, or to one with ``confirm``, is taken by :func:`interpret_answer` only (reason
    ``form``)."""
    now = now or time.time()
    with _questions_locked():
        q = get_question(qid, now)
        if q is None:
            return {"ok": False, "reason": "unknown"}
        if q["status"] != "open":
            return {"ok": False, "reason": q["status"]}
        if via == "voice" and q.get("cli_only"):
            return {"ok": False, "reason": "cli_only"}
        if via == "voice" and forms.asks_back(forms.form_of(q)):  # a yes has to come first
            return {"ok": False, "reason": "form"}
        if _closed(q):
            said = (_spoken_choice if via == "voice" else normalise_choice)(q, choice)
            if said is None:
                return {"ok": False, "reason": "invalid"}
            value: Any = said if q.get("options") else said == "yes"
        elif via == "voice":
            return {"ok": False, "reason": "form"}
        else:
            lang = current_language()
            try:
                value = forms.typed(forms.form_of(q), str(choice), forms.local(now), lang)
            except forms.Invalid as exc:
                return {"ok": False, "reason": "invalid", "why": exc.say(lang)}
        return {"ok": True, "question": _record(q, value, via, now)}


def _record(q: dict[str, Any], value: Any, via: str, now: float) -> dict[str, Any]:
    """Store ``value``, which fits the form of ``q``. ``answer`` keeps its old meaning: "yes",
    "no" or the option, and nothing for the other forms."""
    said = None
    if _closed(q):
        said = value if q.get("options") else ("yes" if value is True else "no")
    _forget(q)
    q.update(status="answered", answer=said, value=value, via=via, answered=round(now, 3))
    _save_question(q)
    shown = said if said is not None else _kept(forms.form_of(q), value)
    if not isinstance(shown, str):
        shown = json.dumps(shown, ensure_ascii=False)
    _question_history(q, "answered", via, now, f" → {clean_text(shown, 80)}")
    return q


def _kept(form: dict[str, Any], value: Any) -> Any:
    """``value`` as the history has it: a person's own words only by their length."""
    if form["type"] == "fields":
        return {n: _kept(form["fields"][n], v) for n, v in value.items()}
    return f"text, {len(value)} characters" if form["type"] == "text" else value


def _end(q: dict[str, Any], status: str, via: str, now: float) -> None:
    """Close ``q`` without an answer (``cancelled``, ``no_answer``)."""
    _forget(q)
    q.update(status=status, answer=None, via=via, answered=round(now, 3))
    _save_question(q)
    _question_history(q, status, via, now)


def _question_history(q: dict[str, Any], status: str, via: str, now: float, more: str = "") -> None:
    _history(
        {
            "ts": round(now, 3),
            "kind": "answer",
            "status": status,
            "text": f"{q['text']}{more}",
            "source": via,
        }
    )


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


def _in_another(options: list[str], n: int) -> bool:
    """Does the number ``n`` stand in the text of an option that is not the one at its place?"""
    return any(
        forms.is_number(w) == n
        for i, o in enumerate(options)
        if i != n - 1
        for w in forms.plain(o).split()
    )


def option_index(options: list[str], text: str, *, raw: str = "", old: bool = False) -> int | None:
    """The place (from 0) of the option that the words ``text`` (:func:`spoken_words`) are: its
    own text or its number, and ``None`` when these are two options ("one" for 2 and 1).
    ``raw``: the same words with their marks; "C++" is that option or none.
    ``old``: for :func:`classify_answer`, where a number is a place also among numbers."""
    if forms.marks(raw):
        return forms.exact_index(options, raw)
    alike = sum(forms.plain(o) == forms.plain(text) for o in options)
    if alike > 1 and forms.exact_index(options, raw or text) is None:
        return None
    own = forms.text_index(options, text)
    m = _OPTION.match(text)
    word = m.group(1) if m else text
    n = int(word) if word.isdecimal() and len(word) < 4 else _ORDINALS.get(word)
    if n is None or (own is not None and m):
        return own
    if m and word in ("one", "jeden") and text.startswith(("choose", "wybieram")):
        return None  # any one
    if own is not None:
        return own if own == n - 1 or not 1 <= n <= len(options) else None
    # "Option two", "the second": a place. "Two", "choose two": perhaps an option's text.
    ordinal = forms.is_number(word) is None
    if ordinal:
        return n - 1 if n <= len(options) else None
    place = text.startswith(("opcj", "option", "num"))
    if not place and 1 <= n <= len(options) and _in_another(options, n):
        return None  # "two" for "2 pm" and "1 pm"
    i = forms.number_index(options, n, place=place)
    if i is None and old and not any(forms.is_number(o) == n for o in options):
        return n - 1 if 1 <= n <= len(options) else None
    return i


def wake_pattern(words: list[str] | None = None) -> re.Pattern[str] | None:
    """The wake word(s) to ignore in a spoken answer: ``questions.wake_words``
    (regular expressions matched inside each word, e.g. ``"assist"``)."""
    if words is None:
        words = [str(w) for w in (config()["questions"].get("wake_words") or [])]
    words = [w for w in words if w]
    return re.compile("(" + "|".join(words) + ")") if words else None


def spoken_words(transcript: str, *, wake: re.Pattern[str] | None | bool = True) -> str:
    """``transcript`` in lower case, without punctuation and the wake word."""
    pattern = wake_pattern() if wake is True else (wake or None)
    return " ".join(
        w
        for w in re.sub(r"[^\w\s]", " ", str(transcript).lower()).split()
        if not (pattern is not None and pattern.search(w))
    )


def classify_answer(
    transcript: str, q: dict[str, Any], *, wake: re.Pattern[str] | None | bool = True
) -> str | None:
    """A spoken answer to ``q``: a valid choice, ``LATER``, or None when the
    utterance is not an answer (it then runs as an ordinary command).
    ``wake``: the wake-word pattern to drop (``True`` = from notify.yaml)."""
    text = spoken_words(transcript, wake=wake)
    if not text:
        return None
    if _LATER.match(text):
        return LATER
    if not _closed(q):
        return None
    opts = q.get("options") or []
    if not opts:
        if _YES.match(text) and (text, current_language()) != ("ta", "en"):
            return "yes"
        if _NO.match(text) and not (text == "no" and current_language() == "pl"):
            return "no"
        return None  # "no" alone is "well" in Polish
    pattern = wake_pattern() if wake is True else (wake or None)
    raw = " ".join(
        w for w in str(transcript).split() if not (pattern and pattern.search(w.lower()))
    )
    i = option_index([str(o) for o in opts], text, raw=raw, old=True)
    return None if i is None else str(i + 1)


# -- the voice program ---------------------------------------------------------
# What a voice program calls (docs/OWNER-NOTICES.md §4). The work is in `.answers`, which
# needs this module, so it is imported when it is used.


def interpret_answer(
    transcript: str, ref: str, *, timeout_s: float | None = None, now: float | None = None
) -> dict[str, Any]:
    """Read a spoken answer to the question ``ref``, store its value and say what became of
    it: ``{"status", "say", "lang", "done", "item", "confirm"}``. The value is not in the
    result; ``confirm`` is true when ``say`` asks whether a value is right.
    ``status``: ``ok``, ``retry``, ``later``, ``cancel``, ``no_answer`` or ``not_answer``."""
    from llm_gate.owner import answers

    return answers.interpret(transcript, ref, timeout_s=timeout_s, now=now)


def spoken(item_id: str, *, now: float | None = None) -> None:
    """The voice program has said the spool item ``item_id`` (its ``id``, or its file name)
    or the ``item`` of an :func:`interpret_answer`. For a question, answers count
    from now on. Never raises."""
    from llm_gate.owner import answers

    answers.spoken(item_id, now=now)


def release(ref: str, reason: str, *, now: float | None = None) -> dict[str, Any]:
    """The voice program stops listening for an answer to ``ref``: the person said stop
    (``stop``), said nothing (``silence``), or something broke (``error``). Returns
    ``{"say": str | None, "lang": str}``."""
    from llm_gate.owner import answers

    return answers.release(ref, reason, now=now)

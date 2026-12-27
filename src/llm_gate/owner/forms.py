# SPDX-License-Identifier: AGPL-3.0-or-later
"""The form of an answer: what a question may ask for, and whether a value fits.

A form is a small, flat description (docs/OWNER-NOTICES.md §3). :func:`parse_form` checks
one that a caller sent and bounds it; :func:`check` decides whether a value fits, also one
that a model read out of a sentence; :func:`typed` and :func:`heard` understand an answer
without a model. A value that does not fit is :class:`Invalid`, with the sentence to say.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import date, datetime, time
from typing import Any

from llm_gate.i18n import msg
from llm_gate.owner import spokenwords as words

YES_NO: dict[str, Any] = {"type": "yes_no"}
SIMPLE = ("yes_no", "choice", "number", "datetime", "text")
KINDS = ("date", "time", "datetime")
MAX_FIELDS = 8
OPTION_CHARS = 60
UNIT_CHARS = 20
TEXT_CHARS_MAX = 1000  # of a text answer; it has to fit into the sentence that says it back
SAY_CHARS = 400  # the longest such sentence, unless notify.yaml says less or more
# The most characters that a number and a moment take when they are said.
_NUMBER_SAID, _WHEN_SAID = 24, 56
_LEAST_TEXT = 20  # room for a text that has no `max_chars` of its own
_NUMBER_MAX = 1e12
# An option that is one of them says nothing without the field's name; no name has one.
_YES_NO_WORDS = frozenset(
    (
        *("yes", "no", "yeah", "yep", "nope", "not", "never", "sure", "ok", "okay"),
        *("tak", "nie", "nigdy", "jasne", "pewnie", "zgoda", "okej"),
    )
)
_NAME = re.compile(r"[a-z][a-z0-9_]{0,31}")
_KEYS = {
    "yes_no": (),
    "choice": ("options",),
    "number": ("min", "max", "integer", "unit"),
    "datetime": ("kind", "not_before", "not_after"),
    "text": ("max_chars",),
    "fields": ("fields", "required"),
}


class FormError(ValueError):
    """The form itself is wrong; the message is for the caller who sent it."""


class Invalid(Exception):
    """An answer that does not fit. ``key`` and ``params``: the phrase that says why."""

    def __init__(self, key: str, **params: Any) -> None:
        super().__init__(key)
        self.key, self.params = key, params

    def say(self, lang: str) -> str:
        why = self.params.get("why")
        params = {
            k: words.say_number(v, lang) if isinstance(v, (int, float)) else v
            for k, v in self.params.items()
        }
        if isinstance(why, Invalid):
            params["why"] = why.say(lang)
        return msg(self.key, lang, **params)


# -- the form ---------------------------------------------------------------------------------


def _number(form: dict[str, Any], key: str) -> float | int | None:
    v = form.get(key)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not abs(v) <= _NUMBER_MAX:
        raise FormError(f"form.{key} must be a number")
    return v


def is_text(value: str) -> bool:
    """Can it be written as UTF-8? JSON can carry half of a surrogate pair."""
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _spoken(value: Any, where: str, most: int, clean: Callable[[str], str]) -> str:
    if not isinstance(value, str) or not value.strip():
        raise FormError(f"{where} must be a non-empty string")
    if len(value) > most:
        raise FormError(f"{where} is longer than {most} characters")
    if not is_text(value):
        raise FormError(f"{where} is not valid Unicode")
    if not (said := clean(value)):
        raise FormError(f"{where} has nothing that can be said aloud")
    if said != " ".join(value.split()):
        raise FormError(f"{where} has a part that is not said aloud: code, or what may be a secret")
    return said


# A mark that makes another number of what follows or goes before.
_MARK = re.compile(
    r"[^\w\s.,!?;:'\"()…’„”“‚‘«»&/–−-]|(?<![\w])[–−-](?=\s?\d)|(?<![\w\s])[–−-](?=\s?\d)"
)


def marks(text: str) -> str:
    """The marks in ``text`` that are lost in :func:`plain` words and are a part of what is
    meant: "C++", "-1", "5%"."""
    return "".join(_MARK.findall(text)).translate({0x2212: "-", 0x2013: "-"})


def exact_index(options: list[str], said: str) -> int | None:
    """The place of the one option that ``said`` is, mark for mark."""
    for t in (said.strip(), said.strip(" .,!?;:")):
        hits = [i for i, o in enumerate(options) if t and o.strip().casefold() == t.casefold()]
        if len(hits) == 1:
            return hits[0]
    return None


def text_index(options: list[str], said: str) -> int | None:
    """The place (from 0) of the option whose own text ``said`` is, whatever its case and,
    when that leaves no doubt, its punctuation."""
    for alike in (lambda t: t.strip().casefold(), plain):
        hits = [i for i, o in enumerate(options) if alike(o) and alike(o) == alike(said)]
        if alike is plain and any(c.isdecimal() for c in said):  # "-1" is not "1"
            hits = [i for i in hits if marks(options[i]) == marks(said)]
        if len(hits) == 1:
            return hits[0]
    return None


def plain(text: str) -> str:
    return " ".join(re.sub(r"[^\w\s]", " ", text.casefold()).split())


_BARE = str.maketrans("ąćęłńóśźżĄĆĘŁŃÓŚŹŻ", "acelnoszzACELNOSZZ")


def bare(text: str) -> str:
    """``text`` without the Polish marks, letter for letter: a field's name has none."""
    return text.translate(_BARE)


def is_yes_no_word(option: str) -> bool:
    return plain(option) in _YES_NO_WORDS


def is_number(option: str) -> float | None:
    return words.parse_number(option, "en")


def number_index(options: list[str], n: int, *, place: bool) -> int | None:
    """The place of the option that the number ``n`` means: the one whose text is that number,
    unless another one stands at that place. ``place``: it was said as the number of an option
    ("option two"); without that, it is one only when no option is a number itself."""
    own = [i for i, o in enumerate(options) if is_number(o) == n]
    if own:
        free = not place and not 1 <= n <= len(options)
        return own[0] if len(own) == 1 and (free or own[0] == n - 1) else None
    if not place and any(is_number(o) is not None for o in options):
        return None
    return n - 1 if 1 <= n <= len(options) else None


def is_closed(form: dict[str, Any]) -> bool:
    """Is the answer one of a few words?"""
    return form["type"] in ("yes_no", "choice")


def asks_back(form: dict[str, Any]) -> bool:
    """Is a spoken value said back, and stored only after a yes? Always, but for the closed
    words of a yes / no question and a choice."""
    return not is_closed(form) or form.get("confirm") is True


def _said_chars(form: dict[str, Any]) -> int | None:
    """The most characters that a value of ``form`` takes when it is said; ``None`` for a text
    without a bound."""
    kind = form["type"]
    if kind == "number":
        return _NUMBER_SAID + (len(form["unit"]) + 1 if form["unit"] else 0)
    if kind == "datetime":
        return _WHEN_SAID
    if kind == "choice":
        return max(map(len, form["options"]))
    return form["max_chars"] if kind == "text" else 3


def _bound(form: dict[str, Any], most: int) -> None:
    """Give a text its default length, and refuse a form with a value that could not be said
    back whole."""
    around = max(len(msg("proxy.confirm_value", lang, value="")) for lang in ("pl", "en"))
    subs = form["fields"] if form["type"] == "fields" else {"": form}
    names_ = sum(len(n) + 4 for n in subs) if form["type"] == "fields" else 0  # "name: …; "
    sizes = [_said_chars(sub) for sub in subs.values()]
    room = most - around - names_ - sum(s for s in sizes if s is not None)
    open_ = sizes.count(None)
    share = min(room // open_, TEXT_CHARS_MAX) if open_ else 0
    if room < 0 or (open_ and share < _LEAST_TEXT):
        raise FormError(
            "an answer to this form could be too long to be said back: that takes up to "
            f"{most - room + open_ * _LEAST_TEXT} characters, and question_max_chars is {most}. "
            "Give shorter options, fewer fields or a smaller max_chars"
        )
    for sub in subs.values():
        if sub["type"] == "text" and sub["max_chars"] is None:
            sub["max_chars"] = share


def parse_form(
    form: Any,
    *,
    max_options: int,
    clean: Callable[[str], str],
    say_max: int = SAY_CHARS,
    nested: bool = False,
) -> dict[str, Any]:
    """``form`` checked, with its defaults filled in; :class:`FormError` when it is wrong.
    ``clean`` makes a text fit to be said aloud (no code, no secrets); a text that it would
    change is refused. ``say_max``: the longest sentence that may say a value back."""
    if not isinstance(form, dict):
        raise FormError("form must be an object")
    kind = form.get("type")
    if not isinstance(kind, str) or kind not in _KEYS or (nested and kind == "fields"):
        raise FormError(f"form.type must be one of {[*SIMPLE, *([] if nested else ['fields'])]}")
    known = ("type", *_KEYS[kind], *(() if nested else ("confirm",)))
    if unknown := sorted(str(k)[:40] for k in form if k not in known):
        raise FormError(f"form: a {kind} form has no key {unknown[0]!r}")
    out: dict[str, Any] = {"type": kind}
    if "confirm" in form:
        if not isinstance(form["confirm"], bool):
            raise FormError("form.confirm must be true or false")
        if kind in ("yes_no", "choice"):
            out["confirm"] = form["confirm"]
        elif not form["confirm"]:
            raise FormError("a spoken value of this form is always said back")
    if kind == "choice":
        options = form.get("options")
        if not isinstance(options, list) or not 2 <= len(options) <= max_options:
            raise FormError(f"form.options must be a list of 2 to {max_options} strings")
        out["options"] = [_spoken(o, "an option", OPTION_CHARS, clean) for o in options]
        if len({o.lower() for o in out["options"]}) != len(options):
            raise FormError("form.options must differ from each other")
    elif kind == "number":
        low, high = _number(form, "min"), _number(form, "max")
        if low is not None and high is not None and low > high:
            raise FormError("form.min is above form.max")
        integer = form.get("integer", False)
        if not isinstance(integer, bool):
            raise FormError("form.integer must be true or false")
        out |= {"min": low, "max": high, "integer": integer, "unit": ""}
        if form.get("unit") is not None:
            out["unit"] = _spoken(form["unit"], "form.unit", UNIT_CHARS, clean)
    elif kind == "datetime":
        which = form.get("kind", "datetime")
        if which not in KINDS:
            raise FormError(f"form.kind must be one of {list(KINDS)}")
        out["kind"] = which
        for key in ("not_before", "not_after"):
            out[key] = None
            if form.get(key) is not None:
                try:
                    out[key] = _iso(_from_iso(str(form[key]), which))
                except (ValueError, OverflowError, OSError, _NoSuchTime):
                    raise FormError(f"form.{key} must be an ISO 8601 {which}") from None
        if out["not_before"] and out["not_after"]:
            first, last = (_from_iso(out[k], which) for k in ("not_before", "not_after"))
            if first > last:  # type: ignore[operator]
                raise FormError("form.not_before is after form.not_after")
    elif kind == "text":
        most = form.get("max_chars")
        if most is not None and (
            isinstance(most, bool) or not isinstance(most, int) or not 1 <= most <= TEXT_CHARS_MAX
        ):
            raise FormError(f"form.max_chars must be 1-{TEXT_CHARS_MAX}")
        out["max_chars"] = most
    elif kind == "fields":
        fields = form.get("fields")
        if not isinstance(fields, dict) or not 1 <= len(fields) <= MAX_FIELDS:
            raise FormError(f"form.fields must be an object with 1 to {MAX_FIELDS} fields")
        out["fields"] = {}
        for name, sub in fields.items():
            if not isinstance(name, str) or not _NAME.fullmatch(name):
                raise FormError("a field's name is a-z, 0-9 and _, at most 32, a letter first")
            if not _YES_NO_WORDS.isdisjoint(name.split("_")):
                raise FormError(f"field {name}: a name with a yes or a no in it cannot be told")
            try:
                out["fields"][name] = parse_form(
                    sub, max_options=max_options, clean=clean, nested=True
                )
            except FormError as exc:
                raise FormError(f"field {name}: {exc}") from None
        required = form.get("required", list(fields))
        if not isinstance(required, list) or any(
            not isinstance(r, str) or r not in fields for r in required
        ):
            raise FormError("form.required must be a list of names of form.fields")
        out["required"] = [n for n in fields if n in required]
    if not nested:
        _bound(out, say_max)
    return out


def form_of(q: dict[str, Any]) -> dict[str, Any]:
    """The form of a stored question, also of one from before there were forms."""
    form = q.get("form")
    if isinstance(form, dict) and form.get("type") in _KEYS:
        return form
    options = q.get("options") or []
    return {"type": "choice", "options": list(options)} if options else YES_NO


# -- values -----------------------------------------------------------------------------------


def _from_iso(text: str, kind: str) -> date | time | datetime:
    """An ISO 8601 value; a date with a time gets the machine's zone."""
    if kind == "date":
        return datetime.fromisoformat(text).date()
    if kind == "time":
        t = time.fromisoformat(text)
        if t.tzinfo is not None:
            raise ValueError("a time of day has no zone")
        return t
    if len(text) <= 10:
        raise ValueError("no time of day")
    return _aware(datetime.fromisoformat(text))


class _NoSuchTime(Exception):
    """The clocks were put forward over it."""


def _aware(v: datetime) -> datetime:
    """``v`` with the machine's zone; without one of its own, it is local."""
    got = v.astimezone()
    if v.tzinfo is None and datetime.fromtimestamp(got.timestamp()) != v.replace(fold=0):
        raise _NoSuchTime
    return got


def _iso(v: date | time | datetime) -> str:
    if isinstance(v, time):
        return v.isoformat(timespec="minutes")
    return v.isoformat(timespec="seconds") if isinstance(v, datetime) else v.isoformat()


def local(now: float) -> datetime:
    """``now`` as the naive local time that spoken words are resolved against."""
    return datetime.fromtimestamp(now)


def need(form: dict[str, Any]) -> Invalid:
    """What an answer to ``form`` has to be: said with the question, and when an answer
    was not understood."""
    kind = form["type"]
    if kind == "number":
        low, high = form.get("min"), form.get("max")
        if low is not None and high is not None:
            return Invalid("proxy.need_number_between", min=low, max=high)
        return Invalid("proxy.need_whole_number" if form.get("integer") else "proxy.need_number")
    if kind == "datetime":
        return Invalid(f"proxy.need_{form['kind']}")
    if kind == "fields":
        return Invalid("proxy.need_fields", names=names(form["required"] or form["fields"]))
    return Invalid(
        {
            "yes_no": "proxy.how_yes_no",
            "choice": "proxy.how_options",
            "text": "proxy.need_text",
        }[kind]
    )


def need_in_field(form: dict[str, Any], name: str) -> Invalid:
    """What the one field ``name`` has to be. Its options are said, for the question did not
    list them."""
    sub = form["fields"][name]
    why = need(sub)
    if sub["type"] == "yes_no":  # a bare "yes" would not say what for
        return Invalid("proxy.need_named_yes_no", name=names([name]))
    if sub["type"] == "choice":
        why = Invalid("proxy.need_one_of", options=", ".join(sub["options"]))
    return Invalid("proxy.need_in_field", name=names([name]), why=why)


def names(fields: Any) -> str:
    return ", ".join(str(f).replace("_", " ") for f in fields)


def _check_number(form: dict[str, Any], v: Any, lang: str) -> int | float:
    if isinstance(v, str):
        v = words.parse_number(v, lang, str(form.get("unit") or ""))
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not abs(v) <= _NUMBER_MAX:
        raise need(form)  # nan and infinity too
    low, high = form.get("min"), form.get("max")
    if form.get("integer") and not float(v).is_integer():
        raise Invalid("proxy.need_whole_number")
    if (low is not None and v < low) or (high is not None and v > high):
        if low is not None and high is not None:
            raise need(form)
        if low is not None:
            raise Invalid("proxy.need_at_least", min=low)
        raise Invalid("proxy.need_at_most", max=high)
    return int(v) if float(v).is_integer() else float(v)


def _check_when(form: dict[str, Any], v: Any, now: datetime, lang: str) -> str:
    kind = form["kind"]
    if not isinstance(v, str) or len(v) > 200:
        raise need(form)
    got: date | time | datetime | None
    try:
        got = _from_iso(v.strip(), kind)
    except (ValueError, OverflowError, OSError):
        try:
            got = words.parse_when(v, kind, now, lang)
            if isinstance(got, datetime):
                got = _aware(got)
        except words.Incomplete:
            raise need(form) from None
        except _NoSuchTime:
            raise Invalid("proxy.need_real_time") from None
    except _NoSuchTime:
        raise Invalid("proxy.need_real_time") from None
    if got is None:
        raise need(form)
    if not isinstance(got, date) or isinstance(got, datetime):  # as it is said: to the minute
        got = got.replace(second=0, microsecond=0)
    for key, phrase in (("not_before", "proxy.need_later"), ("not_after", "proxy.need_earlier")):
        if form.get(key):
            bound = _from_iso(form[key], kind)
            wrong = got < bound if key == "not_before" else got > bound  # type: ignore[operator]
            if wrong:
                raise Invalid(phrase, when=_say_when(form[key], kind, now, lang))
    if not form.get("not_before") and not isinstance(got, time):
        start = now.replace(second=0, microsecond=0).astimezone()
        if got < (start if isinstance(got, datetime) else now.date()):
            raise Invalid("proxy.need_future")
    return _iso(got)


def supported(form: dict[str, Any], value: Any, said: str, now: datetime, lang: str) -> bool:
    """Is a value that a model read out of ``said`` made of the person's own words?"""
    kind = form["type"]
    if words.doubt(said, lang):
        return False
    if kind == "number":
        n = words.one_number(said, lang, str(form.get("unit") or ""))
        return n is not None and float(value) == n
    if kind == "datetime":
        return words.supports_when(_from_iso(value, form["kind"]), said, now, lang, form["kind"])
    return set(plain(str(value)).split()) <= set(plain(said).split())


def check(form: dict[str, Any], value: Any, now: datetime, lang: str) -> Any:
    """``value`` as it is stored, for every form but ``fields``; :class:`Invalid` when it does
    not fit."""
    kind = form["type"]
    if kind == "number":
        return _check_number(form, value, lang)
    if kind == "datetime":
        return _check_when(form, value, now, lang)
    if kind == "text":
        text = " ".join(str(value).split()) if isinstance(value, str) else ""
        text = "".join(c for c in text if c.isprintable())
        if not text:
            raise need(form)
        if len(text) > form["max_chars"]:
            raise Invalid("proxy.need_shorter")
        return text
    if kind == "choice":
        if isinstance(value, str) and (got := option(form["options"], value)):
            return got
        raise need(form)
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and (answer := yes_no(value)):
        return answer == "yes"
    raise need(form)


def yes_no(typed_text: str) -> str | None:
    c = typed_text.strip().lower()
    if c in ("yes", "y", "tak", "t"):
        return "yes"
    return "no" if c in ("no", "n", "nie") else None


def option(options: list[str], typed_text: str) -> str | None:
    """The option that was typed: its number or its text."""
    c = typed_text.strip()
    i = text_index(options, c)
    if i is None and c.isdecimal() and len(c) < 4:
        i = number_index(options, int(c), place=True)
    return None if i is None else options[i]


def _pairs(form: dict[str, Any], text: str) -> dict[str, Any]:
    """``a=1 b=two words`` or a JSON object; every name must be a field."""
    if text.lstrip().startswith("{"):
        try:
            got = json.loads(text)
        except (ValueError, RecursionError):
            raise need(form) from None
        if set(got) - set(form["fields"]):
            raise need(form)
        return dict(got)
    marks = list(re.finditer(r"(?:^|\s)([a-z][a-z0-9_]*)=", text))
    if not marks or text[: marks[0].start()].strip():
        raise need(form)
    out: dict[str, Any] = {}
    for m, end in zip(marks, [*(n.start() for n in marks[1:]), len(text)], strict=True):
        if m[1] not in form["fields"] or m[1] in out:
            raise need(form)
        out[m[1]] = text[m.end() : end].strip()
    return out


def complete(form: dict[str, Any], got: dict[str, Any]) -> dict[str, Any]:
    """``got`` in the order of the form; :class:`Invalid` names the fields that are missing."""
    if missing := [n for n in form["required"] if n not in got]:
        raise Invalid("proxy.need_fields", names=names(missing))
    if not got:
        raise need(form)
    return {n: got[n] for n in form["fields"] if n in got}


def check_field(form: dict[str, Any], name: str, value: Any, now: datetime, lang: str) -> Any:
    try:
        return check(form["fields"][name], value, now, lang)
    except Invalid as exc:
        raise Invalid("proxy.need_in_field", name=names([name]), why=exc) from None


def typed(form: dict[str, Any], text: str, now: datetime, lang: str) -> Any:
    """An answer typed at the computer; :class:`Invalid` when it does not fit."""
    if form["type"] != "fields":
        return check(form, text, now, lang)
    got = {n: check_field(form, n, v, now, lang) for n, v in _pairs(form, text).items()}
    return complete(form, got)


def heard(form: dict[str, Any], text: str, now: datetime, lang: str) -> Any | None:
    """A spoken number, date, time or text, understood without a model; ``None`` when the
    words are not known, :class:`Invalid` when they are and do not fit."""
    kind = form["type"]
    if kind == "number":
        n = words.parse_number(text, lang, str(form.get("unit") or ""))
        return None if n is None else check(form, n, now, lang)
    if kind == "datetime":
        try:
            if words.parse_when(text, form["kind"], now, lang) is None:
                return None
        except words.Incomplete:
            raise need(form) from None
        return check(form, text, now, lang)
    return check(form, text, now, lang) if kind == "text" else None


# -- said aloud --------------------------------------------------------------------------------


def _say_when(iso: str, kind: str, now: datetime, lang: str) -> str:
    v = _from_iso(iso, kind)
    if isinstance(v, datetime):
        return words.say_moment(v, now, lang)
    return words.say_time(v, lang) if isinstance(v, time) else words.say_date(v, now, lang)


def say_value(form: dict[str, Any], value: Any, now: datetime, lang: str) -> str:
    """A stored value in words, to be said back."""
    kind = form["type"]
    if kind == "yes_no":
        return msg("proxy.answer_yes" if value is True else "proxy.answer_no", lang)
    if kind == "number":
        return f"{words.say_number(value, lang)} {form.get('unit') or ''}".strip()
    if kind == "datetime":
        return _say_when(value, form["kind"], now, lang)
    if kind == "fields":
        subs = form["fields"]
        return "; ".join(
            f"{names([n])}: {say_value(subs[n], v, now, lang)}" for n, v in value.items()
        )
    return str(value)


def confirm(form: dict[str, Any], value: Any, now: datetime, lang: str) -> Invalid:
    """The question that says ``value`` back, all of it. A bare "no" gets a sentence of its
    own."""
    said = " ".join(say_value(form, value, now, lang).split()).rstrip(".")
    short = form["type"] == "yes_no" or (form["type"] == "choice" and is_yes_no_word(said))
    return Invalid("proxy.confirm_yes_no" if short else "proxy.confirm_value", value=said)


def hint(form: dict[str, Any]) -> str:
    """The form in a few characters, for the command line."""
    kind = form["type"]
    if kind == "yes_no":
        return "yes | no"
    if kind == "choice":
        return " | ".join(f"{i}: {o}" for i, o in enumerate(form["options"], 1))
    if kind == "fields":
        need_ = form["required"]
        return " ".join(
            f"{n}=<{hint(sub)}>" if n in need_ else f"[{n}=<{hint(sub)}>]"
            for n, sub in form["fields"].items()
        )
    if kind == "datetime":
        bounds = (form.get("not_before"), form.get("not_after"))
        what = str(form["kind"])
    elif kind == "number":
        bounds = (form.get("min"), form.get("max"))
        what = " ".join(p for p in ("whole number" if form["integer"] else "number", form["unit"]))
        what = what.strip()
    else:
        return f"text, at most {form['max_chars']} characters"
    low, high = bounds
    return (
        what
        + (f", from {low}" if low is not None else "")
        + (f", to {high}" if high is not None else "")
    )

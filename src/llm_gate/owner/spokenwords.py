# SPDX-License-Identifier: AGPL-3.0-or-later
"""Numbers, dates and times as a person says them, in Polish and English.

No model: a phrase is understood as a whole or not at all, so a word that is not known
here gives ``None`` and never a guess from the rest. Relative words ("tomorrow at five",
"za dwie godziny") are resolved against the ``now`` that is passed in.

An hour that may be morning or evening ("at five", "o piątej") is read as 13:00-18:00 for
one to six and as the morning for seven to eleven; when that has passed today, the later
one is taken. What was understood is always said back to the person.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from typing import Any

_TOKEN = re.compile(r"\d+(?:[:.,/-]\d+)*|[^\W\d_]+(?:['’][^\W\d_]+)?|-(?=\d)")
_BROKEN = re.compile(rf"{_TOKEN.pattern}|(?:[,.;!?]+(?=\s|$)|…)")
_DASHES = {0x2212: "-", 0x2013: "-"}  # a minus sign and a longer dash
# "5%", "$5", "<5": another number than 5, unless the unit says so. And a dash that is alone.
_SIGN = re.compile(r"[%$€£¥<>~≈°=+*/^#&@±]")
_SIGNS = {"%": "percent", "$": "dollars", "€": "euros", "°": "degrees"}
_LONE_DASH = re.compile(r"(?:^|\s)-\s")
_ASKS = re.compile(
    r"^\W*(?:czy\b|(?:is|was|are|were|should|would|could|can)\s+(?:it|that|this|they|we|i|you)\b)",
    re.IGNORECASE,
)
_AM_PM = re.compile(r"\b([ap])\.?\s?m\b\.?")


def _w(text: str) -> list[str]:
    return text.split()


def tokens(text: str, lang: str = "", *, breaks: bool = False) -> list[str]:
    """The words and numbers in ``text``; with ``breaks`` also a "|" for a comma or a stop."""
    text = _AM_PM.sub(r"\1m", str(text).lower().translate(_DASHES))
    if breaks:
        t = [w if w[0] not in ",.;!?…" else "|" for w in _BROKEN.findall(text)]
    else:
        t = _TOKEN.findall(text)
    # "Ten" is "this" in Polish, and no number.
    return ["tę" if w == "ten" else w for w in t] if lang == "pl" else t


# "Not", "or", "unless": what follows is not simply what the person wants.
_NOT = (
    r"nie|nope|not|never|none|nothing|neither|nor|without|bez|nigdy|cannot|żad\w+|\w+n['’ ]t"
    r"|dont|wont|cant|doesnt|didnt|isnt|odmawiam|no way|wcale|ani|except|but|unless|wait|if|chyba że"
    r"|oprócz|poza|czekaj|zaczekaj|jeśli|jeżeli|gdyby|zamiast|instead"
)
_EITHER = (
    r"or(?! so\b)|either|albo|lub|bądź|czy|ewentualnie|between|między|pomiędzy|from\b.*\bto|od\b.*\bdo"
    r"|over|under|above|below|than|at least|at most|ponad|poniżej|powyżej|niż|co najmniej"
    r"|co najwyżej"
)
_DOUBT = {
    "pl": re.compile(rf"\b(?:{_NOT}|{_EITHER})\b|(?<!^)\bno\b", re.IGNORECASE),
    "en": re.compile(rf"\b(?:{_NOT}|{_EITHER}|no)\b", re.IGNORECASE),
}


def asks(text: str) -> bool:
    """Is ``text`` a question, by its mark or by the order of its words ("is it five")?"""
    return "?" in text or bool(_ASKS.match(text))


def doubt(text: str, lang: str) -> bool:
    """Is there a "not", a choice, a condition or a range in ``text``? A value that a model
    reads out of it may be the one that the person does not want. "No" begins a Polish
    sentence without saying no."""
    return bool(_DOUBT[lang].search(text.strip()))


# -- numbers --------------------------------------------------------------------------------
_SMALL: dict[str, int] = {
    w: n
    for n, words in enumerate(
        (
            "zero",
            "jeden jedna jedno jedną one",
            "dwa dwie two",
            "trzy three",
            "cztery four",
            "pięć five",
            "sześć six",
            "siedem seven",
            "osiem eight",
            "dziewięć nine",
            "dziesięć ten",
            "jedenaście eleven",
            "dwanaście twelve",
            "trzynaście thirteen",
            "czternaście fourteen",
            "piętnaście fifteen",
            "szesnaście sixteen",
            "siedemnaście seventeen",
            "osiemnaście eighteen",
            "dziewiętnaście nineteen",
        )
    )
    for w in words.split()
}
_TENS = {
    w: n * 10
    for n, words in enumerate(
        (
            "dwadzieścia twenty",
            "trzydzieści thirty",
            "czterdzieści forty",
            "pięćdziesiąt fifty",
            "sześćdziesiąt sixty",
            "siedemdziesiąt seventy",
            "osiemdziesiąt eighty",
            "dziewięćdziesiąt ninety",
        ),
        2,
    )
    for w in words.split()
}
_HUNDREDS = {
    w: (n + 1) * 100
    for n, w in enumerate(
        _w("sto dwieście trzysta czterysta pięćset sześćset siedemset osiemset dziewięćset")
    )
}
_THOUSAND = {"tysiąc", "tysiące", "tysięcy", "thousand"}
_POINT = {"przecinek", "kropka", "point", "comma"}
NUMBER_WORDS = frozenset({*_SMALL, *_TENS, *_HUNDREDS, *_THOUSAND, "hundred", "pół", "half"})


def _tens(t: list[str], i: int) -> tuple[int, int] | None:
    if i < len(t) and t[i] in _TENS:
        n = _TENS[t[i]]
        if i + 1 < len(t) and 1 <= _SMALL.get(t[i + 1], 0) <= 9:
            return n + _SMALL[t[i + 1]], i + 2
        return n, i + 1
    if i < len(t) and t[i] in _SMALL:
        return _SMALL[t[i]], i + 1
    return None


def _below_1000(t: list[str], i: int) -> tuple[int, int] | None:
    hundreds, j = 0, i
    if i < len(t) and t[i] in _HUNDREDS:
        hundreds, j = _HUNDREDS[t[i]], i + 1
    elif i + 1 < len(t) and t[i + 1] == "hundred":
        n = 1 if t[i] == "a" else _SMALL.get(t[i], 0)
        if not 1 <= n <= 9:
            return None
        hundreds, j = n * 100, i + 2
        if j < len(t) and t[j] == "and" and _tens(t, j + 1):
            j += 1
    if not hundreds:
        return _tens(t, i)
    rest = _tens(t, j)
    return (hundreds + rest[0], rest[1]) if rest and rest[0] else (hundreds, j)


def take_int(t: list[str], i: int) -> tuple[int, int] | None:
    """The whole number that begins at ``t[i]``, in digits or words, and where it ends."""
    if i >= len(t):
        return None
    if t[i].isdecimal():
        n, i = t[i], i + 1
        if len(n) <= 3 and n[0] != "0":  # 12 000
            while i < len(t) and t[i].isdecimal() and len(t[i]) == 3:
                n, i = n + t[i], i + 1
        return (int(n), i) if len(n) <= 15 else None
    if t[i] in _THOUSAND or (t[i] == "a" and i + 1 < len(t) and t[i + 1] in _THOUSAND):
        head: tuple[int, int] | None = (1, i + (t[i] == "a"))
    else:
        head = _below_1000(t, i)
    if head is None:
        return None
    n1, j = head
    if j < len(t) and t[j] in _THOUSAND and n1:
        rest = _below_1000(t, j + 1)
        return (n1 * 1000 + rest[0], rest[1]) if rest and rest[0] else (n1 * 1000, j + 1)
    return n1, j


def _take_number(t: list[str], i: int, lang: str) -> tuple[float, int] | None:
    if i >= len(t):
        return None
    if t[i] in ("półtora", "półtorej"):
        return 1.5, i + 1
    if t[i] in ("pół", "half"):
        return 0.5, i + 1
    if m := re.fullmatch(r"(\d+)([.,])(\d+)", t[i]):
        whole, sep, part = m.groups()
        if len(part) == 3 and len(whole) <= 3:
            if sep == "," and lang == "en":
                return float(whole + part), i + 1
            if sep == "," or lang == "pl":
                return None  # ten, or ten thousand?
        return float(f"{whole}.{part}"), i + 1
    got = take_int(t, i)
    if got is None:
        return None
    n, j = got
    if t[j : j + 2] == ["i", "pół"]:
        return n + 0.5, j + 2
    if t[j : j + 3] == ["and", "a", "half"]:
        return n + 0.5, j + 3
    if j + 1 < len(t) and t[j] in _POINT:
        digits, k = "", j + 1
        while k < len(t) and (t[k].isdecimal() or _SMALL.get(t[k], 10) < 10):
            digits, k = digits + (t[k] if t[k].isdecimal() else str(_SMALL[t[k]])), k + 1
        if k == j + 1 and (tens := _tens(t, k)):
            digits, k = str(tens[0]), tens[1]
        return (float(f"{n}.{digits}"), k) if digits else None
    return float(n), j


_FILLERS = frozenset(
    _w(
        "proszę poproszę to będzie niech powiedzmy więc dobrze chcę daj ustaw eee yyy hm hmm uh um "
        "please well it's it is make let's so i'd like want say ok okay okej the"
    )
)


# The part of them that may stand beside a yes or a no: "say yes" is not a yes.
COURTESY = frozenset(
    _w("proszę poproszę więc dobrze eee yyy hm hmm uh um please well so ok okay okej")
)


def courtesy(word: str) -> bool:
    return word in COURTESY


def filler(word: str) -> bool:
    """A word that changes nothing."""
    return word in _FILLERS


def trimmed(t: list[str], lang: str) -> list[str]:
    """``t`` without the fillers at both ends. "No" is one in Polish, as the first word only."""
    a, b = int(lang == "pl" and len(t) > 1 and t[0] == "no"), len(t)
    while a < b and (filler(t[a]) or t[a] == "|"):
        a += 1
    while b > a and (filler(t[b - 1]) or t[b - 1] == "|"):
        b -= 1
    return t[a:b]


# Words that are the same unit. Any other unit has to be said as the form has it.
_UNITS = [
    frozenset(_w(line))
    for line in (
        "s sekunda sekundę sekundy sekund second seconds",
        "min minuta minutę minuty minut minute minutes",
        "h godzina godzinę godziny godzin hour hours",
        "dzień dni day days",
        "tydzień tygodnie tygodni week weeks",
        "miesiąc miesiące miesięcy month months",
        "rok lata lat year years",
        "zł pln złoty złote złotych",
        "eur euro euros",
        "usd dolar dolary dolarów dollar dollars",
        "procent procenta percent",
        "stopień stopnie stopni degree degrees",
        "szt sztuka sztukę sztuki sztuk piece pieces",
        "osoba osobę osoby osób person persons people",
        "raz razy time times",
        "kg kilogram kilogramy kilogramów kilograms",
        "m metr metry metrów meter meters metre metres",
        "km kilometr kilometry kilometrów kilometer kilometers kilometre kilometres",
    )
]


def unit_words(unit: str) -> frozenset[str]:
    own = tokens(unit)
    return frozenset(own).union(*(u for u in _UNITS if len(own) == 1 and own[0] in u))


def odd_signs(text: str, unit: str) -> bool:
    """Is there a sign in ``text`` that changes a number, and that ``unit`` does not cover?"""
    known = unit_words(unit)
    signs = set(_SIGN.findall(text)) - set(unit)
    return any(_SIGNS.get(s) not in known for s in signs) or bool(
        _LONE_DASH.search(text.translate(_DASHES))
    )


def parse_number(text: str, lang: str, unit: str = "") -> float | None:
    """The number that ``text`` is, with nothing around it but fillers and the unit, and no
    pause inside ("twenty, five" may be two numbers)."""
    if asks(text) or odd_signs(text, unit):
        return None
    t = trimmed(tokens(text, lang, breaks=True), lang)
    sign = 1
    if t and t[0] in ("-", "minus"):
        sign, t = -1, t[1:]
    got = _take_number(t, 0, lang)
    if got is None:
        return None
    if not unit_words(unit).issuperset(t[got[1] :]):
        return None
    return sign * got[0]


# "That one", "no one": not a number.
_NOT_COUNTED = frozenset(_w("the this that which another no any every each some first second last"))
# They change a number that stands before them, and the number is not known then.
_SCALES = frozenset(
    _w(
        "k m mln mld tys hundred million millions billion milion miliony milionów miliard miliardy "
        "miliardów dozen dozens tuzin tuziny couple para parę kilka kilkanaście few several"
    )
)
_ANY_UNIT = frozenset().union(*_UNITS)


def _counts(t: list[str], i: int) -> bool:
    """Is a "one" at ``t[i]`` a number?"""
    return not (t[i] == "one" and ((i and t[i - 1] in _NOT_COUNTED) or t[i + 1 : i + 2] == ["of"]))


def find_numbers(t: list[str], lang: str) -> list[tuple[float, int, int]] | None:
    """Every number in the tokens ``t``, and where it begins and ends; ``None`` when one of them
    is not certain ("5k", "2-3", "ten thousand" written as 10.000 in Polish)."""
    out, i = [], 0
    while i < len(t):
        got = _take_number(t, i, lang) if _counts(t, i) else None
        if got is not None:
            minus = bool(i) and t[i - 1] in ("-", "minus")
            out.append((-got[0] if minus else got[0], i - minus, got[1]))
            i = got[1]
        elif t[i] in _SCALES or t[i][0].isdecimal():
            return None
        else:
            i += 1
    return out


def one_number(text: str, lang: str, unit: str) -> float | None:
    """The number in ``text``, when there is just one and no other unit follows it."""
    if asks(text) or odd_signs(text, unit):
        return None
    t = tokens(text, lang, breaks=True)
    found = find_numbers(t, lang)
    if not found or len(found) > 1:
        return None
    n, _start, end = found[0]
    after = t[end] if end < len(t) else ""
    return None if after in _ANY_UNIT and after not in unit_words(unit) else n


def amounts(text: str, lang: str) -> list[str]:
    """The numbers in ``text``, in their order, for comparing two texts: words and digits
    alike, and what is written with digits but is no number as it stands."""
    t, out, i = tokens(text, lang, breaks=True), [], 0
    while i < len(t):
        got = _take_number(t, i, lang) if _counts(t, i) else None
        if got is not None:
            out.append(say_number(got[0], "en"))
            i = got[1]
            continue
        if t[i][0].isdecimal() or t[i] in _SCALES:
            out.append(t[i])
        i += 1
    return out


# -- dates and times ------------------------------------------------------------------------
_ORDINAL_STEMS = _w(
    "pierwsz drug trzeci czwart piąt szóst siódm ósm dziewiąt dziesiąt jedenast dwunast trzynast "
    "czternast piętnast szesnast siedemnast osiemnast dziewiętnast dwudziest"
)
_EN_ORDINALS = _w(
    "first second third fourth fifth sixth seventh eighth ninth tenth eleventh twelfth thirteenth "
    "fourteenth fifteenth sixteenth seventeenth eighteenth nineteenth twentieth"
)


def _ordinals(ends: dict[str, tuple[str, ...]]) -> dict[str, int]:
    out: dict[str, int] = {}
    for n, stem in enumerate(_ORDINAL_STEMS, 1):
        for end in ends.get(stem, ends[""]):
            out[stem + end] = n
    return out


# "piąta", "o piątej"; "piąty", "piątego".
_HOURS = _ordinals({"": ("a", "ej"), "drug": ("a", "iej"), "trzeci": ("a", "ej")})
_DAYS = {
    **_ordinals({"": ("y", "ego"), "drug": ("i", "iego"), "trzeci": ("", "ego")}),
    "trzydziesty": 30,
    "trzydziestego": 30,
    **{w: n for n, w in enumerate(_EN_ORDINALS, 1)},
    "thirtieth": 30,
}
_HOUR_NAMES = {0: "zero", **{n: w for w, n in _HOURS.items() if w.endswith("a")}}
_WEEKDAYS = {
    w: n
    for n, words in enumerate(
        (
            "poniedziałek monday",
            "wtorek tuesday",
            "środa środę wednesday",
            "czwartek thursday",
            "piątek friday",
            "sobota sobotę saturday",
            "niedziela niedzielę sunday",
        )
    )
    for w in words.split()
}
# "Od poniedziałku do piątku": for comparing two texts.
_DAY_CASES = {
    w: n
    for n, line in enumerate(
        (
            "poniedziałku",
            "wtorku",
            "środy środzie",
            "czwartku",
            "piątku",
            "soboty sobocie",
            "niedzieli",
        )
    )
    for w in line.split()
}
_PL_MONTHS = _w(
    "stycznia lutego marca kwietnia maja czerwca lipca sierpnia września października "
    "listopada grudnia"
)
_EN_MONTHS = _w(
    "january february march april may june july august september october november december"
)
_MONTHS = {w: n for names in (_PL_MONTHS, _EN_MONTHS) for n, w in enumerate(names, 1)}
_TODAY = {"dziś": 0, "dzisiaj": 0, "today": 0, "jutro": 1, "tomorrow": 1, "pojutrze": 2}
_SPANS = {
    **dict.fromkeys(_w("minuta minutę minuty minut minute minutes"), "m"),
    **dict.fromkeys(_w("godzina godzinę godziny godzin hour hours"), "h"),
    **dict.fromkeys(_w("dzień dni day days"), "d"),
    **dict.fromkeys(_w("tydzień tygodnie tygodni week weeks"), "w"),
}
_SKIP = frozenset(
    _w("a o w we na at on of o'clock o’clock godzina godzinie godzinę godz dnia roku ten tę this")
)
_WHEN_WORDS = frozenset(
    {*_HOURS, *_DAYS, *_WEEKDAYS, *_MONTHS, *_TODAY, *_SPANS}
    | set(_w("rano wieczorem południu południe północ północy morning evening noon midnight"))
)


class Incomplete(Exception):
    """Understood, but the day or the time of day is missing."""


@dataclass
class _When:
    day: date | None = None
    weekday: bool = False  # the day was said as one of the week, and may be said as a date too
    dated: bool = False  # or as a day of a month
    at: datetime | None = None  # an exact moment ("in two hours")
    hour: int | None = None
    minute: int | None = None
    exact: bool = False  # the hour is one of 24
    part: str = ""  # am, pm, evening, night
    midnight: bool = False
    hour_end: int = -1  # where the minutes would begin
    used: set[int] = field(default_factory=set)  # the tokens that say all this

    def set_day(self, d: date) -> bool:
        if self.day is not None or self.at is not None:
            return False
        self.day = d
        return True

    def set_weekday(self, d: date) -> bool:
        if self.dated and self.day is not None and not self.weekday:
            self.weekday = True
            return self.day.weekday() == d.weekday()
        self.weekday = True
        return self.set_day(d)

    def set_date(self, d: date) -> bool:
        if self.weekday and not self.dated and self.day is not None:
            self.dated = True
            same, self.day = self.day.weekday() == d.weekday(), d
            return same
        self.dated = True
        return self.set_day(d)

    def set_time(self, h: int, m: int | None, *, exact: bool = False) -> bool:
        if self.hour is not None or self.at is not None or not (0 <= h <= 23):
            return False
        if m is not None and not 0 <= m <= 59:
            return False
        self.hour, self.minute, self.exact = h, m, exact or h > 12 or h == 0
        return True

    def set_part(self, part: str) -> bool:
        if self.part:
            return False
        self.part = part
        return True


_DAY_ENDS = frozenset(_w("st nd rd th go ego"))


def _take_hour(t: list[str], i: int) -> tuple[int, int] | None:
    if i < len(t) and t[i] in _HOURS:
        n = _HOURS[t[i]]
        if n == 20 and i + 1 < len(t) and _HOURS.get(t[i + 1], 9) <= 3:
            return 20 + _HOURS[t[i + 1]], i + 2
        return n, i + 1
    if i < len(t) and t[i].isdecimal() and len(t[i]) <= 2:
        # "5th" is a day.
        return None if t[i + 1 : i + 2] and t[i + 1] in _DAY_ENDS else (int(t[i]), i + 1)
    got = _tens(t, i)
    return got if got and got[0] <= 23 else None


def _take_day(t: list[str], i: int) -> tuple[int, int] | None:
    if i < len(t) and t[i] in _DAYS:
        n = _DAYS[t[i]]
        if n in (20, 30) and i + 1 < len(t) and _DAYS.get(t[i + 1], 99) < 10:
            return n + _DAYS[t[i + 1]], i + 2
        return n, i + 1
    if i + 1 < len(t) and t[i] in ("twenty", "thirty") and _DAYS.get(t[i + 1], 99) < 10:
        return _TENS[t[i]] + _DAYS[t[i + 1]], i + 2
    if i < len(t) and t[i].isdecimal() and len(t[i]) <= 2:
        end = i + 1
        return int(t[i]), end + (end < len(t) and t[end] in _DAY_ENDS)
    return None


def _take_span(t: list[str], i: int, lang: str) -> tuple[timedelta, bool, int] | None:
    """A length of time: how long, whether it is whole days, where it ends."""
    if i < len(t) and t[i] == "kwadrans":
        return timedelta(minutes=15), False, i + 1
    if t[i : i + 3] == ["half", "an", "hour"]:
        return timedelta(minutes=30), False, i + 3
    n: float = 1
    if i < len(t) and t[i] in ("a", "an"):
        i += 1
    elif i < len(t) and t[i] not in _SPANS:
        got = _take_number(t, i, lang)
        if got is None:
            return None
        n, i = got
    unit = _SPANS.get(t[i]) if i < len(t) else None
    if unit is None or n > 100_000:
        return None
    if unit in "dw":
        return (timedelta(days=n * (7 if unit == "w" else 1)), True, i + 1) if n % 1 == 0 else None
    return timedelta(minutes=n * (60 if unit == "h" else 1)), False, i + 1


def _next(month: int, day: int, year: int | None, now: datetime) -> date | None:
    for y in (year,) if year else (now.year, now.year + 1):
        try:
            d = date(y, month, day)
        except ValueError:
            continue
        if year or d >= now.date():
            return d
    return None


def _take_date(t: list[str], i: int, now: datetime) -> tuple[date, int] | None:
    """A day of the calendar at ``t[i]``."""
    if m := re.fullmatch(r"(\d{4})-(\d{1,2})-(\d{1,2})", t[i]):
        y, mo, d = map(int, m.groups())
        got = _next(mo, d, y, now) if y else None
        return (got, i + 1) if got else None
    if m := re.fullmatch(r"(\d{1,2})\.(\d{1,2})(?:\.(\d{4}))?", t[i]):
        d, mo = int(m[1]), int(m[2])
        if not m[3] and d <= 23:  # 5.10 may be a time
            return None
        got = _next(mo, d, int(m[3]) if m[3] else None, now)
        return (got, i + 1) if got else None
    if t[i] in _MONTHS:
        month, day = _MONTHS[t[i]], _take_day(t, i + 1 + (t[i + 1 : i + 2] == ["the"]))
    else:
        day = _take_day(t, i)
        j = day[1] if day else 0
        j += t[j : j + 1] in (["of"], ["|"])  # "3. stycznia"
        if day is None or j >= len(t) or t[j] not in _MONTHS:
            return None
        month, day = _MONTHS[t[j]], (day[0], j + 1)
    if day is None:
        return None
    n, j = day
    if t[j : j + 1] == ["|"] and re.fullmatch(r"20\d\d", (t[j + 1 : j + 2] or [""])[0]):
        j += 1  # "December 25, 2030"
    year = int(t[j]) if j < len(t) and re.fullmatch(r"20\d\d", t[j]) else None
    got = _next(month, n, year, now)
    return (got, j + (year is not None)) if got else None


def _around(t: list[str], i: int) -> tuple[int, int, int] | None:
    """Minutes before or after an hour ("half past five", "wpół do szóstej")."""
    if t[i] in ("wpół", "pół") and t[i + 1 : i + 2] == ["do"]:
        h = _take_hour(t, i + 2)
        return ((h[0] - 1) % 24 or 12, 30, h[1]) if h else None
    if t[i] == "half" and (h := _take_hour(t, i + 1)):  # "half nine" is 9:30
        return h[0], 30, h[1]
    before = t[i] == "za"
    j = i + before
    bare = False  # "five to six" may be a time, and it may be two
    if j < len(t) and t[j] in ("kwadrans", "quarter", "half"):
        n, k = {"half": 30}.get(t[j], 15), j + 1
    elif got := take_int(t, j):
        n, k = got
        bare = t[k : k + 1] not in (["minutes"], ["minute"], ["minut"], ["minuty"])
        k += not bare
    else:
        return None
    if not 1 <= n <= 59:
        return None
    if not before:
        if k >= len(t) or t[k] not in ("po", "past", "after", "to"):
            return None
        before, k = t[k] == "to", k + 1
        if before and bare:
            return None
    elif k >= len(t) or t[k] not in _HOURS:  # "za pięć szósta", and not "za pięć minut"
        return None
    h = _take_hour(t, k)
    if h is None:
        return None
    return ((h[0] - 1) % 24 or 12, 60 - n, h[1]) if before else (h[0], n, h[1])


_PARTS = {
    "rano": "am",
    "ranem": "am",
    "am": "am",
    "morning": "am",
    "popołudniu": "pm",
    "pm": "pm",
    "afternoon": "pm",
    "wieczorem": "evening",
    "evening": "evening",
    "nocy": "night",
    "night": "night",
}


def _later(now: datetime, long: timedelta) -> datetime:
    """``now`` and so much more by the clock that never jumps, with the zone of then."""
    return (now.astimezone(UTC) + long).astimezone()


# With one of these a day or an hour is another one, or a bound.
_BENDS = frozenset(
    _w(
        "after before by next last past until till since yesterday wczoraj przed po następny "
        "następnym następną przyszły przyszłym przyszłą zeszły zeszłym poprzedni minus"
    )
)
# After one of these a number is an hour; before one of the others it is not that of a noun.
_AT = frozenset(_w("at around about o około koło gdzieś circa"))
_FREE = _AT | frozenset(
    _w(
        "| is would sounds works looks seems maybe perhaps i please thanks then or so good fine ok "
        "okay sharp and on in the będzie chyba może dzięki proszę jest pasuje dobrze na w we"
    )
)


def _is_hour(t: list[str], i: int, end: int) -> bool:
    """Is the number ``t[i:end]`` an hour, and not how many there are of something?"""
    if end < len(t) and (got := _minutes(t, end)):
        end = got[1]
    if t[i] in _HOURS or (i and t[i - 1] in _AT) or end >= len(t):
        return True
    return t[end] in _FREE or t[end] in _PARTS or t[end] in _WHEN_WORDS - {*_SPANS, "second"}


def _read(t: list[str], now: datetime, lang: str, *, loose: bool = False) -> _When | None:
    """``loose``: words that have nothing to do with a day or an hour are passed over. Where it
    is not certain what a word belongs to, there is no reading."""
    w, i = _When(), int(lang == "pl" and len(t) > 1 and t[0] == "no")
    today = now.date()
    while i < len(t):
        a, two = t[i], t[i : i + 2]
        ok, start = True, i
        if a == "|" or (two == ["i", "am"] and loose):
            i += 1 + (a == "i")
            continue
        if a in ("teraz", "now") and not loose:
            ok, w.at, i = w.at is None and w.day is None and w.hour is None, now, i + 1
        elif two == ["po", "południu"]:
            ok, i = w.set_part("pm"), i + 2
        elif two == ["przed", "południem"]:
            ok, i = w.set_part("am"), i + 2
        elif t[i : i + 4] == ["the", "day", "after", "tomorrow"] or (
            t[i : i + 3] == ["day", "after", "tomorrow"]
        ):
            ok, i = w.set_day(today + timedelta(days=2)), i + 3 + (a == "the")
        elif a in _TODAY:
            ok, i = w.set_day(today + timedelta(days=_TODAY[a])), i + 1
        elif a == "tonight":
            ok, i = w.set_day(today) and w.set_part("evening"), i + 1
        elif a in ("południe", "noon"):
            ok, i = w.set_time(12, 0, exact=True), i + 1
        elif a in ("północ", "północy", "midnight"):
            ok, w.midnight, i = w.set_time(0, 0, exact=True), True, i + 1
        elif two == ["in", "the"] and t[i + 2 : i + 3] and t[i + 2] in _PARTS:
            ok, i = w.set_part(_PARTS[t[i + 2]]), i + 3
        elif a in _PARTS:
            ok, i = w.set_part(_PARTS[a]), i + 1
        elif a in _WEEKDAYS:
            ahead = (_WEEKDAYS[a] - today.weekday()) % 7 or 7
            ok, i = w.set_weekday(today + timedelta(days=ahead)), i + 1
        elif around := _around(t, i):
            ok, i = w.set_time(around[0], around[1]), around[2]
        elif a in ("za", "in") and (span := _take_span(t, i + 1, lang)):
            long, days, i = span
            more = _take_span(t, i + 1, lang) if t[i : i + 1] in (["i"], ["and"]) else None
            if more and not days and not more[1]:
                long, i = long + more[0], more[2]
            try:
                if days:
                    ok = w.set_day(today + long)
                else:
                    ok, w.at = w.day is None and w.hour is None and w.at is None, _later(now, long)
            except OverflowError:
                return None
        elif day := _take_date(t, i, now):
            ok, i = w.set_date(day[0]), day[1]
        elif m := re.fullmatch(r"(\d{1,2})[:.](\d{2})(?::\d{2})?", a):
            if "." in a and int(m[2]) <= 12:
                return None  # a day and a month, or a time?
            ok, i = w.set_time(int(m[1]), int(m[2]), exact=m[1][0] == "0"), i + 1
        elif i == w.hour_end and w.minute is None and (got := _minutes(t, i)):
            ok, w.minute, i = got[0] <= 59, got[0], got[1]
        elif hour := _take_hour(t, i):
            if loose and not _is_hour(t, i, hour[1]):
                return None
            ok, i = w.set_time(hour[0], None, exact=a[0] == "0"), hour[1]
            w.hour_end = i
        elif a in _SKIP or filler(a):
            i += 1
            continue
        elif (
            not loose
            or a in _BENDS
            or a in _WHEN_WORDS - {"may"}
            or _tens(t, i)
            or a[0].isdecimal()
            or a in _SCALES
            or (a in ("to", "do") and _take_hour(t, i + 1))
        ):
            return None
        else:
            i += 1
            continue
        if not ok:
            return None
        w.used.update(range(start, i))
    return w


def _minutes(t: list[str], i: int) -> tuple[int, int] | None:
    """The minutes after an hour. "Five six" is not 5:06, but "five oh six" is."""
    if t[i] in ("zero", "oh", "o") and i + 1 < len(t):
        got = _tens(t, i + 1) or take_int(t, i + 1)
        return got if got and 1 <= got[0] <= 9 else None
    got = _tens(t, i) or take_int(t, i)
    return got if got and (got[0] >= 10 or t[i][0] == "0") else None


def _clock(w: _When) -> tuple[time, time | None] | None:
    """The time of day; the second one is what it may mean as well."""
    assert w.hour is not None
    h, m = w.hour, w.minute or 0
    if w.exact:
        if w.part in ("pm", "evening") and h < 12:
            return None
        return time(h, m), None
    if w.part == "am":
        return time(h % 12, m), None
    if w.part == "pm":
        return time(h % 12 + 12, m), None
    if w.part == "evening":
        return (time(h + 12, m), None) if 4 <= h < 12 else None
    if w.part == "night":
        return (time(h if h < 6 else h + 12, m), None) if h < 12 else None
    late = 1 <= h <= 6
    other = (h % 12) if late or h == 12 else h + 12
    return time(h + 12 if late else h, m), time(other, m)


def parse_when(text: str, kind: str, now: datetime, lang: str) -> date | time | datetime | None:
    """A ``date``, ``time`` or ``datetime`` (naive, local) as ``kind`` says; ``None`` when the
    words are not understood, :class:`Incomplete` when a part is missing. A length of time
    ("in two hours") gives a ``datetime`` with its zone. "Midnight" alone and "today at
    midnight" are the next 00:00; with another day it is the 00:00 that day begins with."""
    if asks(text):
        return None
    t = tokens(text, lang, breaks=True)
    got = _readings(_read(t, now, lang), kind, now)
    if not got and kind == "date" and len(t) == 1 and t[0].isdecimal():
        return None  # the day of a month?
    if got is None:
        raise Incomplete
    return got[0] if got else None


def _readings(w: _When | None, kind: str, now: datetime) -> list[Any] | None:
    """What ``w`` may mean, the likelier one first; ``None`` when a part is missing."""
    if w is None or (w.day is None and w.at is None and w.hour is None):
        return []
    if w.at is not None:
        at = w.at.replace(second=0, microsecond=0)
        return [at.date() if kind == "date" else at.time() if kind == "time" else at]
    if kind == "date":
        # A number that is left over may be the day ("Friday 3").
        return None if w.day is None else [w.day] if w.hour is None else []
    if kind == "time" and w.dated:
        return []
    if w.hour is None:
        return None
    clock = _clock(w)
    if clock is None:
        return []
    clocks = [c for c in clock if c is not None]
    if kind == "time":
        return list(clocks)
    today = now.date()
    if w.midnight:
        day = today + timedelta(days=1) if w.day in (None, today) else w.day
        return [datetime.combine(day or today, clocks[0])]
    if w.day not in (None, today):
        return [datetime.combine(w.day or today, c) for c in clocks]
    ahead = [when for c in clocks if (when := datetime.combine(today, c)) > now]
    if w.day:
        return ahead or [datetime.combine(today, clocks[0])]
    # The same hour tomorrow, when it has passed today.
    return ahead + [
        datetime.combine(today + timedelta(days=1), c)
        for c in clocks
        if datetime.combine(today, c) <= now
    ]


def loose_when(t: list[str], kind: str, now: datetime, lang: str) -> tuple[list[Any], set[int]]:
    """The day and the hour in the tokens ``t``, among other words: what they may mean, and
    which tokens say it. Nothing when it is not certain, or when a part is missing."""
    w = _read(t, now, lang, loose=True)
    got = _readings(w, kind, now)
    return (got, w.used) if got and w is not None else ([], set())


_IS = {"en": frozenset(("is", "are")), "pl": frozenset(("to", "jest"))}


def split_numbers(
    t: list[str], names: dict[str, tuple[list[str], str]], lang: str, *, hours: bool
) -> tuple[dict[str, float], list[str]] | None:
    """Which number in ``t`` belongs to which field, and ``t`` without those numbers.
    ``hours``: there is a field for a day or an hour, which a number may be about.
    ``names``: the words of each number field's name, and its unit. A number stands beside
    the name or before the unit; one that is no hour and has neither goes to the one field
    that is left. No number goes to two fields. ``None``: a number is not certain."""
    found = find_numbers(t, lang)
    if found is None:
        return None
    got: dict[str, list[float]] = {}
    rest, free = list(t), []
    link = _IS.get(lang, frozenset())
    for n, a, b in found:
        c = a - (a > 0 and t[a - 1] in link)  # "people are five"
        near = [
            name
            for name, (label, unit) in names.items()
            if t[b : b + len(label)] == label
            or t[max(0, c - len(label)) : c] == label
            or (b < len(t) and t[b] in unit_words(unit))
        ]
        if len(near) == 1:
            got.setdefault(near[0], []).append(n)
        elif near or (hours and (t[b : b + 1] and t[b] in _SPANS or _is_hour(t, a, b))):
            continue
        else:
            free.append(n)
        rest[a:b] = ["|"] * (b - a)
    left = [name for name in names if name not in got]
    if len(free) == 1 and len(left) == 1:
        got[left[0]] = free
    elif free:
        return None  # nobody can tell what it is for
    if any(len(ns) > 1 for ns in got.values()):
        return None
    return {name: ns[0] for name, ns in got.items()}, rest


def supports_when(
    v: date | time | datetime, text: str, now: datetime, lang: str, kind: str
) -> bool:
    """Do the words of ``text`` say just ``v``? A model may tell which words matter, and
    whether an hour is one of the morning; it may not add or change any of it."""
    got, _used = loose_when(tokens(text, lang, breaks=True), kind, now, lang)

    def plain(x: Any) -> Any:
        return x.replace(tzinfo=None) if isinstance(x, datetime) and x.tzinfo else x

    return any(
        abs(plain(v) - plain(g)) <= timedelta(minutes=1) if isinstance(g, datetime) else v == g
        for g in got
    )


def is_when(text: str, kind: str, now: datetime, lang: str) -> bool:
    """Is ``text`` a day or an hour and nothing else, perhaps with a part missing?"""
    try:
        return parse_when(text, kind, now, lang) is not None
    except Incomplete:
        return True


def moved(old: date | time | datetime, text: str, now: datetime, lang: str) -> datetime | None:
    """Another hour on the day of ``old``, or another day at its hour, when ``text`` says just
    one of the two."""
    w = _read(tokens(text, lang, breaks=True), now, lang)
    if not isinstance(old, datetime) or w is None or w.at is not None or w.midnight:
        return None
    if w.day is not None and w.hour is None and not w.part:
        return datetime.combine(w.day, old.time())
    if w.day is None and w.hour is not None and (clock := _clock(w)):
        return datetime.combine(old.date(), clock[0])
    return None


def calendar(text: str) -> list[tuple[str, int]]:
    """The days of the week and the months in ``text``, in their order, in either language."""
    names = {w: ("day", n) for w, n in _WEEKDAYS.items()}
    names |= {w: ("month", n) for w, n in _MONTHS.items() if w != "may"}
    names |= {w: ("day", n) for w, n in _DAY_CASES.items()}
    return [names[w] for w in tokens(text) if w in names]


def is_when_word(word: str) -> bool:
    return word in _WHEN_WORDS


def mentions_when(text: str) -> bool:
    """Is there a word in ``text`` that a date or a time has?"""
    t = tokens(text)
    return any(
        w in _WHEN_WORDS or w[0].isdecimal() or (w in _SMALL and i and t[i - 1] in _AT)
        for i, w in enumerate(t)
    )


def mentions_number(text: str) -> bool:
    return any(w in NUMBER_WORDS or w[0].isdecimal() for w in tokens(text))


# -- said back ------------------------------------------------------------------------------


def say_number(n: float, lang: str) -> str:
    text = str(int(n)) if float(n).is_integer() else repr(n)
    return text.replace(".", ",") if lang == "pl" else text


def say_date(d: date, now: datetime, lang: str, *, plain: bool = False) -> str:
    """``plain``: with the date also when it is today or tomorrow."""
    ahead = (d - now.date()).days
    names = {"pl": ("dziś", "jutro", "pojutrze"), "en": ("today", "tomorrow")}
    near: tuple[str, ...] = () if plain else names[lang]
    if 0 <= ahead < len(near):
        return near[ahead]
    year = f" {d.year}" if d.year != now.year else ""
    if lang == "pl":
        return f"{d.day} {_PL_MONTHS[d.month - 1]}{year}"
    return f"{_EN_MONTHS[d.month - 1].capitalize()} {d.day}{year}"


def say_moment(v: datetime, now: datetime, lang: str) -> str:
    """A day and a time. Midnight belongs to two days in everyday speech, so it is said which."""
    if v.time() == time(0):
        start = {"pl": "północ na początku dnia", "en": "midnight at the start of the day"}
        return f"{say_date(v.date(), now, lang, plain=True)}, {start[lang]}"
    return f"{say_date(v.date(), now, lang)}, {say_time(v.time(), lang)}"


def say_time(t: time, lang: str) -> str:
    if lang == "pl":
        hour = f"dwudziesta {_HOUR_NAMES[t.hour - 20]}" if t.hour > 20 else _HOUR_NAMES[t.hour]
        if not t.minute:
            return hour if t.hour else "północ"
        return f"{hour} {'zero ' if t.minute < 10 else ''}{t.minute}"
    minutes = f":{t.minute:02d}" if t.minute else ""
    if t == time(0):
        return "midnight"
    return f"{t.hour % 12 or 12}{minutes} {'AM' if t.hour < 12 else 'PM'}"

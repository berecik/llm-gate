# SPDX-License-Identifier: AGPL-3.0-or-later
"""The form of an answer: what the door accepts, and what is understood without a model,
typed or spoken, in Polish and English."""

from __future__ import annotations

import time
from collections.abc import Iterator
from datetime import date, datetime, timedelta
from typing import Any

import pytest

from llm_gate.owner import forms
from llm_gate.owner import spokenwords as w

NOW = datetime(2026, 12, 23, 14, 0)  # a Wednesday


@pytest.fixture(autouse=True)
def zone(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("TZ", "Europe/Warsaw")
    time.tzset()
    yield
    monkeypatch.undo()
    time.tzset()


def form(**kw: Any) -> dict[str, Any]:
    return forms.parse_form(kw, max_options=4, clean=str.strip)


# -- the form --------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("bad", "word"),
    [
        ([], "object"),
        ({}, "form.type"),
        ({"type": "poem"}, "form.type"),
        ({"type": ["text"]}, "form.type"),
        ({"type": "yes_no", "options": ["a", "b"]}, "no key 'options'"),
        ({"type": "choice"}, "2 to 4"),
        ({"type": "choice", "options": ["a"]}, "2 to 4"),
        ({"type": "choice", "options": list("abcde")}, "2 to 4"),
        ({"type": "choice", "options": ["a", 1]}, "non-empty string"),
        ({"type": "choice", "options": ["a", "A"]}, "differ"),
        ({"type": "choice", "options": ["a", "b" * 61]}, "longer than 60"),
        ({"type": "number", "min": "1"}, "form.min"),
        ({"type": "number", "min": True}, "form.min"),
        ({"type": "number", "max": float("nan")}, "form.max"),
        ({"type": "number", "min": 5, "max": 1}, "above"),
        ({"type": "number", "integer": "yes"}, "form.integer"),
        ({"type": "number", "unit": "u" * 21}, "longer than 20"),
        ({"type": "datetime", "kind": "year"}, "form.kind"),
        ({"type": "datetime", "not_before": "soon"}, "ISO 8601"),
        ({"type": "datetime", "not_before": "2026-12-24"}, "ISO 8601 datetime"),
        ({"type": "datetime", "kind": "time", "not_before": "9", "not_after": "8"}, "ISO 8601"),
        (
            {
                "type": "datetime",
                "kind": "date",
                "not_before": "2026-02-02",
                "not_after": "2026-01-01",
            },
            "after",
        ),
        ({"type": "text", "max_chars": 0}, "max_chars"),
        ({"type": "text", "max_chars": 5000}, "max_chars"),
        ({"type": "fields"}, "1 to 8"),
        ({"type": "fields", "fields": {}}, "1 to 8"),
        ({"type": "fields", "fields": {f"f{i}": {"type": "text"} for i in range(9)}}, "1 to 8"),
        ({"type": "fields", "fields": {"Bad Name": {"type": "text"}}}, "a field's name"),
        ({"type": "fields", "fields": {"a" * 33: {"type": "text"}}}, "a field's name"),
        (
            {"type": "fields", "fields": {"a": {"type": "fields", "fields": {}}}},
            "field a: form.type",
        ),
        ({"type": "fields", "fields": {"a": {"type": "text"}}, "required": ["b"]}, "required"),
    ],
)
def test_a_wrong_form_is_refused_with_a_reason(bad: Any, word: str) -> None:
    with pytest.raises(forms.FormError, match=word):
        forms.parse_form(bad, max_options=4, clean=str.strip)


def test_a_form_gets_its_defaults() -> None:
    assert form(type="yes_no") == {"type": "yes_no"}
    assert form(type="datetime")["kind"] == "datetime"
    assert form(type="fields", fields={"a": {"type": "text"}, "b": {"type": "number"}})[
        "required"
    ] == ["a", "b"]
    # An option of which nothing can be said aloud.
    with pytest.raises(forms.FormError, match="nothing that can be said"):
        forms.parse_form(
            {"type": "choice", "options": ["a", "b"]}, max_options=4, clean=lambda _t: ""
        )


# -- numbers ---------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("said", "lang", "n"),
    [
        ("7", "pl", 7),
        ("siedem", "pl", 7),
        ("Siedem.", "pl", 7),
        ("no, siedem proszę", "pl", 7),
        ("dwadzieścia pięć", "pl", 25),
        ("sto pięć", "pl", 105),
        ("dwa tysiące trzysta", "pl", 2300),
        ("tysiąc", "pl", 1000),
        ("dwa i pół", "pl", 2.5),
        ("półtora", "pl", 1.5),
        ("trzy przecinek pięć", "pl", 3.5),
        ("3,5", "pl", 3.5),
        ("minus pięć", "pl", -5),
        ("-5", "en", -5),
        ("12 000", "pl", 12000),
        ("twenty-five", "en", 25),
        ("a hundred and five", "en", 105),
        ("two thousand", "en", 2000),
        ("two and a half", "en", 2.5),
        ("three point one four", "en", 3.14),
        ("10,000", "en", 10000),
        ("10,000", "pl", None),  # ten, or ten thousand
        ("dwa trzy", "pl", None),
        ("about five", "en", None),
        ("the user said five", "en", None),
        ("włącz radio", "pl", None),
        ("", "pl", None),
    ],
)
def test_numbers(said: str, lang: str, n: float | None) -> None:
    assert w.parse_number(said, lang) == n


def test_a_number_with_its_unit_and_its_bounds() -> None:
    f = form(type="number", min=1, max=60, integer=True, unit="minuty")
    assert forms.heard(f, "piętnaście minut", NOW, "pl") == 15
    assert forms.heard(f, "piętnaście bananów", NOW, "pl") is None
    for said, key in (("sto", "between"), ("dwa i pół", "whole")):
        with pytest.raises(forms.Invalid) as e:
            forms.heard(f, said, NOW, "pl")
        assert key in e.value.key
    with pytest.raises(forms.Invalid) as e:
        forms.check(form(type="number", min=0.5), 0, NOW, "pl")
    assert e.value.say("pl") == "To za mało. Najmniej: 0,5."
    for wrong in (True, None, [], float("nan"), float("inf"), 10**400, "many"):
        with pytest.raises(forms.Invalid):
            forms.check(form(type="number"), wrong, NOW, "en")


# -- dates and times -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("said", "lang", "iso"),
    [
        ("jutro o piątej", "pl", "2026-12-24T17:00"),
        ("Jutro o siedemnastej trzydzieści.", "pl", "2026-12-24T17:30"),
        ("jutro o piątej rano", "pl", "2026-12-24T05:00"),
        ("pojutrze o ósmej", "pl", "2026-12-25T08:00"),
        ("w piątek o dwudziestej pierwszej", "pl", "2026-12-25T21:00"),
        ("w środę o dziesiątej", "pl", "2026-12-30T10:00"),
        ("za dwie godziny", "pl", "2026-12-23T16:00"),
        ("za godzinę i piętnaście minut", "pl", "2026-12-23T15:15"),
        ("za pół godziny", "pl", "2026-12-23T14:30"),
        ("za półtorej godziny", "pl", "2026-12-23T15:30"),
        ("za kwadrans", "pl", "2026-12-23T14:15"),
        ("za trzy dni o dziewiątej", "pl", "2026-12-26T09:00"),
        ("za tydzień w południe", "pl", "2026-12-30T12:00"),
        ("dziś wieczorem o ósmej", "pl", "2026-12-23T20:00"),
        ("o ósmej", "pl", "2026-12-23T20:00"),  # 8:00 has passed
        ("o pierwszej", "pl", "2026-12-24T13:00"),  # both have
        ("jutro wpół do szóstej", "pl", "2026-12-24T17:30"),
        ("jutro za pięć szósta", "pl", "2026-12-24T17:55"),
        ("jutro kwadrans po siódmej", "pl", "2026-12-24T07:15"),
        ("o północy", "pl", "2026-12-24T00:00"),
        ("dwudziestego piątego grudnia o 12:30", "pl", "2026-12-25T12:30"),
        ("5 stycznia o 9", "pl", "2027-01-05T09:00"),
        ("25.12 o 17.30", "pl", "2026-12-25T17:30"),
        ("tomorrow at five", "en", "2026-12-24T17:00"),
        ("tomorrow at 5 a.m.", "en", "2026-12-24T05:00"),
        ("tomorrow at five thirty pm", "en", "2026-12-24T17:30"),
        ("the day after tomorrow at noon", "en", "2026-12-25T12:00"),
        ("on Friday at nine in the evening", "en", "2026-12-25T21:00"),
        ("in two hours", "en", "2026-12-23T16:00"),
        ("in half an hour", "en", "2026-12-23T14:30"),
        ("in an hour and ten minutes", "en", "2026-12-23T15:10"),
        ("tonight at eight", "en", "2026-12-23T20:00"),
        ("tomorrow at half past five", "en", "2026-12-24T17:30"),
        ("tomorrow at a quarter to six", "en", "2026-12-24T17:45"),
        ("December 25th at 10:15", "en", "2026-12-25T10:15"),
        ("the 25th of December at ten", "en", "2026-12-25T10:00"),
        ("2026-12-24 05:30", "en", "2026-12-24T05:30"),
    ],
)
def test_a_day_and_a_time(said: str, lang: str, iso: str) -> None:
    got = w.parse_when(said, "datetime", NOW, lang)
    assert isinstance(got, datetime)
    assert got.replace(tzinfo=None).isoformat(timespec="minutes") == iso
    # As it is stored: with the zone of the machine.
    assert forms.heard(form(type="datetime"), said, NOW, lang) == f"{iso}:00+01:00"


@pytest.mark.parametrize(
    ("said", "lang"),
    [
        ("włącz radio", "pl"),
        ("do piątej", "pl"),
        ("przed piątą", "pl"),
        ("jutro pojutrze o piątej", "pl"),
        ("next friday at five", "en"),
        ("5.10", "pl"),  # a day, or a time
        ("tomorrow at five and play music", "en"),
        ("the user said tomorrow at five", "en"),
        ("jutro o 25", "pl"),
        ("30 lutego o piątej", "pl"),
        ("in 99999999999 weeks", "en"),
        ("", "en"),
    ],
)
def test_what_is_not_known_as_a_whole_is_not_guessed(said: str, lang: str) -> None:
    assert w.parse_when(said, "datetime", NOW, lang) is None


def test_a_date_or_a_time_alone() -> None:
    day, hour = form(type="datetime", kind="date"), form(type="datetime", kind="time")
    assert forms.heard(day, "pojutrze", NOW, "pl") == "2026-12-25"
    assert forms.heard(day, "in three weeks", NOW, "en") == "2027-01-13"
    assert forms.heard(day, "1 marca 2028", NOW, "pl") == "2028-03-01"
    assert forms.heard(hour, "piąta trzydzieści", NOW, "pl") == "17:30"
    assert forms.heard(hour, "7 am", NOW, "en") == "07:00"
    assert forms.heard(hour, "za dwie godziny", NOW, "pl") == "16:00"
    for f, said in ((form(type="datetime"), "jutro"), (hour, "jutro"), (day, "o piątej")):
        with pytest.raises(forms.Invalid):  # a part is missing: asked again, no model
            forms.heard(f, said, NOW, "pl")


def test_a_date_has_to_be_within_its_bounds() -> None:
    f = form(type="datetime", not_before="2026-12-24T08:00", not_after="2026-12-24T20:00")
    assert forms.heard(f, "jutro o piątej", NOW, "pl") == "2026-12-24T17:00:00+01:00"
    with pytest.raises(forms.Invalid) as e:
        forms.heard(f, "za dwie godziny", NOW, "pl")
    assert e.value.say("pl") == "To za wcześnie. Najwcześniej: jutro, ósma."
    with pytest.raises(forms.Invalid) as e:
        forms.heard(f, "in three days at five", NOW, "en")
    assert e.value.say("en") == "That is too late. The latest is: tomorrow, 8 PM."


def test_summer_and_winter_time() -> None:
    assert forms.check(form(type="datetime"), "2027-07-01T10:00", NOW, "pl").endswith("+02:00")
    # Another zone is turned into the machine's.
    got = forms.check(form(type="datetime"), "2026-12-24T10:00:00Z", NOW, "pl")
    assert got == "2026-12-24T11:00:00+01:00"


# -- typed, and said back --------------------------------------------------------------------


def test_typed_answers() -> None:
    f = form(
        type="fields",
        fields={
            "when": {"type": "datetime"},
            "count": {"type": "number", "integer": True},
            "notify": {"type": "yes_no"},
            "note": {"type": "text", "max_chars": 10},
        },
        required=["when", "count"],
    )
    got = forms.typed(f, "count=3 when=tomorrow at five notify=no", NOW, "en")
    assert got == {"when": "2026-12-24T17:00:00+01:00", "count": 3, "notify": False}
    assert list(got) == ["when", "count", "notify"]
    assert forms.typed(f, '{"when": "2026-12-24T17:00", "count": 3}', NOW, "en")["count"] == 3
    for wrong, word in (
        ("count=3", "Say: when."),
        ("count=x when=2026-12-24T17:00", "count: Give a whole number."),
        ("when=2026-12-24T17:00 count=1 note=much too long", "note: "),
        ("other=1", "Say: "),
        ("count=1 count=2", "Say: "),
        ("three", "Say: "),
        ("{", "Say: "),
        ('{"evil": 1}', "Say: "),
    ):
        with pytest.raises(forms.Invalid) as e:
            forms.typed(f, wrong, NOW, "en")
        assert word in e.value.say("en")
    assert forms.typed(form(type="choice", options=["a", "b"]), "2", NOW, "en") == "b"
    assert forms.typed(form(type="yes_no"), "tak", NOW, "pl") is True
    assert forms.typed(form(type="text"), " two\n words ", NOW, "en") == "two words"


def test_values_are_said_back_in_words() -> None:
    f = form(type="datetime")
    v = "2026-12-24T17:00:00+01:00"
    assert forms.say_value(f, v, NOW, "pl") == "jutro, siedemnasta"
    assert forms.say_value(f, v, NOW, "en") == "tomorrow, 5 PM"
    assert forms.say_value(f, "2027-03-05T21:05:00+01:00", NOW, "pl") == (
        "5 marca 2027, dwudziesta pierwsza zero 5"
    )
    assert forms.say_value(form(type="number", unit="minuty"), 2.5, NOW, "pl") == "2,5 minuty"
    both = form(type="fields", fields={"start_day": {"type": "datetime", "kind": "date"}})
    assert forms.say_value(both, {"start_day": "2026-12-23"}, NOW, "en") == "start day: today"


def test_hints_for_the_command_line() -> None:
    assert forms.hint(form(type="number", min=0, max=0)) == "number, from 0, to 0"
    f = form(type="fields", fields={"a": {"type": "text"}, "b": {"type": "yes_no"}}, required=["a"])
    most = f["fields"]["a"]["max_chars"]
    assert 200 < most < forms.SAY_CHARS  # with the words around it, it can be said back
    assert forms.hint(f) == f"a=<text, at most {most} characters> [b=<yes | no>]"


# -- after the review ------------------------------------------------------------------------


def test_a_unit_is_said_as_a_whole() -> None:
    for unit, said, n in (
        ("minutes", "five minutes", 5),
        ("min", "five minutes", 5),
        ("m", "five million", None),
        ("m", "five minutes", None),
        ("min", "five minus", None),
        ("boxes", "five boxes", 5),
        ("boxes", "five boxers", None),
    ):
        assert w.parse_number(said, "en", unit) == n, said


def test_a_time_that_has_passed_is_refused() -> None:
    f = form(type="datetime")
    for said in ("today at 13:00", "2024-01-01 at 10:00", "2024-01-01T10:00"):
        with pytest.raises(forms.Invalid) as e:
            forms.check(f, said, NOW, "en")
        assert e.value.key == "proxy.need_future"
    with pytest.raises(forms.Invalid):
        forms.check(form(type="datetime", kind="date"), "2026-12-22", NOW, "en")
    past = form(type="datetime", not_before="2020-01-01T00:00")
    assert forms.check(past, "2024-01-01T10:00", NOW, "en").startswith("2024-01-01T10:00")


@pytest.mark.parametrize(
    ("said", "lang", "day"),
    [
        ("midnight", "en", "2026-12-24"),
        ("today at midnight", "en", "2026-12-24"),
        ("tomorrow at midnight", "en", "2026-12-24"),
        ("jutro o północy", "pl", "2026-12-24"),
        ("w piątek o północy", "pl", "2026-12-25"),
    ],
)
def test_midnight_is_said_with_its_date(said: str, lang: str, day: str) -> None:
    f = form(type="datetime")
    got = forms.heard(f, said, NOW, lang)
    assert got == f"{day}T00:00:00+01:00"
    back = forms.say_value(f, got, NOW, lang)
    number = str(int(day[-2:]))
    assert number in back and ("start of the day" in back or "na początku dnia" in back)


def test_the_nights_when_the_clocks_change() -> None:
    f, spring = form(type="datetime"), datetime(2027, 3, 28, 1, 30)
    with pytest.raises(forms.Invalid) as e:
        forms.check(f, "2027-03-28T02:30", spring, "en")
    assert e.value.key == "proxy.need_real_time"
    assert forms.check(f, "in two hours", spring, "en") == "2027-03-28T04:30:00+02:00"
    autumn = datetime(2027, 10, 31, 1, 30)
    assert forms.check(f, "in two hours", autumn, "en") == "2027-10-31T02:30:00+01:00"


# -- what a model may read out of a sentence ---------------------------------------------------


@pytest.mark.parametrize(
    ("lang", "said", "right", "wrong"),
    [
        ("en", "seventeen thirty tomorrow I guess", ["24T17:30"], ["24T17:00", "24T05:30"]),
        ("en", "half past five tomorrow I guess", ["24T17:30", "24T05:30"], ["24T17:00"]),
        ("en", "quarter to six tomorrow I guess", ["24T17:45"], ["24T18:15", "24T18:00"]),
        ("en", "quarter past six tomorrow I guess", ["24T18:15"], ["24T17:45", "24T18:00"]),
        ("en", "the call, tomorrow at five thirty", ["24T17:30"], ["24T17:00"]),
        ("pl", "chyba wpół do szóstej jutro", ["24T17:30", "24T05:30"], ["24T18:30", "24T18:00"]),
        ("pl", "chyba kwadrans po piątej jutro", ["24T17:15"], ["24T17:00", "24T16:45"]),
        ("pl", "chyba za kwadrans szósta jutro", ["24T17:45"], ["24T18:15", "24T18:00"]),
        ("en", "tomorrow at five, thirty people come", [], ["24T17:30", "24T17:00"]),
        ("en", "I have two meetings tomorrow", [], ["24T14:00", "24T02:00"]),
        ("en", "one second, at five", [], ["24T17:00"]),
        ("en", "five people tomorrow", [], ["24T17:00"]),
        ("en", "tomorrow I guess, at five, six", [], ["24T17:00", "24T18:00"]),
        ("en", "not tomorrow at five I think", [], ["24T17:00"]),
        ("en", "tomorrow, not at five, at six", [], ["24T17:00", "24T18:00"]),
        ("en", "tomorrow or friday at five", [], ["24T17:00", "25T17:00"]),
        ("en", "sometime after five tomorrow", [], ["24T17:00", "24T18:00"]),
        ("en", "next friday at five I guess", [], ["25T17:00"]),
        ("en", "last friday at five I guess", [], ["25T17:00"]),
        ("en", "between five and six tomorrow", [], ["24T17:00", "24T18:00"]),
        ("pl", "nie jutro o piątej", [], ["24T17:00"]),
        ("pl", "jutro albo w piątek o piątej", [], ["24T17:00", "25T17:00"]),
        ("pl", "jutro przed piątą", [], ["24T17:00"]),
        ("en", "if it rains, tomorrow at five", [], ["24T17:00"]),
    ],
)
def test_a_day_and_an_hour_are_just_what_was_said(
    lang: str, said: str, right: list[str], wrong: list[str]
) -> None:
    it = form(type="datetime")
    for short in right + wrong:
        value = forms.check(it, f"2026-12-{short}", NOW, lang)
        assert forms.supported(it, value, said, NOW, lang) is (short in right), (said, short)


def test_the_words_bind_the_day_and_the_hour() -> None:
    it = form(type="datetime")
    said = "may 5th at 10 I guess"
    for value, ok in (
        ("2027-05-05T10:00", True),
        ("2027-05-05T22:00", True),
        ("2027-05-10T10:00", False),
        ("2027-05-10T05:00", False),
        ("2028-05-05T10:00", False),
    ):
        got = forms.check(it, value, NOW, "en")
        assert forms.supported(it, got, said, NOW, "en") is ok, value


@pytest.mark.parametrize("text", ["tomorrow at five, six", "tomorrow at 5 6", "not at five"])
def test_two_hours_or_a_not_are_no_time(text: str) -> None:
    assert w.parse_when(text, "datetime", NOW, "en") is None


def test_a_word_for_a_number_may_be_an_hour() -> None:
    assert w.mentions_when("at five") and w.mentions_when("around seven")
    assert not w.mentions_when("five people")


def test_numbers_are_compared_by_their_value() -> None:
    assert w.amounts("three of 10, 1.50", "en") == w.amounts("3 of ten, 1.5", "en")
    assert w.amounts("dwadzieścia pięć i 1,5", "pl") == w.amounts("25 and 1.5", "en")
    assert w.amounts("150", "en") != w.amounts("1.50", "en")
    assert w.amounts("5k", "en") != w.amounts("5", "en")


# -- after the third review --------------------------------------------------------------------


@pytest.mark.parametrize(
    ("lang", "said", "unit", "n"),
    [
        ("en", "twenty, five", "", None),
        ("en", "twenty. Five.", "", None),
        ("en", "twenty five", "", 25),
        ("en", "5, 100", "", None),
        ("en", "5. 100", "", None),
        ("en", "one thousand, two", "", None),
        ("en", "\u22125", "", -5),
        ("en", "\u20135", "", -5),
        ("en", "- 5", "", None),
        ("en", "5%", "", None),
        ("en", "5%", "percent", 5),
        ("en", "5%", "%", 5),
        ("en", "$5", "", None),
        ("en", "$5", "dollars", 5),
        ("en", "€5", "dollars", None),
        ("en", "<5", "", None),
        ("en", ">5", "", None),
        ("en", "~5", "", None),
        ("en", "5°", "", None),
        ("en", "5 dollars", "", None),
        ("en", "is it five", "", None),
        ("en", "five", "", 5),
        ("en", "five, please", "", 5),
        ("pl", "czy to pięć", "", None),
        ("pl", "dwadzieścia. Pięć.", "", None),
        ("pl", "sto, dwadzieścia", "", None),
        ("pl", "5 zł", "", None),
        ("pl", "dwadzieścia pięć", "", 25),
    ],
)
def test_a_number_has_no_pause_and_no_strange_sign(
    lang: str, said: str, unit: str, n: float | None
) -> None:
    assert w.parse_number(said, lang, unit) == n


@pytest.mark.parametrize(
    ("lang", "kind", "said", "value"),
    [
        ("en", "date", "Friday the 3rd", None),  # the 3rd is a Sunday
        ("en", "date", "Friday the 25th of December", "2026-12-25"),
        ("en", "date", "Saturday the 25th of December", None),
        ("en", "date", "Friday 3", None),
        ("en", "datetime", "Friday the 3rd", None),
        ("en", "datetime", "Friday 3rd", None),
        ("en", "datetime", "Friday the 3rd at six", None),
        ("en", "datetime", "Friday at three", "2026-12-25T15:00:00+01:00"),
        ("en", "time", "the 5th", None),
        ("en", "time", "5th", None),
        ("en", "time", "January 3rd", None),
        ("pl", "date", "piątek trzeciego", None),
        ("pl", "datetime", "piątek trzeciego", None),
        ("pl", "datetime", "piątek 3-go", None),
        ("pl", "time", "trzeciego", None),
        ("pl", "date", "3 stycznia", "2027-01-03"),
        ("en", "datetime", "tomorrow at five to six", None),
        ("en", "datetime", "tomorrow from five to six", None),
        ("en", "datetime", "tomorrow at five minutes to six", "2026-12-24T17:55:00+01:00"),
        ("en", "datetime", "tomorrow at a quarter to six", "2026-12-24T17:45:00+01:00"),
        ("en", "time", "nine to five", None),
        ("en", "time", "10 to 6", None),
        ("en", "time", "ten minutes to six", "17:50"),
        ("en", "datetime", "five past six tomorrow", "2026-12-24T18:05:00+01:00"),
        ("pl", "datetime", "jutro za pięć szósta", "2026-12-24T17:55:00+01:00"),
        ("en", "datetime", "is it tomorrow at five", None),
    ],
)
def test_a_day_of_the_month_is_no_hour_and_a_range_is_no_time(
    lang: str, kind: str, said: str, value: str | None
) -> None:
    f = form(type="datetime", kind=kind)
    try:
        got = forms.heard(f, said, NOW, lang)
    except forms.Invalid:
        got = None
    assert got == value


def test_the_longest_things_that_are_said_fit_into_their_room() -> None:
    days = [date(2028, 1, 1) + timedelta(days=d) for d in range(366)]
    f = form(type="datetime")
    said = [
        forms.say_value(f, datetime(d.year, d.month, d.day, h, m).astimezone().isoformat(), NOW, la)
        for d in days
        for h, m in ((0, 0), (12, 0), (22, 59), (23, 58))
        for la in ("pl", "en")
    ]
    assert max(map(len, said)) <= forms._WHEN_SAID
    n = form(type="number")
    for value in (-999999999999.12345, -1 / 3, -123456789012.345):
        assert len(forms.say_value(n, value, NOW, "pl")) <= forms._NUMBER_SAID

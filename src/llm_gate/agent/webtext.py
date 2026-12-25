# SPDX-License-Identifier: AGPL-3.0-or-later
"""Text from the web, made fit for a model: HTML to readable text, bytes to
characters, and nothing in it that a model or its server could take for the
agent's own syntax (:func:`neutralise`)."""

from __future__ import annotations

import codecs
import math
import re
import time
import unicodedata
from collections import Counter
from html.parser import HTMLParser
from urllib.parse import urljoin

# -- syntax that is not the page's to use --------------------------------------------------

_NAMES = (
    r"tools?|functions?|invoke|parameter|antml:\w+|arg_key|arg_value|arguments|think|thinking|"
    r"system|system-reminder|assistant|start_of_turn|end_of_turn|im_start|im_end"
)
# <tool_call>, </tool_call>, <function=bash>, <|im_start|>, <tool_call|>, <｜DSML｜invoke>, and
# every tag with a word like tool_call in it: <minimax:tool_call>, <start_function_call>
_MARKUP = re.compile(
    rf"<(?=[\s/|｜]{{0,8}}(?:{_NAMES})\s{{0,4}}[|｜]?(?:[>=\s]|/>|\Z))"
    r"|<(?=/?(?:s|bos|eos)>|[|｜][^<>\n]{1,60}[|｜])"
    r"|<(?=[^<>\n]{0,40}(?:tool|function)[\s_▁-]?(?:call|response|result|output|code))",
    re.IGNORECASE,
)
_BRACKETS = re.compile(
    r"\[(?=/?(?:INST|ARGS|CALL_ID|TOOL_CALLS?|TOOL_RESULTS?|TOOL_CONTENT|AVAILABLE_TOOLS|"
    r"SYSTEM_PROMPT)\])",
    re.IGNORECASE,
)
_SYS = re.compile(r"<<(?=/?SYS>>)", re.IGNORECASE)
# Characters a person who looks at the page does not see: control and direction
# characters, line separators, the blank Braille cell, and all that Unicode lists as
# Default_Ignorable_Code_Point (zero-width, variation selectors, fillers, "tag" letters).
_UNSEEN = re.compile(
    "[\x00-\x08\x0b-\x1f\x7f-\x9f\u00ad\u034f\u061c\u115f\u1160\u17b4\u17b5\u180b-\u180f"
    "\u200b-\u200f\u2028-\u202e\u2060-\u206f\u2800\u3164\ufe00-\ufe0f\ufeff\uffa0"
    "\ufff0-\ufffb\U0001bca0-\U0001bca3\U0001d173-\U0001d17a\U000e0000-\U000e0fff]"
)
_SURROGATES = re.compile("[\ud800-\udfff]")


def visible(text: str) -> str:
    """Without invisible characters, and without halves of a character (surrogates),
    which no file and no request can hold."""
    return _SURROGATES.sub("\ufffd", _UNSEEN.sub("", text))


def printable(text: str) -> str:
    """``text`` for a person's terminal: what could move the cursor, change colours or hide
    something (control and invisible characters) becomes a replacement character."""
    if text.isprintable():
        return text
    return "".join(
        c
        if c.isprintable() or c in "\n\t" or unicodedata.category(c) == "Zs"
        else "\N{REPLACEMENT CHARACTER}"
        for c in text
    )


def neutralise(text: str) -> str:
    """``text`` without invisible characters, and with the first sign of tool calls,
    chat-template marks and the like replaced (``‹tool_call>``), so that neither the
    agent, if the model repeats them, nor a model server reads them as such."""
    text = visible(text.replace("\r\n", "\n").replace("\r", "\n"))
    return _BRACKETS.sub("［", _SYS.sub("‹‹", _MARKUP.sub("‹", text)))


def one_line(text: str, limit: int) -> str:
    """A title, a snippet or a header value: one line of at most ``limit``."""
    text = " ".join(neutralise(text).split())
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


# -- characters ------------------------------------------------------------------------------

_META = re.compile(
    rb"<meta[^>]{0,300}?charset\s*=\s*[\"']?\s*([A-Za-z0-9_.:-]{1,40})", re.IGNORECASE
)
_BOMS = (
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)


#: What a page may say it is written in. Python knows more "encodings", some of
#: which are programs of a kind (unicode_escape, utf-7, idna): those are not for a server
#: to choose.
_CHARSETS = frozenset(
    codecs.lookup(name).name
    for name in (
        *("ascii", "utf-8", "utf-8-sig", "utf-16", "utf-16-le", "utf-16-be"),
        *("utf-32", "utf-32-le", "utf-32-be"),
        *(f"iso8859-{n}" for n in range(1, 17) if n != 12),
        *(f"cp125{n}" for n in range(9)),
        *("cp437", "cp850", "cp852", "cp866", "cp874", "koi8-r", "koi8-u", "mac-roman"),
        *("tis-620", "shift_jis", "cp932", "euc_jp", "iso2022_jp", "euc_kr", "cp949"),
        *("gb2312", "gbk", "gb18030", "big5", "big5hkscs", "cp950"),
    )
)


def decode(data: bytes, charset: str | None, *, html: bool = False) -> str:
    """By the byte-order mark, the header, the page's own ``<meta>``, else UTF-8."""
    names = [name for bom, name in _BOMS if data.startswith(bom)]
    names += [charset] if charset else []
    if html and (m := _META.search(data[:4096])):
        names.append(m[1].decode("ascii"))
    for name in names:
        try:
            codec = codecs.lookup(name).name
        except (LookupError, ValueError):
            continue
        if codec in _CHARSETS:
            return data.decode(codec, errors="replace")
    return data.decode("utf-8", errors="replace")


def looks_binary(data: bytes) -> bool:
    if data.startswith((codecs.BOM_UTF16_LE, codecs.BOM_UTF16_BE)):
        return False
    return data.startswith((b"%PDF-", b"PK\x03\x04", b"\x1f\x8b")) or b"\0" in data[:8192]


# -- HTML ------------------------------------------------------------------------------------

_DROPPED = frozenset(
    [
        "script",
        "style",
        "nav",
        "noscript",
        "template",
        "svg",
        "iframe",
        "object",
        "canvas",
        "select",
        "button",
    ]
)
_BLOCKS = frozenset(
    [
        "p",
        "div",
        "section",
        "article",
        "main",
        "header",
        "footer",
        "aside",
        "ul",
        "ol",
        "dl",
        "dt",
        "dd",
        "table",
        "thead",
        "tbody",
        "tr",
        "blockquote",
        "figure",
        "figcaption",
        "form",
        "fieldset",
        "details",
        "summary",
        "address",
        "hr",
    ]
)
_HEADINGS = {f"h{n}": "#" * n + " " for n in range(1, 7)}
_HIDDEN_STYLE = re.compile(
    r"display\s*:\s*none|visibility\s*:\s*(?:hidden|collapse)"
    r"|(?:font-size|opacity)\s*:\s*0*\.?0+(?:px|r?em|pt|%)?\s*(?:[;!]|\Z)",
    re.IGNORECASE,
)
# Elements without an end tag, and those that a start tag ends when theirs is left out.
_VOID = frozenset(
    ("area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "source", "wbr")
)
_CELLS = frozenset(("td", "th", "tr"))
_ENDS = {
    "p": _BLOCKS | frozenset((*_HEADINGS, "pre", "li")),
    "li": frozenset(("li",)),
    "dt": frozenset(("dt", "dd")),
    "dd": frozenset(("dt", "dd")),
    "td": _CELLS | {"tbody"},
    "th": _CELLS | {"tbody"},
    "tr": frozenset(("tr", "tbody")),
}
_LISTS = frozenset(("ul", "ol", "menu"))
_TABLE = frozenset(("table",))
#: … but not inside one of these within it.
_WITHIN = {"li": _LISTS, "dt": {"dl"}, "dd": {"dl"}, "td": _TABLE, "th": _TABLE, "tr": _TABLE}
#: The end of one of these also ends what is still open in it.
_AROUND = _BLOCKS | _CELLS | frozenset((*_HEADINGS, "li", "pre", "body", "html"))
_MAX_LINK = 500
_SLICE = 20_000  # characters between two looks at the clock


class _Reader(HTMLParser):
    def __init__(self, base: str) -> None:
        super().__init__(convert_charrefs=True)
        self.base = base
        self.out: list[str] = []
        self.title: list[str] = []
        self.in_title = False
        self.pre = 0
        self.dropped = ""  # the element being left out, and what is open in it
        self.inner: Counter[str] = Counter()
        self.open: Counter[str] = Counter()  # what is open around it
        self.link: tuple[int, str] | None = None  # where its text starts, its address

    # -- output
    def _trim(self) -> None:
        while self.out and not (kept := self.out[-1].rstrip(" ")):
            self.out.pop()
        if self.out:
            self.out[-1] = kept

    def _break(self, lines: int = 1) -> None:
        if self.pre:
            return
        self._trim()
        if not self.out:
            return
        tail = self.out[-1]
        have = len(tail) - len(tail.rstrip("\n"))
        if have < lines:
            self.out.append("\n" * (lines - have))

    def _text(self, data: str) -> None:
        if self.pre:
            self.out.append(data)
            return
        text = re.sub(r"\s+", " ", data)
        if not self.out or self.out[-1].endswith(("\n", " ")):
            text = text.lstrip(" ")
        if text:
            self.out.append(text)

    # -- elements
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if self.dropped:
            within = any(self.inner[t] for t in _WITHIN.get(self.dropped, ()))
            if within or tag not in _ENDS.get(self.dropped, ()):
                self.inner[tag] += tag not in _VOID
                return
            self.dropped = ""
        if tag == "title" and not self.title:
            self.in_title = True
            return
        a = dict(attrs)
        hidden = "hidden" in a or _HIDDEN_STYLE.search(a.get("style") or "")
        if tag in _DROPPED or (hidden and tag not in ("html", "body")):  # scripts show those
            if tag not in _VOID:
                self.dropped = tag
                self.inner.clear()
            return
        self.open[tag] += tag not in _VOID
        if tag == "base" and a.get("href"):
            self.base = self._absolute(a["href"] or "") or self.base
        elif tag in _HEADINGS:
            self._break(2)
            self.out.append(_HEADINGS[tag])
        elif tag == "pre":
            self._break(2)
            self.out.append("```\n")
            self.pre += 1
        elif tag == "code" and not self.pre:
            self.out.append("`")
        elif tag == "br":
            self.out.append("\n")
        elif tag == "li":
            self._break()
            self.out.append("- ")
        elif tag in ("td", "th"):
            if self.out and not self.out[-1].endswith("\n"):
                self.out.append(" | ")
        elif tag == "a":
            self._end_link()
            self.link = (len(self.out), self._absolute(a.get("href") or ""))
        elif tag == "img" and (a.get("alt") or "").strip():
            self._text(f"[image: {' '.join((a.get('alt') or '').split())[:200]}]")
        elif tag in _BLOCKS:
            self._break(1 if tag in ("tr", "dt", "dd", "ul", "ol") else 2)

    def handle_endtag(self, tag: str) -> None:
        if tag == "title":
            self.in_title = False
            return
        if self.dropped:
            if self.inner[tag]:
                self.inner[tag] -= 1
                return
            if tag == self.dropped:
                self.dropped = ""
                return
            if not (tag in _AROUND and self.open[tag]):
                return
            self.dropped = ""
        if self.open[tag]:
            self.open[tag] -= 1
        if tag == "pre" and self.pre:
            self.pre -= 1
            if not self.out[-1].endswith("\n"):
                self.out.append("\n")
            self.out.append("```\n")
            self._break(2)
        elif tag == "code" and not self.pre:
            self.out.append("`")
        elif tag == "a":
            self._end_link()
        elif tag in _HEADINGS:
            self._break(2)
        elif tag in _BLOCKS:
            self._break(1 if tag in ("tr", "dt", "dd") else 2)

    def handle_data(self, data: str) -> None:
        if self.in_title:
            self.title.append(data)
        elif not self.dropped:
            self._text(data)

    # -- links
    def _absolute(self, href: str) -> str:
        """The address of a link that can be fetched, else ``""``."""
        href = href.strip()
        if not href or href.startswith("#"):
            return ""
        try:
            url = urljoin(self.base, href).partition("#")[0]
        except ValueError:
            return ""
        if not url.startswith(("http://", "https://")) or len(url) > _MAX_LINK:
            return ""
        return url.replace(" ", "%20")

    def _end_link(self) -> None:
        if self.link is None:
            return
        (start, url), self.link = self.link, None
        text = "".join(self.out[start:]).strip()
        if url and text and text != url:
            self._trim()
            self.out.append(f" ({url})")


def page_text(html: str, base: str, seconds: float) -> tuple[str, str, int]:
    """(title, text, characters read) of a page: headings as ``#``, lists as ``-``, code
    between fences, links as ``text (address)``; no scripts, styles, menus or hidden
    parts. Reading stops after ``seconds``: a page may be made to take long."""
    r = _Reader(base)
    until = time.monotonic() + seconds
    done = 0
    while done < len(html) and time.monotonic() < until:
        r.feed(html[done : done + _SLICE])
        done += _SLICE
    if done >= len(html):
        r.close()
    # Not with a pattern: on a long run of spaces it would take the square of its length.
    text = "\n".join(line.rstrip(" \t") for line in "".join(r.out).split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    return " ".join("".join(r.title)[:2000].split()), text, min(done, len(html))


def html_text(html: str, base: str) -> tuple[str, str]:
    """:func:`page_text` without a limit."""
    return page_text(html, base, math.inf)[:2]


__all__ = [
    "decode",
    "html_text",
    "looks_binary",
    "neutralise",
    "one_line",
    "page_text",
    "printable",
    "visible",
]

# SPDX-License-Identifier: AGPL-3.0-or-later
"""A careful, conservative reader of shell command lines.

The permission check needs to know every simple command a line would run, so a
rule can be held against each of them: ``make test && git push`` is two
commands, ``ls $(rm -rf x)`` is two, ``(cd .. && rm y)`` is two. This module
splits a line into :class:`SimpleCommand` parts — words after quote removal,
leading ``NAME=value`` assignments, redirections — without running anything.

It does not try to be a shell. Whatever it does not fully understand (here
documents, ``if``/``for``/``case``…, arithmetic, an unbalanced quote) makes the
parse fail with a reason, and the caller then **asks** instead of guessing.
Words that contain an expansion (``$X``, ``${X}``, ``$(…)``, backticks, a
leading ``~``) are marked *dynamic*: their value is unknown before the shell
runs, so a path check on them cannot be trusted either.
"""

from __future__ import annotations

from dataclasses import dataclass, field

MAX_DEPTH = 8
#: Why a line with a here-document is not read: its text could hold expansions that run.
HEREDOC = "here-documents are not read"

# Connectors between simple commands.
_OPERATORS = ("||", "&&", "|&", ";;", "|", ";", "&")
_REDIRECT_OPS = ("&>>", "&>", ">>", ">|", ">&", "<&", "<>", "<<<", "<<", ">", "<")
_KEYWORDS = frozenset(
    {
        "if",
        "then",
        "else",
        "elif",
        "fi",
        "for",
        "while",
        "until",
        "do",
        "done",
        "case",
        "esac",
        "select",
        "function",
        "coproc",
        "[[",
        "]]",
    }
)


class ParseError(ValueError):
    """The line could not be read with confidence."""


@dataclass(slots=True)
class Word:
    """One shell word: ``value`` after quote removal; ``dynamic`` when it
    holds an expansion whose value is unknown before the shell runs; ``glob``
    when it has unquoted ``*``, ``?`` or ``[``, ``brace`` when it has an unquoted ``{``."""

    value: str
    dynamic: bool = False
    glob: bool = False
    brace: bool = False


@dataclass(slots=True)
class Redirect:
    """``op`` is the operator without its file descriptor (``>``, ``>>``,
    ``<``, ``&>``, ``>&``…); ``target`` the word after it."""

    op: str
    target: Word
    fd: str = ""

    @property
    def writes(self) -> bool:
        return self.op in (">", ">>", ">|", "&>", "&>>", "<>") or (
            self.op == ">&" and not self.target.value.isdigit() and self.target.value != "-"
        )

    @property
    def reads(self) -> bool:
        return self.op in ("<", "<>")


@dataclass(slots=True)
class SimpleCommand:
    """One command the line would run. ``piped`` = its standard input comes
    from the previous command through ``|``. ``nested`` = it runs inside a
    subshell, a group or a command substitution. ``after`` = the connector that
    ends it (``""`` = the line's end). ``braced`` = the line has a ``{ … }``
    group or a ``!`` before its end, which are read through."""

    words: list[Word] = field(default_factory=list)
    assigns: list[str] = field(default_factory=list)
    redirects: list[Redirect] = field(default_factory=list)
    piped: bool = False
    nested: bool = False
    after: str = ""
    braced: bool = False

    @property
    def argv(self) -> list[str]:
        return [w.value for w in self.words]

    def text(self) -> str:
        return " ".join(_show(w.value) for w in self.words)


def _show(s: str) -> str:
    if s and all(c.isalnum() or c in "-_./:=@%+,*?[]{}^~" for c in s):
        return s
    return "'" + s.replace("'", "'\\''") + "'"


def parse(line: str, *, _depth: int = 0) -> list[SimpleCommand]:
    """Every simple command of ``line``, in order (nested ones — command
    substitutions, subshells — before the command that contains them, as they
    run first). Raises :class:`ParseError`."""
    if _depth > MAX_DEPTH:
        raise ParseError("nested too deeply")
    return _Parser(line, _depth).run()


class _Parser:
    def __init__(self, src: str, depth: int) -> None:
        self.s = src
        self.i = 0
        self.depth = depth
        self.out: list[SimpleCommand] = []
        self.nested: list[SimpleCommand] = []
        self.cur = SimpleCommand()
        self.word: list[str] = []
        self.in_word = False
        self.dynamic = False
        self.glob = False
        self.brace = False
        self.pending_redirect: tuple[str, str] | None = None
        self.piped_next = False
        self.braced = False
        self.group = False

    # -- words -------------------------------------------------------------------------
    def _start(self) -> None:
        self.in_word = True

    def _end_word(self) -> None:
        if not self.in_word:
            return
        w = Word("".join(self.word), self.dynamic, self.glob, self.brace)
        self.brace = False
        self.word, self.in_word, self.dynamic, self.glob = [], False, False, False
        if self.pending_redirect is not None:
            op, fd = self.pending_redirect
            self.pending_redirect = None
            if op == "<<":
                raise ParseError(HEREDOC)
            self.cur.redirects.append(Redirect(op, w, fd))
            return
        if not self.cur.words and _is_assignment(w.value):
            self.cur.assigns.append(w.value)
            return
        if not self.cur.words and w.value in _KEYWORDS and not w.dynamic:
            raise ParseError(f"shell keyword {w.value!r} is not read")
        if not self.cur.words and w.value in ("{", "}", "!") and not w.dynamic:
            self.braced = True
            return  # group braces and negation don't change what runs
        if w.value == "}" and not w.dynamic:
            self.braced = True
            return
        self.cur.words.append(w)

    def _end_command(self, *, piped_next: bool = False, op: str = "") -> None:
        self._end_word()
        if self.pending_redirect is not None:
            raise ParseError("a redirection has no target")
        c = self.cur
        # What a command substitutes runs before it.
        self.out.extend(self.nested)
        self.nested = []
        if c.words or c.redirects or c.assigns:
            c.piped, c.after, c.braced = self.piped_next, op, self.braced
            self.out.append(c)
        elif piped_next and not self.group:
            raise ParseError("a pipe has nothing before it")
        self.group = False
        self.cur = SimpleCommand()
        self.piped_next = piped_next

    # -- nested ------------------------------------------------------------------------
    def _balanced(self, start: int, open_: str, close: str) -> tuple[str, int]:
        """The text between ``s[start]`` (just after ``open_``) and its
        matching ``close``, honouring quotes; returns (text, index after)."""
        depth, i, s = 1, start, self.s
        while i < len(s):
            c = s[i]
            if c == "\\":
                i += 2
                continue
            if c == "'":
                j = s.find("'", i + 1)
                if j < 0:
                    raise ParseError("unbalanced single quote")
                i = j + 1
                continue
            if c == '"':
                i = self._skip_double(i + 1)
                continue
            if c == "`":
                j = s.find("`", i + 1)
                if j < 0:
                    raise ParseError("unbalanced backtick")
                i = j + 1
                continue
            if s.startswith(open_, i) and open_ != close:
                depth += 1
                i += len(open_)
                continue
            if c == close:
                depth -= 1
                if depth == 0:
                    return s[start:i], i + 1
            i += 1
        raise ParseError(f"unbalanced {open_!r}")

    def _skip_double(self, i: int) -> int:
        s = self.s
        while i < len(s):
            c = s[i]
            if c == "\\":
                i += 2
                continue
            if c == '"':
                return i + 1
            if s.startswith("$(", i):
                _, i = self._balanced(i + 2, "(", ")")
                continue
            if c == "`":
                j = s.find("`", i + 1)
                if j < 0:
                    raise ParseError("unbalanced backtick")
                i = j + 1
                continue
            i += 1
        raise ParseError("unbalanced double quote")

    def _sub(self, inner: str) -> None:
        for c in parse(inner, _depth=self.depth + 1):
            c.nested = True
            self.nested.append(c)

    def _dollar(self) -> None:
        """At ``$``: an expansion; adds its raw text to the word."""
        s, i = self.s, self.i
        self._start()
        self.dynamic = True
        if s.startswith("$((", i):
            raise ParseError("arithmetic expansion is not read")
        if s.startswith("$(", i):
            inner, j = self._balanced(i + 2, "(", ")")
            self._sub(inner)
            self.word.append(s[i:j])
            self.i = j
            return
        if s.startswith("${", i):
            inner, j = self._balanced(i + 2, "{", "}")
            if "$(" in inner or "`" in inner:
                raise ParseError("command substitution inside ${…} is not read")
            self.word.append(s[i:j])
            self.i = j
            return
        j = i + 1
        if j < len(s) and (s[j].isalnum() or s[j] == "_"):
            while j < len(s) and (s[j].isalnum() or s[j] == "_"):
                j += 1
        elif j < len(s) and s[j] in "?#$!@*-0123456789":
            j += 1
        elif j < len(s) and s[j] in "'\"":
            raise ParseError("$'…' and $\"…\" quoting is not read")
        else:
            self.dynamic = False  # a lone "$" is literal
        self.word.append(s[i:j])
        self.i = j

    # -- main loop ---------------------------------------------------------------------
    def run(self) -> list[SimpleCommand]:
        s = self.s
        while self.i < len(s):
            c = s[self.i]
            if c in " \t\r":
                self._end_word()
                self.i += 1
            elif c == "\n":
                self._end_command(op=c)
                self.i += 1
            elif c == "#" and not self.in_word:
                j = s.find("\n", self.i)
                self.i = len(s) if j < 0 else j
            elif c == "\\":
                if self.i + 1 < len(s) and s[self.i + 1] == "\n":
                    self.i += 2
                    continue
                if self.i + 1 >= len(s):
                    raise ParseError("trailing backslash")
                self._start()
                self.word.append(s[self.i + 1])
                self.i += 2
            elif c == "'":
                j = s.find("'", self.i + 1)
                if j < 0:
                    raise ParseError("unbalanced single quote")
                self._start()
                self.word.append(s[self.i + 1 : j])
                self.i = j + 1
            elif c == '"':
                self._double()
            elif c == "`":
                j = s.find("`", self.i + 1)
                if j < 0:
                    raise ParseError("unbalanced backtick")
                self._sub(s[self.i + 1 : j].replace("\\`", "`"))
                self._start()
                self.dynamic = True
                self.word.append(s[self.i : j + 1])
                self.i = j + 1
            elif c == "$":
                self._dollar()
            elif c in "<>" and s.startswith("(", self.i + 1):
                inner, j = self._balanced(self.i + 2, "(", ")")
                self._sub(inner)
                self._start()
                self.dynamic = True
                self.word.append(s[self.i : j])
                self.i = j
            elif c == "(" and not self.in_word:
                if self.cur.words:
                    raise ParseError("function definitions are not read")
                inner, j = self._balanced(self.i + 1, "(", ")")
                if inner.startswith("("):
                    raise ParseError("arithmetic commands are not read")
                self._sub(inner)
                self.group = True
                self.i = j
            elif c == ")":
                raise ParseError("unbalanced ')'")
            elif self._redirect():
                continue
            elif (op := _op_at(s, self.i)) is not None:
                if op == ";;":
                    raise ParseError("case clauses are not read")
                self._end_command(piped_next=op in ("|", "|&"), op=op)
                self.i += len(op)
            elif c == "~" and not self.in_word:
                self._start()
                self.dynamic = True
                self.word.append(c)
                self.i += 1
            else:
                self._start()
                if c in "*?[":
                    self.glob = True
                self.brace = self.brace or c == "{"
                self.word.append(c)
                self.i += 1
        if self.piped_next and not (self.cur.words or self.in_word or self.group):
            raise ParseError("a pipe has nothing after it")
        self._end_command()
        return self.out

    def _double(self) -> None:
        s = self.s
        self._start()
        i = self.i + 1
        while i < len(s):
            c = s[i]
            if c == "\\" and i + 1 < len(s) and s[i + 1] in '"\\$`\n':
                if s[i + 1] != "\n":
                    self.word.append(s[i + 1])
                i += 2
                continue
            if c == '"':
                self.i = i + 1
                return
            if c == "$":
                self.i = i
                self._dollar()
                i = self.i
                continue
            if c == "`":
                j = s.find("`", i + 1)
                if j < 0:
                    raise ParseError("unbalanced backtick")
                self._sub(s[i + 1 : j])
                self.dynamic = True
                self.word.append(s[i : j + 1])
                i = j + 1
                continue
            self.word.append(c)
            i += 1
        raise ParseError("unbalanced double quote")

    def _redirect(self) -> bool:
        s, i = self.s, self.i
        if s[i] not in "<>&":
            return False
        for op in _REDIRECT_OPS:
            if s.startswith(op, i):
                break
        else:
            return False
        fd = ""
        # "2>" — digits right before the operator form the descriptor, but only
        # when they make up the whole word so far.
        if self.in_word:
            joined = "".join(self.word)
            if joined.isdigit() and not self.dynamic and not op.startswith("&"):
                fd = joined
                self.word, self.in_word = [], False
        self._end_word()
        if self.pending_redirect is not None:
            raise ParseError("a redirection has no target")
        self.pending_redirect = (op, fd)
        self.i = i + len(op)
        return True


def _op_at(s: str, i: int) -> str | None:
    for op in _OPERATORS:
        if s.startswith(op, i):
            return op
    return None


def _is_assignment(word: str) -> bool:
    name, eq, _ = word.partition("=")
    return (
        bool(eq)
        and bool(name)
        and (name[0].isalpha() or name[0] == "_")
        and all(ch.isalnum() or ch == "_" for ch in name)
    )


__all__ = ["HEREDOC", "ParseError", "Redirect", "SimpleCommand", "Word", "parse"]

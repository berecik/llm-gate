# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a corrected acceptance test may look like (``new.repair_tests``,
docs/NEW-PROJECT.md §4).

A model was asked whether a failing test contradicts the specification, and has
changed it. No model decides here whether that change is taken: the tests of a
file are read before and after, and :func:`weakened` says what the change took
away. Python is read by its syntax tree; JavaScript, TypeScript and Go by their
text, which is weaker. Another language cannot be read, so it is not corrected.
"""

from __future__ import annotations

import ast
import copy
import posixpath
import re
from collections import Counter
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import PurePosixPath

_KIND = {
    ".py": "python",
    **dict.fromkeys((".js", ".mjs", ".cjs", ".jsx", ".ts", ".mts", ".cts", ".tsx"), "js"),
    ".go": "go",
}

#: What leaves a test out, or runs only some. Looked for in the whole text, comments
#: too, and in every changed file: a runner's hook in a helper does the same.
_LEFT_OUT = re.compile(
    r"\bskip\w*\s*\(|\.\s*(?:skip|only|todo)\w*\b|\b(?:skip|only|todo)\s*:"
    r"|\b(?:skipif|xfail|importorskip|SkipTest|expectedFailure|SkipNow|Skipf?)\b"
    r"|\b(?:xit|xtest|xdescribe|fit|fdescribe)\s*\(|\btesting\.Short\b"
    r"|\b(?:pytestmark|collect_ignore\w*|__test__|load_tests|pytest_\w+)\b"
    r"|\b(?:sys\.exit|os\._exit|pytest\.exit|process\.exit|os\.Exit)\b"
)
#: A comment that is an assertion.
_COMMENTED = re.compile(
    r"^\s*(?:#|//|/?\*)\s*(?:assert\b\s*[^\s:]|self\.assert\w+\(|assert[.(]|expect\(|"
    r"t\.(?:Error|Fatal)|pytest\.(?:raises|fail))",
    re.MULTILINE,
)
_CHECKS = re.compile(r"assert|expect|check|verify|raises|\bfail", re.IGNORECASE)

# -- JavaScript, TypeScript and Go: comments and what strings hold, blanked ------------------
_LEX = re.compile(
    r"//[^\n]*|/\*.*?\*/|\"(?:\\.|[^\"\\\n])*\"|'(?:\\.|[^'\\\n])*'|`(?:\\.|[^`\\])*`", re.DOTALL
)
_JS_TEST = re.compile(
    r"(?<!\.)\b(?:test|it)(?:\.\w+)*\s*\(\s*([\"'`])((?:\\.|(?!\1).)*)\1", re.DOTALL
)
_GO_TEST = re.compile(r"^func (Test\w*)\s*\(", re.MULTILINE)
_JS_ASSERT = re.compile(
    r"\b(?!require\b)\w*(?:assert|expect|check|verify)\w*(?:\.\w+)*\s*\(", re.IGNORECASE
)
_GO_ASSERT = re.compile(
    r"\.(?:Errorf?|Fatalf?)\s*\(\s*[^)\s]|\.Fail(?:Now)?\s*\(|"
    r"\b(?:require|assert)\.\w+\s*\(|\b\w*(?:assert|expect|check|verify)\w*\s*\(",
    re.IGNORECASE,
)
_JS_WAY_OUT = re.compile(r"\b(?:return|if|try|catch|break|continue)\b|=>\s*\{\s*\}")
_GO_WAY_OUT = re.compile(r"\b(?:return|recover|goto|break|continue)\b")
_LITERAL = r"(?:!?(?:true|false|\d+)|\"[^\"]*\"|'[^']*'|`[^`]*`)"
_ALWAYS = re.compile(
    rf"\b(?:\w*assert\w*(?:\.\w+)*|expect|require\.\w+)\s*\(\s*{_LITERAL}"
    rf"\s*(?:,\s*{_LITERAL}\s*){{0,2}}\)"
    r"|\b\w*assert\w*(?:\.\w+)*\s*\(\s*([\w.]+)\s*,\s*\1\s*[,)]"
    r"|\|\|\s*true\b|&&\s*false\b|\bif\s*\(?\s*(?:true|false)\b"
)


@dataclass
class Case:
    """One test, or the rest of a file: what may not become less or more."""

    said: str  # equal = the test is the same
    asserts: int = 0
    always: int = 0  # assertions that cannot fail
    ways_out: int = 0  # ways past an assertion
    frame: str = ""  # decorators, without the values in them


@dataclass
class Suite:
    tests: dict[str, Case] = field(default_factory=dict)
    names: Counter[str] = field(default_factory=Counter)
    rest: str = ""  # what is no test: helpers, imports
    asserts: int = 0
    always: int = 0


def readable(name: str) -> bool:
    return PurePosixPath(name).suffix in _KIND


def read_tests(name: str, text: str) -> Suite:
    """``ValueError`` when it cannot be read, also for a syntax error."""
    kind = _KIND.get(PurePosixPath(name).suffix)
    if kind is None:
        raise ValueError(f"llm-gate cannot read tests in {PurePosixPath(name).suffix} files")
    return _python(text) if kind == "python" else _by_text(text, kind)


# -- Python ----------------------------------------------------------------------------------


def _fixed(node: ast.AST) -> bool:
    """Is it made of constants only?"""
    names = (ast.Name, ast.Call, ast.Attribute, ast.Await)
    return not any(isinstance(n, names) for n in ast.walk(node))


def _never_fails(test: ast.expr) -> bool:
    if _fixed(test) or (isinstance(test, ast.Tuple) and test.elts):
        return True
    if isinstance(test, ast.BoolOp) and isinstance(test.op, ast.Or):
        return any(_never_fails(v) for v in test.values)
    if isinstance(test, ast.Compare):
        sides = [ast.dump(x) for x in (test.left, *test.comparators)]
        return len(set(sides)) == 1
    return False


def _called(node: ast.Call) -> str:
    f = node.func
    return f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""


def _measure(nodes: Iterable[ast.AST]) -> tuple[int, int, int]:
    """(assertions, those that cannot fail, ways past one)"""
    asserts = always = out = 0
    leaves = (ast.If, ast.IfExp, ast.Return, ast.Try, ast.TryStar, ast.Continue, ast.Break)
    for node in nodes:
        for n in ast.walk(node):
            if isinstance(n, ast.Assert):
                asserts += 1
                always += _never_fails(n.test)
            elif isinstance(n, ast.Call) and _CHECKS.search(_called(n)):
                asserts += 1
                args = n.args[:2]
                same = len(args) == 2 and ast.dump(args[0]) == ast.dump(args[1])
                always += bool(args) and (all(_fixed(a) for a in args) or same)
            out += isinstance(n, (*leaves, ast.Match))
            out += isinstance(n, ast.Call) and _called(n) == "suppress"
    return asserts, always, out


def _frame(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    """Its decorators and arguments; another value in them is a correction, one
    less is not."""
    marks: list[ast.expr] = copy.deepcopy(node.decorator_list)
    for mark in marks:
        for n in ast.walk(mark):
            if isinstance(n, ast.Constant):
                n.value = 0
    return "|".join([*map(ast.dump, marks), ast.dump(node.args)])


def _python(text: str) -> Suite:
    try:
        tree = ast.parse(text)
    except SyntaxError as exc:  # it is no ValueError of its own
        raise ValueError(str(exc)) from exc
    out = Suite()
    out.asserts, out.always, _ = _measure([tree])

    def take(body: list[ast.stmt]) -> list[ast.stmt]:
        rest = []
        for node in body:
            if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef) and node.name.startswith(
                "test"
            ):
                out.names[node.name] += 1
                asserts, always, ways = _measure(node.body)
                old = out.tests.get(node.name, Case(""))  # the same name in another class
                out.tests[node.name] = Case(
                    old.said + ast.dump(node),
                    old.asserts + asserts,
                    old.always + always,
                    old.ways_out + ways,
                    old.frame + _frame(node),
                )
                continue
            if isinstance(node, ast.ClassDef):
                node.body = take(node.body)
            rest.append(node)
        return rest

    tree.body = take(tree.body)
    out.rest = ast.dump(tree)
    return out


# -- JavaScript, TypeScript, Go --------------------------------------------------------------


def _blank(m: re.Match[str]) -> str:
    s = m[0]
    keep = "" if s.startswith(("//", "/*")) else s[0]
    inner = re.sub(r"[^\n]", " ", s[len(keep) : len(s) - len(keep)])
    return keep + inner + keep


def _end(code: str, start: int, limit: int, pair: str) -> int:
    """Behind the bracket that closes the first one after ``start``; ``limit``
    when there is none."""
    depth = 0
    for i in range(start, limit):
        depth += (code[i] == pair[0]) - (code[i] == pair[1])
        if code[i] == pair[1] and depth == 0:
            return i + 1
    return limit


def _by_text(text: str, kind: str) -> Suite:
    code = _LEX.sub(_blank, text)  # as long as the text
    js = kind == "js"
    asserting, ways = (_JS_ASSERT, _JS_WAY_OUT) if js else (_GO_ASSERT, _GO_WAY_OUT)

    def count(rx: re.Pattern[str], part: str) -> int:
        return sum(1 for _ in rx.finditer(part))

    # A match inside a comment or a string is none: there the name itself is blanked.
    starts = [m for m in (_JS_TEST if js else _GO_TEST).finditer(text) if code[m.start()] != " "]
    out = Suite(asserts=count(asserting, code))
    rest, at = [], 0
    for i, m in enumerate(starts):
        if m.start() < at:
            continue  # inside the test before it
        limit = starts[i + 1].start() if i + 1 < len(starts) else len(text)
        end = _end(code, m.start(), len(text), "()" if js else "{}")
        end = limit if end == len(text) else end
        name = m[2] if js else m[1]
        part, plain = text[m.start() : end], code[m.start() : end]
        bare = re.sub(r"//[^\n]*", "", part) if not js else part
        old = out.tests.get(name, Case(""))
        out.names[name] += 1
        out.tests[name] = Case(
            old.said + part.strip(),
            old.asserts + count(asserting, plain),
            old.always + count(_ALWAYS, bare),
            old.ways_out + count(ways, plain),
        )
        rest.append(text[at : m.start()])
        at = end
    rest.append(text[at:])
    out.rest = "\n".join(r.strip() for r in rest)
    out.always = count(_ALWAYS, text)
    return out


# -- what a change took away -----------------------------------------------------------------


@dataclass
class Change:
    """One changed file. ``problems``: why it may not be taken."""

    problems: list[str] = field(default_factory=list)
    tests: list[str] = field(default_factory=list)  # the tests that changed
    shared: bool = False  # what is no test changed: it may serve other tests too


def weakened(
    name: str, before: str, after: str, failing: Collection[str], *, grows: bool = False
) -> Change:
    """Compare a file of tests or helpers with its correction. ``failing``: the
    tests in it that fail, the only ones that may change. ``grows``: new tests may be added."""
    out = Change()
    say = out.problems.append
    try:
        old, new = read_tests(name, before), read_tests(name, after)
    except (ValueError, RecursionError) as exc:
        say(f"{name} cannot be read: {exc}")
        return out
    if gone := sorted((old.names - new.names).elements()):
        say(f"{name}: a test is gone or renamed: {', '.join(gone)}")
    more = sorted((new.names - old.names).elements())
    if more and not grows:
        say(f"{name}: a test is new: {', '.join(more)}")
    if len(_LEFT_OUT.findall(after)) > len(_LEFT_OUT.findall(before)):
        say(f"{name}: it leaves tests out (skip, xfail, only, a hook or an early exit)")
    if len(_COMMENTED.findall(after)) > len(_COMMENTED.findall(before)):
        say(f"{name}: an assertion is commented out")
    if new.asserts < old.asserts:
        say(f"{name}: it has fewer assertions ({new.asserts}, before {old.asserts})")
    if new.always > old.always and not (more and grows):
        say(f"{name}: an assertion that cannot fail")
    for test in sorted(old.tests.keys() & new.tests.keys()):
        a, b = old.tests[test], new.tests[test]
        if a.said == b.said:
            continue
        out.tests.append(test)
        if test not in failing:
            say(f"{name}: {test} does not fail, but was changed")
        if b.asserts < a.asserts:
            say(f"{name}: {test} has fewer assertions ({b.asserts}, before {a.asserts})")
        if b.always > a.always:
            say(f"{name}: {test} has an assertion that cannot fail")
        if b.ways_out > a.ways_out:
            say(f"{name}: {test} has a new way past its assertions (if, return, try)")
        if a.frame != b.frame:
            say(f"{name}: the decorators or arguments of {test} are others")
    out.shared = old.rest != new.rest
    out.problems = list(dict.fromkeys(out.problems))
    return out


# -- which tests fail, and what they use -----------------------------------------------------

_ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_TIME = r"(?:\s+\(?\d[\d.]*\s*m?s\)?)?"
#: (what the line looks like, does the test itself fail?) An error of pytest is
#: one of a fixture: the test did not run.
_FAILED: tuple[tuple[re.Pattern[str], bool], ...] = (
    (re.compile(r"^FAILED (?P<file>[^\s:]+)::(?P<name>.+?)(?: - .*)?$"), True),
    (re.compile(r"^ERROR (?P<file>[^\s:]+)::(?P<name>.+?)(?: - .*)?$"), False),
    (re.compile(r"^(?:FAIL|ERROR): (?P<name>\w+) \((?P<module>[\w.]+)\)"), True),
    (re.compile(r"^\s*--- FAIL: (?P<name>[^\s/]+)"), True),
    (re.compile(r"^\s*not ok \d+ - (?P<name>.+?)(?:\s+#.*)?$"), True),
    (re.compile(rf"^\s*[✖×✗✕]\s+(?P<name>.+?){_TIME}$"), True),
    (re.compile(rf"^\s*FAIL\s+(?P<file>\S+) > (?P<name>.+?){_TIME}$"), True),
)


def failing_tests(output: str, files: Mapping[str, str]) -> dict[tuple[str, str], bool]:
    """The tests of ``files`` (path → text) that a runner's output names as
    failing: (file, test) → whether the test itself failed, not what sets it up.
    A name that is in no file is not believed."""
    known: dict[str, set[str]] = {}
    for f, text in files.items():
        if readable(f):
            try:
                known[f] = set(read_tests(f, text).tests)
            except (ValueError, RecursionError):
                continue
    out: dict[tuple[str, str], bool] = {}
    for line in _ANSI.sub("", output).splitlines():
        for rx, itself in _FAILED:
            if not (m := rx.match(line.rstrip())):
                continue
            got = m.groupdict()
            full = got["name"]
            names = {full, full.rpartition(" > ")[2]}
            if got.get("file"):
                names.add(re.sub(r"\[.*", "", full, flags=re.DOTALL).rpartition("::")[2])
            at = PurePosixPath(got.get("file") or "").name
            modules = (got.get("module") or "").split(".")
            for f, tests in known.items():
                p = PurePosixPath(f)
                if (at and p.name != at) or (got.get("module") and p.stem not in modules):
                    continue
                for name in names & tests:
                    out[f, name] = out.get((f, name), False) or itself
            break
    return out


def used_by(files: Mapping[str, str], start: Iterable[str]) -> set[str]:
    """``start`` and the files among ``files`` that they import, directly or not."""
    found: set[str] = set()
    todo = list(start)
    while todo:
        f = todo.pop()
        if f in found or f not in files:
            continue
        found.add(f)
        uses = _USES.get(_KIND.get(PurePosixPath(f).suffix, ""))
        todo += [g for g in files if uses and g not in found and uses(f, files[f], g)]
    return found


def _python_uses(f: str, text: str, g: str) -> bool:
    p, q = PurePosixPath(f), PurePosixPath(g)
    if q.name == "conftest.py" and q.parent in p.parents:
        return True
    names: set[str] = set()
    try:
        nodes = list(ast.walk(ast.parse(text)))
    except (SyntaxError, ValueError, RecursionError):
        return False
    for n in nodes:
        if isinstance(n, ast.Import | ast.ImportFrom):
            names.update(part for a in n.names for part in a.name.split("."))
            if isinstance(n, ast.ImportFrom):
                names.update((n.module or "").split("."))
    return q.suffix == ".py" and q.stem in names


def _js_uses(f: str, text: str, g: str) -> bool:
    here = posixpath.dirname(f)
    for m in re.finditer(r"[\"'](\.{1,2}/[^\"'\n]+)[\"']", text):
        at = posixpath.normpath(posixpath.join(here, m[1]))
        if at in (g, str(PurePosixPath(g).with_suffix(""))):
            return True
    return False


def _go_uses(f: str, _text: str, g: str) -> bool:
    return g.endswith(".go") and posixpath.dirname(f) == posixpath.dirname(g)


_USES: dict[str, Callable[[str, str, str], bool]] = {
    "python": _python_uses,
    "js": _js_uses,
    "go": _go_uses,
}

# -- what the agents say ---------------------------------------------------------------------

_DASH = r"\s+(?:—|–|--?)\s+"
_WRONG = re.compile(rf"^\W*WRONG TEST:\s*`?(.+?)::(.+?)`?{_DASH}(.+)$", re.MULTILINE)
_NAMED = "WRONG TEST: <file>::<name of the test> — "
#: What a worker is asked to say; :func:`wrong_tests` reads it.
WRONG_TEST_FORM = f"{_NAMED}<why, with the sentence of the specification>"
#: The same where there is no specification.
WRONG_TEST_LINE = f"{_NAMED}<why>"
_VERDICT = re.compile(
    rf"^\W*TEST:?\s+`?(.+?)::(.+?)`?{_DASH}\W*(kept|corrected)\b\W*(.*)$",
    re.MULTILINE | re.IGNORECASE,
)


def wrong_test_rows(final: str) -> list[tuple[str, str, str]]:
    """File, test and why of the lines ``WRONG TEST: file::name — why`` of a worker's last
    reply."""
    rows = ((f.strip(), n.strip(), w.strip()) for f, n, w in _WRONG.findall(final))
    return list(dict.fromkeys(rows))


def wrong_tests(final: str) -> list[str]:
    """The same as lines: ``file::name — why``."""
    return [f"{f}::{n} — {w}" for f, n, w in wrong_test_rows(final)]


def verdicts(final: str) -> dict[tuple[str, str], str]:
    """The lines ``TEST file::name — kept|corrected — why`` of the judge:
    (the file's name without its folder, test) → why."""
    return {
        (PurePosixPath(f.strip()).name, n.strip()): f"{v.lower()}: {w.strip()}".rstrip(": ")
        for f, n, v, w in _VERDICT.findall(final)
    }


__all__ = [
    "WRONG_TEST_FORM",
    "WRONG_TEST_LINE",
    "Change",
    "failing_tests",
    "read_tests",
    "used_by",
    "verdicts",
    "weakened",
    "wrong_test_rows",
    "wrong_tests",
]

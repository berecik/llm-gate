# SPDX-License-Identifier: AGPL-3.0-or-later
"""Code-aware chunks: one passage per definition, with where it lives.

The prose splitter cuts a source file every ~2,400 characters, wherever that
falls. For a coding proxy the useful retrieval unit is "the function and where
it lives", so a code file is cut on its definitions instead:

1. **Find definitions** (functions, methods, classes, impls, …) with start and
   end line, name and one level of nesting, by per-language heuristics (Python
   by indentation; brace languages by a definition-start pattern and brace
   counting). No dependency. Measured against tree-sitter's own definitions
   on two mid-sized multi-language code bases: 98–100 % of definitions kept
   whole per language (tree-sitter 99–100 %, the old prose splitter 87–95 %),
   so tree-sitter was not added.
2. **Pack**: a definition is one unit; module-level code between definitions is
   a unit too. Small neighbours are merged up to ``max_chars``; a big class is
   split into its members (``Class.method``), anything still too big into line
   windows (``name (2/3)``). Comments, doc comments, decorators and attributes
   directly above a definition belong to it.
3. Each passage starts with a one-line header ``project/path:12-40 symbol`` so
   the keyword and the vector index both see where it lives, and carries the
   project, relative path, language and symbol as metadata. Text is redacted.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from pathlib import Path

from llm_gate.knowledge.chunker import Chunk
from llm_gate.knowledge.secrets import redact

LANGS: dict[str, str] = {
    ".py": "python",
    ".pyi": "python",
    ".rs": "rust",
    ".dart": "dart",
    ".ts": "typescript",
    ".tsx": "typescript",
    ".mts": "typescript",
    ".cts": "typescript",
    ".js": "javascript",
    ".jsx": "javascript",
    ".mjs": "javascript",
    ".cjs": "javascript",
    ".go": "go",
    ".java": "java",
    ".kt": "kotlin",
    ".kts": "kotlin",
    ".swift": "swift",
    ".sh": "shell",
    ".bash": "shell",
    ".zsh": "shell",
    ".c": "c",
    ".h": "c",
    ".cc": "cpp",
    ".cpp": "cpp",
    ".cxx": "cpp",
    ".hpp": "cpp",
    ".hh": "cpp",
    ".m": "objc",
    ".rb": "ruby",
    ".php": "php",
    ".lua": "lua",
    ".cs": "csharp",
    ".scala": "scala",
    ".vue": "vue",
    ".svelte": "svelte",
}


def language_of(path: str | Path) -> str:
    """Programming language of a source file (``""`` = not code: prose, config, data)."""
    return LANGS.get(Path(path).suffix.lower(), "")


@dataclass
class Def:
    start: int  # 0-based first line (incl. comments/decorators above)
    end: int  # 0-based last line (inclusive)
    name: str
    children: list[Def] = field(default_factory=list)


# -- heuristic finder ------------------------------------------------------------------

_MOD = (
    r"(?:(?:pub(?:\([^)]*\))?|export|default|public|private|protected|internal|open|"
    r"static|final|abstract|sealed|override|async|unsafe|const|extern(?:\s+\"[^\"]*\")?|"
    r"inline|suspend|data|enum|inner|lateinit|external|virtual|fileprivate|mutating|"
    r"synchronized|base|partial|readonly|declare|operator|infix|tailrec|factory)\s+)*"
)
_KW_NOT_FN = frozenset(
    {
        "if",
        "for",
        "while",
        "switch",
        "catch",
        "return",
        "else",
        "do",
        "try",
        "when",
        "match",
        "throw",
        "sizeof",
        "await",
        "case",
        "foreach",
        "using",
        "lock",
        "guard",
        "defer",
        "repeat",
        "super",
        "this",
        "assert",
        "print",
        "elif",
        "with",
        "loop",
    }
)

_STARTS: dict[str, list[re.Pattern[str]]] = {
    "rust": [
        re.compile(
            r"^\s*" + _MOD + r"(?:fn|struct|enum|trait|union|mod|type)\s+"
            r"(?P<name>[A-Za-z_]\w*)"
        ),
        re.compile(
            r"^\s*" + _MOD + r"impl\b\s*(?:<[^>{]*>\s*)?(?P<name>[^{]+?)\s*"
            r"(?:where\b.*)?\{?\s*$"
        ),
        re.compile(r"^\s*macro_rules!\s*(?P<name>\w+)"),
    ],
    "go": [
        re.compile(r"^func\s+(?:\((?P<recv>[^)]*)\)\s*)?(?P<name>\w+)"),
        re.compile(r"^type\s+(?P<name>\w+)"),
    ],
    "typescript": [
        re.compile(
            r"^\s*" + _MOD + r"(?:function\*?|class|interface|enum|namespace|module|"
            r"type)\s+(?P<name>[A-Za-z_$][\w$]*)"
        ),
        re.compile(
            r"^\s*" + _MOD + r"(?:const|let|var)\s+(?P<name>[A-Za-z_$][\w$]*)\s*"
            r"(?::[^=]+)?=\s*(?:async\s+)?(?:function|\([^)]*\)\s*(?::[^=]+)?=>|"
            r"[A-Za-z_$][\w$]*\s*=>|class\b)"
        ),
        re.compile(
            r"^\s+" + _MOD + r"(?:get\s+|set\s+)?(?P<name>[A-Za-z_$][\w$]*)\s*"
            r"(?:<[^>]*>)?\s*\([^;]*\)\s*(?::\s*[^{;]+)?\{\s*$"
        ),
    ],
    "java": [
        re.compile(
            r"^\s*" + _MOD + r"(?:class|interface|enum|record|@interface)\s+"
            r"(?P<name>\w+)"
        ),
        re.compile(
            r"^\s*" + _MOD + r"(?:<[^>]+>\s+)?[\w<>\[\],.?\s]+?\s+(?P<name>\w+)"
            r"\s*\([^;]*$"
        ),
    ],
    "kotlin": [
        re.compile(
            r"^\s*" + _MOD + r"(?:class|interface|object|fun\s+interface|"
            r"annotation\s+class)\s+(?P<name>\w+)"
        ),
        re.compile(
            r"^\s*" + _MOD + r"fun\s+(?:<[^>]+>\s*)?(?:[\w.<>?]+\.)?"
            r"(?P<name>\w+)\s*\("
        ),
    ],
    "swift": [
        re.compile(
            r"^\s*(?:@\w+\s+)*" + _MOD + r"(?:class|struct|enum|protocol|"
            r"extension|actor)\s+(?P<name>[\w.]+)"
        ),
        re.compile(
            r"^\s*(?:@\w+\s+)*" + _MOD + r"(?:func\s+(?P<name>[^\s(<]+)|"
            r"(?P<init>init|deinit)\b)"
        ),
    ],
    "dart": [
        re.compile(
            r"^\s*" + _MOD + r"(?:class|mixin|extension|enum|typedef)\s+"
            r"(?P<name>\w+)"
        ),
        re.compile(
            r"^\s*" + _MOD + r"(?:[\w<>?,\[\]]+(?:<[^>]*>)?\??\s+)?(?:get\s+|"
            r"set\s+)?(?P<name>[A-Za-z_]\w*(?:\.\w+)?)\s*(?:<[^>]*>)?\s*\(.*$"
        ),
    ],
    "c": [
        re.compile(r"^(?:struct|union|enum|typedef\s+struct)\s+(?P<name>\w+)\s*\{?\s*$"),
        re.compile(
            r"^[A-Za-z_][\w\s\*&:<>,]*?[\s\*&](?P<name>[A-Za-z_~][\w:~]*)\s*"
            r"\([^;]*$"
        ),
    ],
    "shell": [
        re.compile(r"^\s*(?:function\s+)?(?P<name>[A-Za-z_][\w:-]*)\s*\(\)\s*\{?"),
        re.compile(r"^\s*function\s+(?P<name>[A-Za-z_][\w:-]*)\s*\{?"),
    ],
}
_STARTS["javascript"] = _STARTS["typescript"]
_STARTS["cpp"] = [
    re.compile(
        r"^\s*(?:template\s*<[^>]*>\s*)?(?:class|struct|namespace|"
        r"union|enum(?:\s+class)?)\s+(?P<name>\w+)[^;]*$"
    ),
    *_STARTS["c"],
]
_STARTS["objc"] = _STARTS["c"]
_STARTS["csharp"] = _STARTS["java"]
_STARTS["scala"] = _STARTS["kotlin"]
_STARTS["php"] = [
    re.compile(
        r"^\s*" + _MOD + r"(?:function|class|interface|trait)\s+"
        r"(?P<name>\w+)"
    )
]

# Only these hold members worth their own chunk (a function's calls are not members).
_CONTAINER = re.compile(
    r"\b(?:class|struct|impl|trait|interface|object|enum|extension|mixin|"
    r"protocol|mod|namespace|record|actor|union)\b"
)
_PY_DEF = re.compile(r"^(?P<ind>\s*)(?:async\s+def|def|class)\s+(?P<name>\w+)")
_ABOVE = re.compile(r"^\s*(?:#|//|/\*|\*|@|///|--)")
_STR = re.compile(r'"(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\'|`(?:\\.|[^`\\])*`')
_LINE_COMMENT = re.compile(r"//.*$")


def _attach_above(lines: list[str], start: int, floor: int) -> int:
    """Move a definition's start up over the comments/decorators right above it."""
    i = start
    while i - 1 >= floor and lines[i - 1].strip() and _ABOVE.match(lines[i - 1]):
        i -= 1
    return i


def _python_defs(lines: list[str]) -> list[Def]:
    found: list[tuple[int, int, str]] = []  # (line, indent, name)
    for i, ln in enumerate(lines):
        m = _PY_DEF.match(ln)
        if m and len(m.group("ind")) <= 8:
            found.append((i, len(m.group("ind")), m.group("name")))
    n = len(lines)

    def end_of(i: int, ind: int) -> int:
        last = i
        j = i + 1
        in_sig = not lines[i].rstrip().endswith(":")
        while j < n:
            s = lines[j]
            st = s.strip()
            if in_sig:
                last = j
                if st.endswith(":"):
                    in_sig = False
                j += 1
                continue
            if st and not st.startswith("#"):
                if len(s) - len(s.lstrip()) <= ind and not st.startswith((")", "]", "}")):
                    break
                last = j
            j += 1
        return last

    defs: list[Def] = []
    stack: list[tuple[int, Def]] = []
    for i, ind, name in found:
        d = Def(i, end_of(i, ind), name)
        while stack and (ind <= stack[-1][0] or i > stack[-1][1].end):
            stack.pop()
        if stack:
            if len(stack) == 1:  # one level of nesting is enough (methods)
                stack[-1][1].children.append(d)
                stack.append((ind, d))
            continue
        defs.append(d)
        stack.append((ind, d))
    for d in defs:
        d.start = _attach_above(lines, d.start, 0)
        for c in d.children:
            c.start = _attach_above(lines, c.start, d.start + 1)
    return defs


def _depths(lines: list[str]) -> tuple[list[int], list[bool]]:
    """Brace depth at the start of every line (strings and // comments ignored,
    /* */ blocks skipped), and whether the line opens a brace."""
    out: list[int] = []
    opens: list[bool] = []
    depth = 0
    in_block = False
    for ln in lines:
        out.append(depth)
        opens.append(False)
        s = _STR.sub('""', ln)
        if in_block:
            if "*/" not in s:
                continue
            s = s.split("*/", 1)[1]
            in_block = False
        s = _LINE_COMMENT.sub("", s)
        while "/*" in s:
            pre, _, post = s.partition("/*")
            if "*/" in post:
                s = pre + post.split("*/", 1)[1]
            else:
                s = pre
                in_block = True
        opens[-1] = "{" in s
        depth = max(0, depth + s.count("{") - s.count("}"))
    out.append(depth)
    return out, opens


def _brace_defs(lines: list[str], lang: str) -> list[Def]:
    pats = _STARTS.get(lang)
    if not pats:
        return []
    depth, opens = _depths(lines)
    n = len(lines)

    def name_of(ln: str) -> str | None:
        for p in pats:
            m = p.match(ln)
            if m:
                gd = m.groupdict()
                name = (gd.get("name") or gd.get("init") or "").strip()
                first = name.split()[0] if name else ""
                if not name or first in _KW_NOT_FN:
                    continue
                if lang == "go" and gd.get("recv"):
                    recv = gd["recv"].split()[-1].lstrip("*")
                    name = f"{recv}.{name}"
                return re.sub(r"\s+", " ", name)[:80]
        return None

    def end_of(i: int) -> int:
        d0 = depth[i]
        opened = False
        for j in range(i, min(n, i + 4000)):
            if depth[j + 1] > d0:
                opened = True
            elif (opened or opens[j]) and depth[j + 1] <= d0:
                return j  # closed (a one-line body closes on its own line)
            if not opened:
                st = lines[j].rstrip()
                if j > i + 6:
                    return i  # a prototype / declaration without a body
                if st.endswith(";") or (lang == "dart" and "=>" in st and st.endswith(";")):
                    return j
        return i

    defs: list[Def] = []
    i = 0
    while i < n:
        ln = lines[i]
        if depth[i] == 0 and ln.strip():
            name = name_of(ln)
            if name:
                e = end_of(i)
                d = Def(i, e, name)
                if e > i and _CONTAINER.search(ln):
                    for j in range(i + 1, e):
                        if depth[j] == 1 and lines[j].strip():
                            cname = name_of(lines[j])
                            if cname:
                                ce = end_of(j)
                                if ce >= j and ce < e:
                                    d.children.append(Def(j, ce, cname))
                d.start = _attach_above(lines, i, defs[-1].end + 1 if defs else 0)
                for c in d.children:
                    c.start = _attach_above(lines, c.start, i + 1)
                defs.append(d)
                i = e + 1
                continue
        i += 1
    # Members seen inside a container can overlap when a heuristic end ran long.
    for d in defs:
        kept: list[Def] = []
        for c in d.children:
            if not kept or c.start > kept[-1].end:
                kept.append(c)
        d.children = kept
    return defs


def heuristic_defs(lines: list[str], lang: str) -> list[Def]:
    if lang == "python":
        return _python_defs(lines)
    return _brace_defs(lines, lang)


def find_defs(lines: list[str], lang: str) -> list[Def]:
    return heuristic_defs(lines, lang)


# -- packing ---------------------------------------------------------------------------


@dataclass
class _Unit:
    start: int
    end: int
    symbol: str


def _units(defs: list[Def], n: int, lines: list[str], max_chars: int) -> list[_Unit]:
    def size(a: int, b: int) -> int:
        return sum(len(lines[k]) + 1 for k in range(a, b + 1))

    out: list[_Unit] = []
    pos = 0
    for d in sorted(defs, key=lambda x: x.start):
        if d.start < pos:
            d = replace(d, start=pos)
            if d.start > d.end:
                continue
        if d.start > pos:
            out.append(_Unit(pos, d.start - 1, ""))
        if size(d.start, d.end) > max_chars and d.children:
            cpos = d.start
            for c in sorted(d.children, key=lambda x: x.start):
                if c.start < cpos or c.end > d.end:
                    continue
                if c.start > cpos:
                    out.append(_Unit(cpos, c.start - 1, d.name))
                out.append(_Unit(c.start, c.end, f"{d.name}.{c.name}"))
                cpos = c.end + 1
            if cpos <= d.end:
                out.append(_Unit(cpos, d.end, d.name))
        else:
            out.append(_Unit(d.start, d.end, d.name))
        pos = d.end + 1
    if pos < n:
        out.append(_Unit(pos, n - 1, ""))
    return out


def _merge_symbols(names: list[str]) -> str:
    names = [x for x in dict.fromkeys(names) if x]
    if len(names) <= 3:
        return ", ".join(names)
    return ", ".join(names[:3]) + f" +{len(names) - 3}"


def chunk_code(
    text: str,
    *,
    path: str,
    source: str,
    private: bool,
    project: str,
    relpath: str,
    lang: str,
    max_chars: int = 2400,
    label: str = "",
    commit_date: str = "",
) -> list[Chunk]:
    """Cut a source file into definition-aligned, header-carrying chunks."""
    text = redact(text.replace("\r\n", "\n"))
    lines = [ln.rstrip() for ln in text.split("\n")]
    while lines and not lines[-1]:
        lines.pop()
    n = len(lines)
    if not n:
        return []
    defs = find_defs(lines, lang)
    units = _units(defs, n, lines, max_chars)

    def size(u: _Unit) -> int:
        return sum(len(lines[k]) + 1 for k in range(u.start, u.end + 1))

    # Split units that are still too big into line windows; merge small neighbours.
    pieces: list[_Unit] = []
    for u in units:
        if size(u) <= max_chars:
            pieces.append(u)
            continue
        parts: list[_Unit] = []
        a = u.start
        acc = 0
        for k in range(u.start, u.end + 1):
            acc += len(lines[k]) + 1
            if acc >= max_chars and k > a:
                parts.append(_Unit(a, k, u.symbol))
                a, acc = k + 1, 0
        if a <= u.end:
            parts.append(_Unit(a, u.end, u.symbol))
        for i, p in enumerate(parts, 1):
            pieces.append(
                _Unit(
                    p.start,
                    p.end,
                    f"{p.symbol} ({i}/{len(parts)})" if p.symbol and len(parts) > 1 else p.symbol,
                )
            )
    merged: list[tuple[int, int, list[str]]] = []
    for u in pieces:
        if not any(lines[k].strip() for k in range(u.start, u.end + 1)):
            if merged:
                merged[-1] = (merged[-1][0], u.end, merged[-1][2])
            continue
        if merged:
            a, b, names = merged[-1]
            cur = sum(len(lines[k]) + 1 for k in range(a, b + 1))
            if cur + size(u) <= max_chars and (cur < max_chars // 2 or size(u) < max_chars // 4):
                merged[-1] = (a, u.end, [*names, u.symbol])
                continue
        merged.append((u.start, u.end, [u.symbol]))

    base = label or relpath or path
    where = f"{project}/{relpath}" if project and relpath else (relpath or path)
    out: list[Chunk] = []
    for a, b, names in merged:
        body = "\n".join(lines[a : b + 1]).strip("\n")
        if not body.strip():
            continue
        if len(body) > max_chars * 2:  # one giant line (minified / generated)
            body = body[: max_chars * 2]
        symbol = _merge_symbols(names)
        header = f"{where}:{a + 1}-{b + 1}" + (f" {symbol}" if symbol else "")
        out.append(
            Chunk(
                source=source,
                path=path,
                start=a + 1,
                end=b + 1,
                title=f"{base} › {symbol}" if symbol else base,
                text=f"{header}\n{body}",
                private=private,
                project=project,
                relpath=relpath,
                lang=lang,
                symbol=symbol,
                kind="code",
                commit_date=commit_date,
            )
        )
    return out


__all__ = ["LANGS", "Def", "chunk_code", "find_defs", "heuristic_defs", "language_of"]

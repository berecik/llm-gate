# SPDX-License-Identifier: AGPL-3.0-or-later
"""The agent's tools: ``read``, ``glob``, ``grep``, ``edit``, ``write``,
``delete``, ``bash``, ``search_knowledge``, ``todo``.

Schemas are kept small and close to what local models already know. Errors
are returned as text that starts with ``Error:`` and says what to do next, so a
weak model can recover (a non-unique edit lists every match with its line).
Common misspellings of tool and argument names (``read_file``,
``file_path``, ``old_str``…) are accepted.
"""

from __future__ import annotations

import difflib
import fnmatch
import json
import os
import re
import subprocess
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from llm_gate.agent.client import ChatClient, GateError
from llm_gate.agent.permissions import Decision, Policy, path_matches
from llm_gate.agent.procgroup import drain, start_group, stop_group
from llm_gate.agent.settings import Settings
from llm_gate.knowledge.secrets import is_forbidden

SKIP_DIRS = frozenset(
    {
        ".git",
        "node_modules",
        ".venv",
        "venv",
        "__pycache__",
        ".mypy_cache",
        ".ruff_cache",
        ".pytest_cache",
        ".tox",
        "target",
        "dist",
        "build",
        ".idea",
    }
)
# Environment variables the agent's commands never see.
SECRET_ENV = (
    "LLM_GATE_TOKEN",
    "BLAZEN_GATEWAY_TOKEN",
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "OPENAI_API_KEY",
    "CHAT_GPT_KEY",
)
TOOL_ALIASES = {
    "read_file": "read",
    "view": "read",
    "cat": "read",
    "write_file": "write",
    "create_file": "write",
    "edit_file": "edit",
    "str_replace": "edit",
    "replace": "edit",
    "delete_file": "delete",
    "remove_file": "delete",
    "remove": "delete",
    "rm": "delete",
    "unlink": "delete",
    "shell": "bash",
    "run": "bash",
    "run_command": "bash",
    "execute": "bash",
    "exec": "bash",
    "find_files": "glob",
    "list_files": "glob",
    "search_files": "grep",
    "search": "grep",
    "knowledge": "search_knowledge",
    "todo_write": "todo",
    "todos": "todo",
}
ARG_ALIASES = {
    "path": ("file_path", "filename", "file", "filepath"),
    "content": ("contents", "text", "file_text"),
    "old_string": ("old", "old_str", "search", "old_text"),
    "new_string": ("new", "new_str", "replacement", "new_text"),
    "command": ("cmd", "script"),
    "pattern": ("regex", "query_pattern", "glob_pattern"),
}


@dataclass(slots=True)
class ToolResult:
    text: str
    ok: bool = True
    display: str = ""  # what the terminal shows (a coloured diff), if not the text
    changed: list[str] = field(default_factory=list)


@dataclass
class ToolContext:
    root: Path
    policy: Policy
    settings: Settings
    client: ChatClient | None = None
    todos: list[dict[str, str]] = field(default_factory=list)
    # path → content before the agent first changed it (None = it did not exist)
    originals: dict[str, str | None] = field(default_factory=dict)
    commands: list[dict[str, Any]] = field(default_factory=list)
    knowledge_search: Callable[[str, str, int], str] | None = None
    deadline: float | None = None  # time.monotonic() at which the task's time is up
    # a result held private passages, or ones whose class is not known
    private_seen: bool = False


class ToolError(Exception):
    """A tool failed in a way the model should read."""


@dataclass(slots=True)
class Tool:
    name: str
    description: str
    params: dict[str, Any]
    required: list[str]
    run: Callable[[dict[str, Any], ToolContext], ToolResult]
    check: Callable[[dict[str, Any], ToolContext], Decision] | None = None

    def schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": self.params,
                    "required": self.required,
                },
            },
        }


# -- helpers ---------------------------------------------------------------------------


def normalise_args(args: dict[str, Any]) -> dict[str, Any]:
    out = dict(args)
    for canon, aliases in ARG_ALIASES.items():
        if canon not in out:
            for a in aliases:
                if a in out:
                    out[canon] = out.pop(a)
                    break
    return out


def _resolve(ctx: ToolContext, path: Any) -> Path:
    if not isinstance(path, str) or not path.strip():
        raise ToolError("path must be a non-empty string (relative to the project root)")
    return ctx.policy.resolve(path.strip(), ctx.root)


def _rel(ctx: ToolContext, p: Path) -> str:
    try:
        return p.relative_to(ctx.policy.root).as_posix() or "."
    except ValueError:
        return str(p)


def _int(args: dict[str, Any], key: str, default: int | None) -> int | None:
    v = args.get(key, default)
    if v is None or v == "":
        return default
    try:
        return int(v)
    except (TypeError, ValueError) as exc:
        raise ToolError(f"{key} must be a whole number, got {v!r}") from exc


def _read_text(p: Path) -> str:
    data = p.read_bytes()
    if b"\0" in data[:8192]:
        raise ToolError(f"{p.name} is a binary file")
    return data.decode("utf-8", errors="replace")


def _remember(ctx: ToolContext, p: Path) -> None:
    key = str(p)
    if key not in ctx.originals:
        ctx.originals[key] = p.read_text(encoding="utf-8", errors="replace") if p.exists() else None


def unified(old: str, new: str, name: str, *, context: int = 3) -> str:
    return "".join(
        difflib.unified_diff(
            old.splitlines(keepends=True),
            new.splitlines(keepends=True),
            f"a/{name}",
            f"b/{name}",
            n=context,
        )
    )


def _cap(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    head = text[: limit * 2 // 3]
    tail = text[-(limit // 3) :]
    cut = len(text) - len(head) - len(tail)
    return f"{head}\n… [{cut} characters cut] …\n{tail}"


def project_files(ctx: ToolContext, base: Path) -> list[Path]:
    """Files under ``base``: git's view (tracked + untracked, not ignored)
    when the project is a repository, else a walk; build and dependency
    folders (:data:`SKIP_DIRS`) are skipped either way."""
    try:
        r = subprocess.run(
            ["git", "ls-files", "-co", "--exclude-standard", "-z", "--", "."],
            cwd=base,
            capture_output=True,
            timeout=20,
            check=False,
        )
        if r.returncode == 0:
            names = [n for n in r.stdout.decode("utf-8", "replace").split("\0") if n]
            return sorted(
                {
                    base / n
                    for n in names
                    if not SKIP_DIRS.intersection(n.split("/")[:-1]) and (base / n).is_file()
                }
            )
    except (OSError, subprocess.SubprocessError):
        pass
    out: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(base):
        dirnames[:] = sorted(d for d in dirnames if d not in SKIP_DIRS)
        out.extend(Path(dirpath) / f for f in sorted(filenames))
    return out


# -- read ------------------------------------------------------------------------------


def _read(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    p = _resolve(ctx, args.get("path"))
    if p.is_dir():
        raise ToolError(f"{_rel(ctx, p)} is a folder; use glob to list it")
    if not p.exists():
        raise ToolError(f"{_rel(ctx, p)} does not exist; use glob to find the right path")
    lines = _read_text(p).splitlines()
    offset = max(1, _int(args, "offset", 1) or 1)
    max_lines = int(ctx.settings.tool("read", "max_lines", 2000))
    limit = min(max(1, _int(args, "limit", max_lines) or max_lines), max_lines)
    max_chars = int(ctx.settings.tool("read", "max_chars", 120000))
    out, size = [], 0
    end = offset - 1
    for n in range(offset, min(len(lines), offset - 1 + limit) + 1):
        row = f"{n:>6}\t{lines[n - 1]}"
        if size + len(row) > max_chars:
            break
        out.append(row)
        size += len(row) + 1
        end = n
    if not lines:
        return ToolResult(f"{_rel(ctx, p)} is empty")
    if offset > len(lines):
        raise ToolError(f"offset {offset} is past the end ({len(lines)} lines)")
    text = "\n".join(out)
    if end < len(lines):
        text += f"\n… {len(lines) - end} more lines; read again with offset={end + 1}"
    return ToolResult(text)


def _check_read(args: dict[str, Any], ctx: ToolContext) -> Decision:
    return ctx.policy.check_read(_resolve(ctx, args.get("path") or "."))


# -- glob ------------------------------------------------------------------------------


def _glob(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    pattern = args.get("pattern")
    if not isinstance(pattern, str) or not pattern.strip():
        raise ToolError('pattern must be a glob such as "*.py" or "src/**/*.ts"')
    pattern = pattern.strip().removeprefix("./")
    base = _resolve(ctx, args.get("path") or ".")
    if not base.is_dir():
        raise ToolError(f"{_rel(ctx, base)} is not a folder")
    cap = int(ctx.settings.tool("glob", "max_files", 300))
    found = []
    for f in project_files(ctx, base):
        hit = (
            fnmatch.fnmatchcase(f.name, pattern)
            if "/" not in pattern
            else path_matches(pattern, f, base)
        )
        if hit:
            found.append(_rel(ctx, f))
            if len(found) > cap:
                break
    if not found:
        return ToolResult(f"no files match {pattern!r} under {_rel(ctx, base)}")
    more = len(found) > cap
    text = "\n".join(found[:cap])
    if more:
        text += f"\n… more than {cap} files; narrow the pattern"
    return ToolResult(text)


def _check_dir(args: dict[str, Any], ctx: ToolContext) -> Decision:
    return ctx.policy.check_read(_resolve(ctx, args.get("path") or "."))


# -- grep ------------------------------------------------------------------------------


def _grep(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    pattern = args.get("pattern")
    if not isinstance(pattern, str) or not pattern:
        raise ToolError("pattern must be a non-empty regular expression")
    flags = re.IGNORECASE if args.get("ignore_case") in (True, "true", 1) else 0
    note = ""
    try:
        rx = re.compile(pattern, flags)
    except re.error as exc:
        rx = re.compile(re.escape(pattern), flags)
        note = f"(not a valid regular expression ({exc}); searched for the literal text)\n"
    base = _resolve(ctx, args.get("path") or ".")
    files = [base] if base.is_file() else project_files(ctx, base) if base.is_dir() else []
    if not files:
        raise ToolError(f"{_rel(ctx, base)} does not exist")
    glob = args.get("glob")
    cap = int(ctx.settings.tool("grep", "max_matches", 200))
    out: list[str] = []
    for f in files:
        if (
            isinstance(glob, str)
            and glob
            and not fnmatch.fnmatchcase(f.name, glob)
            and not path_matches(glob, f, base if base.is_dir() else base.parent)
        ):
            continue
        try:
            if f.stat().st_size > 2_000_000:
                continue
            text = _read_text(f)
        except (OSError, ToolError):
            continue
        for n, line in enumerate(text.splitlines(), 1):
            if rx.search(line):
                real = ctx.policy.resolve(f)
                if not ctx.policy.inside(real) or is_forbidden(real.relative_to(ctx.policy.root)):
                    ctx.private_seen = True  # a link out of the project, or secrets
                out.append(f"{_rel(ctx, f)}:{n}: {line[:300]}")
                if len(out) > cap:
                    break
        if len(out) > cap:
            break
    if not out:
        return ToolResult(note + f"no matches for {pattern!r}")
    text = "\n".join(out[:cap])
    if len(out) > cap:
        text += f"\n… more than {cap} matches; narrow the pattern or the path"
    return ToolResult(note + text)


# -- edit / write ----------------------------------------------------------------------


def _line_of(text: str, index: int) -> int:
    return text.count("\n", 0, index) + 1


def _edit(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    p = _resolve(ctx, args.get("path"))
    old, new = args.get("old_string"), args.get("new_string")
    if not isinstance(old, str) or old == "":
        raise ToolError(
            "old_string must be the exact text to replace (not empty); use write for a new file"
        )
    if not isinstance(new, str):
        raise ToolError('new_string must be a string (use "" to delete old_string)')
    if old == new:
        raise ToolError("old_string and new_string are the same; nothing to change")
    if not p.is_file():
        raise ToolError(f"{_rel(ctx, p)} does not exist; use write to create it")
    text = _read_text(p)
    count = text.count(old)
    replace_all = args.get("replace_all") in (True, "true", 1)
    if count == 0:
        raise ToolError(_no_match(text, old, _rel(ctx, p)))
    if count > 1 and not replace_all:
        starts, i = [], text.find(old)
        while i >= 0:
            starts.append(i)
            i = text.find(old, i + 1)
        lines = text.splitlines()
        shown = "\n".join(
            f"  line {_line_of(text, s)}: {lines[_line_of(text, s) - 1].strip()[:160]}"
            for s in starts[:10]
        )
        raise ToolError(
            f"old_string occurs {count} times in {_rel(ctx, p)}:\n{shown}\n"
            "Add the surrounding lines to old_string so it occurs once, "
            "or set replace_all to true to change every occurrence."
        )
    _remember(ctx, p)
    updated = text.replace(old, new) if replace_all else text.replace(old, new, 1)
    p.write_text(updated, encoding="utf-8")
    diff = unified(text, updated, _rel(ctx, p))
    n = count if replace_all else 1
    return ToolResult(
        f"Edited {_rel(ctx, p)}: {n} replacement{'s' if n > 1 else ''}.\n" + _cap(diff, 4000),
        display=diff,
        changed=[_rel(ctx, p)],
    )


def _no_match(text: str, old: str, name: str) -> str:
    msg = f"old_string was not found in {name}."
    squash = re.sub(r"\s+", " ", old).strip()
    if squash and squash in re.sub(r"\s+", " ", text):
        msg += " It matches if spaces and line breaks are ignored: copy the exact indentation"
        msg += " from a fresh read of the file."
    first = next((ln for ln in old.splitlines() if ln.strip()), "").strip()
    lines = text.splitlines()
    close = difflib.get_close_matches(first, [ln.strip() for ln in lines], n=3, cutoff=0.6)
    if close:
        where = [
            f"  line {i + 1}: {ln.strip()[:160]}"
            for i, ln in enumerate(lines)
            if ln.strip() in close
        ][:5]
        msg += "\nThe closest lines are:\n" + "\n".join(where)
    msg += "\nRead the file again and copy old_string exactly."
    return msg


def _write(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    p = _resolve(ctx, args.get("path"))
    content = args.get("content")
    if not isinstance(content, str):
        raise ToolError("content must be the whole file as a string")
    if p.is_dir():
        raise ToolError(f"{_rel(ctx, p)} is a folder")
    existed = p.exists()
    old = _read_text(p) if existed else ""
    _remember(ctx, p)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content, encoding="utf-8")
    diff = unified(old, content, _rel(ctx, p))
    lines = content.count("\n") + (0 if content.endswith("\n") or not content else 1)
    what = "replaced" if existed else "created"
    return ToolResult(
        f"Wrote {_rel(ctx, p)} ({what}, {lines} lines).",
        display=diff,
        changed=[_rel(ctx, p)],
    )


def _check_write(args: dict[str, Any], ctx: ToolContext) -> Decision:
    return ctx.policy.check_write(_resolve(ctx, args.get("path")))


# -- delete ----------------------------------------------------------------------------

#: Folders in which nothing is ever deleted, whatever the write rules say.
_KEPT = frozenset({".git", ".llm-gate"})


def _delete(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    p = _resolve(ctx, args.get("path"))
    if p.is_dir():
        raise ToolError(f"{_rel(ctx, p)} is a folder; delete its files one by one")
    if not p.is_file():
        raise ToolError(f"{_rel(ctx, p)} does not exist; nothing to delete")
    _remember(ctx, p)
    p.unlink()
    return ToolResult(f"Deleted {_rel(ctx, p)}.", changed=[_rel(ctx, p)])


def _check_delete(args: dict[str, Any], ctx: ToolContext) -> Decision:
    """A delete is a write to that path, and some deletes no rule can allow."""
    p = _resolve(ctx, args.get("path"))
    named = ctx.root / os.path.expanduser(str(args["path"]).strip())
    why = ""
    if not ctx.policy.inside(p):
        why = f"{p} is outside the project"
    elif _KEPT.intersection(x.casefold() for x in p.relative_to(ctx.policy.root).parts):
        why = "nothing in .git or .llm-gate is deleted"
    elif named.is_symlink():  # the rules see where a link leads, not the link
        why = f"{named.name} is a link, and links are not deleted"
    if why:
        return Decision("deny", why, [str(p)], "write", str(p))
    return ctx.policy.check_write(p)


# -- bash ------------------------------------------------------------------------------


_OWN_PREFIXES = ("LLM_GATE_", "BLAZEN_")
_SECRET_WORDS = ("TOKEN", "KEY", "SECRET", "PASSWORD")


def is_secret_var(name: str) -> bool:
    """A variable a command run by an agent must not see: the listed credentials
    and every credential of the gateway itself (``LLM_GATE_TOKEN_PREVIOUS``,
    ``LLM_GATE_TOKEN_SHAREABLE``, … — whatever is added later)."""
    if name in SECRET_ENV:
        return True
    return name.startswith(_OWN_PREFIXES) and any(w in name for w in _SECRET_WORDS)


def child_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if not is_secret_var(k)}
    env.pop("CDPATH", None)  # `cd x` means the folder x here, as the rules read it
    env.update({"PAGER": "cat", "GIT_PAGER": "cat", "GIT_TERMINAL_PROMPT": "0"})
    return env


def _shell() -> list[str]:
    for sh in ("/bin/bash", "/usr/bin/bash", "/bin/sh"):
        if os.path.exists(sh):
            return [sh, "-c"]
    return ["sh", "-c"]


def _bash(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    command = args.get("command")
    if not isinstance(command, str) or not command.strip():
        raise ToolError("command must be a non-empty shell command")
    default = float(ctx.settings.tool("bash", "timeout_s", 120))
    most = float(ctx.settings.tool("bash", "max_timeout_s", 900))
    t = args.get("timeout", default)
    try:
        timeout = min(max(1.0, float(t)), most)
    except (TypeError, ValueError):
        timeout = default
    if ctx.deadline is not None:  # a command never outlives the task's time limit
        timeout = max(1.0, min(timeout, ctx.deadline - time.monotonic()))
    cap = int(ctx.settings.tool("bash", "output_chars", 30000))
    started = time.monotonic()
    proc = start_group(
        [*_shell(), command],
        cwd=ctx.root,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=child_env(),
    )
    timed_out = False
    try:
        out, _ = proc.communicate(timeout=timeout)
        stop_group(proc)  # what it left in the background
    except subprocess.TimeoutExpired:
        timed_out = True
        out = _kill(proc)
    except KeyboardInterrupt:
        _kill(proc)
        ctx.commands.append(
            {"command": command, "exit_code": None, "seconds": time.monotonic() - started}
        )
        raise
    seconds = time.monotonic() - started
    text = _cap(out.decode("utf-8", errors="replace"), cap)
    ctx.commands.append(
        {
            "command": command,
            "exit_code": None if timed_out else proc.returncode,
            "seconds": round(seconds, 2),
        }
    )
    if timed_out:
        return ToolResult(
            f"{text}\nError: timed out after {timeout:.0f} s and was stopped "
            "(pass a larger timeout, or run something quicker).",
            ok=False,
        )
    return ToolResult(
        f"{text.rstrip()}\n[exit code {proc.returncode}]".lstrip(), ok=proc.returncode == 0
    )


def _kill(proc: subprocess.Popen[bytes]) -> bytes:
    """Stop a command with all it started; what it had written."""
    stop_group(proc)
    return drain(proc)


def _check_bash(args: dict[str, Any], ctx: ToolContext) -> Decision:
    command = args.get("command")
    if not isinstance(command, str):
        return Decision("allow", "")  # the tool itself reports the bad argument
    return ctx.policy.check_bash(command, ctx.root)


# -- knowledge -------------------------------------------------------------------------


def _knowledge(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    query = args.get("query")
    if not isinstance(query, str) or not query.strip():
        raise ToolError("query must be a non-empty question or search phrase")
    project = args.get("project")
    top_k = _int(args, "top_k", int(ctx.settings.knowledge.get("top_k", 6))) or 6
    top_k = min(max(1, top_k), 20)
    if ctx.knowledge_search is not None:
        ctx.private_seen = True  # plain text: its class is not known
    search = ctx.knowledge_search or default_knowledge_search(ctx)
    return ToolResult(search(query.strip(), str(project or ""), top_k))


def default_knowledge_search(ctx: ToolContext) -> Callable[[str, str, int], str]:
    kcfg = ctx.settings.knowledge
    include_private = bool(kcfg.get("include_private", True))
    max_chars = int(kcfg.get("max_chars", 8000))

    def search(query: str, project: str, top_k: int) -> str:
        body: dict[str, Any] = {"query": query, "top_k": top_k, "include_private": include_private}
        if project:
            body["project"] = project
        hits: list[dict[str, Any]] | None = None
        why = ""
        if ctx.client is not None:
            try:
                got = ctx.client.post_json("/v1/rag/search", body)
                hits = list(got.get("data") or []) if isinstance(got, dict) else []
            except GateError as exc:
                why = str(exc)
        if hits is None:
            hits = _local_search(query, project, top_k, include_private)
            if hits is None:
                raise ToolError(
                    f"the knowledge base is not reachable ({why or 'no gate'}) and there is "
                    "no local store; search the files with grep instead"
                )
        if any(h.get("private") is not False for h in hits):
            ctx.private_seen = True
        return render_hits(hits, max_chars)

    return search


def _local_search(
    query: str, project: str, top_k: int, include_private: bool
) -> list[dict[str, Any]] | None:
    try:
        from llm_gate.config import load

        if not bool(load("rag").get("enabled", False)):
            return None
        from llm_gate.knowledge.knowledge import Knowledge

        k = Knowledge()
        if not (k.root / "rag.db").exists():
            return None
        hits = k.search(
            query,
            top_k=top_k,
            include_private=include_private,
            project=project or None,
            caller="agent",
        )
        return [h.as_dict() for h in hits]
    except Exception:  # noqa: BLE001 — no local store is a normal state
        return None


def render_hits(hits: list[dict[str, Any]], max_chars: int) -> str:
    if not hits:
        return "no passages found; try other words, or grep the files"
    out: list[str] = []
    size = 0
    for n, h in enumerate(hits, 1):
        lines = h.get("lines") or []
        where = h.get("relpath") or h.get("path") or "?"
        if h.get("project"):
            where = f"{h['project']}/{where}"
        span = f":{lines[0]}-{lines[1]}" if len(lines) == 2 else ""
        sym = f" ({h['symbol']})" if h.get("symbol") else ""
        block = f"[{n}] {where}{span}{sym}\n{str(h.get('text') or '').strip()}\n"
        if size + len(block) > max_chars and out:
            out.append(f"… {len(hits) - n + 1} more passages cut")
            break
        out.append(block)
        size += len(block)
    return "\n".join(out)


# -- todo ------------------------------------------------------------------------------

TODO_STATES = ("pending", "in_progress", "done")


def _todo(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    items = args.get("items", args.get("todos"))
    if isinstance(items, str):
        try:
            items = json.loads(items)
        except ValueError:
            items = [ln for ln in items.splitlines() if ln.strip()]
    if not isinstance(items, list):
        raise ToolError('items must be a list like [{"text": "…", "status": "pending"}]')
    todos: list[dict[str, str]] = []
    for it in items:
        if isinstance(it, str):
            todos.append({"text": it.strip(), "status": "pending"})
            continue
        if not isinstance(it, dict):
            raise ToolError("each item is an object with text and status")
        text = str(it.get("text") or it.get("content") or it.get("task") or "").strip()
        status = str(it.get("status") or "pending").lower().replace("-", "_").replace(" ", "_")
        if status in ("completed", "complete", "finished"):
            status = "done"
        if status not in TODO_STATES:
            raise ToolError(f"status must be one of {', '.join(TODO_STATES)}, got {status!r}")
        if text:
            todos.append({"text": text, "status": status})
    ctx.todos = todos
    return ToolResult(render_todos(todos) or "the list is empty")


def render_todos(todos: list[dict[str, str]]) -> str:
    mark = {"pending": "[ ]", "in_progress": "[~]", "done": "[x]"}
    return "\n".join(f"{mark.get(t['status'], '[ ]')} {t['text']}" for t in todos)


# -- registry --------------------------------------------------------------------------

_S = {"type": "string"}
_I = {"type": "integer"}
_B = {"type": "boolean"}


def all_tools(*, knowledge: bool = True) -> dict[str, Tool]:
    tools = [
        Tool(
            "read",
            "Read a text file. Returns numbered lines. Use offset/limit for long files.",
            {
                "path": {**_S, "description": "file path, relative to the project root"},
                "offset": {**_I, "description": "first line (1-based)"},
                "limit": {**_I, "description": "number of lines"},
            },
            ["path"],
            _read,
            _check_read,
        ),
        Tool(
            "glob",
            'Find files by name. "*.py" matches at any depth; "src/**/*.ts" matches paths.',
            {"pattern": _S, "path": {**_S, "description": "folder to search (default: root)"}},
            ["pattern"],
            _glob,
            _check_dir,
        ),
        Tool(
            "grep",
            "Search file contents with a regular expression. Returns path:line: text.",
            {
                "pattern": _S,
                "path": {**_S, "description": "file or folder (default: root)"},
                "glob": {**_S, "description": 'only files matching, e.g. "*.py"'},
                "ignore_case": _B,
            },
            ["pattern"],
            _grep,
            _check_dir,
        ),
        Tool(
            "edit",
            "Replace exact text in a file. old_string must match the file exactly "
            "(indentation included) and occur once, unless replace_all is true.",
            {
                "path": _S,
                "old_string": _S,
                "new_string": _S,
                "replace_all": _B,
            },
            ["path", "old_string", "new_string"],
            _edit,
            _check_write,
        ),
        Tool(
            "write",
            "Create a file or replace its whole content.",
            {"path": _S, "content": _S},
            ["path", "content"],
            _write,
            _check_write,
        ),
        Tool(
            "delete",
            "Delete one file of the project. Use this, not rm in bash.",
            {"path": {**_S, "description": "file path, relative to the project root"}},
            ["path"],
            _delete,
            _check_delete,
        ),
        Tool(
            "bash",
            "Run a shell command in the project root (each call starts there). "
            "Returns output and exit code. Use for tests, linters, git status. "
            "Its background processes are stopped when it ends.",
            {
                "command": _S,
                "timeout": {**_I, "description": "seconds (default 120)"},
            },
            ["command"],
            _bash,
            _check_bash,
        ),
        Tool(
            "todo",
            "Keep a short task list. Send the whole list each time.",
            {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "text": _S,
                            "status": {"type": "string", "enum": list(TODO_STATES)},
                        },
                        "required": ["text", "status"],
                    },
                }
            },
            ["items"],
            _todo,
        ),
    ]
    if knowledge:
        tools.insert(
            7,
            Tool(
                "search_knowledge",
                "Search the owner's knowledge base (code, docs, past decisions) "
                "for passages relevant to a question.",
                {
                    "query": _S,
                    "project": {**_S, "description": "limit to one project (optional)"},
                    "top_k": _I,
                },
                ["query"],
                _knowledge,
            ),
        )
    return {t.name: t for t in tools}


def resolve_tool(tools: dict[str, Tool], name: str) -> Tool | None:
    n = (name or "").strip()
    if n in tools:
        return tools[n]
    n = n.lower().replace("-", "_")
    n = n.removeprefix("functions.").removeprefix("tools.")
    n = TOOL_ALIASES.get(n, n)
    return tools.get(n)


def missing_required(tool: Tool, args: dict[str, Any]) -> list[str]:
    return [k for k in tool.required if k not in args]


__all__ = [
    "SECRET_ENV",
    "Tool",
    "ToolContext",
    "ToolError",
    "ToolResult",
    "all_tools",
    "child_env",
    "missing_required",
    "normalise_args",
    "project_files",
    "render_hits",
    "render_todos",
    "resolve_tool",
    "unified",
]

# SPDX-License-Identifier: AGPL-3.0-or-later
"""One fixed tool loop for every model, so runs compare models, not agents.

Tools (OpenAI function calling, through the gateway):

* ``list_dir``, ``view_file``, ``search`` — read the task's repo copy;
* ``edit_file`` (exact, unique replacement), ``write_file`` — change it;
* ``run_tests`` — the language's test runner on chosen files, in the sandbox, without network;
* ``search_knowledge`` — only in the ``+rag`` arm: the gateway's RAG search,
  **with every passage from the task's own repo removed** (the live index holds
  the repo's current state, i.e. the answer) and nothing from scratch copies;
* ``finish`` — end the task.

Files the manifest's secret scan flagged are refused by every tool. The loop stops at
``max_steps`` model turns, the wall-clock limit, or ``finish``.
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from llm_gate import env
from llm_gate.agent import gate
from llm_gate.eval import score
from llm_gate.eval.languages import CACHE_DIR, PYTHON
from llm_gate.eval.repos import RepoSpec
from llm_gate.net import refuse_redirects
from llm_gate.slots import LEASE_ENV, PRIORITY_HEADER

GATEWAY_URL = "http://127.0.0.1:18100/v1"  # the gate's default port
#: Path segments of scratch copies (eval work trees, agent worktrees): passages
#: from them are never shown by ``search_knowledge``.
RAG_SCRATCH_SEGMENTS = ("/_test_projects/", "/.claude/worktrees/")
TOOL_OUTPUT_LIMIT = 12_000
VIEW_MAX_LINES = 300
SEARCH_MAX_HITS = 60
SEARCH_MAX_FILE = 1_000_000
SKIP_DIRS = {
    ".git",
    "node_modules",
    "__pycache__",
    ".venv",
    "venv",
    "target",
    "build",
    "dist",
    ".mypy_cache",
    ".ruff_cache",
    ".pytest_cache",
    ".idea",
    CACHE_DIR,
}


class ModelError(Exception):
    """The gateway/model failed in a way that ends the task. ``cost_usd``: what
    the call cost, where that is known (0 when it was never sent)."""

    cost_usd: float | None = None
    away: str = ""  # ``unsent`` or ``cut``: the gate was not there (agent/gate.py)


class GateGone(ModelError):
    """The gate went away and did not come back within ``gate_wait_s``. It says
    nothing about the model, so it is no result of a task."""

    cost_usd = 0.0


class Stopped(ModelError):
    """The run was asked to end in the middle of a task (:attr:`Gateway.seconds_left`).
    The task has no result; a resumed run does it again."""

    cost_usd = 0.0


@dataclass
class Usage:
    prompt_tokens: int = 0
    completion_tokens: int = 0
    requests: int = 0
    model_seconds: float = 0.0
    upstreams: set[str] = field(default_factory=set)

    def to_json(self) -> dict[str, Any]:
        return {
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "requests": self.requests,
            "model_seconds": round(self.model_seconds, 1),
            "upstreams": sorted(self.upstreams),
        }


class Gateway:
    """Minimal OpenAI-compatible client for the gate (``/chat/completions``, ``/rag/search``)."""

    #: a measured local model must never be answered by Claude in its place
    cloud_header = "never"
    #: ``X-LLM-Gate-Max-USD``, sent when set: the gate refuses a dearer cloud call
    limit_usd: float | None = None
    #: how long a gate that is away (a restart) is waited for; always the same
    #: gate: another one could be another machine, and the run a mixture
    gate_wait_s: float = 0.0
    #: spent waiting so far
    waited_s: float = 0.0
    #: seconds left for the run, None = no limit: no request waits longer
    seconds_left: Callable[[], float] | None = None

    def _check(self) -> None:
        if self._left() <= 0:
            raise Stopped("the deadline is reached")

    def _left(self) -> float:
        return float("inf") if self.seconds_left is None else self.seconds_left()

    def __init__(
        self, base_url: str = GATEWAY_URL, token: str | None = None, timeout_s: float = 600.0
    ) -> None:
        self.base = base_url.rstrip("/")
        self.token = (
            token if token is not None else env.get_str("TOKEN", legacy="BLAZEN_GATEWAY_TOKEN")
        )
        self.timeout_s = timeout_s

    def _post(self, path: str, body: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
        """One request, sent again when the gate was away and has come back. One
        that may cost money only when the gate cannot have seen it."""
        for n in range(gate.RESENDS + 1):
            try:
                return self._post_once(path, body)
            except ModelError as e:
                again = e.away == "unsent" or (e.away == "cut" and self.cloud_header == "never")
                if not again or self.gate_wait_s <= 0 or n == gate.RESENDS:
                    raise
                began = time.monotonic()
                try:
                    gate.wait_for(
                        self._there,
                        self.gate_wait_s,
                        why=str(e),
                        pause=gate.pause_before(n),
                        check=self._check,
                    )
                except gate.GateAway as gone:
                    raise GateGone(str(gone)) from e
                finally:
                    self.waited_s += time.monotonic() - began
        raise AssertionError("unreachable")

    def _there(self) -> bool | None:
        url = self.base.removesuffix("/v1")
        found = gate.probe(url, self.token, gate.PROBE_TIMEOUT_S, proxies=True)
        return None if found.away else True

    def _post_once(
        self, path: str, body: Mapping[str, Any]
    ) -> tuple[dict[str, Any], dict[str, str]]:
        req = urllib.request.Request(
            self.base + path,
            data=json.dumps(body).encode(),
            method="POST",
            headers={
                "Content-Type": "application/json",
                "X-LLM-Gate-Cloud": self.cloud_header,
                # inside `llm-gate slot run`: a job, not a person who needs the GPU
                **({PRIORITY_HEADER: "batch"} if os.environ.get(LEASE_ENV) else {}),
                **({} if self.limit_usd is None else {"X-LLM-Gate-Max-USD": f"{self.limit_usd:f}"}),
                **({"Authorization": f"Bearer {self.token}"} if self.token else {}),
            },
        )
        self._check()
        try:
            with urllib.request.urlopen(
                refuse_redirects(req), timeout=max(0.1, min(self.timeout_s, self._left()))
            ) as r:
                return json.loads(r.read()), {k.lower(): v for k, v in r.headers.items()}
        except urllib.error.HTTPError as e:
            data = e.read()
            err = ModelError(f"HTTP {e.code}: {data[:300].decode('utf-8', 'replace')}")
            if gate.proxy_away(e.code, dict(e.headers.items()), data):
                err.away = "cut"
            try:
                err.cost_usd = float(e.headers["X-LLM-Gate-Cost-USD"])
            except (KeyError, TypeError, ValueError):
                # A 4xx is the request's own error: nobody was asked.
                err.cost_usd = 0.0 if e.code < 500 else None
            raise err from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            self._check()
            err = ModelError(f"gateway unreachable: {e}")
            err.away = gate.away_kind(e)
            if isinstance(getattr(e, "reason", e), ConnectionRefusedError):
                err.cost_usd = 0.0
            raise err from e

    def chat(self, body: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
        return self._post("/chat/completions", body)

    def rag_search(self, query: str, top_k: int = 8) -> list[dict[str, Any]]:
        d, _ = self._post("/rag/search", {"query": query, "top_k": top_k, "peers": False})
        return [h for h in d.get("data", []) if isinstance(h, dict)]


def rag_filter(
    hits: Sequence[Mapping[str, Any]],
    repo_name: str,
    scratch: Sequence[str] = RAG_SCRATCH_SEGMENTS,
    source: str = "",
) -> list[Mapping[str, Any]]:
    """Drop passages from scratch trees (paths containing a ``scratch`` segment)
    and, if ``repo_name``, the task's own repo (any copy of it, and the checkout at
    ``source``, whose folder may have another name since it moved)."""
    own = source.rstrip("/") + "/" if repo_name and source.startswith("/") else ""
    seg = f"/{repo_name}/" if repo_name else ""
    out = []
    for h in hits:
        p = str(h.get("path", "")) + "/"
        t = str(h.get("title", ""))
        if own and p.startswith(own):
            continue
        if (seg and (seg in p or seg in f"/{t}/")) or any(s in p for s in scratch):
            continue
        out.append(h)
    return out


# -- tools -------------------------------------------------------------------------------
def _fn(name: str, desc: str, props: Mapping[str, Any], req: Sequence[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {"type": "object", "properties": dict(props), "required": list(req)},
        },
    }


_S = {"type": "string"}
_I = {"type": "integer"}
REPO_TOOLS = [
    _fn("list_dir", "List a directory of the repository.", {"path": _S}, []),
    _fn(
        "view_file",
        f"Show lines of a file (at most {VIEW_MAX_LINES} per call), numbered.",
        {"path": _S, "start_line": _I, "end_line": _I},
        ["path"],
    ),
    _fn(
        "search",
        "Regex search over the repository's text files; returns path:line: text.",
        {"pattern": _S, "path": {"type": "string", "description": "sub-directory, default ."}},
        ["pattern"],
    ),
    _fn(
        "edit_file",
        "Replace one exact, unique occurrence of old_text with new_text.",
        {"path": _S, "old_text": _S, "new_text": _S},
        ["path", "old_text", "new_text"],
    ),
    _fn(
        "write_file",
        "Create or overwrite a file with the given content.",
        {"path": _S, "content": _S},
        ["path", "content"],
    ),
    _fn(
        "run_tests",
        PYTHON.run_tests_note,
        {"paths": {"type": "array", "items": _S}},
        ["paths"],
    ),
]


def repo_tools(run_tests_note: str) -> list[dict[str, Any]]:
    """``REPO_TOOLS`` with ``run_tests`` described for the task's language."""
    note = {"description": run_tests_note}
    return [
        {**t, "function": {**t["function"], **note}} if t["function"]["name"] == "run_tests" else t
        for t in REPO_TOOLS
    ]


FINISH_TOOL = _fn("finish", "Call when you are done.", {"summary": _S}, [])
KNOWLEDGE_TOOL = _fn(
    "search_knowledge",
    "Search the owner's knowledge base (his other projects, docs, "
    "system notes). Returns passages with their source paths.",
    {"query": _S, "top_k": _I},
    ["query"],
)


class RepoTools:
    """The tool implementations over one task's work directory."""

    def __init__(
        self,
        root: Path,
        spec: RepoSpec,
        *,
        test_timeout_s: float = 180.0,
        gateway: Gateway | None = None,
        rag: bool = False,
        rag_exclude_own: bool = True,
        rag_scratch: Sequence[str] = RAG_SCRATCH_SEGMENTS,
    ) -> None:
        self.root = root.resolve()
        self.spec = spec
        self.test_timeout_s = test_timeout_s
        self.gateway = gateway
        self.rag = rag
        self.rag_exclude_own = rag_exclude_own
        self.rag_scratch = tuple(rag_scratch)
        self.touched: set[str] = set()
        self.finished = False
        self.calls: Counter[str] = Counter()

    def _path(self, rel: str | None) -> tuple[Path, str]:
        rel = (rel or ".").strip().lstrip("/") or "."
        p = (self.root / rel).resolve()
        if p != self.root and self.root not in p.parents:
            raise ValueError("path outside the repository")
        r = str(p.relative_to(self.root)) if p != self.root else "."
        if r != "." and self.spec.is_blocked(r):
            raise ValueError("this file is not available (policy)")
        return p, r

    def call(self, name: str, args: Mapping[str, Any]) -> str:
        self.calls[name] += 1
        try:
            out = self._dispatch(name, args)
        except (ValueError, OSError, KeyError, TypeError) as e:
            out = f"error: {e}"
        if len(out) > TOOL_OUTPUT_LIMIT:
            out = out[:TOOL_OUTPUT_LIMIT] + f"\n…(truncated, {len(out)} chars)"
        return out

    def _dispatch(self, name: str, a: Mapping[str, Any]) -> str:
        if name == "list_dir":
            p, _ = self._path(a.get("path"))
            items = sorted(p.iterdir(), key=lambda x: (not x.is_dir(), x.name))
            return (
                "\n".join(
                    f"{x.name}/" if x.is_dir() else x.name for x in items if x.name not in SKIP_DIRS
                )
                or "(empty)"
            )
        if name == "view_file":
            p, _ = self._path(str(a["path"]))
            lines = p.read_text("utf-8", "replace").splitlines()
            s = max(1, int(a.get("start_line") or 1))
            e = min(
                len(lines), int(a.get("end_line") or s + VIEW_MAX_LINES - 1), s + VIEW_MAX_LINES - 1
            )
            body = "\n".join(f"{i:5d}  {lines[i - 1]}" for i in range(s, e + 1))
            return f"{body}\n({len(lines)} lines in file)"
        if name == "search":
            return self._search(str(a["pattern"]), a.get("path"))
        if name == "edit_file":
            p, r = self._path(str(a["path"]))
            text = p.read_text("utf-8")
            old = str(a["old_text"])
            n = text.count(old) if old else 0
            if n != 1:
                return f"error: old_text found {n} times; it must match exactly once"
            p.write_text(text.replace(old, str(a["new_text"]), 1), "utf-8")
            self.touched.add(r)
            return "ok"
        if name == "write_file":
            p, r = self._path(str(a["path"]))
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(str(a["content"]), "utf-8")
            self.touched.add(r)
            return "ok"
        if name == "run_tests":
            paths = a.get("paths") or []
            if isinstance(paths, str):
                paths = [paths]
            rels = [self._path(str(x))[1] for x in paths][:20]
            res = score.run_tests(self.root, self.spec, rels, timeout_s=self.test_timeout_s)
            if res.problem and not res.outcomes:
                return f"error: {res.problem}\n{res.tail}"
            counts = {
                o: sum(1 for v in res.outcomes.values() if v == o)
                for o in (score.PASSED, score.FAILED, score.SKIPPED)
            }
            head = "timed out\n" if res.timed_out else ""
            return f"{head}{counts}\n{res.tail}"
        if name == "search_knowledge":
            if not (self.rag and self.gateway):
                return "error: unknown tool"
            hits = rag_filter(
                self.gateway.rag_search(str(a["query"]), int(a.get("top_k") or 8)),
                self.spec.name if self.rag_exclude_own else "",
                self.rag_scratch,
                self.spec.source,
            )
            return (
                "\n\n".join(
                    f"[{h.get('source')}] {h.get('path')} {h.get('lines', '')}\n"
                    f"{str(h.get('text', ''))[:1500]}"
                    for h in hits
                )
                or "(no results)"
            )
        if name == "finish":
            self.finished = True
            return "finished"
        return f"error: unknown tool {name!r}"

    def _search(self, pattern: str, sub: Any) -> str:
        try:
            rx = re.compile(pattern)
        except re.error as e:
            return f"error: bad regex: {e}"
        base, _ = self._path(str(sub) if sub else ".")
        hits: list[str] = []
        for dirpath, dirs, files in os.walk(base):
            dirs[:] = sorted(d for d in dirs if d not in SKIP_DIRS)
            for fn in sorted(files):
                fp = Path(dirpath) / fn
                rel = str(fp.relative_to(self.root))
                if self.spec.is_blocked(rel):
                    continue
                try:
                    if fp.stat().st_size > SEARCH_MAX_FILE:
                        continue
                    data = fp.read_bytes()
                except OSError:
                    continue
                if b"\0" in data[:4096]:
                    continue
                for i, ln in enumerate(data.decode("utf-8", "replace").splitlines(), 1):
                    if rx.search(ln):
                        hits.append(f"{rel}:{i}: {ln.strip()[:200]}")
                        if len(hits) >= SEARCH_MAX_HITS:
                            return "\n".join(hits) + "\n…(more hits; narrow the search)"
        return "\n".join(hits) or "(no matches)"


# -- the loop ------------------------------------------------------------------------
@dataclass(frozen=True)
class Sampling:
    temperature: float = 0.7
    top_p: float = 0.8
    max_tokens: int = 8192
    seed: int = 1

    def to_json(self) -> dict[str, Any]:
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "max_tokens": self.max_tokens,
            "seed": self.seed,
        }


@dataclass
class LoopResult:
    final_text: str
    steps: int
    stop: str  # finish | text | max_steps | wall | error
    usage: Usage
    error: str = ""
    calls: int = 0  # tool calls the model made
    invalid_calls: int = 0  # of those, the ones :func:`invalid_call` names

    def calls_json(self) -> dict[str, int]:
        return {"calls": self.calls, "invalid_calls": self.invalid_calls}


def invalid_call(name: str, args: Any, tools: Sequence[Mapping[str, Any]]) -> str:
    """What is wrong with the form of a tool call; ``""`` = nothing. ``args``:
    the parsed arguments, None = they could not be parsed. A well-formed call that
    fails (no such file) is valid."""
    if not isinstance(args, Mapping):
        return "arguments are not a JSON object"
    for t in tools:
        fn = t.get("function") or {}
        if fn.get("name") == name:
            required = (fn.get("parameters") or {}).get("required") or ()
            missing = [str(r) for r in required if r not in args]
            return f"missing: {', '.join(missing)}" if missing else ""
    return "unknown tool"


def run_loop(
    gw: Gateway,
    model: str,
    messages: list[dict[str, Any]],
    tools: Sequence[Mapping[str, Any]],
    impl: Callable[[str, Mapping[str, Any]], str],
    *,
    sampling: Sampling,
    max_steps: int,
    wall_s: float,
    is_finished: Callable[[], bool] = lambda: False,
) -> LoopResult:
    usage = Usage()
    made = invalid = 0

    def end(steps: int, stop: str, error: str = "") -> LoopResult:
        return LoopResult(final, steps, stop, usage, error, made, invalid)

    t0 = time.monotonic()
    nudged = False
    final = ""
    waited = gw.waited_s  # waiting for the gate is neither the task's nor the model's time
    for step in range(1, max_steps + 1):
        if time.monotonic() - t0 - (gw.waited_s - waited) > wall_s:
            return end(step - 1, "wall")
        body: dict[str, Any] = {"model": model, "messages": messages, **sampling.to_json()}
        if tools:
            body["tools"] = list(tools)
        t1, w1 = time.monotonic(), gw.waited_s
        try:
            resp, headers = gw.chat(body)
        except (GateGone, Stopped):
            raise
        except ModelError as e:
            return end(step - 1, "error", str(e))
        usage.model_seconds += time.monotonic() - t1 - (gw.waited_s - w1)
        usage.requests += 1
        u = resp.get("usage") or {}
        usage.prompt_tokens += int(u.get("prompt_tokens") or 0)
        usage.completion_tokens += int(u.get("completion_tokens") or 0)
        upstream = headers.get("x-llm-gate-upstream") or headers.get("x-blazen-upstream")
        if upstream:
            usage.upstreams.add(upstream)
        choice = (resp.get("choices") or [{}])[0]
        msg = choice.get("message") or {}
        calls = msg.get("tool_calls") or []
        content = msg.get("content") or ""
        final = content or final
        out_msg: dict[str, Any] = {"role": "assistant", "content": content}
        if calls:
            out_msg["tool_calls"] = calls
        messages.append(out_msg)
        if not calls:
            if (
                not tools
                or nudged
                or "finish" not in {str(t.get("function", {}).get("name")) for t in tools}
            ):
                return end(step, "text")
            nudged = True
            messages.append(
                {
                    "role": "user",
                    "content": "Use the tools to make the change; call finish when done.",
                }
            )
            continue
        for c in calls:
            fn = c.get("function") or {}
            args = None
            try:
                args = json.loads(fn.get("arguments") or "{}")
                if not isinstance(args, dict):
                    raise ValueError("arguments must be an object")  # noqa: TRY004
            except ValueError as e:
                args = None
                result = f"error: arguments are not valid JSON: {e}"
            else:
                result = impl(str(fn.get("name", "")), args)
            made += 1
            invalid += bool(invalid_call(str(fn.get("name", "")), args, tools))
            messages.append({"role": "tool", "tool_call_id": c.get("id", ""), "content": result})
        if is_finished():
            return end(step, "finish")
    return end(max_steps, "max_steps")


def extract_code(text: str) -> str:
    """The last fenced code block of a reply (or the reply itself)."""
    blocks = re.findall(r"```(?:[\w+-]*)\n(.*?)```", text, re.DOTALL)
    return blocks[-1] if blocks else text

# SPDX-License-Identifier: AGPL-3.0-or-later
"""The hidden checks of the generation benchmark, seen from inside the sandbox.

This file is copied out of the package and run on its own (standard library
only) next to the generated project, because the sandbox has no network: only a
program in the same sandbox can reach the project's services. The plan comes as
JSON on standard input, so the project's code finds no file with the checks; the
outcomes go to standard output as JSON. Its other use, ``blackbox.py stub
PORT_ENV PATH STATUS``, is the broken service of the ``http-500`` probe.
"""

from __future__ import annotations

import http.client
import http.server
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

_VAR = re.compile(r"\$\{([\w.-]+)\}")
_SHELL = ("/bin/bash", "-c")


class Unmet(Exception):
    """An expectation that does not hold; the message says which."""


def fill(value: Any, names: dict[str, Any]) -> Any:
    """``value`` with every ``${name}``; a text that is only one keeps its type."""
    if isinstance(value, dict):
        return {k: fill(v, names) for k, v in value.items()}
    if isinstance(value, list):
        return [fill(v, names) for v in value]
    if not isinstance(value, str):
        return value
    if m := _VAR.fullmatch(value):
        return names[m[1]]
    return _VAR.sub(lambda m: str(names[m[1]]), value)


def mismatch(want: Any, got: Any, at: str = "body") -> str:
    """Why ``got`` is not ``want``; ``""`` = it is. An object may have more keys
    than asked for; a list must have the same length."""
    if isinstance(want, dict):
        if not isinstance(got, dict):
            return f"{at} is not an object"
        for k, v in want.items():
            if k not in got:
                return f"{at}.{k} is missing"
            if why := mismatch(v, got[k], f"{at}.{k}"):
                return why
        return ""
    if isinstance(want, list):
        if not isinstance(got, list) or len(got) != len(want):
            return f"{at} is not a list of {len(want)}"
        whys = (mismatch(w, g, f"{at}[{i}]") for i, (w, g) in enumerate(zip(want, got)))  # noqa: B905
        return next((w for w in whys if w), "")
    # True == 1 in Python, not in JSON
    same = want == got and isinstance(want, bool) == isinstance(got, bool)
    return "" if same else f"{at} is {json.dumps(got)[:200]}, expected {json.dumps(want)[:200]}"


def ask(
    base: str, method: str, path: str, body: bytes | None, headers: dict[str, str], timeout: float
) -> tuple[int, dict[str, str], str]:
    """One request; redirects are answers, not followed."""
    u = urlsplit(base)
    conn = http.client.HTTPConnection(u.hostname or "127.0.0.1", u.port, timeout=timeout)
    try:
        conn.request(method, path, body=body, headers=headers)
        r = conn.getresponse()
        text = r.read().decode("utf-8", "replace")
        return r.status, {k.lower(): v for k, v in r.getheaders()}, text
    finally:
        conn.close()


def _contains(wanted: list[Any], text: str, what: str) -> None:
    for w in wanted:
        if str(w) not in text:
            raise Unmet(f"{what} does not contain {str(w)!r}")


def request_step(step: dict[str, Any], names: dict[str, Any], timeout: float) -> None:
    req, expect = fill(step["request"], names), fill(step["expect"], names)
    body, headers = None, dict(req.get("headers") or {})
    if "json" in req:
        body = json.dumps(req["json"]).encode()
        headers.setdefault("Content-Type", "application/json")
    elif "body" in req:
        body = str(req["body"]).encode()
    where = f"{req['method']} {req['path']}"
    try:
        status, got, text = ask(
            names[f"{req['to']}.url"], req["method"], req["path"], body, headers, timeout
        )
    except (OSError, http.client.HTTPException) as exc:
        raise Unmet(f"{where}: no answer ({type(exc).__name__}: {exc})") from exc
    if status != expect["status"]:
        raise Unmet(f"{where}: status {status}, expected {expect['status']}")
    for k, v in (expect.get("headers") or {}).items():
        if str(v).lower() not in got.get(k.lower(), "").lower():
            raise Unmet(f"{where}: header {k} is {got.get(k.lower())!r}, expected {v!r}")
    _contains(expect.get("body_contains") or [], text, where)
    if not any(k in expect for k in ("json", "json_contains", "json_lacks", "save")):
        return
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise Unmet(f"{where}: the answer is not JSON") from exc
    if "json" in expect and (why := mismatch(expect["json"], data)):
        raise Unmet(f"{where}: {why}")
    for key, there in (("json_contains", True), ("json_lacks", False)):
        if key in expect:
            if not isinstance(data, list):
                raise Unmet(f"{where}: body is not a list")
            if any(not mismatch(expect[key], x) for x in data) != there:
                no = "no item" if there else "an item"
                raise Unmet(f"{where}: {no} of the list is {json.dumps(expect[key])}")
    for name, key in (expect.get("save") or {}).items():
        if not isinstance(data, dict) or key not in data:
            raise Unmet(f"{where}: body.{key} is missing")
        names[name] = data[key]


def run_step(step: dict[str, Any], names: dict[str, Any], timeout: float) -> None:
    run, expect = fill(step["run"], names), fill(step["expect"], names)
    for name, content in (run.get("files") or {}).items():
        Path(names["tmp"], name).write_text(content, encoding="utf-8")
    try:
        r = subprocess.run(
            [*_SHELL, run["command"]],
            cwd=run.get("cwd") or ".",
            input=str(run.get("stdin") or "").encode(),
            capture_output=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise Unmet(f"the command did not end within {timeout:g} s") from exc
    out, err = r.stdout.decode("utf-8", "replace"), r.stderr.decode("utf-8", "replace")
    if r.returncode != expect["exit"]:
        raise Unmet(f"exit code {r.returncode}, expected {expect['exit']}; {err[-300:]}")
    if "stdout" in expect and out.rstrip("\n") != str(expect["stdout"]).rstrip("\n"):
        raise Unmet(f"standard output is {out[:200]!r}, expected {expect['stdout']!r}")
    _contains(expect.get("stdout_contains") or [], out, "standard output")
    _contains(expect.get("stderr_contains") or [], err, "standard error")


def check(c: dict[str, Any], names: dict[str, Any], timeout: float) -> dict[str, Any]:
    detail = ""
    with tempfile.TemporaryDirectory() as tmp:
        own = {**names, "tmp": tmp}
        for i, step in enumerate(c["steps"], 1):
            try:
                (request_step if "request" in step else run_step)(step, own, timeout)
            except Exception as exc:  # noqa: BLE001 — whatever the project answers, the next check runs
                why = str(exc) if isinstance(exc, Unmet) else f"{type(exc).__name__}: {exc}"
                detail = f"step {i}: {why}"[:600]
                break
    return {"id": c["id"], "passed": not detail, "detail": detail}


def start(s: dict[str, Any], log: Path) -> subprocess.Popen[bytes]:
    with log.open("wb") as f:
        return subprocess.Popen(
            [*_SHELL, s["command"]],
            cwd=s["cwd"],
            env={**os.environ, **s["env"]},
            stdin=subprocess.DEVNULL,
            stdout=f,
            stderr=subprocess.STDOUT,
        )


def wait_ready(s: dict[str, Any], proc: subprocess.Popen[bytes], timeout: float) -> str:
    """``""`` when the service answers as it should, else why not."""
    last, end = "it does not listen", time.monotonic() + timeout
    while time.monotonic() < end:
        if (code := proc.poll()) is not None:
            return f"the start command ended with exit code {code}"
        try:
            status, _, _ = ask(s["url"], "GET", s["ready"]["path"], None, {}, 5)
            if status == s["ready"]["status"]:
                return ""
            last = f"GET {s['ready']['path']} answers {status}"
        except (OSError, http.client.HTTPException):
            pass
        time.sleep(0.1)
    return f"not ready after {timeout:g} s: {last}"


def main() -> None:
    plan = json.load(sys.stdin)
    names: dict[str, Any] = {f"{s['service']}.url": s["url"] for s in plan["services"]}
    services = []
    with tempfile.TemporaryDirectory() as logs:
        procs = [(s, start(s, Path(logs, s["service"]))) for s in plan["services"]]
        for s, proc in procs:
            why = wait_ready(s, proc, plan["start_timeout_s"])
            tail = Path(logs, s["service"]).read_bytes()[-1500:].decode("utf-8", "replace")
            row = {"service": s["service"], "ready": not why, "detail": why}
            services.append({**row, "log": tail if why else ""})
        checks = [check(c, names, plan["check_timeout_s"]) for c in plan["checks"]]
        for _, proc in procs:  # what they started ends with the sandbox
            proc.kill()
    json.dump({"services": services, "checks": checks}, sys.stdout)


def stub(port_env: str, ready: str, status: int) -> None:
    class Broken(http.server.BaseHTTPRequestHandler):
        def answer(self) -> None:
            self.rfile.read(int(self.headers.get("Content-Length") or 0))
            self.send_response(status if self.path == ready else 500)
            self.send_header("Content-Length", "2")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(b"{}")

        do_GET = do_HEAD = do_POST = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = answer

        def log_message(self, format: str, *args: Any) -> None:
            return

    http.server.ThreadingHTTPServer(
        ("127.0.0.1", int(os.environ[port_env])), Broken
    ).serve_forever()


if __name__ == "__main__":
    if sys.argv[1:2] == ["stub"]:
        stub(sys.argv[2], sys.argv[3], int(sys.argv[4]))
    else:
        main()

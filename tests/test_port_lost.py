# SPDX-License-Identifier: AGPL-3.0-or-later
"""The fixtures that start a real service in a generated project: another program that takes the
port between the pick and the service's own bind costs one more start, not a red test."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import test_judge_kit as jk
from test_fixed_tests import (
    JS_SERVICE,
    SPEC,
    VITE,
    contract,
    needs_node,
    node_kit,
    page,
    py_service,
    python_kit,
    run,
)
from test_node_kit import package, tool

from llm_gate.agent.fixedtests import FixedTest, requests_test, together_test
from llm_gate.agent.judgekit import kit_for, live_example
from llm_gate.agent.livestart import PYTHON, Start
from llm_gate.agent.spec import parse_spec

BOTH = pytest.mark.parametrize("language", ["python", pytest.param("node", marks=needs_node)])

#: Run by a service just before it binds. The first time another program (its answer to all is
#: 501) takes the port, so no timing is left to chance; it ends by itself. Each start is a line.
THIEF = """\
import http.server, os, pathlib, socket, subprocess, sys, threading, time

port = int(sys.argv[1] if len(sys.argv) > 1 else os.environ["PORT"])
if len(sys.argv) > 2:
    threading.Timer(20, os._exit, [0]).start()
    http.server.HTTPServer(("127.0.0.1", port), http.server.BaseHTTPRequestHandler).serve_forever()
starts = pathlib.Path(__file__).with_name("starts")
first = not starts.exists()
with starts.open("a") as f:
    f.write(f"{port}\\n")
if first:
    quiet = {k: subprocess.DEVNULL for k in ("stdin", "stdout", "stderr")}
    subprocess.Popen([sys.executable, __file__, str(port), "x"], start_new_session=True, **quiet)
    while socket.socket().connect_ex(("127.0.0.1", port)):
        time.sleep(0.02)
"""


def robbed(root: Path, text: str, before: str = "http.server.ThreadingHTTPServer((") -> str:
    """The Python service ``text``, whose port is lost at its first start."""
    (root / "thief.py").write_text(THIEF)
    steal = f"import subprocess\nsubprocess.run({[sys.executable, str(root / 'thief.py')]})\n"
    assert before in text
    return text.replace(before, steal + before, 1)


def robbed_js(root: Path, text: str) -> str:
    (root / "thief.py").write_text(THIEF)
    run = f'spawnSync("{sys.executable}", ["{root / "thief.py"}"]);\n'
    return 'import { spawnSync } from "node:child_process";\n' + run + text


HELLO = """\
import http.server, os

class H(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        self.send_response(200)
        self.end_headers()
        self.wfile.write(b"hello Ada")

http.server.ThreadingHTTPServer(("127.0.0.1", int(os.environ["PORT"])), H).serve_forever()
"""


def starts(root: Path) -> list[str]:
    return (root / "starts").read_text().split()


@BOTH
def test_the_service_of_a_test_starts_again_on_a_new_port(tmp_path: Path, language: str) -> None:
    contract(tmp_path)
    python, spec = language == "python", parse_spec(SPEC)
    kit = python_kit(tmp_path) if python else node_kit(tmp_path)
    t = requests_test(tmp_path, spec, spec.services[1], kit, [])
    assert isinstance(t, FixedTest)
    for n, x in t.files.items():
        (tmp_path / n).write_text(x)
    groups = next(len(json.loads(x)) for n, x in t.files.items() if n.endswith(".json"))
    main = next((tmp_path / "api").glob("*/__main__.py")) if python else tmp_path / "api/main.mjs"
    good = JS_SERVICE.replace("@BAD@", "false")
    main.write_text(robbed(tmp_path, py_service()) if python else robbed_js(tmp_path, good))
    code, out = run(tmp_path, t)
    assert code == 0, out
    ports = starts(tmp_path)
    assert len(ports) == groups + 1 and ports[0] != ports[1]  # only the lost one costs a start
    # One that ends for a reason of its own is started three times, and says it once.
    (tmp_path / "starts").write_text("")
    ends = "raise SystemExit('no settings')\n" if python else 'throw new Error("no settings");\n'
    main.write_text(robbed(tmp_path, ends, "") if python else robbed_js(tmp_path, ends))
    code, out = run(tmp_path, t)
    assert code != 0 and "api is not up" in out and "no settings" in out, out
    assert len(starts(tmp_path)) == 3 * groups


@BOTH
def test_the_live_example_starts_again_on_a_new_port(tmp_path: Path, language: str) -> None:
    if language == "python":
        jk.python_kit(tmp_path)
        main, hello = "table/__main__.py", "import os, urllib.request\n"
        hello += "print(urllib.request.urlopen(os.environ['API_URL']).read().decode())\n"
    else:
        (tmp_path / "apps/table").mkdir(parents=True)
        (tmp_path / "apps/table/package.json").write_text('{"name": "table", "type": "module"}')
        main, hello = "main.mjs", "console.log(await (await fetch(process.env.API_URL)).text());\n"
    kit = kit_for(tmp_path, "apps/table", "table", "cli", "API_URL")
    assert kit is not None
    jk.write(tmp_path, kit)
    (tmp_path / "apps/table" / main).write_text(hello)
    start = Start("api", "api", (PYTHON, "server.py"), env_port=True)
    test = live_example(kit, start.cwd, start.python(), start.javascript())
    (tmp_path / kit.test_file("hello_live")).write_text(test)
    (tmp_path / "api").mkdir()
    (tmp_path / "api/server.py").write_text(robbed(tmp_path, HELLO))
    code, out = jk.make(tmp_path, "acceptance")
    assert code == 0, out
    assert len(set(starts(tmp_path))) == 2
    (tmp_path / "api/server.py").write_text(robbed(tmp_path, "raise SystemExit(1)\n", ""))
    (tmp_path / "starts").write_text("")
    code, out = jk.make(tmp_path, "acceptance")
    assert code != 0 and "Error: the service does not answer" in out, out
    assert len(starts(tmp_path)) == 3


@needs_node
@BOTH
def test_the_server_of_the_page_starts_again_on_a_new_port(tmp_path: Path, language: str) -> None:
    contract(tmp_path)
    page(tmp_path)
    package(tmp_path / "web", "vite")
    (tmp_path / "thief.py").write_text(THIEF)
    steal = f'"{sys.executable}" "{tmp_path}/thief.py" "$4"\n'
    tool(tmp_path / "web", "vite", steal + VITE.replace("@PASSES@", "true"))
    python, spec = language == "python", parse_spec(SPEC)
    kit = python_kit(tmp_path) if python else node_kit(tmp_path)
    main = next((tmp_path / "api").glob("*/__main__.py")) if python else tmp_path / "api/main.mjs"
    main.write_text(py_service() if python else JS_SERVICE.replace("@BAD@", "false"))
    web, api = spec.services
    t = together_test(tmp_path, spec, web, api, kit, [], "The two run on separate ports.")
    assert isinstance(t, FixedTest)
    for n, x in t.files.items():
        (tmp_path / n).write_text(x)
    code, out = run(tmp_path, t)
    assert code == 0, out
    assert len(set(starts(tmp_path))) == 2

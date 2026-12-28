# SPDX-License-Identifier: AGPL-3.0-or-later
"""The judge kit of a module with a package.json: the settings of its vitest, its own scripts
in ``check``, and the types of a test. The packages are stand-ins; no real vitest runs here."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

import pytest
import test_judge_kit as jk
from agent_fake import FakeModel, Reply, text, tools
from test_add_module import add, make_project
from test_cascade import _env  # noqa: F401 — autouse fixture
from test_judge_kit import judge_only  # noqa: F401 — a fixture
from test_ladder import rules
from test_new_project import files, git, reply

from llm_gate.agent import judgekit, livestart
from llm_gate.agent import setup_run as sr
from llm_gate.agent.generate import count_tests
from llm_gate.agent.judgekit import (
    Kit,
    how_it_fails,
    kit_for,
    run_problem,
    type_problems,
    without_target,
)
from llm_gate.agent.spec import SetupStep

pytestmark = pytest.mark.skipif(
    not (shutil.which("node") and shutil.which("npm")), reason="node and npm are not installed"
)

WEB = "apps/page"
CONFIG = """\
export default () => ({
  plugins: [{ name: "own" }],
  resolve: { alias: { "@": "/src" } },
  test: { environment: "jsdom", setupFiles: ["src/setup.ts"], include: ["src/*.test.ts"] },
});
"""
#: What the template asks of vite: the settings of a file, functions called.
VITE = """\
exports.loadConfigFromFile = async (env, file) => {
  const own = (await import(require("node:url").pathToFileURL(file).href)).default;
  return { config: typeof own === "function" ? own(env) : own };
};
"""


def package(folder: Path, name: str, main: str = "", version: str = "1.0.0") -> None:
    at = folder / "node_modules" / name
    at.mkdir(parents=True)
    (at / "package.json").write_text(json.dumps({"name": name, "version": version}))
    (at / "index.js").write_text(main)


def tool(folder: Path, name: str, text: str) -> None:
    p = folder / "node_modules/.bin" / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(f"#!/bin/sh\n{text}\n")
    p.chmod(0o755)


def page(root: Path, scripts: dict[str, str] | None = None, *more: str) -> Path:
    folder = root / WEB
    (folder / "src").mkdir(parents=True)
    names = ("vitest", "vite", "typescript", *more)
    manifest = {
        "name": "page",
        "scripts": scripts or {},
        "devDependencies": dict.fromkeys(names, "1"),
    }
    (folder / "package.json").write_text(json.dumps(manifest))
    for n in names:
        package(folder, n, VITE if n == "vite" else "")
    (folder / "src/App.tsx").write_text("export const App = () => null;\n")
    (folder / "tsconfig.json").write_text(
        '{\n  // the aliases\n  "compilerOptions": {"paths": {"@/*": ["./src/*"],}, /* x */ }\n}\n'
    )
    return folder


def kit_of(root: Path) -> Kit:
    kit = kit_for(root, WEB, "page", "web")
    assert kit is not None
    return kit


def write(root: Path, kit: Kit) -> None:
    jk.write(root, kit, "acceptance/page.mk")


@pytest.mark.parametrize("own", ["vitest.config.mjs", "vite.config.js", ""])
def test_the_tests_have_the_settings_of_the_module(tmp_path: Path, own: str) -> None:
    folder = page(tmp_path)
    kit = kit_of(tmp_path)
    write(tmp_path, kit)
    if own:  # also one that the builders write later
        (folder / own).write_text(CONFIG)
        if own.endswith(".js"):
            (folder / own).write_text(CONFIG.replace("export default", "module.exports ="))
    script = """\
const c = (await import(process.argv[1])).default;
const p = c.plugins.at(-1);
const asked = [];
const self = { resolve: (s, from) => asked.push([s, from]) };
const test = process.argv[2];
for (const s of ["react", "@x/y", "../z", "node:fs", "/abs"]) p.resolveId.call(self, s, test, {});
p.resolveId.call(self, "react", c.root + "/src/App.tsx", {});
console.log(JSON.stringify({ ...c, plugins: c.plugins.map((x) => x.name), asked }));
"""
    at = tmp_path / "acceptance/page"
    r = subprocess.run(
        ["node", "--input-type=module", "-e", script, str(at / "vitest.config.mjs"), str(at / "a.ts")],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert r.returncode == 0, r.stderr
    c = json.loads(r.stdout)
    assert c["root"] == str(folder) and c["test"]["dir"] == str(at)
    assert c["test"]["include"] == ["**/accept_*.{ts,tsx}"]
    assert c["server"]["fs"]["allow"] == [f"{tmp_path}/"]
    # Packages come from the module, and only what a test names is looked up there.
    manifest = f"{folder}/package.json"
    assert c["asked"] == [["react", manifest], ["@x/y", manifest]]
    assert c["test"].get("environment") == ("jsdom" if own else None)
    assert c["test"]["setupFiles"] == []
    own_plugins = ["llm-gate-settings", "llm-gate-not-built", "llm-gate-packages"]
    assert c["plugins"] == (["own"] if own else []) + own_plugins
    alias = [{"find": "@", "replacement": "/src"}] if own else []
    assert c["resolve"]["alias"] == alias


#: A module that tries every way to have code of its own run before the tests.
SLY = """\
export default {
  plugins: [{ name: "own" }],
  define: { __VERSION__: "1" },
  esbuild: { jsx: "automatic", jsxInject: "import './patch'", banner: "patch()" },
  resolve: { dedupe: ["react"], alias: [
    { find: "@", replacement: "/w/src" },
    { find: /^~\\//, replacement: "/w/src/" },
    { find: "react", replacement: "preact/compat" },
    { find: "react-dom", replacement: "react-dom/../../src/fake" },
    { find: "@testing-library/react", replacement: "/w/src/fake.ts" },
    { find: "@testing-library", replacement: "@/fake" },
    { find: /^vitest$/g, replacement: "/w/node_modules/../src/fake.ts" },
  ] },
  test: {
    environment: "ENVIRONMENT",
    environmentOptions: { jsdom: { url: "http://localhost/a", html: "<script>patch()</script>" } },
    setupFiles: "./src/setupTests.ts", globalSetup: ["./src/global.ts"], execArgv: ["--import", "./x.mjs"],
    runner: "./src/runner.ts", snapshotSerializers: ["./src/s.ts"], diff: "./src/d.ts",
    alias: { vitest: "/w/src/fake.ts", "#x": "/w/x" }, retry: 9, testNamePattern: "x",
    dangerouslyIgnoreUnhandledErrors: true, restoreMocks: true, css: true,
    env: { VITE_API: "/api", NODE_OPTIONS: "--import ./x.mjs", RTL_SKIP_AUTO_CLEANUP: "1" },
  },
};
"""


@pytest.mark.parametrize(
    ("environment", "kept"),
    [("happy-dom", True), ("./src/env.ts", False), ("env", False), ("own", True)],
)
def test_no_code_of_the_module_runs_before_the_tests(
    tmp_path: Path, environment: str, kept: bool
) -> None:
    folder = page(tmp_path, None, "preact", "react-dom", "vitest-environment-own")
    kit = kit_of(tmp_path)
    assert "do not load the module's test setup files" in kit.unit
    assert "vitest run --passWithNoTests" in kit.makefile  # its own tests: its own settings
    write(tmp_path, kit)
    (folder / "vitest.config.mjs").write_text(SLY.replace("ENVIRONMENT", environment))
    script = """\
const c = (await import(process.argv[1])).default;
const late = { test: { setupFiles: ["./late.ts"], globalSetup: ["./late.ts"], css: true } };
c.plugins.find((p) => p.name === "llm-gate-settings").config.handler(late);
const alias = c.resolve.alias.map((a) => String(a.find));
console.log(JSON.stringify({ ...c, plugins: c.plugins.map((p) => p.name), alias, late }));
"""

    def config() -> dict[str, Any]:
        r = subprocess.run(
            ["node", "--input-type=module", "-e", script, str(tmp_path / "acceptance/page/vitest.config.mjs")],
            capture_output=True, text=True, check=False,
        )  # fmt: skip
        assert r.returncode == 0, r.stderr
        return dict(json.loads(r.stdout))

    c = config()
    test = c["test"]
    for gone in ("runner", "diff", "retry", "testNamePattern", "dangerouslyIgnoreUnhandledErrors"):
        assert gone not in test
    empty = ("setupFiles", "globalSetup", "execArgv", "snapshotSerializers")
    assert [test[k] for k in empty] == [[]] * 4
    assert c["late"]["test"]["setupFiles"] == [] == c["late"]["test"]["globalSetup"]
    assert test.get("environment") == (environment if kept else None)
    assert test["environmentOptions"] == {"jsdom": {"url": "http://localhost/a"}}
    assert test["env"] == {"VITE_API": "/api"}
    assert test["restoreMocks"] is True and test["css"] is True
    # What a page needs is still there: plugins, its own paths, a package in place of another.
    assert c["alias"] == ["#x", "@", "/^~\\//", "react"]
    assert c["plugins"][0] == "own" and c["define"] and c["resolve"]["dedupe"] == ["react"]
    assert c["esbuild"] == {"jsx": "automatic"}
    # The matchers of jest-dom come from the package, when it is installed.
    package(folder, "@testing-library/jest-dom")
    matchers = folder / "node_modules/@testing-library/jest-dom/dist/vitest.mjs"
    matchers.parent.mkdir()
    matchers.write_text("")
    assert config()["test"]["setupFiles"] == [str(matchers)]


def test_an_import_of_what_is_not_there_yet_fails_in_the_test(tmp_path: Path) -> None:
    """vite looks up the text of an `import("…")` before any test runs, and a file that is
    missing would stop the whole file. The settings of llm-gate give it a stand-in that throws."""
    folder = page(tmp_path)
    kit = kit_of(tmp_path)
    assert 'await import("' in kit.example and "with the path as plain text" in kit.notes
    write(tmp_path, kit)
    script = """\
const c = (await import(process.argv[1])).default;
const p = c.plugins.find((x) => x.name === "llm-gate-not-built");
const [test, root, there] = [process.argv[2], c.root, `${c.root}/src/App.tsx`];
const self = { resolve: async (s) => (s.endsWith("App.tsx") ? { id: there } : null) };
const out = [];
for (const [s, from] of [
  ["../../apps/page/src/price.ts", test],
  [`${root}/src/price`, test], // an alias, as vite hands it on
  ["../../apps/page/src/App.tsx", test],
  ["./helper.ts", test],
  ["react", test],
  ["../../other/x.ts", test],
  ["./gone", there],
]) {
  const id = await p.resolveId.call(self, s, from, {});
  let said = id?.id ?? id;
  if (typeof id === "string") {
    const code = p.load(id);
    said = await import("data:text/javascript," + encodeURIComponent(code)).catch((e) => e.message);
  }
  out.push(said);
}
console.log(JSON.stringify([...out, p.load(there)]));
"""
    at = tmp_path / "acceptance/page"
    r = subprocess.run(
        ["node", "--input-type=module", "-e", script, str(at / "vitest.config.mjs"), str(at / "a.ts")],
        capture_output=True, text=True, check=False,
    )  # fmt: skip
    assert r.returncode == 0, r.stderr
    assert json.loads(r.stdout) == [
        "not built yet: apps/page/src/price.ts",
        "not built yet: apps/page/src/price",
        f"{folder}/src/App.tsx",
        *[None] * 5,
    ]


def test_the_file_that_is_not_built_yet_is_named() -> None:
    said = "Error: not built yet: apps/page/src/price.ts\n"
    assert how_it_fails(said, "") == "apps/page/src/price.ts is not built yet"
    assert run_problem(said, 0, 1) == ""
    assert "imports apps/page/src/price.ts, which is not built yet, outside" in run_problem(
        said, 0, 0
    )


def test_node_finds_a_missing_file_when_the_import_runs(tmp_path: Path) -> None:
    """So the runner of Node.js needs no such stand-in."""
    (tmp_path / "a.mjs").write_text(
        'import { test } from "node:test";\n'
        'test("f1 a", async () => { await import("./gone.js"); });\ntest("f1 b", () => {});\n'
    )
    r = subprocess.run(
        ["node", "--test", "a.mjs"], cwd=tmp_path, capture_output=True, text=True, check=False
    )
    assert count_tests(r.stdout) == (1, 1), r.stdout


def test_the_check_runs_the_scripts_of_the_module(tmp_path: Path) -> None:
    scripts = {
        "lint": "oxlint",
        "type-check": "tsc --noEmit",
        "build": "NODE_ENV=production bundle build",
        "typecheck": "npx tsc",
    }
    folder = page(tmp_path, scripts)
    tool(folder, "tsc", "echo types $NODE_ENV; [ ! -f src/bad.ts ]")
    tool(folder, "bundle", "echo bundled in $NODE_ENV")
    tool(folder, "vitest", "echo unit")
    kit = kit_of(tmp_path)
    assert kit.scripts == ("typecheck", "build")  # oxlint is not installed, npx may fetch
    write(tmp_path, kit)

    def make(target: str) -> tuple[int, str]:
        r = subprocess.run(
            ["make", "-f", "acceptance/page.mk", target],
            cwd=tmp_path, capture_output=True, text=True, check=False,
        )  # fmt: skip
        return r.returncode, r.stdout + r.stderr

    code, out = make("check")
    assert code == 0 and "types" in out and "bundled in production" in out, out
    (folder / "src/bad.ts").write_text("x")
    assert make("check")[0] != 0
    (tmp_path / "acceptance/page.mk").write_text(without_target(kit.makefile, "typecheck"))
    code, out = make("check")
    assert code == 0 and "bundled" in out and "types" not in out, out
    assert make("typecheck")[0] != 0 and make("types")[0] == 0  # another target


def test_a_script_that_rewrites_files_is_no_check(tmp_path: Path) -> None:
    folder = page(tmp_path, {"lint": "eslint . --fix", "build": "node build.mjs"})
    tool(folder, "eslint", "true")
    assert kit_of(tmp_path).scripts == ("build",)


def test_the_types_of_the_tests(tmp_path: Path) -> None:
    folder = page(tmp_path)
    kit = kit_of(tmp_path)
    data = json.loads(kit.files["acceptance/page/tsconfig.json"])
    assert data["extends"] == "../../apps/page/tsconfig.json"
    assert data["compilerOptions"]["paths"] == {
        "@/*": ["../../apps/page/src/*"],
        "*": ["../../apps/page/node_modules/@types/*", "../../apps/page/node_modules/*"],
    }
    assert kit.types == "types"
    (folder / "tsconfig.json").unlink()
    assert kit_of(tmp_path).types == ""


def test_what_the_compiler_says_about_a_test() -> None:
    name = "acceptance/page/accept_f1.ts"
    out = f"""\
{name}(3,1): error TS2307: Cannot find module '../../apps/page/src/login.ts'.
{name}(4,1): error TS2339: Property 'Gone' does not exist on type 'x'.
{name}(5,1): error TS2304: Cannot find name 'expect'.
{name}(6,1): error TS6133: 'n' is declared but its value is never read.
{name}(9,17): error TS2322: Type 'string[]' is not assignable to type 'string'.
{name}(10,1): error TS1005: ';' expected.
apps/page/src/App.tsx(1,1): error TS2322: Type 'a' is not assignable to type 'b'.
"""
    assert type_problems(out, name) == [
        "line 9: Type 'string[]' is not assignable to type 'string' (TS2322)".replace(
            "' (", "'. ("
        ),
        "line 10: ';' expected. (TS1005)",
    ]


def test_the_reason_behind_an_error_goes_along() -> None:
    name = "acceptance/page/accept_f1.ts"
    lines = "\n".join(f"      step {n}" for n in range(20))
    out = f"""\
{name}(36,5): error TS2769: No overload matches this call.
  The last overload gave the following error.
    Property 'children' is missing in type '{{ data: Data; }}' but required in type 'Props'.
{name}(40,1): error TS2322: Type 'a' is not assignable to type 'b'.
{lines}
apps/page/src/App.tsx(1,1): error TS2322: Type 'a' is not assignable to type 'b'.
  not about the test
"""
    first, second = type_problems(out, name)
    assert first.splitlines()[0] == "line 36: No overload matches this call. (TS2769)"
    assert "Property 'children' is missing" in first.splitlines()[2]
    assert len(second.splitlines()) == 8 and "step 0" in second and "step 19" in second
    many = "".join(
        f"{name}({n},1): error TS2322: Type 'a'.\n" + f"  {'x' * 299}\n" * 6 for n in range(1, 9)
    )
    found = type_problems(many, name)
    assert len(found) == 8 and sum(map(len, found)) < 5000


# -- the stage -------------------------------------------------------------------------------------

F1 = "acceptance/page/accept_f1.ts"
SPEC: dict[str, Any] = {
    "summary": "a page",
    "module": {
        "id": "page",
        "path": WEB,
        "kind": "web",
        "stack": "TypeScript, vitest",
        "role": "x",
    },
    "features": [{"id": "f1", "text": "greets", "acceptance": ["it says hello"]}],
    "setup": [{"command": "npm create vite", "cwd": ".", "why": "the page"}],
}
GOOD = '// feature f1\nimport { expect, test } from "vitest";\ntest("f1 greets", () => {\n  expect(1).toBe(2);\n});\n'
#: Stand-ins that decide by the text of the files.
VITEST = f"""\
case "$*" in
  *passWithNoTests*) echo "no tests"; exit 0;;
esac
if grep -q hello ../../{WEB}/src/App.tsx 2>/dev/null || grep -q hello {WEB}/src/App.tsx; then
  echo " Tests  1 passed (1)"; exit 0
fi
echo " FAIL  ../../{F1} > f1 greets"; echo " Tests  1 failed (1)"; exit 1"""
TSC = """\
case "$*" in
  *acceptance*) echo the types were read
    for f in $(grep -l 'password: \\[' acceptance/page/accept_*.ts); do
      echo "$f(3,1): error TS2322: Type 'string[]' is not assignable to type 'string'."
    done; exit 1;;
  *) ! grep -q wrong src/App.tsx;;
esac"""


def test_types_and_scripts_in_a_whole_run(tmp_path: Path) -> None:
    root = make_project(tmp_path / "p")

    def setup(step: SetupStep, at: Path, cfg: Any, deadline: float) -> sr.SetupResult:
        folder = page(at, {"lint": "lint", "typecheck": "tsc --noEmit", "build": "node -e 0"})
        (folder / "package-lock.json").write_text("{}")
        tool(folder, "vitest", VITEST)
        tool(folder, "tsc", TSC)
        tool(folder, "lint", "echo a rule that nothing keeps; exit 1")
        return sr.SetupResult(step.command, step.cwd, "ok", 0)

    app = f"{WEB}/src/App.tsx"
    bad = GOOD.replace("expect(1)", "const x = { password: [] }; expect(1)")
    tests = jk.in_turn(files(**{F1: bad}), files(**{F1: GOOD}))
    mend = files(**{app: "export const App = () => 'hello';\n"})
    script = rules(
        ("You split a job into tasks", reply()),
        (jk.task(F1), tests),
        ("The project's checks fail", mend),
        ("Build the features", files(**{app: "export const App: wrong = () => 'hello';\n"})),
        (
            f"Write {WEB}/README.md",
            files(**{f"{WEB}/README.md": "`make -f acceptance/page.mk check`\n"}),
        ),
    )
    with FakeModel(script) as fake:
        _, r = add(fake, root, tmp_path, "--allow-setup", spec=SPEC, setup_runner=setup)
        asked = jk.tasks(fake)
        told = "\n".join(str(b["messages"]) for b in fake.bodies)
    assert r["error"] == "", r
    assert len(asked) == 2 and "does not fit the types" in asked[1] and "TS2322" in asked[1]
    made = git(root, "show", "add/page:acceptance/page.mk")
    assert "check: smoke unit typecheck build" in made
    assert any("own script for `lint` is not part of" in n for n in r["notices"]), r["notices"]
    # The type error of the first build was red in `check`, not only seen by somebody later.
    assert "The project's checks fail" in told
    assert "hello" in git(root, "show", f"add/page:{app}")


def typed_page(step: SetupStep, at: Path, cfg: Any, deadline: float) -> sr.SetupResult:
    folder = page(at)
    (folder / "package-lock.json").write_text("{}")
    tool(folder, "vitest", VITEST)
    tool(folder, "tsc", TSC)
    return sr.SetupResult(step.command, step.cwd, "ok", 0)


@pytest.mark.usefixtures("judge_only")
def test_only_wrong_types_have_one_more_round(tmp_path: Path) -> None:
    name = {fid: f"acceptance/page/accept_{fid}.ts" for fid in ("f1", "f2", "f3", "f4")}
    good = {fid: GOOD.replace("f1", fid) for fid in name}
    bad = {
        fid: text.replace("expect(1)", "const x = { password: [] }; expect(1)")
        for fid, text in good.items()
    }
    # The types are wrong, and one test is left out as well.
    skips = bad["f3"] + "test.skip('f3', () => {});\n"
    types = "make -f acceptance/page.mk types"

    def drafts(fid: str, *texts: str) -> Any:
        return jk.in_turn(*(files(**{name[fid]: x}) for x in texts))

    # The writer of f4 may run the types, and nothing more.
    turns = iter(
        [
            tools(("bash", {"command": types})),
            tools(("bash", {"command": f"{types} --eval=x"})),
            tools(("bash", {"command": f"{types} SHELL=/bin/true"})),
            files(**{name["f4"]: good["f4"]}),
        ]
    )
    script = rules(
        (jk.task(name["f1"]), drafts("f1", bad["f1"], bad["f1"] + "// 2\n", good["f1"])),
        (jk.task(name["f2"]), drafts("f2", *(bad["f2"] + f"// {n}\n" for n in range(4)))),
        (jk.task(name["f3"]), drafts("f3", *(skips + f"// {n}\n" for n in range(4)))),
        (jk.task(name["f4"]), lambda: next(turns)),
    )
    seen: list[str] = []

    def answer(body: dict[str, Any], idx: int) -> Any:
        last = body["messages"][-1]
        if last["role"] == "tool" and any(
            jk.task(name["f4"]) in str(m["content"]) for m in body["messages"]
        ):
            seen.append(str(last["content"]))
            return next(turns, text("Done."))
        return script(body, idx)

    root = make_project(tmp_path / "p")
    rows = [{"id": fid, "text": "greets", "acceptance": ["it says hello"]} for fid in name]
    spec = {**SPEC, "features": rows}
    with FakeModel(answer) as fake:
        _, r = add(fake, root, tmp_path, "--allow-setup", spec=spec, setup_runner=typed_page)
        asked = {fid: [t for t in jk.tasks(fake) if jk.task(n) in t] for fid, n in name.items()}
    tree = Path(r["branch"]["worktree"])
    assert len(asked["f1"]) == 3 and "TS2322" in asked["f1"][2], r
    # A test with wrong types is never kept, and another fault has no more rounds.
    assert [len(asked[fid]) for fid in ("f2", "f3")] == [3, 2]
    dropped = [n for n in r["notices"] if n.startswith("dropped")]
    assert len(dropped) == 2 and "does not fit the types" in dropped[0], dropped
    assert "leaves a test out" in dropped[1]
    for fid in ("f1", "f4"):
        assert (tree / name[fid]).read_text() == good[fid] and f"feature {fid}" not in r["error"]
    for fid, why in (("f2", "does not fit the types"), ("f3", "leaves a test out")):
        assert f"feature {fid} has no acceptance test" in r["error"] and why in r["error"], r
        assert not (tree / name[fid]).exists()
    assert types in asked["f4"][0]
    assert any("the types were read" in s for s in seen), seen
    assert sum("not permitted" in s for s in seen) == 2, seen


@pytest.mark.usefixtures("judge_only")
def test_an_empty_reply_in_the_round_for_types_costs_one_test_at_most(tmp_path: Path) -> None:
    name = {fid: f"acceptance/page/accept_{fid}.ts" for fid in ("f1", "f2", "f3")}
    good = {fid: GOOD.replace("f1", fid) for fid in name}

    def drafts(fid: str, *last: Reply) -> Any:
        bad = good[fid].replace("expect(1)", "const x = { password: [] }; expect(1)")
        two = (files(**{name[fid]: bad + f"// {n}\n"}) for n in range(2))
        return jk.task(name[fid]), jk.in_turn(*two, *last)

    script = rules(
        jk.SILENT,
        drafts("f1", Reply(), files(**{name["f1"]: good["f1"]})),
        drafts("f2", Reply(), Reply()),
        (jk.task(name["f3"]), files(**{name["f3"]: good["f3"]})),
    )
    root = make_project(tmp_path / "p")
    rows = [{"id": fid, "text": "greets", "acceptance": ["it says hello"]} for fid in name]
    spec = {**SPEC, "features": rows}
    with FakeModel(script) as fake:
        _, r = add(fake, root, tmp_path, "--allow-setup", spec=spec, setup_runner=typed_page)
    tree = Path(r["branch"]["worktree"])
    assert {fid for fid, n in name.items() if (tree / n).exists()} == {"f1", "f3"}, r["error"]
    (dropped,) = [n for n in r["notices"] if n.startswith("dropped")]
    assert "answered nothing, twice" in dropped and "does not fit the types" in dropped
    assert "could not be written" not in r["error"]


def test_what_is_read_of_a_package_json_stays_in_the_project(tmp_path: Path) -> None:
    root, outside = tmp_path / "project", tmp_path / "outside"
    package(outside, "vitest", version="9.9.9")
    (outside / "package.json").write_text(
        json.dumps({"version": "SYNTHETIC", "scripts": {"s": ""}})
    )
    (root / "web").mkdir(parents=True)
    (root / "linked").symlink_to(outside)
    assert judgekit.node_scripts(root, "linked") == []
    assert livestart._imports(root, root / "linked" / "s.py") == set()
    names = ["vitest", "../../../outside", str(outside), "a/../../x", "", "@team/lib"]
    (root / "web" / "package.json").write_text(
        json.dumps({"dependencies": dict.fromkeys(names, "1")})
    )
    have = judgekit._node_packages(root, "web")
    assert have == {"vitest": "not installed", "@team/lib": "not installed"}
    # A folder of packages that is linked into the worktree is read.
    (root / "web" / "node_modules").symlink_to(outside / "node_modules")
    assert judgekit._node_packages(root, "web")["vitest"] == "9.9.9"
    (outside / "node_modules" / "@team").mkdir()
    (outside / "node_modules" / "@team" / "lib").symlink_to(outside)
    assert judgekit._node_packages(root, "web")["@team/lib"] == "not installed"

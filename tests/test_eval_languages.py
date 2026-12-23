# SPDX-License-Identifier: AGPL-3.0-or-later
"""The evaluation harness's Rust, Go and JavaScript/TypeScript runners.

Tiny synthetic repositories without dependencies; tests that need a real
toolchain skip when it (or bubblewrap) is absent. Nothing needs a network."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import pytest

from llm_gate.eval import agent, languages, lock, mine, run, sandbox, score
from llm_gate.eval.repos import RepoSpec, mirror

OWNER = "owner@example.org"
CUTOFF = "2025-06-15T00:00:00+00:00"
MESSAGE = "Add mul(): multiply two whole numbers"


def _rustup_toolchain() -> tuple[str, ...]:
    """A rustup-managed toolchain has to be named in ro_paths, as a user would."""
    if not shutil.which("rustup"):
        return ()
    res = subprocess.run(["rustup", "which", "cargo"], capture_output=True, text=True, check=False)
    return (str(Path(res.stdout.strip()).parent.parent),) if res.returncode == 0 else ()


RO = {"rust": _rustup_toolchain()}


def _spec(lang: str, source: str = "", **kw: Any) -> RepoSpec:
    return RepoSpec(
        id=f"dev:{lang}",
        name=lang,
        source=source,
        ro_paths=RO.get(lang, ()),
        owner_emails=(OWNER,),
        **kw,
    )


def _need(lang: str) -> None:
    if not sandbox.available():
        pytest.skip("bubblewrap not installed")
    if why := languages.BY_NAME[lang].unavailable(_spec(lang)):
        pytest.skip(why)


# -- synthetic projects ------------------------------------------------------------
@dataclass(frozen=True)
class Project:
    lang: str
    base: Mapping[str, str]
    change: Mapping[str, str]
    source: str  # the file the model has to change
    good: str  # a right answer, written another way than the commit's
    f2p: tuple[str, ...]
    p2p: tuple[str, ...] = ()
    hidden: str = "SECRET_CASE"  # in the commit's tests only


RS_LIB = "//! Sums.\n\npub fn add(a: i64, b: i64) -> i64 {\n    a + b\n}\n"
RS_MUL = "\npub fn mul(a: i64, b: i64) -> i64 {\n    a * b\n}\n"
RS_UNIT = """
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adds() {
        assert_eq!(add(2, 3), 5, "}}");
    }
%s}
"""
RS_UNIT_MUL = """
    #[test]
    fn multiplies() {
        assert_eq!(mul(4, 5), 20, "SECRET_CASE");
    }
"""
RUST = Project(
    "rust",
    {
        "Cargo.toml": '[package]\nname = "sums"\nversion = "0.1.0"\nedition = "2021"\n',
        "src/lib.rs": RS_LIB + RS_UNIT % "",
    },
    {
        "src/lib.rs": RS_LIB + RS_MUL + RS_UNIT % RS_UNIT_MUL,
        "tests/api.rs": "#[test]\nfn mul_api() {\n    assert_eq!(sums::mul(2, 2), 4);\n}\n",
    },
    "src/lib.rs",
    RS_LIB + "\npub fn mul(a: i64, b: i64) -> i64 {\n    b * a\n}\n" + RS_UNIT % "",
    (
        "api tests/api.rs::mul_api",
        "sums src/lib.rs::tests::adds",  # the unit tests did not compile before
        "sums src/lib.rs::tests::multiplies",
    ),
)
GO_ADD = "package sums\n\nfunc Add(a, b int) int { return a + b }\n"
GO_TEST = """package sums

import "testing"

func TestAdd(t *testing.T) {
	if Add(2, 3) != 5 {
		t.Fatal("add")
	}
}
"""
GO = Project(
    "go",
    {
        "go.mod": "module example.org/sums\n\ngo 1.21\n",
        "calc/calc.go": GO_ADD,
        "calc/calc_test.go": GO_TEST,
        "other/other.go": "package other\n",
        "other/other_test.go": "package other\n\nthis does not compile\n",
    },
    {
        "calc/calc.go": GO_ADD + "\nfunc Mul(a, b int) int { return a * b }\n",
        "calc/calc_test.go": GO_TEST
        + """
func TestMul(t *testing.T) {
	t.Run("SECRET_CASE", func(t *testing.T) {
		if Mul(4, 5) != 20 {
			t.Fatal("mul")
		}
	})
}
""",
    },
    "calc/calc.go",
    GO_ADD + "\nfunc Mul(a, b int) int { return b * a }\n",
    ("example.org/sums/calc::TestMul", "example.org/sums/calc::TestMul/SECRET_CASE"),
)
JS_TEST = """const test = require('node:test');
const assert = require('node:assert');
const calc = require('../calc.js');
test('adds', () => assert.equal(calc.add(2, 3), 5));
"""
JS_ADD = "exports.add = (a, b) => a + b;\n"
JS = Project(
    "javascript",
    {
        "package.json": '{"name": "sums", "scripts": {"test": "node --test"}}\n',
        "calc.js": JS_ADD,
        "test/calc.test.js": JS_TEST,
    },
    {
        "calc.js": JS_ADD + "exports.mul = (a, b) => a * b;\n",
        "test/calc.test.js": JS_TEST
        + "test('SECRET_CASE', () => assert.equal(calc.mul(4, 5), 20));\n",
    },
    "calc.js",
    JS_ADD + "exports.mul = (a, b) => b * a;\n",
    ("SECRET_CASE",),
    ("adds",),
)
# a TypeScript project's own script may be anything that prints its tests: here TAP
TS_RUNNER = """import { existsSync } from 'node:fs';
const src = await import(existsSync('src/calc.mts') ? './src/calc.mts' : './none.mjs');
const { cases } = await import('./tests/cases.mjs');
let n = 0;
for (const [name, fn] of cases) {
  let ok = false;
  try { ok = fn(src); } catch {}
  console.log(`${ok ? 'ok' : 'not ok'} ${++n} - ${name}`);
}
"""
TS = Project(
    "typescript",
    {
        "package.json": '{"name": "sums", "scripts": {"test": "node runner.mjs"}}\n',
        "runner.mjs": TS_RUNNER,
        "src/calc.mts": "export const add = (a, b) => a + b;\n",
        "tests/cases.mjs": "export const cases = [['adds', (m) => m.add(2, 3) === 5]];\n",
    },
    {
        "src/calc.mts": "export const add = (a, b) => a + b;\n"
        "export const mul = (a, b) => a * b;\n",
        "src/index.mts": "export * from './calc.mts';\n",
        "tests/cases.mjs": "export const cases = [['adds', (m) => m.add(2, 3) === 5],\n"
        "  ['SECRET_CASE', (m) => m.mul(4, 5) === 20]];\n",
    },
    "src/calc.mts",
    "export const add = (a, b) => a + b;\nexport const mul = (a, b) => b * a;\n",
    ("SECRET_CASE",),
    ("adds",),
)
PROJECTS = {p.lang: p for p in (RUST, GO, JS, TS)}
each_project = pytest.mark.parametrize("project", PROJECTS.values(), ids=list(PROJECTS))


def _write(root: Path, files: Mapping[str, str]) -> None:
    for rel, text in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_text(text)


def _commit(repo: Path, files: Mapping[str, str], msg: str, when: str) -> None:
    _write(repo, files)
    who = {f"GIT_{r}_{k}": v for r in ("AUTHOR", "COMMITTER") for k, v in _who(when).items()}
    env = {**os.environ, **who}
    subprocess.run(["git", "-C", str(repo), "add", "-A"], check=True, env=env)
    subprocess.run(["git", "-C", str(repo), "commit", "-qm", msg], check=True, env=env)


def _who(when: str) -> dict[str, str]:
    return {"NAME": "o", "EMAIL": OWNER, "DATE": when}


Built = tuple[RepoSpec, Path, lock.HeldOutLock]


def _build(
    tmp_path: Path,
    project: Project,
    *,
    held_out: bool = False,
    when: str = "2025-06-20T10:00:00+00:00",
    **kw: Any,
) -> Built:
    repo = tmp_path / "src-repo"
    repo.mkdir()
    subprocess.run(["git", "init", "-q", "-b", "main", str(repo)], check=True)
    _commit(repo, project.base, "Start with add", "2025-06-01T10:00:00+00:00")
    _commit(repo, project.change, MESSAGE, when)
    spec = _spec(project.lang, str(repo), **kw)
    lk = lock.build_lock(
        [{"id": spec.id, "class": "own", "confidence": "high"}],
        b"",
        cutoff=CUTOFF,
        held_out={spec.id: "test"} if held_out else {},
    )
    spec = replace(spec, held_out=held_out)
    return spec, mirror(spec, tmp_path / "mirrors"), lk


def _mine(built: Built, tmp_path: Path) -> tuple[list[dict[str, Any]], mine.Drops]:
    spec, mdir, lk = built
    drops = mine.Drops()
    return mine.mine_commits(mdir, spec, lk, tmp_path / "scratch", drops), drops


class FakeGateway(agent.Gateway):
    def __init__(self, script: list[dict[str, Any]]) -> None:
        super().__init__("http://fake", token="")
        self.script = script
        self.bodies: list[dict[str, Any]] = []

    def chat(self, body: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, str]]:
        self.bodies.append(json.loads(json.dumps(body)))
        msg = self.script.pop(0) if self.script else {"content": "done"}
        return {"choices": [{"message": msg}], "usage": {}}, {}


def _call(name: str, args: Mapping[str, Any]) -> dict[str, Any]:
    fn = {"name": name, "arguments": json.dumps(args)}
    return {"content": "", "tool_calls": [{"id": "c", "type": "function", "function": fn}]}


def _run(
    built: Built, tasks: list[dict[str, Any]], tmp_path: Path, script: list[dict[str, Any]]
) -> tuple[dict[str, Any], FakeGateway]:
    spec, _, lk = built
    gw = FakeGateway(script)
    out = run.run_taskset(
        {"name": "t", "sha256": "x", "repos": [spec.to_json()], "tasks": tasks},
        run.RunConfig("gate-code", False, 1, agent.Sampling(), subset="full"),
        mirrors=tmp_path / "mirrors",
        work=tmp_path / "w",
        gw=gw,
        out_dir=tmp_path / "runs",
        lock_id=lk.lock_id,
    )
    result: dict[str, Any] = json.loads(out.read_text())["results"][0]
    return result, gw


# -- with a real toolchain ------------------------------------------------------------
@each_project
def test_commit_is_mined_and_scored_with_the_real_toolchain(
    project: Project, tmp_path: Path
) -> None:
    _need(project.lang)
    built = _build(tmp_path, project)
    tasks, drops = _mine(built, tmp_path)
    assert len(tasks) == 1, drops.to_json()
    t = tasks[0]
    assert (t["language"], t["metric"]) == (project.lang, "tests")
    assert (tuple(t["f2p"]), tuple(t["p2p"])) == (project.f2p, project.p2p)
    assert drops.kept == {project.lang: 1}

    test_file = str(t["run_tests"][0]).partition("::")[0]
    result, gw = _run(
        built,
        tasks,
        tmp_path,
        [
            _call("write_file", {"path": project.source, "content": project.good}),
            _call("run_tests", {"paths": [test_file]}),
            _call("finish", {}),
        ],
    )
    assert result["passed"] is True and result["score"] == 1.0, result
    assert result["style_ok"] is None  # ruff says nothing about these files
    assert project.hidden not in json.dumps(gw.bodies)
    assert "pytest" not in json.dumps(gw.bodies[0]["tools"])

    # doing nothing, and code that does not build, both fail
    for files in ({}, {project.source: "}{ not code"}):
        script = [_call("write_file", {"path": k, "content": v}) for k, v in files.items()]
        result, _ = _run(built, tasks, tmp_path, [*script, _call("finish", {})])
        assert result["passed"] is False and result["score"] == 0.0


@pytest.mark.parametrize(
    ("lang", "files", "selection"),
    [
        (
            "rust",
            {
                **RUST.base,
                "Cargo.toml": RUST.base["Cargo.toml"] + '[dependencies]\nno-such = "1"\n',
            },
            "src/lib.rs",
        ),
        (
            "go",
            {**GO.base, "calc/calc.go": 'package sums\n\nimport _ "example.org/no/such"\n'},
            "calc/calc_test.go",
        ),
        ("javascript", {**JS.base, "calc.js": "require('no-such');\n"}, "test/calc.test.js"),
    ],
    ids=["rust", "go", "javascript"],
)
def test_missing_dependencies_are_named(
    lang: str, files: Mapping[str, str], selection: str, tmp_path: Path
) -> None:
    _need(lang)
    _write(tmp_path, files)
    res = score.run_tests(tmp_path, _spec(lang), [selection], timeout_s=120)
    assert score.PASSED not in res.outcomes.values()
    assert res.problem == "dependencies not available offline", res.tail


def test_prepared_node_modules_are_linked_for_the_run_only(tmp_path: Path) -> None:
    _need("javascript")
    prepared, work = tmp_path / "prepared", tmp_path / "work"
    _write(prepared, {"dep/index.js": "module.exports = 5;\n"})
    _write(work, {**JS.base, "calc.js": "exports.add = () => require('dep');\n"})
    sel = ["test/calc.test.js"]
    spec = _spec("javascript")
    assert score.run_tests(work, spec, sel, timeout_s=60).outcomes["adds"] == score.FAILED
    spec = replace(spec, ro_paths=(str(prepared),), extra={"node_modules": str(prepared)})
    assert score.run_tests(work, spec, sel, timeout_s=60).outcomes == {"adds": score.PASSED}
    assert not (work / "node_modules").is_symlink()


@pytest.mark.parametrize("script", ["exit 0", "echo all good", "node --test"])
def test_npm_success_without_a_named_test_is_no_success(script: str, tmp_path: Path) -> None:
    _need("javascript")
    package = json.dumps({"scripts": {"test": script}})
    _write(tmp_path, {"package.json": package, "test/a.test.js": "// no test here\n"})
    res = score.run_tests(tmp_path, _spec("javascript"), ["test/a.test.js"], timeout_s=60)
    assert res.outcomes == {}
    assert score.verdict(res.outcomes, ["a"], []) == (False, 0.0)


def test_a_timed_out_command_gives_no_outcome(tmp_path: Path) -> None:
    _need("javascript")
    package = json.dumps({"scripts": {"test": "echo 'ok 1 - a'; sleep 60"}})
    _write(tmp_path, {"package.json": package, "a.test.js": ""})
    res = score.run_tests(tmp_path, _spec("javascript"), ["a.test.js"], timeout_s=3)
    assert res.timed_out and res.outcomes == {} and "ok 1 - a" in res.tail


# -- dropping and locking (no toolchain needed) ------------------------------------------
@each_project
def test_missing_toolchain_is_counted_and_never_a_pass(
    project: Project, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = _build(tmp_path, project)
    monkeypatch.setattr(languages, "find_tool", lambda n, s: ("", f"{n} is not installed"))
    tasks, drops = _mine(built, tmp_path)
    tool = {"rust": "cargo", "go": "go"}.get(project.lang, "npm")
    assert tasks == []
    assert drops.to_json()["dropped"] == {project.lang: {f"{tool} is not installed": 1}}

    # a task set mined elsewhere: a clear result, and no model call is spent on it
    spec, mdir, lk = built
    c = next(iter(mine.eval_commits(mdir, spec, lk)))
    task = {
        "id": "commit:x",
        "kind": "commit",
        "repo": spec.name,
        "language": project.lang,
        "commit": c.sha,
        "parent": c.parent,
        "instruction": c.message,
        "test_files": [],
        "run_tests": [project.source],
        "f2p": list(project.f2p),
        "p2p": [],
        "metric": "tests",
    }
    result, gw = _run(built, [task], tmp_path, [])
    assert result["passed"] is False and result["error"] == f"{tool} is not installed"
    assert gw.bodies == []


def test_find_tool_sees_only_what_the_sandbox_sees(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tool = tmp_path / "chain" / "bin" / "cargo"
    _write(tmp_path, {"chain/bin/cargo": "#!/bin/sh\n"})
    tool.chmod(0o755)
    monkeypatch.setattr(languages, "SANDBOX_BIN", (str(tmp_path / "none"),))
    monkeypatch.setenv("PATH", str(tool.parent))
    path, why = languages.find_tool("cargo", RepoSpec("i", "n", ""))
    assert path == "" and "not visible in the sandbox" in why
    named = RepoSpec("i", "n", "", ro_paths=(str(tmp_path / "chain"),))
    assert languages.find_tool("cargo", named) == (str(tool), "")
    monkeypatch.setenv("PATH", "")
    assert languages.find_tool("cargo", RepoSpec("i", "n", "")) == ("", "cargo is not installed")


@pytest.mark.parametrize(
    "scripts", [{}, {"test": 'echo "Error: no test specified" && exit 1'}, {"build": "x"}]
)
def test_project_without_an_npm_test_script_is_dropped(
    scripts: dict[str, str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(languages, "find_tool", lambda n, s: (f"/usr/bin/{n}", ""))
    project = replace(JS, base={**JS.base, "package.json": json.dumps({"scripts": scripts})})
    tasks, drops = _mine(_build(tmp_path, project), tmp_path)
    assert tasks == []
    assert drops.reasons["javascript"] == {"no npm test script in package.json": 1}


@each_project
def test_held_out_repo_locks_other_languages_like_python(project: Project, tmp_path: Path) -> None:
    """Every commit of a held-out repo is eval material and none may be trained on,
    whatever the language; elsewhere only what came after the cut-off is."""
    early = "2025-06-10T10:00:00+00:00"  # before the cut-off
    for held_out in (True, False):
        base = tmp_path / str(held_out)
        base.mkdir()
        spec, mdir, lk = _build(base, project, held_out=held_out, when=early)
        commits = list(mine.eval_commits(mdir, spec, lk))
        assert [c.message for c in commits] == ([MESSAGE] if held_out else [])
        assert all(not lk.allows_training(spec.id, c.time) for c in commits)
        _, drops = _mine((replace(spec, ro_paths=()), mdir, lk), base) if not held_out else ([], 0)
        assert not drops or drops.seen == {}


@pytest.mark.parametrize(
    ("paths", "lang"),
    [
        (["a.go", "tests/test_a.py", "tests/test_b.py"], "go"),
        (["a.py", "web/A.tsx", "web/B.tsx", "tests/test_a.py"], "python"),
        (["web/A.tsx", "web/A.test.tsx", "run.sh"], "typescript"),
        (["a.mjs"], "javascript"),
        (["a.dart"], "dart"),
        (["README"], "other"),
    ],
)
def test_commit_language(paths: list[str], lang: str) -> None:
    assert mine.commit_language(paths) == lang


# -- recognisers --------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("lang", "rel", "is_test", "runnable"),
    [
        ("rust", "tests/api.rs", True, True),
        ("rust", "crates/a/tests/big/main.rs", True, True),
        ("rust", "tests/common/mod.rs", True, False),
        ("rust", "tests/data/x.json", True, False),
        ("rust", "src/parser/tests.rs", True, True),
        ("rust", "src/lib.rs", False, True),
        ("go", "calc/calc_test.go", True, True),
        ("go", "calc/testdata/in.txt", True, False),
        ("go", "calc/calc.go", False, False),
        ("typescript", "src/a.spec.tsx", True, True),
        ("typescript", "src/__snapshots__/a.test.ts.snap", True, False),
        ("javascript", "src/latest.js", False, False),
        ("python", "tests/conftest.py", True, False),
        ("python", "tests/test_a.py", True, True),
    ],
)
def test_test_files_are_recognised(lang: str, rel: str, is_test: bool, runnable: bool) -> None:
    entry = languages.BY_NAME[lang]
    assert (entry.is_test(rel), entry.runnable(rel)) == (is_test, runnable)


def test_rust_split_is_not_fooled_by_literals_and_comments() -> None:
    code = (
        "fn f<'a>(s: &'a str) -> char { /* } /* { */ */ let _ = r#\"}\"{\"#; '}' }\n"
        '// #[cfg(test)] mod no {\nconst S: &str = "#[cfg(test)] mod no { ";\n'
        'mod inner { #[cfg(test)] mod nested { } }\n#[cfg(feature = "test")]\nmod x { }\n'
    )
    tests = (
        "#[cfg(test)]\n#[allow(dead_code)]\nmod tests { fn g() { let _ = ('{', \"}\", '\\''); } }"
    )
    after = "\nfn last() {}\n"
    assert languages.rust_split(code) == (code, "")
    assert languages.rust_split(code + tests + after) == (code + after, tests)
    assert languages.rust_split("#[cfg(test)]\nmod tests;\n") == ("\n", "#[cfg(test)]\nmod tests;")
    new = "fn other() {}\n#[cfg(test)]\nmod t2 { }\n"
    spliced = languages.splice_tests(languages.RUST, code + tests, new)
    assert languages.rust_split(spliced)[1] == "#[cfg(test)]\nmod t2 { }"
    assert "fn other" not in spliced and "mod tests" not in spliced and "fn f<'a>" in spliced


def test_test_only_rust_change_is_no_code_change(tmp_path: Path) -> None:
    project = replace(RUST, change={"src/lib.rs": RS_LIB + RS_UNIT % "    // more\n"})
    tasks, drops = _mine(_build(tmp_path, project), tmp_path)
    assert tasks == [] and drops.reasons["rust"] == {"no code change": 1}


def test_go_selects_the_changed_tests() -> None:
    text = "func TestMain(m *testing.M) {\n}\nfunc TestA(t *testing.T) {}\nfunc TestB(t *testing.T) {\n\tx()\n}\n"
    found = languages.GO.tests_in("a_test.go", text)
    assert [n for n, _ in found] == ["TestA", "TestB"] and found[1][1].endswith("x()\n}")


def _js(text: str, cwd: str = "") -> dict[str, str]:
    return languages.JAVASCRIPT.read(languages.Command(cwd, ()), text, "").outcomes


def test_js_reporters() -> None:
    p, f, s = score.PASSED, score.FAILED, score.SKIPPED
    node = "✔ adds (0.61ms)\n✖ bad (0.6ms)\n﹣ sk (0.07ms) # SKIP\n▶ grp\n  ✔ inner (0.1ms)\n"
    node += "✔ test/empty.test.js (36ms)\nℹ tests 5\n✖ failing tests:\n\n✖ bad (0.6ms)\n"
    assert _js(node) == {"adds": p, "bad": f, "sk": s, "inner": p}
    assert _js("ok 1 - a\nnot ok 2 - b\nok 3 - c # SKIP later\n1..3\nok then\n") == {
        "a": p,
        "b": f,
        "c": s,
    }
    jest = "\x1b[32mPASS\x1b[0m src/a.test.ts (5.1 s)\nFAIL src/b.test.ts\n  ✓ x (2 ms)\n  ✕ y\n"
    assert _js(jest) == {"src/a.test.ts": p, "src/b.test.ts": f, "x": p, "y": f}
    vitest = " ✓ src/a.test.ts (3 tests) 5ms\n ✓ src/none.test.ts (0 tests) 1ms\n"
    assert _js(vitest) == {"src/a.test.ts": p}
    # equal names count: which of them ran first does not matter
    assert _js("✖ same\n✔ same\n") == _js("✔ same\n✖ same\n") == {"same": p, "same #2": f}
    assert _js("✔ a\n", "web") == {"web::a": p}


def test_rust_and_go_output() -> None:
    rust = (
        "     Running unittests src/lib.rs (target/debug/deps/sums-0123456789abcdef)\n"
        "running 2 tests\ntest tests::a ... ok\ntest tests::b ... FAILED\n"
        "     Running tests/api.rs (target/debug/deps/api-0123456789abcdef)\n"
        "test a ... ignored, slow\ntest result: ok. 0 passed\n"
    )
    assert languages.RUST.read(languages.Command("", ()), rust, "").outcomes == {
        "sums src/lib.rs::tests::a": score.PASSED,
        "sums src/lib.rs::tests::b": score.FAILED,
        "api tests/api.rs::a": score.SKIPPED,
    }
    go = (
        '{"Action":"output","Package":"m/a","Output":"hello\\n"}\nnot json\n'
        '{"Action":"pass","Package":"m/a","Test":"TestX"}\n{"Action":"pass","Package":"m/none"}\n'
    )
    reading = languages.GO.read(languages.Command("", ()), go, "")
    assert reading.outcomes == {"m/a::TestX": score.PASSED}
    assert reading.text == "hello\nnot json\n"

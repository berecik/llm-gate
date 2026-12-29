# SPDX-License-Identifier: AGPL-3.0-or-later
"""``llm-gate new`` below the agents: the specification, the setup commands
(approval, policy, sandbox, what they leave behind) and the privacy registry."""

from __future__ import annotations

import json
import re
import time
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest
from test_cascade import _env  # noqa: F401 — an autouse fixture

from llm_gate.agent import privacy_registry as reg
from llm_gate.agent import setup_macos as mac
from llm_gate.agent import setup_run as sr
from llm_gate.agent.cascade import CascadeConfig, classify_project, cloud_allowed
from llm_gate.agent.settings import agent_config
from llm_gate.agent.spec import ProjectSpec, SetupStep, SpecError, load_spec, missing, parse_spec
from llm_gate.eval import sandbox

FIXTURES = Path(__file__).parent / "fixtures" / "new"
BASE: dict[str, Any] = agent_config()["permissions"]


# -- the specification -------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["cli-tool", "todo-api"])
def test_fixture_specs_are_complete_and_survive_a_round_trip(name: str) -> None:
    spec = load_spec((FIXTURES / f"{name}.yaml").read_text())
    assert missing(spec) == []
    assert load_spec(spec.to_yaml()) == spec


def _svc(**kw: Any) -> dict[str, Any]:
    return {"id": "api", "path": "api", "stack": "s", "role": "r", **kw}


@pytest.mark.parametrize(
    ("patch", "message"),
    [
        ({"services": [_svc(path="../x")]}, "inside the project"),
        ({"services": [_svc(path="/etc")]}, "inside the project"),
        ({"services": [_svc(path=".git/hooks")]}, "may not be in"),
        ({"services": [_svc(), _svc(path="b")]}, "not unique"),
        ({"services": [_svc(), _svc(id="b")]}, "same path"),
        ({"services": [_svc(depends_on=["nope"])]}, "unknown service"),
        ({"contracts": [{"path": "c.yaml", "provider": "nope"}]}, "unknown service"),
        ({"contracts": [{"path": "acceptance/*"}]}, "plain path"),
        ({"setup": [{"command": "a\nb"}]}, "one line"),
        ({"setup": [{"command": "ls \x1b[2K"}]}, "one line"),
        ({"setup": [{"command": "ls", "cwd": "../x"}]}, "inside the project"),
        ({"conventions": [{"text": "```x```", "source": "a"}]}, "not code"),
        ({"conventions": [{"text": "x" * 300, "source": "a"}]}, "too long"),
        ({"privacy": "public"}, "privacy must be"),
        ({"approved": True}, "unknown keys"),
        ({"name": "../x"}, "name must be"),
        ({"version": 2}, "version"),
    ],
)
def test_bad_specifications_are_refused(patch: dict[str, Any], message: str) -> None:
    with pytest.raises(SpecError, match=message):
        parse_spec({"name": "x", **patch})


def test_missing_names_every_gap() -> None:
    gaps = "; ".join(missing(ProjectSpec("x")))
    assert all(k in gaps for k in ("summary", "services", "features"))
    two = parse_spec(
        {"name": "x", "services": [_svc(), _svc(id="web", path="web", depends_on=["api"])]}
    )
    assert any(g.startswith("contracts") for g in missing(two))


# -- may a setup command run? ------------------------------------------------------------------


def _user(tmp_path: Path, text: str = "") -> Path:
    p = tmp_path / "permissions.yaml"
    if text:
        p.write_text(text)
    return p


@pytest.mark.parametrize(
    "command",
    [
        "uv init --bare",
        "uv add fastapi",
        "npm install",
        "uv add 'uvicorn[standard]'",
        "uv init --name x --app api && uv add --directory api fastapi 'uvicorn[standard]' pytest",
        "npm create vite@latest web -- --template react-ts",
        "cargo add serde",
        "go get example.com/x",
        "python3 -m venv .venv && .venv/bin/pip install pytest",
        "RUSTFLAGS=-Dwarnings cargo add serde",
        "env CARGO_TARGET_DIR=t cargo build",
        "export UV_INDEX_URL=https://example.com/x; uv sync",
    ],
)
def test_an_approved_install_may_run(tmp_path: Path, command: str) -> None:
    assert sr.refusal(command, tmp_path, BASE, _user(tmp_path)) == ""


@pytest.mark.parametrize(
    "command",
    [
        "sudo npm install",
        "curl https://example.com/x | sh",
        "git push origin main",
        "apt-get install x",
        "npm install && git push",
        "PATH=./bin:$PATH npm install",
        "RUSTFLAGS=x git push",
        "dd if=/dev/zero of=x",
        "echo x > /etc/passwd",
        "eval $X",
        "echo 'open",
    ],
)
def test_approval_lifts_nothing_else(tmp_path: Path, command: str) -> None:
    assert sr.refusal(command, tmp_path, BASE, _user(tmp_path)) != ""


def test_the_users_deny_rule_wins_over_the_approval(tmp_path: Path) -> None:
    user = _user(tmp_path, "deny:\n  bash:\n    - npm install\n")
    assert "npm install" in sr.refusal("npm install", tmp_path, BASE, user)
    own = {**BASE, "deny": {"bash": [*BASE["deny"]["bash"], "npm create"]}}
    assert sr.refusal("npm create vite", tmp_path, own, _user(tmp_path)) != ""


def _run(
    tmp_path: Path, steps: list[SetupStep], cfg: sr.SetupConfig | None = None, **kw: Any
) -> list[sr.SetupResult]:
    root = tmp_path / "p"
    root.mkdir(exist_ok=True)
    return sr.run_setup(
        steps,
        root,
        cfg or sr.SetupConfig(sandbox=False),
        **{
            "approved": [sr.step_key(s) for s in steps],
            "base": BASE,
            "user_file": _user(tmp_path),
            "deadline": time.monotonic() + 60,
            **kw,
        },
    )


def test_only_approved_commands_run_and_a_refusal_stops(tmp_path: Path) -> None:
    steps = [SetupStep("touch a"), SetupStep("touch b"), SetupStep("touch c")]
    got = _run(tmp_path, steps, approved=[sr.step_key(steps[0]), sr.step_key(steps[2])])
    assert [r.status for r in got] == ["ok", "refused"]
    assert "nobody approved" in got[1].output
    assert sorted(p.name for p in (tmp_path / "p").iterdir()) == ["a"]


def test_a_denied_command_stops_the_setup(tmp_path: Path) -> None:
    user = _user(tmp_path, "deny:\n  bash:\n    - touch b\n")
    got = _run(tmp_path, [SetupStep("touch b"), SetupStep("touch c")], user_file=user)
    assert [r.status for r in got] == ["refused"] and not list((tmp_path / "p").iterdir())


def test_failure_timeout_and_done(tmp_path: Path) -> None:
    done: list[str] = []
    steps = [SetupStep("touch ok", "api"), SetupStep("ls nope")]
    got = _run(tmp_path, steps, done=lambda s: done.append(s.command))
    assert [r.status for r in got] == ["ok", "failed"] and done == ["touch ok"]
    assert (tmp_path / "p" / "api" / "ok").exists() and got[1].exit_code
    slow = _run(tmp_path, [SetupStep("sleep 20")], sr.SetupConfig(timeout_s=1, sandbox=False))
    assert slow[0].status == "timeout" and slow[0].seconds < 10


def test_a_folder_link_cannot_lead_outside(tmp_path: Path) -> None:
    (tmp_path / "out").mkdir()
    (tmp_path / "p").mkdir()
    (tmp_path / "p" / "link").symlink_to(tmp_path / "out")
    assert _run(tmp_path, [SetupStep("touch x", "link")])[0].status == "refused"


def test_without_bubblewrap_nothing_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sandbox, "available", lambda: False)
    got = _run(tmp_path, [SetupStep("touch a")], sr.SetupConfig())
    assert got[0].status == "refused" and "new.setup.sandbox: false" in got[0].output
    assert _run(tmp_path, [SetupStep("touch a")])[0].status == "ok"


def test_the_sandbox_sees_the_project_and_the_package_cache(tmp_path: Path) -> None:
    root, tool = tmp_path / "p", tmp_path / "tool"
    for d in (root / ".git", root / ".llm-gate", root / "api", tool / "bin"):
        d.mkdir(parents=True)
    argv = sr.sandbox_argv(root, root / "api", "true", sr.SetupConfig(tool_dirs=[str(tool)]))
    opts = argv[: argv.index("--")]
    pairs = list(pairwise(opts))
    writable = {b for a, b in pairs if a == "--bind"}
    readonly = {b for a, b in pairs if a in ("--ro-bind", "--ro-bind-try")}
    assert writable == {str(root), str(sr.cache_dir().resolve())}
    assert {str(root / ".git"), str(root / ".llm-gate"), str(tool)} <= readonly
    assert str(Path.home()) not in writable | readonly
    env = {opts[i + 1]: opts[i + 2] for i, a in enumerate(opts) if a == "--setenv"}
    assert env["PIP_NO_INDEX"] == "0" and env["CARGO_NET_OFFLINE"] == "false"
    assert env["PATH"].startswith(str(tool / "bin"))
    assert not any("TOKEN" in k for k in env)


@pytest.mark.skipif(not sandbox.available(), reason="bubblewrap is not installed")
def test_a_command_in_the_sandbox_cannot_leave_a_git_hook(tmp_path: Path) -> None:
    root = tmp_path / "p"
    (root / ".git" / "hooks").mkdir(parents=True)
    steps = [SetupStep("touch made"), SetupStep("touch .git/hooks/pre-commit")]
    # The second is refused by the policy already; look at the sandbox alone.
    got = [sr.run_step(s, root, sr.SetupConfig(), time.monotonic() + 30) for s in steps]
    assert [r.status for r in got] == ["ok", "failed"], got
    assert (root / "made").exists() and not list((root / ".git" / "hooks").iterdir())


# -- the macOS sandbox: what is written, not that macOS obeys it ---------------------------------


def _mac_params(argv: list[str]) -> dict[str, str]:
    return dict(argv[i + 1].split("=", 1) for i, a in enumerate(argv) if a == "-D")


def test_the_macos_profile_is_well_formed_and_ordered() -> None:
    text = mac.profile(1, 2)
    depth = 0
    for ch in text:
        depth += {"(": 1, ")": -1}.get(ch, 0)
        assert depth >= 0
    assert depth == 0 and text.startswith("(version 1)\n(deny default)\n")
    order = [
        "(allow file-read* file-map-executable)",
        "(deny file-read* ",
        '(allow file-read* (subpath (param "PROJECT"))',
        '(allow file-write* (subpath (param "PROJECT")) (subpath (param "CACHE")))',
        '(deny file-write* (subpath (param "GIT")) (subpath (param "RULES")))',
        '(deny file-write-unlink (literal (param "PROJECT"))',
    ]
    at = [text.index(rule) for rule in order]
    assert at == sorted(at)  # the last matching rule wins
    # Nothing else may be written but the two null devices.
    writes = [ln for ln in text.splitlines() if ln.startswith("(allow file-write")]
    assert len(writes) == 2 and '"/dev/null"' in writes[1]
    assert "(allow default)" not in text and "SecurityServer" not in text
    assert '(allow network-outbound (remote ip "*:*"))' in text and "unix-socket" not in text


def test_the_macos_command_line(tmp_path: Path) -> None:
    root, cache = tmp_path / 'a "b) c', tmp_path / "cache"
    tool = tmp_path / "tool"
    tool.mkdir()
    args = mac.argv(root, cache, cache / "t", "uv init", ro=[tool], env={"CI": "1"}, home=tmp_path)
    assert args[:2] == [mac.SANDBOX_EXEC, "-p"] and args[-3:] == ["/bin/bash", "-c", "uv init"]
    text, params = args[2], _mac_params(args)
    assert 'a "b) c' not in text  # paths are parameters, so none can change the profile
    assert set(re.findall(r'\(param "(\w+)"\)', text)) == set(params)
    assert params["PROJECT"] == str(root) and params["GIT"] == str(root / ".git")
    assert params["RULES"] == str(root / ".llm-gate") and params["RO_0"] == str(tool)
    assert "/" in params.values() and str(tmp_path) in params.values()  # the folders above
    env = args[args.index("/usr/bin/env") + 1 : -3]
    assert env[0] == "-i" and {"CI=1", f"HOME={cache / 't'}", f"TMPDIR={cache / 't'}"} <= set(env)


def test_macos_uses_its_own_backend(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(sandbox, "available", lambda: False)
    monkeypatch.setattr(mac, "available", lambda: True)
    assert sr.sandbox_backend() == "sandbox-exec" and sr.sandbox_problem(sr.SetupConfig()) == ""
    assert "/opt/homebrew/bin" in sr.SetupConfig().path()
    seen: list[list[str]] = []

    def execute(step: SetupStep, cwd: Path, argv: list[str], *_: Any) -> sr.SetupResult:
        seen.append(argv)
        home = next(Path(a[5:]) for a in argv if a.startswith("HOME="))
        assert home.is_dir() and home.parent == sr.cache_dir().resolve()
        return sr.SetupResult(step.command, step.cwd, "ok", 0)

    monkeypatch.setattr(sr, "_execute", execute)
    assert _run(tmp_path, [SetupStep("touch a")], sr.SetupConfig())[0].status == "ok"
    assert seen[0][0] == mac.SANDBOX_EXEC and "PIP_NO_INDEX=0" in seen[0]
    assert not list(sr.cache_dir().glob("tmp-*"))
    monkeypatch.setattr(sandbox, "available", lambda: True)
    assert sr.sandbox_backend() == "bwrap"  # bubblewrap goes first


def test_missing_programs(tmp_path: Path) -> None:
    steps = [SetupStep("cd x && no-such-tool-1 init"), SetupStep("ls"), SetupStep("./own.sh")]
    assert sr.missing_programs(steps, sr.SetupConfig(sandbox=False)) == ["no-such-tool-1"]


# -- what setup leaves behind ------------------------------------------------------------------


def test_nested_repositories_are_dropped(tmp_path: Path) -> None:
    for d in (".git", "web/.git", "web/node_modules/x/.git"):
        (tmp_path / d).mkdir(parents=True)
    assert sr.drop_nested_repos(tmp_path) == ["web"]
    assert (tmp_path / ".git").exists() and not (tmp_path / "web" / ".git").exists()


def test_dependencies_that_point_back_at_the_sources(tmp_path: Path) -> None:
    site = tmp_path / "api" / ".venv" / "lib" / "python3.12" / "site-packages"
    modules = tmp_path / "web" / "node_modules"
    (modules / "ok").mkdir(parents=True)
    site.mkdir(parents=True)
    linked = sr.dependency_dirs(tmp_path)
    assert linked == ["api/.venv", "web/node_modules"]
    assert sr.stale_sources(tmp_path, linked) == []
    (site / "_api.pth").write_text(f"{tmp_path}/api/src\n")
    (modules / "shared").symlink_to(tmp_path / "web")
    stale = sr.stale_sources(tmp_path, linked)
    assert len(stale) == 2 and stale[0].endswith("_api.pth") and stale[1].endswith("shared")


# -- the privacy registry ----------------------------------------------------------------------


def _manifest(tmp_path: Path, path: Path, **row: Any) -> str:
    p = tmp_path / "manifest.jsonl"
    p.write_text(json.dumps({"id": "x", "path": str(path), "origin": "own", **row}))
    return str(p)


@pytest.mark.parametrize(
    ("manifest", "entry", "confirmed", "expected"),
    [
        # in no manifest: "unknown" may reach the cloud, so a local entry counts
        (None, "private", False, "private"),
        (None, "client", True, "client"),
        (None, "shareable", True, "shareable"),
        (None, "shareable", False, "unknown"),
        # more local than the manifest: always; less local: only confirmed
        ({"rag": "yes"}, "private", False, "private"),
        ({"rag": "private"}, "shareable", False, "private"),
        ({"rag": "private"}, "shareable", True, "shareable"),
        ({"origin": "client"}, "shareable", False, "client"),
    ],
)
def test_registry_against_the_manifest(
    tmp_path: Path, manifest: dict[str, Any] | None, entry: str, confirmed: bool, expected: str
) -> None:
    proj = tmp_path / "work" / "p"
    proj.mkdir(parents=True)
    path = _manifest(tmp_path, tmp_path / "work", **manifest) if manifest else ""
    cfg = CascadeConfig(privacy_manifest=path or str(tmp_path / "none.jsonl"))
    reg.record(proj, entry, confirmed=confirmed)
    assert classify_project(proj, cfg)[0] == expected


def test_configuration_wins_over_the_registry(tmp_path: Path) -> None:
    proj = tmp_path / "p"
    cfg = CascadeConfig(privacy_manifest=str(tmp_path / "none.jsonl"))
    for confirmed in (True, False):
        reg.record(proj, "private", confirmed=confirmed)
        cfg.privacy_projects = {str(proj): "shareable"}
        assert classify_project(proj, cfg)[0] == "shareable"
    reg.record(proj, "shareable", confirmed=True)
    cfg.privacy_projects = {str(tmp_path): "client"}
    assert classify_project(proj, cfg)[0] == "client"


def test_registry_reach(tmp_path: Path) -> None:
    """A local class covers what is inside; the person's cloud class only the
    project itself, and not a manifest entry that is deeper."""
    proj = tmp_path / "work" / "p"
    cfg = CascadeConfig(privacy_manifest=_manifest(tmp_path, tmp_path / "work", rag="private"))
    reg.record(proj, "shareable", confirmed=True)
    assert classify_project(proj, cfg)[0] == "shareable"
    assert classify_project(proj / "sub", cfg)[0] == "private"
    none = CascadeConfig(privacy_manifest=str(tmp_path / "none.jsonl"))
    reg.record(proj, "private", confirmed=True)  # the last entry counts
    assert classify_project(proj / "sub", none)[0] == "private"
    assert classify_project(tmp_path / "work", none)[0] == "unknown"


def test_an_unreadable_registry_fails_closed(tmp_path: Path) -> None:
    cfg = CascadeConfig(privacy_manifest=str(tmp_path / "none.jsonl"))
    reg.record(tmp_path / "p", "private", confirmed=True)
    assert reg.registry_path().stat().st_mode & 0o777 == 0o600
    with reg.registry_path().open("a") as f:
        f.write("{broken\n")
    cls, why = classify_project(tmp_path / "elsewhere", cfg)
    assert cls == "private" and "cannot be read" in why and not cloud_allowed(cls, cfg)


def test_no_registry_changes_nothing(tmp_path: Path) -> None:
    cfg = CascadeConfig(privacy_manifest=str(tmp_path / "none.jsonl"))
    assert classify_project(tmp_path, cfg) == ("unknown", "in no manifest")
    assert not reg.registry_path().exists()


# -- the class in the project's own file ---------------------------------------------------------


def _file(proj: Path, content: str) -> Path:
    (proj / ".llm-gate").mkdir(parents=True, exist_ok=True)
    (proj / ".llm-gate" / "project.yaml").write_text(content)
    return proj


def _no_manifest(tmp_path: Path, **kw: Any) -> CascadeConfig:
    return CascadeConfig(privacy_manifest=str(tmp_path / "none.jsonl"), **kw)


@pytest.mark.parametrize("cls", ["private", "client"])
def test_a_moved_local_project_stays_local(tmp_path: Path, cls: str) -> None:
    cfg = _no_manifest(tmp_path)
    proj = _file(tmp_path / "old", f"privacy: {cls}\n")
    reg.record(proj, cls, confirmed=True)
    moved = proj.rename(tmp_path / "new")
    (moved / "api").mkdir()
    for p in (moved, moved / "api"):
        got, why = classify_project(p, cfg)
        assert got == cls and why.endswith("project.yaml")


def test_a_cloud_class_in_the_file_grants_nothing(tmp_path: Path) -> None:
    proj = _file(tmp_path / "work" / "p", "privacy: shareable\n")
    assert classify_project(proj, _no_manifest(tmp_path)) == ("unknown", "in no manifest")
    listed = CascadeConfig(privacy_manifest=_manifest(tmp_path, proj, rag="private"))
    assert classify_project(proj, listed)[0] == "private"
    reg.record(proj, "shareable", confirmed=True)
    assert classify_project(proj, listed)[0] == "shareable"
    _file(tmp_path / "work", "privacy: private\n")  # a project around it
    assert classify_project(proj, listed)[0] == "private"


def test_a_local_file_holds_over_manifest_and_registry(tmp_path: Path) -> None:
    proj = _file(tmp_path / "p", "privacy: private\n")
    cfg = CascadeConfig(privacy_manifest=_manifest(tmp_path, proj, rag="yes"))
    assert classify_project(proj, cfg)[0] == "private"
    reg.record(proj, "shareable", confirmed=True)
    assert classify_project(proj, cfg)[0] == "private"


@pytest.mark.parametrize(
    "content", ["", "privacy: [", "- a", "name: x", "privacy: public", "privacy: [private]", "\x00"]
)
def test_a_malformed_file_is_private(tmp_path: Path, content: str) -> None:
    proj = _file(tmp_path / "p", content)
    reg.record(proj, "shareable", confirmed=True)
    assert classify_project(proj, _no_manifest(tmp_path))[0] == "private"


def test_an_unreadable_file_is_private(tmp_path: Path) -> None:
    (tmp_path / "a" / ".llm-gate" / "project.yaml").mkdir(parents=True)
    (tmp_path / "b" / ".llm-gate").mkdir(parents=True)
    (tmp_path / "b" / ".llm-gate" / "project.yaml").symlink_to(tmp_path / "gone")
    (_file(tmp_path / "c", "") / ".llm-gate" / "project.yaml").write_bytes(b"\xff\xfe")
    for n in "abc":
        assert classify_project(tmp_path / n, _no_manifest(tmp_path))[0] == "private"


def test_the_configuration_wins_over_the_file(tmp_path: Path) -> None:
    for content, cls in (("privacy: private", "shareable"), ("privacy: [", "own"), ("", "client")):
        proj = _file(tmp_path / "p", content)
        cfg = _no_manifest(tmp_path, privacy_projects={str(proj): cls})
        assert classify_project(proj, cfg)[0] == cls

# SPDX-License-Identifier: AGPL-3.0-or-later
"""``new.setup.writable_dirs``: which folders are refused, what both sandboxes make of the
others, the line under a failed command, and what is said about Flutter beforehand."""

from __future__ import annotations

import os
import time
from itertools import pairwise
from pathlib import Path
from typing import Any

import pytest
from test_cascade import _env  # noqa: F401 — an autouse fixture

from llm_gate.agent import setup_macos as mac
from llm_gate.agent import setup_run as sr
from llm_gate.agent import setup_writable as sw
from llm_gate.agent import toolchain
from llm_gate.agent.settings import agent_config
from llm_gate.agent.spec import SetupStep
from llm_gate.eval import sandbox


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    h = tmp_path / "home"
    h.mkdir()
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.delenv("XDG_CONFIG_HOME", raising=False)
    # Not every temporary folder is proposed for writing; here it holds the "SDK".
    monkeypatch.setattr(sw, "_COMMON", ("/proc", "/dev"))
    return h


def _sdk(home: Path) -> Path:
    sdk = home / "sdk" / "flutter"
    for d in ("bin/cache", "bin/internal"):
        (sdk / d).mkdir(parents=True)
    tool = sdk / "bin" / "flutter"
    tool.write_text('#!/bin/sh\necho x > "$(dirname "$0")/cache/engine.stamp"\n')
    tool.chmod(0o755)
    return sdk


def _load(*dirs: str) -> sr.SetupConfig:
    return sr.SetupConfig.from_config({"writable_dirs": list(dirs)})


# -- the setting -------------------------------------------------------------------------------


def test_the_default_opens_nothing() -> None:
    assert agent_config()["new"]["setup"]["writable_dirs"] == []
    assert sr.SetupConfig.from_config({}).writable() == []


def test_a_folder_is_expanded_and_links_are_followed(home: Path) -> None:
    sdk = _sdk(home)
    (home / "link").symlink_to(sdk)
    cfg = _load("~/sdk/flutter/bin/cache", "~/link/bin/cache")
    assert cfg.writable() == [(sdk / "bin" / "cache").resolve()] and cfg.notices() == []


@pytest.mark.parametrize(
    "name",
    ["/", "~", "~/..", "~/.ssh", "~/.gnupg/x", "~/.config", "~/.aws", "~/Library", "~/repo/.git"]
    + ["~/to-ssh", "~/to-home", "~/keys", "~/keys/deep", "{state}", "{state}/agent", "{above}"],
)
def test_places_that_are_never_opened(home: Path, tmp_path: Path, name: str) -> None:
    for d in (".gnupg/x", ".config", ".aws", "Library/Keychains", "repo/.git", "keys/deep"):
        (home / d).mkdir(parents=True)
    (home / ".ssh").symlink_to(home / "keys")  # the store itself is a link
    (home / "to-ssh").symlink_to(home / ".ssh")
    (home / "to-home").symlink_to(home)
    (tmp_path / "state" / "agent").mkdir(parents=True)
    with pytest.raises(ValueError, match=r"new\.setup\.writable_dirs: "):
        _load(name.format(state=tmp_path / "state", above=tmp_path))


def test_the_configuration_of_llm_gate_is_never_opened(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (home / "site" / "conf").mkdir(parents=True)
    (home / "rules").mkdir()
    monkeypatch.setenv("LLM_GATE_CONFIG_ROOT", str(home / "site" / "conf"))
    monkeypatch.setenv("LLM_GATE_PERMISSIONS", str(home / "rules" / "own.yaml"))
    for name in ("~/site", "~/site/conf", "~/rules", str(sr.PACKAGE_DEFAULTS)):
        with pytest.raises(ValueError, match="its state or its configuration"):
            _load(name)


@pytest.mark.parametrize("value", ["~/sdk", {"a": 1}, [1], ["sdk/cache"], [""]])
def test_a_malformed_setting_is_an_error(home: Path, value: Any) -> None:
    with pytest.raises(ValueError, match="writable_dirs"):
        sr.SetupConfig.from_config({"writable_dirs": value})


def test_a_folder_that_is_not_there_is_a_notice(home: Path) -> None:
    (home / "file").write_text("x")
    cfg = _load("~/none", "~/file")
    assert cfg.writable() == [] and len(cfg.notices()) == 2
    assert "~/none is not a folder on this machine" in cfg.notices()[0]


def test_the_project_is_refused_when_it_is_known(home: Path) -> None:
    root = home / "work" / "p"
    (root / "api").mkdir(parents=True)
    for name in ("~/work", "~/work/p", "~/work/p/api"):
        cfg = _load(name)
        assert "the project" in cfg.writable_problem(root)
        got = sr.run_step(SetupStep("touch made"), root, cfg, time.monotonic() + 30)
        assert got.status == "refused" and not (root / "made").exists()


# -- both sandboxes ----------------------------------------------------------------------------


def test_bubblewrap_binds_it_for_writing(home: Path) -> None:
    sdk, root = _sdk(home), home / "p"
    (root / ".git").mkdir(parents=True)
    (home / "link").symlink_to(sdk)
    cfg = _load("~/sdk/flutter/bin/cache")
    cfg.tool_dirs = ["~/link"]
    argv = sr.sandbox_argv(root, root, "true", cfg)
    opts = argv[: argv.index("--")]
    binds = [opts[i + 2] for i, a in enumerate(opts) if a == "--bind"]
    cache = sdk / "bin" / "cache"
    # Also under the name that PATH has.
    assert {str(cache), str(home / "link" / "bin" / "cache")} <= set(binds)
    assert set(binds) - {str(cache), str(home / "link" / "bin" / "cache")} == {
        str(root),
        str(sr.cache_dir().resolve()),
    }
    at = list(pairwise(opts))
    assert at.index(("--ro-bind", str(sdk))) < at.index(("--bind", str(cache)))  # the last wins


@pytest.mark.skipif(not sandbox.available(), reason="bubblewrap is not installed")
@pytest.mark.parametrize("tool", ["~/sdk/flutter", "~/link"])
def test_a_tool_writes_into_its_own_folder_only_when_it_is_open(home: Path, tool: str) -> None:
    sdk, root = _sdk(home), home / "p"
    root.mkdir()
    (home / "link").symlink_to(sdk)
    cfg = sr.SetupConfig(tool_dirs=[tool])
    step = SetupStep("flutter")
    got = sr.run_step(step, root, cfg, time.monotonic() + 30)
    assert got.status == "failed", got
    last = got.output.splitlines()[-1]
    assert str(sdk / "bin" / "cache") in last and sw.SETTING in last
    cfg.writable_dirs = ["~/sdk/flutter/bin/cache"]
    got = sr.run_step(step, root, cfg, time.monotonic() + 30)
    assert got.status == "ok" and (sdk / "bin" / "cache" / "engine.stamp").exists(), got
    got = sr.run_step(SetupStep(f"touch {sdk}/bin/x"), root, cfg, time.monotonic() + 30)
    assert got.status == "failed"


def test_the_macos_profile_opens_it(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    text = mac.profile(1, 2, 1)
    assert (
        '(allow file-write* (subpath (param "PROJECT")) (subpath (param "CACHE")) (subpath' in text
    )
    assert text.count('(subpath (param "RW_0"))') == 2  # to read and to write
    assert '(literal (param "CACHE")) (literal (param "RW_0")))' in text
    assert text.index('(param "RW_0")') < text.index('(deny file-write* (subpath (param "GIT"))')
    assert text.count("(") == text.count(")") and "RW_" not in mac.profile(1, 2)

    sdk, root = _sdk(home), home / "p"
    root.mkdir()
    monkeypatch.setattr(sandbox, "available", lambda: False)
    monkeypatch.setattr(mac, "available", lambda: True)
    seen: list[list[str]] = []

    def execute(step: SetupStep, cwd: Path, argv: list[str], *_: Any) -> sr.SetupResult:
        seen.append(argv)
        return sr.SetupResult(step.command, step.cwd, "ok", 0)

    monkeypatch.setattr(sr, "_execute", execute)
    sr.run_step(SetupStep("true"), root, _load("~/sdk/flutter/bin/cache"), time.monotonic() + 9)
    assert f"RW_0={sdk / 'bin' / 'cache'}" in seen[0]
    assert str(sdk) not in seen[0][2]  # a path is a parameter, never text of the profile


def test_flutter_is_told_by_the_environment_only(home: Path) -> None:
    env = sr._sandbox_env(home / "c", sr.SetupConfig())
    assert env["FLUTTER_SUPPRESS_ANALYTICS"] == "true" and env["CI"]
    assert env["PUB_CACHE"] == str(home / "c" / "pub") and "HOME" not in env
    argv = mac.argv(home / "p", home / "c", home / "c" / "t", "true", env=env)
    assert f"HOME={home / 'c' / 't'}" in argv


# -- the line under a failed command -------------------------------------------------------------


@pytest.mark.parametrize(
    "line",
    [
        "{sdk}/bin/internal/update.sh: line 71: {cache}/engine.stamp.tmp.39078: Operation not permitted",
        "{sdk}/bin/internal/update.sh: line 78: {cache}/engine.realm: Read-only file system",
        "touch: cannot touch '{cache}/x': Read-only file system",
        "mkdir: cannot create directory ‘{cache}/new/deep’: Permission denied",
        "OSError: [Errno 30] Read-only file system: '{cache}/x'",
        "Error: EROFS: read-only file system, open '{cache}/x'",
        "Cannot open file, path = '{cache}/x' (OS Error: Read-only file system, errno = 30)",
        "cp: {cache}/x: Operation not permitted",
    ],
)
def test_a_refused_write_names_the_folder_and_the_setting(home: Path, line: str) -> None:
    sdk, root = _sdk(home), home / "p"
    root.mkdir()
    cache = sdk / "bin" / "cache"
    text = "Building …\n" + line.format(sdk=sdk, cache=cache) + "\nmore\n"
    got = sw.hint(text, root, [])
    assert got == (
        f"the sandbox does not let setup write {cache}; if you trust that, add it to "
        "new.setup.writable_dirs (docs/NEW-PROJECT.md)"
    )
    assert sw.hint(text, root, [cache]) == ""  # open already: something else is wrong


def test_a_folder_with_a_space_is_named_whole(home: Path) -> None:
    (home / "my sdk").mkdir()
    line = f"x.sh: line 7: {home}/my sdk/stamp: Operation not permitted"
    assert f"write {home}/my sdk;" in sw.hint(line, home / "p", [])


@pytest.mark.parametrize(
    "line",
    [
        "touch: cannot touch '{home}/p/.git/x': Read-only file system",  # in the project
        "touch: cannot touch 'api/x': Permission denied",
        "bash: {home}/x: Operation not permitted",  # the setting would refuse it
        "cat: {home}/.ssh/id: Permission denied",
        "touch: cannot touch '/proc/x': Permission denied",
        "touch: cannot touch '{home}/sdk/flutter/bin/cache/x': No such file or directory",
        "Permission denied",
    ],
)
def test_no_line_when_the_setting_is_no_help(home: Path, line: str) -> None:
    _sdk(home)
    (home / "p" / ".git").mkdir(parents=True)
    (home / ".ssh").mkdir()
    assert sw.hint(line.format(home=home), home / "p", []) == ""


def test_a_path_is_made_harmless(home: Path) -> None:
    odd = home / "a\x1b[2Kb" / ("x" * 230)
    odd.mkdir(parents=True)
    got = sw.hint(f"touch: cannot touch '{odd}/f': Operation not permitted", home / "p", [])
    assert "…xxx" in got and got.isprintable() and len(got) < 400
    assert "\x1b" not in sw.shown(home / "a\x1b[2Kb\nc") and "\n" not in sw.shown(Path("/a\nb"))


def test_the_line_is_the_last_of_a_long_output(home: Path) -> None:
    root = home / "p"
    root.mkdir()
    noise = "head -c 9000 /dev/zero | tr '\\0' x; echo; echo refused; exit 3"
    res = sr._execute(
        SetupStep("x"),
        root,
        ["/bin/bash", "-c", noise],
        None,
        sr.SetupConfig(),
        time.monotonic() + 30,
        lambda out: "THE HINT" if "refused" in out else "",
    )
    assert res.status == "failed" and res.output.splitlines()[-1] == "THE HINT"


# -- before setup runs ---------------------------------------------------------------------------


def test_flutter_with_a_closed_sdk_is_said_before(home: Path) -> None:
    sdk = _sdk(home)
    steps = [SetupStep("cd apps && flutter create mobile")]
    cfg = sr.SetupConfig(tool_dirs=[str(sdk)])
    (note,) = toolchain.closed_sdk(steps, cfg)
    assert str(sdk / "bin" / "cache") in note and sw.SETTING in note
    assert cfg.writable_dirs == []  # said, not done
    assert toolchain.closed_sdk([SetupStep("npm install")], cfg) == []
    assert toolchain.closed_sdk(steps, sr.SetupConfig(sandbox=False)) == []
    cfg.writable_dirs = [str(sdk / "bin" / "cache")]
    assert toolchain.closed_sdk(steps, cfg) == []


@pytest.mark.skipif(os.geteuid() == 0, reason="root may write everywhere")
def test_an_sdk_that_is_not_the_users_needs_a_copy(home: Path) -> None:
    sdk = _sdk(home)
    (sdk / "bin" / "cache").chmod(0o555)
    (note,) = toolchain.closed_sdk([SetupStep("flutter")], sr.SetupConfig(tool_dirs=[str(sdk)]))
    assert "use a copy of the SDK" in note and sw.SETTING not in note

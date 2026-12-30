# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a setup command reaches besides the project: the sockets of local database servers,
what cargo installed; and how its paths are read. The profile for macOS is looked at as
text only: nothing here runs on a Mac."""

from __future__ import annotations

import os
import re
import shutil
import socket
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from test_cascade import _env  # noqa: F401 — an autouse fixture

from llm_gate.agent import setup_macos as mac
from llm_gate.agent import setup_run as sr
from llm_gate.agent.settings import agent_config
from llm_gate.agent.spec import SetupStep
from llm_gate.eval import sandbox

BASE: dict[str, Any] = agent_config()["permissions"]
needs_bwrap = pytest.mark.skipif(not sandbox.available(), reason="bubblewrap is not installed")


# -- database sockets --------------------------------------------------------------------------


def test_the_macos_profile_opens_the_sockets_of_databases_only_when_told() -> None:
    plain = mac.profile(0, 0)
    assert "PGSQL" not in plain and "mysql" not in plain and "network-outbound" in plain
    text = mac.profile(0, 0, databases=True)
    rules = [ln for ln in text.splitlines() if "PGSQL" in ln or "mysql" in ln]
    assert len(rules) == 3 and all(r.startswith("(allow network-outbound (") for r in rules)
    patterns = [re.compile(p) for r in rules for p in re.findall(r'\(regex #"([^"]+)"\)', r)]

    def opened(path: str) -> bool:
        return any(p.search(path) for p in patterns) or f'(literal "{path}")' in "".join(rules)

    for path in (
        "/tmp/.s.PGSQL.5432",
        "/private/tmp/.s.PGSQL.5433",
        "/var/run/postgresql/.s.PGSQL.5432",
        "/private/var/run/postgresql/.s.PGSQL.5432",
        "/tmp/mysql.sock",
        "/private/tmp/mysql.sock",
    ):
        assert opened(path), path
    for path in (
        "/var/run/docker.sock",
        "/tmp/x.PGSQL.5432",
        "/tmp/.s.PGSQL.5432/x",
        "/tmp/.s.PGSQL.5432.lock",
        "/tmp/a/.s.PGSQL.5432",
        "/Users/u/tmp/.s.PGSQL.5432",
    ):
        assert not opened(path), path
    # Nothing there can be read or written as a file.
    assert not any("PGSQL" in ln and "file-" in ln for ln in text.splitlines())
    offline = mac.profile(0, 0, network=False, databases=True)
    assert "PGSQL" not in offline and "mysql" not in offline and "network" not in offline


def test_the_macos_profile_opens_databases_without_the_network(tmp_path: Path) -> None:
    text = mac.profile(1, 1, network=False, databases_only=True)
    rules = [ln for ln in text.splitlines() if "network" in ln]
    assert len(rules) == 3 and all("PGSQL" in r or "mysql" in r for r in rules)
    for word in ("remote ip", "network-bind", "network-inbound", "mDNSResponder"):
        assert word not in text
    assert text.count("(") == text.count(")")
    # It never adds the network, and the command line hands it on.
    assert mac.profile(1, 1, databases_only=True) == text
    line = mac.argv(tmp_path, tmp_path, tmp_path, "true", network=False, databases_only=True)
    assert "PGSQL" in line[2] and "remote ip" not in line[2]


@pytest.fixture
def server(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Any:
    """Two sockets in a folder that stands for ``/tmp``: a database's, and another one."""
    monkeypatch.chdir(tmp_path)  # the name of a socket is short
    folder = tmp_path / "sockets"
    folder.mkdir()
    held = []
    for name in (".s.PGSQL.5432", "engine.sock"):
        s = socket.socket(socket.AF_UNIX)
        s.bind(f"sockets/{name}")
        s.listen()
        held.append(s)
    (folder / ".s.PGSQL.5433").symlink_to(folder / "engine.sock")
    (folder / ".s.PGSQL.5434").write_text("no socket")
    monkeypatch.setattr(sr, "DATABASE_SOCKETS", ((str(folder), r"\.s\.PGSQL\.[0-9]+"),))
    yield folder
    for s in held:
        s.close()


ON = sr.SetupConfig(database_sockets=True)


def test_the_usual_places_of_databases() -> None:
    def known(path: str) -> bool:
        folder, _, name = path.rpartition("/")
        return any(folder == f and re.fullmatch(names, name) for f, names in sr.DATABASE_SOCKETS)

    for run in ("/run", "/var/run"):
        assert known(f"{run}/postgresql/.s.PGSQL.5432") and known(f"{run}/mysqld/mysqld.sock")
        assert not known(f"{run}/mysqld/mysqlx.sock") and not known(f"{run}/docker.sock")
    assert known("/tmp/.s.PGSQL.5433") and known("/tmp/mysql.sock")


def test_the_setting_is_off_by_default() -> None:
    shipped = agent_config()["new"]["setup"]
    assert shipped["database_sockets"] is False
    assert sr.SetupConfig.from_config(shipped).database_sockets is False
    assert sr.SetupConfig.from_config({"database_sockets": True}).database_sockets is True
    assert sr.SetupConfig.from_config({"database_sockets": "no"}).database_sockets is False


def test_bubblewrap_binds_them_only_when_told(server: Path, tmp_path: Path) -> None:
    root = tmp_path / "p"
    root.mkdir()
    assert sr.database_sockets() == [server / ".s.PGSQL.5432"]  # no link, no plain file
    on = sr.sandbox_argv(root, root, "true", ON)
    at = on.index(str(server / ".s.PGSQL.5432"))
    assert on[at - 1] == "--ro-bind-try" and not any("engine.sock" in a for a in on)
    for off in (
        sr.sandbox_argv(root, root, "true", sr.SetupConfig()),
        sr.sandbox_argv(root, root, "true", ON, network=False),
        sr.sandbox_argv(root, root, "true", ON, after_agents=True),  # code that agents wrote
    ):
        assert not any("PGSQL" in a for a in off)


def test_sockets_without_the_network_also_after_agents(server: Path, tmp_path: Path) -> None:
    root, sock = tmp_path / "p", str(server / ".s.PGSQL.5432")
    root.mkdir()
    off = sr.SetupConfig()
    for late in (False, True):
        argv = sr.sandbox_argv(
            root, root, "true", off, network=False, databases=True, after_agents=late
        )
        at = argv.index(sock)
        assert "--unshare-net" in argv and argv[at - 1 : at + 2] == ["--ro-bind-try", sock, sock]
        assert not any("engine.sock" in a or a == str(server) for a in argv)
        argv = sr.sandbox_argv(root, root, "true", off, network=False, after_agents=late)
        assert not any("PGSQL" in a for a in argv)
    with pytest.raises(ValueError, match="databases"):
        sr.sandbox_argv(root, root, "true", off, network=True, databases=True)
    with pytest.raises(ValueError, match="databases"):  # also where there is no sandbox
        plain = sr.SetupConfig(sandbox=False)
        sr.run_step(SetupStep("true"), root, plain, time.monotonic() + 60, databases=True)


def test_a_hard_link_is_no_database_socket(server: Path) -> None:
    os.link(server / "engine.sock", server / ".s.PGSQL.5435")
    assert sr.database_sockets() == [server / ".s.PGSQL.5432"]


@needs_bwrap
def test_a_command_connects_to_the_database_alone(server: Path, tmp_path: Path) -> None:
    root = tmp_path / "p"
    root.mkdir()
    (root / "c.py").write_text(
        "import os, socket, sys\n"
        "os.chdir(sys.argv[1])\n"
        "print(sorted(os.listdir('.')))\n"
        "socket.socket(socket.AF_UNIX).connect('.s.PGSQL.5432')\n"
        "print('connected')\n"
    )
    step = SetupStep(f"python3 c.py {server}")
    r = sr.run_step(step, root, ON, time.monotonic() + 60)
    if r.status != "ok" and "namespace" in r.output:
        pytest.skip("no user namespaces here")
    assert r.output.splitlines() == ["['.s.PGSQL.5432']", "connected"]
    for cfg, more in (
        (sr.SetupConfig(), {}),
        (ON, {"network": False}),
        (ON, {"after_agents": True}),
    ):
        r = sr.run_step(step, root, cfg, time.monotonic() + 60, **more)
        assert r.status == "failed" and "connected" not in r.output


@needs_bwrap
def test_a_command_without_the_network_reaches_the_database_alone(
    server: Path, tmp_path: Path
) -> None:
    root = tmp_path / "p"
    root.mkdir()
    (root / "c.py").write_text(
        "import os, socket, sys\n"
        "folder, port, name = sys.argv[1:]\n"
        "for kind, at in ((socket.AF_INET, ('127.0.0.1', int(port))), (socket.AF_UNIX, '\\0' + name)):\n"
        "    try:\n"
        "        socket.socket(kind).connect(at)\n"
        "        print('OPEN', at)\n"
        "    except OSError:\n"
        "        print('shut')\n"
        "os.chdir(folder)\n"
        "s = socket.socket(socket.AF_UNIX)\n"
        "s.connect('.s.PGSQL.5432')\n"
        "print(s.recv(5).decode())\n"
    )
    (server / ".s.PGSQL.5432").unlink()
    name = f"llm-gate-test-{os.getpid()}"
    with (
        socket.socket(socket.AF_UNIX) as database,
        socket.socket() as tcp,
        socket.socket(socket.AF_UNIX) as abstract,
    ):
        database.bind("sockets/.s.PGSQL.5432")
        tcp.bind(("127.0.0.1", 0))
        abstract.bind(f"\0{name}")
        for s in (database, tcp, abstract):
            s.listen()
        database.settimeout(60)

        def answer() -> None:
            c, _ = database.accept()
            with c:
                c.sendall(b"hello")

        thread = threading.Thread(target=answer, daemon=True)
        thread.start()
        step = SetupStep(f"python3 c.py {server} {tcp.getsockname()[1]} {name}")

        def run(**kw: Any) -> sr.SetupResult:
            end = time.monotonic() + 60
            return sr.run_step(
                step, root, sr.SetupConfig(), end, network=False, after_agents=True, **kw
            )

        r = run(databases=True)
        if r.status != "ok" and "namespace" in r.output:
            pytest.skip("no user namespaces here")
        assert (r.status, r.output.splitlines()) == ("ok", ["shut", "shut", "hello"])
        thread.join(60)
        r = run(databases=False)
        assert r.status == "failed" and "hello" not in r.output and "OPEN" not in r.output


@needs_bwrap
def test_without_the_network_the_hint_names_the_open_sockets(server: Path, tmp_path: Path) -> None:
    end = time.monotonic() + 60
    for says in (
        'socket "/tmp/.s.PGSQL.5432" failed: No such file or directory',
        'connection to server at "127.0.0.1", port 5432 failed: Connection refused',
        "Can not connect to MySQL server on 127.0.0.1:3306 (101)",
    ):
        step = SetupStep(f"echo '{says}'; false")
        r = sr.run_step(step, tmp_path, sr.SetupConfig(), end, network=False, databases=True)
        if "namespace" in r.output:
            pytest.skip("no user namespaces here")
        hint = r.output.splitlines()[-1]
        assert str(server / ".s.PGSQL.5432") in hint and "TCP cannot be reached" in hint, says
        assert "PGHOST=localhost" not in r.output


@needs_bwrap
def test_a_refused_socket_of_a_database_gets_a_hint(tmp_path: Path) -> None:
    says = "echo 'socket \"/tmp/.s.PGSQL.5432\" failed: No such file or directory'; false"
    step, end = SetupStep(says), time.monotonic() + 60
    r = sr.run_step(step, tmp_path, sr.SetupConfig(), end)
    if "namespace" in r.output:
        pytest.skip("no user namespaces here")
    assert "PGHOST=localhost" in r.output and "new.setup.database_sockets" in r.output
    r = sr.run_step(step, tmp_path, sr.SetupConfig(), end, after_agents=True)
    assert "PGHOST=localhost" in r.output and "database_sockets" not in r.output
    r = sr.run_step(SetupStep("echo no such file; false"), tmp_path, sr.SetupConfig(), end)
    assert "PGHOST" not in r.output


# -- what cargo installed ----------------------------------------------------------------------


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    h = tmp_path / "home"
    (h / ".cargo" / "bin").mkdir(parents=True)
    (h / ".cargo" / "credentials.toml").write_text("x")
    tool = h / ".cargo" / "bin" / "wasm-pack"
    tool.write_text("#!/bin/sh\necho packed\n")
    tool.chmod(0o755)
    (h / ".rustup" / "toolchains").mkdir(parents=True)
    monkeypatch.setenv("HOME", str(h))
    monkeypatch.setattr(sr, "SANDBOX_PATH", (str(tmp_path / "system"),))  # without a cargo
    return h


def test_cargos_programs_are_there_with_cargo(home: Path, tmp_path: Path) -> None:
    bin_, step = home / ".cargo" / "bin", [SetupStep("wasm-pack build")]
    assert sr.SetupConfig().dirs() == [] and str(bin_) not in sr.SetupConfig().path()
    assert sr.missing_programs(step, sr.SetupConfig()) == ["wasm-pack"]
    cfg = sr.SetupConfig(tool_dirs=["~/.rustup"])
    assert cfg.dirs() == [home / ".rustup", bin_]  # not ~/.cargo, which has a token in it
    assert cfg.path().split(":")[-1] == str(bin_) and sr.missing_programs(step, cfg) == []
    system = tmp_path / "system"
    system.mkdir()
    (system / "cargo").write_text("#!/bin/sh\n")
    (system / "cargo").chmod(0o755)
    assert sr.SetupConfig().dirs() == [bin_]
    shutil.rmtree(bin_)
    assert sr.SetupConfig().dirs() == []
    (home / "other").mkdir()
    bin_.symlink_to(home / "other")  # no other folder of the home gets in this way
    assert cfg.dirs() == [home / ".rustup"]


def test_cargos_folder_is_only_read(home: Path, tmp_path: Path) -> None:
    root = tmp_path / "p"
    root.mkdir()
    argv = sr.sandbox_argv(root, root, "true", sr.SetupConfig(tool_dirs=["~/.rustup"]))
    bin_ = str(home / ".cargo" / "bin")
    assert argv[argv.index(bin_) - 1] == "--ro-bind"
    assert str(home / ".cargo") not in argv


# -- paths of a command ------------------------------------------------------------------------


def _refusal(command: str, root: Path, cwd: str = ".") -> str:
    return sr.refusal(command, root, BASE, root / "none.yaml", cwd)


def test_paths_are_read_from_the_folder_of_the_command(tmp_path: Path) -> None:
    root = tmp_path / "p"
    (root / "web").mkdir(parents=True)
    (root / "wasm-node").mkdir()
    copy = "cp -R ../wasm-node node_modules/wasm"
    assert _refusal(copy, root, "web") == ""
    assert "outside the project" in _refusal(copy, root)
    assert "outside the project" in _refusal("cp -R ../../x y", root, "web")
    assert "outside the project" in _refusal("cp x ../../y", root, "web")
    assert "outside the project" in _refusal("cat ../../x", root, "web")
    assert _refusal("ls", root, "..") == "cwd is outside the project"
    (root / "away").symlink_to(tmp_path)
    assert _refusal("ls", root, "away") == "cwd is outside the project"


def test_a_step_is_checked_in_its_own_folder(tmp_path: Path) -> None:
    root = tmp_path / "p"
    (root / "wasm").mkdir(parents=True)
    (root / "wasm" / "a.txt").write_text("a\n")
    (root / "web").mkdir()
    step = SetupStep("cp ../wasm/a.txt b.txt", "web")
    out = sr.run_setup(
        [step],
        root,
        sr.SetupConfig(sandbox=False),
        approved=[sr.step_key(step)],
        base=BASE,
        user_file=root / "none.yaml",
        deadline=time.monotonic() + 60,
    )
    assert out[0].status == "ok" and (root / "web" / "b.txt").read_text() == "a\n"


def test_a_sed_script_is_no_path(tmp_path: Path) -> None:
    (tmp_path / "x.txt").write_text("a\n")
    for command in (
        "sed -i 's/a/b/' x.txt",
        "sed -i 's|../old/|../../new/|g; s/x/y/2' x.txt",
        "sed -i '/etc/d' x.txt",
        "sed -i '/a/,/b/d' x.txt",
        "sed -n -e '/^x$/p' -e '5,$d' x.txt",
        "sed -i '' 's|/../|/|' x.txt",
        "sed -i.bak -E '/a/ s/(b)/\\1/g' x.txt",
        "sed --in-place --expression '/b/{s/a/b/;p}' x.txt",
        "sed -i '/x/a /opt/line' x.txt",
    ):
        assert _refusal(command, tmp_path) == "", command


def test_the_files_of_sed_are_still_checked(tmp_path: Path) -> None:
    (tmp_path / "x.txt").write_text("a\n")
    for command in (
        "sed -i 's/a/b/' /etc/hosts",
        "sed 's/a/b/' ../x",
        "sed -e 's/a/b/' /etc/hosts",
        "sed -i '' /etc/hosts",
        "sed '' '/etc/hosts'",
        "sed -f /etc/script x.txt",
        "sed --expression='s/a/b/' /etc/hosts",
        # A script that reads, writes or runs something is looked at as before.
        "sed '/x/r /etc/passwd' x.txt",
        "sed '/x/w /etc/x' x.txt",
        "sed '/x/s/a/b/w /etc/x' x.txt",
        "sed '/x/e ls' x.txt",
        "sed '/x/{p;r /etc/passwd\n}' x.txt",
        # Where a pattern with brackets ends is not certain.
        "sed '/x/s/[/]/p;s/w /etc/x;/b/p' x.txt",
        "sed -e '/x/s/[/]/p' -e '/etc/d' x.txt",
    ):
        assert "outside the project" in _refusal(command, tmp_path), command


def test_the_macos_profile_closes_what_a_worker_may_not_see_or_change() -> None:
    text = mac.profile(1, 0, network=False, n_kept=2, n_closed=1)
    lines = [ln for ln in text.splitlines() if ln]
    # The last rule that fits decides, so these stand after all that opens something.
    assert lines[-3:] == [
        '(deny file-write* (subpath (param "KEPT_0")))',
        '(deny file-write* (subpath (param "KEPT_1")))',
        '(deny file-read* file-write* (subpath (param "CLOSED_0")))',
    ]
    assert "HOME_DIR" in text and "network-outbound" not in text
    assert "HOME_DIR" not in mac.profile(0, 0, whole=True)
    assert mac.profile(0, 0).rstrip() == mac.profile(0, 0, n_kept=0).rstrip()


@needs_bwrap
def test_a_command_cannot_read_the_environment_of_its_caller(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The sandbox clears what it hands on; its own first process must not hold it either.
    monkeypatch.setenv("LLM_GATE_TOKEN", "canary-of-the-gate")
    monkeypatch.setenv("SOME_PASSWORD", "canary-of-the-shell")
    root = tmp_path / "p"
    root.mkdir()
    reads = "cat /proc/1/environ /proc/self/environ | tr '\\0' '\\n'"
    end = time.monotonic() + 60
    ran = [
        sr.run_step(SetupStep(reads), root, sr.SetupConfig(), end),
        sr.run_step(
            SetupStep(reads), root, sr.SetupConfig(), end, network=False, after_agents=True
        ),
        sr.run_offline(reads, root, sr.SetupConfig(), end),
    ]
    alone = sandbox.run(root, ["/bin/sh", "-c", reads], timeout_s=60)
    if ran[0].status != "ok" and "namespace" in ran[0].output:
        pytest.skip("no user namespaces here")
    for output in (*(r.output for r in ran), alone.output):
        assert "PATH=" in output and "canary" not in output


@needs_bwrap
def test_a_folder_named_by_a_link(tmp_path: Path) -> None:
    """The link is one there too, also where the sandbox has it itself; all is read-only."""
    root, real, tool = tmp_path / "p", tmp_path / "real", tmp_path / "tool"
    for d in (root, real, tool):
        d.mkdir()
    (real / "x").write_text("x")
    links = [tmp_path / "far", tool / "near", root / "own"]
    for link in links:
        link.symlink_to(real)
    names = " ".join(f"{p}/x" for p in (real, *links))
    cfg = sr.SetupConfig(tool_dirs=[str(tool)])
    step = SetupStep(
        f"cat {names}; for f in {names}; do echo y 2>/dev/null > $f || echo -; done; realpath {names}"
    )
    r = sr.run_step(step, root, cfg, time.monotonic() + 60, network=False, ro=links)
    assert (r.status, r.output.split()) == ("ok", ["xxxx-", *"---", *[f"{real}/x"] * 4]), r

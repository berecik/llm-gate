# SPDX-License-Identifier: AGPL-3.0-or-later
"""The shipped systemd examples: hardened, generic, and startable as written."""

from __future__ import annotations

import configparser
import fnmatch
import ipaddress
import os
import re
import shlex
import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

from llm_gate.agent.cli import parser as code_parser
from llm_gate.config import PACKAGE_DEFAULTS
from llm_gate.eval.cli import main as eval_main
from llm_gate.knowledge.cli import main as rag_main
from llm_gate.slots import _parser as slot_parser

UNITS = PACKAGE_DEFAULTS / "systemd"
SERVICES = sorted(UNITS.glob("*.service"))
TIMERS = sorted(UNITS.glob("*.timer"))
ALL = [*SERVICES, *TIMERS]
PYPROJECT = tomllib.loads(
    (Path(__file__).resolve().parent.parent / "pyproject.toml").read_text("utf-8")
)
BIN = "%h/.local/bin/"
HARDENING = {
    "NoNewPrivileges": "yes",
    "ProtectSystem": "strict",
    "ProtectHome": "read-only",
    "PrivateTmp": "yes",
    "ProtectControlGroups": "yes",
    "RestrictRealtime": "yes",
    "RestrictSUIDSGID": "yes",
    "LockPersonality": "yes",
    "SystemCallArchitectures": "native",
    "LimitCORE": "0",
    # removed at a stop, it would take the slots of the other units with it
    "RuntimeDirectory": "llm-gate",
    "RuntimeDirectoryPreserve": "yes",
    "RuntimeDirectoryMode": "0700",
}
# What bubblewrap cannot live with (it mounts a /proc in namespaces of its own).
NO_BWRAP = ("ProtectKernelTunables", "RestrictNamespaces", "SystemCallFilter")


class _Repeated(dict):
    """systemd keys may repeat: keep every value, one per line."""

    def __setitem__(self, key, value):
        if isinstance(value, list) and key in self:
            value = [*self[key], *value]
        super().__setitem__(key, value)


def parse(path: Path) -> configparser.ConfigParser:
    cp = configparser.ConfigParser(
        strict=False, interpolation=None, delimiters=("=",), dict_type=_Repeated
    )
    cp.optionxform = str  # type: ignore[assignment,method-assign]
    cp.read_string(path.read_text("utf-8"))
    return cp


def values(path: Path, key: str, section: str = "Service") -> list[str]:
    return parse(path).get(section, key, fallback="").split("\n")


def command(path: Path) -> list[str]:
    (line,) = values(path, "ExecStart")
    return shlex.split(line)


def ids(path: Path) -> str:
    return path.name


def test_the_examples_are_there_and_in_the_package():
    assert {p.name for p in ALL} == {
        "llm-gate.service",
        *(
            f"llm-gate-{n}.{kind}"
            for n in ("index-hourly", "index-nightly", "ladder", "eval")
            for kind in ("service", "timer")
        ),
    }
    globs = PYPROJECT["tool"]["setuptools"]["package-data"]["llm_gate"]
    for p in ALL:
        assert any(fnmatch.fnmatch(f"defaults/systemd/{p.name}", g) for g in globs)


@pytest.mark.parametrize("unit", SERVICES, ids=ids)
def test_a_service_is_hardened(unit):
    service = parse(unit)["Service"]
    assert {k: service.get(k) for k in HARDENING} == HARDENING
    assert "AF_INET" in service["RestrictAddressFamilies"]
    assert int(service["TimeoutStopSec"]) > 0 and service["KillMode"] in ("mixed", "control-group")
    writable = " ".join(values(unit, "ReadWritePaths")).split()
    assert "%h/.local/share/llm-gate" in writable and "%t/llm-gate" in writable
    assert not {"%h", "/", "%h/.config", "%h/.config/llm-gate"} & {
        w.lstrip("-").rstrip("/") or "/" for w in writable
    }


def test_the_gateway_restarts_but_not_without_a_token():
    service = parse(UNITS / "llm-gate.service")["Service"]
    assert service["Restart"] == "on-failure" and service["RestartPreventExitStatus"] == "2"


@pytest.mark.parametrize("unit", SERVICES, ids=ids)
def test_what_runs_bubblewrap_may(unit):
    service = parse(unit)["Service"]
    runs_bwrap = unit.stem in ("llm-gate-eval", "llm-gate-ladder")
    assert [k in service for k in NO_BWRAP] == [not runs_bwrap] * len(NO_BWRAP)


@pytest.mark.parametrize("unit", SERVICES, ids=ids)
def test_a_service_starts_only_console_scripts(unit):
    argv = command(unit)
    programs = [a for a in argv if a.startswith(BIN)]
    assert argv[0] == programs[0]
    assert {p.removeprefix(BIN) for p in programs} <= set(PYPROJECT["project"]["scripts"])


def test_the_command_lines_are_ones_the_programs_take(monkeypatch):
    for name in ("hourly", "nightly"):
        seen = []
        monkeypatch.setattr("llm_gate.knowledge.cli.Knowledge", lambda: None)
        monkeypatch.setattr("llm_gate.knowledge.cli.cmd_index", lambda *a, s=seen: s.append(a) or 0)
        assert rag_main(command(UNITS / f"llm-gate-index-{name}.service")[1:]) == 0
        assert seen

    argv = command(UNITS / "llm-gate-ladder.service")
    assert argv[1] == "code"
    a = code_parser().parse_args(argv[2:])
    assert a.ladder and a.deadline and a.max_time and a.slot and a.purpose and a.tasks

    argv = command(UNITS / "llm-gate-eval.service")
    at = argv.index("--")
    assert argv[1] == "slot" and slot_parser().parse_args(argv[2:at]).cmd == "run"
    assert argv[at + 1] == BIN + "llm-gate-eval"
    monkeypatch.setattr("llm_gate.eval.cli.cmd_run", lambda _a: 0)
    assert eval_main(argv[at + 2 :]) == 0


@pytest.mark.parametrize("unit", SERVICES, ids=ids)
def test_secrets_come_from_a_file(unit):
    text = unit.read_text("utf-8")
    assert not re.search(r"^Environment=.*(TOKEN|KEY|SECRET|PASSWORD)", text, re.MULTILINE)
    assert not re.search(r"token|key|secret|password", " ".join(command(unit)), re.IGNORECASE)
    files = [Path(f.lstrip("-")).name for f in values(unit, "EnvironmentFile")]
    want = {"llm-gate": ["gate.env"], "llm-gate-eval": ["agent.env"]}
    want["llm-gate-ladder"] = ["agent.env"]
    assert files == ["site.env", *want.get(unit.stem, [])]
    if files[-1] == "agent.env":  # it runs commands that are not llm-gate's own
        hidden = " ".join(values(unit, "InaccessiblePaths")).split()
        assert "-%h/.config/llm-gate/gate.env" in hidden


@pytest.mark.parametrize("timer", TIMERS, ids=ids)
def test_a_timer_starts_a_shipped_service(timer):
    cp = parse(timer)
    assert timer.with_suffix(".service") in SERVICES
    assert cp["Timer"]["OnCalendar"] and cp["Timer"]["Persistent"] == "false"
    assert cp["Install"]["WantedBy"] == "timers.target"


@pytest.mark.parametrize("unit", ALL, ids=ids)
def test_nothing_private_is_in_a_unit(unit):
    text = unit.read_text("utf-8")
    assert text.startswith("# SPDX-License-Identifier: AGPL-3.0-or-later\n")
    assert not re.search(r"/home/|/root\b|/Users/|/run/user/|/mnt/|/media/|@[\w-]+\.\w", text)
    documentation = [ipaddress.ip_network(n) for n in ("192.0.2.0/24", "198.51.100.0/24")]
    for found in re.findall(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", text):
        assert any(ipaddress.ip_address(found) in n for n in documentation), found
    # Absolute paths are the system's programs; the rest hangs on %h and %t.
    for path in re.findall(
        r"(?<![\w%./-])/[\w./-]+", re.sub(r"^#.*$", "", text, flags=re.MULTILINE)
    ):
        assert path.startswith(("/usr/", "/bin")), path
    if "--slot" in text or "slot run" in text:
        assert "gpu-box" in text


def test_systemd_accepts_the_units(tmp_path, tmp_path_factory):
    exe = shutil.which("systemd-analyze")
    if exe is None:
        pytest.skip("systemd-analyze is not installed")
    home = tmp_path / "home"
    (home / ".local" / "bin").mkdir(parents=True)
    for script in PYPROJECT["project"]["scripts"]:
        stub = home / ".local" / "bin" / script
        stub.write_text("#!/bin/sh\n", "utf-8")
        stub.chmod(0o755)
    runtime = tmp_path_factory.mktemp("r")  # short: the path of a socket has a limit of 107 bytes
    env = {
        **{k: v for k, v in os.environ.items() if not k.startswith(("XDG_", "DBUS_"))},
        "HOME": str(home),
        "XDG_RUNTIME_DIR": str(runtime),
    }

    def verify(*units: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [exe, "--user", "--man=no", "verify", *map(str, units)],
            capture_output=True,
            text=True,
            env=env,
            timeout=60,
            check=False,
        )

    probe = tmp_path / "probe.service"
    probe.write_text("[Service]\nType=oneshot\nExecStart=/bin/sh -c true\n", "utf-8")
    if (r := verify(probe)).returncode != 0:
        pytest.skip(f"systemd-analyze verify does not work here: {r.stderr.strip()[:200]}")
    r = verify(*ALL)
    assert (r.returncode, r.stdout + r.stderr) == (0, "")

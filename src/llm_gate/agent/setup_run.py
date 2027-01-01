# SPDX-License-Identifier: AGPL-3.0-or-later
"""The setup commands of a new project: project generators and package installs.

Agents may not install packages. Here the *person* approves command lines, and
llm-gate runs exactly those, in bubblewrap (on macOS ``sandbox-exec``,
:mod:`.setup_macos`) with the network: a command sees the
system read-only, the project, and a package cache of llm-gate's own
(``<state>/agent/package-cache``), not the home directory; it may write besides in
the folders of ``new.setup.writable_dirs`` (:mod:`.setup_writable`). The project's
``.git`` and ``.llm-gate`` are read-only, so an install script can leave no git
hook or permission rule behind.

The permission policy still counts (:func:`refusal`). Approval lifts one thing
only: the shipped denies of package installs, which are there for agents. Every
other deny holds, and so does what the policy cannot read with confidence.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import yaml

from llm_gate import paths
from llm_gate.agent import plainfile, plainyaml, setup_env, setup_macos, setup_writable, shellparse
from llm_gate.agent.childenv import NO_SYNC
from llm_gate.agent.permissions import Policy, RuleSet
from llm_gate.agent.procgroup import start_group, stop_group
from llm_gate.agent.spec import SetupStep
from llm_gate.agent.tools import _cap, _kill, _shell, child_env
from llm_gate.agent.workspace import WorkspaceError, git, is_repo
from llm_gate.config import PACKAGE_DEFAULTS
from llm_gate.eval import sandbox
from llm_gate.knowledge.secrets import is_forbidden
from llm_gate.limits import amount

#: Package managers whose shipped deny rules an approved command lifts.
INSTALLERS = (
    ("pip", "pip3", "python", "uv", "pipx", "conda", "mamba")
    + ("npm", "pnpm", "yarn", "bun")
    + ("cargo", "go", "gem")
)
#: Programs the interview is told about when they are there.
PROBED = (*INSTALLERS, "npx", "poetry", "composer", "dotnet", "mvn", "gradle", "java", "docker") + (
    "node",
    "flutter",
    "dart",
)
SANDBOX_PATH = ("/usr/local/bin", "/usr/bin", "/bin")
#: Where a local database server listens: (folder, name of the socket). As in the profile
#: for macOS, but for the folders of Linux distributions.
DATABASE_SOCKETS = (
    ("/tmp", r"\.s\.PGSQL\.[0-9]+|mysql\.sock"),
    ("/run/postgresql", r"\.s\.PGSQL\.[0-9]+"),
    ("/var/run/postgresql", r"\.s\.PGSQL\.[0-9]+"),
    ("/run/mysqld", r"mysqld\.sock"),
    ("/var/run/mysqld", r"mysqld\.sock"),
)
_NO_SOCKET = re.compile(
    r"(?:\.s\.PGSQL\.|mysqld?\.sock)[^\n]{0,300}"
    r"(?:operation not permitted|no such file|\([12]\))",
    re.IGNORECASE,
)
#: A database over TCP that a command without the network did not reach.
_NO_TCP = re.compile(
    r"(?:postgres|mysql|mariadb|connection to server|\b(?:5432|3306)\b)[^\n]{0,300}"
    r"(?:refused|unreachable|\((?:101|111)\))"
    r"|(?:refused|unreachable|connect call failed)[^\n]{0,100}\b(?:5432|3306)\b"
    r"|could not translate host name",
    re.IGNORECASE,
)
#: What a command without the network is told, so that a package manager says at once what its
#: cache lacks and does not try for minutes. ``dart pub`` and ``go`` have no such switch.
_OFFLINE = {
    "PIP_NO_INDEX": "1",
    "CARGO_NET_OFFLINE": "true",
    "UV_OFFLINE": "1",
    "npm_config_offline": "true",
}
_BUILTINS = frozenset({"cd", "echo", "true", "false", "test", "[", "export", "set", "pwd"})
_OUTPUT = 6000
#: What the bubblewrap sandbox has of the system.
_BWRAP_SEES = (*sandbox.SYSTEM_RO, *(link for _, link in sandbox.SYSTEM_LINKS))


@dataclass
class SetupConfig:
    timeout_s: float = 900.0
    sandbox: bool = True
    tool_dirs: list[str] = field(default_factory=list)  # toolchains outside /usr, read-only
    writable_dirs: list[str] = field(default_factory=list)  # outside the project
    database_sockets: bool = False  # connect to a local PostgreSQL or MySQL by its socket
    pass_env: list[str] = field(default_factory=list)  # variables of the person's shell

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any] | None) -> SetupConfig:
        c = dict(cfg or {})
        return cls(
            timeout_s=amount(c.get("timeout_s", cls.timeout_s), "new.setup.timeout_s"),
            sandbox=bool(c.get("sandbox", cls.sandbox)),
            tool_dirs=[str(x) for x in c.get("tool_dirs") or []],
            writable_dirs=setup_writable.parse(c.get("writable_dirs")),
            database_sockets=c.get("database_sockets") is True,
            pass_env=setup_env.parse(c.get("pass_env"), _set_names()),
        )

    def dirs(self) -> list[Path]:
        """The folders a command may read besides the system: ``tool_dirs``, and what cargo
        installed (:meth:`_cargo_bin`)."""
        return [*self._tool_dirs(), *self._cargo_bin()]

    def _tool_dirs(self) -> list[Path]:
        return [p for d in self.tool_dirs if (p := Path(os.path.expanduser(d))).is_dir()]

    def _own_path(self) -> list[str]:
        own = [str(d / "bin" if (d / "bin").is_dir() else d) for d in self._tool_dirs()]
        homebrew = setup_macos.HOMEBREW_PATH if sandbox_backend() == "sandbox-exec" else ()
        return [*own, *homebrew, *SANDBOX_PATH]

    def _cargo_bin(self) -> list[Path]:
        """``~/.cargo/bin`` (wasm-pack, cargo-nextest, …) when cargo is a toolchain that the
        commands have anyway: rustup's folder is in ``tool_dirs``, or cargo is in one of the
        system's. The folder alone: ``~/.cargo`` also holds the token of the registry."""
        home = Path.home() / ".cargo"
        found = home / "bin"
        if not self.sandbox or not found.is_dir() or found.resolve() != home.resolve() / "bin":
            return []
        rust = any((d / "toolchains").is_dir() for d in self._tool_dirs())
        return [found] if rust or shutil.which("cargo", path=":".join(self._own_path())) else []

    def writable(self) -> list[Path]:
        """The folders of ``writable_dirs`` that are there, links followed."""
        found = [Path(os.path.expanduser(d)).resolve() for d in self.writable_dirs]
        return list(dict.fromkeys(p for p in found if p.is_dir()))

    def writable_problem(self, root: Path) -> str:
        """Why one of them may not be opened for the project in ``root``."""
        for p in self.writable():
            if why := setup_writable.refused(p, root):
                return f"{setup_writable.SETTING}: {setup_writable.shown(p)} {why}"
        return ""

    def passed(self) -> dict[str, str]:
        """The variables of ``pass_env`` that are set here, with their values. None without the
        sandbox: a command has the whole shell then."""
        if not self.sandbox:
            return {}
        return {n: os.environ[n] for n in self.pass_env if n in os.environ}

    def pass_env_problem(self) -> str:
        """Why they cannot be handed on here."""
        if self.sandbox and self.pass_env and sandbox_backend() == "sandbox-exec":
            return setup_env.NOT_ON_MACOS
        return setup_env.value_problem(self.passed())

    def pass_env_notices(self) -> list[str]:
        return [
            f"{setup_env.SETTING}: {n} is not set in your shell; it is left out"
            for n in self.pass_env
            if self.sandbox and n not in os.environ
        ]

    def notices(self) -> list[str]:
        return [
            f"{setup_writable.SETTING}: {setup_writable.shown(Path(d))} is not a folder on this "
            "machine; it is left out"
            for d in self.writable_dirs
            if not Path(os.path.expanduser(d)).is_dir()
        ] + self.pass_env_notices()

    def path(self) -> str:
        """``PATH`` as a setup command sees it."""
        if not self.sandbox:
            return os.environ.get("PATH", os.defpath)
        # What cargo installed comes last: it takes the place of no other program.
        return ":".join(dict.fromkeys([*self._own_path(), *map(str, self._cargo_bin())]))


@dataclass
class SetupResult:
    command: str
    cwd: str
    status: str  # ok | failed | timeout | refused
    exit_code: int | None = None
    seconds: float = 0.0
    output: str = ""

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


# -- may it run? -----------------------------------------------------------------------------


def _shipped_denies() -> set[str]:
    data = yaml.safe_load((PACKAGE_DEFAULTS / "agent.yaml").read_text(encoding="utf-8")) or {}
    return set(RuleSet.of(data.get("permissions"), "defaults").patterns("deny", "bash"))


def shipped_install_denies() -> set[str]:
    """The shipped deny rules that are there to keep package installs away from agents."""
    return {p for p in _shipped_denies() if p.split()[0] in INSTALLERS}


def refusal(
    command: str, root: Path, base: Mapping[str, Any], user_file: Path, cwd: str = "."
) -> str:
    """Why an approved command may still not run; ``""`` when it may. ``cwd``: the folder of
    the project it runs in (:attr:`.SetupStep.cwd`), from which its paths are read."""
    at = (root / cwd).resolve()
    if not at.is_relative_to(root.resolve()):
        return "cwd is outside the project"
    rules = RuleSet.of(base, "agent.yaml permissions")
    liftable = shipped_install_denies()
    held = [p for p in rules.patterns("deny", "bash") if p not in liftable]
    rules.rules.setdefault("deny", {})["bash"] = held
    policy = Policy(root, base=rules, user=RuleSet.from_file(user_file))
    d = policy.check_bash(command, at, approved=True)
    if d.verdict == "deny":
        return d.reason
    for part in d.parts:
        policy.grant_command(part)
    d = policy.check_bash(command, at, approved=True)
    if d.verdict != "allow":  # the person's word does not make it readable for the deny rules
        return f"{d.reason}; write it as a plain command that stays inside the project"
    return ""


def programs(steps: list[SetupStep]) -> list[str]:
    """The programs that the commands name, each once."""
    out: list[str] = []
    for s in steps:
        try:
            out += [c.words[0].value for c in shellparse.parse(s.command) if c.words]
        except shellparse.ParseError:
            continue  # refusal() says so
    return list(dict.fromkeys(out))


def missing_programs(steps: list[SetupStep], cfg: SetupConfig) -> list[str]:
    """Programs the commands name that a setup command would not find."""
    return [
        n
        for n in programs(steps)
        if "/" not in n and n not in _BUILTINS and shutil.which(n, path=cfg.path()) is None
    ]


def sandbox_backend() -> str:
    """``bwrap``, on macOS ``sandbox-exec``, or ``""`` when there is neither."""
    if sandbox.available():
        return "bwrap"
    return "sandbox-exec" if setup_macos.available() else ""


def sandbox_problem(cfg: SetupConfig) -> str:
    if cfg.sandbox and not sandbox_backend():
        if sys.platform == "darwin":
            return (
                f"{setup_macos.SANDBOX_EXEC} is not there. Setup commands run code from the "
                "network, so they run in its sandbox. Set new.setup.sandbox: false in agent.yaml "
                "to run them with all of your own rights"
            )
        return (
            "bubblewrap (bwrap) is not installed. Setup commands run code from the network, so "
            "they run in its sandbox. Install it, or set new.setup.sandbox: false in agent.yaml "
            "to run them with all of your own rights"
        )
    return cfg.pass_env_problem()


# -- running ---------------------------------------------------------------------------------


def cache_dir() -> Path:
    return paths.state_root() / "agent" / "package-cache"


def _cache() -> Path:
    cache = cache_dir()
    cache.mkdir(parents=True, exist_ok=True)
    return cache.resolve()


def _sandbox_env(
    cache: Path, cfg: SetupConfig, *, network: bool = True, linked: bool = False
) -> dict[str, str]:
    """``linked``: the command is none of the setup, and finds what is installed through links
    that it can only read."""
    env = {
        "PATH": cfg.path(),
        "CI": "1",
        "PIP_NO_INDEX": "0",
        "CARGO_NET_OFFLINE": "false",
        "XDG_CACHE_HOME": str(cache / "xdg"),
        "PIP_CACHE_DIR": str(cache / "pip"),
        "UV_CACHE_DIR": str(cache / "uv"),
        # an interpreter uv downloads must still be there after the sandbox
        "UV_PYTHON_INSTALL_DIR": str(cache / "uv-python"),
        "npm_config_cache": str(cache / "npm"),
        "npm_config_yes": "true",
        "CARGO_HOME": str(cache / "cargo"),
        "GOPATH": str(cache / "go"),
        "PUB_CACHE": str(cache / "pub"),
        # What Flutter keeps in a home folder goes to the sandbox's own; CI (above) makes
        # it a bot, without a first-run message.
        "FLUTTER_SUPPRESS_ANALYTICS": "true",
    }
    if rustup := next((d for d in cfg.dirs() if (d / "toolchains").is_dir()), None):
        env["RUSTUP_HOME"] = str(rustup)
    return {**env, **({} if network else _OFFLINE), **(NO_SYNC if linked else {})}


def _own_caches(at: str, *, linked: bool) -> dict[str, str]:
    """For a command that can only read the package cache: ``at`` is a folder of its own. uv does
    not start with a cache that it cannot write, not even to install nothing."""
    return {"XDG_CACHE_HOME": at, **({"UV_CACHE_DIR": f"{at}/uv"} if linked else {})}


def _set_names() -> set[str]:
    """The variables that a sandbox sets itself: here, on macOS (``TMPDIR``) and by the shell
    in it."""
    own = _sandbox_env(Path("/"), SetupConfig(), network=False, linked=True)
    return {*sandbox.BASE_ENV, *own, "TMPDIR", "PWD", "OLDPWD", "SHLVL", "_"}


def database_sockets() -> list[Path]:
    """The sockets of local database servers that are there now. No link counts, also no hard
    one: it could lead to another service's."""
    out = []
    for folder, names in DATABASE_SOCKETS:
        try:
            found = sorted(os.listdir(folder))
        except OSError:
            continue
        for name in found:
            p = Path(folder, name)
            try:
                if not re.fullmatch(names, name):
                    continue
                st = p.lstat()
                if stat.S_ISSOCK(st.st_mode) and st.st_nlink == 1:
                    out.append(p)
            except OSError:
                continue
    return out


def _one_of(network: bool, databases: bool) -> None:
    """``databases`` is for a command without the network, never something beside it."""
    if network and databases:
        raise ValueError("databases=True is for a command without the network")


def _offline_database_hint(output: str) -> str:
    """For a command that has the sockets of databases and no network."""
    if not (_NO_SOCKET.search(output) or _NO_TCP.search(output)):
        return ""
    socks = ", ".join(str(s) for s in database_sockets())
    return (
        "the command has no network, so a database over TCP cannot be reached, also not on "
        "localhost. "
        + (f"Open are these sockets: {socks}" if socks else "No socket of a database is here now")
    )


def link_hops(at: Path) -> list[Path]:
    """The places that a link leads through, the last one too: a folder above it may be a
    link, and it then has another name than the real one."""
    out: list[Path] = []
    for _ in range(20):
        if not at.is_symlink():
            break
        at = Path(os.path.normpath(at.parent / os.readlink(at)))
        out.append(at)
    return out


def through_links(root: Path, links: Iterable[str], real: Iterable[Path]) -> list[Path]:
    """What a command in ``root`` has to be able to read for its ``links`` to lead to the folders
    ``real``: those, and each place on the way. The link of a worktree of a worktree leads
    through the other one's, which a sandbox does not have."""
    ends = [p.resolve() for p in real]
    hops = [h for d in links for h in link_hops(root / d) if h.resolve() in ends]
    return list(dict.fromkeys([*ends, *hops]))


def _links(ro: Sequence[Path], shown: Iterable[Path]) -> list[str]:
    """The names in ``ro`` that are links, for bwrap: links to the real folders in the sandbox
    too. Not one that is there anyway, below one of ``shown`` or of the others."""
    has = {*shown, *ro, *(p.resolve() for p in ro)}
    links = [p for p in dict.fromkeys(ro) if p != p.resolve() and has.isdisjoint(p.parents)]
    return [x for p in links for x in ("--symlink", str(p.resolve()), str(p))]


def sandbox_argv(
    root: Path,
    cwd: Path,
    command: str,
    cfg: SetupConfig,
    *,
    network: bool = True,
    ro: Iterable[Path] = (),
    after_agents: bool = False,
    databases: bool = False,
) -> list[str]:
    """The bwrap command line: the harness's sandbox with the network (and, when
    the setting says so, the sockets of local database servers), plus the
    package cache and ``writable_dirs`` (writable) and the project's own rules and git
    (read-only). ``ro``: more folders it may read, a link among them is
    there as one. ``after_agents`` and ``databases``: see :func:`run_step`."""
    _one_of(network, databases)
    root = root.resolve()
    cache = _cache()
    dirs = cfg.dirs()
    ro = [p.absolute() for p in ro]
    shown = [root, *map(Path, _BWRAP_SEES), *dirs, *(d.resolve() for d in dirs)]
    env = _sandbox_env(cache, cfg, network=network, linked=bool(ro))
    if after_agents:
        env |= _own_caches("/tmp/cache", linked=bool(ro))
    bind = "--ro-bind" if after_agents else "--bind"
    argv = sandbox.argv(
        root,
        ["/bin/bash", "-c", command],
        ro=[*dirs, *dict.fromkeys(p.resolve() for p in ro)],
        under=_links(ro, shown),
        env=env,
        cwd=cwd,
        network=network,
    )
    more: list[str] = []
    for w in cfg.writable():
        more += [bind, str(w), str(w)]
        for d in dirs:  # a tool folder given through a link is there under that name too
            if d != (real := d.resolve()) and w.is_relative_to(real):
                more += [bind, str(w), str(d.absolute() / w.relative_to(real))]
    more += [bind, str(cache), str(cache)]
    for own in (root / ".git", root / ".llm-gate"):
        if own.exists():
            more += ["--ro-bind", str(own), str(own)]
    resolv = os.path.realpath("/etc/resolv.conf")
    if resolv.startswith("/run/") and os.path.exists(resolv):  # systemd-resolved
        more += ["--ro-bind", resolv, resolv]
    opened = databases or (network and cfg.database_sockets and not after_agents)
    for sock in database_sockets() if opened else ():
        more += ["--ro-bind-try", str(sock), str(sock)]  # to connect to, nothing else
    at = argv.index("--")
    return [*argv[:at], *more, *argv[at:]]


def sandbox_call(
    root: Path,
    cwd: Path,
    command: str,
    cfg: SetupConfig,
    *,
    network: bool = True,
    ro: Iterable[Path] = (),
    after_agents: bool = False,
    databases: bool = False,
) -> tuple[list[str], dict[str, str]]:
    """:func:`sandbox_argv` and the environment to start it with, with the variables of
    ``pass_env`` when this command gets them: not one that runs code of agents and has neither
    the network nor a database, for there a password could only end in a file."""
    argv = sandbox_argv(
        root,
        cwd,
        command,
        cfg,
        network=network,
        ro=ro,
        after_agents=after_agents,
        databases=databases,
    )
    gets = not after_agents or network or databases
    return setup_env.handed(argv, _own_env(), cfg.passed() if gets else {})


def run_step(
    step: SetupStep,
    root: Path,
    cfg: SetupConfig,
    deadline: float,
    *,
    network: bool = True,
    ro: Sequence[Path] = (),
    after_agents: bool = False,
    databases: bool = False,
) -> SetupResult:
    """``network`` and ``ro`` (more folders it may read) are the sandbox's: without one the
    command has all rights of the user. ``ro`` are the installed packages that the project has
    as links, so with one ``uv run`` installs nothing; a command of the setup has none. ``after_agents``: it may run code that agents wrote,
    so it only reads the package cache and ``writable_dirs``; what it left there would run in
    other projects and with the network later. The setting ``database_sockets`` does not hold for it either. ``databases``: only
    without the network; it reaches the sockets of local database servers, whatever the setting
    and ``after_agents`` say. Which commands get ``pass_env``: :func:`sandbox_call`."""
    _one_of(network, databases)
    cwd = root / step.cwd
    if not cwd.resolve().is_relative_to(root.resolve()):
        return SetupResult(step.command, step.cwd, "refused", output="cwd is outside the project")
    if cfg.sandbox and (why := cfg.writable_problem(root) or cfg.pass_env_problem()):
        return SetupResult(step.command, step.cwd, "refused", output=why)
    cwd.mkdir(parents=True, exist_ok=True)

    def hint(output: str) -> str:
        if databases and (more := _offline_database_hint(output)):
            return more
        if network and _NO_SOCKET.search(output):
            tcp = (
                "the sandbox has no Unix socket of a local database: use TCP on localhost "
                "(PGHOST=localhost, or the host 127.0.0.1)"
            )
            if after_agents or cfg.database_sockets:
                return tcp
            return f"{tcp}, or set new.setup.database_sockets (docs/CONFIGURATION.md)"
        if after_agents:  # the setting does not open them for this one
            return ""
        return setup_writable.hint(output, root.resolve(), [_cache(), *cfg.writable()])

    if cfg.sandbox and sandbox_backend() == "sandbox-exec":
        cache = _cache()
        # bubblewrap gives each command an empty /tmp and home; here it is a folder.
        with tempfile.TemporaryDirectory(dir=cache, prefix="tmp-", ignore_cleanup_errors=True) as t:
            env = _sandbox_env(cache, cfg, network=network, linked=bool(ro))
            opened, closed = cfg.writable(), [*cfg.dirs(), *ro]
            if after_agents:
                env |= _own_caches(str(Path(t) / "cache"), linked=bool(ro))
                opened, closed = [], [*closed, *opened]
            argv = setup_macos.argv(
                root.resolve(),
                cache,
                Path(t),
                step.command,
                ro=closed,
                rw=opened,
                env=env,
                network=network,
                cache_writable=not after_agents,
                databases=cfg.database_sockets and not after_agents,
                databases_only=databases,
            )
            return _execute(step, cwd, argv, _own_env(), cfg, deadline, hint)
    if cfg.sandbox:
        argv, own = sandbox_call(
            root,
            cwd,
            step.command,
            cfg,
            network=network,
            ro=ro,
            after_agents=after_agents,
            databases=databases,
        )
        return _execute(step, cwd, argv, own, cfg, deadline, hint, cfg.passed())
    # As in the sandbox: no compiled Python beside the project's own files.
    env = {**child_env(linked=bool(ro)), "PYTHONDONTWRITEBYTECODE": "1"}
    return _execute(step, cwd, [*_shell(), step.command], env, cfg, deadline)


def _own_env() -> dict[str, str]:
    """What the sandbox's own program starts with: nothing of the caller's shell. The sandbox
    hands on only what it is told to, but its first process keeps the environment that it was
    started with, and a command inside can read that in ``/proc/1/environ``."""
    return {"PATH": os.environ.get("PATH", os.defpath)}


def run_offline(
    command: str,
    root: Path,
    cfg: SetupConfig,
    deadline: float,
    *,
    ro: Iterable[Path] = (),
    linked: bool = False,
) -> SetupResult:
    """One command in bubblewrap **without** the network, whatever
    ``cfg.sandbox`` says. Only ``root`` is writable (not its ``.git`` and
    ``.llm-gate``); ``ro`` are more folders it may read, and ``linked``
    as for :func:`_sandbox_env`. ``refused`` when there is no bubblewrap."""
    step = SetupStep(command)
    if sandbox_backend() != "bwrap":
        return SetupResult(command, step.cwd, "refused", output="bubblewrap is not there")
    root, cache, cfg = root.resolve(), _cache(), replace(cfg, sandbox=True)
    env = _sandbox_env(cache, cfg, network=False, linked=linked)
    env |= _own_caches("/tmp/cache", linked=linked)
    argv = sandbox.argv(
        root, ["/bin/bash", "-c", command], ro=[*cfg.dirs(), cache, *ro], env=env, cwd=root
    )
    more: list[str] = []
    for own in (root / ".git", root / ".llm-gate"):
        if own.exists():
            more += ["--ro-bind", str(own), str(own)]
    at = argv.index("--")
    return _execute(step, root, [*argv[:at], *more, *argv[at:]], _own_env(), cfg, deadline)


def _execute(
    step: SetupStep,
    cwd: Path,
    argv: list[str],
    env: dict[str, str] | None,
    cfg: SetupConfig,
    deadline: float,
    hint: Callable[[str], str] = lambda _output: "",
    passed: Mapping[str, str] | None = None,
) -> SetupResult:
    """``hint``: a last line for the output of a command that failed, made from all of it.
    ``passed``: variables whose values are taken out of the output before anything else."""
    timeout = max(1.0, min(cfg.timeout_s, deadline - time.monotonic()))
    started = time.monotonic()
    try:
        proc = start_group(
            argv,
            cwd=cwd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
    except OSError as exc:
        return SetupResult(step.command, step.cwd, "failed", output=str(exc))
    timed_out = False
    try:
        out, _ = proc.communicate(timeout=timeout)
        stop_group(proc)  # what it left in the background
    except subprocess.TimeoutExpired:
        timed_out = True
        out = _kill(proc)
    except KeyboardInterrupt:
        _kill(proc)
        raise
    status = "timeout" if timed_out else "ok" if proc.returncode == 0 else "failed"
    text = setup_env.mask(out, passed or {}).decode("utf-8", errors="replace")
    shown = _cap(text, _OUTPUT).strip()
    if status != "ok" and (more := hint(text)):
        shown = f"{shown}\n{more}".strip()
    return SetupResult(
        step.command,
        step.cwd,
        status,
        None if timed_out else proc.returncode,
        round(time.monotonic() - started, 2),
        shown,
    )


def interpreter_problem(root: Path, cfg: SetupConfig) -> str:
    """Why no command of the sandbox could start the Python of an environment of the
    project; ``""`` = it could, as far as its links tell. ``.venv/bin/python`` leads to the
    Python that it was made from; one that uv brought lies in the home folder."""
    backend = sandbox_backend() if cfg.sandbox else ""
    if not backend:
        return ""
    root = root.resolve()
    opened = [root, cache_dir().resolve(), *(d.resolve() for d in cfg.dirs()), *cfg.writable()]
    home = Path.home().resolve()

    def readable(p: Path) -> bool:
        if any(setup_writable.within(p, d) for d in opened):
            return True
        if backend == "bwrap":
            return any(p.is_relative_to(d) for d in _BWRAP_SEES)
        return not any(p.is_relative_to(d) for d in (*setup_macos.HIDDEN, home))

    def found(link: Path) -> bool:
        if readable(link.parent.resolve()):
            return True
        # bubblewrap has the system's own links, and a tool folder also under a linked name.
        return backend == "bwrap" and (link in cfg.dirs() or str(link) in _BWRAP_SEES)

    for rel in dependency_dirs(root):
        python = root / rel / "bin" / "python"
        if Path(rel).name != ".venv" or not python.exists():
            continue
        # Each link on the way counts, not only its end: uv links `cpython-3.12-…` to the
        # release that it stands for.
        at, real, installs = python, python.resolve(), list[Path]()
        for _ in range(40):
            installs += [p.parent for p in (at, *at.parents) if p.is_symlink() and not found(p)]
            if not at.is_symlink():
                break
            at = Path(os.path.normpath(at.parent / os.readlink(at)))
        if not readable(real):
            installs.append(real.parent.parent)
        if not installs:
            continue
        folder = Path(os.path.commonpath(installs))
        add = (
            ""
            if setup_writable.within(home, folder)
            else f"add {setup_writable.shown(folder)} to new.setup.tool_dirs in agent.yaml, or "
        )
        return (
            f"{rel}/bin/python leads to {setup_writable.shown(real)}, which the sandbox does not "
            f"let a command read, so nothing could run with it: {add}make the environment again "
            "with a Python of the system"
        )
    return ""


Runner = Callable[[SetupStep, Path, SetupConfig, float], SetupResult]


def step_key(step: SetupStep) -> str:
    """How an approval names a step: the same command in another folder is another one."""
    return json.dumps([step.cwd, step.command])


def run_setup(
    steps: list[SetupStep],
    root: Path,
    cfg: SetupConfig,
    *,
    approved: list[str],
    base: Mapping[str, Any],
    user_file: Path,
    deadline: float,
    runner: Runner = run_step,
    done: Callable[[SetupStep], None] = lambda _s: None,
) -> list[SetupResult]:
    """Run the steps in order and stop at the first that is not ``ok``. Only a
    step whose :func:`step_key` is in ``approved`` runs, and only if the policy does not refuse it.
    ``done`` hears of every step that succeeded."""
    out: list[SetupResult] = []
    for step in steps:
        why = "" if step_key(step) in approved else "nobody approved this command"
        why = why or sandbox_problem(cfg) or refusal(step.command, root, base, user_file, step.cwd)
        if why:
            out.append(SetupResult(step.command, step.cwd, "refused", output=why))
            return out
        res = runner(step, root, cfg, deadline)
        out.append(res)
        if res.status != "ok":
            return out
        done(step)
    return out


# -- what the commands left behind -----------------------------------------------------------


def drop_nested_repos(root: Path, within: Path | None = None) -> list[str]:
    """Some generators start a repository of their own. In a project that began
    empty those are leftovers: the project is one repository. ``within``: only
    this folder of it began empty."""
    gone = []
    for folder, dirs, files in os.walk(within or root):
        here = Path(folder)
        if here != root and (".git" in dirs or ".git" in files):
            p = here / ".git"
            if p.is_dir() and not p.is_symlink():
                shutil.rmtree(p)
            else:
                p.unlink()
            gone.append(here.relative_to(root).as_posix())
        dirs[:] = [d for d in dirs if d not in (".git", ".venv", "node_modules")]
    return gone


def dependency_dirs(root: Path) -> list[str]:
    """Installed dependencies (``.venv``, ``node_modules``, ``.dart_tool`` of a Dart or
    Flutter package), to be linked into the worktrees the agents work in."""
    out = []
    for folder, dirs, files in os.walk(root):
        here = Path(folder)
        names = (".venv", "node_modules", *([".dart_tool"] if "pubspec.yaml" in files else []))
        out += [(here / d).relative_to(root).as_posix() for d in dirs if d in names]
        skipped = (".git", ".venv", "node_modules", ".dart_tool", "target")
        dirs[:] = [d for d in dirs if d not in skipped]
    return sorted(out)


#: Where a project names folders that git ignores and that its worktrees need: ``links: [web/built]``.
LINKS_FILE = ".llm-gate/links.yaml"


def named_links(project: Path) -> tuple[list[str], list[str]]:
    """The folders that :data:`LINKS_FILE` names, to be linked like what is installed, and
    what to say about those that are not there. :class:`WorkspaceError`: the file, or a folder
    in it, cannot be meant. A project may be somebody else's: what it names gets no further
    than its own folder, and holds nothing that git shows or that looks like a secret."""
    if not os.path.lexists(project / LINKS_FILE):
        return [], []
    links, said = [], []
    for text in _named(project):
        p = PurePosixPath(text)
        try:
            if why := _not_linkable(project, p):
                raise WorkspaceError(f"{LINKS_FILE}: {text!r} {why}")
        except OSError as exc:
            raise WorkspaceError(f"{LINKS_FILE}: {text!r} cannot be read: {exc}") from exc
        if (project / p).is_dir():
            links.append(p.as_posix())
        else:
            said.append(
                f"{p} is not in the worktree: {LINKS_FILE} names it, and there is no such folder "
                "in the project. A check that needs it fails; build it first"
            )
    # One that lies in another comes with it.
    links = [d for d in links if not {x.as_posix() for x in PurePosixPath(d).parents} & {*links}]
    return list(dict.fromkeys(links)), list(dict.fromkeys(said))


def _named(project: Path) -> list[str]:
    try:
        data = plainyaml.load(plainfile.read_text(project, LINKS_FILE))
    except OSError as exc:
        raise WorkspaceError(f"{LINKS_FILE} must be a regular file, behind no link") from exc
    except ValueError as exc:  # also what is not UTF-8
        raise WorkspaceError(f"{LINKS_FILE}: {exc}") from exc
    data = {} if data is None else data
    if not isinstance(data, dict):
        raise WorkspaceError(f"{LINKS_FILE}: a mapping with the key links is needed")
    if unknown := [str(k) for k in data if k != "links"]:
        raise WorkspaceError(f"{LINKS_FILE}: unknown keys: {', '.join(unknown)}")
    names = data.get("links")
    names = [] if names is None else names
    if not isinstance(names, list) or not all(isinstance(x, str) for x in names):
        raise WorkspaceError(f"{LINKS_FILE}: links must be a list of folders")
    return names


def _not_linkable(project: Path, p: PurePosixPath) -> str:
    """Why the project may not name the folder ``p``; ``""`` = it may, if it is there."""
    kept = {".git", ".llm-gate"} & {x.casefold() for x in p.parts}
    if p.is_absolute() or not p.parts or ".." in p.parts or kept:
        return "is not a folder below the project's root"
    for step in (*reversed(p.parents), p):
        if (project / step).is_symlink():
            return "is a link" if step == p else f"cannot be linked: {step} is a link"
    folder = project / p
    if not os.path.lexists(folder):
        return ""
    if not folder.is_dir():
        return "is no folder"
    inside = ("-z", "--", f":(literal){p}")
    if git(project, "ls-files", "-c", *inside).stdout:
        return "cannot be linked: git tracks files in it"
    if git(project, "ls-files", "-o", "--exclude-standard", *inside).stdout:
        return "cannot be linked: git does not ignore what is in it"
    for at, dirs, files in os.walk(folder):
        for n in (*dirs, *files):
            name = (Path(at) / n).relative_to(project)
            if is_forbidden(name):
                return f"cannot be linked: it holds {name.as_posix()}, a file for secrets"
    return ""


#: What one run links: folders, ``auto``, or ``None`` = by the setting ``worktree.link``.
Links = list[str] | Literal["auto"] | None


def links_given(project: Path, given: Sequence[str]) -> Links:
    """What the options ``--link`` ask for; :class:`WorkspaceError` when they cannot be meant."""
    if not given:
        return None
    if "auto" in given or "none" in given:
        if len(given) > 1:
            raise WorkspaceError(f"--link: {' and '.join(given)}: auto or none stands alone")
        return "auto" if given[0] == "auto" else []
    root = project.resolve()
    out: list[str] = []
    for text in given:
        p = PurePosixPath(text)
        if p.is_absolute() or not p.parts or ".." in p.parts or p.parts[0] == ".git":
            raise WorkspaceError(f"--link: {text!r} is not a folder below the project's root")
        # The folder itself may be a link to elsewhere, as an environment often is.
        parent = (root / p).parent.resolve()
        if parent != root and root not in parent.parents:
            raise WorkspaceError(f"--link: {text!r} leads out of the project")
        if not (root / p).is_dir():
            raise WorkspaceError(f"--link: {text!r}: there is no such folder in {project}")
        out.append(p.as_posix())
    return list(dict.fromkeys(out))


def links_wanted(given: Links, configured: list[str] | None) -> list[str] | None:
    """For :func:`worktree_links`: what the run was given, else the setting."""
    return configured if given is None else None if given == "auto" else given


def unlinked_hint(project: Path, given: Links, configured: list[str] | None) -> str:
    """Said when checks fail before any work: what is installed and would be linked by
    ``auto``, but not by the list of ``worktree.link``. ``""`` = nothing, or no such list."""
    if given is not None or configured is None:
        return ""
    named = {PurePosixPath(c) for c in configured}
    try:
        auto = [PurePosixPath(d) for d in worktree_links(project, None)[0]]
    except WorkspaceError:  # of the project's own list, which this run did not ask for
        return ""
    missing = [d.as_posix() for d in auto if not named & {d, *d.parents}]
    if not missing:
        return ""
    more = f" and {len(missing) - 5} more" if len(missing) > 5 else ""
    return (
        f"installed but not linked into the worktree: {', '.join(missing[:5])}{more}, because "
        "worktree.link in agent.yaml names a list; --link auto links what is installed for this run"
    )


def worktree_links(project: Path, configured: list[str] | None) -> tuple[list[str], list[str]]:
    """The folders to link into a worktree of ``project``, and what to say about those that
    are not. ``configured``: ``worktree.link``; ``None`` = auto, by the rule of ``llm-gate
    new`` and ``add``: what is installed (:func:`dependency_dirs`), but nothing that would
    make tests run the project's own sources instead of the worktree's, and what the project
    names (:func:`named_links`)."""
    if configured is not None or not is_repo(project):
        return list(configured or []), []
    names = git(project, "ls-files", "-coz", "--exclude-standard").stdout.split("\0")
    # Not below what git leaves out, nor in another repository: a worktree has none of it.
    there = {p.as_posix() for n in names if n for p in PurePosixPath(n).parents}
    links, said, stale_ones = list[str](), list[str](), set[str]()
    for d in dependency_dirs(project):
        if PurePosixPath(d).parent.as_posix() not in there:
            continue
        if stale := stale_sources(project, [d]):
            stale_ones.add(d)
            said.append(
                f"{d} is not in the worktree: the project itself is installed in it ({stale[0]}), "
                "so tests would run the old code. A check that needs it fails; install the "
                "dependencies only, or name it in worktree.link"
            )
        else:
            links.append(d)
    named, missing = named_links(project)
    links += [d for d in named if d not in stale_ones and d not in links]
    return links, [*said, *missing]


def stale_sources(root: Path, linked: list[str]) -> list[str]:
    """Places where installed dependencies point back at the project's own
    sources. A worktree shares those folders, so its tests would import the
    *old* code and judge the wrong thing."""
    root = root.resolve()
    out: list[str] = []

    def own(p: Path) -> bool:
        real = p.resolve()
        inside = real == root or root in real.parents
        return inside and not any(x in (".venv", "node_modules") for x in real.parts)

    for rel in linked:
        base = root / rel
        if base.name == ".venv":
            for pth in base.glob("lib/python*/site-packages/*.pth"):
                for line in pth.read_text(encoding="utf-8", errors="replace").splitlines():
                    if line.strip().startswith("/") and own(Path(line.strip())):
                        out.append(pth.relative_to(root).as_posix())
                        break
            for info in base.glob("lib/python*/site-packages/*.dist-info/direct_url.json"):
                text = info.read_text(encoding="utf-8", errors="replace").replace(" ", "")
                if '"editable":true' in text and f"file://{root}" in text:
                    out.append(info.relative_to(root).as_posix())
        else:
            for p in [*base.glob("*"), *base.glob("@*/*")]:
                if p.is_symlink() and own(p):
                    out.append(p.relative_to(root).as_posix())
    return sorted(set(out))


__all__ = [
    "INSTALLERS",
    "LINKS_FILE",
    "PROBED",
    "Links",
    "SetupConfig",
    "SetupResult",
    "dependency_dirs",
    "drop_nested_repos",
    "interpreter_problem",
    "link_hops",
    "links_given",
    "links_wanted",
    "missing_programs",
    "named_links",
    "programs",
    "refusal",
    "run_offline",
    "run_setup",
    "run_step",
    "sandbox_argv",
    "sandbox_backend",
    "sandbox_call",
    "sandbox_problem",
    "shipped_install_denies",
    "stale_sources",
    "step_key",
    "through_links",
    "unlinked_hint",
    "worktree_links",
]

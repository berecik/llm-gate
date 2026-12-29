# SPDX-License-Identifier: AGPL-3.0-or-later
"""Run a command on a task's repo copy in bubblewrap, without network.

The sandbox sees the system read-only (``/usr``, ``/etc``, the libraries), the
task's work directory read-write, a private ``/tmp``, and the read-only paths
the caller names (a test virtualenv). Nothing else of ``$HOME`` is visible, so
the live repo, the RAG store, secrets and other repos cannot leak in, and the
network namespace is empty. A wall-clock limit kills the whole process tree.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

SYSTEM_RO = ("/usr", "/etc", "/opt")
SYSTEM_LINKS = (
    ("usr/bin", "/bin"),
    ("usr/lib", "/lib"),
    ("usr/lib", "/lib64"),
    ("usr/bin", "/sbin"),
)
OUTPUT_LIMIT = 64_000
#: What every command in the sandbox has, unless the caller says otherwise.
BASE_ENV = {
    "PATH": "/usr/local/bin:/usr/bin:/bin",
    "HOME": "/tmp",
    "LANG": "C.UTF-8",
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONHASHSEED": "0",
    "TZ": "UTC",
    "CARGO_NET_OFFLINE": "true",
    "PIP_NO_INDEX": "1",
}


@dataclass(frozen=True)
class Result:
    returncode: int
    output: str
    timed_out: bool
    seconds: float


def available() -> bool:
    return shutil.which("bwrap") is not None


def argv(
    workdir: Path,
    cmd: Sequence[str],
    *,
    ro: Sequence[Path] = (),
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
    network: bool = False,
    under: Sequence[str] = (),
    whole: bool = False,
) -> list[str]:
    """The bwrap command line for ``cmd`` (exposed for tests). ``under``: more mounts, before
    ``ro`` and the work directory. ``whole``: the whole file system read-only, not only the
    system's folders (``/tmp`` is still its own)."""
    out = [
        "bwrap",
        "--die-with-parent",
        "--new-session",
        "--unshare-pid",
        "--unshare-ipc",
        "--unshare-uts",
        "--unshare-cgroup-try",
    ]
    if not network:
        out.append("--unshare-net")
    for sys_dir in ("/",) if whole else SYSTEM_RO:
        if Path(sys_dir).exists():
            out += ["--ro-bind", sys_dir, sys_dir]
    for target, link in () if whole else SYSTEM_LINKS:
        out += ["--symlink", target, link]
    out += [
        "--proc",
        "/proc",
        "--dev",
        "/dev",
        "--tmpfs",
        "/tmp",
    ]
    out += [] if whole else ["--dir", "/run", "--tmpfs", "/home"]
    out += under
    for p in ro:
        rp = Path(p).resolve()
        out += ["--ro-bind", str(rp), str(rp)]
        if Path(p) != rp:  # keep the unresolved spelling too
            out += ["--ro-bind", str(rp), str(Path(p).absolute())]
    wd = workdir.resolve()
    out += ["--bind", str(wd), str(wd), "--chdir", str((cwd or workdir).resolve()), "--clearenv"]
    for k, v in {**BASE_ENV, **(env or {})}.items():
        out += ["--setenv", k, v]
    out += ["--", *cmd]
    return out


def run(
    workdir: Path,
    cmd: Sequence[str],
    *,
    timeout_s: float,
    ro: Sequence[Path] = (),
    env: Mapping[str, str] | None = None,
    cwd: Path | None = None,
    output_limit: int = OUTPUT_LIMIT,
    stdin: bytes | None = None,
) -> Result:
    """Run ``cmd`` sandboxed; output is truncated to its last ``output_limit`` chars.
    ``stdin`` is what the command reads (default: the caller's own input)."""
    import time

    full = argv(workdir, cmd, ro=ro, env=env, cwd=cwd)
    t0 = time.monotonic()
    proc = subprocess.Popen(
        full,
        stdin=None if stdin is None else subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        # Not the caller's: a command inside can read /proc/1/environ, which is bwrap's own.
        env={"PATH": os.environ.get("PATH", os.defpath)},
    )
    try:
        raw, _ = proc.communicate(stdin, timeout=timeout_s)
        timed_out = False
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, 9)
        except ProcessLookupError:
            pass
        raw, _ = proc.communicate()
        timed_out = True
    except BaseException:  # Ctrl-C does not reach a session of its own
        proc.kill()  # the process namespace ends with it
        raise
    text = raw.decode("utf-8", "replace")
    if len(text) > output_limit:
        text = "…(truncated)…\n" + text[-output_limit:]
    return Result(
        proc.returncode if not timed_out else -9, text, timed_out, round(time.monotonic() - t0, 2)
    )

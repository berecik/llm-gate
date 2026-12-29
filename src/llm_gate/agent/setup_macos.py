# SPDX-License-Identifier: AGPL-3.0-or-later
"""The setup sandbox on macOS: ``sandbox-exec`` with a profile of our own.

**Written from documentation, and hardly run.** In one live run on macOS (Apple silicon,
December 2026) the system accepted the profile, and a write outside the project was denied.
Everything else here is still untested live. ``sandbox-exec(1)`` calls itself deprecated,
and Apple does not document the profile language for others. It still ships, and other
coding agents use it the same way.

The profile denies everything, then allows what a package manager needs:

* reading the system, but not ``/Users``, ``/Volumes`` or the shared temporary
  folders, apart from the project, the package cache, ``new.setup.tool_dirs`` and
  ``new.setup.writable_dirs``;
* writing in the project, the package cache and ``new.setup.writable_dirs``,
  except the project's ``.git`` and ``.llm-gate``;
* TCP and UDP to anywhere. Of the Unix sockets only the resolver's: a container
  engine listens on one, and whoever reaches it has all of the user's files. With
  ``new.setup.database_sockets`` also those of a local PostgreSQL or MySQL, by their usual
  names, to connect to. A generator with ``network: database`` gets these and nothing else of
  the network; that was never tried on a Mac.

A rule the system does not know makes ``sandbox-exec`` fail, so nothing runs
outside the sandbox by mistake. Everything here is a pure function of its
arguments except :func:`available`.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

SANDBOX_EXEC = "/usr/bin/sandbox-exec"
#: Where package managers live on Apple silicon, before the system's folders.
HOMEBREW_PATH = ("/opt/homebrew/bin",)
#: Not readable: people's files, other disks, other programs' temporary files.
HIDDEN = ("/Users", "/Volumes", "/private/tmp", "/private/var/tmp", "/private/var/folders")

# Services a command may talk to: user and group names, the DNS and proxy
# settings, certificate checks. Not on the list, on purpose: LaunchServices,
# launchd and Apple Events (they start programs outside the sandbox) and
# SecurityServer (the keychain).
_SERVICES = (
    "com.apple.system.opendirectoryd.libinfo",
    "com.apple.system.opendirectoryd.membership",
    "com.apple.bsd.dirhelper",
    "com.apple.system.logger",
    "com.apple.system.notification_center",
    "com.apple.SystemConfiguration.DNSConfiguration",
    "com.apple.SystemConfiguration.configd",
    "com.apple.trustd.agent",
    "com.apple.ocspd",
)


_NETWORK = """\
(allow network-outbound (remote ip "*:*"))
(allow network-outbound (literal "/private/var/run/mDNSResponder"))
(allow network-bind (local ip "*:*"))
(allow network-inbound (local ip "*:*"))
"""
# `new.setup.database_sockets`. As setup_run.DATABASE_SOCKETS.
_DATABASES = """\
(allow network-outbound (regex #"^(/private)?/tmp/\\.s\\.PGSQL\\.[0-9]+$"))
(allow network-outbound (regex #"^(/private)?/var/run/postgresql/\\.s\\.PGSQL\\.[0-9]+$"))
(allow network-outbound (literal "/tmp/mysql.sock") (literal "/private/tmp/mysql.sock"))
"""


def available() -> bool:
    return sys.platform == "darwin" and os.access(SANDBOX_EXEC, os.X_OK)


def profile(
    n_readonly: int,
    n_parents: int,
    n_writable: int = 0,
    *,
    network: bool = True,
    cache_writable: bool = True,
    databases: bool = False,
    databases_only: bool = False,
    n_kept: int = 0,
    n_closed: int = 0,
    n_hidden: int = 0,
    n_fixed: int = 0,
    whole: bool = False,
) -> str:
    """The profile's text. Paths come in as parameters (``-D``), never as text.
    The last rule that matches wins, so the order counts. ``databases_only``: the sockets of
    databases and no network, whatever ``network`` says."""
    readonly = "".join(f' (subpath (param "RO_{i}"))' for i in range(n_readonly))
    writable = "".join(f' (subpath (param "RW_{i}"))' for i in range(n_writable))
    kept = "".join(f' (literal (param "RW_{i}"))' for i in range(n_writable))
    parents = "".join(f' (literal (param "PARENT_{i}"))' for i in range(n_parents))
    hidden = " ".join(f'(subpath "{p}")' for p in HIDDEN)
    services = " ".join(f'(global-name "{s}")' for s in _SERVICES)
    online = _NETWORK + (_DATABASES if databases else "") if network else ""
    online = _DATABASES if databases_only else online
    own = "CACHE" if cache_writable else "TMP"  # the second lies in the first
    hide = "" if whole else f'(deny file-read* {hidden} (subpath (param "HOME_DIR")))'
    hide += "".join(f'\n(deny file-read* (subpath (param "HIDDEN_{i}")))' for i in range(n_hidden))
    last = "".join(f'(deny file-write* (subpath (param "KEPT_{i}")))\n' for i in range(n_kept))
    last += "".join(
        f'(deny file-read* file-write* (subpath (param "CLOSED_{i}")))\n' for i in range(n_closed)
    )
    last += "".join(
        f'(deny file-write-unlink (literal (param "FIXED_{i}")))\n' for i in range(n_fixed)
    )
    return f"""\
(version 1)
(deny default)
(allow process-exec)
(allow process-fork)
(allow signal (target same-sandbox))
(allow process-info* (target same-sandbox))
(allow sysctl-read)
(deny sysctl-read (sysctl-name-prefix "kern.procargs"))
(allow ipc-posix-sem)
(allow mach-lookup {services})
(allow file-read* file-map-executable)
{hide}
(allow file-read-metadata{parents})
(allow file-read* (subpath (param "PROJECT")) (subpath (param "CACHE")){readonly}{writable})
(allow file-write* (subpath (param "PROJECT")) (subpath (param "{own}")){writable})
(deny file-write* (subpath (param "GIT")) (subpath (param "RULES")))
(deny file-write-unlink (literal (param "PROJECT")) (literal (param "CACHE")){kept})
(allow file-write-data file-ioctl (literal "/dev/null") (literal "/dev/zero"))
(allow system-socket (require-all (socket-domain AF_SYSTEM) (socket-protocol 2)))
{online}{last}"""


def argv(
    root: Path,
    cache: Path,
    tmp: Path,
    command: str,
    *,
    ro: Sequence[Path] = (),
    rw: Sequence[Path] = (),
    env: Mapping[str, str] | None = None,
    home: Path | None = None,
    network: bool = True,
    cache_writable: bool = True,
    databases: bool = False,
    databases_only: bool = False,
    kept: Sequence[Path] = (),
    closed: Sequence[Path] = (),
    hidden: Sequence[Path] = (),
    fixed: Sequence[Path] = (),
    whole: bool = False,
) -> list[str]:
    """The ``sandbox-exec`` command line. ``root``, ``cache`` and ``tmp`` (an
    empty folder in the cache, the command's home and temporary folder) are
    real paths: the sandbox compares paths after links are followed. ``ro`` and ``rw`` are
    more folders it may read, and read and write. ``cache_writable=False``: of the cache
    only ``tmp`` is writable. ``databases``: it may connect to a local database server's
    socket, if it has the network; ``databases_only``: to that and to nothing else. ``kept``: not writable, ``closed``: not readable either,
    wherever they are. ``hidden``: not readable, but for what of them ``ro``, ``rw``, ``root``
    and ``cache`` name. ``fixed``: folders that cannot be renamed or removed. ``whole``: it reads all files but those."""
    readonly = [p.resolve() for p in ro]
    writable = [p.resolve() for p in rw]
    # Programs look at each folder above the one they work in.
    parents = sorted({q for p in (root, cache, *readonly, *writable) for q in p.parents})
    params = {
        "PROJECT": root,
        "CACHE": cache,
        **({} if cache_writable else {"TMP": tmp}),
        "GIT": root / ".git",
        "RULES": root / ".llm-gate",
        "HOME_DIR": (home or Path.home()).resolve(),
        **{f"RO_{i}": p for i, p in enumerate(readonly)},
        **{f"RW_{i}": p for i, p in enumerate(writable)},
        **{f"PARENT_{i}": p for i, p in enumerate(parents)},
        **{f"KEPT_{i}": p for i, p in enumerate(kept)},
        **{f"CLOSED_{i}": p for i, p in enumerate(closed)},
        **{f"HIDDEN_{i}": p.resolve() for i, p in enumerate(hidden)},
        **{f"FIXED_{i}": p for i, p in enumerate(fixed)},
    }
    counts = (len(readonly), len(parents), len(writable))
    text = profile(
        *counts,
        network=network,
        cache_writable=cache_writable,
        databases=databases,
        databases_only=databases_only,
        n_kept=len(kept),
        n_closed=len(closed),
        n_hidden=len(hidden),
        n_fixed=len(fixed),
        whole=whole,
    )
    out = [SANDBOX_EXEC, "-p", text]
    for k, v in params.items():
        out += ["-D", f"{k}={v}"]
    base = {
        "HOME": str(tmp),
        "TMPDIR": str(tmp),
        "LANG": "en_US.UTF-8",
        "PYTHONDONTWRITEBYTECODE": "1",
        "TZ": "UTC",
    }
    # `env -i`: the command must not inherit tokens from this process.
    out += ["/usr/bin/env", "-i", *(f"{k}={v}" for k, v in {**base, **(env or {})}.items())]
    return [*out, "/bin/bash", "-c", command]


__all__ = ["HIDDEN", "HOMEBREW_PATH", "SANDBOX_EXEC", "argv", "available", "profile"]

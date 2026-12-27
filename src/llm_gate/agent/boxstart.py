# SPDX-License-Identifier: AGPL-3.0-or-later
"""Start bubblewrap for a worker's command (:mod:`.contained`) with what namespaces do not
separate shut: the keys that the kernel keeps for a user (``keyctl``), and, for a command that
fetches, unix sockets. A socket with an *abstract* name belongs to the network and not to the
file system, so with the network of the machine every program that listens on one could be
reached, and it works with all rights of the user.

:meth:`.Box.started` runs this file on its own (``python -I -S``, standard library only):
``boxstart.py keys|sockets bwrap …``. It takes a new, empty session keyring, gives bubblewrap a
seccomp filter as an open file, and becomes bubblewrap.
"""

from __future__ import annotations

import os
import struct
import sys

_ALLOW, _ERRNO = 0x7FFF0000, 0x00050000  # linux/seccomp.h
_EPERM, _ENOSYS, _EAFNOSUPPORT = 1, 38, 97
_LOAD, _EQUAL, _AT_LEAST, _AND, _RETURN = 0x20, 0x15, 0x35, 0x54, 0x06  # linux/filter.h
_NR, _ARCH, _ARG0, _ARG1 = 0, 4, 16, 24  # struct seccomp_data, the low halves
_AF_UNIX, _SOCK_DGRAM, _SOCK_RAW = 1, 2, 3
_IO_URING_SETUP = 425  # it makes sockets that no filter sees
_JOIN_SESSION_KEYRING = 1

#: Each kind of program that the processor runs, by its number in linux/audit.h:
#: (add_key, request_key, keyctl), socket, socketpair, socketcall (0 = there is none).
_X86 = (
    (0xC000003E, (248, 249, 250), 41, 53, 0),
    (0x40000003, (286, 287, 288), 359, 360, 102),
)
_ARM = (
    (0xC00000B7, (217, 218, 219), 198, 199, 0),
    (0x40000028, (309, 310, 311), 281, 288, 102),
)
MACHINES = {"x86_64": _X86, "aarch64": _ARM}


def program(machine: str, *, sockets: bool) -> bytes:
    """The filter. ``sockets``: no unix sockets either, but pairs that are connected already,
    which programs use to talk to those they start."""

    def op(code: int, k: int, yes: int = 0, no: int = 0) -> bytes:
        return struct.pack("=HBBI", code, yes, no, k)

    def refuse(number: int, error: int) -> bytes:
        return op(_EQUAL, number, 0, 1) + op(_RETURN, _ERRNO | error)

    out = b""
    for arch, keys, socket, pair, call in MACHINES[machine]:
        body = op(_LOAD, _NR)
        if arch == 0xC000003E:  # the same calls under other numbers (x32)
            body += op(_AT_LEAST, 0x40000000, 0, 1) + op(_RETURN, _ERRNO | _ENOSYS)
        for number in keys:
            body += refuse(number, _EPERM)
        if sockets:
            body += refuse(_IO_URING_SETUP, _ENOSYS)
            if call:  # what it is asked for stands in memory, where no filter looks
                body += refuse(call, _ENOSYS)
            body += op(_EQUAL, socket, 0, 3) + op(_LOAD, _ARG0)
            body += refuse(_AF_UNIX, _EAFNOSUPPORT)
            # Not a socket(AF_UNIX): the number is loaded again for the next question.
            body += op(_LOAD, _NR)
            # One of a pair for datagrams could be sent elsewhere.
            body += op(_EQUAL, pair, 0, 5) + op(_LOAD, _ARG1) + op(_AND, 0xF)
            body += op(_EQUAL, _SOCK_DGRAM, 1, 0) + op(_EQUAL, _SOCK_RAW, 0, 1)
            body += op(_RETURN, _ERRNO | _EAFNOSUPPORT)
        body += op(_RETURN, _ALLOW)
        out += op(_LOAD, _ARCH) + op(_EQUAL, arch, 0, len(body) // 8) + body
    return out + op(_RETURN, _ERRNO | _ENOSYS)


def _new_keyring(machine: str) -> None:
    import ctypes

    libc = ctypes.CDLL(None, use_errno=True)
    number = MACHINES[machine][0][1][2]
    if libc.syscall(ctypes.c_long(number), ctypes.c_long(_JOIN_SESSION_KEYRING), None) < 0:
        error = ctypes.get_errno()
        if error != _ENOSYS:  # a kernel without keys has none to protect
            raise OSError(error, f"no keyring of its own: {os.strerror(error)}")


def main(argv: list[str]) -> None:
    what, command = argv[0], argv[1:]
    machine = os.uname().machine
    try:
        _new_keyring(machine)
        fd = os.memfd_create("filter", 0)  # inherited
        os.write(fd, program(machine, sockets=what == "sockets"))
        os.lseek(fd, 0, os.SEEK_SET)
        os.execvp(command[0], [command[0], "--seccomp", str(fd), *command[1:]])
    except (OSError, KeyError) as exc:
        sys.exit(f"the sandbox does not start: {exc}")


if __name__ == "__main__":
    main(sys.argv[1:])

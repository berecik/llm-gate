# SPDX-License-Identifier: AGPL-3.0-or-later
"""Who may talk to whom: sets of addresses, and requests that carry a token, which stay
with the server they were made for."""

from __future__ import annotations

import ipaddress
import urllib.request
from collections.abc import Sequence


def refuse_redirects(req: urllib.request.Request) -> urllib.request.Request:
    """Make ``urllib`` answer a redirect of ``req`` with :class:`HTTPError`.

    urllib repeats every header, ``Authorization`` too, to whatever host a
    redirect names. It counts the addresses it was sent to in ``redirect_dict``
    and stops at ``max_redirections``; here that count is full from the start,
    which holds for every opener the request is given to."""
    most = urllib.request.HTTPRedirectHandler.max_redirections
    setattr(req, "redirect_dict", dict.fromkeys(map(str, range(most)), 1))  # noqa: B010 — not in the type stubs
    return req


class NetSet:
    """Addresses and networks (``127.0.0.1``, ``192.168.1.0/24``, ``::1``);
    ``addr in netset`` — an IPv4-mapped IPv6 caller counts as its IPv4."""

    def __init__(self, items: Sequence[str]) -> None:
        self._nets = [ipaddress.ip_network(str(i).strip(), strict=False) for i in items]

    def __contains__(self, addr: object) -> bool:
        try:
            ip = ipaddress.ip_address(str(addr).split("%")[0])
        except ValueError:
            return False
        if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
            ip = ip.ipv4_mapped
        return any(ip.version == n.version and ip in n for n in self._nets)


__all__ = ["NetSet", "refuse_redirects"]

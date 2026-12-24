# SPDX-License-Identifier: AGPL-3.0-or-later
"""Requests that carry a token stay with the server they were made for."""

from __future__ import annotations

import urllib.request


def refuse_redirects(req: urllib.request.Request) -> urllib.request.Request:
    """Make ``urllib`` answer a redirect of ``req`` with :class:`HTTPError`.

    urllib repeats every header, ``Authorization`` too, to whatever host a
    redirect names. It counts the addresses it was sent to in ``redirect_dict``
    and stops at ``max_redirections``; here that count is full from the start,
    which holds for every opener the request is given to."""
    most = urllib.request.HTTPRedirectHandler.max_redirections
    setattr(req, "redirect_dict", dict.fromkeys(map(str, range(most)), 1))  # noqa: B010 — not in the type stubs
    return req


__all__ = ["refuse_redirects"]

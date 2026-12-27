# SPDX-License-Identifier: AGPL-3.0-or-later
"""YAML that somebody else wrote: a file of a project, or of a package it uses.

A few lines with aliases (``*name``) can stand for gigabytes. Loading them is cheap, since
the parts are shared, and the first ``str()`` of the result writes them all out. So an
alias is refused here, and so is a text that is larger than any such file needs to be.
"""

from __future__ import annotations

from typing import Any

import yaml

MAX_CHARS = 300_000


class PlainYamlError(ValueError):
    """Not readable, or not read; the message says why."""


class _Loader(yaml.SafeLoader):
    def compose_node(self, parent: Any, index: Any) -> Any:
        # The stubs of some versions leave these two untyped; ``Any`` reads the same in all.
        events: Any = self
        if events.check_event(yaml.AliasEvent):
            line = events.peek_event().start_mark.line + 1
            raise PlainYamlError(f"line {line} uses a YAML alias (*name), which is not read here")
        return super().compose_node(parent, index)


def load(text: str, *, limit: int = MAX_CHARS) -> Any:
    """The data of one YAML document; :class:`PlainYamlError` for anything else."""
    if len(text) > limit:
        raise PlainYamlError(f"it has more than {limit} characters")
    try:
        return yaml.load(text, Loader=_Loader)
    except PlainYamlError:
        raise
    except (yaml.YAMLError, ValueError, RecursionError) as exc:  # ValueError: a bad date
        raise PlainYamlError(f"it is no YAML that can be read: {str(exc)[:300]}") from exc


def load_all(text: str) -> list[Any]:
    """The data of every document of a YAML stream, under the same limits."""
    if len(text) > MAX_CHARS:
        raise PlainYamlError(f"it has more than {MAX_CHARS} characters")
    try:
        return list(yaml.load_all(text, Loader=_Loader))
    except PlainYamlError:
        raise
    except (yaml.YAMLError, ValueError, RecursionError) as exc:
        raise PlainYamlError(f"it is no YAML that can be read: {str(exc)[:300]}") from exc


__all__ = ["MAX_CHARS", "PlainYamlError", "load", "load_all"]

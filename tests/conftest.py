# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shared test baseline.

Tests are hermetic: every ``LLM_GATE_*`` and legacy ``BLAZEN_*`` variable of the
caller's shell is dropped, configs resolve from the package defaults only, and
the state, runtime and XDG directories point into a throw-away directory, so a
developer box that also *runs* llm-gate never steers a test (nor is written by
one). The process-wide i18n catalog cache is reset between tests.
"""

from __future__ import annotations

import os
import tempfile
from collections.abc import Iterator
from pathlib import Path

import pytest

from llm_gate.config import PACKAGE_DEFAULTS

for _k in [k for k in os.environ if k.startswith(("LLM_GATE_", "BLAZEN_"))]:
    del os.environ[_k]
_SCRATCH = Path(tempfile.mkdtemp(prefix="llm-gate-test-"))
os.environ["LLM_GATE_CONFIG_ROOT"] = str(PACKAGE_DEFAULTS)
os.environ["LLM_GATE_RUNTIME_DIR"] = str(_SCRATCH / "run")
os.environ["LLM_GATE_STATE_DIR"] = str(_SCRATCH / "state")
os.environ["XDG_CONFIG_HOME"] = str(_SCRATCH / "config")
os.environ["XDG_DATA_HOME"] = str(_SCRATCH / "data")
os.environ["XDG_RUNTIME_DIR"] = str(_SCRATCH / "xdg-run")


@pytest.fixture(autouse=True)
def _reset_i18n_cache() -> Iterator[None]:
    from llm_gate import i18n

    i18n._CATALOG = None
    yield
    i18n._CATALOG = None

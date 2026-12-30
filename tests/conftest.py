# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shared test baseline.

Tests are hermetic: every ``LLM_GATE_*`` (but one) and legacy ``BLAZEN_*`` variable of the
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

# Before anything takes hold of the clock: see tests/shifted_clock.py.
if _CLOCK := os.environ.get("LLM_GATE_TEST_CLOCK", ""):
    import shifted_clock

    shifted_clock.shift(_CLOCK)

from llm_gate.config import PACKAGE_DEFAULTS

# Read by the tests alone: a folder with packages for test_page_helpers.py.
_FOR_TESTS = "LLM_GATE_PAGE_KIT_MODULES"
for _k in [k for k in os.environ if k.startswith(("LLM_GATE_", "BLAZEN_")) and k != _FOR_TESTS]:
    del os.environ[_k]
_SCRATCH = Path(tempfile.mkdtemp(prefix="llm-gate-test-"))
os.environ["LLM_GATE_CONFIG_ROOT"] = str(PACKAGE_DEFAULTS)
os.environ["LLM_GATE_RUNTIME_DIR"] = str(_SCRATCH / "run")
os.environ["LLM_GATE_STATE_DIR"] = str(_SCRATCH / "state")
os.environ["XDG_CONFIG_HOME"] = str(_SCRATCH / "config")
os.environ["XDG_DATA_HOME"] = str(_SCRATCH / "data")
os.environ["XDG_RUNTIME_DIR"] = str(_SCRATCH / "xdg-run")


# What `pytest -m quick` runs: the doors, privacy, the spend ledger, permissions and owner
# notices with the seam for a voice program. The whole suite stays this project's own gate.
QUICK = frozenset(
    {
        "test_agent_permissions.py",
        "test_agent_secret_reads.py",
        "test_allowance.py",
        "test_batch_check.py",
        "test_batch_door.py",
        "test_batch_ledger.py",
        "test_batch_privacy.py",
        "test_batch_state.py",
        "test_batches.py",
        "test_clients.py",
        "test_cloud_budget.py",
        "test_config.py",
        "test_dataset_privacy.py",
        "test_gateway_anthropic.py",
        "test_gateway_code.py",
        "test_i18n_catalog.py",
        "test_knowledge_scope.py",
        "test_misuse.py",
        "test_model_router.py",
        "test_owner_forms.py",
        "test_owner_notify.py",
        "test_owner_voice.py",
        "test_peers.py",
        "test_private_weights.py",
    }
)


# They compare the clock of a program they start, which is not shifted, with their own.
TWO_CLOCKS = ("test_runs_at_the_same_time_share_one_cap", "test_a_killed_call_is_counted")


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    for item in items:
        if _CLOCK and item.name.startswith(TWO_CLOCKS):
            item.add_marker(pytest.mark.skip(reason="LLM_GATE_TEST_CLOCK: two clocks"))
        if item.path.name in QUICK:
            item.add_marker(pytest.mark.quick)


@pytest.fixture(autouse=True)
def _reset_i18n_cache() -> Iterator[None]:
    from llm_gate import i18n

    i18n._CATALOG = None
    yield
    i18n._CATALOG = None

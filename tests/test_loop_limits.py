# SPDX-License-Identifier: AGPL-3.0-or-later
"""Numbers in ``loop.yaml`` are finite and not negative."""

from __future__ import annotations

import pytest

from llm_gate.loop.settings import ConfigError, config_from


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1, "soon"])
def test_a_number_in_loop_yaml_is_finite_and_not_negative(bad: object) -> None:
    for raw in (
        {"slot_wait_s": bad},
        {"decide": {"margin": bad}},
        {"retrain": {"max_nights": bad}},
    ):
        with pytest.raises(ConfigError):
            config_from(raw)
    assert config_from({"slot_wait_s": 5}).slot_wait_s == 5

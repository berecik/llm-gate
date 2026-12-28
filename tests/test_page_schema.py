# SPDX-License-Identifier: AGPL-3.0-or-later
"""A schema that a model wrote, made plain, and the value that a field begins with."""

from __future__ import annotations

from datetime import date
from typing import Any

import pytest

from llm_gate.agent.pageschema import Schemas, told

INT, TEXT, NULL = {"type": ["integer"]}, {"type": ["string"]}, {"type": ["null"]}
DATA = {"s": {"type": "number", "maximum": 9}}


@pytest.mark.parametrize(
    ("schema", "plain", "start"),
    [
        (
            {"type": "integer", "minimum": 3, "exclusiveMinimum": True, "minLength": "x"},
            {"type": ["integer"], "exclusiveMinimum": 3},
            4,
        ),
        (
            {"oneOf": [{"type": "integer"}, {"type": "string"}, {"type": "null"}]},
            {"anyOf": [INT, TEXT, NULL]},
            None,
        ),
        (
            {"enum": ["x", "y"], "nullable": True},
            {"type": ["string", "null"], "enum": ["x", "y", None]},
            None,
        ),
        ({"type": "string", "default": date(2030, 1, 2)}, TEXT, "2030-01-02"),
        (
            {"anyOf": [{"$ref": "#/s"}], "description": "x"},
            {"type": ["number"], "maximum": 9},
            0,
        ),
    ],
)
def test_a_schema_is_told_plainly(schema: Any, plain: Any, start: Any) -> None:
    reader = Schemas(DATA)
    clean = reader.clean(schema)
    assert (told(clean), reader.start("a", clean)) == (plain, start)
    assert reader.holes == []

# SPDX-License-Identifier: AGPL-3.0-or-later
"""``python -m llm_gate.agent`` — the same as ``llm-gate code``."""

import sys

from llm_gate.agent.cli import main

sys.exit(main())

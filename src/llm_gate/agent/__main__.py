# SPDX-License-Identifier: AGPL-3.0-or-later
"""``python -m llm_gate.agent`` — the same as ``llm-gate code``; with ``do`` as the first
word, as ``llm-gate do``."""

import sys

from llm_gate.agent.childenv import shield_process
from llm_gate.agent.cli import main
from llm_gate.agent.do_cli import main as do_main

shield_process()
sys.exit(do_main(sys.argv[2:]) if sys.argv[1:2] == ["do"] else main())

# SPDX-License-Identifier: AGPL-3.0-or-later
"""``python -m llm_gate.agent`` — the same as ``llm-gate code``; with ``do`` or ``job`` as
the first word, as ``llm-gate do`` and ``llm-gate job``."""

import sys

from llm_gate.agent.childenv import shield_process
from llm_gate.agent.cli import main
from llm_gate.agent.do_cli import main as do_main
from llm_gate.agent.job_cli import main as job_main

shield_process()
own = {"do": do_main, "job": job_main}.get(sys.argv[1] if len(sys.argv) > 1 else "")
sys.exit(own(sys.argv[2:]) if own is not None else main())

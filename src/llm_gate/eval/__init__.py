# SPDX-License-Identifier: AGPL-3.0-or-later
"""The evaluation harness: can a served model do the owner's own work?

It measures any model the gate serves (by name, through ``/v1/chat/completions``
and ``/v1/rag/search`` only) on tasks mined from the owner's own repositories
and writes one comparable JSON result per run plus a short markdown summary.

* :mod:`.lock` — the **held-out lock**: whole repos never trained on plus a
  cut-off date for the rest. A training-data builder must call
  :meth:`~.lock.HeldOutLock.allows_training` for every file and commit it takes.
* :mod:`.sandbox` — bubblewrap, no network, per-task time limit.
* :mod:`.mine` — builds the task set: commit reproduction (tests fail before,
  pass after), function completion, project questions.
* :mod:`.agent` — one fixed, simple tool loop (view, search, edit, run tests,
  optional ``search_knowledge``) identical for every model.
* :mod:`.score`, :mod:`.run` — scoring, runs, repeats, summaries.
* :mod:`.cases`, :mod:`.generate`, :mod:`.blackbox` — the generation benchmark:
  ``llm-gate new`` on synthetic specifications, judged by hidden checks. It uses
  neither the lock nor the mined tasks.
* :mod:`.settings`, :mod:`.cli` — directories, ``agent.yaml eval``, the
  ``llm-gate-eval`` command.

Data lives under ``<state>/eval/`` (``LLM_GATE_EVAL_DIR``); scratch repo copies
under ``<eval dir>/work`` (``LLM_GATE_EVAL_WORK``). See ``docs/EVAL.md``.
"""

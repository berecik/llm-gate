# SPDX-License-Identifier: AGPL-3.0-or-later
"""A training dataset from your own projects: manifest in, versioned dataset out.

* :mod:`.sources` — which projects and which revisions may be used (manifest,
  held-out lock, copies), and read-only git access.
* :mod:`.clean` — what never enters: vendored / generated files, secrets,
  personal data.
* :mod:`.commits`, :mod:`.complete`, :mod:`.qa`, :mod:`.transcripts` — the four
  example types.
* :mod:`.heldout` — the index of held-out material and the gate that proves
  none of it is in the dataset.
* :mod:`.dedup`, :mod:`.build`, :mod:`.card` — near-duplicates, split, files,
  data card, "what changed since version N".

Nothing here calls a cloud model, and every request to the gate forbids its cloud
fallback (:mod:`.localmodel`). Datasets are private data: they live under
``<state>/corpus/datasets/`` and never in git. See ``docs/DATASET.md``.
"""

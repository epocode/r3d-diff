# Next Task: Reconcile Baseline Reproduction Completeness

## Objective

Rebuild the frozen baseline evidence matrix from the now-restored artifacts and
the completed RATD diagnostics, separating paper-level rows, fixed-query
diagnostics, point-only methods and internal controls.

## Required Work

1. Inventory D3U, NsDiff, RATD and TEDM probability evidence for all four
   frozen datasets and distinguish full raw-100 results from diagnostics.
2. Inventory RAFT, SimDiff and SARAF point-result coverage for all four
   datasets, plus PatchTST, Naive Retrieval and No-Retrieval internal controls.
3. Produce one explicit completeness table with artifact provenance, protocol
   identity, eligibility and the exact missing work for every incomplete cell.
4. Do not launch training or sampling; return any resource-expanding next step
   to the user for authorization.

## Boundary

Do not promote fixed-query diagnostics to paper-level, mix point-only methods
into the probability denominator, move/delete restored artifacts, start a long
experiment, or touch `paper/`.

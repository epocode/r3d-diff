# Next Task: Integrate External Baseline Reproduction Work

## Objective

Merge `simdiff-matched-preflight` into the current `main` history without
overwriting newer authoritative state, then restore the transferred per-dataset
artifacts into the canonical workspace.

## Required Work

1. Preserve the completed external branch history and its SimDiff, RAFT, SARAF,
   and TEDM code, tests, protocols, audits, and lightweight results.
2. Keep the current canonical workspace and newer RATD state authoritative
   when resolving the three overlapping state/log files.
3. Extract the four verified split archives from
   `/root/coding/r3ddiff_transfer_20260804` without re-hashing them, place each
   model's dataset artifacts under its canonical `r3ddiff_analysis/` campaign
   root, and preserve the source archive volumes.
4. Fail closed rather than overwrite any existing artifact directory; record
   exact restored paths and sizes.
5. Run lightweight checks, update state/log/next-task, and commit only tracked
   integration records, never checkpoints or sample arrays.

## Boundary

Do not delete the transfer archives, external artifacts, checkpoints, or part
caches. Do not start training/test sampling, calibrate results, alter baseline
eligibility, or touch `paper/`.

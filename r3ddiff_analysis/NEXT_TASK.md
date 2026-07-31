# Next Task: Select the Next Frozen Baseline Stage

## Objective

Choose the next explicit research stage after the completed RAFT matched
four-dataset point-baseline reproduction. Do not start another long experiment
until the user selects its scope and confirms its resource/test envelope.

## Completed Boundary

- RAFT campaign `20260731T181812Z` completed ETTm1, Weather, ECL, and Traffic.
- All four use `seq_len=336`, `pred_len=192`, `features=M`, seed `2021`, and
  validation-selected checkpoints followed by full frozen tests.
- Authoritative result package:
  `r3ddiff_analysis/raft_matched_336_192_result_2026-08-01.{md,json}`.
- RAFT remains a point-only supplementary baseline and is excluded from CRPS
  and CRPS_SUM comparison units.

## Next-Stage Gate

Await an explicit choice such as another frozen baseline reproduction or an
R3D-Diff analysis stage. Before any long run, prepare and confirm its complete
resource, validation, test-access, resume, and stop envelope.

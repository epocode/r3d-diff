# Next Task: Build the Eligible Baseline Comparison Registry

## Objective

Convert the completed reproduction inventory into a machine-readable registry
of comparison-eligible dataset/metric units without launching new experiments.

## Required Work

1. Register full raw-to-raw probability units separately from fixed-query and
   eligibility-unresolved evidence.
2. Register RAFT, SimDiff and SARAF only for MSE/MAE and keep internal controls
   in a separate block.
3. Resolve eligibility only from existing protocol and marker evidence; list
   unresolved units rather than promoting them.
4. Produce counts and provenance suitable for later result comparison, without
   editing or compiling the paper.

## Boundary

Do not equate the user's method-level “reproduced” convention with formal
comparison eligibility, promote diagnostics, move/delete artifacts, start an
experiment, or touch `paper/`.

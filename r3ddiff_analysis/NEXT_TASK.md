# Next Task: Prepare Traffic NsDiff Matched Protocol

## Objective

Prepare the next Traffic matched NsDiff protocol and engineering preflight
after the completed ECL frozen test. This task is protocol/audit only unless
the user explicitly authorizes a new long run. Do not start Traffic training,
Traffic validation sampling, Traffic frozen-test sampling, downloads,
post-hoc calibration, extra dataset test access, or `paper/` work.

## Starting Point

- ETTm1, Weather, and ECL matched NsDiff have completed train/validation
  freeze and frozen-test scoring under the current matched protocol.
- Latest completed stage: ECL frozen test `20260727T222026Z`.
- ECL formal metrics are in:
  `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ECL/seed_2021/20260726T085514Z/test_metrics_standardized.json`.
- ECL large artifacts remain ignored under:
  `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ECL/seed_2021/20260726T085514Z/`.

## Required Audit

- Reconfirm Traffic data identity, split ranges, train/validation/test window
  counts, channel count, and train-only scaler hashes.
- Reconfirm NsDiff source identity at `/root/coding/NsDiff`.
- Estimate Traffic train/validation/frozen-test GPU, wall-time, and disk
  budgets using ECL timing and artifact size as the latest reference.
- Identify protocol-preserving optimizations before any Traffic launch:
  validation sharding, possible frozen-test sharding, safer part progress
  logging, and an Autoresearch-style micro-benchmark plan.
- Explicitly separate what can be benchmarked without test access from what
  requires later test authorization.

## Confirmation Boundary

Traffic long training, validation sampling, frozen-test sampling, test access,
downloads, and any new large artifact generation remain **NO-GO** until the
user explicitly confirms the Traffic resource envelope, command, monitor job,
recovery plan, and stop conditions.

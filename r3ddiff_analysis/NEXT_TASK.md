# Next Task: Run the One-Day Traffic RATD Diagnostic

## Objective

Run the authorized continuous Traffic RATD q512 training, q16 validation
freeze and q32 diagnostic test after the q1 throughput gate projected the
complete chain at 19--21 hours.

## Required Work

1. Train on the frozen evenly spaced q512 train subset with BF16 exact RMA
   chunking, batch 2, at most 10 epochs/10 hours and patience 3.
2. Audit the selected checkpoint on frozen validation q16 with raw 100 samples
   and 50 steps; only a complete finite diagnostic freeze permits test.
3. Run frozen test q32 with the same precision, sampler, query identities and
   two-GPU batch-2 execution.
4. Independently verify coverage, identities, finite arrays and same-ensemble
   metrics, update state/log/next-task, and commit the lightweight result.

## Boundary

Do not promote the result beyond fixed-query diagnostic, enable calibration,
fall back to CPU, change the frozen query identities, exceed the resource
envelope, delete/move large artifacts, or touch `paper/`.

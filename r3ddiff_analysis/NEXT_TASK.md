# Next Task: Gate the One-Day Traffic RATD Diagnostic

## Objective

Run the predeclared one-query, validation-only raw-100 throughput gate for the
authorized Traffic RATD resource-capped diagnostic and decide fail-closed
whether the complete q512/q16/q32 chain fits the cumulative 24-hour envelope.

## Required Work

1. Use the committed BF16 exact-chunk runner, q2 smoke checkpoint, and the
   frozen q1 validation gate identity; test access remains forbidden.
2. Generate one finite raw-100 validation ensemble with 50 diffusion steps and
   record wall time, peak memory, part size and projected q16/q32 cost.
3. Continue only if the full train/validation/test projection remains within
   the cumulative `24 h / 12 GiB` authorization.
4. On any OOM, non-finite output, identity mismatch or budget projection
   failure, stop without test access and record resource NO-GO.

## Boundary

Do not promote the result beyond fixed-query diagnostic, enable calibration,
fall back to CPU, change the frozen query identities, exceed the resource
envelope, delete/move large artifacts, or touch `paper/`.

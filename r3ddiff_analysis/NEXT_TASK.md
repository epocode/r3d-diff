# Next Task: Decide Whether to Resume Remaining Weather Acceleration Variants

## Objective

Obtain explicit user approval or rejection for resuming only the remaining
compile-FP32 and compile-TF32 q64 variants. The exact-shape compile smoke and
two-process eager q64 control are complete and must not be rerun.

## Frozen Boundary

- Protocol: Weather `336/192/M`, raw `100`, 50 steps, seed `2021`.
- Epoch `1` checkpoint SHA256:
  `f54940793e6c4093d99ee2fe7f41cf9819de16734e2d740a5268de6486dfdb1b`.
- No AMP, calibration, CPU fallback, retraining, validation reselection, or
  test access.
- Root:
  `r3ddiff_analysis/ratd_matched_336_192/Weather/seed_2021/20260807T045712Z_validation_acceleration_gate_q64_twoprocess_dual3090/`.
- Architecture: two independent single-GPU workers, batch 4/chunk 50 each.
- Smoke passed on both GPUs; eager q64 is complete and aggregated. The suite
  stopped on a repaired metadata-only aggregation bug before compile q64.
- Existing consumption: `2178.24 s / 205,574,083 bytes`; an approved resume
  shares the original cumulative `3 h / 1 GiB` envelope.
- Acceptance remains speedup `>=1.52x` and relative MSE/MAE/CRPS/CRPS_SUM
  deltas each `<=1%` versus the same-architecture eager q64 control.

## Required Work

1. Wait for explicit approval; do not automatically resume.
2. If approved, preserve completed smoke/eager outputs and run only compile
   FP32 then compile TF32 q64 with a new exact QQ registration.
3. Enforce the original cumulative `3 h / 1 GiB` cap and all frozen protocol
   boundaries.
4. Aggregate and compare all variants, stage-close, and commit lightweight
   files. Do not launch full test without a separate decision.
5. If rejected, record acceleration NO-GO and return to the `80 h / 24 GiB`
   Weather full-test decision.

## Boundary

Do not resume without approval, rerun completed smoke/eager outputs, access
Weather test, launch a full test, retry Traffic, resume ECL, enable AMP,
calibrate, use CPU fallback, move/delete large artifacts, or touch `paper/`.

# Next Task: Decide Corrected Weather RATD Acceleration Retry

## Objective

Obtain an explicit user decision on whether to run a corrected validation-only
acceleration gate using independent one-GPU worker processes, or abandon
compilation and return to the Weather `80 h` full-test budget decision.

## Frozen Boundary

- Protocol: `336/192/M`, raw `100`, 50 diffusion steps, seed `2021`.
- Label: `RATD_adapter_reproduction`.
- No AMP, calibration, CPU fallback, retraining, or validation reselection.
- Selected epoch `1`; checkpoint SHA256
  `f54940793e6c4093d99ee2fe7f41cf9819de16734e2d740a5268de6486dfdb1b`.
- Completed gate: batch `8`, chunk `50`, dual RTX 3090, 8 queries,
  `190 s` runner-active / `203 s` outer wall, peak `19787/19649 MiB`.
- Full test: `10348` queries, `1294` parts, newly measured expected
  `68--73 h` plus scoring margin, recommended hard `80 h`.
- Disk expectation remains about `16 GiB`, hard `24 GiB`, with immutable NPZ
  resume.
- Failed acceleration suite root:
  `r3ddiff_analysis/ratd_matched_336_192/Weather/seed_2021/20260807T040334Z_validation_acceleration_gate_q64_dual3090/`.
- Suite hard envelope: `3 h / 1 GiB`, dual RTX 3090, validation only.
- Eager FP32 completed `64/64`; compile FP32 failed before sampling because
  `torch.compile` is incompatible with the current `nn.DataParallel` replica
  path; compile+TF32 did not run.
- Acceptance: speedup `>=1.52x` and relative MSE/MAE/CRPS/CRPS_SUM deltas
  each `<=1%` versus eager FP32 on the same frozen q64 set.

## Required Work

1. Wait for explicit approval; do not automatically retry.
2. If approved, first make compile occur inside independent single-GPU worker
   processes, then run a short validation-only compile smoke before any q64
   retry. Preserve raw 100, 50 steps, seed, checkpoint, train-only retrieval,
   no AMP/calibration, and the existing acceptance thresholds.
3. Reuse the completed eager q64 baseline only if checkpoint, runner semantics,
   query set, RNG contract, and metric pipeline remain identical; otherwise
   rerun the eager control inside the corrected worker architecture.
4. Register any authorized long retry with exact QQ bindings and a new run
   root. Fail closed on any error.
5. If retry is rejected, retain the eager runner and request the separate
   `80 h / 24 GiB` Weather full-test decision.

## Boundary

Do not retry the acceleration gate without approval, access Weather test,
launch a full test, retry Traffic, resume ECL,
retrain or reselect Weather, enable AMP, calibrate, use CPU fallback, change
feature interactions, move/delete large artifacts, or touch `paper/`. The
8-query gate is diagnostic resource evidence and cannot be reported as a full
test or probability comparison unit.

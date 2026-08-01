# Next Task: Freeze the TEDM ETTm1 Train/Validation Protocol

## Objective

Define one fair, reproducible ETTm1 `336 -> 192` TEDM train/validation protocol
and prepare its guarded no-test execution package. Do not start formal training
until the resulting continuous resource envelope is explicitly confirmed.

## Completed Boundary

- Paper/source/data identities and all frozen hyperparameters are pinned.
- Guarded runner, campaign launcher, protocol tests, official equivalence test,
  and real ETTm1/Traffic CUDA smokes pass.
- Weather is explicitly an out-of-paper extension; all rows are point-only.
- Campaign `20260801T011132Z` completed all four validation freezes and frozen
  tests with full coverage and verified checkpoint hashes.
- Authoritative result package:
  `r3ddiff_analysis/saraf_matched_336_192_result_2026-08-01.{md,json}`.
- Read-only TEDM hardware/source audit is complete at
  `r3ddiff_analysis/tedm_hardware_feasibility_audit_2026-08-01.md`.
- Current hardware is capacity-feasible, but the stock evaluator is not safe
  for the host's `9.7 GiB` RAM and the old `torch==2.0.1` pin is not accepted
  as RTX 5070 compatible without evidence.

## Completed Preflight

- Official source and isolated RTX-5070-compatible environment are pinned.
- Train/val-only adapter, scaler guards, resumable parts and raw metrics pass.
- ETTm1 and Traffic finite H=192/100-track CUDA smokes pass.
- Hardware is GO; no test access or long training occurred.
- Authoritative result:
  `r3ddiff_analysis/tedm_matched_336_192_preflight_result_2026-08-01.{md,json}`.

## Required Protocol Work

1. Reconcile official ETTm1 H=96, `past_k=8` with the frozen 336-step observed
   context without target leakage or hidden extra look-back.
2. Freeze model/noise/optimizer settings and a validation-only checkpoint
   selector; published paper values remain targets only.
3. Extend the runner with resumable checkpoints, structured training progress,
   validation freeze identity and one selected-checkpoint raw 100-sample
   validation audit.
4. Test the guarded train/validation package without constructing test data.
5. Report total time, disk, GPU, seed, sample count, recovery, stopping and
   future test-access boundary for user confirmation.

Do not start formal training, access test, modify the paper, or fall back to
CPU during this protocol-preparation stage.

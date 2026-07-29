# Next Task: Decide RATD ETTm1 Validation Strategy

## Objective

Choose the RATD ETTm1 no-test train/validation strategy now that dependency
installation, forward smoke, and four-GPU DataParallel mechanics have passed,
but direct full raw-sample validation has proven too expensive for an
unqualified launch.

## Starting Point

- `diffusers==0.39.0` is installed in `.venv`.
- RATD import passes.
- Post-dependency forward smoke passes:
  `r3ddiff_analysis/ratd_ettm1_forward_smoke_2026-07-29_after_deps.json`.
- Four-GPU train-val micro smoke passes:
  `r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/smoke_trainval_4gpu_20260729/validation_freeze.json`.
- The micro smoke is not a formal baseline checkpoint.
- Full ETTm1 validation has `11329` rows; direct `100` samples x `50`
  diffusion steps validation every epoch is likely days-scale.
- No test access, frozen-test sampling, post-hoc calibration, large artifact
  relocation, or `paper/` work occurred.

## Required Decision

Pick one strategy before launching a formal long run:

- Strict raw-CRPS validation: keep checkpoint selection by full raw validation
  sample CRPS, but authorize a much larger time budget and first implement
  resumable validation part sharding across `cuda:0,1,2,3`.
- Proxy validation: select checkpoints by a cheaper validation-only proxy such
  as diffusion validation loss, then run raw validation sample CRPS only for
  the frozen selected checkpoint. This changes the RATD matched protocol and
  must be explicitly labeled.
- Abort RATD local execution for now and move to another baseline.

## Completion Boundary

Do not start formal long training until the user explicitly chooses one of the
strategies above and confirms the GPU/time/disk budget, stop conditions, and
QQ monitor registration plan. Frozen test remains forbidden until a later
validation freeze exists and the user separately authorizes test access.

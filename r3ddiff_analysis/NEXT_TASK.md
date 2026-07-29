# Next Task: Unblock RATD ETTm1 Forward Smoke And Training Launch

## Objective

Resolve the RATD runtime dependency blocker, rerun the ETTm1 matched
forward/sampling smoke, and only if it passes prepare a four-GPU no-test
train/validation launch for RATD ETTm1 under the frozen R3D-Diff probability
protocol.

## Starting Point

- `tools/run_ratd_matched_336_192.py` exists and avoids stock RATD
  `exe_forecasting.py`, stock `get_dataloader()`, and stock `utils.evaluate()`
  in Phase 1.
- ETTm1 preflight passed:
  `r3ddiff_analysis/ratd_ettm1_preflight_2026-07-29.json`.
- ETTm1 loader smoke passed:
  `r3ddiff_analysis/ratd_ettm1_loader_smoke_2026-07-29.json`.
- Forward smoke is blocked:
  `r3ddiff_analysis/ratd_ettm1_forward_smoke_2026-07-29.json` has
  `status=dependency_no_go`, `error=No module named 'diffusers'`.
- No long training, validation sampling beyond the bounded smoke, test access,
  frozen-test sampling, post-hoc calibration, downloads, large artifact
  relocation, or `paper/` work occurred.

## Required Work

- Before installing or downloading anything, obtain explicit user confirmation
  for the dependency action and record the exact package/version plan.
- Install only the minimal RATD dependency needed to import the local model,
  expected first blocker `diffusers`; do not change RATD model code unless a
  separate audited patch is unavoidable.
- Rerun:
  - `preflight`
  - `loader-smoke`
  - `forward-smoke --dataset ETTm1 --batch-size 1 --max-rows 1 --smoke-config`
- Forward smoke must prove:
  - RATD forward loss works on a train batch;
  - raw samples can be exported as `(B,100,192,7)`;
  - targets can be exported as `(B,192,7)`;
  - the standardized scorer computes MSE, MAE, sample CRPS, D3U-style
    CRPS_SUM, and PICP90 from the same raw ensemble.
- If forward smoke passes, design a four-RTX-2080-Ti ETTm1 no-test
  train/validation launch using `cuda:0,1,2,3` via DataParallel or safe
  validation query sharding. Include total time, disk, GPU, seed, checkpoint
  selection, recovery, stop conditions, and QQ monitor registration.
- Do not start long training until that full resource envelope is explicitly
  confirmed by the user.
- Keep `paper/` untouched.

## Completion Boundary

The next completion point is either:

- a passed RATD ETTm1 forward/sampling smoke plus a confirmation-ready
  four-GPU train/validation launch protocol; or
- a fail-closed dependency/model-shape report explaining why RATD remains
  NO-GO.

Frozen test remains forbidden until a later validation freeze exists and the
user separately authorizes test access.

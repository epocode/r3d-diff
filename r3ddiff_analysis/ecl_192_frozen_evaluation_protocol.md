# ECL-336-192 Frozen Evaluation Protocol

Date frozen: 2026-07-12

## Purpose

Determine whether the existing R3D-Diff checkpoint can beat the MMPD Electricity CRPS target `0.191` under a predeclared evaluation, without further test-driven tuning.

The existing q512 result (`0.187019`) is promising fixed-query evidence but is not a paper-level result.

## Frozen Model And Sampling

- Checkpoint: `r3ddiff_analysis/ECL_336_192_PatchTST_R3DDiff_adaptive_sa1.0_tau1.5_pc64_medium/r3ddiff_v0.pt`
- Dataset: ECL/Electricity
- `seq_len=336`, `pred_len=192`, multivariate features
- `top_k=5`
- `num_samples=100`
- `sample_steps=20`, `start_t=30`, `x0_clip=3`
- `center_samples=prior`, `calibration_center=sample_mean`
- `base_noise_scale=0.75`, `uncert_noise_scale=1.0`, `uncert_noise_power=2.0`
- `common_noise_sample=0.0`, `joint_uncert_weight=1.0`
- `shrink_alpha=1.5`, `prior_shrink_mode=element_adaptive`, `prior_shrink_tau=1.5`
- `retrieval_bank_scale=1.5`
- Calibration mode: `sum_decomp`
- Selection metrics: CRPS and CRPS_SUM, selected using validation only
- Residual calibration grid includes `0.25`, matching the q512 winning calibration
- Sampling uses durable per-query/per-sample part caches for resume

## Two-Stage Evaluation

Stage A is a predeclared extended fixed-query stability gate:

```bash
MODE=q2048 bash scripts/r3ddiff/eval_ecl_192_frozen.sh
```

After explicit user confirmation, launch with `CONFIRM_LONG_EVAL=1`. Stage A remains excluded from the paper-level main table because it evaluates only 2048 fixed queries.

Stage B is the paper-level full-test evaluation:

```bash
MODE=full bash scripts/r3ddiff/eval_ecl_192_frozen.sh
```

Stage B may launch only after Stage A is complete, the cache has been scored, and the user explicitly confirms the substantially longer run.

## Predeclared Decision Rules

- Stage A stability pass: CRPS `< 0.191` on q2048 with no change to model, sampling, or calibration grids.
- Stage A regression warning: CRPS `>= 0.191`; do not claim a baseline win and do not automatically launch full-test.
- Paper-level win: full-test CRPS `< 0.191` under the frozen protocol.
- MSE/MAE non-regression: sample-mean MSE and MAE must not exceed the frozen PatchTST query baseline by more than 1%.
- CRPS_SUM is reported and compared separately; it is not substituted for a failed CRPS decision.
- Failed, interrupted, or partial runs remain visible in the experiment log and cannot be silently replaced by a new seed or grid.

## Reporting Policy

- q2048 stays in the fixed-query evidence table.
- Only the completed full-test result may enter the main paper-level comparison table.
- All manifests must record the complete calibration grids, GPU, query budget, sample count, sample steps, and cache path.
- No new tuning may use q2048 or full-test labels. Any later model change creates a new protocol and invalidates direct frozen-result claims.

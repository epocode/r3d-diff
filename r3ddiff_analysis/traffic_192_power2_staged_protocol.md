# Traffic-336-192 Power-2 Staged Protocol

Date frozen: 2026-07-12

## Purpose

Verify whether the element-adaptive uncertainty power-2 improvement survives larger query and sample budgets before spending on a high-cost Traffic evaluation with 862 channels.

The source tiny result used 32 queries, 2 samples, and 2 steps. Its CRPS `0.229090` is encouraging but diagnostic only.

## Frozen Configuration

- Existing Traffic PatchTST/R3D checkpoint with `pc64_b10`
- `prior_shrink_mode=element_adaptive`
- `shrink_alpha=1.5`, `prior_shrink_tau=1.5`
- `base_noise_scale=0.75`
- `uncert_noise_scale=1.0`, `uncert_noise_power=2.0`
- `common_noise_sample=0.0`, `joint_uncert_weight=1.0`, `common_head_scale=0.5`
- `retrieval_bank_scale=1.5`
- Validation-only `sum_decomp` calibration for CRPS and CRPS_SUM
- Residual calibration grid includes `0.25`

## Stages

| Stage | Queries | Samples | Steps | Evidence class |
| --- | ---: | ---: | ---: | --- |
| q64 | 64 | 4 | 4 | budget-limited confirmation |
| q128 | 128 | 8 | 8 | budget-limited stability check |
| q512 | 512 | 100 | 20 | strong fixed-query evidence |

Dry-run commands:

```bash
STAGE=q64 bash scripts/r3ddiff/eval_traffic_192_power2_staged.sh
STAGE=q128 bash scripts/r3ddiff/eval_traffic_192_power2_staged.sh
STAGE=q512 bash scripts/r3ddiff/eval_traffic_192_power2_staged.sh
```

Each GPU stage requires explicit user confirmation and `CONFIRM_LONG_EVAL=1`.

## Stop And Promotion Rules

- Promote q64 to q128 only if CRPS is at least `0.02` below the existing default tiny CRPS `0.286792` and sample-mean MSE/MAE are within 1% of the matched PatchTST subset baseline.
- Promote q128 to q512 only if CRPS remains below `0.25`, the improvement direction is consistent with q64, and no cache/protocol failure occurs.
- Treat q512 as fixed-query evidence only; it does not enter the paper-level main table.
- Keep CRPS_SUM as a separate branch. Power-2 does not currently beat the default joint-noise CRPS_SUM `0.123952`, so a CRPS win cannot be reported as a CRPS_SUM win.
- Do not change the checkpoint, seed, noise recipe, or calibration grid after observing q64/q128 test metrics.

# R3D-Diff Cache Availability: 336-192

日期：2026-07-11

本文档记录对 ETTm1、Weather、ECL 当前 cached sample / metrics 的只读检查结果，用于决定下一步是否需要 GPU 采样。

## Summary

| Dataset | Full R3D Cache | No-retrieval Cache | Strongest Existing Evidence | Gap |
| --- | --- | --- | --- | --- |
| ETTm1 | full-test / 100 samples / 20 steps | full-test / 100 samples / 20 steps | Internal ablation and matched MMPD comparison complete | Full-test caches exist locally; R3D wins only CRPS_SUM vs MMPD |
| Weather | q512 / 100 samples; q2048 / 100 samples for Full R3D | q512 / 100 samples; q2048 / 100 samples | Full R3D repair and no-retrieval comparison confirmed at q2048 | 缺 full-test |
| ECL | q512 / 100 samples; q128 / 100 samples for Full R3D | q512 / 100 samples | Internal ablation complete at q512 | 缺 q2048/full-test；q512 caches very large |
| Traffic | q64 / 4 samples only for boundary check | none useful | Weak sanity evidence only | 不进入下一步主线 |

## Important Cache Paths

### ETTm1

- Full R3D q512 cache:
  - `r3ddiff_analysis/ettm1_internal_eval_q512/current_full_r3d/`
  - scored: `r3ddiff_analysis/ettm1_internal_eval_q512/current_full_r3d_narrow_score/sum_decomp_crps/`
- Full R3D q2048 cache:
  - `r3ddiff_analysis/ettm1_internal_eval_q2048/current_full_r3d/`
- No-retrieval q512 cache:
  - `r3ddiff_analysis/ettm1_internal_eval_q512/no_retrieval_diffusion/`
- No-retrieval q2048 cache:
  - `r3ddiff_analysis/ettm1_internal_eval_q2048/no_retrieval_diffusion/`

### Weather

- Full R3D q512 cache:
  - `r3ddiff_analysis/frozen_eval_192_q512/weather_336_192_best_full/`
- Full R3D q2048 cache:
  - `r3ddiff_analysis/frozen_eval_192_q2048/weather_336_192_best_full/`
  - repaired score: `r3ddiff_analysis/weather_internal_eval_q2048/full_r3d_common_scale_repair_sum0.5/`
- No-retrieval q512 cache:
  - `r3ddiff_analysis/weather_internal_eval_q512/no_retrieval_diffusion/`
  - scored: `r3ddiff_analysis/weather_internal_eval_q512/no_retrieval_diffusion_narrow_score/sum_decomp_crps/`
- No-retrieval q2048 cache:
  - `r3ddiff_analysis/weather_internal_eval_q2048/no_retrieval_diffusion/`
  - scored:
    - `r3ddiff_analysis/weather_internal_eval_q2048/no_retrieval_diffusion/sum_decomp_crps/`
    - `r3ddiff_analysis/weather_internal_eval_q2048/no_retrieval_diffusion/sum_decomp_crps_sum/`
- Partial full-budget Weather cache:
  - `r3ddiff_analysis/full_budget_eval_192/weather_336_192_best_full/val_samples.npz`
  - only validation cache was found; no matching full-budget test cache was found in this check.

### ECL

- Full R3D q512 cache:
  - `r3ddiff_analysis/frozen_eval_192_q512/ECL_336_192_best_full/`
- Full R3D q128 cache:
  - `r3ddiff_analysis/frozen_eval_192_q128/ECL_336_192_best_full/`
- No-retrieval q512 cache:
  - `r3ddiff_analysis/ECL_internal_eval_q512/no_retrieval_diffusion/`
  - scored:
    - `r3ddiff_analysis/ECL_internal_eval_q512/no_retrieval_diffusion_sum1.0/`
    - `r3ddiff_analysis/ECL_internal_eval_q512/no_retrieval_diffusion_sum1.5/`

## Recommended Expansion Order

Do not start with Traffic. The next useful expansions, from cheapest/most informative to costliest, are:

1. **ECL q512 refinement only by cached scoring**  
   Purpose: avoid new ECL sampling unless necessary; q512 caches are already very large.  
   Cost: cached scoring only, if more scales are needed.

2. **External baseline / full-test planning**  
   Purpose: convert internal evidence into a paper-level comparison plan before spending more GPU.

3. **ECL q2048 or Traffic q512**  
   Purpose: only after the first three items remain positive.  
   Cost: high; should not be the immediate next action.

## Next Highest-Value Task

ETTm1 full-test comparison is complete. Move the formal-win effort to ECL q2048/full-test and retain Weather/Traffic as the next dataset-level confirmation paths.

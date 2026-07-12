# R3D-Diff Baseline Protocol

This file fixes the comparison tracks used while optimizing R3D-Diff. The goal is to avoid mixing incompatible paper protocols when deciding whether a model improvement is real.

## Primary Decision Rule

R3D-Diff should be considered ready for a larger paper-style sweep only after it beats the selected baseline on more than half of the chosen datasets for the matched metric family.

For the current phase, use five datasets:

| Dataset | Why included | Current status |
| --- | --- | --- |
| ETTm1 | Shared by D3U and MMPD; current strongest R3D result exists | Has memory/result for 192 |
| Weather | Shared by RATD, D3U, MMPD, SimDiff | Has PatchTST checkpoint; needs full memory/result |
| Traffic | D3U/MMPD/SimDiff joint-distribution stress test | Has partial PatchTST checkpoint coverage |
| Electricity/ECL | RATD/D3U/MMPD key multivariate dataset | Needs matching backbone/memory |
| Exchange | RATD low-noise retrieval target | Needs matching backbone/memory |

Winning more than half means at least 3/5 datasets. If Traffic and Electricity are both used as large-channel tests, move to 4/6.

## Track A: D3U-Compatible Focused Track

Use this track to compare against residual-diffusion baselines.

| Field | Setting |
| --- | --- |
| seq_len | 96 for strict D3U compatibility; 336 may be reported as a strong-backbone variant |
| pred_len | 192 |
| samples | 100 for final reporting |
| datasets | ETTm1, ETTm2, Weather, Electricity/ECL, Traffic |
| metrics | MSE, MAE, CRPS, CRPS_sum |
| target source | D3U paper and `/root/coding/D3U/utils/metrics.py` metric definitions |

Current R3D implementation already uses D3U-style CRPS and CRPS_sum evaluation. Keep this track as the strict probability-forecasting comparison.

## Track B: MMPD-Compatible Long-Horizon Track

Use this track to compare against current ICLR 2026 patch-diffusion results.

| Field | Setting |
| --- | --- |
| seq_len | 336 |
| pred_len | 96, 192, 336, 720 |
| samples | 100 for final reporting |
| datasets | ETTm1, Weather, Electricity/ECL, Traffic |
| metrics | MSE, MAE, CRPS; Top-3 MSE/MAE if available |
| target source | MMPD Table 1 average and appendix horizon values |

This is the main optimization track because the repository already has PatchTST checkpoints for ETTm1 and Weather at these horizons.

## Track C: RATD-Compatible Retrieval Track

Use this track to validate the paper claim that raw input similarity is not enough because similar histories can have different futures/residuals.

| Field | Setting |
| --- | --- |
| history length | 168 in RATD Table 1 |
| pred_len | 96, 192, 336 average |
| samples | 100 |
| datasets | Weather, Electricity/ECL, Exchange; Wind if converted from available external data |
| metrics | MSE, MAE, CRPS |
| target source | RATD Table 1 and Table 3 |

R3D-specific analysis should report both raw-history similarity and residual-consistency reliability. The expected contribution is not "retrieve nearest history and copy residual"; it is "retrieve residuals only when residual reliability is high, otherwise shrink toward zero or uncertainty-conditioned diffusion."

## Current Comparison-Unit Audit

The machine-readable registry and audit are:

- `r3ddiff_analysis/comparison_units_192_inputs.json`
- `tools/audit_r3ddiff_comparison_units.py`
- `r3ddiff_analysis/comparison_units_192_audit.json`
- `r3ddiff_analysis/comparison_units_192_audit.md`

Comparison classes are intentionally separate:

| Class | Counts toward 60% | Meaning |
| --- | --- | --- |
| `formal_matched` | yes | Same dataset/horizon, full-test R3D, matched metric and baseline samples |
| `paper_target_track` | no | Paper average used as an optimization target, not a horizon-matched result |
| `protocol_mismatch` | no | Different history length, horizon aggregation, or other incompatible protocol |
| fixed-query / diagnostic R3D evidence | no | Useful pilot evidence only |

Current strict result is 1 win in 2 eligible units (50%): ETTm1 loses MMPD on CRPS and narrowly wins CRPS_SUM. This does not pass the predeclared 60% threshold.

D3U and SimDiff remain registered as unavailable matched evidence rather than being silently omitted or counted as losses. Their local repositories exist, but no matched `seq_len=336`, `pred_len=192` machine-readable CRPS/CRPS_SUM values are currently available.

## Historical Recommended Experiment

The Weather Stage-1 recommendation below is retained as historical context. It has been superseded by the completed q512 validation repair and q2048 fixed-query confirmation documented in `r3ddiff_analysis/internal_evidence_weather_336_192.md`.

Run a narrow Weather-192 Stage-1 scan:

```bash
GPU=2 bash scripts/r3ddiff/weather_192_stage1_scan.sh
```

This is intentionally smaller than the full quick scan. It tests:

| Dimension | Values | Question |
| --- | --- | --- |
| shrink_alpha | 0, 0.02, 0.05, 0.08, 0.12 | Is retrieval mean useful, and how strong should it be? |
| prior_shrink_mode | global, uncertainty | Does uncertainty-adaptive shrink reduce harmful retrieval? |
| common_head_scale | 0, 0.5 | Does shared residual modeling improve CRPS_sum? |

Fixed Stage-1 choices:

| Hyperparameter | Value | Reason |
| --- | --- | --- |
| consistency_weight | 0 | First isolate retrieval-prior behavior |
| common_noise_train | 0.25 | Preserve channel-common sample variation |
| joint_uncert_weight | 1 | Condition diffusion on joint retrieval uncertainty |
| calibration_modes | sum_decomp | Directly targets CRPS and CRPS_sum scaling |

After Stage-1, select the best Weather-192 configs with:

```bash
uv run python tools/select_r3ddiff_formal_configs.py \
  --root r3ddiff_analysis \
  --dataset Weather \
  --horizon 192 \
  --objective balanced \
  --top_k 4 \
  --output r3ddiff_analysis/formal_config_selection_weather_192.md
```

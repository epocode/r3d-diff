# Next GPU Runs

Run these with `uv` and GPU once CUDA/NVML is available again.

## 0. Post-audit priority: full-budget eval-only rerun

Audit status on 2026-07-10:
- GPU is currently available: `nvidia-smi` detected three idle RTX 4090 GPUs.
- Current stage is pilot/partial-main evidence, not final-paper evidence.
- Do not launch new broad training before existing best checkpoints are evaluated with a frozen full-budget protocol.

Latest status:
- Added `scripts/r3ddiff/eval_best_192_full_budget.sh`.
- Weather q512 fixed-budget eval completed with 100 samples and 20 sampling steps:
  `r3ddiff_analysis/frozen_eval_192_q512/weather_336_192_best_full/sum_decomp_crps/calibration_metrics.txt`
- Added `tools/score_cached_r3ddiff_samples.py` to score cached samples in chunks.
- Weather q2048 fixed-budget eval is now scored:
  `r3ddiff_analysis/frozen_eval_192_q2048/weather_336_192_best_full/sum_decomp_crps/calibration_metrics.txt`
- Weather q2048 key metrics:
  - MSE `0.197057`
  - MAE `0.243054`
  - CRPS `0.214771`
  - CRPS_SUM `0.307191`
  - PICP90 `0.906520`
- Weather full-test attempt produced a full val cache but no test cache/metrics because generation exceeded the 1-hour command timeout.
- Earlier ECL q512 attempts produced only a val cache before timeout; later resumable part-cache runs completed the test split:
  `r3ddiff_analysis/frozen_eval_192_q512/ECL_336_192_best_full/val_samples.npz`
- ECL q128 completed with 100 samples and 20 sampling steps:
  `r3ddiff_analysis/frozen_eval_192_q128/ECL_336_192_best_full/sum_decomp_crps/calibration_metrics.txt`
- ECL q128 key metrics:
  - MSE `0.146819`
  - MAE `0.241546`
  - CRPS `0.187198`
  - CRPS_SUM `0.130359`
  - PICP90 `0.713342`
- ECL q512 fixed-query eval is now scored from the durable part cache:
  `r3ddiff_analysis/frozen_eval_192_q512/ECL_336_192_best_full/sum_decomp_crps/calibration_metrics.txt`
- ECL q512 key metrics:
  - MSE `0.147600`
  - MAE `0.241142`
  - CRPS `0.187019`
  - CRPS_SUM `0.127031`
  - PICP90 `0.713171`
- The final `test_samples.npz` in that directory is corrupt from a timed-out compressed write; treat
  `sample_part_cache/test_sample_parts/part_*.npz` as authoritative.
- `tools/score_cached_r3ddiff_samples.py` can now stream part caches and reuse identical test-scale evaluations across `crps`/`crps_sum` selection metrics.
- Reporting repair:
  - Fixed-query audit directories (`frozen_eval_*`, `full_budget_eval_*`) and `_qN`/`_sN` budget-limited calibration runs are excluded from the main benchmark target tables by default.
  - They remain visible in separate sections of `r3ddiff_analysis/benchmark_report.md`.
  - `r3ddiff_analysis/r3ddiff_results_summary.json` now records `diagnostic`, `fixed_query_audit`, and `budget_limited` flags for each row.
  - Current conservative ECL main-table CRPS is `0.200186`, not the q128 fixed-query `0.187198`; treat the q128 win as promising pilot evidence only.
- Caution: after ECL timeouts, `nvidia-smi` has sometimes shown GPU0 memory allocated with no listed process. Do not launch another large GPU evaluation until this clears, or explicitly use an idle GPU and record the choice.

Immediate repair task:
- Use the chunked scorer for any cached q2048/full-test evaluation before rerunning expensive sampling.
- Test-cache checkpoint/resume support has been added for large ECL/Weather runs:
  `scripts/r3ddiff/eval_best_192_full_budget.sh` now enables `--sample_part_cache_dir "${output_dir}/sample_part_cache"` by default.
  If a run times out mid-split before writing `val_samples.npz` or `test_samples.npz`, rerun the same command with the same `EVAL_BATCH_SIZE` and `NUM_SAMPLES` to reuse completed batch parts.
- This resume path has been smoke-verified on Weather-192 with `MAX_QUERIES=4`, `NUM_SAMPLES=2`, `SAMPLE_STEPS=1`, `EVAL_BATCH_SIZE=2`.
  After final split caches were moved aside, rerunning loaded all saved part files and rebuilt identical `val_samples.npz`/`test_samples.npz`.
- ECL q512 showed that one full eval batch can still exceed a 30-minute window, so sample-level chunk caching was added:
  - use `SAMPLE_CHUNK_SIZE=10` or lower;
  - chunk files are stored under `part_*.npz.chunks/sample_*.npz`;
  - the chunk-resume path was smoke-verified with exact cache equality after moving final caches and one full part aside.
- Current ECL q512 state:
  - validation cache exists and is valid;
  - all 512 one-query test parts are complete;
  - the compressed final `test_samples.npz` exists but is invalid (`BadZipFile`) because the write timed out;
  - scoring has been completed by streaming `sample_part_cache/test_sample_parts/part_*.npz`;
  - do not rerun ECL q512 sampling unless a full-cache artifact is specifically required.
- Full-test Weather remains useful, but should be launched only with a longer wall-time plan and the resumable chunk cache enabled.

Highest-priority next task:
- Build or run an evaluation-only command for the already-trained best 192-horizon checkpoints.
- Start with Weather-192 and ECL-192 because they are closest to useful baseline comparisons.
- Use 100 samples.
- Use the full test split if feasible; otherwise predeclare a fixed query budget before looking at results.
- Regenerate:
  - `r3ddiff_analysis/coverage_audit.json`
  - `r3ddiff_analysis/r3ddiff_results_summary.json`
  - `r3ddiff_analysis/benchmark_report.md`

Candidate checkpoints/configs to evaluate first:
- Weather:
  `r3ddiff_analysis/weather_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5/r3ddiff_v0.pt`
- ECL:
  `r3ddiff_analysis/ECL_336_192_PatchTST_R3DDiff_adaptive_sa1.0_tau1.5_pc64_medium/r3ddiff_v0.pt`

Preserve the older scan queue below; it remains useful after this full-budget check.

## 1. Weather-192 Stage-1 scan

```bash
GPU=2 bash scripts/r3ddiff/weather_192_stage1_scan.sh
```

Why:
- Weather is covered by both RATD and MMPD targets.
- PatchTST checkpoint already exists.
- CPU smoke verified that Weather-192 checkpoint loads and val memory export works.
- The Stage-1 scan ranks retrieval shrink and shared-residual choices before spending full GPU time.

Stage-1 default budget:
- `MAX_TRAIN_QUERIES=4096`
- `MAX_VAL_QUERIES=1024`
- `MAX_TEST_QUERIES=1024`
- `EPOCHS=4`
- `TRAIN_NUM_SAMPLES=10`
- `CALIB_NUM_SAMPLES=20`

Success criteria:
- Against RATD Weather average: MSE <= 0.281, MAE <= 0.293, CRPS <= 0.301.
- Against MMPD Weather average: MSE <= 0.229, CRPS <= 0.199.

Default Stage-1 sweep dimensions:
- `CONSISTENCY_WEIGHTS="0"`
- `TOP_KS="5"`
- `SHRINK_ALPHAS="0 0.02 0.05 0.08 0.12"`
- `PRIOR_SHRINK_MODES="global uncertainty"`
- `PRIOR_SHRINK_TAUS="0.5"`
- `SOFTMAX_TEMPERATURES="0.15"`
- `RETRIEVAL_BANK_SCALE="1.0"`
- `COMMON_NOISE_TRAINS="0.25"`
- `JOINT_UNCERT_WEIGHTS="1"`
- `COMMON_HEAD_SCALES="0 0.5"`
- `CALIBRATION_MODES="sum_decomp"`
- `CALIBRATION_METRICS="crps crps_sum"`

The broader scan remains available:

```bash
GPU=2 bash scripts/r3ddiff/weather_192_quick_scan.sh
```

## 1b. Weather-192 formal pipeline

Before narrowing the formal sweep, run the retrieval-prior diagnostic once residual memory exists:

```bash
DATASETS="Weather" HORIZONS="192" bash scripts/r3ddiff/sweep_retrieval_prior_existing.sh
```

After the quick scan identifies promising settings, run a narrower formal sweep. Example:

```bash
GPU=2 \
DATASETS="Weather" HORIZONS="192" \
TOP_KS="5" \
SHRINK_ALPHAS="0 0.02 0.05 0.08 0.12" \
PRIOR_SHRINK_MODES="global uncertainty" \
PRIOR_SHRINK_TAUS="0.5" \
SOFTMAX_TEMPERATURES="0.15" \
RETRIEVAL_BANK_SCALE="1.0" \
CONSISTENCY_WEIGHTS="0 0.002" \
COMMON_NOISE_TRAINS="0.25" \
JOINT_UNCERT_WEIGHTS="0 1" \
COMMON_HEAD_SCALES="0 0.5" \
CALIBRATION_MODES="sum_decomp retrieval_blend" \
CALIBRATION_METRICS="crps crps_sum" \
bash scripts/r3ddiff/run_existing_patchtst_r3d.sh
```

## 2. ETTm1-192 calibration/consistency rerun

```bash
GPU=2 bash scripts/r3ddiff/calibrate_patchtst_ETTm1_192.sh
GPU=2 bash scripts/r3ddiff/train_patchtst_consistency_ETTm1_192.sh
```

Why:
- Current formal ETTm1-192 result beats MMPD MSE but not CRPS.
- Target gap: CRPS 0.2960 vs MMPD horizon target 0.2590.

## 3. Existing-backbone full sweep

```bash
GPU=2 DATASETS="ETTm1 Weather Traffic" HORIZONS="96 192 336 720" bash scripts/r3ddiff/run_existing_patchtst_r3d.sh
```

Why:
- ETTm1/Weather/Traffic already have PatchTST checkpoints for all horizons.
- This fills MMPD-related tables before training new backbones.

## 4. Missing RATD backbone queue

```bash
GPU=2 DATASETS="Exchange Electricity" HORIZONS="96 192 336 720" bash scripts/r3ddiff/train_missing_patchtst_backbones.sh
```

Why:
- Exchange and Electricity are RATD targets but currently have no matching PatchTST checkpoints.
- Run after Weather because Weather can produce a comparable result sooner.

## Reporting

After any run:

```bash
uv run python tools/audit_r3ddiff_coverage.py --output r3ddiff_analysis/coverage_audit.json
uv run python tools/summarize_r3ddiff_results.py --root r3ddiff_analysis --output r3ddiff_analysis/r3ddiff_results_summary.json --sort_by crps --top 30
uv run python tools/make_r3ddiff_benchmark_report.py --root r3ddiff_analysis --coverage r3ddiff_analysis/coverage_audit.json --output r3ddiff_analysis/benchmark_report.md
uv run python tools/select_r3ddiff_formal_configs.py --root r3ddiff_analysis --dataset Weather --horizon 192 --objective balanced --top_k 4 --output r3ddiff_analysis/formal_config_selection_weather_192.md
```
## ECL-192 CRPS Fine Sweep

Current best ECL CRPS:
- `r3ddiff_analysis/ECL_336_192_low_noise_fine_best_calibrated/sum_decomp_crps`
- CRPS `0.202860`
- MMPD Electricity average CRPS target: `0.191`

Negative result:
- Stronger R3D head (`512` train queries, `3` epochs) did not improve calibrated CRPS.
- Do not spend more GPU on naive extra epochs for the same head before trying sampling/calibration sweeps.

Completed sweep:
- Use the original 1-epoch pc64 checkpoint:
  `r3ddiff_analysis/ECL_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_pc64/r3ddiff_v0.pt`
- Swept:
  - `base_noise_scale`: `0.5, 0.65, 0.75, 0.85`
  - `uncert_noise_scale`: `0.5, 0.75, 1.0, 1.25`
  - `common_noise_sample`: `0.0, 0.05, 0.1`
  - `center_samples`: `prior`
- Kept:
  - `start_t=30`
  - sweep budget `32` queries, `2` samples/steps
- Best small-sweep candidate:
  - `base_noise_scale=0.5`
  - `uncert_noise_scale=0.5`
  - `common_noise_sample=0.05`
- Medium-budget calibration:
  - `128` queries
  - `4` samples/steps
  - output `r3ddiff_analysis/ECL_336_192_low_noise_fine_best_calibrated/sum_decomp_crps`
- Result:
  - MSE `0.150291`
  - MAE `0.244682`
  - CRPS `0.202860`
  - CRPS_sum `0.152247`

Completed follow-up:
- Very-low-noise local sweep tried:
  - `base_noise_scale`: `0.35, 0.45, 0.5, 0.55`
  - `uncert_noise_scale`: `0.25, 0.4, 0.5, 0.6`
  - `common_noise_sample`: `0.0, 0.05, 0.1`
- Pure CRPS best candidate:
  - `base_noise_scale=0.35`
  - `uncert_noise_scale=0.25`
  - `common_noise_sample=0.1`
- Medium calibration result:
  - `r3ddiff_analysis/ECL_336_192_very_low_noise_rawbest_calibrated/sum_decomp_crps`
  - CRPS `0.202868`
  - CRPS_sum `0.155886`
- This is effectively tied with the previous best CRPS `0.202860` and worse on CRPS_sum.

Next ECL move:
- Stop lowering noise for this checkpoint; it has reached a low-noise CRPS plateau around `0.20286`.
- Remaining MMPD CRPS gap: about `0.01186`.
- Retrieval-blend calibration has now been tested:
  - CRPS-selected result chose `retrieval_scale=0.0`
  - CRPS stayed at `0.202860`
  - CRPS_sum-selected retrieval blend hurt CRPS badly (`0.342143`)
- Try non-calibration changes next:
  - residual center/prior variants,
  - denoiser/conditioning architecture changes,
  - or a retrieval gate that affects the prior center before sampling rather than blending deviations after sampling.

Completed prior-center check:
- Small sweep found that increasing the residual prior center strength helps:
  - `prior_mode=similarity`
  - `shrink_alpha=0.2`
- Medium calibration result:
  - `r3ddiff_analysis/ECL_336_192_prior_center_sa0.2_calibrated/sum_decomp_crps`
  - MSE `0.148087`
  - MAE `0.242809`
  - CRPS `0.201184`
  - CRPS_sum `0.154790`
- Remaining MMPD Electricity CRPS gap: about `0.01018`.

Completed uncertainty-shrink check:
- `shrink_alpha=0.3`, `prior_shrink_mode=uncertainty`, `prior_shrink_tau=1.0`
- Output:
  `r3ddiff_analysis/ECL_336_192_prior_center_sa0.3_uncert_tau1_calibrated/sum_decomp_crps`
- Result:
  - MSE `0.147478`
  - MAE `0.242307`
  - CRPS `0.200730`
  - CRPS_sum `0.154316`
- Remaining MMPD Electricity CRPS gap: about `0.00973`.

Next ECL move:
- Run a targeted uncertainty-shrink sweep:
  - `shrink_alpha`: `0.35, 0.4, 0.5`
  - `prior_shrink_tau`: `0.8, 1.0, 1.5, 2.0`
- Keep:
  - `prior_mode=similarity`
  - `prior_shrink_mode=uncertainty`
  - `base_noise_scale=0.5`
  - `uncert_noise_scale=0.5`
  - `common_noise_sample=0.05`
- Use a small sweep first if adding support for sweeping tau is easy; otherwise run 128-query calibration for the most plausible pairs:
  - `(alpha=0.4, tau=1.0)`
  - `(alpha=0.4, tau=1.5)`
  - `(alpha=0.5, tau=2.0)`

Completed targeted pairs:
- Best result:
  - `r3ddiff_analysis/ECL_336_192_prior_center_a0.4_tau1.5_uncert_calibrated/sum_decomp_crps`
  - MSE `0.146679`
  - MAE `0.241903`
  - CRPS `0.200221`
  - CRPS_sum `0.154146`
- Remaining MMPD Electricity CRPS gap: about `0.00922`.

Next ECL local refinement:
- Try only a tight local sweep:
  - `(alpha=0.35, tau=1.5)`
  - `(alpha=0.4, tau=1.25)`
  - `(alpha=0.45, tau=1.5)`
  - `(alpha=0.45, tau=2.0)`
- If none improves by at least `0.001`, stop ECL calibration work and port prior-center strategy to Weather/Traffic.

Completed tight local refinement:
- Best result:
  - `r3ddiff_analysis/ECL_336_192_prior_center_a0.45_tau1.5_uncert_tight_calibrated/sum_decomp_crps`
  - MSE `0.146561`
  - MAE `0.241957`
  - CRPS `0.200186`
  - CRPS_sum `0.154168`
- Improvement over previous best:
  - about `0.000035` CRPS
- Decision:
  - Stop ECL calibration/prior-center sweeps for this checkpoint.

Next cross-dataset move:
- Port prior-center strategy to Weather-192 first because it is fast:
  - use low-noise sampling from Weather best:
    - `base_noise_scale=0.75`
    - `uncert_noise_scale=1.0`
    - `common_noise_sample=0.0`
  - sweep:
    - `shrink_alpha=0.08, 0.12, 0.2, 0.3`
    - `prior_shrink_mode=global, uncertainty`
    - `prior_shrink_tau=1.0, 1.5`
- Then port to Traffic using small query budget due runtime.

Completed Weather transfer:
- Weather prior-center transfer did not help.
- `shrink_alpha=0.12` formal-budget result:
  - `r3ddiff_analysis/weather_336_192_prior_center_sa0.12_calibrated/sum_decomp_crps`
  - CRPS `0.211610`
  - CRPS_sum `0.291426`
- Current Weather best remains:
  - `r3ddiff_analysis/weather_336_192_sampling_sweep_best_calibrated/sum_decomp_crps`
  - CRPS `0.210846`
  - CRPS_sum `0.286112`

Next cross-dataset move:
- Do not increase Weather residual prior center further.
- Either:
  - test Weather calibration-center/noise variants, or
  - port prior-center to Traffic with a very small query budget, because Traffic has a larger CRPS gap but expensive full-channel evaluation.

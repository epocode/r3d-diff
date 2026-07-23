# Uncommitted Large-Artifact Inventory

Audit time: `2026-07-18`; updated `2026-07-23` after the Weather standard-test closure and four-dataset evidence audit.

Scope: Git-ignored/uncommitted experiment artifacts at least 100 MiB, grouped at a meaningful directory boundary. Sizes are read-only `du` results and are rounded. All entries are pre-existing except the explicitly marked bounded Traffic preflight.

## `r3ddiff_analysis/` (at least about 1.4 TiB total)

- `r3ddiff_analysis/traffic_standard_benchmark/` -- about 539 GiB total; includes the 274 GiB validation cache, 208 GiB complete diagnostic test, 58 GiB compact train/validation cache, training checkpoint/log roots, and bounded preflights listed below
- `r3ddiff_analysis/frozen_eval_192_q2048/` -- 471 GiB
- `r3ddiff_analysis/formal_eval_192_full/` -- 229 GiB
- `r3ddiff_analysis/traffic_standard_benchmark/single_seed_diagnostic/seed_2021_test_v1/20260721T022436Z/` -- 208 GiB (complete single-seed standard-test cache/samples; old diagnostic name retained, current-policy main-table GO)
- `r3ddiff_analysis/traffic_standard_benchmark/single_seed_diagnostic/seed_2021_validation_v1/20260719T103244Z/` -- 274 GiB (complete validation samples; `test_loaded=0`)
- `r3ddiff_analysis/ECL_internal_eval_q512/` -- 67 GiB
- `r3ddiff_analysis/frozen_eval_192_q512/` -- 59 GiB
- `r3ddiff_analysis/traffic_standard_benchmark/compact_cache_full_v1/` -- 58 GiB (complete train/validation compact cache; `test_loaded=0`)
- `r3ddiff_analysis/ettm1_full_eval/` -- 44 GiB
- `r3ddiff_analysis/weather_standard_benchmark/` -- about 45 GiB total, comprising the following current-flow roots:
  - `r3ddiff_analysis/weather_standard_benchmark/compact_cache_full_v1/` -- about 4.4 GiB complete train/validation cache
  - `r3ddiff_analysis/weather_standard_benchmark/full_candidate_v1/full_r3d/seed_2021/20260722T030325Z/` -- checkpoint, status, logs, and recovery telemetry
  - `r3ddiff_analysis/weather_standard_benchmark/single_seed_validation/seed_2021/20260722T154003Z/` -- about 23.6 GiB, complete three-power validation samples and calibration
  - `r3ddiff_analysis/weather_standard_benchmark/single_seed_standard_test/seed_2021/20260723T061914Z/` -- about 17.1 GiB, complete test cache, 2,587 sample parts, scores, status, and completion
  - `r3ddiff_analysis/weather_standard_benchmark/no_retrieval_end_to_end/seed_2021/20260723T090404Z/` -- about 25 GiB apparent, complete training/validation/test chain; much of the data is hard-linked/reused, so it is not additive to the parent directory's allocated-size total
- `r3ddiff_analysis/weather_internal_eval_q2048/` -- 18 GiB
- `r3ddiff_analysis/ettm1_internal_eval_q2048/` -- 13 GiB
- `r3ddiff_analysis/full_budget_eval_192/` -- 12 GiB
- `r3ddiff_analysis/frozen_eval_192_q128/` -- 12 GiB
- `r3ddiff_analysis/weather_internal_eval_q512/` -- 4.4 GiB
- `r3ddiff_analysis/ettm1_internal_eval_q512/` -- 3.1 GiB
- `r3ddiff_analysis/ECL_336_192_element_adaptive_power2_q128_s8_calibrated/` -- 1.1 GiB
- `r3ddiff_analysis/traffic_336_192_element_adaptive_power2_q64_s4_calibrated/` -- 816 MiB
- `r3ddiff_analysis/pair_cache_ecl_adaptive_medium/` -- 630 MiB
- `r3ddiff_analysis/d3u_matched_336_192/` -- 436 MiB
- `r3ddiff_analysis/ECL_336_192_element_adaptive_power2_q64_s4_calibrated/` -- 304 MiB
- `r3ddiff_analysis/traffic_336_192_prior_center_sa0.30_low_noise_calibrated_tiny/` -- 259 MiB
- `r3ddiff_analysis/traffic_336_192_element_adaptive_power1.5_tiny_calibrated/` -- 259 MiB
- `r3ddiff_analysis/traffic_336_192_element_adaptive_power2_tiny_calibrated/` -- 259 MiB
- `r3ddiff_analysis/traffic_standard_benchmark/preflight/20260718T104155Z/` -- 232 MiB (bounded preflight; `preflight_only=1`, not paper eligible)
- `r3ddiff_analysis/traffic_standard_benchmark/single_seed_diagnostic/full_shape_preflight/20260719T102506Z/` -- 239 MiB (one validation-only full-shape part; `test_loaded=0`)
- `r3ddiff_analysis/traffic_336_192_adaptive_gate_sa1.0_calibrated_tiny/` -- 130 MiB

## `r3ddiff_memory/` (about 74 GiB total)

- `r3ddiff_memory/long_term_forecast_traffic_336_192_PatchTST_R3DStrongBackbone/` -- 45 GiB
- `r3ddiff_memory/long_term_forecast_ECL_336_192_PatchTST_R3DStrongBackbone/` -- 25 GiB
- `r3ddiff_memory/long_term_forecast_weather_336_192_PatchTST_R3DStrongBackbone/` -- 2.7 GiB
- `r3ddiff_memory/long_term_forecast_ETTm1_336_192_PatchTST_ETTm1_R3DStrongBackbone/` -- 830 MiB
- `r3ddiff_memory/long_term_forecast_ETTm1_96_192_DLinear_ETTm1_ftM_sl96_ll48_pl192_dm512_nh8_el2_dl1_df2048_expand2_dc4_fc3_ebtimeF_dtTrue_R3DDay1_0/` -- 703 MiB
- `r3ddiff_memory/long_term_forecast_ETTm1_336_192_PatchTST_ETTm1_R3DOOFBackbone/` -- 611 MiB
- `r3ddiff_memory/long_term_forecast_ETTm1_96_96_DLinear_ETTm1_ftM_sl96_ll48_pl96_dm512_nh8_el2_dl1_df2048_expand2_dc4_fc3_ebtimeF_dtTrue_R3DDay1_0/` -- 382 MiB
- `r3ddiff_memory/smoke_weather_336_192_PatchTST_val/` -- 283 MiB

## `results/` (about 11 GiB total)

- `results/long_term_forecast_traffic_336_192_PatchTST_custom_ftM_sl336_ll48_pl192_dm128_nh16_el3_dl1_df256_expand2_dc4_fc3_ebtimeF_dtTrue_Exp_0/` -- 4.1 GiB
- `results/long_term_forecast_ECL_336_192_PatchTST_custom_ftM_sl336_ll48_pl192_dm128_nh16_el3_dl1_df256_expand2_dc4_fc3_ebtimeF_dtTrue_Exp_0/` -- 2.4 GiB
- `results/long_term_forecast_False_ts100_PatchDN_ETTm1_96_192_SVQ_ETTm1_ftM_sl96_ll48_pl192_dm512_nh8_el2_dl1_df512_fc3_ebtimeF_dtTrue_Exp_0/` -- 831 MiB
- `results/long_term_forecast_weather_336_720_PatchTST_custom_ftM_sl336_ll48_pl720_dm128_nh16_el3_dl1_df256_expand2_dc4_fc3_ebtimeF_dtTrue_Exp_0/` -- 829 MiB
- `results/long_term_forecast_weather_336_336_PatchTST_custom_ftM_sl336_ll48_pl336_dm128_nh16_el3_dl1_df256_expand2_dc4_fc3_ebtimeF_dtTrue_Exp_0/` -- 372 MiB
- `results/long_term_forecast_ETTm2_336_720_PatchTST_ETTm2_ftM_sl336_ll48_pl720_dm128_nh16_el3_dl1_df256_expand2_dc4_fc3_ebtimeF_dtTrue_Exp_0/` -- 258 MiB
- `results/long_term_forecast_ETTm1_336_720_PatchTST_ETTm1_ftM_sl336_ll48_pl720_dm128_nh16_el3_dl1_df256_expand2_dc4_fc3_ebtimeF_dtTrue_Exp_0/` -- 257 MiB
- `results/long_term_forecast_ETTm1_96_192_freqbridge_FreqBridge_ETTm1_ftM_sl96_ll48_pl192_dm128_nh16_el3_dl1_df256_expand2_dc4_fc3_ebtimeF_dtTrue_FreqBridge_0/` -- 239 MiB
- `results/long_term_forecast_weather_336_192_PatchTST_custom_ftM_sl336_ll48_pl192_dm128_nh16_el3_dl1_df256_expand2_dc4_fc3_ebtimeF_dtTrue_Exp_0/` -- 197 MiB
- `results/long_term_forecast_ETTm2_336_336_PatchTST_ETTm2_ftM_sl336_ll48_pl336_dm128_nh16_el3_dl1_df256_expand2_dc4_fc3_ebtimeF_dtTrue_Exp_0/` -- 113 MiB
- `results/long_term_forecast_ETTm1_336_336_PatchTST_ETTm1_ftM_sl336_ll48_pl336_dm128_nh16_el3_dl1_df256_expand2_dc4_fc3_ebtimeF_dtTrue_Exp_0/` -- 113 MiB

## Other ignored roots

- `third_party/test_results/False_ts100_PatchDN_ETTm1_96_192_SVQ_ETTm1_ftM_sl96_ll48_pl192_dm512_nh8_el2_dl1_df512_fc3_ebtimeF_dtTrue_Exp_0/` -- 831 MiB
- `checkpoints/` -- 247 MiB total; no direct checkpoint subdirectory reaches 100 MiB.

No directory in this inventory was moved, deleted, compressed, overwritten,
copied, or symlinked by the `2026-07-23` evidence refresh. The refresh created
only lightweight tracked reports, metrics, policy/state files, and one future
Traffic No-Retrieval protocol. All listed experiment roots remain
ignored/uncommitted.

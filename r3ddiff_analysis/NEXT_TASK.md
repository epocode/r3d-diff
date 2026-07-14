# Next Task: Matched ECL-336-192 q2048 No-Retrieval Comparison

## Objective

Generate and score a q2048 No-Retrieval residual-diffusion comparison against the completed frozen Full R3D result, using the existing checkpoint, 100 samples, validation-only calibration, and the same 56-combination calibration budget.

This remains fixed-query evidence. It is not paper-level full-test evidence.

## Authorization

The user explicitly authorized executing the next stage on 2026-07-14 after the Full R3D Stage A pass was reported.

## Read First

- `AGENTS.md`
- `r3ddiff_analysis/CURRENT_STATE.md`
- `r3ddiff_analysis/WORKSPACE_POLICY.md`
- `r3ddiff_analysis/ecl_192_q2048_full_r3d_result.md`
- `r3ddiff_analysis/ecl_336_192_paired_eval_preflight.md`
- `scripts/r3ddiff/train_ecl_no_retrieval_diffusion_336_192.sh`

Do not read the entire experiment log unless one of these files identifies a missing historical fact.

## Frozen Comparison Inputs

- Checkpoint: `r3ddiff_analysis/ECL_336_192_PatchTST_R3DDiff_no_retrieval/r3ddiff_v0.pt`
- Memory: `r3ddiff_memory/long_term_forecast_ECL_336_192_PatchTST_R3DStrongBackbone`
- No retraining.
- `max_queries=2048` for validation and test.
- `num_samples=100`, `sample_steps=20`, `start_t=30`, `x0_clip=3`.
- `prior_mode=zero`, `shrink_alpha=0`, `center_samples=zero`, `calibration_center=sample_mean`.
- `base_noise_scale=1.0`, `uncert_noise_scale=3.0`, `common_noise_sample=0.0`.
- Selection metrics: CRPS and CRPS_SUM, using validation only.
- Equal calibration grid: 8 `sum_scale` values (`0.5 0.75 1.0 1.25 1.5 2.0 2.5 3.0`) x 7 `residual_scale` values (`0.25 0.5 0.75 1.0 1.25 1.5 2.0`).
- Use the same validation/test query ordering and seeds as the completed Full R3D q2048 protocol.

## Required Work

1. Run the primary-worktree artifact check and recheck CUDA/GPU availability.
2. Audit the q512 No-Retrieval cache metadata and Full R3D q2048 manifests to freeze exact seeds and query ordering before launch.
3. Add or verify a confirmation-gated, durable part-cache q2048 No-Retrieval entry point that never retrains and can resume missing validation/test parts.
4. Use `nohup`/`setsid`, an independent log, stdin `/dev/null`, and record PID, log, and full command.
5. Generate/resume exactly 2048 validation and 2048 test queries with 100 samples; do not assemble or overwrite giant merged arrays.
6. Score the completed part caches using validation-only selection and the equal 56-combination grid.
7. Verify 56 compatible state rows, both final metrics files, cache coverage, and point non-regression.
8. Compare matched q2048 Full R3D versus No-Retrieval on MSE, MAE, CRPS, and CRPS_SUM. Do not infer a q2048 retrieval advantage before this comparison completes.
9. Keep both rows labeled fixed-query and report metric-specific selected configurations explicitly.
10. Update state, handoff, experiment log, lightweight results, and Git commit.

## Stop Conditions

- Any train/test leakage, query-order/seed mismatch, cache corruption, or incompatible fingerprint.
- The existing checkpoint or required memory is missing.
- CUDA failure; do not fall back to CPU.
- Any proposal to tune from q2048 test labels.
- Any need to move, delete, compress, overwrite, or symlink large artifacts.
- Full-test expansion; the 5069-query paper-level run still requires separate user confirmation.

## Definition of Done

- No-Retrieval validation and test part caches each have 2048 complete queries.
- Validation-only sweep has 56 compatible completed rows.
- CRPS-selected and CRPS_SUM-selected final metrics both exist.
- The matched q2048 Full-versus-No-Retrieval comparison and evidence class are explicit.
- State, next-task handoff, experiment log, lightweight metrics, and Git commit are complete.

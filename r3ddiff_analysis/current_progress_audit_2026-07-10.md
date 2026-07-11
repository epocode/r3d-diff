# R3D-Diff Current Progress Audit

Date: 2026-07-10

## Scope

This audit follows the handoff objective: preserve prior work, inspect the existing repository and nearby R3D-Diff artifacts before changing models or launching large training, classify current evidence, and decide whether to continue, repair, or restart.

## GPU Check

`nvidia-smi` was run at handoff start. Three NVIDIA GeForce RTX 4090 GPUs were detected, with no running processes. GPU state is usable; no CPU fallback is needed.

## Git State

- Branch: `main`, ahead of `origin/main` by 7 commits.
- Uncommitted tracked change: `dataset_related.ipynb` kernel display metadata only (`3.14.5` to `3.14.5.final.0`).
- Staged changes: none.
- Major untracked research artifacts:
  - `r3ddiff_analysis/`
  - `r3ddiff_memory/`
  - `scripts/r3ddiff/`
  - R3D-Diff tools under `tools/`
- Recent committed FreqBridge/D3U history exists through 2026-07-07, but the active untracked work is now R3D-Diff.

Important implication: the current R3D-Diff code, scripts, memory banks, and results are mostly untracked. They are valuable but not yet protected by Git history.

## Existing Structure

The project already has an R3D-Diff research record system under `r3ddiff_analysis/`. Do not create a parallel structure.

Key records:
- `r3ddiff_analysis/experiment_log.md`
- `r3ddiff_analysis/baseline_protocol.md`
- `r3ddiff_analysis/baseline_targets.md`
- `r3ddiff_analysis/coverage_audit.tsv`
- `r3ddiff_analysis/r3ddiff_results_summary.tsv`
- `r3ddiff_analysis/benchmark_report.md`
- `r3ddiff_analysis/next_gpu_runs.md`
- `r3ddiff_analysis/formal_config_selection_*.md`

Key implementation/tools:
- `tools/export_residual_memory.py`
- `tools/analyze_residual_retrieval.py`
- `tools/train_reliability_gate.py`
- `tools/train_r3ddiff_v0.py`
- `tools/calibrate_r3ddiff_sampling.py`
- `tools/calibrate_r3ddiff_all.py`
- `tools/sweep_r3ddiff_sampling.py`
- `tools/summarize_r3ddiff_results.py`
- `tools/audit_r3ddiff_coverage.py`
- `tools/make_r3ddiff_benchmark_report.py`
- `tools/select_r3ddiff_formal_configs.py`

Key scripts:
- `scripts/r3ddiff/run_existing_patchtst_r3d.sh`
- `scripts/r3ddiff/weather_192_stage1_scan.sh`
- `scripts/r3ddiff/weather_192_quick_scan.sh`
- `scripts/r3ddiff/sweep_retrieval_prior_existing.sh`
- `scripts/r3ddiff/train_missing_patchtst_backbones.sh`

## Implementation Audit

R3D-Diff is not just a proposal. There is a runnable pipeline:

1. Export deterministic backbone predictions and residual memory from train/val/test splits.
2. Retrieve top-k training residuals using train-normalized history features.
3. Build residual prior and uncertainty from retrieved residuals.
4. Train a residual DDPM/bridge denoiser conditioned on `mu`, residual prior, and uncertainty.
5. Calibrate generated samples using validation-set scaling, including sum-decomposed CRPS_SUM calibration.
6. Summarize and compare against RATD/MMPD targets.

Leakage-related checks:
- Retrieval for val/test queries uses train memory only.
- Train split retrieval excludes exact self matches via `query_indices` in `compute_topk`.
- Feature standardization for retrieval uses train statistics.
- Calibration chooses scales on validation and then reports test.

Known caution:
- Some reliability labels use future/residual distance, but those are used for analysis/training-time supervision, not as inference features in the current `train_r3ddiff_v0.py` path.
- The learned reliability gate showed unstable residual Spearman on the strong PatchTST backbone and is not currently a reliable core component.

## Artifact Counts

- Backbone checkpoints: 45 `checkpoint.pth` files.
- R3D residual memory directories: 7 directories with `.npz` split exports.
- R3D metrics/calibration/sweep JSON files: 135.
- R3D result/report files at top level of `r3ddiff_analysis/`: present and actively used.

## Result Coverage

From `coverage_audit.tsv`:
- ETTm1 has PatchTST checkpoints for horizons 96/192/336/720; only 192 has R3D memory/result.
- Weather has PatchTST checkpoints for 96/192/336/720; 192 has R3D memory/result.
- Traffic has PatchTST checkpoints for at least 96/192 in the audit table; 192 has R3D memory/result.
- Electricity/ECL has 192 PatchTST checkpoint, memory, and R3D result; other horizons need backbone.
- Exchange has no matching PatchTST checkpoints in current coverage.

## Evidence Classification

### Verified

These are credible as engineering evidence because code, memory, checkpoint/result paths, and metric files are present:

- R3D-Diff residual-memory export pipeline.
- Retrieval/self-match exclusion logic.
- D3U-style CRPS_SUM quantile implementation in R3D tools.
- PatchTST-backed R3D-Diff 192-horizon runs for ETTm1, Weather, Traffic, and ECL/Electricity.
- Existing benchmark/coverage summaries generated from local artifacts.

### Partially Verified

These have real outputs but are not yet final-paper evidence:

- Calibrated 192-horizon R3D-Diff results in `r3ddiff_results_summary.tsv`.
- Formal config selection files for ETTm1/Weather/Traffic.
- ECL fine sweeps and prior-center/uncertainty-shrink sweeps.

Reasons: many runs use reduced budgets such as 32/64/128 test queries, 2/4/8 samples, or short training. They are strong pilot signals but not final protocol results.

### Unverified

- Some older CPU smoke outputs and diagnostic directories.
- Results without clear relation to the latest scripts or without enough budget metadata for paper comparison.
- The exact pre-Codex baseline commit for the untracked R3D-Diff work cannot be reliably inferred.

### Failed or Negative

- PatchTST reliability gate v2 is unstable on strong residuals: residual Spearman was poor or split-inconsistent.
- Low-learning-rate denoiser improved coverage slightly but hurt CRPS.
- Retrieval-blend post-hoc calibration often selected retrieval scale `0.0`; direct blending of retrieved residual trajectories is not yet useful.
- Lowering ECL noise reached a plateau around CRPS `0.20286`.

### External

- RATD, MMPD, and D3U paper targets in `baseline_targets.md` and `benchmark_report.md`.

## Current Best Local Signals

These are pilot/partial results, not frozen final results:

- ETTm1-192: MSE improves over MMPD target, but CRPS remains worse.
- Weather-192: MSE is strong; CRPS is better than RATD average but still above MMPD average.
- Traffic-192: MSE improves, but CRPS remains far above MMPD target.
- ECL-192: MSE is strong and CRPS is close to MMPD target, but still slightly worse in best summarized runs.

Overall: the method has a credible point-forecast/residual-prior benefit, while probability quality is not yet uniformly competitive.

## Current Stage

Stage 7: Pilot experiments, with partial Stage 8 evidence for 192-horizon strong-backbone comparisons.

Basis:
- Runnable residual diffusion and calibration pipeline exists.
- Several datasets have 192-horizon results.
- Coverage across datasets/horizons and final sample/query budgets is incomplete.
- The primary research claim and statistical comparison units are not yet frozen for final testing.

## Strategy Decision

Decision: Continue.

Do not restart. The current implementation is coherent, reusable, and already produced useful evidence. There is no confirmed systemic data leakage or task-definition failure.

However, continue with two repair-style hygiene tasks before claiming paper-level results:

1. Protect and document untracked R3D-Diff artifacts in Git or another explicit snapshot.
2. Freeze the final evaluation protocol before full-budget reruns.

## Main Risks

- Most R3D-Diff work is untracked, so it is easy to lose or misattribute.
- Many “best” results come from small query/sample budgets.
- Current summaries sometimes compare single-horizon local results against paper averages; this is useful for guidance but not a fair final claim.
- Per-variable CRPS is currently a vectorized sample CRPS approximation in local tools, while D3U used the `CRPS` package; final reporting should either match D3U exactly or state the distinction.
- Reliability-aware retrieval is not yet convincingly learned; current working benefit mostly comes from shrinked similarity prior, residual diffusion, common noise, joint uncertainty, and validation calibration.

## Recommended Next Strategy

Continue the R3D-Diff route, but narrow the next milestone:

1. Freeze a 192-horizon pilot protocol for ETTm1, Weather, Traffic, and ECL:
   - seq_len `336`
   - pred_len `192`
   - fixed selected configs from existing formal selection files
   - full test split or pre-declared max query budget
   - 100 samples for final CRPS/CRPS_SUM
   - D3U-compatible CRPS_SUM and clearly defined per-variable CRPS
2. Re-evaluate existing best checkpoints under that frozen protocol before training new variants.
3. Only after full-budget 192-horizon evidence is clear, expand to horizons 96/336/720.

## Next Unique Highest-Priority Task

Create and run a full-budget evaluation-only script for the already-trained best 192-horizon checkpoints, starting with Weather and ECL because they are closest to publishable baseline gaps.

This should not train new models. It should:
- run `nvidia-smi` first;
- use existing checkpoints and memory banks;
- generate 100 samples;
- evaluate on the full test split or a frozen query budget;
- write metrics and exact commands under `r3ddiff_analysis/`;
- then regenerate coverage, summary, and benchmark reports.

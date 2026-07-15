# Matched D3U ETTm1-336-192 Launch

Date: `2026-07-15`

## Protocol

This run adapts the local D3U implementation to the frozen R3D comparison protocol:

- dataset: ETTm1
- `seq_len=336`, `pred_len=192`, features `M`
- seed `2021`
- SparseVQ condition model with validation-only early stopping
- PatchDN residual diffusion with 100 diffusion timesteps
- 100 samples and 20 DPM-Solver sampling steps
- full test set: 11329 queries
- metrics: sample-mean MSE/MAE, sample CRPS, D3U quantile CRPS, D3U-style CRPS_SUM, PICP90, sample standard deviation

This is a matched local `336/192` baseline. The D3U paper's official `96/192` track remains separate.

## Safety and Durability Changes

- Removed per-epoch test evaluation from both condition and diffusion training; validation alone selects checkpoints.
- Added exact condition-checkpoint path support, avoiding checkpoint copies or artifact-layout changes.
- Fixed D3U's late `CUDA_VISIBLE_DEVICES` mutation so physical GPU 2 is addressed consistently.
- Fixed SparseVQ/PatchDN sequence-length-dependent shapes for `seq_len=336`.
- Added confirmation gating and checkpoint-based stage resume.
- Added per-batch metric parts with checkpoint fingerprints, manifest compatibility checks, deterministic part seeds, atomic writes, and exact merge formulas.
- Raw `(B,100,192,C)` full-test arrays are not retained.

## Validation

- `python -m unittest tests.test_d3u_durable_metrics`: 3 tests passed.
- Python compilation passed for the modified D3U entry points and durable metric helper.
- Shell syntax check passed for `scripts/r3ddiff/run_d3u_ettm1_336_192.sh`.
- GPU 2 smoke passed two condition training batches, one condition validation batch, two diffusion training batches, one diffusion validation batch, and one full sampling batch.
- Smoke metrics are diagnostic only and must not be promoted as D3U results.

## Formal Launch

- implementation commit: `dc52d6f`
- PID: `30599`
- command: `CONFIRM_LONG_D3U=1 GPU=2 bash scripts/r3ddiff/run_d3u_ettm1_336_192.sh`
- log: `r3ddiff_analysis/d3u_matched_336_192/ETTm1/run_20260715T065737Z.log`
- output: `r3ddiff_analysis/d3u_matched_336_192/ETTm1/`

The previously authorized ECL q2048 No-Retrieval job continues independently on GPU 1.

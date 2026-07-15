# Next Task: Complete Matched D3U ETTm1-336-192 Reproduction

## Objective

Finish the authorized local D3U reproduction on ETTm1 with `seq_len=336`, `pred_len=192`, 100 samples, 20 DPM-Solver steps, and full-test MSE, MAE, sample CRPS, and D3U-style CRPS_SUM.

Do not start Weather, ECL, or Traffic until the ETTm1 implementation, runtime, and metrics have been verified.

## Authorization

The user explicitly authorized the recommended matched D3U plan on 2026-07-15. The formal ETTm1 job was launched on physical GPU 2.

## Running Inputs

- Code commit: `dc52d6f` (`Add durable matched D3U evaluation`)
- Wrapper PID: `30599`
- Command: `CONFIRM_LONG_D3U=1 GPU=2 bash scripts/r3ddiff/run_d3u_ettm1_336_192.sh`
- Log: `r3ddiff_analysis/d3u_matched_336_192/ETTm1/run_20260715T065737Z.log`
- Output root: `r3ddiff_analysis/d3u_matched_336_192/ETTm1/`
- Data: `/root/coding/dataset/ETT-small/ETTm1.csv`
- Seed: `2021`
- Condition model: SparseVQ, validation-only early stopping
- Diffusion: PatchDN residual diffusion, 100 diffusion timesteps, 20 DPM-Solver sampling steps
- Test rows: `11329`
- Samples: `100`

## Required Work

1. Monitor PID and log; verify CUDA remains on physical GPU 2 and never fall back to CPU.
2. Verify the validation-selected condition checkpoint and diffusion checkpoint are readable.
3. Let durable full-test evaluation finish or resume missing metric parts with the same command.
4. Verify manifest checkpoint fingerprints, expected part coverage, and final `metrics.json`/`metrics.txt`.
5. Report MSE, MAE, sample CRPS, D3U quantile CRPS, D3U-style CRPS_SUM, PICP90, and sample standard deviation.
6. Compare only the matched `336/192` metrics against R3D; keep official D3U `96/192` paper numbers in a separate protocol track.
7. Record runtime, coverage, commands, negative findings, and uncommitted artifact paths.
8. Update state, experiment log, machine-readable comparison inputs if eligible, and Git commit.
9. Only after ETTm1 passes the pipeline audit, prepare the next single-dataset D3U stage, normally Weather.

## Stop Conditions

- CUDA failure; do not fall back to CPU.
- Any use of test labels for checkpoint or hyperparameter selection.
- Checkpoint fingerprint or durable manifest mismatch.
- Cache corruption or unexpected query count.
- Any need to delete, move, compress, overwrite, or symlink large artifacts.
- A protocol change that would make the result incomparable with the frozen `336/192` design.

## Definition of Done

- Condition and diffusion checkpoints exist and were selected without test feedback.
- All expected full-test durable metric parts exist.
- Final metrics are reproducible from the parts and pass lightweight consistency checks.
- The result is labeled matched local D3U `336/192`, not official `96/192` reproduction.
- State, next-task handoff, experiment log, lightweight result files, and Git commit are complete.

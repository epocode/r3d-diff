# SARAF Local Protocol and Execution Audit

Date: `2026-08-01`

## Identity

- Paper: `Stationarity-Aware Retrieval-Augmented Time Series Forecasting`,
  KDD 2026, arXiv `2606.04135`.
- Local PDF: `papers/SARAF_KDD2026_2606.04135.pdf`, SHA256
  `233b3f115207ded537514d50b512ec56e2161f29f0ac8ace7ff9e644d20ec0bd`.
- Official source: `/home/epoc/coding/SARAF`, clean `main` commit
  `d3eee1b9542af29799847c2718ec7fc5ae7e07ea`, remote
  `https://github.com/ShiqiaoZhou/SARAF.git`.
- All four matched CSVs pass the frozen manifest checks.

## Paper and matched protocol

SARAF is a deterministic point forecaster and contributes only MSE/MAE. The
paper uses `seq_len=720` and reports three-run means. The project comparison
instead freezes `seq_len=336`, `pred_len=192`, `features=M`, and seed `2021`.
Published rows are therefore targets, not protocol-matched results.

The paper evaluates ETTm1, Electricity, and Traffic, but not Weather. Weather
is an explicitly labeled out-of-paper method extension using the public parser
defaults: learning rate `1e-3`, time weight `0.5`, and `K=20`. Official
horizon-192 scripts provide ETTm1 (`1e-4`, `0.1`, `20`), Electricity
(`1e-2`, `0.9`, `20`), and Traffic (`1e-3`, default `0.5`, `10`). Other
frozen values are candidate pool `M=100`, MMR temperature `0.1`, sigma range
`[0.05,0.30]`, lambda range `[0.30,0.90]`, batch size `32`, and 10 epochs.

The paper's horizon-192 targets are ETTm1 `0.331/0.370`, Electricity
`0.143/0.241`, and Traffic `0.385/0.274` for MSE/MAE. It has no Weather target.

## Source audit and adapter

The stock path is protocol-ineligible: model construction prepares train,
validation, and test retrievals before training, and the training loop scores
test loss after every epoch. It also materializes all windows and all three
retrieved-future tensors. The guarded runner separates train/validation from
test and requires a validation freeze plus explicit test authorization.

`tools/run_saraf_matched_336_192.py` performs the same full-memory float32
Pearson and time-aligned search in blocks. It persists Top-100 scores/indices,
then applies the official stochastic MMR and adaptive Gaussian aggregation.
Only final selected indices/weights are retained; train futures are rebuilt per
model batch. Formal stride remains 1 and no ANN approximation is used.

## Validation evidence

- Preflight: `r3ddiff_analysis/saraf_campaign_preflight_2026-08-01.json`, pass.
- Launcher preflight: `r3ddiff_analysis/saraf_launcher_preflight_2026-08-01.json`,
  pass, RTX 5070 idle, monitor exception recorded, no test access.
- Nine focused protocol/launcher tests pass.
- Synthetic CUDA retrieval matches the official implementation at
  `rtol=2e-5, atol=2e-5`, including nonzero time-alignment weight, stochastic
  MMR, adaptive Gaussian weighting, and future reconstruction.
- ETTm1 validation smoke: 2 queries, 1,024 candidates, finite `(2,192,7)`.
- Traffic validation benchmark: 2 queries against 11,751 candidates, finite
  `(2,192,862)`; total smoke time about 14.1 seconds.

## Proposed execution envelope

- Sequential ETTm1, Weather, ECL, Traffic on exclusive `cuda:0` (RTX 5070).
- Seed `2021`; deterministic point forecasts; MSE/MAE only; no sample count.
- Per dataset: train/validation retrieval, 10-epoch validation checkpoint
  selection, freeze, then one separately gated full test.
- At most 12 wall-clock hours and 5 GiB new outputs. Expected persistent
  retrieval caches are well below 1 GiB; the larger allowance covers recovery,
  checkpoints, and logs.
- Resume at completed retrieval candidate blocks and completed epochs.
- Stop on CUDA/NVML failure, non-finite output, identity/protocol mismatch,
  leakage, time/disk limit, or any required configuration change. No CPU
  fallback.
- This server records the user's existing explicit QQ-monitor exception as
  `disabled_by_explicit_user_instruction_for_this_server`; PID, status,
  progress, completion markers, and watchdogs remain active.

Long execution has not started and test data has not been instantiated.

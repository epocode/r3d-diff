# Next Task: Run RATD Adapter ETTm1 Train/Validation Freeze

## Objective

Run the explicitly labeled non-official RATD adapter reproduction on ETTm1
through no-test train/validation freeze.

## Starting Point

- The prior RATD ETTm1 validation freeze
  `r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/20260729T053845Z/`
  is **suspect** and must not advance to frozen test.
- Faithful official RATD remains blocked because the public/local official TCN
  path is incomplete and the available checkpoint/config are tied to `L=96`
  and `H=168`, not the frozen `336/192` protocol.
- The user authorized a best-effort adapter reproduction.
- Adapter protocol files:
  - `r3ddiff_analysis/ratd_adapter_reproduction_protocol_2026-07-30.md`;
  - `r3ddiff_analysis/ratd_adapter_reproduction_protocol_2026-07-30.json`.
- Adapter smoke outputs:
  - `r3ddiff_analysis/ratd_adapter_loader_smoke_2026-07-30.json`;
  - `r3ddiff_analysis/ratd_adapter_forward_smoke_2026-07-30.json`;
  - `r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/smoke_adapter_trainval_20260730T_adapter/`.

## Required Next Step

Launch ETTm1 `train-val` with:

- `--reference-mode nearest_train_history`;
- `--adapter-reproduction`;
- `--device cuda:0,1,2,3`;
- `--batch-size 32`;
- `--val-batch-size 32`;
- `--epochs 50`;
- `--patience 10`;
- `--checkpoint-selection proxy_loss`;
- no AMP;
- no test access.

Register the run with the QQ monitor and provide a compact progress-only
command showing epoch, train/validation batch, best selection metric, and
early-stop counter. After validation freeze completes, update state/log and
commit lightweight records; frozen test remains a separate request.

## Boundary

Do not launch frozen-test sampling, post-hoc calibration, downloads, large
artifact relocation, or `paper/` work. Do not report this run as faithful
official RATD unless later validated against official `336/192` artifacts.

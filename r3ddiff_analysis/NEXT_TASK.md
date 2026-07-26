# Next Task: Prepare next matched NsDiff dataset protocol

## Objective

Prepare the next matched NsDiff dataset protocol after the completed ETTm1
result. Do not start new long training, downloads, post-hoc calibration, other
dataset test access, or paper work until the user confirms the separate budget.

## Completed Validation Freeze

- Run ID: `20260725T030021Z`.
- Root:
  `r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T030021Z/`.
- Former PID/PGID: `1177431` exited.
- Command file: `launch_command.sh`.
- Logs: `train_val.stdout.log`, `train_val.stderr.log`.
- Launch record: `launch_record.json`.
- Manifest: `train_val_launch_manifest.json`.
- Freeze file: `validation_freeze.json`.
- Checkpoint directory:
  `runs/NsDiff4/ETTm1/w336h1s192/d744b53f4f6b0e39ec61ecf7ecee4a2a/`.
- Best selection metric: `val.crps=0.40991148352622986`.
- Best validation history row/epoch index: `2`.
- Validation rows: `13`.
- Early stop: true, patience reached `10/10`.
- Test access: forbidden.

## Authorized Test Protocol

- Protocol file:
  `r3ddiff_analysis/nsdiff_ettm1_frozen_test_protocol_2026-07-25.json`.
- Completed attempt: `20260725T181119Z`.
- Former PID/PGID: `3247801`; python child PID `3247806`.
- Active logs:
  - `frozen_test_20260725T181119Z.stdout.log`;
  - `frozen_test_20260725T181119Z.stderr.log`.
- Previous startup attempts:
  - unsuffixed `frozen_test.stderr.log`: failed before sampling because
    `frozen-test` lacked `epochs/patience` parser defaults;
  - `20260725T180741Z`: failed before sampling because the NsDiff experiment
    object had not called `_setup_run(seed)` before checkpoint loading.
- Test access scope: ETTm1 only, frozen checkpoint selected by validation
  `val.crps`.
- Output root:
  `r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T030021Z/`.
- Raw output shape before conversion: NsDiff `(B,H,C,S)`.
- Frozen cache shape: `(B,S,H,C)`.
- Split: full ETTm1 test, expected `11329` rows.
- Samples: `100`.
- Device: primary `cuda:0`.
- Batch size: `32`.
- Part rows: `128`, atomic compressed `.npz` parts under
  `sample_part_cache/test_sample_parts/`.
- Metrics from the same raw ensemble:
  MSE, MAE, sample CRPS, D3U-style CRPS_SUM, PICP90.
- Scales: raw-to-raw only, `sum_scale=1.0`, `residual_scale=1.0`.
- Budget: approximately `45--90 min` sampling plus scoring, approximately
  `6--12 GiB` compressed raw test part cache.
- Recovery: existing complete parts are shape-checked and skipped; metrics are
  written only after full coverage succeeds.
- Final coverage: `89` test sample parts, `11329/11329` rows.
- Diagnostic original-scale file: `test_metrics.json`.
- Formal train-standardized result file: `test_metrics_standardized.json`.
- Formal ETTm1 metrics:
  - MSE `0.4303633092271083`;
  - MAE `0.4277945608049062`;
  - sample CRPS `0.3236970471450523`;
  - CRPS_SUM `0.6294181708825443`;
  - PICP90 `0.8057952962056921`.

## Frozen Train/Validation Protocol

- Dataset: ETTm1.
- Frozen protocol: `seq_len=336`, `pred_len=192`, `features=M`,
  `samples=100`, `diffusion_steps=20`.
- Source: `/root/coding/NsDiff` at commit
  `dd7b97ae0c47629986f72ba01effbbdc1d44be2b` on clean `main`.
- Data: `/root/coding/dataset/ETT-small/ETTm1.csv`, SHA256
  `6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e`.
- Seed: `2021`.
- Training: `epochs=50`, `patience=10`, `batch_size=32`, `num_worker=0`.
- Training device: `cuda:0,1,2,3`.
- Training parallel mode: `torch.nn.DataParallel`.
- Validation sampling mode: `primary_device_unwrapped` on `cuda:0`.
- Loader: local CSV train/validation only; no stock download path and no test
  dataset/loader.
- Selection: validation-only checkpoint selection by `val.crps`.
- Test access: forbidden in this stage; test export/scoring requires later
  separate confirmation after validation freeze.
- Budget: four RTX 2080 Ti GPUs during training, primary GPU during
  validation sampling, approximately `4--14 h` subject to validation overhead,
  approximately `10--40 GiB` before any test export.

## Frozen Test Command

```bash
PYTHONPATH=/root/coding/NsDiff .venv/bin/python tools/run_nsdiff_matched_336_192.py frozen-test \
  --dataset ETTm1 \
  --output-root /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T030021Z \
  --validation-freeze /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T030021Z/validation_freeze.json \
  --seed 2021 \
  --batch-size 32 \
  --part-rows 128 \
  --score-chunk-size 64 \
  --device cuda:0 \
  --confirm-test-access
```

## Previous Train/Validation Command

```bash
PYTHONPATH=/root/coding/NsDiff .venv/bin/python tools/run_nsdiff_matched_336_192.py train-val \
  --dataset ETTm1 \
  --output-root /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T030021Z \
  --seed 2021 \
  --epochs 50 \
  --patience 10 \
  --batch-size 32 \
  --num-worker 0 \
  --device cuda:0,1,2,3 \
  --confirm-long-run
```

## Completed Health/Leakage Check

- Process group `1177431` exited after early stopping.
- GPUs are idle again.
- stdout confirms `train steps: 34033`, `val steps: 11329`, and
  `test steps: forbidden`.
- The run directory is under the canonical primary worktree.
- Four GPUs are active during training; first sustained check showed about
  `1161--1257 MiB` used per GPU and nonzero utilization on all GPUs.
- The run completed epoch 0 training and entered validation. It has progressed
  past the former first-validation-batch crash point to at least `320/11329`
  validation rows without the previous `32` vs `8` DataParallel mismatch.
- Final stdout reports `status=validation_freeze_complete`.
- No `Traceback`, `RuntimeError`, `Error`, or `Exception` was found in stdout
  or stderr.
- No test/sample artifacts were found by the lightweight filename scan.
- No new output-root leak appeared under `/root/coding/NsDiff`; only old failed
  run `20260725T021844Z` remains there.

## Validation Completed For Repair

- `.venv/bin/python -m unittest -v tests.test_nsdiff_matched_adapter`:
  `13/13` passed.
- `.venv/bin/python -m py_compile tools/run_nsdiff_matched_336_192.py tests/test_nsdiff_matched_adapter.py`:
  passed.
- `.venv/bin/python tools/run_nsdiff_matched_336_192.py launch-protocol --dataset ETTm1 --output /tmp/nsdiff_validation_unwrap_protocol.json`:
  passed.
- `.venv/bin/python tools/run_nsdiff_matched_336_192.py launch-protocol --dataset ETTm1 --output r3ddiff_analysis/nsdiff_ettm1_launch_protocol_2026-07-25.json`:
  passed.

## Stop Conditions

- Any `_test()` call.
- Any test dataset or test loader instantiation.
- Any auto-download attempt.
- Dataset hash, split, scaler, source identity, or output-root mismatch.
- CUDA/NVML failure; do not fall back to CPU.
- Resource envelope exceeded other than a numeric GPU temperature threshold.
- Non-finite loss or validation metric.

## Authorization Boundary

Do not start post-hoc calibration, remote execution, dependency downgrades,
additional long training, other datasets, other test access, or artifact
relocation without fresh user confirmation. Do not modify, review, or compile
`paper/`.

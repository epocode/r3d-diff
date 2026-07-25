# Next Task: Prepare NsDiff ETTm1 frozen test protocol from validation freeze

## Objective

Prepare the frozen NsDiff ETTm1 test/export/scoring protocol from the completed
no-test validation freeze. Present command, resource budget, recovery plan,
identity checks, metrics, output paths, and stop conditions for user
confirmation. Do not access test until confirmed.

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

## Protocol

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

## Command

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

Do not start full-test sampling, test loader/export/scoring, post-hoc
calibration, remote execution, dependency downgrades, additional long training,
or artifact relocation without fresh user confirmation. Validation checkpoint
freeze alone does not authorize test access. Do not modify, review, or compile
`paper/`.

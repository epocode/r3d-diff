# NsDiff no-test train/validation loop implementation - 2026-07-25

## Scope

This stage implements the real matched NsDiff ETTm1 train/validation loop but
does not start long training. The loop is guarded by `--confirm-long-run` and
keeps test access forbidden.

## Implementation

`tools/run_nsdiff_matched_336_192.py` now contains a matched NsDiff subclass
created by `build_no_test_nsdiff_forecast_class()`:

- `_init_data_loader()` is overridden to reuse the local CSV train/validation
  loader layer and never instantiate `test_dataset` or `test_loader`.
- `_test()` is overridden to raise immediately.
- `run_train_val_no_test()` mirrors the stock NsDiff epoch flow only for
  train and validation:
  - set up model, optimizer, loss, metrics, early stopper, and run directory;
  - train one epoch on train split;
  - evaluate validation only;
  - select checkpoint by `val.crps`;
  - save checkpoint and optimizer state after each epoch;
  - write `validation_history.jsonl`;
  - load best validation checkpoint and write `validation_freeze.json`.
- Long execution requires CUDA. `--device cpu --confirm-long-run` fails closed
  before any training, so there is no CPU fallback.

## Launch command after confirmation

The updated ETTm1 command recorded in
`r3ddiff_analysis/nsdiff_ettm1_launch_protocol_2026-07-25.json` is:

```bash
PYTHONPATH=/root/coding/NsDiff .venv/bin/python tools/run_nsdiff_matched_336_192.py train-val \
  --dataset ETTm1 \
  --output-root r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/<RUN_ID> \
  --seed 2021 \
  --epochs 50 \
  --patience 10 \
  --batch-size 32 \
  --num-worker 0 \
  --device cuda:0 \
  --confirm-long-run
```

## Protocol boundary

Training was not started in this stage. Before launching the command above,
the user must explicitly confirm:

- dataset: ETTm1 only;
- frozen protocol: `seq_len=336`, `pred_len=192`, `features=M`,
  `samples=100`, `diffusion_steps=20`;
- seed `2021`;
- `epochs=50`, `patience=10`, `batch_size=32`, `num_worker=0`, `device=cuda:0`;
- estimated budget: one RTX 2080 Ti, `6--18 h`, `10--40 GiB` before test;
- no test access during train/validation;
- validation checkpoint selection by `val.crps`;
- fail-closed stop conditions:
  - any `_test()` call;
  - any test dataset or loader instantiation;
  - any auto-download attempt;
  - dataset hash or split/scaler mismatch;
  - CUDA/NVML failure, with no CPU fallback;
  - resource envelope exceeded;
  - non-finite loss or metrics.

Full-test raw sample export remains separate and requires a second explicit
test-access confirmation after validation freeze.

## Verification

- `.venv/bin/python -m unittest -v tests.test_nsdiff_matched_adapter`: `10/10`
  passed.
- `.venv/bin/python -m py_compile tools/run_nsdiff_matched_336_192.py tests/test_nsdiff_matched_adapter.py`: passed.
- `.venv/bin/python tools/run_nsdiff_matched_336_192.py train-val --dataset ETTm1 --batch-size 2 --output-root /tmp/nsdiff_train_val_guard_check --output /tmp/nsdiff_train_val_guard_check.json`: passed with `long_training_started=false`.
- `.venv/bin/python tools/run_nsdiff_matched_336_192.py train-val --dataset ETTm1 --output-root /tmp/nsdiff_cpu_forbidden_check --confirm-long-run --device cpu`: failed closed with `CPU fallback is forbidden`.
- `.venv/bin/python tools/run_nsdiff_matched_336_192.py loader-smoke --dataset all --batch-size 1 --output r3ddiff_analysis/nsdiff_local_loader_smoke_2026-07-25.json`: passed.
- `.venv/bin/python tools/run_nsdiff_matched_336_192.py launch-protocol --dataset ETTm1 --output r3ddiff_analysis/nsdiff_ettm1_launch_protocol_2026-07-25.json`: passed.

`torch_timeseries` continued to emit pandas `FutureWarning` messages during
time-feature construction; they did not affect the guard or tests.

No sample arrays, memory banks, checkpoints, part caches, full validation
sampling outputs, or test outputs were created in this stage.

# Next Task: Reconfirm and relaunch NsDiff ETTm1 no-test train/validation

## Objective

Present the final ETTm1 matched NsDiff no-test train/validation protocol and,
only after explicit user confirmation, launch the guarded long run.

## Current interruption

The first confirmed launch attempt `20260725T021844Z` was stopped fail-closed
after detecting that relative output-root handling would place NsDiff run files
under `/root/coding/NsDiff/r3ddiff_analysis` instead of the canonical primary
worktree. No checkpoint or test access occurred. The runner has been patched
to normalize the output root to an absolute path before changing cwd into the
NsDiff source tree. Relaunch needs fresh explicit user confirmation.

## Launch protocol to confirm

- Dataset: ETTm1.
- Frozen protocol: `seq_len=336`, `pred_len=192`, `features=M`,
  `samples=100`, `diffusion_steps=20`.
- Source: `/root/coding/NsDiff` at commit
  `dd7b97ae0c47629986f72ba01effbbdc1d44be2b` on clean `main`.
- Data: `/root/coding/dataset/ETT-small/ETTm1.csv`, SHA256
  `6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e`.
- Seed: `2021`.
- Training: `epochs=50`, `patience=10`, `batch_size=32`, `num_worker=0`,
  `device=cuda:0`.
- Loader: local CSV train/validation only; no stock download path and no test
  dataset/loader.
- Selection: validation-only checkpoint selection by `val.crps`.
- Test access: forbidden in this stage; test export/scoring requires a later
  separate confirmation after validation freeze.
- Budget: one RTX 2080 Ti, approximately `6--18 h`, approximately `10--40 GiB`
  before any test export.
- Stop conditions:
  - any `_test()` call;
  - any test dataset or loader instantiation;
  - any auto-download attempt;
  - dataset hash or split/scaler mismatch;
  - CUDA/NVML failure, with no CPU fallback;
  - resource envelope exceeded;
  - non-finite loss or metrics.

## Command after confirmation

```bash
RUN_ID=$(date -u +%Y%m%dT%H%M%SZ)
PYTHONPATH=/root/coding/NsDiff .venv/bin/python tools/run_nsdiff_matched_336_192.py train-val \
  --dataset ETTm1 \
  --output-root /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/${RUN_ID} \
  --seed 2021 \
  --epochs 50 \
  --patience 10 \
  --batch-size 32 \
  --num-worker 0 \
  --device cuda:0 \
  --confirm-long-run
```

## Current implementation facts

- `tools/run_nsdiff_matched_336_192.py` now implements the guarded no-test
  train/validation loop.
- The command above is patched to use an absolute canonical output root.
- No valid train/validation run is currently active.
- The failed launch created only small preflight/log files in the primary
  worktree and two small NsDiff-side metadata/log files; no checkpoint, sample
  array, memory bank, part cache, full validation sampling output, or test
  output was produced.

## Explicit paper boundary

Do not write, revise, review, compile, or rebuild anything under `paper/`.
Paper work begins only when the user explicitly requests it in the current
task.

## Authorization boundary

This next-task record does not itself authorize long training, full validation
sampling, full-test sampling, test access, remote execution, data
copying/symlinking, large-artifact relocation, or dependency downgrades.
Start the command only after the user explicitly confirms this exact
protocol/resource/stop-condition package.

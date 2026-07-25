# Next Task: Confirm four-GPU NsDiff ETTm1 no-test train/validation relaunch

## Objective

Present the revised four-GPU ETTm1 matched NsDiff no-test train/validation
protocol and, only after explicit user confirmation, launch the guarded long
run.

## Current interruption

The first confirmed launch attempt `20260725T021844Z` was stopped fail-closed
after detecting that relative output-root handling would place NsDiff run files
under `/root/coding/NsDiff/r3ddiff_analysis` instead of the canonical primary
worktree. No checkpoint or test access occurred. The runner has been patched
to normalize the output root to an absolute path before changing cwd into the
NsDiff source tree.

The repaired absolute-output-root relaunch `20260725T022448Z` confirmed that
the path fix works: NsDiff created its run directory under the canonical
primary worktree, and no matching run directory appeared under
`/root/coding/NsDiff`. However, GPU0 reached `86C` during epoch 0 before any
validation pass or checkpoint/freeze write. The process group was stopped
with TERM under the resource-safety rule. Follow-up checks showed no remaining
processes, no checkpoint-like files, and a `170K` run root containing only
launch manifests/logs. No test access occurred.

The user then clarified that the server has four GPUs and requested no
numeric temperature-limit stop condition. The runner now supports
`--device cuda:0,1,2,3` using `torch.nn.DataParallel` over the NsDiff model,
conditional prediction model, and sigma model. Checkpoint state dicts remain
compatible with unwrapped model keys.

## Revised four-GPU launch protocol to confirm

- Dataset: ETTm1.
- Frozen protocol: `seq_len=336`, `pred_len=192`, `features=M`,
  `samples=100`, `diffusion_steps=20`.
- Source: `/root/coding/NsDiff` at commit
  `dd7b97ae0c47629986f72ba01effbbdc1d44be2b` on clean `main`.
- Data: `/root/coding/dataset/ETT-small/ETTm1.csv`, SHA256
  `6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e`.
- Seed: `2021`.
- Training: `epochs=50`, `patience=10`, `batch_size=32`, `num_worker=0`.
- Device: `cuda:0,1,2,3`; implementation mode `torch.nn.DataParallel`;
  primary device `cuda:0`.
- Loader: local CSV train/validation only; no stock download path and no test
  dataset/loader.
- Selection: validation-only checkpoint selection by `val.crps`.
- Test access: forbidden in this stage; test export/scoring requires a later
  separate confirmation after validation freeze.
- Budget: four RTX 2080 Ti GPUs, approximately `4--14 h` subject to
  DataParallel overhead, approximately `10--40 GiB` before any test export.
- Monitoring: record process, GPU memory/utilization, logs, and checkpoint
  progress periodically. No numeric GPU temperature hard-stop threshold is
  part of this protocol.
- Stop conditions:
  - any `_test()` call;
  - any test dataset or loader instantiation;
  - any auto-download attempt;
  - dataset hash or split/scaler mismatch;
  - CUDA/NVML failure, with no CPU fallback;
  - resource envelope exceeded other than the removed numeric temperature
    threshold;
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
  --device cuda:0,1,2,3 \
  --confirm-long-run
```

## Current implementation facts

- `tools/run_nsdiff_matched_336_192.py` implements the guarded no-test
  train/validation loop and four-GPU DataParallel mode.
- `r3ddiff_analysis/nsdiff_ettm1_launch_protocol_2026-07-25.json` has been
  regenerated with the revised four-GPU command.
- No valid train/validation run is currently active.
- Failed launches created only small preflight/log files; no checkpoint,
  sample array, memory bank, part cache, full validation sampling output, or
  test output was produced.

## Explicit paper boundary

Do not write, revise, review, compile, or rebuild anything under `paper/`.
Paper work begins only when the user explicitly requests it in the current
task.

## Authorization Boundary

This next-task record does not itself authorize long training, full validation
sampling, full-test sampling, test access, remote execution, data
copying/symlinking, large-artifact relocation, or dependency downgrades.
Start the revised command only after the user explicitly confirms this exact
four-GPU protocol/resource/stop-condition package.

# Next Task: Monitor NsDiff ETTm1 four-GPU no-test train/validation run

## Objective

Monitor running run `20260725T024742Z` to validation freeze or fail-closed
stop, without test access.

## Running Run

- Dataset: ETTm1.
- Run ID: `20260725T024742Z`.
- Root:
  `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T024742Z/`.
- Command file: `launch_command.sh`.
- Outer PID / session / process group: `996840`.
- Logs:
  - `train_val.stdout.log`
  - `train_val.stderr.log`
- Device: `cuda:0,1,2,3`.
- Parallel mode: `torch.nn.DataParallel`.
- Protocol: `seq_len=336`, `pred_len=192`, `features=M`, `samples=100`,
  `diffusion_steps=20`, `seed=2021`, `epochs=50`, `patience=10`,
  `batch_size=32`, `num_worker=0`.
- Selection: validation-only `val.crps`.
- Test access: forbidden.

## First Health Check

- Preflight and ETTm1 loader smoke completed under the run root.
- Git and workspace checks passed before launch.
- NsDiff source `/root/coding/NsDiff` was clean at commit
  `dd7b97ae0c47629986f72ba01effbbdc1d44be2b`.
- CUDA allocation worked on all four visible RTX 2080 Ti GPUs.
- The run entered the no-test loop:
  - `train steps: 34033`
  - `val steps: 11329`
  - `test steps: forbidden`
- First GPU check showed all four GPUs active.
- No matching new run directory appeared under `/root/coding/NsDiff`.

## Monitor Commands

```bash
ps -o pid,ppid,sid,pgid,stat,etime,cmd --forest -g 996840
nvidia-smi --query-gpu=index,temperature.gpu,memory.used,memory.free,utilization.gpu --format=csv,noheader,nounits
tail -n 80 /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T024742Z/train_val.stdout.log
tail -n 80 /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T024742Z/train_val.stderr.log
find /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T024742Z -type f \( -name '*.pth' -o -name 'validation_history.jsonl' -o -name 'validation_freeze.json' \) -print
```

## Stop Conditions

- Any `_test()` call.
- Any test dataset or test loader instantiation.
- Any auto-download attempt.
- Dataset hash, split, scaler, source identity, or output-root mismatch.
- CUDA/NVML failure; do not fall back to CPU.
- Resource envelope exceeded other than a numeric GPU temperature threshold.
- Non-finite loss or validation metric.

## Authorization Boundary

Do not start full validation export outside this train/validation loop, full
test sampling, test loader/export/scoring, post-hoc calibration, remote
execution, dependency downgrades, or artifact relocation without fresh user
confirmation. Do not modify, review, or compile `paper/`.

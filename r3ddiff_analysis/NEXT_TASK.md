# Next Task: Confirm and launch Weather matched NsDiff no-test train/validation

## Objective

If the user confirms the complete resource envelope, launch the Weather matched
NsDiff train/validation-only run. Do not start without that confirmation. Do
not start downloads, post-hoc calibration, Weather test access, other dataset
test access, or any `paper/` work.

## Prepared Protocol

- Report:
  `r3ddiff_analysis/nsdiff_weather_protocol_preparation_2026-07-26.md`.
- Launch protocol:
  `r3ddiff_analysis/nsdiff_weather_launch_protocol_2026-07-26.json`.
- Preflight:
  `r3ddiff_analysis/nsdiff_next_dataset_preflight_2026-07-26.json`.
- Loader audit:
  `r3ddiff_analysis/nsdiff_next_dataset_loader_audit_2026-07-26.json`.

## Dataset Identity

- Dataset: Weather.
- NsDiff dataset type: `Weather`.
- Data file: `/root/coding/dataset/weather/weather.csv`.
- Data SHA256:
  `34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63`.
- Rows/channels: `52696` rows, `21` channels.
- Train range: `[0, 36887]`.
- Validation range: `[36551, 42157]`.
- Boundary-only future test range for identity checks: `[41821, 52696]`;
  test dataset/loader is forbidden until later explicit test confirmation.
- Train windows: `36360`.
- Validation windows: `5079`.
- Train-only scaler mean SHA256:
  `14ceb9d6e98eb520dd1e1348a419eb122e828eb505615a9b31fd030332bb337e`.
- Train-only scaler std SHA256:
  `f7ca3c64e7514182755ec9109bad4290764f91cc7227643906e432a7c492ffd0`.

## Source Identity

- NsDiff root: `/root/coding/NsDiff`.
- Branch/status: clean `main`.
- Commit: `dd7b97ae0c47629986f72ba01effbbdc1d44be2b`.
- `src/experiments/NsDiff.py` SHA256:
  `3c60b0b58e6df186523abe9b088e48c394fb17526401bc4b4155feff38db4820`.
- `src/experiments/prob_forecast.py` SHA256:
  `37f95497271cc90e6fe002f159b275b27f9023c18ff1d0871a4a05907d019002`.
- `configs/nsdiff.yml` SHA256:
  `6089f7881ba9e489460500ba3de4a80b49164a2d51f3d677fa7ef1e958612d6b`.

## Frozen Train/Validation Protocol

- `seq_len=336`.
- `pred_len=192`.
- `features=M`.
- `samples=100`.
- `diffusion_steps=20`.
- Seed: `2021`.
- Training: `epochs=50`, `patience=10`, `batch_size=32`, `num_worker=0`.
- Device: `cuda:0,1,2,3`.
- Parallel mode: `torch.nn.DataParallel`.
- Validation sampling mode: `primary_device_unwrapped` on `cuda:0`.
- Loader: local CSV train/validation only; no stock download path and no test
  dataset/loader.
- Selection: validation-only checkpoint selection by `val.crps`.

## Command To Launch Only After Confirmation

```bash
PYTHONPATH=/root/coding/NsDiff .venv/bin/python tools/run_nsdiff_matched_336_192.py train-val \
  --dataset Weather \
  --output-root /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Weather/seed_2021/<RUN_ID> \
  --seed 2021 \
  --epochs 50 \
  --patience 10 \
  --batch-size 32 \
  --num-worker 0 \
  --device cuda:0,1,2,3 \
  --confirm-long-run
```

## Required Pre-Launch Checks

Before any launch, create a fresh run root and run:

```bash
.venv/bin/python tools/check_r3ddiff_workspace.py

.venv/bin/python tools/run_nsdiff_matched_336_192.py loader-smoke \
  --dataset Weather \
  --output /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Weather/seed_2021/<RUN_ID>/loader_smoke.json

.venv/bin/python tools/run_nsdiff_matched_336_192.py preflight \
  --output /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Weather/seed_2021/<RUN_ID>/preflight.json

/root/.local/bin/training-completion-monitor status
```

At launch, register the actual long-run PID with
`/root/.local/bin/training-completion-monitor`. Registration must bind actual
PID, PID start ticks, command fragment, run directory, status file, and
completion marker. Daemon or registration failure is a launch blocker.

## Budget For User Confirmation

- GPU: four RTX 2080 Ti during training; primary `cuda:0` during validation
  sampling.
- Time: `3--10 h` expected; hard stop proposal `14 h`.
- Disk before any test export: `8--30 GiB` expected; hard stop proposal
  `40 GiB`.
- Test export/scoring: not included and not authorized.

## Stop Conditions

- Any `_test()` call.
- Any test dataset or test loader instantiation.
- Any auto-download attempt.
- NsDiff source identity, runner hash, Weather data hash, split, scaler, or
  output-root mismatch.
- CUDA/NVML failure; no CPU fallback.
- QQ monitor daemon or registration failure for unattended launch.
- Non-finite loss or validation metric.
- Raw output shape not convertible from `(B,H,C,S)` to `(B,S,H,C)`.
- Resource envelope exceeded.

## Current Boundary

Weather protocol preparation is complete, but execution is **NO-GO** until the
user explicitly confirms the Weather no-test train/validation budget and
monitor registration plan. Weather test access requires a separate later
confirmation after validation freeze.

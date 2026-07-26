# NsDiff Weather no-test train/validation result - 2026-07-26

## Summary

Weather matched NsDiff train/validation-only run `20260726T003405Z` completed
normally and wrote a validation freeze. No Weather test access, post-hoc
calibration, download, CPU fallback, artifact relocation, or `paper/` work was
started.

## Run identity

- Root:
  `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Weather/seed_2021/20260726T003405Z/`.
- Outer PID/session/process group: `3373767`, now exited.
- Python child PID observed during run: `3373771`, now exited.
- Status file: `outer_status.env`.
- Final status: `exit_code=0`, `reason=validation_freeze_complete`,
  `ended_at=2026-07-26T06:32:34Z`.
- stdout/stderr: `train_val.stdout.log`, `train_val.stderr.log`.
- Completion marker: `validation_freeze.json`.
- NsDiff run directory:
  `runs/NsDiff4/Weather/w336h1s192/75ba9fc71da7be76d0ce5165b7725c35/`.
- Run root size after train/validation: about `176M`.

## Protocol

- Dataset: Weather.
- Data file: `/root/coding/dataset/weather/weather.csv`.
- Data SHA256:
  `34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63`.
- NsDiff source: clean `/root/coding/NsDiff` `main` commit
  `dd7b97ae0c47629986f72ba01effbbdc1d44be2b`.
- Frozen settings: `seq_len=336`, `pred_len=192`, `features=M`,
  `samples=100`, `diffusion_steps=20`, seed `2021`.
- Training request: `epochs=50`, `patience=10`, `batch_size=32`,
  `num_worker=0`, `device=cuda:0,1,2,3`.
- Parallel mode: `torch.nn.DataParallel`.
- Validation sampling mode: primary-device unwrapped on `cuda:0`.
- Selection metric: validation-only `val.crps`.
- Test access: forbidden.

## Launch command

```bash
PYTHONPATH=/root/coding/NsDiff .venv/bin/python tools/run_nsdiff_matched_336_192.py train-val \
  --dataset Weather \
  --output-root /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Weather/seed_2021/20260726T003405Z \
  --seed 2021 \
  --epochs 50 \
  --patience 10 \
  --batch-size 32 \
  --num-worker 0 \
  --device cuda:0,1,2,3 \
  --confirm-long-run
```

## Results

- Validation history rows: `15`.
- Epochs completed: `15`.
- Early stopping: true, counter reached `10/10`.
- Best validation epoch: `5`.
- Best `val.crps`: `0.2912599742412567`.
- Best epoch validation metrics:
  - CRPS `0.2912599742412567`;
  - CRPS_SUM `2.2472712993621826`;
  - MAE `0.3583497703075409`;
  - MSE `0.48413708806037903`;
  - PICP `6.711972218909068e-06`;
  - QICE `0.03148433938622475`;
  - RMSE `0.6957995891571045`.

Frozen checkpoint files:

- `model.pth` SHA256:
  `19dcb2a13d8d5c126e83bd43d9e27658b1d5978fb2bed538a714881ffa627adf`.
- `cond_pred_model.pth` SHA256:
  `47c7c728beed0c626deb7864ac0d9378739fadfde9ec8e1fc94384ca45716a6b`.
- `cond_pred_model_g.pth` SHA256:
  `d7ce984513abb32a4aae6b29f1a4824d906ebdb273eed31ab2e03cf7dda8a22c`.
- `validation_history.jsonl` SHA256:
  `50bc48a662a74891e861157fb6cb212b9814cae49a61272affbf8efd1dd76778`.

## Monitor

- Monitor job: `nsdiff-weather-trainval-20260726T003405Z`.
- Config:
  `/root/.config/qqbot-training-monitor/jobs/nsdiff-weather-trainval-20260726T003405Z.json`.
- Final monitor outcome: `complete`.
- Notification outcome: `complete`.

## Checks

- Fresh run-root loader smoke passed before launch:
  - train windows `36360`;
  - validation windows `5079`;
  - `test_dataset_instantiated=false`;
  - `test_loader_instantiated=false`.
- Fresh run-root preflight passed before launch with no missing datasets.
- Logs include `test steps: forbidden`.
- Logs include `validation_freeze_complete`.
- Lightweight scan found no `Traceback`, `RuntimeError`, `Exception`, or
  forbidden test-loader construction.

## Next boundary

A Weather frozen-test protocol file has been prepared at
`r3ddiff_analysis/nsdiff_weather_frozen_test_protocol_2026-07-26.json` with
`test_access_authorized=false`. Running Weather frozen test requires a fresh
explicit confirmation of test access, budget, recovery behavior, and stop
conditions.

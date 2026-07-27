# Next Task: Monitor ECL NsDiff Sharded Train/Validation Resume

## Objective

Monitor the running ECL matched NsDiff no-test train/validation resume
`20260727T064322Z` until it either writes `validation_freeze.json`, fails
closed, or hits an authorized stop condition. Do not start downloads,
post-hoc calibration, ECL/Traffic test access, frozen-test sampling, extra
training runs, or `paper/` work.

## Running Resume

- Dataset: ECL / NsDiff `Electricity`.
- Run root:
  `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ECL/seed_2021/20260726T085514Z/`.
- Resume id: `20260727T064322Z`.
- Outer PID/process group: `742189`.
- Child `timeout` PID/process group: `742194`.
- Monitor job: `nsdiff-ecl-sharded-resume-20260727T064322Z`.
- Status file: `resume_train_val_sharded_20260727T064322Z_status.env`.
- Completion marker: `validation_freeze.json`.
- Launch script: `resume_train_val_sharded_20260727T064322Z_launch.sh`.
- Command record: `resume_train_val_sharded_20260727T064322Z_command.sh`.
- stdout/stderr:
  `resume_train_val_sharded_20260727T064322Z.stdout.log` /
  `resume_train_val_sharded_20260727T064322Z.stderr.log`.
- Current status at latest update: running in epoch `23`, observed
  `8432/17885` train windows in the resume stderr log.
- Completed validation epochs: `23`.
- Best observed validation-only `val.crps`: `0.25963670015335083` at epoch
  `23`.
- Last logged early-stopping counter: `3/10`.
- Protocol file:
  `r3ddiff_analysis/nsdiff_ecl_launch_protocol_2026-07-26.json`.
- Preparation report:
  `r3ddiff_analysis/nsdiff_ecl_next_protocol_preparation_2026-07-26.md`.
- Data file: `/root/coding/dataset/electricity/electricity.csv`.
- Data SHA256:
  `7e45845d54c5219bad0ae6bc1b5316cf8ff9cead5d33fa998a5a51c2e4a497ad`.
- Train-only scaler hashes:
  `d99420f8d697ed9d0190fbad376eeb6a96d74f9d4d365850ab62fa89a915be9e` /
  `e3fced87a54dfdd45f8a0d85c5ef58f518b039f2ea8ec0c70823173538456cd5`.
- NsDiff source: clean `/root/coding/NsDiff` `main`
  `dd7b97ae0c47629986f72ba01effbbdc1d44be2b`.

## Active No-Test Train/Validation Plan

- `seq_len=336`, `pred_len=192`, `features=M`, `samples=100`,
  `diffusion_steps=20`.
- Seed `2021`.
- `epochs=50`, `patience=10`, `batch_size=8`, `num_worker=0`.
- Four GPUs: `cuda:0,1,2,3`.
- Training mode: `torch.nn.DataParallel`.
- Validation mode: query-sharded single-GPU workers on
  `cuda:0,cuda:1,cuda:2,cuda:3`, launched after each training epoch and
  aggregated by validation-window counts.
- Checkpoint selection: validation-only raw `val.crps`.
- Test dataset, test loader, test sampling, test scoring, and calibration:
  forbidden.

## Implementation Provenance

- Optimization option A implementation commit:
  `530d83c 实现 NsDiff 多卡验证分片`.
- Lightweight checks passed before resume:
  `python -m py_compile tools/run_nsdiff_matched_336_192.py`,
  `.venv/bin/python tools/check_r3ddiff_workspace.py`,
  single-window `validation-shard` smoke, and four-worker concurrent shard
  smoke.
- Validation shard outputs are written under
  `runs/NsDiff4/Electricity/w336h1s192/*/validation_shards/epoch_XXXXX/`.
- `summary.json` in each shard epoch must exist before that validation epoch
  can update early stopping.

## Confirmation Boundary

Any ECL frozen test after validation freeze requires a separate later
confirmation. Traffic training/test access also requires a separate later
confirmation.

## Default Progress Command Rule

After any future long training, validation sampling, frozen-test sampling, or
similar script launch, provide a concise realtime progress command focused on
epoch/batch or part/query/sample coverage. Do not include GPU/process/monitor
status by default unless the user asks for debugging.

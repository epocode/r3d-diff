# Next Task: Monitor ECL Matched NsDiff No-Test Train/Validation

## Objective

ECL matched NsDiff train/validation-only run `20260726T085514Z` is running.
Monitor it to a validation freeze or fail-closed outcome. Do not start
downloads, post-hoc calibration, ECL/Traffic test access, frozen-test
sampling, or `paper/` work while this run is active.

## Prepared Candidate

- Dataset: ECL / NsDiff `Electricity`.
- Run root:
  `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ECL/seed_2021/20260726T085514Z/`.
- Outer PID/session/process group: `1685611`.
- PID start ticks: `570644260`.
- Monitor job: `nsdiff-ecl-trainval-20260726T085514Z`.
- Status file: `outer_status.env`.
- Completion marker: `validation_freeze.json`.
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

## Frozen No-Test Train/Validation Plan

- `seq_len=336`, `pred_len=192`, `features=M`, `samples=100`,
  `diffusion_steps=20`.
- Seed `2021`.
- `epochs=50`, `patience=10`, `batch_size=8`, `num_worker=0`.
- Four GPUs: `cuda:0,1,2,3`.
- Training mode: `torch.nn.DataParallel`.
- Validation mode: primary-device unwrapped sampling on `cuda:0`.
- Checkpoint selection: validation-only raw `val.crps`.
- Test dataset, test loader, test sampling, test scoring, and calibration:
  forbidden.

## Confirmation Boundary

Already confirmed and launched for no-test train/validation only:

- four RTX 2080 Ti GPUs;
- hard stop `30 h`;
- train/validation disk hard stop `40 GiB`;
- seed `2021`, `samples=100`, `batch_size=8`;
- QQ completion monitor exact job registration.

Any ECL frozen test after validation freeze requires a separate later
confirmation. Traffic training/test access also requires a separate later
confirmation.

## Default Progress Command Rule

After any future long training, validation sampling, frozen-test sampling, or
similar script launch, provide a concise realtime progress command focused on
epoch/batch or part/query/sample coverage. Do not include GPU/process/monitor
status by default unless the user asks for debugging.

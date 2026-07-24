# NsDiff No-Test Adapter Smoke Package

Date: `2026-07-24`

## Scope

User asked to start execution. Under the standing project rules, this stage
was limited to local code, static/source checks, and synthetic validation
smoke. No package installation, download, data copy/symlink creation, long
training, full validation sampling, full-test sampling, test access, paper
work, or large-artifact mutation was performed.

## Implemented

- Added `tools/run_nsdiff_matched_336_192.py`.
- Added `tests/test_nsdiff_matched_adapter.py`.
- The adapter currently supports:
  - `preflight`: records NsDiff source identity, local dataset file hashes,
    frozen protocol settings, and stock-runner test-access risk without
    importing NsDiff.
  - `synthetic-validation-export`: converts synthetic NsDiff-shaped
    `(B,H,C,S)` predictions to project raw `(B,S,H,C)` samples, writes a
    validation-only part cache, and scores the same raw ensemble with the
    existing R3D-Diff scorer.
- The adapter enforces frozen settings:
  - `seq_len=336`
  - `pred_len=192`
  - `features=M`
  - `samples=100`
  - `diffusion_steps=20`

## Verified Local Identities

Preflight manifest:
`r3ddiff_analysis/nsdiff_no_test_preflight_2026-07-24.json`.

- NsDiff path: `/root/coding/NsDiff`
- NsDiff commit: `dd7b97ae0c47629986f72ba01effbbdc1d44be2b`
- NsDiff branch/status: `main`, clean
- `requirements.txt` SHA256:
  `3287dcd85d743d3c9a3f89d5d91a915d1da676fb46f54f2b7511447a2a0e8206`
- `src/experiments/NsDiff.py` SHA256:
  `3c60b0b58e6df186523abe9b088e48c394fb17526401bc4b4155feff38db4820`
- `src/experiments/prob_forecast.py` SHA256:
  `37f95497271cc90e6fe002f159b275b27f9023c18ff1d0871a4a05907d019002`
- `configs/nsdiff.yml` SHA256:
  `6089f7881ba9e489460500ba3de4a80b49164a2d51f3d677fa7ef1e958612d6b`

Local dataset files were present under the existing `dataset -> ../dataset`
workspace link:

| R3D dataset | NsDiff dataset type | Path | SHA256 |
| --- | --- | --- | --- |
| ETTm1 | ETTm1 | `/root/coding/dataset/ETT-small/ETTm1.csv` | `6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e` |
| Weather | Weather | `/root/coding/dataset/weather/weather.csv` | `34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63` |
| ECL | Electricity | `/root/coding/dataset/electricity/electricity.csv` | `7e45845d54c5219bad0ae6bc1b5316cf8ff9cead5d33fa998a5a51c2e4a497ad` |
| Traffic | Traffic | `/root/coding/dataset/traffic/traffic.csv` | `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16` |

## Test-Access Risk Detection

The adapter statically detects the stock NsDiff runner's test access:

- `src/experiments/NsDiff.py:504` calls `_test()` inside `run()`.
- `src/experiments/NsDiff.py:519` calls `_test()` after best-checkpoint load.

This confirms the previous audit: stock NsDiff execution remains unsuitable
for matched formal training until a no-test training loop is implemented.

## Synthetic Validation Smoke

The synthetic smoke used no NsDiff import and no real data. It verified only
the adapter shape/export/scoring path.

Command:

```bash
tmp=$(mktemp -d /tmp/nsdiff_synth.XXXXXX)
.venv/bin/python tools/run_nsdiff_matched_336_192.py \
  synthetic-validation-export \
  --output-root "$tmp" \
  --rows 2 \
  --channels 3 \
  --seed 2021
```

Observed shapes:

- synthetic NsDiff prediction: `(2,192,3,100)`
- project raw samples: `(2,100,192,3)`
- target: `(2,192,3)`

Metrics from the same raw ensemble were finite:

- sample-mean MSE: `0.0006462271428770489`
- sample-mean MAE: `0.020591937833362155`
- sample CRPS: `0.05995330863528783`
- D3U-style CRPS_SUM: `0.07420477425634589`
- PICP90: `1.0`

These numbers are synthetic smoke diagnostics only and are not baseline
evidence.

## Validation

Commands run:

```bash
.venv/bin/python -m unittest -v tests.test_nsdiff_matched_adapter
.venv/bin/python tools/run_nsdiff_matched_336_192.py preflight \
  --output r3ddiff_analysis/nsdiff_no_test_preflight_2026-07-24.json
.venv/bin/python tools/run_nsdiff_matched_336_192.py synthetic-validation-export \
  --output-root /tmp/nsdiff_synth.<temp> --rows 2 --channels 3 --seed 2021
```

Result: `5/5` adapter tests passed. Workspace check remained primary and
artifact-visible.

## GO / NO-GO

- Adapter skeleton and synthetic validation scoring path: **GO**.
- Real NsDiff import/loader smoke: **NO-GO under current authorization**,
  because NsDiff dependencies are not installed and package installation was
  not authorized.
- Formal train/validation freeze: **NO-GO** until dependency installation,
  no-test training loop implementation, local loader/split/scaler audit, and
  a real validation-only smoke are explicitly authorized and completed.
- Any full-test sampling or test access: **NO-GO** until a later freeze
  manifest and resource envelope are reviewed and explicitly confirmed.

## Next Step

Ask the user whether to authorize a dependency-contained real NsDiff
validation-only import/loader smoke. The request must specify environment
creation or installation method, no-download dataset policy, output root,
GPU/time/disk budget, and stop conditions.

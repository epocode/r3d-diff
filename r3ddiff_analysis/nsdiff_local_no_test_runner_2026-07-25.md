# NsDiff local-data no-test runner and launch protocol - 2026-07-25

## Scope

This stage implements the local-data, no-download, no-test loader layer for
the matched NsDiff baseline and prepares the first formal ETTm1 launch
protocol package. It does not start long training, full validation sampling,
full-test sampling, or any test access.

## Implemented runner support

- Added local CSV adapters in `tools/run_nsdiff_matched_336_192.py` for
  ETTm1, Weather, ECL-as-Electricity, and Traffic under `/root/coding/dataset`.
- Added train/validation-only loader construction using `TimeseriesSubset`,
  `MultiStepTimeFeatureSet`, and a `StandardScaler` fit only on the train
  subset.
- Avoided `torch_timeseries` stock dataset classes because their constructors
  call `download()`.
- Avoided `torch_timeseries` stock sliding-window loaders because they
  instantiate `test_dataset` and `test_loader` during initialization.
- Added `loader-smoke` to verify dataset identity, split boundaries, scaler
  identity, batch shapes, and `test_access=forbidden`.
- Added `launch-protocol` to emit the complete pre-launch package for ETTm1.
- Added `train-val` as a guard entrypoint only. It records loader/scaler/split
  identities and exits with `long_training_started=false`; it does not execute
  NsDiff training.

## Verified local loader identities

All four loader smokes passed with no test dataset/loader instantiation:

| Dataset | Rows | Features | Data SHA256 | Train windows | Val windows |
| --- | ---: | ---: | --- | ---: | ---: |
| ETTm1 | 69680 | 7 | `6ce1759b1a18e3328421d5d75fadcb316c449fcd7cec32820c8dafda71986c9e` | 34033 | 11329 |
| Weather | 52696 | 21 | `34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63` | 36360 | 5079 |
| ECL | 26304 | 321 | `7e45845d54c5219bad0ae6bc1b5316cf8ff9cead5d33fa998a5a51c2e4a497ad` | 17885 | 2441 |
| Traffic | 17544 | 862 | `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16` | 11753 | 1565 |

Full machine-readable smoke output:
`r3ddiff_analysis/nsdiff_local_loader_smoke_2026-07-25.json`.

## ETTm1 launch protocol

Machine-readable protocol:
`r3ddiff_analysis/nsdiff_ettm1_launch_protocol_2026-07-25.json`.

Frozen settings:

- `seq_len=336`
- `pred_len=192`
- `features=M`
- `samples=100`
- `diffusion_steps=20`
- initial seed `2021`
- proposed ETTm1 train/validation package: `epochs=50`, `patience=10`,
  `batch_size=32`, `horizon=1`

Budget estimate before any test export:

- GPU: one RTX 2080 Ti for the initial ETTm1 train/validation package.
- Wall time: approximately `6--18 h`.
- Disk: approximately `10--40 GiB`.
- Test export remains separate and is estimated at another `10--60 GiB` for
  ETTm1.

Recovery and freeze design:

- Write immutable manifests before each phase.
- Save checkpoint and optimizer state after each epoch.
- Make validation sample/export parts atomic and resumable.
- Resume in the same output root only after verifying source, data, config,
  checkpoint, and completed part hashes.
- Select checkpoint/config from train/validation only, with validation raw
  sample CRPS as the proposed selection metric.
- Present checkpoint/config/data hashes and validation metrics before any
  separate test-access request.

Stop conditions:

- Any test dataset or loader instantiation before explicit test confirmation.
- Any auto-download attempt.
- Dataset hash or split/scaler mismatch.
- Stock NsDiff `run()` loop reached.
- CUDA/NVML failure; no CPU fallback.
- Resource envelope exceeded.
- Non-finite loss or metrics.
- Raw output shape not convertible to `(B,S,H,C)`.

## Current decision

GO for implementing the real no-test NsDiff train/validation loop in the next
authorized stage. NO-GO for starting matched formal training or any test access
from the stock NsDiff runner.

The remaining blocker is that actual long training must not call
`NsDiffForecast.run()`, because local source inspection confirms it calls
`_test()` after each epoch and again after loading the best checkpoint. The
next stage should implement a controlled train/validation loop that reuses the
local no-test loaders and never constructs test objects.

## Verification

- `.venv/bin/python -m unittest -v tests.test_nsdiff_matched_adapter`: `8/8`
  passed.
- `.venv/bin/python -m py_compile tools/run_nsdiff_matched_336_192.py tests/test_nsdiff_matched_adapter.py`: passed.
- `.venv/bin/python tools/run_nsdiff_matched_336_192.py loader-smoke --dataset all --batch-size 1 --output r3ddiff_analysis/nsdiff_local_loader_smoke_2026-07-25.json`: passed.
- `.venv/bin/python tools/run_nsdiff_matched_336_192.py launch-protocol --dataset ETTm1 --output r3ddiff_analysis/nsdiff_ettm1_launch_protocol_2026-07-25.json`: passed.

`torch_timeseries` emitted pandas `FutureWarning` messages from its time
feature utility; these did not fail validation.

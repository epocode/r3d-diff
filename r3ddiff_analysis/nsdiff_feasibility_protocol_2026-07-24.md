# Matched NsDiff Feasibility and Protocol Package

Date: `2026-07-24`

## Scope

This is a feasibility audit only. No NsDiff download, package installation,
training, sampling, test access, paper edit, or large-artifact mutation was
performed.

Target frozen protocol:

- datasets: ETTm1, Weather, ECL/Electricity, Traffic
- `seq_len=336`
- `pred_len=192`
- `features=M`
- raw probabilistic ensemble with `100` samples
- one raw ensemble must produce MSE, MAE, sample CRPS, CRPS_SUM, and PICP

## Local Source Identity

The locally available NsDiff source is:

- path: `/root/coding/NsDiff`
- git branch: `main`
- commit: `dd7b97a`
- status: clean against `origin/main`
- README title: official repository for "Non-stationary Diffusion For
  Probabilistic Time Series Forecasting"
- local cached data/results/checkpoints: none found under shallow repository
  search
- local R3D project `.venv`: does not provide `torch_timeseries`; therefore
  NsDiff cannot be imported or smoke-tested in this environment without a
  separate installation step

The repository README states that its scripts automatically download
datasets. Running those scripts is outside the current authorization.

## Code-Level Compatibility

### Supported by local code

- Multivariate mode is hard-coded in NsDiff model args as `features='M'`.
- `windows` maps to `seq_len`; `pred_len` is a runtime argument.
- The default diffusion parameters include `diffusion_steps=20`.
- `configs/nsdiff.yml` sets `testing.n_z_samples=100`, so the inference path
  is designed to generate 100 stochastic samples.
- `_process_val_batch` returns predictions shaped `(B, H, C, S)` and targets
  shaped `(B, H, C)`, with asserts binding `(H, C, S)` to
  `(pred_len, num_features, n_z_samples)`. This can be transposed losslessly
  to the project standard `(B, S, H, C)`.
- NsDiff includes probability metrics for CRPS, CRPS_SUM, PICP, MSE, MAE, and
  RMSE from the same `(B, H, C, S)` ensemble.
- Sample MSE/MAE are computed from the ensemble mean, matching the R3D-Diff
  point metric rule.

### Not supported by stock scripts

- Official `scripts/NSDiff` do not cover the frozen four-dataset protocol.
- ETTm1/ETTm2 scripts use `pred_len=24`, `windows=168`.
- ETTh1/ETTh2 scripts use `pred_len=192`, `windows=168`.
- No stock NsDiff script was found for Weather, Electricity/ECL, or Traffic.
  Those dataset names are used by other baseline scripts in the repository,
  but not by `scripts/NSDiff`.
- The stock evaluation path computes metrics but does not save raw sample
  parts, per-query indices, or identity manifests.

### Protocol conflicts in stock runner

The stock `NsDiffForecast.run()` calls `_test()` inside every training epoch
and again after loading the best model. This is incompatible with the frozen
R3D-Diff rule that checkpoint selection and configuration must be determined
without test access. A matched runner must therefore replace the stock run
loop with train/validation-only training and a separate post-freeze test
phase.

NsDiff's built-in CRPS_SUM sums over channels and applies scalar CRPS over
the summed target, but it does not use the project's D3U-style quantile
pinball implementation or normalization by `sum(abs(target_sum))`. Therefore
formal scoring must use exported raw samples and the existing R3D-Diff scorer,
not NsDiff's internal metric values.

## GO / NO-GO

### Immediate execution

NO-GO.

Reasons:

1. Current environment cannot import NsDiff because `torch_timeseries` is not
   installed in the project `.venv`.
2. README scripts may auto-download datasets.
3. Stock NsDiff training reads the test split during every epoch.
4. No raw sample export, manifest, coverage, or same-root recovery package
   exists for matched evaluation.
5. No local NsDiff cached checkpoint or result exists for the frozen protocol.

### Feasibility after adaptation

GO for a controlled adaptation and validation-only smoke stage, subject to
explicit user authorization.

Rationale:

- The core model accepts runtime `windows=336`, `pred_len=192`, multivariate
  `features=M`, and 100 generated samples.
- The inference tensor has sufficient information to build the project
  standard raw ensemble shape `(B, S, H, C)`.
- The same exported ensemble can be scored for MSE, MAE, sample CRPS,
  D3U-style CRPS_SUM, and PICP with existing R3D-Diff metrics.

## Proposed Matched Protocol

### Source and dependency freeze

- Treat `/root/coding/NsDiff@dd7b97a` as the source target unless the user
  explicitly provides a different official version.
- Do not modify the source repository in-place for formal runs. Either:
  - vendor a minimal, reviewable adapter under this repository after user
    approval, or
  - create a dedicated local branch/worktree in `/root/coding/NsDiff` with
    patch hash recorded in the manifest.
- Record:
  - NsDiff commit hash
  - adapter commit hash
  - `requirements.txt` hash
  - Python/package lock or `pip freeze`
  - dataset file hashes
  - full command line and config JSON

### Data and split policy

- Use local dataset files already used by R3D-Diff, not auto-downloads.
- Dataset-name mapping must be verified before any formal run:
  - R3D `ETTm1` -> NsDiff `ETTm1`
  - R3D `Weather` -> NsDiff/torch_timeseries `Weather`
  - R3D `ECL` -> NsDiff/torch_timeseries `Electricity`
  - R3D `Traffic` -> NsDiff/torch_timeseries `Traffic`
- Instantiate loaders in a no-test training mode. Training may build only
  train and validation loaders; test loader construction and iteration are
  forbidden until freeze.
- Verify split boundaries against R3D-Diff:
  - ETTm1 should use the standard ETT calendar split if `ETTMLoader` matches
    upstream conventions.
  - Weather/Electricity/Traffic should use explicit train/validation/test
    ratios or indexed splits matching the frozen R3D-Diff data provider.
- Standardization must fit only train data. If NsDiff's scaler does not expose
  train-fit provenance, add an audit hook that records scaler mean/std shape,
  split source, and a train-only identity hash.

### Training and checkpoint selection

- Seed: initial formal seed `2021` for parity with current single-seed R3D
  evidence; additional seeds are deferred unless separately authorized.
- Candidate hyperparameters for the first matched run:
  - `windows=336`
  - `pred_len=192`
  - `horizon=1`
  - `batch_size=32` for ETTm1/Weather, smaller batch size for ECL/Traffic if
    memory requires it
  - `epochs=50`
  - `patience=10`
  - `diffusion_steps=20`
  - `n_z_samples=100`
  - `load_pretrain=False` unless protocol-matched pretraining is separately
    audited and authorized
- Checkpoint selection metric: validation sample CRPS from the raw validation
  ensemble, computed without test access. If runtime is too large, select by
  validation training-loop CRPS from the existing 100-sample inference path,
  then preserve the exact validation ensemble used for selection.
- No post-hoc spread calibration enters the main comparison.

### Raw sample export

Add an adapter that:

- runs a selected split (`validation` or `test`) after a frozen checkpoint is
  loaded
- emits immutable part files atomically
- stores:
  - `samples`: `(B, S, 192, C)` float32
  - `target`: `(B, 192, C)` float32
  - ordered query indices
  - optional `pred_mean` checksum only, not as a separate scored source
- writes part manifests with shape, dtype, row coverage, SHA256, command,
  seed, split, checkpoint hash, dataset hash, NsDiff commit, adapter commit,
  and config hash
- supports same-root resume by verifying immutable completed parts before
  skipping them

Formal scoring must ignore NsDiff's internal CRPS_SUM and use the R3D-Diff
scorer on the exported raw parts.

### Test access

The lifecycle must be:

1. Install/prepare dependencies and local data under explicit authorization.
2. Run import and loader smoke without opening test.
3. Run one tiny validation-only export smoke, e.g. one batch or a few rows,
   without test.
4. Train with train/validation only.
5. Freeze checkpoint/config based only on validation.
6. Present freeze manifest and resource envelope.
7. Only after explicit confirmation, run full raw test export and scoring.

## Proposed Runner Design

Create a wrapper in this repository, for example:

```text
tools/run_nsdiff_matched_336_192.py
```

The wrapper should call NsDiff classes as a library where possible, but must
override the stock training loop. Required subcommands:

```text
preflight
train_val
export_validation
freeze
export_test
score
verify
```

Draft command shape:

```bash
PYTHONPATH=/root/coding/NsDiff \
python tools/run_nsdiff_matched_336_192.py preflight \
  --nsdiff-root /root/coding/NsDiff \
  --dataset ETTm1 \
  --data-root ./dataset \
  --seq-len 336 \
  --pred-len 192 \
  --features M \
  --seed 2021 \
  --samples 100 \
  --forbid-test
```

Formal train/validation command shape:

```bash
PYTHONPATH=/root/coding/NsDiff \
python tools/run_nsdiff_matched_336_192.py train_val \
  --nsdiff-root /root/coding/NsDiff \
  --dataset ETTm1 \
  --data-root ./dataset \
  --output-root r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/<RUN_ID> \
  --seq-len 336 \
  --pred-len 192 \
  --features M \
  --seed 2021 \
  --samples 100 \
  --diffusion-steps 20 \
  --epochs 50 \
  --patience 10 \
  --batch-size 32 \
  --forbid-test
```

Formal test export would require a frozen manifest and a separate user
confirmation:

```bash
PYTHONPATH=/root/coding/NsDiff \
python tools/run_nsdiff_matched_336_192.py export_test \
  --freeze-manifest r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/<RUN_ID>/freeze.json \
  --output-root r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/<RUN_ID>/test_raw \
  --require-frozen \
  --samples 100
```

## Budget Estimate

These are planning estimates only; they are not execution authorization.

Per dataset:

- GPU: one RTX 2080 Ti for ETTm1/Weather; ECL/Traffic may require reduced
  batch size and could benefit from a single dedicated GPU with strict idle
  gates
- wall time:
  - ETTm1: 6--18 h
  - Weather: 6--18 h
  - ECL: 18--48 h
  - Traffic: 24--72 h
- disk:
  - validation-only smoke: <5 GiB
  - full train/validation package: 10--80 GiB depending on cached validation
    parts
  - full raw test export: ETTm1/Weather 10--60 GiB; ECL/Traffic 100--300 GiB
    each if every 100-sample part is preserved
- memory risk: ECL/Traffic 100-sample inference may require smaller batch
  size than stock `32`

Hard stop conditions for any future authorized run:

- any test loader construction or iteration before frozen manifest
- dataset auto-download attempt
- missing or mismatched dataset hash
- scaler fitted outside train split
- checkpoint/config identity mismatch
- non-contiguous or duplicated query coverage
- raw sample shape not convertible to `(B, S, H, C)`
- CUDA/NVML failure; no CPU fallback
- resource envelope exceeded
- any protocol change after validation freeze

## Required External Information or Authorization

Before proceeding beyond this audit, the user must explicitly confirm:

1. Whether to install NsDiff dependencies from `/root/coding/NsDiff/requirements.txt`.
2. Whether local R3D-Diff dataset files should be exposed to NsDiff by adapter
   paths or copied/symlinked; no copy/symlink should be created without a
   disk-impact plan.
3. Whether to implement the no-test runner/sample exporter.
4. Whether the first smoke should be ETTm1 validation-only with no test access.
5. The resource envelope for the first smoke and, separately, for any formal
   training/test stage.

## Final Conclusion

Matched NsDiff is code-level feasible but not immediately runnable under the
frozen protocol. The correct next step is a user-authorized, no-test
adaptation smoke that verifies imports, local-data loading, split/scaler
identity, 336/192 shapes, 100-sample raw export, and R3D-Diff scorer
compatibility on validation only.

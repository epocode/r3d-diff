# NsDiff UV Dependency Install Note

Date: `2026-07-25`

## Scope

The user authorized installing NsDiff dependencies into the current
`uv`/`.venv` environment and asked whether the current uv environment could be
used. No training, sampling, test access, data copying/symlinking, paper work,
or large-artifact mutation was performed.

## Environment

- `uv`: `0.11.14`
- Python: `/root/coding/Time-Series-Library/.venv/bin/python`
- Python version: `3.14.5`
- Existing core stack retained:
  - `torch==2.11.0+cu128`
  - `numpy==2.1.2`
  - `pandas==2.3.3`
  - `gluonts==0.16.2`
  - `CRPS` importable

## Install Attempts

First command:

```bash
uv pip install torch_timeseries==0.1.10 fire linear_attention_transformer pytorchts ema-pytorch pykeops cmake opt-einsum
```

This failed because dependency resolution attempted to build
`pandas==1.5.3`, which is undesirable and incompatible with preserving the
current R3D environment.

Successful conservative install:

```bash
uv pip install --no-deps torch_timeseries==0.1.10 fire linear_attention_transformer pytorchts ema-pytorch pykeops cmake opt-einsum
uv pip install --no-deps prettytable termcolor linformer keopscore==2.3
uv pip install --no-deps holidays pybind11
```

Installed packages include:

- `torch-timeseries==0.1.10`
- `fire==0.7.1`
- `linear-attention-transformer==0.19.1`
- `linformer==0.2.3`
- `pytorchts==0.6.0`
- `ema-pytorch==0.8.2`
- `pykeops==2.3`
- `keopscore==2.3`
- `cmake==4.4.0`
- `prettytable==3.18.0`
- `termcolor==3.3.0`
- `holidays==0.101`
- `pybind11==3.0.4`

## Import Check

The following imports succeeded:

- `torch`
- `numpy`
- `pandas`
- `torch_timeseries`
- `gluonts`
- `CRPS`
- `fire`
- `linear_attention_transformer`
- `pts`
- `ema_pytorch`
- `pykeops`
- `keopscore`
- `PYTHONPATH=/root/coding/NsDiff` import of
  `src.experiments.NsDiff.NsDiffForecast`

`pykeops` emitted CUDA/NVRTC compile warnings during import, including
`cannot find -lnvrtc`. NsDiff import itself succeeded. Treat pykeops CUDA JIT
as a risk only if a later code path actually requires it.

## Remaining Environment Warnings

`uv pip check` still reports four incompatibilities:

- `timesfm` declares Python `<3.12`, while this environment is Python `3.14.5`.
- `torch-timeseries==0.1.10` declares `torchmetrics==1.1.1`, while the
  environment has `torchmetrics==1.9.0`.
- `pytorchts==0.6.0` declares `numpy~=1.16`, while the environment has
  `numpy==2.1.2`.
- `pytorchts==0.6.0` declares `pandas~=1.1`, while the environment has
  `pandas==2.3.3`.

These were not force-resolved because downgrading numpy/pandas/torchmetrics
would endanger the active R3D environment. NsDiff's main import path does not
currently require `pytorchts`.

## Loader/Training Implications

Dependency installation alone is not sufficient for protocol-matched
training:

- `torch_timeseries` standard loader classes construct test datasets/loaders
  during initialization, so they cannot be used as-is for train/validation-only
  checkpoint selection.
- `torch_timeseries` dataset classes call `download()` in `__init__`, and
  their expected directory layout differs from the existing local
  `/root/coding/dataset` layout. A local-data, no-download adapter is required.
- The stock NsDiff runner still calls `_test()` inside training, so a no-test
  runner remains mandatory.

## Conclusion

The current uv environment can now import NsDiff, but formal training/test is
still not safe to start directly. The next engineering step is to implement a
local-data, no-download, no-test NsDiff dataset/loader and training wrapper,
then present a full train/validation/test protocol with resource budget and
stop conditions before any long training or test access.

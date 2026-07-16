# D3U Traffic-336-192 Four-RTX-2080-Ti Preflight

Date: `2026-07-16T02:34Z`

## Device Audit

PyTorch exposes four healthy NVIDIA GeForce RTX 2080 Ti GPUs. Each has compute capability 7.5, about 10.75 GiB total memory, and about 10.60 GiB free. Every device passed a 1 GiB allocation/touch and finite 2048x2048 matrix multiplication.

## Single-GPU Smoke

The safest single-GPU training configuration used micro-batch 1 with gradient accumulation 16, preserving the frozen Traffic effective batch 16.

- Condition training and validation passed.
- Diffusion training and validation passed.
- Traffic loaders reported 11753 train rows, 1565 validation rows, and 3317 test rows.
- The first 100-sample, 20-step DPM-Solver query OOMed before writing a durable part.
- PyTorch reported about 10.22 GiB in use and failed to allocate an additional 1012 MiB on the 10.75 GiB card.
- Monitored minimum free memory was about 0.377 GiB.

No CPU fallback or formal run was attempted. Temporary smoke artifacts remain under `/tmp/d3u_traffic_2080ti_preflight_20260716T023126Z/`.

## Recommended Recovery

D3U already contains an `nn.DataParallel` path. The next smoke should use all four GPUs:

- global train micro-batch 4, one row per GPU;
- gradient accumulation 4, preserving effective batch 16;
- test batch one query;
- 100 diffusion samples split across four GPUs;
- optional built-in `n_z_samples_depart=2` only if DataParallel primary-device overhead remains unsafe.

This is a resource execution change, not a reduction in samples or sampling steps. It requires a fresh smoke and explicit user confirmation after the observed CUDA failure.

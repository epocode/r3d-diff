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

## Four-GPU Recovery Result

After user confirmation, the matched runner was extended to expose D3U DataParallel devices and optional sample departures while preserving single-GPU defaults and existing durable manifests.

- Validated devices: `cuda:0,1,2,3`.
- Global micro-batch: 4; gradient accumulation: 4; effective batch: 16.
- Test batch: one query; samples: 100; DPM-Solver steps: 20; sample departures: disabled.
- Complete smoke: `/tmp/d3u_traffic_4x2080ti_smoke_20260716T024542Z/`.
- Output tensor: `(100, 192, 862)`; durable coverage: `1/1`.
- Minimum free memory: 4.222 GiB on `cuda:0`, 7.324 GiB on `cuda:1--3`.

Two deterministic DataParallel attribute-access defects were found before sampling and fixed. Neither was a CUDA failure: training and validation use the wrapped forward path while diffusion constants and configuration are read from the underlying module; DPM-Solver likewise reads its noise schedule from the underlying module and keeps denoising forwards distributed.

## Throughput and Runtime

The bounded benchmark at `/tmp/d3u_traffic_4x2080ti_benchmark_20260716T024723Z/` used 100 condition batches, 100 diffusion batches, 10 validation batches per stage, and 10 complete test queries.

- Condition train loop: 24.23 seconds per 100 batches; estimated full epoch 12--14 minutes including validation.
- Diffusion train loop: 18.70 seconds per 100 batches; estimated full epoch 10--11 minutes including validation.
- Sampling: 10/10 durable parts; steady interval about 13.86 seconds/query.
- Full test: 3317 queries, estimated about 12.8 hours.
- End-to-end formal estimate: about 20--27 hours based on prior D3U early-stop ranges; reserve 30 hours.

At the end of this recovery preflight, four-card execution was feasible without reducing the frozen sample count or enabling chunking; the later formal launch and acceleration audit are recorded below.

## Remote Acceleration Audit

The authorized formal batch-4 run started at `2026-07-16T02:56:15Z` but was stopped before its first checkpoint at `03:06:33Z` after sustained temperatures reached 84--90°C and multiple cards reported thermal throttling. Its output and log remain preserved under `r3ddiff_analysis/d3u_matched_336_192/Traffic/`; no formal checkpoint or test part was produced.

Container-level `nvidia-smi -pl 180` failed with `Insufficient Permissions`, and host access was unavailable. All cards therefore remained at their 260 W limits.

Two effective-batch-preserving configurations were tested after cooling:

| Configuration | Condition 100 batches | Diffusion 100 batches | Max temp | Min free memory | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| batch 8 / accumulation 2 | 45.73 s | 31.88 s | 86°C | 4239 MiB | Passed, including one 100-sample query |
| batch 16 / accumulation 1 | n/a | n/a | 52°C before failure | 107 MiB | Condition forward OOM |

Because batch 8 halves the number of batches per epoch, it is estimated about 5.5% faster for condition and 14.8% faster for diffusion than batch 4 / accumulation 4. This does not reduce the approximately 12.8-hour full-test stage, and its sustained thermal behavior remains uncertain. Batch 16 is rejected. Following the OOM, no formal restart or additional GPU attempt occurred.

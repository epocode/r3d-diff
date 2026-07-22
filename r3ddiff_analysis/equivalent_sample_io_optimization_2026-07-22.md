# Equivalent Sample-I/O Optimization

Date: `2026-07-22`

## Scope

This lightweight code stage optimized durable Traffic validation/test sample-part I/O without changing model weights, query order, retrieval, random seeds, `100` samples, `20` diffusion steps, calibration grids, or metric implementations. No training, formal sampling, cache mutation, or large-artifact write was performed.

## Changes

- Sample parts can use ZIP stored entries (`--uncompressed_parts`) instead of DEFLATE compression. Both are ordinary NPZ files and load through the existing `numpy.load` path.
- A bounded one-worker queue (`--async_part_writes`) can overlap one atomic part write, `fsync`, rename, validation, and hashing operation with the next GPU sampling operation.
- The queue preserves commit order and holds at most one pending part.
- The immutable sample manifest records `part_write_mode` and `part_storage`; incompatible output roots fail closed rather than mixing layouts.
- Historical runners retain `PART_IO_MODE=legacy` by default. New output roots may explicitly select `PART_IO_MODE=optimized` after their normal resource/confirmation gate.

## Lightweight Benchmark

A synthetic one-query Traffic part used exact paper dimensions `(1,100,192,862)` plus target, mean, and prior arrays. It was written to a temporary directory and read back exactly.

| Layout | Atomic write + fsync | Bytes | Exact reload |
| --- | ---: | ---: | --- |
| DEFLATE NPZ | `4.3716 s` | `63,154,293` | yes |
| Stored NPZ | `0.2430 s` | `68,188,642` | yes |

The stored layout was `17.99x` faster for this isolated write and `7.97%` larger. This is an I/O microbenchmark, not an end-to-end speed claim. Async overlap can hide part of the remaining write latency when GPU sampling is slower than the writer.

## Expected End-to-End Effect

The optimization targets synchronous compression/write stalls only. It does not accelerate diffusion computation, retrieval-cache construction, or the three validation power candidates. A cautious expectation is a modest end-to-end improvement rather than the microbenchmark's `17.99x`: approximately `5--20%` for sample-heavy runs, to be measured by a separately authorized bounded GPU preflight before any long run.

## Verification

- Stored and deflated files reload with elementwise-identical arrays.
- Async two-part writes preserve order and durable validation.
- Nine focused `unittest` cases passed for the writer and validation-selection safety code.
- Python compilation, Bash syntax checks, dry-run command rendering, and `git diff --check` passed.
- The originating linked worktree lacked ignored validation artifacts and a local `.venv`; after integration, the canonical artifact workspace ran all focused suites successfully.

## Main-Worktree Integration

- Integration updated the guarded Traffic diagnostic runner's expected sampler SHA256 to the merged sampler identity; otherwise its full mode would have failed closed before launch.
- A regression test now requires that runner identity lock to match the current sampler file.
- The canonical main-worktree regression run passed `23/23` focused writer, validation, resume, and diagnostic-runner tests, plus Python/Bash syntax and staged-diff checks.
- This identity repair does not change the scientific protocol, access test data, or make an end-to-end speed claim. Historical output roots remain protected by their immutable manifests.

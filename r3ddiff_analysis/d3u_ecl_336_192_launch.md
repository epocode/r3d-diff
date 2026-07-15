# Matched D3U ECL-336-192 Launch

Date: `2026-07-15T10:40Z`

The formal ECL run was launched after a complete isolated smoke and throughput/memory preflight.

## Preflight

- PyTorch `cuda:0`: RTX 4090, about 19.66 GiB free before launch.
- Health check: 8 GiB allocation/touch and finite 4096x4096 matrix multiplication passed.
- Complete smoke: condition and diffusion training/validation plus one 100-sample, 20-step test query passed.
- Ten-query sampling benchmark: about 2.34 seconds/query after startup.
- Peak incremental memory: about 6.5 GiB; smoke minimum free memory about 13.2 GiB.
- Frozen rows/batches: train 17885/4471, validation 2441/610, test 5069/5069.

## Formal Launch

- PID/session: `71935`; condition child at launch: `71940`.
- GPU: PyTorch `cuda:0`.
- Train batch: 4; gradient accumulation: 1; test batch: 1.
- Log: `r3ddiff_analysis/d3u_matched_336_192/ECL/run_20260715T104010Z.log`.
- Output: `r3ddiff_analysis/d3u_matched_336_192/ECL/`.
- Expected full-test: 5069 rows, 5069 durable parts, 100 samples per row.

At the launch audit, condition training was active, `cuda:0` retained about 14.00 GiB free, and no OOM, CUDA, shape, split, or manifest error was present. The existing ECL q2048 No-Retrieval CPU scoring job continued independently.

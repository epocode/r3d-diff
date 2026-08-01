# TEDM Matched 336/192 Bounded Preflight Result

Date: `2026-08-01`

## Outcome

The authorized no-test TEDM compatibility preflight is complete. The current
RTX 5070 host is a hardware **GO** for TEDM `336 -> 192`, 100-track sampling.
No test rows, long training, CPU fallback, post-hoc calibration or paper files
were accessed.

This is a resource and protocol-path result, not a trained baseline result.
All displayed metric values came from a model after exactly one optimizer
step and are intentionally excluded from comparison tables.

## Pinned Identity

- Official source: `/home/epoc/coding/TEDM`, clean commit
  `1d65888cc1ead587f738a0081a150d3c15d97b17`.
- Isolated environment: `/home/epoc/coding/TEDM/.venv`.
- Python `3.10.12`, PyTorch `2.7.0+cu128`, CUDA `12.8`.
- GPU kernel smoke identified RTX 5070 compute capability `12.0` and passed.
- Source plus environment: `7,189,511,455` bytes.
- Ignored preflight outputs: `201,741,277` bytes.
- Total new footprint: about `7.39 GB`, below the authorized `15 GiB`.

The official `torch==2.0.1` pin was not used because it predates RTX 5070.
The source tree remains clean because the isolated `.venv` is officially
ignored.

## Adapter Guarantees

`tools/run_tedm_matched_336_192.py` provides the bounded execution path:

- only `train` and `val` are accepted; there is no CLI `test` choice;
- CSV identity, official source commit and clean status fail closed;
- train/validation loading stops at the validation boundary;
- sklearn scaling is fitted on the frozen train range only and hash checked;
- `seq_len=336`, `pred_len=192`, 100 tracks and seed 2021 are fixed;
- `past_k=0,padding=1` duplicates the first context point, so no target step is
  consumed as model input;
- samples are emitted as `(B,S,H,C)` float32 parts;
- existing parts are identity checked and reused before sampling;
- MSE, MAE, sample CRPS and D3U-style CRPS_SUM are accumulated from the same
  raw ensemble.

The source-path loader also handles the official repository's namespace
`models/` and `training/` directories without modifying them or accidentally
importing this repository's `models` package.

## CUDA Results

Both final runs used one validation query, 100 tracks in one chunk, and the
full H=192 rollout.

| Dataset | Architecture | Train step | Train VRAM | Sampling | Sampling VRAM | Peak RSS | Output |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| ETTm1 | official LinearNet | `0.417 s` | `18.44 MiB` | `0.358 s` | `34.22 MiB` | `1,504 MiB` | `(1,100,192,7)` |
| Traffic | custom-template UNet | `0.840 s` | `108.43 MiB` | `10.373 s` | `2,157.43 MiB` | `2,273 MiB` | `(1,100,192,862)` |

Traffic was also measured with `track_chunk=10`: sampling took `44.28 s` and
used `288.70 MiB` VRAM. A single 100-track chunk is therefore the better
query-batch-1 configuration and still uses less than 18% of physical VRAM.
No run swapped memory or produced a non-finite tensor.

Independent rescoring with `tools/score_mmpd_sample_parts.py` matched the
adapter's MSE, MAE, sample CRPS and CRPS_SUM. Maximum absolute differences
were `5.19e-8` for ETTm1 and `4.11e-7` for Traffic.

## Runtime Implication

Capacity is no longer the concern. At the measured query-batch-1 rate:

- ETTm1 11,329-query sampling is roughly `1.1 h` of model rollout before
  part I/O and final verification;
- Traffic 3,317-query sampling is roughly `9.6 h` of model rollout;
- Traffic's 1,565-query selected-checkpoint validation audit is roughly
  `4.5 h` of model rollout.

These are linear extrapolations from one query, not launch budgets. Traffic
full validation plus test would also write about `301 GiB` of raw parts and
requires a separately authorized long continuous run.

## Remaining Protocol Work

ETTm1 can proceed to formal train/validation protocol preparation. Before any
long run, the next stage must freeze:

1. the matched conditioning choice versus the official H=96, `past_k=8`
   configuration;
2. validation-only checkpoint selection and training-step budget;
3. the one-time raw validation ensemble audit and resumable checkpoint/part
   identities;
4. a separate future frozen-test budget.

Traffic is only a resource smoke because the official repository has no
Traffic configuration. Its UNet settings cannot be promoted to formal
hyperparameters without validation-only selection and an explicit out-of-paper
label.

## Commands

```bash
/home/epoc/coding/TEDM/.venv/bin/python \
  tools/run_tedm_matched_336_192.py \
  --tedm-root /home/epoc/coding/TEDM \
  --data-root /home/epoc/coding/dataset \
  preflight \
  --output r3ddiff_analysis/tedm_matched_336_192_preflight_2026-08-01.json
```

```bash
/home/epoc/coding/TEDM/.venv/bin/python \
  tools/run_tedm_matched_336_192.py \
  --tedm-root /home/epoc/coding/TEDM \
  --data-root /home/epoc/coding/dataset \
  smoke --dataset DATASET --split val --query-index 0 \
  --track-chunk 100 --run-dir RUN_DIR \
  --confirm-bounded-preflight
```

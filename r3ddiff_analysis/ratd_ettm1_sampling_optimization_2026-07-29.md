# RATD ETTm1 Sampling Optimization

Date: `2026-07-29`

Scope: optimize the matched RATD runner to reduce validation sampling time
before any formal long training. No formal long training, test access,
frozen-test sampling, post-hoc calibration, or `paper/` work was started.

## Change

`tools/run_ratd_matched_336_192.py` now overrides RATD sampling in the matched
subclass:

- original RATD: outer loop over `100` samples, inner loop over `50` diffusion
  steps;
- optimized runner: merge `B * sample_chunk_size` into one batch and keep only
  the `50`-step denoising loop;
- output shape remains `(B,S,C,L)`, then converted to `(B,S,192,C)`;
- `sample_chunk_size` controls memory/speed tradeoff;
- `--amp` enables CUDA autocast plus GradScaler for training.

This does not change the intended raw probabilistic sample count or final
shape. It changes execution schedule only.

## Benchmarks

All benchmarks used ETTm1, `seq_len=336`, `pred_len=192`, `samples=100`, seed
`2021`, no test access, and four RTX 2080 Ti for train-val tests unless noted.
The smoke checkpoint artifacts are not formal baseline checkpoints.

| Run | Rows | Batch | Sample Chunk | AMP | Result | Wall Time |
| --- | ---: | ---: | ---: | --- | --- | ---: |
| pre-optimization four-GPU smoke | 4 | 4 | serial | no | pass | about 4 min |
| vectorized four-GPU smoke | 4 | 4 | 100 | no | pass | `0m23.385s` |
| vectorized b32/c100 | 32 | 32 | 100 | no | OOM | `0m12.064s` |
| vectorized b32/c25 | 32 | 32 | 25 | no | pass | `1m54.708s` |
| vectorized b16/c50 | 32 | 16 | 50 | no | pass | `2m0.454s` |
| vectorized b32/c100 AMP | 32 | 32 | 100 | yes | OOM | `0m18.722s` |
| vectorized b32/c25 AMP | 32 | 32 | 25 | yes | pass | `1m43.197s` |
| vectorized b64/c10 AMP | 64 | 64 | 10 | yes | pass | `3m30.245s` |

Best stable setting so far: `val_batch_size=32`, `sample_chunk_size=25`,
`--amp`.

## Estimate

ETTm1 validation has `11329` rows. With the best stable smoke setting,
throughput is about `32` rows per `103` seconds, or roughly `3.2` seconds per
row. One full raw validation pass is therefore about `10` hours.

This is a major improvement over the serial path, but still too expensive for
raw validation CRPS every epoch. A 50-epoch run with validation every epoch
would remain impractical. A run with raw validation every `10` epochs would
need roughly `5` full validation passes, so the validation budget alone is
about `50` hours, plus training time.

## Recommended Launch Shape

If preserving raw validation CRPS checkpoint selection:

- `device=cuda:0,1,2,3`
- `batch_size=32`
- `val_batch_size=32`
- `sample_chunk_size=25`
- `--amp`
- `epochs=50`
- `validation_interval=10`
- `patience=3`
- hard stop at least `72h`
- no test access
- QQ monitor required before launch

This selects among epochs `9,19,29,39,49` by raw validation sample CRPS. It is
validation-only, but lower-frequency than every epoch and must be recorded as
such.

Alternative: use cheaper validation diffusion loss for epoch-level checkpoint
selection and run raw validation sample CRPS only for the selected/frozen
checkpoint. This is much faster but changes the RATD matched checkpoint-
selection protocol and must be explicitly labeled.


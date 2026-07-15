# ECL-336-192 q2048 Matched No-Retrieval Protocol

Frozen: 2026-07-15

## Purpose and Evidence Class

Compare the completed q2048 Full R3D fixed-query result against residual diffusion without retrieval under the same query budget, 100 samples, and validation-only 56-combination calibration budget. This comparison remains fixed-query and cannot be promoted to paper-level full-test evidence.

## Frozen Inputs

- Checkpoint: `r3ddiff_analysis/ECL_336_192_PatchTST_R3DDiff_no_retrieval/r3ddiff_v0.pt`
- Checkpoint SHA256: `72c8e606d3c3ac1a832d3d333867991524500cf18ef2cb0d65b6f566e5ebb714`
- Memory: `r3ddiff_memory/long_term_forecast_ECL_336_192_PatchTST_R3DStrongBackbone`
- Output: `r3ddiff_analysis/frozen_eval_192_q2048/ECL_336_192_no_retrieval`
- No training.
- 2048 validation and 2048 test queries.
- `seed=2021`; pair seeds are 2022 for validation and 2023 for test.
- 100 samples; 20 diffusion sample steps; `start_t=30`; `x0_clip=3`.
- `prior_mode=zero`; `shrink_alpha=0`; `center_samples=zero`.
- `base_noise_scale=1.0`; `uncert_noise_scale=3.0`; `uncert_noise_power=1.0`.
- `common_noise_sample=0`; `joint_uncert_weight=0`; `retrieval_bank_scale=0`.
- Implementation chunks: 10 MC samples per durable chunk and one query per completed part.

Calibration is selected on validation only. Both CRPS and CRPS_SUM receive the same grid as Full R3D:

- `sum_scale`: `0.5 0.75 1.0 1.25 1.5 2.0 2.5 3.0`
- `residual_scale`: `0.25 0.5 0.75 1.0 1.25 1.5 2.0`

## Query-Order Audit

Both methods use `choose_indices(split_size, 2048, pair_seed)`. A read-only audit compared every Full R3D q2048 part target and backbone mean with the corresponding selected ECL memory row.

| Split | Parts checked | Target SHA256 | Backbone-mean SHA256 |
| --- | ---: | --- | --- |
| validation | 2048 | `03f069d7d41b1ecacd3e7cd216b3a4971a38b01491078b19fb8347eafbf3c8d4` | `e40b09cf4ae2a3373812079ac8069f53a993ba17c6ba341854acff27df95eac9` |
| test | 2048 | `a736675873b56faa13d9513cbc560f110892b0e3b40850229e2450d70dfa273a` | `ab8a9cf5be7265f4eed2e5781f3a520e298e9aedd239a478292e56a4e0c454dc` |

The audit passed with exact array equality for all 4096 parts. The No-Retrieval zero-pair path calls the same deterministic index function with the same memory and seeds, freezing matched query ordering before sampling.

## Durable Entry Point

Dry run:

```bash
bash scripts/r3ddiff/eval_ecl_192_q2048_no_retrieval.sh
```

Authorized long run:

```bash
CONFIRM_LONG_EVAL=1 GPU=1 \
  bash scripts/r3ddiff/eval_ecl_192_q2048_no_retrieval.sh
```

The long run must be launched with `nohup`/`setsid`, stdin `/dev/null`, and an independent log. The script validates any existing part-cache prefix before resuming, generates validation then test, and finally invokes the streaming validation-only scorer. It never assembles giant merged sample arrays.

## Stop Conditions

- CUDA/NVML failure; no CPU fallback.
- Query ordering, seed, checkpoint, memory, or cache-shape mismatch.
- Any test-driven tuning.
- Any request to overwrite, move, delete, compress, or symlink large artifacts.
- Any 5069-query paper-level expansion without separate confirmation.

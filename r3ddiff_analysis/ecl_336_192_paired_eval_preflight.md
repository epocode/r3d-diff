# ECL-336-192 Paired Evaluation Preflight

Date: 2026-07-13

## Objective

Close the formal ECL evidence gap by comparing the frozen Full R3D-Diff model with residual diffusion without retrieval under matched `seq_len=336`, `pred_len=192`, 100-sample evaluation.

This preflight is read-only. It did not launch training or sampling.

## Existing Positive Paired Evidence

The existing q512 fixed-query comparison is complete:

| Model | MSE | MAE | CRPS | CRPS_SUM |
| --- | ---: | ---: | ---: | ---: |
| Full R3D | 0.147600 | 0.241142 | 0.187019 | 0.127031 |
| No-retrieval residual diffusion | 0.153297 | 0.247084 | 0.191800 | 0.131613 |

Full R3D is better on all four metrics at q512. This remains fixed-query evidence and is not paper-level.

## Dataset Coverage

- validation windows: `2441`
- test windows: `5069`
- Stage A budget: first `2048` validation and test queries
- paper-level budget: all validation/test windows

## Existing Stage A Cache

Frozen Full R3D checkpoint:

`r3ddiff_analysis/ECL_336_192_PatchTST_R3DDiff_adaptive_sa1.0_tau1.5_pc64_medium/r3ddiff_v0.pt`

Frozen Stage A output:

`r3ddiff_analysis/frozen_eval_192_q2048/ECL_336_192_best_full/`

Coverage:

- Full R3D validation: `2048/2048` query parts complete; merged `val_samples.npz` exists (about 94.7 GB).
- Full R3D test: `0/2048`; no test sample parts or merged test cache.
- No-retrieval q2048: missing; the existing no-retrieval evidence is q512 only.

The completed Full R3D validation cache must be reused. It must not be regenerated.

## Infrastructure Gate

Preflight command included `nvidia-smi` and filesystem capacity checks.

- CUDA visible: three NVIDIA GeForce RTX 4090 GPUs.
- Free GPU memory at check time: about 23.1 GB, 22.0 GB, and 22.0 GB.
- Workspace filesystem free space: about 37 TB.
- No CPU fallback is required.

GPU availability is a point-in-time observation and must be checked again immediately before launch.

## Required Long Work

Stage A should be completed before any full-test run:

1. Resume the frozen Full R3D q2048 run, reusing all 2048 validation query parts, and generate only the missing 2048 test queries.
2. Score the frozen q2048 cache with validation-only calibration.
3. Apply the predeclared stability rule: Full R3D q2048 CRPS must be below the MMPD Electricity target `0.191`.
4. If Stage A passes, generate a matched q2048 no-retrieval comparison using its existing frozen checkpoint. Do not retrain it.
5. Do not launch the substantially larger 2441-validation/5069-test paper-level run without a separate user confirmation after Stage A is reported.

Approximate new sample volume is at least about 95 GB for the missing Full R3D q2048 test merged cache. A matched no-retrieval q2048 val/test cache is approximately another 190 GB before allowing for durable part/chunk cache overhead.

## Confirmation-Gated Command

The original frozen entry point loads the approximately 94.7 GB validation archive into memory before test generation. A safer resume-only entry point was therefore added:

```bash
CONFIRM_LONG_EVAL=1 GPU=<selected_gpu> \
  bash scripts/r3ddiff/resume_ecl_192_q2048_test_parts.sh
```

This command generates/resumes only q2048 test part files. It neither loads nor regenerates validation and does not assemble a roughly 95 GB in-memory test array. After all test parts exist, `tools/score_cached_r3ddiff_samples.py` streams the validation and test parts for validation-only scale selection.

This command must only be launched after explicit user confirmation.

## Current Decision

- No new model training is needed.
- q512 supports continuing the ECL line.
- Stage A q2048 is the next evidence gate.
- Full-test paper-level evaluation remains unapproved and must not start automatically.

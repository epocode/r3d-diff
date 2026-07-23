# Next Task: Weather Latest-Flow No-Retrieval End-to-End Control

## Objective

After explicit user confirmation, implement, validate, and run one continuous
Weather-336-192 Residual Diffusion without Retrieval control:

training → complete validation-only 56-row spread calibration → frozen complete
standard test → lightweight metrics and evidence integration.

Frozen planning protocol:

`r3ddiff_analysis/weather_no_retrieval_end_to_end_protocol_v1.json`

SHA256:

`2d9820ec37da85af2e472035a513cd45aec11bdb9ec2f543c1818796959a9df5`

Feasibility and exact confirmation text:

`r3ddiff_analysis/weather_no_retrieval_end_to_end_feasibility_2026-07-23.md`

## Launch boundary

The user explicitly confirmed the complete `12 h / 40 GiB / four RTX 2080 Ti /
seed 2021 / 100 samples / full validation and test access` scope. Continuous
run `20260723T090404Z` completed training through same-root recovery attempt
`20260723T090826Z`, then stopped before validation because the outer runner did
not wait for GPUs to cool below the unchanged independent-launch `45 C` idle
gate. The completed checkpoint is
`c7658d6390fc3c9c8ee2290996075d675f1573a472d9856ac18a9ecbce2177d4`.
Same-root attempt `20260723T101738Z` stopped after preserving `779/1,270`
validation parts (`3,116/5,079` queries) because an unguarded outer `du` raced
an expected atomic temporary-file rename. The outer-only monitoring fix is
validated without changing the frozen inner runner or protocol. Fixed attempt
`20260723T123751Z` verified and skipped all 779 prior durable parts, completed
`1,270/1,270` parts and `5,079/5,079` validation queries, and entered
validation-only selection. It was intentionally stopped with outer exit `143`
after the user removed the software numeric GPU temperature ceiling. Resume
under the additive temperature-policy amendment, reuse the complete validation
cache, and monitor through the frozen 56-row sweep and final testing without
another prompt. Amended attempt `20260723T131040Z` is active under outer PID
`1074796` with no numeric runtime GPU temperature cap.
Stop only for a listed fail-closed condition; otherwise finish metrics,
evidence integration, state updates, and the stage commit.

## Required execution

1. Implement one guarded end-to-end entry point with a dry-run mode.
2. Reuse the existing train/validation compact cache without moving, copying,
   linking, or rebuilding it.
3. Train `VARIANT=no_retrieval` with the same architecture, optimizer, and
   validation early-stopping budget as latest-flow Full R3D.
4. Bind the completed checkpoint/model hashes into the validation stage.
5. Generate one complete `5,079 × 100` No-Retrieval validation sample set;
   retrieval-uncertainty power selection is not applicable.
6. Run the same `8×7=56` validation-only calibration grid as Full R3D, retaining
   raw and separately selected CRPS/CRPS_SUM rows.
7. Only after validation selection is immutable, open all `10,348` test
   queries and produce `100` samples/query plus final metrics.
8. Preserve
   `historically_test_exposed=1`, `prospective_untouched=0`,
   `paper_level_eligible=0`, and training-seed variance not estimated.
9. Update the evidence/baseline matrices and comparison-unit audit without
   changing any Full R3D or baseline result.
10. Preserve the cold-start gate below `45 C`; use a bounded cooldown wait
    rather than treating normal post-training heat as a training failure.

## Stop conditions

Stop and report on CUDA/NVML failure, CPU fallback attempt, leakage or identity
mismatch, protocol drift, test access before validation freeze, thermal/resource
limit, or any need to change the frozen configuration.

Do not run seeds `2022/2023`, download a baseline, or mutate large artifact
layout.

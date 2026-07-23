# Next Task: Confirmation-Gated Weather Seed-2021 Standard Test

## Objective

After receiving the exact confirmation below, launch one continuous Weather-336-192 Full R3D seed-2021 standard-test run. It must build/verify the train-only test cache, generate `100` samples for all `10,348` test windows, and score raw plus both validation-frozen metric-specific calibration configurations. Do not pause between these internal phases.

Until that confirmation is received, do not open Weather test arrays/targets, create the test output root, sample, score, or start a test process.

## Frozen authority

- Test protocol: `r3ddiff_analysis/weather_single_seed_standard_test_protocol_v1.json`.
- Test protocol SHA256: `92753245badb20052a25baf3f1f2b9d712f3e6a960d82b8d910c0be4d4658835`.
- Runner: `scripts/r3ddiff/eval_weather_single_seed_standard_test.sh`.
- Checkpoint SHA256: `017574d571ddb5ec383819ccdb412e6bd8f3cba18fb010087ff6b31c2c8d6f3f`.
- Model-state SHA256: `f7d2afa714c4cf1a9553d0e445a6200db988e7ee5091ea17b574f3a9dd99d8c2`.
- Training-cache identity: `582d5740146afc486cf68df4a25d4ea86ea1b3e00911c2d90207e6f2553e0fcf`.
- Validation selection SHA256: `51d884784caac3e7ab3932ff7a45fa1fc1e30b3ab2e46cac4df0966cbefb84b3`.
- Seed `2021`, power `0.5`, `100` samples, `20` steps, query chunk `4`, `2,587` expected parts.
- Raw scales `1.0/1.0`; sample CRPS scales `3.0/0.5`; D3U-style CRPS_SUM scales `1.5/0.75`.
- Retrieval memory is train only; history statistics come from `train.x`; residual statistics come from train residuals.

## Resource and evidence limits

- Four RTX 2080 Ti cards, maximum `8 h`, maximum new output `32 GiB`.
- At least `64 GiB` host available memory and `64 GiB` disk free; maximum `80 C`; five-second monitoring.
- Unique UTC output root under `r3ddiff_analysis/weather_standard_benchmark/single_seed_standard_test/seed_2021/`.
- Evidence labels are permanently `historically_test_exposed=1`, `prospective_untouched=0`, `paper_level_eligible=0`.
- Training-seed variance is not estimated.

## Exact confirmation required

> 我确认启动 Weather-336-192 Full R3D seed 2021 的最终标准测试；允许独占四张 RTX 2080 Ti 最多 8 小时并新增最多 32 GiB；使用全部 10,348 个测试窗口、每窗口 100 samples、冻结 power 0.5，CRPS 使用 scales 3.0/0.5，CRPS_SUM 使用 scales 1.5/0.75；允许一次性读取 Weather test，并连续完成 train-only test cache、sampling 和 scoring，中间无需再次确认；禁止 validation 重新选参、checkpoint retraining、No-Retrieval 训练、CPU fallback 和其他 seed；承认结果 historically_test_exposed=1、prospective_untouched=0、paper_level_eligible=0，且 training-seed variance 未估计；使用协议 SHA256 92753245badb20052a25baf3f1f2b9d712f3e6a960d82b8d910c0be4d4658835。

## Execution behavior after confirmation

1. Recheck clean Git, exact identities, no competing R3D/GPU process, four-card NVML/CUDA readiness, locks, memory, disk, and temperature.
2. Create one new UTC output root and launch with `nohup setsid`.
3. Continue test-cache construction, sampling, and scoring without another confirmation.
4. If interrupted, recover only in the same root after verifying its immutable manifest and remaining cumulative caps.
5. Stop on NVML/CUDA failure, identity mismatch, leakage/fairness risk, output/time/resource cap, or any requested configuration change. Never fall back to CPU.
6. On completion, verify full coverage and metrics, update state/log, and commit lightweight reports/metrics only.

## Prohibitions

- No test-driven reselection or retuning.
- No checkpoint retraining, No-Retrieval training, or seed `2022/2023`.
- No CPU fallback or reduced-GPU protocol change.
- No overwrite of training/validation roots.
- No promotion to prospective untouched or paper-level evidence.
- No destructive artifact movement, deletion, compression, or symlink workaround.

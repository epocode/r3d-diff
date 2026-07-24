# Traffic No-Retrieval direct raw-test launch package

## Decision

**Conditional GO after one explicit confirmation.** Preparation is complete,
but this stage did not open `test.npz`, construct a test cache, start CUDA
sampling, or create the canonical output root.

The immutable protocol is
`traffic_no_retrieval_raw_test_protocol_v1.json`, SHA256
`ab246fe09d8392f38224543fa9a6f1c61d9f60fd7b78e5a6a891da736cea5a3c`.
It supersedes the test phase of the old calibrated end-to-end protocol without
modifying that historical protocol or its artifacts.

## Closed identities

- preserved checkpoint:
  `r3ddiff_analysis/traffic_standard_benchmark/no_retrieval_end_to_end/seed_2021/20260723T231750Z/training/trainer/best.pt`;
- checkpoint SHA256:
  `3d19a48ebf6e15ae1600050cae824dd2250dcab4e824933d3b9d054092637003`;
- model SHA256:
  `b674ea53e0145a81fc4a748194c78ca978b7876c391fcb849e9dad28fe0d754d`;
- model identity: Traffic `336 -> 192`, seed `2021`, `prior_mode=zero`,
  `shrink_alpha=0`, `joint_uncert_weight=0`;
- complete train-only compact-cache identity:
  `6c108575cf1cb2f04b9138357fd66e049e3d939e909a3269eeb379a0ba468f43`;
- compact-cache manifest SHA256:
  `cd69019db291e2c26735c949b51a462717af64e7ea4a08f20815c401ee3f6a73`,
  with `test_loaded=0`;
- raw compatibility contract SHA256:
  `5055e561e6065b9c46be1c98b0f11ddf38af51ea118f5595709f46cac124c44b`;
- frozen test sampler/scorer/cache-builder SHA256:
  `a229c2a5...169c7`, `79bf34b8...f501f`, and `5f904721...12d1a`.

The compatibility contract has no validation metric, no calibration grid,
and zero validation queries used for metric selection. Both metric rows are
predeclared at `(sum_scale,residual_scale)=(1.0,1.0)` only because the
already-verified generic sampler/scorer requires an identity object. It does
not authorize validation selection or a second scoring configuration.

## Frozen evaluation

- all `3,317` ordered Traffic test queries;
- `100` samples/query, `20` diffusion steps, query chunks of `4`, expected
  `830` immutable parts;
- sampling seed `2021`, part-index-bound deterministic RNG;
- noise power `1.0`, raw scales `(1.0,1.0)`;
- MSE, MAE, sample CRPS, D3U-style CRPS_SUM, and PICP90 from the same raw
  ensemble;
- no training, validation sampling, calibration, sweep, or test-driven
  configuration change.

The test cache recomputes histories using train statistics and retrieves only
train memory. Test futures are scoring targets only. The run remains
`historically_test_exposed=1`, `prospective_untouched=0`, uses one training
seed, and does not estimate training-seed variance.

## Resources and recovery

The completed matching Traffic Full R3D test consumed about `208 GiB` and
`15 h 9 m`; its sampling phase took `6 h 32 m`. The same shapes, query count,
sample count, and scoring implementation make `14--17 h` and `208--220 GiB`
the raw No-Retrieval expectation. The hard limits are `24 h` and `240 GiB`
of new output on four exclusive RTX 2080 Ti cards.

Launch requires at least `200 GiB` MemAvailable and `320 GiB` free disk.
Runtime stops below `64 GiB` MemAvailable or `64 GiB` disk free, at
temperature `>=83 C`, on thermal slowdown, CUDA/NVML failure, CPU fallback,
identity drift, leakage, protocol drift, or either hard limit.

The runner creates one UTC canonical root, atomic cache shards/parts/status/
metrics, five-second GPU/resource monitoring, and a global four-GPU lock.
After interruption, it resumes only the same root with a new `ATTEMPT_ID`;
completed immutable shards and parts are verified and reused.

## Exact launch

After confirmation, choose one UTC identifier for both `RUN_ID` and the first
`ATTEMPT_ID`, then detach the exact command below:

```bash
run_id=$(date -u +%Y%m%dT%H%M%SZ)
nohup env \
  MODE=full \
  RUN_ID="${run_id}" \
  ATTEMPT_ID="${run_id}" \
  CONFIRM_LONG_TRAFFIC_RAW_TEST=1 \
  ACK_DIRECT_RAW_NO_CALIBRATION=1 \
  ACK_HISTORICALLY_TEST_EXPOSED=1 \
  ACK_RESOURCE_BUDGET=24H_240G \
  ACK_PROTOCOL_SHA256=ab246fe09d8392f38224543fa9a6f1c61d9f60fd7b78e5a6a891da736cea5a3c \
  bash scripts/r3ddiff/eval_traffic_no_retrieval_raw_test.sh \
  >"r3ddiff_analysis/traffic_no_retrieval_raw_test_bootstrap_${run_id}.log" 2>&1 &
```

The launch preflight additionally requires a clean committed worktree, exact
code/artifact identities, four idle/cool matching GPUs, four CUDA devices,
and an artifact-aware workspace pass. It fails before output creation if any
confirmation variable is absent.

## Required confirmation

> 我确认按协议 SHA256
> ab246fe09d8392f38224543fa9a6f1c61d9f60fd7b78e5a6a891da736cea5a3c
> 执行 Traffic-336-192 latest-flow No-Retrieval direct raw full-test：接受四张
> RTX 2080 Ti、24 小时和 240 GiB 硬上限；允许首次打开现有 Traffic test，
> 对全部 3,317 个 query 生成 seed 2021 的 100 samples / 20 steps，并仅以
> raw `(1.0,1.0)` 同一 ensemble 计算 MSE、MAE、sample CRPS、CRPS_SUM 和
> PICP90；接受 historically-test-exposed、单训练 seed、同根恢复和协议所列
> fail-closed 停止条件，禁止 validation calibration/sweep 与 test-driven
> 配置修改。

## Validation

- checkpoint, model, cache manifest, protocol, contract, generator, scorer,
  and cache-builder hashes passed;
- four GPUs were idle at `28--31 C`, MemAvailable was about `333 GiB`, and
  disk free was about `35 TiB`;
- Bash syntax, JSON parsing, non-mutating dry-run, raw-contract compatibility,
  Git whitespace, and artifact workspace checks passed;
- related raw/legacy Traffic and Weather test suites passed `37/37`.


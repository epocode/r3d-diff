# Traffic-336-192 R3D Full-Test Feasibility and Protocol Audit

Date: `2026-07-18`

## Decision

**Overall paper-level decision: NO-GO.**

The current four-RTX-2080-Ti host, Traffic memory, checkpoint shape, disk, host RAM, and guarded cache layout can support a complete-test run. Resource feasibility is therefore a conditional GO. The existing Traffic candidate is not eligible for a paper-level claim, however, because its checkpoint/recipe was selected through Traffic test diagnostics before the staged protocol was frozen.

No training, sampling, baseline download, CUDA load test, or large-artifact mutation was performed in this audit.

A resumable four-GPU runner is prepared at `scripts/r3ddiff/eval_traffic_192_full_4gpu.sh`, but it writes only to a `development_eval_192_full` root, declares `paper_level_eligible=0`, and requires both `CONFIRM_LONG_EVAL=1` and `ACK_TRAFFIC_PROTOCOL_LIMITATION=1`. It must not be used to create or describe a paper-level Traffic row under the current split.

## Verified Artifacts

### R3D checkpoint

- Path: `r3ddiff_analysis/traffic_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_pc64_b10/r3ddiff_v0.pt`
- Size: `1,722,101 B`
- SHA256: `6b5fe7d48c6e98c2d235b81effd29d2d97596d8d22d6fb86799c01a8113d706c`
- Saved architecture: horizon `192`, channels `862`, hidden width `64`, `4` heads, `2` transformer layers, `50` diffusion steps, and `422,831` state elements.
- Retrieval/model fields: `top_k=5`, `pair_corr_channels=64`, `max_channels=0`, `common_head_scale=0.5`, and seed `2021`.
- Important quality limitation: this diagnostic checkpoint was trained for one epoch with only `128` train queries; its saved `best_epoch` is `1`.

### PatchTST backbone

- Path: `checkpoints/long_term_forecast_traffic_336_192_PatchTST_custom_ftM_sl336_ll48_pl192_dm128_nh16_el3_dl1_df256_expand2_dc4_fc3_ebtimeF_dtTrue_Exp_0/checkpoint.pth`
- Size: `5,787,701 B`
- SHA256: `d031415ea296e2dad7fa30933182a6b8eb5f33fb119893cae8f9ad9f8778f299`

### Residual memory

Root: `r3ddiff_memory/long_term_forecast_traffic_336_192_PatchTST_R3DStrongBackbone`

| Split | Rows | Core shapes | Archive size |
| --- | ---: | --- | ---: |
| train | 11,753 | `x=(11753,336,862)`; `y/mu/residual=(11753,192,862)` | 33,438,091,819 B |
| val | 1,565 | `x=(1565,336,862)`; `y/mu/residual=(1565,192,862)` | 4,461,708,479 B |
| test | 3,317 | `x=(3317,336,862)`; `y/mu/residual=(3317,192,862)` | 9,444,728,787 B |

All core members are C-order `float32`. The three archives total `47,344,530,248 B` (`44.09 GiB`). Their headers match `seq_len=336`, `pred_len=192`, and all `862` Traffic channels.

Lightweight content identities are frozen without reading the 44.09 GiB payloads: SHA256 over each archive's canonical ZIP member names, CRCs, uncompressed/compressed sizes, and total archive size is train `45fac26e51bdeac03a3deed05a97f695330cc4d5fdef8cbc1b3c7e82d437530f`, validation `68b805884d4a32d500a6c25bdea8c8c2dc706edbd05097defd506d0198859ba8`, and test `534895be59ab163aa513c84059b67bffb105b59c331d6ee3de46fad27740e7fe`. `setting.txt` is `1,163 B` with SHA256 `f7de90f2432f5431cb6b3ef5c35fcf0c5da48ca6bf9ee4b8a6fcf0d073dee269`.

## Retrieval and Query-Order Audit

The retrieval implementation itself is train-only for this recipe:

- `generate_samples` loads `train.npz` as the bank and loads val/test only as the query split.
- `prepare_pairs` derives standardization mean and standard deviation from train history only, then searches each query against the train feature matrix.
- The frozen `prior_mode=similarity` uses history-similarity weights. The `element_adaptive` shrink uses disagreement among retrieved train residuals and similarity concentration; it does not use query future residuals.
- Although diagnostic pair records also contain future/residual distances for analysis, those fields are not consumed by this similarity/element-adaptive inference path.

For `max_queries=0`, `choose_indices` returns `np.arange(n)`. The DataLoader uses `shuffle=False`, query chunks are processed in sequence, and parts are numbered monotonically. The guarded runner independently requires:

- complete contiguous coverage of `392` validation parts and `830` test parts;
- `(B,100,192,862)` `float32` sample/chunk headers, with final `B=1`;
- exact `target` and `mu` equality against each authoritative memory slice;
- split, part-index, chunk-size, and indexed RNG metadata consistency.

Thus no direct val/test-to-retrieval-bank leakage was found. The blocking problem is test-guided model/sampling selection, not the retrieval bank.

## Paper-Level Eligibility Audit

The current candidate violates the frozen evaluation rule that test results must not modify the checkpoint, scale grid, noise, or model recipe:

1. On `2026-07-10`, the experiment record compared Traffic power-2 and power-1.5 recipes using q32 test metrics and promoted power 2 because its test CRPS was better.
2. The q64/s4 validation and test caches were written on `2026-07-10T01:52Z` and `2026-07-10T02:16Z`.
3. The staged Traffic power-2 protocol was committed only on `2026-07-12T14:34Z` in commit `2ee398e`.
4. Seed-2023 q32 and q64 selections overlap in only one row, so those two diagnostics alone exposed at least `95` distinct rows of the 3,317-row test split.
5. `formal_config_selection_traffic_192.md` ranks candidate runs with result metrics, so the reusable checkpoint/config was also selected from observed Traffic results rather than a prospectively frozen validation-only decision.

Expanding this recipe to all test rows can be labeled only as a development-seen complete-test diagnostic. Full coverage does not retroactively make the configuration paper-level or untouched.

## Frozen Development-Only Execution Protocol

The prepared runner freezes the following settings before any future generation:

- validation/test queries: all `1565/3317` rows, original order;
- samples/steps: `100/20`;
- base/model seed: `2021`; pair seeds: validation `2022`, test `2023`;
- indexed chunk RNG: SHA256-derived from `(seed, split, part, sample_offset, sample_chunk_size)`;
- `top_k=5`, `start_t=30`, `x0_clip=3`;
- `base_noise_scale=0.75`, `uncert_noise_scale=1.0`, `uncert_noise_power=2.0`;
- `common_noise_sample=0`, `joint_uncert_weight=1`, `center_samples=prior`;
- `shrink_alpha=1.5`, `prior_shrink_mode=element_adaptive`, `prior_shrink_tau=1.5`;
- `retrieval_bank_scale=1.5`;
- complete-validation-only `8 x 7` sum/residual grid:
  - sum: `0.5 0.75 1.0 1.25 1.5 2.0 2.5 3.0`;
  - residual: `0.25 0.5 0.75 1.0 1.25 1.5 2.0`;
- CRPS and CRPS_SUM may select different configurations and are labeled separately;
- raw `sum_scale=1, residual_scale=1` metrics are stored separately;
- test generation cannot start until the immutable validation selection exists.

The runner validates the audited archive sizes, lightweight content identities, and memory-setting SHA before either dry-run or launch. In strict mode, each pair cache also binds the train/query archive identities, memory setting, split/seed, and retrieval metadata. It uses atomic sample finalization, aborts on any incompatible existing pair/part/chunk instead of overwriting it, refuses temporary/partial artifacts, verifies completion-file hashes on reuse, and binds cache reuse to an immutable manifest containing artifact, protocol, layout, safety, and code hashes.

## Resource Estimate

Current host facts at audit time:

- host RAM: `377.7 GiB` total, about `337.4 GiB` available, no swap;
- disk: about `35.2 TiB` available;
- GPUs: four idle RTX 2080 Ti cards, `29/29/32/29 C`, about `11010 MiB` free each, no CUDA process, no thermal slowdown.

Estimated durable storage:

| Artifact | Estimate |
| --- | ---: |
| full validation pair cache | 10.3--10.6 GiB |
| full test pair cache | 21.7--22.4 GiB |
| validation final parts plus retained chunks | 179.65 GiB |
| test final parts plus retained chunks | 380.77 GiB |
| total pair + sample cache | about 593 GiB |
| required pre-launch reserve | at least 768 GiB (0.75 TiB) |

The sample estimate is reproduced independently by scaling the real ECL full cache and the real Traffic q64 compression ratio; the estimates differ by about `0.02%`.

Pair construction can retain large standardized feature, top-k history, and FFT temporaries. The explainable peak is about `132 GiB`; with FFT workspace and compression buffers, plan for `160--170 GiB`. The runner therefore requires at least `200 GiB` `MemAvailable`.

`--parts_only` is mandatory. Without it, the validation and test retrieval-deviation banks alone would add roughly `96.5 GiB` and `204.5 GiB`, making the no-swap host unsafe.

## Four-GPU and Thermal Design

The denoiser uses one process with `torch.nn.DataParallel` on logical devices `0,1,2,3`. The frozen `query_chunk_size=4` and `sample_chunk_size=100` create `400` trajectories per denoising call, approximately `100` per GPU.

Traffic q4 has about `67.1%` of the channel-dependent trajectory payload of the previously verified ECL q16 configuration. This supports feasibility, but no Traffic CUDA load test was run because this stage prohibited it.

Start gates:

- exactly four RTX 2080 Ti GPUs;
- no compute process;
- each GPU temperature at most `45 C`, utilization at most `5%`, used memory at most `256 MiB`, and free memory at least `8192 MiB`;
- no thermal slowdown;
- host `MemAvailable >= 200 GiB`;
- disk free `>= 768 GiB`.

Runtime fail-closed gates:

- NVML query or monitor-write failure;
- selected GPU missing or malformed telemetry;
- temperature `>=83 C`;
- free memory `<2048 MiB`;
- software thermal slowdown active;
- CUDA failure or unavailable CUDA.

Every failure terminates generation; there is no CPU fallback. This is essential because the prior D3U Traffic run reached `84--90 C`, once left only `939 MiB` free on the primary GPU, and saw a late NVML failure.

## Runtime Estimate

| Phase | Estimated time |
| --- | ---: |
| validation + test pair construction | 8--12 h |
| validation + test sampling | 14--17 h |
| validation sweep, selected test scoring, and raw scoring | 11--13 h |
| expected total | about 34--42 h |
| scheduling reserve | 48 h |

These are extrapolations from actual ECL pair/sampling/scoring times, adjusted for Traffic rows and channels. Shared-storage and compression variability remain material.

## Exact Confirmation-Gated Command

**This command was prepared but not run.** Under the current protocol it is authorized only for explicitly acknowledged development-seen complete-test evidence, never for a paper-level row.

```bash
run_id=$(date -u +%Y%m%dT%H%M%SZ)
traffic_output=r3ddiff_analysis/development_eval_192_full/Traffic_336_192_power2_complete_test
mkdir -p "$traffic_output"

traffic_log="$traffic_output/eval_full_4gpu_${run_id}.log"
traffic_pid_file="$traffic_output/eval_full_4gpu_${run_id}.pid"

nohup setsid env   RUN_ID="$run_id"   CONFIRM_LONG_EVAL=1   ACK_TRAFFIC_PROTOCOL_LIMITATION=1   PYTHON=.venv/bin/python   PHYSICAL_GPUS=0,1,2,3   DATA_PARALLEL_DEVICES=0,1,2,3   MAX_TEMP_C=83   MAX_START_TEMP_C=45   MIN_FREE_MIB=2048   MIN_START_FREE_MIB=8192   MAX_START_UTIL_PCT=5   MAX_START_USED_MIB=256   MIN_HOST_AVAILABLE_GIB=200   MIN_DISK_FREE_GIB=768   MONITOR_INTERVAL=5   EVAL_BATCH_SIZE=4   QUERY_CHUNK_SIZE=4   SAMPLE_CHUNK_SIZE=100   bash scripts/r3ddiff/eval_traffic_192_full_4gpu.sh   >"$traffic_log" 2>&1 </dev/null &

traffic_pid=$!
printf '%s\n' "$traffic_pid" >"$traffic_pid_file"
printf 'PID=%s\nLOG=%s\nPID_FILE=%s\n'   "$traffic_pid" "$traffic_log" "$traffic_pid_file"
```

Each attempt receives a new log, PID file, and `gpu_monitor_<RUN_ID>.tsv`; compatible part/chunk caches remain resumable under the immutable manifest.

## Go/No-Go Matrix

| Dimension | Decision | Reason |
| --- | --- | --- |
| checkpoint/memory shape compatibility | GO | verified SHA, architecture, split headers, channel/horizon compatibility |
| train-only retrieval and complete order | GO | train bank only; full `np.arange` order; strict target/mu verification prepared |
| disk/host memory | GO with gates | about 593 GiB cache and 160--170 GiB peak fit current resources |
| four-GPU inference | conditional GO | conservative q4 design and fail-closed monitor; no Traffic CUDA preflight was permitted |
| resumability | GO after lightweight safeguards | indexed RNG, strict immutable parts/chunks, validation-first selection |
| paper-level eligibility | **NO-GO** | Traffic test diagnostics guided checkpoint/noise/recipe selection before freeze |
| actual launch in this stage | **NO-GO** | explicitly prohibited and not performed |

## Required Next Decision

Before any Traffic complete-test launch, choose one governance path:

1. keep the current Traffic R3D evidence diagnostic-only and exclude it from the paper-level main table; or
2. authorize a separately designed, prospectively frozen untouched temporal holdout/retraining protocol, with explicit fairness and cost review.

The current complete test must not be retroactively relabeled as paper-level under either path.

# R3D-Diff Current State

Updated: `2026-08-05T09:37:50+08:00`

这是新 task 的权威状态入口。完整历史保存在 `experiment_log.md`，但默认不要求通读。

## Repository State

- Canonical artifact workspace: `/home/epoc/coding/r3d-diff`
- Current primary-worktree branch: `simdiff-matched-preflight`; local `main`
  currently points to `08f93b6`.
- Git commit cadence: commit only after a clear stage-level outcome, such as a
  completed dataset training/validation/test result or a standalone
  protocol/audit package. Intermediate fixes, status checks, monitor
  registrations, and progress notes should not trigger frequent commits by
  themselves; they may remain uncommitted until the enclosing stage is complete,
  with provenance recorded in state/log files.
- Authoritative D3U execution commits: `dc52d6f` (durable evaluation), `7633f48` (generic matched runner), and `88b7b81` (memory-safe recovery mode).
- Four-GPU ECL Stage B execution support is committed at `e5e6f9c`.
- Independent full-part verifier support is committed at `1937907`.
- Linked Codex worktrees do not contain ignored memory/sample/checkpoint artifacts unless explicitly provisioned.
- The repository-facing documentation and scripts now describe R3D-Diff
  rather than the upstream TSLib framework. The upstream
  `scripts/long_term_forecast/` recipes, bilingual TSLib README,
  contribution guide, and TSLib-specific Docker files were removed; all
  model/layer implementations, shared forecasting infrastructure,
  `scripts/r3ddiff/`, and the upstream MIT license remain preserved.

## Current Stage

SARAF matched point-baseline campaign `20260801T011132Z` completed under
`r3ddiff_analysis/saraf_matched_336_192/campaign_20260801T011132Z`. The user
confirmed the full continuous resource/test scope. The former campaign
supervisor PID was `11502` (start ticks `2627724`); no campaign or child process
remains. The KDD 2026
paper is pinned at `papers/SARAF_KDD2026_2606.04135.pdf` (SHA256
`233b3f115207ded537514d50b512ec56e2161f29f0ac8ace7ff9e644d20ec0bd`), and
the official source is clean at `/home/epoc/coding/SARAF`, commit
`d3eee1b9542af29799847c2718ec7fc5ae7e07ea`. SARAF is point-only: only MSE/MAE
are authorized, never CRPS/CRPS_SUM.

The paper uses `seq_len=720` and three-run means. The matched run instead uses
the frozen `seq_len=336`, `pred_len=192`, `features=M`, seed `2021`. The paper
does not evaluate Weather; its matched row is an explicitly labeled
out-of-paper extension using the public defaults. The stock source constructs
test retrieval before training and evaluates test after every epoch, so it is
not used formally. `tools/run_saraf_matched_336_192.py` provides exhaustive,
resumable blockwise Pearson plus time-aware Top-100 search, official stochastic
MMR/Gaussian fusion, validation-only checkpoint selection, and a separately
gated frozen test. Synthetic CUDA equivalence matches official retrieval at
`rtol/atol=2e-5`; finite ETTm1 and Traffic validation-only smokes passed.
Audit: `r3ddiff_analysis/saraf_local_protocol_audit_2026-08-01.md`.

Confirmed continuous scope is sequential ETTm1, Weather, ECL, Traffic on the
single RTX 5070, 10 epochs each, at most 12 hours and 5 GiB, resumable candidate
blocks/epochs, validation freeze followed by one full test, no CPU fallback,
and stop on protocol/CUDA/non-finite/resource failure. This server's earlier
explicit QQ-monitor exception will be recorded; PID/status/progress/watchdog
tracking remained enabled. The campaign completed all four validation freezes
and frozen tests in `4,775.10 s`, using `170,377,927` bytes. Every actual
checkpoint hash matches its freeze and test record, coverage is complete, all
nine stderr logs are empty, no prediction arrays were written, and no process
remains.

| Dataset | Best epoch | Validation MSE | Test MSE | Test MAE | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| ETTm1 | 10 | `0.4782755991` | `0.3314226610` | `0.3712304693` | `11329/11329` |
| Weather | 6 | `0.4803505931` | `0.2182196641` | `0.2746223686` | `10348/10348` |
| ECL | 10 | `0.1239300639` | `0.1450205914` | `0.2421534280` | `5069/5069` |
| Traffic | 10 | `0.3407635925` | `0.4119641648` | `0.2902283767` | `3317/3317` |

These are the authoritative matched point results. Weather remains explicitly
out-of-paper. Result package:
`r3ddiff_analysis/saraf_matched_336_192_result_2026-08-01.{md,json}`.

RAFT matched point-baseline protocol preparation is complete for the new user
objective. The requested paper was downloaded to
`papers/RAFT_ICML2025_2505.04163.pdf` (SHA256
`d6dfa9d3eb056c83159b6bf5dd8dde3e3e2c2b73d91aef415611d0e2955a460c`), and
the official repository was cloned to `/home/epoc/coding/RAFT` at clean commit
`bfe2320f5d719d1e2a024330de3410b370bbb2a9`. RAFT remains a deterministic,
point-only supplementary baseline, so the matched outputs are MSE/MAE only.

The stock code is protocol-ineligible because it constructs and scores test
during training, and its materialized retrieval tensors exceed the current
9.7 GiB host RAM for ECL/Traffic. The guarded runner
`tools/run_raft_matched_336_192.py` now provides exact resumable blockwise
Pearson retrieval, train/validation-only checkpoint selection, and a separately
confirmed frozen-test path. Synthetic CUDA output matches the official
`RetrievalTool` at `rtol/atol=2e-5`. Real validation-only ETTm1 and Traffic
smokes passed; the Traffic 32-query/full-11,753-candidate benchmark took about
11.24 seconds. Audit:
`r3ddiff_analysis/raft_local_protocol_audit_2026-08-01.md`.

The user confirmed the full four-dataset continuous envelope and explicitly
stated that QQ monitoring belongs to another server and is not required on
this server. That server-specific exception is recorded by the launcher as
`disabled_by_explicit_user_instruction_for_this_server`; PID/status/progress
provenance and the 12-hour/5-GiB watchdog remain active.

RAFT campaign `20260731T181812Z` completed all four sequential validation
freezes and frozen tests at `2026-07-31T19:01:36Z` in `2,604.31 s`, using
`64,444,263` bytes. Every selected-checkpoint hash matches its freeze and test
record, every test has full window coverage, all eight long-stage stderr logs
are empty, no prediction arrays were written, and no process remains. Results:

| Dataset | Best epoch | Validation MSE | Test MSE | Test MAE | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| ETTm1 | 10 | `0.4782359708` | `0.3302930948` | `0.3668812807` | `11329/11329` |
| Weather | 8 | `0.4947731508` | `0.2218382756` | `0.2734715486` | `10348/10348` |
| ECL | 10 | `0.1275426296` | `0.1502317113` | `0.2473502142` | `5069/5069` |
| Traffic | 10 | `0.3382913228` | `0.4130432003` | `0.2870521770` | `3317/3317` |

These are the authoritative matched `seq_len=336`, `pred_len=192` point
results. The paper's horizon-192 MAE values use validation-selected look-back
720; ETTm1/ECL match them after three-decimal rounding, while Weather/Traffic
are about `0.0095/0.0101` higher. Do not present the published rows as
protocol-matched values. Result package:
`r3ddiff_analysis/raft_matched_336_192_result_2026-08-01.{md,json}`. An earlier
empty attempt `20260731T181649Z` failed before data loading because shared
preflight read a preflight-only argparse field; the fix and regression test are
included in this completed stage.

Matched NsDiff frozen-test coverage is complete for ETTm1, Weather, ECL, and
Traffic under `seq_len=336`, `pred_len=192`, `features=M`, `samples=100`, and
seed `2021`. Local standardized metric files and SHA256 hashes were verified:

| Dataset | Metrics file SHA256 | MSE | MAE | sample CRPS | CRPS_SUM | PICP90 | Coverage |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| ETTm1 | `f97b358686575f3c5e411eb28527f1f8ecc20866c93c2df4c8b9d65149399ef2` | `0.4303633092271083` | `0.4277945608049062` | `0.3236970471450523` | `0.6294181708825443` | `0.8057952962056921` | `11329/11329`, `89` parts |
| Weather | `c2b2aa332bfc1d5f6506ffcf5ae932d5caa8058a9ddbfa079ac198f576830675` | `0.23170585196274557` | `0.2877276140291504` | `0.2360228066607038` | `0.3012089478114434` | `0.8474969139424228` | `10348/10348`, `81` parts |
| ECL | `c3401481c771e433f4d76c172d15cb0b5cfbf7180cbbe324bccf64cccc1ab063` | `0.2135867707302165` | `0.3134204729143006` | `0.2727794877719852` | `0.155351150306718` | `0.9659281036442677` | `5069/5069`, `317` parts |
| Traffic | `886d412eb1df676e8845afc670f7fc88b28e0b7eef8ebb54ad401622a5a74070` | `0.6670400566135615` | `0.3771315949270735` | `0.38011408060167673` | `0.21911756380451192` | `0.9710140010879295` | `3317/3317`, `208` parts |

The RATD matched probability baseline local protocol/executability audit is
complete under a strict no-training/no-test/no-download/no-calibration/no-paper
boundary. Reports:
`r3ddiff_analysis/ratd_local_protocol_audit_2026-07-29.md` and
`r3ddiff_analysis/ratd_local_protocol_audit_2026-07-29.json`.

After the user said "开始训练", long training was not started because the
current `NEXT_TASK.md` requires an ETTm1 matched wrapper/smoke before any long
run. The adapter `tools/run_ratd_matched_336_192.py` was added and lightweight
ETTm1 checks were run. Preflight passed and wrote
`r3ddiff_analysis/ratd_ettm1_preflight_2026-07-29.json`; loader smoke passed
and wrote `r3ddiff_analysis/ratd_ettm1_loader_smoke_2026-07-29.json`, proving
ETTm1 SHA256/scaler/split facts and train/validation-only dataloader
construction with no test dataset or test loader. Forward/sampling smoke wrote
`r3ddiff_analysis/ratd_ettm1_forward_smoke_2026-07-29.json` with status
`dependency_no_go`: RATD model import fails because the active `.venv` lacks
`diffusers`. No package install/download was authorized, so execution stopped
before RATD forward loss, 100-sample export, or training.

After the user then authorized "安装最小依赖然后开始训练", `diffusers==0.39.0`
was installed into `.venv` with `uv pip install --python .venv/bin/python
diffusers`; this also installed `importlib-metadata==9.0.0`,
`zipp==4.1.0`, and upgraded `safetensors` from `0.7.0` to `0.8.0`. RATD import
then passed. Post-dependency preflight and loader smoke passed, and
`r3ddiff_analysis/ratd_ettm1_forward_smoke_2026-07-29_after_deps.json` records
`forward_smoke_complete`, forward loss `0.9712955951690674`, raw model sample
shape `(1,100,7,528)`, converted sample shape `(1,100,192,7)`, target shape
`(1,192,7)`, and successful same-ensemble metrics.

The runner was extended with a `train-val` command and a matched DataParallel
wrapper that syncs RATD's runtime device and non-buffer `alpha_torch` per GPU.
A four-GPU micro train/validation self-test completed under
`r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/smoke_trainval_4gpu_20260729/`
with status `validation_freeze_complete`, no test access, and selected epoch
`0`; this is a smoke artifact only, not a formal baseline checkpoint. The
micro run showed that `4` validation rows take about four minutes, while full
ETTm1 validation has `11329` rows. Direct formal training with raw
100-sample/50-step full-validation CRPS every epoch is therefore **NO-GO**
without a revised/confirmed resource envelope or a protocol decision to use a
cheaper validation-only checkpoint-selection proxy. Report:
`r3ddiff_analysis/ratd_ettm1_dependency_and_smoke_result_2026-07-29.md`.

The RATD matched runner was then optimized for validation sampling. The matched
subclass now vectorizes sampling by merging `B * sample_chunk_size` into the
batch dimension, reducing the original Python `100`-sample outer loop to a
chunked denoising loop, and exposes `--amp`. Benchmarks show the four-GPU
4-row smoke improving from about `4 min` to `23.385 s`. Stable larger probes:
`val_batch_size=32,sample_chunk_size=25` without AMP completed `32` rows in
`1m54.708s`; the same with AMP completed in `1m43.197s`; `batch=32,chunk=100`
still OOMs. Best current stable setting is
`val_batch_size=32,sample_chunk_size=25,--amp`, estimating one full ETTm1 raw
validation pass at about `10 h`. Formal training is still not running; the
next decision is whether to launch strict raw-CRPS validation at lower
frequency (for example every `10` epochs, about `50 h` validation budget plus
training) or change to a cheaper validation proxy. Report:
`r3ddiff_analysis/ratd_ettm1_sampling_optimization_2026-07-29.md`.

The user selected the cheaper validation-only proxy direction and asked that
future model reproductions follow the same fairness principle. The stable rule
in `AGENTS.md` now defines a unified validation information budget:
checkpoints may be selected by model-appropriate validation-only proxy losses,
but the selector must be recorded, test access remains forbidden before
validation freeze, and the selected checkpoint must receive a raw 100-sample
validation ensemble audit before any later frozen-test request. The RATD
matched runner now defaults `train-val` to `--checkpoint-selection proxy_loss`;
`--checkpoint-selection raw_crps` remains available for strict raw-validation
selection when the user explicitly accepts the resource envelope.

Formal RATD ETTm1 no-test train/validation run `20260729T053040Z` failed under
`/root/coding/Time-Series-Library/r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/20260729T053040Z/`.
It uses `cuda:0,1,2,3`, `batch_size=32`, `val_batch_size=32`, `epochs=50`,
`patience=10`, `validation_interval=1`, `--amp`, `sample_chunk_size=25`, and
`--checkpoint-selection proxy_loss`. Test access, frozen-test sampling, and
post-hoc calibration remain forbidden. It was launched through tmux session
`ratd-ettm1-trainval-20260729T053040Z` with wrapper PID `1053415`, PID start
ticks `595328573`, Python child PID `1053418`, status file
`train_val_status.json`, stdout/stderr logs `train_val.stdout.log` /
`train_val.stderr.log`, completion marker `validation_freeze.json`, and QQ
monitor job `ratd-ettm1-trainval-20260729T053040Z`. It exited with code `1`
at `2026-07-29T05:35:54Z` before validation freeze. Failure cause: the final
validation proxy batch had fewer rows than the four DataParallel devices,
leaving one replica without the required `batch` argument
(`RatdTaskModule.forward() missing 1 required positional argument: 'batch'`).
The runner now routes only such undersized tail batches through the unwrapped
primary-device module while preserving four-GPU execution for normal batches.
Tail-batch smoke
`r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/smoke_tail_batch_proxy_20260729/`
passed with `max_rows=5`, `batch_size=4`, `val_batch_size=4`,
`--checkpoint-selection proxy_loss`, and `validation_freeze_complete`. An
earlier launch attempt `20260729T052848Z` did not enter Python or register the
monitor and should be treated as a failed empty launch directory.

RATD source `/root/coding/RATD` is on `main` commit `719e400`; it is not clean
because `exe_forecasting.py` has a local default-device change from `cuda:5` to
`cuda:0`. The stock code is **NO-GO** for matched execution: it is an
electricity-only prototype with hardcoded `/data/0shared/...` paths, constructs
test loader in `get_dataloader()`, calls test `evaluate()` after training,
does not select checkpoints by validation CRPS, expects missing
`./dataset/TCN/ele_idx_list.pt`, and its forecasting `evaluate()` path appears
to unpack the wrong number of values. Raw sample conversion is plausible
because model sampling returns `(B,S,C,L)` and can be converted to
`(B,S,192,C)` by a matched wrapper, but this must be proven by smoke before any
long run.

Dataset support requires an adapter for all four datasets. Local CSVs are
present and hash-verified. Under the audit hash method, train/validation/test
window counts are: ETTm1 `34033/11329/11329`, Weather `36360/5079/10348`,
ECL `17885/2441/5069`, and Traffic `11753/1565/3317`; channel counts are
`7/21/321/862`. Estimated float32 raw full-test sample tensor sizes are about
`5.67/15.54/116.38/204.51 GiB`, respectively. The recommended first dataset is
**ETTm1** because it is the lowest channel/disk/time risk and already has full
local R3D/D3U/NsDiff context. Protocol preparation is **GO**; full RATD
training and frozen test remain **NO-GO** until a matched runner/smoke passes
and the user separately confirms resource/test-access budgets.

At the user's direction on `2026-07-24`, the primary reporting and execution
policy is now **raw-to-raw**. The authoritative policy is
`r3ddiff_analysis/raw_to_raw_reporting_policy_v1.json`, with the operational
flow in `r3ddiff_analysis/raw_to_raw_training_and_evaluation_flow_v1.md`.
Formal metrics use one 100-sample raw ensemble with
`sum_scale=1.0,residual_scale=1.0`; post-hoc spread calibration and
metric-specific configurations are excluded from the main table and
raw-to-raw comparison-unit summaries. Historical protocols and calibrated
artifacts remain immutable and may be reported only as supplementary evidence.

The previous calibrated-vs-raw rates `8/14=57.1%` and external
`6/10=60.0%` are **superseded** and must not be used as paper conclusions.
The cached raw-to-raw migration is complete for all four Full R3D datasets.
ETTm1 has MSE/MAE/CRPS/CRPS_SUM/PICP90
`0.330447380/0.367873332/0.292549904/0.544464730/0.876082`; ECL has
`0.147320531/0.241160422/0.279625271/0.138548902/0.980318`. Both caches
passed exact checkpoint, shape, contiguous coverage, per-part sample hash,
and target/backbone order checks against authoritative memory without
retraining, resampling, calibration, or large-artifact rewrite.

The current paper baseline set is the frozen combination recorded in
`AGENTS.md`; older excluded baselines remain only in historical audit records
and are not part of the active rules. The current displayed set contains four
matched raw D3U comparisons and matched raw No-Retrieval on ETTm1, Weather,
and Traffic. Full R3D wins CRPS_SUM and loses marginal CRPS against D3U on all
four datasets (`4/8=50.0%`). Against No-Retrieval it wins both units on ETTm1
and Weather, but only CRPS_SUM on Traffic, giving five internal wins in six
units and `9/14=64.3%` overall. These rates are descriptive and have no fixed
pass/fail threshold. All four Full R3D rows pass the 1% point non-regression
gate.

The user subsequently froze the intended final baseline structure for future
paper completion. The probability main table is D3U, NsDiff, RATD, and TEDM;
the internal-control block is PatchTST, Naive Retrieval, and
Residual Diffusion without Retrieval; the point-only supplementary table is
RAFT, SimDiff, and SARAF; R3D-Diff is the proposed method. TEDM supplies the
selected ICLR-2026 probabilistic comparison. RAFT, SimDiff, and SARAF do not
enter CRPS/CRPS_SUM or probability comparison-unit denominators unless their
raw probabilistic sample semantics are separately verified under the frozen
protocol. This selection is a reporting/execution plan only: no repository,
download, adaptation, training, sampling, or test access was started, and the
current manuscript/comparison registry has not yet been regenerated around
the expanded set. Future aggregate rates remain descriptive rather than
retrospectively predeclared. At the user's direction, the project no longer
maintains a fixed probability-unit win-rate target or Codex goal-style
threshold; optimization will proceed iteratively toward robustly outperforming
as many baselines as possible.

The prior catch-all list of optional recent baselines has now been removed at
the user's direction. TMDM, TSDiff, mr-Diff, Diffusion-TS, ARMD, MA-TSD,
CN-Diff, TimeBridge, RDIT, and MiDDiR are not planned baselines. The frozen
combination above is exhaustive unless the user explicitly changes
`AGENTS.md`; no result-dependent addition or removal is permitted.

The next matched NsDiff dataset protocol preparation is complete. Under a
strict no-training/no-download/no-test/no-calibration/no-paper boundary, local
audit selected **Weather** as the next candidate after ETTm1 because it has
complete local R3D/D3U/No-Retrieval context, only 21 channels, and passed the
current local train/validation-only NsDiff loader smoke; ECL and Traffic are
feasible but higher-risk immediate choices due to 321 and 862 channels,
respectively. Current audit files are
`r3ddiff_analysis/nsdiff_next_dataset_preflight_2026-07-26.json`,
`r3ddiff_analysis/nsdiff_next_dataset_loader_audit_2026-07-26.json`,
`r3ddiff_analysis/nsdiff_weather_launch_protocol_2026-07-26.json`, and
`r3ddiff_analysis/nsdiff_weather_protocol_preparation_2026-07-26.md`.
Weather binds `/root/coding/dataset/weather/weather.csv` SHA256
`34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63`,
`52696` rows, `21` channels, train range `[0,36887]`, validation range
`[36551,42157]`, train windows `36360`, validation windows `5079`,
train-only scaler mean/std SHA256
`14ceb9d6e98eb520dd1e1348a419eb122e828eb505615a9b31fd030332bb337e` /
`f7ca3c64e7514182755ec9109bad4290764f91cc7227643906e432a7c492ffd0`,
and NsDiff source `/root/coding/NsDiff` clean `main` commit
`dd7b97ae0c47629986f72ba01effbbdc1d44be2b`. The proposed Weather no-test
train/validation command uses `seq_len=336`, `pred_len=192`, `features=M`,
`samples=100`, seed `2021`, `epochs=50`, `patience=10`, `batch_size=32`,
`num_worker=0`, device `cuda:0,1,2,3`, DataParallel training, primary-device
unwrapped validation sampling, and validation-only checkpoint selection by
`val.crps`. Execution remains **NO-GO** until the user confirms the full
Weather resource envelope and QQ completion monitor registration plan; any
Weather test access requires a later separate confirmation after validation
freeze.

After the user explicitly said "开始训练", Weather matched NsDiff no-test
train/validation run `20260726T003405Z` was launched from the primary worktree
and then completed normally with a validation freeze. Canonical root:
`/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Weather/seed_2021/20260726T003405Z/`.
Former outer PID/session/process group: `3373767`; child Python PID observed:
`3373771`; launch script: `launch_train_val.sh`; stdout/stderr:
`train_val.stdout.log` and `train_val.stderr.log`; outer status file:
`outer_status.env`; completion marker: `validation_freeze.json`. Final status
is `exit_code=0`, `reason=validation_freeze_complete`, ended
`2026-07-26T06:32:34Z`. Fresh
loader smoke and preflight in the run root passed before launch, with
`test_access=forbidden`, no test dataset/loader instantiation, Weather train
windows `36360`, validation windows `5079`, and NsDiff source still clean
`dd7b97ae0c47629986f72ba01effbbdc1d44be2b`. CUDA allocation and NVML checks
passed on all four RTX 2080 Ti GPUs. The QQ completion monitor tmux daemon
was restarted/confirmed, and job
`nsdiff-weather-trainval-20260726T003405Z` was registered with actual target
PID `3373767`, command fragment `launch_train_val.sh`, run directory above,
status file `outer_status.env`, and completion marker `validation_freeze.json`;
the final monitor outcome is `complete` with notification outcome `complete`.
The run completed `15` validation rows/epochs, early stopped at patience
`10/10`, and selected epoch `5` by validation-only `val.crps=0.2912599742412567`.
Frozen checkpoint SHA256 values are model
`19dcb2a13d8d5c126e83bd43d9e27658b1d5978fb2bed538a714881ffa627adf`,
condition predictor
`47c7c728beed0c626deb7864ac0d9378739fadfde9ec8e1fc94384ca45716a6b`,
and global condition predictor
`d7ce984513abb32a4aae6b29f1a4824d906ebdb273eed31ab2e03cf7dda8a22c`.
No Weather test access, post-hoc calibration, download, CPU fallback, artifact
relocation, or `paper/` work occurred. Report:
`r3ddiff_analysis/nsdiff_weather_train_val_result_2026-07-26.md`.
A Weather frozen-test protocol has been prepared at
`r3ddiff_analysis/nsdiff_weather_frozen_test_protocol_2026-07-26.json` with
`test_access_authorized=false`; execution remains **NO-GO** until the user
explicitly confirms Weather test access, the `1--3 h` / `40 GiB` budget, and
the stop conditions.

The user then explicitly confirmed "确认执行 Weather NsDiff frozen test。".
Frozen-test attempt `20260726T064000Z` failed before sampling because the
generated outer wrapper double-quoted absolute paths and could not resolve
`validation_freeze.json`; no test parts, metrics, or lingering process were
created. Corrected same-protocol attempt `20260726T064105Z` completed Weather
test export/scoring under the same Weather root. Outer PID/session/process
group: `1598312`; script: `frozen_test_20260726T064105Z_launch.sh`;
stdout/stderr: `frozen_test_20260726T064105Z.stdout.log` and
`frozen_test_20260726T064105Z.stderr.log`; status file:
`frozen_test_20260726T064105Z_status.env`; completion marker:
`test_metrics_standardized.json`. The wrapper initially wrote
`exit_code=90` / `missing_test_metrics_after_success` because
`run_frozen_test` produced only the original-scale diagnostic
`test_metrics.json`; the sample export itself had already completed with
`81` parts and `10348/10348` rows. The same cached raw ensemble was then
rescored in train-standardized space with
`tools/rescore_nsdiff_frozen_test_standardized.py`, without resampling or
instantiating a test loader, and `test_metrics_standardized.json` was written.
The corrected status is `exit_code=0`,
`reason=frozen_test_complete_after_standardized_rescore`, and QQ monitor job
`nsdiff-weather-frozentest-20260726T064105Z` is `complete` with notification
outcome `complete`. Formal Weather NsDiff train-standardized metrics are MSE
`0.23170585196274557`, MAE `0.2877276140291504`, sample CRPS
`0.2360228066607038`, D3U-style CRPS_SUM `0.3012089478114434`, and PICP90
`0.8474969139424228`. The original-scale diagnostic metrics in
`test_metrics.json` are MSE `3196.7521988759427`, MAE `18.955540841896447`,
sample CRPS `17.423604502547462`, CRPS_SUM `0.06122112783044391`, and PICP90
`0.8474968660073874`; they must not be mixed with standardized matched
comparisons. No post-hoc calibration, other dataset test access, download,
CPU fallback, artifact relocation, or `paper/` work occurred. Report:
`r3ddiff_analysis/nsdiff_weather_frozen_test_result_2026-07-26.md`.

The next matched NsDiff dataset protocol preparation is complete under a
strict no-training/no-download/no-test/no-calibration/no-paper boundary. Fresh
preflight and loader audits found local ECL and Traffic data present and
confirmed train/validation-only loader construction with no test dataset or
test loader instantiation. ECL was selected as the next candidate because it
is the smaller high-dimensional step after Weather: `321` channels versus
Traffic's `862`, with estimated full-test raw tensor volume about `116.4 GiB`
versus Traffic's `204.5 GiB`. ECL audit facts: data file
`/root/coding/dataset/electricity/electricity.csv`, SHA256
`7e45845d54c5219bad0ae6bc1b5316cf8ff9cead5d33fa998a5a51c2e4a497ad`, `26304`
rows, `321` channels, train range `[0,18412]`, validation range
`[18076,21044]`, boundary-only test range `[20708,26304]`, train windows
`17885`, validation windows `2441`, expected future test windows `5069`, and
train-only scaler mean/std SHA256
`d99420f8d697ed9d0190fbad376eeb6a96d74f9d4d365850ab62fa89a915be9e` /
`e3fced87a54dfdd45f8a0d85c5ef58f518b039f2ea8ec0c70823173538456cd5`.
NsDiff source remains clean `/root/coding/NsDiff` `main` commit
`dd7b97ae0c47629986f72ba01effbbdc1d44be2b`. ECL no-test train/validation is
prepared with `seq_len=336`, `pred_len=192`, `features=M`, `samples=100`,
seed `2021`, `epochs=50`, `patience=10`, `batch_size=8`, `num_worker=0`,
device `cuda:0,1,2,3`, DataParallel training, primary-device unwrapped
validation, and checkpoint selection by validation-only `val.crps`. Expected
budget is `8--24 h` with hard stop `30 h`, and up to `40 GiB` before any
frozen-test export. Execution remains **NO-GO** until the user explicitly
confirms the ECL resource envelope, the conservative `batch_size=8`
configuration, recovery/stop conditions, and QQ monitor registration plan.
ECL frozen test and all Traffic execution require later separate
confirmation. Report:
`r3ddiff_analysis/nsdiff_ecl_next_protocol_preparation_2026-07-26.md`.

After the user explicitly confirmed "确认开始训练", ECL matched NsDiff
no-test train/validation run `20260726T085514Z` was launched from the primary
worktree. Canonical root:
`/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ECL/seed_2021/20260726T085514Z/`.
Outer PID/session/process group: `1685611`; PID start ticks `570644260`;
launch script: `launch_train_val.sh`; stdout/stderr:
`train_val.stdout.log` and `train_val.stderr.log`; outer status file:
`outer_status.env`; completion marker: `validation_freeze.json`; launch record:
`launch_record.json`. Fresh run-root loader smoke and preflight passed before
launch with no missing datasets, ECL train windows `17885`, validation windows
`2441`, `test_access=forbidden`, `test_dataset_instantiated=false`, and
`test_loader_instantiated=false`. NsDiff source remained clean
`dd7b97ae0c47629986f72ba01effbbdc1d44be2b`. The actual training command uses
`seq_len=336`, `pred_len=192`, `features=M`, `samples=100`, seed `2021`,
`epochs=50`, `patience=10`, `batch_size=8`, `num_worker=0`, device
`cuda:0,1,2,3`, DataParallel training, primary-device unwrapped validation,
and validation-only checkpoint selection by `val.crps`; the outer wrapper
enforces `30h` timeout and a `40 GiB` run-root disk stop. QQ monitor job
`nsdiff-ecl-trainval-20260726T085514Z` is registered with command fragment
`launch_train_val.sh`, status file `outer_status.env`, and completion marker
`validation_freeze.json`; the first monitor check classified it as `running`.
Initial stdout confirms `train steps: 17885`, `val steps: 2441`, and
`test steps: forbidden`, and the run entered epoch `0` training. No ECL test
access, frozen-test sampling, post-hoc calibration, download, CPU fallback,
artifact relocation, or `paper/` work occurred. ECL frozen test remains
**NO-GO** until validation freeze completes and the user separately confirms
test access and budget.

On `2026-07-27`, after asking why NsDiff is slow on ECL and requesting
optimization options, the user asked to stop the current run. The process
groups `1685611` and `1685616` were terminated by user request, with no
remaining matching process. `outer_status.env` now records `exit_code=143` and
`reason=user_stopped_before_validation_freeze`, ended
`2026-07-27T06:26:30Z`. No `validation_freeze.json` was written, so this is
not a completed matched NsDiff baseline and must not be used as a frozen
checkpoint/test prerequisite. The partial run completed `23` validation epochs
and about `20.98 h` of epoch time; the latest/best observed validation-only
`val.crps` was `0.25963670015335083` at epoch `23`, with the last logged
early-stopping counter `3/10`. The run root is about `197M`. Existing logs,
checkpoints, and `validation_history.jsonl` are preserved for optimization
analysis only; no test access, calibration, download, CPU fallback, large
artifact relocation, or `paper/` work occurred.

After the user selected optimization option A and asked to continue, the
runner was updated to support four-GPU validation query sharding while
preserving the matched no-test protocol. Implementation commit `530d83c`
adds `--validation-device cuda:0,1,2,3`, a `validation-shard` subprocess mode,
contiguous validation query ranges, per-shard no-test identity records, and
weighted metric aggregation before early stopping. Lightweight verification
passed: `python -m py_compile tools/run_nsdiff_matched_336_192.py`,
`.venv/bin/python tools/check_r3ddiff_workspace.py`, a single-window shard
smoke, and a four-worker concurrent shard smoke, all without test dataset or
test loader instantiation. ECL resume run `20260727T064322Z` is now running
under the same canonical run root with outer PID/process group `742189`,
`timeout` child PID/process group `742194`, command record
`resume_train_val_sharded_20260727T064322Z_command.sh`, launch script
`resume_train_val_sharded_20260727T064322Z_launch.sh`, stdout/stderr
`resume_train_val_sharded_20260727T064322Z.stdout.log` and
`resume_train_val_sharded_20260727T064322Z.stderr.log`, status file
`resume_train_val_sharded_20260727T064322Z_status.env`, and QQ monitor job
`nsdiff-ecl-sharded-resume-20260727T064322Z`. The resume command keeps
`seq_len=336`, `pred_len=192`, `features=M`, `samples=100`, seed `2021`,
`epochs=50`, `patience=10`, `batch_size=8`, `num_worker=0`,
DataParallel training on `cuda:0,1,2,3`, validation-only checkpoint selection
by `val.crps`, and test access forbidden. At the latest state update the run
was still in epoch `23` training, with `8432/17885` train windows observed in
the resume stderr log; `validation_history.jsonl` still had `23` rows, best
`val.crps=0.25963670015335083` at epoch `23`, and no
`validation_freeze.json` yet. No ECL test access, Traffic execution,
frozen-test sampling, post-hoc calibration, download, CPU fallback, artifact
relocation, or `paper/` work occurred.

The sharded ECL resume later completed normally. Status file
`resume_train_val_sharded_20260727T064322Z_status.env` records `exit_code=0`,
`reason=validation_freeze_complete`, and ended
`2026-07-27T19:57:05Z`; QQ monitor job
`nsdiff-ecl-sharded-resume-20260727T064322Z` is `complete` with notification
outcome `complete`. The final validation history has `50` rows, selected
epoch `46` by validation-only `val.crps=0.24922025919155916`, and wrote
`validation_freeze.json` SHA256
`28b2694013cee8a77a7b35f4a6b0f38a839548e16c9c3427185b0402c3deb7a2`.
After the user explicitly said "训练完了，开始测试", ECL frozen test
`20260727T222026Z` was launched with authorized test access from the primary
worktree and completed normally. Run root remains
`/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ECL/seed_2021/20260726T085514Z/`.
Former outer PID/process group was `1027855`, PID start ticks `584109550`,
child `timeout` PID/process group was `1027860`, and Python PID was
`1027861`. Status file is `frozen_test_20260727T222026Z_status.env`,
stdout/stderr are
`frozen_test_20260727T222026Z.stdout.log` and
`frozen_test_20260727T222026Z.stderr.log`, and completion marker is
`test_metrics_standardized.json`. The wrapper runs frozen-test export on
`cuda:0` with `batch_size=8`, `part_rows=16`, `score_chunk_size=16`, `30h`
timeout, and a `240 GiB` run-root disk limit, then rescoring the same raw
ensemble in train-standardized space with
`tools/rescore_nsdiff_frozen_test_standardized.py --expected-rows 5069`.
Status is `exit_code=0`,
`reason=frozen_test_complete_after_standardized_rescore`, ended
`2026-07-28T04:54:26Z`. Monitor job
`nsdiff-ecl-frozentest-20260727T222026Z` is `complete` with notification
outcome `complete`. Coverage is `5069/5069` rows in `317` parts, with no tmp
parts. Formal ECL NsDiff train-standardized metrics from
`test_metrics_standardized.json` are MSE `0.2135867707302165`, MAE
`0.3134204729143006`, sample CRPS `0.2727794877719852`, D3U-style CRPS_SUM
`0.155351150306718`, PICP90 `0.9659281036442677`, and sample std mean
`0.7555131511769845`. `test_metrics_standardized.json` SHA256 is
`c3401481c771e433f4d76c172d15cb0b5cfbf7180cbbe324bccf64cccc1ab063`. The
original-scale diagnostic `test_metrics.json` SHA256 is
`92d2fd0960a3c8f6a91a91a19b272abb94e25028944a7c9c36644e963d30c76f`, with
MSE `9772554.727101207`, MAE `305.76028977678135`, sample CRPS
`293.12834389475086`, CRPS_SUM `0.06208874260415467`, and PICP90
`0.9659280972424775`; these original-scale metrics must not be mixed with
standardized matched comparisons. The run root is about `112G`, dominated by
ignored `sample_part_cache/test_sample_parts`. No Traffic execution,
post-hoc calibration, download, CPU fallback, large artifact relocation, or
`paper/` work occurred.

The next matched NsDiff protocol preparation is complete under a strict
no-training/no-download/no-test/no-calibration/no-paper boundary. Traffic is
selected as the next candidate because ETTm1, Weather, and ECL matched NsDiff
have completed validation freeze and frozen-test scoring, leaving Traffic as
the only missing frozen-dataset NsDiff matched baseline. Fresh preflight and
loader smoke wrote
`r3ddiff_analysis/nsdiff_traffic_preflight_2026-07-28.json` SHA256
`143b44f552894415c5ad5da88ec1a35fc042855f6925743abbd5a9f62dac09db` and
`r3ddiff_analysis/nsdiff_traffic_loader_audit_2026-07-28.json` SHA256
`3ea56e4210efca79a9563de52d31b4a990f9a59fd1254195e91b5bdf5ee3ec9b`.
Traffic audit facts: data file `/root/coding/dataset/traffic/traffic.csv`,
SHA256 `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16`,
`17544` rows, `862` channels, train range `[0,12280]`, validation range
`[11944,14036]`, boundary-only future test range `[13700,17544]`, train
windows `11753`, validation windows `1565`, expected future test windows
`3317`, and train-only scaler mean/std SHA256
`aa220e7b96c38ba6b4780e9326e3a7623a581c35fc0480ae637d3d6f320a9968` /
`9398e2310791b2e483149e65245e47c53f4f0ba09a48788b2d84588d0212d1d4`.
NsDiff source remains clean `/root/coding/NsDiff` `main` commit
`dd7b97ae0c47629986f72ba01effbbdc1d44be2b`. Traffic no-test train/validation
is prepared with `seq_len=336`, `pred_len=192`, `features=M`, `samples=100`,
seed `2021`, `epochs=50`, `patience=10`, conservative `batch_size=4`,
`num_worker=0`, intended `device=cuda:0,1,2,3`, and
`validation_device=cuda:0,1,2,3`, with checkpoint selection by validation-only
`val.crps`. The user first allowed a two-GPU RTX 3090 revision, but later
observed persistent 3090 occupancy and directed the protocol back to RTX
2080 Ti. A fresh local audit saw four visible RTX 2080 Ti GPUs at `1 MiB`
used each, `0%` utilization, and `28--31 C`. Latest ECL reference implies
Traffic full-test raw sample volume about `204.5 GiB`; revised no-test
train/validation budget is `12--36 h` with `48 h` hard stop and `50 GiB`
train/validation disk hard stop. Traffic launch is **NO-GO** until a fresh
four-card RTX 2080 Ti idle/free-memory CUDA gate passes and the user
explicitly confirms the long-run command, resource envelope, QQ monitor
registration, recovery plan, and stop conditions. Traffic training,
validation sampling, frozen-test sampling, test access, downloads, post-hoc
calibration, large artifact relocation, and `paper/` work remain **NO-GO**
until explicit confirmation.
Report:
`r3ddiff_analysis/nsdiff_traffic_protocol_preparation_2026-07-28.md`;
launch protocol draft:
`r3ddiff_analysis/nsdiff_traffic_launch_protocol_2026-07-28.json`.

After the user explicitly said "开始执行训练", Traffic matched NsDiff no-test
train/validation run `20260728T073335Z` was launched from the primary
worktree and completed normally with a validation freeze. Canonical root:
`/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Traffic/seed_2021/20260728T073335Z/`.
Fresh run-root `loader-smoke` and `preflight` passed before launch with
Traffic train windows `11753`, validation windows `1565`,
`test_access=forbidden`, `test_dataset_instantiated=false`, and
`test_loader_instantiated=false`. NsDiff source remained clean
`/root/coding/NsDiff` `main` commit
`dd7b97ae0c47629986f72ba01effbbdc1d44be2b`; runner SHA256 remained
`25ceadc80a71dffbcbb274059f009efcd9feeabe8585f61c41d2a0311e90bd3d`.
Fresh GPU gate passed on four RTX 2080 Ti GPUs (`1 MiB` used each,
`0%` utilization, `28--31 C`), and disk free was about `36.2T`. The actual
training command uses `seq_len=336`, `pred_len=192`, `features=M`,
`samples=100`, seed `2021`, `epochs=50`, `patience=10`, `batch_size=4`,
`num_worker=0`, `device=cuda:0,1,2,3`, `validation_device=cuda:0,1,2,3`,
DataParallel training, sharded validation, and validation-only checkpoint
selection by `val.crps`. The wrapper enforces a `48h` timeout and `50 GiB`
run-root disk stop. Former/current outer PID at launch was `24414`, PID start
ticks `587438464`; command files are `launch_train_val.sh` and
`launch_command.sh`; stdout/stderr are `train_val.stdout.log` and
`train_val.stderr.log`; status file is `outer_status.env`; completion marker
is `validation_freeze.json`. Final status is `exit_code=0`,
`reason=validation_freeze_complete`, ended `2026-07-28T16:20:32Z`;
`validation_freeze.json` SHA256 is
`84a742a9198e3f7a75954cf44ff63b5c328ef9534aad8b774b70f328f3842360`.
The run completed `12` epochs and early-stopped; validation-only selection by
`val.crps` chose epoch `2`, with best `val.crps=0.34507987710614557`. Frozen
checkpoint SHA256 values are model
`fce1a8847085a9eccd87e94279fd1228ea8b3359a8348443995a9e71dc0f0a9c`,
condition predictor
`336840d49c1a94952068d828fcb2ae6600e708c432ec2c333e14851f5b86659f`,
and global condition predictor
`2dffd3b9ecc5f9cf2690ed3c1468f05728b7738b0a9f1d7ee70ffb368ccfd907`.
Run-root usage after completion is about `1.1G`.
The QQ completion monitor daemon was started in
tmux session `training-completion-monitor`, and monitor job
`nsdiff-traffic-trainval-20260728T073335Z` was registered with command
fragment `launch_train_val.sh`, status file `outer_status.env`, and
completion marker `validation_freeze.json`; final monitor outcome is
`complete` with notification outcome `complete`. Initial stdout confirms
`train steps: 11753`, `val steps: 1565`, and `test steps: forbidden`. No
Traffic test access, frozen-test sampling, post-hoc calibration, download,
CPU fallback, artifact relocation, or `paper/` work occurred. A Traffic
frozen-test protocol has been prepared at
`r3ddiff_analysis/nsdiff_traffic_frozen_test_protocol_2026-07-28.json` with
`test_access_authorized=false`; execution remains **NO-GO** until the user
explicitly confirms Traffic test access, the `8--20 h` / `220--280 GiB`
budget, and the `30 h` / `320 GiB` hard stops.

After the user explicitly replied "确认", Traffic matched NsDiff frozen-test
export plus standardized rescore was launched from the completed validation
freeze. Test id is `20260728T163019Z`; outer PID/session/process group is
`862280`; PID start ticks `590647619`. Run root remains
`/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Traffic/seed_2021/20260728T073335Z/`.
Launch script is `frozen_test_20260728T163019Z_launch.sh`; command file is
`frozen_test_20260728T163019Z_command.sh`; stdout/stderr are
`frozen_test_20260728T163019Z.stdout.log` and
`frozen_test_20260728T163019Z.stderr.log`; status file is
`frozen_test_20260728T163019Z_status.env`; completion marker is
`test_metrics_standardized.json`. The wrapper runs
`tools/run_nsdiff_matched_336_192.py frozen-test --confirm-test-access` with
`batch_size=8`, `part_rows=16`, `score_chunk_size=16`, `device=cuda:0`, then
runs `tools/rescore_nsdiff_frozen_test_standardized.py --expected-rows 3317`
on the same raw ensemble. It enforces a `30h` timeout and `320 GiB` run-root
disk stop. Pre-launch checks passed: Git on `main` at `bbbe949`, workspace
check OK, Traffic frozen-test protocol SHA256
`29319de9c27f788b4e3568fcda578a0fa050dad0d616bfde1e5a0610efcdf6eb`,
validation freeze SHA256
`84a742a9198e3f7a75954cf44ff63b5c328ef9534aad8b774b70f328f3842360`, and all
three checkpoint hashes matched the frozen validation record. Four RTX 2080
Ti GPUs were visible and idle before launch; the proposed primary `cuda:0`
had `1 MiB` used, `11010 MiB` free, `0%` utilization, and `30 C`. QQ monitor
job `nsdiff-traffic-frozentest-20260728T163019Z` was registered with the
actual PID, start ticks, command fragment, run directory, status file, and
standardized completion marker; first checked outcome was `running` at
`2026-07-28T16:31:52Z`. At launch audit, status was `running`, no test part had
completed yet, and no post-hoc calibration, downloads, CPU fallback, artifact
relocation, or `paper/` work occurred.

The Traffic matched NsDiff frozen test is now **complete**. Final wrapper
status is `exit_code=0`,
`reason=frozen_test_complete_after_standardized_rescore`, ended
`2026-07-29T03:55:12Z`; monitor job
`nsdiff-traffic-frozentest-20260728T163019Z` completed with notification
outcome `complete`. Coverage is exactly `3317/3317` rows in `208` parts, with
no tmp parts remaining. Run-root usage after completion is about `193G`.
`test_metrics_standardized.json` SHA256 is
`886d412eb1df676e8845afc670f7fc88b28e0b7eef8ebb54ad401622a5a74070`; original
scale diagnostic `test_metrics.json` SHA256 is
`4e697644a7bf636080b24fa67245e6b56f788387f905012c75699507f0c00270`.
Formal train-standardized matched Traffic NsDiff metrics are MSE
`0.6670400566135615`, MAE `0.3771315949270735`, sample CRPS
`0.38011408060167673`, D3U-style CRPS_SUM `0.21911756380451192`, PICP90
`0.9710140010879295`, and sample std mean `1.0973192133104983`. Original-scale
diagnostic metrics are MSE `0.0010152205565445074`, MAE
`0.01623889070895016`, sample CRPS `0.01668886897516672`, CRPS_SUM
`0.11848377138633363`, PICP90 `0.9710140010879295`, and sample std mean
`0.04888834250581393`; these original-scale values must not be mixed with
standardized matched comparisons. Report:
`r3ddiff_analysis/nsdiff_traffic_frozen_test_result_2026-07-29.md`. This
completes the matched NsDiff frozen-dataset set for ETTm1, Weather, ECL, and
Traffic.

The matched NsDiff feasibility audit is complete as a no-download/no-run
protocol stage. Local source identity is `/root/coding/NsDiff` at commit
`dd7b97a` on clean `main`; no local NsDiff data, checkpoints, results, or
sample caches were found, and the R3D project `.venv` does not provide
`torch_timeseries`. Code inspection shows NsDiff can parameterize
`windows=336`, `pred_len=192`, multivariate `features='M'`, `20` diffusion
steps, and `100` stochastic samples; its inference returns `(B,H,C,S)` plus
`(B,H,C)` targets, convertible to the project raw ensemble shape
`(B,S,H,C)`. However, stock scripts are not protocol matched: NsDiff scripts
only cover ETT/Exchange examples, use `windows=168` and sometimes
`pred_len=24`, do not provide Weather/ECL/Traffic NsDiff recipes, do not
export raw sample parts or manifests, and the stock `NsDiffForecast.run()`
calls `_test()` during every training epoch and after best-checkpoint load.
Therefore immediate formal execution is **NO-GO**. Code-level adaptation is
**GO subject to explicit user authorization**: implement a no-test matched
runner/exporter, verify local dataset/split/scaler identity, run a
validation-only smoke, freeze by validation only, and only later request
separate confirmation before any full training, full-test sampling, or test
access. Report:
`r3ddiff_analysis/nsdiff_feasibility_protocol_2026-07-24.md`.

The first NsDiff no-test adapter smoke package is now complete within a
strict no-install/no-download/no-training/no-test boundary. New tool
`tools/run_nsdiff_matched_336_192.py` records NsDiff source identity, local
dataset hashes, frozen protocol settings, and static stock-runner test-access
risk without importing NsDiff. It also performs a synthetic validation-only
export smoke converting `(B,H,C,S)` to `(B,S,H,C)` and scoring the same raw
ensemble with the existing R3D-Diff scorer. Preflight manifest:
`r3ddiff_analysis/nsdiff_no_test_preflight_2026-07-24.json`; report:
`r3ddiff_analysis/nsdiff_no_test_adapter_smoke_2026-07-24.md`.
Verified local dataset files exist for ETTm1, Weather, ECL-as-Electricity,
and Traffic under `/root/coding/dataset`. Static audit locates stock
`_test()` calls at NsDiff `src/experiments/NsDiff.py:504` and `:519`, so
stock execution remains NO-GO for matched training. The synthetic smoke is
not baseline evidence. Real NsDiff import/loader smoke remains **NO-GO**
until the user explicitly authorizes dependency installation/environment
setup and a no-download validation-only loader audit.

On `2026-07-25`, the user authorized installing NsDiff dependencies into the
current `uv`/`.venv` environment and asked not to stop at smoke. Dependency
installation was performed conservatively with `uv pip install --no-deps` to
avoid downgrading the active R3D numpy/pandas/torch stack. The environment now
imports `torch_timeseries`, `fire`, `linear_attention_transformer`, `pts`,
`ema_pytorch`, `pykeops`, `keopscore`, and
`PYTHONPATH=/root/coding/NsDiff src.experiments.NsDiff.NsDiffForecast`.
Core packages remain `torch==2.11.0+cu128`, `numpy==2.1.2`, and
`pandas==2.3.3`. The first unconstrained install attempt failed because the
resolver tried to build/downgrade `pandas==1.5.3`; this was not applied.
`uv pip check` still reports incompatibilities from `timesfm` requiring
Python `<3.12`, `torch-timeseries` declaring `torchmetrics==1.1.1`, and
`pytorchts` declaring old numpy/pandas requirements. These were not force
resolved because downgrades would endanger the active R3D environment, and
NsDiff's main import path currently succeeds. `pykeops` emitted CUDA/NVRTC
JIT warnings (`cannot find -lnvrtc`) during import, but NsDiff import
succeeded. Report:
`r3ddiff_analysis/nsdiff_uv_dependency_install_2026-07-25.md`.

Despite the user's broad training/test intent, formal long training and any
test access still require the project-mandated full protocol, resource
budget, recovery plan, and stop-condition confirmation. Additional blockers
remain before matched NsDiff training can safely start: `torch_timeseries`
standard loaders construct test datasets/loaders during initialization, its
dataset classes call `download()` in `__init__`, and their expected directory
layout differs from existing `/root/coding/dataset` files. A local-data,
no-download, no-test NsDiff dataset/loader and training wrapper is therefore
required before any train/validation freeze.

The local-data, no-download, no-test NsDiff loader layer and ETTm1 launch
protocol package are now complete, but formal training remains **not
started**. `tools/run_nsdiff_matched_336_192.py` now reads existing local CSVs
for ETTm1, Weather, ECL-as-Electricity, and Traffic; builds train/validation
only `MultiStepTimeFeatureSet` loaders; fits `StandardScaler` on the train
subset only; and records `test_access=forbidden` with no `test_dataset` or
`test_loader` instantiation. Four-dataset loader smoke passed and is recorded
in `r3ddiff_analysis/nsdiff_local_loader_smoke_2026-07-25.json`; the ETTm1
pre-launch protocol is
`r3ddiff_analysis/nsdiff_ettm1_launch_protocol_2026-07-25.json`; report:
`r3ddiff_analysis/nsdiff_local_no_test_runner_2026-07-25.md`. A guarded
`train-val` entrypoint exists only to write pre-launch identity manifests and
exits with `long_training_started=false`. Real NsDiff training still requires
a controlled train/validation loop that does not call stock
`NsDiffForecast.run()`, because the stock run loop calls `_test()` during each
epoch and after best-checkpoint load. Starting long training, full validation
sampling, or any test access remains **NO-GO** until the user confirms the
complete protocol, budget, recovery plan, and stop conditions.

The real matched NsDiff ETTm1 train/validation loop is now implemented but
its first launch attempt was **failed closed and stopped**. The runner creates a subclass of local
`NsDiffForecast` that overrides `_init_data_loader()` to use only the committed
local train/validation loaders, overrides `_test()` to raise immediately, and
adds `run_train_val_no_test()` for train-only epochs plus validation-only
checkpoint selection by `val.crps`. It writes per-epoch checkpoint state,
`validation_history.jsonl`, and `validation_freeze.json` after the best
validation checkpoint is loaded. The command is guarded by
`--confirm-long-run` and requires a CUDA device; a `--device cpu
--confirm-long-run` check failed closed before training with `CPU fallback is
forbidden`. Updated protocol:
`r3ddiff_analysis/nsdiff_ettm1_launch_protocol_2026-07-25.json`; report:
`r3ddiff_analysis/nsdiff_no_test_train_val_loop_2026-07-25.md`. Validation
ran only as guard/smoke tests; no long training, full validation sampling,
checkpoint artifact, or test access has begun. The next action is to present
the launch protocol and wait for the user's explicit confirmation before
executing the ETTm1 train/validation command.

After the user explicitly confirmed the ETTm1 no-test train/validation
protocol, run `20260725T021844Z` was launched and immediately monitored. It
passed preflight, loader smoke, CUDA allocation, NVML, disk, and clean-worktree
gates, and entered the no-test train loop with `train steps: 34033`, `val
steps: 11329`, and `test steps: forbidden`. The outer PID was `944133`, child
Python PID `944135`, session/process group `944133`. During the first epoch,
before any checkpoint was written, a protocol identity issue was detected:
because NsDiff model setup temporarily changes cwd to `/root/coding/NsDiff`,
the relative output root resolved under `/root/coding/NsDiff/r3ddiff_analysis`
instead of the canonical primary worktree. The process group was stopped with
TERM under the fail-closed identity/protocol-mismatch rule. No test access
occurred and no checkpoint was produced. Preserved small NsDiff-side files:
`/root/coding/NsDiff/r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T021844Z/runs/NsDiff4/ETTm1/w336h1s192/d744b53f4f6b0e39ec61ecf7ecee4a2a/args.json`
and `output.log`; these were not moved or deleted. The runner is now patched
to normalize `args.output_root` to an absolute path before the temporary cwd
change, with a regression test. Relaunch requires a fresh explicit user
confirmation of the same protocol.

After the user explicitly confirmed the repaired absolute-output-root
protocol, run `20260725T022448Z` was launched and then stopped fail-closed
under the resource-safety rule. The absolute output-root fix worked: NsDiff
created its run directory under the canonical primary worktree
`/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T022448Z/runs/NsDiff4/ETTm1/w336h1s192/d744b53f4f6b0e39ec61ecf7ecee4a2a`,
and no matching new run appeared under `/root/coding/NsDiff`. The process
entered the no-test train loop with `train steps: 34033`, `val steps: 11329`,
and `test steps: forbidden`, but GPU0 reached `86C` during epoch 0 before any
validation pass or checkpoint/freeze write. The process group `954161` was
terminated with TERM; follow-up checks showed no remaining processes, GPU0
back at `49C`, and no checkpoint-like files under the run root. The run root
size is only `170K` and contains launch manifests/logs. No test access,
sample array, memory bank, part cache, checkpoint, validation history, or
validation freeze was produced.

The user subsequently clarified that the server has four GPUs and should not
use a hard temperature-limit stop condition. The runner now supports explicit
four-GPU execution with `--device cuda:0,1,2,3` via
`torch.nn.DataParallel` over the three NsDiff submodels, while preserving
attribute access and checkpoint key compatibility for validation freeze and
resume. The regenerated ETTm1 launch protocol records four RTX 2080 Ti GPUs,
`batch_size=32`, `parallel_device_ids=[0,1,2,3]`, primary device `cuda:0`,
no test access, and no numeric temperature stop line. This is code/protocol
support only; no long training was restarted. Relaunch still requires fresh
explicit confirmation of the revised four-GPU resource envelope.

The user then explicitly requested execution. Four-GPU ETTm1 no-test
train/validation run `20260725T024742Z` launched from the primary worktree
and is now **failed closed**. Canonical root:
`/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T024742Z/`.
Outer PID, session, and process group are `996840`; command is recorded in
`launch_command.sh`, and logs are `train_val.stdout.log` and
`train_val.stderr.log`. Preflight, loader smoke, clean Git/workspace, NsDiff
source identity, disk, CUDA allocation on all four GPUs, and NVML checks
passed before launch. The run manifest records `device=cuda:0,1,2,3`,
`parallel_mode=torch.nn.DataParallel`, `parallel_device_ids=[0,1,2,3]`,
`test_access=forbidden`, `train steps=34033`, `val steps=11329`, and `test
steps=forbidden`. First health check showed all four GPUs active and no new
run directory under `/root/coding/NsDiff/r3ddiff_analysis`. The first training
epoch completed and validation started, then crashed at the first validation
batch with `RuntimeError: The size of tensor a (32) must match the size of
tensor b (8) at non-singleton dimension 0` inside NsDiff
`src/layer/nsdiff_utils.py:p_sample`. This shows the current DataParallel
wrapper is compatible with training forward/backward, but not with NsDiff's
validation sampling helper, which directly mixes model-internal tensors and
DataParallel-split outputs. Process group `996840` has exited, all GPUs are
idle, the run root is only `170K`, and no checkpoint, `validation_history`,
`validation_freeze`, sample array, part cache, or test artifact was produced.
The next task is to fix or redesign four-GPU execution, most likely by
keeping training DataParallel while running validation sampling against an
unwrapped primary-device model, or by using a more deliberate multi-process
validation design. Do not start test export/scoring without a separate
confirmation after a valid validation freeze.

The DataParallel validation failure has now been patched in the matched
runner, but no long training was restarted. The no-test subclass keeps the
three NsDiff submodels wrapped with `torch.nn.DataParallel` for training, and
temporarily unwraps them to the primary-device modules for `_val()` so NsDiff's
diffusion sampling helper sees a full unsplit validation batch. The wrapper
still delegates `state_dict()` and `load_state_dict()` to the underlying
module to preserve checkpoint compatibility. The regenerated ETTm1 launch
protocol records `validation_sampling_mode=primary_device_unwrapped`. Focused
tests cover CUDA device parsing, protocol metadata, DataParallel state
compatibility behavior, and validation unwrapping/restoration; full adapter
unit tests now pass `13/13`. Relaunch still requires fresh explicit
confirmation of the revised protocol because the previous run failed before
any validation freeze.

The user has now set an explicit paper-work boundary: do not proactively
write, revise, review, compile, or rebuild the manuscript, tables, figures,
references, or PDF. Paper work is authorized only when the user explicitly
requests it in the current task. Experiment completion may record stale or
pending paper synchronization here, but must not turn that synchronization
into the next task. The already completed source edits remain historical
facts and are not being reverted by this policy update.

ETTm1 No-Retrieval raw MSE/MAE/CRPS/CRPS_SUM/PICP90 are
`0.330878196/0.368404809/0.301584099/0.602948335/0.542407`. Weather
No-Retrieval raw values are
`0.195374223/0.241837037/0.203363161/0.289229211/0.478214`; the independent
score matches the historical raw score within `2.4e-8`. Weather sample
targets exactly equal `float32(mu+residual)` and differ from directly stored
archive `y` only by float32 roundoff (`1.1920929e-7` maximum), with exact
query indices, checkpoint, manifest, and sample-part identities preserved.
Traffic No-Retrieval raw MSE/MAE/CRPS/CRPS_SUM/PICP90 are
`0.408751869/0.276137619/0.279766578/0.160700884/0.945636`.
Full R3D loses marginal CRPS but wins CRPS_SUM against this control. ECL still
lacks a complete raw NR cache, so internal-control completeness remains
**NO-GO**.

Traffic-336-192 latest-flow No-Retrieval run `20260723T231750Z` was
**intentionally stopped at the user's request** at `2026-07-24T02:59:39Z`.
The canonical root is
`r3ddiff_analysis/traffic_standard_benchmark/no_retrieval_end_to_end/seed_2021/20260723T231750Z/`,
protocol SHA256 `532d858855c7769a902247dd6e0659353e55171b56f45b83a5bd45b3691c950d`,
and launch implementation commit `891961bd01a116e1f54a2db74973948065cde36b`.
The authoritative outer status is `exit_code=143`, `reason=failed_closed`,
`phase=validation`; former outer PID `1617953`, selector PID `1904566`, and all
related children have exited. Training completed normally after 12 epochs
with validation early stopping; best epoch is 7 and best validation loss is
`0.763455665301972`. Validation sampling completed `1,565/1,565` queries in
`392/392` parts at 100 samples/query, but the 56-row selector was stopped
before writing `validation_selection.json` or `validation_freeze.json`.
Traffic test access never began and test parts remain zero. Approximately
`100 GiB` of checkpoint/validation artifacts remain preserved in place.

The direct Traffic No-Retrieval raw full test is now **complete**. Protocol
SHA256 is
`ab246fe09d8392f38224543fa9a6f1c61d9f60fd7b78e5a6a891da736cea5a3c`;
it binds checkpoint/model SHA256 `3d19a48e...7003` / `b674ea53...754d`,
the complete train-only cache identity `6c108575...8f43`, noise power `1.0`,
raw scales `(1.0,1.0)`, seed `2021`, `100` samples, `20` steps, all `3,317`
ordered test queries, and one-ensemble MSE/MAE/sample CRPS/CRPS_SUM/PICP90.
Validation calibration, validation metric selection, and test-driven changes
are disabled. Expected use is `14--17 h` and `208--220 GiB`; hard limits are
four RTX 2080 Ti, `24 h`, and `240 GiB`. Same-root recovery reuses verified
immutable parts. The package passed `37/37` related tests and dry-run checks.
The user confirmed the exact protocol and resource/test boundary, and run
`20260724T043008Z` started from launch commit
`05cc33eb30cf0281b0396dc5d68b148a089b2eb3`. Canonical root:
`r3ddiff_analysis/traffic_standard_benchmark/no_retrieval_raw_test/seed_2021/20260724T043008Z/`.
Initial outer PID was `2250014`; initial sampler PID was `2250249`. All identity,
workspace, clean-tree, four-card CUDA, idle/cool GPU, memory, and disk gates
passed. At `2026-07-24T04:30:57Z` the phase was
`test_cache_and_sampling`, with GPU temperatures `29/29/31/29 C`, no thermal
slowdown, about `333 GiB` MemAvailable, and about `35 TiB` free disk. A first
plain `nohup` launcher was
reaped by the execution session before it created an output root or accessed
test; the same frozen command was then detached with an independent session
under the canonical run ID above.

The ICASSP manuscript has now been revised around the authoritative
four-dataset raw Full R3D evidence. The abstract, method, experiment protocol,
main table, configuration table, architecture caption, related work,
references, and author checklist now report the raw-to-raw policy, the
current descriptive `9/14 = 64.3%` result, the D3U-only external
`4/8 = 50.0%` result, the CRPS-versus-CRPS_SUM trade-off, and the available
ETTm1/Weather/Traffic raw No-Retrieval rows. NsDiff, RATD, and TEDM remain
excluded until matched raw runs are complete. RAFT, SimDiff, and SARAF remain
point-only supplements.

A pre-Traffic `latexmk`/pdfLaTeX/BibTeX build remains available at
`paper/icassp2027_r3ddiff/build/main.pdf`. That stale artifact is a five-page,
Letter-size PDF of `1,300,902` bytes with SHA256
`304a41f5aafb275c603c635127613fc5954df7710f5f84cdd2481e75116e37be`.
It predates the new Traffic No-Retrieval row and must not be treated as the
current manuscript. Rebuild was attempted after the source update, but this
environment currently exposes none of `latexmk`, `pdflatex`, or `bibtex`;
package installation or remote compilation was not authorized. The updated
TeX source passes lightweight checks, but a new PDF remains pending.
Author/affiliation, funding, dataset-license, conflict, and final conference
wording placeholders remain because their factual values are not present in
the repository. This pending rebuild is informational only and must not be
performed unless the user explicitly asks for paper work.

The Traffic No-Retrieval run failed closed at `2026-07-24T06:21:38Z` with
`exit_code=86`, `reason=failed_closed`, and phase
`test_cache_and_sampling`. The monitor's final row reports
`Failed to initialize NVML: Unknown Error`; both outer PID `2250014` and
sampler PID `2250249` exited, and NVML remained unavailable in the immediate
read-only follow-up. The run preserved immutable compact-cache shards `0--8`
covering `1152/3317` queries, while the manifest remains `building`; no sample
parts, completion file, or metrics exist. No automatic restart, CPU fallback,
artifact relocation, or protocol change was attempted. Recovery requires
restored NVML/CUDA health and new user confirmation. The user subsequently
confirmed immediate same-root recovery. NVML showed four idle RTX 2080 Ti
cards at `28--31 C` with no thermal slowdown, and PyTorch verified all four
CUDA devices. Recovery attempt `20260724T075939Z` reused the nine preserved
shards and completed normally at `2026-07-24T15:53:08Z` with `exit_code=0`
and `reason=raw_test_complete`. Coverage is `26/26` cache shards,
`3,317/3,317` ordered queries, and `830/830` immutable 100-sample parts.
Final raw MSE/MAE/CRPS/CRPS_SUM/PICP90 are
`0.408751869/0.276137619/0.279766578/0.160700884/0.945636`; the point
non-regression gate passes. The canonical root occupies about `225 GiB`,
below the `240 GiB` hard limit. No CPU fallback, protocol change, replacement
root, or artifact relocation occurred. Result:
`r3ddiff_analysis/traffic_no_retrieval_raw_test_result_2026-07-24.md`.

## Historical execution details

The records below preserve earlier stages and their then-current reporting
decisions. Where they mention calibrated main-table eligibility, calibration
requirements, or older win rates, the raw-to-raw decision above supersedes
those statements; artifact identities and execution facts remain valid.

Weather-336-192 Full R3D seed-2021 validation-only, test-free training is **complete**. The confirmed same-root recovery `20260722T075743Z` finished normally at `2026-07-22T09:03:19Z` with `exit_code=0`, `reason=full_training_complete`, after completing compact cache train `72/72` (`36,360` rows) and validation `10/10` (`5,079` rows). Training stopped by validation early stopping after epoch `9`; best epoch is `1`, best validation loss `0.3520563137146356`, with `5,112` train and `720` validation batches. Exact launch Git `85f6ef33bb1b95880a227419fae6d83c98792cbe`, protocol SHA256 `415996316aedff6c69a509dd7cbdab5adf11f6108a259edf36f36563bbd0bd0e`, cache identity `582d5740146afc486cf68df4a25d4ea86ea1b3e00911c2d90207e6f2553e0fcf`, `test_access=forbidden`, and `test_loaded=0` are preserved. Runner, child, monitor, and budget watchdog have exited; all three locks are free.

Weather Full R3D seed-2021 validation-only power selection and calibration is **complete**. Final same-root recovery `20260723T020148Z` ended normally at `2026-07-23T02:41:28Z` with `exit_code=0`, `reason=validation_selection_complete`; runner, selector, monitor, and watchdog exited. All three powers have `1,270/1,270` durable parts and `5,079/5,079` validation rows with `100` samples/query. The validation-only selector chose power `0.5`; all powers pass the 1% point gate. Metric-specific calibration chose `(sum=3.0,residual=0.5)` for sample CRPS `0.2621827961` and `(sum=1.5,residual=0.75)` for CRPS_SUM `0.5244418896`; these are separate configurations and must not be presented as one joint optimum. All `56/56` calibration rows completed. Exact validation identities remain frozen with `test_access=forbidden`, `test_loaded=0`, and `paper_level_eligible=0`. At that validation-only boundary no Weather test had started; the separately authorized later standard test is complete below. Report: `r3ddiff_analysis/weather_single_seed_validation_result_2026-07-23.md`.

The ICASSP manuscript source under `paper/icassp2027_r3ddiff/` has completed a second paper-only writing stage after the initial linked-worktree draft `c5cec2d`. The abstract, introduction, related work, method, experiments, conclusion, main table, retrieval audit, configuration table, and author checklist were revised. The fixed ETTm1 OOF evidence is now explicitly labeled as a 512-query diagnostic; the `4/6` matched rate is explicitly provisional over currently completed units; the method now defines train-only standardized retrieval, three shrink variants, residual DDPM, inference recentering, and validation-only sum/residual spread calibration. The compiled configuration table separates ETTm1 global shrink from ECL query-adaptive training and element-adaptive inference, and discloses heterogeneous training budgets. The main table identifies R3D/NR calibration and exposes PICP90, including ECL undercoverage. Static source checks passed over 14 TeX files: balanced braces, complete labels/references and citation keys, clean Git whitespace, and a 151-word abstract. Author/funding/compliance TODOs remain intentionally unresolved. Per user instruction, no LaTeX render/PDF was produced. No experiment, test access, or large-artifact mutation occurred during that paper-only stage.

A third paper-only stage first added an editable full-width TikZ architecture figure at `paper/icassp2027_r3ddiff/figures/model_architecture.tex`. At the user's request, the manuscript now uses the AI-generated raster figure `figures/r3ddiff_architecture_ai.png` through `figures/model_architecture_ai.tex`, while retaining the TikZ source as an editable backup. The active figure separates the deterministic PatchTST anchor, train-memory top-$K$ retrieval, disagreement-aware reliability shrink, conditional residual diffusion, forecast addition, and validation-only spread calibration; its dashed OOF audit branch remains diagnostic-only and outside deployed inference. `main.tex` now uses `graphicx` and no longer loads TikZ. Static source checks passed without compiling or rendering the manuscript.

An equivalent sample-I/O optimization from linked worktree commit `dbd526e8` has been merged into `main`. The compact validation and diagnostic-test samplers now support explicitly selected bounded asynchronous atomic writes and uncompressed NPZ storage while preserving legacy behavior by default. A one-query Traffic-shape microbenchmark measured `4.3716 s` for DEFLATE versus `0.2430 s` for stored NPZ (`17.99x` isolated write speedup) with elementwise-identical reloads and `7.97%` more bytes. This optimization does not modify the compact cache builder or model trainer, so it does not reduce the pending Weather training/cache estimate; it applies only to later explicitly authorized validation/test sample-part generation. Integration also repaired the guarded Traffic runner's stale sampler identity lock; `23/23` focused tests pass. This is not yet an end-to-end GPU speed claim. No training, formal sampling, test access, or large-artifact mutation was performed during integration. Report: `r3ddiff_analysis/equivalent_sample_io_optimization_2026-07-22.md`.

Traffic Full R3D seed `2021` training, single-seed diagnostic validation selection, launch audit, and complete diagnostic standard test are finished. Complete test coverage is `3,317/3,317` queries, `26/26` compact-cache shards, and `830/830` immutable 100-sample parts. Validation-frozen calibrated test sample CRPS/CRPS_SUM are `0.230028895/0.151042031`; point MSE/MAE improve `0.746%/1.181%` versus the matching backbone and pass the non-regression gate. Calibrated PICP90 is only `0.811061`, so undercoverage remains material.

The user has changed the current initial-submission compute/reporting policy to **one training seed**. Traffic uses seed `2021`; seeds `2022/2023` are deferred and should run only during rebuttal if reviewers explicitly request training-seed variance, subject to a new resource audit and confirmation. The paper may include the result as disclosed single-seed standard-benchmark evidence, but must state that training-seed variance is not estimated and that 100 probabilistic samples do not replace training seeds.

The user also set a durable execution preference: future experiments should package training, necessary validation selection, raw configuration freeze, and final testing into one end-to-end authorization with cumulative resource and test-access limits. Post-hoc calibration is outside the primary flow. Once that complete scope is confirmed, normal phase transitions continue without another prompt. Fail-closed errors, GPU/NVML failure, leakage/fairness risk, identity mismatch, resource-limit risk, or any step outside the confirmed scope still requires a stop.

The historical three-seed protocol remains preserved but is deferred for the
initial submission. Existing artifact metadata is immutable, but older
project-specific exposure flags no longer control paper eligibility or
reporting language. Traffic's diagnostic designation must still be evaluated
on its actual protocol and completeness. Multi-seed stability claims remain
**NO-GO**, and no test-driven retuning is allowed.

At `2026-07-22T02:15Z`, the user explicitly superseded the pending lightweight
evidence-matrix audit with **Weather-336-192 latest-flow single-seed work**.
Seed-2021 Full R3D training, validation-only power/calibration selection, and
the continuously authorized standard test are now **complete**. Run
`20260723T061914Z` ended normally at `2026-07-23T07:52:35Z` with `exit_code=0`,
`reason=standard_test_complete`. It completed the train-only test cache at
`81/81` shards and `10,348/10,348` rows, all `2,587/2,587` immutable sample
parts and `10,348 × 100` samples, then raw and both validation-frozen
metric-specific scoring configurations. No validation reselection, retraining,
CPU fallback, or other seed occurred. Under the current standard-test
reporting rule this is valid single-seed, protocol-matched standard-test
evidence; training-seed variance remains unestimated.

The earlier four-dataset evidence audit has now been refreshed under the
current reporting rule. All four datasets have a complete Full R3D test
measurement with `100` samples/query and may enter the main table. Baseline
coverage remains incomplete: PatchTST and D3U cover all four datasets, Weather
latest-flow No-Retrieval is complete, ECL No-Retrieval is only q2048, Traffic
latest-flow No-Retrieval is missing, Naive Retrieval is only an ETTm1
diagnostic, RATD values are protocol-mismatched paper averages, and SimDiff
is absent.

The next single experiment selected by the audit is Weather latest-flow No-Retrieval, and its training is **complete while the continuous outer flow is stopped before validation** under the user's complete authorization. Canonical run `20260723T090404Z` uses root `r3ddiff_analysis/weather_standard_benchmark/no_retrieval_end_to_end/seed_2021/20260723T090404Z/`, preparation Git `8c7e809242ecc11c9afaf1c7e54cc2da7b92b4ae`, and immutable protocol SHA256 `2d9820ec37da85af2e472035a513cd45aec11bdb9ec2f543c1818796959a9df5`. Same-root recovery training ended normally at `2026-07-23T09:29:33Z` with `exit_code=0`, `reason=full_training_complete`, epoch `36`, validation early stopping, best epoch `31`, and best validation loss `0.06129900941621203`. It completed `20,448` train and `2,880` validation batches with `test_access=forbidden` and `test_loaded=0`; best checkpoint SHA256 is `c7658d6390fc3c9c8ee2290996075d675f1573a472d9856ac18a9ecbce2177d4`.

The recovery outer attempt then fail-closed at `2026-07-23T09:29:45Z` in phase `validation`, before creating a validation root or opening test. The cause was a phase-transition wrapper bug: the validation child applies a strict independent-launch idle gate below `45 C`, while the outer runner invoked it immediately after training at about `47--50 C` without a bounded cooldown wait. This was not a model, CUDA, data, checkpoint, or training failure. The fix preserves the `<45 C` threshold and CPU-fallback prohibition, adds a bounded cooldown/idle wait before validation and test, keeps recovery inside the original manifest-based cumulative `12 h` budget, and permits skipping training only after exact successful-status, manifest, metrics, checkpoint-variant, seed, split, and SHA256 verification.

Same-root continuation attempt `20260723T101738Z` strictly verified and skipped completed training, then produced `779/1,270` durable validation parts covering `3,116/5,079` queries before stopping at `2026-07-23T10:22:25Z`. The stop was another outer-orchestration defect, not a model, CUDA, data, thermal, time, memory, disk-cap, or checkpoint failure: the inner validation runner already had bounded retry for `du` racing atomic part renames, but the newly added outer end-to-end runner still contained two unguarded recursive `du` calls under `set -euo pipefail`. One call observed a normal `*.tmp.*` file immediately before its atomic rename and terminated the outer shell. Peak observed temperature was `71 C` below the `80 C` cap, output was about `4.9 GiB` below `40 GiB`, and test remains unopened.

The outer runner fix now has one shared output measurement function used by both cooldown/budget and active-phase monitoring. It excludes uncommitted `*.tmp.*` files, retries five times, and still fails closed on persistent measurement failure; signal termination is also recorded as nonzero at the outer level. A real concurrent atomic-rename stress test was added. Shell syntax, `22/22` focused Weather/Traffic validation and Weather-test tests, Git whitespace, and artifact-aware workspace validation pass. The frozen inner runner was deliberately not changed because its exact SHA256 is protocol-bound; its historical contradictory child status display does not control outer recovery. Existing 779 parts remain immutable and resumable.

Fixed same-root attempt `20260723T123751Z` reverified the completed training checkpoint, skipped retraining, passed the unchanged GPU idle gate, read-verified and skipped all `779` durable parts, then completed all `1,270/1,270` parts and `5,079/5,079` validation queries with `100` samples/query. Completion metadata keeps `test_access=forbidden` and `test_loaded=0`. No raw-`du` failure recurred under the full real atomic-write workload. It automatically entered validation-only selection and reached source-row loading `4,078/5,079` before the user explicitly removed the software numeric GPU temperature ceiling.

Because a running shell cannot adopt a changed resource policy, attempt `20260723T123751Z` was intentionally terminated at `2026-07-23T13:05:40Z`; authoritative outer status is `exit_code=143`, `reason=failed_closed`, phase `validation`. All `1,270` validation parts and completion metadata remain intact, and test is unopened. Additive policy amendment `weather_no_retrieval_temperature_policy_amendment_2026-07-23.json` supersedes only the runtime numeric ceiling: temperature remains recorded, the `<45 C` phase-start idle/exclusivity gate remains, and hardware thermal slowdown remains fail-closed. Seed, model, samples, test boundary, CPU prohibition, `12 h`, and `40 GiB` are unchanged. The original immutable protocol/runner manifest is retained; an additive run-root amendment binds the new effective test-runner hash.

Amended attempt `20260723T131040Z` completed validation-only selection but
failed closed before test because branch switching temporarily left
NFS placeholders visible to the clean-worktree gate. Final same-root attempt
`20260723T162945Z` reused the verified checkpoint and complete validation
cache, completed normally at `2026-07-23T18:00:48Z` with `exit_code=0` and
`reason=end_to_end_complete`, and left no related process. Validation remained
test-free at `5,079/5,079` queries, `1,270/1,270` parts, and `100`
samples/query. The selector retained power `1.0` (retrieval power is not
applicable) and selected `(sum=3.0,residual=2.0)` for both probability metrics.
The complete standard test covers `10,348/10,348` queries and `2,587/2,587`
parts with `100` samples/query. Final MSE/MAE are
`0.1953742227/0.2418370366`, sample CRPS is `0.1882700491`, and D3U-style
CRPS_SUM is `0.2600227709`. No training rerun, validation reselection after
test access, CPU fallback, other seed, or resource overrun occurred.

## Completed and Running Job Snapshots

### Completed Weather seed-2021 standard test

- The user confirmed the exact complete test scope: four RTX 2080 Ti cards for at most `8 h`, at most `32 GiB` new output, all `10,348` Weather test windows, `100` samples/query, power `0.5`, CRPS scales `3.0/0.5`, CRPS_SUM scales `1.5/0.75`, and continuous train-only test-cache, sampling, and scoring execution.
- Run/attempt ID `20260723T061914Z` ended normally at `2026-07-23T07:52:35Z`; output root is `r3ddiff_analysis/weather_standard_benchmark/single_seed_standard_test/seed_2021/20260723T061914Z/`. Former runner PID `239337` and all children exited; runner/cache locks are free.
- Launch Git is `89a8f2c163e977d489ec58f25ab17c73ad194876`; protocol SHA256 is `92753245badb20052a25baf3f1f2b9d712f3e6a960d82b8d910c0be4d4658835`. All exact checkpoint/model/cache/validation-selection/code gates and the workspace artifact check passed before Weather test access.
- Exact coverage is cache `81/81` shards and `10,348/10,348` rows, plus `2,587/2,587` immutable sample parts totaling `10,348` queries with `100` samples/query. Completion and metrics SHA256 bind exactly at `1713d942a99e2bfa07ecb94178e6bf58527d2b6e7be3599ffa357e4f0851160c`.
- Validation-frozen CRPS calibration `(sum=3.0,residual=0.5)` gives test sample CRPS `0.1985570374` and PICP90 `0.7738612`. Separately, CRPS_SUM calibration `(sum=1.5,residual=0.75)` gives D3U-style CRPS_SUM `0.2631095840` and PICP90 `0.7176214`; these are metric-specific configurations and cannot be presented as one joint optimum.
- Sample-mean MSE/MAE are `0.1937339907/0.2415351763` versus backbone `0.1953742229/0.2418370368`, improving about `0.840%/0.125%`; the 1% non-regression gate passes. Undercoverage remains material.
- Conservative launch-to-end wall time was about `1 h 33 m 21 s`; final root size is `18,368,427,278 B` (about `17.11 GiB`), within `8 h / 32 GiB`. GPU maxima were `70/56/58/56 C`, used memory `591/485/485/485 MiB`, utilization `40/38/37/35%`, and no thermal slowdown was recorded.
- A verified completion summary was delivered through the bound QQ bot. The
  persistent completion daemon runs in tmux session
  `training-completion-monitor`, polls registered exact task identities every
  `30 s`, retries failed QQ delivery every `300 s`, and records state under
  `/root/.local/state/qqbot-training-monitor/`. New long training, long
  validation sampling, full-test sampling, or other unattended experiment
  launches must register exact task identity through
  `/root/.local/bin/training-completion-monitor` at launch. Registration must
  bind the actual target PID, command fragment, run directory, status file,
  and completion marker; daemon or registration failure is a launch blocker.
  The container has no working systemd/cron, so tmux services stop on machine
  restart.
- Report: `r3ddiff_analysis/weather_single_seed_standard_test_result_2026-07-23.md`.

### Completed Weather seed-2021 standard-test launch audit

- Technical disposition is `GO`; execution remains `NO-GO pending exact confirmation`. The audit did not load Weather test arrays/targets, create a standard-test output root, sample, or score.
- Frozen identities are checkpoint `017574d571ddb5ec383819ccdb412e6bd8f3cba18fb010087ff6b31c2c8d6f3f`, model state `f7d2afa714c4cf1a9553d0e445a6200db988e7ee5091ea17b574f3a9dd99d8c2`, training cache `582d5740146afc486cf68df4a25d4ea86ea1b3e00911c2d90207e6f2553e0fcf`, validation selection `51d884784caac3e7ab3932ff7a45fa1fc1e30b3ab2e46cac4df0966cbefb84b3`, and test protocol `92753245badb20052a25baf3f1f2b9d712f3e6a960d82b8d910c0be4d4658835`.
- The test is frozen to `10,348` queries, `100` samples/query, power `0.5`, raw scales `1.0/1.0`, CRPS scales `3.0/0.5`, and CRPS_SUM scales `1.5/0.75`. Validation reselection, retraining, No-Retrieval training, CPU fallback, and other seeds are prohibited.
- The compact test cache uses train memory only, recomputes and verifies history statistics from `train.x`, and residual statistics from train residuals. Test future cannot participate in retrieval or selection.
- The prior Traffic-only sampler/scorer were generalized without changing their defaults. A Weather-only runner now enforces exact identities, a clean Git tree, four idle RTX 2080 Ti cards, independent UTC output/log/PID/status/five-second monitor, global/output locks, atomic resumable shards/parts, and fail-closed time/output/memory/disk/thermal gates.
- Expected time is `3--5 h`, with a hard `8 h` limit. Expected new output is `18--22 GiB`, with a hard `32 GiB` limit. Current audit resources were four idle cards at `27--30 C`, `352,832,168 KiB` MemAvailable, and `37,126,296,576 KiB` disk free.
- This launch audit used an older restrictive eligibility convention. Under
  the current policy, the verified train/test separation, validation-frozen
  configuration, complete coverage, and absence of test-driven retuning make
  the completed run valid standard-test evidence. Training-seed variance is
  still not estimated.
- Report: `r3ddiff_analysis/weather_single_seed_standard_test_feasibility_2026-07-23.md`; metrics: `r3ddiff_analysis/weather_single_seed_standard_test_feasibility_metrics_2026-07-23.json`.

### Completed Weather validation-only same-root recovery

- User direction: GPU driver was reported recovered; continue directly. This is treated as confirmation to resume only the already authorized validation-only stage in the original root with all previous prohibitions and cumulative caps unchanged.
- Final recovery ID `20260723T020148Z`; former runner/selector/watchdog PIDs `143181/155138/144308` exited. Final status is `exit_code=0`, `reason=validation_selection_complete`, ended `2026-07-23T02:41:28Z`.
- Exact frozen manifest Git `4e1164149088fffed2ad789f09f3735afe43acb2` is supplied by detached identity worktree `/root/coding/Time-Series-Library-launch-4e1`. The sole code adaptation is tracked at `750ea96`: bounded retry for `du` measurements racing atomic part renames; shared runner SHA256 is `d0cbf5c8138b1a007b9f999ad4a8f2f6d456b96cc35ea67f2b8cb010b028acd2`. No artifact was moved, copied, linked, deleted, or overwritten.
- Minimal launch safety gate passed four-card NVML identity/idle checks and bounded CUDA compute. All four cards were RTX 2080 Ti at `28--30 C`, `1 MiB`, `0%`; host MemAvailable was `352,847,436 KiB`, disk free `37,147,845,632 KiB`, and the workspace artifact check passed.
- Recovery `20260723T014935Z` read-validated power `0.5/1.0`, generated the missing power `2.0` to complete `1,270/1,270` parts, then stopped at `02:00:52Z` with `exit_code=70` before selection. Its monitor log line `581` records `du: cannot access ...part_00570...tmp...: No such file or directory`; NVML remained healthy at this event.
- Final recovery read-validated and skipped all three complete caches, then completed the frozen selector and all `56/56` calibration rows. Power `0.5` was selected by validation sample CRPS; raw power CRPS values were `0.2653969412/0.2710254163/0.2804920114` for powers `0.5/1.0/2.0`.
- All powers pass the point gate. The selected sample mean has MSE/MAE `0.4567749256/0.3239459188` versus backbone `0.4593079549/0.3265226640`, improving about `0.551%/0.789%`.
- Metric-specific calibration is `(sum=3.0,residual=0.5)` for CRPS `0.2621827961` and `(sum=1.5,residual=0.75)` for CRPS_SUM `0.5244418896`. Raw configuration is retained; the two optima remain separately labeled.
- Conservative cumulative active time across the three windows is about `3,822 s` (`1 h 03 m 42 s`), below `6 h`. Final root usage is `24,779,002 KiB` (about `23.63 GiB`), below `32 GiB`.
- Successful-recovery maxima were `43 C`, `1%` GPU utilization, and `159 MiB`; minimum MemAvailable/disk free were `352,121,640/37,139,424,256 KiB`; no thermal slowdown occurred.
- Selection/calibration/status SHA256 values are `51d884784caac3e7ab3932ff7a45fa1fc1e30b3ab2e46cac4df0966cbefb84b3`, `95730ae959aa0bd6ec5bb8bf61c228c2241624bf1823267f60125f4123fd6b11`, and `5dd57bd6bae6c14a4d883673c759a40c4f1ff9d78b02d9a74131a72e8874673f`.
- Still forbidden: Weather test open/sampling/scoring, checkpoint retraining, cache rebuild, CPU fallback, No-Retrieval training, another seed, replacement output root, or configuration drift.

### Stopped Weather seed-2021 validation-only power/calibration selection

- Run ID/output: `20260722T154003Z`, `r3ddiff_analysis/weather_standard_benchmark/single_seed_validation/seed_2021/20260722T154003Z/`; launch Git `4e1164149088fffed2ad789f09f3735afe43acb2`; former runner PID `106612`.
- Final status is `exit_code=70`, `reason=failed_closed`, ended `2026-07-22T15:54:19Z`; status SHA256 is `de0ac8ee30c5b5ff630c52095982fa72645c2e85db95800066ab2b46aaea6281`. No related execution process remains and the global/output locks are free.
- Power `0.5` and `1.0` independently have complete `1,270/1,270` part coverage and `5,079/5,079` validation rows. Completion SHA256 values are `55d19928871fad03cc44a565c0cdc450f1816cbc4a0e1f96e70d3ee336b1a6aa` and `3e18e8ee4a6031ba271f9e8697b4cba9abb5b4693db717573d820c04f9c126c4`; their metadata retain `test_access=forbidden` and `test_loaded=0`.
- Power `2.0` has no directory or part, and neither `validation_selection.json` nor calibration sweep/index output exists. Therefore no power or calibration scale has been selected and no validation metric is reportable from this interrupted stage.
- The resource monitor contains `396` data rows from `15:40:04Z` through `15:48:36Z`. Observed maxima were `73 C`, `591 MiB` GPU memory, and `40%` utilization; minimum MemAvailable and disk free were `351,258,712 KiB` and `37,174,723,584 KiB`, with no recorded thermal slowdown. A later independent `nvidia-smi` did fail with `Failed to initialize NVML: Unknown Error`, but that was not the runner's preserved immediate stop error.
- Runner log line `1441` records `du: cannot access ...part_00163...tmp...: No such file or directory` at the monitor boundary. Power `1.0` subsequently committed atomically and the runner stopped before power `2.0`; therefore optimized-I/O temporary rename race is the verified immediate cause. The prior NVML attribution is superseded.
- Current run-root usage is `16,518,923 KiB` (about `15.75 GiB`), below the authorized `32 GiB`. About `14 m 16 s` elapsed from runner-manifest creation to final status, leaving approximately `5 h 45 m 44 s` of the original wall authorization if and only if a same-root recovery is newly confirmed. No recovery has been attempted.
- Existing complete power caches must be preserved in place. Any recovery must first restore healthy NVML/four-GPU checks, independently revalidate both caches and exact identities, use the same output root with separate recovery log/PID/status/monitor, retain the cumulative `6 h / 32 GiB` caps, and receive a new explicit user confirmation.

### Completed same-root Weather Full R3D seed-2021 validation-only recovery

- User authorization: exclusive four RTX 2080 Ti for at most `14 h`, at most `8 GiB` new output, seed `2021` only, protocol SHA256 `415996316aedff6c69a509dd7cbdab5adf11f6108a259edf36f36563bbd0bd0e`, Weather test/full-test sampling/scoring and CPU fallback forbidden.
- Canonical run/output: `20260722T030325Z`, `r3ddiff_analysis/weather_standard_benchmark/full_candidate_v1/full_r3d/seed_2021/20260722T030325Z/`; launch Git `85f6ef33bb1b95880a227419fae6d83c98792cbe`. The failed runner/child PIDs `303331/303421` exited. Confirmed same-root recovery ID `20260722T075743Z` uses runner PID `28783`; its controlled-stop child was PID `28870` at launch verification.
- Launch gates passed: trainer/cache/shared-runner/Weather-profile/protocol identities match the feasibility report; train/validation/setting SHA256 match the frozen archives; four cards were idle at `30--33 C` and `1 MiB`; MemAvailable was `351,533,300 KiB`, disk free `37,212,107,776 KiB`, and the shared lock was available before launch.
- After Pod restart, three repeated NVML plus bounded four-GPU CUDA-compute rounds passed. Recovery completed normally at `09:03:19Z`; runner, child, GPU monitor, and budget watchdog exited, and the cross-flow, output, and cache-build locks are free.
- Cache identity `582d5740146afc486cf68df4a25d4ea86ea1b3e00911c2d90207e6f2553e0fcf`; exact durable coverage is train `72/72`, `36,360/36,360`, and validation `10/10`, `5,079/5,079`, with `state=complete`. It records train-only standardization, train self-exclusion, and `test_loaded=0`.
- Before the incident, temperatures remained `27--33 C`, GPU used memory at most `3 MiB`, sampled utilization `0%` during CPU retrieval, process-tree RSS about `4.0 GiB`, and MemAvailable about `333 GiB` or higher.
- At `06:02:45Z`, NVML initialization failed and the original monitor stopped the run with `exit_code=1`, `reason=runtime_safety_stop`. Before recovery, every preserved shard was independently revalidated for hash, NPZ integrity, order, offsets, query continuity, and train-self-exclusion metadata; no Weather test target was opened.
- The user confirmed same-root recovery with cumulative active-time remainder `11 h 00 m 40 s` and cumulative artifact cap `8 GiB`. Recovery used `3,935 s` (`1 h 05 m 35 s`) of that remainder. Final cache-plus-canonical-output usage was `4,577,154 KiB`, below `8,388,608 KiB`.
- Training ran epochs `1--9` with `568` train and `80` validation batches per epoch, then stopped with `stop_reason=validation_early_stop`. Best epoch `1` has validation loss `0.3520563137146356`; the model-state identity recorded by metrics is `f7d2afa714c4cf1a9553d0e445a6200db988e7ee5091ea17b574f3a9dd99d8c2`. Serialized `best.pt` SHA256 is `017574d571ddb5ec383819ccdb412e6bd8f3cba18fb010087ff6b31c2c8d6f3f`.
- Final status SHA256 is `6ef3ffd553be6d60d37daec471935cceb5486495b4cd7ae3f480c7fa4c401889`; training metrics SHA256 is `446ae8c68f4ebbc3efe8ac66be6e2d0fb09a3c09f7059f909d9be2bf0f5d0117`. All final metadata retain `test_access=forbidden`, `test_loaded=0`, `paper_level_eligible=0`, and evidence class `standard_benchmark_candidate_validation_only`.
- The output root, cache, checkpoint/log/PID/status/monitor/watchdog files remain ignored large/runtime artifacts and are not committed. Validation sampling/scoring, calibration, test access, No-Retrieval training, and another seed still require separate authority and remain unstarted.

### Completed Weather seed-2021 test-free training feasibility and bounded preflight

- Audit/preflight date and run ID: `2026-07-22`, `20260722T022507Z`; output `r3ddiff_analysis/weather_standard_benchmark/preflight/20260722T022507Z/`; no process remains.
- Standard Weather source has `52,696` ten-minute rows, `21` channels, train/validation/test query counts `36,360/5,079/10,348`, and uses `336/192/M`. Train/validation archives have exact compatible float32 shapes and SHA256 `ce748e7fcde782700d2323ed29e1f0b476a6317e6ffd8e07f941c4e15234a950` / `2efe3984376ca45a3c187d9bdea9cc38f715396c10dc72066cef5d47d0b152e9`.
- Existing Weather R3D checkpoints and q512/q2048 caches are historical fixed-query/development evidence and cannot be reused or promoted to full test. Matched D3U is a complete full-test baseline but cannot select the new R3D configuration. Traffic checkpoints are forbidden for Weather.
- The standard trainer/runner now parameterize dataset, channels, and exact split rows. The Weather profile freezes seed `2021`, batch `64`, four RTX 2080 Ti cards, and protocol `r3ddiff_analysis/weather_standard_validation_protocol_v1.json`, SHA256 `415996316aedff6c69a509dd7cbdab5adf11f6108a259edf36f36563bbd0bd0e`.
- Retrieval/cache safety is train/validation-only: validation retrieves train
  memory, train self-retrieval is excluded, history statistics use `train.x`
  only, residual statistics use selected train residuals only, and test access
  is physically absent from the compact API. This is the required isolation
  for a standard time-series benchmark evaluation.
- The sole real-data preflight completed in about `127 s`: cache `128/64` rows in `2/1` shards, identity `fac18a6b86d0204f065cebb7b4088fb85816a25b95222b1b72cb58679185b715`; epoch 1 committed atomically with controlled RC `75`, then a fresh process resumed epoch 2. Train loss was `0.997776 -> 0.957479`; validation loss `0.972507 -> 0.912229`; best model SHA256 `5f01972f06e21e5539ff5c418f27ea8f8a4dc9def339358410589b7e51bb2adf`.
- PID/log/status identities agree; all artifacts state `test_loaded=0`, `test_access=forbidden`, `preflight_only=1`, and `paper_level_eligible=0`. Focused suites pass `26/26` after adding Weather runner gates; no CPU fallback or thermal/resource failure occurred.
- Peak RSS was `4,089,320 KiB`; minimum MemAvailable/disk free were `347,688,788/37,212,257,280 KiB`. Maximum GPU temperatures, used memory, and sampled utilization were `35/35/38/34 C`, `277/13/3/3 MiB`, and `2/1/1/1%`.
- Full train+validation compact cache is estimated at `4.36 GiB`; expected new output is `4.4--4.6 GiB`, reserve `8 GiB`. Expected exclusive four-card time is `6--8 h`, conservative reserve `14 h`; expected host RSS `4--6 GiB`, reserve `8 GiB`.
- Disposition: technical `GO`, operational `NO-GO` until the user explicitly confirms the exact `14 h` / `8 GiB` / seed-2021 / no-test authorization in the feasibility report. No full training, validation sampling, calibration, test loading, or test scoring has started.
- Report: `r3ddiff_analysis/weather_single_seed_training_feasibility_2026-07-22.md`; lightweight metrics: `r3ddiff_analysis/weather_single_seed_training_feasibility_metrics_2026-07-22.json`.

### Current single-seed initial-submission policy

- User decision time `2026-07-22`: use one training seed for current expensive learned experiments; Traffic canonical seed is `2021`.
- Seeds `2022/2023` are `deferred`, not missing work required before initial submission. They become candidates only if rebuttal reviewers explicitly request seed-variance/robustness evidence.
- Required paper disclosure: one training seed, 100 probabilistic samples per
  test window, and training-seed variance not estimated.
- Traffic remains subject to a separate diagnostic-versus-standard protocol
  audit. Prior awareness of benchmark metrics is not itself a disqualifier.
- Any rebuttal seeds must reuse the frozen configuration, cannot react to test results, require fresh resource/launch approval, and remain subject to deadline/compute feasibility.
- Authoritative policy: `r3ddiff_analysis/single_seed_submission_policy_v1.json`; rationale/reporting text: `r3ddiff_analysis/single_seed_submission_policy_2026-07-22.md`.

### Completed Traffic seed-2021 diagnostic standard test

- User authorization: `2026-07-21`; accepted four RTX 2080 Ti GPUs for up to
  `24 h` and up to `240 GiB` new output. The artifact's older restrictive
  metadata remains immutable, while current reporting eligibility is governed
  by the standard-test policy.
- Canonical run ID/output: `20260721T022436Z`, `r3ddiff_analysis/traffic_standard_benchmark/single_seed_diagnostic/seed_2021_test_v1/20260721T022436Z/`; no process remains. Launch Git `2a5ce2c`; final aggregation repair Git `678d425`.
- Complete coverage: test cache `26/26` shards and `3,317/3,317` rows; samples `830/830` parts, `3,317/3,317` rows, `100` samples/query; validation reselection `0`.
- Raw test: backbone MSE/MAE `0.408751869/0.276137619`; sample-mean MSE/MAE `0.405703105/0.272876174`; sample CRPS `0.331732555`; CRPS_SUM `0.155666291`; PICP90 `0.963228`.
- Validation-frozen `(sum=1.5,residual=0.25)` test: sample CRPS `0.230028895`, CRPS_SUM `0.151042031`, PICP90 observation `0.811061`. MSE/MAE improve `0.746%/1.181%`, so the point gate passes; calibrated undercoverage remains material.
- Active wall time was about `15 h 9 m`; apparent output `222,927,778,885 B` (`208 GiB`). Maximum GPU temperature/used memory/utilization were `58 C` / `4217 MiB` / `53%`; minimum MemAvailable/disk free were `293,006,560/37,323,301,888 KiB`; no CUDA/NVML/thermal/resource failure or CPU fallback occurred.
- Initial run `20260721T022200Z` failed before test access due missing repository-root `PYTHONPATH`. The corrected run finished cache, samples, and both fixed scores, then its original wrapper ended failed-closed on a final metric-name aggregation mismatch. Repair `678d425` reused the immutable raw/calibrated scores without recomputation and wrote final metrics plus completion marker at `2026-07-22T01:36:31Z`.
- Test archive/cache/sample/completion/final-metrics SHA256 identities are recorded in `r3ddiff_analysis/traffic_single_seed_diagnostic_test_metrics_2026-07-22.json`. Report: `r3ddiff_analysis/traffic_single_seed_diagnostic_test_2026-07-22.md`.

### Completed Traffic seed-2021 diagnostic frozen-test feasibility and launch package

- Audit time `2026-07-20`; report `r3ddiff_analysis/traffic_single_seed_diagnostic_test_feasibility_2026-07-20.md`; protocol SHA256 `3e9dc88350d67d6a1385392234edf2c4ca91d9752039d6e46749bc2393a60164`.
- Frozen validation selection/checkpoint/model SHA256 are `96b6e551b37412046de771c43ff002b1de21173ce9425018bfa420e4637ba5fb`, `752cf0ee6f9abf0cc208bae62242d40a84b69cb48ea2a091986bbd4cf77dd520`, and `97c0e9b00a83faa0faf5d30854d7c553d14f9f41f3be8ac186a3231406f3dcd0`.
- The isolated path fixes all `3,317` ordered test queries, `100` samples, `20` steps, query chunk `4`, exactly `830` immutable sample parts, train-only retrieval/standardization, no validation reselection, raw scoring, and two independently labeled fixed calibrated metrics.
- Estimate: about `193.4 GiB` sample parts plus `14.3 GiB` compact test cache; expected `16--18 h`, conservative `24 h` and `240 GiB` reserve; launch gates are `>=320 GiB` disk free and `>=200 GiB` MemAvailable.
- Audit resources: four idle RTX 2080 Ti GPUs at `28/28/30/28 C`, `1 MiB` used each, about `337.6 GiB` MemAvailable, and `36 TiB` disk free; no R3D process was active.
- Disposition is conditional `GO`, awaiting a fresh user confirmation. The prepared runner has independent UTC root/log/PID/status/monitor, locks, same-root resume, immutable identities, five-second fail-closed resource/thermal monitoring, and no CPU fallback.
- The test archive was not opened, no test target was loaded, and no sampling/scoring/training/download or large-artifact mutation occurred. No diagnostic test output root exists.

### Completed Traffic seed-2021 single-seed diagnostic validation selection

- Run ID/output: `20260719T103244Z`, `r3ddiff_analysis/traffic_standard_benchmark/single_seed_diagnostic/seed_2021_validation_v1/20260719T103244Z/`; status `exit_code=0`, reason `validation_selection_complete`, ended `2026-07-20T08:53:45Z`; no process remains.
- Complete coverage: each power `{0.5,1.0,2.0}` has `1565` validation queries, `100` samples/query, and `392/392` immutable parts; the calibration sweep has `56/56` rows. Every artifact records `test_loaded=0` and test access was forbidden.
- Frozen identity: launch Git `065eb93126a23937e1b26bbbb2e0a42c1a87c9cd`; protocol `f3deb79329f3c59d58a65140edfe53b6d2187b34cf46105996c04a4820249067`; checkpoint/model `752cf0ee6f9abf0cc208bae62242d40a84b69cb48ea2a091986bbd4cf77dd520` / `97c0e9b00a83faa0faf5d30854d7c553d14f9f41f3be8ac186a3231406f3dcd0`; selection/sweep `96b6e551b37412046de771c43ff002b1de21173ce9425018bfa420e4637ba5fb` / `47f468c8109865280b66bf869a327cce4ecee5ae642794d1b83b80dfadda37e3`.
- Matching backbone MSE/MAE are `0.336849318/0.237173028`. Selected raw power `2.0` has sample-mean MSE/MAE `0.334788359/0.234277951`, raw sample CRPS `0.303094774`, raw CRPS_SUM `0.109213142`, and raw PICP90 `0.973054`; point MSE/MAE improve about `0.612%/1.221%`.
- Both metric-specific selections happen to choose `sum_scale=1.5`, `residual_scale=0.25`: validation sample CRPS `0.197436859` and CRPS_SUM `0.106798407`. They remain separately selected results; calibrated PICP90 was not computed.
- Runtime was about `22 h 21 m`; output about `274 GiB`; maximum GPU temperature/used memory/sampled utilization were `54 C` / `4217 MiB` / `53%`; no thermal slowdown, CUDA/NVML error, OOM, or CPU fallback occurred.
- Evidence is `single_seed_diagnostic_validation_only`; it is validation-only
  and therefore not itself a final paper test row. Report:
  `r3ddiff_analysis/traffic_single_seed_diagnostic_validation_2026-07-20.md`;
  metrics:
  `r3ddiff_analysis/traffic_single_seed_diagnostic_validation_metrics_2026-07-20.json`.

### Completed Traffic Full R3D seed-2021 validation-only training

- Run ID/output: `20260718T114028Z`, `r3ddiff_analysis/traffic_standard_benchmark/full_candidate_v1/full_r3d/seed_2021/20260718T114028Z/`; status `exit_code=0`, reason `full_training_complete`, ended `2026-07-19T05:25:47Z`; no runner or trainer process remains active.
- Frozen execution identity: Git `1fbe602053f575a756ecee866d34505a6926867f`; protocol `7798534b3811b61477e7909fb4ae7c635d1e85f174a9feeb8266d814e456643b`; runner `fddcc9fcce1ca65770d5fbed2bcab5463ec5b0cb82cb05822e20359fffbc8f9d`; trainer `b983ea77fd6153e3e3e8c277da6518bfc8bad872a27b1a1e7873f30e28fe8c7a`; cache builder `7a356bb9da13b4e3e4af62758a51aee109c6820a0abf05080632708a5b8fc2f6`.
- Cache: identity `6c108575cf1cb2f04b9138357fd66e049e3d939e909a3269eeb379a0ba468f43`; complete train/validation coverage `11753/1565` in `92/13` shards; apparent bytes `61,717,768,853` (`57.47 GiB`); manifest SHA256 `cd69019db291e2c26735c949b51a462717af64e7ea4a08f20815c401ee3f6a73`; `test_loaded=0`.
- Recovery: epoch 1 committed atomically and returned controlled code `75`; a fresh process resumed epochs 2--12. The final stop reason is `validation_early_stop`, with `8,808` train and `1,176` validation batches in total.
- Selection: best epoch `7`, validation diffusion loss `0.7687210439`, train loss `0.7237608454`; canonical best-model SHA256 `97c0e9b00a83faa0faf5d30854d7c553d14f9f41f3be8ac186a3231406f3dcd0`; best/last checkpoint file SHA256 `752cf0ee6f9abf0cc208bae62242d40a84b69cb48ea2a091986bbd4cf77dd520` / `5799cf2fe1bdae52e46b8f6a1532dea43132ae45dfca20b4bbbb00287041e554`.
- Runtime/resource evidence: runner wall time about `63,920 s` (`17 h 45 m 20 s`); cache completed at `2026-07-19T04:46:39Z`; peak process-tree RSS `69,024,620 KiB` (`65.83 GiB`), above the `52--55 GiB` estimate but safely below the 200 GiB gate; minimum MemAvailable `284,876,832 KiB` (`271.68 GiB`). GPU 0--3 maximum temperatures were `54/51/53/51 C`, maximum sampled utilization `13/4/4/3%`, and maximum used memory `793/441/441/441 MiB`; thermal slowdown was never active.
- Evidence remains `standard_benchmark_candidate_validation_only`, `paper_level_eligible=0`, `test_loaded=0`, and `test_access=forbidden`. This checkpoint is not yet selected, sampled, calibrated, tested, or paper-level.
- Lightweight metrics: `r3ddiff_analysis/traffic_standard_full_r3d_seed2021_metrics_2026-07-19.json`. Report: `r3ddiff_analysis/traffic_standard_full_r3d_seed2021_2026-07-19.md`.

### Completed Traffic test-free trainer hardening and bounded preflight

- Run ID/output: `20260718T104155Z`, `r3ddiff_analysis/traffic_standard_benchmark/preflight/20260718T104155Z/`; no process remains active.
- Frozen inputs: train SHA256 `c7c6ffc7d2cde1cfdd68e8eff88ca98fe81d9b65e6b7b2cdf97b8305f17cc650`, val SHA256 `3a613538c1867ebb2b6a74323a8d80fb2a6b8ea8a84625601092f2609e9452e2`, setting SHA256 `f7de90f2432f5431cb6b3ef5c35fcf0c5da48ca6bf9ee4b8a6fcf0d073dee269`.
- Protocol: `r3ddiff_analysis/traffic_standard_validation_protocol_v1.json`, SHA256 `7798534b3811b61477e7909fb4ae7c635d1e85f174a9feeb8266d814e456643b`; it freezes one training recipe, seeds `2021/2022/2023`, epochs `50`, minimum epochs `5`, patience `5`, `min_delta=1e-4`, power grid `{0.5,1.0,2.0}`, and equal 56-row Full/No-Retrieval calibration grids.
- Cache: identity `a041a3b12c324d1817d431e5517e535f9ca94cab1cc82111e74b5284b8c2d3a8`, complete `32/16` train/validation rows in `2/1` compact shards; every identity/corruption/order check passed and `test_loaded=0`.
- Recovery: epoch 1 committed atomically and returned controlled RC `75`; resume completed epoch 2. Train loss was `0.992788 -> 0.954353`, validation loss `0.979925 -> 0.935801`; best canonical model SHA256 is `43d5be9d9de0e56262052972688b181eac2ae07bccab63410311185f023f8e6e`.
- Resource evidence: wall time `800.3 s`; peak process-tree RSS `44.24 GiB`; minimum MemAvailable `293.25 GiB`; final output `243,140,159 B` (`231.88 MiB`), below the 2 GiB cap. GPU 0--3 peak temperature was `34/33/36/32 C`, peak used memory `603/423/423/423 MiB`, and sampled peak utilization `2/1/1/1%`; all thermal flags stayed inactive.
- Evidence labels are `standard_benchmark_candidate_validation_only`, `test_loaded=0`, `test_access=forbidden`, `preflight_only=1`, and `paper_level_eligible=0`. No test target/result/sample was opened or produced.
- The preflight exposed a wrapper-only PID audit bug: log PID `624977`, PID-file value `625481`, and status PID `635701` differed because `BASHPID` was expanded inside subshells. The final runner snapshots `RUNNER_PID` before subshells; focused tests cover the fix. Per the one-real-preflight cap, no second real-data preflight was launched; the original directory remains diagnostic evidence and this caveat must stay disclosed.
- Lightweight metrics: `r3ddiff_analysis/traffic_standard_trainer_preflight_metrics_2026-07-18.json`. Full report: `r3ddiff_analysis/traffic_standard_trainer_preflight_2026-07-18.md`.

### Completed Traffic standard-benchmark protocol disposition

- Decision time: `2026-07-18`; report: `r3ddiff_analysis/traffic_standard_benchmark_disposition_2026-07-18.md`.
- The frozen source and boundary remain SHA256 `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16`, train/validation/test raw rows `12280/1756/3508`, and query windows `11753/1565/3317` at `336/192/M`.
- Existing Traffic R3D artifacts are `legacy_development_seen`, `paper_level_eligible=0`; the historical `formal_config_selection_traffic_192.md` is explicitly superseded for future selection.
- A corrected candidate must be trained from scratch without opening test; candidate grid, budgets, tie-break, checkpoint selection, noise, power, scale/calibration grids, and multi-seed aggregation must be frozen from theory/non-Traffic evidence and Traffic validation only.
- A post-freeze complete standard test may support a disclosed,
  literature-aligned comparison when train/test isolation,
  validation-only selection, complete coverage, and protocol matching are
  verified. It remains separate from any multi-seed stability claim.
- Independent protocol review issued a conditional `GO`; independent trainer review confirmed that the present entry point cannot safely implement it without hardening.
- Four RTX 2080 Ti GPUs were idle at `29--32 C` with `11010 MiB` free each; about 337 GiB host memory and 36 TiB disk were free, no experiment process was active, and no large artifact was created or changed.

### Completed local `dataset/` Traffic intake

- Report: `r3ddiff_analysis/traffic_dataset_local_intake_2026-07-18.md`.
- `dataset` resolves to `/root/coding/dataset`.
- Direct CSV: `dataset/traffic/traffic.csv`, `136478119 B`, SHA256 `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16`.
- It has 17,544 rows, 863 columns (`date` plus `0..860, OT`), exact hourly continuity, no malformed/empty/nonnumeric value cells, and coverage only through `2018-07-02 01:00`; unit metadata is absent.
- `dataset/all_datasets.zip` is `1262459422 B`, SHA256 `3730ee9f111b7761c465d373cfe004756c365b28245c1c7942a590bd54a2bf7c`; its sole Traffic CSV member has the same size and SHA256 as the direct CSV.
- All 30 disk CSV headers and 30 archived CSV members were checked; no
  hidden/alternate Traffic extension was found. PEMS-SF is an incompatible
  963-dimensional, ten-minute classification dataset. The local Traffic path
  is the valid standard benchmark data source.
- Four GPUs remained idle at `29--32 C` with about `11010 MiB` free; no training, sampling, download, extraction, CUDA workload, or large-artifact mutation occurred.

### Completed Traffic untouched-holdout, fairness, and training-safety audit

- Report: `r3ddiff_analysis/traffic_192_untouched_holdout_fairness_audit.md`.
- Existing ignored large-artifact inventory: `r3ddiff_analysis/large_artifact_inventory_2026-07-18.md`; this stage created none of those artifacts.
- Local source SHA256 `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16`; 17,544 gap-free hourly rows from `2016-07-01 02:00` through `2018-07-02 01:00`.
- Exact target boundaries are train raw `0..12279`, validation `12280..14035`, and test `14036..17543`, producing `11753/1565/3317` windows.
- q32/q64 target unions cover 3,448 of 3,508 test target hours; the two remaining edge fragments are 43 and 17 hours, both shorter than `H=192`. D3U already evaluated every test query.
- No project-level untouched interval exists locally. The earlier prospective design requires 5,264 consecutive new hours through `2019-02-06 09:00`, keeping 1,756 hours as fresh validation and 3,508 as sealed test; it is now optional external confirmation rather than a standard-benchmark gate.
- Changed-split formal work requires fresh PatchTST/R3D training, residual-memory export, and protocol-matched reruns of the active external baselines and internal controls.
- Current full train construction has a conservative FFT-step lower bound of about 423.31 GiB and cannot fit safely in 337 GiB available/no-swap RAM. Required future hardening includes test-free selection, compact atomic shards, strong identities, lazy loading, four-GPU support, early stopping, durable resume, and fail-closed telemetry.
- Current resources were idle and sufficient for future bounded preflight: four 2080 Ti cards at `29--32 C` and about `11010 MiB` free each, 337 GiB MemAvailable, and 35.2 TiB disk free.
- No training, sampling, download, split rewrite, CUDA workload, or large-artifact mutation occurred.

### Superseded initial Traffic prospective protocol disposition

- Decision time: `2026-07-18`; no long job was launched.
- User-selected order: (1) improve/freeze the model using the current split strictly as diagnostic development evidence; (2) only after stage 1 completes, begin a separately frozen paper-level experiment on untouched time data with fresh protocol-matched retraining.
- All existing Traffic R3D checkpoints, q32/q64 caches, power-2 choices, and any complete-test expansion on the current split remain `development_seen` and cannot count as formal comparison units.
- The future paper-level model is not the diagnostic checkpoint reused on a relabeled test set. Architecture and hyperparameters may be frozen from development, but the formal checkpoint must be retrained under the untouched protocol without using its test outcomes for selection.
- Before spending long-run compute, the next planning audit must prove untouched timestamp availability, define the temporal boundaries, enumerate every required baseline rerun, and issue an explicit feasibility decision.
- Superseded by the later user decision to use the standard benchmark with explicit historical-exposure labeling. The bullets above remain as the historical record of the initially selected prospective route.

### Completed Traffic-336-192 R3D full-test feasibility and protocol audit

- Audit time: `2026-07-18`; report: `r3ddiff_analysis/traffic_192_full_feasibility.md`.
- No training, sampling, baseline download, CUDA load test, or large-artifact mutation was performed.
- Verified R3D checkpoint: `r3ddiff_analysis/traffic_336_192_PatchTST_R3DDiff_tk5_sa0.08_psglobal_pt0.5_st0.15_cw0_cn0.25_ju1_ch0.5_pc64_b10/r3ddiff_v0.pt`; SHA256 `6b5fe7d48c6e98c2d235b81effd29d2d97596d8d22d6fb86799c01a8113d706c`.
- The checkpoint is architecture-compatible with `H=192`, `C=862`, hidden `64`, four heads, two layers, and 50 diffusion steps, but it is a weak diagnostic model trained for one epoch on only 128 train queries.
- Verified memory rows are train/val/test `11753/1565/3317`; all core arrays are `float32`, with `x=(B,336,862)` and `y/mu/residual=(B,192,862)`.
- Retrieval is train-only for the deployed similarity/element-adaptive path. Train statistics standardize val/test history queries, and query future residual diagnostic fields are not consumed by this inference recipe.
- `max_queries=0` preserves complete memory order. The prepared q4/s100 layout has 392 validation parts and 830 test parts, each `(B,100,192,862)`, with a one-row final part.
- Resource estimate: about `593 GiB` pair+sample cache, `160--170 GiB` host-memory peak, `34--42 h` expected runtime, and a 48-hour reserve. Launch gates are `>=768 GiB` disk free and `>=200 GiB` MemAvailable.
- Current machine audit found about `35.2 TiB` disk free, `337.4 GiB` MemAvailable, no swap, and four idle RTX 2080 Ti GPUs at `29/29/32/29 C` with about `11010 MiB` free each.
- Protocol blocker: power-2 was promoted from Traffic q32 test metrics on `2026-07-10`; q64 val/test caches were also written that day; the staged protocol was not committed until `2026-07-12`. q32 and q64 alone expose at least 95 distinct test rows.
- Therefore a complete expansion may only be labeled `development_seen_complete_test`; it cannot enter the paper-level main table under the current split.
- Prepared runner: `scripts/r3ddiff/eval_traffic_192_full_4gpu.sh`. It writes outside `formal_eval`, freezes validation selection before test generation, binds audited memory and pair-cache identities, uses strict immutable parts and indexed chunk seeds, verifies completion hashes, has fail-closed NVML/temperature/free-memory guards, refuses CPU fallback, and requires two explicit acknowledgements.
- The development output root `r3ddiff_analysis/development_eval_192_full/Traffic_336_192_power2_complete_test` does not exist; the runner was validated only in dry-run mode.

### Completed and independently verified ECL-336-192 Stage B full-test

- Former detached wrapper PID `32272` and scorer PID `92991` exited after the completion marker was written.
- Launch time: `2026-07-17T11:59:24Z`.
- Log: `r3ddiff_analysis/formal_eval_192_full/ECL_336_192_best_full/eval_full_4gpu_20260717T115924Z.log`.
- Output: `r3ddiff_analysis/formal_eval_192_full/ECL_336_192_best_full/`.
- GPU monitor: `r3ddiff_analysis/formal_eval_192_full/ECL_336_192_best_full/gpu_monitor.tsv`.
- Command: `CONFIRM_LONG_EVAL=1 PYTHON=.venv/bin/python PHYSICAL_GPUS=0,1,2,3 DATA_PARALLEL_DEVICES=0,1,2,3 MAX_TEMP_C=83 MIN_FREE_MIB=1536 EVAL_BATCH_SIZE=16 QUERY_CHUNK_SIZE=16 SAMPLE_CHUNK_SIZE=100 bash scripts/r3ddiff/eval_ecl_192_full_4gpu.sh`.
- Frozen checkpoint SHA256: `21af4b593e28d0419a33f4e9270cd4fe0f205c1d61848264f29dc10fbd4900c0`.
- Preflight: 1600-trajectory load passed at peak temperatures `60/55/49/48°C`; primary minimum free memory `5359 MiB`, other GPUs `9403 MiB`; no thermal slowdown.
- Durable coverage is `317/317` contiguous parts: 316 parts contain 16 rows and the last contains 13 rows, totaling 5069. Every inspected sample header has `(B,100,192,321)`.
- The reproduced q2048 validation sweep contains all `56/56` configurations. Both CRPS and CRPS_SUM select `sum_scale=3.0`, `residual_scale=0.25`.
- Primary full-test metrics: backbone MSE/MAE `0.153500/0.247189`; sample-mean MSE/MAE `0.147321/0.241160`; sample CRPS `0.185989`; D3U-style CRPS_SUM `0.122070`; PICP90 `0.739346`.
- Point MSE and MAE improve by about `4.03%` and `2.44%` over the complete-test backbone, so the 1% non-regression gate passes in the primary scorer.
- Sampling temperature maxima were `55/49/47/45°C`; no thermal slowdown, memory stop, NVML failure, CUDA error, or CPU fallback occurred.
- Independent aggregation over all 317 parts exactly matches authoritative ECL memory target/backbone slices in order and differs from the primary metrics by at most `3.21e-9`.
- The matched D3U comparison adds two wins: CRPS `0.185989 < 0.188479` and CRPS_SUM `0.122070 < 0.142378`.
- PICP90 is only `0.739346`; this undercoverage is a material calibration limitation even though CRPS metrics win.
- Large ignored cache size is approximately `229 GB`; it remains uncommitted.
- Feasibility and safety report: `r3ddiff_analysis/ecl_192_full_feasibility.md`.

### Completed D3U Traffic-336-192 batch-4 restart

- User selected restart choice 2: validated batch 4 / accumulation 4, accepting the original 20--27 hour estimate and thermal-throttling risk.
- Restarted at `2026-07-16T03:17:50Z` after all four GPUs passed post-OOM health checks with 10.599 GiB free and 36--39°C.
- Former wrapper PID: `37168`; it and all training/evaluation children exited normally.
- Log: `r3ddiff_analysis/d3u_matched_336_192/Traffic/run_20260716T031750Z.log`.
- GPU monitor: `r3ddiff_analysis/d3u_matched_336_192/Traffic/gpu_monitor_20260716T031750Z.tsv`.
- The existing output root was reused only because it contained no checkpoint or durable part; the stopped log was preserved and a new timestamped log was created.
- Condition early-stopped after epoch 9; the retained epoch-6 checkpoint had validation loss `0.3363525`.
- Diffusion reached epoch 100; the retained epoch-99 checkpoint had validation loss `0.0522432`.
- Full-test coverage is `3317/3317` contiguous parts, 3317 rows, and 100 samples per row.
- Metrics: MSE `0.404903`, MAE `0.277472`, sample CRPS `0.212359`, CRPS_SUM `0.171845`, PICP90 `0.925123`.
- Checkpoint hashes: condition `cf35f34a63a29d31231f8b7c82febe09393f053f3a363c317b4f026745a238df`; diffusion `7a5870e2fbe1f5ca96d23507644f6ef0dd09021f9ec0928c4b71a03002b86813`.
- Independent aggregation exactly matched all stored metrics and manifest fingerprints.
- Resource caveats: primary free memory fell to 939 MiB during one test snapshot, and NVML failed with `Unknown Error` near the final minutes; CUDA sampling and atomic finalization still completed without an evaluation error.
- Result: `r3ddiff_analysis/d3u_traffic_336_192_result.md`.
- Frozen configuration: devices `0,1,2,3`; batch 4; accumulation 4; effective batch 16; test batch 1; 100 samples; 20 DPM-Solver steps; no sample departures.

### Paused D3U Traffic-336-192 formal execution and acceleration audit

- Authorized and launched at `2026-07-16T02:56:15Z`, then stopped at `2026-07-16T03:06:33Z` before the first checkpoint for the user-authorized acceleration audit.
- Former wrapper PID: `19963`; former condition child PID: `19970`; both exited.
- Log: `r3ddiff_analysis/d3u_matched_336_192/Traffic/run_20260716T025615Z.log`.
- Output: `r3ddiff_analysis/d3u_matched_336_192/Traffic/`.
- Command family: `CONFIRM_LONG_D3U=1 DATASET=Traffic MODE=full GPU=0 USE_MULTI_GPU=1 DEVICES=0,1,2,3 TRAIN_BATCH_SIZE_OVERRIDE=4 GRADIENT_ACCUMULATION_STEPS=4 NUM_SAMPLE_DEPARTURES=0 ... run_d3u_matched_336_192.sh`.
- Frozen coverage/configuration: train 11753 rows / 2938 batches, validation 1565 / 391, test 3317 / 3317 durable parts; effective train batch 16; test batch 1; 100 samples; 20 sampling steps.
- Original batch-4 active-training free memory was 7.088 GiB on `cuda:0` and 7.324 GiB on `cuda:1--3`, but sustained temperatures reached 84--90°C and thermal throttling was active.
- The container could not set a 180 W limit: `nvidia-smi -pl` returned `Insufficient Permissions`; limits remain 260 W.
- Batch 8 / accumulation 2 benchmark passed at `/tmp/d3u_traffic_4x2080ti_b8a2_20260716T031021Z/`: condition 100 batches `45.73 s`, diffusion 100 batches `31.88 s`, one complete 100-sample query, maximum 86°C, minimum free memory 4239 MiB.
- Relative to batch 4 / accumulation 4 after accounting for the halved batch count per epoch, batch 8 is estimated about 5.5% faster for condition and 14.8% faster for diffusion.
- Batch 16 / accumulation 1 failed at `/tmp/d3u_traffic_4x2080ti_b16a1_20260716T031319Z/`: condition forward OOMed on `cuda:0` with 107.62 MiB free while requesting 372 MiB. No checkpoint or part was written.
- No D3U process is active; GPUs returned to 40--43°C and 11010 MiB free.

### Passed D3U Traffic-336-192 four-GPU recovery preflight

- GPUs: PyTorch `cuda:0` through `cuda:3`, all RTX 2080 Ti compute capability 7.5, about 10.75 GiB each; four health checks passed.
- Frozen Traffic architecture: 862 channels; SparseVQ `d_model=256`, 16 heads, 3 layers, two codebooks of size 512; PatchDN depth 1, denoising dimension 128.
- Frozen data coverage: train `11753` rows, validation `1565` rows, test `3317` rows.
- Recovery command family: `MODE=smoke DATASET=Traffic GPU=0 USE_MULTI_GPU=1 DEVICES=0,1,2,3 TRAIN_BATCH_SIZE_OVERRIDE=4 GRADIENT_ACCUMULATION_STEPS=4 ... run_d3u_matched_336_192.sh`.
- Complete smoke: `/tmp/d3u_traffic_4x2080ti_smoke_20260716T024542Z/`; condition train/validation, diffusion train/validation, and one 100-sample, 20-step query all passed.
- Effective training batch remains 16. Test batch remains one query and the generated output shape was `(100, 192, 862)`; one of one durable parts was finalized.
- Minimum free memory was `4.222 GiB` on primary `cuda:0` and `7.324 GiB` on `cuda:1--3`, safely above the `1.5 GiB` stop threshold. Sample departures remained disabled.
- Bounded benchmark: `/tmp/d3u_traffic_4x2080ti_benchmark_20260716T024723Z/`; condition 100 batches took `24.23 s`, diffusion 100 batches took `18.70 s`, and all `10/10` query parts completed.
- Stable query interval was about `13.86 s/query`; 3317-query full-test sampling is estimated at `12.8 h`.
- Estimated condition epoch is about `12--14 min`; estimated diffusion epoch is about `10--11 min`. Based on prior matched early-stop ranges, formal end-to-end runtime is approximately `20--27 h`; reserve `30 h`.
- The single-GPU OOM remains preserved at `/tmp/d3u_traffic_2080ti_preflight_20260716T023126Z/`. No formal Traffic output root was created.

### Completed D3U ECL-336-192

- Detached wrapper PID `71935` and its training/evaluation children exited normally.
- GPU: PyTorch `cuda:0`, RTX 4090; pre-launch free memory about `19.66 GiB`; 8 GiB allocation/compute health test passed.
- Command: `CONFIRM_LONG_D3U=1 DATASET=ECL GPU=0 PYTHON=.../.venv/bin/python OUTPUT_ROOT=.../d3u_matched_336_192/ECL bash scripts/r3ddiff/run_d3u_matched_336_192.sh`.
- Log: `r3ddiff_analysis/d3u_matched_336_192/ECL/run_20260715T104010Z.log`.
- Output: `r3ddiff_analysis/d3u_matched_336_192/ECL/`.
- Frozen data coverage: train `17885` rows / `4471` batches; validation `2441` rows / `610` batches; test `5069` rows / `5069` durable parts.
- Frozen architecture: 321 channels; SparseVQ `d_model=512`, 8 heads, 2 layers, two codebooks; PatchDN depth 2, denoising dimension 128.
- Resource settings: train batch 4, gradient accumulation 1, test batch 1.
- Preflight estimates: condition 9--10 minutes/epoch; diffusion 5--6 minutes/epoch; full-test about 3.3 hours; total likely 8--11 hours with 12--14 hours reserved.
- Condition early-stopped after epoch 7; its validation-selected checkpoint was saved at epoch 4 under `delta=0.001`.
- Diffusion early-stopped after epoch 67; best validation loss `0.0365732` at epoch 52.
- Full-test coverage: `5069/5069` contiguous parts, 5069 rows, 100 samples per row.
- Metrics: MSE `0.150567`, MAE `0.246314`, sample CRPS `0.188479`, CRPS_SUM `0.142378`, PICP90 `0.950282`.
- Checkpoint hashes: condition `8a676ff0ffb139e21564278d9939b770959671a4c427c2de0dc980e4fbe86ec9`; diffusion `eeb5ddf0d59a639f308641e19b731cc100a6d1b9a3c282c7c5926e773c877454`.
- Result: `r3ddiff_analysis/d3u_ecl_336_192_result.md`.

### Completed D3U Weather-336-192 recovery on backup GPU

- Detached wrapper PID `46259` and training child `46266` exited normally.
- GPU: PyTorch `cuda:1`, RTX 4090; pre-launch free memory about `11.69 GiB`; health test passed.
- Command: `CONFIRM_LONG_D3U=1 GPU=1 OUTPUT_ROOT=.../Weather_attempt2 TRAIN_BATCH_SIZE_OVERRIDE=64 GRADIENT_ACCUMULATION_STEPS=2 CONDITION_CHECKPOINT_OVERRIDE=.../Weather/.../checkpoint.pth bash scripts/r3ddiff/run_d3u_weather_336_192.sh`.
- Log: `r3ddiff_analysis/d3u_matched_336_192/Weather_attempt2/run_20260715T081440Z.log`.
- Output: `r3ddiff_analysis/d3u_matched_336_192/Weather_attempt2/`.
- Training: early-stop epoch 67; best validation loss `0.0270801` at epoch 52; no OOM or CUDA error.
- Resource adaptation: train/validation micro-batch `64`, gradient accumulation `2`, effective train batch `128`; frozen model, seed, data split, optimizer schedule, 100 samples, and 20-step sampler are unchanged.
- Reused condition checkpoint hash: `10e564b91832bab38cf35d6670ecf3d7970b83edb14c86c03d71bce2702126a9`.
- Diffusion checkpoint hash: `755f7360aa5816e43058bfba79c68a831ae8c4c8e85f5cb38ffbea5ded98827b`.
- Full-test coverage: `2587/2587` parts, `10348` rows, 100 samples.
- Metrics: MSE `0.199376`, MAE `0.248823`, sample CRPS `0.194928`, CRPS_SUM `0.283381`.
- Result: `r3ddiff_analysis/d3u_weather_336_192_result.md`.

### Preserved D3U Weather-336-192 CUDA failure

- Failed wrapper PID `37509` was terminated after recovery launch; failed child PID `38164` remains a defunct process reparented to PID 1.
- GPU: physical GPU `2` initially passed CUDA allocation, then disappeared; `nvidia-smi` reports device handle `Unknown Error`, and PyTorch device count dropped from 3 to 2.
- Command: `CONFIRM_LONG_D3U=1 GPU=2 bash scripts/r3ddiff/run_d3u_weather_336_192.sh`.
- Log: `r3ddiff_analysis/d3u_matched_336_192/Weather/run_20260715T073909Z.log`.
- Output: `r3ddiff_analysis/d3u_matched_336_192/Weather/`.
- Frozen full-test rows: `10348`; no formal full-test part was generated.
- Smoke passed two condition train batches, one condition validation batch, two diffusion train batches, one diffusion validation batch, and one 100-sample test query.
- Condition training early-stopped after epoch 7; best validation loss `0.464963` at epoch 4.
- Diffusion checkpoint was last improved at epoch 10 with validation loss `0.033776`; epoch 11 training finished, but its validation crashed with an invalid timestep index after the GPU device failure. This checkpoint is preserved but not promoted as a normally completed formal run.
- Preserved hashes: condition `10e564b91832bab38cf35d6670ecf3d7970b83edb14c86c03d71bce2702126a9`; diffusion `cf2659fe9babec6c7d0ae71ad1389d4263644c46a4218815d18a95f7bf4c0a75`.

### Completed ECL q2048 No-Retrieval job

- Detached wrapper PID `9165` and scoring child `43362` exited normally.
- GPU: physical GPU `1` (RTX 4090).
- Command: `CONFIRM_LONG_EVAL=1 GPU=1 PYTHON=.venv/bin/python bash scripts/r3ddiff/eval_ecl_192_q2048_no_retrieval.sh`.
- Log: `r3ddiff_analysis/frozen_eval_192_q2048/ECL_336_192_no_retrieval/eval_no_retrieval_20260715T034532Z.log`.
- Sampling and equal-budget CPU scoring completed all 56 calibration combinations.
- CRPS-selected No-Retrieval: CRPS `0.192022`, CRPS_SUM `0.127680`; Full R3D: `0.186631` / `0.123979`.
- CRPS_SUM-selected No-Retrieval: CRPS_SUM `0.129007`; Full R3D: `0.123979`.
- Result: `r3ddiff_analysis/ecl_192_q2048_no_retrieval_result.md`.

Verify rather than trusting the PID snapshot:

```bash
find r3ddiff_analysis/d3u_matched_336_192/ECL/full_test_metrics/metric_parts -name 'part_*.npz' | wc -l
sha256sum r3ddiff_analysis/d3u_matched_336_192/ECL/{pretrain_build/*/checkpoint.pth,checkpoints/*/checkpoint.pth}
```

## Completed Job Snapshot

### D3U ETTm1-336-192

- Detached PID `30599` exited normally.
- Condition training early-stopped after epoch 8; best validation loss `0.486224` at epoch 5.
- Diffusion training early-stopped after epoch 35; best validation loss `0.051797` at epoch 20.
- Full-test durable coverage: `2833/2833` parts, `11329` rows, 100 samples.
- Metrics: MSE `0.334384`, MAE `0.371021`, sample CRPS `0.278857`, CRPS_SUM `0.572685`.
- Independent aggregation reproduced all metrics exactly; the final part contains the expected one query.
- Result: `r3ddiff_analysis/d3u_ettm1_336_192_result.md`.

### Frozen ECL q2048 Full R3D scoring

- Detached recovery PID `470085` exited normally after producing all required outputs.
- Log: `r3ddiff_analysis/frozen_eval_192_q2048/ECL_336_192_best_full/score_force_parts_20260714T110428Z.log`
- Command family: `tools/score_cached_r3ddiff_samples.py --force_parts`; list-valued CLI arguments were passed as quoted strings, as required by the current argparse interface.
- Frozen grid: 8 `sum_scale` values x 7 `residual_scale` values = 56 combinations
- Validation coverage: `2048/2048` sample parts available
- Test coverage: `2048/2048` sample parts available
- Calibration state has 56 unique compatible rows, each with `num_rows=2048`.
- Final outputs:
  - `.../calibration_index.json`
  - `.../sum_decomp_crps/calibration_metrics.txt`
  - `.../sum_decomp_crps_sum/calibration_metrics.txt`

Verification commands:

```bash
.venv/bin/python tools/check_r3ddiff_workspace.py
wc -l r3ddiff_analysis/frozen_eval_192_q2048/ECL_336_192_best_full/calibration_sweep_state.jsonl
ls -l r3ddiff_analysis/frozen_eval_192_q2048/ECL_336_192_best_full/{calibration_index.json,sum_decomp_crps/calibration_metrics.txt,sum_decomp_crps_sum/calibration_metrics.txt}
```

The previous PID `408449` exited before writing sweep state. Its cache boundary near `part_00622` was checked and was readable; no OOM, segfault, or kernel kill was found. The likely cause was loss of the owning Codex PTY. Because sweep rows are written only after the shared validation traversal completes, that partial validation work was not resumable.

## Completed Evidence

### OOF residual-risk audit

- ETTm1-336-192 four-fold cross-fitting and OOF residual bank are complete.
- OOF train residuals are wider than in-sample residuals.
- Naive retrieval remains harmful; test history-similarity/residual-consistency Spearman is negative.
- This supports conservative shrink and retrieval-uncertainty framing, not a strong learned reliability-gate claim.

Primary report: `residual_bank_risk_ettm1_336_192_oof_compare.md`.

### ECL q512 paired pilot

| Model | MSE | MAE | CRPS | CRPS_SUM |
| --- | ---: | ---: | ---: | ---: |
| Full R3D | 0.147600 | 0.241142 | 0.187019 | 0.127031 |
| No-Retrieval residual diffusion | 0.153297 | 0.247084 | 0.191800 | 0.131613 |

Full R3D wins all four q512 pilot metrics, but q512 is fixed-query evidence only.

### ECL q2048 frozen Full R3D

| MSE | MAE | CRPS | CRPS_SUM | Selected sum/residual scales |
| ---: | ---: | ---: | ---: | --- |
| 0.148496 | 0.241843 | 0.186631 | 0.123979 | 3.0 / 0.25 |

The frozen query backbone has MSE `0.154789` and MAE `0.247953`; both point metrics improve, so the 1% non-regression gate passes. CRPS is below `0.191`, so Stage A passes. The equal-budget No-Retrieval comparison is now complete and Full R3D wins both probability units. This remains fixed-query evidence. Primary reports: `ecl_192_q2048_full_r3d_result.md` and `ecl_192_q2048_no_retrieval_result.md`.

### Current 336/192 readiness

- ETTm1: legacy paper-level Full and No-Retrieval full tests exist. Full wins both internal probability units; against matched D3U it loses CRPS and wins CRPS_SUM.
- Weather: latest-flow Full R3D and No-Retrieval complete standard tests are
  both available with validation-only selection/calibration, complete
  coverage, and `100` samples/query. They qualify for protocol-matched
  single-seed paper reporting under the current policy. Full R3D loses CRPS
  and wins CRPS_SUM against matched D3U; against raw No-Retrieval it wins both
  probability metrics.
- ECL: legacy paper-level R3D and matched D3U full tests are independently verified; R3D wins CRPS and CRPS_SUM, but has low PICP90. No-Retrieval is only q2048 fixed-query.
- Traffic: latest compact/test-free standard test is complete and passes the
  current main-table protocol audit. The old diagnostic name is metadata only.
  It loses CRPS and wins CRPS_SUM against D3U. The direct raw No-Retrieval
  full test is complete; Full R3D loses CRPS and wins CRPS_SUM against it.
- Aggregate probability rates are descriptive only under the current
  no-fixed-threshold policy.
- Matched D3U is complete for all four datasets; matched NsDiff, RATD, TEDM
  and point-only supplementary methods still require active-protocol work.

Primary report: `main_table_336_192.md`.

### SimDiff portable reproduction guard

On `2026-07-29`, a lightweight, Git-trackable SimDiff matched reproduction
guard was added for use on another server. It does not copy or require ignored
R3D artifacts. The package consists of:

- `r3ddiff_analysis/simdiff_matched_336_192_data_manifest_v1.json`;
- `r3ddiff_analysis/simdiff_matched_336_192_protocol_v1.json`;
- `r3ddiff_analysis/simdiff_matched_336_192_portable_reproduction.md`;
- `tools/run_simdiff_matched_336_192.py`.

The guard fixes the comparable point-forecast protocol to
`seq_len=336`, `pred_len=192`, `features=M`, seed `2021`, datasets
ETTm1/Weather/ECL/Traffic, and MSE/MAE only. It records CSV SHA256 values,
row/channel counts, split ranges, train/validation/test window counts, and
train-only scaler hash provenance. Local validation on the current server
passed the standard-library preflight against `/root/coding/dataset` and
clean `/root/coding/SimDiff` commit
`36bc1514a9dc46d3d10f36053ff1675dc2b67ce7`. The generated command explicitly
overrides SimDiff official default lengths such as ETTm1 `1440/192`, Weather
`1440/672`, ECL `720/168`, and Traffic `1440/168`.

Important boundary: stock SimDiff constructs a test loader inside `train()`
and then calls `test()` immediately after training. Therefore generated stock
commands must be treated as continuous train/validation/final-test commands
requiring explicit resource and test-access authorization, not as no-test
validation-only runs. SimDiff remains a point-only supplementary baseline
unless raw probabilistic sample semantics are separately audited.

### SimDiff matched point baseline complete

On `2026-07-30`, the matched SimDiff point-only supplementary baseline is
complete for all four frozen `336/192` datasets under seed `2021`. These
results are MSE/MAE only and must not enter CRPS or CRPS_SUM comparisons.
The effective protocol is `features=M`, `seq_len=336`, `pred_len=192`, and
no SimDiff official-default horizon such as ETTm1 `1440/192`, Weather
`1440/672`, ECL `720/168`, or Traffic `1440/168` is used.

| Dataset | Test windows / shape | MSE | MAE | Authoritative run |
| --- | ---: | ---: | ---: | --- |
| ETTm1 | `11329`, `(11329, 192, 7)` | 0.32941296696662903 | 0.35957810282707214 | `r3ddiff_analysis/simdiff_matched_336_192/ETTm1/seed_2021/20260729T113146Z_fullcoverage_test/` |
| Weather | `10348`, `(10348, 192, 21)` | 0.19371134042739868 | 0.23237276077270508 | `r3ddiff_analysis/simdiff_matched_336_192/Weather/seed_2021/20260729T142430Z_point_test/` |
| ECL | `5069`, `(5069, 192, 321)` | 0.15649972559592437 | 0.2539099246660722 | `r3ddiff_analysis/simdiff_matched_336_192/ECL/seed_2021/20260730T090600Z_stream_point_test/` |
| Traffic | `3317`, `(3317, 192, 862)` | 0.4151488070911861 | 0.2713382745723193 | `r3ddiff_analysis/simdiff_matched_336_192/Traffic/seed_2021/20260729T144300Z_b4/` |

Final verification used each run's exit marker, stdout `test shape`, stdout
MSE/MAE line, and `metrics.npy` consistency. ECL and Traffic used stream
point-test recovery to avoid writing raw SimDiff sample/prediction arrays;
their final result directories contain `metrics.npy` but no `pred.npy` or
`true.npy`. ETTm1 and Weather retain stock-style `pred.npy`/`true.npy` arrays
from earlier point-test recovery, but these arrays are ignored large artifacts
and do not change the point-only interpretation.

## Current Risks

1. q512/q2048 are fixed-query subsets; they cannot replace complete full-test
   results or missing current-flow No-Retrieval controls.
2. ECL PICP90 is `0.739346`, so favorable CRPS must not be presented as nominal 90% interval calibration.
3. Weather and Traffic satisfy the current standard-test reporting criteria;
   the remaining internal-control coverage gap is ECL full-test
   No-Retrieval.
4. ETTm1/ECL use older heterogeneous execution flows. Their existing labels are preserved, but the weaker status/completion/protocol bindings and incomplete current-style No-Retrieval coverage create fairness and reproduction risk.
5. Large ignored artifacts exist only in the canonical artifact workspace by default.

## Decision Gate

- Frozen q2048 Full R3D CRPS is `0.186631 < 0.191`; Stage A is a stability pass.
- Matched D3U ETTm1, Weather, and ECL completed without leakage, coverage, or manifest failure.
- ECL Full R3D beats matched No-Retrieval at q2048 under equal validation-only calibration budgets and beats matched D3U on the independently verified full test.
- Matched D3U full-test baselines are complete for ETTm1, Weather, ECL, and
  Traffic. Traffic Full R3D is main-table eligible under the current policy.
- Matched NsDiff is code-level feasible but not immediately runnable under
  the frozen protocol; stock training uses test during training and no raw
  export/recovery package exists. A no-test adapter skeleton and synthetic
  validation export smoke now pass, and current uv now imports NsDiff after a
  conservative dependency install. A local-data, no-download, no-test
  train/validation wrapper completed for ETTm1 with four-GPU training and
  primary-device validation sampling after the DataParallel validation fix.
  Run:
  `r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T030021Z/`,
  former PID/PGID `1177431`, source `/root/coding/NsDiff` at
  `dd7b97ae0c47629986f72ba01effbbdc1d44be2b`. It early-stopped with
  `validation_freeze_complete`, best `val.crps=0.40991148352622986` at
  validation history row/epoch index `2`, `13` validation rows total, and
  checkpoint paths recorded in `validation_freeze.json`. Test access remains
  forbidden until a separate test protocol and budget are confirmed. The
  frozen test/export/scoring runner and dry protocol are now implemented in
  `tools/run_nsdiff_matched_336_192.py` and
  `r3ddiff_analysis/nsdiff_ettm1_frozen_test_protocol_2026-07-25.json`; the
  user subsequently authorized preparing this protocol and executing directly
  without another confirmation. The authorized next execution is frozen
  ETTm1 test access only, using the completed validation-selected
  checkpoints, raw 100-sample ensemble, no test-time calibration, and
  same-ensemble MSE/MAE/sample CRPS/CRPS_SUM/PICP scoring. Frozen test attempt
  `20260725T181119Z` completed with `89` parts and `11329/11329` rows. The
  first `test_metrics.json` used inverse-transformed original-scale values and
  is diagnostic only. The formal train-standardized rescore from the same raw
  ensemble is `test_metrics_standardized.json`: MSE `0.4303633092271083`, MAE
  `0.4277945608049062`, sample CRPS `0.3236970471450523`, CRPS_SUM
  `0.6294181708825443`, PICP90 `0.8057952962056921`.
- Under the then-current historical audit, the refreshed rate was
  `8/14=57.1%`; that old fixed-target interpretation is now superseded.
  Overall experiment completeness remains **NO-GO** until the missing primary
  controls/baselines improve coverage. The next single objective is preparing
  the next matched NsDiff dataset protocol from the completed ETTm1 result,
  without starting new long training, downloads, post-hoc calibration, or paper
  work until the user confirms that separate dataset budget.

The exact next-stage checklist is in `NEXT_TASK.md`.

## TEDM Hardware Feasibility Audit

On `2026-08-01`, a read-only audit selected TEDM as the next candidate
baseline and checked the current RTX 5070 host against the official ICLR 2026
implementation. No repository download, dependency installation, dataset
access, training, validation sampling or test sampling occurred.

The host has one RTX 5070 with `12,227 MiB` VRAM, an i5-12400 with 6 cores / 12
threads, `9.7 GiB` RAM plus `8.0 GiB` swap, and `820 GiB` free ext4 space.
TEDM makes one denoiser call per physical rollout step rather than an inner
multi-step DDPM chain; under the frozen 100-sample protocol its main sampling
cost is proportional to `100 * pred_len`. The diagonal TEDM noise schedule
does not allocate a dense channel covariance.

Hardware verdict: official H=96 ETTm1/Weather is feasible after a compatibility
smoke; frozen `336/192` ETTm1/Weather is feasible with a matched adapter; ECL
and Traffic are conditional GO pending bounded VRAM/throughput benchmarks.
RAM is the limiting resource because official evaluation repeatedly
`np.row_stack`s the entire ensemble. A matched runner must stream resumable
query/track parts and metrics. The four raw float32 test ensembles are about
`342.1 GiB`; test plus one raw validation audit per dataset is about `507.9
GiB`, within current disk capacity if duplicate monolithic arrays are
prohibited.

The larger current risks are software and fairness: TEDM pins old
`torch==2.0.1` while the RTX 5070 host currently uses `2.11.0+cu128`; official
results use H=96; the live source has no ECL/Traffic configs; and stock
`main.py` evaluates test after training. Audit:
`r3ddiff_analysis/tedm_hardware_feasibility_audit_2026-08-01.md`.

The subsequently authorized bounded TEDM compatibility preflight is complete.
Official source is clean at `/home/epoc/coding/TEDM`, commit
`1d65888cc1ead587f738a0081a150d3c15d97b17`; the isolated Python 3.10
environment uses RTX-5070-compatible `torch 2.7.0+cu128`. Source plus
environment uses `7,189,511,455` bytes, and ignored preflight artifacts use
`201,741,277` bytes, remaining below the confirmed 15-GiB envelope. No test
row, long training, CPU fallback or paper file was accessed.

The guarded adapter `tools/run_tedm_matched_336_192.py` accepts only train/val,
uses train-only sklearn scaling with pinned hashes, fixes `336/192/100/2021`,
chunks or vectorizes tracks, writes identity-checked resumable float32 parts,
and scores the same raw ensemble. Eight focused tests pass. Final one-query
CUDA smokes after one optimizer step produced finite shapes
`(1,100,192,7)` for official ETTm1 LinearNet and `(1,100,192,862)` for a
Traffic custom-template UNet. ETTm1 sampling took `0.358 s` at `34.22 MiB`
peak VRAM; Traffic took `10.373 s` at `2,157.43 MiB`. Independent rescoring
agreed within `4.12e-7`. These are resource smokes, not baseline metrics.

Hardware verdict is now **GO**. Formal protocol remains unfrozen: the official
source is H=96, its ETTm1 config uses `past_k=8`, and it has no Traffic config.
Traffic query-batch-1 extrapolation is about 9.6 h for test rollout and 4.5 h
for one selected-checkpoint validation audit, excluding I/O. Report:
`r3ddiff_analysis/tedm_matched_336_192_preflight_result_2026-08-01.{md,json}`.

The user selected the complete four-dataset TEDM reproduction objective and
explicitly confirmed the complete continuous envelope with the message
`确认按上述范围启动`. Formal protocol:
`r3ddiff_analysis/tedm_matched_336_192_protocol_v1.json`; preparation report:
`r3ddiff_analysis/tedm_four_dataset_protocol_preparation_2026-08-01.md`.

ETTm1/Weather inherit their official dataset configs, including model,
optimizer, scheduler, EMA and effective batch. Their official `past_k=8` is
implemented with nine copies of the first context value so the observed
look-back remains exactly 336 and no target is consumed. ECL/Traffic use the
official custom UNet template and remain out-of-paper extensions. Checkpoint
selection is minimum full-validation denoising loss under fixed validation
noise. A selected EMA checkpoint must complete one full raw 100-sample
validation audit before its separately gated frozen test.

`tools/run_tedm_matched_336_192.py` now supports deterministic resumable
training, model/EMA/optimizer/scheduler/RNG/batch-cursor checkpoints,
checkpoint-bound query parts, per-query seeds, raw validation audit and
frozen test gates. `tools/launch_tedm_four_dataset_campaign.py` sequences all
four datasets and enforces campaign deadline/disk guards. Sixteen focused
tests pass, including a fresh-run-directory disk-guard regression.

All four 2-step protocol smokes created validation-selected checkpoint hashes,
and all four checkpoint-bound one-query raw validation smokes produced finite
`(1,100,192,C)` parts. ETTm1 exact restart reproduced the same best checkpoint
SHA256. Smoke checkpoints remain non-paper, cannot unlock formal sampling, and
did not access test. These final smokes bind formal protocol SHA256
`1895b38286dd0e45d243b588167938b17b4110ef429a8805ebddb81ddbf896a1`.

Measured formal micro batches fit comfortably: ETTm1 128 at `22.89 MiB`,
Weather 256 at `2,655.37 MiB`, ECL 128 at `2,033.79 MiB`, Traffic 128 at
`3,291.44 MiB`. Expected training is about 3.7 h and raw rollout about 50.84 h.
The confirmed complete continuous envelope is 60-72 h expected, 96 h hard
deadline, 550 GiB campaign cap, 250 GiB minimum filesystem free, exclusive RTX
5070, seed 2021, raw 100 samples, included staged test access, resumable
checkpoints/parts, and no CPU fallback. QQ monitoring remains disabled by the
user's explicit instruction for this server; PID/log/status tracking remains.

Campaign `20260801T055500Z` was launched in tmux session
`tedm-four-20260801T055500Z` under
`r3ddiff_analysis/tedm_matched_336_192/campaign_20260801T055500Z`.
Launcher PID is `25352`, start ticks `4231483`; the initial ETTm1 train child
was PID `25355`, start ticks `4231485`. The campaign deadline is
`2026-08-05T13:55:17+08:00`. ETTm1 completed all `1560` optimizer steps and
`16` validation checks in `17.53 s`; the selected checkpoint is step `1560`,
validation proxy loss `0.7400230778`, SHA256
`2e2ceed299fda90f38037c7262b701080d70c71afe2c8518da4978812aa3a79b`.
It then entered raw validation sampling; at `2026-08-01T13:56:35+08:00` it
had written `176/11329` checkpoint-bound 100-sample parts. Test had not yet
been accessed. The launch identity and command are recorded in
`campaign_launch_record.json`; campaign and child structured status files are
updated atomically.

The campaign then failed closed at `2026-08-01T14:24:22+08:00` during ETTm1
raw validation. It completed and retained `7070/11329` valid checkpoint-bound
parts, then query index `7070` with deterministic seed `12191` produced
non-finite TEDM samples. The child exited `1`; the launcher wrote
`status=failed_closed` and exited. No tmux session or campaign process remains.
`part_07070.npz` was not written, the validation freeze remains
`raw_validation_audit_complete=false`, and test was never accessed. The
context and target for query `7070` are finite, the preceding part `07069` is
fully finite, and the selected checkpoint still matches SHA256
`2e2ceed299fda90f38037c7262b701080d70c71afe2c8518da4978812aa3a79b`.
Per the confirmed fail-closed policy, no retry or sampler change has been
started. The user then explicitly authorized a same-seed validation-only,
no-write trace replay. It reproduced the first non-finite operation at rollout
step `132`, track `26`, channel `6`: the preconditioner input first element is
exactly zero, and official `models/noise.py` evaluates cumulative scale as
`mean / mean[..., :1]`, producing `0/0`. LinearNet spreads the resulting NaN
across all `336` positions for that track/channel. A wrapper around the single
official preconditioner `scale()` call confirmed this path without duplicating
the computation. No part was written and test remained untouched. Report:
`r3ddiff_analysis/tedm_ettm1_nonfinite_diagnosis_2026-08-01.{md,json}`.
The user explicitly confirmed the minimal exact-zero neutral-scale guard. The
matched runner now implements `tedm_exact_zero_neutral_scale_v1` without
modifying the official TEDM source. CUDA no-write verification produced a
finite 100-track rollout for ordinary query `7069` with zero guard hits and a
finite rollout for failed query `7070` with two preconditioner hits. No
sampler-side hit, part write or test access occurred. The launcher now
preserves the original campaign deadline on resume; 18 focused tests pass.
Campaign resume from the existing parts was the next action.

The guarded campaign resumed in tmux session
`tedm-four-20260801T055500Z-r1` at `2026-08-01T14:44:13+08:00`. Launcher
PID/start ticks are `27068/4501040`; the resumed ETTm1 raw-validation child is
`27118/4502060`. Manifest `resume_count=1` preserves the original deadline
`1785909317.4176855`. The runner reused the existing `7070` valid parts,
generated finite checkpoint-bound `part_07070.npz` under the guard, and
continued to `7151/11329` at the audit. Test remains unaccessed. Resume logs
are `campaign.resume1.{stdout,stderr}.log`; the original failure logs remain
preserved separately.

ETTm1 subsequently completed all `11329/11329` checkpoint-bound raw
validation parts and the independent streaming rescore. The audit used 100
raw samples per query and produced MSE `1.8658862302054673`, MAE
`1.0028471790322042`, sample CRPS `0.8163555574578436`, D3U-style quantile
CRPS_SUM `0.5990079696181165`, and mean sample standard deviation
`0.5439943600648153`. The raw-validation metrics/result SHA256 values are
`be1881c474106335a74b88fd5d6c39a28c11227638580047f8448d14dc133e98` and
`73ffeb50ef0bafbb9b7332f42036f475b8b1eab89bea9e5fa68d352dc802eb66`.
The freeze binds the same checkpoint SHA and
`tedm_exact_zero_neutral_scale_v1`; it was completed before test access.

The continuous launcher then legally entered ETTm1 frozen test with both
`--confirm-test-access` and `--confirm-frozen-config`. Frozen-test child
PID/start ticks are `28273/4683310`; test progress reached `472/11329` at the
recorded audit, with `test_accessed=true` only after raw validation completion.
The campaign remains running in tmux session
`tedm-four-20260801T055500Z-r1` under the original deadline.

ETTm1 frozen test and its independent streaming score are now complete. Both
validation and test contain exactly `11329` contiguous raw parts, numbered
`00000` through `11328`, with 100 samples per query. The test metrics are MSE
`1.5452194679462319`, MAE `0.9187032390372071`, sample CRPS
`0.7628017912686597`, D3U-style quantile CRPS_SUM `0.8184320929502032`, and
mean sample standard deviation `0.49604884624186574`. The test metrics/result
SHA256 values are
`e0eb47d91517cc387a13be9928e68d8661849a1eebb935f05d15a09d98638b09` and
`75868583b80903a0410fe857227977dbea950fbdb6917f56745e2a87a56b3665`.
The checkpoint file, validation freeze, raw validation result and raw test
result all bind checkpoint SHA256
`2e2ceed299fda90f38037c7262b701080d70c71afe2c8518da4978812aa3a79b`.

The launcher automatically advanced through Weather train/validation. It
completed `4000` optimizer steps and `16` fixed-noise validation checks in
`3227.10 s`; step `4000` was selected with proxy loss
`0.32116209910854293`. The frozen checkpoint SHA256 is
`e8d000ff1a1dd9ac5073815ec7964c7c84b466f04e8b23e2f3b44659859608f2`
and matches the checkpoint file. Weather test remains unaccessed.

Weather raw validation completed all `5079/5079` contiguous parts and its
independent streaming score with 100 samples per query. Metrics are MSE
`1.204608010781225`, MAE `0.7629589193745624`, sample CRPS
`0.667622825693331`, D3U-style quantile CRPS_SUM `0.8445653456255643`, and
mean sample standard deviation `0.24911681219321677`. Metrics/result SHA256
values are `59f1868d920cf45de097ba8bdeaa8a2b40a5d3af6e423251aa6a179f1b872f0a`
and `f71225db12c892f01c8ad501f915a887f7106e4393e5dc51fb536512a4e84cfd`.
The freeze binds the selected checkpoint and guard and was completed before
test access.

Weather frozen test and its independent streaming score are complete. Raw
validation contains exactly `5079/5079` contiguous parts and test contains
exactly `10348/10348`, each with 100 samples per query. Test metrics are MSE
`0.9473873997238429`, MAE `0.725524872457496`, sample CRPS
`0.6558547997175657`, D3U-style quantile CRPS_SUM `0.37627563131307656`, and
mean sample standard deviation `0.18463305426814502`. Test metrics/result
SHA256 values are
`5064a2eab137d5f8778900e1c5ca596e58e7b0c6f3d088c2ecfd08a921f128f8` and
`1877a78f1366981cf582704a70e9e78a3a5a13ad2caa76b37fcf0bbbe383d63e`.
The checkpoint file, validation freeze, validation result and test result all
bind checkpoint SHA256
`e8d000ff1a1dd9ac5073815ec7964c7c84b466f04e8b23e2f3b44659859608f2`
and `tedm_exact_zero_neutral_scale_v1`.

The launcher PID `27068` was briefly stopped after a misunderstanding of the
user's request to stop Codex goal polling. The user clarified that only goal
tracking should stop; background training and testing must continue. Weather
scoring exited normally, no experiment process remains at this audit, and ECL
has not yet been created. The next action is to resume the same campaign under
the preserved deadline without conversational polling.

The launcher now supports `--start-dataset ECL` for this resume. It fails
closed unless every skipped dataset has a validation freeze, matching actual
checkpoint SHA256, complete raw validation/test results, identical metric
payloads, 100 samples, `tedm_exact_zero_neutral_scale_v1`, and exact contiguous
validation/test part coverage. Twenty focused tests pass, and the real ETTm1
and Weather skip identities validate. This avoids reloading and independently
rescoring their already audited large ensembles before ECL.

The campaign resumed at `2026-08-02T21:45:10+08:00` in tmux session
`tedm-four-20260801T055500Z-r2` with `--start-dataset ECL`. Launcher PID/start
ticks are `74603/15144632`; ECL train/validation child PID/start ticks are
`74606/15144688`. The original deadline remains
`2026-08-05T13:55:17+08:00`; resume stderr is empty, ECL test is unaccessed,
and initial training progress reached step `41/1000`. Codex goal polling is
disabled, while detached structured status/log tracking remains active.

The user then explicitly requested pausing ECL before opening a clean task to
diagnose the large TEDM paper/result gap. ECL training had already completed:
best/final step `1000`, full-validation fixed-noise proxy loss
`0.7146704039188839`, checkpoint SHA256
`e670f5bfaf4c40ff37962b348c03b1e64254cdf573f3ed5e98b5dceff146beae`,
and `test_accessed=false`. At `2026-08-02T22:04:26+08:00`, the verified ECL
raw-validation process group was terminated with `SIGTERM`; the launcher
observed child exit `-15` and closed fail-safe. No TEDM launcher, child or tmux
session remains. Exactly `144/2441` contiguous checkpoint-bound validation
parts (`part_00000.npz` through `part_00143.npz`, `5.899%`) are retained; the
last two parts were shape/finite audited. The status text still says `running`
because the sampler was interrupted between atomic progress writes, but current
process facts are authoritative. ECL test was never accessed and Traffic was
not started. Resume must reuse the frozen checkpoint and parts, beginning at
the first missing part; do not delete or regenerate them. The campaign's
original deadline is still `2026-08-05T13:55:17+08:00` and is not extended by
this pause.

Before deciding whether to resume ECL/Traffic, the next clean task is a bounded
validation-only diagnostic on the existing ETTm1 and Weather checkpoints. It
must compare the current raw stochastic SDE inference with TEDM's deterministic
ODE inference on matched validation queries, without test access, calibration,
formal-result replacement or paper edits. The purpose is to isolate whether
the inference rule explains the large gap from the paper's primarily
`seq_len=96`, `pred_len=96`, deterministic reporting. ECL/Traffic remain
paused until the diagnostic evidence is reviewed.

That bounded diagnostic is now complete. The new guarded entry point
`tools/run_tedm_sde_ode_validation_diagnostic.py` has no test/split option,
loads only the train+validation-truncated data path, verifies source,
checkpoint, formal protocol and train-only scaler identities, reads existing
SDE validation parts without regeneration, and writes ODE-only parts beneath
a distinct diagnostic root. Twenty-five focused TEDM tests passed.

Each dataset used 512 predeclared uniform validation indices including both
endpoints. The final deterministic runs match official `Trainer.evaluate()`
query batching: 128 for ETTm1 and 256 for Weather. ETTm1 checkpoint SHA256 is
`2e2ceed299fda90f38037c7262b701080d70c71afe2c8518da4978812aa3a79b`;
its same-query SDE MSE/MAE are `1.8645269732/1.0025931527`, while ODE gives
`0.7053046746/0.5531655232`, improvements of `62.17%/44.83%`. Weather
checkpoint SHA256 is
`e8d000ff1a1dd9ac5073815ec7964c7c84b466f04e8b23e2f3b44659859608f2`;
SDE MSE/MAE are `1.1998972083/0.7633882638`, while ODE gives
`0.9226731310/0.5634907614`, improvements of `23.10%/26.19%`. SDE subset
sample CRPS/CRPS_SUM are `0.8162013242/0.5984026452` for ETTm1 and
`0.6679605555/0.8465889348` for Weather. ODE has no applicable probabilistic
metrics and remains `diagnostic/non-paper-level`.

Official H=96 deterministic configuration is therefore a material part of the
paper/current-result gap, but not a sufficient explanation: the matched H=192
ODE values remain well above the official repository's corrected H=96 rows
ETTm1 `0.4596/0.4288` and Weather `0.2711/0.2802`. Those published/repository
test rows remain targets only, not protocol-matched comparisons. ECL/Traffic
have no official dataset config or paper row and are still weaker
out-of-paper extensions.

Recommendation: do not resume ECL/Traffic unchanged and do not replace the
formal raw SDE protocol with ODE. Prefer terminating the paused campaign under
its current deadline while preserving all ECL artifacts. Completing ECL and
Traffic would add protocol-matched negative baseline coverage, but current
evidence does not justify silently spending that budget; any such continuation
requires a new explicit user decision and new resource deadline. Report:
`r3ddiff_analysis/tedm_sde_ode_validation_diagnostic_2026-08-02.{md,json}`.
Ignored diagnostic output occupies about `63 MiB`; no experiment process or
tmux session remains, ECL still has `144/2441` parts, ECL test remains
unaccessed and Traffic remains unstarted.

The user then explicitly selected the complete-negative-coverage branch and
confirmed the newly stated continuous envelope: resume ECL validation from
part 144, complete ECL frozen test, then train/validate/test Traffic, and only
after all datasets finish inspect the baseline metrics. The retained campaign
limits are deadline `2026-08-05T13:55:17+08:00`, campaign cap `550 GiB`,
minimum filesystem free `250 GiB`, exclusive RTX 5070, seed `2021`, raw 100
samples, staged ECL/Traffic test access, resumable parts/checkpoints and no CPU
fallback. The remaining estimate is `36--44 h` and about `471.83 GiB` new
parts; pre-launch free space was about `775 GiB`. QQ monitoring and Codex goal
tracking remain disabled by explicit instruction.

Resume 3 launched at `2026-08-02T22:33:25+08:00` in tmux session
`tedm-four-20260801T055500Z-r3`. Launcher PID/start ticks are
`77536/15421905`; initial ECL raw-validation child PID/start ticks are
`77587/15423010`. Logs are `campaign.resume3.{stdout,stderr}.log`, structured
status is `campaign_status.json`, and launch provenance is
`resume3_launch_record.json`. The launcher verified and skipped completed
ECL training, reused all 144 existing validation parts, and wrote new parts
beginning at `part_00144.npz`; the first post-launch audit reached
`147/2441`, latest `part_00146.npz`. ECL test remains unaccessed and Traffic
remains unstarted at this snapshot.

ETTm1 large artifacts remain under
`r3ddiff_analysis/tedm_matched_336_192/campaign_20260801T055500Z/ETTm1/seed_2021/`
and are not tracked by Git.

The resumed campaign subsequently completed ECL validation/test and Traffic
training/raw validation. Traffic frozen-test sampling stopped after the host C
drive filled. Although the last atomic status claimed `2319/3317`, artifact
inspection found `part_02316.npz` through `part_02318.npz` were zero bytes;
the authoritative reusable prefix is therefore exactly `2316/3317`, through
`part_02315.npz`. The zero-byte files remain in place as failure evidence.

The user confirmed a split-storage recovery after a WSL mount audit showed
only about `3.2 GB` free on C, while E had about `168.2 GiB` free. Existing
parts were not moved or copied. E now contains 2316 lightweight links to the
valid canonical prefix, and newly generated parts will be physical files under
`/mnt/e/r3ddiff_artifacts/tedm_matched_336_192/campaign_20260801T055500Z/Traffic/seed_2021/raw_test_parts/`.
The first missing part is `part_02316.npz`; estimated new storage is about
`60.5 GiB`. E-drive atomic rename passed, its stop reserve is `100 GiB`, the
combined campaign cap remains `550 GiB`, and the original deadline remains
`2026-08-05T13:55:17+08:00`.

External recovery launched in tmux `tedm-traffic-external-20260804` at
`2026-08-04T08:57:50+08:00`. Wrapper PID/start ticks are `2612/116410` and
child PID/start ticks are `2639/122603`. It uses the unchanged Traffic
checkpoint SHA256
`793e58b5961d797521532ce70e72ffd2ff72e59cbf363db187875f752bbe113c`,
seed `2021`, stochastic raw SDE and 100 samples. The runner first traverses and
validates the linked prefix before writing new E-drive parts, so structured
progress temporarily restarts from one. Initial traversal reached `257/3317`;
both wrapper and child stderr were empty. Run identity is recorded in
`external_resume_launch_record.json`; no QQ monitor or Codex goal tracking is
used per explicit instruction.

The external Traffic recovery subsequently completed normally, and the TEDM
campaign now records `status=four_dataset_frozen_test_complete` at
`2026-08-04T17:06:57+08:00`. No TEDM launcher, child or tmux session remains.
The final combined physical size recorded by the campaign is
`551,361,082,442` bytes: `484,429,301,526` canonical bytes plus
`66,931,780,916` external physical bytes. The external Traffic view contains
exactly `2316` links to the valid canonical prefix and `1001` physical parts,
forming `3317/3317` logical test parts. The three zero-byte canonical files
remain preserved outside that logical view as failure evidence.

The four existing raw-result files report complete 100-sample test coverage:

| Dataset | Rows | MSE | MAE | sample CRPS | CRPS_SUM |
| --- | ---: | ---: | ---: | ---: | ---: |
| ETTm1 | 11329 | `1.5452194679` | `0.9187032390` | `0.7628017913` | `0.8184320930` |
| Weather | 10348 | `0.9473873997` | `0.7255248725` | `0.6558547997` | `0.3762756313` |
| ECL | 5069 | `1.3084061618` | `0.9232632475` | `0.7047624213` | `0.7708173226` |
| Traffic | 3317 | `1.6905333316` | `0.8894965164` | `0.6719955222` | `0.8192679507` |

These values are transcribed from the campaign's own frozen raw result files.
Per the user's explicit instruction not to perform an independent audit, this
closure did not reaggregate raw parts or independently recompute baseline
metrics. No calibration, protocol change, CPU fallback or paper work occurred.
The formal raw SDE outputs remain authoritative; the earlier ETTm1/Weather ODE
results remain diagnostic/non-paper-level only.

The user then authorized staging only the largest per-dataset transfer package,
Traffic, on the WSL-mounted F drive. The package completed under
`/mnt/f/r3ddiff_transfer_20260804/Traffic/` with status `complete`. It contains
the exact Traffic CSV plus the complete Traffic reproduction artifacts for
SimDiff, RAFT, SARAF and TEDM. TEDM's logical raw-test directory uses the 2316
valid canonical-prefix files through the external links and the 1001 physical
E-drive continuation files, while retaining the three zero-byte canonical
files under a distinct failure-evidence path. No source artifact was moved,
deleted or overwritten, and no ETTm1, Weather or ECL transfer package was
created.

The archive is split into 15 volumes named
`r3ddiff_Traffic_336_192_seed2021.tar.zst.part-00` through `part-14`: 14
volumes are exactly 20 GiB and the tail is `714,745,024` bytes. Total archive
size is `301,362,455,744` bytes (`280.666 GiB`). `MANIFEST.json` and
`SHA256SUMS` contain all volume identities; the checksum index itself has
SHA256 `5871809804492e171adbaf486d72a07febbf4a0c3d1bb6021c7ec9a92f0a61e0`.
The packaging pipeline and all 15 per-volume SHA256 calculations completed;
tar/zstd/split stderr logs are empty, no partial volume remains, and a
lightweight manifest/name/size/checksum-index/zstd-magic consistency check
passed. F-drive free space after completion is `80,626,880,512` bytes
(`75.090 GiB`). Report:
`r3ddiff_analysis/traffic_transfer_to_f_result_2026-08-04.md`.

Source audit for later migration: RAFT commit `bfe2320`, SARAF `d3eee1b` and
TEDM `1d65888` are clean GitHub clones and were not packaged. SimDiff commit
`36bc151` is dirty. Its essential reproduction change is the streaming test
path in `exp/exp_long_term_forecasting.py`, which accumulates metrics without
materializing/writing complete `pred.npy` and `true.npy` arrays and adds batch
progress. Additional local changes provide the RTX-5070/Torch-2.7 environment,
script GPU/batch/worker overrides, executable bits and helper entry points.
Caches, checkpoints, logs, results and `__pycache__` are runtime artifacts.
The SimDiff streaming patch and environment record should be preserved in a
dedicated SimDiff commit or patch before relying on a fresh GitHub clone for
large ECL/Traffic reruns; no external-repository commit was made in this stage.

After the user freed additional F-drive space and explicitly requested the two
packages that fit, ETTm1 and Weather were staged beneath
`/mnt/f/r3ddiff_transfer_20260804/` as compressed split archives. This was a
safe copy/staging operation: no source artifact was moved, deleted or
overwritten. Both packages contain their exact CSV, complete SimDiff/RAFT/SARAF
and TEDM dataset artifacts, TEDM campaign metadata, and all dataset-specific
SDE/ODE diagnostic caches. Source repositories remain unpackaged.

ETTm1 consists of two volumes totaling `11,385,650,593` bytes (`10.604 GiB`);
SHA256 of its `SHA256SUMS` is
`7a8801555f6e0a6a06d205dff3c856f6ab4f0bd3bb7d76c34efc16a5c4d7cd83`.
Weather consists of three volumes totaling `22,555,726,775` bytes
(`21.007 GiB`); SHA256 of its `SHA256SUMS` is
`0f5782cbddd1e19b030fe5430cdded6a25aed89624930f5d83517ea39b3944bd`.
All per-volume SHA256 values were calculated, all six tar/zstd/split stderr
logs are empty, no partial file remains, and lightweight manifest/name/size/
checksum-index/zstd-magic checks passed. Final F-drive free space is
`83,713,830,912` bytes (`77.962 GiB`). ECL remains unstaged and cannot fit in
the available space as a complete package. Report:
`r3ddiff_analysis/ettm1_weather_transfer_to_f_result_2026-08-04.md`.

The user explicitly requested deleting source artifacts already preserved in
the verified F-drive packages. Fourteen exact targets were removed: the
SimDiff, RAFT, SARAF and TEDM ETTm1/Weather/Traffic artifact directories, the
dataset-specific TEDM SDE/ODE diagnostic cache directory, and the external
E-drive TEDM Traffic directory. This removed about `298.13 GB` (`277.7 GiB`)
from the WSL root filesystem and `66.93 GB` (`62.3 GiB`) from E. Root free
space is now `695,301,443,584` bytes (`647.5 GiB`), and E free space is
`143,529,050,112` bytes (`133.7 GiB`).

The deletion did not touch F-drive archives, GitHub source repositories,
ETTm1/Weather/Traffic CSV files, shared TEDM campaign metadata, any ECL
artifact, or the user-owned PID files. All exact deletion targets were verified
absent and every preserved boundary path was verified present. The deleted
artifacts are no longer locally recoverable except by extracting the F-drive
archives. Report:
`r3ddiff_analysis/transferred_source_cleanup_result_2026-08-04.md`.

After the user expanded Windows C and explicitly requested continuing the
remaining copy, the complete ECL package was staged at
`/mnt/c/Users/shann/Desktop/r3ddiff_transfer_20260804/ECL/`. It contains the
exact ECL CSV and complete ECL artifacts for SimDiff, RAFT, SARAF and TEDM;
source repositories remain unpackaged. The archive has 17 10-GiB-split
volumes totaling `172,416,130,577` bytes (`160.575 GiB`). SHA256 of
`SHA256SUMS` is
`a9f7a77852c4dfd6ac8c870fa9160d6a89d71d231895e295ae141a3b0274e389`.

All final volumes were reread for SHA256. Manifest count/name/size/digest
consistency, actual sizes, zstd magic and absence of partial files passed; all
pipeline stderr logs are empty. Windows C has `144,224,063,488` bytes
(`134.319 GiB`) available after completion. The reused script's manifest field
`f_drive_free_bytes_after` refers to this C filesystem for this run. All four
ECL source artifact roots remain present and unchanged; they must not be
deleted until the user separately confirms the main-server copy and explicitly
requests source cleanup. Report:
`r3ddiff_analysis/ecl_transfer_to_c_desktop_result_2026-08-05.md`.

The user subsequently clarified that transferred source artifacts should be
deleted locally even for ECL. Before deletion, the ECL desktop package was
rechecked as `complete` with 17 volumes and `172,416,130,577` bytes, and the
SHA256 of `SHA256SUMS` remained
`a9f7a77852c4dfd6ac8c870fa9160d6a89d71d231895e295ae141a3b0274e389`.
No experiment process was running and none of the four targets contained a
Git-tracked file.

The SimDiff, RAFT, SARAF and TEDM ECL artifact roots were then permanently
deleted. Their measured apparent total was `187,196,355,019` bytes
(`174.340 GiB`). The ECL transfer package, ECL CSV, shared campaign metadata,
source repositories, SimDiff modification bundle, other three dataset
packages and user-owned PID files remain present. Root-filesystem available
space is now `881,597,026,304` bytes (`821.051 GiB`). All four datasets'
local reproduction artifacts now require recovery from their verified split
archives. Report:
`r3ddiff_analysis/ecl_transferred_source_cleanup_result_2026-08-05.md`.

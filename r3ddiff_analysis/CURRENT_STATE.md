# R3D-Diff Current State

Updated: `2026-08-10T01:40:00Z`

这是新 task 的权威状态入口。完整历史保存在 `experiment_log.md`，但默认不要求通读。

## Repository State

- Canonical artifact workspace: `/root/coding/Time-Series-Library`
- Main branch: `main`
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

The user explicitly replaced infeasible full Traffic RATD reproduction with a
one-day resource-capped diagnostic. The frozen protocol retains all 862
channels, `336/192/M`, seed `2021`, raw 100 samples and 50 diffusion steps,
while limiting train/validation/test to deterministic q512/q16/q32 subsets.
Exact RMA feature-axis chunking plus BF16 made the stock quadratic interaction
fit on two RTX 3090 GPUs; output and input-gradient equivalence to the
full-materialization equation were tested before execution.

The continuous chain completed normally under
`r3ddiff_analysis/ratd_matched_336_192/Traffic/seed_2021/20260809T033500Z_resource_capped_q512_q16_q32/`.
It ran from `2026-08-09T03:36:45Z` to `19:02:30Z` (about `15 h 25 m 45 s`),
used `3,706,933,726` bytes, and stayed inside the `24 h / 12 GiB` envelope.
Training selected epoch `8` by balanced single-timestep validation proxy loss
`0.24451249967023614`; checkpoint SHA256 is
`666aba32a4912b7b2a434a9c9455ed2b76508e001d379c0916516f1a1d67cca9`.
Validation q16 completed all `8/8` parts and `16/16` queries before test access;
its raw metrics were MSE `182.52555605245945`, MAE `6.529047683515202`, sample
CRPS `4.585001377893434`, D3U-style CRPS_SUM `7.588717373710849`, and PICP90
`0.7016797932376256`.

The frozen diagnostic test then completed all `16/16` parts and `32/32`
predeclared queries. Same raw-100 ensemble metrics are MSE
`630.3032132153905`, MAE `17.150108390507178`, sample CRPS
`11.586202181102873`, D3U-style CRPS_SUM `19.809898020415822`, PICP90
`0.6112221985571346`, and mean sample standard deviation
`19.5976930221475`. Independent streaming verification found every sample,
target and mean finite with shape tail `(100,192,862)` and exact ordered query
SHA256 values `73870e...5ae2` (validation) and `65a359...a4c8` (test). References
and scaling remain train-only; no calibration or CPU fallback was used.

This is permanently `RATD_adapter_reproduction` / `fixed_query_diagnostic`,
with `paper_level_eligible=false` and `comparison_unit_eligible=false`; it
cannot enter the formal probability comparison denominator. The authoritative
wrapper and corrected monitor status both reached `complete`. The initial
monitor registration had emitted one false early completion notification;
the corrected continuous job later classified complete but retained a null
notification field, so final completion is established from the outer status,
completion marker and independent artifact audit rather than QQ delivery.
Lightweight result:
`r3ddiff_analysis/ratd_traffic_resource_capped_diagnostic_result_2026-08-10.json`.

The frozen baseline reproduction inventory has now been reconciled using the
restored artifacts and tracked result summaries. Under the user's explicit
counting rule that partial reproduction still counts at method level, all
`10/10` baseline methods are reproduced: D3U, NsDiff, RATD, TEDM, PatchTST,
Naive Retrieval, Residual Diffusion without Retrieval, RAFT, SimDiff, and
SARAF. Across four datasets, `37/40` method-dataset cells have some local
evidence. The only absent cells are Naive Retrieval on Weather, ECL, and
Traffic.

This operational label does not change evidence eligibility. D3U and NsDiff
have four complete raw-100 rows; RATD has full ETTm1/Weather rows plus ECL q128
and Traffic q32 diagnostics; TEDM has four full raw-100 campaigns but retains
`paper_level_eligible=null`; PatchTST is a four-dataset point anchor;
No-Retrieval has three full rows plus ECL q2048; RAFT/SimDiff/SARAF are four-
dataset point-only baselines; Naive Retrieval remains ETTm1 diagnostic only.
Report:
`r3ddiff_analysis/baseline_reproduction_completeness_336_192_2026-08-10.md`.

The ECL fast-recovery run is no longer running. A second server reboot occurred
after epoch `18`; live verification on `2026-08-06` found no RATD wrapper,
Python process, or training tmux. The stale structured status ended at epoch
`19` train batch `1440/4472` at `2026-08-05T07:52:16Z`; this partial epoch is
excluded. No automatic restart, CPU fallback, test access, AMP, or calibration
occurred.

Completed comparable balanced-proxy rows are epochs `14--18`. Epoch `16` is
the selected deadline checkpoint with proxy loss `0.157357888904792`, path
`r3ddiff_analysis/ratd_matched_336_192/ECL/seed_2021/20260805T022256Z_adapter_fast_recovery_dual3090/checkpoints/best_epoch_016.pth`,
and SHA256
`7f2d5201361b3b6e5d5831996a098bbea6882d7829b6e96727383a875b7ed36c`.
Epochs `17/18` did not improve (`0.16181733188297964` /
`0.1610641287570489`), leaving early-stop counter `2/5`. Exact continuation is
still preserved by `last_training_state.pth`, SHA256
`e815df8201ed66488ec07fd058ac897e9b3f7ec2893268c200c2ec1159722d2b`,
with `next_epoch=19`, optimizer/scheduler state, and best epoch `16`. The user
approved stopping at the current deadline checkpoint without resuming epoch
`19`; this does not create a full validation freeze.

Because full ECL raw-100 validation/test projects to roughly `13.25/27.5`
ideal dual-3090 days, the user approved the submission-deadline resource
protocol in
`r3ddiff_analysis/ratd_submission_deadline_protocol_2026-08-06.json`. ECL will
use predeclared equal-width fixed query sets: `64/2441` validation queries then,
only after diagnostic validation completion, `128/5069` test queries. Both
retain raw `100` samples, `50` diffusion steps, seed `2021`, no AMP, no
calibration, and train-only retrieval, but must be labeled
`fixed_query_diagnostic`, `paper_level_eligible=false`, and
`comparison_unit_eligible=false`. They write diagnostic-specific markers and
cannot be promoted to full-test or enter the probability comparison-unit
denominator. Query identities were frozen without reading test values in
`ratd_ecl_deadline_validation_queries_2026-08-06.json` and
`ratd_ecl_deadline_test_queries_2026-08-06.json`.

The matched runner now supports identity-bound fixed query files and separate
diagnostic validation/test markers, preserves actual split query IDs in parts,
and resolves the fast-recovery run's external read-only full train/validation
reference cache. A no-test loader check passed with `64` rows, `32` batches,
first/last validation IDs `19/2421`, exact query SHA256, train-only references,
and `test_dataset_instantiated=false`.

The ECL fixed-q64 raw-100 validation diagnostic completed normally after
launching at
`2026-08-06T03:05:32Z` under
`r3ddiff_analysis/ratd_matched_336_192/ECL/seed_2021/20260806_deadline_validation_diagnostic_q64_dual3090/`.
Wrapper PID/start ticks are `107011/6910317`, timeout PID `107019`, Python PID
`107021`, and tmux is
`ratd-ecl-deadline-valdiag-q64-20260806T030358Z`. QQ direct send passed, the
daemon was restored in tmux `training-completion-monitor`, and monitor job
`ratd-ecl-deadline-valdiag-q64-20260806T030358Z` checked `complete` and sent QQ
at `2026-08-06T11:14:21Z`. Outer status is exit `0`, reason
`diagnostic_validation_complete`. Exact coverage is `32/32` parts and `64/64`
predeclared queries, first/last IDs `19/2421`; output is about `1.6 GiB`.
Marker SHA256 is
`a0794b21724c2d7ee34ca76ef7beff76875be7ecf5d3d266b1e203646051b4e8`.
Same-ensemble diagnostic metrics are MSE `0.2550170003191828`, MAE
`0.327717152711387`, sample CRPS `0.281264781377521`, D3U-style CRPS_SUM
`0.1732313555343799`, and PICP90 `0.37273529781606957`. Every part is finite
and its actual query IDs exactly match the frozen int64 SHA. Checkpoint epoch
`16`, checkpoint/query/reference/scaler identities, train-only retrieval,
`test_access=forbidden`, `test_dataset_instantiated=false`, and both
eligibility flags were reverified. This completion authorizes only the
predeclared 128-query diagnostic test, never a full or paper-level test.

The authorized ECL fixed-q128 raw-100 test diagnostic completed normally under
`r3ddiff_analysis/ratd_matched_336_192/ECL/seed_2021/20260806_deadline_test_diagnostic_q128_dual3090/`.
It started at `2026-08-06T11:19:17Z`, wrote the completion marker at
`2026-08-07T03:29:45Z`, and the outer wrapper ended with exit `0`, reason
`diagnostic_test_complete`, at `03:30:15Z`. Former wrapper PID/start ticks were
`237861/9872862`; no matching process remains. QQ job
`ratd-ecl-deadline-testdiag-q128-20260806T111821Z` reports `complete` and sent
the completion notification at `03:29:51Z`.
The completed run root is `3,250,434,938` bytes (about `3.03 GiB`), below the
`6 GiB` hard limit; launch-to-marker time was about `16 h 10 m 28 s`, below
the `28 h` hard limit.

Independent verification loaded all `64/64` NPZ parts and found exact
`128/128` coverage, finite samples/targets with shape `(B,100,192,321)`, and
actual query int64 SHA256
`e71fce72d8ed4949a28cd5c013b11b5eb3307021f3919e2c5a64c2cc8c46f1f3`,
exactly equal to the frozen query file in order (`19..5049`, 128 unique IDs).
The epoch-16 checkpoint SHA256 remains
`7f2d5201361b3b6e5d5831996a098bbea6882d7829b6e96727383a875b7ed36c`;
the validation-diagnostic marker SHA256 remains
`a0794b21724c2d7ee34ca76ef7beff76875be7ecf5d3d266b1e203646051b4e8`.
References are train-only, the scaler is train-only, and no AMP or calibration
was used. Same raw-100 ensemble diagnostic metrics are MSE
`0.32688054414553064`, MAE `0.39241554581116295`, sample CRPS
`0.3426926794799813`, D3U-style CRPS_SUM `0.28740059396648815`, PICP90
`0.3058699214693666`, and mean sample standard deviation
`0.109495141919652`. This remains permanently
`fixed_query_diagnostic`, `paper_level_eligible=false`, and
`comparison_unit_eligible=false`.

The approved Traffic no-test batch-1 capacity gate failed closed with a real
CUDA OOM and is a resource **NO-GO**. Run root:
`r3ddiff_analysis/ratd_matched_336_192/Traffic/seed_2021/20260807T033922Z_capacity_gate_dual3090/`.
It ran only one exact `nearest_train_history` train-batch forward/backward
attempt on `cuda:0`, batch `1`, no AMP, with test access forbidden and no test
dataset/loader construction. At RATD RMA feature-axis attention `einsum`, the
process had `22.70 GiB` in use (`22.13 GiB` PyTorch allocated) on a
`23.69 GiB` device, only `1008.44 MiB` free, and failed while requesting
another `1.42 GiB`. Outer status is exit `1`, reason `resource_no_go`, ended
`2026-08-07T03:40:59Z`; no capacity result marker or checkpoint was written,
and no training started. QQ job `ratd-traffic-capacity-20260807T033922Z`
classified/notified `failed`. Both RTX 3090 devices returned idle with about
`24.25 GiB` free. Per the frozen deadline protocol, do not retry by changing
feature interactions, enabling AMP, reducing semantics, using CPU, training,
or accessing Traffic test. Lightweight result:
`r3ddiff_analysis/ratd_traffic_capacity_gate_result_2026-08-07.json`.

The current dual-RTX-3090 Weather full-test gate completed normally but issued
a throughput **NO-GO** under the frozen `48 h` hard limit. Gate root:
`r3ddiff_analysis/ratd_matched_336_192/Weather/seed_2021/20260807T034654Z_adapter_frozen_test_gate_rows8_b8_c50_dual3090/`.
It used the exact epoch-1 checkpoint, raw `100`, 50 steps, batch `8`, chunk
`50`, no AMP/calibration, and train-only references for 8 test queries. The
part is finite and is correctly labeled `frozen_test_resource_gate`, with
both eligibility flags false. Outer wall time was `203 s`; runner-active wall
was `190 s`. At `1294` full-test parts this projects to `72.96 h` conservatively
or `68.29 h` before outer overhead, already above `48 h` before full scoring.
Peak GPU memory was `19787/19649 MiB`, leaving a safe memory margin; maxima
were `80/78 C`, `100%` utilization, with no NVML/CUDA error. QQ job
`ratd-weather-gate-20260807T034654Z` completed and notified. The full
`10348`-query test was therefore not launched. Starting it now requires an
explicit expansion to a recommended `80 h` hard time limit while retaining the
existing `24 GiB` disk cap and all frozen semantics. Lightweight result:
`r3ddiff_analysis/ratd_weather_dual3090_frozen_test_gate_result_2026-08-07.json`.

The user-authorized bounded validation-only acceleration equivalence gate
failed closed under
`r3ddiff_analysis/ratd_matched_336_192/Weather/seed_2021/20260807T040334Z_validation_acceleration_gate_q64_dual3090/`
`ratd-weather-accel-q64-20260807T040334Z`. The eager FP32 baseline completed
all `64/64` fixed Weather validation queries in 8 finite raw-100 parts, with
sampling wall `1770.21 s`; query SHA256 exactly matches the frozen q64 set.
Its diagnostic metrics are MSE `0.8619653724488758`, MAE
`0.5418221988375225`, sample CRPS `0.4451777315518213`, and CRPS_SUM
`0.9529023654836731`. These metrics are acceleration-gate evidence only.

The next `compile_fp32` variant failed during its first validation-only compile
warm-up, before writing any sample part. `torch.compile` wrapped RATD's
`diff_RATD`, then `nn.DataParallel` replication produced a replica whose
compiled forward could not resolve `input_projection`, raising
`AttributeError`. This is a compile/DataParallel integration failure, not OOM,
NaN, model/data failure, or protocol evidence. `compile_tf32` never ran. The
suite stopped after `1807.42 s`, used `106,366,706` bytes, and stayed inside
`3 h / 1 GiB`; both GPUs are idle. QQ classified/notified the vanished wrapper
as `stopped`, while the authoritative suite status is `failed`. No backend was
selected, no test data were accessed, and no full test is authorized. A retry
requires explicit user approval and a corrected per-GPU process design rather
than the failed `torch.compile` plus `nn.DataParallel` path. Lightweight
result: `r3ddiff_analysis/ratd_weather_validation_acceleration_gate_failure_2026-08-07.json`.

After explicit user approval, the corrected validation-only retry ran under
`r3ddiff_analysis/ratd_matched_336_192/Weather/seed_2021/20260807T045712Z_validation_acceleration_gate_q64_twoprocess_dual3090/`.
It replaces `nn.DataParallel` with two independent single-GPU worker processes,
each compiling only its local RATD model. The first stage is an exact-shape
compile-FP32 smoke with 4 frozen validation queries per GPU; only if both
workers complete does the suite run eager FP32, compile FP32, and compile TF32
on two contiguous 32-query shards of the same frozen q64 set. Protocol and
acceptance remain raw 100, 50 steps, seed 2021, batch 4/chunk 50 per worker,
no AMP/calibration/test access, speedup at least `1.52x`, and each metric delta
at most 1%. The shared hard envelope remains `3 h / 1 GiB`, including compile
caches. Wrapper PID/start ticks are `509271/16223810`; tmux and QQ job are
`ratd-weather-accel-twoproc-q64-20260807T045712Z`. QQ checked it `running` at
`2026-08-07T04:58:15Z`, then classified/notified `stopped` after a lightweight
aggregation exception.

The compile-FP32 smoke itself succeeded on both GPUs. Per-worker compile
warm-ups were `177.53/177.28 s`; measured 4-query sampling was
`152.75/146.33 s`, finite and complete. The two-process eager-FP32 q64 control
also completed both `32/32` shards and all 16 finite parts. Its slower worker
defines sampling wall `1808.11 s`; aggregate metrics are MSE
`0.864040073894319`, MAE `0.5403328131115626`, sample CRPS
`0.4437735403151739`, and CRPS_SUM `0.9525224359111107`.

The suite failed only because the lightweight aggregator tried to read device
metadata from the worker completion marker's nonexistent `audit` field instead
of its manifest, raising `KeyError: audit`. The aggregator was corrected and
successfully rescored the existing eager caches without resampling.
`compile_fp32` q64 and `compile_tf32` q64 have not started, so no backend is
selected. Root size is `205,574,083` bytes and elapsed suite wall was
`2178.24 s`, inside the original limits. Resuming only the two remaining q64
variants requires explicit approval; it may reuse the completed smoke/eager
control under the original cumulative `3 h / 1 GiB` cap. No test access or
full-test authorization occurred. Lightweight result:
`r3ddiff_analysis/ratd_weather_twoprocess_acceleration_partial_2026-08-07.json`.

The explicitly approved resume completed normally at
`2026-08-07T06:45:06Z`; QQ job
`ratd-weather-accel-resume-20260807T060456Z` reports `complete` and notified.
Independent verification streamed every part for eager FP32, compile FP32,
and compile TF32: each has exact `64/64` frozen-query coverage in 16 finite
raw-100 parts, exact q64/checkpoint identities, train-only retrieval, no test
loader, and the intended backend/TF32 flags. Independently recomputed metrics
exactly match all aggregate markers.

Compile FP32 took `1341.06 s`, speedup `1.3483x`, and failed the frozen
`1.52x` speed threshold despite negligible metric deltas. Compile TF32 took
`715.37 s`, speedup `2.5275x`; its maximum relative metric delta versus eager
was only `0.00006612` (`0.006612%`), below the 1% limit. It is therefore the
validation-frozen Weather inference backend. Projected full outer time is
`28.87 h`, below the existing `48 h` envelope. Cumulative gate wall was
`4559.34 s` and root size `588,047,673` bytes, both within `3 h / 1 GiB`.
No test access occurred. The freeze is recorded in
`r3ddiff_analysis/ratd_weather_inference_backend_freeze_2026-08-07.json`.
This selection does not itself authorize or launch full test; a resumable
two-worker frozen-test runner and explicit launch decision are still required.

The user-authorized Weather full raw-100 frozen test under the frozen
compile-TF32 backend completed normally under
`r3ddiff_analysis/ratd_matched_336_192/Weather/seed_2021/20260807T081538Z_adapter_frozen_test_compile_tf32_dual3090/`.
It ran from `2026-08-07T08:16:59Z` to `2026-08-08T15:53:27Z`, with cumulative
wall `113788.706 s` (`31.61 h`) and `17,356,914,722` bytes, inside the frozen
`48 h / 24 GiB` limits. Both independent workers completed exactly
`1294` immutable parts and `5174` contiguous queries; global coverage is
`2588/2588` parts and `10348/10348` ordered IDs `0..10347`, query SHA256
`0b8cf42d5ff303bcc6ec7760377fc4b5794304d7279b87b7968b8bcfe44757cc`.
Every part carries its post-sampling CUDA RNG state. QQ job
`ratd-weather-full-compiletf32-20260807T081538Z` classified and notified
`complete`.

Independent verification streamed every part, confirmed finite float32
`(B,100,192,21)` samples and `(B,192,21)` targets, exact part/query order,
CUDA RNG state, checkpoint/data/train-only scaler/reference identities, and
compile-TF32/no-AMP semantics. Recomputed same-ensemble metrics exactly match
the completion marker: MSE `0.49937491502918135`, MAE
`0.4599649909069541`, sample CRPS `0.36348831049020774`, D3U-style CRPS_SUM
`0.6131784374283747`, PICP90 `0.5094123078380302`, and mean sample standard
deviation `0.2752338401869613`. This raw result is full/paper/comparison-unit
eligible but remains labeled `RATD_adapter_reproduction`, not faithful
official RATD. Lightweight verification:
`r3ddiff_analysis/ratd_weather_compile_tf32_full_test_result_2026-08-08.json`.

Weather is no longer pending: its formal full RATD adapter test is complete.
Traffic remains limited to the recorded no-test batch-1 capacity NO-GO; do not
train it or access its test split under the failed resource gate.

The external branch `simdiff-matched-preflight` has been merged into `main`.
The source tip is `e7d0d9f`, the isolated integration commit is `e0cf75b`, and
the main merge commit is `d41c392`. This imports the completed matched work for
SimDiff, RAFT, SARAF, and TEDM, including runners, launchers, tests, protocols,
audits, lightweight result summaries, and the original branch history. The
newer main-worktree `CURRENT_STATE.md`, `NEXT_TASK.md`, canonical workspace
path, and RATD history remained authoritative; the external experiment-log
history was appended rather than discarded.

All four verified transfer packages from
`/root/coding/r3ddiff_transfer_20260804` were restored into the canonical
workspace without re-hashing the archives, as requested. The 37 source volumes
(`507,719,963,689` compressed bytes) and four manifests remain intact. All 16
model/dataset directories are present under the canonical SimDiff, RAFT,
SARAF, and TEDM campaign roots. Restored sizes are `606,730,299` bytes for
SimDiff, `64,440,658` for RAFT, `170,374,156` for SARAF,
`551,361,134,403` for TEDM, plus `57,463,297` bytes of TEDM SDE/ODE diagnostic
caches. The temporary staging root was removed after success.

The first restore process failed closed during ETTm1 placement after a
duplicate temporary-directory `rmdir`; it did not overwrite targets. The
idempotent fix resumed from already placed ETTm1 files, then completed Weather,
ECL, and Traffic. Resume PID/start ticks were `582845/28880464`; QQ job
`r3ddiff-restore-20260808` classified and notified `complete` at
`2026-08-08T18:34:32Z`. Lightweight record:
`r3ddiff_analysis/external_baseline_restore_result_2026-08-08.json`.

The transfer archives explicitly excluded the external source repositories.
The restored artifacts and Git-tracked matched runners/results are complete,
but RAFT/SARAF equivalence tests that import `/home/epoc/coding/RAFT` or
`/home/epoc/coding/SARAF` cannot run on this server until those repositories
are separately provisioned. This does not invalidate the transferred finished
artifacts, but it is an execution-environment limitation.

The server has switched to two NVIDIA GeForce RTX 3090 GPUs (`24576 MiB`
each). NVML, PyTorch CUDA discovery, and direct allocations on `cuda:0` and
`cuda:1` passed. ECL support is restored in the matched runner with local data
SHA256 `7e45845d54c5219bad0ae6bc1b5316cf8ff9cead5d33fa998a5a51c2e4a497ad`,
`26304` rows, `321` channels, split ranges train `[0,18412]`, validation
`[18076,21044]`, test boundary `[20708,26304]`, and window counts
`17885/2441/5069`. Train-only scaler mean/std hashes are
`121a80881f03ec6b204298bf392658d21a5b0ab3cfa75a47f752d6206dfd0e38` /
`dbfac006310f5f1775f137de1e03dee43db080249f6aac6fca8baec00e440ca0`.
Final-SHA preflight and disabled/nearest-reference loader smokes passed;
nearest-reference audit records train self exclusion, validation-to-train-only
retrieval, and no test dataset/loader construction.

ECL real-config CUDA gates passed without AMP. Single-GPU batch-1 and batch-2
forward/backward peaks were about `9447 MiB` and `18769 MiB` allocated. A
single-row raw 100-sample forward smoke with chunk `4` completed in
`15m37.9s`, shape `(1,100,192,321)`, and peak allocated memory about
`14717 MiB`. A two-GPU one-epoch train/validation smoke completed normally in
about `15m51s`; its QQ job recorded `complete` and `QQ notification sent`.
An exact total-batch-4 deferred-audit smoke also passed. These are diagnostic
only and their metrics are not paper-level results.

The superseded original ECL proxy-only train/validation attempt ran under
`r3ddiff_analysis/ratd_matched_336_192/ECL/seed_2021/20260802T000030Z_adapter_trainval_dual3090/`.
It was labeled `RATD_adapter_reproduction`, used `336/192/M`, seed `2021`, two
RTX 3090 devices, train/validation batch `4`, `50` epochs, patience `10`,
validation-only proxy diffusion-loss selection, nearest-train-history
conditioning, no AMP, and no test access. Its wrapper/Python/tmux/QQ identities
ended in the first server reboot and are not current processes. Its complete
`17885/2441` train-only reference cache is retained read-only by the selected
deadline diagnostic. It did not write `training_complete.json` or
`validation_freeze.json`. Weather frozen test remains deferred.

The ETTm1 RATD adapter frozen test is complete under
`r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/20260731T004749Z_adapter_frozen_test/`.
Coverage is `11329/11329` rows in `355` parts. The same raw 100-sample
ensemble gives MSE `0.9555176697319944`, MAE `0.7334442388245296`, sample
CRPS `0.6631295612963539`, D3U-style CRPS_SUM `1.0927050170782353`, and
PICP90 `0.21710066926850183`. The result is labeled
`RATD_adapter_reproduction`, not faithful official RATD; no post-hoc
calibration was used.

Weather support is now implemented in
`tools/run_ratd_matched_336_192.py`. Verified local identity is
`/root/coding/dataset/weather/weather.csv` SHA256
`34ee981d07313e51da2a50bb600072c8ae4a69cb4b0651f4cb93a069d7a2ba63`,
`52696` rows, `21` channels, split ranges train `[0,36887]`, validation
`[36551,42157]`, test `[41821,52696]`, and window counts
`36360/5079/10348`. The runner-specific float64 train-only scaler mean/std
hashes are
`7796a7bad42925747c2c2fe7d6d7fb92f820da719c5655d41b8e44f3804b9160` /
`0c07fbdc2b0d1cd44e4139a70afc46484ffdab7b7a2a30447631c0cab7a7494f`.
The runner now validates dataset shape/window identities, reference-index
file shapes and hashes, and validation-freeze dataset/protocol/scaler/
reference identity before test access.

Weather preflight, disabled/nearest-reference loader smokes, nearest-reference
forward smoke, and a one-epoch four-GPU train/validation smoke passed. The
smoke freeze is under
`r3ddiff_analysis/ratd_matched_336_192/Weather/seed_2021/smoke_adapter_trainval_20260731/`;
it is diagnostic only. All no-test checks record test access forbidden,
train self-reference excluded, and validation queries retrieving train memory
only. AMP remains disabled.

Formal Weather RATD adapter training completed under
`r3ddiff_analysis/ratd_matched_336_192/Weather/seed_2021/20260731T174727Z_adapter/`.
It uses `seq_len=336`, `pred_len=192`, `features=M`, `samples=100`, seed
`2021`, `cuda:0,1,2,3`, batch/validation batch `32`, `50` epochs, patience
`10`, validation-only proxy diffusion-loss checkpoint selection,
`nearest_train_history`, sample chunk `25`, no AMP, and no test access. It
ran `12` validated epochs, reached early stopping `10/10`, and selected epoch
`1` by proxy loss `0.15040459290666125`; checkpoint SHA256 is
`f54940793e6c4093d99ee2fe7f41cf9819de16734e2d740a5268de6486dfdb1b`.
The subsequent full raw 100-sample validation audit OOMed on GPU 0 before
writing `validation_freeze.json`. The original supervisor therefore failed
closed with `training_stopped_without_validation_freeze`; Weather test was
not opened and no frozen-test directory was created. QQ sent both failure
notifications at `2026-07-31T21:12:48Z/21:12:49Z`.

The user authorized checkpoint-only recovery without retraining. The runner
now has a no-test, resumable `validation-audit` command that binds the
training history, selected checkpoint, full train-only reference cache, data,
scaler, and runner identities; it writes immutable validation sample parts
before raw scoring. Two-row single-GPU and eight-row four-GPU smokes passed.
The exact formal recovery configuration is recorded in
`r3ddiff_analysis/ratd_weather_validation_audit_recovery_protocol_2026-08-01.json`:
batch `8`, sample chunk `10`, four GPUs, no AMP, `5079` rows, raw 100 samples,
test forbidden, expected `16--22 h`, hard `30 h`, expected `8 GiB`, hard
`12 GiB`.

Formal validation-audit recovery completed at `2026-08-01T19:35:33Z` in the
same training root with exact `5079/5079` coverage in `635` contiguous parts.
The QQ job `ratd-weather-validation-audit-recovery-20260801T005455Z` recorded
and notified `complete`. The canonical `validation_freeze.json` binds selected
epoch `1`, checkpoint SHA256
`f54940793e6c4093d99ee2fe7f41cf9819de16734e2d740a5268de6486dfdb1b`,
train-only retrieval, train-only scaler identity, no retraining, no AMP, raw
100-sample scoring, and `test_access_before_freeze=false`. Same-ensemble raw
validation metrics are MSE `1.0020101489998756`, MAE
`0.5632928832118542`, sample CRPS `0.46186410856905175`, D3U-style
CRPS_SUM `1.0162963661114872`, and PICP90 `0.46860487238145243`.

After freeze, an explicitly diagnostic two-row frozen-test resource smoke ran
under
`r3ddiff_analysis/ratd_matched_336_192/Weather/seed_2021/20260801T193700Z_adapter_frozen_test_smoke_rows2_b2_c50/`.
It used one RTX 2080 Ti, batch `2`, sample chunk `50`, no AMP, and the exact
validation-frozen checkpoint. Coverage was `2/2`; no metric from these two test
rows is used for model/configuration selection. Sampling from manifest start to
part write took about `95.4 s`, and the observed peak was `9709 MiB` of
`11264 MiB`. The QQ smoke job recorded and notified `complete`.

The equivalent four-GPU full-test configuration is batch `8`, chunk `50`
(two rows per GPU). At `1294` parts for `10348` rows, the observed smoke rate
projects to about `34.3 h` before conservative reference-cache/scoring margin,
which exceeds the already authorized `30 h` hard limit. The original
batch-`32`, chunk-`25` path is already known to OOM; more aggressive per-GPU
sample products would consume the smoke's remaining `1555 MiB` safety margin.
Therefore the Weather full frozen test has **not** been launched. Disk remains
safe at roughly `16 GiB` projected versus the `24 GiB` hard limit, but an
explicit time-budget expansion or a separately authorized throughput plan is
required before full test.

The user subsequently approved deferring the Weather frozen test and moving
to ECL training first. Before restoring ECL registry support or running its
mandatory CUDA batch-1 forward/backward capacity smoke, the GPU launch gate
failed at `2026-08-01T22:39:20Z`: `nvidia-smi` exited `255` with
`Failed to initialize NVML: Unknown Error`; PyTorch reported
`cuda_is_available=false`, device count `0`, and
`RuntimeError: No CUDA GPUs are available`. `/dev/nvidia0..3` still exist,
but this does not prove usable CUDA devices. ECL therefore failed closed
before code expansion, CUDA smoke, reference-cache build, or training. No CPU
fallback and no ECL long process occurred.

A static post-Weather capacity audit found that RATD's reference-modulated
attention constructs feature-axis `K x K` tensors in each of four residual
blocks. Model weights stay near `10.8M` parameters (`~41 MiB`) for Weather,
ECL, and Traffic, but FP32 batch-1 `sim/attn/context_attn` tensors retained
across four blocks have approximate lower bounds `0.01/2.36/17.01 GiB` for
`21/321/862` channels. This is not an observed CUDA failure, but it makes an
ECL/Traffic batch-1 forward/backward memory smoke a mandatory launch gate;
Traffic must fail closed rather than silently change feature interactions or
fall back to CPU if it cannot fit. The audit was CPU-only, did not instantiate
any test loader, and did not modify the protocol-bound running runner.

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

Formal RATD ETTm1 no-test train/validation was relaunched as
`20260729T053845Z` under
`/root/coding/Time-Series-Library/r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/20260729T053845Z/`
after commit `09edc8c`. It uses the same proxy-loss protocol and four-GPU
configuration. tmux session: `ratd-ettm1-trainval-20260729T053845Z`; wrapper
PID/start ticks: `1249375` / `595377163`; Python child PID: `1249378`; QQ
monitor job: `ratd-ettm1-trainval-20260729T053845Z`; status file:
`train_val_status.json`; completion marker: `validation_freeze.json`. Monitor
status confirmed `running` at `2026-07-29T05:40:38Z`; structured progress at
`2026-07-29T05:40:54Z` showed phase `train`, epoch `0`, train batch
`380/1064`, and no validation metric yet. The run completed normally with
`validation_freeze_complete` at `2026-07-29T16:21:14Z`; outer wrapper exited
with code `0` at `2026-07-29T16:21:19Z`, and the QQ monitor now reports
`complete`. Checkpoint selection used validation-only proxy diffusion loss and
selected epoch `1` with selection metric `0.5509694370192709`; checkpoint
SHA256 is `c7d40d72851c7c1b4843600ddca1d5c0f91a3069a37fd765bbadaa5cdeddc9f2`.
The selected checkpoint then received a raw 100-sample validation ensemble
audit on all `11329/11329` ETTm1 validation windows. Raw validation metrics
from the same ensemble are MSE `1.517859638559281`, MAE
`0.9037852971093989`, sample CRPS `0.8242536819487704`, D3U-style
CRPS_SUM `1.050364318423685`, and PICP90 `0.20694467212253426`.
`test_access_before_freeze=false`, no test dataset/loader was instantiated,
and no post-hoc calibration was used. Frozen test remains forbidden until the
user grants separate test access.

The ETTm1 RATD validation freeze above is now marked **suspect** and must not
be advanced to frozen test. Official-semantics inspection found likely adapter
mismatches: the validation proxy had called training loss (`is_train=1`) rather
than official future-mask validation loss (`is_train=0`), sampling did not pass
RATD reference conditioning into the diffusion model, and the previous runner
silently used placeholder references instead of an audited train-only
retrieval/reference source. The runner has been partially repaired:
`mode="val_loss"` now calls `model(batch,is_train=0)`, sampling can pass
reference through the vectorized diffusion path, and reference conditioning is
explicitly controlled by `--reference-mode disabled|nearest_train_history`
instead of using hidden placeholder references. Lightweight loader smokes
passed for `reference_mode=disabled` and `reference_mode=nearest_train_history`
and wrote `r3ddiff_analysis/ratd_semantics_loader_disabled_2026-07-30.json`
and `r3ddiff_analysis/ratd_semantics_loader_nearest_ref_2026-07-30.json`.
GPU forward smokes could not run in the current session because PyTorch
reported `RuntimeError: No CUDA GPUs are available`; per policy, no CPU
fallback was used. No retraining, test access, frozen-test sampling, or
calibration occurred for this repair step.

CUDA later recovered and RATD official-semantics validation completed. Forward
smokes passed for both explicit reference modes and wrote
`r3ddiff_analysis/ratd_semantics_forward_disabled_2026-07-30.json` and
`r3ddiff_analysis/ratd_semantics_forward_nearest_ref_2026-07-30.json`; both
proved `forward_smoke_complete`, `test_access=forbidden`, raw model sample
shape `(1,100,7,528)`, converted sample shape `(1,100,192,7)`, target shape
`(1,192,7)`, and same-ensemble metrics. Corrected one-epoch no-test
train/validation smokes then passed for `reference_mode=disabled` with AMP
under
`r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/smoke_semantics_trainval_20260730/`
and for `reference_mode=nearest_train_history` without AMP under
`r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/smoke_semantics_trainval_nearest_ref_noamp_20260730/`.
The nearest-reference train/validation smoke with AMP completed but produced
NaN raw-audit metrics, so `train-val` now fail-closes on
`--reference-mode nearest_train_history --amp` until that path is separately
stabilized. These are smoke artifacts only; no formal corrected RATD long
training has been launched and frozen test remains forbidden.

The user clarified that RATD must be faithfully reproduced, so
`reference_mode=disabled` and `reference_mode=nearest_train_history` are now
diagnostic-only and must not be used as formal RATD baselines. Official TCN
reference audit found the local official reference path is currently blocked:
`/root/coding/RATD/TCN-master/retrieval.py` imports missing
`TCN.word_cnn.model.TCN`; the existing encoder checkpoint is pickled as that
missing class; `all_retrieval()` uses undefined `x`; the config typo
`reitrieval` conflicts with `retrieval`; argparse uses `retrival` while code
checks `retrieval`; and `retrieval_ele.yaml` writes `ele_id_list.pt` while
`dataset_forecasting.py` reads `ele_idx_list.pt`. Reports:
`r3ddiff_analysis/ratd_official_reference_audit_2026-07-30.md` and
`r3ddiff_analysis/ratd_official_reference_audit_2026-07-30.json`. The matched
runner now fail-closes on full formal `train-val` (`--max-rows 0`) with
diagnostic-only reference modes. Formal RATD retraining is blocked until the
official TCN reference generator or official matched reference artifacts are
restored and audited under no-test, train-only rules.

The second RATD recovery direction was attempted on `2026-07-30` by checking
public official artifact availability and probing the local official encoder
checkpoint without modifying `/root/coding/RATD`. Reports:
`r3ddiff_analysis/ratd_official_artifact_attempt_2026-07-30.md` and
`r3ddiff_analysis/ratd_official_artifact_attempt_2026-07-30.json`. Public
search found no usable official matched `336/192` reference artifacts; GitHub
issues instead corroborate missing `TCN.word_cnn` and missing
`ele_idx_list.pt` problems. A temporary import-compatible checkpoint probe
loaded the local official encoder and found top-level modules
`encoder/tcn/decoder/drop`, with `encoder.weight` shape `(96,96)`, first TCN
`conv1.weight_v` shape `(400,96,2)`, and a plausible stock encode output
shape `(1,400,321)` for electricity-shaped `(1,321,96)` input. This proves the
local checkpoint is tied to official `L=96`, while the frozen matched protocol
requires `seq_len=336`; the official config also uses `H=168` while the frozen
protocol requires `pred_len=192`. Therefore this path is **NO-GO** for formal
matched RATD reproduction unless official `336/192` artifacts are obtained or
the project explicitly labels a reimplemented TCN reference generator as a
non-official adapter baseline.

The user then authorized "尽可能复现这个模型，然后开始训练吧", which selects
the non-official adapter path. The active label for this attempt is
**RATD adapter reproduction**, not faithful official RATD. Protocol files:
`r3ddiff_analysis/ratd_adapter_reproduction_protocol_2026-07-30.md` and
`r3ddiff_analysis/ratd_adapter_reproduction_protocol_2026-07-30.json`.
The adapter uses `nearest_train_history`: train-standardized cosine retrieval
over history windows, train self-reference excluded, validation queries
retrieve train memory only, and top-3 retrieved future windows are concatenated
as RATD's reference tensor. The runner now supports an explicit
`--adapter-reproduction` guard and precomputes a per-run reference-cache
manifest instead of doing slow per-item retrieval. Loader, forward, and
one-epoch four-GPU train/validation smokes completed without test access:
`r3ddiff_analysis/ratd_adapter_loader_smoke_2026-07-30.json`,
`r3ddiff_analysis/ratd_adapter_forward_smoke_2026-07-30.json`, and
`r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/smoke_adapter_trainval_20260730T_adapter/`.
AMP remains disabled for formal adapter training because the previous
nearest-reference AMP smoke produced NaN raw-audit metrics.

Formal ETTm1 RATD adapter no-test train/validation is now running under
`r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/20260730T025958Z_adapter/`.
It was launched from committed code `a57d85e` in tmux session
`ratd-ettm1-adapter-trainval-20260730T025958Z` with Python PID `69960` and
PID start ticks `603061299`. QQ monitor job
`ratd-ettm1-adapter-trainval-20260730T025958Z` is enabled; the earlier empty
launch job `ratd-ettm1-adapter-trainval-20260730T025838Z` was disabled after
it exited before writing a status file. Current launch uses `cuda:0,1,2,3`,
`batch_size=32`, `val_batch_size=32`, `epochs=50`, `patience=10`,
`validation_interval=1`, `checkpoint_selection=proxy_loss`,
`reference_mode=nearest_train_history`, `--adapter-reproduction`,
`sample_chunk_size=25`, no AMP, and no test access. Initial structured
progress at `2026-07-30T03:01:15Z` showed phase `train`, epoch `0`, train
batch `320/1064`, average train loss `0.2846252789022401`, and no validation
metric yet.

The ETTm1 RATD adapter train/validation run
`r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/20260730T025958Z_adapter/`
completed with `validation_freeze_complete` at `2026-07-30T21:47:20Z`, and
the QQ monitor now reports `complete`. Checkpoint selection used
validation-only proxy diffusion loss and selected epoch `1` with selection
metric `0.41501096658088366`; checkpoint SHA256 is
`1a99c93e22b5f8a7288d76eae98f32f6595c920b9c0f69293488d0a26abfad3f`.
The selected checkpoint received a raw 100-sample validation ensemble audit:
MSE `1.1894382410921822`, MAE `0.7594895133223207`, sample CRPS
`0.6884665867516572`, D3U-style CRPS_SUM `0.8074173960735807`, and PICP90
`0.23196612202564845`. The user then authorized frozen test access. The
runner now includes a `frozen-test` command that loads only the frozen
checkpoint, builds a test loader, lets test queries retrieve train memory only,
writes resumable raw part caches, and scores the same raw 100-sample ensemble
without calibration. A two-row ETTm1 frozen-test smoke passed under
`r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/smoke_frozen_test_adapter_20260731/`.
An initial frozen-test launch
`r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/20260731T004524Z_adapter_frozen_test/`
inherited the smoke `max_rows=2` default and was stopped/disabled as a
diagnostic launch; the runner default was fixed in commit `11a7e79`. The
formal full ETTm1 RATD adapter frozen test is now running under
`r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/20260731T004749Z_adapter_frozen_test/`
from committed code `11a7e79`, with `--max-rows 0`, tmux session
`ratd-ettm1-adapter-frozentest-20260731T004749Z`, Python PID `2356012`, and
PID start ticks `610908399`. QQ monitor job
`ratd-ettm1-adapter-frozentest-20260731T004749Z` is enabled. Current launch
uses `cuda:0,1,2,3`, `batch_size=32`, `sample_chunk_size=25`,
`reference_mode=nearest_train_history`, `--adapter-reproduction`, no AMP, and
no post-hoc calibration. Initial full-test progress at `2026-07-31T00:50:25Z`
showed phase `frozen_test_sampling`, part `1/355`, rows `32/11329`, with test
queries retrieving train memory only.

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
- Matched D3U and NsDiff are complete for all four datasets. The merged TEDM
  campaign and point-only SimDiff/RAFT/SARAF rows are restored for all four
  datasets. RATD adapter has full ETTm1 and Weather rows, an ECL fixed-query
  diagnostic only, and a Traffic resource NO-GO; eligibility must remain
  separated accordingly.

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

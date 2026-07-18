# Next Task: Traffic Test-Free Trainer Hardening and Bounded Preflight

## Objective

Produce a safe, resumable, four-GPU R3D training path for the standard Traffic benchmark and prove it with one bounded train/validation-only preflight.

This stage implements and tests the trainer. It does **not** launch medium/full training and does not read, construct, sample, score, or report Traffic test outcomes.

## Frozen Protocol Boundary

- Dataset: Traffic source SHA256 `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16`.
- Split: train raw `0..12279`, validation target `12280..14035`, standard test target `14036..17543`; this stage may access only train/validation.
- Task: `seq_len=336`, `pred_len=192`, `features=M`, 862 channels, `top_k=5`.
- Candidate evidence label: `standard_benchmark_candidate_validation_only`, `test_loaded=0`.
- Existing Traffic checkpoint/config/q32/q64/power-2 artifacts remain `legacy_development_seen` and cannot seed or satisfy the new checkpoint.
- The exact candidate grid, search budget, validation metric, tie-break, seed aggregation, epoch limits, patience, and `min_delta` must be committed before any later long training. Power 2 cannot be silently fixed from historical Traffic test evidence; any power grid must be symmetric, closed before validation selection, and justified by theory or non-Traffic evidence.

## Required Implementation

1. **Physical test isolation**
   - Add a selection/training mode that loads only train and validation.
   - It must succeed when `test.npz` is absent and must fail if any training artifact contains `test_*` metrics or claims test access.
   - Keep standard-test evaluation in a separate future confirmation-gated entry point.

2. **Compact, identity-bound shards**
   - Replace the all-at-once training path for this mode with lazy compact shards containing only fields consumed by training.
   - Do not materialize the unused FFT/correlation, retrieved-future, or diagnostic pair fields.
   - Bind train/validation archive identities, setting/schema, query order, code/config hash, seed, and retrieval parameters.
   - Write each shard through a temporary file plus flush/fsync/atomic replace; reject corrupt, incomplete, reordered, or identity-mismatched reuse.

3. **Durable deterministic training**
   - Atomically save last and best states with canonical prefix-free model weights, optimizer, epoch, best validation value, patience state, manifest identity, and Python/NumPy/Torch/CUDA RNG.
   - Implement minimum epochs, patience, and `min_delta` using validation only.
   - A controlled interruption/resume test must match an uninterrupted synthetic run's best epoch and model hash.

4. **Four-GPU and fail-closed safety**
   - Require the explicit logical devices `0,1,2,3`; reject duplicates, missing devices, or CUDA/NVML instability.
   - Use DataParallel or an equivalent four-card implementation while sharing the host cache rather than duplicating it per process.
   - Save/load canonical weights across single- and multi-GPU wrappers.
   - Never fall back to CPU after a CUDA failure.

5. **Traffic-only guarded runner**
   - Default to dry-run and require a later explicit long-run acknowledgement for medium/full training.
   - Use a unique output root, RUN_ID, independent log, PID, and five-second GPU/host monitor.
   - Fail closed on malformed/missing NVML, CUDA error, thermal slowdown, `>=83 C`, insufficient GPU/host memory, insufficient disk, manifest drift, or non-finite loss.

## Bounded Real-Data Preflight

Run only after focused synthetic/unit tests pass:

- hard wall-clock limit: 30 minutes;
- full 862 channels, `top_k=5`, train/validation only;
- at least two train batches, one validation batch, and two compact cache shards;
- one controlled interruption plus deterministic resume;
- demonstrable compute use on all four GPUs;
- record peak RSS, per-GPU memory/temperature/utilization, disk written, throughput, losses, cache identities, and checkpoint identities;
- cap the preflight output below 2 GiB and mark every artifact `preflight_only=1`, `paper_level_eligible=0`.

## Prohibited

- Do not open or inspect Traffic test targets, pairs, metrics, samples, or prior test result files for selection.
- Do not start medium/full training, full-test sampling, calibration, or a baseline run.
- Do not execute `scripts/r3ddiff/run_existing_patchtst_r3d.sh` or the current unsafe trainer command unchanged.
- Do not download data/baselines or alter the standard split.
- Do not move, delete, compress, overwrite, or symlink existing large artifacts.
- Do not retry on CPU after CUDA failure.

## Definition Of Done

- Focused tests prove physical test isolation, strong cache identity and corruption rejection, atomic shard resume, deterministic training resume, validation-only early stopping, canonical DataParallel checkpoints, and fail-closed device checks.
- The bounded four-GPU Traffic preflight completes within its limits without reading test or producing a formal checkpoint.
- A lightweight report gives an explicit trainer/preflight `GO` or `NO-GO`, measured resource/runtime estimates, the frozen validation-only candidate protocol, and an exact confirmation-gated command for the later long training stage; that command is not launched here.
- `CURRENT_STATE.md` and `experiment_log.md` are updated, `NEXT_TASK.md` advances to exactly one later objective, lightweight files are committed, and every uncommitted preflight/large artifact is listed.

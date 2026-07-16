# Next Task: Decide and Validate Four-GPU D3U Traffic Recovery

## Objective

After user confirmation, validate a four-RTX-2080-Ti DataParallel configuration that preserves the frozen Traffic effective training batch and distributes 100-sample evaluation memory across GPUs.

## Blocking Fact

- Four RTX 2080 Ti GPUs are healthy, each with about 10.75 GiB total and 10.60 GiB free.
- Single-GPU Traffic training/validation passed at micro-batch 1 and accumulation 16.
- Single-query evaluation with all 100 samples on one GPU OOMed at about 10.22 GiB allocated while requesting another 1012 MiB.
- No CPU fallback, reduced sample count, formal launch, or second CUDA attempt occurred.

## Recommended Recovery Configuration

- Enable the existing D3U `nn.DataParallel` path on devices `0,1,2,3`.
- Training global micro-batch 4, split to one row per GPU; gradient accumulation 4; effective batch remains 16.
- Test batch remains one query; the 100-sample diffusion batch should split to approximately 25 samples per GPU.
- First smoke without sample chunking to measure primary-device gather/input overhead.
- If the four-GPU smoke remains too close to capacity, use built-in `n_z_samples_depart=2`, keeping 100 total samples while generating two groups of 50.

## Required Work After Confirmation

1. Expose multi-GPU settings through the matched runner without changing default behavior for completed datasets.
2. Add the evaluation chunk count to the durable manifest so caches cannot mix incompatible execution layouts.
3. Run synthetic/unit checks for effective-batch and manifest compatibility.
4. Run a fresh four-GPU smoke covering condition training, diffusion training, validation, and one 100-sample query.
5. Record per-GPU minimum free memory and steady throughput.
6. Estimate formal runtime and request separate confirmation before the long Traffic launch.

## Stop Conditions

- Any additional CUDA failure or attempted CPU fallback.
- Per-GPU free memory below 1.5 GiB during smoke.
- DataParallel changes sample count, query ordering, seed policy, or output metrics.
- Dataset/architecture ambiguity or cache-manifest mismatch.
- Any need to overwrite or move large artifacts.

## Definition of Done

- Four-GPU smoke passes with 100 total samples and frozen effective train batch 16, or Traffic is documented infeasible on this hardware.
- Peak memory and formal runtime are measured.
- No formal long run starts without a new user confirmation.

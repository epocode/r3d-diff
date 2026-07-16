# Next Task: Decide Traffic Restart After Remote-Tuning OOM

## Objective

Obtain a user decision on whether to restart the matched D3U Traffic `336/192` run with the previously validated batch-4 configuration, accept the modest but thermally riskier batch-8 configuration, or defer until host-level power control is available.

## Current Facts

- The original formal batch-4 job was stopped before its first checkpoint; its directory and log are preserved and no process is active.
- Four-card power limits remain 260 W because container-level control was denied and host access is unavailable.
- Sustained batch-4 training reached 84--90°C with thermal throttling.
- Batch 8 / accumulation 2 passed a bounded smoke at maximum 86°C and is estimated 5.5% faster for condition and 14.8% faster for diffusion.
- Batch 16 / accumulation 1 OOMed immediately on the primary GPU and is rejected.
- Full-test sampling remains about 12.8 hours; changing training batch does not materially accelerate this dominant stage.

## Available Choices

- Recommended safe protocol choice: batch 4 / accumulation 4, accepting the original 20--27 hour estimate and thermal-throttling risk.
- Faster but less certain choice: batch 8 / accumulation 2, preserving effective batch 16 but requiring explicit acceptance of limited speedup and long-run thermal risk.
- Best hardware choice: defer until a host administrator can lower power or improve cooling.
- Batch 16 is not an available choice because it OOMed.

## Required Work After a New Confirmation

1. Do not run another CUDA workload until the user selects a restart choice after the observed OOM.
2. Use a fresh output root or an explicitly approved reuse strategy; never treat the stopped directory as a completed run.
3. Monitor temperature, CUDA health, validation selection, and durable coverage.
4. On completion require `3317/3317` parts, 3317 rows, 100 samples, independent metrics, and checkpoint hashes.

## Stop Conditions

- Any further CUDA failure or attempted CPU fallback.
- Per-GPU free memory below 1.5 GiB during formal execution.
- DataParallel changes sample count, query ordering, seed policy, or output metrics.
- Dataset/architecture ambiguity or cache-manifest mismatch.
- Any need to overwrite or move large artifacts.

## Definition of Done

- A restart choice is explicitly authorized and documented, or Traffic is deferred.
- No unconfirmed GPU attempt or destructive artifact operation occurs.

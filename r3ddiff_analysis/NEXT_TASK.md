# Next Task: Prepare a Bounded TEDM Compatibility Preflight

## Objective

After explicit resource confirmation, pin the official TEDM source and prove
that a protocol-safe, memory-bounded adapter can train and generate 100
H=192 tracks on the RTX 5070 without accessing test data.

## Completed Boundary

- Paper/source/data identities and all frozen hyperparameters are pinned.
- Guarded runner, campaign launcher, protocol tests, official equivalence test,
  and real ETTm1/Traffic CUDA smokes pass.
- Weather is explicitly an out-of-paper extension; all rows are point-only.
- Campaign `20260801T011132Z` completed all four validation freezes and frozen
  tests with full coverage and verified checkpoint hashes.
- Authoritative result package:
  `r3ddiff_analysis/saraf_matched_336_192_result_2026-08-01.{md,json}`.
- Read-only TEDM hardware/source audit is complete at
  `r3ddiff_analysis/tedm_hardware_feasibility_audit_2026-08-01.md`.
- Current hardware is capacity-feasible, but the stock evaluator is not safe
  for the host's `9.7 GiB` RAM and the old `torch==2.0.1` pin is not accepted
  as RTX 5070 compatible without evidence.

## Required Preflight

1. Clone/pin the small official source and create an isolated environment.
2. Implement train/validation-only frozen splits and train-only scaling.
3. Implement query/track chunking, resumable raw parts and streaming metrics.
4. Run ETTm1 and Traffic one-step CUDA training smokes.
5. Run a validation-only or synthetic H=192, 100-track benchmark and report
   peak VRAM/RAM, seconds per query and disk throughput.

Do not start these downloads/installations or any long run until the user
confirms the preflight's time and disk envelope. Do not access test, modify the
paper, or fall back to CPU.

# Next Task: Launch the Confirmed TEDM Four-Dataset Campaign

## Objective

After the user explicitly confirms the complete continuous envelope, launch
the resumable ETTm1, Weather, ECL and Traffic TEDM campaign and carry each
dataset through train/validation freeze, raw validation audit and frozen test.

## Completed Boundary

- TEDM paper/source/data identities and frozen protocol are pinned.
- Guarded runner, campaign launcher, protocol tests and final-protocol CUDA
  smokes pass without formal test access.
- ETTm1 and Weather are paper datasets adapted to the frozen horizon;
  ECL and Traffic are explicitly labeled out-of-paper extensions.
- TEDM must produce raw 100-sample ensembles and is eligible for MSE, MAE,
  sample CRPS and D3U-style CRPS_SUM after complete matched evaluation.
- Read-only TEDM hardware/source audit is complete at
  `r3ddiff_analysis/tedm_hardware_feasibility_audit_2026-08-01.md`.
- Current hardware is capacity-feasible, but the stock evaluator is not safe
  for the host's `9.7 GiB` RAM and the old `torch==2.0.1` pin is not accepted
  as RTX 5070 compatible without evidence.

## Completed Preflight

- Official source and isolated RTX-5070-compatible environment are pinned.
- Train/val-only adapter, scaler guards, resumable parts and raw metrics pass.
- ETTm1 and Traffic finite H=192/100-track CUDA smokes pass.
- Hardware is GO; no test access or long training occurred.
- Authoritative result:
  `r3ddiff_analysis/tedm_matched_336_192_preflight_result_2026-08-01.{md,json}`.

## Completed Protocol Work

- Four dataset configurations and conditioning are frozen.
- Full-validation diffusion-loss selection, EMA checkpoint freeze, raw
  validation audit and frozen-test gate are implemented.
- Deterministic training and query-part resume identities pass protocol smokes.
- Four CUDA train/validation and checkpoint-bound raw sampling smokes pass.
- Campaign supervisor, deadline, disk reserve and stage progress are prepared.

## Confirmation Envelope

- expected time: 60-72 hours; hard deadline: 96 hours;
- disk: at most 550 GiB; stop below 250 GiB filesystem free;
- GPU: exclusive RTX 5070; no CPU fallback;
- protocol: `336/192`, features M, seed 2021, raw 100 samples;
- test: authorized within the campaign only after same-dataset validation
  freeze and complete raw validation audit;
- recovery: exact latest checkpoint and checkpoint-bound per-query parts;
- stop on CUDA/NVML, non-finite, identity, leakage, fairness, time or disk
  failure;
- QQ monitor: disabled by the user's explicit exception for this server; PID,
  stdout/stderr and atomic structured progress remain enabled.

Do not launch until the user confirms this full envelope. Once confirmed,
normal train/validation/test stage transitions do not require another prompt.

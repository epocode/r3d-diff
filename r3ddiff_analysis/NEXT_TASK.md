# Next Task: Complete the Guarded TEDM Four-Dataset Campaign

## Objective

Continue campaign `20260801T055500Z` with guard
`tedm_exact_zero_neutral_scale_v1` and the preserved original deadline. Carry
the remaining Weather, ECL and Traffic train/validation, raw validation and
frozen test stages to completion unless another fail-closed condition occurs.

The guarded resume is now running in tmux session
`tedm-four-20260801T055500Z-r1`, launcher PID/start ticks `27068/4501040`.
ETTm1 passed the failed query and completed both raw validation and frozen
test, including independent streaming scores. The launcher is now running
Weather train/validation with child PID/start ticks `31217/5193259`.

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

## Confirmed Running Envelope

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

## Failed-Closed Identity

- campaign: `20260801T055500Z`;
- tmux: `tedm-four-20260801T055500Z`;
- launcher PID/start ticks: `25352/4231483`;
- run directory:
  `r3ddiff_analysis/tedm_matched_336_192/campaign_20260801T055500Z`;
- deadline: `2026-08-05T13:55:17+08:00`;
- failed stage: ETTm1 raw validation sampling at `7070/11329` valid parts;
- failed query/seed: `7070/12191`;
- error: `non-finite TEDM samples`;
- test accessed: false;
- ETTm1 freeze: step `1560`, proxy loss `0.7400230778`, checkpoint SHA256
  `2e2ceed299fda90f38037c7262b701080d70c71afe2c8518da4978812aa3a79b`.

Root cause is confirmed at rollout step `132`, track `26`, channel `6`: an
exact-zero first preconditioner input makes official scale normalization
evaluate `0/0`. The campaign launcher and child have exited. Existing parts
and checkpoints must be preserved. Do not retry, alter seeds, skip the query,
replace non-finite values or resume test access outside the guarded campaign.

The user confirmed the exact-zero neutral fallback. CUDA no-write verification
passed for query `7070` with two preconditioner guard hits and for ordinary
query `7069` with zero hits. The official source remains clean; the matched
runner and resumed campaign manifest carry the numerical-guard identity.

## Current Gate

- ETTm1 raw validation and frozen test: complete, each `11329/11329`, 100
  samples per query;
- ETTm1 test metrics: MSE `1.5452194679`, MAE `0.9187032390`, sample CRPS
  `0.7628017913`, D3U-style CRPS_SUM `0.8184320930`;
- ETTm1 freeze/checkpoint/guard identities: verified;
- Weather train/validation: running; test remains unaccessed;
- next automatic transition: complete Weather raw validation audit, then
  enter Weather frozen test under the same campaign envelope.

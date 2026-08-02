# Next Task: Resume TEDM ECL and Traffic in the Background

## Objective

Resume campaign `20260801T055500Z` under its preserved original deadline and
continue ECL followed by Traffic through train/validation selection, raw
100-sample validation audit and frozen test. Do not use Codex goal-based
conversational polling; rely on the detached campaign status/log files and
report only when the user asks or a later task explicitly inspects them.

ETTm1 and Weather have completed raw validation and frozen test, including
independent streaming scores and identity audits. The earlier launcher was
stopped because the request to stop goal polling was misinterpreted as a
request to stop the experiment. The user clarified that background training
and testing should continue. ECL and Traffic are not yet started.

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
- Weather train/validation: complete at step `4000`, proxy loss
  `0.3211620991`, checkpoint SHA256 `e8d000ff...59608f2`;
- Weather raw validation: complete, `5079/5079`, sample CRPS `0.6676228257`,
  D3U-style CRPS_SUM `0.8445653456`;
- Weather frozen test: complete at `10348/10348`, sample CRPS
  `0.6558547997`, D3U-style CRPS_SUM `0.3762756313`; all checkpoint, guard,
  scaler, metric and coverage identities verified;
- campaign launcher: currently stopped, with no experiment process remaining;
- next transition: resume the same campaign with `--start-dataset ECL` in
  detached tmux; the launcher must first fail-closed validate completed
  ETTm1/Weather identities, then begin ECL automatically; no goal polling.

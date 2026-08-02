# Next Task: Diagnose TEDM SDE versus Deterministic ODE on Validation

## Objective

Using the already frozen ETTm1 and Weather TEDM checkpoints, produce one
bounded, validation-only diagnostic that compares deterministic ODE inference
against the existing raw stochastic SDE behavior on identical validation
queries. The measurable outcome is a lightweight report with exact command,
checkpoint identities, query coverage, inference settings, MSE/MAE and any
applicable probabilistic metrics, plus a recommendation on whether the paused
ECL/Traffic campaign should resume unchanged.

## Why This Is Next

The formal matched `336 -> 192`, raw 100-sample SDE results are much worse than
the TEDM paper's main deterministic `96 -> 96` point results. The comparison is
not protocol matched: the paper primarily reports deterministic ODE inference,
while the frozen probability protocol requires raw stochastic SDE ensembles.
The diagnostic must isolate the inference-rule effect before spending the
remaining ECL/Traffic sampling budget. It is diagnostic evidence only and
cannot overwrite formal raw SDE results.

## Current Paused Boundary

- campaign: `20260801T055500Z`;
- former tmux: `tedm-four-20260801T055500Z-r2`;
- former launcher PID/start ticks: `74603/15144632`;
- no launcher, child or tmux session remains;
- ECL validation freeze: step `1000`, proxy loss `0.7146704039188839`,
  checkpoint SHA256
  `e670f5bfaf4c40ff37962b348c03b1e64254cdf573f3ed5e98b5dceff146beae`;
- ECL raw validation: `144/2441` contiguous finite parts retained, latest
  `part_00143.npz`, test unaccessed;
- Traffic: not started;
- original campaign deadline: `2026-08-05T13:55:17+08:00`;
- large artifacts remain under
  `r3ddiff_analysis/tedm_matched_336_192/campaign_20260801T055500Z/` and must
  not be moved, deleted, overwritten or committed.

## Diagnostic Boundary

- validation only; do not access any new test data;
- reuse existing ETTm1 and Weather frozen checkpoints and train-only scalers;
- use identical, explicitly recorded validation query indices for SDE and ODE;
- first inspect the official deterministic path and estimate runtime/disk;
- keep the run bounded and write resumable lightweight outputs; obtain user
  confirmation before any long/full-validation run outside this bound;
- no post-hoc calibration, sampler tuning on test, seed shopping or metric
  substitution;
- do not alter existing raw validation/test parts, metrics, freezes or formal
  protocol files;
- label ODE outputs diagnostic/non-paper-level and do not place them in the
  raw probability comparison-unit denominator;
- do not resume ECL/Traffic in this task; finish with an evidence-based resume,
  adapt or stop recommendation for user review;
- QQ monitoring remains disabled on this server by explicit user instruction.

## Required Verification

1. Verify checkpoint/source/protocol/scaler identities before inference.
2. Prove the diagnostic command cannot construct or access test data.
3. Record exact query coverage and ODE/SDE inference semantics.
4. Reuse existing SDE validation parts for the matched query subset where
   possible instead of regenerating them.
5. Run focused tests or no-write smokes before bounded GPU inference.
6. Update `CURRENT_STATE.md`, this file and `experiment_log.md` after the
   diagnostic; commit only lightweight stage artifacts with a Chinese message.

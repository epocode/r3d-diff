# Next Task: Resolve the Paused TEDM ECL/Traffic Disposition

## Objective

Obtain and apply one explicit user decision on the paused TEDM ECL/Traffic
campaign after the completed SDE-versus-ODE diagnostic. The recommended
decision is to terminate the current campaign while preserving every existing
artifact, then record TEDM as complete only for ETTm1/Weather under the raw SDE
protocol. Do not start another baseline or paper task in this stage.

## Evidence for the Recommendation

- On 512 uniform validation queries, official deterministic ODE improves
  ETTm1 MSE/MAE by `62.17%/44.83%` and Weather by `23.10%/26.19%` relative to
  the same-query raw 100-track SDE ensemble mean.
- ODE still remains far above the official repository's deterministic H=96
  rows, so inference rule alone does not validate the frozen `336 -> 192`
  reproduction.
- ODE cannot replace TEDM in the probability table because it supplies one
  trajectory and no raw 100-sample CRPS/CRPS_SUM semantics.
- ECL and Traffic are unsupported out-of-paper custom-template extensions.
  Continuing unchanged is most likely to add expensive negative baseline
  coverage rather than close the paper gap.

Authoritative diagnostic:
`r3ddiff_analysis/tedm_sde_ode_validation_diagnostic_2026-08-02.{md,json}`.

## Preserved Boundary

- campaign: `20260801T055500Z`;
- no TEDM launcher, child or tmux session remains;
- ECL checkpoint SHA256:
  `e670f5bfaf4c40ff37962b348c03b1e64254cdf573f3ed5e98b5dceff146beae`;
- ECL raw validation: `144/2441` contiguous parts, `part_00000.npz` through
  `part_00143.npz`;
- ECL test unaccessed; Traffic unstarted;
- original campaign deadline: `2026-08-05T13:55:17+08:00`;
- current `failed_closed` status is the expected result of the user-requested
  SIGTERM pause; the stale child `running` text is not authoritative.

## Decision Branches

1. **Terminate (recommended):** do not delete or move anything. Record the
   campaign as intentionally terminated after the diagnostic and transition
   the next task to the user's chosen remaining baseline work.
2. **Complete negative coverage:** first prepare a new explicit cumulative
   runtime/disk/test-access deadline. Resume ECL from part 144 and only then
   proceed to Traffic. This is a new resource decision, not an unchanged
   continuation under the old deadline.
3. **Change TEDM's role:** requires the user to explicitly amend the frozen
   baseline scope in `AGENTS.md`. Deterministic ODE may only be point-only
   diagnostic/supplementary evidence, never a substitute raw probability row.

## Safety Boundary

- Do not resume ECL/Traffic without the user's explicit branch choice.
- Do not access any new test, calibrate, overwrite formal SDE results, or
  promote ODE to paper-level.
- Do not delete, move, compress or overwrite campaign/diagnostic artifacts.
- Do not process `manual_supervisor.pid` or `supervisor.pid`.
- QQ monitoring remains disabled on this server by explicit user instruction.

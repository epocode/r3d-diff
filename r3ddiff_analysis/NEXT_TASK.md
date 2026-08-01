# Next Task: Confirm and Run SARAF Matched Reproduction

## Objective

After explicit confirmation, run the guarded SARAF matched campaign through
four sequential validation freezes and frozen tests.

## Prepared Boundary

- Paper/source/data identities and all frozen hyperparameters are pinned.
- Guarded runner, campaign launcher, protocol tests, official equivalence test,
  and real ETTm1/Traffic CUDA smokes pass.
- Weather is explicitly an out-of-paper extension; all rows are point-only.
- No long SARAF training or test access has occurred.

## Confirmation Gate

Await confirmation of: exclusive RTX 5070, seed `2021`, four datasets in order,
10 epochs each, validation-selected checkpoint then one full frozen test, at
most 12 hours and 5 GiB, resumable caches/epochs, no CPU fallback, structured
PID/progress/watchdog tracking, and the existing server-specific QQ-monitor
exception. After confirmation, launch the full continuous campaign without
pausing between normal dataset phases.

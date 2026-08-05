# Next Task: Launch and Monitor ECL RATD Fast Recovery

## Objective

Launch the user-confirmed ECL `RATD_adapter_reproduction` fast recovery from
the last complete epoch-14 checkpoint, then monitor it to checkpoint-selection
completion or a fail-closed terminal outcome. Weather frozen test remains
deferred.

## Frozen Recovery

Protocol:
`r3ddiff_analysis/ratd_ecl_fast_recovery_protocol_2026-08-05.json`.

- source checkpoint:
  `r3ddiff_analysis/ratd_matched_336_192/ECL/seed_2021/20260802T000030Z_adapter_trainval_dual3090/checkpoints/best_epoch_014.pth`;
- checkpoint SHA256:
  `f233faa3ec7f5443bc18799a13293da001b2b5b1d0ae966311819a9f864d87fb`;
- model-only warm start; interrupted Adam/scheduler state is unavailable;
- epochs `15--24`, patience `5`, LR `3e-4`, train/validation batch `4`;
- balanced single-timestep validation proxy over all `2441` rows with fixed
  validation RNG and full 50-timestep coverage per 50-batch block;
- `cuda:0,1`, no AMP, no test access, no calibration;
- expected `11--15 h`, hard `18 h`; expected below `1 GiB`, hard `2 GiB`;
- reuse the source run's verified reference cache read-only;
- defer raw 100-sample validation audit.

## Required Work

1. Commit the lightweight runner, protocol, tests, state, and audit records.
2. Re-run workspace, checkpoint/reference identity, NVML, dual-CUDA allocation,
   memory, disk, and no-conflicting-process gates.
3. Start/reconfirm tmux QQ completion daemon and verify the QQ sender.
4. Launch a new timestamped recovery root from the committed runner, register
   exact wrapper PID/start ticks, command fragment, run directory, outer status,
   and `training_complete.json` marker.
5. Verify the epoch-14 comparable proxy baseline and the first recovery train
   batches. Report a progress-only command separately from GPU/process
   diagnostics.
6. On completion, verify selected checkpoint SHA256 and all no-test protocol
   identities. Do not call training-only completion a validation freeze.

## Boundary

Do not open ECL test, start raw 100-sample validation audit, run Weather frozen
test, enable AMP, use post-hoc calibration, fall back to CPU, download or move
large artifacts, or touch `paper/`. Keep the label
`RATD_adapter_reproduction`, not faithful official RATD.

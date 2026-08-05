# Next Task: Monitor ECL RATD Fast Recovery

## Objective

Monitor the launched ECL `RATD_adapter_reproduction` fast recovery to
checkpoint-selection completion or a fail-closed terminal outcome. Weather
frozen test remains deferred.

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

Run root:
`r3ddiff_analysis/ratd_matched_336_192/ECL/seed_2021/20260805T022256Z_adapter_fast_recovery_dual3090/`.

- wrapper PID/start ticks `12002/845995`;
- Python PID `12012`;
- tmux `ratd-ecl-fast-recovery-20260805T022256Z`;
- QQ job `ratd-ecl-fast-recovery-20260805T022256Z`;
- structured progress `train_val_status.json`;
- outer status `outer_status.env`;
- completion marker `training_complete.json`.

1. Verify completion of the epoch-14 comparable proxy baseline and entry into
   epoch-15 training.
2. Thereafter inspect only on user request or QQ completion/failure notice;
   do not continuously poll.
3. On completion, verify selected checkpoint SHA256, atomic training-state
   identity, reference/data/scaler/protocol bindings, and `test_access=forbidden`.
4. Do not call training-only completion a validation freeze. The raw
   100-sample validation audit remains a separate resource-gated stage.

## Boundary

Do not open ECL test, start raw 100-sample validation audit, run Weather frozen
test, enable AMP, use post-hoc calibration, fall back to CPU, download or move
large artifacts, or touch `paper/`. Keep the label
`RATD_adapter_reproduction`, not faithful official RATD.

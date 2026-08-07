# Next Task: Run Traffic RATD Capacity Gate

## Objective

Execute only the submission-deadline protocol's no-test Traffic batch-1 CUDA
capacity gate. Decide `capacity_go` or resource `no_go` without training,
validation sampling, or test access.

## Frozen Boundary

- Authoritative protocol:
  `r3ddiff_analysis/ratd_submission_deadline_protocol_2026-08-06.json`.
- Label: `RATD_adapter_reproduction`.
- Dataset/protocol: Traffic, `336/192/M`, seed `2021`, no AMP, no
  calibration, no CPU fallback.
- Devices: current dual RTX 3090 `cuda:0,1`.
- Scope: batch-1 forward/backward capacity gate only, hard limit `1 h`.
- Test access is forbidden; do not instantiate a test dataset or loader.
- Do not train, change feature interactions, or alter model semantics.
- On OOM/non-finite/CUDA/NVML failure, record resource `NO-GO` and stop.

## Required Work

1. Reverify Traffic data/scaler/split identities and construct train/validation
   only; explicitly prove no test dataset/loader instantiation.
2. Reverify both RTX 3090 devices, CUDA allocation, disk, process conflicts,
   and the QQ completion-monitor daemon.
3. Run one bounded batch-1 forward/backward capacity check with exact RATD
   adapter feature interactions, no AMP, and fail-closed telemetry. Register
   the exact PID/status/completion identity if it can run unattended.
4. Record observed peak allocation and `capacity_go` or resource `no_go`.

## Boundary

Do not start Traffic training/validation sampling, instantiate or access
Traffic test, start Weather frozen test, resume ECL, enable AMP, calibrate,
use CPU fallback, change feature interactions, move/delete large artifacts,
or touch `paper/`. A capacity pass is not authorization to train.

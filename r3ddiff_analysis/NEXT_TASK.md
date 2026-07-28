# Next Task: Confirm Traffic NsDiff RTX 2080 Ti No-Test Train/Validation

## Objective

Decide whether to launch Traffic matched NsDiff no-test train/validation under
the revised four-card RTX 2080 Ti protocol package. Do not start Traffic
training, Traffic validation sampling, Traffic frozen-test sampling,
downloads, post-hoc calibration, extra dataset test access, or `paper/` work
unless the user explicitly authorizes the relevant stage.

## Starting Point

- ETTm1, Weather, and ECL matched NsDiff have completed train/validation
  freeze and frozen-test scoring under the current matched protocol.
- Traffic protocol preparation is complete:
  `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_traffic_protocol_preparation_2026-07-28.md`.
- Fresh Traffic audit artifacts:
  - `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_traffic_preflight_2026-07-28.json`;
  - `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_traffic_loader_audit_2026-07-28.json`;
  - `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_traffic_launch_protocol_2026-07-28.json`.
- Recommended train/validation configuration:
  `seq_len=336`, `pred_len=192`, `features=M`, `samples=100`, seed `2021`,
  `epochs=50`, `patience=10`, `batch_size=4`, `num_worker=0`,
  `device=cuda:0,1,2,3`, `validation_device=cuda:0,1,2,3`, checkpoint
  selection by validation-only `val.crps`.
- User revision: after observing persistent RTX 3090 occupancy, the user
  directed the protocol back to RTX 2080 Ti.
- Current hardware audit: four RTX 2080 Ti GPUs are visible and were idle at
  audit time (`1 MiB` used each, `0%` utilization, `28--31 C`). Launch is
  **NO-GO** until a fresh idle/free-memory CUDA gate passes immediately before
  the long run.

## Required Before Any Launch

- Re-run bootstrap checks from `AGENTS.md`.
- Reconfirm Traffic data identity, split ranges, train/validation window
  counts, train-only scaler hashes, NsDiff source identity, and runner hash.
- Confirm the resource envelope:
  - expected wall time `12--36 h`;
  - hard stop `48 h`;
  - train/validation disk hard stop `50 GiB`;
  - seed `2021`;
  - `samples=100`;
  - `batch_size=4`;
  - `device=cuda:0,1,2,3`;
  - `validation_device=cuda:0,1,2,3`;
  - QQ monitor job registration with actual PID/start ticks/status file and
    `validation_freeze.json` completion marker.
- On successful launch, provide the user a progress-only command that reports
  epoch/batch or validation-shard progress without GPU/process/monitor output
  unless debugging is requested.

## Confirmation Boundary

Traffic no-test train/validation remains **NO-GO** until the user explicitly
confirms the four-card RTX 2080 Ti resource envelope, command, monitor job,
recovery plan, stop conditions, and fresh GPU idle/free-memory gate. Traffic
frozen-test sampling, Traffic test access, downloads, post-hoc calibration,
large artifact relocation, and `paper/` work require later separate
confirmation.

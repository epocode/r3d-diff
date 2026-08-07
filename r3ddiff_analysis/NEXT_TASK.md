# Next Task: Weather RATD Frozen-Test Launch Gate

## Objective

Reverify the already validation-frozen Weather RATD adapter on the current
dual RTX 3090 server and decide whether the authorized full raw-100 frozen test
can launch inside its `48 h / 24 GiB` hard envelope.

## Frozen Boundary

- Authoritative protocol:
  `r3ddiff_analysis/ratd_submission_deadline_protocol_2026-08-06.json`.
- Label: `RATD_adapter_reproduction`.
- Dataset/protocol: Weather, `336/192/M`, raw `100`, 50 diffusion steps,
  seed `2021`, no AMP, no calibration, no CPU fallback.
- Devices: current dual RTX 3090 `cuda:0,1`.
- Training/validation are already frozen; selected epoch `1`, checkpoint
  SHA256 `f54940793e6c4093d99ee2fe7f41cf9819de16734e2d740a5268de6486dfdb1b`.
- Canonical validation freeze is under
  `r3ddiff_analysis/ratd_matched_336_192/Weather/seed_2021/20260731T174727Z_adapter/`.
- Full test: `10348` queries, expected `30--42 h / 16 GiB`, hard
  `48 h / 24 GiB`, immutable NPZ resume.

## Required Work

1. Reverify validation-freeze/checkpoint/data/scaler/reference/runner
   identities before test access.
2. Reverify both RTX 3090 devices, CUDA allocation, disk, process conflicts,
   and the QQ completion-monitor daemon/sender.
3. Run the current dual-3090 throughput/memory launch gate without changing
   frozen semantics. If the projection cannot meet `48 h / 24 GiB`, stop and
   report NO-GO before full test access.
4. On GO, launch the already authorized resumable full raw-100 frozen test and
   register exact PID/start ticks/run/status/completion bindings with QQ.

## Boundary

Do not retry Traffic, resume ECL, retrain or reselect Weather, enable AMP,
calibrate, use CPU fallback, change feature interactions, exceed the frozen
resource envelope, move/delete large artifacts, or touch `paper/`. Weather
test access is allowed only after every frozen launch gate passes.

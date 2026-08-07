# Next Task: Decide Weather RATD Time-Budget Expansion

## Objective

Obtain an explicit user decision on expanding the Weather RATD full frozen-test
hard time limit from `48 h` to `80 h`. Do not launch under the current limit:
the completed dual-3090 gate projects `68.29--72.96 h` before conservative
full-scoring margin.

## Frozen Boundary

- Protocol: `336/192/M`, raw `100`, 50 diffusion steps, seed `2021`.
- Label: `RATD_adapter_reproduction`.
- No AMP, calibration, CPU fallback, retraining, or validation reselection.
- Selected epoch `1`; checkpoint SHA256
  `f54940793e6c4093d99ee2fe7f41cf9819de16734e2d740a5268de6486dfdb1b`.
- Completed gate: batch `8`, chunk `50`, dual RTX 3090, 8 queries,
  `190 s` runner-active / `203 s` outer wall, peak `19787/19649 MiB`.
- Full test: `10348` queries, `1294` parts, newly measured expected
  `68--73 h` plus scoring margin, recommended hard `80 h`.
- Disk expectation remains about `16 GiB`, hard `24 GiB`, with immutable NPZ
  resume.

## Required Work

1. Wait for explicit approval or rejection of the `80 h / 24 GiB` envelope.
2. If approved, reverify validation freeze, checkpoint, data, scaler,
   references, current runner, both GPUs, disk, process conflicts, and QQ.
3. Launch a new full-test root with `max_rows=0`, batch `8`, chunk `50`, dual
   RTX 3090, immutable resume, and exact QQ PID/status/completion bindings.
4. If rejected, keep Weather formal frozen test deferred and select no
   replacement or post-hoc shortcut.

## Boundary

Do not launch under the current `48 h` limit, retry Traffic, resume ECL,
retrain or reselect Weather, enable AMP, calibrate, use CPU fallback, change
feature interactions, move/delete large artifacts, or touch `paper/`. The
8-query gate is diagnostic resource evidence and cannot be reported as a full
test or probability comparison unit.

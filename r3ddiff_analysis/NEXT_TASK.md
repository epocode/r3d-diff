# Next Task: Resolve the Remaining ECL Transfer

## Objective

Wait for the user's explicit storage/transfer instruction for the remaining
complete ECL package. Do not begin packaging ECL on the current F drive because
its estimated compressed size is about `161--163 GiB`, while only
`83,713,830,912` bytes (`77.962 GiB`) remain available.

## Completed Boundary

- Traffic: 15 volumes, `301,362,455,744` bytes;
- ETTm1: 2 volumes, `11,385,650,593` bytes;
- Weather: 3 volumes, `22,555,726,775` bytes;
- all three packages have manifests and per-volume SHA256 checksums;
- ECL: not staged;
- ETTm1/Weather/Traffic source artifacts have been deleted after verified
  F-drive staging and now require archive extraction for local recovery;
- ECL source artifacts remain intact;
- source repositories remain unpackaged; dirty SimDiff still requires a later
  commit-or-patch decision.

## Safety Boundary

- do not start ECL packaging without enough destination capacity and a new
  explicit user instruction;
- do not delete, move, replace or overwrite completed F-drive packages;
- do not delete any additional source artifact merely because another package
  exists;
- do not delete any ECL source artifact before a complete ECL destination
  package has been written and verified;
- do not process `manual_supervisor.pid` or `supervisor.pid`;
- do not rerun metrics, access tests, calibrate outputs or modify `paper/`.

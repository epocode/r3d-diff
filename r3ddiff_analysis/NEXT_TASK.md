# Next Task: Complete Cross-Server Artifact Handoff

## Objective

Wait for the user to copy the four verified per-dataset packages and the
SimDiff modification bundle to the main server, then perform only the
explicitly requested verification, extraction and branch merge there.

## Completed Boundary

- F drive Traffic: 15 volumes, `301,362,455,744` bytes;
- F drive ETTm1: 2 volumes, `11,385,650,593` bytes;
- F drive Weather: 3 volumes, `22,555,726,775` bytes;
- Windows C desktop ECL: 17 volumes, `172,416,130,577` bytes;
- every package has a manifest and per-volume SHA256 index;
- ETTm1, Weather and Traffic WSL/E-drive source artifacts were deleted only
  after their verified F-drive copies were complete;
- all four datasets' local reproduction artifacts have been deleted after
  their verified transfer packages were completed;
- source repositories remain unpackaged; dirty SimDiff changes are preserved
  without a commit in the verified desktop bundle
  `simdiff_local_modifications_20260805.tar.gz`.

## Safety Boundary

- do not move, replace, overwrite or delete any completed F-drive or C-desktop
  package;
- do not assume a missing local dataset artifact means the reproduction never
  completed; recover it only from the verified transfer package;
- do not infer permission to unpack archives or modify the main server;
- do not process `manual_supervisor.pid` or `supervisor.pid`;
- do not rerun metrics, access tests, calibrate outputs or modify `paper/`;
- apply the SimDiff patch only to a clean clone at its recorded base commit;
  do not claim exact large-run reproducibility before that application is
  verified on the destination server.

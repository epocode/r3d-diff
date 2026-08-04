# Next Task: Complete Cross-Server Artifact Handoff

## Objective

Wait for the user to copy the four verified per-dataset packages to the main
server, then perform only the explicitly requested handoff verification or
source cleanup.

## Completed Boundary

- F drive Traffic: 15 volumes, `301,362,455,744` bytes;
- F drive ETTm1: 2 volumes, `11,385,650,593` bytes;
- F drive Weather: 3 volumes, `22,555,726,775` bytes;
- Windows C desktop ECL: 17 volumes, `172,416,130,577` bytes;
- every package has a manifest and per-volume SHA256 index;
- ETTm1, Weather and Traffic WSL/E-drive source artifacts were deleted only
  after their verified F-drive copies were complete;
- all ECL source artifacts remain intact;
- source repositories remain unpackaged; dirty SimDiff still requires a later
  commit-or-patch decision.

## Safety Boundary

- do not delete ECL sources until the user explicitly confirms that the ECL
  package has been copied to and verified on the main server, then explicitly
  requests deletion;
- do not move, replace, overwrite or delete any completed F-drive or C-desktop
  package;
- do not infer permission to unpack archives or modify the main server;
- do not process `manual_supervisor.pid` or `supervisor.pid`;
- do not rerun metrics, access tests, calibrate outputs or modify `paper/`;
- any later SimDiff source preservation must be a separately scoped commit or
  patch operation.

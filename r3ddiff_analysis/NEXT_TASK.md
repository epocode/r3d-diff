# Next Task: Await the Next Dataset Transfer Instruction

## Objective

Preserve the completed Traffic package on F drive and wait for the user's
explicit instruction about which remaining dataset, if any, to stage next.

## Completed Boundary

- Traffic package:
  `/mnt/f/r3ddiff_transfer_20260804/Traffic/`;
- 15 verified split volumes, `301,362,455,744` bytes total;
- F-drive free space after Traffic: `80,626,880,512` bytes (`75.090 GiB`);
- ETTm1, Weather and ECL transfer packages: not created;
- clean GitHub sources RAFT/SARAF/TEDM: not packaged;
- dirty SimDiff source: not packaged and not committed.

## Safety Boundary

- do not create another dataset package without a new explicit instruction;
- do not delete, move, replace or overwrite the completed Traffic volumes;
- do not delete source artifacts after staging;
- do not modify the external SimDiff repository until the user chooses whether
  to preserve its necessary changes as a commit or patch;
- do not process `manual_supervisor.pid` or `supervisor.pid`;
- do not rerun metrics, access tests, calibrate outputs or modify `paper/`.

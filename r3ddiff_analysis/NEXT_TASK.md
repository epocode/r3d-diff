# Next Task: Stage the Traffic Reproduction Transfer on F Drive

## Objective

Construct the agreed transfer layout on `/mnt/f` and stage only the complete
Traffic dataset package. Leave ETTm1, Weather and ECL artifacts unchanged and
unstaged until the user gives a later instruction.

## Traffic Package Scope

- exact Traffic CSV and its identity;
- complete Traffic reproduction artifacts for SimDiff, RAFT, SARAF and TEDM;
- TEDM validation/checkpoint/status/log metadata and complete raw validation;
- one logical TEDM raw-test part sequence `00000--03316`, using the valid
  canonical prefix and the external E-drive continuation without duplicating
  or including the three zero-byte canonical failure files;
- a transfer manifest and SHA256 checksums for staged archive volumes.

## Source-Repositories Boundary

- RAFT `bfe2320`, SARAF `d3eee1b` and TEDM `1d65888` are clean GitHub clones;
  do not package their source trees.
- SimDiff `36bc151` has local changes. Do not package or commit its source in
  this stage. Record the necessary streaming-test/environment changes and wait
  for the user's later decision on preserving them as a patch or commit.

## Safety Boundary

- verify F-drive capacity and a same-directory atomic rename before writing;
- write a compressed, split, resumable transfer package beneath
  `/mnt/f/r3ddiff_transfer_20260804/Traffic/`;
- do not move, delete, overwrite or modify any source artifact;
- do not touch ETTm1, Weather or ECL transfer packages;
- do not process `manual_supervisor.pid` or `supervisor.pid`;
- do not rerun metrics, access tests, calibrate outputs or modify `paper/`.

After Traffic staging completes, report archive bytes, volume hashes and the
remaining F-drive space, then wait for the user's next transfer instruction.

# Cleanup of Sources Preserved on F Drive

Date: `2026-08-04`

## Result

After explicit user authorization, source experiment artifacts already stored
in the verified Traffic, ETTm1 and Weather F-drive packages were permanently
deleted.

| Filesystem | Removed | Free space after |
| --- | ---: | ---: |
| WSL root/C-backed storage | about `298.13 GB` (`277.7 GiB`) | `695,301,443,584` bytes (`647.5 GiB`) |
| E drive | about `66.93 GB` (`62.3 GiB`) | `143,529,050,112` bytes (`133.7 GiB`) |
| F drive | none | `83,713,830,912` bytes (`77.962 GiB`) |

## Removed Scope

- SimDiff ETTm1, Weather and Traffic artifact directories;
- RAFT ETTm1, Weather and Traffic artifact directories;
- SARAF ETTm1, Weather and Traffic artifact directories;
- TEDM ETTm1, Weather and Traffic campaign artifact directories;
- ignored TEDM ETTm1/Weather SDE/ODE diagnostic cache;
- external E-drive TEDM Traffic storage directory.

## Preserved Scope

- all F-drive split volumes, manifests and checksum files;
- all ECL artifacts for SimDiff, RAFT, SARAF and TEDM;
- ETTm1, Weather and Traffic CSV files;
- shared TEDM campaign metadata and tracked diagnostic reports;
- SimDiff, RAFT, SARAF and TEDM source repositories;
- user-owned PID files.

The deleted artifacts can now be recovered only by verifying and extracting
the corresponding F-drive archives. The cleanup did not move or alter ECL and
did not create enough F-drive space for its estimated `161--163 GiB` package.

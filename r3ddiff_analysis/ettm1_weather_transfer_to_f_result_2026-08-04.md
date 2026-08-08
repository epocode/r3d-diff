# ETTm1 and Weather Transfers to F Drive

Date: `2026-08-04`

## Result

Both complete dataset packages are staged:

| Dataset | Directory | Volumes | Archive bytes | GiB |
| --- | --- | ---: | ---: | ---: |
| ETTm1 | `/mnt/f/r3ddiff_transfer_20260804/ETTm1/` | 2 | `11,385,650,593` | `10.604` |
| Weather | `/mnt/f/r3ddiff_transfer_20260804/Weather/` | 3 | `22,555,726,775` | `21.007` |

F-drive free space after both packages is `83,713,830,912` bytes
(`77.962 GiB`). ECL was not staged.

## Package Scope

Each package contains:

- the exact dataset CSV and SHA256 identity;
- complete dataset artifacts for SimDiff, RAFT, SARAF and TEDM;
- TEDM campaign metadata;
- all corresponding TEDM SDE/ODE diagnostic caches and reports.

External source repositories were not packaged. RAFT, SARAF and TEDM are clean
GitHub clones; the dirty SimDiff source requires a later commit-or-patch
decision. Canonical artifacts remain intact in their original locations.

## Verification and Restore

All five per-volume hashes were calculated during staging. Verify and extract
one package on the destination server with:

```bash
cd /path/to/r3ddiff_transfer_20260804/ETTm1
sha256sum -c SHA256SUMS
cat r3ddiff_ETTm1_336_192_seed2021.tar.zst.part-* \
  | zstd -d -c \
  | tar -xf - -C /destination/path
```

Use the equivalent Weather directory and prefix for Weather. Extract directly
from the concatenated stream to avoid creating a duplicate combined archive.

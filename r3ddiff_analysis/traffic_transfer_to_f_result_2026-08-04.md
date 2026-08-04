# Traffic Reproduction Transfer to F Drive

Date: `2026-08-04`

## Result

Traffic-only staging is complete at:

```text
/mnt/f/r3ddiff_transfer_20260804/Traffic/
```

The directory contains 15 split `tar.zst` volumes, `MANIFEST.json`,
`SHA256SUMS`, `TRANSFER_STATUS.json`, and empty tar/zstd/split stderr logs.
Total archive size is `301,362,455,744` bytes (`280.666 GiB`); F-drive free
space after completion is `80,626,880,512` bytes (`75.090 GiB`).

## Package Scope

- exact Traffic CSV, SHA256
  `cb06463d56fa17d87f47027cd9389ceae82a69eddee51cdb61480e120dab0b16`;
- complete Traffic artifacts for SimDiff, RAFT, SARAF and TEDM;
- TEDM campaign metadata, checkpoint/validation/status/log files, raw
  validation parts and a logical continuous test part range `00000--03316`;
- three zero-byte canonical TEDM test files retained separately as failure
  evidence rather than inserted into the completed logical test view.

ETTm1, Weather and ECL were not staged. External source repositories were not
packaged: RAFT, SARAF and TEDM are clean GitHub clones; SimDiff has necessary
local changes and requires a later commit-or-patch decision.

## Verification and Restore

All 15 volume hashes were calculated during staging. On the destination
server, after copying all files in this directory, verify and extract with:

```bash
cd /path/to/r3ddiff_transfer_20260804/Traffic
sha256sum -c SHA256SUMS
cat r3ddiff_Traffic_336_192_seed2021.tar.zst.part-* \
  | zstd -d -c \
  | tar -xf - -C /destination/path
```

The split names are zero-padded, so normal lexical glob order is the required
stream order. Extract directly from the concatenated stream to avoid creating
a second 280.666-GiB combined archive.

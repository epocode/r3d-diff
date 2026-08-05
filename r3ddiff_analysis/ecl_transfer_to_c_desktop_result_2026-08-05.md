# ECL reproduction transfer to Windows C desktop

Completed: `2026-08-05T00:39:23+08:00`

## Outcome

The complete ECL reproduction package was copied from the canonical WSL
artifact workspace to:

`/mnt/c/Users/shann/Desktop/r3ddiff_transfer_20260804/ECL/`

The user had expanded Windows C before this operation. Initial available space
was `316,748,439,552` bytes and final available space was
`144,224,063,488` bytes. Source traversal was read-only; no ECL source artifact
was moved, removed or overwritten.

## Package identity

- archive base: `r3ddiff_ECL_336_192_seed2021.tar.zst`;
- archive format: zstd-compressed tar split into 10-GiB volumes;
- total: `172,416,130,577` bytes (`160.575 GiB`);
- volumes: 17 (`part-00` through `part-16`);
- full volumes: 16 at `10,737,418,240` bytes each;
- tail volume: `617,438,737` bytes;
- SHA256 of `SHA256SUMS`:
  `a9f7a77852c4dfd6ac8c870fa9160d6a89d71d231895e295ae141a3b0274e389`;
- ECL CSV SHA256:
  `7e45845d54c5219bad0ae6bc1b5316cf8ff9cead5d33fa998a5a51c2e4a497ad`;
- TEDM checkpoint SHA256:
  `e670f5bfaf4c40ff37962b348c03b1e64254cdf573f3ed5e98b5dceff146beae`.

The package includes the exact ECL CSV, complete ECL artifacts for SimDiff,
RAFT, SARAF and TEDM, TEDM campaign-level metadata, and the tracked TEDM
SDE/ODE diagnostic report files. GitHub source repositories are not included.
There was no ECL-specific ignored SDE/ODE cache directory to include.

## Verification

The packaging process reread every final volume and generated its SHA256.
Final read-only checks confirmed:

- manifest volume count, `SHA256SUMS` entry count and actual file count all
  equal 17;
- the sum of manifest volume sizes equals `172,416,130,577` bytes;
- every actual volume size equals its manifest size;
- every manifest digest equals its `SHA256SUMS` entry;
- SHA256 of `SHA256SUMS` equals the manifest value above;
- first-volume magic is `28b52ffd`, the expected zstd frame magic;
- no `*.partial*` file remains;
- tar, zstd, split and wrapper stderr logs are all empty.

The reused script version wrote the destination-space value under the legacy
field names `f_drive_free_bytes` and `f_drive_free_bytes_after`. For this ECL
run those fields refer to the Windows C filesystem mounted at `/mnt/c`, not F.
The tracked script was subsequently generalized to use `destination_*` field
names for future runs. The already verified manifest was not rewritten.

## Preserved source boundary

The following ECL sources remain present in WSL and were not deleted:

- SimDiff: `11,731,594` bytes;
- RAFT: `6,047,602` bytes;
- SARAF: `29,486,757` bytes;
- TEDM: `187,149,089,066` bytes.

Deletion remains a separate destructive action and requires a later explicit
user instruction after the package has been copied to and verified on the
main server.

## Subsequent cleanup

The user later explicitly clarified that the locally copied ECL sources should
also be deleted. The four source roots above were removed on
`2026-08-05T09:37:50+08:00` after the package identity was rechecked. See
`r3ddiff_analysis/ecl_transferred_source_cleanup_result_2026-08-05.md`.

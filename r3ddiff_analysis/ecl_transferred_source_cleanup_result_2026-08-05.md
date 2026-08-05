# ECL transferred-source cleanup

Completed: `2026-08-05T09:37:50+08:00`

## Outcome

After the user clarified that all files already preserved in transfer archives
should be deleted locally, including ECL, the four exact ECL artifact roots
were permanently removed:

- `r3ddiff_analysis/simdiff_matched_336_192/ECL/`;
- `r3ddiff_analysis/raft_matched_336_192/campaign_20260731T181812Z/ECL/`;
- `r3ddiff_analysis/saraf_matched_336_192/campaign_20260801T011132Z/ECL/`;
- `r3ddiff_analysis/tedm_matched_336_192/campaign_20260801T055500Z/ECL/`.

Their measured apparent total was `187,196,355,019` bytes (`174.340 GiB`).
None contained a Git-tracked file, and no experiment process was running.

## Pre-delete archive verification

The destination package remained at
`/mnt/c/Users/shann/Desktop/r3ddiff_transfer_20260804/ECL/` with:

- `status=complete`;
- 17 volumes;
- `172,416,130,577` archive bytes;
- `SHA256SUMS` SHA256
  `a9f7a77852c4dfd6ac8c870fa9160d6a89d71d231895e295ae141a3b0274e389`.

This cleanup did not rehash all 160.575 GiB because every final volume had
already been reread and hashed during package completion. It reconfirmed the
complete status, exact volume count and exact total bytes before deletion.

## Preserved boundary

The following remain present and unchanged:

- the complete ECL desktop transfer package, manifest and checksum index;
- the ECL CSV;
- shared TEDM campaign metadata outside the dataset directory;
- SimDiff, RAFT, SARAF and TEDM source repositories;
- `simdiff_local_modifications_20260805.tar.gz` and its checksum;
- the completed ETTm1, Weather and Traffic F-drive packages;
- `manual_supervisor.pid` and `supervisor.pid`.

Post-delete root-filesystem available space was `881,597,026,304` bytes
(`821.051 GiB`). The deleted ECL artifacts are not locally recoverable except
by extracting the verified desktop package.

# SARAF Matched 336/192 Result

Campaign `20260801T011132Z` completed all four datasets at
`2026-08-01T02:31:08Z`. It used the frozen point-only protocol:
`seq_len=336`, `pred_len=192`, `features=M`, seed `2021`, validation-selected
checkpoints, and one post-freeze full test per dataset.

| Dataset | Best epoch | Validation MSE | Test MSE | Test MAE | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| ETTm1 | 10 | 0.4782755991 | 0.3314226610 | 0.3712304693 | 11,329/11,329 |
| Weather | 6 | 0.4803505931 | 0.2182196641 | 0.2746223686 | 10,348/10,348 |
| ECL | 10 | 0.1239300639 | 0.1450205914 | 0.2421534280 | 5,069/5,069 |
| Traffic | 10 | 0.3407635925 | 0.4119641648 | 0.2902283767 | 3,317/3,317 |

Weather is an out-of-paper method extension because the SARAF paper does not
evaluate Weather. The paper uses look-back 720 and three-run means, so its
horizon-192 ETTm1, Electricity, and Traffic values are reference targets only,
not protocol-matched rows.

## Verification

- Campaign status: `four_dataset_frozen_test_complete`.
- Elapsed time: `4,775.10 s` (about 79.6 minutes).
- Campaign size: `170,377,927` bytes.
- All four actual checkpoint SHA256 values match their validation freeze and
  test metric records.
- All train/validation and test status markers are complete.
- Nine stderr logs were checked and all are empty.
- No `pred.npy`, `true.npy`, raw sample arrays, or probability metrics were
  written or authorized.
- No campaign or child process remains.

Ignored retrieval caches and checkpoints remain under
`r3ddiff_analysis/saraf_matched_336_192/campaign_20260801T011132Z/`.

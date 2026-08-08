# RAFT Matched 336/192 Four-Dataset Result

Campaign `20260731T181812Z` completed sequential train/validation selection and
frozen full test for ETTm1, Weather, ECL, and Traffic.

## Protocol

- `seq_len=336`, `pred_len=192`, `features=M`, seed `2021`;
- clean official RAFT commit
  `bfe2320f5d719d1e2a024330de3410b370bbb2a9`;
- exact full train-memory float32 Pearson retrieval, periods `{4,2,1}`;
- paper horizon-192 LR/top-m, 10 epochs, validation-MSE checkpoint selection;
- test opened only after `validation_freeze.json` and streamed MSE/MAE only;
- deterministic point-only baseline: no probability metrics or prediction arrays.

## Results

| Dataset | Best epoch | Validation MSE | Test MSE | Test MAE | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| ETTm1 | 10 | 0.4782359708 | 0.3302930948 | 0.3668812807 | 11,329/11,329 |
| Weather | 8 | 0.4947731508 | 0.2218382756 | 0.2734715486 | 10,348/10,348 |
| ECL | 10 | 0.1275426296 | 0.1502317113 | 0.2473502142 | 5,069/5,069 |
| Traffic | 10 | 0.3382913228 | 0.4130432003 | 0.2870521770 | 3,317/3,317 |

The paper's horizon-192 MAE targets use validation-selected look-back 720:
ETTm1 `0.367`, Weather `0.264`, Electricity `0.247`, Traffic `0.277`. ETTm1
and ECL reproduce those values after three-decimal rounding; Weather and
Traffic are higher by about `0.0095` and `0.0101`. Because this project freezes
look-back 336, the local results are comparison-authoritative and the published
numbers remain non-matched targets.

## Verification

- Campaign status and completion marker both report
  `four_dataset_frozen_test_complete`.
- Elapsed time: `2,604.3137278556824 s`; size: `64,444,263` bytes.
- Every test shape equals `(full_test_windows, 192, channels)`.
- All selected checkpoint hashes match freeze and test records.
- All eight long-stage stderr logs have zero bytes.
- No `.npy` or `.npz` prediction arrays exist in the campaign directory.
- QQ monitoring was disabled only under the user's explicit instruction for
  this server; PID/status/progress and time/disk watchdog provenance remain.

Large ignored artifacts remain at
`r3ddiff_analysis/raft_matched_336_192/campaign_20260731T181812Z/`.

# Traffic No-Retrieval direct raw full-test result

The same-root recovery completed normally at `2026-07-24T15:53:08Z` with
`exit_code=0` and `reason=raw_test_complete`. The canonical run is
`20260724T043008Z`; successful attempt is `20260724T075939Z`.

## Frozen protocol and coverage

- protocol SHA256:
  `ab246fe09d8392f38224543fa9a6f1c61d9f60fd7b78e5a6a891da736cea5a3c`;
- checkpoint/model SHA256:
  `3d19a48e...7003` / `b674ea53...754d`;
- raw scales `(1.0,1.0)`, power `1.0`, seed `2021`, 20 sampling steps;
- compact test cache `26/26` shards and `3,317/3,317` ordered queries;
- `830/830` immutable sample parts and 100 samples/query;
- no validation reselection, calibration, CPU fallback, or test-driven
  configuration change.

The sample manifest SHA256 is `fca14c7b...c6f4`, completion SHA256 is
`b91e8a41...28925`, and final metrics SHA256 is `a5d6471d...364e8`.

## Raw metrics

| MSE | MAE | sample CRPS | D3U-style CRPS_SUM | PICP90 |
| ---: | ---: | ---: | ---: | ---: |
| 0.408751869 | 0.276137619 | 0.279766578 | 0.160700884 | 0.945635665 |

The matching PatchTST anchor is MSE/MAE
`0.408751869/0.276137619`. Changes are approximately `+1.0e-9` and
`-5.4e-10` in relative terms, so the frozen 1% point non-regression gate
passes.

Against Traffic Full R3D raw CRPS/CRPS_SUM
`0.331732555/0.155666291`, retrieval loses marginal CRPS but improves
CRPS_SUM. This is a mixed internal-control result: one win in two probability
units, not evidence of uniform retrieval benefit.

## Resources and incident history

The final canonical root occupies about `225 GiB`, below the `240 GiB` hard
limit. The first attempt stopped fail-closed during cache construction after
an NVML `Unknown Error`; nine immutable shards were preserved. After explicit
user confirmation and restored four-card health, the second attempt reused
those shards and completed without another CUDA/NVML, thermal, memory, disk,
or CPU-fallback event.

Large cache shards and sample parts remain ignored under the canonical root
and are not committed.

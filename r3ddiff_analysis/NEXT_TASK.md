# Next Task: Confirm Traffic NsDiff Frozen Test

## Objective

Decide whether to launch the Traffic matched NsDiff frozen-test export and
scoring from the completed validation freeze. Do not start test access,
frozen-test sampling, downloads, post-hoc calibration, large artifact
relocation, CPU fallback, or `paper/` work unless the user explicitly confirms
the Traffic test stage and budget.

## Completed Validation Freeze

- Dataset: Traffic.
- Run id: `20260728T073335Z`.
- Run root:
  `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Traffic/seed_2021/20260728T073335Z/`.
- Status: `exit_code=0`, `reason=validation_freeze_complete`, ended
  `2026-07-28T16:20:32Z`.
- Validation freeze:
  `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Traffic/seed_2021/20260728T073335Z/validation_freeze.json`.
- `validation_freeze.json` SHA256:
  `84a742a9198e3f7a75954cf44ff63b5c328ef9534aad8b774b70f328f3842360`.
- Epochs completed: `12`; early stop: `true`.
- Selection metric: validation-only raw `val.crps`.
- Selected epoch: `2`; best `val.crps=0.34507987710614557`.
- Frozen checkpoint SHA256:
  - model:
    `fce1a8847085a9eccd87e94279fd1228ea8b3359a8348443995a9e71dc0f0a9c`
  - condition predictor:
    `336840d49c1a94952068d828fcb2ae6600e708c432ec2c333e14851f5b86659f`
  - global condition predictor:
    `2dffd3b9ecc5f9cf2690ed3c1468f05728b7738b0a9f1d7ee70ffb368ccfd907`
- Monitor job `nsdiff-traffic-trainval-20260728T073335Z` finished with
  outcome `complete` and notification outcome `complete`.
- Test access remained forbidden throughout train/validation.

## Frozen-Test Protocol Awaiting Confirmation

Prepared protocol:
`r3ddiff_analysis/nsdiff_traffic_frozen_test_protocol_2026-07-28.json`.

Current protocol status is `frozen_test_protocol_requires_confirmation`, with
`test_access_authorized=false`.

Proposed command only after explicit Traffic test confirmation:

```bash
PYTHONPATH=/root/coding/NsDiff /root/coding/Time-Series-Library/.venv/bin/python \
  /root/coding/Time-Series-Library/tools/run_nsdiff_matched_336_192.py frozen-test \
  --dataset Traffic \
  --output-root /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Traffic/seed_2021/20260728T073335Z \
  --validation-freeze /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Traffic/seed_2021/20260728T073335Z/validation_freeze.json \
  --seed 2021 \
  --batch-size 8 \
  --part-rows 16 \
  --score-chunk-size 16 \
  --device cuda:0 \
  --confirm-test-access
```

After export, rerun standardized scoring on the same raw ensemble:

```bash
/root/coding/Time-Series-Library/.venv/bin/python \
  /root/coding/Time-Series-Library/tools/rescore_nsdiff_frozen_test_standardized.py \
  --dataset Traffic \
  --output-root /root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/Traffic/seed_2021/20260728T073335Z \
  --batch-size 8 \
  --score-chunk-size 16 \
  --expected-rows 3317
```

## Budget And Stop Conditions

- Expected test rows: `3317`.
- Expected parts: `208` at `part_rows=16`.
- Raw Traffic sample tensor estimate: about `204.5 GiB`; samples plus targets
  about `206.6 GiB`.
- Proposed disk budget: `220--280 GiB`; hard stop `320 GiB`.
- Proposed wall time on RTX 2080 Ti class GPU: `8--20 h`; hard stop `30 h`.
- QQ monitor registration is mandatory for the long frozen-test process and
  must bind the actual PID/start ticks, command fragment, run directory,
  status file, and `test_metrics_standardized.json` completion marker.

Stop immediately on any source/checkpoint/data/protocol mismatch,
auto-download attempt, CUDA/NVML failure, CPU fallback need, non-finite
samples/targets/metrics, coverage mismatch, or any test-time calibration or
parameter change.

Default user-facing progress for a future frozen-test run must show only
part/query/sample coverage, not GPU/process/monitor diagnostics, unless the
user explicitly asks for debugging details.

# SARAF Matched 336/192 Reproduction

SARAF is reproduced as a point-only supplementary baseline. It is excluded
from CRPS and CRPS_SUM because it does not generate a raw sample ensemble.

## Pinned inputs

- Paper: `papers/SARAF_KDD2026_2606.04135.pdf`
- Source: `/home/epoc/coding/SARAF` at
  `d3eee1b9542af29799847c2718ec7fc5ae7e07ea`
- Protocol: `r3ddiff_analysis/saraf_matched_336_192_protocol_v1.json`
- Runner: `tools/run_saraf_matched_336_192.py`
- Campaign launcher: `tools/launch_saraf_matched_campaign.py`

The matched protocol deliberately replaces the paper's `seq_len=720` and
three-run average with `seq_len=336`, `pred_len=192`, and seed `2021`. Weather
is not in the SARAF paper and is reported only as an out-of-paper extension.

## Safe commands

Identity-only preflight:

```bash
/home/epoc/coding/SimDiff/.venv/bin/python \
  tools/run_saraf_matched_336_192.py preflight \
  --data-root /home/epoc/coding/dataset \
  --saraf-root /home/epoc/coding/SARAF
```

Train/validation fails closed without `--confirm-long-run` and does not create
a test dataset:

```bash
/home/epoc/coding/SimDiff/.venv/bin/python \
  tools/run_saraf_matched_336_192.py train-val \
  --dataset ETTm1 --run-dir <RUN_DIR> \
  --device cuda:0 --confirm-long-run
```

Frozen test additionally requires `--confirm-test-access` and an existing
`validation_freeze.json`:

```bash
/home/epoc/coding/SimDiff/.venv/bin/python \
  tools/run_saraf_matched_336_192.py frozen-test \
  --run-dir <RUN_DIR> --device cuda:0 \
  --confirm-long-run --confirm-test-access
```

After explicit confirmation of the full resource and test scope, the guarded
continuous launcher is:

```bash
/home/epoc/coding/SimDiff/.venv/bin/python \
  tools/launch_saraf_matched_campaign.py launch \
  --monitor-disabled --max-hours 12 --max-gib 5 \
  --confirm-resources --confirm-test-access
```

The launcher runs datasets sequentially, preserves the validation/test
boundary, provides structured batch/part progress, and stops on resource or
protocol failures. The `--monitor-disabled` flag is valid only for this server
under the user's explicit prior instruction.

## Completed results

Campaign `20260801T011132Z` completed in `4,775.10 s` using `170,377,927`
bytes. Matched MSE/MAE are ETTm1 `0.3314226610/0.3712304693`, Weather
`0.2182196641/0.2746223686`, ECL `0.1450205914/0.2421534280`, and Traffic
`0.4119641648/0.2902283767`. Full coverage and integrity evidence is recorded
in `r3ddiff_analysis/saraf_matched_336_192_result_2026-08-01.{md,json}`.

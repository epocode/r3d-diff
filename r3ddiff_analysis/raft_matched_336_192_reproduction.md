# RAFT Matched 336/192 Reproduction

This package reproduces the deterministic RAFT point baseline under the
R3D-Diff comparison protocol. RAFT contributes only MSE and MAE. It does not
produce a probabilistic sample ensemble and must not enter CRPS or CRPS_SUM
comparisons.

## Source and paper

- Paper: `papers/RAFT_ICML2025_2505.04163.pdf`
- Official source: `https://github.com/archon159/RAFT.git`
- Pinned source commit: `bfe2320f5d719d1e2a024330de3410b370bbb2a9`
- Protocol: `r3ddiff_analysis/raft_matched_336_192_protocol_v1.json`
- Runner: `tools/run_raft_matched_336_192.py`

The paper uses a validation-selected look-back length of 720 for the reported
horizon-192 rows. The matched run intentionally overrides it with the project
protocol's `seq_len=336`. Published values are therefore targets, not matched
results. The paper's horizon-192 learning rate and retrieval counts are frozen
without another test-dependent search: learning rate `1e-3` for every dataset,
`topm=20` for ETTm1, and `topm=1` for Weather, ECL, and Traffic.

## Why the stock entry point is not used

The official code constructs train, validation, and test datasets while the
model is built, precomputes test retrieval before training, evaluates test loss
after every epoch, and calls final test immediately after training. That flow
violates the repository rule that test access begins only after validation
freeze.

The stock retrieval implementation also materializes every overlapping input
window and three full retrieved-future tensors in RAM. That is not executable
for ECL or Traffic on the current 9.7 GiB host. The matched runner performs the
same exhaustive float32 Pearson search in candidate/query blocks. It stores
only top-m indices, scores, and weights, then reconstructs the retrieved train
future values for each model batch. No ANN approximation or stride change is
used in a formal run.

## Commands

Identity-only preflight (safe and short):

```bash
/home/epoc/coding/SimDiff/.venv/bin/python \
  tools/run_raft_matched_336_192.py preflight \
  --data-root /home/epoc/coding/dataset \
  --raft-root /home/epoc/coding/RAFT \
  --output r3ddiff_analysis/raft_matched_336_192/preflight.json
```

Train/validation is fail-closed without `--confirm-long-run`. It does not
instantiate a test split:

```bash
/home/epoc/coding/SimDiff/.venv/bin/python \
  tools/run_raft_matched_336_192.py train-val \
  --dataset ETTm1 \
  --data-root /home/epoc/coding/dataset \
  --raft-root /home/epoc/coding/RAFT \
  --run-dir r3ddiff_analysis/raft_matched_336_192/ETTm1/seed_2021/<RUN_ID> \
  --device cuda:0 --confirm-long-run
```

After `validation_freeze.json` exists, frozen test remains fail-closed without
both confirmations:

```bash
/home/epoc/coding/SimDiff/.venv/bin/python \
  tools/run_raft_matched_336_192.py frozen-test \
  --run-dir r3ddiff_analysis/raft_matched_336_192/ETTm1/seed_2021/<RUN_ID> \
  --data-root /home/epoc/coding/dataset \
  --raft-root /home/epoc/coding/RAFT \
  --device cuda:0 --confirm-long-run --confirm-test-access
```

Both long commands update `progress.json` atomically. Ordinarily the production
launcher binds the actual PID, status file, completion marker, command
fragment, and run directory to `training-completion-monitor`. For the current
server only, the user explicitly stated that QQ monitoring belongs to another
server and is unnecessary; the launcher records this exception while retaining
PID/status/progress provenance and resource watchdogs.

## Continuous campaign launcher

The guarded four-dataset launcher is:

```bash
python3 tools/launch_raft_matched_campaign.py preflight
```

After the complete resource/test scope is explicitly confirmed, the normal
launch form is:

```bash
python3 tools/launch_raft_matched_campaign.py launch \
  --max-hours 12 --max-gib 5 \
  --confirm-resources --confirm-test-access
```

It supervises ETTm1, Weather, ECL, and Traffic sequentially, registers the
campaign and each long child process, terminates on time/disk overflow, and
fails closed if monitor registration is not visible. The explicit
server-specific exception uses `--monitor-disabled`; it must not be inferred
or reused on another server without new user authorization.

## Completed matched results

Campaign `20260731T181812Z` completed all four datasets in 2,604.31 seconds and
64,444,263 bytes. Each test uses the validation-selected checkpoint and full
coverage:

| Dataset | Best epoch | Validation MSE | Test MSE | Test MAE | Test windows |
| --- | ---: | ---: | ---: | ---: | ---: |
| ETTm1 | 10 | 0.4782359708 | 0.3302930948 | 0.3668812807 | 11,329 |
| Weather | 8 | 0.4947731508 | 0.2218382756 | 0.2734715486 | 10,348 |
| ECL | 10 | 0.1275426296 | 0.1502317113 | 0.2473502142 | 5,069 |
| Traffic | 10 | 0.3382913228 | 0.4130432003 | 0.2870521770 | 3,317 |

The paper's horizon-192 MAE targets are 0.367, 0.264, 0.247, and 0.277 for
ETTm1, Weather, Electricity, and Traffic, respectively. ETTm1 and ECL match at
three-decimal precision. Weather and Traffic are about 0.0095 and 0.0101
higher. This is not an identity failure: the paper uses validation-selected
look-back 720 for those rows, while the frozen R3D-Diff comparison protocol
requires 336. The local values above are the comparison-authoritative results.

Full runtime caches and checkpoints remain ignored under
`r3ddiff_analysis/raft_matched_336_192/campaign_20260731T181812Z/`. The tracked
summary is `r3ddiff_analysis/raft_matched_336_192_result_2026-08-01.{md,json}`.

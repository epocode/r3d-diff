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

Both long commands update `progress.json` atomically. A production launcher
must bind the actual PID, status file, completion marker, command fragment, and
run directory to `training-completion-monitor` before the run is considered
properly started.

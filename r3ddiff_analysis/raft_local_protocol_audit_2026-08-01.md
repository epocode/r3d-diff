# RAFT Local Protocol and Execution Audit

Date: `2026-08-01`

## Identity

- Paper: `Retrieval Augmented Time Series Forecasting`, ICML 2025,
  arXiv `2505.04163`.
- Local PDF: `papers/RAFT_ICML2025_2505.04163.pdf`, SHA256
  `d6dfa9d3eb056c83159b6bf5dd8dde3e3e2c2b73d91aef415611d0e2955a460c`.
- Official source: `/home/epoc/coding/RAFT`, clean `main` commit
  `bfe2320f5d719d1e2a024330de3410b370bbb2a9`, remote
  `https://github.com/archon159/RAFT.git`.
- Four local CSV files pass the existing matched manifest's SHA256, row,
  channel, split, and window-count checks.

## Protocol disposition

RAFT is a deterministic point forecaster. It is eligible only for the point
supplementary MSE/MAE table and cannot enter sample CRPS or CRPS_SUM.

The official entry point is not protocol-safe as written. It constructs the
test dataset and precomputes test retrieval while building the model, computes
test loss after every epoch, and immediately runs final test. The matched
runner separates train/validation from frozen test and prevents test access
until `validation_freeze.json` exists and explicit test confirmation is given.

The paper's horizon-192 learning rate and retrieval count are frozen before
execution: learning rate `1e-3` for all four datasets, `topm=20` for ETTm1,
and `topm=1` for Weather/ECL/Traffic. Periods are `{1,2,4}`, temperature is
`0.1`, batch size is `32`, training is 10 epochs with the official type-1
learning-rate schedule, and minimum full-validation MSE selects the checkpoint.
The comparison protocol intentionally changes the paper-selected look-back
window from `720` to `336`; published paper rows are targets only.

## Executability changes

The current host has one RTX 5070 with 12,227 MiB VRAM, 9.7 GiB RAM, and about
835 GiB free disk. The official implementation materializes all overlapping
windows and three full retrieved-future tensors. That exceeds host RAM for ECL
and Traffic.

`tools/run_raft_matched_336_192.py` instead performs the same exhaustive
float32 Pearson search in resumable candidate/query blocks. It persists only
top-m indices, scores, and softmax weights, then reconstructs train-memory
future values per model batch. Formal stride remains 1 and no ANN or other
approximation is used. Total retrieval-cache payload for all train/validation/
test splits is about 42 MiB; checkpoints and logs keep the proposed new-output
budget below 5 GiB. Raw prediction arrays are not written.

## Validation evidence

- Standard-library preflight:
  `r3ddiff_analysis/raft_matched_336_192/preflight_2026-08-01.json`, status
  `pass`, no test access.
- Synthetic CUDA equivalence: the blockwise retrieval/store output matches the
  official `RetrievalTool` with `rtol=2e-5, atol=2e-5`.
- ETTm1 real-data smoke: 2 validation queries, 1,024 train candidates, output
  and target shape `(2,192,7)`, finite output, about `0.62 s`, no test access.
- Traffic worst-dimension benchmark: 32 validation queries against all 11,753
  train candidates, output/target shape `(4,192,862)`, finite output, retrieval
  plus forward about `11.24 s`, no test access.

Using the Traffic measurement and the exact query/candidate/channel counts,
estimated exhaustive retrieval time is approximately:

| Dataset | Train retrieval | Validation retrieval | Frozen-test retrieval |
| --- | ---: | ---: | ---: |
| ETTm1 | 4.7 min | 1.6 min | 1.6 min |
| Weather | 15.9 min | 2.2 min | 4.5 min |
| ECL | 58.9 min | 8.0 min | 16.7 min |
| Traffic | 68.2 min | 9.1 min | 19.3 min |

The retrieval subtotal is about 3.5 hours. The requested authorization envelope
should reserve up to 12 wall-clock hours for retrieval, 10-epoch training,
per-epoch full validation, frozen test, I/O, and recovery overhead.

## Launch boundary

Long execution has not started. Proposed continuous scope, requiring one user
confirmation, is:

- sequential ETTm1, Weather, ECL, Traffic;
- exclusive `cuda:0` on the RTX 5070, no CPU fallback;
- seed `2021` only, deterministic point outputs (no `samples` parameter);
- train/validation checkpoint freeze followed by test access only for that
  frozen checkpoint, then streamed MSE/MAE;
- at most 12 hours total and at most 5 GiB new outputs;
- resume at completed retrieval candidate blocks and completed training epochs;
- stop on CUDA/NVML failure, protocol/source/data identity mismatch, leakage,
  non-finite values, time/disk budget risk, or any required configuration
  change;
- QQ completion monitor registration bound to the actual process, run
  directory, status file, and completion marker for every long stage.

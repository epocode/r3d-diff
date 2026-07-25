# Next Task: Fix NsDiff DataParallel validation failure

## Objective

Make the NsDiff ETTm1 matched no-test train/validation runner complete
validation under the four-GPU protocol, or replace the current four-GPU
design with a verified fair alternative, without test access.

## Current Failed Run

- Dataset: ETTm1.
- Run ID: `20260725T024742Z`.
- Root:
  `/root/coding/Time-Series-Library/r3ddiff_analysis/nsdiff_matched_336_192/ETTm1/seed_2021/20260725T024742Z/`.
- Former outer PID / session / process group: `996840`.
- Device request: `cuda:0,1,2,3`.
- Parallel mode attempted: `torch.nn.DataParallel`.
- Test access: forbidden.

## Failure

- Training epoch 0 completed.
- Validation started, then failed before producing validation metrics.
- Error:
  `RuntimeError: The size of tensor a (32) must match the size of tensor b (8) at non-singleton dimension 0`.
- Stack location:
  `/root/coding/NsDiff/src/layer/nsdiff_utils.py:p_sample`, called from
  `/root/coding/NsDiff/src/experiments/NsDiff.py:_process_val_batch`.
- Interpretation: the current DataParallel wrapper works for training
  forward/backward, but NsDiff validation sampling directly mixes
  model-internal tensors and DataParallel-split outputs. Batch dimension `32`
  from the outer validation batch collides with per-GPU chunk dimension `8`.

## Verified State

- Process group `996840` has no remaining processes.
- All four GPUs are idle again.
- Run root size is `170K`.
- No checkpoint-like files were produced:
  - no `*.pth`;
  - no `validation_history.jsonl`;
  - no `validation_freeze.json`.
- No sample arrays, part caches, full validation export, or test artifacts
  were produced.
- No new output-root leak appeared under `/root/coding/NsDiff`; only old
  failed run `20260725T021844Z` remains there.

## Candidate Fixes To Audit

- Preferred minimal fix: keep DataParallel for train batches, but unwrap the
  three models for validation sampling on primary device `cuda:0`, while
  preserving checkpoint key compatibility and protocol identity.
- Alternative: disable DataParallel entirely for NsDiff because validation
  sampling is structurally incompatible, and relaunch single-GPU only after
  user confirmation.
- Higher-risk alternative: rewrite NsDiff validation sampling for real
  multi-GPU chunking/aggregation; only do this if the minimal fix is not
  acceptable.

## Required Validation Before Relaunch

- Add focused tests for DataParallel state dict compatibility and validation
  unwrapping behavior.
- Run unit tests and py_compile.
- Run guarded no-training command to verify manifests.
- Do not start long training until the revised protocol, budget, and stop
  conditions are reported and explicitly confirmed by the user.

## Authorization Boundary

Do not start long training, full validation export outside the train/validation
loop, full-test sampling, test loader/export/scoring, post-hoc calibration,
remote execution, dependency downgrades, or artifact relocation without fresh
user confirmation. Do not modify, review, or compile `paper/`.

# Next Task: Restore RATD Official TCN Reference Path

## Objective

Make RATD's official reference-conditioning path executable under the matched
no-test protocol before any formal RATD retraining.

## Starting Point

- The prior RATD ETTm1 validation freeze
  `r3ddiff_analysis/ratd_matched_336_192/ETTm1/seed_2021/20260729T053845Z/`
  is **suspect** and must not advance to frozen test.
- `reference_mode=disabled` is debug/ablation only, not RATD reproduction.
- `reference_mode=nearest_train_history` is a semantic smoke only, not the
  official RATD TCN reference generator.
- Official reference audit reports:
  - `r3ddiff_analysis/ratd_official_reference_audit_2026-07-30.md`;
  - `r3ddiff_analysis/ratd_official_reference_audit_2026-07-30.json`.

## Current Blockers

- `/root/coding/RATD/TCN-master/retrieval.py` imports missing
  `TCN.word_cnn.model.TCN`.
- The local encoder checkpoint exists but is pickled as the missing
  `TCN.word_cnn.model.TCN` class.
- Stock `retrieval.py` has executable bugs: undefined `x`, `reitrieval`
  typo, `retrival`/`retrieval` mismatch.
- Reference filename mismatch: config writes `ele_id_list.pt`, while
  `dataset_forecasting.py` reads `ele_idx_list.pt`.

## Required Next Step

Restore or implement a no-test matched official-reference generator that:

- uses the official TCN encoder semantics or audited official artifacts;
- supports matched `seq_len=336`, `pred_len=192`;
- uses train-only standardized history windows for retrieval;
- excludes train self-retrieval;
- allows val queries to retrieve train memory only;
- instantiates no test dataset/loader;
- writes manifest hashes for reference indices/tensors.

Only after a small reference-generator smoke and RATD forward/train-val smoke
pass may a corrected formal RATD ETTm1 train/validation relaunch be proposed.

## Boundary

Do not launch long RATD training, frozen-test sampling, post-hoc calibration,
downloads, large artifact relocation, or `paper/` work. Frozen test remains
forbidden.

# Next Task: Decide RATD Baseline Path After Official Artifact NO-GO

## Objective

Choose the next RATD baseline path after the official TCN artifact recovery
attempt proved incompatible with the matched `336/192` protocol.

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
- Official artifact/checkpoint attempt reports:
  - `r3ddiff_analysis/ratd_official_artifact_attempt_2026-07-30.md`;
  - `r3ddiff_analysis/ratd_official_artifact_attempt_2026-07-30.json`.

## Current Blockers

- `/root/coding/RATD/TCN-master/retrieval.py` imports missing
  `TCN.word_cnn.model.TCN`.
- The local encoder checkpoint exists but is pickled as the missing
  `TCN.word_cnn.model.TCN` class.
- Stock `retrieval.py` has executable bugs: undefined `x`, `reitrieval`
  typo, `retrival`/`retrieval` mismatch.
- Reference filename mismatch: config writes `ele_id_list.pt`, while
  `dataset_forecasting.py` reads `ele_idx_list.pt`.
- Public search found no official matched `336/192` reference artifacts.
- The local official checkpoint can be compatibly unpickled, but its learned
  encoder is tied to `L=96`; the official config also uses `H=168`, not the
  frozen `pred_len=192`.

## Required Next Step

Do not start RATD formal retraining yet. The next action must be a user-level
decision between:

1. keep RATD as blocked/missing-code and move to another probability baseline;
2. ask the RATD authors or obtain private official `336/192` reference
   artifacts, then audit them locally;
3. explicitly create a **non-official adapter RATD** with a train-only
   reimplemented TCN/reference generator, clearly excluded from faithful RATD
   claims unless later validated against official artifacts.

If option 3 is explicitly chosen, first write a separate adapter protocol with
fairness label, identity hashes, no-test retrieval boundaries, reference-cache
manifest, and small loader/forward smoke criteria before any long run.

## Boundary

Do not launch long RATD training, frozen-test sampling, post-hoc calibration,
downloads, large artifact relocation, or `paper/` work. Frozen test remains
forbidden. Do not silently treat `reference_mode=disabled`,
`nearest_train_history`, or a reimplemented TCN as faithful official RATD.

# RATD Official Reference Audit - 2026-07-30

## Scope

This audit checks the official RATD reference-conditioning path before any
corrected formal RATD ETTm1 retraining. It is no-test and does not start long
training, sampling, downloads, calibration, or paper work.

## Official Path Facts

- RATD README says retrieval uses `TCN-master/retrieval.py`:
  `python retrieval.py --type encode`, then `python retrieval.py --type retrieval`.
- `TCN-master/config/retrieval_ele.yaml` points to:
  - encoder checkpoint:
    `/root/coding/RATD/TCN-master/training/electricity__test1_20240421_163624/model.pt`;
  - history vector path: `./dataset/TCN/ele_hisvec_list.pt`;
  - reference path: `./dataset/TCN/ele_id_list.pt`.
- Stock `dataset_forecasting.py` loads `./dataset/TCN/ele_idx_list.pt`, not
  `ele_id_list.pt`.
- The local encoder checkpoint exists and is about `18.9 MB`.

## Blockers

The official retrieval code is not directly executable as checked:

- `TCN-master/retrieval.py` imports `TCN.word_cnn.model.TCN`, but the local
  `TCN-master/TCN/word_cnn/` module is absent.
- Import probe with `PYTHONPATH=/root/coding/RATD/TCN-master` fails with
  `ModuleNotFoundError: No module named 'TCN.word_cnn'`.
- `torch.load(..., weights_only=True)` reports the checkpoint was pickled as
  `TCN.word_cnn.model.TCN`, confirming the missing class is required.
- `all_retrieval()` begins with `x=torch.from_numpy(x)` even though `x` is
  undefined.
- The script writes/reads inconsistent reference filenames
  (`ele_id_list.pt` vs `ele_idx_list.pt`).
- The `__main__` block writes `config["reitrieval"]["encoder"]`, while the
  YAML key is `retrieval`.
- The script choice list has `"retrival"` but the later branch checks
  `"retrieval"`.

## Reproduction Implication

`reference_mode=disabled` is not a RATD reproduction; it is only a debug or
ablation mode.

`reference_mode=nearest_train_history` is a useful semantic smoke for
train-only historical reference conditioning, but it is not the official RATD
TCN reference generator and must not be reported as an official RATD matched
baseline.

The previous RATD ETTm1 validation freeze remains suspect and must not advance
to frozen test.

## Required Repair Before Formal RATD Retraining

Formal RATD reproduction requires one of:

1. Restore or implement the missing `TCN.word_cnn.model.TCN` class compatible
   with the existing checkpoint, then repair `retrieval.py` into a no-test,
   matched `seq_len=336`, `pred_len=192`, train-only reference generator.
2. Obtain the official matched reference artifacts for this protocol and audit
   their identity, split coverage, and train-only/test-forbidden provenance.
3. If an equivalent encoder is implemented from paper/code intent, label it as
   an adapter implementation and validate it against official artifacts before
   claiming faithful RATD reproduction.

Any formal generator must satisfy:

- val/test queries retrieve only train memory;
- train self-retrieval excludes the query itself;
- retrieval standardization uses train statistics only;
- retrieval similarity uses history windows only, not future targets;
- produced reference indices and reference tensors have manifest hashes;
- no test dataset/loader/test scoring is instantiated during no-test
  train/validation.

## Current Runner Guard

`tools/run_ratd_matched_336_192.py train-val` now fail-closes on full formal
runs (`--max-rows 0`) with diagnostic-only `reference_mode=disabled` or
`reference_mode=nearest_train_history`. These modes remain available only for
small smokes with `--max-rows > 0`.

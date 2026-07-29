# Next Task: Build RATD Matched Wrapper Smoke For ETTm1

## Objective

Implement the smallest local RATD matched-runner smoke package for ETTm1 under
the frozen R3D-Diff probability protocol. The goal is to prove no-test
train/validation loader construction, RATD forward/sampling compatibility, raw
sample conversion to `(B,100,192,C)`, target conversion to `(B,192,C)`, and
same-ensemble scorer compatibility before any long training.

## Starting Point

- RATD local protocol audit is complete:
  `r3ddiff_analysis/ratd_local_protocol_audit_2026-07-29.md` and
  `r3ddiff_analysis/ratd_local_protocol_audit_2026-07-29.json`.
- `/root/coding/RATD` is at commit `719e400` with one local modification in
  `exe_forecasting.py` changing the default device to `cuda:0`.
- Stock RATD execution is **NO-GO** for matched protocol because it hardcodes
  paths, constructs test loader, calls test evaluation after training, lacks
  validation-CRPS checkpoint selection, expects missing retrieval index files,
  and has a likely forecasting evaluate unpack bug.
- Recommended first dataset is ETTm1: `7` channels, `34033` train windows,
  `11329` validation windows, `11329` future test windows, and about `5.67 GiB`
  float32 raw full-test samples if a later frozen-test phase is authorized.

## Required Work

- Do not use `exe_forecasting.py`, stock `get_dataloader()`, or
  `utils.evaluate()` as the matched entry path.
- Add a small runner/wrapper, preferably
  `tools/run_ratd_matched_336_192.py`, that imports RATD via
  `PYTHONPATH=/root/coding/RATD`.
- Provide preflight and loader-smoke commands that:
  - record RATD source identity and dirty state;
  - verify ETTm1 CSV SHA256 and split/scaler facts;
  - construct only train and validation datasets/loaders;
  - explicitly fail if any test dataset/loader is instantiated.
- Provide a bounded smoke that runs at most a few train/validation batches and
  proves:
  - `seq_len=336`, `pred_len=192`, `features=M`, `samples=100`, seed `2021`;
  - RATD forward loss works on a train batch;
  - raw samples can be exported as `(B,100,192,C)`;
  - targets can be exported as `(B,192,C)`;
  - the standardized scorer computes MSE, MAE, sample CRPS, D3U-style
    CRPS_SUM, and PICP90 from the same raw ensemble.
- Record smoke outputs in lightweight JSON/MD under `r3ddiff_analysis/`.
- Keep `paper/` untouched.

## Completion Boundary

This next stage is adapter/smoke only. Do not start long training, validation
sampling beyond the bounded smoke, frozen-test sampling, test access, downloads,
post-hoc calibration, large artifact relocation, or `paper/` work unless the
user explicitly authorizes a separate execution budget.

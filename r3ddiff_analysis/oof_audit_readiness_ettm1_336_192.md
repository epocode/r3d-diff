# OOF Audit Readiness Report

Generated: `2026-07-11T02:48:26.364562+00:00`

## Status

- Ready to run audit now: `False`
- Requires fold training confirmation: `True`
- In-sample memory complete: `True`
- OOF memory complete: `False`
- OOF checkpoint hits: `0`
- OOF memory hits: `0`

## In-Sample Memory

Path: `r3ddiff_memory/long_term_forecast_ETTm1_336_192_PatchTST_ETTm1_R3DStrongBackbone`

### train

- exists: `True`
- y shape: `[34033, 192, 7]`
- mu shape: `[34033, 192, 7]`
- residual shape: `[34033, 192, 7]`
- MSE: `0.267287`
- MAE: `0.357003`
- residual abs mean: `0.357003`
- residual std: `0.516972`

### val

- exists: `True`
- y shape: `[11329, 192, 7]`
- mu shape: `[11329, 192, 7]`
- residual shape: `[11329, 192, 7]`
- MSE: `0.486566`
- MAE: `0.468531`
- residual abs mean: `0.468531`
- residual std: `0.697499`

### test

- exists: `True`
- y shape: `[11329, 192, 7]`
- mu shape: `[11329, 192, 7]`
- residual shape: `[11329, 192, 7]`
- MSE: `0.330884`
- MAE: `0.368625`
- residual abs mean: `0.368625`
- residual std: `0.575214`

## Required Next Step

Create the OOF residual memory before running the audit.

Protected training command after explicit confirmation:

```bash
CONFIRM_OOF_TRAIN=1 GPU=<gpu_id> bash scripts/r3ddiff/train_oof_patchtst_ETTm1_336_192.sh
```

## Scripts

- `scripts/r3ddiff/audit_oof_residual_bank_ETTm1_336_192.sh` exists=`True`
- `scripts/r3ddiff/build_oof_residual_bank_ETTm1_336_192.sh` exists=`True`
- `scripts/r3ddiff/train_oof_patchtst_ETTm1_336_192.sh` exists=`True`
- `tools/audit_residual_bank_risk.py` exists=`True`
- `tools/export_oof_residual_memory.py` exists=`True`
- `tools/train_patchtst_oof_folds.py` exists=`True`

## Existing OOF-Like Paths

Checkpoint paths:
- none found

Memory paths:
- none found

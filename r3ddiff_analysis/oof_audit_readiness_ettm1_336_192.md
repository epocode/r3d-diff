# OOF Audit Readiness Report

Generated: `2026-07-11T03:06:07.825009+00:00`

## Status

- Ready to run audit now: `True`
- Requires fold training confirmation: `False`
- In-sample memory complete: `True`
- OOF memory complete: `True`
- OOF checkpoint hits: `5`
- OOF memory hits: `1`

## Fold Plan

- coverage ok: `True`
- missing train windows: `0`
- duplicated train windows: `0`
- fold gap: `0`
- completed fold checkpoints: `4/4`

- fold 0: holdout `[0:8508)`, holdout_n `8508`, excluded `[0:8508)`, train_n `25525`, checkpoint_exists `True`, checkpoint `checkpoints/r3ddiff_oof_ETTm1_336_192_PatchTST/fold_0/checkpoint.pth`
- fold 1: holdout `[8508:17016)`, holdout_n `8508`, excluded `[8508:17016)`, train_n `25525`, checkpoint_exists `True`, checkpoint `checkpoints/r3ddiff_oof_ETTm1_336_192_PatchTST/fold_1/checkpoint.pth`
- fold 2: holdout `[17016:25524)`, holdout_n `8508`, excluded `[17016:25524)`, train_n `25525`, checkpoint_exists `True`, checkpoint `checkpoints/r3ddiff_oof_ETTm1_336_192_PatchTST/fold_2/checkpoint.pth`
- fold 3: holdout `[25524:34033)`, holdout_n `8509`, excluded `[25524:34033)`, train_n `25524`, checkpoint_exists `True`, checkpoint `checkpoints/r3ddiff_oof_ETTm1_336_192_PatchTST/fold_3/checkpoint.pth`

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

Run `scripts/r3ddiff/audit_oof_residual_bank_ETTm1_336_192.sh` with the OOF memory path.

## Scripts

- `scripts/r3ddiff/audit_oof_residual_bank_ETTm1_336_192.sh` exists=`True`
- `scripts/r3ddiff/build_oof_residual_bank_ETTm1_336_192.sh` exists=`True`
- `scripts/r3ddiff/train_oof_patchtst_ETTm1_336_192.sh` exists=`True`
- `tools/audit_residual_bank_risk.py` exists=`True`
- `tools/export_oof_residual_memory.py` exists=`True`
- `tools/train_patchtst_oof_folds.py` exists=`True`

## Existing OOF-Like Paths

Checkpoint paths:
- `checkpoints/r3ddiff_oof_ETTm1_336_192_PatchTST`
- `checkpoints/r3ddiff_oof_ETTm1_336_192_PatchTST/fold_2`
- `checkpoints/r3ddiff_oof_ETTm1_336_192_PatchTST/fold_1`
- `checkpoints/r3ddiff_oof_ETTm1_336_192_PatchTST/fold_3`
- `checkpoints/r3ddiff_oof_ETTm1_336_192_PatchTST/fold_0`

Memory paths:
- `r3ddiff_memory/long_term_forecast_ETTm1_336_192_PatchTST_ETTm1_R3DOOFBackbone`

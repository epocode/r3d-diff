#!/usr/bin/env bash
set -euo pipefail

# Protected end-to-end entry for the minimum ETTm1-336-192 OOF audit.
# It trains fold PatchTST backbones, assembles the OOF residual bank, then runs
# the residual risk audit. This is a long GPU job and is disabled by default.

CONFIRM_OOF_TRAIN=${CONFIRM_OOF_TRAIN:-0}
DRY_RUN=${DRY_RUN:-0}
if [ "${CONFIRM_OOF_TRAIN}" != "1" ] && [ "${DRY_RUN}" != "1" ]; then
  cat <<'EOF'
This script trains OOF PatchTST fold backbones and can take a long time.

Run only after explicit user confirmation:

  CONFIRM_OOF_TRAIN=1 bash scripts/r3ddiff/train_oof_patchtst_ETTm1_336_192.sh

For a non-training precheck:

  DRY_RUN=1 bash scripts/r3ddiff/train_oof_patchtst_ETTm1_336_192.sh

No training has been started.
EOF
  exit 2
fi

if [ "${DRY_RUN}" != "1" ]; then
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "nvidia-smi not found; refusing to train. Restart or restore GPU first." >&2
    exit 1
  fi
  nvidia-smi
fi

PYTHON=${PYTHON:-.venv/bin/python}
GPU=${GPU:-0}
TRAIN_EPOCHS=${TRAIN_EPOCHS:-10}
PATIENCE=${PATIENCE:-3}
FOLD_GAP=${FOLD_GAP:-0}
SEED=${SEED:-2021}
FORCE_RETRAIN=${FORCE_RETRAIN:-0}

OOF_CKPT_ROOT=${OOF_CKPT_ROOT:-checkpoints/r3ddiff_oof_ETTm1_336_192_PatchTST}
OOF_MEMORY_DIR=${OOF_MEMORY_DIR:-r3ddiff_memory/long_term_forecast_ETTm1_336_192_PatchTST_ETTm1_R3DOOFBackbone}
FOLD_SPECS_FILE=${FOLD_SPECS_FILE:-r3ddiff_analysis/oof_ettm1_336_192_fold_specs.txt}

mkdir -p "$(dirname "${FOLD_SPECS_FILE}")"

dry_run_arg=()
if [ "${DRY_RUN}" = "1" ]; then
  dry_run_arg=(--dry_run)
fi
force_retrain_arg=()
if [ "${FORCE_RETRAIN}" = "1" ]; then
  force_retrain_arg=(--force_retrain)
fi

CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON}" -u tools/train_patchtst_oof_folds.py \
  --fold_range 0:8508 \
  --fold_range 8508:17016 \
  --fold_range 17016:25524 \
  --fold_range 25524:34033 \
  --fold_gap "${FOLD_GAP}" \
  --output_root "${OOF_CKPT_ROOT}" \
  --fold_specs_out "${FOLD_SPECS_FILE}" \
  --model_id ETTm1_336_192 \
  --data ETTm1 \
  --root_path ./dataset/ETT-small/ \
  --data_path ETTm1.csv \
  --features M \
  --freq t \
  --seq_len 336 \
  --label_len 48 \
  --pred_len 192 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --d_model 128 \
  --n_heads 16 \
  --e_layers 3 \
  --d_layers 1 \
  --d_ff 256 \
  --dropout 0.2 \
  --fc_dropout 0.2 \
  --head_dropout 0 \
  --patch_len 16 \
  --stride 8 \
  --factor 3 \
  --embed timeF \
  --batch_size 128 \
  --num_workers 0 \
  --learning_rate 0.0001 \
  --train_epochs "${TRAIN_EPOCHS}" \
  --patience "${PATIENCE}" \
  --lradj type1 \
  --pct_start 0.3 \
  --seed "${SEED}" \
  --gpu 0 \
  --require_cuda \
  "${dry_run_arg[@]}" \
  "${force_retrain_arg[@]}"

if [ "${DRY_RUN}" = "1" ]; then
  echo "DRY_RUN=1 completed; no training, OOF memory export, or audit was run."
  exit 0
fi

FOLD_SPECS="$(cat "${FOLD_SPECS_FILE}")" \
OOF_MEMORY_DIR="${OOF_MEMORY_DIR}" \
GPU="${GPU}" \
bash scripts/r3ddiff/build_oof_residual_bank_ETTm1_336_192.sh

#!/usr/bin/env bash
set -euo pipefail

# Assemble the first ETTm1-336-192 OOF residual memory bank from pre-existing
# fold checkpoints, then run the residual-bank risk audit.
#
# This script does not train fold backbones. FOLD_SPECS must provide one or
# more space-separated start:end:checkpoint.pth entries that cover every train
# window exactly once.

PYTHON=${PYTHON:-.venv/bin/python}
GPU=${GPU:-0}

INSAMPLE_MEMORY_DIR=${INSAMPLE_MEMORY_DIR:-r3ddiff_memory/long_term_forecast_ETTm1_336_192_PatchTST_ETTm1_R3DStrongBackbone}
OOF_MEMORY_DIR=${OOF_MEMORY_DIR:-r3ddiff_memory/long_term_forecast_ETTm1_336_192_PatchTST_ETTm1_R3DOOFBackbone}
FOLD_SPECS=${FOLD_SPECS:-}
FORCE=${FORCE:-0}

if [ -z "${FOLD_SPECS}" ]; then
  cat <<'EOF'
FOLD_SPECS is required.

This script intentionally does not train fold backbones. Provide fold
checkpoints as space-separated start:end:checkpoint entries, covering every
ETTm1 train window exactly once. Example:

  FOLD_SPECS="0:3300:checkpoints/oof_fold0/checkpoint.pth 3300:6600:checkpoints/oof_fold1/checkpoint.pth ..." \
  bash scripts/r3ddiff/build_oof_residual_bank_ETTm1_336_192.sh

If fold checkpoints do not exist, pause and confirm before launching fold
training.
EOF
  exit 2
fi

if [ -e "${OOF_MEMORY_DIR}/train.npz" ] && [ "${FORCE}" != "1" ]; then
  echo "${OOF_MEMORY_DIR}/train.npz already exists; set FORCE=1 to overwrite this OOF memory." >&2
  exit 1
fi

if ! command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi not found; refusing to run OOF export. Restart or restore GPU first." >&2
  exit 1
fi
nvidia-smi >/dev/null

fold_args=()
for spec in ${FOLD_SPECS}; do
  fold_args+=(--fold "${spec}")
done

CUDA_VISIBLE_DEVICES="${GPU}" "${PYTHON}" -u tools/export_oof_residual_memory.py \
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
  --des Exp \
  --batch_size 128 \
  --num_workers 0 \
  --gpu 0 \
  --require_cuda \
  --copy_val_test_from "${INSAMPLE_MEMORY_DIR}" \
  --output_dir "${OOF_MEMORY_DIR}" \
  "${fold_args[@]}"

OOF_MEMORY_DIR="${OOF_MEMORY_DIR}" \
INSAMPLE_MEMORY_DIR="${INSAMPLE_MEMORY_DIR}" \
bash scripts/r3ddiff/audit_oof_residual_bank_ETTm1_336_192.sh

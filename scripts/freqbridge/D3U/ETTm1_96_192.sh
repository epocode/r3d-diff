#!/bin/bash
# D3U official reproduction: ETTm1, seq_len=96, pred_len=192.
# Reports MSE/MAE/CRPS/CRPS_sum from D3U's own Exp_Main.test implementation.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
D3U_DIR="${D3U_DIR:-$PROJECT_DIR/third_party/D3U}"
DATA_ROOT="${DATA_ROOT:-$PROJECT_DIR/dataset/ETT-small/}"
GPU="${GPU:-0}"
SEED="${SEED:-2021}"

cd "$D3U_DIR"

PRETRAIN_CKPT="$D3U_DIR/pretrain_checkpoints/SVQ/all/ETTm1/192/checkpoint.pth"
if [ ! -f "$PRETRAIN_CKPT" ]; then
  echo "Missing D3U pretrained condition checkpoint:"
  echo "  $PRETRAIN_CKPT"
  echo ""
  echo "Run this first:"
  echo "  bash $SCRIPT_DIR/pretrain_svq_ettm1_96_192.sh"
  exit 1
fi

uv run python -u runner.py \
  --is_training \
  --seed "$SEED" \
  --root_path "$DATA_ROOT" \
  --results_root "$PROJECT_DIR/results/" \
  --diffusion_config_dir models/configs/toy_8gauss.yml \
  --data_path ETTm1.csv \
  --model_id ETTm1_96_192 \
  --model SVQ \
  --data ETTm1 \
  --data_name ETTm1 \
  --features M \
  --seq_len 96 \
  --label_len 48 \
  --pred_len 192 \
  --enc_in 7 \
  --dec_in 7 \
  --c_out 7 \
  --e_layers_c 2 \
  --n_heads_c 8 \
  --d_model_c 512 \
  --d_ff 512 \
  --dropout 0.2 \
  --fc_dropout 0.2 \
  --head_dropout 0 \
  --depth 1 \
  --d_model_d 128 \
  --num_workers 4 \
  --itr 1 \
  --train_epochs 100 \
  --timesteps 100 \
  --batch_size 128 \
  --test_batch_size 64 \
  --des Exp \
  --lradj type1 \
  --denoise_model PatchDN \
  --kernel_size 15 \
  --fourier_factor 1.0 \
  --svq 1 \
  --wFFN 0 \
  --num_codebook 1 \
  --codebook_size 256 \
  --type_sampler DPM_solver \
  --DPMsolver_step 20 \
  --gpu "$GPU" \
  --parameterization x_start \
  --bias

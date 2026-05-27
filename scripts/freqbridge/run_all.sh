#!/bin/bash
# FreqBridge Complete Experiment Pipeline
# 
# Step 1: Train PatchTST baseline (if not already trained)
# Step 2: Train FreqBridge (uses pretrained PatchTST backbone)
# Step 3: Run ablation experiments
#
# Usage:
#   bash scripts/freqbridge/run_all.sh
#
# Environment variables:
#   CUDA_VISIBLE_DEVICES=0  (default)
#   SKIP_BASELINE=1         skip PatchTST training if checkpoint exists
#   TRAIN_EPOCHS=100        (default)
#   FB_NUM_SAMPLES=100      number of samples for CRPS evaluation (default)

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../.." && pwd)"
cd "$PROJECT_DIR"

echo "============================================================"
echo "  FreqBridge Experiment Pipeline"
echo "  Dataset: ETTm1 | seq_len=96 | pred_len=192"
echo "  GPU: $CUDA_VISIBLE_DEVICES"
echo "============================================================"
echo ""

# Step 1: PatchTST baseline
CKPT_DIR="./checkpoints/long_term_forecast_ETTm1_96_192_PatchTST_ETTm1_ftM_sl96_ll48_pl192_dm128_nh16_el3_dl1_df256_expand2_dc4_fc3_ebtimeF_dtTrue_Exp_0"
if [ -f "$CKPT_DIR/checkpoint.pth" ] && [ "${SKIP_BASELINE:-1}" = "1" ]; then
    echo "[Step 1] PatchTST backbone checkpoint found. Skipping baseline training."
else
    echo "[Step 1] Training PatchTST baseline..."
    bash scripts/freqbridge/PatchTST/ETTm1_baseline.sh
fi
echo ""

# Step 2: FreqBridge main experiment
echo "[Step 2] Training FreqBridge (freq-domain residual diffusion + channel attention)..."
bash scripts/freqbridge/FreqBridge/ETTm1.sh
echo ""

# Step 3: Ablation
echo "[Step 3] Running ablation experiments..."
bash scripts/freqbridge/FreqBridge/ablation_ETTm1.sh
echo ""

echo "============================================================"
echo "  All experiments complete!"
echo "  Results in: ./results/"
echo "============================================================"

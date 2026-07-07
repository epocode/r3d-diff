#!/bin/bash
# Train the D3U SVQ deterministic condition model required by ETTm1_96_192.sh.
# D3U's README expects it at pretrain_checkpoints/SVQ/all/ETTm1/192/checkpoint.pth.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "$SCRIPT_DIR/../../.." && pwd)"
D3U_DIR="${D3U_DIR:-$PROJECT_DIR/third_party/D3U}"
DATA_ROOT="${DATA_ROOT:-$PROJECT_DIR/dataset/ETT-small/}"
GPU="${GPU:-0}"
SEED="${SEED:-2021}"

cd "$PROJECT_DIR"

uv run python -u "$SCRIPT_DIR/pretrain_svq_ettm1_96_192.py"   --d3u_dir "$D3U_DIR"   --data_root "$DATA_ROOT"   --gpu "$GPU"   --seed "$SEED"
